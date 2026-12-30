// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Vulkan;

// How a choice's candidates are compared (VulkanBackend.KernelTuning.cs says which choices, and keeps them). One call spends
// at most ComputeResources.TuningBudget on their runs, whatever else the device is doing; what the call leaves open the next
// calls of the shape go on with, and a choice is saved only once its candidates have been compared to the end:
//
//   1. Every candidate runs once, then every one once more, so the two runs of one are apart: another program's burst on the
//      device slows one of them, and nothing makes a run faster than it is. One whose runs do not agree runs again, twice at
//      most. A run that had a kernel built does not count.
//   2. One that took over 1.5 times the fastest is left out, unless its runs never agreed, or the device was slower in the call
//      that timed it than in others (the formula's choice, timed in every call, tells).
//   3. The others take turns with the formula's choice in up to five rounds, each run compared with the formula's choice
//      timed in the same round of the same call, so neither a device raising its clocks nor another program working during one
//      call and not the next moves the comparison. From the third round on a candidate slower in every round than another was in
//      any is out, as is one that no further round could bring under the formula's choice. The lowest median wins; the
//      formula's choice stays within TuneMargin of it.
//   4. Another program at work all along slows one run of a round and not the other, and the shares then tell nothing. They
//      agree with the candidate's fastest run over the formula's choice's fastest where the device was quiet, since nothing makes a
//      run faster than it is; while they do not, the rounds go on, up to TrialRoundsMost, and in the end the fastest runs decide.
//
// When the call's time ends first, the formula's choice runs once more. Where it takes as long as at the call's start, the
// device was quiet, and the single runs tell all but a close call: a candidate faster by more than QuietReach is kept, as is the
// formula's choice when none comes near it. So a quiet device is measured in a shape's first call, however slow the operation.
//
// The driver builds the candidates' kernels first, once a machine, which can take longer than all their runs. Where the
// candidates add in different orders, or another comparison waits for this one, the first call has it build them all, side by
// side (BuildTogether), so that it can end the comparison; elsewhere, where nothing hangs on when it ends, a call spends as
// long on building as on the runs, the formula's kernel first, and leaves the rest to the next.
//
// A comparison left open changes nothing in the meantime. The kernels of one shape may add in different orders, so equal
// calls give equal bits only while they run one kernel: the first call settles which (Trial.Used), and every call runs it until
// the comparison ends. The winner then takes its place, once, if it gives the same bits or is faster by
// ComputeResources.TuningChangeGain; else this process stays with what it runs, and the winner is saved for the next. A
// checkpoint's recompute runs what its first pass ran even across that change (Autograd.RecordChoice).
//
// A candidate may make choices of its own (the splits of a kernel it runs). They are measured first (Settle); where one is
// left open, the candidates are compared with what it runs meanwhile, and compared again once it is known (Trial.Again).
//
// A formula's choice that takes more than half the budget leaves no room for another beside it in one call: it is used,
// nothing is kept, and it is timed again after 1, 2, 4, … calls (the device may have been busy, or the budget be raised). What
// an open measurement knows is noted in the cache file, so shapes that run once a process are not measured from the start in
// each.
//
// Backends that share a table (a cluster's ranks on one device, VulkanBackend.SharedTuning.cs) have to run one kernel from the
// first call on: they take the best known at the end of the call that measured, for the process, and do not save it.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>Rounds a candidate is timed in at most, and before it can be told slower than another.</summary>
    private const int TrialRounds = 5, TrialRoundsLeast = 3;

    /// <summary>Rounds at most while a candidate's do not agree with its fastest runs (<see cref="Trial.Settled"/>).</summary>
    private const int TrialRoundsMost = 15;

    /// <summary>A candidate stays in while its fastest single run takes at most this many times the fastest candidate's.</summary>
    private const double TrialReach = 1.5;

    /// <summary>
    /// Before the rounds, a candidate runs in place of the formula's choice only when its single run took at most this share of
    /// its time: one run is noisier than the rounds.
    /// </summary>
    private const double ScreenMargin = 0.5;

    /// <summary>
    /// The device was quiet while two runs of one kernel took within this many times each other; single runs timed then tell
    /// two kernels apart that differ by more.
    /// </summary>
    private const double QuietReach = 1.1;

    /// <summary>Single runs of a candidate at most, while its two fastest do not agree (QuietReach): the rounds compare it then.</summary>
    private const int SingleRunsMost = 4;

    // What the measuring reads the time from (tests: a clock of their own).
    private TimeProvider _clock = TimeProvider.System;

    // What is known of one candidate: whether it ran in this process (its pipelines built) or its kernel was refused, its
    // fastest single run in ms and the next (Again), the reference's fastest in the call that timed the fastest, how many there
    // were, and in each round its time a run and the reference's, in ms.
    private sealed class Tried
    {
        public bool Warm;
        public KernelUnavailableException? Refused;
        public double Once = double.MaxValue, Again = double.MaxValue, Beside = double.MaxValue;
        public int Runs;
        public readonly List<(double Own, double Reference)> Rounds = [];

        // Its times in the rounds as shares of the reference's.
        public IEnumerable<double> Shares => Rounds.Select(r => r.Own / r.Reference);

        public double Median => Shares.Order().ElementAt(Rounds.Count / 2);

        // Whether its two fastest runs took as long: neither met another program's work.
        public bool Agrees => Runs > 1 && Again <= QuietReach * Once;

        // Whether two of its single runs in this process took different times.
        public bool Disturbed { get; private set; }

        public void Took(double ms, double beside)
        {
            Disturbed |= Runs > 0 && (ms > QuietReach * Once || Once > QuietReach * ms);
            Runs++;
            if (ms < Once)
            {
                (Once, Again, Beside) = (ms, Once, beside);
            }
            else
            {
                Again = Math.Min(Again, ms);
            }
        }

        public void Forget()
        {
            (Once, Again, Beside, Runs) = (double.MaxValue, double.MaxValue, double.MaxValue, 0);
            Rounds.Clear();
        }
    }

    // A measurement not finished: what is known of each candidate, the one the rounds compare with, the best so far, whether a
    // thread is at it, and the calls to let pass before the next attempt (Pause: how many the last time).
    private sealed class Trial(int best)
    {
        public readonly Dictionary<int, Tried> Candidates = [];
        public int Reference = -1, Best = best, Wait, Pause;
        public bool Busy;

        // What the operation runs until the measurement ends, from the first call that had to know.
        public int? Used;

        // Compared while a choice one of the candidates makes itself was open, or not at all: compared from the start once every
        // such choice is known.
        public bool Again;

        public Tried Of(int candidate) => Candidates.TryGetValue(candidate, out var tried) ? tried : Candidates[candidate] = new Tried();

        // A candidate's time as a share of the reference's: by the rounds where they agree with the fastest runs, else by those.
        public double Share(int candidate) => candidate == Reference ? 1 : Of(candidate) is not { Once: < double.MaxValue } tried ? double.MaxValue
            : tried.Rounds.Count >= TrialRoundsLeast && Agreed(tried) ? tried.Median : Fastest(tried);

        // Whether a candidate's rounds tell its time: they agree with the fastest runs, or there will be no more of them.
        public bool Settled(int candidate) => Of(candidate) is var tried
            && (tried.Rounds.Count >= TrialRoundsMost || tried.Rounds.Count >= TrialRoundsLeast && Agreed(tried));

        private bool Agreed(Tried tried) => (tried.Median, Fastest(tried)) is var (median, fastest) && median <= QuietReach * fastest && fastest <= QuietReach * median;

        // The fastest run there was of a candidate, alone or in a round, over the reference's: what another program's work leaves
        // alone as long as one run of each met none.
        private double Fastest(Tried tried)
        {
            double own = tried.Once, reference = Of(Reference).Once;
            foreach (var round in tried.Rounds)
            {
                (own, reference) = (Math.Min(own, round.Own), Math.Min(reference, round.Reference));
            }

            return own / reference;
        }
    }

    // The open measurements, under _tuned's lock.
    private readonly Dictionary<VulkanTuneKey, Trial> _trials = [];

    // Backends sharing this one's table (FollowChoices).
    private int _followers;

    // Set when a measurement on this thread was left open; whether this thread runs what makes a measurement's own choices
    // (Settle).
    [ThreadStatic]
    private static bool t_leftOpen, t_settling;

    // Stopwatch ticks this thread has spent making kernels (their words, and the driver's pipelines): work of the first use on a
    // machine, neither a candidate's time nor what bounds a call's runs.
    [ThreadStatic]
    private static long t_building;

    // Whether the choice for `key` is being measured and not known yet.
    private bool Open(VulkanTuneKey key)
    {
        lock (_tuned)
        {
            return _trials.ContainsKey(key) && !_tuned.ContainsKey(key);
        }
    }

    // Whether the candidates for `key` are being compared, with every choice they make themselves known.
    private bool Begun(VulkanTuneKey key)
    {
        lock (_tuned)
        {
            return _trials.TryGetValue(key, out var trial) && !trial.Again;
        }
    }

    // What the operation runs while `trial` is open: the same in every call. Under _tuned's lock.
    private static int InUse(Trial trial, int[] list, int fallback)
    {
        int used = trial.Used ??= trial.Best;
        return list.Contains(used) ? used : fallback;                      // another shape of the class may offer other candidates
    }

    // Whether two choices for one key add in one order, so either gives the other's bits (VulkanKernels.Order.cs).
    private static bool SameBits(in VulkanTuneKey key, int a, int b) => key.Op switch
    {
        VulkanTuneOp.MatMul => MatOrdered(a) && MatOrdered(b),
        VulkanTuneOp.PackedPrompt => (a & Rest) is PromptFewRows or PromptTiled && (b & Rest) is PromptFewRows or PromptTiled,   // expanded, a float32 product's
        VulkanTuneOp.Convolution => (a & 15) != ConvComposed && (b & 15) != ConvComposed,   // composed, a float32 product's
        VulkanTuneOp.Stored => (StoredChoice.Of(a).Way == StoredWay.Split) == (StoredChoice.Of(b).Way == StoredWay.Split)
            && (StoredChoice.Of(a).Way != StoredWay.Split || (key.D & StoredTransposed) == 0),   // a gradient's parts, an order each
        VulkanTuneOp.Gemv or VulkanTuneOp.FusedGemv or VulkanTuneOp.Attention or VulkanTuneOp.Rows or VulkanTuneOp.Splits or VulkanTuneOp.StoredTables
            or VulkanTuneOp.StoredReading => true,
        _ => false,
    };

    // What runs from now on, the comparison over: the winner, or what the calls ran so far where the winner adds in another
    // order and gains too little to change the bits of equal calls for (ComputeResources.TuningChangeGain). `share`: the
    // winner's time as a share of what ran so far (null: by the comparison).
    private static int Ended(VulkanTuneKey key, Trial trial, int winner, int[] list, double? share = null) =>
        trial.Used is { } used && used != winner && list.Contains(used) && !SameBits(key, used, winner)
        && (share ?? trial.Share(winner) / trial.Share(used)) > 1 - ComputeResources.TuningChangeGain ? used : winner;

    // The memory a measurement needs is not there: the operation runs `fallback`, as do the calls after it until one can
    // measure, which is tried ever more rarely.
    private int Unmeasured(VulkanTuneKey key, int[] list, int fallback)
    {
        int chosen;
        lock (_tuned)
        {
            if (!_trials.TryGetValue(key, out var trial))
            {
                _trials[key] = trial = new Trial(fallback) { Again = true };   // nothing compared: the candidates' own choices come first
            }

            trial.Used ??= fallback;
            trial.Wait = trial.Pause = Math.Clamp(trial.Pause * 2, 1, 1 << 16);
            chosen = InUse(trial, list, fallback);
        }

        if (Autograd.KeepsChoices)
        {
            Autograd.RecordChoice(What(key), chosen);
        }

        return chosen;
    }

    /// <summary>A candidate whose own choices are not known yet is out of reach of the formula's choice from this many times its time.</summary>
    private const double SettleReach = 2;

    // What a candidate's own choices (the splits of a kernel it runs) are worth measuring for a measurement, by its key and the
    // candidate, under _tuned's lock.
    private readonly Dictionary<(VulkanTuneKey Key, int Candidate), bool> _worth = [];

    // Has `candidate` of the measurement of `key` make the choices it needs itself, before it is compared with the others;
    // false when one of them was left open (Tune's `settled`). A candidate that is far slower than the formula's choice before
    // that is compared as it is: no choice of its own brings it near, and measuring them takes long.
    private bool Settle(VulkanTuneKey key, int candidate, int formula, Action<int> run)
    {
        bool worth;
        lock (_tuned)
        {
            if (_trials.TryGetValue(key, out var trial) && !trial.Again)
            {
                return true;                                               // the comparison has begun
            }

            if (!_worth.TryGetValue((key, candidate), out worth))
            {
                worth = candidate == formula;
            }
            else if (!worth)
            {
                return true;
            }
        }

        if (!worth)
        {
            worth = InReach(candidate, formula, run);
            lock (_tuned)
            {
                _worth[(key, candidate)] = worth;
            }
        }

        return !worth || Settle(() => run(candidate));
    }

    // The same for choices every candidate needs: `run` makes them all.
    private bool Settle(VulkanTuneKey key, Action run) => Begun(key) || Settle(run);

    // Whether a candidate, making its own choices by formula, runs within SettleReach times the formula's choice's time.
    private bool InReach(int candidate, int formula, Action<int> run)
    {
        t_timing = true;
        try
        {
            using var paused = Autograd.PauseChoices();
            run(formula);
            run(candidate);
            double least = TimeRuns(formula, 1, run);
            return TimeRuns(candidate, 1, run) <= SettleReach * least || TimeRuns(candidate, 1, run) <= SettleReach * least;
        }
        finally
        {
            t_timing = false;
        }
    }

    // Runs what a measurement needs decided first; false when one of the choices it makes was left open.
    private static bool Settle(Action run)
    {
        bool before = t_leftOpen, within = t_settling;
        (t_leftOpen, t_settling) = (false, true);
        try
        {
            using var paused = Autograd.PauseChoices();
            run();
            return !t_leftOpen;
        }
        finally
        {
            t_leftOpen |= before;
            t_settling = within;
        }
    }

    // Goes on with the measurement of `key` for one call: the choice, kept once the comparison is finished, else what the
    // operation runs until it is. Not `settled`: a choice the candidates make themselves is open (Settle).
    private int TuneTimed(VulkanTuneKey key, int[] list, int fallback, Action<int> run, bool settled)
    {
        Trial? trial;
        lock (_tuned)
        {
            if (!_trials.TryGetValue(key, out trial))
            {
                _trials[key] = trial = new Trial(fallback);
            }

            if (trial.Busy || trial.Again && !settled)
            {
                return InUse(trial, list, fallback);                       // another thread is at it, or there is something to wait for
            }

            if (trial.Again)
            {
                trial.Again = false;
                foreach (var tried in trial.Candidates.Values)
                {
                    tried.Forget();                                        // timed with what the open choice ran then
                }
            }

            trial.Busy = true;
        }

        Interlocked.Increment(ref _measurements);
        long began = TuningBegan();
        bool finished = false, compared = false;
        t_timing = true;
        try
        {
            using var paused = Autograd.PauseChoices();
            finished = Compare(trial, list, fallback, run, atOnce: t_settling || !list.All(c => SameBits(key, list[0], c)));
            compared = true;
        }
        finally
        {
            t_timing = false;
            if (!compared)
            {
                lock (_tuned)
                {
                    trial.Busy = false;
                    if (list.All(c => trial.Of(c).Refused is not null))
                    {
                        _trials.Remove(key);                               // nothing to go on with: the caller's fallback
                    }
                }
            }

            TuningMeasured(key.Op.ToString(), list.Length, began);
        }

        bool shared = _leader is not null || Volatile.Read(ref _followers) > 0;
        int chosen;
        string? note;
        lock (_tuned)
        {
            trial.Busy = false;
            if (finished && settled || shared)
            {
                _trials.Remove(key);
                (chosen, note) = (Ended(key, trial, trial.Best, list), null);
            }
            else
            {
                trial.Again = !settled;
                chosen = InUse(trial, list, fallback);
                note = settled ? Noted(trial) : "";
                t_leftOpen |= trial.Wait == 0;                             // one that no call has room for is not worth waiting for
            }
        }

        if (note is null)
        {
            return Keep(key, chosen, list, save: finished && settled, fastest: trial.Best);
        }

        if (note.Length > 0)
        {
            AppendTuning($"{Format(key)} {TrialMark}", note);
        }

        return chosen;
    }

    // Takes `winner` for `key` without a comparison: it took `share`, far less, of the other's time. Returns what to run. Not
    // `settled`: compared again once the choices the candidates make themselves are known.
    private int TakeAtOnce(VulkanTuneKey key, int winner, double share, int[] list, bool settled)
    {
        Interlocked.Increment(ref _measurements);
        int chosen = winner;
        if (settled || _leader is not null || Volatile.Read(ref _followers) > 0)
        {
            lock (_tuned)
            {
                if (_trials.Remove(key, out var trial))
                {
                    chosen = Ended(key, trial, winner, list, share);
                }
            }

            chosen = Keep(key, chosen, list, save: settled, fastest: winner);
        }
        else
        {
            lock (_tuned)
            {
                if (!_trials.TryGetValue(key, out var trial))
                {
                    _trials[key] = trial = new Trial(chosen);
                }

                trial.Again = true;
                chosen = InUse(trial, list, chosen);
            }

            t_leftOpen = true;
        }

        if (Autograd.KeepsChoices)
        {
            Autograd.RecordChoice(What(key), chosen);
        }

        return chosen;
    }

    // Brings a measurement on for as long as the budget lasts, by one step at least; true once it is finished. trial.Best is the
    // choice then, and the best known until then. `atOnce`: the first call is to end it where it can, however long the driver
    // takes to build the candidates' kernels.
    private bool Compare(Trial trial, int[] list, int fallback, Action<int> run, bool atOnce)
    {
        if (atOnce && list.Where(c => trial.Of(c) is { Warm: false, Refused: null }).ToArray() is { Length: > 1 } cold)
        {
            BuildTogether(cold, run);
        }

        double budget = ComputeResources.TuningBudget.TotalMilliseconds;
        long began = _clock.GetTimestamp(), building = t_building;
        double beside = double.MaxValue, last = double.MaxValue;           // the reference's fastest run in this call; the last run of any
        bool moved = false;

        // Whether the call has no room for `next` ms more, having done something already.
        bool Full(double next)
        {
            double built = (t_building - building) * 1000.0 / Stopwatch.Frequency;
            return moved && (!atOnce && built > budget || _clock.GetElapsedTime(began).TotalMilliseconds - built + next > budget);
        }

        // Runs a candidate once and times it, but for the first run in this process when it had a kernel made. One whose kernel
        // the driver refuses is left out (VulkanBackend.Refusals.cs).
        bool Observe(int candidate)
        {
            var tried = trial.Of(candidate);
            if (tried.Refused is not null)
            {
                return false;
            }

            long before = t_building;
            try
            {
                last = TimeRuns(candidate, 1, run);
            }
            catch (KernelUnavailableException e)
            {
                tried.Forget();                                            // what an earlier process knew of it
                tried.Refused = e;
                return false;
            }

            bool counts = tried.Warm || t_building == before;
            tried.Warm = true;
            if (!counts)
            {
                return true;
            }

            beside = candidate == trial.Reference ? Math.Min(beside, last) : beside;
            tried.Took(last, beside);
            return true;
        }

        // What the others are compared with: the formula's choice, else the first candidate that runs; the same in every call
        // (shapes measured as one class may differ in their formula's choice).
        int reference = -1;
        foreach (int candidate in (int[])[trial.Reference, fallback, .. list])
        {
            if (!list.Contains(candidate))
            {
                continue;
            }

            bool warm = trial.Of(candidate).Warm;
            if (Observe(candidate) && (warm || Observe(candidate)))
            {
                (reference, beside) = (candidate, last);
                break;
            }
        }

        if (reference < 0)
        {
            throw trial.Of(list[0]).Refused!;                              // every candidate refused: the caller's fallback
        }

        if (trial.Reference != reference)
        {
            foreach (var tried in trial.Candidates.Values)
            {
                tried.Rounds.Clear();                                      // timed beside another
                tried.Beside = double.MaxValue;
            }

            trial.Reference = reference;
        }

        var basis = trial.Of(reference);
        double unit = beside;
        basis.Beside = basis.Once;
        trial.Best = Leading(trial, list, fallback, ScreenMargin);
        if (unit * 2 > budget)
        {
            trial.Wait = trial.Pause = Math.Clamp(trial.Pause * 2, 1, 1 << 16);
            return false;
        }

        // Building the formula's kernel was this call's step where that alone took its time: an operation that runs once or twice
        // builds no other.
        moved = !atOnce && (t_building - building) * 1000.0 / Stopwatch.Frequency > budget;
        trial.Pause = 0;
        int[] others = [.. list.Where(c => c != reference).Distinct()];

        // Whether a candidate's single runs can be set against the reference's: they agree, as the reference's own do (one that
        // takes longer than a call may runs once), and were timed in a call the device was as fast in as it has been in any.
        bool Comparable(int candidate) => trial.Of(candidate) is var tried && (tried.Agrees || tried.Once > budget && tried.Runs > 0)
            && (basis.Agrees || basis.Runs < 2) && tried.Beside <= QuietReach * basis.Once;

        // Whether enough is known of a candidate without the rounds.
        bool Known(int candidate) => trial.Of(candidate) is var tried && (tried.Refused is not null || tried.Rounds.Count >= TrialRoundsLeast || Comparable(candidate));

        // Whether a candidate has had its single runs: the first of every one, then the others.
        static bool Single(Tried tried, bool first, double budget) =>
            tried.Refused is not null || (first ? tried.Runs > 0 : tried.Agrees || tried.Runs >= SingleRunsMost || tried.Once > budget);

        // The call's time is over before the comparison: true when the single runs decide it (the file's comment). `unit` of the
        // time was left for this.
        bool Decided()
        {
            Observe(reference);
            bool quiet = last <= QuietReach * unit && unit <= QuietReach * last;
            trial.Best = Leading(trial, list, fallback, quiet ? 1 / QuietReach : ScreenMargin);
            return quiet && others.All(Known) && (trial.Share(trial.Best) <= 1 / QuietReach || others.All(c => trial.Share(c) >= TuneMargin));
        }

        foreach (bool first in (ReadOnlySpan<bool>)[true, false])
        {
            foreach (int candidate in others)
            {
                var tried = trial.Of(candidate);
                while (!Single(tried, first, budget))
                {
                    if (Full((tried.Runs > 0 ? tried.Once : unit) + unit))
                    {
                        return Decided();
                    }

                    moved |= Observe(candidate);
                }
            }
        }

        // On a device others use too, two runs of a candidate may have met as much of their work: one about to be left out for
        // them, though not far off, runs twice more (each run may put another in doubt).
        bool Doubted(int candidate) => trial.Of(candidate) is { Refused: null, Runs: < SingleRunsMost } tried && tried.Once <= budget
            && tried.Once / list.Min(c => trial.Of(c).Once) is > TrialReach and <= TrialReach * TrialReach;
        while (list.Any(c => trial.Of(c).Disturbed) && others.Any(Doubted))
        {
            int candidate = others.First(Doubted);
            if (Full(trial.Of(candidate).Once + unit))
            {
                return Decided();
            }

            moved |= Observe(candidate);
        }

        // Several dispatches back to back, as the operation runs in practice: as many as take about 0.5 ms, at most 32.
        int Repeats(int c) => Math.Clamp((int)Math.Ceiling(0.5 / Math.Max(trial.Of(c).Once, 1e-3)), 1, 32);
        double Round(int c) => trial.Of(c).Once * Repeats(c);
        double fastest = list.Min(c => trial.Of(c).Once);
        int[] kept = [.. others.Where(c => trial.Of(c) is { Refused: null } tried && (tried.Once <= TrialReach * fastest || !Comparable(c)))];
        double? timed = Repeats(reference) == 1 ? beside : null;           // the run above serves the first round of a slow operation
        while (true)
        {
            int[] left = [.. kept.Where(c => !Beaten(trial, c, kept))];
            if (left.Length == 0 || left.All(c => trial.Settled(c) && trial.Of(c).Rounds.Count >= TrialRounds)
                || left.Length == 1 && trial.Settled(left[0]) && trial.Of(left[0]).Shares.Max() < TuneMargin)
            {
                break;
            }

            int round = left.Min(c => trial.Of(c).Rounds.Count);
            int[] turn = [.. left.Where(c => trial.Of(c).Rounds.Count == round)];
            if (Full((timed is null ? Round(reference) : 0) + Round(turn[0]) + unit))
            {
                return Decided();
            }

            double compared = timed ?? TimeRuns(reference, Repeats(reference), run) / Repeats(reference);
            timed = null;
            for (int i = 0; i < turn.Length; i++)
            {
                // Its first run in this process comes before its timing.
                if (i > 0 && Full(Round(turn[i]) + unit) || !trial.Of(turn[i]).Warm && !Observe(turn[i]))
                {
                    return Decided();
                }

                trial.Of(turn[i]).Rounds.Add((TimeRuns(turn[i], Repeats(turn[i]), run) / Repeats(turn[i]), compared));
                moved = true;
            }
        }

        trial.Best = Leading(trial, [reference, .. kept.Where(c => !Beaten(trial, c, kept))], fallback, ScreenMargin);
        return true;
    }

    // Whether no more rounds are needed for a candidate, once its rounds tell its time: it cannot come clearly under the
    // reference's any more, or it was slower in every round than another candidate was in any.
    private static bool Beaten(Trial trial, int candidate, int[] kept)
    {
        var tried = trial.Of(candidate);
        if (!trial.Settled(candidate))
        {
            return false;
        }

        double fastest = tried.Shares.Min();
        return (tried.Rounds.Count > TrialRounds ? trial.Share(candidate) >= TuneMargin : tried.Shares.Count(share => share >= TuneMargin) > TrialRounds / 2)
            || kept.Any(c => c != candidate && trial.Settled(c) && trial.Of(c).Shares.Max() < fastest);
    }

    // The best known of `list`: the lowest share of the reference's time that is clearly under it, by the rounds, or before them by
    // single runs that took at most `margin` of it; else the formula's choice, or the reference where that cannot run.
    private static int Leading(Trial trial, int[] list, int fallback, double margin)
    {
        double clearly = trial.Reference == fallback ? TuneMargin : 1;
        int[] faster = [.. list.Where(c => c != trial.Reference && trial.Share(c) is var share
            && (trial.Of(c).Rounds.Count >= TrialRoundsLeast ? share < clearly : share <= margin))];
        return faster.Length > 0 ? faster.MinBy(trial.Share)
            : list.Contains(fallback) && trial.Of(fallback).Refused is null ? fallback : trial.Reference;
    }

    // ------------------------------------------------------------------ in the cache file

    private const string TrialMark = "open";

    // What an open measurement knows, as its line after the choice's key has it: the reference, then each candidate timed
    // ("candidate:ms:next ms:reference's ms:runs:ms/reference's ms|…", a pair a round). A later line, or the choice itself,
    // replaces it.
    private static string Noted(Trial trial)
    {
        var text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture, $"{trial.Reference}");
        foreach (var (candidate, tried) in trial.Candidates)
        {
            if (tried.Runs > 0)
            {
                text.Append(CultureInfo.InvariantCulture, $";{candidate}:{tried.Once:G5}:{tried.Again:G5}:{tried.Beside:G5}:{tried.Runs}:{string.Join('|', tried.Rounds.Select(r => string.Create(CultureInfo.InvariantCulture, $"{r.Own:G5}/{r.Reference:G5}")))}");
            }
        }

        return text.ToString();
    }

    // An open measurement as Noted wrote it, or null. Its candidates run once more before they are timed (this process has no
    // pipelines).
    private static Trial? ParseTrial(string text)
    {
        string[] parts = text.Split(';');
        if (!int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int reference))
        {
            return null;
        }

        var trial = new Trial(reference) { Reference = reference };
        foreach (string part in parts.AsSpan(1))
        {
            string[] fields = part.Split(':');
            if (fields.Length != 6 || !int.TryParse(fields[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int candidate)
                || !double.TryParse(fields[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double once) || !(once > 0)
                || !double.TryParse(fields[2], NumberStyles.Float, CultureInfo.InvariantCulture, out double again) || !(again > 0)
                || !double.TryParse(fields[3], NumberStyles.Float, CultureInfo.InvariantCulture, out double beside) || !(beside > 0)
                || !int.TryParse(fields[4], NumberStyles.Integer, CultureInfo.InvariantCulture, out int runs) || runs < 1)
            {
                return null;
            }

            var tried = trial.Of(candidate);
            (tried.Once, tried.Again, tried.Beside, tried.Runs) = (once, again, beside, runs);
            foreach (string round in fields[5].Split('|', StringSplitOptions.RemoveEmptyEntries))
            {
                string[] pair = round.Split('/');
                if (pair.Length != 2 || !double.TryParse(pair[0], NumberStyles.Float, CultureInfo.InvariantCulture, out double own) || !(own > 0)
                    || !double.TryParse(pair[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double other) || !(other > 0))
                {
                    return null;
                }

                tried.Rounds.Add((own, other));
            }
        }

        return trial;
    }

    /// <summary>
    /// Tests: goes on with the measurement of <paramref name="key"/> as an operation's call does; the choice to run.
    /// <paramref name="settled"/> false: as while a choice the candidates make themselves is open.
    /// </summary>
    internal int TuneForTests(VulkanTuneKey key, ReadOnlySpan<int> candidates, int fallback, Action<int> run, bool settled = true) =>
        TryTuned(key, out int known) ? known : Tune(key, candidates, fallback, run, settled);

    /// <summary>Tests: has the measuring read the time from <paramref name="clock"/>.</summary>
    internal void TimeByForTests(TimeProvider clock) => _clock = clock;

    /// <summary>Tests: whether the choice for <paramref name="key"/> is still being measured.</summary>
    internal bool OpenForTests(VulkanTuneKey key) => Open(key);
}
