// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Vulkan;

// How a choice's candidates are compared (VulkanBackend.KernelTuning.cs says which choices, and keeps them). One call spends
// at most ComputeResources.TuningBudget on it, whatever else the device is doing; what the call leaves open the next calls of
// the shape go on with, and a choice is kept (and saved) only once its candidates have been compared to the end:
//
//   1. Every candidate runs once untimed (its pipelines, the choices it needs) and once timed.
//   2. One that took over 1.5 times the fastest is timed once more, and left out only when both runs did: another program's
//      burst on the device slows one run, and nothing makes a run faster than it is.
//   3. The others take turns with the formula's choice in up to five rounds, each run compared with the formula's choice
//      timed in the same round of the same call, so neither a device raising its clocks nor another program working during one
//      call and not the next moves the comparison. From the third round on a candidate slower in every round than another was in
//      any is out, as is one that no further round could bring under the formula's choice. The lowest median wins; the
//      formula's choice stays within TuneMargin of it.
//
// Until then the operation runs the best known so far. A formula's choice that takes more than half the budget leaves no room
// for another beside it in one call: it is used, nothing is kept, and it is timed again after 1, 2, 4, … calls (the device may
// have been busy, or the budget be raised). What an open measurement knows is noted in the cache file, so shapes that run once a
// process are not measured from the start in each.
//
// Backends that share a table (a cluster's ranks on one device, VulkanBackend.SharedTuning.cs) have to run one kernel from the
// first call on: they take the best known at the end of the call that measured, for the process, and do not save it.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>Rounds a candidate is timed in at most, and before it can be told slower than another.</summary>
    private const int TrialRounds = 5, TrialRoundsLeast = 3;

    /// <summary>A candidate stays in while its fastest single run takes at most this many times the fastest candidate's.</summary>
    private const double TrialReach = 1.5;

    /// <summary>
    /// Before the rounds, a candidate runs in place of the formula's choice only when its single run took at most this share of
    /// its time: one run is noisier than the rounds.
    /// </summary>
    private const double ScreenMargin = 0.5;

    // What is known of one candidate: whether it ran in this process (its pipelines built) or its kernel was refused, its
    // fastest single run in ms and how many there were, and its times in the rounds as shares of the reference's.
    private sealed class Tried
    {
        public bool Warm;
        public KernelUnavailableException? Refused;
        public double Once = double.MaxValue;
        public int Runs;
        public readonly List<double> Rounds = [];

        public double Median => Rounds.Order().ElementAt(Rounds.Count / 2);
    }

    // A measurement not finished: what is known of each candidate, the one the rounds compare with, the best so far, whether a
    // thread is at it, and the calls to let pass before the next attempt (Pause: how many the last time).
    private sealed class Trial(int best)
    {
        public readonly Dictionary<int, Tried> Candidates = [];
        public int Reference = -1, Best = best, Wait, Pause;
        public bool Busy;

        public Tried Of(int candidate) => Candidates.TryGetValue(candidate, out var tried) ? tried : Candidates[candidate] = new Tried();
    }

    // The open measurements, under _tuned's lock.
    private readonly Dictionary<VulkanTuneKey, Trial> _trials = [];

    // Backends sharing this one's table (FollowChoices).
    private int _followers;

    // Set when a measurement on this thread was left open (Settle).
    [ThreadStatic]
    private static bool t_leftOpen;

    // Whether the choice for `key` is being measured and not known yet: what builds on it waits.
    private bool Open(VulkanTuneKey key)
    {
        lock (_tuned)
        {
            return _trials.ContainsKey(key) && !_tuned.ContainsKey(key);
        }
    }

    /// <summary>A candidate whose own choices are not known yet is out of reach of the formula's choice from this many times its time.</summary>
    private const double SettleReach = 2;

    // What a candidate's own choices (the splits of a kernel it runs) are worth measuring for a measurement, by its key and the
    // candidate, under _tuned's lock.
    private readonly Dictionary<(VulkanTuneKey Key, int Candidate), bool> _worth = [];

    // Has `candidate` of the measurement of `key` make the choices it needs itself, before it is compared with the others;
    // false when one of them was left open, so the measurement waits for a later call. A candidate that is far slower than the
    // formula's choice before that is compared as it is: no choice of its own brings it near, and measuring them takes long.
    private bool Settle(VulkanTuneKey key, int candidate, int formula, Action<int> run)
    {
        bool worth;
        lock (_tuned)
        {
            if (_trials.ContainsKey(key))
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

    // Whether a candidate, making its own choices by formula, runs within SettleReach times the formula's choice's time.
    private bool InReach(int candidate, int formula, Action<int> run)
    {
        t_timing = true;
        try
        {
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
        bool before = t_leftOpen;
        t_leftOpen = false;
        run();
        bool settled = !t_leftOpen;
        t_leftOpen |= before;
        return settled;
    }

    // Goes on with the measurement of `key` for one call: the choice, kept once the comparison is finished, else the best known.
    private int TuneTimed(VulkanTuneKey key, ReadOnlySpan<int> candidates, int fallback, Action<int> run)
    {
        Interlocked.Increment(ref _measurements);
        int[] list = candidates.ToArray();
        Trial? trial;
        lock (_tuned)
        {
            if (!_trials.TryGetValue(key, out trial))
            {
                _trials[key] = trial = new Trial(fallback);
            }

            if (trial.Busy)
            {
                return list.Contains(trial.Best) ? trial.Best : fallback;     // another thread is at it
            }

            trial.Busy = true;
        }

        bool finished = false, shared = _leader is not null || Volatile.Read(ref _followers) > 0;
        int best = fallback;
        string? note = null;
        t_timing = true;
        try
        {
            finished = Compare(trial, list, fallback, run);
        }
        catch (KernelUnavailableException)
        {
            finished = true;                                               // every candidate refused: the caller's fallback, nothing to go on with
            throw;
        }
        finally
        {
            t_timing = false;
            lock (_tuned)
            {
                (trial.Busy, best) = (false, trial.Best);
                if (finished || shared)
                {
                    _trials.Remove(key);
                }
                else
                {
                    note = Noted(trial);
                }
            }
        }

        if (note is null)
        {
            return Keep(key, best, list, save: finished);
        }

        t_leftOpen = true;
        AppendTuning($"{Format(key)} {TrialMark}", note);
        return best;
    }

    // Brings a measurement on for as long as the budget lasts, by one step at least; true once it is finished. trial.Best is the
    // choice then, and the best known until then.
    private bool Compare(Trial trial, int[] list, int fallback, Action<int> run)
    {
        double budget = ComputeResources.TuningBudget.TotalMilliseconds;
        var spent = Stopwatch.StartNew();
        bool moved = false;

        // Whether the call has no room for `next` ms more, having done something already.
        bool Full(double next) => moved && spent.Elapsed.TotalMilliseconds + next > budget;

        // The first run of a candidate, outside the timing. One whose kernel the driver refuses is left out
        // (VulkanBackend.Refusals.cs); all of them: the refusal.
        bool Warmed(int candidate)
        {
            var tried = trial.Of(candidate);
            if (tried.Warm || tried.Refused is not null)
            {
                return tried.Warm;
            }

            try
            {
                run(candidate);
                return tried.Warm = moved = true;
            }
            catch (KernelUnavailableException e)
            {
                (tried.Refused, tried.Once) = (e, double.MaxValue);
                tried.Rounds.Clear();                                      // what an earlier process knew of it
                return false;
            }
        }

        void Once(int candidate)
        {
            var tried = trial.Of(candidate);
            tried.Once = Math.Min(tried.Once, TimeRuns(candidate, 1, run));
            tried.Runs++;
            moved = true;
        }

        // What the others are compared with: the formula's choice, else the first candidate that runs; the same in every call
        // (shapes measured as one class may differ in their formula's choice).
        int reference = -1;
        foreach (int candidate in (int[])[trial.Reference, fallback, .. list])
        {
            if (list.Contains(candidate) && Warmed(candidate))
            {
                reference = candidate;
                break;
            }
        }

        if (reference < 0)
        {
            throw trial.Of(list[0]).Refused!;
        }

        if (trial.Reference != reference)
        {
            foreach (var tried in trial.Candidates.Values)
            {
                tried.Rounds.Clear();                                      // shares of another's time
            }

            trial.Reference = reference;
        }

        var basis = trial.Of(reference);
        double unit = TimeRuns(reference, 1, run);
        (basis.Once, basis.Runs) = (Math.Min(basis.Once, unit), basis.Runs + 1);
        trial.Best = Leading(trial, list, fallback);
        if (unit * 2 > budget)
        {
            trial.Wait = trial.Pause = Math.Clamp(trial.Pause * 2, 1, 1 << 16);
            return false;
        }

        trial.Pause = 0;
        int[] others = [.. list.Where(c => c != reference).Distinct()];
        foreach (int candidate in others)
        {
            var tried = trial.Of(candidate);
            if (tried.Runs > 0 || tried.Refused is not null)
            {
                continue;
            }

            if (Full(0))
            {
                return false;
            }

            if (Warmed(candidate))
            {
                if (Full(unit))
                {
                    return false;
                }

                Once(candidate);
                trial.Best = Leading(trial, list, fallback);
            }
        }

        // A second look at the ones to be left out, unless one run alone outlasts a call.
        double Fastest() => list.Min(c => trial.Of(c).Once);
        while (others.Where(c => trial.Of(c) is { Runs: 1 } t && t.Once > TrialReach * Fastest() && t.Once <= budget).ToArray() is [int doubted, ..])
        {
            if (Full(trial.Of(doubted).Once) || !Warmed(doubted))
            {
                return false;
            }

            Once(doubted);
        }

        // Several dispatches back to back, as the operation runs in practice: as many as take about 0.5 ms, at most 32.
        int Repeats(int c) => Math.Clamp((int)Math.Ceiling(0.5 / Math.Max(trial.Of(c).Once, 1e-3)), 1, 32);
        double Round(int c) => trial.Of(c).Once * Repeats(c);
        int[] kept = [.. others.Where(c => trial.Of(c).Once <= TrialReach * Fastest())];
        double? timed = Repeats(reference) == 1 ? unit : null;             // the run above serves the first round of a slow operation
        while (true)
        {
            int[] left = [.. kept.Where(c => !Beaten(trial, c, kept))];
            if (left.Length == 0 || left.All(c => trial.Of(c).Rounds.Count >= TrialRounds)
                || left.Length == 1 && trial.Of(left[0]) is { Rounds.Count: >= TrialRoundsLeast } alone && alone.Rounds.Max() < TuneMargin)
            {
                break;
            }

            int round = left.Min(c => trial.Of(c).Rounds.Count);
            int[] turn = [.. left.Where(c => trial.Of(c).Rounds.Count == round)];
            if (Full((timed is null ? Round(reference) : 0) + Round(turn[0])))
            {
                return false;
            }

            double beside = timed ?? TimeRuns(reference, Repeats(reference), run) / Repeats(reference);
            timed = null;
            for (int i = 0; i < turn.Length; i++)
            {
                if (i > 0 && Full(Round(turn[i])) || !Warmed(turn[i]))
                {
                    return false;
                }

                trial.Of(turn[i]).Rounds.Add(TimeRuns(turn[i], Repeats(turn[i]), run) / Repeats(turn[i]) / beside);
                moved = true;
            }

            trial.Best = Leading(trial, list, fallback);
        }

        trial.Best = Leading(trial, [reference, .. kept.Where(c => !Beaten(trial, c, kept))], fallback);
        return true;
    }

    // Whether no more rounds are needed for a candidate: its median cannot come clearly under the reference's any more, or it
    // was slower in every round than another candidate was in any.
    private static bool Beaten(Trial trial, int candidate, int[] kept)
    {
        var rounds = trial.Of(candidate).Rounds;
        if (rounds.Count < TrialRoundsLeast)
        {
            return false;
        }

        double fastest = rounds.Min();
        return rounds.Count(share => share >= TuneMargin) > TrialRounds / 2
            || kept.Any(c => c != candidate && trial.Of(c).Rounds is { Count: >= TrialRoundsLeast } other && other.Max() < fastest);
    }

    // The best known of `list`: the lowest median of the rounds when clearly under the reference's, else (before the rounds) a
    // single run of at most ScreenMargin of the reference's, else the formula's choice, or the reference where that cannot run.
    private static int Leading(Trial trial, int[] list, int fallback)
    {
        int formula = list.Contains(fallback) && trial.Of(fallback).Refused is null ? fallback : trial.Reference;
        int[] timed = [.. list.Where(c => c != trial.Reference && trial.Of(c).Rounds.Count >= TrialRoundsLeast)];
        if (timed.Length > 0)
        {
            int best = timed.MinBy(c => trial.Of(c).Median);
            return trial.Of(best).Median < (trial.Reference == fallback ? TuneMargin : 1) ? best : formula;
        }

        int quickest = list.MinBy(c => trial.Of(c).Once);
        return trial.Of(quickest).Once <= trial.Of(trial.Reference).Once * ScreenMargin ? quickest : formula;
    }

    // ------------------------------------------------------------------ in the cache file

    private const string TrialMark = "open";

    // What an open measurement knows, as its line after the choice's key has it: the reference, then each candidate timed
    // ("candidate:ms:runs:shares…"). A later line, or the choice itself, replaces it.
    private static string Noted(Trial trial)
    {
        var text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture, $"{trial.Reference}");
        foreach (var (candidate, tried) in trial.Candidates)
        {
            if (tried.Runs > 0)
            {
                text.Append(CultureInfo.InvariantCulture, $";{candidate}:{tried.Once:G5}:{tried.Runs}:{string.Join('|', tried.Rounds.Select(r => r.ToString("G4", CultureInfo.InvariantCulture)))}");
            }
        }

        return text.ToString();
    }

    // An open measurement as Noted wrote it, or null. Its candidates run once untimed again (this process has no pipelines).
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
            if (fields.Length != 4 || !int.TryParse(fields[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int candidate)
                || !double.TryParse(fields[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double once) || !(once > 0)
                || !int.TryParse(fields[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out int runs) || runs < 1)
            {
                return null;
            }

            var tried = trial.Of(candidate);
            (tried.Once, tried.Runs) = (once, runs);
            foreach (string share in fields[3].Split('|', StringSplitOptions.RemoveEmptyEntries))
            {
                if (!double.TryParse(share, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) || !(value > 0))
                {
                    return null;
                }

                tried.Rounds.Add(value);
            }
        }

        return trial;
    }

    /// <summary>Tests: goes on with the measurement of <paramref name="key"/> as an operation's call does; the choice to run.</summary>
    internal int TuneForTests(VulkanTuneKey key, ReadOnlySpan<int> candidates, int fallback, Action<int> run) =>
        TryTuned(key, out int known) ? known : Tune(key, candidates, fallback, run);

    /// <summary>Tests: whether the choice for <paramref name="key"/> is still being measured.</summary>
    internal bool OpenForTests(VulkanTuneKey key) => Open(key);
}
