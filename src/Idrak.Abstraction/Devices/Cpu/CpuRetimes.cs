// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;

namespace Idrak.Abstraction.Devices.Cpu;

/// <summary>
/// The owner's tie rule on the CPU: a measured choice's tie (<see cref="CpuChoices.Pick{TC}"/>: within 3 % of the
/// fastest, re-timed head to head over the candidates' own repeated runs) is re-timed again inside the real pass as it
/// runs (<see cref="PassRetimes"/>, the same sets the devices' tuners use): its lanes take the choice's uses in turns, each use
/// timed by the host's clock as the segment of the pass it starts (the work after it, the caches as the pass leaves them),
/// and the faster wins by any amount; once every open tie is decided, each decision replaces its choice where it is kept
/// (<c>keep</c>: the plan's table and the machine's file): until then a decided tie keeps its code there, so its uses go on
/// marking the pass's points, a segment of another tie ends at the next tied use as it did while the sets were timed, and a
/// tie the pass uses at one place goes unused for PassRetimes.Stale points while the others are used (a choice the pass
/// does not repeat: the head to head's winner). A prompt's pass ending (Backend.PassEnds) closes the latest segment, so no
/// segment runs on into the decoding steps or the next pass. A measurement made inside a segment upsets it (taken again).
/// Repeated runs of one product alone, its operands warm in the caches and nothing around it, are not the pass (the
/// devices' ties so timed ran apart in it): the pass decides. IDRAK_CPU_HIDE's "retime.pass": the tie keeps the head to head's winner, as before. One process-wide set of ties (the CPU's choices are the process's), fixed
/// arrays by place: no lookup.
/// </summary>
internal static class CpuRetimes
{
    /// <summary>The variable naming the CPU's tuner ways to take away (comma separated): retime.pass, tune.quiet.</summary>
    internal const string HideVariable = "IDRAK_CPU_HIDE";

    /// <summary>Whether IDRAK_CPU_HIDE takes the in-pass re-time away (a tie keeps the head to head's winner; tests set it).</summary>
    internal static bool Hidden = Names(Environment.GetEnvironmentVariable(HideVariable), "retime.pass");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "tune.quiet" makes every measurement wait for the runtime's quiet (as before), where
    /// otherwise candidates whose code settled quiet before in this process skip that wait while nothing compiles
    /// (CpuChoices.RoundTimes).
    /// </summary>
    internal static bool QuietAlways = Names(Environment.GetEnvironmentVariable(HideVariable), "tune.quiet");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "tune.cold" times a stored weight's product candidates on the weight itself, warm in the
    /// cache after the first run (as before), where otherwise, while the CPU holds more than its caches do, each run reads one
    /// of the weight's copies rotated past them, cold, as a step reading every weight once does (CpuBackend's ColdLanes).
    /// </summary>
    internal static bool ColdHidden = Names(Environment.GetEnvironmentVariable(HideVariable), "tune.cold");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "retime.group" gives each choice of a grouped or gate/up pass a point of its own in the pass
    /// (as before), where otherwise the pass's choices share one point (GroupPoint), so its segment holds the whole pass's
    /// work whichever lanes run.
    /// </summary>
    internal static bool GroupHidden = Names(Environment.GetEnvironmentVariable(HideVariable), "retime.group");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "rows.stream" takes the few-row product over float32 rows away (CpuBackend.FewRowsOverRows,
    /// B's rows transposed in registers as they are read): a few rows of x by a B transposed (MatMul's transposeB) by the
    /// tiles then, the same bits.
    /// </summary>
    internal static bool RowsStreamHidden = Names(Environment.GetEnvironmentVariable(HideVariable), "rows.stream");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "tiles.tail" keeps a decoding product's tiles whole to the end of its call (as before), where
    /// otherwise the last round of them (as many tiles as threads) is cut to half their width, so the call's last tiles end
    /// closer together (CpuBackend.TailCut: the same bits).
    /// </summary>
    internal static bool TailTilesHidden = Names(Environment.GetEnvironmentVariable(HideVariable), "tiles.tail");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "decode.runs" takes decoding attention's runs away (CpuBackend.DecodeRuns: each row's
    /// positions in runs, a unit a run, a head's paired rows reading the keys once): a row a unit then, as before.
    /// </summary>
    internal static bool DecodeRunsHidden = Names(Environment.GetEnvironmentVariable(HideVariable), "decode.runs");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "kv.widen" has every unit of a call read a typed cache's rows through its type (as before),
    /// where otherwise a call whose units share a head's rows (a prompt's) widens the rows it reads once (CpuBackend.Widened):
    /// the same bits.
    /// </summary>
    internal static bool WidenHidden = Names(Environment.GetEnvironmentVariable(HideVariable), "kv.widen");

    /// <summary>
    /// Whether IDRAK_CPU_HIDE's "attn.tiles" takes a prompt's attention tiles away (CpuBackend.CausalTiles: a tile of a
    /// head's query rows a unit, its keys and values read a block at a time once for the tile, where measured faster): a
    /// unit a row or a pair of rows then, as before; the same bits.
    /// </summary>
    internal static bool AttentionTilesHidden = Names(Environment.GetEnvironmentVariable(HideVariable), "attn.tiles");

    private static readonly Lock s_gate = new();
    private static readonly PassRetimes s_sets = new();
    private static readonly Action<int, string>?[] s_keep = new Action<int, string>?[PassRetimes.Capacity];
    private static readonly string?[] s_how = new string?[PassRetimes.Capacity];     // a decided set's way, kept with it
    private static readonly HostClock s_clock = new();
    private static long s_uses;                                             // the launches so far: every use's, a group's, a pass end's
    private static int s_thread;                                            // the thread whose pass is timed (0: none yet)

    // The host's clock as a pass's points: each point's time, and whether a measurement ran in the segment it starts.
    private sealed class HostClock : IPassClock
    {
        private readonly long[] _at = new long[PassRetimes.Points];
        private readonly bool[] _upset = new bool[PassRetimes.Points];
        private int _latest = -1;

        public void Mark(int slot) => (_at[slot], _upset[slot], _latest) = (Stopwatch.GetTimestamp(), false, slot);

        public bool Reached(int slot) => _upset[slot];

        public bool Synchronous => true;

        public float Between(int from, int to) => (float)((_at[to] - _at[from]) * 1000.0 / Stopwatch.Frequency);

        public void Await(int slot)
        {
        }

        public void Upset()
        {
            if (_latest >= 0)
            {
                _upset[_latest] = true;
            }
        }
    }

    // Whether `setting` names `wanted`; an unknown name throws (as IDRAK_CUDA_HIDE's and IDRAK_VULKAN_HIDE's do).
    private static bool Names(string? setting, string wanted)
    {
        bool found = false;
        foreach (var name in (setting ?? "").Split([',', ' ', ';'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (!string.Equals(name, "retime.pass", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "tune.quiet", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "rows.stream", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "tune.cold", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "retime.group", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "decode.runs", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "tiles.tail", StringComparison.OrdinalIgnoreCase) && !string.Equals(name, "kv.widen", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(name, "attn.tiles", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"{HideVariable}: unknown '{name}' (known: retime.pass, tune.quiet, rows.stream, tune.cold, retime.group, decode.runs, tiles.tail, kv.widen, attn.tiles)");
            }

            found |= string.Equals(name, wanted, StringComparison.OrdinalIgnoreCase);
        }

        return found;
    }

    /// <summary>Whether <paramref name="value"/> is an open tie's code (a choice kept as one stands for its set).</summary>
    internal static bool IsCode(int value) => PassRetimes.IsCode(value, out _);

    /// <summary>
    /// Opens the re-time of <paramref name="lanes"/> (the tie's candidates, the head to head's winner first): the code its
    /// choice is kept as until decided, then <paramref name="keep"/>(the decided lane, how it was decided) stores it; the
    /// winner itself where the re-time is hidden or every place is taken. <paramref name="site"/>: the choice's site, for the
    /// log (OpenSites).
    /// </summary>
    internal static int Open(int[] lanes, Action<int, string> keep, string site = "")
    {
        if (Hidden || lanes.Length < 2)
        {
            return lanes[0];
        }

        lock (s_gate)
        {
            // No tie pending: no pass is being timed, so the thread that timed the last one (gone with its sets, or the sets
            // forgotten) holds nothing; the next use's thread times this one.
            if (!s_sets.Pending)
            {
                s_thread = 0;
            }

            s_sets.Alone = true;                                            // a sample alone at its point, over its places
            int index = s_sets.Open(lanes, site: site);
            if (index < 0)
            {
                return lanes[0];
            }

            s_keep[index] = keep;
            return PassRetimes.Code(index);
        }
    }

    /// <summary>
    /// A use of the open tie <paramref name="code"/> in the pass: the lane its turn runs (the set's standing lane where
    /// another thread holds the sets), or −1 where its set is gone (the caller measures again); the sets ready decided,
    /// their choices kept. <paramref name="point"/>: the launch of the grouped product the use is a choice of
    /// (GroupPoint), its uses one point of the pass; 0: a launch of its own.
    /// </summary>
    internal static int Use(int code, long point = 0)
    {
        PassRetimes.IsCode(code, out int index);
        int thread = Environment.CurrentManagedThreadId, owner = Volatile.Read(ref s_thread);
        if (owner != 0 && owner != thread || !s_gate.TryEnter())
        {
            // Another thread's use (a parallel loop's worker, another pass): the standing lane, not timed (the host's
            // clock times one thread's pass).
            if (s_sets.At(index) is { } foreign)
            {
                if (owner != 0 && owner != thread)
                {
                    foreign.ForeignUses++;                                  // a count for the log and PassEnds (racy, never wrong by more than a use)
                    foreign.ForeignInPass++;
                }

                return foreign.Value;
            }

            return -1;
        }

        try
        {
            if (s_sets.At(index) is null)
            {
                return -1;
            }

            s_thread = thread;
            s_sets[index].UsesInPass++;
            // A group's uses share its launch (one point of the pass); any other use is a launch of its own.
            int lane = s_sets.Use(index, point != 0 ? point : Interlocked.Increment(ref s_uses), s_clock);
            s_sets.Drain(s_clock);
            DecideReadyLocked();
            return lane;
        }
        finally
        {
            s_gate.Exit();
        }
    }

    // Decides the sets ready (complete, spent, unused, past the limit or never timed), their ways kept for the log, and
    // once every set is decided keeps each decision (its code then leaves the record, so its uses stop marking). Under s_gate.
    private static void DecideReadyLocked()
    {
        for (int ready; (ready = s_sets.Ready()) >= 0;)
        {
            var decided = s_sets[ready];
            var means = new float[decided.Lanes.Length];
            var scores = new float[decided.Lanes.Length];
            int groups = decided.Decide(means, scores);
            var detail = new System.Text.StringBuilder(groups == 0
                ? s_sets.NoGroupText(decided)
                : $"{groups} group{(groups == 1 ? "" : "s")} of its uses A B B A, a sample over its {Math.Max(decided.Period, 1)} place{(decided.Period > 1 ? "s" : "")} in the pass, a sample's time");
            for (int i = 0; groups > 0 && i < means.Length; i++)
            {
                detail.Append(i == 0 ? " " : ", ").Append(decided.Lanes[i]).Append('=')
                    .Append((1000f * means[i]).ToString("F1", System.Globalization.CultureInfo.InvariantCulture)).Append(" us");
            }

            if (groups > 0)
            {
                detail.Append(", ").Append(decided.RelativeText(scores));
            }

            s_how[ready] = detail.ToString();
        }

        if (s_sets.AllDecided)
        {
            for (int i = 0; i < PassRetimes.Capacity; i++)
            {
                if (s_sets.At(i) is { } done)
                {
                    s_keep[i]?.Invoke(done.Value, s_how[i] ?? "");
                    s_sets.Release(i);
                    (s_keep[i], s_how[i]) = (null, null);
                }
            }

            s_thread = 0;
        }
    }

    /// <summary>
    /// A prompt's pass ended on this thread (Backend.PassEnds): on the thread whose pass is timed, the latest use's segment
    /// is closed here, a point that carries no sample, so it holds the pass's work after that use and none of what follows
    /// the pass. On any thread, a set the pass used only on threads whose pass is not timed (a parallel loop's workers: no
    /// segment of the timed pass holds its uses) can never be timed, and is decided on its measurement's winner; the sets
    /// ready then (that one, or one past the re-time's limit) are decided and kept.
    /// </summary>
    internal static void PassEnds()
    {
        if (Hidden || !s_gate.TryEnter())
        {
            return;
        }

        try
        {
            if (Volatile.Read(ref s_thread) == Environment.CurrentManagedThreadId)
            {
                s_sets.End(Interlocked.Increment(ref s_uses), s_clock);
                s_sets.Drain(s_clock);
            }

            for (int i = 0; i < PassRetimes.Capacity; i++)
            {
                if (s_sets.At(i) is { Decided: < 0 } set)
                {
                    set.Untimeable |= set.ForeignInPass > 0 && set.UsesInPass == 0;
                    (set.ForeignInPass, set.UsesInPass) = (0, 0);
                }
            }

            DecideReadyLocked();
        }
        finally
        {
            s_gate.Exit();
        }
    }

    /// <summary>
    /// A launch for the choices of one grouped product (the queries', keys' and values' weights; the gate and up), which the
    /// grouped call hands to each of its choices' uses (Use's <c>point</c>): they share one point of the pass, so the
    /// point's segment holds the group's whole work (each lane's own product and the described lane's fused pass alike),
    /// and of the open ties used there one takes its sample while the others run the lane they stand for
    /// (PassRetimes.Alone). 0 with IDRAK_CPU_HIDE's retime.group (a point a choice, as before) or retime.pass.
    /// </summary>
    internal static long GroupPoint() => Hidden || GroupHidden ? 0 : Interlocked.Increment(ref s_uses);

    /// <summary>A measurement ran inside the pass: the segment it ran in is taken again.</summary>
    internal static void Measured()
    {
        lock (s_gate)
        {
            s_clock.Upset();
        }
    }

    /// <summary>For the log: each open tie's site and where it stands, and the thread whose pass is timed.</summary>
    internal static IReadOnlyList<string> OpenSites
    {
        get
        {
            var sites = new List<string>();
            lock (s_gate)
            {
                s_sets.DescribeOpen(sites);
            }

            return sites;
        }
    }

    /// <summary>Whether a tie the pass still uses is undecided.</summary>
    internal static bool Pending
    {
        get
        {
            lock (s_gate)
            {
                return s_sets.Pending;
            }
        }
    }

    /// <summary>Forgets every open tie (tests: measured anew).</summary>
    internal static void Forget()
    {
        lock (s_gate)
        {
            s_sets.Clear();
            Array.Clear(s_keep);
            Array.Clear(s_how);
            s_thread = 0;                                                   // no pass timed: the next use's thread times the next
        }
    }
}
