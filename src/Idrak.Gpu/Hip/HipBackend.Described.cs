// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

// The stored product on HIP's described lane (GcnKernels.Described.cs): a weight kept as its type stores it, read by its
// description alone (HipTypePlan), never widened in memory. Its lanes: the few-row kernel (x's rows in launches of 1, 2,
// 4 or 8; 8, 16, 32 or 64 lanes a row of W) and, for more than 8 rows, the tiled kernel and the few-row kernel in passes of
// 8 rows. Which lane a shape takes is measured once on the device (HipBackend.Tuning.cs: TuneTiming's comparison, the tie
// rule) and kept, the formula's choice while nothing can be measured: few rows, the lanes a row that its patterns fill (at
// least 8); many rows, the tile where the type's patterns fit its steps. Every lane takes x exact (float32) and adds each
// output's products over k in increasing order (rule 86). A type the plan does not read, a shape past the kernels' 32-bit
// offsets or the device's grid, or a proof's refusal (RefuseType): the host's product. Each kernel of a type is written,
// assembled and loaded the first time this device runs it, and kept with the type's table buffer in this backend's own
// state of the type (its plan's number places it: no table keyed by the type). A table kept as its type (a stored
// embedding) is gathered by the same reading (DescribedGather, a pattern of a row a work-item), so reading a type here
// (Reads) never sends its lookups to the host.
internal sealed unsafe partial class HipBackend
{
    // The kernels' places in a type's state: the few-row lanes (rows' index · 4 + lanes' index, below 16), the tile, the
    // gather; then the grouped kernels of 2 and of 3 weights (16 lanes each), the gate/up pair's of each activation (16
    // lanes each), the residual and norm pass's (16 lanes), and the stored experts' product's (16 lanes) and gate/up pair's
    // of each activation (16 lanes each), the stored gradient's of each launch's rows (4), the few-row forms whose
    // patterns a row's lanes share (SplitForms forms, FormSplitSlots each: 16 places for each of GcnKernels.DescribedSplits),
    // the digits lane's (16 places: rows' index · 4 + lanes' index) with its x digits kernel (GcnKernels.Digits.cs), the
    // pipelined tiles (GcnKernels.TilePiped.cs: described_tile_p and described_tile_p2), the wide tiles (GcnKernels.TileWide.cs:
    // described_tile_pw and described_tile_pw4), a prompt's fused gate/up tiles of each activation, wide then narrow
    // (GcnKernels.TileGated.cs, HipBackend.TileGated.cs), then the few-row forms with
    // their loads issued ahead (StagedWays a form, each form's for the round's loads at once, then each form's for a block
    // ahead), and the few-row forms reading a periodic plan 16 bytes at a time (HipBackend.RowsQuads.cs: 16 places a form,
    // SplitForms forms), then a periodic plan's quads forms with their loads issued ahead (16 places a form, each form's for
    // the round's, then a block ahead), then the wide tiles' late forms (W decoded after the step's products:
    // described_tile_pwl and described_tile_pwl4).
    private const int DescribedTileLane = 16, DescribedGatherKernel = 17, DescribedManyFirst = 18, DescribedGatedFirst = DescribedManyFirst + 32,
        DescribedAddNormFirst = DescribedGatedFirst + 64, DescribedExpertsFirst = DescribedAddNormFirst + 16, DescribedExpertsGatedFirst = DescribedExpertsFirst + 16,
        DescribedGradientFirst = DescribedExpertsGatedFirst + 64, DescribedSplitFirst = DescribedGradientFirst + 4, DescribedDigitsFirst = DescribedSplitFirst + FormSplitSlots * SplitForms,
        DescribedXDigitsKernel = DescribedDigitsFirst + 16, DescribedTilePipedLane = DescribedXDigitsKernel + 1, DescribedTilePiped2Lane = DescribedTilePipedLane + 1,
        DescribedTileWideLane = DescribedTilePiped2Lane + 1, DescribedTileWide4Lane = DescribedTileWideLane + 1,
        DescribedTileGatedFirst = DescribedTileWide4Lane + 1, DescribedStagedFirst = DescribedTileGatedFirst + 8,
        DescribedQuadFirst = DescribedStagedFirst + 2 * SplitForms * StagedWays,
        DescribedQuadStagedFirst = DescribedQuadFirst + 16 * SplitForms, DescribedTileWideLateLane = DescribedQuadStagedFirst + 2 * SplitForms * 16,
        DescribedTileWide4LateLane = DescribedTileWideLateLane + 1, DescribedKernelSlots = DescribedTileWide4LateLane + 1;

    // A few-row form's ways with its loads issued ahead: 64 · (1 the round's loads at once, 2 a block ahead) + 16 · (0 a lane
    // a pattern, else 1 + the split's index in GcnKernels.DescribedSplits) + the place; StagedWays slots a form and kind.
    private const int StagedWays = 64, StagedRound = 1, StagedBlock = 2;

    /// <summary>
    /// Whether IDRAK_HIP_HIDE's "rows.preload" leaves the few-row forms whose round's loads are issued at once out of a
    /// decoding product's candidates (one row of x: rows, the groups of 2 and 3 weights, the gate/up pair; tests set it).
    /// </summary>
    internal static bool RowsPreloadHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "rows.preload");

    /// <summary>Whether IDRAK_HIP_HIDE's "rows.ahead" leaves the few-row forms whose loads are issued a block ahead out of a decoding product's candidates (tests set it).</summary>
    internal static bool RowsAheadHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "rows.ahead");

    // Whether `lane` (a slot) is a few-row form's with its loads issued ahead (a periodic plan's quads forms' too).
    private static bool IsStagedLane(int lane) => lane >= DescribedStagedFirst && lane < DescribedQuadFirst || lane >= DescribedQuadStagedFirst && lane < DescribedTileWideLateLane;

    /// <summary>Whether IDRAK_HIP_HIDE's "tile.piped" leaves the pipelined tile out of the stored products' candidates (tests set it).</summary>
    internal static bool TilePipedHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "tile.piped");

    /// <summary>Whether IDRAK_HIP_HIDE's "tile.piped2" leaves the pipelined tile that reads its LDS two k a batch out of the stored products' candidates (tests set it).</summary>
    internal static bool TilePiped2Hidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "tile.piped2");

    // Whether `lane` is a tiled kernel's (described_tile, its pipelined forms or its wide forms, late or not).
    private static bool IsTileLane(int lane) => lane is DescribedTileLane or DescribedTilePipedLane or DescribedTilePiped2Lane or DescribedTileWideLane or DescribedTileWide4Lane
        or DescribedTileWideLateLane or DescribedTileWide4LateLane;

    // Whether `lane` is the digits lane's (x as int8 digits, the dot products of four bytes).
    private static bool IsDigitsLane(int lane) => lane >= DescribedDigitsFirst && lane < DescribedXDigitsKernel;

    /// <summary>Whether IDRAK_HIP_HIDE's "digits" leaves the digits lane out of the stored products' candidates (tests set it).</summary>
    internal static bool DigitsHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "digits");

    // Whether this device's processor has the dot products of four bytes (its family's features by version, GcnFeatures.
    // Dot), which the digits lane's kernel needs: read once.
    private bool HasDots => _hasDots ??= TargetUnavailable(Name, DeviceLimits.Architecture, out var isa, out var target) is null
                                         && target is IGcnInstructionSet set && (set.Features(isa) & GcnFeatures.Dot) != 0;   // a bitwise test: HasFlag boxes (rule 89)

    private bool? _hasDots;

    // The few-row forms whose patterns a row's lanes may share, in their slots' order from DescribedSplitFirst: the plain
    // kernel, the grouped of 2 and of 3 weights, the gate/up pair's of each activation, the residual and norm pass's, the
    // experts' product's and gate/up pair's of each activation; each form's slots its 16 places for each split in turn.
    private const int SplitPlain = 0, SplitMany = 1, SplitGated = 3, SplitAddNorm = 7, SplitExperts = 8, SplitExpertsGated = 9, SplitForms = 13, FormSplitSlots = 48;

    // A few-row lane's place (its rows' index · 4 + its lanes' index), a shared pattern's lane's and a digits lane's too.
    private static int RowsPlace(int lane) => lane >= DescribedQuadStagedFirst && lane < DescribedTileWideLateLane ? (lane - DescribedQuadStagedFirst) % 16
        : lane >= DescribedQuadFirst ? (lane - DescribedQuadFirst) % 16 : lane >= DescribedStagedFirst ? (lane - DescribedStagedFirst) % 16 : lane >= DescribedDigitsFirst ? lane - DescribedDigitsFirst
        : lane >= DescribedSplitFirst ? (lane - DescribedSplitFirst) % 16 : lane;

    // A few-row form's way: its place (below 16: a lane a pattern), or 16 + 16 · the split's index in GcnKernels.DescribedSplits
    // + the place (a pattern shared), or QuadWays + the place (the fields read 16 bytes at a time); of the plain kernel's lane
    // `lane` (DescribedLanes', not the tile).
    private static int Way(int lane) => IsQuadLane(lane) ? QuadWays + (lane - DescribedQuadFirst) % 16 : lane >= DescribedSplitFirst ? 16 + lane - DescribedSplitFirst : lane;

    // The lists a product's choice reads on every call (DescribedState.Lists), each made once a lane class (LaneClass): the
    // plain product's lanes (DescribedLanes), the few-row forms' ways (FormWays), a group's candidates (GroupCandidates),
    // and the lanes of each whose kernels load here (RunnableOf): the plain product's, the groups' of 2 and of 3 weights,
    // the pairs' of each activation, the residual and norm pass's over a float32 gain, the experts' products' and pairs'
    // of each activation.
    // ListGroupStaged: a group's candidates with the forms' loads issued ahead (the groups of 2 and 3 weights and the gate/up
    // pair; the residual and norm pass keeps ListGroup's).
    private const int ListLanes = 0, ListWays = 1, ListGroup = 2, ListRunnable = 3, ListManyRunnable = 4, ListGatedRunnable = 6, ListAddNormRunnable = 10,
        ListExpertsRunnable = 11, ListGroupStaged = 16, ListKinds = 17, LaneClasses = 24;

    // The class of a product's lists (all that DescribedLanes reads of m and units): few rows (m at most 8) the launch's
    // rows' index · 4 + the formula's lanes' index; more, 16 + the formula's lanes' index · 2 + whether a row is whole
    // steps of the tile.
    private static int LaneClass(HipTypePlan plan, int m, int units)
    {
        var lanes = GcnKernels.DescribedLanes;
        int formula = 0;
        for (int l = 0; l < lanes.Length; l++)
        {
            formula = lanes[l] <= units ? l : formula;
        }

        var rows = GcnKernels.DescribedRows;
        if (m > rows[^1])
        {
            return 16 + 2 * formula + ((long)units * plan.PatternValues % GcnKernels.DescribedDepth == 0 ? 1 : 0);
        }

        int r = rows.Length - 1;
        for (int i = rows.Length - 1; i >= 0; i--)
        {
            r = rows[i] >= m ? i : r;
        }

        return 4 * r + formula;
    }

    // List `kind` at `laneClass` once made; null before.
    private static int[]? Listed(DescribedState state, int kind, int laneClass) => Volatile.Read(ref state.Lists[kind * LaneClasses + laneClass]);

    // List `kind` at `laneClass`: `made`, unless another thread kept one first (the same list).
    private static int[] Kept(DescribedState state, int kind, int laneClass, int[] made) =>
        Interlocked.CompareExchange(ref state.Lists[kind * LaneClasses + laneClass], made, null) ?? made;

    // The plain product's lanes at m rows over rows of `units` patterns (DescribedLanes), made once a class.
    private static int[] LanesOf(DescribedState state, HipTypePlan plan, int m, int units)
    {
        int laneClass = LaneClass(plan, m, units);
        return Listed(state, ListLanes, laneClass) ?? Kept(state, ListLanes, laneClass, DescribedLanes(plan, m, units, state.Digits));
    }

    // The ways a few-row form takes at m rows over rows of `units` patterns: the plain kernel's few-row lanes' (the launch
    // of the fewest rows that hold m with each number of lanes, the formula's first; then the splits the type allows),
    // made once a class.
    private static int[] FormWays(DescribedState state, HipTypePlan plan, int m, int units)
    {
        int laneClass = LaneClass(plan, Math.Min(m, 8), units);
        return Listed(state, ListWays, laneClass)
               ?? Kept(state, ListWays, laneClass, [.. LanesOf(state, plan, Math.Min(m, 8), units).Where(lane => !IsTileLane(lane) && !IsDigitsLane(lane) && !IsStagedLane(lane)).Select(Way)]);
    }

    // A form's ways (FormWays') with its loads issued ahead, for one row of x: each way's for the round's loads at once (where
    // GcnKernels.DescribedRowsAheadOffered offers it) and for a block ahead, unless IDRAK_HIP_HIDE hides them; none past one row.
    private static IEnumerable<int> StagedWaysOf(HipTypePlan plan, int m, IEnumerable<int> ways)
    {
        if (m != 1)
        {
            yield break;
        }

        for (int kind = StagedRound; kind <= StagedBlock; kind++)
        {
            if (kind == StagedRound ? RowsPreloadHidden : RowsAheadHidden)
            {
                continue;
            }

            int ahead = kind == StagedRound ? GcnKernels.RowsAheadRound : GcnKernels.RowsAheadBlock;
            foreach (int way in ways)
            {
                if (way >= QuadWays)
                {
                    // A periodic plan's quads way: its form with the loads issued ahead too where rows.quads.ahead allows
                    // (a lane a pattern: a periodic plan's patterns are not split).
                    int at = way - QuadWays;
                    if (!RowsQuadsAheadHidden && at < 4 && GcnKernels.DescribedRowsAheadOffered(plan, 1, 1, ahead))
                    {
                        yield return QuadStagedWays + 16 * kind + at;
                    }

                    continue;
                }

                int place = way % 16, splitAt = way < 16 ? 0 : (way - 16) / 16 + 1, split = splitAt == 0 ? 1 : GcnKernels.DescribedSplits[splitAt - 1];
                if (place < 4 && GcnKernels.DescribedRowsAheadOffered(plan, 1, split, ahead))
                {
                    yield return StagedWays * kind + 16 * splitAt + place;
                }
            }
        }
    }

    // List `kind`'s lanes whose kernels load here at `laneClass` (`candidates`: the plain product's lanes, a group's or
    // the pass's candidates, the experts' ways), filtered once (a kernel that does not load stays refused).
    private int[] RunnableOf(DescribedState state, HipTypePlan plan, int kind, int laneClass, int[] candidates)
    {
        if (Listed(state, kind, laneClass) is { } known)
        {
            return known;
        }

        var list = new List<int>(candidates.Length);
        foreach (int c in candidates)
        {
            int slot = kind switch
            {
                ListRunnable => c,
                < ListGatedRunnable => c == Split ? -1 : GroupSlot(c - 1, 2 + kind - ListManyRunnable, -1),
                < ListAddNormRunnable => c == Split ? -1 : GroupSlot(c - 1, 2, kind - ListGatedRunnable),
                ListAddNormRunnable => c == Split ? -1 : FormSlot(DescribedAddNormFirst, SplitAddNorm, c - 1),
                _ => ExpertsSlot(c, kind - ListExpertsRunnable - 1),
            };
            if (slot < 0 || DescribedKernel(state, plan, slot) is not null && (!IsDigitsLane(slot) || DescribedKernel(state, plan, DescribedXDigitsKernel) is not null))
            {
                list.Add(c);                                               // (a digits lane: its x digits kernel loads too)
            }
        }

        return Kept(state, kind, laneClass, [.. list]);
    }

    /// <summary>
    /// Tests: how many of a product's lanes at <paramref name="m"/> rows over rows of <paramref name="units"/> patterns
    /// (DescribedLanes') issue a round's loads at once and how many a block ahead, and how many of a group's candidates do
    /// (the groups of 2 and 3 weights' and the gate/up pair's).
    /// </summary>
    internal static (int Round, int Block, int GroupRound, int GroupBlock) StagedLanesForTests(HipTypePlan plan, int m, int units)
    {
        int[] lanes = DescribedLanes(plan, m, units), group = GroupCandidates(new DescribedState(), plan, m, units, staged: true);
        static int Kind(int lane) => (lane - DescribedStagedFirst) / (StagedWays * SplitForms) + 1;
        return (lanes.Count(l => IsStagedLane(l) && Kind(l) == StagedRound), lanes.Count(l => IsStagedLane(l) && Kind(l) == StagedBlock),
            group.Count(c => c != Split && (c - 1) / StagedWays == StagedRound), group.Count(c => c != Split && (c - 1) / StagedWays == StagedBlock));
    }

    /// <summary>
    /// Tests: the lists a product's choice reads, kept in a plan's state made here, against the lists made afresh at each m
    /// of <paramref name="rows"/> and each row of <paramref name="units"/> patterns, then the bytes <paramref name="calls"/>
    /// rounds of reading them all again allocate on this thread (none where nothing is made again: the least of up to three
    /// batches of them, each batch's bytes named where one allocated); the first list that differs, or null.
    /// </summary>
    internal static (string? Difference, long Bytes) DescribedListsForTests(HipTypePlan plan, int[] rows, int[] units, int calls)
    {
        var state = new DescribedState();
        foreach (int u in units)
        {
            foreach (int m in rows)
            {
                int[] lanes = DescribedLanes(plan, m, u), few = DescribedLanes(plan, Math.Min(m, 8), u);
                int[] ways = [.. few.Where(lane => !IsTileLane(lane) && !IsDigitsLane(lane) && !IsStagedLane(lane)).Select(Way)], group = [Split, .. ways.Select(way => 1 + way)];
                int[] staged = [.. group, .. StagedWaysOf(plan, m, ways).Select(way => 1 + way)];
                if (!LanesOf(state, plan, m, u).AsSpan().SequenceEqual(lanes) || !FormWays(state, plan, m, u).AsSpan().SequenceEqual(ways)
                    || m <= 8 && (!GroupCandidates(state, plan, m, u).AsSpan().SequenceEqual(group) || !GroupCandidates(state, plan, m, u, staged: true).AsSpan().SequenceEqual(staged)))
                {
                    return (string.Create(CultureInfo.InvariantCulture, $"{m} rows over {u} patterns: lanes {string.Join(",", LanesOf(state, plan, m, u))} kept, {string.Join(",", lanes)} made"), 0);
                }
            }
        }

        // The rounds in batches, the least a batch allocated kept (none allocates: done at the first). A read that allocates
        // does so in every round of every batch; the runtime's own work on this thread now and then (none of the reads') can
        // fall in one batch's rounds, not in all three. Each batch's bytes and the first round that allocated are named.
        long least = long.MaxValue;
        var batches = new List<string>(3);
        for (int batch = 0; batch < 3 && least != 0; batch++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread(), last = before;
            int first = -1;
            for (int call = 0; call < calls; call++)
            {
                foreach (int u in units)
                {
                    foreach (int m in rows)
                    {
                        _ = LanesOf(state, plan, m, u).Length + FormWays(state, plan, m, u).Length
                            + (m <= 8 ? GroupCandidates(state, plan, m, u).Length + GroupCandidates(state, plan, m, u, staged: true).Length : 0);
                    }
                }

                long now = GC.GetAllocatedBytesForCurrentThread();
                first = first < 0 && now != last ? call : first;
                last = now;
            }

            least = Math.Min(least, last - before);
            if (last != before)
            {
                batches.Add(string.Create(CultureInfo.InvariantCulture, $"batch {batch + 1}: {last - before} bytes, first in round {first} of {calls}"));
            }
        }

        return (batches.Count > 0 ? string.Join("; ", batches) : null, least == long.MaxValue ? 0 : least);
    }

    // The slot of a form's kernel at way `way`: below 16 its own slots' (`single` its place 0's), from QuadStagedWays the
    // form's quads slots with the loads issued ahead (a kind's SplitForms forms in turn), from QuadWays the form's quads
    // slots', below StagedWays the form's split slots', else its staged slots' (a kind's SplitForms forms in turn).
    private static int FormSlot(int single, int form, int way) => way < 16 ? single + way
        : way >= QuadStagedWays ? DescribedQuadStagedFirst + 16 * (((way - QuadStagedWays) / 16 - 1) * SplitForms + form) + way % 16
        : way >= QuadWays ? DescribedQuadFirst + 16 * form + way - QuadWays
        : way < StagedWays ? DescribedSplitFirst + FormSplitSlots * form + way - 16
        : DescribedStagedFirst + StagedWays * ((way / StagedWays - 1) * SplitForms + form) + way % StagedWays;

    // A staged slot's kernel (a few-row form with its loads issued ahead; `rows`, `lanes`: its place's): the plain kernel, the
    // groups of 2 and 3 weights and the gate/up pair's (the forms StagedWaysOf is asked for).
    private static GcnKernelSource StagedSource(HipTypePlan plan, int lane, int rows, int lanes)
    {
        int at = lane - DescribedStagedFirst, kind = at / (StagedWays * SplitForms), form = at / StagedWays % SplitForms, splitAt = at % StagedWays / 16;
        int split = splitAt == 0 ? 1 : GcnKernels.DescribedSplits[splitAt - 1], ahead = kind == 0 ? GcnKernels.RowsAheadRound : GcnKernels.RowsAheadBlock;
        return form switch
        {
            SplitPlain => GcnKernels.DescribedRowsKernel(plan, rows, lanes, split, ahead),
            < SplitGated => GcnKernels.DescribedManyKernel(plan, rows, lanes, 2 + form - SplitMany, split, ahead),
            < SplitAddNorm => GcnKernels.DescribedGatedKernel(plan, rows, lanes, form - SplitGated, split, ahead),
            _ => throw new ArgumentException($"No few-row form {form} with its loads issued ahead."),
        };
    }

    // A split slot's kernel (`rows`, `lanes`: its place's).
    private static GcnKernelSource SplitSource(HipTypePlan plan, int lane, int rows, int lanes)
    {
        int at = lane - DescribedSplitFirst, form = at / FormSplitSlots, split = GcnKernels.DescribedSplits[at % FormSplitSlots / 16];
        return form switch
        {
            SplitPlain => GcnKernels.DescribedRowsKernel(plan, rows, lanes, split),
            < SplitGated => GcnKernels.DescribedManyKernel(plan, rows, lanes, 2 + form - SplitMany, split),
            < SplitAddNorm => GcnKernels.DescribedGatedKernel(plan, rows, lanes, form - SplitGated, split),
            SplitAddNorm => GcnKernels.DescribedAddNormKernel(plan, rows, lanes, split: split),
            SplitExperts => GcnKernels.DescribedExpertsKernel(plan, rows, lanes, -1, split),
            _ => GcnKernels.DescribedExpertsKernel(plan, rows, lanes, form - SplitExpertsGated, split),
        };
    }

    // A group's lanes: each product by its own measured lane (Split), or 1 + a way of the grouped kernel (FormWays).
    private const int Split = 0;

    // Every plan's state on this backend, at its plan's number (null until this backend uses it).
    private DescribedState?[] _described = [];
    private readonly Lock _describedGate = new();

    // What this backend keeps of a type's plan: its table buffer, its kernels as loaded (or why each is not), its rate, its
    // refusal (a plan of fewer units a pattern refused with the description's own: `main`, that plan's state).
    private sealed class DescribedState(DescribedState? main = null)
    {
        public readonly Lock Gate = new();

        // Whether the digits lane is among the plan's candidates on this backend (its processor has the dot products, the
        // plan reads so, IDRAK_HIP_HIDE leaves it): set when the state is made.
        public bool Digits { get; init; }
        public readonly GcnFunction?[] Kernels = new GcnFunction?[DescribedKernelSlots];
        public readonly string?[] Refused = new string?[DescribedKernelSlots];
        public Storage? Tables;
        public double? Rate;

        // The residual and norm pass's kernels over a gain kept as a per-element type: the gain type's plan's number, the
        // pass's way (FormWays'), the kernel (null where it did not assemble or load), walked in order.
        public readonly List<(int Gain, int Way, GcnFunction? Function)> GainKernels = [];

        // The lists a product's choice reads on every call, each made once a lane class (ListLanes and on, at kind ·
        // LaneClasses + class), and the residual and norm pass's lanes over a gain kept as a type: the gain type's plan's
        // number, the class, the lanes (walked in order under Gate).
        public readonly int[]?[] Lists = new int[]?[ListKinds * LaneClasses];
        public readonly List<(int Gain, int Class, int[] Lanes)> GainLanes = [];
        private bool _typeRefused;

        public bool TypeRefused
        {
            get => Volatile.Read(ref _typeRefused) || main is { TypeRefused: true };
            set => Volatile.Write(ref _typeRefused, value);
        }
    }

    // This backend's state of `plan`, made the first time (a plan of fewer units a pattern's after its description's own).
    private DescribedState Described(HipTypePlan plan)
    {
        var made = Volatile.Read(ref _described);
        if (plan.Number < made.Length && Volatile.Read(ref made[plan.Number]) is { } known)
        {
            return known;                                                  // made: read without the lock on every product
        }

        var main = ReferenceEquals(plan.Main, plan) ? null : Described(plan.Main);
        lock (_describedGate)
        {
            // Published whole for the reads above, outside the lock: the grown array once its states are copied in, a state
            // once it is made.
            if (plan.Number >= _described.Length)
            {
                var grown = _described;
                Array.Resize(ref grown, Math.Max(plan.Number + 1, 2 * _described.Length));
                Volatile.Write(ref _described, grown);
            }

            if (_described[plan.Number] is { } state)
            {
                return state;
            }

            var fresh = new DescribedState(main) { Digits = plan.DigitsReadable && !DigitsHidden && HasDots };
            Volatile.Write(ref _described[plan.Number], fresh);
            return fresh;
        }
    }

    /// <summary>Whether this device's own stored product reads <paramref name="description"/> where it lives (its described lane).</summary>
    public override bool Reads(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        var plan = HipTypePlan.Of(description);
        return plan.Readable && KernelSet is not null && !Described(plan).TypeRefused;
    }

    /// <summary>The rate this device reads the type at, kept in this backend's state of the type.</summary>
    public override double ReadRate(TypeDescription description, Func<double> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        var state = Described(HipTypePlan.Of(description));
        return state.Rate ??= measure();
    }

    /// <summary>This device no longer reads <paramref name="description"/> (its proof refused it): its products go through the host.</summary>
    public override bool RefuseType(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        var plan = HipTypePlan.Of(description);
        if (!plan.Readable)
        {
            return false;
        }

        Described(plan).TypeRefused = true;
        return true;
    }

    [ReadsStored(nameof(weight))]
    public override void StoredMatMulKernel(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (DescribedProduct(-1, x, weight, y, m, n, k) is null)
        {
            base.StoredMatMulKernel(x, weight, y, m, n, k);
        }
    }

    /// <summary>The lanes of the stored product of <paramref name="description"/> at m rows and k (0 where the device does not take it).</summary>
    public override int StoredProductWays(TypeDescription description, int m, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        return Reads(description) && m > 0 && HipTypePlan.Of(description).For(k) is { Readable: true } plan ? LanesOf(Described(plan), plan, m, k / plan.PatternValues).Length : 0;
    }

    /// <summary>Runs lane <paramref name="way"/> of the stored product; its kernel's name, or null where it does not run.</summary>
    public override string? StoredProductWay(int way, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        return way < 0 ? null : DescribedProduct(way, x, weight, y, m, n, k);
    }

    /// <summary>A digits lane takes x as int8 digits a block of 32 (the type's plan's XDigits of them); every other lane x exact (float32).</summary>
    public override XRounding? StoredProductRounding(int way, TypeDescription description, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        if (!Reads(description))
        {
            return null;
        }

        return m > 0 && HipTypePlan.Of(description).For(k) is { Readable: true } plan && LanesOf(Described(plan), plan, m, k / plan.PatternValues) is var lanes
               && (uint)way < (uint)lanes.Length && IsDigitsLane(lanes[way])
            ? new XRounding(XForm.Int8Blocks, plan.XDigits)
            : XRounding.Exact;
    }

    // The lanes of a product of m rows over rows of `units` patterns, the formula's first: few rows, the launch of the
    // fewest rows that hold m with each number of lanes a row (the formula's: the most whose lanes the patterns fill, at
    // least 8); more, the tile (where its patterns fit its steps and a row is whole steps) and the few-row kernel of 8 rows
    // with each number of lanes; then, for a plan (not a group's lanes), those few-row launches whose row's lanes share
    // each pattern among 4, 8 or 16 of them where its patterns lie so (GcnKernels.DescribedSplitOffered), a lane a
    // pattern's kept beside them for the measurement to choose.
    // `digits`: the digits lane is a candidate (DescribedState.Digits): for few rows, its launch of the fewest rows that hold
    // m with each number of lanes, after the others.
    private static int[] DescribedLanes(HipTypePlan? plan, int m, int units, bool digits = false)
    {
        var lanes = GcnKernels.DescribedLanes;
        int formula = 0;
        for (int l = 0; l < lanes.Length; l++)
        {
            formula = lanes[l] <= units ? l : formula;
        }

        var rows = GcnKernels.DescribedRows;
        int r = rows.Length - 1;
        for (int i = rows.Length - 1; i >= 0; i--)
        {
            r = rows[i] >= m ? i : r;
        }

        var list = new List<int>(4 * lanes.Length + 1);
        if (m > rows[^1] && plan is not null && GcnKernels.DescribedTiles(plan) && (long)units * plan.PatternValues % GcnKernels.DescribedDepth == 0)
        {
            list.Add(DescribedTileLane);
            if (!TilePipedHidden && !plan.Periodic)
            {
                list.Add(DescribedTilePipedLane);                          // its loads pipelined, its sums the tile's: the tuner's to choose
            }

            if (!TilePiped2Hidden && !plan.Periodic)
            {
                list.Add(DescribedTilePiped2Lane);                         // the same, its LDS read two k a batch (fewer registers)
            }

            if (!TileWideHidden && !plan.Periodic)
            {
                list.Add(DescribedTileWideLane);                           // 8 x 8 outputs a work-item: half the LDS reads a product (HipBackend.TileWide.cs)
            }

            if (!TileWide4Hidden && !plan.Periodic)
            {
                list.Add(DescribedTileWide4Lane);                          // 8 x 4: fewer registers, more waves
            }

            if (!TileLateHidden && GcnKernels.DescribedTileWideLates(plan))
            {
                // Each wide form with W decoded after the step's products (its loads in flight under them): the same bits.
                if (!TileWideHidden)
                {
                    list.Add(DescribedTileWideLateLane);
                }

                if (!TileWide4Hidden)
                {
                    list.Add(DescribedTileWide4LateLane);
                }
            }
        }

        list.Add(4 * r + formula);
        for (int l = 0; l < lanes.Length; l++)
        {
            if (l != formula)
            {
                list.Add(4 * r + l);
            }
        }

        var splits = GcnKernels.DescribedSplits;
        for (int s = 0; plan is not null && s < splits.Length; s++)
        {
            for (int l = 0; l < lanes.Length; l++)
            {
                if (GcnKernels.DescribedSplitOffered(plan, lanes[l], splits[s]))
                {
                    list.Add(FormSlot(0, SplitPlain, 16 + 16 * s + 4 * r + l));
                }
            }
        }

        for (int l = 0; QuadsOffered(plan) && l < lanes.Length; l++)
        {
            list.Add(FormSlot(0, SplitPlain, QuadWays + 4 * r + l));      // a periodic plan's fields 16 bytes at a time (HipBackend.RowsQuads.cs)
        }

        // One row of x (a decoding step): each of those few-row lanes with its loads issued ahead too (the round's at once,
        // a block ahead), the same bits: the tuner's to choose.
        if (plan is not null && m == 1)
        {
            int[] ways = [.. list.Where(lane => !IsTileLane(lane)).Select(Way)];
            foreach (int way in StagedWaysOf(plan, m, ways))
            {
                list.Add(FormSlot(0, SplitPlain, way));
            }
        }

        for (int l = 0; digits && plan is { DigitsReadable: true } && m <= rows[^1] && l < lanes.Length; l++)
        {
            list.Add(DescribedDigitsFirst + 4 * r + l);
        }

        return [.. list];
    }

    // The stored product by lane `way` (−1: the shape's measured lane); the lane's kernel name, or null where this device
    // does not take it (the caller's host product then).
    private string? DescribedProduct(int way, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (!weight.Typed || weight.Description is not { } description || m <= 0 || n <= 0 || k <= 0)
        {
            return null;
        }

        var plan = HipTypePlan.Of(description).For(k);
        if (plan is not { Readable: true } || KernelSet is null)
        {
            return null;
        }

        var state = Described(plan);
        long units = k / plan.PatternValues, rowBytes = plan.RowBytes(k);
        if (state.TypeRefused || rowBytes * n > 4L * weight.Length || rowBytes * n > uint.MaxValue || 4L * m * k > uint.MaxValue || 4L * m * n > uint.MaxValue
            || x.Length < (long)m * k || y.Length < (long)m * n)
        {
            return null;
        }

        int[] lanes = LanesOf(state, plan, m, (int)units);
        if (way >= lanes.Length)
        {
            return null;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        if (way >= 0)
        {
            return RunDescribed(state, plan, lanes[way], x, weight, y, m, n, k, (int)units, (int)rowBytes);
        }

        var key = ProductKey(plan, m, n, k);
        int[] runnable = RunnableOf(state, plan, ListRunnable, LaneClass(plan, m, (int)units), lanes);
        if (runnable.Length == 0)
        {
            return null;
        }

        double widen = RowsLending(LastCache, m, n, rowBytes);
        if (!TryChosen(key, runnable, 0, out int chosen, widen))
        {
            chosen = MeasureDescribed(key, runnable, state, plan, x, weight, y, m, n, k, (int)units, (int)rowBytes, widen);
        }

        return RunDescribed(state, plan, chosen, x, weight, y, m, n, k, (int)units, (int)rowBytes)
               ?? RunDescribed(state, plan, runnable[0], x, weight, y, m, n, k, (int)units, (int)rowBytes);
    }

    // The stored product's lane measured at `key` (Tune's), apart from DescribedProduct so that its calls make no closure:
    // a very large weight on a slice of its rows (MeasuredRows: each run the launch over W's first rows, writing y's first
    // m · rows floats, which the caller's run writes again), the choice the whole product's (its key holds n).
    private int MeasureDescribed(TuneKey key, int[] runnable, DescribedState state, HipTypePlan plan, Storage x, Storage weight, Storage y, int m, int n, int k, int units,
        int rowBytes, double widen)
    {
        int rows = MeasuredRows(LastCache, n, rowBytes);
        return Tune(key, runnable, 0, lane => RunDescribed(state, plan, lane, x, weight, y, m, rows, k, units, rowBytes), inPass: true, widen, rows: m,
            cold: m > GcnKernels.DescribedRows[^1]);                       // a prompt's: each run alone after a read of twice the L2
    }

    // A product whose weight reaches past SliceCaches times the device's last cache (its L2, as the device reports it) is
    // measured on a slice of it (CUDA's MeasuredSlice): its weight's first rows, whole SliceGrain rows at a time, at least
    // that many bytes. Every run still reads its weight from memory as the real call does (more than the cache holds, as
    // the whole weight is). The head of a large vocabulary measured whole cost a cold start far more than its own runs.
    private const int SliceCaches = 4, SliceGrain = 256;

    // A stored product whose measurement costs more than the work it tunes (CUDA's RowsLending): one of more than 8 rows
    // whose weight reaches past SliceCaches times the device's last cache, which every run streams from memory. Its rows
    // classes nobody measured take the nearest measured class's choice within RowsLendWidening times ComputeResources.
    // TuningNeighbourOctaves (HipTuningTable.TryKnown: lent; 0 there: every class measured); the classes measured keep the
    // tie rule. 0 for every other.
    private const double RowsLendWidening = 4;

    // The device's last cache (its L2) as the slice and the lending reckon with it; 0 where it reports none.
    private long LastCache => Math.Max(0, DeviceLimits.L2CacheBytes);

    /// <summary>
    /// The rows of W (n rows of <paramref name="rowBytes"/>) a measurement of the stored product runs on: n, or the first
    /// SliceCaches times <paramref name="cache"/> bytes of them in whole SliceGrain rows where that is fewer.
    /// </summary>
    internal static int MeasuredRows(long cache, int n, long rowBytes)
    {
        if (cache <= 0 || rowBytes <= 0 || n <= SliceGrain)
        {
            return n;
        }

        long rows = (SliceCaches * cache + rowBytes - 1) / rowBytes;
        rows = (rows + SliceGrain - 1) / SliceGrain * SliceGrain;
        return rows < n ? (int)rows : n;
    }

    /// <summary>
    /// How many times the neighbour reach a stored product's rows classes are lent over (RowsLendWidening for one of more
    /// than 8 rows whose weight, n rows of <paramref name="rowBytes"/>, reaches past SliceCaches times <paramref name="cache"/>;
    /// else 0).
    /// </summary>
    internal static double RowsLending(long cache, int m, int n, long rowBytes) =>
        m > GcnKernels.DescribedRows[^1] && cache > 0 && n * rowBytes > SliceCaches * cache ? RowsLendWidening : 0;

    // Lane `lane` of the stored product, launched; its kernel's name, or null where it does not run here (its kernel not
    // loaded, a grid past the device's).
    private string? RunDescribed(DescribedState state, HipTypePlan plan, int lane, Storage x, Storage weight, Storage y, int m, int n, int k, int units, int rowBytes)
    {
        if (DescribedKernel(state, plan, lane) is not { } function || DescribedTables(state, plan) is not { } tables)
        {
            return null;
        }

        if (IsDigitsLane(lane))
        {
            return RunDigits(state, plan, lane, function, tables, x, weight, y, m, n, k, units, rowBytes);
        }

        long blocksX, blocksY;
        if (IsTileLane(lane))
        {
            var (across, down) = TileBlock(lane);
            (blocksX, blocksY) = ((n + across - 1) / across, (m + down - 1) / down);
        }
        else
        {
            int place = RowsPlace(lane), rows = GcnKernels.DescribedRows[place / 4], perBlock = GcnKernels.DescribedRowsPerBlock(GcnKernels.DescribedLanes[place % 4]);
            (blocksX, blocksY) = ((n + perBlock - 1) / perBlock, (m + rows - 1) / rows);
        }

        if (blocksX > DeviceLimits.MaxGridDimX || blocksY > DeviceLimits.MaxGridDimY)
        {
            return null;
        }

        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {m}x{n}x{k}"), 2.0 * m * n * k);
        }

        LaunchKernel(function, (uint)blocksX, (uint)blocksY, P(x), P(weight), P(y), P(tables), U(m), U(n), U(k), U(units), U(rowBytes));
        return function.Name;
    }

    // The digits lane: x rounded to int8 digits by its x digits kernel into scratch blocks of this device (released once both
    // launches are queued: the pool hands them out again in stream order), then the lane's kernel over them; its kernel's
    // name, or null where it does not run here (the x digits kernel not loaded, a grid past the device's).
    private string? RunDigits(DescribedState state, HipTypePlan plan, int lane, GcnFunction function, Storage tables, Storage x, Storage weight, Storage y,
        int m, int n, int k, int units, int rowBytes)
    {
        int place = lane - DescribedDigitsFirst, rows = GcnKernels.DescribedRows[place / 4], perBlock = GcnKernels.DescribedRowsPerBlock(GcnKernels.DescribedLanes[place % 4]);
        long blocksX = (n + perBlock - 1) / perBlock, blocksY = (m + rows - 1) / rows, digitWords = (long)plan.XDigits * m * k / 4;
        int chunk = plan.Mins.Length > 0 ? plan.DigitsChunk : 0;
        if (DescribedKernel(state, plan, DescribedXDigitsKernel) is not { } rounding || blocksX > DeviceLimits.MaxGridDimX || blocksY > DeviceLimits.MaxGridDimY
            || digitWords > int.MaxValue || k % 32 != 0)
        {
            return null;
        }

        var digits = Allocate((int)digitWords, zeroed: false);
        var scales = Allocate(m * (k / 32), zeroed: false);
        var sums = Allocate(chunk > 0 ? m * (k / chunk) : 1, zeroed: false);
        try
        {
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{rounding.Name} {m}x{k}"), 0);
            }

            LaunchKernel(rounding, (uint)Math.Min(m, DeviceLimits.MaxGridDimX), 1, P(x), P(digits), P(scales), P(sums), U(m), U(k));
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {m}x{n}x{k}"), 2.0 * m * n * k);
            }

            LaunchKernel(function, (uint)blocksX, (uint)blocksY, P(digits), P(scales), P(sums), P(weight), P(y), P(tables), U(m), U(n), U(k), U(units), U(rowBytes));
            return function.Name;
        }
        finally
        {
            digits.Release();
            scales.Release();
            sums.Release();
        }
    }

    // Lane `lane`'s kernel of the type, written, assembled and loaded the first time; null where it is not (why kept).
    private GcnFunction? DescribedKernel(DescribedState state, HipTypePlan plan, int lane)
    {
        if (Volatile.Read(ref state.Kernels[lane]) is { } known)
        {
            return known;
        }

        lock (state.Gate)
        {
            if (state.Kernels[lane] is not null || state.Refused[lane] is not null)
            {
                return state.Kernels[lane];
            }

            try
            {
                int place = lane is DescribedXDigitsKernel or DescribedTilePipedLane or DescribedTilePiped2Lane or DescribedTileWideLane or DescribedTileWide4Lane
                    or DescribedTileWideLateLane or DescribedTileWide4LateLane ? 0 : lane >= DescribedSplitFirst ? RowsPlace(lane) : lane >= DescribedGradientFirst ? 4 * (lane - DescribedGradientFirst) : lane >= DescribedExpertsGatedFirst ? (lane - DescribedExpertsGatedFirst) % 16 : lane >= DescribedExpertsFirst ? lane - DescribedExpertsFirst
                    : lane >= DescribedAddNormFirst ? lane - DescribedAddNormFirst : lane >= DescribedGatedFirst ? (lane - DescribedGatedFirst) % 16
                    : lane >= DescribedManyFirst ? (lane - DescribedManyFirst) % 16 : lane;
                int rows = GcnKernels.DescribedRows[place / 4 % 4], lanes = GcnKernels.DescribedLanes[place % 4];
                var source = lane switch
                {
                    DescribedTileLane => GcnKernels.DescribedTileKernel(plan),
                    DescribedGatherKernel => GcnKernels.DescribedGatherKernel(plan),
                    DescribedXDigitsKernel => GcnKernels.XDigitsKernel(plan.XDigits, plan.Mins.Length > 0 ? plan.DigitsChunk : 0),
                    DescribedTilePipedLane => GcnKernels.DescribedTilePipedKernel(plan),
                    DescribedTilePiped2Lane => GcnKernels.DescribedTilePipedKernel(plan, GcnKernels.TilePiped2Reads),
                    DescribedTileWideLane => GcnKernels.DescribedTileWideKernel(plan),
                    DescribedTileWide4Lane => GcnKernels.DescribedTileWideKernel(plan, narrow: true),
                    DescribedTileWideLateLane => GcnKernels.DescribedTileWideKernel(plan, late: true),
                    DescribedTileWide4LateLane => GcnKernels.DescribedTileWideKernel(plan, narrow: true, late: true),
                    >= DescribedQuadStagedFirst => QuadStagedSource(plan, lane, rows, lanes),
                    >= DescribedQuadFirst => QuadSource(plan, lane, rows, lanes),
                    >= DescribedStagedFirst => StagedSource(plan, lane, rows, lanes),
                    >= DescribedDigitsFirst => GcnKernels.DescribedDigitsKernel(plan, rows, lanes),
                    >= DescribedSplitFirst => SplitSource(plan, lane, rows, lanes),
                    >= DescribedGradientFirst => GcnKernels.DescribedGradientKernel(plan, rows),
                    >= DescribedExpertsGatedFirst => GcnKernels.DescribedExpertsKernel(plan, rows, lanes, (lane - DescribedExpertsGatedFirst) / 16),
                    >= DescribedExpertsFirst => GcnKernels.DescribedExpertsKernel(plan, rows, lanes, -1),
                    >= DescribedAddNormFirst => GcnKernels.DescribedAddNormKernel(plan, rows, lanes),
                    >= DescribedGatedFirst => GcnKernels.DescribedGatedKernel(plan, rows, lanes, (lane - DescribedGatedFirst) / 16),
                    >= DescribedManyFirst => GcnKernels.DescribedManyKernel(plan, rows, lanes, 2 + (lane - DescribedManyFirst) / 16),
                    _ => GcnKernels.DescribedRowsKernel(plan, rows, lanes),
                };
                var isa = GcnIsaVersion.Parse(DeviceLimits.Architecture);
                var loaded = LoadGcn(target =>
                {
                    using var asm = new GcnAssembler(target, isa);
                    return asm.AssembleKernel(source.Text);
                });
                Volatile.Write(ref state.Kernels[lane], loaded);           // published whole for the read above, outside the lock
                return loaded;
            }
            catch (Exception e) when (e is HipException or GcnSyntaxException or GcnAllocationException or ArgumentException or NotSupportedException or FormatException)
            {
                state.Refused[lane] = e.Message;
                ReportKernelsFailed(string.Create(CultureInfo.InvariantCulture, $"the described lane's kernel {lane} of a stored type: {e.Message}"));
                return null;
            }
        }
    }

    // ------------------------------------------------------------------ the input's gradient through a stored weight

    /// <summary>
    /// dx [m, k] += dy [m, n] · W for a weight kept as stored, read by its description in registers (the described
    /// gradient: a lane a chunk of a pattern of W's columns, W's rows in order, one fused multiply-add a term, as the
    /// CPU's); the host's where this device does not take it (a type the plan does not read, a row it does not hold, the
    /// kernels' offsets or the device's grid).
    /// </summary>
    [ReadsStored(nameof(weight))]
    public override void StoredGradientKernel(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (!DescribedGradient(dy, weight, dx, m, n, k))
        {
            base.StoredGradientKernel(dy, weight, dx, m, n, k);
        }
    }

    /// <summary>Whether the described gradient takes W at m × n × k (<see cref="GradientLaunch"/>): a type the plan reads, rows it holds, within the kernels' offsets and the device's grid.</summary>
    public override bool StoredGradientTakes(Storage weight, int m, int n, int k) => m > 0 && n > 0 && k > 0 && GradientLaunch(weight, m, n, k) is not null;

    private bool DescribedGradient(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (m <= 0 || n <= 0 || k <= 0)
        {
            return true;
        }

        if (dy.Length < (long)m * n || dx.Length < (long)m * k || GradientLaunch(weight, m, n, k) is not var (function, tables, blocksX, blocksY, blocksZ, units, rowBytes))
        {
            return false;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {m}x{n}x{k}"), 2.0 * m * n * k);
        }

        LaunchPacked(function, blocksX, blocksY, blocksZ, [P(dy), P(weight), P(dx), P(tables), U(m), U(n), U(k), U(units), U(rowBytes)]);
        return true;
    }

    // The described gradient's kernel, tables and grid for W at m × n × k (m, n, k positive): null where this device does not
    // take it (a type the plan does not read, a row it does not hold, the kernels' offsets or the device's grid).
    private (GcnFunction Function, Storage Tables, uint BlocksX, uint BlocksY, uint BlocksZ, int Units, int RowBytes)? GradientLaunch(Storage weight, int m, int n, int k)
    {
        if (!weight.Typed || weight.Description is not { } description || 4L * m * Math.Max(n, k) > uint.MaxValue)
        {
            return null;
        }

        var plan = HipTypePlan.Of(description).For(k);
        if (plan is not { Readable: true } || KernelSet is null)
        {
            return null;
        }

        var state = Described(plan);
        long rowBytes = plan.RowBytes(k), units = k / plan.PatternValues;
        var rowsOf = GcnKernels.DescribedRows;
        int r = rowsOf.Length - 1;
        for (int i = rowsOf.Length - 1; i >= 0; i--)
        {
            r = rowsOf[i] >= m ? i : r;
        }

        int rows = rowsOf[r];
        long blocksX = (units + GcnKernels.DescribedGradientLanes - 1) / GcnKernels.DescribedGradientLanes, blocksY = plan.PatternValues / GcnKernels.DescribedGradientChunk(plan),
            blocksZ = (m + rows - 1) / rows;
        if (state.TypeRefused || rowBytes * n > 4L * weight.Length || rowBytes * n > uint.MaxValue || blocksX > DeviceLimits.MaxGridDimX
            || blocksY > DeviceLimits.MaxGridDimY || blocksZ > DeviceLimits.MaxGridDimZ || DescribedKernel(state, plan, DescribedGradientFirst + r) is not { } function
            || DescribedTables(state, plan) is not { } tables)
        {
            return null;
        }

        return (function, tables, (uint)blocksX, (uint)blocksY, (uint)blocksZ, (int)units, (int)rowBytes);
    }

    // ------------------------------------------------------------------ a mixture's experts kept as stored

    [ReadsStored(nameof(offsets))]
    public override void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<Storage> experts, Storage y, int rows, int most, int k, int n)
    {
        if (!DescribedExperts(x, offsets, experts, [], y, rows, most, k, n, -1))
        {
            base.ExpertStoredMatMulKernel(x, offsets, experts, y, rows, most, k, n);
        }
    }

    [ReadsStored(nameof(offsets))]
    public override void ExpertStoredGatedPairKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Gate, Storage Up)> experts, Storage hidden,
        int rows, int most, int k, int n, int activation)
    {
        if (activation is < 0 or > 3 || !DescribedExperts(x, offsets, [], experts, hidden, rows, most, k, n, activation))
        {
            base.ExpertStoredGatedPairKernel(x, offsets, experts, hidden, rows, most, k, n, activation);
        }
    }

    // What the stored experts' launches read besides their weights (DescribedExperts').
    private readonly record struct ExpertsCall(Storage X, Storage Offsets, Storage Y, Storage Tables, int Rows, int Most, int K, int N, int Units, int Bytes, int Activation);

    // The stored experts' products (activation −1: `single`'s weights) or gate/up pairs (`pairs`) over rows grouped by
    // expert: the launches of up to ExpertsPerLaunch experts (grid z; grid y each expert's groups of rows), each expert's
    // rows `most` at most, by the way measured once a shape (FormWays: the rows a launch takes the fewest that hold `most`,
    // up to 8; each number of lanes a row; the patterns shared), the tie rule; false where this device does not take them
    // (the host's then): one readable type for every weight, int32 offsets, the kernels' offsets.
    private bool DescribedExperts(Storage x, Storage offsets, ReadOnlySpan<Storage> single, ReadOnlySpan<(Storage Gate, Storage Up)> pairs, Storage y, int rows,
        int most, int k, int n, int activation)
    {
        int count = activation >= 0 ? pairs.Length : single.Length;
        if (rows <= 0 || n <= 0 || count == 0)
        {
            return rows <= 0 || n <= 0;
        }

        var first = activation >= 0 ? pairs[0].Gate : single[0];
        if (k <= 0 || most <= 0 || !IndexWords(offsets) || offsets.ElementCount < count + 1 || !first.Typed || first.Description is not { } description
            || x.Length < (long)rows * k || y.Length < (long)rows * n || 4L * rows * Math.Max(k, n) > uint.MaxValue)
        {
            return false;
        }

        var plan = HipTypePlan.Of(description).For(k);
        if (plan is not { Readable: true } || KernelSet is null)
        {
            return false;
        }

        long bytes = plan.RowBytes(k);
        for (int e = 0; e < count; e++)
        {
            if (!ExpertHeld(activation >= 0 ? pairs[e].Gate : single[e], description, bytes, n) || activation >= 0 && !ExpertHeld(pairs[e].Up, description, bytes, n))
            {
                return false;
            }
        }

        var state = Described(plan);
        int units = k / plan.PatternValues;
        int[] runnable = RunnableOf(state, plan, ListExpertsRunnable + activation + 1, LaneClass(plan, Math.Min(most, 8), units), FormWays(state, plan, most, units));
        if (state.TypeRefused || runnable.Length == 0 || DescribedTables(state, plan) is not { } tables)
        {
            return false;
        }

        var call = new ExpertsCall(x, offsets, y, tables, rows, most, k, n, units, (int)bytes, activation);
        var key = new TuneKey(TuneOp.ProductRoute, 7400 + activation + 1, TuneSizes.Class(rows), n, k, Math.Min(most, 8), count, plan.KeyNumber);
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        if (!TryChosen(key, runnable, 0, out int chosen))
        {
            chosen = MeasureExperts(key, runnable, state, plan, call, single.ToArray(), pairs.ToArray());
        }

        return RunExperts(chosen, state, plan, call, single, pairs) || RunExperts(runnable[0], state, plan, call, single, pairs);
    }

    // Whether an expert's weight is kept as `description`, its n rows of `bytes` within the kernels' offsets.
    private static bool ExpertHeld(Storage weight, TypeDescription description, long bytes, int n) =>
        weight.Typed && description.Equals(weight.Description) && bytes * n <= 4L * weight.Length && bytes * n <= uint.MaxValue;

    // The experts' way measured at `key` (Tune's), apart from DescribedExperts so that its calls make no closure.
    private int MeasureExperts(TuneKey key, int[] runnable, DescribedState state, HipTypePlan plan, ExpertsCall call, Storage[] single, (Storage Gate, Storage Up)[] pairs) =>
        Tune(key, runnable, 0, way => RunExperts(way, state, plan, call, single, pairs), inPass: true, rows: call.Rows);

    // The experts' launches by way `way` (FormWays'); false where a grid passes the device's.
    private bool RunExperts(int way, DescribedState state, HipTypePlan plan, in ExpertsCall c, ReadOnlySpan<Storage> single, ReadOnlySpan<(Storage Gate, Storage Up)> pairs)
    {
        var function = DescribedKernel(state, plan, ExpertsSlot(way, c.Activation))!;
        int count = c.Activation >= 0 ? pairs.Length : single.Length;
        int place = way % 16, perBlock = GcnKernels.DescribedRowsPerBlock(GcnKernels.DescribedLanes[place % 4]), groupRows = GcnKernels.DescribedRows[place / 4];
        long blocks = (c.N + perBlock - 1) / perBlock, groups = (c.Most + groupRows - 1) / groupRows;
        if (blocks > DeviceLimits.MaxGridDimX || groups > DeviceLimits.MaxGridDimY || Math.Min(GcnKernels.ExpertsPerLaunch, count) > DeviceLimits.MaxGridDimZ)
        {
            return false;
        }

        int slots = c.Activation >= 0 ? 2 : 1;
        Span<ulong> values = stackalloc ulong[10 + slots * GcnKernels.ExpertsPerLaunch];
        for (int first = 0; first < count; first += GcnKernels.ExpertsPerLaunch)
        {
            int launched = Math.Min(GcnKernels.ExpertsPerLaunch, count - first);
            (values[0], values[1], values[2], values[3]) = (P(c.X), P(c.Offsets), P(c.Y), P(c.Tables));
            (values[4], values[5], values[6], values[7], values[8], values[9]) = (U(first), U(launched), U(c.K), U(c.N), U(c.Units), U(c.Bytes));
            for (int j = 0; j < GcnKernels.ExpertsPerLaunch; j++)
            {
                int e = first + Math.Min(j, launched - 1);
                if (slots == 2)
                {
                    (values[10 + 2 * j], values[11 + 2 * j]) = (P(pairs[e].Gate), P(pairs[e].Up));
                }
                else
                {
                    values[10 + j] = P(single[e]);
                }
            }

            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {c.Rows}x{c.N}x{c.K} ({launched} experts)"), 2.0 * slots * c.Rows * c.N * c.K);
            }

            LaunchPacked(function, (uint)blocks, (uint)groups, (uint)launched, values);
        }

        return true;
    }

    // The experts' kernel's slot at way `way` (activation −1: the products').
    private static int ExpertsSlot(int way, int activation) =>
        activation >= 0 ? FormSlot(DescribedExpertsGatedFirst + 16 * activation, SplitExpertsGated + activation, way) : FormSlot(DescribedExpertsFirst, SplitExperts, way);

    // ------------------------------------------------------------------ groups of products of one x (few rows)

    /// <summary>Whether this device groups stored weights' products of <paramref name="m"/> rows (its grouped kernels: up to 8 rows).</summary>
    public override bool StoredMatMulManyAvailable(int m) => m is >= 1 and <= 8 && KernelSet is not null;

    /// <summary>Tests: a few rows' group's split (each product by its own lane, x read as float32), not measured; false where this device does not take the group.</summary>
    internal bool StoredGroupSplitForTests(Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products) =>
        GroupShape(x, m, k, products, products.Length is 2 or 3, out var plan, out var state, out int units, out int rowBytes)
        && RunGroup(Split, state, plan, x, m, k, products, units, rowBytes, -1, null);

    /// <summary>
    /// 2 or 3 products of weights of one stored type over one x of few rows: each by its own measured lane, or all in one
    /// launch of the grouped kernel (each output then its product's by that kernel's lane), which of them measured once a
    /// shape; false where this device does not take the group (the caller's products one by one).
    /// </summary>
    public override bool StoredMatMulManyKernel(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products)
    {
        if (!GroupShape(x, m, k, products, products.Length is 2 or 3, out var plan, out var state, out int units, out int rowBytes))
        {
            return false;
        }

        var key = ManyKey(plan, m, k, products);
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        using var point = GroupPoint();                                    // the group's choice and its parts' at one point of the pass
        int chosen = GroupChoice(key, plan, state, x, m, k, products, units, rowBytes, -1, null);
        return RunGroup(chosen, state, plan, x, m, k, products, units, rowBytes, -1, null) || RunGroup(Split, state, plan, x, m, k, products, units, rowBytes, -1, null);
    }

    /// <summary>
    /// The gate and up products of stored weights (one type, equal widths) over few rows and hidden = act(gate) · up: the
    /// pair by its group's measured route then GatedActivation, or one launch of the gate/up pair's kernel, which of them
    /// measured once a shape; false where this device does not take it.
    /// </summary>
    public override bool StoredMatMulGatedPairKernel(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products,
        Storage hidden)
    {
        if (m > GcnKernels.DescribedRows[^1])
        {
            return PromptGatedPair(activation, x, m, k, products, hidden);   // a prompt's: HipBackend.TileGated.cs
        }

        if (activation is < 0 or > 3 || !GroupShape(x, m, k, products, products.Length == 2 && products[0].Columns == products[1].Columns, out var plan, out var state,
                out int units, out int rowBytes) || hidden.Length < (long)m * products[0].Columns)
        {
            return false;
        }

        var key = GatedKey(plan, activation, m, products[0].Columns, k);
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        using var point = GroupPoint();                                    // the group's choice and its parts' at one point of the pass
        int chosen = GroupChoice(key, plan, state, x, m, k, products, units, rowBytes, activation, hidden);
        return RunGroup(chosen, state, plan, x, m, k, products, units, rowBytes, activation, hidden)
               || RunGroup(Split, state, plan, x, m, k, products, units, rowBytes, activation, hidden);
    }

    /// <summary>
    /// Whether a stored weight's fused epilogue measured faster than its composition at the shape: kind 0 the gate/up pair
    /// (the activation <paramref name="detail"/>), kind 1 the residual and norm; null before it is measured; false where
    /// this device does not take the shape.
    /// </summary>
    public override bool? StoredEpilogueFused(int kind, int detail, TypeDescription description, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        if (kind == 0 && m > GcnKernels.DescribedRows[^1])
        {
            return PromptEpilogueFused(detail, description, m, n, k);       // a prompt's pair: HipBackend.TileGated.cs
        }

        if (kind is not (0 or 1) || kind == 0 && detail is < 0 or > 3 || m is <= 0 or > 8 || n <= 0 || HipTypePlan.Of(description).For(k) is not { Readable: true } plan
            || !Reads(description))
        {
            return false;
        }

        var key = kind == 0 ? GatedKey(plan, detail, m, n, k) : AddNormKey(plan, m, n, k);
        return EpilogueFused(Tuning, key, GroupCandidates(Described(plan), plan, m, k / plan.PatternValues, staged: kind == 0));   // a tie still open: null (HipBackend.Compositions.cs)
    }

    // The residual and norm pass's measured choice's key.
    private static TuneKey AddNormKey(HipTypePlan plan, int m, int n, int k) => new(TuneOp.ProductRoute, 7300, m, n, k, 0, 0, plan.KeyNumber);

    /// <summary>
    /// y = x · Wᵀ for a stored weight over few rows, sum = residual + y and normalized = sum's RMS normalization times
    /// (gain + offset): the product by its own measured lane then add_rms_norm_affine_f32 (Split), or one launch of the
    /// residual and norm pass at each number of lanes (its last block normalizing, the composition's bits), which of them
    /// measured once a shape; false where this device does not take it (a gain kept as a type of blocks, sum where residual
    /// is: the caller composes). A gain kept as a per-element type is read through its element read in registers.
    /// </summary>
    [ReadsStored(nameof(weight), nameof(gain))]
    public override bool StoredMatMulAddRmsNormKernel(Storage x, Storage weight, Storage y, int m, int n, int k, Storage residual, Storage sum, Storage gain,
        Storage normalized, float eps, float offset)
    {
        ReadOnlySpan<(Storage Values, Storage Output, int Columns)> group = [(weight, y, n)];
        HipTypePlan? gainPlan = StoredOperand(gain) && gain.Description is { } gainType ? HipTypePlan.Of(gainType) : null;
        var gainRead = gainPlan is null ? null : OperandStateOf(gainPlan).Read;
        if (StoredOperand(gain) && gainRead is null || P(sum) == P(residual) || P(normalized) == P(residual) || residual.Length < (long)m * n || sum.Length < (long)m * n
            || normalized.Length < (long)m * n || gain.ElementCount < n || !GroupShape(x, m, k, group, true, out var plan, out var state, out int units, out int rowBytes))
        {
            return false;
        }

        var key = AddNormKey(plan, m, n, k) with { E = gainPlan?.KeyNumber ?? 0 };
        var call = new AddNormCall(x, weight, y, m, n, k, residual, sum, gain, normalized, eps, offset, units, rowBytes, gainPlan, gainRead);
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        using var point = GroupPoint();                                    // the pass's choice and its product's at one point of the pass
        int[] runnable = AddNormLanes(state, plan, LaneClass(plan, m, units), GroupCandidates(state, plan, m, units), gainPlan, gainRead);
        if (!TryChosen(key, runnable, 0, out int chosen, turn: GroupTurn(state, plan, m, k, units, group, -1)))
        {
            chosen = MeasureAddNorm(key, runnable, state, plan, call);
        }

        return RunAddNorm(chosen, state, plan, call) || RunAddNorm(Split, state, plan, call);
    }

    // What the residual and norm pass reads besides its weight's plan and state (StoredMatMulAddRmsNormKernel's).
    private readonly record struct AddNormCall(Storage X, Storage Weight, Storage Y, int M, int N, int K, Storage Residual, Storage Sum, Storage Gain, Storage Normalized,
        float Eps, float Offset, int Units, int RowBytes, HipTypePlan? GainPlan, GcnKernels.ElementRead? GainRead);

    // The pass's lane measured at `key` (Tune's; the product's own lane measured first, as it runs alone), apart from the
    // pass so that its calls make no closure.
    private int MeasureAddNorm(TuneKey key, int[] runnable, DescribedState state, HipTypePlan plan, AddNormCall call)
    {
        DescribedProduct(-1, call.X, call.Weight, call.Y, call.M, call.N, call.K);
        return Tune(key, runnable, 0, lane => RunAddNorm(lane, state, plan, call), inPass: true, rows: call.M);
    }

    // The pass by lane `lane` (Split: the product by its own lane then add_rms_norm_affine_f32; else 1 + a way of the pass's
    // kernel); false where it does not run here.
    private bool RunAddNorm(int lane, DescribedState state, HipTypePlan plan, in AddNormCall c)
    {
        if (lane == Split)
        {
            if (DescribedProduct(-1, c.X, c.Weight, c.Y, c.M, c.N, c.K) is null)
            {
                return false;
            }

            AddRmsNormAffineKernel(c.Residual, c.Y, c.Sum, c.Gain, c.Normalized, c.M, c.N, c.Eps, c.Offset);
            return true;
        }

        int way = lane - 1, place = way % 16, rows = GcnKernels.DescribedRows[place / 4], perBlock = GcnKernels.DescribedRowsPerBlock(GcnKernels.DescribedLanes[place % 4]);
        long blocks = (c.N + perBlock - 1) / perBlock;
        if (rows < c.M || blocks > DeviceLimits.MaxGridDimX || AddNormKernel(state, plan, way, c.GainPlan, c.GainRead) is not { } function
            || DescribedTables(state, plan) is not { } tables)
        {
            return false;
        }

        ulong gainTables = c.GainRead is { Table: true } ? P(OperandTables(OperandStateOf(c.GainPlan!), c.GainPlan!)) : 0UL;

        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {c.M}x{c.N}x{c.K}"), 2.0 * c.M * c.N * c.K);
        }

        LaunchKernel(function, (uint)blocks, 1, P(c.X), P(c.Weight), P(c.Y), P(tables), P(c.Residual), P(c.Sum), P(c.Gain), P(c.Normalized), P(Counters(1)), gainTables,
            U(c.M), U(c.N), U(c.K), U(c.Units), U(c.RowBytes), F(c.Eps), F(c.Offset), U(0), U((int)blocks));
        return true;
    }

    // The pass's candidates whose kernels load here at `laneClass`, made once: over a float32 gain the state's list, over a
    // gain kept as a type its own (the state's gain lanes).
    private int[] AddNormLanes(DescribedState state, HipTypePlan plan, int laneClass, int[] candidates, HipTypePlan? gainPlan, GcnKernels.ElementRead? gainRead)
    {
        if (gainPlan is null || gainRead is null)
        {
            return RunnableOf(state, plan, ListAddNormRunnable, laneClass, candidates);
        }

        lock (state.Gate)
        {
            foreach (var (gain, at, lanes) in state.GainLanes)
            {
                if (gain == gainPlan.Number && at == laneClass)
                {
                    return lanes;
                }
            }
        }

        var list = new List<int>(candidates.Length);
        foreach (int c in candidates)
        {
            if (c == Split || AddNormKernel(state, plan, c - 1, gainPlan, gainRead) is not null)
            {
                list.Add(c);
            }
        }

        int[] made = [.. list];
        lock (state.Gate)
        {
            state.GainLanes.Add((gainPlan.Number, laneClass, made));
        }

        return made;
    }

    // The gate/up pair's measured choice's key.
    private static TuneKey GatedKey(HipTypePlan plan, int activation, int m, int n, int k) =>
        new(TuneOp.ProductRoute, 7200 + activation, m, n, k, n, 0, plan.KeyNumber);

    // The residual and norm pass's kernel at way `way` (FormWays'): over a float32 gain (gainPlan null) the type's own slot,
    // over a gain kept as a per-element type the one for that type (made the first time, kept in the type's list); null
    // where it does not assemble or load.
    private GcnFunction? AddNormKernel(DescribedState state, HipTypePlan plan, int way, HipTypePlan? gainPlan, GcnKernels.ElementRead? gainRead)
    {
        if (gainPlan is null || gainRead is null)
        {
            return DescribedKernel(state, plan, FormSlot(DescribedAddNormFirst, SplitAddNorm, way));
        }

        lock (state.Gate)
        {
            foreach (var (gain, at, function) in state.GainKernels)
            {
                if (gain == gainPlan.Number && at == way)
                {
                    return function;
                }
            }

            GcnFunction? made = null;
            try
            {
                bool quads = way >= QuadWays;
                int place = way % 16, split = way < 16 || quads ? 1 : GcnKernels.DescribedSplits[way / 16 - 1];
                var source = GcnKernels.DescribedAddNormKernel(plan, GcnKernels.DescribedRows[place / 4], GcnKernels.DescribedLanes[place % 4], gainRead, gainPlan.KeyNumber, split,
                    quads);
                var isa = GcnIsaVersion.Parse(DeviceLimits.Architecture);
                made = LoadGcn(target =>
                {
                    using var asm = new GcnAssembler(target, isa);
                    return asm.AssembleKernel(source.Text);
                });
            }
            catch (Exception e) when (e is HipException or GcnSyntaxException or GcnAllocationException or ArgumentException or NotSupportedException or FormatException)
            {
                ReportKernelsFailed(string.Create(CultureInfo.InvariantCulture, $"the residual and norm pass over a gain kept as a type: {e.Message}"));
            }

            state.GainKernels.Add((gainPlan.Number, way, made));
            return made;
        }
    }

    // A group's candidates: the split (the formula's), then the grouped kernel at each of its ways (FormWays: the launch of
    // the fewest rows that hold m at each number of lanes, the single product's formula first, then the patterns shared),
    // each 1 + its way; made once a class. `staged` (the groups of 2 and 3 weights and the gate/up pair, not the residual and
    // norm pass): then, for one row of x, those ways with the loads issued ahead (StagedWaysOf), in a list of their own.
    private static int[] GroupCandidates(DescribedState state, HipTypePlan plan, int m, int units, bool staged = false)
    {
        int laneClass = LaneClass(plan, m, units);
        if (!staged)
        {
            return Listed(state, ListGroup, laneClass) ?? Kept(state, ListGroup, laneClass, [Split, .. FormWays(state, plan, m, units).Select(way => 1 + way)]);
        }

        return Listed(state, ListGroupStaged, laneClass) ?? Kept(state, ListGroupStaged, laneClass,
            [Split, .. FormWays(state, plan, m, units).Select(way => 1 + way), .. StagedWaysOf(plan, m, FormWays(state, plan, m, units)).Select(way => 1 + way)]);
    }

    // The group's choice at `key`: known, or nothing to measure (Tune's without measuring), else measured (MeasureGroup).
    private int GroupChoice(TuneKey key, HipTypePlan plan, DescribedState state, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> group,
        int units, int rowBytes, int activation, Storage? hidden)
    {
        int kind = activation >= 0 ? ListGatedRunnable + activation : ListManyRunnable + group.Length - 2;
        int[] runnable = RunnableOf(state, plan, kind, LaneClass(plan, m, units), GroupCandidates(state, plan, m, units, staged: true));
        return TryChosen(key, runnable, 0, out int chosen, turn: GroupTurn(state, plan, m, k, units, group, activation)) ? chosen
            : MeasureGroup(key, runnable, plan, state, x, m, k, group.ToArray(), units, rowBytes, activation, hidden);
    }

    // The group's choice measured at `key` (each product's own lane measured first, so the split runs them as they would
    // run alone), apart from the group so that its calls make no closure.
    private int MeasureGroup(TuneKey key, int[] runnable, HipTypePlan plan, DescribedState state, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] group,
        int units, int rowBytes, int activation, Storage? hidden)
    {
        foreach (var (values, output, columns) in group)
        {
            DescribedProduct(-1, x, values, output, m, columns, k);
        }

        if (activation >= 0)
        {
            SettlePairRoute(state, plan, x, m, k, group, units, rowBytes);  // the composition's group route, as the step runs it
        }

        return Tune(key, runnable, 0, lane => RunGroup(lane, state, plan, x, m, k, group, units, rowBytes, activation, hidden), inPass: true, rows: m);
    }

    // A grouped kernel's slot at way `way`: the grouped kernels' of `products` weights (activation −1) or the gate/up pair's.
    private static int GroupSlot(int way, int products, int activation) =>
        activation >= 0 ? FormSlot(DescribedGatedFirst + 16 * activation, SplitGated + activation, way) : FormSlot(DescribedManyFirst + 16 * (products - 2), SplitMany + products - 2, way);

    // Lane `lane` of a group (Split, or 1 + a way of its grouped kernel; the gate/up pair's Split its composition,
    // RunPairComposed), launched; false where it does not run here.
    private bool RunGroup(int lane, DescribedState state, HipTypePlan plan, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> group,
        int units, int rowBytes, int activation, Storage? hidden)
    {
        if (lane == Split && hidden is not null)
        {
            return RunPairComposed(state, plan, x, m, k, group, units, rowBytes, activation, hidden);   // the group's route, then act(gate) · up
        }

        if (lane == Split)
        {
            foreach (var (values, output, columns) in group)
            {
                if (DescribedProduct(-1, x, values, output, m, columns, k) is null)
                {
                    return false;
                }
            }

            return true;
        }

        int way = lane - 1, place = way % 16, rows = GcnKernels.DescribedRows[place / 4], perBlock = GcnKernels.DescribedRowsPerBlock(GcnKernels.DescribedLanes[place % 4]);
        if (DescribedKernel(state, plan, GroupSlot(way, group.Length, activation)) is not { } function || DescribedTables(state, plan) is not { } tables)
        {
            return false;
        }

        long b1 = (group[0].Columns + perBlock - 1) / perBlock, b2 = hidden is null ? b1 + (group[1].Columns + perBlock - 1) / perBlock : b1;
        long blocks = hidden is not null ? b1 : group.Length == 3 ? b2 + (group[2].Columns + perBlock - 1) / perBlock : b2;
        long blocksY = (m + rows - 1) / rows;
        if (blocks > DeviceLimits.MaxGridDimX || blocksY > DeviceLimits.MaxGridDimY)
        {
            return false;
        }

        if (Profiling)
        {
            long columns = 0;
            foreach (var product in group)
            {
                columns += product.Columns;
            }

            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {m}x{columns}x{k}"), 2.0 * m * k * columns);
        }

        var third = group.Length == 3 ? group[2] : group[1];
        LaunchKernel(function, (uint)blocks, (uint)blocksY, P(x), P(group[0].Values), P(group[1].Values), P(third.Values), P(group[0].Output), P(group[1].Output),
            P(third.Output), hidden is null ? P(group[0].Output) : P(hidden), P(tables), U(m), U(k), U(units), U(rowBytes), U(group[0].Columns), U(group[1].Columns),
            U(third.Columns), U((int)b1), U((int)b2));
        return true;
    }

    // What a group of stored products over one x reads: one readable type for every weight, few rows, k whole patterns, each
    // weight and output within the kernels' offsets; false where this device does not take it.
    private bool GroupShape(Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, bool shaped, out HipTypePlan plan,
        out DescribedState state, out int units, out int rowBytes)
    {
        (plan, state, units, rowBytes) = (null!, null!, 0, 0);
        if (!shaped || m is <= 0 or > 8 || k <= 0 || !products[0].Values.Typed || products[0].Values.Description is not { } description
            || x.Length < (long)m * k || 4L * m * k > uint.MaxValue)
        {
            return false;
        }

        if (HipTypePlan.Of(description).For(k) is not { Readable: true } held || KernelSet is null)
        {
            return false;
        }

        (plan, state) = (held, Described(held));
        long bytes = plan.RowBytes(k);
        foreach (var (values, output, columns) in products)
        {
            if (!values.Typed || !description.Equals(values.Description) || columns <= 0 || bytes * columns > 4L * values.Length || bytes * columns > uint.MaxValue
                || output.Length < (long)m * columns || 4L * m * columns > uint.MaxValue)
            {
                return false;
            }
        }

        (units, rowBytes) = (k / plan.PatternValues, (int)bytes);
        return !state.TypeRefused;
    }

    /// <summary>
    /// y[i, :] = the table's row indices[i] (outside the table: zeros, the CPU's), the table kept as its type stores it and
    /// read by its description (the described gather: a pattern of a row a work-item; float32 ids made int32 words first, as
    /// the CPU reads them); false where this device does not take it (the caller's host gather then): a type the plan does
    /// not read or refused, a row it does not hold, ids of another type, a table or a grid past the kernels' 32-bit offsets
    /// or the device's.
    /// </summary>
    internal bool DescribedGather(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        if (!table.Typed || table.Description is not { } description || count <= 0 || dim <= 0 || vocabulary <= 0)
        {
            return count == 0;
        }

        var plan = HipTypePlan.Of(description).For(dim);
        if (plan is not { Readable: true } || KernelSet is null)
        {
            return false;
        }

        bool words = IndexWords(indices), floats = FloatIds(indices);
        var state = Described(plan);
        long patterns = dim / plan.PatternValues, rowBytes = plan.RowBytes(dim), items = count * patterns;
        if (state.TypeRefused || !(words || floats) || rowBytes * vocabulary > 4L * table.Length || rowBytes * vocabulary > uint.MaxValue
            || 4L * count * dim > uint.MaxValue || items > int.MaxValue || y.Length < (long)count * dim || indices.ElementCount < count
            || (items + GcnKernels.DescribedThreads - 1) / GcnKernels.DescribedThreads > DeviceLimits.MaxGridDimX
            || DescribedKernel(state, plan, DescribedGatherKernel) is not { } function || DescribedTables(state, plan) is not { } tables)
        {
            return false;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {count}x{dim}"), 0);
        }

        var ids = words ? indices : IndexWordsOf(indices, count);
        try
        {
            LaunchKernel(function, (uint)((items + GcnKernels.DescribedThreads - 1) / GcnKernels.DescribedThreads), 1, P(table), P(ids), P(y), P(tables), U(count),
                U((int)patterns), U((int)rowBytes), U(vocabulary - 1), U((int)items));
        }
        finally
        {
            if (!words)
            {
                ids.Release();                                                 // reused in stream order
            }
        }

        return true;
    }

    // The type's tables on this device, uploaded the first time (one float where it has none, so the argument is an address).
    private Storage? DescribedTables(DescribedState state, HipTypePlan plan)
    {
        if (Volatile.Read(ref state.Tables) is { } known)
        {
            return known;
        }

        lock (state.Gate)
        {
            if (state.Tables is null)
            {
                var tables = Allocate(Math.Max(1, plan.Tables.Length), zeroed: true);
                if (plan.Tables.Length > 0)
                {
                    Upload(plan.Tables, tables);
                }

                Volatile.Write(ref state.Tables, tables);
            }

            return state.Tables;
        }
    }
}
