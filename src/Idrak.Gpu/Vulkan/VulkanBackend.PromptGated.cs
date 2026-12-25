// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// A prompt's gate/up pair (StoredMatMulGatedPair past 8 rows) by a fused tile of its products' own prompt lane
// (VulkanKernels.GatedTile.cs): hidden = act(x · Gᵀ) · up(x · Uᵀ) in one dispatch, x staged once a step for both weights,
// neither product written to memory. Its candidates: the composition (0: what the library runs where the fused pass
// declines, the pair as a prompt's group, PromptMany, then gated_activation: timed as it runs) and the fused tile (1). The
// tile is offered only where the products' own measured lane at the shape (the gate's and the up's: one key) is settled,
// read without measuring and without a turn, on a lane it pairs: the decode tile in each of its shapes (every device's
// exact lane for a type whose values are not plain floats), the cooperative_matrix2 int8 lane staged ahead over one and
// two tiles of x's rows (over x's int8 digits, made once for both weights) and the cooperative_matrix2 float16 lane staged
// ahead (over x's float16 terms, made once). Its sums are then that lane's own and its epilogue
// gated_activation's instructions, so its hidden is the composition's bit for bit. Which runs is measured once a shape
// (PairKey: the rows' class, the shape, the activation and the products' lane, so a lane measured again keys a pair of its
// own), cold, a tie re-timed in the real pass (over whole prompt passes where a text generator marks them, else by its
// uses' segments). StoredEpilogueFused answers from the same key without a turn: null while it is unmeasured or a tie on it
// is undecided by segments, so the pair kernel takes the turn in the real step and runs that turn's arm; a tie re-timed over
// whole passes answers the lane of the pass. IDRAK_VULKAN_HIDE's tile.gated leaves the tile out: the composition alone.
internal sealed partial class VulkanBackend
{
    // The prompt pair's candidates: the composition and the fused tile.
    private const int PairComposed = 0, PairFused = 1;

    private static readonly int[] PairCandidates = [PairComposed, PairFused];

    // The prompt pair's key variant (the few rows' pair keys 6100 + the activation).
    private const int PairVariant = 6300;

    /// <summary>Tests: whether the fused tiles are left out (null: as IDRAK_VULKAN_HIDE's tile.gated says).</summary>
    internal static bool? PairTilesHiddenForTests { get; set; }

    // Whether the fused tiles are left out of a prompt's pair.
    private static bool PairTilesHidden => PairTilesHiddenForTests ?? VulkanHide.Process.PairTilesHidden;

    // One type's fused tiles on a device (its plan's PromptGated slot): the decode tile's pair in each shape and the
    // cooperative_matrix2 int8 lane staged ahead's pair over one and two tiles of x's rows, each made the first time it runs;
    // null where its workgroup memory passes the device's.
    private sealed class PairKernels(VulkanBackend backend, VulkanReader reader)
    {
        private readonly VulkanKernel?[] _decode = new VulkanKernel?[VulkanKernels.DecodeTileRows.Length];
        private readonly bool[] _decodeMade = new bool[VulkanKernels.DecodeTileRows.Length];
        private readonly VulkanKernel?[] _coop2 = new VulkanKernel?[2];
        private readonly bool[] _coop2Made = new bool[2];
        private VulkanKernel? _half;
        private bool _halfMade;
        private readonly Lock _gate = new();

        public VulkanKernel? Coop2HalfPiped(Coop2HalfSpec spec)
        {
            lock (_gate)
            {
                if (!_halfMade)
                {
                    _half = backend.FitKernel(VulkanKernels.Coop2HalfPipedPair(reader, spec), Probe.Value.Devices[backend._ordinal].Features);
                    _halfMade = true;
                }

                return _half;
            }
        }

        public VulkanKernel? Coop2Piped(Coop2Spec spec, int tiles)
        {
            lock (_gate)
            {
                if (!_coop2Made[tiles - 1])
                {
                    _coop2[tiles - 1] = backend.FitKernel(VulkanKernels.Coop2PipedPair(reader, spec with { RowTiles = tiles }), Probe.Value.Devices[backend._ordinal].Features);
                    _coop2Made[tiles - 1] = true;
                }

                return _coop2[tiles - 1];
            }
        }

        public VulkanKernel? Decode(int shape)
        {
            lock (_gate)
            {
                if (!_decodeMade[shape])
                {
                    _decode[shape] = VulkanKernels.DecodePairShared(reader, shape) <= backend.Limits.SharedBytes
                        ? Kernel(VulkanKernels.DecodePair(reader, shape), defaultSubgroupSize: false) : null;
                    _decodeMade[shape] = true;
                }

                return _decode[shape];
            }
        }
    }

    // The fused tiles of the type `kernels` read.
    private PairKernels PairsOf(PromptKernels kernels) =>
        Kept(VulkanTypePlan.Of(kernels.Reader!.Description)).Form(VulkanForm.PromptGated, () => new PairKernels(this, kernels.Reader!));

    // The choice for `key` as the step would run it, read without measuring and without a turn: a choice made or read here, a
    // decided tie's lane, the lane of the pass where a tie is re-timed over whole passes; false where none is settled yet
    // (nothing measured, or a tie re-timed by its uses' segments not decided: its lane at a use is the turn's).
    private bool SettledTuned(VulkanTuneKey key, out int value)
    {
        lock (_tuned)
        {
            if (!_tuningLoaded)
            {
                _tuningLoaded = true;
                LoadTuning();
            }

            if (!OwnLocked(key, out value))
            {
                return false;                                              // (a tie a process left open is re-opened at its first use: TryTuned)
            }

            if (PassRetimes.IsCode(value, out int index))
            {
                if (_retimes.At(index) is { Decided: >= 0 } set)
                {
                    value = set.Value;
                    return true;
                }

                return false;
            }

            if (StepRetimes.IsPassCode(value, out int pass) && _passSets.Holds(pass))
            {
                value = _passSets.Value(pass);
                return true;
            }

            if (StepRetimes.IsCode(value, out int step) && _steps.Holds(step))
            {
                value = _steps.Value(step);
            }

            return true;
        }
    }

    // The products' lane a prompt's pair of two weights of `description` (n rows of k values each) over m rows pairs with, or
    // null: their measured choice at the shape (PromptLane's key), settled (SettledTuned), on a lane a fused tile pairs
    // (PairsLane), the tiles not hidden, an activation of gated_activation's.
    private int? PromptPairLane(TypeDescription description, int activation, int m, int n, int k, out PromptKernels? kernels)
    {
        kernels = null;
        if (PairTilesHidden || KernelsOff || activation is < 0 or > 3 || m <= DecodeRows || n <= 0 || k <= 0 || PromptOf(description) is not { Any: true } made)
        {
            return null;
        }

        Span<int> candidates = stackalloc int[PromptLanesMost];
        int count = AddPrompt(made, k, candidates);
        if (count == 0)
        {
            return null;
        }

        int lane = candidates[0];
        if (PinnedRouteForTests is int pinned && pinned < count)
        {
            lane = candidates[pinned];                                     // (tests: the lane PromptLane takes pinned)
        }
        else if (count > 1 && (!SettledTuned(PromptKey(description, m, n, k, count), out lane) || !candidates[..count].Contains(lane)))
        {
            return null;                                                   // the products' lane not settled: the composition
        }

        kernels = made;
        return PairsLane(lane, made, k) && PairKernel(lane, made) is not null ? lane : null;
    }

    // The fused tile of the products' lane `lane` (one PairsLane takes), made the first time; null where its workgroup memory
    // passes the device's (the pair then is not offered: the composition alone).
    private VulkanKernel? PairKernel(int lane, PromptKernels kernels) => lane switch
    {
        Coop2PipedLane or Coop2PipedTallLane => kernels.Coop2Spec is { } spec ? PairsOf(kernels).Coop2Piped(spec, lane == Coop2PipedLane ? 1 : 2) : null,
        Coop2HalfPipedLane => kernels.Coop2HalfSpec is { } half ? PairsOf(kernels).Coop2HalfPiped(half) : null,
        _ => (uint)(lane - DecodeTileLane) < (uint)VulkanKernels.DecodeTileRows.Length ? PairsOf(kernels).Decode(lane - DecodeTileLane) : null,
    };

    // Whether a fused tile pairs the products' prompt choice `choice` over rows of k values: one product's whole k (no split),
    // the decode tile in a shape whose kernel the type has, the cooperative_matrix2 int8 lane staged ahead over one or two
    // tiles of x's rows (by word loads: not its 16-byte loads' lanes), or its float16 lane staged ahead, where this device
    // takes it.
    private bool PairsLane(int choice, PromptKernels kernels, int k) => choice >> SplitShift == 0 && (
        (uint)(choice - DecodeTileLane) < (uint)kernels.DecodeTiles.Length && kernels.DecodeTiles[choice - DecodeTileLane] is not null
        && kernels.Reader is { } reader && k % reader.PatternValues == 0
        || choice is Coop2PipedLane or Coop2PipedTallLane && kernels.Coop2Spec is not null && Coop2PipedTakes(kernels, choice, k)
        || choice == Coop2HalfPipedLane && kernels.Coop2HalfSpec is not null && Coop2PipedTakes(kernels, choice, k));

    // The prompt pair's key: the rows' class, the shape, the activation, the products' lane and the description's number.
    private static VulkanTuneKey PairKey(TypeDescription description, int activation, int m, int n, int k, int lane) =>
        new(VulkanTuneOp.ProductRoute, PairVariant + activation, TuneSizes.Class(m), n, k, lane, 0, VulkanTypePlan.Of(description).KeyNumber);

    // StoredEpilogueFused's answer past 8 rows (the pair: kind 0): whether the measured lane is the fused tile; false where
    // no tile is offered (or nothing can be measured and nothing is known), null while the key is unmeasured or a tie on it
    // is undecided by segments (the pair kernel takes the turn).
    private bool? PromptEpilogueFused(int activation, TypeDescription description, int m, int n, int k)
    {
        if (PromptPairLane(description, activation, m, n, k, out _) is not int lane)
        {
            return false;
        }

        return SettledTuned(PairKey(description, activation, m, n, k, lane), out int chosen) ? chosen == PairFused : CanTune ? null : false;
    }

    // The pair past 8 rows (StoredMatMulGatedPairKernel's): the measured lane, the composition or the fused tile; false
    // where no tile is offered (the caller composes).
    private bool PromptGatedPair(int activation, Storage x, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Storage hidden,
        TypeDescription description)
    {
        int n = products[0].Columns;
        if (hidden.Length < (long)m * n || !Fit(x, hidden) || PromptPairLane(description, activation, m, n, k, out var kernels) is not int lane)
        {
            return false;
        }

        var key = PairKey(description, activation, m, n, k, lane);
        bool measured = false;
        if (!TryTuned(key, out int chosen) || chosen is not (PairComposed or PairFused))
        {
            chosen = PairComposed;
            if (CanTune && TunesOp(VulkanTuneOp.ProductRoute))
            {
                chosen = MeasurePromptPair(key, lane, kernels!, activation, x, m, k, products.ToArray(), hidden);
                measured = true;
            }
        }

        if (Reported(products[0].Values, 2, m, key, measured, out int[]? open))
        {
            string name = $"{(chosen == PairFused ? $"the fused tile of the products' lane ({PromptName(lane, kernels!)})" : "the products, then the pass of its own")} (of 2 lanes)";
            ProductRoutes.Chose(Kind, string.Create(CultureInfo.InvariantCulture,
                $"described ({description.Values} values in {description.Bytes} bytes) gate/up pair, act(gate) · up, {m}x{k}->{n}"), open is null ? name : OpenSaid(name, open));
        }

        return RunPromptPair(chosen, lane, kernels!, activation, x, m, k, products, hidden)
               || chosen != PairComposed && RunPromptPair(PairComposed, lane, kernels!, activation, x, m, k, products, hidden);
    }

    // The pair's lane measured at `key` (cold, a tie re-timed in the pass), the products' and hidden's storages replaced by
    // scratch; apart from the pair so that its calls make no closure.
    private int MeasurePromptPair(VulkanTuneKey key, int lane, PromptKernels kernels, int activation, Storage x, int m, int k,
        (Storage Values, Storage Output, int Columns)[] products, Storage hidden)
    {
        int n = products[0].Columns;
        return TuneWithScratch(key, PairCandidates, 0, [x, products[0].Values, products[1].Values, products[0].Output, products[1].Output, hidden], 0b111000,
            (candidate, bound) => RunPromptPair(candidate, lane, kernels, activation, bound[0], m, k, [(bound[1], bound[3], n), (bound[2], bound[4], n)], bound[5]),
            inPass: true);
    }

    // Lane `chosen` of the pair (PairComposed: the pair as a prompt's group, then gated_activation; PairFused: the fused
    // tile of the products' lane `lane`), dispatched; false where it does not run here.
    private bool RunPromptPair(int chosen, int lane, PromptKernels kernels, int activation, Storage x, int m, int k,
        ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products, Storage hidden)
    {
        int n = products[0].Columns;
        if (chosen == PairComposed)
        {
            if (!PromptMany(x, m, k, products))
            {
                return false;
            }

            GatedActivation(products[0].Output, products[1].Output, hidden, m * n, activation);
            return true;
        }

        return RunPairTile(lane, kernels, activation, x, products[0].Values, products[1].Values, hidden, m, n, k);
    }

    // The fused tile of the products' lane `lane` over gate and up (n rows of k values each) into hidden [m, n]; false where its
    // kernel is not made here or its grid passes the device's.
    private bool RunPairTile(int lane, PromptKernels kernels, int activation, Storage x, Storage gate, Storage up, Storage hidden, int m, int n, int k)
    {
        if (!PairsLane(lane, kernels, k) || !Fit(x, gate, up, hidden) || kernels.Reader is not { } reader)
        {
            return false;
        }

        if (lane is Coop2PipedLane or Coop2PipedTallLane)
        {
            return RunCoop2Pair(lane == Coop2PipedLane ? 1 : 2, kernels, reader, activation, x, gate, up, hidden, m, n, k);
        }

        if (lane == Coop2HalfPipedLane)
        {
            return RunHalfPair(kernels, reader, activation, x, gate, up, hidden, m, n, k);
        }

        int shape = lane - DecodeTileLane, rows = 4 * VulkanKernels.DecodeTileRows[shape];
        long groupsX = (n + (long)VulkanKernels.DecodeTileColumns - 1) / VulkanKernels.DecodeTileColumns, groupsY = (m + (long)rows - 1) / rows;
        if (PairsOf(kernels).Decode(shape) is not { } kernel || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY)
        {
            return false;
        }

        Span<byte> bytes = stackalloc byte[20];
        var push = new Push(bytes).I(m).I(n).I(k).U((uint)((long)k / reader.Description.UnitValues * reader.Description.UnitBytes)).I(activation);
        DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [x, gate, up, hidden], push.Bytes);
        return true;
    }

    // The cooperative_matrix2 int8 lane staged ahead's pair over `tiles` tiles of 64 rows of x: x rounded to its int8 digits
    // once for both weights (the lane's format), then one dispatch over the whole of k (RunOnDigits' grid with one plane).
    private bool RunCoop2Pair(int tiles, PromptKernels kernels, VulkanReader reader, int activation, Storage x, Storage gate, Storage up, Storage hidden, int m, int n, int k)
    {
        const int Edge = VulkanKernels.Coop2Edge;
        long groupsX = (n + (long)Edge - 1) / Edge, groupsY = (m + (long)Edge * tiles - 1) / (Edge * tiles);
        long rowBytes = (long)k / reader.Description.UnitValues * reader.Description.UnitBytes;
        var format = PromptDigitFormat(reader);
        if (PairsOf(kernels).Coop2Piped(kernels.Coop2Spec!.Value, tiles) is not { } kernel || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY
            || rowBytes * n > uint.MaxValue || rowBytes * n > gate.Length * 4L || rowBytes * n > up.Length * 4L || x.Length < (long)m * k || hidden.Length < (long)m * n
            || format.DigitWords(m, k) > int.MaxValue || DigitsFor(x, m, k, format, null, out var own) is not { } rounded)
        {
            return false;
        }

        try
        {
            var (digits, scales, sums) = rounded;
            Span<byte> bytes = stackalloc byte[24];
            var push = new Push(bytes).I(m).I(n).I(k).U((uint)rowBytes).I(k / reader.PatternValues).I(activation).Bytes;
            if (sums is null)
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [digits, scales, gate, up, hidden], push);
            }
            else
            {
                DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [digits, scales, sums, gate, up, hidden], push);
            }

            return true;
        }
        finally
        {
            own?.Release();                                                // made for this pair alone
        }
    }

    // The cooperative_matrix2 float16 lane staged ahead's pair: x's float16 terms made once for both weights (the lane's
    // form), then one dispatch over the whole of k (RunOnHalves' grid with one plane).
    private bool RunHalfPair(PromptKernels kernels, VulkanReader reader, int activation, Storage x, Storage gate, Storage up, Storage hidden, int m, int n, int k)
    {
        const int Edge = VulkanKernels.Coop2Edge;
        long groupsX = (n + (long)Edge - 1) / Edge, groupsY = (m + (long)Edge - 1) / Edge;
        long rowBytes = (long)k / reader.Description.UnitValues * reader.Description.UnitBytes;
        if (kernels.HalfForm is not { } form || PairsOf(kernels).Coop2HalfPiped(kernels.Coop2HalfSpec!.Value) is not { } kernel || groupsX > Limits.MaxGroupsX
            || groupsY > Limits.MaxGroupsY || rowBytes * n > uint.MaxValue || rowBytes * n > gate.Length * 4L || rowBytes * n > up.Length * 4L || x.Length < (long)m * k
            || hidden.Length < (long)m * n || MakeTerms(kernels, form, x, m, k) is not { Scales: { } scales } made)
        {
            return false;
        }

        try
        {
            Span<byte> bytes = stackalloc byte[28];
            var push = new Push(bytes).I(m).I(n).I(k).U((uint)rowBytes).I(VulkanKernels.XTermRowWords(k)).I(k / reader.PatternValues).I(activation).Bytes;
            DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [made.Terms, scales, gate, up, hidden], push);
            return true;
        }
        finally
        {
            made.Release();                                                // made for this pair alone
        }
    }

    /// <summary>Tests (on a device): the products' lane a prompt's pair over weights of <paramref name="description"/> pairs with (its fused tile offered), or null.</summary>
    internal int? PromptPairLaneForTests(TypeDescription description, int activation, int m, int n, int k) => PromptPairLane(description, activation, m, n, k, out _);

    /// <summary>
    /// Tests (on a device): the fused tile of the products' prompt lane <paramref name="lane"/> (one PairsLane takes) over the
    /// pair's gate and up into <paramref name="hidden"/>, run directly (not measured against the composition); false where it
    /// does not run here.
    /// </summary>
    internal bool PromptPairFusedForTests(int lane, int activation, Storage x, int m, int k, (Storage Values, Storage Output, int Columns)[] products, Storage hidden)
    {
        ArgumentNullException.ThrowIfNull(products);
        return products.Length == 2 && products[0].Values.Description is { } description && PromptOf(description) is { Any: true } kernels
               && RunPairTile(lane, kernels, activation, x, products[0].Values, products[1].Values, hidden, m, products[0].Columns, k);
    }

    /// <summary>Tests: the prompt lanes of a product over weights of <paramref name="description"/> at rows of <paramref name="k"/> (AddPrompt's choices, in order) that a fused tile pairs, its kernel made here.</summary>
    internal int[] PairLanesForTests(TypeDescription description, int k)
    {
        if (PromptOf(description) is not { Any: true } kernels)
        {
            return [];
        }

        Span<int> candidates = stackalloc int[PromptLanesMost];
        int count = AddPrompt(kernels, k, candidates);
        var lanes = new List<int>();
        foreach (int lane in candidates[..count])
        {
            if (PairsLane(lane, kernels, k) && PairKernel(lane, kernels) is not null)
            {
                lanes.Add(lane);
            }
        }

        return [.. lanes];
    }

    /// <summary>Tests: the position of <paramref name="lane"/> among a prompt product's candidates (for <see cref="PinnedRouteForTests"/>), or −1.</summary>
    internal int PromptPositionForTests(TypeDescription description, int k, int lane)
    {
        if (PromptOf(description) is not { Any: true } kernels)
        {
            return -1;
        }

        Span<int> candidates = stackalloc int[PromptLanesMost];
        int count = AddPrompt(kernels, k, candidates);
        return candidates[..count].IndexOf(lane);
    }

    /// <summary>Tests: the prompt pair's settled lane at the shape (0 the composition, 1 the fused tile), or null where none is.</summary>
    internal int? PromptPairChoiceForTests(TypeDescription description, int activation, int m, int n, int k) =>
        PromptPairLane(description, activation, m, n, k, out _) is int lane && SettledTuned(PairKey(description, activation, m, n, k, lane), out int chosen) ? chosen : null;
}
