// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// A mixture's experts kept as stored (Backend.Experts.cs: ExpertStoredMatMul, ExpertStoredGatedPair) on Vulkan: each
// expert's rows (offsets[e] to offsets[e + 1], as RouteTopK writes them, read where they are: nothing read back, so a step
// through them is recorded and replayed) multiplied by the prompt lanes' kernels made over one expert's rows
// (VulkanKernels.ProductRows: the same lanes, a dispatch an expert, its grid for the most rows an expert may have, a
// workgroup past its expert's rows ending at once). The lane is a measured choice a shape (VulkanTuneOp.ProductRoute 8000,
// keyed by the rows an expert may have, n, k, the candidates, the experts and the description's number), its candidates
// those StoredMatMul has at the shape, in its order (the int8 lanes write x's rows as their digits once, every expert's
// rows read from them). The gate/up pair: the gates' products into a kept scratch, the ups'
// into the hidden rows, then the gated activation over them (each expert's rows its own products', as the contract asks).
// Every expert's weight of one description; anything else the host's.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>A type's prompt kernels over one expert's rows (its plan's <see cref="VulkanForm.Experts"/> slot), lane for lane as <see cref="PromptKernels"/>.</summary>
    internal sealed class ExpertKernels(VulkanKernel?[] tiles, VulkanKernel?[] decodeTiles, VulkanKernel? terms, VulkanKernel?[] dotTiles, VulkanKernel? s8,
        VulkanKernel? coop2, VulkanKernel? coop2Terms)
    {
        /// <summary>The cooperative_matrix2 term lane's grouped kernel.</summary>
        public VulkanKernel? Coop2Terms => coop2Terms;

        /// <summary>The integer-dot tile's grouped kernels by shape.</summary>
        public VulkanKernel?[] DotTiles => dotTiles;

        /// <summary>The int8-matrix lane's grouped kernel.</summary>
        public VulkanKernel? S8 => s8;

        /// <summary>The cooperative_matrix2 int8 lane's grouped kernel.</summary>
        public VulkanKernel? Coop2 => coop2;

        /// <summary>The float tile's grouped kernels by shape.</summary>
        public VulkanKernel?[] Tiles => tiles;

        /// <summary>The decode tile's grouped kernels by shape.</summary>
        public VulkanKernel?[] DecodeTiles => decodeTiles;

        /// <summary>The term lane's grouped kernel.</summary>
        public VulkanKernel? Terms => terms;
    }

    // The gates' products of an expert gate/up pair, kept for the next call.
    private readonly KeptScratch _expertGates = new();

    [ReadsStored(nameof(offsets))]
    public override void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<Storage> experts, Storage y, int rows, int most, int k, int n)
    {
        if (rows <= 0 || n <= 0)
        {
            return;
        }

        var weights = experts.ToArray();
        if (!StoredExperts(x, offsets, weights, y, rows, most, k, n))
        {
            base.ExpertStoredMatMulKernel(x, offsets, experts, y, rows, most, k, n);
        }
    }

    [ReadsStored(nameof(offsets))]
    public override void ExpertStoredGatedPairKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Gate, Storage Up)> experts, Storage hidden,
        int rows, int most, int k, int n, int activation)
    {
        if (rows <= 0 || n <= 0)
        {
            return;
        }

        var gates = new Storage[experts.Length];
        var ups = new Storage[experts.Length];
        for (int e = 0; e < experts.Length; e++)
        {
            (gates[e], ups[e]) = experts[e];
        }

        if (!ExpertsTaken(x, offsets, gates, hidden, rows, most, k, n) || !ExpertsTaken(x, offsets, ups, hidden, rows, most, k, n) || (long)rows * n > int.MaxValue)
        {
            base.ExpertStoredGatedPairKernel(x, offsets, experts, hidden, rows, most, k, n, activation);
            return;
        }

        var gate = _expertGates.Get(this, rows * n);
        if (!Fit(gate) || !StoredExperts(x, offsets, gates, gate, rows, most, k, n) || !StoredExperts(x, offsets, ups, hidden, rows, most, k, n))
        {
            base.ExpertStoredGatedPairKernel(x, offsets, experts, hidden, rows, most, k, n, activation);
            return;
        }

        GatedActivationKernel(gate, hidden, hidden, rows * n, activation);
    }

    // Whether the experts' products run here: every weight of one description a prompt lane reads, the offsets int32 words,
    // every storage within one binding, 32-bit indices over x's and y's values.
    private bool ExpertsTaken(Storage x, Storage offsets, Storage[] weights, Storage y, int rows, int most, int k, int n)
    {
        if (weights.Length == 0 || most <= 0 || most > rows || (long)rows * k > int.MaxValue || (long)rows * n > int.MaxValue || !IndexWords(offsets)
            || x.Type.Native != NativeKind.Float32 || weights[0].Description is not { } description || PromptOf(description) is not { Any: true } || !Fit(x, offsets, y))
        {
            return false;
        }

        foreach (var w in weights)
        {
            if (!Equals(w.Description, description) || !Fit(w))
            {
                return false;
            }
        }

        return true;
    }

    // The experts' products by the measured lane; false where they do not run here. A lane whose kernel the driver refuses
    // here (a choice stored where it built: VulkanBackend.Refusals.cs) is withdrawn on this backend, as the prompt's
    // (PromptProduct), and the lane chosen again among the rest (measured where it can be), once a lane; the key counts
    // every lane offered, so the new choice replaces the stored one.
    private bool StoredExperts(Storage x, Storage offsets, Storage[] weights, Storage y, int rows, int most, int k, int n)
    {
        if (!ExpertsTaken(x, offsets, weights, y, rows, most, k, n))
        {
            return false;
        }

        var description = weights[0].Description!;
        var prompt = PromptOf(description)!;
        var grouped = Kept(VulkanTypePlan.Of(description)).Form(VulkanForm.Experts, () => MakeExpertKernels(prompt));
        Span<int> candidates = stackalloc int[PromptLanesMost];
        while (true)
        {
            int offeredCount = AddPrompt(prompt, k, candidates, out ulong offered, experts: true);
            int count = LeaveWithdrawn(grouped, candidates[..offeredCount], ref offered);
            if (count == 0)
            {
                return false;
            }

            int lane = candidates[0];
            if (count > 1)
            {
                var key = ExpertsKey(description, most, n, k, offeredCount, weights.Length);
                bool measured = false;
                if (!TryTuned(key, out lane) || !PromptOffered(offered, lane))
                {
                    lane = candidates[0];
                    if (CanTune)
                    {
                        lane = MeasureExperts(key, candidates[..count].ToArray(), prompt, grouped, x, offsets, weights, y, rows, most, k, n);
                        measured = true;
                    }
                }

                if (Reported(weights[0], 1, most, key, measured, out int[]? open))
                {
                    string name = $"{PromptName(lane, prompt)} (of {count} lanes)";
                    ProductRoutes.Chose(Kind, string.Create(CultureInfo.InvariantCulture,
                        $"described ({description.Values} values in {description.Bytes} bytes) {most}x{k}->{n}, {weights.Length} experts' products, at most {most} rows an expert"),
                        open is null ? name : OpenSaid(name, open));
                }
            }

            try
            {
                return RunExperts(lane, prompt, grouped, x, offsets, weights, y, rows, most, k, n, most);
            }
            catch (KernelUnavailableException refused) when (OwnRefusal(refused))
            {
                if (!WithdrawPromptLane(grouped, lane))
                {
                    throw;
                }
            }
        }
    }

    // The experts' measured choice's key: the rows an expert takes at most (by class past a decoding step's), the shape, the
    // lanes' count, the experts' and the description's number.
    private static VulkanTuneKey ExpertsKey(TypeDescription description, int most, int n, int k, int count, int experts) =>
        new(VulkanTuneOp.ProductRoute, 8000, most <= 8 ? most : TuneSizes.Class(most), n, k, count, experts, VulkanTypePlan.Of(description).KeyNumber);

    /// <summary>Tests: the name of the experts' cooperative_matrix2 int8 lane's kernel of a description, or null where it is not made here.</summary>
    internal string? ExpertCoop2NameForTests(TypeDescription description) =>
        PromptOf(description) is { Any: true } prompt ? Kept(VulkanTypePlan.Of(description)).Form(VulkanForm.Experts, () => MakeExpertKernels(prompt)).Coop2?.Name : null;

    /// <summary>Tests: the lanes the experts' products of depth <paramref name="k"/> are offered (withdrawn ones among them).</summary>
    internal int[] ExpertLanesForTests(TypeDescription description, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        return PromptOf(description) is { Any: true } prompt ? candidates[..AddPrompt(prompt, k, candidates, experts: true)].ToArray() : [];
    }

    /// <summary>Tests: the cooperative_matrix2 int8 lane's number.</summary>
    internal const int Coop2LaneForTests = Coop2Lane;

    // Tests: the key of the experts' products of the shape (every lane offered counted), or null where fewer than two are.
    private VulkanTuneKey? ExpertsKeyForTests(TypeDescription description, int most, int n, int k, int experts) =>
        ExpertLanesForTests(description, k) is { Length: > 1 } lanes ? ExpertsKey(description, most, n, k, lanes.Length, experts) : null;

    /// <summary>Tests: the measured choice of the experts' products of the shape, or null where none is known.</summary>
    internal int? ExpertsChoiceForTests(TypeDescription description, int most, int n, int k, int experts) =>
        ExpertsKeyForTests(description, most, n, k, experts) is { } key && TryTuned(key, out int choice) ? choice : null;

    /// <summary>Tests: stores <paramref name="choice"/> as the measured choice of the experts' products of the shape; false where fewer than two lanes are offered.</summary>
    internal bool StoreExpertsChoiceForTests(TypeDescription description, int most, int n, int k, int experts, int choice)
    {
        if (ExpertsKeyForTests(description, most, n, k, experts) is not { } key)
        {
            return false;
        }

        SetTunedForTests(key, choice);
        return true;
    }

    // Measures the lanes over the experts, y replaced by scratch. Kept apart so the usual calls make no closure. At most 8
    // rows an expert (a decoding step's): timed replayed over copies of the experts' weights rotated past the L2, a tie
    // re-timed in that replay (CUDA's experts likewise); more, cold. The clearly slower lanes are left out on parts of the
    // rows each expert takes (VulkanParts: the grid over each expert's first rows, the routing's offsets as they are, so
    // a part is every expert's first rows of the same routing).
    private int MeasureExperts(VulkanTuneKey key, int[] candidates, PromptKernels prompt, ExpertKernels grouped, Storage x, Storage offsets, Storage[] weights, Storage y,
        int rows, int most, int k, int n) =>
        TuneWithScratch(key, candidates, 0, [x, offsets, y], 1UL << 2, (lane, s) => RunExperts(lane, prompt, grouped, s[0], s[1], weights, s[2], rows, most, k, n, most),
            replayOf: most > DecodeRows ? null
                : s => new VulkanReplay(weights, (lane, copies) => RunExperts(lane, prompt, grouped, s[0], s[1], copies, s[2], rows, most, k, n, most)),
            partsOf: s => new VulkanParts(most, "rows an expert", static (_, _) => true,
                (lane, part) => RunExperts(lane, prompt, grouped, s[0], s[1], weights, s[2], rows, most, k, n, part)));

    // Every prompt lane's kernel made over one expert's rows, for the lanes the type's prompt kernels have.
    private static ExpertKernels MakeExpertKernels(PromptKernels prompt)
    {
        var tiles = new VulkanKernel?[prompt.Tiles.Length];
        for (int shape = 0; shape < tiles.Length; shape++)
        {
            tiles[shape] = prompt.Tiles[shape] is null ? null : Kernel(VulkanKernels.PromptTile(prompt.Kind, shape, grouped: true), defaultSubgroupSize: false);
        }

        var decodeTiles = new VulkanKernel?[prompt.DecodeTiles.Length];
        for (int shape = 0; shape < decodeTiles.Length; shape++)
        {
            decodeTiles[shape] = prompt.DecodeTiles[shape] is null || prompt.Reader is not { } reader ? null
                : Kernel(VulkanKernels.DecodeTile(reader, shape, grouped: true), defaultSubgroupSize: false);
        }

        var terms = prompt.TermSpec is { } spec ? Kernel(VulkanKernels.PromptTerms(spec with { Grouped = true }), defaultSubgroupSize: true) : null;
        var coop2Terms = prompt.Coop2TermSpec is { } termSpec ? Kernel(VulkanKernels.PromptTerms2(termSpec with { Grouped = true }), defaultSubgroupSize: true) : null;
        var dotTiles = new VulkanKernel?[prompt.DotTiles.Length];
        for (int shape = 0; shape < dotTiles.Length; shape++)
        {
            dotTiles[shape] = prompt.DotTiles[shape] is null || prompt.Reader is not { } reader ? null
                : Kernel(VulkanKernels.DotTile(reader, shape, grouped: true), defaultSubgroupSize: false);
        }

        var s8 = prompt is { S8Spec: { } s8Spec, Reader: { } s8Reader } ? Kernel(VulkanKernels.S8Tile(s8Reader, s8Spec with { Grouped = true }), defaultSubgroupSize: true) : null;
        var coop2 = prompt is { Coop2Spec: { } coop2Spec, Reader: { } coop2Reader }
            ? Kernel(VulkanKernels.Coop2Tile(coop2Reader, coop2Spec with { Grouped = true }), defaultSubgroupSize: true) : null;
        return new ExpertKernels(tiles, decodeTiles, terms, dotTiles, s8, coop2, coop2Terms);
    }

    // One lane over every expert: a dispatch an expert, its grid for `grid` rows (`most`; a measurement's part fewer: each
    // expert's first rows, the workgroups past an expert's rows ending at once as they do; the lanes over x's int8 digits:
    // x's `rows` written as its digits once, every expert's rows read from them).
    private bool RunExperts(int lane, PromptKernels prompt, ExpertKernels grouped, Storage x, Storage offsets, Storage[] weights, Storage y, int rows, int most, int k, int n,
        int grid)
    {
        if ((uint)(lane - DotTileLane) < (uint)grouped.DotTiles.Length)
        {
            return DotTileTakes(prompt, k) && ExpertsOnDigits(grouped.DotTiles[lane - DotTileLane], 4 * VulkanKernels.DotTileRows[lane - DotTileLane], VulkanKernels.DecodeTileColumns,
                prompt.Reader!, x, offsets, weights, y, rows, grid, k, n);
        }

        if (lane == S8Lane)
        {
            return S8Takes(prompt, k) && ExpertsOnDigits(grouped.S8, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock, prompt.Reader!, x, offsets, weights, y, rows, grid, k, n);
        }

        if (lane == Coop2Lane)
        {
            return Coop2Takes(prompt, k) && ExpertsOnDigits(grouped.Coop2, VulkanKernels.Coop2Edge, VulkanKernels.Coop2Edge, prompt.Reader!, x, offsets, weights, y, rows, grid, k, n);
        }

        VulkanKernel? kernel;
        int tileRows, columns;
        uint rowBytes = 0;
        bool decode = false;
        if (lane == PromptTermLane)
        {
            (kernel, tileRows, columns) = (grouped.Terms, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock);
        }
        else if (lane == Coop2TermLane)
        {
            (kernel, tileRows, columns) = (grouped.Coop2Terms, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock);
        }
        else if ((uint)(lane - DecodeTileLane) < (uint)grouped.DecodeTiles.Length && prompt.Reader is { } reader && k % reader.PatternValues == 0)
        {
            int shape = lane - DecodeTileLane;
            (kernel, tileRows, columns) = (grouped.DecodeTiles[shape], 4 * VulkanKernels.DecodeTileRows[shape], VulkanKernels.DecodeTileColumns);
            (rowBytes, decode) = ((uint)((long)k / reader.Description.UnitValues * reader.Description.UnitBytes), true);
        }
        else if ((uint)(lane - PromptTileLane) < (uint)grouped.Tiles.Length)
        {
            int shape = lane - PromptTileLane;
            (kernel, tileRows, columns) = (grouped.Tiles[shape], VulkanKernels.PromptTiles[shape].Rows, VulkanKernels.PromptTiles[shape].Columns);
        }
        else
        {
            return false;
        }

        long groupsX = (n + (long)columns - 1) / columns, groupsY = (grid + (long)tileRows - 1) / tileRows;
        if (kernel is null || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY)
        {
            return false;
        }

        Span<byte> bytes = stackalloc byte[20];
        for (int e = 0; e < weights.Length; e++)
        {
            var push = new Push(bytes).I(most).I(n).I(k);
            if (decode)
            {
                push = push.U(rowBytes);
            }

            DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [x, weights[e], y, offsets], push.I(e).Bytes);
        }

        return true;
    }

    /// <summary>The lanes the experts' products of a description have at depth <paramref name="k"/> (their measured choice's candidates), for a check to run each.</summary>
    internal int ExpertWays(TypeDescription description, int k)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        return PromptOf(description) is { Any: true } prompt ? AddPrompt(prompt, k, candidates, experts: true) : 0;
    }

    /// <summary>Runs lane <paramref name="way"/> of the experts' products (<see cref="ExpertWays"/>): its name, or null where it does not run here.</summary>
    internal string? ExpertWay(int way, Storage x, Storage offsets, Storage[] weights, Storage y, int rows, int most, int k, int n)
    {
        Span<int> candidates = stackalloc int[PromptLanesMost];
        if (!ExpertsTaken(x, offsets, weights, y, rows, most, k, n) || PromptOf(weights[0].Description!) is not { } prompt || way < 0
            || way >= AddPrompt(prompt, k, candidates, experts: true))
        {
            return null;
        }

        var grouped = Kept(VulkanTypePlan.Of(weights[0].Description!)).Form(VulkanForm.Experts, () => MakeExpertKernels(prompt));
        return RunExperts(candidates[way], prompt, grouped, x, offsets, weights, y, rows, most, k, n, most) ? PromptName(candidates[way], prompt) : null;
    }

    // An int8 lane over every expert (`tileRows` of x by `tileColumns` of W a workgroup, the grid for `grid` rows): x's rows
    // written in XDigitFormat once (the digits the type's gate asks for, the chunk sums where the description has minimums)
    // into storages of the call, then a dispatch an expert over them (m pushed as x's rows: the digits' planes). False where
    // its kernel is not made here, its grid passes the device's workgroup counts or a row's bytes pass 32-bit offsets.
    private bool ExpertsOnDigits(VulkanKernel? kernel, int tileRows, int tileColumns, VulkanReader reader, Storage x, Storage offsets, Storage[] weights, Storage y,
        int rows, int grid, int k, int n)
    {
        long groupsX = (n + (long)tileColumns - 1) / tileColumns, groupsY = (grid + (long)tileRows - 1) / tileRows;
        long rowBytes = (long)k / reader.Description.UnitValues * reader.Description.UnitBytes;
        var narrow = reader.Narrow!;
        bool mins = reader.MinStep > 0;
        var format = new XDigitFormat(narrow.Digits, mins ? narrow.Chunk : 0);
        if (kernel is null || groupsX > Limits.MaxGroupsX || groupsY > Limits.MaxGroupsY || rowBytes * n > uint.MaxValue || format.DigitWords(rows, k) > int.MaxValue)
        {
            return false;
        }

        foreach (var w in weights)
        {
            if (rowBytes * n > w.Length * 4L)
            {
                return false;
            }
        }

        var digits = Allocate((int)format.DigitWords(rows, k), zeroed: false);
        var scales = Allocate((int)format.ScaleCount(rows, k), zeroed: false);
        var sums = mins ? Allocate((int)format.SumCount(rows, k), zeroed: false) : null;
        try
        {
            if (!XDigits(x, digits, scales, sums, rows, k, format))
            {
                return false;
            }

            Span<byte> bytes = stackalloc byte[20];
            for (int e = 0; e < weights.Length; e++)
            {
                var push = new Push(bytes).I(rows).I(n).I(k).U((uint)rowBytes).I(e).Bytes;
                if (sums is null)
                {
                    DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [digits, scales, weights[e], y, offsets], push);
                }
                else
                {
                    DispatchKernel(kernel, (uint)groupsX, (uint)groupsY, 1, [digits, scales, sums, weights[e], y, offsets], push);
                }
            }

            return true;
        }
        finally
        {
            digits.Release();
            scales.Release();
            sums?.Release();
        }
    }
}
