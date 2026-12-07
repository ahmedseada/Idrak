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
// those StoredMatMul has at the shape, in its order. The gate/up pair: the gates' products into a kept scratch, the ups'
// into the hidden rows, then the gated activation over them (each expert's rows its own products', as the contract asks).
// Every expert's weight of one description; anything else the host's.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>A type's prompt kernels over one expert's rows (its plan's <see cref="VulkanForm.Experts"/> slot), lane for lane as <see cref="PromptKernels"/>.</summary>
    internal sealed class ExpertKernels(VulkanKernel?[] tiles, VulkanKernel?[] decodeTiles, VulkanKernel? terms)
    {
        /// <summary>The float tile's grouped kernels by shape.</summary>
        public VulkanKernel?[] Tiles => tiles;

        /// <summary>The decode tile's grouped kernels by shape.</summary>
        public VulkanKernel?[] DecodeTiles => decodeTiles;

        /// <summary>The term lane's grouped kernel.</summary>
        public VulkanKernel? Terms => terms;
    }

    // The gates' products of an expert gate/up pair, kept for the next call.
    private readonly KeptScratch _expertGates = new();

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

    // The experts' products by the measured lane; false where they do not run here.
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
        int count = AddPrompt(prompt, k, candidates, experts: true);
        if (count == 0)
        {
            return false;
        }

        int lane = candidates[0];
        if (count > 1)
        {
            var key = new VulkanTuneKey(VulkanTuneOp.ProductRoute, 8000, most <= 8 ? most : TuneSizes.Class(most), n, k, count, weights.Length,
                VulkanTypePlan.Of(description).KeyNumber);
            if (!TryTuned(key, out lane) || candidates[..count].IndexOf(lane) < 0)
            {
                lane = candidates[0];
                if (CanTune)
                {
                    lane = MeasureExperts(key, candidates[..count].ToArray(), prompt, grouped, x, offsets, weights, y, most, k, n);
                    ProductRoutes.Chose(Kind, string.Create(CultureInfo.InvariantCulture,
                        $"described ({description.Values} values in {description.Bytes} bytes) {most}x{k}->{n}, {weights.Length} experts' products, at most {most} rows an expert"),
                        $"{PromptName(lane, prompt)} (of {count} lanes)");
                }
            }
        }

        return RunExperts(lane, prompt, grouped, x, offsets, weights, y, most, k, n);
    }

    // Measures the lanes over the experts, y replaced by scratch. Kept apart so the usual calls make no closure.
    private int MeasureExperts(VulkanTuneKey key, int[] candidates, PromptKernels prompt, ExpertKernels grouped, Storage x, Storage offsets, Storage[] weights, Storage y,
        int most, int k, int n) =>
        TuneWithScratch(key, candidates, candidates[0], [x, offsets, y], 1UL << 2, (lane, s) => RunExperts(lane, prompt, grouped, s[0], s[1], weights, s[2], most, k, n));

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
        return new ExpertKernels(tiles, decodeTiles, terms);
    }

    // One lane over every expert: a dispatch an expert, its grid for `most` rows.
    private bool RunExperts(int lane, PromptKernels prompt, ExpertKernels grouped, Storage x, Storage offsets, Storage[] weights, Storage y, int most, int k, int n)
    {
        VulkanKernel? kernel;
        int rows, columns;
        uint rowBytes = 0;
        bool decode = false;
        if (lane == PromptTermLane)
        {
            (kernel, rows, columns) = (grouped.Terms, VulkanKernels.CoopBlock, VulkanKernels.CoopBlock);
        }
        else if ((uint)(lane - DecodeTileLane) < (uint)grouped.DecodeTiles.Length && prompt.Reader is { } reader && k % reader.PatternValues == 0)
        {
            int shape = lane - DecodeTileLane;
            (kernel, rows, columns) = (grouped.DecodeTiles[shape], 4 * VulkanKernels.DecodeTileRows[shape], VulkanKernels.DecodeTileColumns);
            (rowBytes, decode) = ((uint)((long)k / reader.Description.UnitValues * reader.Description.UnitBytes), true);
        }
        else if ((uint)(lane - PromptTileLane) < (uint)grouped.Tiles.Length)
        {
            int shape = lane - PromptTileLane;
            (kernel, rows, columns) = (grouped.Tiles[shape], VulkanKernels.PromptTiles[shape].Rows, VulkanKernels.PromptTiles[shape].Columns);
        }
        else
        {
            return false;
        }

        long groupsX = (n + (long)columns - 1) / columns, groupsY = (most + (long)rows - 1) / rows;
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
}
