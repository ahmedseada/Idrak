// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Operations;

namespace Idrak.Gpu.Vulkan;

// Prompt processing (many rows at once) as kernels: attention over many query rows (attention_tiled, with each row's
// log-sum-exp for training) and the products through packed weights for many rows (int8_gemm, int4_gemm, bf16_gemm).
// Which kernel serves a shape is measured on the device, as the other choices (VulkanBackend.KernelTuning.cs): the tiled
// kernels at each candidate width against what ran before them (the decoding attention; the few-rows packed kernels,
// or expanding the weights to float32 for the float product), and the cooperative-matrix kernel where the device has
// cooperative matrices (VulkanBackend.Matrix.cs), so a device where the older path is faster keeps it.
internal sealed partial class VulkanBackend
{
    /// <summary>Tests and benchmarks only: the attention for many rows, tiled (true) or the decoding kernel (false), instead of the measured choice.</summary>
    internal static bool? TiledAttentionKernel { get; set; }

    /// <summary>Tests and benchmarks only: the prompt-sized packed product (0 the few-rows kernels, 1 expanding the weights, 2 the tiled kernel, 3 cooperative matrices, 4 the reduced-precision cooperative matrices where MixedPrecision asks for reduced precision) instead of the measured choice.</summary>
    internal static int? PackedPromptKernel { get; set; }

    // The choices' own part (WithWidth adds the width).
    private const int TiledDecode = 1, TiledKernel = 2;
    private const int PromptFewRows = 1, PromptExpand = 2, PromptTiled = 3, PromptCoop = 4, PromptMixed = 5;

    // ------------------------------------------------------------------ attention over many rows

    public override void AttentionTiledKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        if (dim <= 0 || dim > VulkanKernels.AttentionMaxDim || steps <= 0 || !Fit(q, keys, values, position, y) || logSumExp is not null && !Fit(logSumExp))
        {
            base.AttentionTiledKernel(q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        int rows = heads * rowsPerHead;
        if (rows <= 0)
        {
            return;
        }

        bool lse = logSumExp is not null;
        Span<Storage> all = [q, keys, values, position, y, logSumExp ?? y];
        var storages = lse ? all : all[..5];
        int fallback = WithWidth(Width, TiledKernel);
        int choice;
        if (TiledAttentionKernel is bool forced)
        {
            choice = forced || lse ? fallback : WithWidth(Width, TiledDecode);
        }
        else
        {
            // A window shorter than the capacity under a key of its own (variants 2 and 3, the window last).
            bool windowed = variant.Window > 0 && variant.Window < capacity;
            var key = windowed
                ? new VulkanTuneKey(VulkanTuneOp.TiledAttention, lse ? 3 : 2, rows, rowsPerHead, steps, capacity, dim, variant.Window)
                : new VulkanTuneKey(VulkanTuneOp.TiledAttention, lse ? 1 : 0, rows, rowsPerHead, steps, capacity, dim);
            if (!TryTuned(key, out choice) || !TiledAttentionValid(choice, lse))
            {
                choice = fallback;
                if (CanTune)
                {
                    choice = TuneTiledAttention(key, storages.ToArray(), fallback, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                }
            }
        }

        RunTiledAttention(choice, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // Whether a choice (a stored one too) can run here: the tiled kernel at a candidate width, or the decoding kernel
    // where no log-sum-exp is asked for.
    private bool TiledAttentionValid(int choice, bool lse) => (choice & Rest) switch
    {
        TiledKernel => Array.IndexOf(CandidateWidths, WidthOf(choice)) >= 0,
        TiledDecode => !lse,
        _ => false,
    };

    // Measures the tiled kernel at each candidate width (and the decoding kernel without a log-sum-exp) over a nearly
    // full cache: the position read from a scratch storage holding capacity - steps, so the last row sees every position
    // (where attention costs most), the outputs written to scratch storages. The decoding kernel's own choice (its
    // splits) is settled first, outside the timing.
    private int TuneTiledAttention(VulkanTuneKey key, Storage[] storages, int fallback, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant)
    {
        bool lse = storages.Length == 6;
        var candidates = CandidateWidths.Select(w => WithWidth(w, TiledKernel)).ToList();
        if (!lse)
        {
            candidates.Add(WithWidth(Width, TiledDecode));
        }

        int chosen = fallback;
        int[] lengths = [0, 0, 0, 1, storages[4].Length, .. lse ? new[] { storages[5].Length } : []];
        WithScratch(lengths, scratch =>
        {
            Fill(scratch[3], 1, Math.Max(0, capacity - steps));
            var bound = new Storage[storages.Length];
            for (int i = 0; i < bound.Length; i++)
            {
                bound[i] = scratch[i] ?? storages[i];
            }

            void Run(int c) => RunTiledAttention(c, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            bool settled = lse || Settle(key, WithWidth(Width, TiledDecode), fallback, Run);
            chosen = Tune(key, [.. candidates], fallback, Run, settled);
        });
        return chosen;
    }

    // Runs attention for many rows with `choice`: the decoding kernel, or the tiled kernel at its width (a workgroup per
    // block of TiledAttentionRows rows of a head, at most what the device takes; the kernel loops over the rest).
    private void RunTiledAttention(int choice, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant)
    {
        if ((choice & Rest) == TiledDecode)
        {
            Attend("attention_decode", 0, storages[..5], heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        int width = WidthOf(choice), rowsPerBlock = VulkanKernels.TiledAttentionRows(width);
        long blocks = (long)heads * ((rowsPerHead + rowsPerBlock - 1) / rowsPerBlock);
        Span<byte> b = stackalloc byte[32];
        var push = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(variant.Window).F(variant.Softcap).Bytes;

        RunAt(storages.Length == 6 ? "attention_tiled_lse" : "attention_tiled", width, RowGroups(blocks), 1, 1, storages, push);
    }

    // ------------------------------------------------------------------ packed products for many rows

    bool IFusedPackedKernels.PackedMatMulLarge(PackedFormat format, Storage x, Storage packed, Storage? scales, Storage y, int m, int n, int k)
    {
        var f = (VulkanKernels.PackedFormat)(int)format;
        if (m < 1 || n < 1 || k < 1 || f != VulkanKernels.PackedFormat.BFloat16 && scales is null || !FitPacked(x, packed, scales, y))
        {
            return false;
        }

        // Every choice runs here, expanding the weights too: the caller's own expansion would scale int8's weights before
        // the product, against the one order of the prompt-sized products (VulkanKernels.Order.cs).
        int choice = PromptChoice(f, x, packed, scales, y, m, n, k);
        return choice != 0 && RunPrompt(choice, f, x, packed, scales, y, m, n, k);
    }

    // y = x · w for a packed product given to Int4MatMul or BFloat16MatMul (whose callers have no expanding path of their
    // own): above the few-rows limit, the measured prompt path (expansion included); else, or when that cannot run, the
    // few-rows kernels. False when nothing fits the device (the caller falls back).
    private bool PackedRows(VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales, Storage y, int m, int n, int k)
    {
        if (m > Capabilities.FewRows && n > 0 && k > 0 && FitPacked(x, weights, scales, y))   // larger weights: the windowed few-rows path
        {
            int choice = PromptChoice(format, x, weights, scales, y, m, n, k);
            if (choice != 0 && RunPrompt(choice, format, x, weights, scales, y, m, n, k))
            {
                return true;
            }
        }

        return PackedProduct(format, x, weights, scales, y, m, n, k);
    }

    private bool FitPacked(Storage x, Storage packed, Storage? scales, Storage y) => scales is null ? Fit(x, packed, y) : Fit(x, packed, scales, y);

    // The path of a prompt-sized packed product (0 when none can run): measured per shape among the tiled kernel at each
    // candidate width, the few-rows kernels and expanding the weights. The formula's choice (kept while nothing is
    // measured) is the few-rows kernels where they run: what int4 and bfloat16 products ran before, and faster than
    // expanding int8 weights on the device measured (a CPU driver, where they also beat the tiled kernel up to 128 rows);
    // the tiled kernel reads each weight once per block of PackedGemmEdge rows instead of once per 8, which the
    // measurement finds where it pays.
    private int PromptChoice(VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales, Storage y, int m, int n, int k)
    {
        // Reduced precision (MixedPrecision): the single-pass cooperative-matrix kernel where it can run, measured against
        // the float32 choice under a key of its own (VulkanBackend.Matrix.cs).
        const int Block = VulkanKernels.CoopBlock;
        bool mixedFits = (n + Block - 1) / Block <= Limits.MaxGroupsX && (m + Block - 1) / Block <= Limits.MaxGroupsY && MixedKernel(format) is not null;
        int mixed = WithWidth(Width, PromptMixed);
        if (PackedPromptKernel == 4 && mixedFits)
        {
            return mixed;
        }

        int choice = Float32PromptChoice(format, x, weights, scales, y, m, n, k);
        if (choice != 0 && MixedPrecision.Current != MatMulPrecision.Float32 && MixedKernel(format) is null)
        {
            // No kernel of the asked type here: float32, counted (ReducedPrecision).
            ReducedPrecision.InFloat32(this, Ops.PackedMatMulLarge, (long)m * k + (long)k * n);
        }

        if (choice == 0 || !mixedFits || PackedPromptKernel is not null)
        {
            return choice;
        }

        var key = new VulkanTuneKey(VulkanTuneOp.MixedPackedPrompt, (int)format, m, n, k);
        if (TryTuned(key, out int decided) && decided is 0 or 1)
        {
            return decided == 1 ? mixed : choice;
        }

        if (!CanTune)
        {
            return choice;
        }

        return MeasureMixedPrompt(key, choice, mixed, format, x, weights, scales, y, m, n, k) == 1 ? mixed : choice;
    }

    // Measures the float32 choice (0) against the reduced-precision kernel (1) on a scratch output, apart from
    // PromptChoice so its usual calls make no closure.
    private int MeasureMixedPrompt(VulkanTuneKey key, int choice, int mixed, VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales,
        Storage y, int m, int n, int k)
    {
        int decided = 0;
        WithScratch([y.Length], scratch =>
            decided = Tune(key, [0, 1], 0, c => RunPrompt(c == 1 ? mixed : choice, format, x, weights, scales, scratch[0], m, n, k)));
        return decided;
    }

    // PromptChoice as float32 products choose it (the reduced-precision kernel aside).
    private int Float32PromptChoice(VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales, Storage y, int m, int n, int k)
    {
        Span<int> buffer = stackalloc int[PromptCandidatesMost];
        var candidates = PromptCandidates(format, m, n, k, PackedWindowRows(format, weights, scales, m, n, k) != 0, buffer);
        if (candidates.Length == 0)
        {
            return 0;
        }

        int fallback = candidates.IndexOf(WithWidth(Width, PromptFewRows)) >= 0 ? WithWidth(Width, PromptFewRows)
            : candidates.IndexOf(WithWidth(Width, PromptTiled)) >= 0 ? WithWidth(Width, PromptTiled) : candidates[0];
        if (PackedPromptKernel is int forced)
        {
            if (forced == 4)
            {
                return fallback;                                               // the reduced-precision kernel, where it cannot run
            }

            int wanted = WithWidth(Width, forced switch { 0 => PromptFewRows, 1 => PromptExpand, 2 => PromptTiled, _ => PromptCoop });
            return candidates.IndexOf(wanted) >= 0 ? wanted : fallback;
        }

        var key = new VulkanTuneKey(VulkanTuneOp.PackedPrompt, (int)format, m, n, k);
        if (TryTuned(key, out int choice) && candidates.IndexOf(choice) >= 0)
        {
            return choice;
        }

        if (!CanTune)
        {
            return fallback;
        }

        return MeasurePrompt(key, candidates.ToArray(), fallback, format, x, weights, scales, y, m, n, k);
    }

    // Measures a prompt-sized packed product's candidates, apart from Float32PromptChoice so its usual calls make no
    // closure. The other paths' own choices (k splits, product kernels) are settled first, outside the timing; every
    // candidate writes a scratch output.
    private int MeasurePrompt(VulkanTuneKey key, int[] candidates, int fallback, VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales,
        Storage y, int m, int n, int k)
    {
        int choice = fallback;
        WithScratch([y.Length], scratch =>
        {
            void Run(int c) => RunPrompt(c, format, x, weights, scales, scratch[0], m, n, k);
            bool settled = true;
            foreach (int c in candidates)
            {
                settled &= (c & Rest) is PromptTiled or PromptCoop || Settle(key, c, fallback, Run);
            }

            choice = Tune(key, candidates, fallback, Run, settled);
        });
        return choice;
    }

    // Candidates of a prompt-sized packed product that can run here: the tiled kernel at each candidate width whose
    // blocks the device's workgroup counts take, the few-rows kernels in the prompt-sized products' order when their
    // blocks fit and the weights fit one binding (`windowed`: they do not), expanding the weights when a float copy fits
    // one storage, the cooperative-matrix kernel where the device has one, its blocks fit and the product fills one
    // (FillsMatrixBlock; a test's forced kernel runs on any size); written to `into` (PromptCandidatesMost long).
    private ReadOnlySpan<int> PromptCandidates(VulkanKernels.PackedFormat format, int m, int n, int k, bool windowed, Span<int> into)
    {
        int count = 0;
        foreach (int width in CandidateWidths)
        {
            int edge = VulkanKernels.PackedGemmEdge(width);
            if ((n + edge - 1) / edge <= Limits.MaxGroupsX && (m + edge - 1) / edge <= Limits.MaxGroupsY)
            {
                into[count++] = WithWidth(width, PromptTiled);
            }
        }

        if (!windowed && PromptRowsVariant(format, m, n) >= 0)
        {
            into[count++] = WithWidth(Width, PromptFewRows);
        }

        if ((long)k * n <= int.MaxValue && BlockBytes(k * n) <= MaxStorageBytes)
        {
            into[count++] = WithWidth(Width, PromptExpand);
        }

        const int Block = VulkanKernels.CoopBlock;
        if ((n + Block - 1) / Block <= Limits.MaxGroupsX && (m + Block - 1) / Block <= Limits.MaxGroupsY && CoopKernel(format) is not null
            && (PackedPromptKernel is not null || FillsMatrixBlock(m, n)))
        {
            into[count++] = WithWidth(Width, PromptCoop);
        }

        return into[..count];
    }

    // Candidates of a prompt-sized packed product at most: the tiled kernel at each candidate width (at most three:
    // CandidateWidths), the few-rows kernels, expanding the weights, the cooperative-matrix kernel.
    private const int PromptCandidatesMost = 3 + 3;

    // The word variant the few-rows kernels take for a prompt-sized product at the device's width (the first whose column
    // blocks and row blocks the device's workgroup counts take), or -1.
    private int PromptRowsVariant(VulkanKernels.PackedFormat format, int m, int n)
    {
        int rows = VulkanKernels.GemvRowBlocks[GemvBlock(m)];
        for (int v = 0; v < VulkanKernels.GemvWordCounts.Length; v++)
        {
            int slices = Width / VulkanKernels.GemvWordCounts[v];
            if (GemvValid(WithWidth(Width, 8 + v), VulkanKernels.ColumnsPerWord(format), n) && ((long)(m + rows - 1) / rows + slices - 1) / slices <= Limits.MaxGroupsZ)
            {
                return v;
            }
        }

        return -1;
    }

    // The few-rows kernels in the prompt-sized products' order (VulkanKernels.Order.cs): sequential mode, every term
    // along k in turn (one leaf of all of k, one split), each slice of a workgroup on its own block of rows of x. False
    // when they cannot run (weights larger than a binding, no variant fits).
    private bool RunPromptRows(VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales, Storage y, int m, int n, int k)
    {
        int variant = PromptRowsVariant(format, m, n);
        if (variant < 0 || PackedWindowRows(format, weights, scales, m, n, k) != 0)
        {
            return false;
        }

        int block = GemvBlock(m), rows = VulkanKernels.GemvRowBlocks[block], words = VulkanKernels.GemvWordCounts[variant], slices = Width / words;
        int perWord = VulkanKernels.ColumnsPerWord(format);
        uint columnBlocks = (uint)(((long)(n + perWord - 1) / perWord + words - 1) / words);
        uint groups = (uint)(((m + rows - 1) / rows + slices - 1) / slices);
        int leaf = (int)Math.Min(int.MaxValue / 2, ((long)k + VulkanKernels.GemvChunkAlign - 1) / VulkanKernels.GemvChunkAlign * VulkanKernels.GemvChunkAlign);
        string kernel = GemvKernelNames[((int)format * VulkanKernels.GemvRowBlocks.Length + block) * VulkanKernels.GemvWordCounts.Length + variant];
        Span<byte> b = stackalloc byte[32];
        var push = new Push(b).I(m).I(n).I(k).I(leaf).I(0).I(1).I(leaf).I(1).Bytes;
        if (scales is null)
        {
            Run(kernel, columnBlocks, 1, groups, [x, weights, y], push);
        }
        else
        {
            Run(kernel, columnBlocks, 1, groups, [x, weights, scales, y], push);
        }

        return true;
    }

    // The product over the weights as float32, a piece of outputs at a time (PackedProducts): no more than a piece of them is
    // expanded at once. Apart from RunPrompt so its usual calls make no closure.
    private bool RunExpanded(VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales, Storage y, int m, int n, int k) =>
        Abstraction.Generation.PackedProducts.ByOutputs(this, (PackedFormat)(int)format, weights, scales, y, m, n, k, (part, partScales, output, columns) =>
        {
            var w = Allocate(checked(k * columns), zeroed: false);
            try
            {
                switch (format)
                {
                    case VulkanKernels.PackedFormat.Int8:
                        // The weights unscaled through the product, then the column scales on the finished sums.
                        if (!Int8Expand(part, partScales!, w, k, columns))
                        {
                            return false;
                        }

                        BatchedMatMul(x, w, output, 1, m, columns, k, false, false, 0f);
                        Span<byte> scaled = stackalloc byte[8];
                        Grid("scale_columns", (long)m * columns, [partScales!, output], new Push(scaled).I(m * columns).I(columns).Bytes);
                        return true;
                    case VulkanKernels.PackedFormat.Int4:
                        Int4Dequantize(part, partScales!, w, k, columns);
                        break;
                    default:
                        BFloat16Dequantize(part, w, k, columns);
                        break;
                }

                BatchedMatMul(x, w, output, 1, m, columns, k, false, false, 0f);
                return true;
            }
            finally
            {
                w.Release();                                                   // reused in queue order
            }
        });

    // Runs a prompt-sized packed product with `choice`; false when the few-rows kernels cannot take it.
    private bool RunPrompt(int choice, VulkanKernels.PackedFormat format, Storage x, Storage weights, Storage? scales, Storage y, int m, int n, int k)
    {
        switch (choice & Rest)
        {
            case PromptFewRows:
                return RunPromptRows(format, x, weights, scales, y, m, n, k);
            case PromptExpand:
                return RunExpanded(format, x, weights, scales, y, m, n, k);
            case PromptCoop or PromptMixed:
                const int Block = VulkanKernels.CoopBlock;
                Span<byte> pushed = stackalloc byte[12];
                var coopPush = new Push(pushed).I(m).I(n).I(k).Bytes;
                var coop = (choice & Rest) == PromptCoop ? CoopKernel(format)! : MixedKernel(format)!;
                uint blocksX = (uint)((n + Block - 1) / Block), blocksY = (uint)((m + Block - 1) / Block);
                if (scales is null)
                {
                    DispatchKernel(coop, blocksX, blocksY, 1, [x, weights, y], coopPush);
                }
                else
                {
                    DispatchKernel(coop, blocksX, blocksY, 1, [x, weights, scales, y], coopPush);
                }

                return true;
            default:
                int width = WidthOf(choice), edge = VulkanKernels.PackedGemmEdge(width);
                Span<byte> b = stackalloc byte[12];
                var push = new Push(b).I(m).I(n).I(k).Bytes;
                uint groupsX = (uint)((n + edge - 1) / edge), groupsY = (uint)((m + edge - 1) / edge);
                string kernel = VulkanKernels.PackedGemmName(format);
                if (scales is null)
                {
                    RunAt(kernel, width, groupsX, groupsY, 1, [x, weights, y], push);
                }
                else
                {
                    RunAt(kernel, width, groupsX, groupsY, 1, [x, weights, scales, y], push);
                }

                return true;
        }
    }
}
