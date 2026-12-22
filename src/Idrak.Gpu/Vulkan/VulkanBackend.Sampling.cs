// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Vulkan;

// The operations of a decoding step that used to run on the host (VulkanKernels.Sampling.cs): sampling, penalties, the
// token history, and the queries' and keys' normalization with rotary positions. With them a decoding step queues only
// device work: the host waits for the device when it reads the sampled tokens, not on every token.
internal sealed partial class VulkanBackend
{
    [ReadsStored(nameof(ids), nameof(history), nameof(length))]
    public override void HistoryPushKernel(Storage ids, Storage history, Storage length, int rows, int capacity)
    {
        if (!Fit(ids, history, length))
        {
            base.HistoryPushKernel(ids, history, length, rows, capacity);
            return;
        }

        if (rows > 0 && IndexWords(ids) != IndexWords(history) && (IndexWords(ids) || FloatIds(ids)) && (IndexWords(history) || FloatIds(history)))
        {
            // The ids in the history's form first, as the CPU writes an id into a history of the other form: int32 ids made
            // float values (Copy: each its nearest float), float32 ids made int32 words (truncated toward zero, NaN as -1).
            var held = IndexWords(history) ? Allocate(Idrak.Abstraction.Types.I32.Type, rows, zeroed: false) : Allocate(rows, zeroed: false);
            try
            {
                if (IndexWords(history))
                {
                    MakeIndexWords(ids, held, rows);
                }
                else
                {
                    Copy(ids, held, rows);
                }

                HistoryPushKernel(held, history, length, rows, capacity);
            }
            finally
            {
                held.Release();                                               // reused in queue order
            }

            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.HistoryPushKernel, rows, [ids, history, length], new Push(b).I(rows).I(capacity).Bytes);
    }

    [ReadsStored(nameof(history), nameof(length))]
    public override void PenalizeRowsKernel(Storage logits, Storage work, Storage history, Storage length, int rows, int vocabulary,
        int rowStride, int rowOffset, int capacity, int lastN, float repeat, float presence, float frequency)
    {
        if (!Fit(logits, work, history, length))
        {
            base.PenalizeRowsKernel(logits, work, history, length, rows, vocabulary, rowStride, rowOffset, capacity, lastN, repeat, presence, frequency);
            return;
        }

        if (rows <= 0)
        {
            return;
        }

        if (!IndexWords(history) && (!history.Typed || history.Type.Native == NativeKind.Float32))
        {
            // A float32 history's ids made int32 words first, as the CPU reads them (index_words: truncated toward zero, NaN as
            // -1, which the kernel skips as an id outside the vocabulary), the kernel reading index words.
            var words = Allocate(Idrak.Abstraction.Types.I32.Type, (long)rows * capacity, zeroed: false);
            try
            {
                MakeIndexWords(history, words, rows * capacity);
                PenalizeRowsKernel(logits, work, words, length, rows, vocabulary, rowStride, rowOffset, capacity, lastN, repeat, presence, frequency);
            }
            finally
            {
                words.Release();                                              // reused in queue order
            }

            return;
        }

        Span<byte> b = stackalloc byte[36];
        bool narrow = vocabulary <= VulkanKernels.NarrowVocabulary;          // an invocation per row, no barriers
        Run(narrow ? VulkanKernels.PenalizeRowsNarrowKernel : VulkanKernels.PenalizeRowsKernel, narrow ? GridGroups(rows) : RowGroups(rows), 1, 1, [logits, work, history, length], new Push(b).I(rows).I(vocabulary).I(rowStride).I(rowOffset)
            .I(capacity).I(Math.Min(lastN, capacity)).F(repeat).F(presence).F(frequency).Bytes);
    }

    // Top-k over a vocabulary of more than this many scores first keeps each slice's candidates (topk_candidates), so every
    // pass of the sampler reads the few tokens the cut-offs may keep instead of the whole row.
    private const int SlotVocabulary = 2 * VulkanKernels.SliceLength;

    // The formula's workgroup width of the candidate sampler for a row of `blocks` slices (its default until measured): an
    // invocation a slice (each top-k pass then reads one list an invocation), at least the narrowest width the kernels
    // take that is whole subgroups and at most the device's.
    private int CandidateSamplerWidth(int blocks) =>
        Math.Min(Width, Math.Max(NarrowestWidth, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)blocks)));

    // The narrowest workgroup width the kernels take that is whole subgroups, from the device's subgroup size.
    private int NarrowestWidth =>
        Math.Min(Width, Math.Max(VulkanKernels.MinWidth, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, Limits.SubgroupSize))));

    // Whether the candidate sampler can run at `width`: a power of two of whole subgroups within the device's limits
    // (computed: nothing searched for).
    internal bool SamplerWidthFits(int width) =>
        width >= NarrowestWidth && width <= VulkanKernels.MaxWidth && (width & (width - 1)) == 0 && width <= Limits.MaxInvocations
        && width <= Limits.MaxSizeX && VulkanKernels.SharedBytesBound(width) <= Limits.SharedBytes;

    // The two-stage sampler's measured choice (VulkanTuneOp.Sampler) in one value: the pre-filter's depth (the distinct
    // scores each slice keeps; 0 with top-k to full depth) times SamplerDepthUnit, plus the candidate sampler's width.
    private const int SamplerDepthUnit = 2 * VulkanKernels.MaxWidth;

    /// <summary>Tests: a sampler choice's value (VulkanTuneOp.Sampler): the pre-filter's depth (0 without it) and the width.</summary>
    internal static int SamplerChoice(int depth, int width) => depth * SamplerDepthUnit + width;

    /// <summary>Tests: runs the two-stage sampler by this choice (<see cref="SamplerChoice"/>) where it fits the call, unmeasured; null: measured.</summary>
    internal static int? SamplerLane { get; set; }

    // The pre-filter's depths measured: the powers of two from the least to the room each slice has (MinSliceCandidates).
    private const int LeastPreFilterDepth = 4;

    // The pre-filter's depth until measured (the formula's): the deepest of the candidates at which every slice's
    // candidates together fit in the room the candidate sampler keeps (KeptCandidates; past it a row is read whole).
    private static int PreFilterFormulaDepth(int blocks) =>
        Math.Clamp(1 << System.Numerics.BitOperations.Log2((uint)Math.Max(1, VulkanKernels.KeptCandidates / blocks)), LeastPreFilterDepth,
            VulkanKernels.MinSliceCandidates);

    // Whether a stored choice still fits: a width the sampler can run at, and a depth of the pre-filter's candidates (0
    // without it).
    private bool SamplerOffered(int choice, bool preFilter)
    {
        int depth = choice / SamplerDepthUnit;
        return SamplerWidthFits(choice % SamplerDepthUnit) && (preFilter
            ? depth >= LeastPreFilterDepth && depth <= VulkanKernels.MinSliceCandidates && (depth & (depth - 1)) == 0
            : depth == 0);
    }

    [ReadsStored(nameof(ids))]
    public override void SampleRowsKernel(Storage logits, Storage ids, Storage stats, Storage step, int rows, int vocabulary,
        int rowStride, int rowOffset, float temperature, int topK, float topP, float minP, uint seed)
    {
        if (ids.OtherWords && !IndexWords(ids))
        {
            // The kernel stores int32 words (the sampler's ids, Tensor.ZeroIndices); ids of another type the host's.
            base.SampleRowsKernel(logits, ids, stats, step, rows, vocabulary, rowStride, rowOffset, temperature, topK, topP, minP, seed);
            return;
        }

        if (!Fit(logits, ids, stats, step) || vocabulary > VulkanKernels.MaxSampledVocabulary)
        {
            base.SampleRowsKernel(logits, ids, stats, step, rows, vocabulary, rowStride, rowOffset, temperature, topK, topP, minP, seed);
            return;
        }

        if (rows <= 0)
        {
            return;
        }

        // The host computes what the CPU computes on the host, so both use the same values.
        float invT = 1f / MathF.Max(temperature, 1e-3f);
        float logMinP = minP > 0f ? PortableMathF.Log(minP) : 0f;
        int blocks = (vocabulary + VulkanKernels.SliceLength - 1) / VulkanKernels.SliceLength;
        bool topKCut = topK > 0 && topK < vocabulary;
        // Top-k each slice takes to its full depth: its k largest distinct scores and every token at or above the last,
        // in room for C = max(k, MinSliceCandidates) a slice, as far as the distinct scores fit in the workgroup memory
        // the device's width leaves (SliceDepth; at least MinSliceCandidates at every width). Without top-k (top-p or
        // min-p) or with one past that: the candidates to a measured depth (the pre-filter: at most MinSliceCandidates, in
        // room for it, less than such a k), the sampler reading the row whole where a cut-off is not among them. With no
        // cut-off at all every token is drawn from: the row, whole.
        bool preFilter = topKCut ? topK > VulkanKernels.SliceDepth(Width) : topP > 0f && topP < 1f || minP > 0f;
        int capacity = topKCut && !preFilter ? Math.Max(topK, VulkanKernels.MinSliceCandidates) : VulkanKernels.MinSliceCandidates;
        bool twoStage = (topKCut || preFilter) && vocabulary > SlotVocabulary && (long)rows * blocks * capacity <= int.MaxValue;
        Span<byte> b = stackalloc byte[48];
        var push = new Push(b).I(vocabulary).I(rowStride).I(rowOffset).I(rows).F(invT).I(topKCut ? topK : 0).F(topP).F(minP).F(logMinP).U(seed)
            .I(twoStage ? blocks : 0).I(capacity).Bytes;
        // The sampler's kernels take the reductions through workgroup memory on every device (the variant devices without
        // subgroup arithmetic run): their lanes exchange chunk sums and candidates after loops of varying length, and a
        // driver was seen to lose one subgroup's stores across the barrier in the subgroup variant, with the drawn token
        // wrong or none while every reduced value was right. Sampling runs once a token: the extra barriers cost nothing.
        if (!twoStage)
        {
            bool narrow = vocabulary <= VulkanKernels.NarrowVocabulary;
            RunAt(narrow ? VulkanKernels.SampleRowsNarrowKernel : VulkanKernels.SampleRowsKernel, Width, narrow ? GridGroups(rows) : RowGroups(rows), 1, 1, [logits, ids, stats, step], push, subgroups: false);
            return;
        }

        // The pre-filter's depth and the candidate sampler's width: measured once per shape and cut-offs
        // (VulkanTuneOp.Sampler) on the step's own logits, as a step runs the sampler (replayed over copies of them rotated
        // past the L2), since how often rows are read whole depends on them; the formula's until then, or where nothing
        // can be measured.
        int choice;
        var key = new VulkanTuneKey(VulkanTuneOp.Sampler, preFilter ? 1 : 0, vocabulary, TuneSizes.Class(rows), topKCut ? topK : 0,
            (topP > 0f && topP < 1f ? 1 : 0) | (minP > 0f ? 2 : 0));
        if (SamplerLane is int forced && SamplerOffered(forced, preFilter))
        {
            choice = forced;
        }
        else if (!TryTuned(key, out choice) || !SamplerOffered(choice, preFilter))
        {
            int formula = (preFilter ? PreFilterFormulaDepth(blocks) * SamplerDepthUnit : 0) + CandidateSamplerWidth(blocks);
            choice = CanTune
                ? MeasureSampler(key, formula, logits, ids, stats, step, rows, vocabulary, rowStride, rowOffset, invT, topK, topKCut, preFilter, capacity, blocks, push)
                : formula;
        }

        RunTwoStage(choice, logits, ids, stats, step, rows, vocabulary, rowStride, rowOffset, invT, topK, topKCut, preFilter, capacity, blocks, push);
    }

    // Measures the sampler's candidates (VulkanTuneOp.Sampler) on scratch ids and statistics over the step's logits: the
    // widths of half, the formula's and twice it that fit, each with every depth of the pre-filter where it runs. Kept apart
    // from SampleRowsKernel so its usual calls make no closure.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private int MeasureSampler(VulkanTuneKey key, int formula, Storage logits, Storage ids, Storage stats, Storage step, int rows, int vocabulary,
        int rowStride, int rowOffset, float invT, int topK, bool topKCut, bool preFilter, int capacity, int blocks, ReadOnlySpan<byte> push)
    {
        int width = formula % SamplerDepthUnit;
        int most = preFilter ? VulkanKernels.MinSliceCandidates : 0;
        int[] widths = [width / 2, width, 2 * width];
        var candidates = new List<int>();
        int formulaAt = -1;                                                    // its position, noted as it is placed
        for (int depth = preFilter ? LeastPreFilterDepth : 0; ; depth *= 2)
        {
            foreach (int w in widths)
            {
                if (SamplerWidthFits(w))
                {
                    formulaAt = depth * SamplerDepthUnit + w == formula ? candidates.Count : formulaAt;
                    candidates.Add(depth * SamplerDepthUnit + w);
                }
            }

            if (depth >= most)
            {
                break;
            }
        }

        var pushed = push.ToArray();
        return TuneWithScratch(key, candidates.ToArray(), formulaAt, [logits, ids, stats, step], 0b0110,
            (c, bound) => RunTwoStage(c, bound[0], bound[1], bound[2], bound[3], rows, vocabulary, rowStride, rowOffset, invT, topK, topKCut, preFilter, capacity,
                blocks, pushed),
            rotated: 0b0001);                                                  // the ids and statistics written to scratch; the logits rotated
    }

    // The two stages with `choice` (VulkanTuneOp.Sampler's value): topk_candidates at the device's width (to the
    // pre-filter's depth, or top-k's), the candidate sampler at the chosen width, then the rows it did not settle.
    private void RunTwoStage(int choice, Storage logits, Storage ids, Storage stats, Storage step, int rows, int vocabulary, int rowStride, int rowOffset,
        float invT, int topK, bool topKCut, bool preFilter, int capacity, int blocks, ReadOnlySpan<byte> push)
    {
        // Each (row, slice) pair's candidates (scores, int32 ids) and its distinct top scores, C of each a pair, and its
        // summary.
        int pairs = rows * blocks;
        var values = Allocate(pairs * capacity, zeroed: false);
        var tokens = Allocate(pairs * capacity, zeroed: false);
        var slots = Allocate(pairs * capacity, zeroed: false);
        var info = Allocate(VulkanKernels.PairWords * pairs, zeroed: false);
        var flags = Allocate(rows + 3, zeroed: false);                       // the rows read whole, and their dispatch
        try
        {
            Span<byte> s = stackalloc byte[36];
            RunAt(VulkanKernels.TopkCandidatesKernel, Width, RowGroups(pairs), 1, 1, [logits, values, tokens, slots, info, flags],
                new Push(s).I(vocabulary).I(rowStride).I(rowOffset).F(invT).I(preFilter ? choice / SamplerDepthUnit : topK).I(blocks).I(rows).B(!topKCut).I(capacity).Bytes,
                subgroups: false);                                             // a workgroup per (row, slice), at the width SliceDepth was taken for
            // In the least room a pair has (its fixed stride), or top-k past it to full depth (room C, from the push).
            RunAt(capacity > VulkanKernels.MinSliceCandidates ? VulkanKernels.SampleRowsCandidatesDeepKernel : VulkanKernels.SampleRowsCandidatesKernel, choice % SamplerDepthUnit, RowGroups(rows), 1, 1,
                [logits, ids, stats, step, values, tokens, slots, info, flags], push, subgroups: false);
            // The rows it did not settle, read whole at the device's width: its workgroups as the candidate sampler wrote them
            // (none when it settled every row). Measured against reading them inside the candidate sampler (its narrow
            // width) and against a direct dispatch, with and without such rows: the fastest mean a step.
            DispatchIndirect(KernelAt(VulkanKernels.SampleRowsFlaggedKernel, Width, subgroups: false), flags, 4L * rows, [logits, ids, stats, step, flags], push);
        }
        finally
        {
            values.Release();                                                  // reused in queue order
            tokens.Release();
            slots.Release();
            info.Release();
            flags.Release();
        }
    }

    [ReadsStored(nameof(gain))]
    public override void RmsNormRopeKernel(Storage x, Storage gain, Storage cos, Storage sin, Storage positions, Storage y, int rows, int cols,
        float eps, float offset, int heads, int steps, int half, bool interleaved)
    {
        // A gain kept as stored: its type read in registers (VulkanBackend.Gains.cs), else the host's pass.
        Span<byte> b = stackalloc byte[32];
        var push = new Push(b).I(rows).I(cols).F(eps).F(offset).I(heads).I(steps).I(half).B(interleaved).Bytes;
        if (StoredOperand(gain)
            ? !StoredGainRows(StoredNorm.Rope, gain, "rms_norm_rope", rows, cols, [x, gain, y, cos, sin, positions], push, half, interleaved)
            : !Fit(x, gain, cos, sin, positions, y))
        {
            base.RmsNormRopeKernel(x, gain, cos, sin, positions, y, rows, cols, eps, offset, heads, steps, half, interleaved);
            return;
        }

        if (!StoredOperand(gain))
        {
            Rows((VulkanKernels.RmsNormRopeKernel, VulkanKernels.RmsNormRopeNarrowKernel), rows, cols, [x, gain, y, cos, sin, positions], push);
        }
    }

    [ReadsStored(nameof(gain), nameof(gain2))]
    public override void RmsNormRopePairKernel(Storage x, Storage gain, Storage y, int rows1, float eps, float offset, int heads,
        Storage x2, Storage gain2, Storage y2, int rows2, float eps2, float offset2, int heads2,
        Storage cos, Storage sin, Storage positions, int cols, int steps, int half, bool interleaved)
    {
        Span<byte> b = stackalloc byte[48];
        var push = new Push(b).I(rows1).I(cols).F(eps).F(offset).I(heads).I(rows2).F(eps2).F(offset2).I(heads2).I(steps).I(half).B(interleaved).Bytes;
        if (StoredOperand(gain) || StoredOperand(gain2))
        {
            // Gains of one stored type: one pass reading it in registers; two types (or one stored): each tensor's pass on its own.
            if (!Equals(gain.Description, gain2.Description)
                || !StoredGainRows(StoredNorm.RopePair, gain, "rms_norm_rope_pair", rows1 + rows2, cols, [x, gain, y, x2, gain2, y2, cos, sin, positions], push, half, interleaved))
            {
                RmsNormRopeKernel(x, gain, cos, sin, positions, y, rows1, cols, eps, offset, heads, steps, half, interleaved);
                RmsNormRopeKernel(x2, gain2, cos, sin, positions, y2, rows2, cols, eps2, offset2, heads2, steps, half, interleaved);
            }

            return;
        }

        if (!Fit(x, gain, y, x2, gain2, y2, cos, sin, positions))
        {
            base.RmsNormRopePairKernel(x, gain, y, rows1, eps, offset, heads, x2, gain2, y2, rows2, eps2, offset2, heads2, cos, sin, positions, cols, steps, half, interleaved);
            return;
        }

        Rows((VulkanKernels.RmsNormRopePairKernel, VulkanKernels.RmsNormRopePairNarrowKernel), rows1 + rows2, cols, [x, gain, y, x2, gain2, y2, cos, sin, positions], push);
    }
}
