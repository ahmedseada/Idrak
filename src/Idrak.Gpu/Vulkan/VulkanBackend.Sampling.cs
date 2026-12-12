// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The operations of a decoding step that used to run on the host (VulkanKernels.Sampling.cs): sampling, penalties, the
// token history, and the queries' and keys' normalization with rotary positions. With them a decoding step queues only
// device work: the host waits for the device when it reads the sampled tokens, not on every token.
internal sealed partial class VulkanBackend
{
    public override void HistoryPushKernel(Storage ids, Storage history, Storage length, int rows, int capacity)
    {
        if (!Fit(ids, history, length))
        {
            base.HistoryPushKernel(ids, history, length, rows, capacity);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid("history_push", rows, [ids, history, length], new Push(b).I(rows).I(capacity).Bytes);
    }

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

        Span<byte> b = stackalloc byte[36];
        bool narrow = vocabulary <= VulkanKernels.NarrowVocabulary;          // an invocation per row, no barriers
        Run(narrow ? "penalize_rows_narrow" : "penalize_rows", narrow ? GridGroups(rows) : RowGroups(rows), 1, 1, [logits, work, history, length], new Push(b).I(rows).I(vocabulary).I(rowStride).I(rowOffset)
            .I(capacity).I(Math.Min(lastN, capacity)).F(repeat).F(presence).F(frequency).Bytes);
    }

    // Top-k over a vocabulary of more than this many scores first keeps each slice's candidates (topk_candidates), so every
    // pass of the sampler reads the few tokens the cut-offs may keep instead of the whole row.
    private const int SlotVocabulary = 2 * VulkanKernels.SliceLength;

    // The candidate sampler's workgroup width for a row of `blocks` slices: an invocation a slice (each top-k pass then
    // reads one list an invocation), at least the narrowest width the kernels take that is whole subgroups and at most
    // the device's; no wider, as its reductions and scans are as deep as the width.
    private int CandidateSamplerWidth(int blocks) =>
        Math.Min(Width, Math.Max(NarrowestWidth, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)blocks)));

    // The narrowest workgroup width the kernels take that is whole subgroups, from the device's subgroup size.
    private int NarrowestWidth => _narrowestWidth != 0 ? _narrowestWidth
        : _narrowestWidth = Math.Min(Width, Math.Max(VulkanKernels.MinWidth, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, Limits.SubgroupSize))));

    private int _narrowestWidth;

    // Without top-k, the distinct scores of each slice topk_candidates keeps (the deeper, the fewer rows read whole and
    // the more passes a slice). Measured on a language model at depths 4 to 64, top-p 0.95, temperatures 0.8 and 1.3: 16
    // had the lowest mean time a step where rows were read whole, and close to 8's where none was.
    private const int PreFilterDepth = 16;

    public override void SampleRowsKernel(Storage logits, Storage ids, Storage stats, Storage step, int rows, int vocabulary,
        int rowStride, int rowOffset, float temperature, int topK, float topP, float minP, uint seed)
    {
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
        // min-p) or with one past that: the candidates to a fixed depth (PreFilterDepth, in room for MinSliceCandidates,
        // less than such a k), the sampler reading the row whole where a cut-off is not among them. With no cut-off at all
        // every token is drawn from: the row, whole.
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
            RunAt(narrow ? "sample_rows_narrow" : "sample_rows", Width, narrow ? GridGroups(rows) : RowGroups(rows), 1, 1, [logits, ids, stats, step], push, subgroups: false);
            return;
        }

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
            RunAt("topk_candidates", Width, RowGroups(pairs), 1, 1, [logits, values, tokens, slots, info, flags],
                new Push(s).I(vocabulary).I(rowStride).I(rowOffset).F(invT).I(preFilter ? PreFilterDepth : topK).I(blocks).I(rows).B(!topKCut).I(capacity).Bytes,
                subgroups: false);                                             // a workgroup per (row, slice), at the width SliceDepth was taken for
            // In the least room a pair has (its fixed stride), or top-k past it to full depth (room C, from the push).
            RunAt(capacity > VulkanKernels.MinSliceCandidates ? "sample_rows_candidates_deep" : "sample_rows_candidates", CandidateSamplerWidth(blocks), RowGroups(rows), 1, 1,
                [logits, ids, stats, step, values, tokens, slots, info, flags], push, subgroups: false);
            // The rows it did not settle, read whole at the device's width: its workgroups as the candidate sampler wrote them
            // (none when it settled every row). Measured against reading them inside the candidate sampler (its narrow
            // width) and against a direct dispatch, with and without such rows: the fastest mean a step.
            DispatchIndirect(KernelAt("sample_rows_flagged", Width, subgroups: false), flags, 4L * rows, [logits, ids, stats, step, flags], push);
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
            Rows("rms_norm_rope", rows, cols, [x, gain, y, cos, sin, positions], push);
        }
    }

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

        Rows("rms_norm_rope_pair", rows1 + rows2, cols, [x, gain, y, x2, gain2, y2, cos, sin, positions], push);
    }
}
