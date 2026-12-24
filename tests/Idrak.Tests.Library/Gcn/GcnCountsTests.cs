// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// The interpreter's counts of the kernels plan 35's G6b made faster (rules 80-83): the instructions the waves executed,
// and of them the vector and scalar memory instructions, the LDS instructions, the waits and the barriers, per element of
// the work, and the launches, printed so a change's evidence can be read where no device is (the device's own timing is
// --bench-hip's). The work is the same for both forms of a change, so the lines compare directly.
internal abstract partial class Tests
{
    // One printed line: the launches and the counts per element of `elements`.
    private static void CountsLine(string what, double elements, params GcnRunResult[] runs)
    {
        long instructions = 0;
        var counts = default(GcnCounts);
        foreach (var run in runs)
        {
            instructions += run.Instructions;
            counts += run.Counts;
        }

        Console.WriteLine(FormattableString.Invariant(
            $"    {what}: {runs.Length} launch(es); per element {instructions / elements:G4} instructions, {counts.VectorMemory / elements:G4} vector memory, {counts.ScalarMemory / elements:G4} scalar memory, {counts.Lds / elements:G4} LDS, {counts.Waits / elements:G4} waits, {counts.Barriers / elements:G4} barriers"));
    }

    internal static void GcnTrainingCounts(Device device)
    {
        _ = device;
        var isa = TrainingIsas[0];
        var random = new Random(70);

        // The attention backward passes over a causal cache: 2 heads, 200 query rows and positions, head 64.
        const int Heads = 2, Steps = 200, Dim = 64;
        const float Scale = 0.125f;
        int rows = Heads * Steps;
        float[] q = TrainingRandom(random, rows * Dim, -1, 1), k = TrainingRandom(random, Heads * Steps * Dim, -1, 1), v = TrainingRandom(random, Heads * Steps * Dim, -1, 1);
        float[][] forward = CausalForward(q, k, v, Heads, Steps, Dim, Scale);
        float[] dout = TrainingRandom(random, rows * Dim, -1, 1);
        double work = (double)Heads * Steps * Steps * Dim;
        var runs = new GcnRunResult[2];
        float[][] transposed = [HeadsTransposed(q, Heads, Steps, Dim), HeadsTransposed(dout, Heads, Steps, Dim), HeadsTransposed(k, Heads, Steps, Dim), HeadsTransposed(v, Heads, Steps, Dim)];
        float[][] tiled = RowsOnGcn([q, k, v, forward[0], forward[1], dout, new float[rows * Dim], new float[Heads * Steps * Dim], new float[Heads * Steps * Dim], new float[rows],
            .. transposed], (m, a) =>
        {
            TrainingDispatch("attn_bwd_d_f32", isa, m, (rows, 1), 1, a[3], a[5], a[9], Dim, (ulong)rows);
            ulong[] Args(int n) => [a[0], a[1], a[2], a[5], a[4], a[9], a[6], a[7], a[8], a[10], a[11], a[12], a[13], Steps, Steps, Steps, Dim, Bits(Scale), 0, 0, (ulong)n];
            runs[0] = TrainingDispatch("attn_bwd_kv_f32", isa, m, (Heads * Steps, 1), 1, Args(Heads * Steps));
            runs[1] = TrainingDispatch("attn_bwd_q_f32", isa, m, (rows, 1), 1, Args(rows));
        });
        CountsLine($"attn_bwd_kv_f32, causal, {Heads} heads x {Steps} rows x {Steps} positions, head {Dim} ({isa}; per row x position x dimension)", work, runs[0]);
        CountsLine($"attn_bwd_q_f32, causal, {Heads} heads x {Steps} rows x {Steps} positions, head {Dim} ({isa}; per row x position x dimension)", work, runs[1]);

        // Over key ranges: the same shape, causal ranges in one table.
        float[] starts = new float[Steps], ends = [.. Enumerable.Range(1, Steps).Select(i => (float)i)];
        var spans = new GcnRunResult[1];
        float[][] spanned = RowsOnGcn([q, k, v, starts, ends, dout, forward[1], new float[rows], new float[rows * Dim], new float[Heads * Steps * Dim], new float[Heads * Steps * Dim],
            .. transposed], (m, a) =>
        {
            ulong[] Args(int n) => [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], Steps, Steps, Dim, Bits(Scale), 1, Heads, 0,
                Heads, (ulong)n];
            spans[0] = TrainingDispatch("attn_spans_bwd_kv_f32", isa, m, (Heads * Steps, 1), 1, Args(Heads * Steps));
        });
        CountsLine($"attn_spans_bwd_kv_f32, causal ranges, {Heads} heads x {Steps} rows x {Steps} positions, head {Dim} ({isa}; per row x position x dimension)", work, spans[0]);

        // The column sums: 64 rows of 1,000.
        const int SumRows = 64, SumCols = 1000;
        var sums = new GcnRunResult[2];
        float[][] summed = RowsOnGcn([TrainingRandom(random, SumRows * SumCols, -1, 1), new float[SumCols], new float[SumCols]], (m, a) =>
        {
            sums[0] = TrainingDispatch("sum_rows_f32", isa, m, (4, 1), 1, a[0], a[1], SumRows, SumCols);
            sums[1] = TrainingDispatch("sum_cols_strided_f32", isa, m, (4, 1), 1, a[0], a[2], a[2], SumRows, SumCols, SumCols, SumRows);
        });
        CountsLine($"sum_rows_f32, {SumRows} x {SumCols} ({isa}; per element)", SumRows * SumCols, sums[0]);
        CountsLine($"sum_cols_strided_f32, {SumRows} x {SumCols}, one chunk ({isa}; per element)", SumRows * SumCols, sums[1]);

        // The outputs' bits, pinned (see the constants): the dot products' order is kept and the skipped rows' terms are
        // exact zeros, the sums' rows are added in order; the dense causal pass's dv and the causal ranges' dv are the same.
        (string What, float[] Values, string Before)[] outputs =
        [
            ("attn_bwd_q_f32's dq", tiled[6], TiledDqBefore), ("attn_bwd_kv_f32's dk", tiled[7], TiledDkBefore), ("attn_bwd_kv_f32's dv", tiled[8], TiledDvBefore),
            ("attn_spans_bwd_kv_f32's dk", spanned[9], SpansDkBefore), ("attn_spans_bwd_kv_f32's dv", spanned[10], SpansDvBefore),
            ("sum_rows_f32's sums", summed[1], SumRowsBefore), ("sum_cols_strided_f32's sums", summed[2], SumColsBefore),
        ];
        var changed = new List<string>();
        foreach (var (what, values, before) in outputs)
        {
            string hash = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan())))[..16];
            Console.WriteLine($"    {what}: bits {hash}");
            if (hash != before)
            {
                changed.Add($"{what}: bits {hash}, pinned {before}");
            }
        }

        Check(changed.Count == 0, $"the outputs' bits differ from the pinned ones (the same bits expected): {string.Join("; ", changed)}");
    }

    // The causal attention forward pass the backward passes above start from (row r of a head over positions 0..r): the
    // output and each row's log-sum-exp, in one order, from IEEE float arithmetic and the interpreter's own 2^x and log2
    // (GcnFloat), so the inputs, and the outputs pinned below, are the same bits on every machine (rule 70). The CPU
    // backend's forward pass (its own exp, log and fixed lanes since plan 37, P0: one result on every CPU too) is not used
    // here, so these pinned bits follow the interpreter's arithmetic alone.
    private static float[][] CausalForward(float[] q, float[] k, float[] v, int heads, int steps, int dim, float scale)
    {
        const float Log2E = 1.44269504f, Ln2 = 0.693147182f;
        int rows = heads * steps;
        float[] output = new float[rows * dim], logSumExp = new float[rows], scores = new float[steps];
        for (int row = 0; row < rows; row++)
        {
            int head = row / steps, count = row % steps + 1;
            float max = float.NegativeInfinity;
            for (int c = 0; c < count; c++)
            {
                float dot = 0f;
                for (int d = 0; d < dim; d++)
                {
                    dot += q[row * dim + d] * k[(head * steps + c) * dim + d];
                }

                scores[c] = dot * scale;
                max = MathF.Max(max, scores[c]);
            }

            float sum = 0f;
            for (int c = 0; c < count; c++)
            {
                scores[c] = GcnFloat.Exp(Log2E * (scores[c] - max));
                sum += scores[c];
            }

            logSumExp[row] = max + GcnFloat.Log(sum) * Ln2;
            for (int c = 0; c < count; c++)
            {
                float weight = scores[c] / sum;
                for (int d = 0; d < dim; d++)
                {
                    output[row * dim + d] += weight * v[(head * steps + c) * dim + d];
                }
            }
        }

        return [output, logSumExp];
    }

    internal static void GcnDecodingCounts(Device device)
    {
        _ = device;
        var isa = ProductIsas[0];
        var random = new Random(71);

        GcnRunResult[] two = new GcnRunResult[2], one = new GcnRunResult[1];

        // Decoding attention split over a cache: 8 heads of 64, 2,048 positions in 4 splits.
        const int Heads = 8, Dim = 64, Capacity = 2048, AttentionChunk = 512;
        int attentionSplits = Capacity / AttentionChunk;
        float[][] Attention() =>
        [
            RowsRandom(random, Heads * Dim, 1f), RowsRandom(random, Heads * Capacity * Dim, 1f), RowsRandom(random, Heads * Capacity * Dim, 1f), [Capacity - 1],
            new float[Heads * Dim], new float[Heads * attentionSplits * (Dim + 2)], new float[Heads],
        ];
        ulong[] DecodeArgs(ulong[] a, ulong counters) =>
            [a[0], a[1], a[2], a[3], a[4], 0UL, a[5], counters, 1, 1, Capacity, Dim, Bits(0.125f), 0, 0, AttentionChunk, (ulong)attentionSplits, Heads];
        _ = RowsOnGcn(Attention(), (m, a) =>
        {
            two[0] = DecodingDispatch("attention_decode_f32", isa, m, (Heads, attentionSplits, 1), 1, DecodeArgs(a, 0));
            two[1] = DecodingDispatch("attention_merge_f32", isa, m, (Heads, 1, 1), 1, a[5], a[4], 0UL, (ulong)attentionSplits, Dim, 1, Heads, 0, 0, Dim, Heads);
        });
        _ = RowsOnGcn(Attention(), (m, a) => one[0] = DecodingDispatch("attention_decode_f32", isa, m, (Heads, attentionSplits, 1), 1, DecodeArgs(a, a[6])));
        double positions = (double)Heads * Capacity * Dim;
        CountsLine($"attention_decode_f32 {Heads} rows x {Capacity} x {Dim}, {attentionSplits} splits + attention_merge_f32 ({isa}; per row x position x dimension)", positions, two);
        CountsLine($"attention_decode_f32 {Heads} rows x {Capacity} x {Dim}, {attentionSplits} splits, the last blocks merge ({isa}; per row x position x dimension)", positions, one);

        // A float16 cache's decoding step: 8 key/value heads of 2 query rows (16 rows), head 128, 521 positions of a cache of
        // 1,024, one split and splits of a tile (the last empty), attention_decode_h against attention_decode_h_deep (its deep
        // loads): a wave's memory round trips (GcnCounts.MemoryRounds: the latencies it sits through in turn), its waits and
        // instructions, the outputs the same bits.
        const int KvHeads = 8, Rph = 2, HalfDim = 128, HalfCapacity = 1024, HalfPosition = 520;
        const int HalfRows = KvHeads * Rph;
        float[] halfQ = RowsRandom(random, HalfRows * HalfDim, 1f), halfKeys = HalfWords(RowsRandom(random, KvHeads * HalfCapacity * HalfDim, 1f)),
            halfValues = HalfWords(RowsRandom(random, KvHeads * HalfCapacity * HalfDim, 1f));
        foreach (int halfChunk in (int[])[HalfCapacity, GcnKernels.AttentionTile])
        {
            int halfSplits = HalfCapacity / halfChunk;
            var rounds = new List<double>();
            float[]? plainOutput = null;
            foreach (string kernel in (string[])["attention_decode_h", GcnKernels.AttentionDecodeDeepName])
            {
                float[][] got = RowsOnGcn([halfQ, halfKeys, halfValues, [HalfPosition], new float[HalfRows * HalfDim], new float[HalfRows * halfSplits * (HalfDim + 2)], new float[HalfRows]],
                    (m, a) => one[0] = DecodingDispatch(kernel, isa, m, (HalfRows, halfSplits, 1), 1, a[0], a[1], a[2], a[3], a[4], 0UL, halfSplits > 1 ? a[5] : 0UL,
                        halfSplits > 1 ? a[6] : 0UL, Rph, 1, HalfCapacity, HalfDim, Bits(0.088388f), 0, 0, (ulong)halfChunk, (ulong)halfSplits, HalfRows));
                double perWave = one[0].Counts.MemoryRounds / (double)one[0].Waves;
                rounds.Add(perWave);
                CountsLine(string.Create(CultureInfo.InvariantCulture,
                    $"{kernel} {HalfRows} rows x {HalfCapacity} at {HalfPosition} x {HalfDim}, {halfSplits} split(s) ({isa}; {perWave:F1} memory round trips a wave, {one[0].Counts.Waits / (double)one[0].Waves:F1} waits and {one[0].Instructions / (double)one[0].Waves:F0} instructions a wave; per row x position x dimension)"),
                    (double)HalfRows * HalfCapacity * HalfDim, one);
                plainOutput ??= got[4];
                Check(MemoryMarshal.AsBytes(got[4].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(plainOutput.AsSpan())),
                    $"{kernel}, {halfSplits} split(s): its outputs differ from attention_decode_h's bit for bit");
            }

            Check(rounds[1] * 2 < rounds[0],
                $"{GcnKernels.AttentionDecodeDeepName}, {halfSplits} split(s): {rounds[1]:F1} memory round trips a wave, attention_decode_h {rounds[0]:F1} (expected under half)");
        }

        // The tiled form: 2 heads x 128 rows over themselves (causal), head 64, a block a row against 8 rows a block.
        const int TiledHeads = 2, TiledRows = 128, TiledDim = 64;
        float[][] Tiled() =>
        [
            RowsRandom(random, TiledHeads * TiledRows * TiledDim, 1f), RowsRandom(random, TiledHeads * TiledRows * TiledDim, 1f),
            RowsRandom(random, TiledHeads * TiledRows * TiledDim, 1f), [0f], new float[TiledHeads * TiledRows * TiledDim], new float[TiledHeads * TiledRows],
        ];
        _ = RowsOnGcn(Tiled(), (m, a) => one[0] = DecodingDispatch("attention_decode_f32", isa, m, (TiledHeads * TiledRows, 1, 1), 1, a[0], a[1], a[2], a[3], a[4], a[5], 0UL, 0UL,
            TiledRows, TiledRows, TiledRows, TiledDim, Bits(0.125f), 0, 0, TiledRows, 1, TiledHeads * TiledRows));
        double causal = (double)TiledHeads * TiledRows * (TiledRows + 1) / 2 * TiledDim;
        CountsLine($"attention_decode_f32 as the tiled form, {TiledHeads} heads x {TiledRows} rows (causal), head {TiledDim}, a block a row ({isa}; per row x seen position x dimension)", causal, one);
        foreach (int perBlock in GcnKernels.AttentionTiledRows)
        {
            string kernel = GcnKernels.AttentionTiledKernel(perBlock);
            int bph = TiledRows / perBlock;
            _ = RowsOnGcn(Tiled(), (m, a) => one[0] = DecodingDispatch(kernel, isa, m, (TiledHeads * bph, 1, 1), 1, a[0], a[1], a[2], a[3], a[4], a[5], TiledRows, TiledRows,
                TiledRows, TiledDim, Bits(0.125f), 0, 0, (ulong)bph, (ulong)(TiledHeads * bph)));
            CountsLine($"{kernel}, {TiledHeads} heads x {TiledRows} rows (causal), head {TiledDim}, {perBlock} rows a block ({isa}; per row x seen position x dimension)", causal, one);
        }

        // The same over a float16 cache (its words as stored): attention_decode_h a block a row against attention_tiled_rR_h
        // and its split-rows form attention_tiled_rR_hs.
        float[][] TiledHalf()
        {
            float[][] inputs = Tiled();
            (inputs[1], inputs[2]) = (HalfWords(inputs[1]), HalfWords(inputs[2]));
            return inputs;
        }

        _ = RowsOnGcn(TiledHalf(), (m, a) => one[0] = DecodingDispatch("attention_decode_h", isa, m, (TiledHeads * TiledRows, 1, 1), 1, a[0], a[1], a[2], a[3], a[4], a[5], 0UL, 0UL,
            TiledRows, TiledRows, TiledRows, TiledDim, Bits(0.125f), 0, 0, TiledRows, 1, TiledHeads * TiledRows));
        CountsLine($"attention_decode_h as the tiled form, {TiledHeads} heads x {TiledRows} rows (causal), head {TiledDim}, a block a row ({isa}; per row x seen position x dimension)", causal, one);
        foreach (int perBlock in GcnKernels.AttentionTiledRows)
        {
            int bph = TiledRows / perBlock;
            foreach (string kernel in (string[])[GcnKernels.AttentionTiledKernel(perBlock, half: true), GcnKernels.AttentionTiledSplitKernel(perBlock)])
            {
                _ = RowsOnGcn(TiledHalf(), (m, a) => one[0] = DecodingDispatch(kernel, isa, m, (TiledHeads * bph, 1, 1), 1, a[0], a[1], a[2], a[3], a[4], a[5], TiledRows, TiledRows,
                    TiledRows, TiledDim, Bits(0.125f), 0, 0, (ulong)bph, (ulong)(TiledHeads * bph)));
                CountsLine($"{kernel}, {TiledHeads} heads x {TiledRows} rows (causal), head {TiledDim}, {perBlock} rows a block ({isa}; per row x seen position x dimension)", causal, one);
            }
        }

        // A decoding step's small kernels at a model of 2,048 values a row (16 query and 8 key/value heads of 128, a gated
        // layer of 6,144), launched as the backend launches them: the residual's add and norm (a block a row), the heads'
        // norm and rope into a float16 cache (a block a row: 16 query, 8 key and 8 value rows) and the gated activation (a
        // block a 1,024 values): each one's waves and a wave's memory round trips, barriers, waits and instructions.
        const int StepHidden = 2048, StepFfn = 6144, StepHeads = 16, StepKvHeads = 8, StepHeadDim = 128, StepCapacity = 64, StepPairs = StepHeadDim / 2;
        void StepLine(string what, GcnRunResult run)
        {
            Check(run.Waves > 0 && run.Instructions > 0, $"{what}: ran no waves");
            Console.WriteLine(FormattableString.Invariant(
                $"    {what} ({isa}): {run.Waves} waves; a wave's {run.Counts.MemoryRounds / (double)run.Waves:F1} memory round trips, {run.Counts.Barriers / (double)run.Waves:F1} barriers, {run.Counts.Waits / (double)run.Waves:F1} waits, {run.Instructions / (double)run.Waves:F0} instructions"));
        }

        _ = RowsOnGcn([RowsRandom(random, StepHidden, 1f), RowsRandom(random, StepHidden, 1f), new float[StepHidden], RowsRandom(random, StepHidden, 0.5f), new float[StepHidden]],
            (m, a) => one[0] = DecodingDispatch("add_rms_norm_affine_f32", isa, m, (1, 1, 1), 1, a[0], a[1], a[2], a[3], a[4], StepHidden, Bits(1e-6f), Bits(0f), 1));
        StepLine($"add_rms_norm_affine_f32 1x{StepHidden}, a block", one[0]);
        int gatedBlocks = (StepFfn + 1023) / 1024;
        _ = RowsOnGcn([RowsRandom(random, StepFfn, 2f), RowsRandom(random, StepFfn, 1f), new float[StepFfn]],
            (m, a) => one[0] = DecodingDispatch("gated_silu_f32", isa, m, (gatedBlocks, 1, 1), 1, a[0], a[1], a[2], StepFfn));
        StepLine($"gated_silu_f32 {StepFfn}, {gatedBlocks} blocks", one[0]);
        const int StepRows = StepHeads + 2 * StepKvHeads;
        _ = RowsOnGcn(
            [
                RowsRandom(random, StepHeads * StepHeadDim, 2f), RowsRandom(random, StepHeadDim, 0.5f), RowsRandom(random, StepKvHeads * StepHeadDim, 2f),
                RowsRandom(random, StepHeadDim, 0.5f), RowsRandom(random, StepKvHeads * StepHeadDim, 1f), RowsRandom(random, 4 * StepPairs, 1f), RowsRandom(random, 4 * StepPairs, 1f),
                [3f], [40f], new float[StepHeads * StepHeadDim], new float[StepKvHeads * StepCapacity * StepPairs], new float[StepKvHeads * StepCapacity * StepPairs],
            ],
            (m, a) => one[0] = DecodingPacked("norm_rope_heads_h", isa, m, (StepRows, 1, 1), 1, bytes => GcnKernels.PackNormRopeHeads(bytes, a[0], a[1], a[2], a[3], a[4], a[5],
                a[6], a[7], a[8], a[9], a[10], a[11], StepHeadDim, 1e-6f, 0f, StepHeads, 1e-6f, 0f, StepKvHeads, 1, StepPairs, false, StepHeads, StepKvHeads, 1u | 4u,
                StepCapacity, StepPairs)));
        StepLine($"norm_rope_heads_h {StepHeads}+{StepKvHeads}+{StepKvHeads} rows of {StepHeadDim}, a block a row", one[0]);

        // Greedy sampling of 2 rows of 9,000 tokens (5 candidate blocks a row).
        const int Rows = 2, Vocabulary = 9000;
        int candidateBlocks = (Vocabulary + GcnKernels.CandidateSlice - 1) / GcnKernels.CandidateSlice, slots = candidateBlocks * GcnKernels.CandidateSlots;
        var settings = GcnKernels.SamplerSettings.Of(Vocabulary, Vocabulary, 0, 1f, 1, 1f, 0f, 9u, Rows);
        float[][] Sampling() =>
        [
            RowsRandom(random, Rows * Vocabulary, 6f), new float[Rows], new float[Rows * 13], [0f], new float[Rows * slots], new float[Rows * slots], new float[Rows * candidateBlocks],
            new float[Rows * candidateBlocks * 3], new float[Rows],
        ];
        _ = RowsOnGcn(Sampling(), (m, a) =>
        {
            two[0] = DecodingPacked("topk_greedy_f32", isa, m, (Rows * candidateBlocks, 1, 1), 1,
                bytes => GcnKernels.PackCandidates(bytes, true, a[0], a[4], a[5], a[6], a[7], settings, (uint)candidateBlocks, a[1], a[2], a[3], 0UL));
            two[1] = DecodingPacked("sample_candidates_greedy_f32", isa, m, (Rows, 1, 1), 1,
                bytes => GcnKernels.PackSampler(bytes, GcnKernels.SamplerForm.Greedy, a[0], a[1], a[2], a[3], settings, a[4], a[5], a[6], a[7], (uint)slots));
        });
        _ = RowsOnGcn(Sampling(), (m, a) => one[0] = DecodingPacked("topk_greedy_f32", isa, m, (Rows * candidateBlocks, 1, 1), 1,
            bytes => GcnKernels.PackCandidates(bytes, true, a[0], a[4], a[5], a[6], a[7], settings, (uint)candidateBlocks, a[1], a[2], a[3], a[8])));
        CountsLine($"topk_greedy_f32 + sample_candidates_greedy_f32, {Rows} rows of {Vocabulary} ({isa}; per score)", Rows * Vocabulary, two);
        CountsLine($"topk_greedy_f32, its last block of a row samples it, {Rows} rows of {Vocabulary} ({isa}; per score)", Rows * Vocabulary, one);
    }

    // The outputs' hashes (SHA-256, first 8 bytes) on the inputs above. The column sums' are the kernels' before G6b (main
    // 52bf7e3, gfx90c). The attention passes' were too (the tiled dq and dk re-pinned when Δ took CUDA's order) until plan
    // 36's C14 fix: their forward inputs came from the CPU backend (the C runtime's expf and logf, the machine's vector
    // width) and the interpreter's 2^x and log2 from the C runtime's pow and log2, so the bits were Windows' and differed
    // on Linux; with CausalForward and GcnFloat's own series the inputs and outputs are the same on every machine, and
    // these are the G6b kernels' outputs on them (Linux x64, 2026-11-04).
    private const string TiledDqBefore = "E97002280B93A02C", TiledDkBefore = "B743179460E67D11", TiledDvBefore = "EA63DCB6D1585684", SpansDkBefore = "591C1DFC63CD8E1D",
        SpansDvBefore = "EA63DCB6D1585684", SumRowsBefore = "97D0E68B9FD831CB", SumColsBefore = "97D0E68B9FD831CB";
}
