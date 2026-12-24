// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's float16 key/value cache in GCN (GcnKernels.Half.cs, plan B2a), run by the GCN interpreter: the write against the
// CPU's (Half) conversion bit for bit, decoding against the CPU's attention over the values the cache holds (each key and
// value rounded to float16 and widened back), the spans and the tiled form against a float64 reference over those values.
// Every kernel is assembled for gfx90c, gfx906, gfx1030, gfx1100 and gfx1201 (GcnAttentionAssembled), run on two grids and
// wave orders to give the same bits, and the interpreter reports no missing wait, race or access out of range (a report
// fails the run).
internal abstract partial class Tests
{
    // A float16 cache's words of `values` (an even count): each value rounded by .NET's (Half) conversion, value 2w in
    // bits 0 to 15 of word w and 2w + 1 in bits 16 to 31.
    private static float[] HalfWords(float[] values)
    {
        var words = new float[values.Length / 2];
        for (int i = 0; i < words.Length; i++)
        {
            uint low = BitConverter.HalfToUInt16Bits((Half)values[2 * i]), high = BitConverter.HalfToUInt16Bits((Half)values[2 * i + 1]);
            words[i] = BitConverter.UInt32BitsToSingle(low | high << 16);
        }

        return words;
    }

    // The values a float16 cache holds of `values`: each rounded to float16 and widened back (exact).
    private static float[] HalfRounded(float[] values) => [.. values.Select(v => (float)(Half)v)];

    internal static void GcnHalfWrite(Device device)
    {
        _ = device;
        const int Heads = 3, Steps = 5, Capacity = 9, Dim = 38, Position = 6;      // slots 6 to 10: 9 and 10 past the capacity
        const int Words = Dim / 2;
        var random = new Random(61);
        float[] keys = RowsRandom(random, Heads * Steps * Dim, 3f), values = RowsRandom(random, Heads * Steps * Dim, 1e-3f);
        // The rounding's edges among the keys of head 0's first step: the largest float16 and the overflow past it, infinities,
        // signed zeros, NaNs (a payload kept, a negative signalling one quieted), the smallest normal and subnormal, ties to
        // zero and up at the subnormals' unit, ties to even between normals, tiny and huge magnitudes.
        float[] edges =
        [
            65504f, 65519.99f, 65520f, 1e9f, float.PositiveInfinity, float.NegativeInfinity, -0f, 0f, float.NaN,
            BitConverter.Int32BitsToSingle(0x7fc12345), BitConverter.Int32BitsToSingle(unchecked((int)0xff812345)), 6.1035156e-05f, -5.9604645e-08f,
            2.9802322e-08f, 8.940697e-08f, 1.00048828125f, 1.00146484375f, -2.5e-6f, 1e-10f, -3e38f, 0.33333334f, 4097f,
        ];
        edges.CopyTo(keys, 0);
        float[] cacheKeys = RowsRandom(random, Heads * Capacity * Words, 1f), cacheValues = RowsRandom(random, Heads * Capacity * Words, 1f);

        // The rule: the cache as it was, each written slot's words the pairs rounded by (Half).
        float[] wantKeys = (float[])cacheKeys.Clone(), wantValues = (float[])cacheValues.Clone();
        float[] keyWords = HalfWords(keys), valueWords = HalfWords(values);
        for (int h = 0; h < Heads; h++)
        {
            for (int t = 0; t < Steps && Position + t < Capacity; t++)
            {
                Array.Copy(keyWords, (h * Steps + t) * Words, wantKeys, (h * Capacity + Position + t) * Words, Words);
                Array.Copy(valueWords, (h * Steps + t) * Words, wantValues, (h * Capacity + Position + t) * Words, Words);
            }
        }

        int n = Heads * Steps * Words;
        foreach (var isa in AttentionIsas)
        {
            ShapesCase($"kv_write_h ({isa}), {Heads} heads x {Steps} steps of {Dim} at {Position} into {Capacity}", [keys, values, cacheKeys, cacheValues, [Position]],
                ShapeGrid(n) + 1, [2, 3],
                (b, s) =>
                {
                    b.Upload(wantKeys, s[2]);
                    b.Upload(wantValues, s[3]);
                },
                (m, a, grid, seed) => AttentionDispatch("kv_write_h", isa, m, (grid.X, 1), seed, a[0], a[1], a[2], a[3], a[4], Steps * Words, Words, Capacity,
                    Capacity * Words, (ulong)n));
        }
    }

    internal static void GcnHalfDecode(Device device)
    {
        _ = device;
        const int Heads = 3;
        const float Scale = 0.125f;
        var worst = new Dictionary<string, float>();
        var random = new Random(62);
        (int Rph, int Steps, int Capacity, int Position, int Dim, int Window, float Softcap, int Chunk, bool Lse)[] cases =
        [
            (1, 1, 1, 0, 38, 0, 0f, 0, false),                                    // one position
            (2, 1, 300, 299, 64, 0, 0f, 0, true),                                 // two tiles, one split, the log-sum-exp
            (2, 1, 300, 290, 64, 0, 0f, 256, false),                              // two splits merged
            (5, 5, 40, 7, 38, 4, 0f, 0, true),                                    // rows of five steps, a window of 4
            (3, 3, 70, 30, 24, 0, 2f, 0, true),                                   // a soft-cap
            (1, 1, 9, 8, 300, 0, 0f, 0, false),                                   // a head past one slot of the block
            (2, 1, 1024, 520, 128, 0, 0f, 0, true),                               // a decoding step's shape: three tiles, one split
            (2, 1, 1024, 520, 128, 0, 0f, 256, false),                            // the same over splits of a tile, the last ones empty
            (2, 3, 300, 200, 136, 50, 2f, 0, true),                               // a head of 32 · 4 + 8, a window, a soft-cap
        ];
        int deepCases = 0;
        foreach (var (rph, steps, capacity, position, dim, window, softcap, chunk, lse) in cases)
        {
            int rows = Heads * rph;
            float[] q = RowsRandom(random, rows * dim, 2f), keys = RowsRandom(random, Heads * capacity * dim, 2f), values = RowsRandom(random, Heads * capacity * dim, 2f);
            var (splits, size) = TestSplits(capacity, chunk);
            var variant = new AttentionVariant(window, softcap);
            int[] outputs = lse ? [4, 5] : [4];
            float[][] expected = RowsOnCpu([q, HalfRounded(keys), HalfRounded(values), [position], new float[rows * dim], new float[rows]],
                (b, s) => b.AttentionTiledKernel(s[0], s[1], s[2], s[3], s[4], lse ? s[5] : null, Heads, rph, steps, capacity, dim, Scale, variant));
            float[][] inputs = [q, HalfWords(keys), HalfWords(values), [position], new float[rows * dim], new float[rows]];
            foreach (var isa in AttentionIsas)
            {
                string what = $"attention_decode_h ({isa}), {Heads} heads x {rph} rows, cache {capacity} at {position}, head {dim}, window {window}, cap {softcap}, {splits} splits";
                float[][] first = RowsOnGcn(inputs, (m, a) => Launch(m, a, (Math.Min(rows, 2), 1), 1, 0UL));
                float[][] second = RowsOnGcn(inputs, (m, a) => Launch(m, a, (rows, 1), 7, 0UL));
                RowsSameBits(first, second, what);
                string kernel = splits > 1 ? "attention_decode_h + attention_merge_f32" : "attention_decode_h";
                foreach (int o in outputs)
                {
                    worst[kernel] = MathF.Max(worst.GetValueOrDefault(kernel), RowsCompare(expected[o], first[o], $"{what}, storage {o}"));
                }

                if (splits > 1)
                {
                    AttentionMergedAlike(what, inputs, outputs, rows, Launch);
                }

                // A head of a multiple of 8 up to 256: attention_decode_h_deep (its deep loads) the same bits, its splits merged alike.
                if (dim % 8 == 0 && dim <= GcnKernels.AttentionDeepMaxDim)
                {
                    float[][] deep = RowsOnGcn(inputs, (m, a) => LaunchDeep(m, a, (Math.Min(rows, 2), 1), 3, 0UL));
                    RowsSameBits(first, deep, $"{what}: {GcnKernels.AttentionDecodeDeepName} against attention_decode_h");
                    if (splits > 1)
                    {
                        AttentionMergedAlike($"{what}, {GcnKernels.AttentionDecodeDeepName}", inputs, outputs, rows, LaunchDeep);
                    }

                    deepCases++;
                }

                void Launch(GcnMemory m, ulong[] a, (int X, int Y) grid, ulong seed, ulong counters) => LaunchAs("attention_decode_h", m, a, grid, seed, counters);
                void LaunchDeep(GcnMemory m, ulong[] a, (int X, int Y) grid, ulong seed, ulong counters) => LaunchAs(GcnKernels.AttentionDecodeDeepName, m, a, grid, seed, counters);

                // counters: 0 merges the splits by attention_merge_f32; else each row's last split block merges them.
                void LaunchAs(string kernel, GcnMemory m, ulong[] a, (int X, int Y) grid, ulong seed, ulong counters)
                {
                    ulong part = splits > 1 ? m.Map<float>("part", new float[rows * splits * (dim + 2)]) : 0UL, logSumExp = lse ? a[5] : 0UL;
                    AttentionDispatch(kernel, isa, m, (grid.X, splits), seed, a[0], a[1], a[2], a[3], a[4], logSumExp, part, counters,
                        (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim, Bits(Scale), (ulong)window, Bits(softcap), (ulong)size, (ulong)splits, (ulong)rows);
                    if (splits > 1 && counters == 0)
                    {
                        AttentionDispatch("attention_merge_f32", isa, m, (grid.X, 1), seed, part, a[4], logSumExp, (ulong)splits, (ulong)dim, 1UL, (ulong)rows, 0UL, 0UL,
                            (ulong)dim, (ulong)rows);
                    }
                }
            }
        }

        Check(deepCases == 6 * AttentionIsas.Length, $"{GcnKernels.AttentionDecodeDeepName} ran {deepCases} cases, not the 6 heads of a multiple of 8 on each family");
        RowsReport(worst);
    }

    // The tiled form over a float16 cache (attention_tiled_r{R}_h, GcnKernels.AttentionTiled.cs): each row's output against
    // the float64 reference over the values the cache holds, its log-sum-exp against the CPU's tiled attention over them;
    // without a window, attention_decode_h's bits (a block a row); the same bits on two grids and wave orders. For heads up
    // to 128 its split-rows form (attention_tiled_r{R}_hs) too, attention_tiled_r{R}_h's bits in every case.
    internal static void GcnHalfTiled(Device device)
    {
        _ = device;
        const int Heads = 2;
        const float Scale = 0.125f;
        var worst = new Dictionary<string, float>();
        var random = new Random(64);

        // Rows of a head, steps, the cache, the head size, a window and a soft-cap; the rows not a multiple of a block's.
        (int Rph, int Steps, int Capacity, int Dim, int Window, float Softcap)[] cases =
        [
            (13, 13, 13, 38, 0, 0f),                                              // a prompt over itself, causal; a word left after the fours
            (42, 21, 300, 64, 0, 0f),                                             // two query heads a cache head, a row past 256 keys
            (19, 19, 300, 256, 0, 0f),                                            // the largest head
            (11, 11, 40, 24, 5, 0f),                                              // a window
            (9, 9, 30, 38, 0, 2f),                                                // a soft-cap
            (17, 17, 260, 128, 0, 0f),                                            // the split-rows form's largest head, a row past 256 keys
        ];
        int splitCases = 0;
        foreach (var (rph, steps, capacity, dim, window, softcap) in cases)
        {
            int rows = Heads * rph, position = capacity - steps;
            float[] q = RowsRandom(random, rows * dim, 2f), keys = RowsRandom(random, Heads * capacity * dim, 2f), values = RowsRandom(random, Heads * capacity * dim, 2f);
            var variant = new AttentionVariant(window, softcap);
            float[] reference = HalfSpansReference(q, HalfRounded(keys), HalfRounded(values), null, null, position, null, Heads, Heads, 1, rph, steps, capacity, dim, 1, 0,
                Scale, window, softcap);
            float[][] cpu = RowsOnCpu([q, HalfRounded(keys), HalfRounded(values), [position], new float[rows * dim], new float[rows]],
                (b, s) => b.AttentionTiledKernel(s[0], s[1], s[2], s[3], s[4], s[5], Heads, rph, steps, capacity, dim, Scale, variant));
            float[][] inputs = [q, HalfWords(keys), HalfWords(values), [position], new float[rows * dim], new float[rows]];
            var plainRuns = new Dictionary<string, float[][]>();
            bool[] forms = dim <= GcnKernels.AttentionTiledSplitMaxDim ? [false, true] : [false];
            foreach (var (perBlock, split) in GcnKernels.AttentionTiledRows.ToArray().SelectMany(perBlock => forms.Select(split => (perBlock, split))))
            {
                string kernel = split ? GcnKernels.AttentionTiledSplitKernel(perBlock) : GcnKernels.AttentionTiledKernel(perBlock, half: true);
                int blocksPerHead = (rph + perBlock - 1) / perBlock, blocks = Heads * blocksPerHead;
                foreach (var isa in AttentionIsas)
                {
                    void Tiled(GcnMemory m, ulong[] a, (int X, int Y) grid, ulong seed) =>
                        AttentionDispatch(kernel, isa, m, (grid.X, 1), seed, a[0], a[1], a[2], a[3], a[4], a[5], (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim,
                            Bits(Scale), (ulong)window, Bits(softcap), (ulong)blocksPerHead, (ulong)blocks);
                    string what = $"{kernel} ({isa}), {Heads} heads x {rph} rows ({steps} steps), cache {capacity} at {position}, head {dim}, window {window}, cap {softcap}";
                    float[][] first = RowsOnGcn(inputs, (m, a) => Tiled(m, a, (Math.Min(blocks, 2), 1), 1));
                    float[][] second = RowsOnGcn(inputs, (m, a) => Tiled(m, a, (blocks, 1), 7));
                    RowsSameBits(first, second, what);
                    string plainKey = $"{perBlock} {isa}";
                    if (!split)
                    {
                        plainRuns[plainKey] = first;
                    }
                    else
                    {
                        splitCases++;
                        foreach (int o in (int[])[4, 5])
                        {
                            Check(MemoryMarshal.AsBytes(first[o].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(plainRuns[plainKey][o].AsSpan())),
                                $"{what}: storage {o} differs from {GcnKernels.AttentionTiledKernel(perBlock, half: true)}'s bit for bit");
                        }
                    }
                    worst[kernel] = MathF.Max(worst.GetValueOrDefault(kernel), RowsCompare(reference, first[4], $"{what}, the output against the float64 reference"));
                    string lseKernel = $"{kernel} (log-sum-exp)";
                    worst[lseKernel] = MathF.Max(worst.GetValueOrDefault(lseKernel), RowsCompare(cpu[5], first[5], $"{what}, the log-sum-exp"));
                    if (window == 0)
                    {
                        float[][] decoded = RowsOnGcn(inputs, (m, a) => AttentionDispatch("attention_decode_h", isa, m, (rows, 1), 7, a[0], a[1], a[2], a[3], a[4], a[5], 0UL, 0UL,
                            (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim, Bits(Scale), 0UL, Bits(softcap), (ulong)capacity, 1UL, (ulong)rows));
                        foreach (int o in (int[])[4, 5])
                        {
                            Check(MemoryMarshal.AsBytes(first[o].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(decoded[o].AsSpan())),
                                $"{what}: storage {o} differs from attention_decode_h's (a block a row) bit for bit");
                        }
                    }
                }
            }
        }

        int expected = cases.Count(c => c.Dim <= GcnKernels.AttentionTiledSplitMaxDim) * GcnKernels.AttentionTiledRows.Length * AttentionIsas.Length;
        Check(splitCases == expected, $"the split-rows kernels ran {splitCases} cases, not the {expected} of the heads up to {GcnKernels.AttentionTiledSplitMaxDim} on each family");
        RowsReport(worst);
    }

    // y[h, i] = Σ_c softmax_c(s_c) · values[g, c] over the slots [lo, hi) of row i of head h (g = h / (heads / kvHeads)):
    // from the tables (head h reading table h / hpt), else causal from the position (the last slot min(position + i mod
    // steps, capacity - 1), from its window back); s_c = cap(scale · q · keys[g, c]) plus the bias's [(h · rows + i) mod
    // biasRows, c] below biasColumns; zeros for an empty range. In float64 over the values given (the cache's, rounded).
    private static float[] HalfSpansReference(float[] q, float[] keys, float[] values, float[]? starts, float[]? ends, int position, float[]? bias, int heads,
        int kvHeads, int hpt, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale, int window, float softcap)
    {
        var y = new float[heads * rows * dim];
        int group = heads / kvHeads;
        for (int h = 0; h < heads; h++)
        {
            for (int i = 0; i < rows; i++)
            {
                int lo, hi, row = h * rows + i;
                if (starts is not null)
                {
                    int at = h / hpt * rows + i;
                    (lo, hi) = (Math.Clamp((int)starts[at], 0, capacity), Math.Clamp((int)ends![at], 0, capacity));
                }
                else
                {
                    hi = Math.Min(position + i % steps, capacity - 1) + 1;
                    lo = window > 0 ? Math.Max(hi - window, 0) : 0;
                }

                if (hi <= lo)
                {
                    continue;
                }

                int g = h / group;
                var s = new double[hi - lo];
                double max = double.NegativeInfinity;
                for (int c = lo; c < hi; c++)
                {
                    double dot = 0;
                    for (int d = 0; d < dim; d++)
                    {
                        dot += (double)q[row * dim + d] * keys[(g * capacity + c) * dim + d];
                    }

                    double score = scale * dot;
                    if (softcap > 0)
                    {
                        score = softcap * Math.Tanh(score / softcap);
                    }

                    if (bias is not null && c < biasColumns)
                    {
                        score += bias[row % biasRows * biasColumns + c];
                    }

                    s[c - lo] = score;
                    max = Math.Max(max, score);
                }

                double total = 0;
                for (int c = 0; c < s.Length; c++)
                {
                    s[c] = Math.Exp(s[c] - max);
                    total += s[c];
                }

                for (int d = 0; d < dim; d++)
                {
                    double sum = 0;
                    for (int c = lo; c < hi; c++)
                    {
                        sum += s[c - lo] * values[(g * capacity + c) * dim + d];
                    }

                    y[row * dim + d] = (float)(sum / total);
                }
            }
        }

        return y;
    }

    internal static void GcnHalfSpans(Device device)
    {
        _ = device;
        var worst = new Dictionary<string, float>();
        var random = new Random(63);
        // Heads, cache rows, heads a table (0: causal from the position), query rows, steps, capacity, position, head size,
        // window, soft-cap, the bias's rows and columns (0: none), the split chunk (0: one split).
        (string What, int Heads, int KvHeads, int Hpt, int Rows, int Steps, int Capacity, int Position, int Dim, int Window, float Softcap, int BiasRows,
            int BiasColumns, int Chunk)[] cases =
        [
            ("tables, grouped heads, two tables, an empty range, a cap", 4, 2, 2, 9, 1, 37, 0, 64, 0, 2.5f, 0, 0, 0),
            ("causal from the position", 3, 3, 1, 6, 3, 40, 20, 38, 0, 0f, 0, 0, 0),
            ("causal, a window and a cap", 2, 2, 1, 6, 3, 40, 30, 24, 7, 3f, 0, 0, 0),
            ("causal, a position bias past some slots", 2, 2, 1, 6, 3, 40, 25, 38, 0, 0f, 4, 22, 0),
            ("causal over three splits", 2, 1, 1, 2, 1, 600, 590, 64, 0, 0f, 2, 600, 256),
        ];
        foreach (var (name, heads, kvHeads, hpt, rows, steps, capacity, position, dim, window, softcap, biasRows, biasColumns, chunk) in cases)
        {
            bool tables = name.StartsWith("tables", StringComparison.Ordinal), biased = biasColumns > 0;
            int words = dim / 2, all = heads * rows, tableCount = tables ? heads / hpt : 1;
            float[] q = RowsRandom(random, all * dim, 2f), keys = RowsRandom(random, kvHeads * capacity * dim, 2f), values = RowsRandom(random, kvHeads * capacity * dim, 2f);
            float[] starts = [.. Enumerable.Range(0, tableCount * rows).Select(i => (float)(i % 5))];
            float[] ends = [.. Enumerable.Range(0, tableCount * rows).Select(i => (float)Math.Min(capacity, 3 + 4 * (i % rows)))];
            if (tables)
            {
                (starts[4], ends[4]) = (6f, 6f);                                  // an empty range: zeros
            }

            float[] bias = RowsRandom(random, Math.Max(1, biasRows) * Math.Max(1, biasColumns), 1f);
            const float Scale = 0.125f;
            float[] expected = HalfSpansReference(q, HalfRounded(keys), HalfRounded(values), tables ? starts : null, tables ? ends : null, position, biased ? bias : null,
                heads, kvHeads, hpt, rows, steps, capacity, dim, Math.Max(1, biasRows), biasColumns, Scale, window, softcap);
            var (splits, size) = TestSplits(capacity, chunk);
            int flags = (tables ? 1 : 0) | (biased ? 2 : 0);
            float[][] inputs = [q, HalfWords(keys), HalfWords(values), starts, ends, [position], bias, new float[all * dim]];
            foreach (var isa in AttentionIsas)
            {
                string what = $"attention_spans_h ({isa}), {name}: {heads} heads over {kvHeads} cache rows, {rows} rows, capacity {capacity}, head {dim}, {splits} splits";
                float[][] first = RowsOnGcn(inputs, (m, a) => Launch(m, a, (Math.Min(all, 2), 1), 1, 0UL));
                float[][] second = RowsOnGcn(inputs, (m, a) => Launch(m, a, (all, 1), 7, 0UL));
                RowsSameBits(first, second, what);
                string kernel = splits > 1 ? "attention_spans_h + attention_merge_f32" : "attention_spans_h";
                worst[kernel] = MathF.Max(worst.GetValueOrDefault(kernel), RowsCompare(expected, first[7], $"{what}, the output"));
                if (splits > 1)
                {
                    AttentionMergedAlike(what, inputs, [7], all, Launch);
                }

                // Absent operands are 0 (never read): the tables without flags bit 0, the position with it, the bias without bit 1.
                void Launch(GcnMemory m, ulong[] a, (int X, int Y) grid, ulong seed, ulong counters)
                {
                    ulong part = splits > 1 ? m.Map<float>("part", new float[all * splits * (dim + 2)]) : 0UL;
                    AttentionDispatch("attention_spans_h", isa, m, (grid.X, splits), seed, a[0], a[1], a[2], tables ? a[3] : 0UL, tables ? a[4] : 0UL,
                        tables ? 0UL : a[5], biased ? a[6] : 0UL, a[7], 0UL, part, counters,
                        (ulong)heads, (ulong)(heads / kvHeads), (ulong)hpt, (ulong)rows, (ulong)capacity, (ulong)dim, Bits(Scale), Bits(softcap), (ulong)size,
                        (ulong)splits, 0UL, (ulong)(rows * dim), (ulong)dim, 0UL, (ulong)(capacity * words), (ulong)words, 0UL, (ulong)(rows * dim), (ulong)dim,
                        (ulong)steps, (ulong)window, (ulong)flags, (ulong)Math.Max(1, biasRows), (ulong)biasColumns, (ulong)all);
                    if (splits > 1 && counters == 0)
                    {
                        AttentionDispatch("attention_merge_f32", isa, m, (grid.X, 1), seed, part, a[7], 0UL, (ulong)splits, (ulong)dim, (ulong)heads, (ulong)rows, 0UL,
                            (ulong)(rows * dim), (ulong)dim, (ulong)all);
                    }
                }
            }
        }

        RowsReport(worst);
    }
}
