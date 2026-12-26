// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's key/value caches of stored rows in GCN (GcnKernels.Stored.cs, plan B2b), run by the GCN interpreter: rows of
// bfloat16 values and of int8 codes after their float32 scale (int8row's) or a float32 scale a group of their values (the
// int8 layout's: the _s8g kernels). The writes against KeyValueLayouts.RoundRows bit for bit,
// the span and tiled kernels against a float64 reference over the values the rows hold (read back by the row type). Every kernel is
// assembled for gfx90c, gfx906, gfx1030, gfx1100 and gfx1201 (GcnAttentionAssembled), run on two grids and wave orders to give the
// same bits, and the interpreter reports no missing wait, race or access out of range (a report fails the run).
internal abstract partial class Tests
{
    // The row type of the stored layout `name` (int8 or bfloat16) for head size `dim`.
    private static IElementType StoredRowOf(string name, int dim) => ((IStoredKeyValueLayout)KeyValueLayouts.Of(name)).StoredRow(dim, Device.Cpu)!;

    // The cache's words of rows of `dim` values, each rounded into `row` as KeyValueLayouts.RoundRows rounds it.
    private static float[] StoredWords(IElementType row, float[] values, int dim)
    {
        int rowBytes = checked((int)row.ByteCount(dim)), count = values.Length / dim;
        var bytes = new byte[count * rowBytes];
        for (int r = 0; r < count; r++)
        {
            KeyValueLayouts.RoundRows(row, values.AsSpan(r * dim, dim), bytes.AsSpan(r * rowBytes, rowBytes));
        }

        return MemoryMarshal.Cast<byte, float>(bytes.AsSpan()).ToArray();
    }

    // The values the rows hold after that rounding, read back by the row type.
    private static float[] StoredValues(IElementType row, float[] values, int dim)
    {
        int rowBytes = checked((int)row.ByteCount(dim));
        var result = new float[values.Length];
        var bytes = new byte[rowBytes];
        for (int at = 0; at < values.Length; at += dim)
        {
            KeyValueLayouts.RoundRows(row, values.AsSpan(at, dim), bytes);
            row.Read(bytes, result.AsSpan(at, dim));
        }

        return result;
    }

    internal static void GcnStoredWrite(Device device)
    {
        _ = device;
        const int Heads = 3, Steps = 5, Capacity = 9, Position = 6;                // slots 6 to 10: 9 and 10 past the capacity
        var random = new Random(64);
        // int8 (the layout's rows: a scale per 32 values, the largest power of two that divides the head) at 40 (groups of 8)
        // and 64 (of 32), each group's own NaN, infinity and zero cases among the rows.
        foreach (var (name, dim) in ((string, int)[])[("bfloat16", 40), ("int8row", 40), ("int8", 40), ("int8", 64)])
        {
            var row = StoredRowOf(name, dim);
            int rowWords = checked((int)(row.ByteCount(dim) / 4));
            float[] keys = RowsRandom(random, Heads * Steps * dim, 3f), values = RowsRandom(random, Heads * Steps * dim, 1e-3f);
            if (name is "int8row" or "int8")
            {
                // A row of ties at the codes (its largest 127, so the scale 1: 2.5 to 2, 3.5 to 4), a row of zeros (scale 0),
                // a row with two NaNs (the first, with a payload, its scale), one with an infinity, one of tiny values.
                float[] ties = [127f, 2.5f, 3.5f, -2.5f, -3.5f, 0.5f, 1.5f, -0.5f, 126.5f, -126.5f];
                ties.CopyTo(keys, 0);
                Array.Clear(keys, dim, dim);
                (keys[2 * dim + 5], keys[2 * dim + 9]) = (BitConverter.Int32BitsToSingle(unchecked((int)0xffa12345)), float.NaN);
                keys[3 * dim + 7] = float.NegativeInfinity;
                for (int i = 0; i < dim; i++)
                {
                    keys[4 * dim + i] = (i % 3 - 1) * 1e-42f;
                }
            }
            else
            {
                // bfloat16's edges: its largest and the overflow past it, infinities, signed zeros, NaNs, float32 subnormals,
                // ties to even both ways, huge and tiny magnitudes.
                float[] edges =
                [
                    3.3895314e38f, 3.3961775e38f, float.MaxValue, float.PositiveInfinity, float.NegativeInfinity, -0f, 0f, float.NaN,
                    BitConverter.Int32BitsToSingle(0x7fa12345), BitConverter.Int32BitsToSingle(unchecked((int)0xff812345)), 1e-40f, -3e-39f,
                    BitConverter.Int32BitsToSingle(0x3f808000), BitConverter.Int32BitsToSingle(0x3f818000), BitConverter.Int32BitsToSingle(0x3f808001), 1e-20f, -7e30f,
                ];
                edges.CopyTo(keys, 0);
            }

            float[] cacheKeys = RowsRandom(random, Heads * Capacity * rowWords, 1f), cacheValues = RowsRandom(random, Heads * Capacity * rowWords, 1f);
            float[] wantKeys = (float[])cacheKeys.Clone(), wantValues = (float[])cacheValues.Clone();
            float[] keyWords = StoredWords(row, keys, dim), valueWords = StoredWords(row, values, dim);
            for (int h = 0; h < Heads; h++)
            {
                for (int t = 0; t < Steps && Position + t < Capacity; t++)
                {
                    Array.Copy(keyWords, (h * Steps + t) * rowWords, wantKeys, (h * Capacity + Position + t) * rowWords, rowWords);
                    Array.Copy(valueWords, (h * Steps + t) * rowWords, wantValues, (h * Capacity + Position + t) * rowWords, rowWords);
                }
            }

            int rows = 2 * Heads * Steps, n = Heads * Steps * (dim / 2);
            bool codes = name is "int8row" or "int8";
            string kernel = name == "int8" ? "kv_write_s8g" : codes ? "kv_write_s8" : "kv_write_sb";
            foreach (var isa in AttentionIsas)
            {
                ShapesCase($"{kernel} ({isa}), {Heads} heads x {Steps} steps of {dim} at {Position} into {Capacity}", [keys, values, cacheKeys, cacheValues, [Position]],
                    codes ? rows : ShapeGrid(n) + 1, [2, 3],
                    (b, s) =>
                    {
                        b.Upload(wantKeys, s[2]);
                        b.Upload(wantValues, s[3]);
                    },
                    (m, a, grid, seed) =>
                    {
                        if (codes)
                        {
                            AttentionDispatch(kernel, isa, m, (grid.X, 1), seed, a[0], a[1], a[2], a[3], a[4], Heads * Steps, Steps, Capacity, (ulong)dim, (ulong)rowWords,
                                (ulong)rows);
                        }
                        else
                        {
                            AttentionDispatch(kernel, isa, m, (grid.X, 1), seed, a[0], a[1], a[2], a[3], a[4], (ulong)(Steps * (dim / 2)), (ulong)(dim / 2), Capacity, (ulong)(Capacity * (dim / 2)),
                                (ulong)n);
                        }
                    });
            }
        }
    }

    internal static void GcnStoredSpans(Device device)
    {
        _ = device;
        var worst = new Dictionary<string, float>();
        var random = new Random(65);
        // As GcnHalfSpans' cases, every head size a multiple of 4 (int8's codes a word at a time).
        (string What, int Heads, int KvHeads, int Hpt, int Rows, int Steps, int Capacity, int Position, int Dim, int Window, float Softcap, int BiasRows,
            int BiasColumns, int Chunk)[] cases =
        [
            ("tables, grouped heads, two tables, an empty range, a cap", 4, 2, 2, 9, 1, 37, 0, 64, 0, 2.5f, 0, 0, 0),
            ("causal from the position", 3, 3, 1, 6, 3, 40, 20, 40, 0, 0f, 0, 0, 0),
            ("causal, a window and a cap", 2, 2, 1, 6, 3, 40, 30, 24, 7, 3f, 0, 0, 0),
            ("causal, a position bias past some slots", 2, 2, 1, 6, 3, 40, 25, 40, 0, 0f, 4, 22, 0),
            ("causal over three splits", 2, 1, 1, 2, 1, 600, 590, 64, 0, 0f, 2, 600, 256),
        ];
        foreach (string form in (string[])["bfloat16", "int8row", "int8"])
        {
            string kernel = form switch { "int8row" => "attention_spans_s8", "int8" => "attention_spans_s8g", _ => "attention_spans_sb" };
            foreach (var (name, heads, kvHeads, hpt, rows, steps, capacity, position, dim, window, softcap, biasRows, biasColumns, chunk) in cases)
            {
                var row = StoredRowOf(form, dim);
                int words = checked((int)(row.ByteCount(dim) / 4));
                bool tables = name.StartsWith("tables", StringComparison.Ordinal), biased = biasColumns > 0;
                int all = heads * rows, tableCount = tables ? heads / hpt : 1;
                float[] q = RowsRandom(random, all * dim, 2f), keys = RowsRandom(random, kvHeads * capacity * dim, 2f), values = RowsRandom(random, kvHeads * capacity * dim, 2f);
                float[] starts = [.. Enumerable.Range(0, tableCount * rows).Select(i => (float)(i % 5))];
                float[] ends = [.. Enumerable.Range(0, tableCount * rows).Select(i => (float)Math.Min(capacity, 3 + 4 * (i % rows)))];
                if (tables)
                {
                    (starts[4], ends[4]) = (6f, 6f);                              // an empty range: zeros
                }

                float[] bias = RowsRandom(random, Math.Max(1, biasRows) * Math.Max(1, biasColumns), 1f);
                const float Scale = 0.125f;
                float[] expected = HalfSpansReference(q, StoredValues(row, keys, dim), StoredValues(row, values, dim), tables ? starts : null, tables ? ends : null, position,
                    biased ? bias : null, heads, kvHeads, hpt, rows, steps, capacity, dim, Math.Max(1, biasRows), biasColumns, Scale, window, softcap);
                var (splits, size) = TestSplits(capacity, chunk);
                int flags = (tables ? 1 : 0) | (biased ? 2 : 0);
                float[][] inputs = [q, StoredWords(row, keys, dim), StoredWords(row, values, dim), starts, ends, [position], bias, new float[all * dim]];
                foreach (var isa in AttentionIsas)
                {
                    string what = $"{kernel} ({isa}), {name}: {heads} heads over {kvHeads} cache rows, {rows} rows, capacity {capacity}, head {dim}, {splits} splits";
                    float[][] first = RowsOnGcn(inputs, (m, a) => Launch(m, a, (Math.Min(all, 2), 1), 1, 0UL));
                    float[][] second = RowsOnGcn(inputs, (m, a) => Launch(m, a, (all, 1), 7, 0UL));
                    RowsSameBits(first, second, what);
                    string label = splits > 1 ? $"{kernel} + attention_merge_f32" : kernel;
                    worst[label] = MathF.Max(worst.GetValueOrDefault(label), RowsCompare(expected, first[7], $"{what}, the output"));
                    if (splits > 1)
                    {
                        AttentionMergedAlike(what, inputs, [7], all, Launch);
                    }

                    // Absent operands are 0 (never read): the tables without flags bit 0, the position with it, the bias without bit 1.
                    void Launch(GcnMemory m, ulong[] a, (int X, int Y) grid, ulong seed, ulong counters)
                    {
                        ulong part = splits > 1 ? m.Map<float>("part", new float[all * splits * (dim + 2)]) : 0UL;
                        AttentionDispatch(kernel, isa, m, (grid.X, splits), seed, a[0], a[1], a[2], tables ? a[3] : 0UL, tables ? a[4] : 0UL,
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
        }

        RowsReport(worst);
    }

    // The tiled form over rows as stored (attention_tiled_r{R}_sb and _s8, GcnKernels.AttentionTiled.cs): each row's output
    // against the float64 reference over the values the rows hold, its log-sum-exp against the CPU's tiled attention over
    // them; without a window, the span kernel's bits causal from the position (a block a row, one split); the same bits on
    // two grids and wave orders.
    internal static void GcnStoredTiled(Device device)
    {
        _ = device;
        const int Heads = 2;
        const float Scale = 0.125f;
        var worst = new Dictionary<string, float>();
        var random = new Random(66);

        // Rows of a head, steps, the cache, the head size (a multiple of 4), a window and a soft-cap; the rows not a multiple
        // of a block's.
        (int Rph, int Steps, int Capacity, int Dim, int Window, float Softcap)[] cases =
        [
            (13, 13, 13, 40, 0, 0f),                                              // a prompt over itself, causal
            (42, 21, 300, 64, 0, 0f),                                             // two query heads a cache row, a row past 256 keys
            (19, 19, 300, 256, 0, 0f),                                            // the largest head
            (11, 11, 40, 24, 5, 0f),                                              // a window
            (9, 9, 30, 40, 0, 2f),                                                // a soft-cap
        ];
        foreach (var (form, cache) in new[]
                 {
                     ("bfloat16", GcnKernels.AttentionCache.Brain16), ("int8row", GcnKernels.AttentionCache.Codes8), ("int8", GcnKernels.AttentionCache.Codes8Groups),
                 })
        {
            string spans = cache switch
            {
                GcnKernels.AttentionCache.Codes8 => "attention_spans_s8",
                GcnKernels.AttentionCache.Codes8Groups => "attention_spans_s8g",
                _ => "attention_spans_sb",
            };
            foreach (var (rph, steps, capacity, dim, window, softcap) in cases)
            {
                var row = StoredRowOf(form, dim);
                int words = checked((int)(row.ByteCount(dim) / 4)), rows = Heads * rph, position = capacity - steps;
                float[] q = RowsRandom(random, rows * dim, 2f), keys = RowsRandom(random, Heads * capacity * dim, 2f), values = RowsRandom(random, Heads * capacity * dim, 2f);
                var variant = new AttentionVariant(window, softcap);
                float[] heldKeys = StoredValues(row, keys, dim), heldValues = StoredValues(row, values, dim);
                float[] reference = HalfSpansReference(q, heldKeys, heldValues, null, null, position, null, Heads, Heads, 1, rph, steps, capacity, dim, 1, 0, Scale, window,
                    softcap);
                float[][] cpu = RowsOnCpu([q, heldKeys, heldValues, [position], new float[rows * dim], new float[rows]],
                    (b, s) => b.AttentionTiledKernel(s[0], s[1], s[2], s[3], s[4], s[5], Heads, rph, steps, capacity, dim, Scale, variant));
                float[][] inputs = [q, StoredWords(row, keys, dim), StoredWords(row, values, dim), [position], new float[rows * dim], new float[rows]];
                foreach (int perBlock in GcnKernels.AttentionTiledRows)
                {
                    string kernel = GcnKernels.AttentionTiledKernel(perBlock, cache);
                    int blocksPerHead = (rph + perBlock - 1) / perBlock, blocks = Heads * blocksPerHead;
                    foreach (var isa in AttentionIsas)
                    {
                        // (attention_tiled_r{R}_s8g takes the rows' words before n.)
                        void Tiled(GcnMemory m, ulong[] a, (int X, int Y) grid, ulong seed) =>
                            AttentionDispatch(kernel, isa, m, (grid.X, 1), seed, [a[0], a[1], a[2], a[3], a[4], a[5], (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim,
                                Bits(Scale), (ulong)window, Bits(softcap), (ulong)blocksPerHead, .. (cache == GcnKernels.AttentionCache.Codes8Groups ? [(ulong)words] : Array.Empty<ulong>()),
                                (ulong)blocks]);
                        string what = $"{kernel} ({isa}), {Heads} heads x {rph} rows ({steps} steps), cache {capacity} at {position}, head {dim}, window {window}, cap {softcap}";
                        float[][] first = RowsOnGcn(inputs, (m, a) => Tiled(m, a, (Math.Min(blocks, 2), 1), 1));
                        float[][] second = RowsOnGcn(inputs, (m, a) => Tiled(m, a, (blocks, 1), 7));
                        RowsSameBits(first, second, what);
                        worst[kernel] = MathF.Max(worst.GetValueOrDefault(kernel), RowsCompare(reference, first[4], $"{what}, the output against the float64 reference"));
                        string lseKernel = $"{kernel} (log-sum-exp)";
                        worst[lseKernel] = MathF.Max(worst.GetValueOrDefault(lseKernel), RowsCompare(cpu[5], first[5], $"{what}, the log-sum-exp"));
                        if (window == 0)
                        {
                            // The span kernel causal from the position (flags 0), one split, no log-sum-exp.
                            float[][] spanned = RowsOnGcn(inputs, (m, a) => AttentionDispatch(spans, isa, m, (rows, 1), 7, a[0], a[1], a[2], 0UL, 0UL, a[3], 0UL, a[4], 0UL,
                                0UL, 0UL, (ulong)Heads, 1UL, 1UL, (ulong)rph, (ulong)capacity, (ulong)dim, Bits(Scale), Bits(softcap), (ulong)capacity, 1UL, 0UL,
                                (ulong)(rph * dim), (ulong)dim, 0UL, (ulong)(capacity * words), (ulong)words, 0UL, (ulong)(rph * dim), (ulong)dim, (ulong)steps, 0UL, 0UL,
                                1UL, 0UL, (ulong)rows));
                            Check(MemoryMarshal.AsBytes(first[4].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(spanned[4].AsSpan())),
                                $"{what}: the output differs from {spans}'s (a block a row, causal from the position) bit for bit");
                        }
                    }
                }
            }
        }

        RowsReport(worst);
    }

    // The fused heads' pass into a cache of stored rows (norm_rope_heads_h, _sb, _s8 and _s8g, GcnKernels.Decoding.cs): its
    // queries norm_rope_heads_f32's floats bit for bit, each key and value row it writes the words the cache's write gives
    // norm_rope_heads_f32's floats (the float16 cache's (Half) pairs; KeyValueLayouts.RoundRows' bfloat16 and int8 rows),
    // every other row kept; the same bits on two grids and wave orders. The values are copied as they are, so their
    // rounding's edges (ties, a zero row, a row with NaNs, an infinity, the largest values) reach each cache as given.
    internal static void GcnStoredNormRope(Device device)
    {
        _ = device;
        const int Batch = 2, Steps = 3, Heads = 4, KvHeads = 2, Start = 5, Capacity = 12;
        const float EpsQ = 1e-5f, OffsetQ = 0.5f, EpsK = 1e-6f, OffsetK = 0f;
        const int Rows1 = Batch * Steps * Heads, Rows2 = Batch * Steps * KvHeads;
        var random = new Random(65);
        foreach (int cols in (int[])[40, 520])
        {
            float[] q = RowsRandom(random, Rows1 * cols, 2f), k = RowsRandom(random, Rows2 * cols, 3f), v = RowsRandom(random, Rows2 * cols, 1f);
            float[] gainQ = RowsRandom(random, cols, 0.5f), gainK = RowsRandom(random, cols, 0.5f), positions = [4f, 6f, 9f];
            float[] edges =
            [
                127f, 2.5f, 3.5f, -2.5f, -3.5f, 0.5f, 1.5f, -0.5f, 126.5f, -126.5f, 65504f, 65520f, 3.3961775e38f, -0f, 6.1035156e-05f, 2.9802322e-08f,
                BitConverter.Int32BitsToSingle(0x3f808000), BitConverter.Int32BitsToSingle(0x3f818000), 1.00048828125f, 1e-20f,
            ];
            edges.CopyTo(v, 0);
            Array.Clear(v, cols, cols);                                                  // a row of zeros: an int8 scale of 0
            (v[2 * cols + 5], v[2 * cols + 9]) = (BitConverter.Int32BitsToSingle(0x7fa12345), float.NaN);   // a row with two NaNs
            v[3 * cols + 7] = float.NegativeInfinity;
            foreach (var (norm, half, interleaved) in ((bool, int, bool)[])[(true, 16, false), (false, 0, false), (true, 20, true)])
            {
                float[] cos = RowsRandom(random, 10 * Math.Max(1, half), 1f), sin = RowsRandom(random, 10 * Math.Max(1, half), 1f);

                // Inputs: q, gain q, k, gain k, v, cos, sin, positions, position, yq, yk, yv.
                void Run(string kernel, GcnIsaVersion isa, GcnMemory memory, ulong[] at, bool second, ulong seed, int stride) =>
                    DecodingPacked(kernel, isa, memory, (second ? Rows1 + 2 * Rows2 : 2, 1, 1), seed, bytes => GcnKernels.PackNormRopeHeads(bytes, at[0],
                        norm ? at[1] : 0UL, at[2], norm ? at[3] : 0UL, at[4], half > 0 ? at[5] : 0UL, half > 0 ? at[6] : 0UL, half > 0 ? at[7] : 0UL, at[8],
                        at[9], at[10], at[11], (uint)cols, EpsQ, OffsetQ, Heads, EpsK, OffsetK, KvHeads, Steps, (uint)half, interleaved, Rows1, Rows2,
                        (norm ? 1u : 0u) | 4u, Capacity, (uint)stride));

                foreach (var isa in AttentionIsas)
                {
                    // norm_rope_heads_f32's floats, into a float32 cache of rows of cols.
                    float[] yq = RowsRandom(random, Rows1 * cols, 1f), floatCache = new float[Batch * KvHeads * Capacity * cols];
                    float[][] floats = RowsOnGcn([q, gainQ, k, gainK, v, cos, sin, positions, [Start], yq, floatCache, (float[])floatCache.Clone()],
                        (m, a) => Run("norm_rope_heads_f32", isa, m, a, false, 1, cols));
                    foreach (string form in (string[])["h", "sb", "s8", "s8g"])
                    {
                        IElementType? row = form switch
                        {
                            "sb" => StoredRowOf("bfloat16", cols),
                            "s8" => StoredRowOf("int8row", cols),
                            "s8g" => StoredRowOf("int8", cols),
                            _ => null,
                        };
                        int words = row is null ? cols / 2 : checked((int)(row.ByteCount(cols) / 4));
                        float[] cacheKeys = RowsRandom(random, Batch * KvHeads * Capacity * words, 1f), cacheValues = RowsRandom(random, cacheKeys.Length, 1f);
                        float[] wantKeys = (float[])cacheKeys.Clone(), wantValues = (float[])cacheValues.Clone();
                        for (int head = 0; head < Batch * KvHeads; head++)
                        {
                            for (int s = 0; s < Steps; s++)
                            {
                                int slot = head * Capacity + Start + s;
                                float[] keyRow = floats[10].AsSpan(slot * cols, cols).ToArray(), valueRow = floats[11].AsSpan(slot * cols, cols).ToArray();
                                (row is null ? HalfWords(keyRow) : StoredWords(row, keyRow, cols)).CopyTo(wantKeys, slot * words);
                                (row is null ? HalfWords(valueRow) : StoredWords(row, valueRow, cols)).CopyTo(wantValues, slot * words);
                            }
                        }

                        string kernel = $"norm_rope_heads_{form}";
                        string what = $"{kernel} ({isa}), {cols} columns, {(norm ? "norms" : "no norm")}, {half} pairs{(interleaved ? " interleaved" : "")}";
                        float[][] inputs = [q, gainQ, k, gainK, v, cos, sin, positions, [Start], yq, cacheKeys, cacheValues];
                        float[][] first = RowsOnGcn(inputs, (m, a) => Run(kernel, isa, m, a, false, 1, words));
                        float[][] again = RowsOnGcn(inputs, (m, a) => Run(kernel, isa, m, a, true, 7, words));
                        RowsSameBits(first, again, what);
                        Check(MemoryMarshal.AsBytes(floats[9].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(first[9].AsSpan())),
                            $"{what}: the queries are norm_rope_heads_f32's floats bit for bit");
                        int key = StoredFirstDifference(wantKeys, first[10]), value = StoredFirstDifference(wantValues, first[11]);
                        Check(key < 0, $"{what}: the keys' word {key} is 0x{(key < 0 ? 0 : BitConverter.SingleToUInt32Bits(first[10][key])):x8}, the write's of norm_rope_heads_f32's floats "
                                       + $"0x{(key < 0 ? 0 : BitConverter.SingleToUInt32Bits(wantKeys[key])):x8} (row {(key < 0 ? 0 : key / words)})");
                        Check(value < 0, $"{what}: the values' word {value} is 0x{(value < 0 ? 0 : BitConverter.SingleToUInt32Bits(first[11][value])):x8}, the write's of norm_rope_heads_f32's floats "
                                         + $"0x{(value < 0 ? 0 : BitConverter.SingleToUInt32Bits(wantValues[value])):x8} (row {(value < 0 ? 0 : value / words)})");
                    }
                }
            }
        }
    }

    // The first word whose bits differ, or -1.
    private static int StoredFirstDifference(float[] expected, float[] actual)
    {
        Check(expected.Length == actual.Length, $"{actual.Length} words, {expected.Length} expected");
        for (int i = 0; i < expected.Length; i++)
        {
            if (BitConverter.SingleToUInt32Bits(expected[i]) != BitConverter.SingleToUInt32Bits(actual[i]))
            {
                return i;
            }
        }

        return -1;
    }
}
