// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Tests.Gcn;

// HIP's key/value caches of stored rows in GCN (GcnKernels.Stored.cs, plan B2b), run by the GCN interpreter: rows of
// bfloat16 values and of int8 codes after their float32 scale. The writes against KeyValueLayouts.RoundRows bit for bit,
// the span kernels against a float64 reference over the values the rows hold (read back by the row type). Every kernel is
// assembled for gfx90c, gfx906, gfx1030 and gfx1100 (GcnAttentionAssembled), run on two grids and wave orders to give the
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
        const int Heads = 3, Steps = 5, Capacity = 9, Dim = 40, Position = 6;      // slots 6 to 10: 9 and 10 past the capacity
        var random = new Random(64);
        foreach (string name in (string[])["bfloat16", "int8"])
        {
            var row = StoredRowOf(name, Dim);
            int rowWords = checked((int)(row.ByteCount(Dim) / 4));
            float[] keys = RowsRandom(random, Heads * Steps * Dim, 3f), values = RowsRandom(random, Heads * Steps * Dim, 1e-3f);
            if (name == "int8")
            {
                // A row of ties at the codes (its largest 127, so the scale 1: 2.5 to 2, 3.5 to 4), a row of zeros (scale 0),
                // a row with two NaNs (the first, with a payload, its scale), one with an infinity, one of tiny values.
                float[] ties = [127f, 2.5f, 3.5f, -2.5f, -3.5f, 0.5f, 1.5f, -0.5f, 126.5f, -126.5f];
                ties.CopyTo(keys, 0);
                Array.Clear(keys, Dim, Dim);
                (keys[2 * Dim + 5], keys[2 * Dim + 9]) = (BitConverter.Int32BitsToSingle(unchecked((int)0xffa12345)), float.NaN);
                keys[3 * Dim + 7] = float.NegativeInfinity;
                for (int i = 0; i < Dim; i++)
                {
                    keys[4 * Dim + i] = (i % 3 - 1) * 1e-42f;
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
            float[] keyWords = StoredWords(row, keys, Dim), valueWords = StoredWords(row, values, Dim);
            for (int h = 0; h < Heads; h++)
            {
                for (int t = 0; t < Steps && Position + t < Capacity; t++)
                {
                    Array.Copy(keyWords, (h * Steps + t) * rowWords, wantKeys, (h * Capacity + Position + t) * rowWords, rowWords);
                    Array.Copy(valueWords, (h * Steps + t) * rowWords, wantValues, (h * Capacity + Position + t) * rowWords, rowWords);
                }
            }

            int rows = 2 * Heads * Steps, n = Heads * Steps * (Dim / 2);
            string kernel = name == "int8" ? "kv_write_s8" : "kv_write_sb";
            foreach (var isa in AttentionIsas)
            {
                ShapesCase($"{kernel} ({isa}), {Heads} heads x {Steps} steps of {Dim} at {Position} into {Capacity}", [keys, values, cacheKeys, cacheValues, [Position]],
                    name == "int8" ? rows : ShapeGrid(n) + 1, [2, 3],
                    (b, s) =>
                    {
                        b.Upload(wantKeys, s[2]);
                        b.Upload(wantValues, s[3]);
                    },
                    (m, a, grid, seed) =>
                    {
                        if (name == "int8")
                        {
                            AttentionDispatch(kernel, isa, m, (grid.X, 1), seed, a[0], a[1], a[2], a[3], a[4], Heads * Steps, Steps, Capacity, Dim, (ulong)rowWords,
                                (ulong)rows);
                        }
                        else
                        {
                            AttentionDispatch(kernel, isa, m, (grid.X, 1), seed, a[0], a[1], a[2], a[3], a[4], Steps * (Dim / 2), Dim / 2, Capacity, Capacity * (Dim / 2),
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
        foreach (string form in (string[])["bfloat16", "int8"])
        {
            string kernel = form == "int8" ? "attention_spans_s8" : "attention_spans_sb";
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
}
