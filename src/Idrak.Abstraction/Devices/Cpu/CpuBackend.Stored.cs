// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction.Devices.Cpu;

// Weights kept in their file's format on the CPU. A tile of outputs at a time: the tile's stored rows widened
// by their element type (and scaled) into a pooled [columns, k] buffer, laid out as the [k, columns] panel the float32
// weights would be, and multiplied by CpuMatMul, whose every path computes each element as one FMA chain over k from zero:
// so each output is the float32 product's over the weights expanded at load, bit for bit, while only a tile is ever
// expanded. The tiles are independent (each its own columns of y), spread over the threads, each product on one thread;
// where the whole product splits over k (CpuMatMul.SplitsK on its m, n and k, as the float32 product decides) they run one
// after another, each tile's product split over k in the same chunks. The widening goes through a source of rows
// (StoredRows), the one place a tile's float values come from: stored bytes in the CPU's memory, or a checkpoint's file
// mapping read in place (MappedStorage), whose float32 rows are laid into the panel straight from the file's
// pages, with no copy of their own.
internal sealed partial class CpuBackend
{
    public override void StoredMatMulKernel(Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y, int m, int n, int k, StoredScales layout)
    {
        var rows = StoredRows.Of(weight, scales, zeros, layout, n, k);
        float[] xv = D(x), yv = D(y);
        if (m == 0 || n == 0)
        {
            return;
        }

        if (k == 0)
        {
            yv.AsSpan(0, m * n).Clear();
            return;
        }

        int tile = StoredTile(n, k), tiles = (n + tile - 1) / tile;
        bool split = CpuMatMul.SplitsK(m, n, k);                            // decided on the whole product, never a tile's
        if (tiles == 1 || split)
        {
            var how = split ? TileProduct.SplitK : TileProduct.Together;
            for (int t = 0; t < tiles; t++)
            {
                StoredTileProduct(rows, xv, yv, m, n, k, t * tile, Math.Min(tile, n - t * tile), how);
            }

            return;
        }

        Parallel.For(0, tiles, ComputeResources.ParallelOptions, t => StoredTileProduct(rows, xv, yv, m, n, k, t * tile, Math.Min(tile, n - t * tile), TileProduct.OneThread));
    }

    // How a tile's product runs: on this thread alone (the tiles in parallel), on every thread as one product (a single
    // tile), or over chunks of k on every thread (the whole product splits).
    private enum TileProduct : byte
    {
        OneThread,
        Together,
        SplitK,
    }

    public override void ExpandStoredKernel(Storage weight, Storage? scales, Storage? zeros, Storage w, int n, int k, StoredScales layout)
    {
        var rows = StoredRows.Of(weight, scales, zeros, layout, n, k);
        float[] wv = D(w);
        if (n == 0 || k == 0)
        {
            return;
        }

        if (weight is MappedStorage)
        {
            MappedWeights.CountCopied((long)n * k * sizeof(float), "expanded to float32");   // a layout materialized
        }

        int tile = StoredTile(n, k), tiles = (n + tile - 1) / tile;
        Parallel.For(0, tiles, ComputeResources.ParallelOptions, t =>
        {
            int j0 = t * tile, columns = Math.Min(tile, n - j0);
            float[]? decoded = null;
            try
            {
                var source = rows.Floats(j0, columns);
                if (source.IsEmpty)
                {
                    decoded = ArrayPool<float>.Shared.Rent(columns * k);
                    rows.Widen(j0, columns, decoded);
                    source = decoded.AsSpan(0, columns * k);
                }

                TransposeRows(source, k, wv.AsSpan(j0), n, columns, k);
            }
            finally
            {
                if (decoded is not null)
                {
                    ArrayPool<float>.Shared.Return(decoded);
                }
            }
        });
    }

    // dx += g · Wᵀ a tile of inputs at a time: whole blocks (and bytes) of every stored row widened into [n, columns], which is
    // the operand as the product reads it, so each element is one FMA chain over n, then + dx, as the float32 product's.
    public override void StoredMatMulTransposedKernel(Storage g, Storage weight, Storage? scales, Storage? zeros, Storage dx, int m, int n, int k, StoredScales layout)
    {
        var rows = StoredRows.Of(weight, scales, zeros, layout, n, k);
        float[] gv = D(g), dv = D(dx);
        if (m == 0 || n == 0 || k == 0)
        {
            return;
        }

        int unit = rows.ColumnUnit, tile = Math.Max(unit, StoredTile(k, n) / unit * unit), tiles = (k + tile - 1) / tile;
        bool split = CpuMatMul.SplitsK(m, k, n);                            // decided on the whole product, never a tile's
        if (tiles == 1 || split)
        {
            var how = split ? TileProduct.SplitK : TileProduct.Together;
            for (int t = 0; t < tiles; t++)
            {
                TransposedTile(rows, gv, dv, m, n, k, t * tile, Math.Min(tile, k - t * tile), how);
            }

            return;
        }

        Parallel.For(0, tiles, ComputeResources.ParallelOptions, t => TransposedTile(rows, gv, dv, m, n, k, t * tile, Math.Min(tile, k - t * tile), TileProduct.OneThread));
    }

    // Columns [p0, p0 + columns) of dx += g · Wᵀ.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void TransposedTile(StoredRows rows, float[] g, float[] dx, int m, int n, int k, int p0, int columns, TileProduct how)
    {
        float[] panel = ArrayPool<float>.Shared.Rent(n * columns);
        float[] c = ArrayPool<float>.Shared.Rent(m * columns);
        float[]? part = null;
        try
        {
            // Few rows of g sum each element as a dot product over a contiguous row of W ([k, n], as the float32 weights lie),
            // more as chains over the panel's rows: the panel is laid out as that product reads it.
            bool dots = m <= CpuTuning.TransposedInPlace;
            if (dots)
            {
                part = ArrayPool<float>.Shared.Rent(8 * columns);           // eight rows at a time, turned
            }

            for (int j = 0; j < n; j += 8)
            {
                int several = Math.Min(8, n - j);
                var values = part is null ? panel.AsSpan(j * columns, several * columns) : part.AsSpan(0, several * columns);
                for (int r = 0; r < several; r++)
                {
                    rows.WidenPart(j + r, p0, values.Slice(r * columns, columns));
                }

                if (part is not null)
                {
                    TransposeRows(values, columns, panel.AsSpan(j), n, several, columns);
                }
            }

            for (int i = 0; i < m; i++)
            {
                dx.AsSpan(i * k + p0, columns).CopyTo(c.AsSpan(i * columns, columns));
            }

            switch (how)
            {
                case TileProduct.SplitK:
                    CpuMatMul.SplitK(g, 0, panel, 0, c, 0, m, columns, n, false, dots, 1f, ComputeResources.CpuProductKChunk);
                    break;
                case TileProduct.Together:
                    CpuMatMul.Unsplit(g, 0, panel, 0, c, 0, m, columns, n, false, dots, 1f);
                    break;
                default:
                    CpuMatMul.Multiply(g, 0, panel, 0, c, 0, m, columns, n, false, dots, 1f, long.MaxValue, OneThread);
                    break;
            }

            for (int i = 0; i < m; i++)
            {
                c.AsSpan(i * columns, columns).CopyTo(dx.AsSpan(i * k + p0, columns));
            }
        }
        finally
        {
            if (part is not null)
            {
                ArrayPool<float>.Shared.Return(part);
            }

            ArrayPool<float>.Shared.Return(panel);
            ArrayPool<float>.Shared.Return(c);
        }
    }

    // Columns [j0, j0 + columns) of y = x · W: the tile's rows widened, laid out as the [k, columns] panel, multiplied as
    // `how` says (TileProduct).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void StoredTileProduct(StoredRows rows, float[] x, float[] y, int m, int n, int k, int j0, int columns, TileProduct how)
    {
        if (how != TileProduct.SplitK && MultipliesAsWidened)
        {
            MultiplyAsWidened(rows, x, y, m, n, k, j0, columns);
            return;
        }

        float[]? decoded = null;
        float[] panel = ArrayPool<float>.Shared.Rent(k * columns);
        float[] c = ArrayPool<float>.Shared.Rent(m * columns);
        try
        {
            // Float32 rows read in place (a mapped file's) go straight into the panel; any other are widened first.
            var source = rows.Floats(j0, columns);
            if (source.IsEmpty)
            {
                decoded = ArrayPool<float>.Shared.Rent(columns * k);
                rows.Widen(j0, columns, decoded);
                source = decoded.AsSpan(0, columns * k);
            }

            TransposeRows(source, k, panel, columns, columns, k);

            switch (how)
            {
                case TileProduct.SplitK:
                    CpuMatMul.SplitK(x, 0, panel, 0, c, 0, m, columns, k, false, false, 0f, ComputeResources.CpuProductKChunk);
                    break;
                case TileProduct.Together:
                    CpuMatMul.Unsplit(x, 0, panel, 0, c, 0, m, columns, k, false, false, 0f);
                    break;
                default:
                    CpuMatMul.Multiply(x, 0, panel, 0, c, 0, m, columns, k, false, false, 0f, long.MaxValue, OneThread);
                    break;
            }

            for (int i = 0; i < m; i++)
            {
                c.AsSpan(i * columns, columns).CopyTo(y.AsSpan(i * n + j0, columns));
            }
        }
        finally
        {
            if (decoded is not null)
            {
                ArrayPool<float>.Shared.Return(decoded);
            }

            ArrayPool<float>.Shared.Return(panel);
            ArrayPool<float>.Shared.Return(c);
        }
    }

    public override void StoredGatherKernel(Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim, int vocabulary, StoredScales layout)
    {
        var rows = StoredRows.Of(weight, scales, zeros, layout, vocabulary, dim);
        float[] yv = D(y);
        var at = I(indices);
        int[] picked = new int[count];
        for (int i = 0; i < count; i++)
        {
            picked[i] = CheckIndex(at[i], vocabulary);                     // all of them before any row is written
        }

        HostParallel.For(count, Math.Max(1, (1 << 16) / Math.Max(1, dim)), (first, last) =>
        {
            for (int i = first; i < last; i++)
            {
                rows.WidenPart(picked[i], 0, yv.AsSpan(i * dim, dim));
            }
        });
    }

    public override void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y,
        int rows, int k, int n, StoredScales layout)
    {
        float[] xv = D(x), yv = D(y);
        var ov = I(offsets);
        for (int e = 0; e < experts.Length; e++)
        {
            var (first, count) = ExpertRows(ov, e, rows);
            if (count == 0)
            {
                continue;
            }

            var (weight, scales, zeros, bias) = experts[e];
            var input = Allocate(count * k, zeroed: false);
            var output = Allocate(count * n, zeroed: false);
            try
            {
                xv.AsSpan(first * k, count * k).CopyTo(D(input));
                StoredMatMulKernel(input, weight, scales, zeros, output, count, n, k, layout);
                var target = yv.AsSpan(first * n, count * n);
                D(output).AsSpan(0, count * n).CopyTo(target);
                if (bias is not null)
                {
                    var b = D(bias).AsSpan(0, n);
                    for (int r = 0; r < count; r++)
                    {
                        AddLoop.Apply(target.Slice(r * n, n), b, target.Slice(r * n, n));
                    }
                }
            }
            finally
            {
                input.Release();
                output.Release();
            }
        }
    }

    public override void KeyValueWriteStoredKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim, ElementType type)
    {
        int at = (int)D(position)[0], words = type.RowWords(dim), padded = type.RowValues(dim);
        float[] sv = D(source), cv = D(cache);

        // Rows that lie whole one after another are written together: a method takes several blocks at a time.
        int rowBytes = (int)type.ByteCount(padded), together = padded == dim && rowBytes == 4 * words ? steps : 1;
        Parallel.For(0, heads, ComputeResources.ParallelOptions, h =>
        {
            float[] row = ArrayPool<float>.Shared.Rent(padded);
            try
            {
                for (int t = 0; t < steps; t += together)
                {
                    ReadOnlySpan<float> values = sv.AsSpan((h * steps + t) * dim, together * dim);
                    if (padded != dim)
                    {
                        values.CopyTo(row);
                        row.AsSpan(dim, padded - dim).Clear();
                        values = row.AsSpan(0, padded);
                    }

                    var bytes = MemoryMarshal.AsBytes(cv.AsSpan((h * capacity + at + t) * words, together * words));
                    bytes[(together * rowBytes)..].Clear();
                    type.Write(values, bytes, default, BlockWriters.StepEffort);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(row);
            }
        });
    }

    public override void KeyValueExpandStoredKernel(Storage cache, Storage y, int rows, int dim, ElementType type)
    {
        float[] cv = D(cache), yv = D(y);
        HostParallel.For(rows, Math.Max(1, (1 << 14) / Math.Max(1, dim)), (first, last) => ExpandRows(cv, first, yv, first, last - first, dim, type));
    }

    // `count` cached rows from row `from` of the cache's words, widened into rows `to`.. of y [., dim].
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExpandRows(float[] cache, long from, float[] y, long to, int count, int dim, ElementType type)
    {
        int words = type.RowWords(dim), padded = type.RowValues(dim);
        float[]? row = padded == dim ? null : ArrayPool<float>.Shared.Rent(padded);
        for (int r = 0; r < count; r++)
        {
            var bytes = MemoryMarshal.AsBytes(cache.AsSpan(checked((int)((from + r) * words)), words));
            var target = y.AsSpan(checked((int)((to + r) * dim)), dim);
            if (row is null)
            {
                type.Decode(bytes, target);
            }
            else
            {
                type.Decode(bytes, row.AsSpan(0, padded));
                row.AsSpan(0, dim).CopyTo(target);
            }
        }

        if (row is not null)
        {
            ArrayPool<float>.Shared.Return(row);
        }
    }

    public override void AttentionStoredKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, bool tiled, ElementType type, AttentionVariant variant = default)
    {
        // A few query rows a head (generation) read the cache in place, each row widened as it is read; more of them (a
        // prompt) would widen every row again for each, so the filled positions are widened once and the float32 cache's
        // attention runs over them. The same arithmetic on the same values either way.
        if (rowsPerHead <= CachedRowsInPlace)
        {
            AttendCache(new TypedRows(D(keys), D(values), capacity, dim, scale, type), D(q), D(y), heads, rowsPerHead, steps, capacity, dim, (int)D(position)[0], null, 1, variant);
            return;
        }

        int filled = Math.Clamp((int)D(position)[0] + steps, 1, capacity);
        Storage k = Allocate(checked(heads * filled * dim), zeroed: false), v = Allocate(heads * filled * dim, zeroed: false);
        try
        {
            float[] kv = D(k), vv = D(v), keyWords = D(keys), valueWords = D(values);
            Parallel.For(0, 2 * heads, ComputeResources.ParallelOptions, part =>
            {
                int h = part / 2;
                ExpandRows(part % 2 == 0 ? keyWords : valueWords, (long)h * capacity, part % 2 == 0 ? kv : vv, (long)h * filled, filled, dim, type);
            });
            AttentionDecodeKernel(q, k, v, position, y, heads, rowsPerHead, steps, filled, dim, scale, variant);
        }
        finally
        {
            k.Release();
            v.Release();
        }
    }

    // Query rows a head up to which a cache is widened as it is read: each row's sums cost about what widening its keys does.
    private const int CachedRowsInPlace = 4;

    // A cache of any type's blocks: some cached rows at a time widened by the type into a buffer of the thread's, then the
    // float32 cache's arithmetic (AttentionTiledRows: Dot, AddScaled).
    private readonly struct TypedRows(float[] keys, float[] values, int capacity, int dim, float scale, ElementType type) : ICacheRows
    {
        private const int Together = 16;                                   // rows widened by one call, where they lie end to end

        [ThreadStatic]
        private static float[]? t_rows;

        // The keys t_rows holds: rows t_first .. t_first + t_count of the cache, widened for the call t_call.
        [ThreadStatic]
        private static long t_call, t_first, t_count;

        private static long s_calls;

        private readonly long _call = Interlocked.Increment(ref s_calls);
        private readonly int _words = type.RowWords(dim), _padded = type.RowValues(dim), _unit = type.RowValues(1);
        private readonly bool _joined = type.RowValues(dim) == dim && type.ByteCount(dim) == 4L * type.RowWords(dim);

        public int ElementBytes => Math.Max(1, (type.BlockBits + 8 * type.BlockSize - 1) / (8 * type.BlockSize));

        public float Score(ReadOnlySpan<float> query, int head, int position)
        {
            long slot = (long)head * capacity + position;
            if (!_joined)
            {
                return Dot(query, Widened(keys, slot, 0, dim)) * scale;
            }

            if (t_call != _call || slot < t_first || slot >= t_first + t_count)
            {
                (t_call, t_first, t_count) = (_call, slot, Math.Min(Together, capacity - position));
                Several(keys, slot, (int)t_count);
            }

            return Dot(query, t_rows.AsSpan((int)(slot - t_first) * dim, dim)) * scale;
        }

        public float Weight(float term, float sum, int head, int position) => term / sum;

        public void Accumulate(ReadOnlySpan<float> weights, int head, int begin, int from, Span<float> output)
        {
            output.Clear();
            long slot = (long)head * capacity + begin;
            t_call = 0;                                                    // the buffer is the values' now
            if (!_joined || 2 * output.Length < dim)
            {
                for (int c = 0; c < weights.Length; c++)
                {
                    AddScaled(output, Widened(values, slot + c, from, output.Length), weights[c]);
                }

                return;
            }

            for (int c = 0; c < weights.Length; c += Together)
            {
                int count = Math.Min(Together, weights.Length - c);
                AddRows(output, Several(values, slot + c, count).AsSpan(from), dim, weights.Slice(c, count));
            }
        }

        // `count` cached rows from `slot`, which lie end to end, widened into the thread's buffer.
        private float[] Several(float[] cache, long slot, int count)
        {
            var rows = Buffer();
            type.Decode(MemoryMarshal.AsBytes(cache.AsSpan(checked((int)(slot * _words)), count * _words)), rows.AsSpan(0, count * dim));
            return rows;
        }

        // Values from .. from + count of a cached row: the whole blocks holding them widened.
        private ReadOnlySpan<float> Widened(float[] cache, long slot, int from, int count)
        {
            var row = Buffer();
            int first = from / _unit * _unit, end = Math.Min(_padded, (from + count + _unit - 1) / _unit * _unit);
            var bytes = MemoryMarshal.AsBytes(cache.AsSpan(checked((int)(slot * _words)), _words));
            type.Decode(bytes[(int)type.ByteCount(first)..], row.AsSpan(0, end - first));
            return row.AsSpan(from - first, count);
        }

        private float[] Buffer()
        {
            var rows = t_rows;
            int length = _joined ? Together * dim : _padded;
            return rows is not null && rows.Length >= length ? rows : t_rows = new float[length];
        }

        // output[j] += Σ_c weights[c] · rows[c · stride + j], the positions in order: AddScaled for each, with the sums kept in
        // registers across them.
        private static void AddRows(Span<float> output, ReadOnlySpan<float> rows, int stride, ReadOnlySpan<float> weights)
        {
            int w = System.Numerics.Vector<float>.Count, j = 0;
            for (; j <= output.Length - 4 * w; j += 4 * w)
            {
                var to = output.Slice(j, 4 * w);
                System.Numerics.Vector<float> a0 = new(to), a1 = new(to[w..]), a2 = new(to[(2 * w)..]), a3 = new(to[(3 * w)..]);
                for (int c = 0; c < weights.Length; c++)
                {
                    var s = new System.Numerics.Vector<float>(weights[c]);
                    var row = rows.Slice(c * stride + j, 4 * w);
                    a0 = new System.Numerics.Vector<float>(row) * s + a0;
                    a1 = new System.Numerics.Vector<float>(row[w..]) * s + a1;
                    a2 = new System.Numerics.Vector<float>(row[(2 * w)..]) * s + a2;
                    a3 = new System.Numerics.Vector<float>(row[(3 * w)..]) * s + a3;
                }

                a0.CopyTo(to);
                a1.CopyTo(to[w..]);
                a2.CopyTo(to[(2 * w)..]);
                a3.CopyTo(to[(3 * w)..]);
            }

            for (int c = 0; c < weights.Length && j < output.Length; c++)
            {
                AddScaled(output[j..], rows.Slice(c * stride + j, output.Length - j), weights[c]);
            }
        }
    }

    // The outputs a tile covers: its widened rows and panel within a core's L2 (measured, CpuInfo), at least a few vectors'
    // worth, and small enough that the tiles keep every thread busy. Only the scratch and the speed depend on it.
    private static int StoredTile(int n, int k)
    {
        long budget = Math.Max(1L << 18, CpuInfo.Current.L2);
        int fit = (int)Math.Clamp(budget / (8L * Math.Max(1, k)), 1, n);
        int threads = Math.Max(1, ComputeResources.ParallelOptions.MaxDegreeOfParallelism > 0 ? ComputeResources.ParallelOptions.MaxDegreeOfParallelism : Environment.ProcessorCount);
        int spread = (int)Math.Max(1, ((long)n + 2 * threads - 1) / (2 * threads));
        return Math.Min(n, Math.Max(Math.Min(fit, spread), Math.Min(n, 2 * System.Numerics.Vector<float>.Count)));
    }
}

/// <summary>
/// Where a stored weight's tiles get their float values: rows [first, first + count) of the stored
/// [n, k] matrix widened to float32 into [count, k]. Stored bytes of a registered element type with their scales in the
/// CPU's memory are one source; a checkpoint's file mapping read in place is another, plugged in here
/// without changing the tiled product.
/// </summary>
internal abstract class StoredRows(ElementType elementType, float[]? scaleValues, float[]? zeroValues, StoredScales scaleLayout, int rowValues)
{
    /// <summary>Rows <paramref name="first"/>.. of the stored matrix, <paramref name="count"/> of them, as [count, k] floats.</summary>
    public void Widen(int first, int count, Span<float> destination)
    {
        int k = rowValues;
        long rowBytes = elementType.ByteCount(k);
        var values = destination[..(count * k)];
        elementType.Decode(StoredBytes(first * rowBytes, checked((int)(count * rowBytes))), values);
        for (int r = 0; scaleValues is not null && r < count; r++)
        {
            Scale(first + r, 0, values.Slice(r * k, k));
        }
    }

    // values = (values − zero) · scale for the values of `row` from `column`: a run of one scale at a time.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Scale(int row, int column, Span<float> values)
    {
        if (scaleValues is not { } scales)
        {
            return;
        }

        int block = Math.Max(1, scaleLayout.BlockColumns);
        for (int c = 0; c < values.Length;)
        {
            int i = scaleLayout.IndexOf(row, column + c), length = Math.Min(values.Length - c, block - (column + c) % block);
            var run = values.Slice(c, length);
            float scale = scales[i], zero = zeroValues?[i] ?? 0f;
            bool shifted = zeroValues is not null;
            int v = 0;
            for (; v <= run.Length - System.Numerics.Vector<float>.Count; v += System.Numerics.Vector<float>.Count)
            {
                var x = new System.Numerics.Vector<float>(run[v..]);
                ((shifted ? x - new System.Numerics.Vector<float>(zero) : x) * scale).CopyTo(run[v..]);
            }

            for (; v < run.Length; v++)
            {
                run[v] = shifted ? (run[v] - zero) * scale : run[v] * scale;
            }

            c += length;
        }
    }

    /// <summary>The columns a part of a row must start at a multiple of (<see cref="WidenPart"/>): whole blocks on whole bytes.</summary>
    public int ColumnUnit
    {
        get
        {
            int unit = elementType.BlockSize;
            while ((long)unit / elementType.BlockSize * elementType.BlockBits % 8 != 0)
            {
                unit *= 2;
            }

            return unit;
        }
    }

    /// <summary>The values of row <paramref name="row"/> from column <paramref name="column"/> (a multiple of <see cref="ColumnUnit"/>), as <see cref="Widen"/> gives them.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void WidenPart(int row, int column, Span<float> values)
    {
        elementType.Decode(StoredBytes(row * elementType.ByteCount(rowValues) + elementType.ByteCount(column), checked((int)elementType.ByteCount(values.Length))), values);
        Scale(row, column, values);
    }

    /// <summary>
    /// Rows <paramref name="first"/>.. as [count, k] float32 values read where they are stored (float32 rows without
    /// scales in a file's mapping, in place), or empty when they must be widened (<see cref="Widen"/>): the same values.
    /// </summary>
    public ReadOnlySpan<float> Floats(int first, int count) =>
        InPlace && ReferenceEquals(elementType, ElementType.Float32) && scaleValues is null && BitConverter.IsLittleEndian
            ? MemoryMarshal.Cast<byte, float>(StoredBytes((long)first * rowValues * sizeof(float), checked(count * rowValues * sizeof(float))))
            : default;

    // `count` stored bytes from byte `start` of the matrix.
    private protected abstract ReadOnlySpan<byte> StoredBytes(long start, int count);

    // Whether the stored rows are read where they lie (a mapping) rather than from the CPU's own memory, which the widening
    // reads into the tile's buffer as before.
    private protected abstract bool InPlace { get; }

    // The rows of a storage of stored bytes: its element type (checked to take rows of k), its scales and zero points; a
    // mapped storage's read from the file's pages in place.
    public static StoredRows Of(Storage weight, Storage? scales, Storage? zeros, StoredScales layout, int n, int k)
    {
        var type = weight.ElementType;
        StoredWeight.CheckRows(type, k);
        if (weight.ElementCount < (long)n * k)
        {
            throw new ArgumentException($"A {type.Name} storage of {weight.ElementCount} values cannot hold [{n}, {k}].", nameof(weight));
        }

        float[]? s = scales is null ? null : CpuBackend.D(scales), z = zeros is null ? null : CpuBackend.D(zeros);
        return weight is MappedStorage mapped
            ? new Mapped(type, mapped.Mapping, s, z, layout, k)
            : new Bytes(type, CpuBackend.D(weight), weight.Length, s, z, layout, k);
    }

    // Stored bytes in the CPU's memory: each row widened by the type, then (value - zero) * scale where there are scales, as
    // the stores do.
    private sealed class Bytes(ElementType type, float[] words, int length, float[]? scales, float[]? zeros, StoredScales layout, int k)
        : StoredRows(type, scales, zeros, layout, k)
    {
        private protected override ReadOnlySpan<byte> StoredBytes(long start, int count) =>
            MemoryMarshal.AsBytes(words.AsSpan(0, length)).Slice(checked((int)start), count);

        private protected override bool InPlace => false;
    }

    // Stored bytes in a checkpoint's file mapping: read where the file's pages lie, widened as Bytes widens
    // them (the same values, so the same products bit for bit).
    private sealed class Mapped(ElementType type, FileMapping mapping, float[]? scales, float[]? zeros, StoredScales layout, int k)
        : StoredRows(type, scales, zeros, layout, k)
    {
        private protected override ReadOnlySpan<byte> StoredBytes(long start, int count) => mapping.Bytes(start, count);

        private protected override bool InPlace => true;
    }
}
