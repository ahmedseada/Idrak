// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction.Devices.Cpu;

// Attention a query row at a time, written once over the float lanes: each score the dot product of the row and a key in
// the sixteen canonical lanes, times the scale (soft-capped where the variant caps), the scores' softmax as a row's
// (their maximum, e^(s - max), the sum), and the output Σ_c e_c · v_c in key order divided by the sum; the log-sum-exp
// max + ln sum where asked. The cached decode, the tiled prompt and the key ranges share it, each giving its rows' key
// ranges; the gradients recompute the weights, never store them, each key/value head's gradients added by one thread in
// row order.
internal sealed unsafe partial class CpuBackend : ISegmentedAttentionBackend, IRowAttentionBackend
{
    // y = Σ_c e_c · v_c over keys [start, end) of a head (scores into `scores`), divided by Σ e_c; its log-sum-exp returned
    // (-∞ for an empty range, whose row gets zeros).
    // Key c at element c · keyStep of `keys`, its value at c · valueStep of `values` (dim for packed rows; a view's row steps
    // otherwise). Typed keys and values (a typed cache) are read through their types a block of rows at a time where the
    // pass reads them (a chunk's worth of rows, one at least), never the whole cache.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float AttendRow<TV, TF>(CpuWorker worker, float* q, RowsIn keys, RowsIn values, int start, int end, int dim, float scale, float cap, float* y, float* scores,
        long keyStep, long valueStep)
        where TV : unmanaged where TF : struct, IFloats<TV> =>
        AttendRows<TV, TF, No>(worker, q, null, keys, values, start, end, dim, scale, cap, y, null, scores, keyStep, valueStep, out _);

    // AttendRow for one query row (TTwo No) or two (Yes: q1's row into y1, its scores after q0's n, its log-sum-exp into
    // `second`) over the same keys [start, end): each the same numbers by the same operations as alone. The keys' dot products
    // are made several at once in registers, each its sixteen lanes in order and Tree16's tree (DotsAtOnce), the rows'
    // weighted values summed in registers a run of the row at a time, each output in key order.
    // Its parts are methods of their own, each compiled optimized from its first call (a method the JIT inlines all of
    // stays small: in one method this size the JIT stopped inlining, and the vectors' operations were calls, compiled
    // unoptimized for their first calls).
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static float AttendRows<TV, TF, TTwo>(CpuWorker worker, float* q0, float* q1, RowsIn keys, RowsIn values, int start, int end, int dim, float scale, float cap,
        float* y0, float* y1, float* scores, long keyStep, long valueStep, out float second)
        where TV : unmanaged where TF : struct, IFloats<TV> where TTwo : struct, IFlag
    {
        bool two = typeof(TTwo) == typeof(Yes);
        new Span<float>(y0, dim).Clear();
        if (two)
        {
            new Span<float>(y1, dim).Clear();
        }

        if (end <= start)
        {
            second = float.NegativeInfinity;
            return float.NegativeInfinity;
        }

        int n = end - start;
        float* s0 = scores, s1 = scores + n;
        float max0 = float.NegativeInfinity, max1 = float.NegativeInfinity;
        int block = keys.Typed ? BlockRows(n, keyStep, dim) : n;
        for (int first = 0; first < n; first += block)
        {
            int last = Math.Min(n, first + block);
            float* k0 = keys.Row(worker, (start + first) * keyStep, (last - first - 1) * keyStep + dim) - first * keyStep;
            ScoreKeys<TV, TF, TTwo>(q0, q1, k0, keyStep, first, last, dim, scale, cap, s0, s1, ref max0, ref max1);
        }

        float sum0 = ExpSum<TV, TF>(s0, n, max0), sum1 = two ? ExpSum<TV, TF>(s1, n, max1) : 0f;
        block = values.Typed ? BlockRows(n, valueStep, dim) : n;
        for (int first = 0; first < n; first += block)
        {
            int last = Math.Min(n, first + block);
            float* v0 = values.Row(worker, (start + first) * valueStep, (last - first - 1) * valueStep + dim) - first * valueStep;
            WeightedRuns<TV, TF, TTwo>(v0, valueStep, s0, s1, first, last, y0, y1, dim);
        }

        var divide = new DivideMap(y0, y0, sum0);
        RowMap<TV, TF, DivideMap>(ref divide, dim);
        if (two)
        {
            var divide1 = new DivideMap(y1, y1, sum1);
            RowMap<TV, TF, DivideMap>(ref divide1, dim);
            second = max1 + LogOf(sum1);
        }
        else
        {
            second = float.NegativeInfinity;
        }

        return max0 + LogOf(sum0);
    }

    // The scores of keys [first, last) (key c at k + c · keyStep) for q0 (into s0 at c) and q1 (Yes: into s1), each row's
    // largest so far kept: four dot products at once where the width holds a sum's sixteen lanes in one or two vectors,
    // then each times the scale (and capped) in key order.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ScoreKeys<TV, TF, TTwo>(float* q0, float* q1, float* k, long keyStep, int first, int last, int dim, float scale, float cap,
        float* s0, float* s1, ref float max0, ref float max1)
        where TV : unmanaged where TF : struct, IFloats<TV> where TTwo : struct, IFlag
    {
        bool two = typeof(TTwo) == typeof(Yes);
        int c = first;
        if ((TF.Count == 8 || TF.Count == 16) && (dim & 15) == 0)
        {
            // The four scores of a round made in its register (each dot times the scale, capped: the same operations a lane as
            // a score alone) and the largest kept a lane at a time, folded into each row's at the end: the max of the same
            // numbers, whatever their order.
            var largest = Vector128.Create(float.NegativeInfinity);
            for (; c + 4 <= last && !two; c += 4)
            {
                var d = Scored(DotsAtOnce<TV, TF>(q0, q0, k + c * keyStep, k + (c + 1) * keyStep, k + (c + 2) * keyStep, k + (c + 3) * keyStep, dim), scale, cap);
                d.Store(s0 + c);
                largest = Fn<Vector128<float>, F128>.Max(largest, d);
            }

            for (; c + 2 <= last && two; c += 2)
            {
                float* ka = k + c * keyStep, kb = ka + keyStep;
                var d = Scored(DotsAtOnce<TV, TF>(q0, q1, ka, kb, ka, kb, dim), scale, cap);
                s0[c] = d.GetElement(0);
                s0[c + 1] = d.GetElement(1);
                s1[c] = d.GetElement(2);
                s1[c + 1] = d.GetElement(3);
                largest = Fn<Vector128<float>, F128>.Max(largest, d);
            }

            if (two)
            {
                max0 = Fn<float, F1>.Max(max0, Fn<float, F1>.Max(largest.GetElement(0), largest.GetElement(1)));
                max1 = Fn<float, F1>.Max(max1, Fn<float, F1>.Max(largest.GetElement(2), largest.GetElement(3)));
            }
            else
            {
                max0 = Fn<float, F1>.Max(max0, Fn<float, F1>.Max(Fn<float, F1>.Max(largest.GetElement(0), largest.GetElement(1)),
                    Fn<float, F1>.Max(largest.GetElement(2), largest.GetElement(3))));
            }
        }

        for (; c < last; c++)
        {
            float v = Scored(DotOf<TV, TF>(q0, k + c * keyStep, dim), scale, cap);
            s0[c] = v;
            max0 = Fn<float, F1>.Max(max0, v);
            if (two)
            {
                float u = Scored(DotOf<TV, TF>(q1, k + c * keyStep, dim), scale, cap);
                s1[c] = u;
                max1 = Fn<float, F1>.Max(max1, u);
            }
        }
    }

    // q · k over dim values: Reduce16's sum.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static float DotOf<TV, TF>(float* q, float* k, int dim) where TV : unmanaged where TF : struct, IFloats<TV>
    {
        var terms = new DotTerms(q, k);
        return Reduce16<TV, TF, DotTerms>(ref terms, dim);
    }

    // A key's dot product made its score: times the scale, soft-capped where the variant caps (the CPU's own tanh, the same
    // operations in every width).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Scored(float dot, float scale, float cap)
    {
        float v = dot * scale;
        return cap > 0f ? Fn<float, F1>.Tanh(v / cap) * cap : v;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Scored(Vector128<float> dots, float scale, float cap)
    {
        var v = dots * Vector128.Create(scale);
        return cap > 0f ? Fn<Vector128<float>, F128>.Tanh(v / Vector128.Create(cap)) * Vector128.Create(cap) : v;
    }

    // A row's scores made e^(s - max) in place, and their sum (Reduce16's).
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static float ExpSum<TV, TF>(float* s, int n, float max) where TV : unmanaged where TF : struct, IFloats<TV>
    {
        var exp = new ExpShiftMap(s, s, max);
        RowMap<TV, TF, ExpShiftMap>(ref exp, n);
        var terms = new SumTerms(s);
        return Reduce16<TV, TF, SumTerms>(ref terms, n);
    }

    // ln x (the CPU's own), optimized from its first call.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static float LogOf(float x) => Fn<float, F1>.Log(x);

    // Four dot products of dim (a multiple of 16) values at once: qa · ka, qa · kb, qb · kc, qb · kd, each Reduce16's sum
    // (element i into lane i mod 16, each lane in order, then Tree16's tree), its lanes held in registers: the 256-bit
    // lanes two vectors a sum (lanes 0-7, 8-15), the 512-bit one.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> DotsAtOnce<TV, TF>(float* qa, float* qb, float* ka, float* kb, float* kc, float* kd, int dim)
        where TV : unmanaged where TF : struct, IFloats<TV>
    {
        if (TF.Count == 16)
        {
            Vector512<float> a = default, b = default, c = default, d = default;
            for (nint i = 0; i < dim; i += 16)
            {
                var x = Vector512.Load(qa + i);
                var z = Vector512.Load(qb + i);
                a = F512.Fma(x, Vector512.Load(ka + i), a);
                b = F512.Fma(x, Vector512.Load(kb + i), b);
                c = F512.Fma(z, Vector512.Load(kc + i), c);
                d = F512.Fma(z, Vector512.Load(kd + i), d);
            }

            return Vector128.Create(Tree8(a.GetLower() + a.GetUpper()), Tree8(b.GetLower() + b.GetUpper()), Tree8(c.GetLower() + c.GetUpper()),
                Tree8(d.GetLower() + d.GetUpper()));
        }

        Vector256<float> a0 = default, a1 = default, b0 = default, b1 = default, c0 = default, c1 = default, d0 = default, d1 = default;
        for (nint i = 0; i < dim; i += 16)
        {
            var x0 = Vector256.Load(qa + i);
            var x1 = Vector256.Load(qa + i + 8);
            a0 = F256.Fma(x0, Vector256.Load(ka + i), a0);
            a1 = F256.Fma(x1, Vector256.Load(ka + i + 8), a1);
            b0 = F256.Fma(x0, Vector256.Load(kb + i), b0);
            b1 = F256.Fma(x1, Vector256.Load(kb + i + 8), b1);
            var z0 = Vector256.Load(qb + i);
            var z1 = Vector256.Load(qb + i + 8);
            c0 = F256.Fma(z0, Vector256.Load(kc + i), c0);
            c1 = F256.Fma(z1, Vector256.Load(kc + i + 8), c1);
            d0 = F256.Fma(z0, Vector256.Load(kd + i), d0);
            d1 = F256.Fma(z1, Vector256.Load(kd + i + 8), d1);
        }

        return Vector128.Create(Tree8(a0 + a1), Tree8(b0 + b1), Tree8(c0 + c1), Tree8(d0 + d1));
    }

    // Tree16's tree past its first step (lanes j + 8 added into j): lanes j + 4, then + 2, then + 1, the same additions.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Tree8(Vector256<float> v)
    {
        var w = v.GetLower() + v.GetUpper();
        var x = w + Vector128.Shuffle(w, Vector128.Create(2, 3, 2, 3));
        return (x + Vector128.Shuffle(x, Vector128.Create(1, 1, 1, 1))).ToScalar();
    }

    // y0 (and y1) += Σ_c w_c · v_c over keys [first, last) of the values at v (key c at c · step), w the rows' weights (s0,
    // s1 at c): a run of each row a few vectors long summed in registers over the keys, each output its terms fused in key
    // order onto what y held, as WeightedMap a key at a time; the run's tail a float at a time.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void WeightedRuns<TV, TF, TTwo>(float* v, long step, float* s0, float* s1, int first, int last, float* y0, float* y1, int dim)
        where TV : unmanaged where TF : struct, IFloats<TV> where TTwo : struct, IFlag
    {
        bool two = typeof(TTwo) == typeof(Yes);
        int width = 4 * TF.Count, d = 0;
        if (TF.Count > 1)
        {
            for (; d + width <= dim; d += width)
            {
                TV a0 = TF.Load(y0 + d), a1 = TF.Load(y0 + d + TF.Count), a2 = TF.Load(y0 + d + 2 * TF.Count), a3 = TF.Load(y0 + d + 3 * TF.Count);
                TV b0 = two ? TF.Load(y1 + d) : a0, b1 = two ? TF.Load(y1 + d + TF.Count) : a1, b2 = two ? TF.Load(y1 + d + 2 * TF.Count) : a2,
                    b3 = two ? TF.Load(y1 + d + 3 * TF.Count) : a3;
                for (int c = first; c < last; c++)
                {
                    float* at = v + c * step + d;
                    TV x0 = TF.Load(at), x1 = TF.Load(at + TF.Count), x2 = TF.Load(at + 2 * TF.Count), x3 = TF.Load(at + 3 * TF.Count);
                    var w = TF.All(s0[c]);
                    a0 = TF.Fma(w, x0, a0);
                    a1 = TF.Fma(w, x1, a1);
                    a2 = TF.Fma(w, x2, a2);
                    a3 = TF.Fma(w, x3, a3);
                    if (two)
                    {
                        var u = TF.All(s1[c]);
                        b0 = TF.Fma(u, x0, b0);
                        b1 = TF.Fma(u, x1, b1);
                        b2 = TF.Fma(u, x2, b2);
                        b3 = TF.Fma(u, x3, b3);
                    }
                }

                TF.Store(y0 + d, a0);
                TF.Store(y0 + d + TF.Count, a1);
                TF.Store(y0 + d + 2 * TF.Count, a2);
                TF.Store(y0 + d + 3 * TF.Count, a3);
                if (two)
                {
                    TF.Store(y1 + d, b0);
                    TF.Store(y1 + d + TF.Count, b1);
                    TF.Store(y1 + d + 2 * TF.Count, b2);
                    TF.Store(y1 + d + 3 * TF.Count, b3);
                }
            }

            for (; d + TF.Count <= dim; d += TF.Count)
            {
                TV a = TF.Load(y0 + d), b = two ? TF.Load(y1 + d) : a;
                for (int c = first; c < last; c++)
                {
                    var x = TF.Load(v + c * step + d);
                    a = TF.Fma(TF.All(s0[c]), x, a);
                    if (two)
                    {
                        b = TF.Fma(TF.All(s1[c]), x, b);
                    }
                }

                TF.Store(y0 + d, a);
                if (two)
                {
                    TF.Store(y1 + d, b);
                }
            }
        }

        for (; d < dim; d++)
        {
            float a = y0[d], b = two ? y1[d] : 0f;
            for (int c = first; c < last; c++)
            {
                float x = v[c * step + d];
                a = F1.Fma(s0[c], x, a);
                if (two)
                {
                    b = F1.Fma(s1[c], x, b);
                }
            }

            y0[d] = a;
            if (two)
            {
                y1[d] = b;
            }
        }
    }

    // The rows of `step` elements a typed operand's block takes: a chunk's worth of values, one row at least.
    private static int BlockRows(int n, long step, int dim) => (int)Math.Clamp(ChunkValues / Math.Max(1, Math.Max(step, dim)), 1, Math.Max(1, n));

    // y += w · x, rounded once.
    private struct WeightedMap(float* x, float* y, float w) : IRowMap
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public readonly void Step<TV, TF>(nint i) where TV : unmanaged where TF : struct, IFloats<TV> => TF.Store(y + i, TF.Fma(TF.All(w), TF.Load(x + i), TF.Load(y + i)));
    }

    // ------------------------------------------------------------------ causal attention over a cache (decode and prompt)

    public override void AttentionDecodeKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant = default) =>
        Causal(q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant, CpuLaneSites.AttentionDecode);

    public override void AttentionTiledKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads,
        int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default) =>
        Causal(q, keys, values, position, y, logSumExp, heads, rowsPerHead, steps, capacity, dim, scale, variant, CpuLaneSites.AttentionTiled, pairs: true);

    // `at`: views' planes read where they lie (q, keys and values each from its element offset, steps by HeadSteps), or
    // null for packed operands.
    // `views`: operands of any strides, each row gathered from where its values lie (RowsIn's view mode), the steps packed.
    // `pairs`: a prompt's (many rows): query rows that share their keys taken two at a time (CausalRows' paired units).
    private static void Causal(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage? logSumExp, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant, CpuLaneSite operation, (long Q, long K, long V, HeadSteps Steps)? at = null,
        (TensorLayout? Q, TensorLayout? K, TensorLayout? V)? views = null, bool pairs = false)
    {
        int rows = heads * rowsPerHead;
        if (rows <= 0 || dim <= 0)
        {
            return;
        }

        fixed (float* pq = D(q), pk = D(keys), pv = D(values), pp = D(position), py = V(y), pl = logSumExp is null ? null : V(logSumExp))
        {
            long start = IndicesOf(position, pp)[0];
            var (oq, ok, ov, layout) = at ?? (0, 0, 0, default);
            var (vq, vk, vv) = views ?? (null, null, null);
            var rowsOfQ = Read(q, pq, oq, 0, operation.Name, vq);
            steps = Math.Max(1, steps);

            // A prompt's query heads that share a key/value head (rowsPerHead a multiple of steps) see the same keys at each
            // position: two of them a unit, the keys read once for both (q's rows where they lie: a typed or gathered q's
            // row is the thread's buffer).
            int pairable = !rowsOfQ.Typed && rowsPerHead % steps == 0 && rowsPerHead / steps >= 2 ? steps * ((rowsPerHead / steps + 1) / 2) : 0;
            int paired = pairs ? pairable : 0;
            var (keyRows, valueRows) = (Read(keys, pk, ok, 1, operation.Name, vk), Read(values, pv, ov, 2, operation.Name, vv));

            // Decoding (a step's few rows, each over many positions): each row's positions in runs, a run a unit (DecodeRuns).
            if (!pairs && at is null && views is null && pl == null && steps <= RunSteps && Math.Min(capacity, (int)start + steps) > RunPositions && !CpuRetimes.DecodeRunsHidden)
            {
                DecodeRuns(rowsOfQ, keyRows, valueRows, py, (int)start, heads, rowsPerHead, steps, capacity, dim, scale, variant, pairable);
                return;
            }

            // A typed cache many units of a head read (a prompt's rows, or their pairs): the rows the call reads widened once into
            // floats (WidenedRows), not again by every unit; the same floats, the same bits. A group of heads at a time, as
            // many as WidenedFloats holds (one at least): the group's rows widened, then its units run, then the next group's,
            // so the buffer stays bounded at any length and every unit runs as over all heads' rows widened at once.
            // IDRAK_CPU_HIDE=kv.widen: every unit's own read, as before.
            int unitsOfHead = paired > 0 ? paired : rowsPerHead;
            if (at is null && views is null && (keyRows.Typed || valueRows.Typed) && unitsOfHead > 1 && !CpuRetimes.WidenHidden
                && WidenedSpan(keys, values, (int)start, steps, capacity, dim, variant) is var (lo, span) && span > 0)
            {
                long ofHead = (long)span * dim;
                int group = (int)Math.Clamp(Math.Min(WidenedFloats, Array.MaxLength) / (2 * ofHead), 1, heads);
                var wide = ArrayPool<float>.Shared.Rent(checked((int)(2 * group * ofHead)));
                try
                {
                    fixed (float* pw = wide)
                    {
                        long shift = -(long)lo * dim;
                        long keyHead = keyRows.Typed ? ofHead : (long)capacity * dim, valueHead = valueRows.Typed ? ofHead : (long)capacity * dim;
                        var steps2 = new HeadSteps((long)rowsPerHead * dim, dim, keyHead, dim, valueHead, dim);
                        int cols = dim * Math.Min(capacity, (int)start + steps), work = paired > 0 ? 4 : 2;
                        for (int h0 = 0; h0 < heads; h0 += group)
                        {
                            // The group's heads [h0, h1) widened into the buffer's first group · span rows (keys, then values),
                            // head h's at (h - h0) · span: its rows read as head h of the whole call's.
                            int h1 = Math.Min(heads, h0 + group);
                            Widen(keys, values, pk, pv, pw, pw + group * ofHead, h0, h1, capacity, lo, span, dim);
                            float* wk = keyRows.Typed ? pw - h0 * ofHead : null, wv = valueRows.Typed ? pw + (group - h0) * ofHead : null;
                            var wideKeys = wk is null ? keyRows : new RowsIn(default, wk, shift);
                            var wideValues = wv is null ? valueRows : new RowsIn(default, wv, shift);
                            var wideKernel = new CausalRows(rowsOfQ, wideKeys, wideValues, py, pl, (int)start, rowsPerHead, steps, capacity, dim, scale, variant, rows,
                                default, false, 1, steps2, paired);
                            RunCausal(operation, wideKernel, h0, h1, heads, unitsOfHead, cols, work, span, dim, pairs, paired > 0, rowsOfQ.Typed);
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(wide);
                }

                return;
            }

            var kernel = new CausalRows(rowsOfQ, keyRows, valueRows, py, pl, (int)start, rowsPerHead, steps, capacity, dim, scale, variant, rows, default, false, 1, layout,
                paired);
            int last = Math.Min(capacity, (int)start + steps);
            RunCausal(operation, kernel, 0, heads, heads, unitsOfHead, dim * last, paired > 0 ? 4 : 2, last - Math.Max(0, variant.Start(Math.Min(capacity, (int)start + 1))),
                dim, pairs, paired > 0, rowsOfQ.Typed);
        }
    }

    // The most floats a prompt's widened rows take at once (keys and values of a group of heads): ComputeResources'
    // CpuWidenedBytes, else the machine's caches together (CpuTuning.CacheBytes; 64 MiB where it reports none).
    private static long WidenedFloats => Math.Max(1, (ComputeResources.CpuWidenedBytes ?? (CpuTuning.CacheBytes > 0 ? CpuTuning.CacheBytes : 64L << 20)) / sizeof(float));

    // The typed keys' and values' rows a call reads, [lo, lo + span) of every head (lo its rows' earliest window start, the
    // end its last step's); span 0 where there are none, a head's rows would pass an array's length, or a typed row is not
    // whole units of the type.
    private static (int Lo, int Span) WidenedSpan(Storage keys, Storage values, int position, int steps, int capacity, int dim, AttentionVariant variant)
    {
        int end = Math.Min(capacity, position + steps), lo = Math.Max(0, variant.Start(Math.Min(capacity, position + 1))), span = end - lo;
        if (span <= 0 || 2L * span * dim > Array.MaxLength || keys.Typed && dim % Math.Max(1, keys.Type.Description.UnitValues) != 0
            || values.Typed && dim % Math.Max(1, values.Type.Description.UnitValues) != 0)
        {
            return (0, 0);
        }

        return (lo, span);
    }

    // Heads [h0, h1)'s typed rows [lo, lo + span) widened once into wideKeys and wideValues, head h's row c at
    // ((h - h0) · span + c - lo) · dim, each read through its type (ReadRange, the same floats every unit's own read gives),
    // in parallel blocks of WidenBlock rows (a part not typed: nothing).
    private static void Widen(Storage keys, Storage values, float* pk, float* pv, float* wideKeys, float* wideValues, int h0, int h1, int capacity, int lo, int span,
        int dim)
    {
        // Its blocks over the threads by the parallel loop itself: a type's read has no vector width for a lane site to measure.
        int blocks = (span + WidenBlock - 1) / WidenBlock, units = (h1 - h0) * blocks * 2;
        var body = new WidenedRows(keys.Typed ? keys.Type : null, values.Typed ? values.Type : null, pk, pv, wideKeys, wideValues, h0, capacity, lo, span, dim, blocks);
        CpuRanges.Run(units, 1, units, ComputeResources.MaxCpuThreads, ref body);
    }

    // The rows a block of Widen's.
    private const int WidenBlock = 64;

    // Widen's units: unit u a (head h0 + its index; part: keys, then values; block of WidenBlock rows) read through its type
    // into the floats, head h's row c at ((h - h0) · span + c - lo) · dim (a part not typed: nothing).
    private readonly struct WidenedRows(IElementType? keyType, IElementType? valueType, float* keys, float* values, float* wideKeys, float* wideValues, int h0,
        int capacity, int lo, int span, int dim, int blocks) : IRangeBody
    {
        public void Run(int first, int last, CpuWorker worker)
        {
            for (int unit = first; unit < last; unit++)
            {
                int b = unit % blocks, part = unit / blocks % 2, g = unit / blocks / 2;
                var type = part == 0 ? keyType : valueType;
                if (type is null)
                {
                    continue;
                }

                int row = b * WidenBlock, count = Math.Min(WidenBlock, span - row);
                float* into = (part == 0 ? wideKeys : wideValues) + ((long)g * span + row) * dim;
                ReadRange(type, part == 0 ? keys : values, ((long)(h0 + g) * capacity + lo + row) * dim, count * dim, into, null);
            }
        }
    }

    // ------------------------------------------------------------------ decoding over runs of positions

    // The positions a run of decoding's (DecodeRuns): fixed, so the runs, and the results, do not depend on the threads;
    // and the most steps a call takes through runs (a decoding step's few rows: more rows give every thread rows of its own).
    private const int RunPositions = 64, RunSteps = 8;

    // Decoding attention with each row's positions [start, end) cut into runs of RunPositions from its start, a unit a
    // (row, run), or a (pair of rows, run) where a head's rows come in pairs that see the same keys (`paired`: CausalRows'
    // pairing, the keys and values read once for both): every thread reading a run of the cache in order, where a row a
    // unit left most threads idle over a step's few rows. Each run's output is attention over its own positions (its
    // scores, max, weights and weighted values as AttendRows makes them) with its log-sum-exp l_r; a row's runs are then
    // merged in run order: L the largest l_r, w_r = exp(l_r - L), y = Σ w_r · y_r / Σ w_r (each sum from +0 in run order,
    // the outputs by fused multiply-adds), a row's single run its own output exactly. IDRAK_CPU_HIDE=decode.runs takes it away.
    private static void DecodeRuns(RowsIn q, RowsIn keys, RowsIn values, float* y, int position, int heads, int rowsPerHead, int steps, int capacity, int dim,
        float scale, AttentionVariant variant, int paired)
    {
        int rows = heads * rowsPerHead, widest = 1;
        for (int t = 0; t < Math.Min(steps, rowsPerHead); t++)
        {
            int end = Math.Min(capacity, position + t + 1);
            widest = Math.Max(widest, end - variant.Start(end));
        }

        int runs = (widest + RunPositions - 1) / RunPositions, units = heads * (paired > 0 ? paired : rowsPerHead) * runs;
        long parts = (long)rows * runs;
        var buffer = ArrayPool<float>.Shared.Rent((int)(parts * dim + parts));
        try
        {
            fixed (float* part = buffer)
            {
                // A run a chunk (its cost past half the parallel cut-over: Rows then hands the threads one run at a time), so a
                // slower thread holds one run at the end, not a chunk of several; its lanes measured by a run's own size.
                var kernel = new CausalRuns(q, keys, values, part, part + parts * dim, position, rowsPerHead, steps, capacity, dim, scale, variant, rows, runs, paired);
                int cols = dim * RunPositions, work = Math.Max(2, ParallelThreshold / (2 * cols) + 1);
                Rows(CpuLaneSites.AttentionDecode, kernel, units, cols, work);
                var merge = new RunMerge(part, part + parts * dim, y, rowsPerHead, steps, dim, variant, rows, runs);
                Rows(CpuLaneSites.AttentionDecodeMerge, merge, rows, dim * runs, 2);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }
    }

    // DecodeRuns' units: unit u of (row or pair) p = u / runs takes run u mod runs of its row's positions into part (row ·
    // runs + run) and its log-sum-exp (-∞ for a run past the row's positions).
    private struct CausalRuns(RowsIn q, RowsIn keys, RowsIn values, float* part, float* lse, int position, int rowsPerHead, int steps, int capacity, int dim,
        float scale, AttentionVariant variant, int rows, int runs, int paired) : IRowKernel
    {
        private float* _part = part, _lse = lse;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int unit, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int run = unit % runs, row = unit / runs, other = -1;
            if (paired > 0)
            {
                int w = row % paired, j = 2 * (w / steps);
                row = row / paired * rowsPerHead + j * steps + w % steps;
                other = j + 1 < rowsPerHead / steps ? row + steps : -1;
            }

            int h = row / rowsPerHead, i = row % rowsPerHead;
            int end = Math.Min(capacity, position + i % steps + 1), from = variant.Start(end) + run * RunPositions;
            int last = Math.Min(end, from + RunPositions);
            var scores = worker.Scores(RunPositions * (other >= 0 ? 2 : 1));
            fixed (float* ps = scores)
            {
                long head = (long)h * capacity * dim;
                float* q0 = q.Row(worker, (long)row * dim, dim);
                long at = (long)row * runs + run;
                if (other >= 0)
                {
                    float* q1 = q.Row(worker, (long)other * dim, dim);
                    long at1 = (long)other * runs + run;
                    _lse[at] = AttendRows<TV, TF, Yes>(worker, q0, q1, keys.Plus(head), values.Plus(head), from, last, dim, scale, variant.Softcap, _part + at * dim,
                        _part + at1 * dim, ps, dim, dim, out _lse[at1]);
                }
                else
                {
                    _lse[at] = AttendRow<TV, TF>(worker, q0, keys.Plus(head), values.Plus(head), from, last, dim, scale, variant.Softcap, _part + at * dim, ps, dim, dim);
                }
            }
        }

        public void Redirect(ref Scratch scratch)
        {
            _part = scratch.Take((long)rows * runs * dim);
            _lse = scratch.Take((long)rows * runs);
        }
    }

    // DecodeRuns' merge, a row a unit: its runs' outputs weighted by exp(l_r - L) in run order, over their weights' total.
    private struct RunMerge(float* part, float* lse, float* y, int rowsPerHead, int steps, int dim, AttentionVariant variant, int rows, int runs) : IRowKernel
    {
        private float* _y = y;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int row, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            float* output = _y + variant.OutputRow(row, rowsPerHead, steps) * dim, l = lse + (long)row * runs;
            new Span<float>(output, dim).Clear();
            float largest = float.NegativeInfinity;
            for (int r = 0; r < runs; r++)
            {
                largest = Math.Max(largest, l[r]);
            }

            if (float.IsNegativeInfinity(largest))
            {
                return;                                                        // no positions: zeros, as AttendRows gives
            }

            float total = 0f;
            for (int r = 0; r < runs; r++)
            {
                if (float.IsNegativeInfinity(l[r]))
                {
                    continue;
                }

                float w = Fn<float, F1>.Exp(l[r] - largest);
                total += w;
                var weighted = new WeightedMap(part + ((long)row * runs + r) * dim, output, w);
                RowMap<TV, TF, WeightedMap>(ref weighted, dim);
            }

            var divide = new DivideMap(output, output, total);
            RowMap<TV, TF, DivideMap>(ref divide, dim);
        }

        public void Redirect(ref Scratch scratch) => _y = scratch.Take((long)rows * dim);
    }

    // An attention input's rows from element `offset` (a view's plane), read where they lie or through the input's type
    // into the thread's buffer of `slot` (a typed q, a typed cache).
    private static RowsIn Read(Storage s, float* words, long offset, int slot, string operation, TensorLayout? view = null) =>
        new(new TypedRanges(s, slot, operation), words, offset, view is { IsContiguousFromStart: false } ? view : null);

    // Where a head's rows lie: q's row i of head h at h · QHead + i · QRow, its keys' at h · KHead + c · KRow, its values'
    // at h · VHead + c · VRow (a view's planes read where they are); all 0: packed ([heads, rows, dim] each).
    private readonly record struct HeadSteps(long QHead, long QRow, long KHead, long KRow, long VHead, long VRow);

    // Row h · rowsPerHead + i sees cached positions up to position + i mod steps (from its window's first). `paired` (units
    // a head; 0: a row a unit): unit u of head h takes rows i + 2j · steps and i + (2j + 1) · steps (the second where the
    // head has it), u = j · steps + i, which see the same keys.
    private struct CausalRows(RowsIn q, RowsIn keys, RowsIn values, float* y, float* lse, int position, int rowsPerHead, int steps, int capacity, int dim,
        float scale, AttentionVariant variant, int rows, Indices starts, bool started, int headsPerRow, HeadSteps layout = default, int paired = 0) : IRowKernel
    {
        private float* _y = y, _lse = lse;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int unit, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int row = unit, other = -1;
            if (paired > 0)
            {
                int w = unit % paired, j = 2 * (w / steps);
                row = unit / paired * rowsPerHead + j * steps + w % steps;
                other = j + 1 < rowsPerHead / steps ? row + steps : -1;
            }

            int h = row / rowsPerHead, i = row % rowsPerHead;
            int end = Math.Min(capacity, position + i % steps + 1), start = variant.Start(end);
            if (started)
            {
                start = (int)Math.Clamp(Math.Max(start, starts[(long)(h / headsPerRow) * steps + i % steps]), 0, Math.Max(0, end));
            }
            var scores = worker.Scores(Math.Max(1, end - start) * (other >= 0 ? 2 : 1));
            fixed (float* ps = scores)
            {
                long outRow = variant.OutputRow(row, rowsPerHead, steps);
                var at = layout.QRow == 0 && layout.KRow == 0 && layout.VRow == 0
                    ? new HeadSteps((long)rowsPerHead * dim, dim, (long)capacity * dim, dim, (long)capacity * dim, dim)
                    : layout;
                float* q0 = q.Row(worker, h * at.QHead + i * at.QRow, dim);
                if (other >= 0)
                {
                    float* q1 = q.Row(worker, h * at.QHead + (i + steps) * at.QRow, dim);
                    float l = AttendRows<TV, TF, Yes>(worker, q0, q1, keys.Plus(h * at.KHead), values.Plus(h * at.VHead), start, end, dim, scale, variant.Softcap,
                        _y + outRow * dim, _y + variant.OutputRow(other, rowsPerHead, steps) * dim, ps, at.KRow, at.VRow, out float l1);
                    if (_lse != null)
                    {
                        _lse[row] = l;
                        _lse[other] = l1;
                    }
                }
                else
                {
                    float l = AttendRow<TV, TF>(worker, q0, keys.Plus(h * at.KHead), values.Plus(h * at.VHead), start, end, dim, scale, variant.Softcap,
                        _y + outRow * dim, ps, at.KRow, at.VRow);
                    if (_lse != null)
                    {
                        _lse[row] = l;
                    }
                }
            }
        }

        public void Redirect(ref Scratch scratch)
        {
            _y = scratch.Take((long)rows * dim);
            _lse = _lse == null ? null : scratch.Take(rows);
        }

        /// <summary>
        /// Units [<paramref name="u0"/>, <paramref name="u1"/>) of one head (rows, or pairs where paired; at most
        /// <see cref="TileMost"/>) as one tile: its keys read a block of <paramref name="block"/> positions at a time for
        /// every unit's scores, then each unit's exp-sum, then its values a block at a time for every unit's weighted sum,
        /// then each unit's divide and log-sum-exp. Each row's operations are Row's (AttendRows': ScoreKeys, ExpSum,
        /// WeightedRuns and the divide, each block-invariant, its sums in key order) in the same order: the same bits; a
        /// block of the head's keys and values is read once for the tile, not once for each unit. q's rows where they lie.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Tile<TV, TF>(int u0, int u1, int block, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int count = u1 - u0, h = -1;
            Span<TileEntry> entries = stackalloc TileEntry[count];
            var at = layout.QRow == 0 && layout.KRow == 0 && layout.VRow == 0
                ? new HeadSteps((long)rowsPerHead * dim, dim, (long)capacity * dim, dim, (long)capacity * dim, dim)
                : layout;
            int lo = int.MaxValue, hi = int.MinValue;
            long total = 0;
            for (int e = 0; e < count; e++)
            {
                int unit = u0 + e, row = unit, other = -1;
                if (paired > 0)
                {
                    int w = unit % paired, j = 2 * (w / steps);
                    row = unit / paired * rowsPerHead + j * steps + w % steps;
                    other = j + 1 < rowsPerHead / steps ? row + steps : -1;
                }

                h = row / rowsPerHead;
                int i = row % rowsPerHead;
                int end = Math.Min(capacity, position + i % steps + 1), start = variant.Start(end);
                if (started)
                {
                    start = (int)Math.Clamp(Math.Max(start, starts[(long)(h / headsPerRow) * steps + i % steps]), 0, Math.Max(0, end));
                }

                ref var entry = ref entries[e];
                entry.Row = row;
                entry.Other = other;
                entry.Start = start;
                entry.End = Math.Max(start, end);
                entry.Scores = total;
                entry.Max0 = entry.Max1 = float.NegativeInfinity;
                entry.Q0 = q.Row(worker, h * at.QHead + i * at.QRow, dim);
                entry.Q1 = other >= 0 ? q.Row(worker, h * at.QHead + (i + steps) * at.QRow, dim) : null;
                entry.Y0 = _y + variant.OutputRow(row, rowsPerHead, steps) * dim;
                entry.Y1 = other >= 0 ? _y + variant.OutputRow(other, rowsPerHead, steps) * dim : null;
                total += (long)(entry.End - start) * (other >= 0 ? 2 : 1);
                if (entry.End > start)
                {
                    lo = Math.Min(lo, start);
                    hi = Math.Max(hi, entry.End);
                }
            }

            var scores = worker.Scores(checked((int)Math.Max(1, total)));
            fixed (float* ps = scores)
            {
                var headKeys = keys.Plus(h * at.KHead);
                var headValues = values.Plus(h * at.VHead);
                for (int b0 = lo; b0 < hi; b0 += block)
                {
                    int b1 = Math.Min(hi, b0 + block);
                    float* kb = headKeys.Row(worker, b0 * at.KRow, (b1 - b0 - 1) * at.KRow + dim) - b0 * at.KRow;
                    for (int e = 0; e < count; e++)
                    {
                        ref var entry = ref entries[e];
                        int c0 = Math.Max(b0, entry.Start), c1 = Math.Min(b1, entry.End);
                        if (c0 >= c1)
                        {
                            continue;
                        }

                        int n = entry.End - entry.Start;
                        float* k0 = kb + entry.Start * at.KRow, s0 = ps + entry.Scores;
                        if (entry.Q1 != null)
                        {
                            ScoreKeys<TV, TF, Yes>(entry.Q0, entry.Q1, k0, at.KRow, c0 - entry.Start, c1 - entry.Start, dim, scale, variant.Softcap, s0, s0 + n,
                                ref entry.Max0, ref entry.Max1);
                        }
                        else
                        {
                            float unused = float.NegativeInfinity;
                            ScoreKeys<TV, TF, No>(entry.Q0, null, k0, at.KRow, c0 - entry.Start, c1 - entry.Start, dim, scale, variant.Softcap, s0, null,
                                ref entry.Max0, ref unused);
                        }
                    }
                }

                for (int e = 0; e < count; e++)
                {
                    ref var entry = ref entries[e];
                    new Span<float>(entry.Y0, dim).Clear();
                    if (entry.Y1 != null)
                    {
                        new Span<float>(entry.Y1, dim).Clear();
                    }

                    int n = entry.End - entry.Start;
                    if (n > 0)
                    {
                        entry.Sum0 = ExpSum<TV, TF>(ps + entry.Scores, n, entry.Max0);
                        entry.Sum1 = entry.Q1 != null ? ExpSum<TV, TF>(ps + entry.Scores + n, n, entry.Max1) : 0f;
                    }
                }

                for (int b0 = lo; b0 < hi; b0 += block)
                {
                    int b1 = Math.Min(hi, b0 + block);
                    float* vb = headValues.Row(worker, b0 * at.VRow, (b1 - b0 - 1) * at.VRow + dim) - b0 * at.VRow;
                    for (int e = 0; e < count; e++)
                    {
                        ref var entry = ref entries[e];
                        int c0 = Math.Max(b0, entry.Start), c1 = Math.Min(b1, entry.End);
                        if (c0 >= c1)
                        {
                            continue;
                        }

                        int n = entry.End - entry.Start;
                        float* v0 = vb + entry.Start * at.VRow, s0 = ps + entry.Scores;
                        if (entry.Y1 != null)
                        {
                            WeightedRuns<TV, TF, Yes>(v0, at.VRow, s0, s0 + n, c0 - entry.Start, c1 - entry.Start, entry.Y0, entry.Y1, dim);
                        }
                        else
                        {
                            WeightedRuns<TV, TF, No>(v0, at.VRow, s0, null, c0 - entry.Start, c1 - entry.Start, entry.Y0, null, dim);
                        }
                    }
                }

                for (int e = 0; e < count; e++)
                {
                    ref var entry = ref entries[e];
                    float l0 = float.NegativeInfinity, l1 = float.NegativeInfinity;
                    if (entry.End > entry.Start)
                    {
                        var divide = new DivideMap(entry.Y0, entry.Y0, entry.Sum0);
                        RowMap<TV, TF, DivideMap>(ref divide, dim);
                        l0 = entry.Max0 + LogOf(entry.Sum0);
                        if (entry.Y1 != null)
                        {
                            var divide1 = new DivideMap(entry.Y1, entry.Y1, entry.Sum1);
                            RowMap<TV, TF, DivideMap>(ref divide1, dim);
                            l1 = entry.Max1 + LogOf(entry.Sum1);
                        }
                    }

                    if (_lse != null)
                    {
                        _lse[entry.Row] = l0;
                        if (entry.Other >= 0)
                        {
                            _lse[entry.Other] = l1;
                        }
                    }
                }
            }
        }
    }

    // The most units a tile of CausalRows takes (its entries on the stack).
    private const int TileMost = 64;

    // A unit of a tile (CausalRows.Tile): its row and pair, its positions [Start, End), its scores' place in the tile's,
    // its query rows and output rows, and its running max and sum of each row.
    private struct TileEntry
    {
        public int Row, Other, Start, End;
        public long Scores;
        public float* Q0, Q1, Y0, Y1;
        public float Max0, Max1, Sum0, Sum1;
    }

    // A prompt's attention as tiles of CausalRows' units: unit t a tile (head t / tiles, its tile's units in descending
    // positions first, so the costliest go out first and the triangle's cheap tail last), `units` a head, `tile` a tile.
    private struct CausalTiles(CausalRows rows, int units, int tile, int block) : IRowKernel
    {
        private CausalRows _rows = rows;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int unit, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int tiles = (units + tile - 1) / tile, head = unit / tiles, t = tiles - 1 - unit % tiles;
            int u0 = head * units + t * tile, u1 = head * units + Math.Min(units, (t + 1) * tile);
            _rows.Tile<TV, TF>(u0, u1, block, worker);
        }

        public void Redirect(ref Scratch scratch) => _rows.Redirect(ref scratch);
    }

    // Runs `kernel` over heads [h0, h1)'s units (CausalRows' units, `units` a head; `two`: pairs of rows): as tiles of a
    // head's units (CausalTiles) where a prompt's measured form takes them (TilesChosen), else a unit at a time at
    // `operation`. `positions`: the keys the call's last row sees. A typed q (its row a thread's buffer, where a tile reads
    // every unit's at once), a decoding step's few rows and IDRAK_CPU_HIDE=attn.tiles: a unit at a time.
    private static void RunCausal(CpuLaneSite operation, CausalRows kernel, int h0, int h1, int heads, int units, int cols, int work, int positions, int dim,
        bool prompt, bool two, bool typedQ)
    {
        if (prompt && !typedQ && units > 1 && !CpuRetimes.AttentionTilesHidden)
        {
            var forced = ForcedAttentionTiles;
            var (tile, block) = forced ?? TileShape(positions, units, heads, dim, two);
            tile = Math.Clamp(tile, 1, Math.Min(TileMost, units));
            block = Math.Max(1, block);
            if (tile > 1 && (forced is not null || TilesChosen(operation, kernel, h0, units, cols, work, positions, tile, block)))
            {
                int tiles = (units + tile - 1) / tile;
                Rows(CpuLaneSites.AttentionTiles, new CausalTiles(kernel, units, tile, block), h1 * tiles, cols * tile, work, h0 * tiles);
                return;
            }
        }

        Rows(operation, kernel, h1 * units, cols, work, h0 * units);
    }

    /// <summary>A prompt's attention as tiles of these units and blocks of these positions (a tile of 1: a unit at a time), not the measured form (tests); null: measured.</summary>
    internal static (int Tile, int Block)? ForcedAttentionTiles;

    // The units a tile of a prompt's attention takes and the positions a block of its keys and values: as many units as keep
    // the tile's scores within half a core's L2 and leave the call four tiles a thread, a block's keys within half the L1d,
    // as CpuTuning reads the machine's caches (at most TileMost units; 1: no tiles).
    private static (int Tile, int Block) TileShape(int positions, int units, int heads, int dim, bool two)
    {
        var machine = CpuTuning.Machine;
        long l2 = Math.Max(256L << 10, machine.L2), l1 = Math.Max(16L << 10, machine.L1);
        long ofUnit = Math.Max(1L, (long)positions * (two ? 2 : 1) * sizeof(float));
        long byCache = l2 / 2 / ofUnit, byThreads = (long)heads * units / (4L * Math.Max(1, ComputeResources.MaxCpuThreads));
        int tile = (int)Math.Clamp(Math.Min(byCache, byThreads), 1, Math.Min(TileMost, units));
        int block = (int)Math.Clamp(l1 / 2 / ((long)dim * sizeof(float)), 4, 256) & ~3;
        return (tile, block);
    }

    // Whether tiles of `tile` units (keys and values a block of `block` positions) run a prompt's attention at this shape
    // here: kept in this process (AttentionForm, by the classes of its positions and units) or the machine's file, else
    // measured now on the call's first head's units, a unit at a time against the tiles (CpuChoices.RoundTimes and Pick:
    // each candidate's outputs are that head's, written again by the call's own run after); without measuring
    // (IDRAK_AUTOTUNE=0, or held for a device's proof) the tiles.
    private static bool TilesChosen(CpuLaneSite operation, CausalRows kernel, int h0, int units, int cols, int work, int positions, int tile, int block)
    {
        int a = SizeClass(positions), b = SizeClass(units);
        return CpuLaneSites.AttentionForm.TryGet(a, b, ComputeResources.CpuVectors, ComputeResources.MaxCpuThreads, Volatile.Read(ref s_lanesForgotten), out int kept)
            ? kept == 1
            : MeasureTiles(operation, kernel, h0, units, cols, work, a, b, tile, block);
    }

    // Whether a measurement of the forms settled with the runtime quiet in this process (CpuChoices.RoundTimes).
    private static bool s_formsSettledQuiet;

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool MeasureTiles(CpuLaneSite operation, CausalRows kernel, int h0, int units, int cols, int work, int a, int b, int tile, int block)
    {
        var vectors = ComputeResources.CpuVectors;
        int threads = ComputeResources.MaxCpuThreads, generation = Volatile.Read(ref s_lanesForgotten);
        string shape = string.Create(CultureInfo.InvariantCulture, $"AttentionTiled form 2^{a}x2^{b}");
        string fileKey = string.Create(CultureInfo.InvariantCulture, $"form {shape} {vectors} t{threads}");
        // What the candidates are: the code of both forms (CpuCode) and the tile's shape.
        string variant = string.Create(CultureInfo.InvariantCulture, $"c{CpuCode.Of(typeof(CausalTiles), typeof(CausalRows))}/rows.tiles{tile}x{block}");
        bool tiles = true;
        if (CpuChoices.TryGet(fileKey, variant, out var kept) && kept is "rows" or "tiles")
        {
            tiles = kept == "tiles";
        }
        else if (CpuTuning.Held && CpuTuning.Autotune)
        {
            return tiles;                                                   // held (a device's proof): unmeasured, nothing kept
        }
        else if (CpuTuning.Autotune)
        {
            var each = new FormCandidates(operation, kernel, h0, units, cols, work, tile, block);
            double[] times;
            long began = TuningBegan();                                     // the library's tuning events, as CUDA's and Vulkan's
            try
            {
                times = CpuChoices.RoundTimes(ref each, 2, ref s_formsSettledQuiet);
                tiles = CpuChoices.Pick(ref each, times) == 1;
            }
            finally
            {
                TuningMeasured("cpu", shape, 2, began);
            }

            ProductRoutes.Chose("cpu", shape, string.Create(CultureInfo.InvariantCulture,
                $"{(tiles ? $"tiles of {tile} units" : "a unit at a time")} (a unit at a time {times[0]:0.####} ms, tiles of {tile} units {times[1]:0.####} ms)"));
            CpuChoices.Keep(fileKey, variant, tiles ? "tiles" : "rows");
        }

        CpuLaneSites.AttentionForm.Keep(a, b, vectors, threads, generation, tiles ? 1 : 0);
        return tiles;
    }

    // The forms of a prompt's attention over one head's units: 0 a unit at a time, 1 tiles.
    private readonly struct FormCandidates(CpuLaneSite operation, CausalRows kernel, int h0, int units, int cols, int work, int tile, int block) : CpuChoices.ICandidates
    {
        public void Run(int index)
        {
            if (index == 0)
            {
                Rows(operation, kernel, (h0 + 1) * units, cols, work, h0 * units);
                return;
            }

            int tiles = (units + tile - 1) / tile;
            Rows(CpuLaneSites.AttentionTiles, new CausalTiles(kernel, units, tile, block), (h0 + 1) * tiles, cols * tile, work, h0 * tiles);
        }
    }

    // ------------------------------------------------------------------ attention over key ranges

    public override void AttentionSpansKernel(Storage q, Storage keys, Storage values, Storage starts, Storage ends, Storage y, Storage? logSumExp, int heads,
        int kvHeads, int headsPerTable, int rows, int keyRows, int dim, float scale, AttentionVariant variant = default)
    {
        if (heads <= 0 || rows <= 0 || dim <= 0)
        {
            return;
        }

        fixed (float* pq = D(q), pk = D(keys), pv = D(values), ps = D(starts), pe = D(ends), py = V(y), pl = logSumExp is null ? null : V(logSumExp))
        {
            var kernel = new SpanRows(Read(q, pq, 0, 0, "AttentionSpans"), Read(keys, pk, 0, 1, "AttentionSpans"), Read(values, pv, 0, 2, "AttentionSpans"),
                IndicesOf(starts, ps), IndicesOf(ends, pe), py, pl, heads, Math.Max(1, kvHeads), Math.Max(1, headsPerTable), rows, keyRows, dim, scale, variant.Softcap);
            Rows(CpuLaneSites.AttentionSpans, kernel, heads * rows, dim * Math.Max(1, keyRows), 2);
        }
    }

    // Query head h's row i over keys [starts, ends) of its table's row, its key/value head h / (heads / kvHeads).
    private struct SpanRows(RowsIn q, RowsIn keys, RowsIn values, Indices starts, Indices ends, float* y, float* lse, int heads, int kvHeads, int headsPerTable,
        int rows, int keyRows, int dim, float scale, float cap) : IRowKernel
    {
        private float* _y = y, _lse = lse;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int row, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int h = row / rows, i = row % rows, g = h / Math.Max(1, heads / kvHeads), b = h / headsPerTable;
            var (start, end) = SpanOf(starts, ends, (long)b * rows + i, keyRows);
            var scores = worker.Scores(Math.Max(1, end - start));
            fixed (float* ps = scores)
            {
                long head = (long)g * keyRows * dim;
                float l = AttendRow<TV, TF>(worker, q.Row(worker, (long)row * dim, dim), keys.Plus(head), values.Plus(head), start, end, dim, scale, cap, _y + (long)row * dim, ps, dim, dim);
                if (_lse != null)
                {
                    _lse[row] = l;
                }
            }
        }

        public void Redirect(ref Scratch scratch)
        {
            _y = scratch.Take((long)heads * rows * dim);
            _lse = _lse == null ? null : scratch.Take((long)heads * rows);
        }
    }

    // A row's key range, clamped to [0, keyRows].
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (int Start, int End) SpanOf(Indices starts, Indices ends, long at, int keyRows) =>
        ((int)Math.Clamp(starts[at], 0, keyRows), (int)Math.Clamp(ends[at], 0, keyRows));

    // ------------------------------------------------------------------ the gradients

    public override void AttentionSpansBackwardKernel(Storage q, Storage keys, Storage values, Storage starts, Storage ends, Storage output, Storage logSumExp,
        Storage dOutput, Storage dq, Storage dkeys, Storage dvalues, int heads, int kvHeads, int headsPerTable, int rows, int keyRows, int dim, float scale,
        AttentionVariant variant = default)
    {
        if (heads <= 0 || rows <= 0 || dim <= 0)
        {
            return;
        }

        fixed (float* pq = D(q), pk = D(keys), pv = D(values), ps = D(starts), pe = D(ends), po = D(output), pl = V(logSumExp), pdo = D(dOutput), pdq = V(dq),
            pdk = V(dkeys), pdv = V(dvalues))
        {
            var kernel = new BackwardHeads(BackwardReads(q, pq, keys, pk, values, pv, output, po, dOutput, pdo, "AttentionSpansBackward"), pl, pdq, pdk, pdv,
                IndicesOf(starts, ps), IndicesOf(ends, pe), heads, Math.Max(1, kvHeads), Math.Max(1, headsPerTable), rows, keyRows, 0, dim, scale, variant, mode: 1);
            Rows(CpuLaneSites.AttentionSpansBackward, kernel, Math.Max(1, kvHeads), heads / Math.Max(1, kvHeads) * rows * dim * Math.Max(1, keyRows), 4);
        }
    }

    public override void AttentionTiledBackwardKernel(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput,
        Storage dq, Storage dkeys, Storage dvalues, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant = default) =>
        TiledBackward(q, keys, values, output, logSumExp, dOutput, dq, dkeys, dvalues, heads, rowsPerHead, steps, capacity, dim, scale, variant, null, null, null);

    // The tiled gradients; q, keys and values views of any strides read in place (RowsIn's view mode) where given.
    private static void TiledBackward(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput, Storage dq, Storage dkeys,
        Storage dvalues, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale, AttentionVariant variant, TensorLayout? qView, TensorLayout? keysView,
        TensorLayout? valuesView)
    {
        if (heads <= 0 || rowsPerHead <= 0 || dim <= 0)
        {
            return;
        }

        fixed (float* pq = D(q), pk = D(keys), pv = D(values), po = D(output), pl = V(logSumExp), pdo = D(dOutput), pdq = V(dq), pdk = V(dkeys), pdv = V(dvalues))
        {
            var kernel = new BackwardHeads(BackwardReads(q, pq, keys, pk, values, pv, output, po, dOutput, pdo, "AttentionTiledBackward", qView, keysView, valuesView), pl,
                pdq, pdk, pdv, default, default, heads, heads, 1, rowsPerHead, capacity, Math.Max(1, steps), dim, scale, variant, mode: 0);
            Rows(CpuLaneSites.AttentionTiledBackward, kernel, heads, rowsPerHead * dim * Math.Max(1, steps), 4);
        }
    }

    // The gradients' inputs, each read where it lies or through its type a row (a block of keys) at a time.
    private readonly struct AttentionReads(RowsIn q, RowsIn keys, RowsIn values, RowsIn output, RowsIn dOutput)
    {
        public readonly RowsIn Q = q, Keys = keys, Values = values, Output = output, DOutput = dOutput;
    }

    private static AttentionReads BackwardReads(Storage q, float* pq, Storage keys, float* pk, Storage values, float* pv, Storage output, float* po, Storage dOutput,
        float* pdo, string operation, TensorLayout? qView = null, TensorLayout? keysView = null, TensorLayout? valuesView = null) =>
        new(Read(q, pq, 0, 0, operation, qView), Read(keys, pk, 0, 1, operation, keysView), Read(values, pv, 0, 2, operation, valuesView), Read(output, po, 0, 3, operation),
            Read(dOutput, pdo, 0, 4, operation));

    // A key/value head's gradients: its query heads' rows in order (spans: ranges from the tables; else causal from 0 with
    // the variant's window), each adding to dq its own row and to dkeys and dvalues the head's.
    private struct BackwardHeads(AttentionReads reads, float* lse, float* dq, float* dkeys, float* dvalues, Indices starts, Indices ends, int heads, int kvHeads,
        int headsPerTable, int rows, int keyRows, int steps, int dim, float scale, AttentionVariant variant, int mode) : IRowKernel
    {
        private float* _dq = dq, _dk = dkeys, _dv = dvalues;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int g, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            int group = Math.Max(1, heads / kvHeads);
            long head = (long)g * keyRows * dim;
            for (int h = g * group; h < (g + 1) * group; h++)
            {
                for (int i = 0; i < rows; i++)
                {
                    int start, end;
                    if (mode == 1)
                    {
                        (start, end) = SpanOf(starts, ends, (long)(h / headsPerTable) * rows + i, keyRows);
                    }
                    else
                    {
                        end = Math.Min(keyRows, i % steps + 1);
                        start = variant.Start(end);
                        if (mode == 2)
                        {
                            start = (int)Math.Clamp(Math.Max(start, starts[(long)(h / headsPerTable) * steps + i % steps]), 0, end);
                        }
                    }

                    if (end <= start)
                    {
                        continue;
                    }

                    long row = ((long)h * rows + i) * dim;
                    RowGradient<TV, TF>(worker, reads.Q.Row(worker, row, dim), reads.Keys.Plus(head), reads.Values.Plus(head), reads.Output.Row(worker, row, dim), lse[(long)h * rows + i],
                        reads.DOutput.Row(worker, row, dim), _dq + row, _dk + head, _dv + head, start, end, dim, scale, variant.Softcap);
                }
            }
        }

        public void Redirect(ref Scratch scratch)
        {
            _dq = scratch.Take((long)heads * rows * dim);
            _dk = scratch.Take((long)kvHeads * keyRows * dim);
            _dv = scratch.Take((long)kvHeads * keyRows * dim);
        }
    }

    // One row's gradients: P_c = e^(s_c - lse), dP_c = dO · v_c, dS_c = P_c (dP_c - Δ) (times the cap's slope), Δ = dO · O;
    // dv_c += P_c dO, dq += scale Σ dS_c k_c, dk_c += scale dS_c q, the keys in order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RowGradient<TV, TF>(CpuWorker worker, float* q, RowsIn keys, RowsIn values, float* o, float lse, float* dO, float* dq, float* dk, float* dv, int start, int end,
        int dim, float scale, float cap) where TV : unmanaged where TF : struct, IFloats<TV>
    {
        var delta = new DotTerms(dO, o);
        float d = Reduce16<TV, TF, DotTerms>(ref delta, dim);
        for (int c = start; c < end; c++)
        {
            float* k = keys.Row(worker, (long)c * dim, dim), v = values.Row(worker, (long)c * dim, dim);
            var scoreTerms = new DotTerms(q, k);
            float s = Reduce16<TV, TF, DotTerms>(ref scoreTerms, dim) * scale, slope = 1f;
            if (cap > 0f)
            {
                s = Fn<float, F1>.Tanh(s / cap) * cap;
                slope = 1f - s / cap * (s / cap);
            }

            float p = Fn<float, F1>.Exp(s - lse);
            var dpTerms = new DotTerms(dO, v);
            float dp = Reduce16<TV, TF, DotTerms>(ref dpTerms, dim);
            float ds = p * (dp - d) * slope * scale;
            var toV = new WeightedMap(dO, dv + (long)c * dim, p);
            RowMap<TV, TF, WeightedMap>(ref toV, dim);
            var toQ = new WeightedMap(k, dq, ds);
            RowMap<TV, TF, WeightedMap>(ref toQ, dim);
            var toK = new WeightedMap(q, dk + (long)c * dim, ds);
            RowMap<TV, TF, WeightedMap>(ref toK, dim);
        }
    }

    // ------------------------------------------------------------------ packed sequences and rows of different lengths

    public bool SupportsSegmented(int dim, AttentionVariant variant) => true;

    public bool SupportsRows(int dim, AttentionVariant variant) => true;

    bool ISegmentedAttentionBackend.TryAttentionSegmented(Storage q, Storage keys, Storage values, Storage y, Storage? logSumExp, Storage starts, Storage ends, int heads,
        int headsPerRow, int rowsPerHead, int steps, int dim, float scale, AttentionVariant variant)
    {
        if (heads <= 0 || rowsPerHead <= 0 || dim <= 0)
        {
            return true;
        }

        fixed (float* pq = D(q), pk = D(keys), pv = D(values), ps = D(starts), py = V(y), pl = logSumExp is null ? null : V(logSumExp))
        {
            var plain = variant with { Merged = 0 };
            var kernel = new CausalRows(Read(q, pq, 0, 0, "AttentionSegmented"), Read(keys, pk, 0, 1, "AttentionSegmented"), Read(values, pv, 0, 2, "AttentionSegmented"),
                py, pl, 0, rowsPerHead, Math.Max(1, steps), steps, dim, scale, plain, heads * rowsPerHead, IndicesOf(starts, ps), true, Math.Max(1, headsPerRow));
            Rows(CpuLaneSites.AttentionSegmented, kernel, heads * rowsPerHead, dim * Math.Max(1, steps), 2);
        }

        return true;
    }

    bool ISegmentedAttentionBackend.TryAttentionSegmentedBackward(Storage q, Storage keys, Storage values, Storage output, Storage logSumExp, Storage dOutput, Storage dq, Storage dkeys,
        Storage dvalues, Storage starts, Storage ends, int heads, int headsPerRow, int rowsPerHead, int steps, int dim, float scale, AttentionVariant variant)
    {
        if (heads <= 0 || rowsPerHead <= 0 || dim <= 0)
        {
            return true;
        }

        fixed (float* pq = D(q), pk = D(keys), pv = D(values), po = D(output), pl = V(logSumExp), pdo = D(dOutput), pdq = V(dq), pdk = V(dkeys), pdv = V(dvalues),
            ps = D(starts))
        {
            var kernel = new BackwardHeads(BackwardReads(q, pq, keys, pk, values, pv, output, po, dOutput, pdo, "AttentionSegmentedBackward"), pl, pdq, pdk, pdv,
                IndicesOf(starts, ps), default, heads, heads, Math.Max(1, headsPerRow), rowsPerHead, steps, Math.Max(1, steps), dim, scale, variant, mode: 2);
            Rows(CpuLaneSites.AttentionSegmentedBackward, kernel, heads, rowsPerHead * dim * Math.Max(1, steps), 4);
        }

        return true;
    }

    bool IRowAttentionBackend.TryAttentionRows(Storage q, Storage keys, Storage values, Storage position, Storage y, Storage starts, int heads, int headsPerRow, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant)
    {
        int rows = heads * rowsPerHead;
        if (rows <= 0 || dim <= 0)
        {
            return true;
        }

        fixed (float* pq = D(q), pk = D(keys), pv = D(values), pp = D(position), py = V(y), ps = D(starts))
        {
            long start = IndicesOf(position, pp)[0];
            var kernel = new CausalRows(Read(q, pq, 0, 0, "AttentionRows"), Read(keys, pk, 0, 1, "AttentionRows"), Read(values, pv, 0, 2, "AttentionRows"), py, null,
                (int)start, rowsPerHead, Math.Max(1, steps), capacity, dim, scale, variant, rows, IndicesOf(starts, ps), true, Math.Max(1, headsPerRow));
            Rows(CpuLaneSites.AttentionRows, kernel, rows, dim * Math.Min(capacity, (int)start + Math.Max(1, steps)), 2);
        }

        return true;
    }

    // ------------------------------------------------------------------ the cache and its mask

    // Each head's new rows into the cache: the source's values (read through its type a chunk at a time where typed) as the
    // cache holds them: float32's own words, or written through the cache's type (a typed cache: its rows whole groups of
    // the type's blocks); a source of the cache's own description copied as its stored bytes (nothing read or rounded).
    /// <inheritdoc />
    /// <remarks>
    /// The CPU's write and attention kernels read and write a typed cache through its type, a row range at a time into the
    /// thread's buffer (<see cref="TypedRanges"/>), so it holds rows of every type whose values float32 holds; one whose
    /// values need float64 is refused (never narrowed).
    /// </remarks>
    public override string? StoredKeyValueRefusal(IElementType row, int dim, long bytes)
    {
        ArgumentNullException.ThrowIfNull(row);
        return WideValues(row) ? $"{row.Name}'s values need float64, which the CPU's attention never narrows to float32" : null;
    }

    // The precision gate's choice takes the CPU's float16 rows (measured as fast as float32 or faster at every depth and
    // thread count tried, half the memory): float16 where the key and value weights' types admit one float16 rounding.
    internal override bool ChoosesStoredHalfKeyValues => true;

    public override void KeyValueWriteKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim)
    {
        long start;
        fixed (float* pp = D(position))
        {
            start = IndicesOf(position, pp)[0];
        }

        long count = Math.Clamp(capacity - start, 0, steps) * (long)dim;
        if (count <= 0)
        {
            return;
        }

        fixed (float* ws = D(source), wc = D(cache))
        {
            var cacheType = NativeFloats(cache) ? null : cache.Type;
            bool sameBytes = cacheType is not null && source.Typed && source.Type.Description == cacheType.Description;
            TypedRanges ts = sameBytes ? default : new(source, 0, "KeyValueWrite");
            long unit = cacheType is null ? 1 : Math.Max(1, cacheType.Description.UnitValues), piece = Math.Max(unit, ChunkValues / unit * unit);
            // A worker for a typed source's ranges alone (float32's own words are read where they lie).
            var worker = ts.Typed ? RentWorker() : null;
            try
            {
                for (int h = 0; h < heads; h++)
                {
                    long from = (long)h * steps * dim, to = (h * (long)capacity + start) * dim;
                    if (cacheType is not null && (to % unit != 0 || count % unit != 0 || (sameBytes && from % unit != 0)))
                    {
                        throw new NotSupportedException($"The CPU's KeyValueWrite writes a cache of {cacheType.Name} whole groups of {unit} values: rows of {dim} from row {start} are not.");
                    }

                    if (sameBytes)
                    {
                        long bytes = cacheType!.ByteCount(count);
                        Buffer.MemoryCopy((byte*)ws + cacheType.ByteCount(from), (byte*)wc + cacheType.ByteCount(to), bytes, bytes);
                        continue;
                    }

                    for (long c = 0; c < count; c += piece)
                    {
                        int length = (int)Math.Min(piece, count - c);
                        var values = new ReadOnlySpan<float>(ts.At(worker!, ws, from + c, length) + from + c, length);
                        if (cacheType is null)
                        {
                            values.CopyTo(new Span<float>(wc + to + c, length));
                        }
                        else
                        {
                            // Each row rounded once as every device's cache write rounds it (a scaled row by its largest value).
                            Generation.KeyValueLayouts.RoundRows(cacheType, values, new Span<byte>((byte*)wc + cacheType.ByteCount(to + c), (int)cacheType.ByteCount(length)));
                        }
                    }
                }
            }
            finally
            {
                if (worker is not null)
                {
                    ReturnWorker(worker);
                }
            }
        }
    }

    public override void DecoderMaskKernel(Storage position, Storage mask, int rows, int capacity)
    {
        var m = V(mask);
        long start;
        fixed (float* pp = D(position))
        {
            start = IndicesOf(position, pp)[0];
        }

        for (int i = 0; i < rows; i++)
        {
            var row = m.AsSpan(i * capacity, capacity);
            int visible = (int)Math.Clamp(start + i + 1, 0, capacity);
            row[..visible].Clear();
            row[visible..].Fill(-1e9f);
        }
    }
}
