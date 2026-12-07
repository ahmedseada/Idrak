// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// A prompt's attention over the float32 cache on the device's matrix units (KHR cooperative matrices of bfloat16 operands,
// subgroup scope: a lane VulkanBackend.Half.cs measures against attention_tiled and the decoding kernel). Every operand
// is float32 (the queries, the cache's keys and values, the weights), so each enters as its three bfloat16 terms, exact
// (VulkanKernels.BFloat16Terms: v = hi + mid + lo, bfloat16 having float32's exponent range, so nothing is scaled), staged
// as bfloat16 bits two a word; of the nine term products the six of the largest levels are kept (CoopProducts, smallest
// first, each dropped one at most about 2^-24 of |a| |b|), summed into a fresh accumulator a matrix depth (S) or a tile
// (the weighted values) and added in float32 arithmetic, as the float32 product's lane does. The rest is
// attention_coop_h's (VulkanKernels.HalfCoop.cs): a workgroup takes `tiles` M-row tiles of one head's query rows (its
// subgroup s the tile s) and goes through the keys a tile of C at a time (C = max(16, N, K)): the keys staged transposed,
// S on the matrices into workgroup memory; the scores scaled and soft-capped (-∞ outside each row's causal range and
// window), each row's online max, rescale and total in float32; the weights' terms staged; the values staged and each
// output accumulator O ← O ⊙ alpha + Σ P_i · V_j; at the end O / total. Arithmetic in another order than the SIMT
// kernels' (the matrices' sums): a lane, held to the float64 reference.
//
// Workgroup memory, each phase separated by a barrier (words: two bfloat16 values each, rows padded to whole 16-byte
// steps): qTerms [3 · rows · (D / 2 + 4)] written once a block; kv holds the tile's keys' terms transposed
// [3 · D · (C / 2 + 4)], then its values' [3 · C · (D / 2 + 4)]; pTerms [3 · rows · (C / 2 + 4)]; scores [rows · C] the
// scores, then the weights, and at the end each output tile [M · N] a subgroup; alphas [rows · N]; max, total [rows].
internal static partial class VulkanKernels
{
    /// <summary>Head sizes the float32 cache's cooperative lane is built for, a kernel each (zeros past a head size).</summary>
    internal static readonly int[] FloatCoopDims = [64, 128];

    /// <summary>The class of head size <paramref name="dim"/> (an index into <see cref="FloatCoopDims"/>), or -1 past the largest.</summary>
    internal static int FloatCoopClass(int dim) => dim <= 0 ? -1 : dim <= 64 ? 0 : dim <= 128 ? 1 : -1;

    /// <summary>Whether <paramref name="dim"/> is one of <see cref="FloatCoopDims"/>: the size at its own class (nothing searched for).</summary>
    internal static bool FloatCoopDim(int dim) => FloatCoopClass(dim) is var c and >= 0 && FloatCoopDims[c] == dim;

    /// <summary>M-row tiles a workgroup of the float32 cache's cooperative lane takes at head-size class <paramref name="dimClass"/>.</summary>
    internal static int FloatCoopTiles(int dimClass) => dimClass <= 64 ? 2 : 1;

    /// <summary>Keys a tile of the float32 cache's cooperative lane takes in <paramref name="shape"/>.</summary>
    internal static int FloatCoopKeys(CoopShape shape) => Math.Max(16, Math.Max(shape.N, shape.K));

    /// <summary>
    /// The float32 cache's cooperative lane for bfloat16 matrices of <paramref name="shape"/> (float32 sums; M, N and K
    /// each 8, 16 or 32), head sizes up to <paramref name="dimClass"/>, workgroups of <paramref name="width"/> (at least
    /// <see cref="FloatCoopTiles"/> subgroups).
    /// </summary>
    public static SpirvKernel FloatCoop(CoopShape shape, int dimClass, int width)
    {
        if (!CoopShapeUsable(shape) || !FloatCoopDim(dimClass))
        {
            throw new ArgumentOutOfRangeException(nameof(shape), $"{shape} at head size {dimClass}: matrix sizes 8, 16 or 32, a head-size class of FloatCoopDims.");
        }

        CheckWidth(width, 0);
        return Building(width, 0, () => FloatCoopAttention(shape, dimClass));
    }

    private static SpirvKernel FloatCoopAttention(CoopShape shape, int dimClass)
    {
        var (M, N, K) = (shape.M, shape.N, shape.K);
        const int Terms = CoopTerms, PadWords = 4;
        int keysPerTile = FloatCoopKeys(shape), width = Block, tiles = FloatCoopTiles(dimClass), rows = M * tiles, D = dimClass;
        int qStride = D / 2 + PadWords, ktStride = keysPerTile / 2 + PadWords, vStride = D / 2 + PadWords, pStride = keysPerTile / 2 + PadWords;
        int qPlane = rows * qStride, ktPlane = D * ktStride, vPlane = keysPerTile * vStride, pPlane = rows * pStride;
        var k = new KernelBuilder($"attention_coop_bf16x3_d{D}_m{M}n{N}k{K}", width);
        var (q, keys, values, position, y) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("position"), k.Buffer("y"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var scale = k.PushFloat("scale");
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        var qTerms = k.SharedWords("qTerms", Terms * qPlane);
        var kv = k.SharedWords("kv", Terms * Math.Max(ktPlane, vPlane));
        var pTerms = k.SharedWords("pTerms", Terms * pPlane);
        var scores = k.Shared("scores", rows * keysPerTile);
        var alphas = k.Shared("alphas", rows * N);
        var maxes = k.Shared("max", rows);
        var totals = k.Shared("total", rows);

        uint aType = k.MatrixType(M, K, MatrixUse.A, MatrixComponent.BFloat16), bType = k.MatrixType(K, N, MatrixUse.B, MatrixComponent.BFloat16);
        uint cType = k.MatrixType(M, N, MatrixUse.Accumulator, MatrixComponent.Float);
        var outputs = new uint[D / N];
        for (int j = 0; j < outputs.Length; j++)
        {
            outputs[j] = k.MatrixLocal(cType);
        }

        var tileScores = new uint[keysPerTile / N];
        for (int j = 0; j < tileScores.Length; j++)
        {
            tileScores[j] = k.MatrixLocal(cType);
        }

        uint block = k.MatrixLocal(cType);
        var tid = k.LocalX;
        var tile = k.SubgroupId;                                             // this subgroup's tile of rows
        var active = tile < tiles;
        var start = position[k.Int(0)].ToInt();
        var blocksPerHead = (rowsPerHead + (rows - 1)) / rows;

        // A pair of values' three terms into three words of `target` (the first value's term in the low half), `plane` apart.
        void StorePair(SharedWords target, Val at, int plane, Val first, Val second)
        {
            var (f0, f1, f2) = BFloat16Terms(k, first);
            var (s0, s1, s2) = BFloat16Terms(k, second);
            target[at] = (f0.AsUInt() >> 16) | (s0.AsUInt() & k.UInt(0xFFFF0000u));
            target[at + plane] = (f1.AsUInt() >> 16) | (s1.AsUInt() & k.UInt(0xFFFF0000u));
            target[at + 2 * plane] = (f2.AsUInt() >> 16) | (s2.AsUInt() & k.UInt(0xFFFF0000u));
        }

        k.For(k.GroupX, heads * blocksPerHead, blk =>
        {
            var h = blk / blocksPerHead;
            var r0 = blk % blocksPerHead * rows;
            var first = h * capacity;                                         // the head's first cached row
            var queryBase = h * rowsPerHead;

            // The block's positions (as attention_tiled: its rows' largest step, from its smallest step's window start).
            var last = k.Min(r0 + rows, rowsPerHead) - 1;
            var wraps = (last / steps).Ne(r0 / steps);
            var lastStep = k.Select(wraps, steps - 1, last % steps);
            var count = k.Min(start + lastStep, capacity - 1) + 1;
            var firstStep = k.Select(wraps, k.Int(0), r0 % steps);
            var from = WindowStart(k, k.Min(start + firstStep, capacity - 1) + 1, window);

            // 1. The queries' terms, pairs along the head (zeros past it); the rows' state.
            k.For(tid, k.Int(rows), width, r =>
            {
                maxes[r] = k.Float(float.NegativeInfinity);
                totals[r] = k.Float(0f);
            });
            k.For(tid, k.Int(rows * (D / 2)), width, i =>
            {
                var (r, w) = (i / (D / 2), i % (D / 2));
                var row = queryBase + k.Min(r0 + r, rowsPerHead - 1);
                var (a, b) = (k.Local(0f), k.Local(0f));
                k.If(2 * w < dim, () => a.V = q[row * dim + 2 * w]);
                k.If(2 * w + 1 < dim, () => b.V = q[row * dim + 2 * w + 1]);
                StorePair(qTerms, r * qStride + w, qPlane, a.V, b.V);
            });
            foreach (var o in outputs)
            {
                k.MatrixZero(o, cType);
            }

            k.Barrier();

            // 2. The keys, a tile at a time.
            k.For(from, count, keysPerTile, c0 =>
            {
                var used = k.Min(count - c0, k.Int(keysPerTile));

                // The keys' terms transposed, pairs of keys a word: kv[term][d · ktStride + c / 2].
                k.For(tid, k.Int(keysPerTile / 2 * D), width, i =>
                {
                    var (cp, d) = (i / D, i % D);
                    var (a, b) = (k.Local(0f), k.Local(0f));
                    k.If((2 * cp < used) & (d < dim), () => a.V = keys[(first + c0 + 2 * cp) * dim + d]);
                    k.If((2 * cp + 1 < used) & (d < dim), () => b.V = keys[(first + c0 + 2 * cp + 1) * dim + d]);
                    StorePair(kv, d * ktStride + cp, ktPlane, a.V, b.V);
                });
                k.Barrier();

                // S: per matrix depth, the six kept term products into a fresh block, added to the tile's scores.
                k.If(active, () =>
                {
                    foreach (var t in tileScores)
                    {
                        k.MatrixZero(t, cType);
                    }

                    for (int kq = 0; kq < D; kq += K)
                    {
                        var aT = new uint[Terms];
                        for (int t = 0; t < Terms; t++)
                        {
                            aT[t] = k.MatrixLoad(aType, qTerms, tile * (M * qStride) + (t * qPlane + kq / 2), qStride);
                        }

                        for (int j = 0; j < tileScores.Length; j++)
                        {
                            var bT = new uint[Terms];
                            for (int t = 0; t < Terms; t++)
                            {
                                bT[t] = k.MatrixLoad(bType, kv, k.Int(t * ktPlane + kq * ktStride + j * N / 2), ktStride);
                            }

                            k.MatrixZero(block, cType);
                            foreach (var (ia, jb) in CoopProducts)
                            {
                                k.MatrixMulAdd(block, cType, aT[ia], bT[jb]);
                            }

                            k.MatrixAdd(tileScores[j], cType, block);
                        }
                    }

                    for (int j = 0; j < tileScores.Length; j++)
                    {
                        k.MatrixStore(tileScores[j], cType, scores, tile * (M * keysPerTile) + j * N, keysPerTile);
                    }
                });
                k.Barrier();

                // Each score scaled and soft-capped, -∞ outside its row's range.
                k.For(tid, k.Int(rows * keysPerTile), width, i =>
                {
                    var (r, c) = (i / keysPerTile, i % keysPerTile);
                    var mine = k.Min(r0 + r, rowsPerHead - 1);
                    var limit = k.Min(start + mine % steps, capacity - 1) + 1;
                    var key = c0 + c;
                    var seen = (key < limit) & (key >= WindowStart(k, limit, window)) & (c < used);
                    scores[i] = k.Select(seen, Capped(k, scores[i] * scale, softcap), k.Float(float.NegativeInfinity));
                });
                k.Barrier();

                // Each row's max over the tile, its rescale (1 while the row has seen nothing) and its total rescaled.
                k.For(tid, k.Int(rows), width, r =>
                {
                    var tileMax = scores[r * keysPerTile];
                    for (int c = 1; c < keysPerTile; c++)
                    {
                        tileMax = k.Max(tileMax, scores[r * keysPerTile + c]);
                    }

                    var old = maxes[r];
                    var updated = k.Max(old, tileMax);
                    var alpha = k.Select(updated > float.NegativeInfinity, k.Exp(old - updated), k.Float(1f));
                    maxes[r] = updated;
                    totals[r] = totals[r] * alpha;
                    for (int c = 0; c < N; c++)
                    {
                        alphas[r * N + c] = alpha;
                    }
                });
                k.Barrier();

                // The weights (0 outside), and their terms, pairs of keys a word.
                k.For(tid, k.Int(rows * (keysPerTile / 2)), width, i =>
                {
                    var (r, cp) = (i / (keysPerTile / 2), i % (keysPerTile / 2));
                    var at = r * keysPerTile + 2 * cp;
                    var (p0, p1) = (k.Local(0f), k.Local(0f));
                    var (s0, s1) = (scores[at], scores[at + 1]);
                    k.If(s0 > float.NegativeInfinity, () => p0.V = k.Exp(s0 - maxes[r]));
                    k.If(s1 > float.NegativeInfinity, () => p1.V = k.Exp(s1 - maxes[r]));
                    scores[at] = p0.V;
                    scores[at + 1] = p1.V;
                    StorePair(pTerms, r * pStride + cp, pPlane, p0.V, p1.V);
                });
                k.Barrier();

                // Each row's total (its weights in key order); the values' terms, pairs along the head: kv[term][c · vStride + d / 2].
                k.For(tid, k.Int(rows), width, r =>
                {
                    var total = totals[r];
                    for (int c = 0; c < keysPerTile; c++)
                    {
                        total = total + scores[r * keysPerTile + c];
                    }

                    totals[r] = total;
                });
                k.For(tid, k.Int(keysPerTile * (D / 2)), width, i =>
                {
                    var (c, w) = (i / (D / 2), i % (D / 2));
                    var (a, b) = (k.Local(0f), k.Local(0f));
                    k.If((c < used) & (2 * w < dim), () => a.V = values[(first + c0 + c) * dim + 2 * w]);
                    k.If((c < used) & (2 * w + 1 < dim), () => b.V = values[(first + c0 + c) * dim + 2 * w + 1]);
                    StorePair(kv, c * vStride + w, vPlane, a.V, b.V);
                });
                k.Barrier();

                // O ← O ⊙ alpha + Σ P_i · V_j: the tile's kept term products summed from zeros on the matrices, added in
                // float32 arithmetic.
                k.If(active, () =>
                {
                    uint factors = k.MatrixLoadFloat(cType, alphas, tile * (M * N), N);
                    var pT = new uint[keysPerTile / K, Terms];
                    for (int kk = 0; kk < keysPerTile; kk += K)
                    {
                        for (int t = 0; t < Terms; t++)
                        {
                            pT[kk / K, t] = k.MatrixLoad(aType, pTerms, tile * (M * pStride) + (t * pPlane + kk / 2), pStride);
                        }
                    }

                    for (int j = 0; j < outputs.Length; j++)
                    {
                        k.MatrixZero(block, cType);
                        for (int kk = 0; kk < keysPerTile; kk += K)
                        {
                            var vT = new uint[Terms];
                            for (int t = 0; t < Terms; t++)
                            {
                                vT[t] = k.MatrixLoad(bType, kv, k.Int(t * vPlane + kk * vStride + j * N / 2), vStride);
                            }

                            foreach (var (ia, jb) in CoopProducts)
                            {
                                k.MatrixMulAdd(block, cType, pT[kk / K, ia], vT[jb]);
                            }
                        }

                        k.MatrixScaleAdd(outputs[j], cType, factors, block);
                    }
                });
                k.Barrier();                                                  // kv, the weights' terms and alphas read before the next tile
            });

            // 3. The rows, an output tile of N dimensions at a time: O / total.
            for (int j = 0; j < outputs.Length; j++)
            {
                int column = j * N;
                k.If(active, () => k.MatrixStore(outputs[j], cType, scores, tile * (M * N), N));
                k.Barrier();
                k.For(tid, k.Int(rows * N), width, i =>
                {
                    var (r, c) = (i / N, i % N);
                    var d = column + c;
                    k.If((r0 + r < rowsPerHead) & (d < dim), () => y[(queryBase + r0 + r) * dim + d] = scores[i] / totals[r]);
                });
                k.Barrier();                                                  // the tile read before the next is stored
            }
        }, k.GroupsX);
        return k.Build();
    }
}
