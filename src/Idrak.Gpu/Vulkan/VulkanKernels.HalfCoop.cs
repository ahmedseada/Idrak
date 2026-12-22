// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The float16 cache's attention on the device's matrix units (KHR cooperative matrices, subgroup scope: a lane
// VulkanBackend.Half.cs measures against the SIMT kernels, for prompts and, with its keys split, for decoding). The
// keys and values go into the matrices as the cache stores them (float16, exact); the queries and the weights, float32,
// each as two float16 terms (the first 11 significant bits cut by an integer mask, and the rest rounded: about 22 of float32's 24 bits; the products exact in the
// 32-bit sums), the queries first scaled by a power of two a row (their largest into [2^14, 2^15), undone on the
// scores) and the weights by 2^14 (undone on the outputs), so neither leaves float16's range. A workgroup takes `tiles`
// M-row tiles of one head's query rows (its subgroup s the tile s: the width gives every tile a subgroup) and goes
// through a split's keys 32 at a time:
//   1. the keys staged transposed as float16 (zeros past the tile's keys or the head), S = Q_lo · Kᵀ + Q_hi · Kᵀ on the
//      matrices, stored to workgroup memory;
//   2. each score scaled back, scaled and soft-capped (-∞ outside its row's causal range and window), each row's max over
//      the tile and its rescale alpha = exp(old max - new max), the weights exp(s - max) (0 outside) as two terms, and
//      each row's total, total · alpha + its weights in key order;
//   3. the values staged as float16, and each output accumulator O ← O ⊙ alpha (alpha a matrix, each row's replicated)
//      + (P_lo · V + P_hi · V), the tile's products summed on the matrices from zeros and added in float32 arithmetic.
// At the end each row is O / (total · 2^14); with splits (grid y > 1) each split's (weighted values, max, total) goes to
// part [rows, splits, dim + 2] for attention_combine, as attention_decode's. Rows past the head's repeat its last and
// store nothing. Arithmetic in another order than the SIMT kernels' (the matrices' sums): a lane, held to the float64
// reference.
//
// Workgroup memory, each phase separated by a barrier: qHi, qLo [rows · (D + 8)] written once a block; kv holds the
// tile's keys transposed [D · 40], then its values [32 · (D + 8)]; scores [rows · 32] the scores, then the weights, and
// at the end each output tile [M · N] a subgroup; pHi, pLo [rows · 40]; alphas [rows · N]; shifts, max, total [rows].
internal static partial class VulkanKernels
{
    /// <summary>Head sizes the cooperative lane is built for, a kernel each: a head size takes the first that holds it (zeros past it).</summary>
    internal static readonly int[] HalfCoopDims = [64, 128, 256];

    /// <summary>The class of head size <paramref name="dim"/> (an index into <see cref="HalfCoopDims"/>), or -1 past the largest.</summary>
    internal static int HalfCoopClass(int dim) => dim <= 0 ? -1 : dim <= 64 ? 0 : dim <= 128 ? 1 : dim <= 256 ? 2 : -1;

    /// <summary>Whether <paramref name="dim"/> is one of <see cref="HalfCoopDims"/>: the size at its own class (nothing searched for).</summary>
    internal static bool HalfCoopDim(int dim) => HalfCoopClass(dim) is var c and >= 0 && HalfCoopDims[c] == dim;

    /// <summary>M-row tiles a workgroup of the cooperative lane takes at head-size class <paramref name="dimClass"/> (what its workgroup memory holds).</summary>
    internal static int HalfCoopTiles(int dimClass) => dimClass <= 64 ? 4 : dimClass <= 128 ? 2 : 1;

    /// <summary>Keys a tile of the cooperative lane takes (a multiple of every matrix size it is built for).</summary>
    internal const int HalfCoopKeys = 32;

    /// <summary>
    /// The cooperative lane over a float16 cache for matrices of <paramref name="shape"/> (float16 operands, float32
    /// sums; M, N and K each 8, 16 or 32), head sizes up to <paramref name="dimClass"/>, workgroups of
    /// <paramref name="width"/> (at least <see cref="HalfCoopTiles"/> subgroups).
    /// </summary>
    public static SpirvKernel HalfCoop(CoopShape shape, int dimClass, int width)
    {
        if (!CoopShapeUsable(shape) || !HalfCoopDim(dimClass))
        {
            throw new ArgumentOutOfRangeException(nameof(shape), $"{shape} at head size {dimClass}: matrix sizes 8, 16 or 32, a head-size class of HalfCoopDims.");
        }

        CheckWidth(width, 0);
        return Building(width, 0, () => HalfCoopAttention(shape, dimClass));
    }

    private static SpirvKernel HalfCoopAttention(CoopShape shape, int dimClass)
    {
        var (M, N, K) = (shape.M, shape.N, shape.K);
        const int Keys = HalfCoopKeys, Pad = 8;
        const float Weights = 16384f;                                       // 2^14: the weights' scale in the matrices
        int width = Block, tiles = HalfCoopTiles(dimClass), rows = M * tiles, D = dimClass;
        int qStride = D + Pad, ktStride = Keys + Pad, vStride = D + Pad, pStride = Keys + Pad;
        var k = new KernelBuilder($"attention_coop_h_d{D}_m{M}n{N}k{K}", width);
        var (q, keys, values, position, y) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("position"), k.Buffer("y"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var scale = k.PushFloat("scale");
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        var qHi = k.SharedHalf("qHi", rows * qStride);
        var qLo = k.SharedHalf("qLo", rows * qStride);
        var kv = k.SharedHalf("kv", Math.Max(D * ktStride, Keys * vStride));
        var pHi = k.SharedHalf("pHi", rows * pStride);
        var pLo = k.SharedHalf("pLo", rows * pStride);
        var scores = k.Shared("scores", rows * Keys);
        var alphas = k.Shared("alphas", rows * N);
        var shifts = k.Shared("shifts", rows);
        var maxes = k.Shared("max", rows);
        var totals = k.Shared("total", rows);

        uint aType = k.MatrixType(M, K, MatrixUse.A), bType = k.MatrixType(K, N, MatrixUse.B), cType = k.MatrixType(M, N, MatrixUse.Accumulator);
        var outputs = new uint[D / N];
        for (int j = 0; j < outputs.Length; j++)
        {
            outputs[j] = k.MatrixLocal(cType);
        }

        var tileScores = new uint[Keys / N];
        for (int j = 0; j < tileScores.Length; j++)
        {
            tileScores[j] = k.MatrixLocal(cType);
        }

        uint tileValues = k.MatrixLocal(cType);

        var tid = k.LocalX;
        var tile = k.SubgroupId;                                             // this subgroup's tile of rows
        var active = tile < tiles;
        var start = position[k.Int(0)].ToInt();
        var (splits, split) = (k.GroupsY, k.GroupY);
        var blocksPerHead = (rowsPerHead + (rows - 1)) / rows;
        var words = dim / 2;

        // 2^s for a shift s in [-126, 126] (a normal float, from its exponent bits).
        Val Power(Val shift) => ((shift + 127) << 23).AsFloat();

        // x's sign, exponent and first 10 mantissa bits (a float16 wherever x is in its normal range), cut with an integer
        // mask so no compiler folds the split away; x - High(x) is exact.
        Val High(Val x) => (x.AsUInt() & k.UInt(0xFFFFE000u)).AsFloat();

        k.For(k.GroupX, heads * blocksPerHead, block =>
        {
            var h = block / blocksPerHead;
            var r0 = block % blocksPerHead * rows;
            var first = h * capacity;                                         // the head's first cached row
            var queryBase = h * rowsPerHead;

            // The block's positions (as attention_tiled: its rows' largest step, from its smallest step's window start),
            // and this split's share of them in whole tiles.
            var last = k.Min(r0 + rows, rowsPerHead) - 1;
            var wraps = (last / steps).Ne(r0 / steps);
            var lastStep = k.Select(wraps, steps - 1, last % steps);
            var count = k.Min(start + lastStep, capacity - 1) + 1;
            var firstStep = k.Select(wraps, k.Int(0), r0 % steps);
            var from = WindowStart(k, k.Min(start + firstStep, capacity - 1) + 1, window);
            var perSplit = ((count - from + (Keys - 1)) / Keys + splits - 1) / splits * Keys;
            var lo = from + split * perSplit;
            var hi = k.Min(count, lo + perSplit);

            // 1. Each query row's power of two, then its two float16 terms (zeros past the head size).
            k.For(tid, k.Int(rows), width, r =>
            {
                var row = queryBase + k.Min(r0 + r, rowsPerHead - 1);
                var best = k.Local(0f);
                k.For(k.Int(0), dim, 1, d => best.V = k.Max(best.V, k.Abs(q[row * dim + d])));
                var exponent = k.BitFieldUExtract(best.V.AsInt(), 23, 8);                 // 0 for zeros
                shifts[r] = k.Clamp(141 - exponent, k.Int(-126), k.Int(126)).AsFloat();
                maxes[r] = k.Float(float.NegativeInfinity);
                totals[r] = k.Float(0f);
            });
            k.Barrier();
            k.For(tid, k.Int(rows * D), width, i =>
            {
                var (r, d) = (i / D, i % D);
                var row = queryBase + k.Min(r0 + r, rowsPerHead - 1);
                var x = k.Local(0f);
                k.If(d < dim, () => x.V = q[row * dim + d] * Power(shifts[r].AsInt()));
                var (at, high) = (r * qStride + d, High(x.V));
                qHi[at] = high;
                qLo[at] = x.V - high;                                         // the rest (exact), rounded
            });
            foreach (var o in outputs)
            {
                k.MatrixZero(o, cType);
            }

            k.Barrier();

            // 2. The split's keys, a tile at a time.
            k.For(lo, hi, Keys, c0 =>
            {
                var used = k.Min(hi - c0, k.Int(Keys));

                // The keys transposed, as the cache holds them: kv[d · 40 + c] (zeros past the tile's keys or the head).
                k.For(tid, k.Int(Keys * (D / 2)), width, i =>
                {
                    var (c, w) = (i / (D / 2), i % (D / 2));
                    var word = k.Local(k.UInt(0));
                    k.If((c < used) & (2 * w < dim), () => word.V = keys.UInt((first + c0 + c) * words + w));
                    var (low, high) = k.UnpackHalf2x16(word.V);
                    kv[2 * w * ktStride + c] = low;
                    kv[(2 * w + 1) * ktStride + c] = high;
                });
                k.Barrier();

                // S = Q_lo · Kᵀ + Q_hi · Kᵀ for this subgroup's tile.
                k.If(active, () =>
                {
                    foreach (var s in tileScores)
                    {
                        k.MatrixZero(s, cType);
                    }

                    for (int kq = 0; kq < D; kq += K)
                    {
                        var at = tile * (M * qStride) + kq;
                        uint aLo = k.MatrixLoad(aType, qLo, at, qStride), aHi = k.MatrixLoad(aType, qHi, at, qStride);
                        for (int j = 0; j < tileScores.Length; j++)
                        {
                            uint b = k.MatrixLoad(bType, kv, k.Int(kq * ktStride + j * N), ktStride);
                            k.MatrixMulAdd(tileScores[j], cType, aLo, b);
                            k.MatrixMulAdd(tileScores[j], cType, aHi, b);
                        }
                    }

                    for (int j = 0; j < tileScores.Length; j++)
                    {
                        k.MatrixStore(tileScores[j], cType, scores, tile * (M * Keys) + j * N, Keys);
                    }
                });
                k.Barrier();

                // Each score scaled back and soft-capped, -∞ outside its row's range.
                k.For(tid, k.Int(rows * Keys), width, i =>
                {
                    var (r, c) = (i / Keys, i % Keys);
                    var mine = k.Min(r0 + r, rowsPerHead - 1);
                    var limit = k.Min(start + mine % steps, capacity - 1) + 1;
                    var key = c0 + c;
                    var seen = (key < limit) & (key >= WindowStart(k, limit, window)) & (c < used);
                    var score = Capped(k, scores[i] * Power(-shifts[r].AsInt()) * scale, softcap);
                    scores[i] = k.Select(seen, score, k.Float(float.NegativeInfinity));
                });
                k.Barrier();

                // Each row's max over the tile, its rescale (1 while the row has seen nothing) and its total rescaled.
                k.For(tid, k.Int(rows), width, r =>
                {
                    var tileMax = scores[r * Keys];
                    for (int c = 1; c < Keys; c++)
                    {
                        tileMax = k.Max(tileMax, scores[r * Keys + c]);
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

                // The weights (0 outside), and times 2^14 as two float16 terms.
                k.For(tid, k.Int(rows * Keys), width, i =>
                {
                    var (r, c) = (i / Keys, i % Keys);
                    var s = scores[i];
                    var p = k.Local(0f);
                    k.If(s > float.NegativeInfinity, () => p.V = k.Exp(s - maxes[r]));
                    scores[i] = p.V;
                    var weight = p.V * Weights;
                    var (at, high) = (r * pStride + c, High(weight));
                    pHi[at] = high;
                    pLo[at] = weight - high;
                });
                k.Barrier();

                // Each row's total (its weights in key order), and the values as the cache holds them: kv[c · (D + 8) + d].
                k.For(tid, k.Int(rows), width, r =>
                {
                    var total = totals[r];
                    for (int c = 0; c < Keys; c++)
                    {
                        total = total + scores[r * Keys + c];
                    }

                    totals[r] = total;
                });
                k.For(tid, k.Int(Keys * (D / 2)), width, i =>
                {
                    var (c, w) = (i / (D / 2), i % (D / 2));
                    var word = k.Local(k.UInt(0));
                    k.If((c < used) & (2 * w < dim), () => word.V = values.UInt((first + c0 + c) * words + w));
                    var (low, high) = k.UnpackHalf2x16(word.V);
                    kv[c * vStride + 2 * w] = low;
                    kv[c * vStride + 2 * w + 1] = high;
                });
                k.Barrier();

                // O ← O ⊙ alpha + (P_lo · V + P_hi · V): the tile's weighted values from zeros on the matrices, added to the
                // rescaled outputs in float32 arithmetic (the matrices' sums never run over more than a tile).
                k.If(active, () =>
                {
                    uint factors = k.MatrixLoadFloat(cType, alphas, tile * (M * N), N);
                    var (aLo, aHi) = (new uint[Keys / K], new uint[Keys / K]);
                    for (int kk = 0; kk < Keys; kk += K)
                    {
                        var at = tile * (M * pStride) + kk;
                        (aLo[kk / K], aHi[kk / K]) = (k.MatrixLoad(aType, pLo, at, pStride), k.MatrixLoad(aType, pHi, at, pStride));
                    }

                    for (int j = 0; j < outputs.Length; j++)
                    {
                        k.MatrixZero(tileValues, cType);
                        for (int kk = 0; kk < Keys; kk += K)
                        {
                            uint b = k.MatrixLoad(bType, kv, k.Int(kk * vStride + j * N), vStride);
                            k.MatrixMulAdd(tileValues, cType, aLo[kk / K], b);
                            k.MatrixMulAdd(tileValues, cType, aHi[kk / K], b);
                        }

                        k.MatrixScaleAdd(outputs[j], cType, factors, tileValues);
                    }
                });
                k.Barrier();                                                  // kv, the weights and alphas read before the next tile
            });

            // 3. The rows, an output tile of N dimensions at a time: O / (total · 2^14), or the split's state.
            for (int j = 0; j < outputs.Length; j++)
            {
                int column = j * N;
                k.If(active, () => k.MatrixStore(outputs[j], cType, scores, tile * (M * N), N));
                k.Barrier();
                k.For(tid, k.Int(rows * N), width, i =>
                {
                    var (r, c) = (i / N, i % N);
                    var d = column + c;
                    k.If((r0 + r < rowsPerHead) & (d < dim), () =>
                    {
                        var row = queryBase + r0 + r;
                        var value = scores[i];
                        k.If(splits.Eq(1), () => y[row * dim + d] = value / (totals[r] * Weights), () =>
                        {
                            var at = (row * splits + split) * (dim + 2);
                            y[at + d] = value * (1f / Weights);
                            k.If(d.Eq(0), () =>
                            {
                                y[at + dim] = maxes[r];
                                y[at + dim + 1] = totals[r];
                            });
                        });
                    });
                });
                k.Barrier();                                                  // the tile read before the next is stored
            }
        }, k.GroupsX);
        return k.Build();
    }
}
