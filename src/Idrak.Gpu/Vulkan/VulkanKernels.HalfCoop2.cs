// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The float16 cache's attention on NV cooperative_matrix2 (workgroup-scope matrices of a reported flexible shape: a lane
// VulkanBackend.Half.cs measures against the SIMT kernels and the KHR lane, for prompts and, with its keys split, for
// decoding). The whole workgroup holds each matrix; the softmax stays in the matrices' registers: per-element functions
// (each score scaled back, scaled, capped and masked by its row and column; the weights; the outputs' rescale) and row
// reductions (each row's max and total), workgroup memory carrying only one number a row between them. A workgroup takes
// 32 query rows of one head and goes through a split's keys 32 at a time:
//   1. the keys and values staged as the cache's words (copies: never wider), S = Q_lo · Kᵀ + Q_hi · Kᵀ (Kᵀ the keys'
//      words read column-major), the queries as two float16 terms of each row scaled by a power of two (as attention_coop_h:
//      the first 11 significant bits cut by an integer mask, the rest rounded), loaded once a block;
//   2. each score scaled back by its row's power of two, scaled and soft-capped, -∞ outside its row's causal range and
//      window; each row's max over the tile (a row reduction) and from it, a row at a time in workgroup memory, its new max
//      and rescale alpha; the weights exp(s - max) (0 outside), their row totals (a row reduction), and the weights times
//      2^14 as two float16 terms made A operands;
//   3. each output matrix (32 dimensions of the head) O ← O ⊙ alpha (its row's, by a per-element function) + (P_lo · V +
//      P_hi · V), the tile's products from zeros, added in float32 arithmetic.
// At the end each row is O / (total · 2^14); with splits (grid y > 1) each split's (weighted values, max, total) goes to
// part [rows, splits, dim + 2] for attention_combine. Rows past the head's repeat its last and store nothing. Arithmetic in
// another order than the SIMT kernels' (the matrices' sums): a lane, held to the float64 reference.
//
// Workgroup memory, each phase separated by a barrier: words [2 · 32 · (D / 2 + 4)] holds the queries' two terms (packed
// float16 pairs) until they are loaded, then each tile's keys and values as the cache's words; staging [32 · 32] a row
// reduction's result, then each output matrix at the end; shifts, max, total, alpha [32].
internal static partial class VulkanKernels
{
    /// <summary>Query rows, keys a tile and output dimensions a matrix of the cooperative_matrix2 lane (each a multiple of the shape's granularities).</summary>
    internal const int HalfCoop2Tile = 32;

    /// <summary>
    /// The cooperative_matrix2 lane over a float16 cache, head sizes up to <paramref name="dimClass"/> (one of
    /// <see cref="HalfCoopDims"/>), workgroup-scope matrices of float16 operands and float32 sums for a workgroup of
    /// <paramref name="width"/> invocations (the flexible shape's).
    /// </summary>
    public static SpirvKernel HalfCoop2(int dimClass, int width)
    {
        if (Array.IndexOf(HalfCoopDims, dimClass) < 0 || width is < 1 or > MaxWidth)
        {
            throw new ArgumentOutOfRangeException(nameof(dimClass), $"Head size {dimClass} at {width} invocations: a head-size class of HalfCoopDims, at most {MaxWidth} invocations.");
        }

        return Building(width, 0, () => HalfCoop2Attention(dimClass));
    }

    private static SpirvKernel HalfCoop2Attention(int dimClass)
    {
        const int R = HalfCoop2Tile, C = HalfCoop2Tile, Chunk = HalfCoop2Tile, PadWords = 4;
        const float Weights = 16384f;                                        // 2^14: the weights' scale in the matrices
        int width = Block, D = dimClass, wordsPerRow = D / 2, wStride = wordsPerRow + PadWords, chunks = D / Chunk;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder($"attention_coop2_h_d{D}", width);
        var (q, keys, values, position, y) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("position"), k.Buffer("y"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var scale = k.PushFloat("scale");
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        var words = k.SharedWords("words", 2 * R * wStride);
        var staging = k.Shared("staging", R * C);
        var shifts = k.Shared("shifts", R);
        var maxes = k.Shared("max", R);
        var totals = k.Shared("total", R);
        var alphas = k.Shared("alpha", R);

        uint aQ = k.MatrixType(R, D, MatrixUse.A, MatrixComponent.Half, scope);
        uint bK = k.MatrixType(D, C, MatrixUse.B, MatrixComponent.Half, scope);
        uint sType = k.MatrixType(R, C, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint aP = k.MatrixType(R, C, MatrixUse.A, MatrixComponent.Half, scope);
        uint bV = k.MatrixType(C, Chunk, MatrixUse.B, MatrixComponent.Half, scope);
        uint oType = k.MatrixType(R, Chunk, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint qHi = k.MatrixLocal(aQ), qLo = k.MatrixLocal(aQ), tileValues = k.MatrixLocal(oType);
        var outputs = new uint[chunks];
        for (int j = 0; j < chunks; j++)
        {
            outputs[j] = k.MatrixLocal(oType);
        }

        var tid = k.LocalX;
        var start = position[k.Int(0)].ToInt();
        var (splits, split) = (k.GroupsY, k.GroupY);
        var blocksPerHead = (rowsPerHead + (R - 1)) / R;
        var cacheWords = dim / 2;
        var negative = k.Float(float.NegativeInfinity);

        // 2^s for a shift s in [-126, 126]; x's first 11 significant bits (a float16 in its normal range), cut by a mask.
        Val Power(Val shift) => ((shift + 127) << 23).AsFloat();
        Val High(Val x) => (x.AsUInt() & k.UInt(0xFFFFE000u)).AsFloat();

        k.For(k.GroupX, heads * blocksPerHead, block =>
        {
            var h = block / blocksPerHead;
            var r0 = block % blocksPerHead * R;
            var first = h * capacity;                                         // the head's first cached row
            var queryBase = h * rowsPerHead;

            // The block's positions (as attention_tiled), and this split's share of them in whole tiles.
            var last = k.Min(r0 + R, rowsPerHead) - 1;
            var wraps = (last / steps).Ne(r0 / steps);
            var lastStep = k.Select(wraps, steps - 1, last % steps);
            var count = k.Min(start + lastStep, capacity - 1) + 1;
            var firstStep = k.Select(wraps, k.Int(0), r0 % steps);
            var from = WindowStart(k, k.Min(start + firstStep, capacity - 1) + 1, window);
            var perSplit = ((count - from + (C - 1)) / C + splits - 1) / splits * C;
            var lo = from + split * perSplit;
            var hi = k.Min(count, lo + perSplit);

            // 1. Each query row's power of two and state, then its two float16 terms as packed words (zeros past the head).
            k.For(tid, k.Int(R), width, r =>
            {
                var row = queryBase + k.Min(r0 + r, rowsPerHead - 1);
                var best = k.Local(0f);
                k.For(k.Int(0), dim, 1, d => best.V = k.Max(best.V, k.Abs(q[row * dim + d])));
                var exponent = (best.V.AsInt() >> 23) & 0xFF;                 // 0 for zeros
                shifts[r] = k.Clamp(141 - exponent, k.Int(-126), k.Int(126)).AsFloat();
                maxes[r] = negative;
                totals[r] = k.Float(0f);
            });
            k.Barrier();
            k.For(tid, k.Int(R * wordsPerRow), width, i =>
            {
                var (r, w) = (i / wordsPerRow, i % wordsPerRow);
                var row = queryBase + k.Min(r0 + r, rowsPerHead - 1);
                var power = Power(shifts[r].AsInt());
                var (x0, x1) = (k.Local(0f), k.Local(0f));
                k.If(2 * w < dim, () =>
                {
                    x0.V = q[row * dim + 2 * w] * power;
                    x1.V = q[row * dim + 2 * w + 1] * power;
                });
                var (h0, h1) = (High(x0.V), High(x1.V));
                words[r * wStride + w] = k.PackHalves(h0, h1);
                words[R * wStride + r * wStride + w] = k.PackHalves(x0.V - h0, x1.V - h1);
            });
            k.Barrier();
            k.MatrixSet(qHi, k.MatrixLoad(aQ, words, k.Int(0), wStride));
            k.MatrixSet(qLo, k.MatrixLoad(aQ, words, k.Int(R * wStride), wStride));
            foreach (var o in outputs)
            {
                k.MatrixSet(o, k.MatrixFilled(oType, k.Float(0f)));
            }

            k.Barrier();                                                      // the queries read before the keys take their words

            // 2. The split's keys, a tile at a time.
            k.For(lo, hi, C, c0 =>
            {
                var used = k.Min(hi - c0, k.Int(C));

                // The keys' and values' words as the cache holds them (zeros past the tile's keys or the head).
                k.For(tid, k.Int(C * wordsPerRow), width, i =>
                {
                    var (c, w) = (i / wordsPerRow, i % wordsPerRow);
                    var (kw, vw) = (k.Local(k.UInt(0)), k.Local(k.UInt(0)));
                    k.If((c < used) & (2 * w < dim), () =>
                    {
                        var at = (first + c0 + c) * cacheWords + w;
                        kw.V = keys.UInt(at);
                        vw.V = values.UInt(at);
                    });
                    words[c * wStride + w] = kw.V;
                    words[C * wStride + c * wStride + w] = vw.V;
                });
                k.Barrier();

                // S = Q_lo · Kᵀ + Q_hi · Kᵀ; each score scaled back, scaled, capped, -∞ outside its row's range.
                uint kt = k.MatrixLoad(bK, words, k.Int(0), wStride, columnMajor: true);
                uint s = k.MatrixProduct(sType, k.MatrixValue(qLo, aQ), kt, k.MatrixFilled(sType, k.Float(0f)));
                s = k.MatrixProduct(sType, k.MatrixValue(qHi, aQ), kt, s);
                s = k.MatrixPerElement(sType, ScalarKind.Float, s, (row, column, e, o) =>
                {
                    var (r, c) = (row.AsInt(), column.AsInt());
                    var mine = k.Min(o[1] + r, o[6] - 1);
                    var limit = k.Min(o[2] + mine % o[3], o[4] - 1) + 1;
                    var key = o[0] + c;
                    var seen = (key < limit) & (key >= WindowStart(k, limit, o[5])) & (c < o[7]);
                    var score = Capped(k, e * Power(-shifts[r].AsInt()) * o[8], o[9]);
                    return k.Select(seen, score, k.Float(float.NegativeInfinity));
                }, [c0.Id, r0.Id, start.Id, steps.Id, capacity.Id, window.Id, rowsPerHead.Id, used.Id, scale.Id, softcap.Id],
                    [ScalarKind.Int, ScalarKind.Int, ScalarKind.Int, ScalarKind.Int, ScalarKind.Int, ScalarKind.Int, ScalarKind.Int, ScalarKind.Int,
                        ScalarKind.Float, ScalarKind.Float]);
                k.MatrixStoreValue(k.MatrixReduce(sType, ScalarKind.Float, s, MatrixReduction.Row, (a, b) => k.Max(a, b)), staging, k.Int(0), C);
                k.Barrier();

                // Each row's new max, its rescale (1 while the row has seen nothing) and its total rescaled.
                k.For(tid, k.Int(R), width, r =>
                {
                    var old = maxes[r];
                    var updated = k.Max(old, staging[r * C]);
                    var alpha = k.Select(updated > float.NegativeInfinity, k.Exp(old - updated), k.Float(1f));
                    maxes[r] = updated;
                    alphas[r] = alpha;
                    totals[r] = totals[r] * alpha;
                });
                k.Barrier();

                // The weights (0 outside), their row totals, and times 2^14 as two float16 terms.
                uint p = k.MatrixPerElement(sType, ScalarKind.Float, s,
                    (row, _, e, _) => k.Select(e > float.NegativeInfinity, k.Exp(e - maxes[row.AsInt()]), k.Float(0f)));
                k.MatrixStoreValue(k.MatrixReduce(sType, ScalarKind.Float, p, MatrixReduction.Row, (a, b) => a + b), staging, k.Int(0), C);
                uint pHi = k.MatrixConvert(aP, k.MatrixPerElement(sType, ScalarKind.Float, p, (_, _, e, _) => High(e * Weights)), ScalarKind.Float,
                    ScalarKind.Half, changesUse: true);
                uint pLo = k.MatrixConvert(aP, k.MatrixPerElement(sType, ScalarKind.Float, p, (_, _, e, _) => e * Weights - High(e * Weights)),
                    ScalarKind.Float, ScalarKind.Half, changesUse: true);

                // O ← O ⊙ alpha + (P_lo · V + P_hi · V), a matrix of 32 dimensions at a time.
                for (int j = 0; j < chunks; j++)
                {
                    uint v = k.MatrixLoad(bV, words, k.Int(C * wStride + j * (Chunk / 2)), wStride);
                    uint tile = k.MatrixProduct(oType, pLo, v, k.MatrixFilled(oType, k.Float(0f)));
                    k.MatrixSet(tileValues, k.MatrixProduct(oType, pHi, v, tile));
                    k.MatrixSet(outputs[j], k.MatrixPerElement(oType, ScalarKind.Float, k.MatrixValue(outputs[j], oType),
                        (row, _, e, _) => e * alphas[row.AsInt()]));
                    k.MatrixAdd(outputs[j], oType, tileValues);
                }

                k.Barrier();
                k.For(tid, k.Int(R), width, r => totals[r] = totals[r] + staging[r * C]);
                k.Barrier();                                                  // the words and staging read before the next tile
            });

            // 3. The rows, an output matrix at a time: O / (total · 2^14), or the split's state.
            for (int j = 0; j < chunks; j++)
            {
                int column = j * Chunk;
                k.MatrixStoreValue(k.MatrixValue(outputs[j], oType), staging, k.Int(0), Chunk);
                k.Barrier();
                k.For(tid, k.Int(R * Chunk), width, i =>
                {
                    var (r, c) = (i / Chunk, i % Chunk);
                    var d = column + c;
                    k.If((r0 + r < rowsPerHead) & (d < dim), () =>
                    {
                        var row = queryBase + r0 + r;
                        var value = staging[i];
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
                k.Barrier();                                                  // the matrix read before the next is stored
            }
        }, k.GroupsX);
        return k.Build();
    }
}
