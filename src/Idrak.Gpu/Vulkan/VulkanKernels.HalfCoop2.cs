// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The float16 cache's attention on NV cooperative_matrix2 (workgroup-scope matrices of a reported flexible shape: a lane
// VulkanBackend.Half.cs measures against the SIMT kernels and the KHR lane, for prompts and, with its keys split, for
// decoding). The whole workgroup holds each matrix; the softmax stays in the matrices' registers: per-element functions
// (each score scaled back, scaled, capped and masked by its row and column; the weights; the rescales) and a row
// reduction (each row's max), workgroup memory carrying only one number a row between them. A workgroup takes 32 query
// rows of one head and goes through a split's keys 32 at a time:
//   1. the keys and values staged as the cache's words (copies: never wider; a tile's words loaded into registers while
//      the tile before is worked on, then stored), S = Q_lo · Kᵀ + Q_hi · Kᵀ (Kᵀ the keys' words read column-major), the
//      queries as two float16 terms of each row scaled by a power of two (as attention_coop_h: the first 11 significant
//      bits cut by an integer mask, the rest rounded), loaded once a block, a row's words over a group of invocations
//      (their loads in flight together, the row's largest |q| through workgroup memory); each row's causal end, window
//      start and power of two back, once a block;
//   2. each score scaled back by its row's power of two, scaled and soft-capped, -∞ outside its row's causal range and
//      window; each row's max over the tile (a row reduction) and from it its new max and rescale alpha, matrices (every
//      column of a row alike), the old maxes read from workgroup memory and the new ones stored there at the tile's end;
//      the weights exp(s - max) (0 outside), times 2^14 as two float16 terms made A operands;
//   3. each output matrix (32 dimensions of the head) O ← O ⊙ alpha (its row's, by a per-element function) + (P_lo · V +
//      P_hi · V), and the totals T ← T ⊙ alpha + (P_lo · 1 + P_hi · 1) (1 a matrix of float16 ones: every column of T its
//      row's total of the weights' two terms), the tile's products from zeros, added in float32 arithmetic.
// At the end each row is O / T; with splits (grid y > 1) each split's (weighted values, max, total) goes to part [rows,
// splits, dim + 2] for attention_combine. Rows past the head's repeat its last and store nothing. Arithmetic in another
// order than the SIMT kernels' (the matrices' sums): a lane, held to the float64 reference.
//
// Workgroup memory, each phase separated by a barrier: words [2 · 32 · (D / 2 + 4)] holds the queries' two terms (packed
// float16 pairs) until they are loaded, then each tile's keys and values as the cache's words; staging [32 · 32] the
// prep's largest |q| an invocation, then each tile's new maxes, then T and each output matrix at the end; ones [32 · 16]
// the matrix of ones; shifts, limit, from, back, max, total [32].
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
        if (!HalfCoopDim(dimClass) || width is < 1 or > MaxWidth)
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
        int lanesPerRow = Math.Max(1, width / R), rowsAtOnce = Math.Min(R, width / lanesPerRow);   // a query row's invocations in the prep
        int wordsPerLane = (wordsPerRow + lanesPerRow - 1) / lanesPerRow;
        int stagedPerLane = (C * wordsPerRow + width - 1) / width;          // a tile's key (and value) words an invocation stages
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder($"attention_coop2_h_d{D}", width);
        var (q, keys, values, position, y) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("position"), k.Buffer("y"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var scale = k.PushFloat("scale");
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        var words = k.SharedWords("words", 2 * R * wStride);
        int valueAt = C * wStride;                                           // the values' words in the region
        var staging = k.Shared("staging", R * C);
        var shifts = k.Shared("shifts", R);
        var maxes = k.Shared("max", R);
        var totals = k.Shared("total", R);
        var limits = k.Shared("limit", R);                                   // a row's causal end (exclusive), its window's start, its power of two back
        var starts = k.Shared("from", R);
        var backs = k.Shared("back", R);
        var ones = k.SharedWords("ones", C * (Chunk / 2));                   // a matrix of float16 ones: the weights' row totals as products

        uint aQ = k.MatrixType(R, D, MatrixUse.A, MatrixComponent.Half, scope);
        uint bK = k.MatrixType(D, C, MatrixUse.B, MatrixComponent.Half, scope);
        uint sType = k.MatrixType(R, C, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint aP = k.MatrixType(R, C, MatrixUse.A, MatrixComponent.Half, scope);
        uint bV = k.MatrixType(C, Chunk, MatrixUse.B, MatrixComponent.Half, scope);
        uint oType = k.MatrixType(R, Chunk, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint qHi = k.MatrixLocal(aQ), qLo = k.MatrixLocal(aQ), tileValues = k.MatrixLocal(oType), tally = k.MatrixLocal(oType), unit = k.MatrixLocal(bV);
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

        k.For(tid, k.Int(C * (Chunk / 2)), width, i => ones[i] = k.UInt(0x3C003C00u));   // two float16 ones a word
        k.Barrier();
        k.MatrixSet(unit, k.MatrixLoad(bV, ones, k.Int(0), Chunk / 2));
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

            // 1. Each query row's power of two and state, then its two float16 terms as packed words (zeros past the head):
            // a row's words over `lanesPerRow` invocations, their loads in flight together, the row's largest |q| (any
            // order gives its bits) through workgroup memory.
            for (int pass = 0; pass < R; pass += rowsAtOnce)
            {
                var r = pass + tid / lanesPerRow;
                var part = tid % lanesPerRow;
                var row = queryBase + k.Min(r0 + r, rowsPerHead - 1);
                var pairs = new (Val Low, Val High)[wordsPerLane];
                var best = k.Float(0f);
                for (int j = 0; j < wordsPerLane; j++)
                {
                    var w = part + j * lanesPerRow;
                    var inRow = 2 * w < dim;
                    var at = row * dim + k.Min(2 * w, k.Max(dim - 2, k.Int(0)));
                    pairs[j] = (k.Select(inRow, q[at], k.Float(0f)), k.Select(inRow, q[at + 1], k.Float(0f)));
                }

                for (int j = 0; j < wordsPerLane; j++)
                {
                    best = k.Max(best, k.Max(k.Abs(pairs[j].Low), k.Abs(pairs[j].High)));
                }

                staging[tid] = best;
                k.Barrier();
                k.If(tid < rowsAtOnce, () =>
                {
                    var most = staging[tid * lanesPerRow];
                    for (int p = 1; p < lanesPerRow; p++)
                    {
                        most = k.Max(most, staging[tid * lanesPerRow + p]);
                    }

                    var exponent = k.BitFieldUExtract(most.AsInt(), 23, 8);                 // 0 for zeros
                    var shift = k.Clamp(141 - exponent, k.Int(-126), k.Int(126));
                    var mine = k.Min(r0 + pass + tid, rowsPerHead - 1);
                    var limit = k.Min(start + mine % steps, capacity - 1) + 1;
                    shifts[pass + tid] = shift.AsFloat();
                    limits[pass + tid] = limit.AsFloat();
                    starts[pass + tid] = WindowStart(k, limit, window).AsFloat();
                    backs[pass + tid] = Power(-shift);
                    maxes[pass + tid] = negative;
                });
                k.Barrier();
                var power = Power(shifts[r].AsInt());
                for (int j = 0; j < wordsPerLane; j++)
                {
                    var w = part + j * lanesPerRow;
                    var (x0, x1) = (pairs[j].Low * power, pairs[j].High * power);
                    k.If(w < wordsPerRow, () =>
                    {
                        var (h0, h1) = (High(x0), High(x1));
                        words[r * wStride + w] = k.PackHalves(h0, h1);
                        words[R * wStride + r * wStride + w] = k.PackHalves(x0 - h0, x1 - h1);
                    });
                }

                k.Barrier();                                                  // staging free for the next pass's rows
            }

            k.MatrixSet(qHi, k.MatrixLoad(aQ, words, k.Int(0), wStride));
            k.MatrixSet(qLo, k.MatrixLoad(aQ, words, k.Int(R * wStride), wStride));
            foreach (var o in outputs)
            {
                k.MatrixSet(o, k.MatrixFilled(oType, k.Float(0f)));
            }

            k.MatrixSet(tally, k.MatrixFilled(oType, k.Float(0f)));

            k.Barrier();                                                      // the queries read before the keys take their words

            // 2. The split's keys, a tile at a time: each tile's keys' and values' words as the cache holds them (zeros past the
            // tile's keys or the head), loaded into registers while the tile before is worked on, then staged.
            var keyWords = new Var[stagedPerLane];
            var valueWords = new Var[stagedPerLane];
            for (int j = 0; j < stagedPerLane; j++)
            {
                (keyWords[j], valueWords[j]) = (k.Local(k.UInt(0)), k.Local(k.UInt(0)));
            }

            void LoadPart(Val c0, Buf source, Var[] into)
            {
                var used = k.Min(k.Max(hi - c0, k.Int(0)), k.Int(C));
                for (int j = 0; j < stagedPerLane; j++)
                {
                    var i = tid + j * width;
                    var (c, w) = (i / wordsPerRow, i % wordsPerRow);
                    var inTile = (c < used) & (2 * w < dim) & (i < C * wordsPerRow);
                    var at = (first + k.Min(c0 + c, k.Max(hi - 1, k.Int(0)))) * cacheWords + k.Min(w, k.Max(cacheWords - 1, k.Int(0)));
                    into[j].V = k.Select(inTile, source.UInt(at), k.UInt(0));
                }
            }

            void StorePart(Var[] from, int offset)
            {
                for (int j = 0; j < stagedPerLane; j++)
                {
                    var i = tid + j * width;
                    var (c, w) = (i / wordsPerRow, i % wordsPerRow);
                    var word = from[j].V;
                    k.If(i < C * wordsPerRow, () => words[offset + c * wStride + w] = word);
                }
            }

            void LoadTile(Val c0)
            {
                LoadPart(c0, keys, keyWords);
                LoadPart(c0, values, valueWords);
            }

            void StageTile()
            {
                StorePart(keyWords, 0);
                StorePart(valueWords, valueAt);
            }

            k.If(lo < hi, () =>
            {
                LoadTile(lo);
                StageTile();
            });
            k.Barrier();
            k.For(lo, hi, C, c0 =>
            {
                var used = k.Min(hi - c0, k.Int(C));
                LoadTile(c0 + C);                                             // the next tile's words in flight (zeros past the split)

                // S = Q_lo · Kᵀ + Q_hi · Kᵀ; each score scaled back, scaled, capped, -∞ outside its row's range.
                uint kt = k.MatrixLoad(bK, words, k.Int(0), wStride, columnMajor: true);
                uint s = k.MatrixProduct(sType, k.MatrixValue(qLo, aQ), kt, k.MatrixFilled(sType, k.Float(0f)));
                s = k.MatrixProduct(sType, k.MatrixValue(qHi, aQ), kt, s);
                s = k.MatrixPerElement(sType, ScalarKind.Float, s, (row, column, e, o) =>
                {
                    var (r, c) = (row.AsInt(), column.AsInt());
                    var key = o[0] + c;
                    var seen = (key < limits[r].AsInt()) & (key >= starts[r].AsInt()) & (c < o[1]);
                    var score = Capped(k, e * backs[r] * o[2], o[3]);
                    return k.Select(seen, score, k.Float(float.NegativeInfinity));
                }, [c0.Id, used.Id, scale.Id, softcap.Id], [ScalarKind.Int, ScalarKind.Int, ScalarKind.Float, ScalarKind.Float]);
                // Each row's new max (its old one and the tile's, a row reduction), its rescale alpha (1 while the row has seen
                // nothing) and the weights (0 outside), all three matrices (every column of a row alike: the reduction's
                // result), the old maxes read from workgroup memory and the new ones stored there at the tile's end.
                uint rowMax = k.MatrixReduce(sType, ScalarKind.Float, s, MatrixReduction.Row, (a, b) => k.Max(a, b));
                uint fresh = k.MatrixPerElement(sType, ScalarKind.Float, rowMax, (row, _, e, _) => k.Max(maxes[row.AsInt()], e));
                uint alpha = k.MatrixPerElement(sType, ScalarKind.Float, fresh,
                    (row, _, e, _) => k.Select(e > float.NegativeInfinity, k.Exp(maxes[row.AsInt()] - e), k.Float(1f)));
                uint p = k.MatrixPerElement(sType, ScalarKind.Float, s, (_, _, e, o) => k.Select(e > float.NegativeInfinity, k.Exp(e - o[0]), k.Float(0f)),
                    [fresh], [ScalarKind.Float]);

                // A matrix rescaled by its rows' alphas (a tile's scores the shape of an output matrix).
                uint Rescaled(uint local) =>
                    k.MatrixPerElement(oType, ScalarKind.Float, k.MatrixValue(local, oType), (_, _, e, o) => e * o[0], [alpha], [ScalarKind.Float]);

                // The weights times 2^14 as two float16 terms.
                uint pHi = k.MatrixConvert(aP, k.MatrixPerElement(sType, ScalarKind.Float, p, (_, _, e, _) => High(e * Weights)), ScalarKind.Float,
                    ScalarKind.Half, changesUse: true);
                uint pLo = k.MatrixConvert(aP, k.MatrixPerElement(sType, ScalarKind.Float, p, (_, _, e, _) => e * Weights - High(e * Weights)),
                    ScalarKind.Float, ScalarKind.Half, changesUse: true);

                // O ← O ⊙ alpha + (P_lo · V + P_hi · V), a matrix of 32 dimensions at a time.
                for (int j = 0; j < chunks; j++)
                {
                    uint v = k.MatrixLoad(bV, words, k.Int(valueAt + j * (Chunk / 2)), wStride);
                    uint tile = k.MatrixProduct(oType, pLo, v, k.MatrixFilled(oType, k.Float(0f)));
                    k.MatrixSet(tileValues, k.MatrixProduct(oType, pHi, v, tile));
                    k.MatrixSet(outputs[j], Rescaled(outputs[j]));
                    k.MatrixAdd(outputs[j], oType, tileValues);
                }

                // T ← T ⊙ alpha + (P_lo · 1 + P_hi · 1): each row's total of its weights times 2^14, every column alike.
                uint counted = k.MatrixProduct(oType, pLo, k.MatrixValue(unit, bV), k.MatrixFilled(oType, k.Float(0f)));
                k.MatrixSet(tileValues, k.MatrixProduct(oType, pHi, k.MatrixValue(unit, bV), counted));
                k.MatrixSet(tally, Rescaled(tally));
                k.MatrixAdd(tally, oType, tileValues);

                k.MatrixStoreValue(fresh, staging, k.Int(0), C);                    // the rows' new maxes, read after the barrier
                k.Barrier();                                                  // the words (and the old maxes) read
                k.For(tid, k.Int(R), width, r => maxes[r] = staging[r * C]);

                StageTile();                                                  // the next tile's words
                k.Barrier();
            });

            // 3. Each row's total (times 2^14) from the tally's first column, then the rows, an output matrix at a time:
            // O / total, or the split's state.
            k.MatrixStoreValue(k.MatrixValue(tally, oType), staging, k.Int(0), Chunk);
            k.Barrier();
            k.For(tid, k.Int(R), width, r => totals[r] = staging[r * Chunk]);
            k.Barrier();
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
                        k.If(splits.Eq(1), () => y[row * dim + d] = value / totals[r], () =>
                        {
                            var at = (row * splits + split) * (dim + 2);
                            y[at + d] = value * (1f / Weights);
                            k.If(d.Eq(0), () =>
                            {
                                y[at + dim] = maxes[r];
                                y[at + dim + 1] = totals[r] * (1f / Weights);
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
