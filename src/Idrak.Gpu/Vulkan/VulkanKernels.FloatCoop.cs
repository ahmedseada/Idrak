// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// A prompt's attention over the float32 cache on the device's matrix units through NV cooperative_matrix2 (workgroup-scope
// matrices of bfloat16 operands and float32 sums, VulkanKernels.Coop2Terms.cs: a lane VulkanBackend.Half.cs measures
// against attention_tiled and the decoding kernel). Every operand is float32 (the queries, the cache's keys and values, the
// weights), so each enters as its three exact bfloat16 terms (BFloat16Terms: v = hi + mid + lo, bfloat16 having float32's
// exponent range, so nothing is scaled). The cache is a stored value: its keys and values are staged as the cache's float32
// words, as stored (never a wider copy), and made their terms in registers, a block of 16 at a time, by per-element
// functions; the queries are staged as their words once a block and their terms kept in registers; the weights are made
// their terms in registers from the scores' float32 matrix. A KHR matrix takes its operands only from memory, so its terms
// of the cache would have to be staged: no KHR lane takes the float32 cache. Of the nine term products the six of the
// largest levels are kept (CoopProducts, smallest first, each dropped one at most about 2^-24 of |a| |b|), summed into a
// fresh accumulator a block of 16 dimensions (S) or a tile of 16 keys (the weighted values) and added in float32
// arithmetic, as the KHR lane did. A workgroup takes 32 query rows of one head and goes through the keys 16 at a time:
//   1. the queries' words (zeros past the head; rows past the head's repeat its last), their terms made A operands a block
//      of 16 dimensions each, kept for the block; each row's state;
//   2. per tile of keys: the keys staged as the cache's words, S on the matrices (per block of 16 dimensions, the keys'
//      terms in registers) into workgroup memory; each score scaled and soft-capped, -∞ outside its row's causal range and
//      window; each row's online max, rescale and total in float32; the weights exp(s - max) (0 outside) into workgroup
//      memory and, with them, the values staged as the cache's words; the weights' terms made A operands from their float32
//      matrix and each output matrix O ← O ⊙ alpha + Σ P_i · V_j (the values' terms in registers);
//   3. each row O / total.
// Arithmetic in another order than the SIMT kernels' (the matrices' sums): a lane, held to the float64 reference.
//
// Workgroup memory, each phase separated by a barrier: words [32 · (D + 4)] holds the queries' words until their terms are
// made, then each tile's keys, then its values (rows padded to whole 16-byte steps); scores [32 · 32] the scores, then the
// weights, and at the end each output matrix; alphas, max, total [32].
internal static partial class VulkanKernels
{
    /// <summary>Head sizes the float32 cache's cooperative_matrix2 lane is built for, a kernel each (zeros past a head size).</summary>
    internal static readonly int[] FloatCoopDims = [64, 128];

    /// <summary>The class of head size <paramref name="dim"/> (an index into <see cref="FloatCoopDims"/>), or -1 past the largest.</summary>
    internal static int FloatCoopClass(int dim) => dim <= 0 ? -1 : dim <= 64 ? 0 : dim <= 128 ? 1 : -1;

    /// <summary>Whether <paramref name="dim"/> is one of <see cref="FloatCoopDims"/>: the size at its own class (nothing searched for).</summary>
    internal static bool FloatCoopDim(int dim) => FloatCoopClass(dim) is var c and >= 0 && FloatCoopDims[c] == dim;

    /// <summary>Query rows a workgroup of the float32 cache's cooperative_matrix2 lane takes.</summary>
    internal const int FloatCoopRows = 32;

    /// <summary>
    /// The float32 cache's cooperative_matrix2 lane for head sizes up to <paramref name="dimClass"/>, workgroups of
    /// <paramref name="width"/> invocations (a reported flexible bfloat16 shape's).
    /// </summary>
    public static SpirvKernel FloatCoop(int dimClass, int width)
    {
        if (!FloatCoopDim(dimClass) || width is < 1 or > MaxWidth)
        {
            throw new ArgumentOutOfRangeException(nameof(dimClass), $"Head size {dimClass} at {width} invocations: a head-size class of FloatCoopDims, at most {MaxWidth} invocations.");
        }

        return Building(width, 0, () => FloatCoopAttention(dimClass));
    }

    private static SpirvKernel FloatCoopAttention(int dimClass)
    {
        const int R = FloatCoopRows, C = Coop2TermBlock, Step = Coop2TermBlock, Chunk = 32, PadWords = 4;
        int width = Block, D = dimClass, stride = D + PadWords, blocks = D / Step, chunks = D / Chunk;
        var scope = MatrixScope.Workgroup;
        var k = new KernelBuilder($"attention_coop2_bf16x3_d{D}", width);
        var (q, keys, values, position, y) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("position"), k.Buffer("y"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var scale = k.PushFloat("scale");
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        var words = k.SharedWords("words", R * stride);
        var scores = k.Shared("scores", R * Chunk);
        var alphas = k.Shared("alpha", R);
        var maxes = k.Shared("max", R);
        var totals = k.Shared("total", R);

        uint aType = k.MatrixType(R, Step, MatrixUse.A, MatrixComponent.BFloat16, scope);   // a block of the queries, and the tile's weights (C = 16)
        uint aFloats = k.MatrixType(R, Step, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint bKeys = k.MatrixType(Step, C, MatrixUse.B, MatrixComponent.BFloat16, scope);
        uint kFloats = k.MatrixType(Step, C, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint sType = k.MatrixType(R, C, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint bValues = k.MatrixType(C, Chunk, MatrixUse.B, MatrixComponent.BFloat16, scope);
        uint vFloats = k.MatrixType(C, Chunk, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        uint oType = k.MatrixType(R, Chunk, MatrixUse.Accumulator, MatrixComponent.Float, scope);
        var termOf = TermFunctions(k, CoopTerms);
        uint scaledByAlpha = k.Function(ScalarKind.Float, [ScalarKind.UInt, ScalarKind.UInt, ScalarKind.Float], p => p[2] * alphas[p[0].AsInt()]);
        uint sZero = k.MatrixFilled(sType, k.Float(0f)), oZero = k.MatrixFilled(oType, k.Float(0f));
        var queryTerms = new uint[CoopTerms, blocks];
        for (int t = 0; t < CoopTerms; t++)
        {
            for (int b = 0; b < blocks; b++)
            {
                queryTerms[t, b] = k.MatrixLocal(aType);
            }
        }

        var outputs = new uint[chunks];
        for (int j = 0; j < chunks; j++)
        {
            outputs[j] = k.MatrixLocal(oType);
        }

        var tid = k.LocalX;
        var start = position[k.Int(0)].ToInt();
        var blocksPerHead = (rowsPerHead + (R - 1)) / R;
        var negative = k.Float(float.NegativeInfinity);

        k.For(k.GroupX, heads * blocksPerHead, blk =>
        {
            var h = blk / blocksPerHead;
            var r0 = blk % blocksPerHead * R;
            var first = h * capacity;                                         // the head's first cached row
            var queryBase = h * rowsPerHead;

            // The block's positions (as attention_tiled: its rows' largest step, from its smallest step's window start).
            var last = k.Min(r0 + R, rowsPerHead) - 1;
            var wraps = (last / steps).Ne(r0 / steps);
            var lastStep = k.Select(wraps, steps - 1, last % steps);
            var count = k.Min(start + lastStep, capacity - 1) + 1;
            var firstStep = k.Select(wraps, k.Int(0), r0 % steps);
            var from = WindowStart(k, k.Min(start + firstStep, capacity - 1) + 1, window);

            // 1. The queries' words (zeros past the head) and the rows' state; their terms, a block of 16 dimensions each.
            k.For(tid, k.Int(R), width, r =>
            {
                maxes[r] = negative;
                totals[r] = k.Float(0f);
            });
            k.For(tid, k.Int(R * D), width, i =>
            {
                var (r, d) = (i / D, i % D);
                var row = queryBase + k.Min(r0 + r, rowsPerHead - 1);
                var word = k.Local(k.UInt(0));
                k.If(d < dim, () => word.V = q.UInt(row * dim + d));
                words[r * stride + d] = word.V;
            });
            k.Barrier();
            for (int b = 0; b < blocks; b++)
            {
                var terms = TermOperands(k, termOf, aFloats, aType, k.MatrixLoad(aFloats, words, k.Int(b * Step), stride));
                for (int t = 0; t < CoopTerms; t++)
                {
                    k.MatrixSet(queryTerms[t, b], terms[t]);
                }
            }

            foreach (var o in outputs)
            {
                k.MatrixSet(o, oZero);
            }

            k.Barrier();                                                      // the queries read before the keys take their words

            // 2. The keys, a tile at a time.
            k.For(from, count, C, c0 =>
            {
                var used = k.Min(count - c0, k.Int(C));

                // The keys as the cache's words: words[c · stride + d].
                k.For(tid, k.Int(C * D), width, i =>
                {
                    var (c, d) = (i / D, i % D);
                    var word = k.Local(k.UInt(0));
                    k.If((c < used) & (d < dim), () => word.V = keys.UInt((first + c0 + c) * dim + d));
                    words[c * stride + d] = word.V;
                });
                k.Barrier();

                // S: per block of 16 dimensions, the keys' terms in registers (a key a column) and the six kept term
                // products into a fresh block, added to the tile's scores.
                uint tile = sZero;
                for (int b = 0; b < blocks; b++)
                {
                    var keyTerms = TermOperands(k, termOf, kFloats, bKeys, k.MatrixLoad(kFloats, words, k.Int(b * Step), stride, columnMajor: true));
                    uint block = sZero;
                    foreach (var (ia, jb) in CoopProducts)
                    {
                        block = k.MatrixProduct(sType, k.MatrixValue(queryTerms[ia, b], aType), keyTerms[jb], block);
                    }

                    tile = k.MatrixSum(sType, tile, block);
                }

                k.MatrixStoreValue(tile, scores, k.Int(0), C);
                k.Barrier();

                // Each score scaled and soft-capped, -∞ outside its row's range.
                k.For(tid, k.Int(R * C), width, i =>
                {
                    var (r, c) = (i / C, i % C);
                    var mine = k.Min(r0 + r, rowsPerHead - 1);
                    var limit = k.Min(start + mine % steps, capacity - 1) + 1;
                    var key = c0 + c;
                    var seen = (key < limit) & (key >= WindowStart(k, limit, window)) & (c < used);
                    scores[i] = k.Select(seen, Capped(k, scores[i] * scale, softcap), negative);
                });
                k.Barrier();

                // Each row's max over the tile, its rescale (1 while the row has seen nothing) and its total rescaled.
                k.For(tid, k.Int(R), width, r =>
                {
                    var tileMax = scores[r * C];
                    for (int c = 1; c < C; c++)
                    {
                        tileMax = k.Max(tileMax, scores[r * C + c]);
                    }

                    var old = maxes[r];
                    var updated = k.Max(old, tileMax);
                    var alpha = k.Select(updated > float.NegativeInfinity, k.Exp(old - updated), k.Float(1f));
                    maxes[r] = updated;
                    totals[r] = totals[r] * alpha;
                    alphas[r] = alpha;
                });
                k.Barrier();

                // The weights (0 outside); the values as the cache's words (the keys' words read: S is stored).
                k.For(tid, k.Int(R * C), width, i =>
                {
                    var r = i / C;
                    var p = k.Local(0f);
                    var s = scores[i];
                    k.If(s > float.NegativeInfinity, () => p.V = k.Exp(s - maxes[r]));
                    scores[i] = p.V;
                });
                k.For(tid, k.Int(C * D), width, i =>
                {
                    var (c, d) = (i / D, i % D);
                    var word = k.Local(k.UInt(0));
                    k.If((c < used) & (d < dim), () => word.V = values.UInt((first + c0 + c) * dim + d));
                    words[c * stride + d] = word.V;
                });
                k.Barrier();

                // Each row's total (its weights in key order); O ← O ⊙ alpha + Σ P_i · V_j: the weights' and the values'
                // terms in registers, the tile's kept term products summed from zeros on the matrices, added in float32
                // arithmetic.
                k.For(tid, k.Int(R), width, r =>
                {
                    var total = totals[r];
                    for (int c = 0; c < C; c++)
                    {
                        total = total + scores[r * C + c];
                    }

                    totals[r] = total;
                });
                var weightTerms = TermOperands(k, termOf, sType, aType, k.MatrixLoadFloat(sType, scores, k.Int(0), C));
                for (int j = 0; j < chunks; j++)
                {
                    var valueTerms = TermOperands(k, termOf, vFloats, bValues, k.MatrixLoad(vFloats, words, k.Int(j * Chunk), stride));
                    uint block = oZero;
                    foreach (var (ia, jb) in CoopProducts)
                    {
                        block = k.MatrixProduct(oType, weightTerms[ia], valueTerms[jb], block);
                    }

                    k.MatrixSet(outputs[j], k.MatrixSum(oType, k.MatrixPerElement(oType, k.MatrixValue(outputs[j], oType), scaledByAlpha), block));
                }

                k.Barrier();                                                  // the words, the weights and alphas read before the next tile
            });

            // 3. The rows, an output matrix of 32 dimensions at a time: O / total.
            for (int j = 0; j < chunks; j++)
            {
                int column = j * Chunk;
                k.MatrixStoreValue(k.MatrixValue(outputs[j], oType), scores, k.Int(0), Chunk);
                k.Barrier();
                k.For(tid, k.Int(R * Chunk), width, i =>
                {
                    var (r, c) = (i / Chunk, i % Chunk);
                    var d = column + c;
                    k.If((r0 + r < rowsPerHead) & (d < dim), () => y[(queryBase + r0 + r) * dim + d] = scores[i] / totals[r]);
                });
                k.Barrier();                                                  // the matrix read before the next is stored
            }
        }, k.GroupsX);
        return k.Build();
    }
}
