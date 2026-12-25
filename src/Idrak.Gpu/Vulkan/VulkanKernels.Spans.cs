// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Attention over one range of keys per query row (Backend.AttentionSpans), tiled as attention_tiled: the same
// workgroups, staging and online softmax, with each row's range read from the starts and ends buffers instead of
// computed from a causal limit and a window. Its gradient (Backend.AttentionSpansBackward) tiled the same way, the
// weights recomputed from each row's log-sum-exp: Δ = dOutput · output per row (attention_spans_delta), then a workgroup
// per block of query rows adds dq (attention_spans_backward_dq) and one per block of keys adds dkeys and dvalues through
// every query head of its key/value head's group (attention_spans_backward_dkv). Every gradient element has one owner
// that adds its terms in a fixed order: no atomics, the same sums every run.
internal static partial class VulkanKernels
{
    internal static readonly VulkanKernelSpec AttentionSpansKernel = new("attention_spans", () => SpanAttention("attention_spans", logSumExp: false));

    internal static readonly VulkanKernelSpec AttentionSpansLseKernel = new("attention_spans_lse", () => SpanAttention("attention_spans_lse", logSumExp: true));

    internal static readonly VulkanKernelSpec AttentionSpansDeltaKernel = new("attention_spans_delta", SpanDelta);

    internal static readonly VulkanKernelSpec AttentionSpansBackwardDqKernel = new("attention_spans_backward_dq", SpanBackwardQueries);

    internal static readonly VulkanKernelSpec AttentionSpansBackwardDkvKernel = new("attention_spans_backward_dkv", SpanBackwardKeys);

    internal static readonly VulkanKernelSpec SegmentSpansKernel = new("segment_spans", SegmentSpans);

    // The specs of this file, in the order the catalog lists them (VulkanKernels.All).
    private static VulkanKernelSpec[] SpanKernels() => [AttentionSpansKernel, AttentionSpansLseKernel, AttentionSpansDeltaKernel, AttentionSpansBackwardDqKernel, AttentionSpansBackwardDkvKernel, SegmentSpansKernel];

    // The ranges of causal attention over packed sequences (Backend.AttentionSegmented), for the kernels above: row i of
    // table b (t = i % steps) sees the keys from its sequence's start, starts[b·steps + t], raised to t + 1 - window under
    // a window, up to itself: spanStarts[b·rows + i] and spanEnds[b·rows + i] = t + 1, and the sequence's start itself in
    // spanOrigins[b·rows + i] (the grid attention_spans tiles the row's keys on, aligned), as floats.
    private static SpirvKernel SegmentSpans()
    {
        var k = new KernelBuilder("segment_spans", Block);
        var (starts, spanStarts, spanEnds, spanOrigins) = (k.Buffer("starts"), k.Buffer("spanStarts"), k.Buffer("spanEnds"), k.Buffer("spanOrigins"));
        var (tables, rows, steps, window) = (k.PushInt("tables"), k.PushInt("rows"), k.PushInt("steps"), k.PushInt("window"));
        Grid(k, tables * rows, idx =>
        {
            var (b, t) = (idx / rows, idx % rows % steps);
            var first = k.Select(window > 0, k.Max(t + 1 - window, k.Int(0)), k.Int(0)).ToFloat();
            var start = starts[b * steps + t];
            spanStarts[idx] = k.Max(start, first);
            spanEnds[idx] = (t + 1).ToFloat();
            spanOrigins[idx] = start;
        });
        return k.Build();
    }

    // y[h, i] = Σ_c softmax(cap(scale · q[h, i] · keys[g, c])) · values[g, c] over starts[t·rows + i] ≤ c < ends[t·rows + i]
    // (clamped to [0, keyRows]), g = h / group, t = h / headsPerTable; q, y [heads, rows, dim], keys, values [kvHeads,
    // keyRows, dim]. A workgroup of W invocations takes R = TiledAttentionRows(W) consecutive rows of one head (a block)
    // and goes through the keys C = W / R at a time, from the smallest start of its rows to their largest end, exactly as
    // TiledAttention does (see there for the phases and the workgroup memory); a key outside a row's range scores -∞ for
    // that row. Aligned (packed sequences: each row's sequence start in origins), the rows of each start go through their
    // own keys on that start's grid of tiles, so a row's result does not depend on its neighbours or its place. A row whose range is empty keeps a max of -∞ and a total of 0: it gets zeros (and a log-sum-exp of -∞).
    //
    // With `half` (attention_spans_h, IHalfKeyValueBackend.AttentionSpansHalf): the keys and values are a float16 cache's
    // words (VulkanKernels.Half.cs; keyRows is the cache's capacity), staged and widened as attention_tiled_h's; no
    // log-sum-exp and no origins. The ranges come from the tables where flags bit 0 (bindings starts and ends), else causal
    // from position[0]: row i's last slot min(position + i % steps, keyRows - 1), its first that one's window back (0: from
    // slot 0). With flags bit 1, bias[((h · rows + i) mod biasRows) · biasColumns + slot] is added to the soft-capped
    // scaled score of each slot the row sees (slots past biasColumns: none).
    //
    // With `form` (half only): the cache's rows of another stored type (VulkanKernels.Stored.cs): Brain16, bfloat16 values
    // two a word as the float16 cache's, each widened as bfloat16's (its bits a float32's high half); Codes8, rows of
    // 1 + dim / 4 words, the row's float32 scale then its int8 codes four a word, staged as stored, each code widened in a
    // register, a key's score its scale times the dot of its codes, a value's weight times its scale. With a scale a
    // group of G values (`scales`: rows of dim / G + dim / 4 words, the scales first), each group's dot within a stage
    // scaled once by the key's scale of the group, and each value's code by its own group's scale.
    private static SpirvKernel SpanAttention(string name, bool logSumExp, bool half = false, Idrak.Gpu.Cuda.PtxKernels.StoredRead form = Idrak.Gpu.Cuda.PtxKernels.StoredRead.Half16,
        Idrak.Gpu.Cuda.PtxKernels.CodeScales scales = default)
    {
        bool codes = half && form == Idrak.Gpu.Cuda.PtxKernels.StoredRead.Codes8, brain = half && form == Idrak.Gpu.Cuda.PtxKernels.StoredRead.Brain16;
        bool grouped = codes && scales != Idrak.Gpu.Cuda.PtxKernels.CodeScales.Row;
        int g = grouped ? scales.Group : 0;
        int width = Block, rows = TiledAttentionRows(width), tile = TiledAttentionPositions(width);
        const int Depth = TiledAttentionDepth, Stride = Depth + 1, Words = Depth / 2, WordStride = Words + 1;
        int outputs = AttentionMaxDim / tile, perStage = Depth / tile, stages = AttentionMaxDim / Depth;
        var k = new KernelBuilder(name, width);
        var (q, keys, values, starts, ends) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("starts"), k.Buffer("ends"));
        var position = half ? k.Buffer("position") : null;
        var bias = half ? k.Buffer("bias") : null;
        var y = k.Buffer("y");
        var lse = logSumExp ? k.Buffer("logSumExp") : null;
        var origins = half ? null : k.Buffer("origins");
        var (heads, rowCount, keyRows, dim) = (k.PushInt("heads"), k.PushInt("rows"), k.PushInt("keyRows"), k.PushInt("dim"));
        var (group, headsPerTable) = (k.PushInt("group"), k.PushInt("headsPerTable"));
        var (scale, softcap) = (k.PushFloat("scale"), k.PushFloat("softcap"));
        var aligned = half ? k.Int(0) : k.PushInt("aligned");
        Val flags = default, steps = default, window = default, biasRows = default, biasColumns = default, start = default;
        if (half)
        {
            (flags, steps, window, biasRows, biasColumns) = (k.PushInt("flags"), k.PushInt("steps"), k.PushInt("window"), k.PushInt("biasRows"),
                k.PushInt("biasColumns"));
            start = position![k.Int(0)].ToInt();                             // read, not used, with tables (another storage bound)
        }

        // Row `row` of the head's table's range of keys [lo, hi): from the tables, or (float16 cache, no tables) causal.
        (Val Lo, Val Hi) Range(Val table, Val row)
        {
            if (!half)
            {
                return (k.Clamp(starts[table + row].ToInt(), k.Int(0), keyRows), k.Clamp(ends[table + row].ToInt(), k.Int(0), keyRows));
            }

            var (lo, hi) = (k.Local(0), k.Local(0));
            k.If((flags & 1).Ne(0), () =>
            {
                lo.V = k.Clamp(starts[table + row].ToInt(), k.Int(0), keyRows);
                hi.V = k.Clamp(ends[table + row].ToInt(), k.Int(0), keyRows);
            }, () =>
            {
                var limit = k.Min(start + row % steps, keyRows - 1) + 1;
                hi.V = limit;
                lo.V = WindowStart(k, limit, window);
            });
            return (lo.V, hi.V);
        }

        var queries = k.Shared("queries", rows * Stride);
        var staged = half ? null : k.Shared("staged", tile * Stride);
        var stagedWords = half ? k.SharedWords("stagedWords", tile * WordStride) : null;
        var words = !half ? dim : codes ? (grouped ? dim / g : k.Int(1)) + dim / 4 : dim / 2;   // a cached row's words (int8 rows: the scales', then the codes')
        var codesAt = grouped ? dim / g : k.Int(1);                          // an int8 row's first word of codes
        var scores = k.Shared("scores", width);
        var maxes = k.Shared("max", rows);
        var alphas = k.Shared("alpha", rows);
        var totals = k.Shared("total", rows);
        var tid = k.LocalX;
        var (r, c) = (tid / tile, tid % tile);
        var blocksPerHead = (rowCount + (rows - 1)) / rows;
        var acc = new Var[outputs];
        for (int j = 0; j < outputs; j++)
        {
            acc[j] = k.Local(ScalarKind.Float);
        }

        k.For(k.GroupX, heads * blocksPerHead, block =>
        {
            var h = block / blocksPerHead;
            var r0 = block % blocksPerHead * rows;
            var first = h / group * keyRows;                                  // the key/value head's first row
            var table = h / headsPerTable * rowCount;                         // the head's table of ranges
            var mine = k.Min(r0 + r, rowCount - 1);                            // this invocation's row within the head
            var (lo, hi) = Range(table, mine);

            // The row's sequence start (origins, aligned: packed sequences; 0 otherwise, one pass over every row).
            var origin = half ? k.Int(0) : k.Select(aligned.Ne(0), k.Clamp(origins![table + mine].ToInt(), k.Int(0), keyRows), k.Int(0));

            var queryBase = h * rowCount;
            foreach (var v in acc)
            {
                v.V = k.Float(0f);
            }

            k.If(tid < rows, () =>
            {
                maxes[tid] = k.Float(float.NegativeInfinity);
                totals[tid] = k.Float(0f);
            });

            // The passes: aligned, one for each sequence start among the block's rows, in increasing order, its tiles on that
            // start's grid (the start plus a multiple of the tile), the other rows' keys all masked (an exact no-op on them:
            // their max stays, their sums shrink by 1 and gain 0), so a row's sums are those of its keys within its own
            // sequence, wherever the sequence sits in the packed row and whichever rows share its block; otherwise one pass
            // over every row, from the smallest start of the rows that see any keys to their largest end.
            var done = k.Local(-1);
            k.For(k.Int(0), k.Select(aligned.Ne(0), k.Int(rows), k.Int(1)), 1, _ =>
            {
                var next = k.Local(keyRows + 1);
                var from = k.Local(keyRows);
                var count = k.Local(0);
                k.For(r0, k.Min(r0 + rows, rowCount), 1, row =>
                {
                    var (s, e) = Range(table, row);
                    var o = half ? k.Int(0) : k.Select(aligned.Ne(0), k.Clamp(origins![table + row].ToInt(), k.Int(0), keyRows), k.Int(0));
                    k.If((e > s) & (o > done.V), () => next.V = k.Min(next.V, o));
                });
                k.For(r0, k.Min(r0 + rows, rowCount), 1, row =>
                {
                    var (s, e) = Range(table, row);
                    var o = half ? k.Int(0) : k.Select(aligned.Ne(0), k.Clamp(origins![table + row].ToInt(), k.Int(0), keyRows), k.Int(0));
                    k.If((e > s) & o.Eq(next.V), () =>
                    {
                        from.V = k.Min(from.V, s);
                        count.V = k.Max(count.V, e);
                    });
                });
                k.If(aligned.Ne(0) & (count.V > from.V), () => from.V = next.V + (from.V - next.V) / tile * tile);
                done.V = next.V;
                var member = origin.Eq(next.V);
                var end = count.V;
                k.For(from.V, end, tile, c0 =>
                {
                    // 1. Scores, a stage of 64 dimensions at a time.
                    var score = k.Local(0f);
                    k.For(k.Int(0), dim, Depth, d0 =>
                    {
                        k.For(tid, k.Int(rows * Depth), width, i =>
                        {
                            var (qr, e) = (i / Depth, i % Depth);
                            var value = k.Local(0f);
                            k.If(d0 + e < dim, () => value.V = q[(queryBase + k.Min(r0 + qr, rowCount - 1)) * dim + d0 + e]);
                            queries[qr * Stride + e] = value.V;
                        });
                        if (codes)
                        {
                            StageWords(k, tid, width, stagedWords!, tile, WordStride, (kc, e) => (c0 + kc < end) & (d0 + 4 * e < dim),
                                (kc, e) => keys.UInt((first + c0 + kc) * words + codesAt + d0 / 4 + e), Depth / 4);
                        }
                        else if (half)
                        {
                            StageWords(k, tid, width, stagedWords!, tile, WordStride, (kc, e) => (c0 + kc < end) & (d0 + 2 * e < dim),
                                (kc, e) => keys.UInt((first + c0 + kc) * words + d0 / 2 + e));
                        }
                        else
                        {
                            k.For(tid, k.Int(tile * Depth), width, i =>
                            {
                                var (kc, e) = (i / Depth, i % Depth);
                                var value = k.Local(0f);
                                k.If((c0 + kc < end) & (d0 + e < dim), () => value.V = keys[(first + c0 + kc) * dim + d0 + e]);
                                staged![kc * Stride + e] = value.V;
                            });
                        }

                        k.Barrier();
                        // With groups, the key's scale of the stage's group i (0 past the head size or the block's keys).
                        Val KeyScale(int i)
                        {
                            var groupScale = k.Local(0f);
                            k.If((c0 + c < end) & (d0 + i * g < dim), () => groupScale.V = keys.UInt((first + c0 + c) * words + d0 / g + i).AsFloat());
                            return groupScale.V;
                        }

                        var sum = grouped ? CodesDotGrouped(k, queries, r * Stride, stagedWords!, c * WordStride, score.V, g, KeyScale)
                            : codes ? CodesDot(k, queries, r * Stride, stagedWords!, c * WordStride, score.V)
                            : brain ? BrainDot(k, queries, r * Stride, stagedWords!, c * WordStride, score.V)
                            : half ? HalfDot(k, queries, r * Stride, stagedWords!, c * WordStride, score.V) : score.V;
                        for (int e = 0; e < (half ? 0 : Depth); e++)
                        {
                            sum = k.Fma(queries[r * Stride + e], staged![c * Stride + e], sum);
                        }

                        score.V = sum;
                        k.Barrier();                                              // the stage is read before the next is written
                    });

                    if (codes && !grouped)
                    {
                        // The key's scale, applied once to the dot of its codes.
                        var keyScale = k.Local(0f);
                        k.If(c0 + c < end, () => keyScale.V = keys.UInt((first + c0 + c) * words).AsFloat());
                        score.V = score.V * keyScale.V;
                    }

                    var seen = (c0 + c < hi) & (c0 + c >= lo) & member;
                    var scaled = Capped(k, score.V * scale, softcap);
                    if (half)
                    {
                        // The bias of the row's slot, added where the row sees it.
                        var biased = k.Local(scaled);
                        var slot = c0 + c;
                        k.If(seen & (flags & 2).Ne(0) & (slot < biasColumns),
                            () => biased.V = scaled + bias![(h * rowCount + mine) % biasRows * biasColumns + slot]);
                        scaled = biased.V;
                    }

                    scores[tid] = k.Select(seen, scaled, k.Float(float.NegativeInfinity));
                    k.Barrier();

                    // 2. Each row's max over the tile, and how much its earlier sums shrink (1 while the row has seen nothing).
                    k.If(tid < rows, () =>
                    {
                        var tileMax = scores[tid * tile];
                        for (int i = 1; i < tile; i++)
                        {
                            tileMax = k.Max(tileMax, scores[tid * tile + i]);
                        }

                        var old = maxes[tid];
                        var updated = k.Max(old, tileMax);
                        alphas[tid] = k.Select(updated > float.NegativeInfinity, k.Exp(old - updated), k.Float(1f));
                        maxes[tid] = updated;
                    });
                    k.Barrier();

                    // 3. The weights, the totals and the rescaled outputs.
                    var weight = k.Local(0f);
                    k.If(seen, () => weight.V = k.Exp(scaled - maxes[r]));
                    scores[tid] = weight.V;
                    k.Barrier();
                    var alpha = alphas[r];
                    k.If(tid < rows, () =>
                    {
                        var total = totals[tid] * alphas[tid];
                        for (int i = 0; i < tile; i++)
                        {
                            total = total + scores[tid * tile + i];
                        }

                        totals[tid] = total;
                    });

                    for (int j = 0; j < outputs; j++)
                    {
                        acc[j].V = acc[j].V * alpha;
                    }

                    // 4. The weighted values, a stage of 64 dimensions at a time.
                    var positions = k.Min(end - c0, k.Int(tile));
                    for (int s = 0; s < stages; s++)
                    {
                        int stage = s;
                        k.If(k.Int(stage * Depth) < dim, () =>
                        {
                            if (codes)
                            {
                                StageWords(k, tid, width, stagedWords!, tile, Depth / 4, (vc, e) => (vc < positions) & (stage * Depth + 4 * e < dim),
                                    (vc, e) => values.UInt((first + c0 + vc) * words + codesAt + stage * (Depth / 4) + e), Depth / 4);
                            }
                            else if (half)
                            {
                                StageWords(k, tid, width, stagedWords!, tile, Words, (vc, e) => (vc < positions) & (stage * Depth + 2 * e < dim),
                                    (vc, e) => values.UInt((first + c0 + vc) * words + stage * Words + e));
                            }
                            else
                            {
                                k.For(tid, k.Int(tile * Depth), width, i =>
                                {
                                    var (vc, e) = (i / Depth, i % Depth);
                                    var value = k.Local(0f);
                                    k.If((vc < positions) & (stage * Depth + e < dim), () => value.V = values[(first + c0 + vc) * dim + stage * Depth + e]);
                                    staged![vc * Depth + e] = value.V;
                                });
                            }

                            k.Barrier();
                            var sums = new Var[perStage];
                            for (int i = 0; i < perStage; i++)
                            {
                                sums[i] = acc[stage * perStage + i];
                            }

                            k.For(k.Int(0), positions, 1, vc =>
                            {
                                // An int8 row's weight times its scale (the codes widened as they are added).
                                var p = codes && !grouped ? scores[r * tile + vc] * values.UInt((first + c0 + vc) * words).AsFloat() : scores[r * tile + vc];
                                for (int i = 0; i < perStage; i++)
                                {
                                    // With groups, the code times its dimension's group's scale (0 past the head size).
                                    var valueScale = grouped
                                        ? k.Select(k.Int(stage * Depth) + c + i * tile < dim,
                                            values.UInt((first + c0 + vc) * words + (k.Int(stage * Depth) + c + i * tile) / g).AsFloat(), k.Float(0f))
                                        : k.Float(1f);
                                    var v = codes ? k.BitFieldSExtract(stagedWords![vc * (Depth / 4) + c.ShiftRight(k.Int(2)) + i * (tile / 4)].AsInt(),
                                            (c & 3).ShiftLeft(k.Int(3)), k.Int(8)).ToFloat() * valueScale
                                        : brain ? BrainOf(k, stagedWords![vc * Words + c.ShiftRight(k.Int(1)) + i * (tile / 2)], c & 1)
                                        : half ? k.HalfOf(stagedWords![vc * Words + c.ShiftRight(k.Int(1)) + i * (tile / 2)], c & 1)
                                        : staged![vc * Depth + c + i * tile];
                                    sums[i].V = k.Fma(p, v, sums[i].V);
                                }
                            });
                            k.Barrier();                                          // the stage (and the weights) read before reuse
                        });
                    }
                });
            });

            // A barrier before the totals are read: with no tile at all (every row of the block sees nothing), the
            // resets above are the last writes.
            k.Barrier();

            // The block's rows: outputs over totals, zeros for a row that saw nothing.
            k.If(r0 + r < rowCount, () =>
            {
                var row = queryBase + r0 + r;
                var total = totals[r];
                var any = total > 0f;
                for (int j = 0; j < outputs; j++)
                {
                    var (dd, value) = (j / perStage * Depth + c + j % perStage * tile, acc[j]);
                    k.If(dd < dim, () => y[row * dim + dd] = k.Select(any, value.V / total, k.Float(0f)));
                }

                if (lse is { } output)
                {
                    k.If(c.Eq(0), () => output[row] = k.Select(any, maxes[r] + k.Log(total), k.Float(float.NegativeInfinity)));
                }
            });
            k.Barrier();                                                      // max and total read before the next block resets them
        }, k.GroupsX);
        return k.Build();
    }

    // Δ[row] = Σ_d dOutput[row, d] · output[row, d], an invocation per row (every head's rows: [heads · rows, dim]).
    private static SpirvKernel SpanDelta()
    {
        var k = new KernelBuilder("attention_spans_delta", Block);
        var (output, dOutput, delta) = (k.Buffer("output"), k.Buffer("dOutput"), k.Buffer("delta"));
        var (rows, dim) = (k.PushInt("rows"), k.PushInt("dim"));
        Grid(k, rows, row =>
        {
            var sum = k.Local(0f);
            var o = row * dim;
            k.For(k.Int(0), dim, 1, d => sum.V = k.Fma(dOutput[o + d], output[o + d], sum.V));
            delta[row] = sum.V;
        });
        return k.Build();
    }

    // Σ_d a[row r, d] · b[row c, d] for invocation (r, c), the head staged TiledAttentionDepth dimensions at a time: rowsA
    // rows of `a` (row i at element aAt(i), zeros where aIn(i) does not hold) into `sa` [rowsA · (Depth + 1)], rowsB rows
    // of `b` into `sb` likewise, a barrier, the stage's products, a barrier (the stage read before the next is written).
    private static Val StagedDot(KernelBuilder k, Val tid, int width, Val dim, SharedArray sa, int rowsA, Func<Val, Val> aAt, Func<Val, Val> aIn, Buf a,
        SharedArray sb, int rowsB, Func<Val, Val> bAt, Func<Val, Val> bIn, Buf b, Val r, Val c)
    {
        const int Depth = TiledAttentionDepth, Stride = Depth + 1;
        var sum = k.Local(0f);
        k.For(k.Int(0), dim, Depth, d0 =>
        {
            k.For(tid, k.Int(rowsA * Depth), width, i =>
            {
                var (row, e) = (i / Depth, i % Depth);
                var value = k.Local(0f);
                k.If(aIn(row) & (d0 + e < dim), () => value.V = a[aAt(row) + d0 + e]);
                sa[row * Stride + e] = value.V;
            });
            k.For(tid, k.Int(rowsB * Depth), width, i =>
            {
                var (row, e) = (i / Depth, i % Depth);
                var value = k.Local(0f);
                k.If(bIn(row) & (d0 + e < dim), () => value.V = b[bAt(row) + d0 + e]);
                sb[row * Stride + e] = value.V;
            });
            k.Barrier();
            var total = sum.V;
            for (int e = 0; e < Depth; e++)
            {
                total = k.Fma(sa[r * Stride + e], sb[c * Stride + e], total);
            }

            sum.V = total;
            k.Barrier();
        });
        return sum.V;
    }

    // The gradient for the queries: a workgroup of W invocations takes R = TiledAttentionRows(W) rows of one head (a
    // block, as attention_spans) and goes through the keys C = W / R at a time from the smallest start of its rows to their
    // largest end. Invocation (r, c) = (t / C, t % C), per tile:
    //   1. s = q_r · k_c and dp = dOutput_r · v_c, each staged 64 dimensions at a time (StagedDot);
    //   2. where row r's range holds key c: p = exp(cap(scale · s) - lse_r), ds = p · (dp - Δ_r) · cap'(s) (else 0), into
    //      slopes[t];
    //   3. the tile's keys, 64 dimensions at a time, are staged and each invocation adds Σ_c ds[r, c] · k[c, d] to the
    //      dimensions it keeps (d = lane + j·C, as attention_spans keeps its outputs), keys in order.
    // At the end dq[r] += scale · those sums. Workgroup memory: queries [R · 65] and staged [C · 65] written after the
    // barrier that ends their previous reads, read after the next; slopes [W] written by invocation t only, read by its
    // row's invocations after the first barrier of step 3, rewritten only after the last.
    private static SpirvKernel SpanBackwardQueries()
    {
        int width = Block, rows = TiledAttentionRows(width), tile = TiledAttentionPositions(width);
        const int Depth = TiledAttentionDepth;
        int outputs = AttentionMaxDim / tile, perStage = Depth / tile, stages = AttentionMaxDim / Depth;
        var k = new KernelBuilder("attention_spans_backward_dq", width);
        var (q, keys, values, starts, ends) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("starts"), k.Buffer("ends"));
        var (lse, dOutput, delta, dq) = (k.Buffer("lse"), k.Buffer("dOutput"), k.Buffer("delta"), k.Buffer("dq"));
        var (heads, rowCount, keyRows, dim) = (k.PushInt("heads"), k.PushInt("rows"), k.PushInt("keyRows"), k.PushInt("dim"));
        var (group, headsPerTable) = (k.PushInt("group"), k.PushInt("headsPerTable"));
        var (scale, softcap) = (k.PushFloat("scale"), k.PushFloat("softcap"));
        var queries = k.Shared("queries", rows * (Depth + 1));
        var staged = k.Shared("staged", tile * (Depth + 1));
        var slopes = k.Shared("slopes", width);
        var tid = k.LocalX;
        var (r, c) = (tid / tile, tid % tile);
        var blocksPerHead = (rowCount + (rows - 1)) / rows;
        var acc = new Var[outputs];
        for (int j = 0; j < outputs; j++)
        {
            acc[j] = k.Local(ScalarKind.Float);
        }

        k.For(k.GroupX, heads * blocksPerHead, block =>
        {
            var h = block / blocksPerHead;
            var r0 = block % blocksPerHead * rows;
            var first = h / group * keyRows;                                  // the key/value head's first row
            var table = h / headsPerTable * rowCount;                         // the head's table of ranges
            var queryBase = h * rowCount;
            var mine = k.Min(r0 + r, rowCount - 1);                            // this invocation's row within the head
            var lo = k.Clamp(starts[table + mine].ToInt(), k.Int(0), keyRows);
            var hi = k.Clamp(ends[table + mine].ToInt(), k.Int(0), keyRows);
            var rowLse = lse[queryBase + mine];
            var rowDelta = delta[queryBase + mine];

            // The keys the block sees: from the smallest start of its rows that see any to their largest end.
            var from = k.Local(keyRows);
            var count = k.Local(0);
            k.For(r0, k.Min(r0 + rows, rowCount), 1, row =>
            {
                var s = k.Clamp(starts[table + row].ToInt(), k.Int(0), keyRows);
                var e = k.Clamp(ends[table + row].ToInt(), k.Int(0), keyRows);
                k.If(e > s, () =>
                {
                    from.V = k.Min(from.V, s);
                    count.V = k.Max(count.V, e);
                });
            });

            foreach (var v in acc)
            {
                v.V = k.Float(0f);
            }

            var end = count.V;
            k.For(from.V, end, tile, c0 =>
            {
                Val RowAt(Val row) => (queryBase + k.Min(r0 + row, rowCount - 1)) * dim;
                Val KeyAt(Val key) => (first + c0 + key) * dim;
                Val Always(Val row) => k.Bool(true);
                Val InTile(Val key) => c0 + key < end;
                var score = StagedDot(k, tid, width, dim, queries, rows, RowAt, Always, q, staged, tile, KeyAt, InTile, keys, r, c);
                var dp = StagedDot(k, tid, width, dim, queries, rows, RowAt, Always, dOutput, staged, tile, KeyAt, InTile, values, r, c);
                var seen = (c0 + c < hi) & (c0 + c >= lo);
                var ds = k.Local(0f);
                k.If(seen, () =>
                {
                    var capped = Capped(k, score * scale, softcap);
                    ds.V = k.Exp(capped - rowLse) * (dp - rowDelta) * CapSlope(k, capped, softcap);
                });
                slopes[tid] = ds.V;

                // Σ_c ds[r, c] · keys[c, d], the tile's keys staged 64 dimensions at a time.
                var positions = k.Min(end - c0, k.Int(tile));
                for (int s = 0; s < stages; s++)
                {
                    int stage = s;
                    k.If(k.Int(stage * Depth) < dim, () =>
                    {
                        k.For(tid, k.Int(tile * Depth), width, i =>
                        {
                            var (kc, e) = (i / Depth, i % Depth);
                            var value = k.Local(0f);
                            k.If((kc < positions) & (stage * Depth + e < dim), () => value.V = keys[(first + c0 + kc) * dim + stage * Depth + e]);
                            staged[kc * Depth + e] = value.V;
                        });
                        k.Barrier();
                        k.For(k.Int(0), positions, 1, kc =>
                        {
                            var weight = slopes[r * tile + kc];
                            for (int i = 0; i < perStage; i++)
                            {
                                var sum = acc[stage * perStage + i];
                                sum.V = k.Fma(weight, staged[kc * Depth + c + i * tile], sum.V);
                            }
                        });
                        k.Barrier();                                          // the stage (and the slopes) read before reuse
                    });
                }
            });

            k.If(r0 + r < rowCount, () =>
            {
                var row = queryBase + r0 + r;
                for (int j = 0; j < outputs; j++)
                {
                    var (dd, value) = (j / perStage * Depth + c + j % perStage * tile, acc[j]);
                    k.If(dd < dim, () =>
                    {
                        var at = row * dim + dd;
                        dq[at] = k.Fma(scale, value.V, dq[at]);
                    });
                }
            });
        }, k.GroupsX);
        return k.Build();
    }

    // The gradient for the keys and values: a workgroup of W invocations takes K = TiledAttentionRows(W) keys of one
    // key/value head (a block) and goes through every query head of its group, each head's rows C = W / K at a time (a
    // tile); a tile none of whose rows sees a key of the block is skipped (every invocation reads the tile's ranges, so
    // all take the same branch). Invocation (r, c) = (t / C, t % C), per tile:
    //   1. s = k_r · q_c and dp = v_r · dOutput_c, staged 64 dimensions at a time (StagedDot);
    //   2. where row c's range holds key r: p = exp(cap(scale · s) - lse_c), ds = p · (dp - Δ_c) · cap'(s) (else 0);
    //   3. p into weights[t], the tile's dOutput rows staged 64 dimensions at a time, and each invocation adds
    //      Σ_c p[r, c] · dOutput[c, d] to the dimensions of key r it keeps (d = lane + j·C), rows in order; then ds into
    //      weights[t] and the tile's query rows likewise for Σ_c ds[r, c] · q[c, d].
    // At the end dkeys[r] += scale · the second sums and dvalues[r] += the first. Workgroup memory: keyStage [K · 65]
    // and rowStage [C · 65] as StagedDot's; weights [W] written by invocation t only, after the barrier ending its
    // previous reads, and read after the next.
    private static SpirvKernel SpanBackwardKeys()
    {
        int width = Block, keysPerBlock = TiledAttentionRows(width), tile = TiledAttentionPositions(width);
        const int Depth = TiledAttentionDepth;
        int outputs = AttentionMaxDim / tile, perStage = Depth / tile, stages = AttentionMaxDim / Depth;
        var k = new KernelBuilder("attention_spans_backward_dkv", width);
        var (q, keys, values, starts, ends) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"), k.Buffer("starts"), k.Buffer("ends"));
        var (lse, dOutput, delta, dkeys, dvalues) = (k.Buffer("lse"), k.Buffer("dOutput"), k.Buffer("delta"), k.Buffer("dkeys"), k.Buffer("dvalues"));
        var (heads, rowCount, keyRows, dim) = (k.PushInt("heads"), k.PushInt("rows"), k.PushInt("keyRows"), k.PushInt("dim"));
        var (group, headsPerTable) = (k.PushInt("group"), k.PushInt("headsPerTable"));
        var (scale, softcap) = (k.PushFloat("scale"), k.PushFloat("softcap"));
        var keyStage = k.Shared("keyStage", keysPerBlock * (Depth + 1));
        var rowStage = k.Shared("rowStage", tile * (Depth + 1));
        var weights = k.Shared("weights", width);
        var tid = k.LocalX;
        var (r, c) = (tid / tile, tid % tile);
        var keyBlocks = (keyRows + (keysPerBlock - 1)) / keysPerBlock;
        var kvHeads = heads / group;
        var dk = new Var[outputs];
        var dv = new Var[outputs];
        for (int j = 0; j < outputs; j++)
        {
            (dk[j], dv[j]) = (k.Local(ScalarKind.Float), k.Local(ScalarKind.Float));
        }

        k.For(k.GroupX, kvHeads * keyBlocks, block =>
        {
            var g = block / keyBlocks;
            var k0 = block % keyBlocks * keysPerBlock;
            var first = g * keyRows;                                          // the key/value head's first row
            var key = k0 + r;                                                 // this invocation's key
            var keyEnd = k.Min(k0 + keysPerBlock, keyRows);
            for (int j = 0; j < outputs; j++)
            {
                dk[j].V = k.Float(0f);
                dv[j].V = k.Float(0f);
            }

            k.For(g * group, g * group + group, 1, h =>
            {
                var table = h / headsPerTable * rowCount;
                var queryBase = h * rowCount;
                k.For(k.Int(0), rowCount, tile, i0 =>
                {
                    var count = k.Min(rowCount - i0, k.Int(tile));
                    var any = k.Local(0);
                    k.For(i0, i0 + count, 1, row =>
                    {
                        var s = k.Clamp(starts[table + row].ToInt(), k.Int(0), keyRows);
                        var e = k.Clamp(ends[table + row].ToInt(), k.Int(0), keyRows);
                        k.If((e > s) & (s < keyEnd) & (e > k0), () => any.V = k.Int(1));
                    });
                    k.If(any.V > 0, () =>
                    {
                        var mine = k.Min(i0 + c, rowCount - 1);                // this invocation's row within the head
                        var lo = k.Clamp(starts[table + mine].ToInt(), k.Int(0), keyRows);
                        var hi = k.Clamp(ends[table + mine].ToInt(), k.Int(0), keyRows);
                        Val KeyAt(Val row) => (first + k.Min(k0 + row, keyRows - 1)) * dim;
                        Val KeyIn(Val row) => k0 + row < keyRows;
                        Val RowAt(Val row) => (queryBase + k.Min(i0 + row, rowCount - 1)) * dim;
                        Val RowIn(Val row) => row < count;
                        var score = StagedDot(k, tid, width, dim, keyStage, keysPerBlock, KeyAt, KeyIn, keys, rowStage, tile, RowAt, RowIn, q, r, c);
                        var dp = StagedDot(k, tid, width, dim, keyStage, keysPerBlock, KeyAt, KeyIn, values, rowStage, tile, RowAt, RowIn, dOutput, r, c);
                        var seen = (c < count) & (key < hi) & (key >= lo);
                        var (p, ds) = (k.Local(0f), k.Local(0f));
                        k.If(seen, () =>
                        {
                            var capped = Capped(k, score * scale, softcap);
                            var weight = k.Exp(capped - lse[queryBase + mine]);
                            p.V = weight;
                            ds.V = weight * (dp - delta[queryBase + mine]) * CapSlope(k, capped, softcap);
                        });

                        // Σ_c weight[r, c] · source[c, d] into sums, the tile's rows of `source` staged 64 dimensions at a time.
                        void Accumulate(Val weight, Buf source, Var[] sums)
                        {
                            weights[tid] = weight;
                            for (int s = 0; s < stages; s++)
                            {
                                int stage = s;
                                k.If(k.Int(stage * Depth) < dim, () =>
                                {
                                    k.For(tid, k.Int(tile * Depth), width, i =>
                                    {
                                        var (rc, e) = (i / Depth, i % Depth);
                                        var value = k.Local(0f);
                                        k.If((rc < count) & (stage * Depth + e < dim), () => value.V = source[(queryBase + i0 + rc) * dim + stage * Depth + e]);
                                        rowStage[rc * Depth + e] = value.V;
                                    });
                                    k.Barrier();
                                    k.For(k.Int(0), count, 1, rc =>
                                    {
                                        var w = weights[r * tile + rc];
                                        for (int i = 0; i < perStage; i++)
                                        {
                                            var sum = sums[stage * perStage + i];
                                            sum.V = k.Fma(w, rowStage[rc * Depth + c + i * tile], sum.V);
                                        }
                                    });
                                    k.Barrier();                              // the stage (and the weights) read before reuse
                                });
                            }
                        }

                        Accumulate(p.V, dOutput, dv);
                        Accumulate(ds.V, q, dk);
                    });
                });
            });

            k.If(key < keyRows, () =>
            {
                for (int j = 0; j < outputs; j++)
                {
                    var (dd, gk, gv) = (j / perStage * Depth + c + j % perStage * tile, dk[j], dv[j]);
                    k.If(dd < dim, () =>
                    {
                        var at = (first + key) * dim + dd;
                        dkeys[at] = k.Fma(scale, gk.V, dkeys[at]);
                        dvalues[at] = dvalues[at] + gv.V;
                    });
                }
            });
        }, k.GroupsX);
        return k.Build();
    }
}
