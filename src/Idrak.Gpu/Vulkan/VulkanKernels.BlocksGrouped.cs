// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

internal static partial class VulkanKernels
{
    /// <summary>The query rows the grouped block lane scores together over one load of a block's keys (<see cref="BlocksGrouped(bool, int, int, int)"/>): its kernels' largest.</summary>
    internal const int GroupedRowsMax = 4;

    /// <summary>
    /// Decoding attention's grouped block lane for workgroups of <paramref name="width"/> (<paramref name="half"/>: over a
    /// float16 cache), scoring <paramref name="together"/> query rows of a key/value head (1, 2 or 4) over each load of a
    /// block's keys and values, its scores' partial dot products added by a subgroup butterfly of <paramref name="butterfly"/>
    /// invocations where that holds an invocation's group (0, or narrower: workgroup memory; either gives the same bits).
    /// Built anew each call: the backend keeps what it builds.
    /// </summary>
    public static SpirvKernel BlocksGrouped(bool half, int width, int together, int butterfly = 0) => BlocksGrouped(half, width, together, butterfly, handOff: true);

    /// <summary>
    /// The grouped block lane's parts pass (<paramref name="handOff"/> false: attention_blocks_gp, attention_blocks_gph over
    /// a float16 cache): its blocks' states written to the part with plain stores, no count and no merge, for
    /// <see cref="BlocksGroupedMerge"/> in a dispatch after it (no Vulkan memory model needed); true: the lane itself.
    /// </summary>
    public static SpirvKernel BlocksGrouped(bool half, int width, int together, int butterfly, bool handOff) => BlocksGrouped(half, width, together, butterfly, handOff, null);

    /// <summary>
    /// The grouped block lane (or its parts pass) over a cache of <paramref name="half"/> float16 values, or with
    /// <paramref name="codes"/> over int8 rows of those scales (float32 ones, one a row or one a group: attention_blocks_gq,
    /// attention_blocks_gpq and the scales' tag).
    /// </summary>
    public static SpirvKernel BlocksGrouped(bool half, int width, int together, int butterfly, bool handOff, Idrak.Gpu.Cuda.PtxKernels.CodeScales? codes)
    {
        CheckWidth(width, butterfly);
        if (together is not (1 or 2 or 4))
        {
            throw new ArgumentOutOfRangeException(nameof(together), together, "1, 2 or 4 rows scored together.");
        }

        if (codes is { } c && (half || !CodesTake(c)))
        {
            throw new ArgumentException("The grouped lane reads int8 rows of float32 scales, not as a float16 cache.", nameof(codes));
        }

        string name = (handOff ? "attention_blocks_g" : "attention_blocks_gp") + (half ? "h" : "") + (codes is { } form ? "q" + form.Tag : "");
        return Building(width, butterfly, () => AttentionBlocksGrouped(name, half, together, handOff, codes));
    }

    /// <summary>
    /// The grouped block lane's merge of a parts pass (attention_blocks_gm, for workgroups of <paramref name="width"/>): a
    /// workgroup a query row, its filled blocks' states merged in the lane's order (the same bits as the lane's own merge),
    /// its maxima's largest found through subgroups of <paramref name="butterfly"/> invocations where the device has them.
    /// </summary>
    public static SpirvKernel BlocksGroupedMerge(int width, int butterfly = 0)
    {
        CheckWidth(width, butterfly);
        return Building(width, butterfly, AttentionBlocksMerge);
    }

    // Decoding attention's grouped block lane (attention_blocks_g, attention_blocks_gh over a float16 cache, attention_blocks_gq
    // over int8 rows: `codes`, their scales): one workgroup
    // a (key/value head, block of AttentionBlockPositions positions), for every query row of the head (x: heads, a group
    // taking heads x, x + groups, …; y: the blocks, as many as the capacity or the window holds). The head's rows are
    // taken `together` at a time over one load of the block's keys and values, so a grouped-query head's rows read its
    // cache once a block. Rows of one head see the same positions' blocks: one step (rows of different steps of a window
    // start apart: not offered), or no window (their blocks the same, their positions each its own).
    //
    // Its own fixed order, whatever the width, the subgroups or the grid (B the block's positions, W the width, G = W / B):
    //   a score q · k_c · scale (soft-capped when softcap > 0) is the sum, in the tree of their indices, of G partial dot
    //   products: partial j takes the key's words j, j + G, … in turn, each a fused multiply-add per dimension (a float16
    //   word's low dimension, then its high one); the tree adds partials (0 + 1), (2 + 3), then those, each sum rounded;
    //   the block's max m of a row's scores (any order), its weights e_c = exp(score_c - m), their total t from +0 in
    //   position order, and its weighted values a[d] = Σ e_c · v_c[d] from +0 in position order by fused multiply-adds;
    //   the merge of a row's blocks: M the largest of their maxima (any order), a block's factor f_b = exp(m_b - M), the
    //   row's a[d] and t each Σ f_b · (the block's a_b[d], t_b) from +0 in block order by fused multiply-adds, y = a / t.
    // Each workgroup publishes its rows' (a, m, t) to part[row, block] with non-private stores, a device-scope barrier,
    // then invocation 0 adds 1 to count[head] (zero between dispatches); the workgroup that sees the filled blocks less one
    // sets it back to 0 and merges every row of the head over non-private loads, 16 blocks' states a row in flight at
    // once. A block past every row's positions does nothing at all (the grid spans the capacity, which a recorded graph
    // fixes; the positions are read on the device): it neither publishes nor counts, and the merge walks the filled blocks
    // alone. Over int8 rows (rows of the scales' words, then dim / 4 words of codes) a partial takes the key's code words
    // in turn, each word's four products from +0 then times its group's scale fused into the partial; each value is its
    // code times its group's scale, an invocation a word of codes (its four dimensions).
    // Needs the Vulkan memory model. Its parts pass (attention_blocks_gp, attention_blocks_gph: `handOff` false)
    // writes the same states with plain stores and stops there, neither counting nor merging: attention_blocks_gm merges
    // them in a dispatch after it, in the same order (the same bits), with no memory model.
    //
    // Workgroup memory, every phase apart by a barrier: query[together · max(256, W)] (the rows' queries; in the merge, the
    // blocks' factors), spread[together · W] (the scores' partial dot products where no butterfly adds them; in the
    // merge, the maxima, then the blocks' totals), scores[together · B] (scores, then weights), maxes[together],
    // totals[together] (the block's, then the merge's), counted (one word).
    private static SpirvKernel AttentionBlocksGrouped(string name, bool half, int together, bool handOff, Idrak.Gpu.Cuda.PtxKernels.CodeScales? codes = null)
    {
        bool coded = codes is not null;
        int g = codes.GetValueOrDefault().Group;                               // values a scale (0: the row)
        int lanes = Block, positions = AttentionBlockPositions, group = Math.Max(1, lanes / positions);
        var k = new KernelBuilder(name, lanes);
        if (handOff)
        {
            k.DeviceOrdering();                                                // before any barrier or workgroup-memory access
        }

        bool shuffled = group > 1 && Math.Min(k.Butterfly, lanes) >= group;   // the device's smallest subgroup holds a key's invocations
        var (q, keys, values) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"));
        var position = k.Buffer("position");
        var y = handOff ? k.Buffer("y") : null;                                // the parts pass: [q, keys, values, position, part]
        var part = k.Buffer("part");
        var count = handOff ? k.Buffer("count") : null;
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var (scale, _) = (k.PushFloat("scale"), k.PushInt("dimShift"));
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        var query = k.Shared("query", together * Math.Max(AttentionMaxDim, lanes));   // the rows' queries, then the merge's factors
        var spread = k.Shared("spread", together * lanes);                 // the scores' partials (no butterfly), then the merge's maxima and totals
        var scores = k.Shared("scores", together * positions);
        var maxes = k.Shared("maxes", together);
        var totals = k.Shared("totals", together);
        var counted = handOff ? k.SharedWords("counted", 1) : null;         // an unsigned word: a count never passes through a float
        var lane = k.LocalX;
        var start = position[k.Int(0)].ToInt();
        var blocks = k.GroupsY;
        var words = half ? dim / 2 : coded ? dim / 4 : dim;                   // a row's words of values (int8 rows: of codes)
        var groups = coded ? g == 0 ? k.Int(1) : dim / g : default;            // int8 rows: their scales' words, first
        var rowWords = coded ? groups + words : words;
        var stride = dim + 2;

        // An int8 row's scale of the group holding code word w, from the row's first word `row`.
        Val ScaleOf(Buf cache, Val row, Val w) => g == 0 ? cache[row] : cache[row + w * 4 / g];

        // The positions a row of step t sees end at count(t) (exclusive), from lo: the last step's count is the head's
        // widest; every row of the head shares lo (no window, or one step).
        Val CountOf(Val t) => k.Min(start + t, capacity - 1) + 1;
        var widest = CountOf(k.Min(steps, rowsPerHead) - 1);
        var lo = WindowStart(k, widest, window);
        var filled = (widest - lo + (positions - 1)) / positions;              // the blocks holding a position of some row

        // A block's state written: non-private where the head's last workgroup merges, plain for a merge's dispatch after.
        void Store(Val at, Val value)
        {
            if (handOff)
            {
                part.Publish(at, value);
            }
            else
            {
                part[at] = value;
            }
        }

        // The head's rows rg, rg + 1, … merged over its filled blocks, `together` at a time (MergeBlocks).
        void Merge(Val head, Val rg)
        {
            var rowAt = new Val[together];
            var kept = new Val[together];
            for (int r = 0; r < together; r++)
            {
                rowAt[r] = head * rowsPerHead + k.Min(rg + r, rowsPerHead - 1);   // a pass's rows past the head's: its last row again, not written
                kept[r] = rg + r < rowsPerHead;
            }

            MergeBlocks(k, part.Visible, y!, query, spread, totals, rowAt, kept, filled, blocks, dim);
        }

        EachRow(k, heads, head =>
        {
            k.If(k.GroupY < filled, () =>
            {
                var begin = lo + k.GroupY * positions;
                var first = head * capacity;
                k.For(k.Int(0), rowsPerHead, together, rg =>
                {
                    // The rows of this pass: row rg + r of the head, while below its rows; each its own positions in the block.
                    var rowOf = new Val[together];
                    var used = new Val[together];
                    for (int r = 0; r < together; r++)
                    {
                        var at = rg + r;
                        rowOf[r] = head * rowsPerHead + at;
                        used[r] = k.Select(at < rowsPerHead, k.Min(k.Max(k.Int(0), CountOf(at % steps) - begin), k.Int(positions)), k.Int(0));
                    }

                    var reach = used[0];                                       // the block's positions some row of the pass sees
                    for (int r = 1; r < together; r++)
                    {
                        reach = k.Max(reach, used[r]);
                    }

                    Val UsedOf(Val r) => together == 1 ? used[0] : k.Select(r.Eq(0), used[0], together == 2 ? used[1] : k.Select(r.Eq(1), used[1], k.Select(r.Eq(2), used[2], used[3])));

                    k.For(lane, dim * together, i =>
                    {
                        var (r, d) = (i / dim, i % dim);
                        var at = rg + r;
                        query[r * AttentionMaxDim + d] = k.Select(at < rowsPerHead, q[(head * rowsPerHead + k.Min(at, rowsPerHead - 1)) * dim + d], k.Float(0f));
                    }, k.Int(lanes));
                    k.Barrier();

                    // 1. Scores: G invocations a key, invocation j its words j, j + G, … (G consecutive invocations, consecutive
                    // words of the key: their loads side by side), its partial dot product for each row.
                    var c = lane / group;
                    var j = lane % group;
                    var dots = new Var[together];
                    for (int r = 0; r < together; r++)
                    {
                        dots[r] = k.Local(0f);
                    }

                    k.If(c < reach, () =>
                    {
                        var mine = (words - j + (group - 1)) / group;
                        var rowFirst = (first + begin + c) * rowWords;
                        var rowStart = coded ? rowFirst + groups : rowFirst;
                        Unrolled(k, mine, 16, u => keys.Int(rowStart + j + u * group), (u, bits) =>
                        {
                            var w = j + u * group;
                            if (coded)
                            {
                                var keyScale = ScaleOf(keys, rowFirst, w);
                                for (int r = 0; r < together; r++)
                                {
                                    var at = r * AttentionMaxDim + w * 4;
                                    Val wordDot = k.Float(0f);
                                    for (int b = 0; b < 4; b++)
                                    {
                                        wordDot = k.Fma(query[at + b], k.BitFieldSExtract(bits, 8 * b, 8).ToFloat(), wordDot);
                                    }

                                    dots[r].V = k.Fma(wordDot, keyScale, dots[r].V);
                                }
                            }
                            else if (half)
                            {
                                var (low, high) = k.UnpackHalf2x16(bits);
                                for (int r = 0; r < together; r++)
                                {
                                    var at = r * AttentionMaxDim + w * 2;
                                    dots[r].V = k.Fma(query[at], low, dots[r].V);
                                    dots[r].V = k.Fma(query[at + 1], high, dots[r].V);
                                }
                            }
                            else
                            {
                                for (int r = 0; r < together; r++)
                                {
                                    dots[r].V = k.Fma(query[r * AttentionMaxDim + w], bits.AsFloat(), dots[r].V);
                                }
                            }
                        });
                    });

                    // The G partials added in the tree of their indices: shuffles within a subgroup that holds the group, else
                    // workgroup memory (the same pairs, the same bits).
                    var sums = new Val[together];
                    if (group == 1)
                    {
                        for (int r = 0; r < together; r++)
                        {
                            sums[r] = dots[r].V;
                        }
                    }
                    else if (shuffled)
                    {
                        for (int r = 0; r < together; r++)
                        {
                            var sum = dots[r].V;
                            for (int sh = 1; sh < group; sh *= 2)
                            {
                                sum = k.AddRounded(sum, k.SubgroupShuffleXor(sum, (uint)sh));
                            }

                            sums[r] = sum;
                        }
                    }
                    else
                    {
                        for (int r = 0; r < together; r++)
                        {
                            spread[r * lanes + lane] = dots[r].V;
                        }

                        k.Barrier();
                        for (int sh = 1; sh < group; sh *= 2)
                        {
                            int step = sh;
                            for (int r = 0; r < together; r++)
                            {
                                int row = r;
                                k.If((lane & (2 * step - 1)).Eq(0), () => spread[row * lanes + lane] = k.AddRounded(spread[row * lanes + lane], spread[row * lanes + lane + step]));
                            }

                            k.Barrier();
                        }

                        for (int r = 0; r < together; r++)
                        {
                            sums[r] = spread[r * lanes + (lane - j)];
                        }
                    }

                    for (int r = 0; r < together; r++)
                    {
                        int row = r;
                        k.If(j.Eq(0) & c < used[row], () => scores[row * positions + c] = Capped(k, sums[row] * scale, softcap));
                    }

                    k.Barrier();

                    // 2. Each row's max of its block's scores (any order gives its bits), invocation r for row r.
                    k.If(lane < together, () =>
                    {
                        var most = k.Local(float.MinValue);
                        k.For(k.Int(0), UsedOf(lane), 1, cc => most.V = k.Max(most.V, scores[lane * positions + cc]));
                        maxes[lane] = most.V;
                    });
                    k.Barrier();

                    // 3. The weights (0 past a row's positions).
                    k.For(lane, k.Int(together * positions), i =>
                    {
                        var (r, cc) = (i / positions, i % positions);
                        scores[i] = k.Select(cc < UsedOf(r), k.Exp(scores[i] - maxes[r]), k.Float(0f));
                    }, k.Int(lanes));
                    k.Barrier();

                    // 4. Each row's total, from +0 in position order (invocation r for row r), and its weighted values: an
                    // invocation a word of the values (a float16 word's two dimensions), the block's positions in order.
                    k.If(lane < together, () =>
                    {
                        var tally = k.Local(0f);
                        k.For(k.Int(0), k.Int(positions), 1, cc => tally.V = k.AddRounded(tally.V, scores[lane * positions + cc]));
                        totals[lane] = tally.V;
                    });

                    k.For(lane, words, w =>
                    {
                        var sumLow = new Var[together];
                        var sumHigh = new Var[together];
                        var sumCodes = new Var[coded ? together * 4 : 0];
                        for (int r = 0; r < together; r++)
                        {
                            (sumLow[r], sumHigh[r]) = (k.Local(0f), k.Local(0f));
                        }

                        for (int i = 0; i < sumCodes.Length; i++)
                        {
                            sumCodes[i] = k.Local(0f);
                        }

                        Unrolled(k, reach, 16, cc => values.Int(coded ? (first + begin + cc) * rowWords + groups + w : (first + begin + cc) * words + w), (cc, bits) =>
                        {
                            if (coded)
                            {
                                var valueScale = ScaleOf(values, (first + begin + cc) * rowWords, w);
                                for (int b = 0; b < 4; b++)
                                {
                                    var value = k.BitFieldSExtract(bits, 8 * b, 8).ToFloat() * valueScale;
                                    for (int r = 0; r < together; r++)
                                    {
                                        sumCodes[4 * r + b].V = k.Fma(scores[r * positions + cc], value, sumCodes[4 * r + b].V);
                                    }
                                }
                            }
                            else if (half)
                            {
                                var (low, high) = k.UnpackHalf2x16(bits);
                                for (int r = 0; r < together; r++)
                                {
                                    var weight = scores[r * positions + cc];
                                    sumLow[r].V = k.Fma(weight, low, sumLow[r].V);
                                    sumHigh[r].V = k.Fma(weight, high, sumHigh[r].V);
                                }
                            }
                            else
                            {
                                for (int r = 0; r < together; r++)
                                {
                                    sumLow[r].V = k.Fma(scores[r * positions + cc], bits.AsFloat(), sumLow[r].V);
                                }
                            }
                        });

                        for (int r = 0; r < together; r++)
                        {
                            int row = r;
                            var o = (rowOf[row] * blocks + k.GroupY) * stride;
                            k.If(rg + row < rowsPerHead, () =>
                            {
                                if (coded)
                                {
                                    for (int b = 0; b < 4; b++)
                                    {
                                        Store(o + w * 4 + b, sumCodes[4 * row + b].V);
                                    }
                                }
                                else if (half)
                                {
                                    Store(o + w * 2, sumLow[row].V);
                                    Store(o + w * 2 + 1, sumHigh[row].V);
                                }
                                else
                                {
                                    Store(o + w, sumLow[row].V);
                                }
                            });
                        }
                    }, k.Int(lanes));
                    k.Barrier();
                    k.If(lane < together & rg + lane < rowsPerHead, () =>
                    {
                        var o = ((head * rowsPerHead + rg + lane) * blocks + k.GroupY) * stride;
                        Store(o + dim, maxes[lane]);
                        Store(o + dim + 1, totals[lane]);
                    });
                    k.Barrier();                                              // workgroup memory free for the next rows
                });

                // 5. The count of the head's filled blocks finished: the last workgroup merges every row of the head (the
                // parts pass leaves the merge to attention_blocks_gm).
                if (handOff)
                {
                    k.DeviceBarrier();                                         // this block's states available at device scope
                    k.If(lane.Eq(0), () => counted![k.Int(0)] = count!.AtomicAdd(head, k.UInt(1)));
                    k.DeviceBarrier();                                         // the count, and the states before it, seen by the workgroup
                    k.If(counted![k.Int(0)].AsInt().Eq(filled - 1), () =>
                    {
                        k.If(lane.Eq(0), () => count!.Publish(head, k.Float(0f)));   // zero for the next dispatch
                        k.For(k.Int(0), rowsPerHead, together, rg => Merge(head, rg));
                    });
                }

                k.Barrier();                                                  // workgroup memory free for the next head
            });
        });
        return k.Build();
    }

    // The merge of query rows' filled blocks (rows rowAt[r], written where kept[r]; their states part[(row · blocks + b) ·
    // (dim + 2)]: a[dim], m, t, read by `load`), the rows together over workgroups of the width being built: each row's M
    // the largest of its blocks' maxima (any order gives its bits); a block's factor f_b = exp(m_b - M) (workgroup memory,
    // a chunk of the width's blocks at a time); the row's a[d] and t each the sum of f_b times the blocks' a_b[d] and t_b
    // from +0 in block order, a fused multiply-add a block (an invocation a dimension; t by invocation W - 1 - r for row r,
    // over the chunk's totals in workgroup memory); y = a / t. The blocks' states loaded 16 a row at once, so their loads
    // are in flight together. Workgroup memory (free again at the end): factors and spread [rows · W] at least, totals
    // [rows].
    private static void MergeBlocks(KernelBuilder k, Func<Val, Val> load, Buf y, SharedArray factors, SharedArray spread, SharedArray totals, Val[] rowAt, Val[] kept,
        Val filled, Val blocks, Val dim)
    {
        int lanes = Block, together = rowAt.Length;
        int slots = (AttentionMaxDim + lanes - 1) / lanes, inFlight = 16;
        int butterfly = Math.Min(k.Butterfly, lanes);
        var lane = k.LocalX;
        var stride = dim + 2;
        Val State(int r, Val b) => (rowAt[r] * blocks + b) * stride;
        var most = new Var[together];
        for (int r = 0; r < together; r++)
        {
            most[r] = k.Local(float.MinValue);
        }

        k.For(lane, filled, b =>
        {
            for (int r = 0; r < together; r++)
            {
                most[r].V = k.Max(most[r].V, load(State(r, b) + dim));
            }
        }, k.Int(lanes));
        for (int r = 0; r < together; r++)
        {
            var largest = most[r].V;
            for (int s = 1; s < butterfly; s *= 2)
            {
                largest = k.Max(largest, k.SubgroupShuffleXor(largest, (uint)s));
            }

            spread[r * lanes + lane] = largest;
        }

        k.Barrier();
        for (int s = Math.Max(butterfly, 1); s < lanes; s *= 2)
        {
            int step = s;
            for (int r = 0; r < together; r++)
            {
                int row = r;
                k.If((lane & (2 * step - 1)).Eq(0), () => spread[row * lanes + lane] = k.Max(spread[row * lanes + lane], spread[row * lanes + lane + step]));
            }

            k.Barrier();
        }

        var top = new Val[together];
        var tally = new Var[together];
        for (int r = 0; r < together; r++)
        {
            top[r] = spread[k.Int(r * lanes)];
            tally[r] = k.Local(0f);
        }

        k.Barrier();                                                          // the maxima read: spread takes the blocks' totals
        var sums = new Var[together * slots];
        for (int i = 0; i < sums.Length; i++)
        {
            sums[i] = k.Local(0f);
        }

        k.For(k.Int(0), filled, lanes, c0 =>
        {
            var n = k.Min(k.Int(lanes), filled - c0);
            for (int r = 0; r < together; r++)
            {
                int row = r;
                k.If(lane < n, () =>
                {
                    var at = State(row, c0 + lane);
                    factors[row * lanes + lane] = k.Exp(load(at + dim) - top[row]);
                    spread[row * lanes + lane] = load(at + dim + 1);
                });
            }

            k.Barrier();
            for (int r = 0; r < together; r++)
            {
                int row = r;
                k.If(lane.Eq(lanes - 1 - row), () => k.For(k.Int(0), n, inFlight, u0 =>
                {
                    var (weights, held) = (new Val[inFlight], new Val[inFlight]);
                    for (int u = 0; u < inFlight; u++)
                    {
                        var b = k.Min(u0 + u, n - 1);
                        (weights[u], held[u]) = (k.Select(u0 + u < n, factors[row * lanes + b], k.Float(0f)), spread[row * lanes + b]);
                    }

                    for (int u = 0; u < inFlight; u++)
                    {
                        tally[row].V = k.Fma(weights[u], held[u], tally[row].V);
                    }
                }));
            }

            for (int jj = 0; jj < slots; jj++)
            {
                int slot = jj;
                var item = lane + slot * lanes;
                k.If(item < dim, () =>
                {
                    k.For(k.Int(0), n, inFlight, u0 =>
                    {
                        var loaded = new Val[inFlight * together];
                        for (int u = 0; u < inFlight; u++)
                        {
                            var b = k.Min(u0 + u, n - 1);
                            for (int r = 0; r < together; r++)
                            {
                                loaded[u * together + r] = load(State(r, c0 + b) + item);
                            }
                        }

                        for (int u = 0; u < inFlight; u++)
                        {
                            var (b, inChunk) = (k.Min(u0 + u, n - 1), u0 + u < n);
                            for (int r = 0; r < together; r++)
                            {
                                var factor = k.Select(inChunk, factors[r * lanes + b], k.Float(0f));   // 0 past the chunk: the sum as it was
                                sums[r * slots + slot].V = k.Fma(factor, loaded[u * together + r], sums[r * slots + slot].V);
                            }
                        }
                    });
                });
            }

            k.Barrier();                                                      // the factors free for the next chunk
        });

        for (int r = 0; r < together; r++)
        {
            int row = r;
            k.If(lane.Eq(lanes - 1 - row), () => totals[k.Int(row)] = tally[row].V);
        }

        k.Barrier();
        for (int jj = 0; jj < slots; jj++)
        {
            int slot = jj;
            var item = lane + slot * lanes;
            for (int r = 0; r < together; r++)
            {
                int row = r;
                k.If(item < dim & kept[row], () => y[rowAt[row] * dim + item] = sums[row * slots + slot].V / totals[k.Int(row)]);
            }
        }

        k.Barrier();                                                          // workgroup memory free for the next rows
    }

    // The grouped block lane's merge in a dispatch of its own (attention_blocks_gm), after attention_blocks_gp's parts: a
    // workgroup a query row (x: rows, a group taking rows x, x + groups, …), over [position, part, y] (its push: heads,
    // rowsPerHead, steps, capacity, dim, window, and the parts' blocks a row: the parts pass's grid y), the filled blocks
    // found as the parts pass finds them, in MergeBlocks' order: the bits of the lane's own merge. Needs no Vulkan memory
    // model: the barrier between the dispatches hands the parts over.
    private static SpirvKernel AttentionBlocksMerge()
    {
        int lanes = Block, positions = AttentionBlockPositions;
        var k = new KernelBuilder("attention_blocks_gm", lanes);
        var (position, part, y) = (k.Buffer("position"), k.Buffer("part"), k.Buffer("y"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var (window, blocks) = (k.PushInt("window"), k.PushInt("blocks"));
        var factors = k.Shared("factors", lanes);
        var spread = k.Shared("spread", lanes);
        var totals = k.Shared("totals", 1);
        var start = position[k.Int(0)].ToInt();
        var widest = k.Min(start + k.Min(steps, rowsPerHead) - 1, capacity - 1) + 1;   // as the parts pass's
        var lo = WindowStart(k, widest, window);
        var filled = (widest - lo + (positions - 1)) / positions;
        EachRow(k, heads * rowsPerHead, row => MergeBlocks(k, at => part[at], y, factors, spread, totals, [row], [k.Bool(true)], filled, blocks, dim));
        return k.Build();
    }
}
