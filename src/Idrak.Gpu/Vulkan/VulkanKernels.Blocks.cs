// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

internal static partial class VulkanKernels
{
    /// <summary>Positions a block of decoding attention's block lane takes (<see cref="AttentionBlocks"/>): a power of two.</summary>
    internal const int AttentionBlockPositions = 32;

    /// <summary>
    /// Decoding attention's block lane for workgroups of <paramref name="width"/> (<paramref name="half"/>: over a float16
    /// cache), its block max finished by a subgroup butterfly of <paramref name="butterfly"/> invocations (0: workgroup
    /// memory alone; either gives the same bits). Built anew each call: the backend keeps what it builds.
    /// </summary>
    public static SpirvKernel Blocks(bool half, int width, int butterfly = 0)
    {
        CheckWidth(width, butterfly);
        return Building(width, butterfly, half ? static () => AttentionBlocks("attention_blocks_h", half: true) : static () => AttentionBlocks("attention_blocks", half: false));
    }

    // Decoding attention's block lane (attention_blocks, attention_blocks_h over a float16 cache): one workgroup a (query
    // row, block) pair, the row's positions in blocks of AttentionBlockPositions from its first (x: query rows, a group
    // taking rows x, x + groups, …; y: the blocks, as many as the capacity or the window holds). Its own fixed order,
    // whatever the width or the subgroups: each block's scores' max m (q · k_c · scale, each dot product a fused
    // multiply-add per dimension in turn, soft-capped when softcap > 0), the weights e_c = exp(score_c - m), their total t
    // and the weighted values a[d] = Σ e_c · v_c[d], each in position order from +0 (attention_decode's block body, at
    // this block's size); a block past the row's positions holds total 0. Each workgroup publishes its block's (a, m, t)
    // to part[row, block] with non-private stores, a device-scope barrier, then invocation 0 adds 1 to count[row] (zero
    // between dispatches): the workgroup that sees the row's blocks less one sets it back to 0 and merges the row's
    // blocks in the tree of their indices (AttentionMerge through a PairwiseStack, block 0 first: the combine kernel's
    // tree) over non-private loads, writing y = a / t. Needs the Vulkan memory model.
    private static SpirvKernel AttentionBlocks(string name, bool half)
    {
        int lanes = Block, dimsPerLane = Math.Max(1, AttentionMaxDim / lanes), perLane = Math.Max(1, AttentionBlockPositions / lanes);
        int rounds = Math.Clamp(16384 / lanes, 4, 64);
        var k = new KernelBuilder(name, lanes);
        k.DeviceOrdering();                                                    // before any barrier or workgroup-memory access
        var (q, keys, values) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"));
        var (position, y, part, count) = (k.Buffer("position"), k.Buffer("y"), k.Buffer("part"), k.Buffer("count"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var (scale, _) = (k.PushFloat("scale"), k.PushInt("dimShift"));
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        var query = k.Shared("query", dimsPerLane * lanes);
        var scores = k.Shared("scores", Math.Max(AttentionBlockPositions, lanes));
        var scratch = k.Shared("scratch", lanes);
        var totals = k.Shared("totals", 1);
        var counted = k.SharedWords("counted", 1);                     // an unsigned word: a count never passes through a float (a subnormal's bits)
        var lane = k.LocalX;
        var start = position[k.Int(0)].ToInt();
        var blocks = k.GroupsY;
        var words = half ? dim / 2 : dim;
        var stride = dim + 2;

        // Dimension dd of cached row `slot` (= head · capacity + position) of a cache (a float16 cache: its half of the word).
        Val At(Buf cache, Val slot, Val dd) => half ? k.HalfOf(cache.UInt(slot * words + dd.ShiftRight(k.Int(1))), dd & 1) : cache[slot * dim + dd];

        // q · k_slot · scale as attention_decode's: a word of the key row at a time, each term a fused multiply-add in turn.
        Val Score(Val slot)
        {
            var dot = k.Local(0f);
            var rowStart = slot * words;
            void Word(Val w, Val bits) => dot.V = k.Fma(query[w], bits.AsFloat(), dot.V);

            void Pair(Val w, Val bits)
            {
                var (low, high) = k.UnpackHalf2x16(bits);
                var d0 = w * 2;
                dot.V = k.Fma(query[d0], low, dot.V);
                dot.V = k.Fma(query[d0 + 1], high, dot.V);
            }

            Unrolled(k, words, rounds, w => keys.Int(rowStart + w), half ? Pair : Word);
            return Capped(k, dot.V * scale, softcap);
        }

        var stack = new PairwiseStack(k, 3, 17, (l, r) => AttentionMerge(k, l, r));   // at most 2^16 blocks a row
        EachRow(k, heads * rowsPerHead, row =>
        {
            var h = row / rowsPerHead;
            var t = row % rowsPerHead % steps;
            var rowCount = k.Min(start + t, capacity - 1) + 1;
            var lo = WindowStart(k, rowCount, window);
            var first = h * capacity;
            var begin = lo + k.GroupY * AttentionBlockPositions;
            var used = k.Min(k.Max(k.Int(0), rowCount - begin), k.Int(AttentionBlockPositions));   // the block's positions (0: past the row's)
            for (int j = 0; j < dimsPerLane; j++)
            {
                var at = lane + j * lanes;
                query[at] = k.Float(0f);
                k.If(at < dim, () => query[at] = q[row * dim + at]);
            }

            k.Barrier();

            // 1. The block's scores, this invocation's largest.
            var mine = k.Local(float.MinValue);
            for (int u = 0; u < perLane; u++)
            {
                var offset = lane + u * lanes;
                k.If(offset < used, () =>
                {
                    var score = Score(first + begin + offset);
                    scores[offset] = score;
                    mine.V = k.Max(mine.V, score);
                });
            }

            // 2. The block's max (any order gives its bits): xor shuffles within subgroups, then through workgroup memory.
            int butterfly = Math.Min(k.Butterfly, lanes);
            for (int s = 1; s < butterfly; s *= 2)
            {
                mine.V = k.Max(mine.V, k.SubgroupShuffleXor(mine.V, (uint)s));
            }

            scratch[lane] = mine.V;
            k.Barrier();
            for (int s = Math.Max(butterfly, 1); s < lanes; s *= 2)
            {
                int step = s;
                k.If((lane & (2 * step - 1)).Eq(0), () => scratch[lane] = k.Max(scratch[lane], scratch[lane + step]));
                k.Barrier();
            }

            var max = scratch[k.Int(0)];

            // 3. The weights.
            for (int u = 0; u < perLane; u++)
            {
                var offset = lane + u * lanes;
                k.If(offset < used, () => scores[offset] = k.Exp(scores[offset] - max));
            }

            k.Barrier();

            // 4. The block's weighted values, position by position from +0, and its total (invocation 0, its first dimension).
            for (int jj = 0; jj < dimsPerLane; jj++)
            {
                var (sum, dj) = (k.Local(0f), lane + jj * lanes);
                if (jj == 0)
                {
                    var tally = k.Local(0f);
                    k.If(lane.Eq(0), () => Unrolled(k, used, rounds, w => At(values, first + begin + w, dj), (w, v) =>
                    {
                        sum.V = k.Fma(scores[w], v, sum.V);
                        tally.V = k.AddRounded(tally.V, scores[w]);
                    }), () => k.If(dj < dim, () => Unrolled(k, used, rounds, w => At(values, first + begin + w, dj),
                        (w, v) => sum.V = k.Fma(scores[w], v, sum.V))));
                    k.If(lane.Eq(0), () => totals[k.Int(0)] = tally.V);
                }
                else
                {
                    k.If(dj < dim, () => Unrolled(k, used, rounds, w => At(values, first + begin + w, dj),
                        (w, v) => sum.V = k.Fma(scores[w], v, sum.V)));
                }

                var o = (row * blocks + k.GroupY) * stride;
                k.If(dj < dim, () => part.Publish(o + dj, sum.V));
            }

            k.Barrier();
            var self = (row * blocks + k.GroupY) * stride;
            k.If(lane.Eq(0), () =>
            {
                part.Publish(self + dim, max);
                part.Publish(self + dim + 1, totals[k.Int(0)]);
            });

            // 5. The count of the row's finished blocks: the last workgroup merges them.
            k.DeviceBarrier();                                                 // this block's state available at device scope
            k.If(lane.Eq(0), () => counted[k.Int(0)] = count.AtomicAdd(row, k.UInt(1)));
            k.DeviceBarrier();                                                 // the count, and the states before it, seen by the workgroup
            k.If(counted[k.Int(0)].AsInt().Eq(blocks - 1), () =>
            {
                k.If(lane.Eq(0), () => count.Publish(row, k.Float(0f)));      // zero for the next dispatch
                for (int jj = 0; jj < dimsPerLane; jj++)
                {
                    var dj = lane + jj * lanes;
                    k.If(dj < dim, () =>
                    {
                        stack.Reset();
                        k.For(k.Int(0), blocks, 1, b =>
                        {
                            var at = (row * blocks + b) * stride;
                            stack.Push(b, [part.Visible(at + dim), part.Visible(at + dim + 1), part.Visible(at + dj)]);
                        });
                        var state = stack.Total([k.Float(0f), k.Float(0f), k.Float(0f)]);
                        y[row * dim + dj] = state[2] / state[1];
                    });
                }
            });

            k.Barrier();                                                      // workgroup memory is free for the next row
        });
        return k.Build();
    }
}
