// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Kernels for language models: rotary positions, embedding gathers, the key/value cache, the decoder mask, and attention
// over the cache for decoding. Positions are float values in device memory, read and truncated as the CPU; the gathers'
// indices are int32 (the device's index type, plan 37, T1).
internal static partial class VulkanKernels
{
    // Rotary embedding of x [rows = batch·steps·heads, dim] into y (already holding x): pair p of row r at step
    // t = r / heads % steps turns by cos/sin[positions[t], p] (sin · sign). Pairs (2p, 2p + 1) when interleaved ≠ 0,
    // else (p, p + half). One invocation per pair.
    internal static readonly VulkanKernelSpec RopeKernel = new("rope", () =>
        {
            var k = new KernelBuilder("rope", Block);
            var (x, y, cos, sin, positions) = (k.Buffer("x"), k.Buffer("y"), k.Buffer("cos"), k.Buffer("sin"), k.Buffer("positions"));
            var (rows, heads, steps, dim, half) = (k.PushInt("rows"), k.PushInt("heads"), k.PushInt("steps"), k.PushInt("dim"), k.PushInt("half"));
            var (interleaved, sign) = (k.PushInt("interleaved"), k.PushFloat("sign"));
            Grid(k, rows * half, idx =>
            {
                var (r, p) = (idx / half, idx % half);
                var position = positions[r / heads % steps].ToInt();
                var c = cos[position * half + p];
                var s = sin[position * half + p] * sign;
                var o = r * dim;
                var pairs = interleaved.Ne(0);
                var i = o + k.Select(pairs, 2 * p, p);
                var j = o + k.Select(pairs, 2 * p + 1, p + half);
                var (va, vb) = (x[i], x[j]);
                y[i] = k.Fma(va, c, -(vb * s));
                y[j] = k.Fma(vb, c, va * s);
            });
            return k.Build();
        });

    // y[i, :] = table[indices[i], :]; indices outside [0, vocabulary) are clamped into it (the CPU gives a zero row there,
    // which float32 ids keep: index_words before, gather_outside_zero after). The table's
    // binding holds rows [first, first + rows) (the whole table, or one window of a table larger than a binding:
    // VulkanBackend.LargeStorage.cs); outputs whose row is elsewhere are left to the other windows' dispatches.
    internal static readonly VulkanKernelSpec GatherKernel = new("gather", () =>
        {
            var k = new KernelBuilder("gather", Block);
            var (table, indices, y) = (k.Buffer("table"), k.Buffer("indices"), k.Buffer("y"));
            var (count, dim, vocabulary) = (k.PushInt("count"), k.PushInt("dim"), k.PushInt("vocabulary"));
            var (first, rows) = (k.PushInt("first"), k.PushInt("rows"));
            Grid(k, count * dim, i =>
            {
                var (row, d) = (i / dim, i % dim);
                var index = k.Clamp(indices.Int(row), k.Int(0), vocabulary - 1) - first;
                k.If((index >= 0) & (index < rows), () => y[i] = table[index * dim + d]);
            });
            return k.Build();
        });

    // float32 ids made int32 words for a kernel that reads index words (the gather, the penalties' history): each as the CPU
    // reads an index (CpuBackend.IndicesOf: truncated toward zero, NaN as -1), saturating at int32's ends, where a Copy would
    // round. A NaN is told by its bits (a driver may assume floats finite).
    internal static readonly VulkanKernelSpec IndexWordsKernel = new("index_words", () =>
        {
            var k = new KernelBuilder("index_words", Block);
            var (ids, words) = (k.Buffer("ids"), k.Buffer("words"));
            var count = k.PushInt("count");
            Grid(k, count, i =>
            {
                var id = ids[i];
                var nan = (id.AsUInt() & k.UInt(0x7FFFFFFFu)) > k.UInt(0x7F800000u);
                var held = k.Min(k.Max(id, k.Float(-2147483648f)), k.Float(2147483520f));   // the largest float below 2^31
                words[i] = k.Select(nan, k.Int(-1), held.ToInt()).AsFloat();
            });
            return k.Build();
        });

    // After a gather over float32 ids made int32 words (index_words): each row whose float id the CPU reads as outside the
    // table (NaN, -1 or below, the vocabulary or past it) made a zero row, as the CPU's gather gives it, where the gather over
    // its word clamped it into the table. A NaN is told by its bits (a driver may assume floats finite).
    internal static readonly VulkanKernelSpec GatherOutsideZeroKernel = new("gather_outside_zero", () =>
        {
            var k = new KernelBuilder("gather_outside_zero", Block);
            var (ids, words, y) = (k.Buffer("ids"), k.Buffer("words"), k.Buffer("y"));
            var (count, dim, vocabulary) = (k.PushInt("count"), k.PushInt("dim"), k.PushInt("vocabulary"));
            Grid(k, count * dim, i =>
            {
                var row = i / dim;
                var id = ids[row];
                var nan = (id.AsUInt() & k.UInt(0x7FFFFFFFu)) > k.UInt(0x7F800000u);
                var inside = !nan & (id > -1f) & (words.Int(row) < vocabulary);
                k.If(!inside, () => y[i] = k.Float(0f));
            });
            return k.Build();
        });

    // cache[h, position + t, :] = source[h, t, :] for [heads, steps, dim] → [heads, capacity, dim].
    internal static readonly VulkanKernelSpec KeyValueWriteKernel = new("key_value_write", () =>
        {
            var k = new KernelBuilder("key_value_write", Block);
            var (source, cache, position) = (k.Buffer("source"), k.Buffer("cache"), k.Buffer("position"));
            var (heads, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
            var start = position[k.Int(0)].ToInt();
            var block = steps * dim;
            Grid(k, heads * block, i =>
            {
                var h = i / block;
                cache[(h * capacity + start) * dim + i % block] = source[i];
            });
            return k.Build();
        });

    // mask[i, j] = j ≤ position + i ? 0 : -1e9 for a [rows, capacity] mask.
    internal static readonly VulkanKernelSpec DecoderMaskKernel = new("decoder_mask", () =>
        {
            var k = new KernelBuilder("decoder_mask", Block);
            var (position, mask) = (k.Buffer("position"), k.Buffer("mask"));
            var (rows, capacity) = (k.PushInt("rows"), k.PushInt("capacity"));
            var start = position[k.Int(0)].ToInt();
            Grid(k, rows * capacity, idx =>
            {
                var (i, j) = (idx / capacity, idx % capacity);
                mask[idx] = k.Select(j <= start + i, k.Float(0f), k.Float(-1e9f));
            });
            return k.Build();
        });

    internal static readonly VulkanKernelSpec AttentionDecodeKernel = new("attention_decode", () => Attention("attention_decode"));

    // attention_decode for rows of different lengths decoded together (Backend.AttentionRows): each row from its own
    // start, starts[(h / headsPerRow) · steps + t] (floats); a row that sees nothing (padding) gets zeros.
    internal static readonly VulkanKernelSpec AttentionRowsF32Kernel = new("attention_rows_f32", () => Attention("attention_rows_f32", rows: true));

    // Merges the splits of a split attention dispatch: part [rows, splits, dim + 2] holds each split's state (its
    // weighted values, then its max and total; total 0: no positions). y[row, d] = weighted values / total of the
    // splits merged in decoding attention's one order (AttentionMerge): the splits taken in bit-reversed order
    // through a PairwiseStack, which pairs them as the tree of the blocks' indices does; zeros for a row no split saw
    // (total 0: padding of attention_rows_*). One invocation per output.
    internal static readonly VulkanKernelSpec AttentionCombineKernel = new("attention_combine", () =>
        {
            var k = new KernelBuilder("attention_combine", Block);
            var (part, y) = (k.Buffer("part"), k.Buffer("y"));
            var (rows, splits, dim) = (k.PushInt("rows"), k.PushInt("splits"), k.PushInt("dim"));
            var stack = new PairwiseStack(k, 3, SplitStackEntries, (l, r) => AttentionMerge(k, l, r));
            var bits = k.FindMsb(k.Max(splits, k.Int(1)));
            Grid(k, rows * dim, i =>
            {
                var (row, d) = (i / dim, i % dim);
                var stride = dim + 2;
                stack.Reset();
                k.For(k.Int(0), splits, 1, j =>
                {
                    var s = BitReversed(k, j, bits);
                    var at = (row * splits + s) * stride;
                    stack.Push(j, [part[at + dim], part[at + dim + 1], part[at + d]]);
                });
                var state = stack.Total([k.Float(0f), k.Float(0f), k.Float(0f)]);
                y[i] = k.Select(state[1].Eq(k.Float(0f)), k.Float(0f), state[2] / state[1]);
            });
            return k.Build();
        });

    // The specs of this file, in the order the catalog lists them (VulkanKernels.All).
    private static VulkanKernelSpec[] DecodingKernels() => [RopeKernel, GatherKernel, IndexWordsKernel, GatherOutsideZeroKernel, KeyValueWriteKernel, DecoderMaskKernel, AttentionDecodeKernel, AttentionRowsF32Kernel, AttentionCombineKernel];

    /// <summary>Fewest positions a split of a split attention dispatch takes, per workgroup width (an eighth of a tile;
    /// shorter contexts use fewer splits).</summary>
    public static int AttentionMinChunk(int width) => width / 8;

    // `value`'s low `bits` bits in reverse order (0 for no bits).
    private static Val BitReversed(KernelBuilder k, Val value, Val bits) =>
        k.Select(bits.Eq(0), k.Int(0), k.BitReverse(value).AsUInt().ShiftRight((32 - bits).AsUInt()).AsInt());

    // Two attention states (max m, total t, weighted values a…) merged, the left one first: each rescaled to the larger
    // max, exp(m - max) · t and exp(m - max) · a added with the right one's product rounded on its own. A state with total
    // 0 (no positions) gives the other exactly; the max of an empty state is never read.
    private static Val[] AttentionMerge(KernelBuilder k, Val[] left, Val[] right)
    {
        var (m1, t1, m2, t2) = (left[0], left[1], right[0], right[1]);
        var m = k.Max(m1, m2);
        var (alpha1, alpha2) = (k.Exp(m1 - m), k.Exp(m2 - m));
        var (leftEmpty, rightEmpty) = (!(t1 > 0f), !(t2 > 0f));
        var result = new Val[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            var merged = i == 0 ? m : k.Fma(left[i], alpha1, k.MulRounded(right[i], alpha2));
            result[i] = k.Select(rightEmpty, left[i], k.Select(leftEmpty, right[i], merged));
        }

        return result;
    }

    // Attention over a key/value cache [heads, capacity, dim] for query rows q [heads, rowsPerHead, dim]: row i of head h
    // sees positions c = lo … count - 1, count = min(position[0] + i % rowsPerHead % steps, capacity - 1) + 1, lo =
    // max(count - window, 0) with a window (window > 0), else 0. Grid: x = query rows (a group takes rows x, x + groups,
    // …), y = splits (a power of two). With `rows` (attention_rows_*: rows of different lengths), lo is also at least the
    // row's own start, starts[(h / headsPerRow) · steps + t] for t = i % rowsPerHead % steps (a binding before the
    // position, a push constant after softcap), and a row that sees nothing (lo ≥ count: padding) gets zeros.
    //
    // In decoding attention's one order (VulkanKernels.Order.cs), whatever the width or the splits: the row's positions
    // in blocks of B = the head size rounded up to a power of two (block b: positions lo + b·B …, the last one shorter),
    // and per block its scores' max m (q · k_c · scale, each dot product a fused multiply-add per dimension in turn,
    // soft-capped when softcap > 0), the weights e_c = exp(score_c - m), their total t and the weighted values a[d] = Σ e_c · v_c[d], each in position order from +0. The blocks
    // merge (AttentionMerge) in the tree of their indices' bits from the lowest: split s takes the blocks b ≡ s (mod
    // splits); within it the workgroup's parts (P = W / B parts of B invocations, or one part of all W when B > W) take
    // the next bits, part p the blocks b = s + splits · (p + P · i); a part walks its i in bit-reversed order through a
    // PairwiseStack (one block per part a tile, the parts in step), then the parts merge in the same tree (part p with p
    // + P/2, …, through workgroup memory). Invocation (p, d) of a part scores the block's position d (and d + W, … when
    // B > W) and keeps its dimensions d (d + W, …); every invocation of a part keeps the part's max and total. The row
    // is written y = a / t with one split, else (a, m, t) to part[row, split] for attention_combine (t 0: no positions).
    //
    // Workgroup memory — every phase is separated by a barrier:
    //   query[max(256, W)] written at the start of a row (after the previous row's final barrier), read while scoring;
    //   scores[max(256, W)], weights: written by the invocation of a position, read after a barrier;
    //   scratch[W]: the tile's maxima (shuffles, then a tree within each part, a barrier a level), then the parts' merge
    //   with scores and weights (each level writes, then after a barrier reads, then a barrier);
    //   totals[W]: a block's total by its part's first invocation, read by the part after the tile's last barrier and
    //   written again only after the next tile's barriers.
    //
    // With `half` (attention_decode_h): the keys and values are a float16 cache's words (two values a word,
    // VulkanKernels.Half.cs), each widened in a register where a product takes it, in the same order as above. With
    // `form` (VulkanKernels.Stored.cs): a cache of stored rows, bfloat16 words widened as bfloat16's, or int8 rows (the
    // row's float32 scale, then its codes four a word) whose codes are sign-extended in registers: a key's score its scale
    // times the dot of its codes, a value's weight times its scale (its codes then added as they are). With a scale a
    // group of G values (`scales`: rows of dim / G + dim / 4 words, the scales first), each group's dot scaled once by the
    // key's scale of the group, and each value's code by its own group's scale (the weights then as they are).
    private static SpirvKernel Attention(string name, bool rows = false, bool half = false, Idrak.Gpu.Cuda.PtxKernels.StoredRead form = Idrak.Gpu.Cuda.PtxKernels.StoredRead.Half16,
        Idrak.Gpu.Cuda.PtxKernels.CodeScales scales = default)
    {
        bool codes = half && form == Idrak.Gpu.Cuda.PtxKernels.StoredRead.Codes8, brain = half && form == Idrak.Gpu.Cuda.PtxKernels.StoredRead.Brain16;
        bool grouped = codes && scales != Idrak.Gpu.Cuda.PtxKernels.CodeScales.Row;
        int g = grouped ? scales.Group : 0, groupBits = grouped ? System.Numerics.BitOperations.Log2((uint)g) : 0;
        int lanes = Block, dimsPerLane = Math.Max(1, AttentionMaxDim / lanes), widthBits = System.Numerics.BitOperations.Log2((uint)lanes);
        int staged = dimsPerLane * lanes;

        // Loads a key row's words and a block's values take before their first use (Unrolled): 64 at a width of 256 or
        // narrower, fewer at wider ones (a register a load, the width's invocations sharing the registers), at least 4.
        // Each round waits for memory once (4 a round: 16 rounds a float16 key row of 128, the decoding pass latency-bound);
        // the order of every sum is the same at any count.
        int rounds = Math.Clamp(16384 / lanes, 4, 64);
        var k = new KernelBuilder(name, lanes);
        var (q, keys, values) = (k.Buffer("q"), k.Buffer("keys"), k.Buffer("values"));
        var starts = rows ? k.Buffer("starts") : null;
        var (position, y) = (k.Buffer("position"), k.Buffer("y"));
        var (heads, rowsPerHead, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("rowsPerHead"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var (scale, _) = (k.PushFloat("scale"), k.PushInt("dimShift"));
        var (window, softcap) = (k.PushInt("window"), k.PushFloat("softcap"));
        Val? headsPerRow = rows ? k.PushInt("headsPerRow") : null;
        var query = k.Shared("query", staged);
        var scores = k.Shared("scores", staged);
        var weights = k.Shared("weights", staged);
        var exps = weights;
        var scaled = codes && !grouped ? k.Shared("scaled", staged) : weights;   // int8 rows of a scale a row: each weight times its value's scale
        var scratch = k.Shared("scratch", lanes);
        var totals = k.Shared("totals", lanes);
        var lane = k.LocalX;
        var start = position[k.Int(0)].ToInt();
        var splits = k.GroupsY;
        var splitBits = k.FindMsb(k.Max(splits, k.Int(1)));
        var codesAt = grouped ? dim.ShiftRight(k.Int(groupBits)) : k.Int(1);   // an int8 row's first word of codes (after its scales)
        var words = !half ? dim : codes ? codesAt + dim / 4 : dim / 2;

        // Blocks of B = 2^blockBits positions; parts of 2^laneBits invocations.
        var blockBits = k.Select(dim > 1, k.FindMsb(dim - 1) + 1, k.Int(0));
        var laneBits = k.Min(blockBits, k.Int(widthBits));
        var block = k.Int(1).ShiftLeft(blockBits);
        var partLanes = k.Int(1).ShiftLeft(laneBits);
        var partBits = widthBits - laneBits;
        var parts = k.Int(1).ShiftLeft(partBits);
        var part = lane.ShiftRight(laneBits);
        var d = lane & (partLanes - 1);
        var perLane = block.ShiftRight(laneBits);                            // positions an invocation scores per block

        // Dimension dd of cached row `slot` (= head · capacity + position) of a cache (a float16 cache: its half of the word).
        Val At(Buf cache, Val slot, Val dd) =>
            grouped ? k.BitFieldSExtract(cache.Int(slot * words + codesAt + dd.ShiftRight(k.Int(2))), (dd & 3).ShiftLeft(k.Int(3)), k.Int(8)).ToFloat()
                * cache.UInt(slot * words + dd.ShiftRight(k.Int(groupBits))).AsFloat()
            : codes ? k.BitFieldSExtract(cache.Int(slot * words + 1 + dd.ShiftRight(k.Int(2))), (dd & 3).ShiftLeft(k.Int(3)), k.Int(8)).ToFloat()
            : brain ? BrainOf(k, cache.UInt(slot * words + dd.ShiftRight(k.Int(1))), dd & 1)
            : half ? k.HalfOf(cache.UInt(slot * words + dd.ShiftRight(k.Int(1))), dd & 1) : cache[slot * dim + dd];

        // q · k_slot · scale, a word of the key row at a time (four words per step, loaded before they are used), each
        // term a fused multiply-add in turn (a float16 cache's word: its two dimensions in turn).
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

            void Brains(Val w, Val bits)
            {
                var word = bits.AsUInt();
                var d0 = w * 2;
                dot.V = k.Fma(query[d0], (word << 16).AsFloat(), dot.V);
                dot.V = k.Fma(query[d0 + 1], (word >> 16 << 16).AsFloat(), dot.V);
            }

            void Codes(Val w, Val bits)
            {
                var d0 = w * 4;
                for (int b = 0; b < 4; b++)
                {
                    dot.V = k.Fma(query[d0 + b], k.BitFieldSExtract(bits, 8 * b, 8).ToFloat(), dot.V);
                }
            }

            if (grouped)
            {
                // The codes' words after the row's scales, each group's dot scaled once by its key scale.
                var part = k.Local(0f);
                int perGroup = g / 4, perGroupBits = System.Numerics.BitOperations.Log2((uint)perGroup);
                Unrolled(k, dim / 4, rounds, w => keys.Int(rowStart + codesAt + w), (w, bits) =>
                {
                    var d0 = w * 4;
                    for (int b = 0; b < 4; b++)
                    {
                        part.V = k.Fma(query[d0 + b], k.BitFieldSExtract(bits, 8 * b, 8).ToFloat(), part.V);
                    }

                    k.If(((w + 1) & (perGroup - 1)).Eq(k.Int(0)), () =>
                    {
                        dot.V = k.Fma(part.V, keys.UInt(rowStart + w.ShiftRight(k.Int(perGroupBits))).AsFloat(), dot.V);
                        part.V = k.Float(0f);
                    });
                });
                return Capped(k, dot.V * scale, softcap);
            }

            if (codes)
            {
                // The codes' words after the row's scale, then the scale once.
                Unrolled(k, words - 1, rounds, w => keys.Int(rowStart + 1 + w), Codes);
                return Capped(k, dot.V * keys.UInt(rowStart).AsFloat() * scale, softcap);
            }

            Unrolled(k, words, rounds, w => keys.Int(rowStart + w), brain ? Brains : half ? Pair : Word);
            return Capped(k, dot.V * scale, softcap);
        }

        var acc = Enumerable.Range(0, dimsPerLane).Select(_ => k.Local(0f)).ToArray();
        var (blockMax, blockTotal) = (k.Local(0f), k.Local(0f));
        var stack = new PairwiseStack(k, 2 + dimsPerLane, 17, (l, r) => AttentionMerge(k, l, r));   // a part walks at most 2^16 blocks

        EachRow(k, heads * rowsPerHead, row =>
        {
            var h = row / rowsPerHead;
            var t = row % rowsPerHead % steps;
            var count = k.Min(start + t, capacity - 1) + 1;
            var lo = WindowStart(k, count, window);
            if (starts is not null)
            {
                lo = k.Min(k.Max(lo, starts[h / headsPerRow!.Value * steps + t].ToInt()), count);   // at count: no blocks (padding)
            }

            var first = h * capacity;
            var blocks = (count - lo + block - 1).ShiftRight(blockBits);
            var treeBits = k.Select(blocks > 1, k.FindMsb(blocks - 1) + 1, k.Int(0));
            var walkBits = k.Max(k.Int(0), treeBits - splitBits - partBits);  // a part's blocks: 2^walkBits in bit-reversed order
            for (int j = 0; j < dimsPerLane; j++)
            {
                var at = lane + j * lanes;
                query[at] = k.Float(0f);
                k.If(at < dim, () => query[at] = q[row * dim + at]);
            }

            stack.Reset();
            k.Barrier();
            k.For(k.Int(0), k.Int(1).ShiftLeft(walkBits), 1, j =>
            {
                var b = k.GroupY + (part + BitReversed(k, j, walkBits).ShiftLeft(partBits)).ShiftLeft(splitBits);
                var begin = lo + b.ShiftLeft(blockBits);
                var end = k.Min(count, begin + block);
                var used = k.Max(k.Int(0), end - begin);                     // the block's positions (0: past the row's)

                // 1. Scores of the block's positions, this invocation's largest.
                var mine = k.Local(float.MinValue);
                for (int u = 0; u < dimsPerLane; u++)
                {
                    var offset = d + u * lanes;
                    k.If((k.Int(u) < perLane) & (offset < used), () =>
                    {
                        var score = Score(first + begin + offset);
                        scores[part.ShiftLeft(blockBits) + offset] = score;
                        mine.V = k.Max(mine.V, score);
                    });
                }

                // 2. The block's max (any order gives its bits): xor shuffles within the part's subgroups, then the rest of
                // the part through workgroup memory.
                int butterfly = Math.Min(k.Butterfly, lanes);
                for (int stride = 1; stride < butterfly; stride *= 2)
                {
                    uint s = (uint)stride;
                    k.If(k.Int(stride) < partLanes, () => mine.V = k.Max(mine.V, k.SubgroupShuffleXor(mine.V, s)));
                }

                scratch[lane] = mine.V;
                k.Barrier();
                for (int stride = Math.Max(butterfly, 1); stride < lanes; stride *= 2)
                {
                    int s = stride;
                    k.If(k.Int(s) < partLanes, () =>
                    {
                        k.If((d & (2 * s - 1)).Eq(0), () => scratch[lane] = k.Max(scratch[lane], scratch[lane + s]));
                        k.Barrier();
                    });
                }

                blockMax.V = scratch[part.ShiftLeft(laneBits)];

                // 3. The weights.
                for (int u = 0; u < dimsPerLane; u++)
                {
                    var offset = d + u * lanes;
                    k.If((k.Int(u) < perLane) & (offset < used), () =>
                    {
                        var at = part.ShiftLeft(blockBits) + offset;
                        var e = k.Exp(scores[at] - blockMax.V);
                        exps[at] = e;
                        if (codes && !grouped)
                        {
                            scaled[at] = e * values.UInt((first + begin + offset) * words).AsFloat();   // the value's scale, in its weight
                        }
                    });
                }

                k.Barrier();

                // 4. The block's weighted values, position by position from +0, and its total (by the part's first
                // invocation along its first dimension, given to the part through workgroup memory).
                var row0 = part.ShiftLeft(blockBits);
                var leader = d.Eq(0);
                for (int jj = 0; jj < dimsPerLane; jj++)
                {
                    var (sum, dj) = (k.Local(0f), d + jj * lanes);
                    if (jj == 0)
                    {
                        var tally = k.Local(0f);
                        k.If(leader, () => Unrolled(k, used, rounds, w => At(values, first + begin + w, dj), (w, v) =>
                        {
                            sum.V = k.Fma(scaled[row0 + w], v, sum.V);
                            tally.V = k.AddRounded(tally.V, exps[row0 + w]);
                        }), () => k.If(dj < dim, () => Unrolled(k, used, rounds, w => At(values, first + begin + w, dj),
                            (w, v) => sum.V = k.Fma(scaled[row0 + w], v, sum.V))));
                        k.If(leader, () => totals[part] = tally.V);
                    }
                    else
                    {
                        k.If(dj < dim, () => Unrolled(k, used, rounds, w => At(values, first + begin + w, dj),
                            (w, v) => sum.V = k.Fma(scaled[row0 + w], v, sum.V)));
                    }

                    acc[jj].V = sum.V;
                }

                k.Barrier();                                                  // scores, weights and totals read after this
                blockTotal.V = totals[part];
                stack.Push(j, [blockMax.V, blockTotal.V, .. acc.Select(a => a.V)]);
            });

            var state = stack.Total([k.Float(0f), k.Float(0f), .. Enumerable.Repeat(k.Float(0f), dimsPerLane)]);

            // 5. The parts merged: part p with p + P/2, …, each level read, then written, through workgroup memory (maxima
            // in scratch, totals in weights, weighted values in scores).
            var merged = state.Select(v => k.Local(v)).ToArray();
            for (int stride = lanes / 2; stride > 0; stride /= 2)
            {
                int s = stride;
                var active = k.Int(s) < parts;
                k.If(active, () =>
                {
                    k.If(d.Eq(0), () =>
                    {
                        scratch[part] = merged[0].V;
                        weights[part] = merged[1].V;
                    });
                    for (int jj = 0; jj < dimsPerLane; jj++)
                    {
                        scores[lane + jj * lanes] = merged[2 + jj].V;
                    }
                });
                k.Barrier();
                var other = Enumerable.Range(0, 2 + dimsPerLane).Select(_ => k.Local(0f)).ToArray();
                var taking = active & (part < s);
                k.If(taking, () =>
                {
                    var partner = part + s;
                    other[0].V = scratch[partner];
                    other[1].V = weights[partner];
                    for (int jj = 0; jj < dimsPerLane; jj++)
                    {
                        other[2 + jj].V = scores[partner.ShiftLeft(laneBits) + d + jj * lanes];
                    }

                    var result = AttentionMerge(k, [.. merged.Select(v => v.V)], [.. other.Select(v => v.V)]);
                    for (int c = 0; c < merged.Length; c++)
                    {
                        merged[c].V = result[c];
                    }
                });
                k.Barrier();
            }

            // 6. The row (part 0 holds it).
            var (max, total) = (merged[0].V, merged[1].V);
            for (int jj = 0; jj < dimsPerLane; jj++)
            {
                var dj = d + jj * lanes;
                var value = merged[2 + jj].V;
                Val Single() => rows ? k.Select(total.Eq(k.Float(0f)), k.Float(0f), value / total) : value / total;   // padding: zeros
                k.If(part.Eq(0) & (dj < dim), () => k.If(splits.Eq(1), () => y[row * dim + dj] = Single(), () =>
                {
                    var at = (row * splits + k.GroupY) * (dim + 2);
                    y[at + dj] = value;
                    k.If(dj.Eq(0), () =>
                    {
                        y[at + dim] = max;
                        y[at + dim + 1] = total;
                    });
                }));
            }

            k.Barrier();                                                      // workgroup memory is free for the next row
        });
        return k.Build();
    }

    // The first position a query whose causal limit is `end` (exclusive) sees: end - window, at least 0, with a window
    // (window > 0); else 0 (see AttentionVariant).
    private static Val WindowStart(KernelBuilder k, Val end, Val window) => k.Select(window > 0, k.Max(end - window, k.Int(0)), k.Int(0));

    // A scaled score soft-capped when cap > 0, cap · tanh(score / cap); else the score itself.
    private static Val Capped(KernelBuilder k, Val score, Val cap) => k.Select(cap > 0f, Tanh(k, score / cap) * cap, score);

    // The derivative of Capped given its result: 1 - (capped / cap)² when cap > 0, else 1.
    private static Val CapSlope(KernelBuilder k, Val capped, Val cap)
    {
        var ratio = capped / cap;
        return k.Select(cap > 0f, 1f - ratio * ratio, k.Float(1f));
    }

    // for (i = 0; i < count; i++) use(i, load(i)), `unroll` at a time with their loads first, then the rest one by one.

    private static void Unrolled(KernelBuilder k, Val count, int unroll, Func<Val, Val> load, Action<Val, Val> use)
    {
        var i = k.Local(k.Int(0));
        k.While(() => i.V + (unroll - 1) < count, () =>
        {
            var at = i.V;
            var loaded = new Val[unroll];
            for (int u = 0; u < unroll; u++)
            {
                loaded[u] = load(at + u);
            }

            for (int u = 0; u < unroll; u++)
            {
                use(at + u, loaded[u]);
            }

            i.V = at + unroll;
        });
        k.While(() => i.V < count, () =>
        {
            var at = i.V;
            use(at, load(at));
            i.V = at + 1;
        });
    }
}
