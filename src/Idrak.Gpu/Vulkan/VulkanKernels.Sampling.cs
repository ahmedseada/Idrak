// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Kernels for decoding steps without host round trips: the sampler (see Backend.SampleRows), repetition penalties, the
// token history, and the queries' and keys' RMS normalization with rotary positions. They mirror the CPU's passes, so the
// same seed draws the same tokens (up to rounding in sums of weights, which only matters at an exact tie of the draw).
internal static partial class VulkanKernels
{
    /// <summary>Scores of one row a <c>topk_candidates</c> workgroup takes (its slice, held in workgroup memory).</summary>
    public const int SliceLength = 2048;

    /// <summary>
    /// Least room for candidates a <c>topk_candidates</c> workgroup has: it keeps up to C = max(k, this) tokens of its slice
    /// (with more, from ties at its cut-off, it keeps the tokens of fewer of its distinct scores), and C is each (row,
    /// slice) pair's stride in the candidate buffers.
    /// </summary>
    public const int MinSliceCandidates = 64;

    /// <summary>
    /// Candidates of a row the two-stage sampler holds in workgroup memory once the cut-offs are known (every token they
    /// keep): a row with more (ties at the cut-off) is sampled whole.
    /// </summary>
    public const int KeptCandidates = 512;

    /// <summary>
    /// Most distinct scores a <c>topk_candidates</c> workgroup of this width finds in its slice: the largest top-k the two
    /// stages take, each slice to its full depth (a larger one takes the pre-filter). It is the workgroup memory
    /// <see cref="SharedBytesBound"/> leaves at the width (the budget every kernel keeps to, which the device's width fits in
    /// its workgroup memory) beside the slice and the kernel's two arrays of the width, at most <see cref="KeptCandidates"/>
    /// (a row keeps at least k tokens).
    /// </summary>
    public static int SliceDepth(int width) => Math.Min(KeptCandidates, SharedBytesBound(width) / 4 - SliceLength - 2 * width);

    /// <summary>
    /// Words of the summary <c>topk_candidates</c> writes for each (row, slice) pair: how many candidates it keeps, its
    /// largest score, the highest score it left out, its last distinct score found (the cut-off) and, when asked, the sum
    /// of e^(s - largest) over its finite scores.
    /// </summary>
    public const int PairWords = 5;

    /// <summary>Largest vocabulary the narrow sampler and penalties (one invocation per row, no barriers) are meant for.</summary>
    public const int NarrowVocabulary = 256;

    /// <summary>
    /// Largest vocabulary the sampler kernels take (2^24): token ids go between invocations through float workgroup memory
    /// as float values, exact up to it, never as a float's bits (an id's bits are a denormal and -1's a NaN, which a driver
    /// may flush or change: drawn tokens came back wrong or none at one workgroup width). A larger one samples on the host.
    /// </summary>
    public const int MaxSampledVocabulary = 1 << 24;

    // The statistics stored per sampled token (Backend.SampleRows).
    private const int StatsPerToken = 13;

    // history[r, length % capacity] = ids[r] (length read from device memory, not advanced). One invocation per row.
    internal static readonly VulkanKernelSpec HistoryPushKernel = new("history_push", () =>
        {
            var k = new KernelBuilder("history_push", Block);
            var (ids, history, length) = (k.Buffer("ids"), k.Buffer("history"), k.Buffer("length"));
            var (rows, capacity) = (k.PushInt("rows"), k.PushInt("capacity"));
            var at = (length[k.Int(0)].ToUInt() % capacity.ToUInt()).ToInt();
            Grid(k, rows, r => history[r * capacity + at] = ids[r]);
            return k.Build();
        });

    // Penalties and the sampler: a workgroup per row, or one invocation per row ("_narrow") for small vocabularies.
    internal static readonly VulkanKernelSpec PenalizeRowsKernel = new("penalize_rows", () => Penalize("penalize_rows", false));

    internal static readonly VulkanKernelSpec SampleRowsKernel = new("sample_rows", () => Sampler("sample_rows", candidates: false, false));

    internal static readonly VulkanKernelSpec PenalizeRowsNarrowKernel = new("penalize_rows_narrow", () => Penalize("penalize_rows_narrow", true));

    internal static readonly VulkanKernelSpec SampleRowsNarrowKernel = new("sample_rows_narrow", () => Sampler("sample_rows_narrow", candidates: false, true));

    // The sampler for top-k over the candidates topk_candidates kept (see Sampler): in the least room a pair has, or
    // ("_deep") top-k past it to each slice's full depth, in room for k a pair; and the whole-row sampler of the rows
    // it flags (flags[r] > 0), at the device's width.
    internal static readonly VulkanKernelSpec SampleRowsCandidatesKernel = new("sample_rows_candidates", () => Sampler("sample_rows_candidates", candidates: true, narrow: false));

    internal static readonly VulkanKernelSpec SampleRowsCandidatesDeepKernel = new("sample_rows_candidates_deep", () => Sampler("sample_rows_candidates_deep", candidates: true, narrow: false, deep: true));

    internal static readonly VulkanKernelSpec SampleRowsFlaggedKernel = new("sample_rows_flagged", () => Sampler("sample_rows_flagged", candidates: false, narrow: false, flagged: true));

    // Stage one of top-k sampling over a large vocabulary: one workgroup per (row, slice) pair g = r·blocks + b (pairs
    // looped with a stride of the group count) takes scores [b·SliceLength, …) of row r, scaled by invT (NaN as -inf,
    // which no cut-off keeps), into workgroup memory and finds the slice's topK largest distinct scores d0 > d1 > …
    // (topK at most SliceDepth at this width, `cuts` holding them): pass 0 takes the largest (+∞ too), pass t the
    // largest below pass t - 1's (workgroup reductions, as the sampler's own top-k), -inf once the slice has no more;
    // they go to slots[g·C + t], C (`capacity`, max(topK, MinSliceCandidates)) the room of each pair. It keeps every
    // token at or above the last, d(k-1), in token order: its score and its id (an int32) in values/tokens[g·C + i].
    // When more than C are (ties), it keeps the tokens at or above the lowest dt whose tokens fit (found by bisection
    // over t: the count only grows as t does) and leaves out the ones below it, the highest of them being d(t+1); when
    // not even d0's fit, none. Its summary, info[PairWords·g + …]: how many it keeps, d0, the highest score left out
    // (-inf: none; +∞: every one), d(k-1), and with `sums` the sum of e^(s - d0) over its finite scores (top-p
    // without top-k, k then the pre-filter's depth: the row's total). The row's k-th largest distinct score is at
    // or above every slice's d(k-1), so every token top-k keeps is among the candidates, unless one left out is that
    // high: the sampler then reads the row whole. Each invocation takes a run of the slice's scores in order, its
    // first place from the runs' counts before it.
    internal static readonly VulkanKernelSpec TopkCandidatesKernel = new("topk_candidates", () =>
        {
            var k = new KernelBuilder("topk_candidates", Block);
            var (logits, values, tokens, slots, info) = (k.Buffer("logits"), k.Buffer("values"), k.Buffer("tokens"), k.Buffer("slots"), k.Buffer("info"));
            var flags = k.Buffer("flags");
            var (vocabulary, rowStride, rowOffset, invT, topK, blocks, rows) = (k.PushInt("vocabulary"), k.PushInt("rowStride"),
                k.PushInt("rowOffset"), k.PushFloat("invT"), k.PushInt("topK"), k.PushInt("blocks"), k.PushInt("rows"));
            var (sums, capacity) = (k.PushInt("sums"), k.PushInt("capacity"));

            // The whole-row sampler's dispatch (flags[rows …], uint32 x, y, z): none until a row is read whole.
            k.If(k.GlobalX.Eq(0), () =>
            {
                flags[rows] = k.Int(0);
                flags[rows + 1] = k.Int(1);
                flags[rows + 2] = k.Int(1);
            });
            var slice = k.Shared("slice", SliceLength);
            var scratch = k.Shared("scratch", Block);
            var places = k.Shared("places", Block);
            var cuts = k.Shared("cuts", SliceDepth(Block));
            var room = capacity.ToFloat();                               // a count, exact as a float
            int run = SliceLength / Block;
            var lane = k.LocalX;
            k.For(k.GroupX, rows * blocks, g =>
            {
                var (r, b) = (g / blocks, g % blocks);
                var first = b * SliceLength;
                var length = k.Min(vocabulary - first, k.Int(SliceLength));
                var source = r * rowStride + rowOffset + first;
                var o = g * capacity;
                k.For(lane, k.Int(SliceLength), Block, i =>
                {
                    var v = k.Local(float.NegativeInfinity);
                    k.If(i < length, () =>
                    {
                        var s = logits[source + i] * invT;
                        v.V = k.Select(s.IsNan(), k.Float(float.NegativeInfinity), s);
                    });
                    slice[i] = v.V;
                });
                k.Barrier();
                var largest = k.Local(float.NegativeInfinity);
                k.For(lane, k.Int(SliceLength), Block, i => largest.V = k.Max(largest.V, slice[i]));
                var top = k.ReduceMax(scratch, largest.V);
                var sliceSum = k.Local(0f);
                k.If(sums.Ne(0), () =>
                {
                    var mass = k.Local(-0f);
                    k.For(lane, k.Int(SliceLength), Block, i =>
                    {
                        var v = slice[i];
                        mass.V = k.AddRounded(mass.V, k.Select(v > float.NegativeInfinity, k.Exp(v - top), k.Float(-0f)));
                    });
                    sliceSum.V = k.ReduceSum(scratch, mass.V);
                });
                var cut = k.Local(top);
                k.For(k.Int(0), topK, 1, t =>
                {
                    k.If(t > 0, () =>
                    {
                        var below = k.Local(float.NegativeInfinity);
                        k.For(lane, k.Int(SliceLength), Block, i =>
                        {
                            var v = slice[i];
                            below.V = k.Select((v < cut.V) & (v > below.V), v, below.V);
                        });
                        cut.V = k.ReduceMax(scratch, below.V);
                    });
                    k.If(lane.Eq(0), () =>
                    {
                        cuts[t] = cut.V;
                        slots[o + t] = cut.V;
                    });
                });

                // The tokens kept: at or above `keep` (none when not `storing`), counted in each invocation's run.
                var keep = k.Local(cut.V);
                var storing = k.Local(k.Bool(true));
                var omitted = k.Local(float.NegativeInfinity);
                Val Keeps(Val v) => storing.V & (v >= keep.V) & (v > float.NegativeInfinity);
                Val Own(Func<Val, Val> kept)
                {
                    var own = k.Local(0f);
                    for (int q = 0; q < run; q++)
                    {
                        own.V = own.V + k.Select(kept(slice[lane * run + q]), k.Float(1f), k.Float(0f));
                    }

                    return own.V;
                }

                var (before, total) = ScanCounts(k, places, Own(Keeps));
                var (start, count) = (k.Local(before), k.Local(total));
                k.If(total > room, () =>
                {
                    // Too many (ties): t* the last t whose tokens at or above dt fit (lo; -1: none), d(t*+1) the highest
                    // left out (hi).
                    var (lo, hi) = (k.Local(-1), k.Local(topK - 1));
                    k.While(() => hi.V - lo.V > 1, () =>
                    {
                        var mid = (lo.V + hi.V) / 2;
                        var level = cuts[mid];
                        var fits = k.ReduceSum(scratch, Own(v => (v >= level) & (v > float.NegativeInfinity))) <= room;
                        lo.V = k.Select(fits, mid, lo.V);
                        hi.V = k.Select(fits, hi.V, mid);
                    });
                    storing.V = lo.V >= 0;
                    keep.V = cuts[k.Max(lo.V, k.Int(0))];
                    omitted.V = k.Select(storing.V, cuts[hi.V], k.Float(float.PositiveInfinity));
                    var (kept, all) = ScanCounts(k, places, Own(Keeps));
                    start.V = kept;
                    count.V = all;
                });

                var at = k.Local(start.V.ToInt());
                for (int q = 0; q < run; q++)
                {
                    var i = lane * run + q;
                    var v = slice[i];
                    k.If(Keeps(v), () =>
                    {
                        values[o + at.V] = v;
                        tokens[o + at.V] = first + i;                    // an int32 token id
                        at.V = at.V + 1;
                    });
                }

                k.If(lane.Eq(0), () =>
                {
                    info[PairWords * g] = count.V;
                    info[PairWords * g + 1] = top;
                    info[PairWords * g + 2] = omitted.V;
                    info[PairWords * g + 3] = cut.V;
                    info[PairWords * g + 4] = sliceSum.V;
                });
                k.Barrier();                                             // the slice is read before the next pair overwrites it
            }, k.GroupsX);
            return k.Build();
        });

    internal static readonly VulkanKernelSpec RmsNormRopeKernel = new("rms_norm_rope", () => NormRope("rms_norm_rope", pair: false, false));

    internal static readonly VulkanKernelSpec RmsNormRopePairKernel = new("rms_norm_rope_pair", () => NormRope("rms_norm_rope_pair", pair: true, false));

    internal static readonly VulkanKernelSpec RmsNormRopeNarrowKernel = new("rms_norm_rope_narrow", () => NormRope("rms_norm_rope_narrow", pair: false, true));

    internal static readonly VulkanKernelSpec RmsNormRopePairNarrowKernel = new("rms_norm_rope_pair_narrow", () => NormRope("rms_norm_rope_pair_narrow", pair: true, true));

    // The specs of this file, in the order the catalog lists them (VulkanKernels.All).
    private static VulkanKernelSpec[] SamplingKernels() => [HistoryPushKernel, PenalizeRowsKernel, SampleRowsKernel, PenalizeRowsNarrowKernel, SampleRowsNarrowKernel, SampleRowsCandidatesKernel, SampleRowsCandidatesDeepKernel, SampleRowsFlaggedKernel, TopkCandidatesKernel, RmsNormRopeKernel, RmsNormRopePairKernel, RmsNormRopeNarrowKernel, RmsNormRopePairNarrowKernel];

    // Repetition penalties: the row's logits are copied to work[r, :]; then history entries k (newest first) of the window
    // n = min(length, window) are taken in turn and, at the token's most recent occurrence, penalized once with the token's
    // count in the window (as CpuBackend.PenalizeRows).
    private static SpirvKernel Penalize(string name, bool narrow)
    {
        var k = new KernelBuilder(name, Block);
        var (logits, work, history, length) = (k.Buffer("logits"), k.Buffer("work"), k.Buffer("history"), k.Buffer("length"));
        var (rows, vocabulary, rowStride, rowOffset) = (k.PushInt("rows"), k.PushInt("vocabulary"), k.PushInt("rowStride"), k.PushInt("rowOffset"));
        var (capacity, window) = (k.PushInt("capacity"), k.PushInt("window"));
        var (repeat, presence, frequency) = (k.PushFloat("repeat"), k.PushFloat("presence"), k.PushFloat("frequency"));
        var len = length[k.Int(0)].ToUInt();
        var n = k.Min(len, window.ToUInt()).ToInt();
        var cap = capacity.ToUInt();
        var w = new RowWork(k, narrow);
        w.Each(rows, r =>
        {
            var source = r * rowStride + rowOffset;
            var o = r * vocabulary;
            w.Columns(vocabulary, j => work[o + j] = logits[source + j]);
            if (!narrow)
            {
                k.BufferBarrier();                                       // the copy lands before any penalty overwrites it
            }

            // History entry q (0 = newest) of row r.
            Val Entry(Val q) => history.Int(r * capacity + ((len - 1 - q.ToUInt()) % cap).ToInt());   // int32 token ids (plan 37, T1)

            w.Columns(n, q0 =>
            {
                var id = Entry(q0);
                var count = k.Local(0);
                var seen = k.Local(k.Bool(false));
                k.For(k.Int(0), n, 1, q =>
                {
                    k.If(Entry(q).Eq(id), () =>
                    {
                        count.V = count.V + 1;
                        seen.V = seen.V | (q < q0);
                    });
                });
                k.If(!seen.V & (id >= 0) & (id < vocabulary), () =>
                {
                    var x = logits[source + id];
                    var penalized = k.Select(x > 0f, x / repeat, x * repeat);
                    work[o + id] = penalized - presence - frequency * count.V.ToFloat();
                });
            });
            if (!narrow)
            {
                k.BufferBarrier();                                       // before the next row reuses no memory, but keeps passes apart
            }
        });
        return k.Build();
    }

    // u in [0, 1) from (seed, step, row): the counter-based stream (CounterRandom.Uniform).
    private static Val Uniform(KernelBuilder k, Val seed, Val step, Val row)
    {
        var h = k.Local(seed ^ (step * k.UInt(0x9E3779B9u)) ^ (row.ToUInt() * k.UInt(0x85EBCA6Bu)));
        h.V = h.V ^ (h.V >> 16);
        h.V = h.V * k.UInt(0x85EBCA6Bu);
        h.V = h.V ^ (h.V >> 13);
        h.V = h.V * k.UInt(0xC2B2AE35u);
        h.V = h.V ^ (h.V >> 16);
        return (h.V >> 8).ToFloat() * (1f / 16777216f);
    }

    // The sampler (Backend.SampleRows; CpuBackend.SampleRows pass by pass): 1. max of the scaled scores s = logit · invT;
    // 2. top-k: the k-th largest distinct score, by k passes each taking the largest score below the last one; 3. min-p: at
    // least max + ln(minP); 4. top-p: the highest cut-off keeping topP of the mass, by 24 bisection steps; 5. the draw at
    // u · Σ e^(s - max) over the kept scores (u from the counter-based stream); 6. entropy and the five most likely tokens
    // in one pass. A workgroup per row: the draw sums contiguous chunks (one per invocation), every invocation adds them up
    // in order to the chunk where the running total passes the target (the same answer in every lane, nothing handed
    // between them) and that chunk's invocation finds the token; each invocation keeps its own
    // five most likely tokens, merged by five arg-max reductions. Narrow: one invocation per row does every pass in token
    // order, as the CPU. With the candidates topk_candidates kept (`candidates`), every pass reads them instead of the row
    // (CandidateRow); a row they do not settle is flagged (flags[r]), and `flagged` (sample_rows_flagged, dispatched
    // indirectly over the workgroups the candidate sampler wrote: none when no row is flagged) reads those rows whole at
    // the device's width, the candidate sampler's own being narrow. The candidates of each (row, slice) pair are
    // MinSliceCandidates apart (top-k up to it, past SliceDepth and 0: the pre-filter), or `deep` (top-k past it to each
    // slice's full depth) `capacity` apart: the fixed stride measured faster in the passes over the slices' lists than
    // `capacity` for the former, and KeptCandidates as a fixed stride for the latter measured slower than `capacity`.
    private static SpirvKernel Sampler(string name, bool candidates, bool narrow, bool flagged = false, bool deep = false)
    {
        var k = new KernelBuilder(name, Block);
        var (logits, ids, stats, step) = (k.Buffer("logits"), k.Buffer("ids"), k.Buffer("stats"), k.Buffer("step"));
        var (keptValues, keptTokens, slots, info) = candidates
            ? (k.Buffer("values"), k.Buffer("tokens"), k.Buffer("slots"), k.Buffer("info")) : (null, null, null, null);
        var flags = candidates || flagged ? k.Buffer("flags") : null;
        var (vocabulary, rowStride, rowOffset, rows) = (k.PushInt("vocabulary"), k.PushInt("rowStride"), k.PushInt("rowOffset"), k.PushInt("rows"));
        var (invT, topK, topP, minP, logMinP) = (k.PushFloat("invT"), k.PushInt("topK"), k.PushFloat("topP"), k.PushFloat("minP"), k.PushFloat("logMinP"));
        var (seed, blocks, capacity) = (k.PushUInt("seed"), k.PushInt("blocks"), k.PushInt("capacity"));
        var stepNumber = step[k.Int(0)].ToUInt();
        var w = new RowWork(k, narrow);
        var (values, indices, parts, shared) = narrow ? (null, null, null, null)
            : (k.Shared("values", Block), k.Shared("indices", Block), k.Shared("parts", Block), k.Shared("shared", 5));
        var (keptScores, keptIds, keptWeights) = candidates
            ? (k.Shared("keptScores", KeptCandidates), k.Shared("keptIds", KeptCandidates), k.Shared("keptWeights", KeptCandidates))
            : (null, null, null);

        w.Each(rows, r =>
        {
            if (candidates)
            {
                CandidateRow(r);
            }
            else if (flagged)
            {
                k.If(flags![r] > 0f, () => WholeRow(r));
            }
            else
            {
                WholeRow(r);
            }
        });
        return k.Build();

        // Every pass over the row's scores.
        void WholeRow(Val r)
        {
            var source = r * rowStride + rowOffset;
            Val Score(Val j)
            {
                var s = logits[source + j] * invT;
                return k.Select(s.IsNan(), k.Float(float.NegativeInfinity), s);   // NaN is never sampled
            }

            var max = w.RowMax(vocabulary, Score);

            // Non-finite scores (Backend.SampleRowsKernel): any +∞ makes the row a uniform draw among its +∞ tokens (the
            // cut-offs below are then ignored); no finite score and no +∞ leaves nothing to sample.
            var infinite = max.Eq(k.Float(float.PositiveInfinity));
            var threshold = k.Local(float.NegativeInfinity);
            k.If((topK > 0) & (topK < vocabulary), () =>
            {
                var cut = k.Local(float.PositiveInfinity);
                k.For(k.Int(0), topK, 1, _ =>
                {
                    var below = k.Local(float.NegativeInfinity);
                    w.Columns(vocabulary, c =>
                    {
                        var v = Score(c);
                        below.V = k.Select((v < cut.V) & (v > below.V), v, below.V);
                    });
                    cut.V = w.Max(below.V);
                });
                threshold.V = cut.V;
            });
            k.If(minP > 0f, () => threshold.V = k.Max(threshold.V, max + logMinP));
            k.If((topP > 0f) & (topP < 1f), () =>
            {
                var total = w.RowSum(vocabulary, c =>
                {
                    var v = Score(c);
                    return k.Select(v >= threshold.V, k.Exp(v - max), k.Float(-0f));
                });
                var goal = total * topP;
                var lo = k.Local(k.Max(max - 40f, threshold.V));
                var hi = k.Local(max);
                k.For(k.Int(0), k.Int(24), 1, _ =>
                {
                    var mid = (lo.V + hi.V) * 0.5f;
                    var kept = w.RowSum(vocabulary, c =>
                    {
                        var v = Score(c);
                        return k.Select(v >= mid, k.Exp(v - max), k.Float(-0f));
                    }) >= goal;
                    lo.V = k.Select(kept, mid, lo.V);
                    hi.V = k.Select(kept, hi.V, mid);
                });
                threshold.V = lo.V;
            });

            var cutoff = threshold.V;
            Val Weight(Val j)
            {
                var s = Score(j);
                return k.Select(infinite, k.Select(s.Eq(k.Float(float.PositiveInfinity)), k.Float(1f), k.Float(0f)),
                    k.Select((s >= cutoff) & (s > float.NegativeInfinity), k.Exp(s - max), k.Float(0f)));
            }

            var u = Uniform(k, seed, stepNumber, r);
            var (token, tokenWeight, total) = narrow ? DrawInOrder(k, vocabulary, u, Weight) : DrawByChunks(k, vocabulary, u, Weight, parts!, shared!);

            // Entropy (bits) and the five heaviest tokens of each invocation (heaviest first; the lower id first on ties:
            // an invocation meets its tokens in increasing order and a newcomer only passes strictly lighter ones).
            var entropy = k.Local(0f);
            var topWeights = Enumerable.Range(0, 5).Select(_ => k.Local(0f)).ToArray();
            var topIds = Enumerable.Range(0, 5).Select(_ => k.Local(-1)).ToArray();
            w.Columns(vocabulary, j =>
            {
                var e = Weight(j);
                k.If(e > 0f, () =>
                {
                    var p = e / total;
                    entropy.V = entropy.V - p * k.Log2(p);
                    var carry = k.Local(e);
                    var carryId = k.Local(j);
                    var shifting = k.Local(k.Bool(false));                // once inserted, the rest shift down a place
                    for (int s = 0; s < 5; s++)
                    {
                        var take = shifting.V | (carry.V > topWeights[s].V);
                        shifting.V = take;
                        var (kept, keptId) = (topWeights[s].V, topIds[s].V);
                        topWeights[s].V = k.Select(take, carry.V, kept);
                        topIds[s].V = k.Select(take, carryId.V, keptId);
                        carry.V = k.Select(take, kept, carry.V);
                        carryId.V = k.Select(take, keptId, carryId.V);
                    }
                });
            });
            var bits = w.Sum(entropy.V);
            var o = (stepNumber.ToInt() * rows + r) * StatsPerToken;
            w.Leader(() =>
            {
                var drawn = token >= 0;                                  // none when nothing could be sampled
                ids[r] = k.Select(drawn, token, k.Int(0));                    // an int32 token id (plan 37, T1)
                stats[o] = token.ToFloat();
                stats[o + 1] = k.Select(drawn, tokenWeight / total, k.Float(0f));
                stats[o + 2] = bits;
            });

            // The five heaviest: an invocation's own (narrow), or five rounds where the heaviest head of the invocations'
            // lists wins (the lower id on ties) and leaves its list.
            for (int a = 0; a < 5; a++)
            {
                Val best, bestId;
                if (narrow)
                {
                    (best, bestId) = (topWeights[a].V, topIds[a].V);
                }
                else
                {
                    (best, bestId) = ReduceArgMax(k, values!, indices!, topWeights[0].V, topIds[0].V);
                    var won = topIds[0].V.Eq(bestId) & (bestId >= 0);
                    for (int s = 0; s < 5; s++)
                    {
                        var (nextWeight, nextId) = s < 4 ? (topWeights[s + 1].V, topIds[s + 1].V) : (k.Float(0f), k.Int(-1));
                        topWeights[s].V = k.Select(won, nextWeight, topWeights[s].V);
                        topIds[s].V = k.Select(won, nextId, topIds[s].V);
                    }
                }

                int slot = a;
                var (weight, id) = (best, bestId);
                w.Leader(() =>
                {
                    var present = (id >= 0) & (weight > 0f);
                    stats[o + 3 + 2 * slot] = k.Select(present, id, k.Int(-1)).ToFloat();
                    stats[o + 4 + 2 * slot] = k.Select(present, weight / total, k.Float(0f));
                });
            }
        }

        // The row over the candidates topk_candidates kept (Backend.SampleRowsKernel's rule, as WholeRow): invocation l
        // takes slices [l·per, (l + 1)·per) of the row, in order. 1. Their largest scores give the row's, and the highest
        // score a slice left out (+∞: a slice whose top score's ties did not fit; the row is then read whole: WholeRow).
        // 2. Top-k: the k-th largest distinct score of the row is the k-th of the slices' distinct scores (each slice's
        // topK largest, in order, as topk_candidates found them), taken as WholeRow's passes do (pass 0, the largest score,
        // is known), each invocation walking its slices' lists with a place in each that only moves down. When a score
        // left out is at or above it, the candidates may miss a token it keeps: the row is read whole. Then min-p. 3. The
        // candidates the cut-offs keep go into workgroup memory in token order, each invocation's from its place after
        // the ones before it, with their ids and weights; more than KeptCandidates (ties) and the row is read whole. 4.
        // Top-p over them (KeptTopP); then one invocation adds the weights, draws, sums the entropy and finds the five
        // heaviest in token order, as the CPU does over the row. Without top-k (topK 0; the candidates to the pre-filter's
        // depth) there is no top-k pass: the candidates are every token at or above a score that is covered (at or above
        // every slice's last distinct score found, above every score left out), and min-p's and top-p's cut-offs must be
        // covered, or the row is read whole; top-p's total is then the row's, from the slices' sums, unless min-p cut it.
        void CandidateRow(Val r)
        {
            var lane = k.LocalX;
            var pair = r * blocks;                                       // the row's first (row, slice) pair
            var per = (blocks + (Block - 1)) / Block;
            var from = k.Min(lane * per, blocks);
            var to = k.Min(from + per, blocks);
            Val At(Val b, Val i) => deep ? (pair + b) * capacity + i : (pair + b) * MinSliceCandidates + i;   // each pair's room

            // This invocation's candidates in token order (the ones each slice kept), and word `word` of a slice's summary.
            void EachCandidate(Action<Val, Val> body) => k.For(from, to, 1, b => k.For(k.Int(0), Summary(b, 0).ToInt(), 1, i => body(b, i)));
            Val Summary(Val b, int word) => info![PairWords * (pair + b) + word];

            var largest = k.Local(float.NegativeInfinity);
            var leftOut = k.Local(float.NegativeInfinity);
            var lastFound = k.Local(float.NegativeInfinity);
            k.For(from, to, 1, b =>
            {
                largest.V = k.Max(largest.V, Summary(b, 1));
                leftOut.V = k.Max(leftOut.V, Summary(b, 2));
                lastFound.V = k.Max(lastFound.V, Summary(b, 3));
            });
            var maxima = ReduceMaxEach(k, [values!, indices!, parts!], [largest.V, leftOut.V, lastFound.V]);
            var (max, omitted, deepest) = (maxima[0], maxima[1], maxima[2]);

            // Without top-k, or with one past the slices' lists (past MinSliceCandidates here, as `deep` takes top-k past it
            // to SliceDepth: topk_candidates went to the pre-filter's depth), a score is covered, every token at or
            // above it a candidate, when it is at or above every slice's last distinct score found and above every score left
            // out; the cut-offs must then be covered, or the row is read whole.
            var deepK = deep ? k.Bool(false) : topK > MinSliceCandidates;
            var preFilter = topK.Eq(0) | deepK;
            Val Covered(Val s) => (s >= deepest) & (s > omitted);

            // Non-finite scores as WholeRow: any +∞ (every one is a candidate) makes the row a uniform draw among them.
            var infinite = max.Eq(k.Float(float.PositiveInfinity));
            var finite = !infinite & (max > float.NegativeInfinity);
            var whole = k.Local(omitted.Eq(k.Float(float.PositiveInfinity)));
            var threshold = k.Local(float.NegativeInfinity);
            var (start, count) = (k.Local(0f), k.Local(0f));

            // With top-p's total from the row (no top-k, no min-p), no score below its bisection's floor is ever kept.
            var topPOn = (topP > 0f) & (topP < 1f);
            var fromRow = topK.Eq(0) & topPOn & !(minP > 0f);
            var lowest = k.Select(fromRow, max - 40f, k.Float(float.NegativeInfinity));
            Val Keeps(Val v) => k.Select(infinite, v.Eq(k.Float(float.PositiveInfinity)), (v >= threshold.V) & (v >= lowest) & Covered(v));
            k.If(!whole.V, () =>
            {
                // Each slice's place in its list: the first of its distinct scores below the cut.
                var places = k.LocalArray(Math.Max(1, (MaxSampledVocabulary / SliceLength + Block - 1) / Block));
                k.For(from, to, 1, b => places[b - from] = k.Float(0f));
                var cut = k.Local(max);
                k.For(k.Int(1), k.Select(preFilter, k.Int(0), topK), 1, _ =>
                {
                    var below = k.Local(float.NegativeInfinity);
                    k.For(from, to, 1, b =>
                    {
                        var list = At(b, k.Int(0));                      // the slice's distinct scores, once a pass
                        Val Slot(Val t) => slots![list + k.Min(t, topK - 1)];
                        var at = k.Local(places[b - from].ToInt());
                        k.While(() => (at.V < topK) & (Slot(at.V) >= cut.V), () => at.V = at.V + 1);
                        places[b - from] = at.V.ToFloat();
                        below.V = k.Max(below.V, k.Select(at.V < topK, Slot(at.V), k.Float(float.NegativeInfinity)));
                    });
                    cut.V = k.ReduceMax(parts!, below.V);
                });
                whole.V = !preFilter & !infinite & (omitted > float.NegativeInfinity) & (omitted >= cut.V);
                k.If(!whole.V, () =>
                {
                    threshold.V = k.Select(preFilter, k.Float(float.NegativeInfinity), cut.V);
                    k.If(minP > 0f, () => threshold.V = k.Max(threshold.V, max + logMinP));
                    whole.V = topK.Eq(0) & finite & (minP > 0f) & !Covered(threshold.V);  // top-p's total is then the candidates'
                    k.If(!whole.V, () =>
                    {
                        var mine = k.Local(0f);
                        EachCandidate((b, i) => mine.V = mine.V + k.Select(Keeps(keptValues![At(b, i)]), k.Float(1f), k.Float(0f)));
                        var (before, total) = ScanCounts(k, parts!, mine.V);
                        start.V = before;
                        count.V = total;
                        whole.V = total > (float)KeptCandidates;
                    });
                });
            });

            // The kept candidates into workgroup memory, then top-p over them; without top-k its cut-off must be covered.
            var n = count.V.ToInt();
            k.If(!whole.V, () =>
            {
                var at = k.Local(start.V.ToInt());
                EachCandidate((b, i) =>
                {
                    var v = keptValues![At(b, i)];
                    k.If(Keeps(v), () =>
                    {
                        keptScores![at.V] = v;
                        keptIds![at.V] = keptTokens!.Int(At(b, i)).ToFloat();   // exact: ids below MaxSampledVocabulary
                        keptWeights![at.V] = k.Select(infinite, k.Float(1f), k.Exp(v - max));
                        at.V = at.V + 1;
                    });
                });
                k.Barrier();

                // Top-k past the slices' lists: the k-th largest distinct score of the candidates (each candidate's rank,
                // the distinct scores above it, counted once each: a repeated score's later ids marked -(id + 1) meanwhile).
                // Every token at or above it is a candidate (the candidates are every covered token at or above min-p's
                // cut-off), so it is the row's; with fewer than k distinct candidates, min-p's cut-off must hold alone.
                k.If(deepK & finite, () =>
                {
                    k.For(k.LocalX, n, Block, i =>
                    {
                        var s = keptScores![i];
                        var repeated = k.Local(k.Bool(false));
                        k.For(k.Int(0), i, 1, j => repeated.V = repeated.V | keptScores![j].Eq(s));
                        k.If(repeated.V, () => keptIds![i] = -(keptIds![i] + 1f));
                    });
                    k.Barrier();
                    var found = k.Local(float.NegativeInfinity);
                    k.For(k.LocalX, n, Block, i =>
                    {
                        var s = keptScores![i];
                        var above = k.Local(0);
                        k.For(k.Int(0), n, 1, j => above.V = above.V + k.Select((keptScores![j] > s) & (keptIds![j] >= 0f), k.Int(1), k.Int(0)));
                        found.V = k.Select(above.V.Eq(topK - 1), s, found.V);
                    });
                    var kth = k.ReduceMax(parts!, found.V);
                    k.For(k.LocalX, n, Block, i => keptIds![i] = k.Select(keptIds![i] >= 0f, keptIds![i], -keptIds![i] - 1f));
                    k.Barrier();
                    threshold.V = k.Max(threshold.V, kth);
                    whole.V = !Covered(threshold.V);                     // top-p's total must be every score kept
                });
                k.If(topPOn & finite & !whole.V, () =>
                {
                    // Top-p's total: the kept candidates' (every score at or above the cut-offs, in token order, as the
                    // CPU's), or, with no cut-off before it, the row's: each slice's sum at its own largest score moved
                    // to the row's (in slice order, then the workgroup's tree).
                    var rowTotal = k.Local(0f);
                    k.If(fromRow, () =>
                    {
                        var part = k.Local(-0f);
                        k.For(from, to, 1, b => part.V = k.AddRounded(part.V, k.MulRounded(Summary(b, 4), k.Exp(Summary(b, 1) - max))));
                        rowTotal.V = k.ReduceSum(parts!, part.V);
                    });
                    threshold.V = KeptTopP(k, keptScores!, keptWeights!, parts!, n, max, threshold.V, topP, fromRow, rowTotal.V);
                });
                whole.V = whole.V | preFilter & finite & !Covered(threshold.V);
            });

            // A row read whole goes to sample_rows_flagged, at the device's width: its flag, and its dispatch's workgroups
            // (as this kernel's: a workgroup a row).
            w.Leader(() =>
            {
                flags![r] = k.Select(whole.V, k.Float(1f), k.Float(0f));
                k.If(whole.V, () => flags![rows] = k.GroupsX);
            });
            k.If(!whole.V, () =>
            {
                var cutoff = threshold.V;
                Val Weight(Val i) => k.Select(infinite | (keptScores![i] >= cutoff), keptWeights![i], k.Float(0f));
                var u = Uniform(k, seed, stepNumber, r);
                var o = (stepNumber.ToInt() * rows + r) * StatsPerToken;
                w.Leader(() =>
                {
                    var sum = k.Local(0f);
                    k.For(k.Int(0), n, 1, i => sum.V = sum.V + Weight(i));
                    var target = u * sum.V;
                    var (chosen, chosenWeight, running, done) = (k.Local(-1), k.Local(0f), k.Local(0f), k.Local(k.Bool(false)));
                    var entropy = k.Local(0f);
                    var topWeights = Enumerable.Range(0, 5).Select(_ => k.Local(0f)).ToArray();
                    var topIds = Enumerable.Range(0, 5).Select(_ => k.Local(-1)).ToArray();
                    k.For(k.Int(0), n, 1, i =>
                    {
                        var e = Weight(i);
                        k.If(e > 0f, () =>
                        {
                            // The draw: the first token where the running total passes the target (the last kept one
                            // if rounding never passes it).
                            k.If(!done.V, () =>
                            {
                                chosen.V = i;
                                chosenWeight.V = e;
                                running.V = running.V + e;
                                done.V = running.V > target;
                            });
                            var p = e / sum.V;
                            entropy.V = entropy.V - p * k.Log2(p);
                            var carry = k.Local(e);
                            var carryId = k.Local(keptIds![i].ToInt());
                            var shifting = k.Local(k.Bool(false));        // once inserted, the rest shift down a place
                            for (int s = 0; s < 5; s++)
                            {
                                var take = shifting.V | (carry.V > topWeights[s].V);
                                shifting.V = take;
                                var (kept, keptId) = (topWeights[s].V, topIds[s].V);
                                topWeights[s].V = k.Select(take, carry.V, kept);
                                topIds[s].V = k.Select(take, carryId.V, keptId);
                                carry.V = k.Select(take, kept, carry.V);
                                carryId.V = k.Select(take, keptId, carryId.V);
                            }
                        });
                    });

                    var drawn = chosen.V >= 0;                           // none when nothing could be sampled
                    var token = k.Select(drawn, keptIds![k.Max(chosen.V, k.Int(0))].ToInt(), k.Int(-1));
                    ids[r] = k.Select(drawn, token, k.Int(0));                // an int32 token id (plan 37, T1)
                    stats[o] = token.ToFloat();
                    stats[o + 1] = k.Select(drawn, chosenWeight.V / sum.V, k.Float(0f));
                    stats[o + 2] = entropy.V;
                    for (int a = 0; a < 5; a++)
                    {
                        var present = (topIds[a].V >= 0) & (topWeights[a].V > 0f);
                        stats[o + 3 + 2 * a] = k.Select(present, topIds[a].V, k.Int(-1)).ToFloat();
                        stats[o + 4 + 2 * a] = k.Select(present, topWeights[a].V / sum.V, k.Float(0f));
                    }
                });
            });
        }
    }

    // Top-p over a row's kept candidates (scores and weights in token order, n of them, all at or above `threshold`): the
    // cut-off SamplingWeights' bisection reaches, without its 24 sums. A step keeps its midpoint when the mass at or above
    // it (those scores' weights, added in token order) is at least topP of the total. That mass is the mass at the lowest
    // kept score at or above the midpoint, and it never grows as that score rises (fewer of the same non-negative weights,
    // added in the same order: each rounded add is monotone), so a step keeps its midpoint exactly when the midpoint is at
    // most s*, the largest kept score at or above the bisection's floor whose own mass is enough. Each invocation finds the
    // masses of its own candidates (each summed in token order, as the CPU), a reduction finds s*, and every invocation
    // replays the 24 steps. The total is the candidates' own, or `rowTotal` (`fromRow`: the cut-offs before top-p kept the
    // whole row). Exact for s* at or above the lowest score every token above which is a candidate; below, the cut-off
    // returned is not covered, which the caller checks. Returns the cut-off to every invocation.
    private static Val KeptTopP(KernelBuilder k, SharedArray scores, SharedArray weights, SharedArray scratch, Val n, Val max, Val threshold, Val topP,
        Val fromRow, Val rowTotal)
    {
        var total = k.Local(0f);
        k.For(k.Int(0), n, 1, j => total.V = total.V + k.Select(scores[j] >= threshold, weights[j], k.Float(0f)));
        var goal = k.Select(fromRow, rowTotal, total.V) * topP;
        var floor = k.Max(max - 40f, threshold);
        var enough = k.Local(float.NegativeInfinity);
        k.For(k.LocalX, n, Block, i =>
        {
            var s = scores[i];
            k.If((s >= floor) & (s > enough.V), () =>
            {
                var mass = k.Local(0f);
                k.For(k.Int(0), n, 1, j => mass.V = mass.V + k.Select(scores[j] >= s, weights[j], k.Float(0f)));
                k.If(mass.V >= goal, () => enough.V = s);
            });
        });
        var largest = k.ReduceMax(scratch, enough.V);
        var lo = k.Local(floor);
        var hi = k.Local(max);
        k.For(k.Int(0), k.Int(24), 1, _ =>
        {
            var mid = (lo.V + hi.V) * 0.5f;
            var kept = mid <= largest;
            lo.V = k.Select(kept, mid, lo.V);
            hi.V = k.Select(kept, hi.V, mid);
        });
        return lo.V;
    }

    // The largest of each of several values over the workgroup, through workgroup memory as KernelBuilder.ReduceMax (an
    // array at least the width long for each), in one tree: a barrier a level for all. Returned to every invocation.
    private static Val[] ReduceMaxEach(KernelBuilder k, SharedArray[] arrays, Val[] values)
    {
        var lane = k.LocalX;
        for (int i = 0; i < values.Length; i++)
        {
            arrays[i][lane] = values[i];
        }

        k.Barrier();
        for (int stride = Block / 2; stride > 0; stride /= 2)
        {
            int s = stride;
            k.If(lane < s, () =>
            {
                foreach (var a in arrays)
                {
                    a[lane] = k.Max(a[lane], a[lane + s]);
                }
            });
            k.Barrier();
        }

        var result = arrays.Select(a => a[k.Int(0)]).ToArray();
        k.Barrier();                                                     // every invocation has read them before reuse
        return result;
    }

    // The sum of `value` (a count: a whole number, exact as a float) over the invocations before this one, and over all of
    // them, through workgroup memory (`scratch` at least the width long): Hillis and Steele's scan, two barriers a level.
    private static (Val Before, Val Total) ScanCounts(KernelBuilder k, SharedArray scratch, Val value)
    {
        var lane = k.LocalX;
        scratch[lane] = value;
        k.Barrier();
        for (int d = 1; d < Block; d *= 2)
        {
            int s = d;
            var sum = scratch[lane] + k.Select(lane >= s, scratch[k.Max(lane - s, k.Int(0))], k.Float(0f));
            k.Barrier();
            scratch[lane] = sum;
            k.Barrier();
        }

        var (through, total) = (scratch[lane], scratch[k.Int(Block - 1)]);
        k.Barrier();                                                     // every invocation has read them before reuse
        return (through - value, total);
    }

    // The draw by one invocation in token order (as the CPU): the sum of the weights, then the first token where the running
    // total passes u · sum (the last kept one if rounding never passes it). Returns the token, its weight and the sum.
    private static (Val Token, Val Weight, Val Total) DrawInOrder(KernelBuilder k, Val vocabulary, Val u, Func<Val, Val> weight)
    {
        var sum = k.Local(0f);
        k.For(k.Int(0), vocabulary, 1, j => sum.V = sum.V + weight(j));
        var target = u * sum.V;
        var chosen = k.Local(-1);
        var chosenWeight = k.Local(0f);
        var running = k.Local(0f);
        var walk = k.Local(0);
        var done = k.Local(k.Bool(false));
        k.While(() => (walk.V < vocabulary) & !done.V, () =>
        {
            var e = weight(walk.V);
            k.If(e > 0f, () =>
            {
                chosen.V = walk.V;
                chosenWeight.V = e;
                running.V = running.V + e;
                done.V = running.V > target;
            });
            walk.V = walk.V + 1;
        });
        return (chosen.V, chosenWeight.V, sum.V);
    }

    // The draw by a workgroup: each invocation sums a contiguous chunk of the weights; then one invocation adds the chunks
    // up in order and finds the chunk that takes the running total past u · sum, and hands the sum, the chunk and the
    // total before it to every invocation through workgroup memory (as float values). With every invocation finding them
    // itself, the chunk came out differently in some of them on one driver (with the Vulkan memory model off, and at some
    // widths with it on): two invocations wrote a token, a wrong one, or none did, while every reduced value was right.
    // The invocation of that chunk walks it. Returns, to every invocation, the token, its weight and the sum.
    private static (Val Token, Val Weight, Val Total) DrawByChunks(KernelBuilder k, Val vocabulary, Val u, Func<Val, Val> weight,
        SharedArray parts, SharedArray shared)
    {
        var lane = k.LocalX;
        var chunk = (vocabulary + (Block - 1)) / Block;
        var start = k.Min(lane * chunk, vocabulary);
        var end = k.Min(start + chunk, vocabulary);
        var part = k.Local(0f);
        k.For(start, end, 1, j => part.V = part.V + weight(j));
        parts[lane] = part.V;
        k.Barrier();
        k.If(lane.Eq(0), () =>
        {
            var sum = k.Local(0f);
            k.For(k.Int(0), k.Int(Block), 1, c => sum.V = sum.V + parts[c]);
            var target = u * sum.V;
            var chosenChunk = k.Local(-1);
            var before = k.Local(0f);
            var running = k.Local(0f);
            var done = k.Local(k.Bool(false));
            k.For(k.Int(0), k.Int(Block), 1, c =>
            {
                var p = parts[c];
                k.If(!done.V & (p > 0f), () =>
                {
                    chosenChunk.V = c;
                    before.V = running.V;
                    running.V = running.V + p;
                    done.V = running.V > target;
                });
            });
            shared[k.Int(0)] = sum.V;
            shared[k.Int(1)] = chosenChunk.V.ToFloat();
            shared[k.Int(2)] = k.Float(-1f);                                    // nothing sampled unless a lane writes a token
            shared[k.Int(3)] = k.Float(0f);
            shared[k.Int(4)] = before.V;
        });
        k.Barrier();
        var total = k.Local(shared[k.Int(0)]);
        var goal = u * total.V;
        var preceding = shared[k.Int(4)];
        k.If(lane.Eq(shared[k.Int(1)].ToInt()), () =>
        {
            var chosen = k.Local(-1);
            var chosenWeight = k.Local(0f);
            var walked = k.Local(preceding);
            var walk = k.Local(start);
            var found = k.Local(k.Bool(false));
            k.While(() => (walk.V < end) & !found.V, () =>
            {
                var e = weight(walk.V);
                k.If(e > 0f, () =>
                {
                    chosen.V = walk.V;
                    chosenWeight.V = e;
                    walked.V = walked.V + e;
                    found.V = walked.V > goal;
                });
                walk.V = walk.V + 1;
            });
            shared[k.Int(2)] = chosen.V.ToFloat();
            shared[k.Int(3)] = chosenWeight.V;
        });
        k.Barrier();
        var token = shared[k.Int(2)].ToInt();
        var tokenWeight = shared[k.Int(3)];
        k.Barrier();
        return (token, tokenWeight, total.V);
    }

    // The largest (value, id) over the workgroup (the lower id on equal values), returned to every invocation.
    private static (Val Value, Val Id) ReduceArgMax(KernelBuilder k, SharedArray values, SharedArray indices, Val value, Val id)
    {
        var lane = k.LocalX;
        values[lane] = value;
        indices[lane] = id.ToFloat();
        k.Barrier();
        for (int stride = Block / 2; stride > 0; stride /= 2)
        {
            int s = stride;
            k.If(lane < s, () =>
            {
                var (va, vb) = (values[lane], values[lane + s]);
                var (ia, ib) = (indices[lane].ToInt(), indices[lane + s].ToInt());
                k.If((vb > va) | (vb.Eq(va) & (ib < ia) & (ib >= 0)) | ((ia < 0) & (ib >= 0)), () =>
                {
                    values[lane] = vb;
                    indices[lane] = ib.ToFloat();
                });
            });
            k.Barrier();
        }

        var result = (values[k.Int(0)], indices[k.Int(0)].ToInt());
        k.Barrier();
        return result;
    }

    // RMS normalization with gain of each row (a head's vector), then the rotary embedding with sign 1 (Backend.RmsNormRope:
    // normalized = x · inv · (gain + offset); y = rope(normalized) on the first 2·half dimensions, normalized beyond). Rows
    // are batch·steps·heads; row r's position is positions[r / heads % steps]. The pair variant takes rows1 rows of x and
    // then rows2 of x2 (each with its own gain, eps, offset and heads per step) in one dispatch. The gains float32 words
    // (`gains` null: the catalog's kernels) or a stored type's blocks read through its reader (VulkanKernels.Gains.cs).
    internal static SpirvKernel NormRope(string name, bool pair, bool narrow, VulkanReader? gains = null)
    {
        var k = new KernelBuilder(name, Block);
        var (x, gain, y) = (k.Buffer("x"), k.Buffer("gain"), k.Buffer("y"));
        var (x2, gain2, y2) = pair ? (k.Buffer("x2"), k.Buffer("gain2"), k.Buffer("y2")) : (null, null, null);
        var (cos, sin, positions) = (k.Buffer("cos"), k.Buffer("sin"), k.Buffer("positions"));
        var (rows, cols, eps, offset, heads) = (k.PushInt("rows"), k.PushRowLength("cols"), k.PushFloat("eps"), k.PushFloat("offset"), k.PushInt("heads"));
        var (rows2, eps2, offset2, heads2) = pair ? (k.PushInt("rows2"), k.PushFloat("eps2"), k.PushFloat("offset2"), k.PushInt("heads2")) : default;
        var (steps, half, interleaved) = (k.PushInt("steps"), k.PushRowShare("half"), k.PushInt("interleaved"));
        var w = new RowWork(k, narrow);
        var pairs = interleaved.Ne(0);
        var read = GainRead.Of(k, gains);

        void Row(Buf xs, Buf g, Buf ys, Val r, Val epsilon, Val shift, Val perStep)
        {
            var o = r * cols;
            var scale = 1f / k.Sqrt(w.RowSumOfSquares(cols, j => xs[o + j]) / cols.ToFloat() + epsilon);
            var position = positions[r / perStep % steps].ToInt();
            read.Pairs(g, half, pairs, w.Columns, (p, pair) =>
            {
                var (i, j, gi, gj) = pair();
                var a = xs[o + i] * scale * (gi() + shift);
                var b = xs[o + j] * scale * (gj() + shift);
                var c = cos[position * half + p];
                var s = sin[position * half + p];
                ys[o + i] = k.Fma(a, c, -(b * s));
                ys[o + j] = k.Fma(b, c, a * s);
            });

            // Dimensions past the rotated ones: normalized only.
            read.Each(g, () => 2 * half, cols - 2 * half, w.Columns, (j, gv) => ys[o + j] = xs[o + j] * scale * (gv() + shift));
        }

        w.Each(pair ? rows + rows2 : rows, r =>
        {
            if (!pair)
            {
                Row(x, gain, y, r, eps, offset, heads);
                return;
            }

            k.If(r < rows, () => Row(x, gain, y, r, eps, offset, heads), () => Row(x2!, gain2!, y2!, r - rows, eps2, offset2, heads2));
        });
        return k.Build();
    }
}
