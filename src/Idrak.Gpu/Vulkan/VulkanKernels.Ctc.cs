// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Connectionist temporal classification on the device (Backend.CtcLoss and CtcLossBackward): a workgroup per sequence
// runs α (and for the gradient β) over the S = 2L + 1 extended states in log space, in float, the workgroup's invocations
// over the states (a fixed stride) and a barrier between steps. Rows of α and β live in workgroup memory where a row fits
// the workgroup's width (the "_global" variants keep them in a scratch buffer instead: longer label sequences). Each
// sequence writes only its own loss and gradient rows; the per-class sums of the gradient go in a fixed order (the blank's
// through the workgroup's reduction, each label's over its occurrences in label order), so the bits do not change run to
// run. Buffers: log-probabilities, targets (ids as floats), meta (per sequence: input length, target length, target
// offset, as ints), then the outputs and scratch; push constants: steps, batch, classes, blank, batchFirst, zeroInfinity,
// states (the scratch rows' stride: the longest sequence's 2L + 1).
//
// No infinity is computed with: a state no path reaches holds Never (a large finite negative), and "reached" is a
// comparison with Reached. A driver may assume floats are finite unless the shader asks it to preserve infinities and
// NaNs (SPIR-V's SignedZeroInfNanPreserve, not on every device), and then folds a test against -∞ to true; the sums of
// such a kernel go wrong on that driver alone. A sequence no path covers still reports +∞ (or 0 with zeroInfinity), as
// the CPU does.
internal static partial class VulkanKernels
{
    // The CTC loss and its gradient, each over workgroup memory (shared) and over global memory (_global).
    internal static readonly VulkanKernelSpec CtcLossKernel = new("ctc_loss", () => CtcLoss("ctc_loss", true));
    internal static readonly VulkanKernelSpec CtcLossBackwardKernel = new("ctc_loss_backward", () => CtcLossBackward("ctc_loss_backward", true));
    internal static readonly VulkanKernelSpec CtcLossGlobalKernel = new("ctc_loss_global", () => CtcLoss("ctc_loss_global", false));
    internal static readonly VulkanKernelSpec CtcLossBackwardGlobalKernel = new("ctc_loss_backward_global", () => CtcLossBackward("ctc_loss_backward_global", false));

    // The specs of this file, in the order the catalog lists them (VulkanKernels.All).
    private static VulkanKernelSpec[] CtcKernels() => [CtcLossKernel, CtcLossBackwardKernel, CtcLossGlobalKernel, CtcLossBackwardGlobalKernel];

    // The values every CTC kernel reads per sequence.
    private sealed class CtcSequence
    {
        public required KernelBuilder K;
        public required Buf LogProbs, Targets, Meta;
        public required Val Steps, Batch, Classes, Blank, BatchFirst, ZeroInfinity, Stride;
        public Val N, Length, Labels, Offset, States;

        public void Begin(Val n)
        {
            N = n;
            Length = Meta.Int(3 * n);
            Labels = Meta.Int(3 * n + 1);
            Offset = Meta.Int(3 * n + 2);
            States = 2 * Labels + 1;
        }

        // The log-probability of class c at step t.
        public Val LogProb(Val t, Val c) => LogProbs[(K.Select(BatchFirst.Ne(0), N * Steps + t, t * Batch + N)) * Classes + c];

        // The class of extended state s: the blank on even states, label (s - 1) / 2 on odd ones (read only there: an
        // empty sequence's offset may be past the targets), clamped to the classes (the CPU checks the labels; the device
        // reads nothing outside the log-probabilities whatever they hold).
        public Val Class(Val s)
        {
            var c = K.Local(Blank);
            K.If((s & 1).Eq(1), () => c.V = Label(s >> 1));
            return c.V;
        }

        // Label j, clamped to the classes.
        public Val Label(Val j) => K.Clamp(Targets[Offset + j].ToInt(), K.Int(0), Classes - 1);
    }

    // The log of a probability no path reaches (finite: see the header), and the bound under which a value is that.
    private const float Never = -1e30f, Reached = -1e29f;

    // A loss at least this large is a sequence no path covers (+∞ on the CPU).
    private const float Uncovered = 1e29f;

    // log(e^a + e^b + e^c) with one logarithm; Never when none of the three is reached.
    private static Val LogSum3(KernelBuilder k, Val a, Val b, Val c)
    {
        var m = k.Max(a, k.Max(b, c));
        var reached = m > Reached;
        var safe = k.Select(reached, m, k.Float(0f));
        var sum = k.Exp(a - safe) + k.Exp(b - safe) + k.Exp(c - safe);
        return k.Select(reached, safe + k.Log(sum), k.Float(Never));
    }

    // A log-probability read as a reachable value or Never (a class of probability 0 gives -∞ from the log-softmax).
    private static Val Bounded(KernelBuilder k, Val logProb) => k.Max(logProb, k.Float(Never));

    // α of step t at state s from the row of step t - 1 (read through `previous`).
    private static Val AlphaStep(KernelBuilder k, CtcSequence q, Val t, Val s, Func<Val, Val> previous)
    {
        var c = q.Class(s);
        var a = previous(s);
        var b = k.Select(s > 0, previous(k.Max(s - 1, k.Int(0))), k.Float(Never));
        var skipAllowed = (s > 1) & c.Ne(q.Blank) & c.Ne(q.Class(k.Max(s - 2, k.Int(0))));
        var skip = k.Select(skipAllowed, previous(k.Max(s - 2, k.Int(0))), k.Float(Never));
        var sum = LogSum3(k, a, b, skip);
        var value = sum + Bounded(k, q.LogProb(t, c));
        return k.Select((sum > Reached) & (value > Reached), value, k.Float(Never));
    }

    // α of step 0 at state s: the blank and the first label, Never elsewhere.
    private static Val AlphaStart(KernelBuilder k, CtcSequence q, Val s)
    {
        var v = k.Local(Never);
        k.If(s < 2, () => v.V = Bounded(k, q.LogProb(k.Int(0), q.Class(s))));
        return v.V;
    }

    private static CtcSequence CtcInputs(KernelBuilder k, out Buf[] outputs, params string[] names)
    {
        var (logProbs, targets, meta) = (k.Buffer("logProbs"), k.Buffer("targets"), k.Buffer("meta"));
        outputs = [.. names.Select(name => k.Buffer(name))];
        return new CtcSequence
        {
            K = k, LogProbs = logProbs, Targets = targets, Meta = meta,
            Steps = k.PushInt("steps"), Batch = k.PushInt("batch"), Classes = k.PushInt("classes"), Blank = k.PushInt("blank"),
            BatchFirst = k.PushInt("batchFirst"), ZeroInfinity = k.PushInt("zeroInfinity"), Stride = k.PushInt("states"),
        };
    }

    // losses[n] = -log p(labels | sequence n): two rows of α, alternating.
    private static SpirvKernel CtcLoss(string name, bool shared)
    {
        var k = new KernelBuilder(name, Block);
        var q = CtcInputs(k, out var outputs, "losses", "work");
        var (losses, work) = (outputs[0], outputs[1]);
        var rows = shared ? k.Shared("rows", 2 * Block) : null;
        EachRow(k, q.Batch, n =>
        {
            q.Begin(n);
            var rowBase = n * 2 * q.Stride;
            Val Read(Val i) => shared ? rows![i] : work[rowBase + i];
            void Write(Val i, Val v)
            {
                if (shared)
                {
                    rows![i] = v;
                }
                else
                {
                    work[rowBase + i] = v;
                }
            }

            var stride = shared ? k.Int(Block) : q.Stride;
            k.If(q.Length > 0, () =>
            {
                k.For(k.LocalX, q.States, Block, s => Write(s, AlphaStart(k, q, s)));
                Barrier(k, shared);
                k.For(k.Int(1), q.Length, 1, t =>
                {
                    var (from, to) = ((t - 1 & 1) * stride, (t & 1) * stride);
                    k.For(k.LocalX, q.States, Block, s => Write(to + s, AlphaStep(k, q, t, s, i => Read(from + i))));
                    Barrier(k, shared);
                });
                var last = (q.Length - 1 & 1) * stride;
                k.If(k.LocalX.Eq(0), () =>
                {
                    var end = Read(last + q.States - 1);
                    var before = k.Select(q.States > 1, Read(last + k.Max(q.States - 2, k.Int(0))), k.Float(Never));
                    var nll = -LogSum3(k, end, before, k.Float(Never));
                    var uncovered = nll >= Uncovered;
                    losses[n] = k.Select(uncovered, k.Select(q.ZeroInfinity.Ne(0), k.Float(0f), k.Float(float.PositiveInfinity)), nll);
                });
                Barrier(k, shared);
            }, () => k.If(k.LocalX.Eq(0), () => losses[n] = k.Select(q.Labels.Eq(0) | q.ZeroInfinity.Ne(0), k.Float(0f), k.Float(float.PositiveInfinity))));
        });
        return k.Build();
    }

    // dLogProbs += lossGrads[n] · ∂losses[n] / ∂logProbs: α of every step into `alpha` ([batch, steps, states]), then β
    // backwards a row at a time with each step's per-class sums of α·β (scaled by the step's largest).
    private static SpirvKernel CtcLossBackward(string name, bool shared)
    {
        var k = new KernelBuilder(name, Block);
        var q = CtcInputs(k, out var outputs, "lossGrads", "dLogProbs", "alpha", "work");
        var (lossGrads, gradient, alpha, work) = (outputs[0], outputs[1], outputs[2], outputs[3]);
        var rows = shared ? k.Shared("rows", 2 * Block) : null;
        var terms = shared ? k.Shared("terms", Block) : null;
        var scratch = k.Shared("scratch", Block);
        EachRow(k, q.Batch, n =>
        {
            q.Begin(n);
            var scale = lossGrads[n];
            var workBase = n * 3 * q.Stride;
            var stride = shared ? k.Int(Block) : q.Stride;
            Val Beta(Val i) => shared ? rows![i] : work[workBase + i];
            void SetBeta(Val i, Val v)
            {
                if (shared)
                {
                    rows![i] = v;
                }
                else
                {
                    work[workBase + i] = v;
                }
            }

            Val Term(Val s) => shared ? terms![s] : work[workBase + 2 * q.Stride + s];
            void SetTerm(Val s, Val v)
            {
                if (shared)
                {
                    terms![s] = v;
                }
                else
                {
                    work[workBase + 2 * q.Stride + s] = v;
                }
            }

            var alphaBase = n * q.Steps * q.Stride;
            k.If((q.Length > 0) & scale.Ne(k.Float(0f)), () =>
            {
                // α of every step.
                k.For(k.LocalX, q.States, Block, s => alpha[alphaBase + s] = AlphaStart(k, q, s));
                k.BufferBarrier();
                k.For(k.Int(1), q.Length, 1, t =>
                {
                    k.For(k.LocalX, q.States, Block, s =>
                        alpha[alphaBase + t * q.Stride + s] = AlphaStep(k, q, t, s, i => alpha[alphaBase + (t - 1) * q.Stride + i]));
                    k.BufferBarrier();
                });
                var lastRow = alphaBase + (q.Length - 1) * q.Stride;
                var nll = -LogSum3(k, alpha[lastRow + q.States - 1], k.Select(q.States > 1, alpha[lastRow + k.Max(q.States - 2, k.Int(0))], k.Float(Never)),
                    k.Float(Never));
                k.If(!(q.ZeroInfinity.Ne(0) & (nll >= Uncovered)), () =>
                {
                    // β backwards, a row at a time (alternating), with the gradient of each step.
                    var t = k.Local(q.Length - 1);
                    k.While(() => t.V >= 0, () =>
                    {
                        var step = t.V;
                        var (current, next) = ((step & 1) * stride, (step + 1 & 1) * stride);
                        k.For(k.LocalX, q.States, Block, s =>
                        {
                            var c = q.Class(s);
                            var last = step.Eq(q.Length - 1);
                            var start = k.Select((s >= q.States - 2), Bounded(k, q.LogProb(step, c)), k.Float(Never));
                            var a = Beta(next + s);
                            var b = k.Select(s + 1 < q.States, Beta(next + k.Min(s + 1, q.States - 1)), k.Float(Never));
                            var skipAllowed = (s + 2 < q.States) & c.Ne(q.Blank) & c.Ne(q.Class(k.Min(s + 2, q.States - 1)));
                            var skip = k.Select(skipAllowed, Beta(next + k.Min(s + 2, q.States - 1)), k.Float(Never));
                            var value = k.Local(start);
                            k.If(!last, () =>
                            {
                                var sum = LogSum3(k, a, b, skip);
                                var reached = sum + Bounded(k, q.LogProb(step, c));
                                value.V = k.Select((sum > Reached) & (reached > Reached), reached, k.Float(Never));
                            });
                            SetBeta(current + s, value.V);
                        });
                        Barrier(k, shared);

                        // Each state's paths through the step, u = α + β - log y (α and β both hold y), the step's largest, and
                        // each state's share e^(u - top) (an invocation reads back only its own states' u before the barrier).
                        // Every step's paths sum to p(labels), so the shares are divided by their own step's total rather than
                        // scaled by e^(top + nll): in float, α and β carry an error of order their size (hundreds over a long
                        // sequence) that the total shares and e^nll does not; the CPU runs in double.
                        var row = alphaBase + step * q.Stride;
                        var mine = k.Local(3 * Never);
                        k.For(k.LocalX, q.States, Block, s =>
                        {
                            var u = alpha[row + s] + Beta(current + s) - Bounded(k, q.LogProb(step, q.Class(s)));
                            SetTerm(s, u);
                            mine.V = k.Max(mine.V, u);
                        });
                        var top = k.ReduceMax(scratch, mine.V);
                        var finite = top > Reached;
                        var totalPart = k.Local(0f);
                        k.For(k.LocalX, q.States, Block, s =>
                        {
                            var share = k.Select(finite, k.Exp(Term(s) - top), k.Float(0f));
                            SetTerm(s, share);
                            totalPart.V = totalPart.V + share;
                        });
                        var total = k.ReduceSum(scratch, totalPart.V);
                        var inverse = k.Select(finite, k.Float(1f) / k.Max(total, k.Float(1f)), k.Float(0f));   // reached: the top's share is 1
                        Barrier(k, shared);

                        // The blank's sum over the even states (the workgroup's reduction), each label's over its occurrences in
                        // label order (by the invocation of its first occurrence).
                        var blankPart = k.Local(0f);
                        k.For(k.LocalX * 2, q.States, 2 * Block, s => blankPart.V = blankPart.V + Term(s));
                        var blankSum = k.ReduceSum(scratch, blankPart.V);
                        k.If(k.LocalX.Eq(0), () =>
                        {
                            var at = (k.Select(q.BatchFirst.Ne(0), q.N * q.Steps + step, step * q.Batch + q.N)) * q.Classes + q.Blank;
                            gradient[at] = gradient[at] - scale * (blankSum * inverse);
                        });
                        k.For(k.LocalX, q.Labels, Block, j =>
                        {
                            var c = q.Label(j);
                            var earlier = k.Local(0);
                            k.For(k.Int(0), j, 1, i => earlier.V = earlier.V | k.Select(q.Label(i).Eq(c), k.Int(1), k.Int(0)));
                            k.If(earlier.V.Eq(0), () =>
                            {
                                var sum = k.Local(0f);
                                k.For(j, q.Labels, 1, i => k.If(q.Label(i).Eq(c), () => sum.V = sum.V + Term(2 * i + 1)));
                                var at = (k.Select(q.BatchFirst.Ne(0), q.N * q.Steps + step, step * q.Batch + q.N)) * q.Classes + c;
                                gradient[at] = gradient[at] - scale * (sum.V * inverse);
                            });
                        });
                        Barrier(k, shared);
                        t.V = step - 1;
                    });
                });
            });
        });
        return k.Build();
    }

    // A barrier that orders the rows' memory: workgroup memory, or the scratch buffer too.
    private static void Barrier(KernelBuilder k, bool shared)
    {
        if (shared)
        {
            k.Barrier();
        }
        else
        {
            k.BufferBarrier();
        }
    }
}
