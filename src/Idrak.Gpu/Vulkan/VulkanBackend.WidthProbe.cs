// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The kernels' workgroup width, measured. The formula (VulkanKernels.WidthFor: eight subgroups) is the most a device's
// limits allow, not what runs fastest: on a device of wide subgroups (64-128, so width 1024) the float32 product ran far
// slower at width 1024 than at 256, and the tuning, which keeps the formula's choice when measuring every candidate would
// take too long, kept it; a later, larger dispatch then ran long enough for the driver to reset the device
// (VK_ERROR_DEVICE_LOST). So at start a small product and one-row decoding work run at each width from a subgroup's
// worth (at least MinWidth) up to the formula's, the widths competing as equals (the owner's tie rule: no width, the
// formula's neither, keeps a tie): the fastest is kept, and widths within 3 % of it (TuneTiming.Margin) are re-timed head
// to head, the faster winning by any amount; stored per device and driver like the runtime policy. Timing the product
// alone chose a width on that device at which chat ran slower than at a narrower one, so the decoding work is timed too.
internal sealed partial class VulkanBackend
{
    /// <summary>
    /// Rounds of visits the probe makes to every width, forwards then backwards (a clock drifting through the probe slows
    /// each width alike); a width's time for a part is the median of its visits. One visit (the probe before) timed a
    /// width once, and the formula's width was kept unless another was 10 % faster: a margin that hid one visit's noise.
    /// </summary>
    private const int WidthRounds = 5;

    /// <summary>Timed runs of a part each visit (their median), after an untimed one.</summary>
    private const int WidthRepeats = 3;

    /// <summary>Rounds of a tie's head to head (each a visit to every tied width, A B B A), as a replayed measurement's.</summary>
    private const int WidthHeadToHeadRounds = TuneTiming.Rounds / 2;

    /// <summary>How the width was chosen: "formula" (one candidate), "measured", "cached" or "override".</summary>
    public string WidthChoice { get; private set; } = "formula";

    /// <summary>Tests: false keeps the formula's width without measuring (IDRAK_VULKAN_WIDTH_PROBE=0 for a process).</summary>
    internal static bool WidthProbe { get; set; } = Environment.GetEnvironmentVariable("IDRAK_VULKAN_WIDTH_PROBE") is not ("0" or "false");

    /// <summary>Tests: the widest width to measure up to instead of the formula's (within the device's limits), so a device
    /// whose formula leaves one candidate still measures several.</summary>
    internal static int? ProbeFormulaOverride { get; set; }

    private void ChooseWidth()
    {
        if (DeviceLimits.WidthOverride is not null)
        {
            WidthChoice = "override";
            return;
        }

        int formula = Limits.Width;
        if (ProbeFormulaOverride is int wider && wider > formula && (wider & (wider - 1)) == 0 && wider <= VulkanKernels.MaxWidth
            && wider <= Limits.MaxInvocations && wider <= Limits.MaxSizeX && VulkanKernels.SharedBytesBound(wider) <= Limits.SharedBytes)
        {
            SetWidth(wider);
            formula = wider;
        }

        var candidates = new List<int>();
        for (int w = Math.Max(VulkanKernels.MinWidth, Limits.SubgroupSize); w <= formula; w *= 2)
        {
            candidates.Add(w);
        }

        if (!WidthProbe || candidates.Count <= 1 || KernelsOff)
        {
            return;
        }

        // The cached choice's slot: width4/{formula} (4: the widths as equals, a tie re-timed head to head).
        string? text = CachedChoices()[WidthSlot(formula)];
        if (int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int stored)
            && stored >= candidates[0] && stored <= formula && (stored & (stored - 1)) == 0)      // a candidate: a power of two from the first to the formula
        {
            SetWidth(stored);
            WidthChoice = "cached";
            return;
        }

        long began = TuningBegan();
        int[]? pooled = TuningDepth == 1 && ComputeResources.TuningGivesBack ? PoolCounts() : null;   // an outermost measurement
        int chosen;
        try
        {
            chosen = MeasureWidth(candidates, formula);
        }
        finally
        {
            TuningMeasured("kernel width", candidates.Count, began);       // the start's largest part, cold (telemetry)
            if (pooled is not null)
            {
                GiveBackMeasured(pooled, "kernel width");
            }
        }

        var choices = new string?[ChoiceSlots];
        choices[WidthSlot(formula)] = chosen.ToString(CultureInfo.InvariantCulture);
        CacheChoices(choices);
        SetWidth(chosen);
        WidthChoice = "measured";
    }

    private void SetWidth(int width)
    {
        if (width != Limits.Width)
        {
            _limits = Limits with { Width = width };
            _candidateWidths = null;
            lock (_tuned)
            {
                ForgetOwnLocked();                                         // stored choices are per width: read again (the lent ones stay)
                _tuningLoaded = false;
            }
        }
    }

    // Times each candidate width on work of both kinds a model runs: a prompt-shaped product (a 256³ float32 product) and
    // decoding-shaped work of one row (an RMS norm of 1024, a softmax of 32768), eight back to back as in a decoding step,
    // over WidthRounds rounds of visits. Each part is compared with its fastest width and the geometric mean of those
    // ratios ranks the widths, so neither kind outweighs the other by its length. Timed from the host (a device without
    // timestamps), the widths are first visited in turns until the host's code has settled (TuneTiming.Warm with
    // HostQuietMs). The widths within 3 % of the fastest
    // tie, whatever they are, and are re-timed head to head (TuneTiming.HeadToHead: each a visit's geometric mean of its
    // parts' times, in turns A B B A); the faster wins by any amount.
    private int MeasureWidth(List<int> candidates, int formula)
    {
        const int Size = 256, Dim = 1024, Classes = 32768;
        int[] lengths = [Size * Size, Size * Size, Size * Size, Dim, Dim, Classes];
        var s = new Storage[lengths.Length];
        int original = Limits.Width;
        bool timing = t_timing;
        t_timing = true;
        try
        {
            for (int i = 0; i < s.Length; i++)
            {
                s[i] = Allocate(lengths[i], zeroed: true);
            }

            var (a, b, c, y, gain, logits) = (s[0], s[1], s[2], s[3], s[4], s[5]);

            // The operations as a model calls them (each picks its kernel at the width as it would in use), so a kernel
            // that does not fit a width is not timed as if it took no time.
            var parts = new List<Action>
            {
                () => BatchedMatMul(a, b, c, 1, Size, Size, Size, false, false, 0f),
            };

            void Eight(Action step)
            {
                for (int r = 0; r < 8; r++)
                {
                    step();
                }
            }

            parts.Add(() => Eight(() => RmsNormAffine(gain, y, gain, 1, Dim, 1e-6f, 0f)));
            parts.Add(() => Eight(() => Softmax(logits, logits, 1, Classes, false)));

            // One visit to width `i`: each part's untimed run (its pipelines built the first time), then WidthRepeats timed
            // runs, their median into `into` (ms).
            void Visit(int i, Span<double> into)
            {
                SetWidth(candidates[i]);
                Span<double> runs = stackalloc double[WidthRepeats];
                for (int p = 0; p < parts.Count; p++)
                {
                    var part = parts[p];
                    part();
                    for (int r = 0; r < runs.Length; r++)
                    {
                        runs[r] = TimeRuns(0, 1, _ => part());
                    }

                    runs.Sort();
                    into[p] = Math.Max(runs[runs.Length / 2], 1e-6);
                }
            }

            int n = candidates.Count;
            var visits = new double[n, parts.Count, WidthRounds];
            Span<double> once = stackalloc double[parts.Count];
            if (!DeviceTimestamps)
            {
                // Timed from the host: every width visited in turns until the host's code is settled (TuneTiming.Warm
                // over the visits' whole time, the runtime compiling nothing for HostQuietMs), the rounds after.
                var settle = new double[parts.Count];
                TuneTiming.Warm(() =>
                {
                    long start = Stopwatch.GetTimestamp();
                    for (int i = 0; i < n; i++)
                    {
                        Visit(i, settle);
                    }

                    return (float)Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                }, maxMs: TuneTiming.HostWarmMaxMs, windowMs: 25f, quietMs: TuneTiming.HostQuietMs);
            }

            for (int round = 0; round < WidthRounds; round++)
            {
                for (int k = 0; k < n; k++)
                {
                    int i = round % 2 == 0 ? k : n - 1 - k;
                    Visit(i, once);
                    for (int p = 0; p < parts.Count; p++)
                    {
                        visits[i, p, round] = once[p];
                    }
                }
            }

            var times = new double[n, parts.Count];
            var refusedAt = new bool[n];
            var sorted = new double[WidthRounds];
            for (int i = 0; i < n; i++)
            {
                for (int p = 0; p < parts.Count; p++)
                {
                    for (int r = 0; r < WidthRounds; r++)
                    {
                        sorted[r] = visits[i, p, r];
                    }

                    Array.Sort(sorted);
                    times[i, p] = sorted[WidthRounds / 2];
                }

                // A width at which the driver refused a kernel (its work ran another variant or on the host) is not a
                // candidate: what it timed is not that width (VulkanBackend.Refusals.cs).
                refusedAt[i] = RefusedAtWidth(candidates[i]);
            }

            if (refusedAt.Any(r => r) && !refusedAt.All(r => r))           // refused at every width: it tells the widths nothing apart
            {
                for (int i = 0; i < candidates.Count; i++)
                {
                    if (refusedAt[i])
                    {
                        for (int p = 0; p < parts.Count; p++)
                        {
                            times[i, p] = double.PositiveInfinity;
                        }
                    }
                }
            }

            var scores = new double[candidates.Count];
            for (int p = 0; p < parts.Count; p++)
            {
                double best = double.MaxValue;
                for (int i = 0; i < candidates.Count; i++)
                {
                    best = Math.Min(best, times[i, p]);
                }

                for (int i = 0; i < candidates.Count; i++)
                {
                    scores[i] += Math.Log(times[i, p] / best) / parts.Count;
                }
            }

            // Each width's time against the fastest's (1 the fastest); the widths within 3 % of it tie (the fastest first),
            // and a tie is re-timed head to head: a visit's geometric mean of its parts' times, the least total wins.
            var ratios = new float[n];
            for (int i = 0; i < n; i++)
            {
                ratios[i] = double.IsPositiveInfinity(scores[i]) ? float.PositiveInfinity : (float)Math.Exp(scores[i]);
            }

            Span<int> tie = stackalloc int[n];
            int members = TuneTiming.TieSet(ratios, TuneTiming.Margin, tie);
            int chosen = tie[0];
            float[]? retimed = null;
            TuneRounds? rounds = null;                                     // a tie's head to head rounds, for the log
            if (members > 1)
            {
                var totals = new float[n];
                retimed = totals;
                float Geometric(int i)
                {
                    Span<double> partTimes = stackalloc double[parts.Count];
                    Visit(i, partTimes);
                    double logs = 0;
                    foreach (double t in partTimes)
                    {
                        logs += Math.Log(t);
                    }

                    float time = (float)Math.Exp(logs / partTimes.Length);
                    totals[i] += time;
                    return time;
                }

                rounds = TuneRounds.Settings();
                chosen = tie[TuneTiming.HeadToHead(tie[..members], Geometric, WidthHeadToHeadRounds, rounds)];
            }

            if (LogTuning)
            {
                // Each width's ratio to the fastest, and each round's (one visit's: the probe before took one), to show what
                // one visit's noise moves.
                var line = new System.Text.StringBuilder("idrak tune kernel width (rounds of visits A B C ... C B A, each width's geometric time over the fastest's): ");
                for (int i = 0; i < n; i++)
                {
                    line.Append(CultureInfo.InvariantCulture, $"{(i > 0 ? ", " : "")}{candidates[i]}={ratios[i]:F3} [");
                    for (int r = 0; r < WidthRounds; r++)
                    {
                        double logs = 0;
                        for (int p = 0; p < parts.Count; p++)
                        {
                            logs += Math.Log(visits[i, p, r] / BestOf(p)) / parts.Count;
                        }

                        line.Append(CultureInfo.InvariantCulture, $"{(r > 0 ? " " : "")}{Math.Exp(logs):F3}");
                    }

                    line.Append(']');
                }

                line.Append(CultureInfo.InvariantCulture, $" (the formula's {formula})");
                if (retimed is not null)
                {
                    line.Append(", tie");
                    for (int t = 0; t < members; t++)
                    {
                        line.Append(CultureInfo.InvariantCulture, $" {candidates[tie[t]]}");
                    }

                    line.Append(CultureInfo.InvariantCulture, $" re-timed head to head ({rounds?.Said}, totals ms:");
                    for (int t = 0; t < members; t++)
                    {
                        line.Append(CultureInfo.InvariantCulture, $" {candidates[tie[t]]}={retimed[tie[t]]:F3}");
                    }

                    line.Append(')');
                }

                Console.Error.WriteLine(line.Append(CultureInfo.InvariantCulture, $" -> {candidates[chosen]}").ToString());
            }

            return candidates[chosen];

            double BestOf(int p)
            {
                double best = double.MaxValue;
                for (int i = 0; i < n; i++)
                {
                    best = Math.Min(best, times[i, p]);
                }

                return best;
            }
        }
        finally
        {
            t_timing = timing;
            SetWidth(original);
            foreach (var storage in s)
            {
                storage?.Release();
            }

            // Nothing measured stays behind: the probe's blocks and pages, and the staging buffer its reads went through.
            ReleaseCachedMemory();
            lock (_gate)
            {
                if (_staging is not null)
                {
                    DestroyBlock(_staging);
                    _staging = null;
                    _stagingFilled = 0;
                }
            }
        }
    }
}
