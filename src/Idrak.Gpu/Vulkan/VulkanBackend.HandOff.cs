// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Types;

namespace Idrak.Gpu.Vulkan;

// The workgroups' hand-off: the kernels whose workgroups hand each other their writes in one dispatch under the Vulkan
// memory model (the residual and norm pass's GroupedAddNorm, VulkanBackend.Many.cs; decoding attention's block lane,
// VulkanBackend.Blocks.cs) count the finished workgroups, and the last one reads what the others wrote. On one vendor's
// driver a workgroup's waves passed its barriers early in these kernels: the last workgroup's other waves read the count
// before it was written and left the norm to the waves that saw it, whose reductions then missed the others (NaN), and a
// stored model's logits came out not finite once the tuner picked a fused residual and norm lane. So when the device
// opens, a small residual and norm pass runs fused and as the rows dispatch then add_rms_norm_affine, and their y,
// residual + y and norm must have the same bits (as the "vulkan fused passes" test asks), a few times over; where they do
// not, the device offers neither kernel (Has(MemoryModel) answers false, as IDRAK_VULKAN_HIDE=memorymodel makes it), its
// telemetry says why, and the callers compose. The verdict is kept in the tuning cache under the device's driver identity
// (TuningKey), so the check runs once per driver. IDRAK_VULKAN_HANDOFF_CHECK=0 offers the kernels unchecked. The block
// lane has no check of its own: its lanes differ from the others' by float32's rounding, so no bits to compare, and it
// hands off the same way.
internal sealed partial class VulkanBackend
{
    /// <summary>The variable that turns the hand-off check off (0, false, off or no: the kernels offered unchecked).</summary>
    internal const string HandOffCheckVariable = "IDRAK_VULKAN_HANDOFF_CHECK";

    // The verdict's slot name in the tuning cache (its version after the slash, raised when the kernels it vouches for change:
    // 2 for the residual and norm pass's last workgroup holding its row, VulkanFeatures.AddNormHeld).
    private const string HandOffKey = "handoff-check/2";

    // The check's pass: one row of k columns by n rows of a zeroed weight (y is 0, residual + y the residual: the hand-off
    // is what it tests), over enough workgroups that several hand off; how many times it runs.
    private const int HandOffColumns = 256, HandOffRows = 1024, HandOffRuns = 3;

    // Whether the check failed (cached or now): the hand-off kernels are not offered.
    private bool _handOffRefused;

    /// <summary>
    /// The workgroups' hand-off on this device, for device listings: "checked", "cached", "refused: …" (the check failed,
    /// now or as cached), "unchecked (IDRAK_VULKAN_HANDOFF_CHECK=0)", "not checked: …", or "no Vulkan memory model".
    /// </summary>
    public string HandOffChoice { get; private set; } = "no Vulkan memory model";

    // Runs the check at the device's opening, after its kernel width is settled (the kernels it builds are at that width).
    private void CheckHandOff()
    {
        if (!Has(VulkanFeatures.MemoryModel))
        {
            return;
        }

        if (KernelsOff)
        {
            HandOffChoice = "not checked: kernels off";
            return;
        }

        if (Environment.GetEnvironmentVariable(HandOffCheckVariable) is { } setting
            && (setting.Trim() is "0" || setting.Trim().Equals("false", StringComparison.OrdinalIgnoreCase)
                || setting.Trim().Equals("off", StringComparison.OrdinalIgnoreCase) || setting.Trim().Equals("no", StringComparison.OrdinalIgnoreCase)))
        {
            HandOffChoice = $"unchecked ({HandOffCheckVariable}={setting.Trim()})";
            return;
        }

        string? cached = CachedChoices()[HandOffSlot];
        if (cached is "1")
        {
            HandOffChoice = "cached";
            return;
        }

        string? failure;
        if (cached is "0")
        {
            failure = "the check failed on this driver before (cached)";
        }
        else
        {
            long began = TuningBegan();
            int[]? pooled = TuningDepth == 1 && ComputeResources.TuningGivesBack ? PoolCounts() : null;   // an outermost measurement
            HandOffVerdict verdict;
            try
            {
                verdict = RunHandOffCheck(out failure);
            }
            finally
            {
                TuningMeasured("workgroup hand-off check", 1, began);
                if (pooled is not null)
                {
                    GiveBackMeasured(pooled, "workgroup hand-off check");
                }
            }

            if (verdict == HandOffVerdict.Unchecked)
            {
                HandOffChoice = "not checked: " + failure;               // offered as before the check (nothing it reads runs)
                return;
            }

            if (verdict != HandOffVerdict.Stopped)                        // a check that stopped is not kept: the next opening checks again
            {
                var choices = new string?[ChoiceSlots];
                choices[HandOffSlot] = verdict == HandOffVerdict.Sound ? "1" : "0";
                CacheChoices(choices);
            }

            if (verdict == HandOffVerdict.Sound)
            {
                HandOffChoice = "checked";
                return;
            }
        }

        _handOffRefused = true;
        HandOffChoice = "refused: " + failure;
        if (Telemetry.IsEnabled(TelemetryLevel.Devices))
        {
            Telemetry.DeviceFailed(new DeviceFailed("vulkan", "StoredMatMulAddRmsNorm",
                $"{Name}: the workgroups' hand-off failed its check ({failure}): the residual and norm pass and decoding attention's block lane are not offered, the callers compose them",
                RetriedOnHost: false, Hint: $"{HandOffCheckVariable}=0 offers them unchecked"));
        }
    }

    // The check's outcomes: every run's bits as the composition's; a run's not (what differed); nothing it reads runs a
    // fused place here; the check stopped by an error (refused for this process, not kept).
    private enum HandOffVerdict
    {
        Sound,
        Failed,
        Unchecked,
        Stopped,
    }

    // The check: Sound where every run's y, residual + y and norm have the bits of the rows dispatch then
    // add_rms_norm_affine at the first place that runs; otherwise why in `failure`.
    private HandOffVerdict RunHandOffCheck(out string? failure)
    {
        const int K = HandOffColumns, N = HandOffRows;
        const float Eps = 1e-6f, Offset = 1f;
        failure = null;
        // The check's products take the standing or the formula's choice: nothing measured for a shape no model runs
        // (Backend.HoldMeasurements, as the device's proof holds them), so no tuning cost at opening and no measurement's
        // kept scratch left behind.
        using var held = HoldMeasurements();
        var made = new List<Storage>();
        bool counted = _epilogueCount is not null;                       // the pass's workgroup count, made by its first run
        try
        {
            Storage Floats(int length)
            {
                var s = Allocate(length, zeroed: true);
                made.Add(s);
                return s;
            }

            foreach (var type in (ReadOnlySpan<IElementType>)[F16.Type, I8.Type, U8.Type])
            {
                if (ReaderOf(type.Description) is not { } reader)
                {
                    continue;
                }

                var x = Floats(K);
                var weight = Allocate(type, (long)N * K, zeroed: true);
                made.Add(weight);
                var (y, residual, sum, gain, normalized) = (Floats(N), Floats(N), Floats(N), Floats(N), Floats(N));
                var (ownY, ownSum, ownNormalized) = (Floats(N), Floats(N), Floats(N));
                var values = new float[N];
                for (int i = 0; i < N; i++)
                {
                    values[i] = (i % 17 - 8) * 0.125f + 0.0625f;                // a residual of mixed signs, no zero
                }

                Upload(values, residual);
                for (int i = 0; i < N; i++)
                {
                    values[i] = (i % 5 - 2) * 0.25f;                             // a gain around 0 (offset 1 adds one)
                }

                Upload(values, gain);
                if (!AddNormShape(x, weight, y, 1, N, K, residual, sum, gain, normalized, out var shapeReader, out long rowBytes, out int blocks))
                {
                    continue;
                }

                for (int place = 0; place < VulkanKernels.DescribedPlaces; place++)
                {
                    if (!RowsPlace(reader, place) || !StoredRowsLane(place, x, weight, ownY, 1, N, K))
                    {
                        continue;
                    }

                    AddRmsNormAffine(residual, ownY, ownSum, gain, ownNormalized, 1, N, Eps, Offset);
                    var (wantY, wantSum, wantNormalized) = (new float[N], new float[N], new float[N]);
                    Download(ownY, wantY);
                    Download(ownSum, wantSum);
                    Download(ownNormalized, wantNormalized);
                    var (gotY, gotSum, gotNormalized) = (new float[N], new float[N], new float[N]);
                    int ran = 0;
                    for (int run = 0; run < HandOffRuns; run++)
                    {
                        if (!RunAddNorm(1 + place, shapeReader, x, weight, y, 1, N, K, residual, sum, gain, normalized, Eps, Offset, rowBytes, blocks))
                        {
                            break;                                             // its kernel is not made here: the next place
                        }

                        ran++;
                        Download(y, gotY);
                        Download(sum, gotSum);
                        Download(normalized, gotNormalized);
                        if ((Differs("y", gotY, wantY) ?? Differs("residual + y", gotSum, wantSum) ?? Differs("the norm", gotNormalized, wantNormalized)) is { } what)
                        {
                            failure = string.Create(CultureInfo.InvariantCulture, $"{type.Name} at place {place}, run {run + 1}: {what}");
                            return HandOffVerdict.Failed;
                        }

                        Upload(new float[N], normalized);                      // the next run writes it again
                    }

                    if (ran > 0)
                    {
                        return HandOffVerdict.Sound;
                    }
                }
            }

            failure = "no type the check reads runs a fused place here";
            return HandOffVerdict.Unchecked;
        }
        catch (Exception ex) when (ex is DeviceException or InvalidOperationException)
        {
            failure = "the check stopped: " + ex.Message;
            return HandOffVerdict.Stopped;
        }
        finally
        {
            foreach (var s in made)
            {
                s.Release();
            }

            // The pass's workgroup count where the check's run made it: made again by the first real run, as without the
            // check.
            if (!counted && _epilogueCount is { } count)
            {
                count.Release();
                _epilogueCount = null;
            }

            // Nothing the check made stays behind, as the storage and width probes leave nothing: its blocks and pages,
            // its pass's count, and the staging buffer its copies went through.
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

        // What differs between got and want (its count and its first), or null where every bit agrees.
        static string? Differs(string name, float[] got, float[] want)
        {
            if (MemoryMarshal.Cast<float, int>(got).SequenceEqual(MemoryMarshal.Cast<float, int>(want)))
            {
                return null;
            }

            int count = 0, first = -1;
            for (int i = 0; i < got.Length; i++)
            {
                if (BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i]))
                {
                    count++;
                    first = first < 0 ? i : first;
                }
            }

            return string.Create(CultureInfo.InvariantCulture, $"{name}: {count} of {got.Length} values differ, the first at {first} ({got[first]:R} for {want[first]:R})");
        }
    }
}
