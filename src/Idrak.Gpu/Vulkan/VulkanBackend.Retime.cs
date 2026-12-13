// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The owner's tie rule (2026-12-07, extended 2026-12-11) for a prompt's choices, as CUDA's CudaBackend.Retime.cs: every
// lane a cold measurement ties, whatever its dispatches, re-timed head to head where it is measured (TuneTiming.Choose)
// and again inside the real pass (PassRetimes), each use of the choice marked by a timestamp on the queue
// (VulkanBackend.Timing.cs). The measurement stores the winner of its head to head (run until the pass decides, and where
// it cannot) and the record holds the set's code; the decision replaces it and is stored.
internal sealed partial class VulkanBackend
{
    // The tie sets re-timed in the pass and their keys (by place), shared with a cluster rank that follows this backend.
    private PassRetimes _retimes = new();
    private VulkanTuneKey[] _retimeKeys = new VulkanTuneKey[PassRetimes.Capacity];

    // Opens the re-time of `lanes` (the tie set's values, the winner of the head to head where it was measured first) for
    // `key`: its code for the record, or null where no place is free, the device has no timestamps or this backend follows
    // another (that winner then stands).
    private int? OpenRetime(VulkanTuneKey key, int[] lanes)
    {
        if (_leader is not null || !DeviceTimestamps)
        {
            return null;
        }

        lock (_tuned)
        {
            _retimes.Alone = !VulkanHide.Process.RetimeTogether;           // IDRAK_VULKAN_HIDE's retime.alone: every set at a point samples
            int index = _retimes.Open(lanes);
            if (index < 0)
            {
                return null;
            }

            _passClock ??= new PassClock(this);
            _retimeKeys[index] = key;
            return PassRetimes.Code(index);
        }
    }

    // The value a record entry stands for: a tie set's code is its decided lane, else the winner of its head to head where it
    // was measured.
    private int RecordValue(int value) =>
        PassRetimes.IsCode(value, out int index) && _retimes.At(index) is { } set ? set.Value : value;

    // A use of tie set `index` (TryTuned found its code): where the pass can be marked, the lane its turn runs, the mark
    // written, the segments timed so far read and the sets ready decided (and stored); else the value it stands for.
    // Under the _tuned lock.
    private int RetimedUseLocked(int index)
    {
        var set = _retimes.At(index);
        if (set is null)
        {
            return -1;
        }

        if (_leader is not null || _passClock is null || !CanTune || t_firstRunsOf is not null)
        {
            return set.Value;                                                  // (a measurement's first runs are not the pass's uses)
        }

        int lane;
        lock (_gate)
        {
            lane = _retimes.Use(index, Dispatches, _passClock);
            _retimes.Drain(_passClock);
        }

        for (int ready; (ready = _retimes.Ready()) >= 0;)
        {
            var decided = _retimes.At(ready)!;
            var means = new float[decided.Lanes.Length];
            int groups = decided.Decide(means);
            var key = _retimeKeys[ready];
            if (LogTuning)
            {
                Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (tie re-timed in the pass: ") +
                    (groups == 0
                        ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"no complete group in {decided.Attempts} uses, the head to head's winner where it was measured")
                        : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{groups} group{(groups == 1 ? "" : "s")} of its uses A B B A, a segment's device time ") +
                            string.Join(", ", decided.Lanes.Select((l, i) => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{l}={1000f * means[i]:F1} us")))) +
                    $") -> {decided.Value}");
            }
        }

        if (_retimes.AllDecided)
        {
            // Every decision stored at once, on a thread of its own (a foreground one: the process waits for it), so the
            // pass they end in is not held up by the file.
            var stored = new List<(VulkanTuneKey Key, int Value)>();
            for (int i = 0; i < PassRetimes.Capacity; i++)
            {
                if (_retimes.At(i) is { } done)
                {
                    _tuned[_retimeKeys[i]] = done.Value;
                    stored.Add((_retimeKeys[i], done.Value));
                    _retimes.Release(i);
                }
            }

            new Thread(() => stored.ForEach(s => SaveTuning(s.Key, s.Value))) { IsBackground = false, Name = "idrak tuning save" }.Start();
        }

        return lane;
    }
}
