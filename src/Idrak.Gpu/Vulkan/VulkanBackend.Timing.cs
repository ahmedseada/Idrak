// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// The tuner's device times (VulkanBackend.KernelTuning.cs): timestamps written on the queue (vkCmdWriteTimestamp, one
// query pool: the pass's marks of PassRetimes, then the tuner's own pair), read in nanoseconds by the queue family's
// period and valid bits; the host's stopwatch around a drained queue only where the device reports no timestamps. The L2
// size, which Vulkan does not report, measured once by reading growing blocks twice (L2Bytes). Cold timings read twice
// the L2 before each timed run, so a product reads its weights from memory as a pass does. The device's own clock
// (IDeviceTiming) takes a pair of timestamps of its own, after the tuner's (a run that measures a choice inside it times
// with the tuner's pair), and reports the L2 as measured.
internal sealed unsafe partial class VulkanBackend : IDeviceTiming
{
    // The query pool (0: none, or not made yet), the nanoseconds a tick, the valid bits' mask; made at the first timing.
    private ulong _timestamps;
    private double _tickNs;
    private ulong _tickMask;
    private bool _timestampsTried;

    // The tuner's pair of timestamps, after the pass's marks; then the clock's pair (IDeviceTiming); then a prompt's whole
    // pass's (VulkanBackend.Retime.cs: PassBegins, PassEnds).
    private const uint TimerStart = PassRetimes.Points, TimerEnd = PassRetimes.Points + 1, ClockStart = PassRetimes.Points + 2, ClockEnd = PassRetimes.Points + 3,
        PassStart = PassRetimes.Points + 4, PassEnd = PassRetimes.Points + 5, TimestampSlots = PassRetimes.Points + 6;

    // Each pass mark's batch (its number and fence: whether the device has passed it).
    private readonly ulong[] _markNumber = new ulong[PassRetimes.Points];
    private readonly ulong[] _markFence = new ulong[PassRetimes.Points];

    /// <summary>Whether the tuner times on the device (timestamps reported by the queue family, not hidden), else the host's stopwatch.</summary>
    internal bool DeviceTimestamps
    {
        get
        {
            lock (_gate)
            {
                return _timestamps != 0 || MakeTimestamps();
            }
        }
    }

    private bool MakeTimestamps()
    {
        if (_timestampsTried)
        {
            return false;
        }

        _timestampsTried = true;
        if (!_features.Has(VulkanFeatures.Timestamps))
        {
            return false;                                           // none, or hidden (IDRAK_VULKAN_HIDE=timestamps)
        }

        uint count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(_physical.Handle, ref count, null);
        var families = new VkQueueFamilyProperties[count];
        fixed (VkQueueFamilyProperties* f = families)
        {
            vkGetPhysicalDeviceQueueFamilyProperties(_physical.Handle, ref count, f);
        }

        uint bits = _physical.QueueFamily < count ? families[_physical.QueueFamily].TimestampValidBits : 0;
        float period = _physical.Properties.TimestampPeriod;
        if (bits == 0 || !(period > 0))
        {
            return false;
        }

        var info = new VkQueryPoolCreateInfo { SType = StructureQueryPoolCreateInfo, QueryType = QueryTypeTimestamp, QueryCount = TimestampSlots };
        if (vkCreateQueryPool(_device, &info, null, out ulong pool) != 0)
        {
            return false;
        }

        (_timestamps, _tickNs, _tickMask) = (pool, period, bits >= 64 ? ulong.MaxValue : (1UL << (int)bits) - 1);
        return true;
    }

    // Writes timestamp `slot` once the work recorded so far has run; `serial`: a barrier first, so the work after it starts
    // only then (the start of a timed run). Returns the batch it is in.
    private void WriteTimestamp(uint slot, bool serial)
    {
        lock (_gate)
        {
            var commands = Record([], 0, forceBarrier: serial);
            vkCmdResetQueryPool(commands, _timestamps, slot, 1);
            vkCmdWriteTimestamp(commands, StageBottomOfPipe, _timestamps, slot);
            if (slot < PassRetimes.Points)
            {
                (_markNumber[slot], _markFence[slot]) = (_batch.Number, _batch.Fence);
            }
        }
    }

    // The device time (ms) from timestamp `from` to `to`, both written and run.
    private double Elapsed(uint from, uint to)
    {
        ulong* ticks = stackalloc ulong[2];
        Check(vkGetQueryPoolResults(_device, _timestamps, from, 1, 8, ticks, 8, QueryResult64 | QueryResultWait), nameof(vkGetQueryPoolResults));
        Check(vkGetQueryPoolResults(_device, _timestamps, to, 1, 8, ticks + 1, 8, QueryResult64 | QueryResultWait), nameof(vkGetQueryPoolResults));
        return ((ticks[1] - ticks[0]) & _tickMask) * _tickNs / 1e6;
    }

    // Milliseconds of `count` runs of one candidate on the device: back to back between two timestamps, or (`flush`: a
    // storage of twice the L2) each run alone after a read of it, the read outside the timing. The host's stopwatch
    // around a drained queue where there are no timestamps.
    private double TimeRuns(int candidate, int count, Action<int> run, Storage? flush = null)
    {
        if (!DeviceTimestamps)
        {
            Synchronize();
            var watch = Stopwatch.StartNew();
            for (int i = 0; i < count; i++)
            {
                run(candidate);
            }

            Synchronize();
            return watch.Elapsed.TotalMilliseconds;
        }

        double total = 0;
        for (int i = 0; i < count; i++)
        {
            if (flush is not null)
            {
                ReadThrough(flush);
            }

            if (i == 0 || flush is not null)
            {
                WriteTimestamp(TimerStart, serial: true);
            }

            run(candidate);
            if (i == count - 1 || flush is not null)
            {
                WriteTimestamp(TimerEnd, serial: false);
                lock (_gate)
                {
                    SubmitAndWait();
                }

                total += Elapsed(TimerStart, TimerEnd);
            }
        }

        return total;
    }

    double? IDeviceTiming.TimeQueued(Action run, int runs)
    {
        ArgumentNullException.ThrowIfNull(run);
        if (!DeviceTimestamps)
        {
            return null;                                                   // none, or hidden: the caller times from the host
        }

        WriteTimestamp(ClockStart, serial: true);
        for (int i = 0; i < runs; i++)
        {
            run();
        }

        WriteTimestamp(ClockEnd, serial: false);
        lock (_gate)
        {
            SubmitAndWait();
        }

        return Elapsed(ClockStart, ClockEnd);
    }

    long IDeviceTiming.LastCacheBytes => Math.Max(0, L2Bytes);

    // Reads the first `floats` of `block` (all of it by default): the first pass of a sum, into partial sums of the tuner's
    // own (never the sums' shared scratch: a measurement may start inside an operation whose partial sums are queued
    // there, between its two passes). What a cold timing runs before each run, and the L2 probe's read.
    private void ReadThrough(Storage block, int floats = -1)
    {
        int n = floats < 0 ? block.Length : floats;
        Span<byte> push = stackalloc byte[4];
        Run(VulkanKernels.SumPartialsKernel, (uint)SumGroups(n), 1, 1, [block, _readPartials.Get(this, MostSumGroups)], new Push(push).I(n).Bytes);
    }

    private readonly KeptScratch _readPartials = new();

    // The L2 size in bytes (0 where it cannot be measured), measured once.
    private long _l2Bytes = -1;

    // Whether a read of twice the L2 `l2` fits one storage this backend binds (a cold timing's read before each run, the
    // busy check's calibration): else the timings are warm, as where no L2 is measured.
    private bool FlushFits(long l2) => l2 > 0 && 2 * l2 / sizeof(float) < int.MaxValue && 2 * l2 <= MaxStorageBytes;

    /// <summary>
    /// The L2 size the tuner rotates past and flushes (bytes; 0 where none is measured): Vulkan does not report it, so it is
    /// measured once, on the device's timestamps: blocks of 1 MiB doubling to 256 MiB (at most an eighth of the device's
    /// memory) are read twice (the median of 9), and the second read of a block the L2 holds runs faster per byte than
    /// one from memory; each block's bytes are rated by its time's step from the block half its size (a read's fixed cost
    /// taken out). A step is read only where it is resolved: its spread (the two blocks' interquartile times over their
    /// bytes' difference) under a quarter of the memory's rate, so a small block's step, mostly its fixed cost's jitter,
    /// neither ends nor makes the L2. The L2 is the largest block whose resolved step is at least 1.5 times as fast per
    /// byte as memory (the two largest blocks' steps), no resolved slow step below it. A probe is disturbed (other work on
    /// the device: a probe under contention can read no L2 at all where one alone reads it) where those two memory steps
    /// differ by more than a quarter or a resolved step is not positive; the probe runs again until two undisturbed probes
    /// agree (at most eight), so no 0 is kept from a disturbed one (ProbeL2). The doubling only brackets the knee: an L2
    /// between two powers of two read as the lower one, and a read of twice that left part of the L2 warm. So each probe
    /// resolves the knee inside its bracket in steps of an eighth of it (Refined), and the L2 is the knee's upper end: the
    /// first step past the largest block the L2 holds, within an eighth above it, the margin a flush of twice it keeps. The
    /// probe is a measurement: the choices its reads need (the sum kernel's subgroup size) keep what is known or their
    /// default inside it, as a measurement's timed runs do (t_timing), so it runs once a backend. Asked outside a measurement
    /// (IDeviceTiming.LastCacheBytes: the model step's widths), its first read measured that choice, whose cold timing asked
    /// for the L2 still being probed and probed it again inside it: two probes a process, the inner one's reading then
    /// measured over (one backend: VulkanBackend.Get's, the only one a process makes but a test's or a simulated cluster's).
    /// </summary>
    internal long L2Bytes
    {
        get
        {
            if (_l2Bytes < 0)
            {
                bool timing = t_timing;
                t_timing = true;
                try
                {
                    _l2Bytes = MeasureL2();
                }
                finally
                {
                    t_timing = timing;
                }

                if (LogTuning)
                {
                    Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"idrak tune L2 of {Name}: {_l2Bytes / 1048576.0:0.###} MiB as measured"));
                }
            }

            return _l2Bytes;
        }
    }

    private long MeasureL2()
    {
        if (!DeviceTimestamps)
        {
            return 0;
        }

        long most = Math.Min(256L << 20, Math.Min(MaxStorageBytes, DeviceMemoryBytes / 8));   // a block this backend binds
        if (most < 2L << 20)
        {
            return 0;
        }

        var sizes = new List<long>();
        for (long s = 1L << 20; s <= most; s *= 2)
        {
            sizes.Add(s);
        }

        Storage? block = null;
        try
        {
            block = Allocate((int)(sizes[^1] / sizeof(float)), zeroed: true);

            // The clocks settled first (TuneTiming.Warm: the largest block read until its times settle): an idle device's
            // first reads run at its lowest clocks, and the first block timed (1 MiB) then read again slower than the 2 MiB
            // block's whole time, which ended the run of fast blocks before it began.
            TuneTiming.Warm(() =>
            {
                WriteTimestamp(TimerStart, serial: true);
                ReadThrough(block);
                WriteTimestamp(TimerEnd, serial: false);
                lock (_gate)
                {
                    SubmitAndWait();
                }

                return (float)Elapsed(TimerStart, TimerEnd);
            });

            // Probes until two undisturbed ones agree (at most eight): an undisturbed probe's size is kept, a disturbed one's
            // never; where none agree, the size the undisturbed probes found most often (the larger on a tie); where every
            // probe was disturbed, the largest size any found (a disturbance slows reads, it makes no L2), else 0.
            var found = new long[8];
            int kept = 0;
            long largest = 0;
            for (int attempt = 0; attempt < found.Length; attempt++)
            {
                var (l2, disturbed) = ProbeL2(block, sizes);
                largest = Math.Max(largest, l2);
                if (disturbed)
                {
                    continue;
                }

                if (kept > 0 && found[kept - 1] == l2)
                {
                    return l2;
                }

                found[kept++] = l2;
            }

            long often = largest;
            for (int a = 0, seen = 0; a < kept; a++)
            {
                int count = 0;
                for (int b = 0; b < kept; b++)
                {
                    count += found[b] == found[a] ? 1 : 0;
                }

                if (count > seen || count == seen && found[a] > often)
                {
                    (often, seen) = (found[a], count);
                }
            }

            return often;
        }
        catch (Exception e) when (e is OutOfMemoryException or ResourceLimitExceededException)
        {
            return 0;
        }
        finally
        {
            block?.Release();
        }
    }

    // One L2 probe over `sizes` (MeasureL2): each block read twice, the second read timed (the median of 9, its spread the
    // interquartile range); the L2 it finds and whether it was disturbed.
    private (long L2, bool Disturbed) ProbeL2(Storage block, List<long> sizes)
    {
        var whole = new double[sizes.Count];
        var spread = new double[sizes.Count];
        for (int i = 0; i < sizes.Count; i++)
        {
            (whole[i], spread[i]) = SecondRead(block, sizes[i]);
        }

        // A read's time is a fixed cost (its dispatch and the timestamps' barrier, which outweighs a small block's bytes from
        // the L2) plus its bytes' cost, so each block's own bytes are rated by the step from the
        // block half its size (the fixed cost taken out): (time[i] - time[i - 1]) / (size[i] - size[i - 1]), resolved where
        // its spread over those bytes is under a quarter of memory's rate (the slower of the two largest blocks' steps).
        var step = new double[sizes.Count];
        var resolved = new bool[sizes.Count];
        for (int i = 1; i < sizes.Count; i++)
        {
            step[i] = (whole[i] - whole[i - 1]) / (sizes[i] - sizes[i - 1]);
        }

        double memory = Math.Max(step[^1], step[^2]), other = Math.Min(step[^1], step[^2]);
        bool disturbed = !(other > 0) || memory > 1.25 * other;
        for (int i = 1; i < sizes.Count; i++)
        {
            resolved[i] = (spread[i] + spread[i - 1]) / (sizes[i] - sizes[i - 1]) < memory / 4;
            disturbed |= resolved[i] && !(step[i] > 0);
        }

        long l2 = 0;
        for (int i = 1; i < sizes.Count - 2; i++)
        {
            if (!resolved[i])
            {
                continue;
            }

            if (step[i] * 1.5 >= memory)
            {
                break;
            }

            l2 = sizes[i];
        }

        long bracket = l2;
        if (!disturbed && l2 > 0)
        {
            l2 = Refined(block, l2, memory);
        }

        if (LogTuning)
        {
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            Console.Error.WriteLine("idrak tune L2 probe (ns a MiB: the second read's whole time, its step from the block before, * where resolved): " + string.Join(", ",
                sizes.Select((s, i) => string.Create(inv,
                    $"{s >> 20} MiB {whole[i] / s * 1e6 * (1 << 20):F1} / {(i == 0 ? "-" : (step[i] * 1e6 * (1 << 20)).ToString("F1", inv) + (resolved[i] ? "*" : ""))}")))
                + string.Create(inv, $"; held up to {bracket >> 20} MiB, the knee's upper end {l2 / 1048576.0:0.###} MiB{(disturbed ? ", disturbed (not kept)" : "")}"));
        }

        return (l2, disturbed);
    }

    // The knee inside (low, 2 · low], `low` the largest block of the doubling the L2 held: blocks of low + j · low / 8 (j = 1
    // .. 8), each read twice and its second read timed (SecondRead), each one's bytes past low rated by the step of its time
    // from low's (low's own read timed again beside them, so the fixed cost of a read is taken out). The first block whose
    // step is not 1.5 times as fast a byte as memory's (`memory`, ms a byte) is the knee's upper end, returned: the largest
    // block the L2 holds lies within an eighth of low below it. 2 · low where every step reads from the L2.
    private long Refined(Storage block, long low, double memory)
    {
        double start = SecondRead(block, low).Median;
        long step = low / 8 / sizeof(float) * sizeof(float);
        for (int j = 1; j <= 8 && step > 0; j++)
        {
            long size = low + j * step;
            if ((SecondRead(block, size).Median - start) / (size - low) * 1.5 >= memory)
            {
                return size;
            }
        }

        return 2 * low;
    }

    // The second of two reads of the first `bytes` of `block` timed (ms; the median of 9, and the spread of its middle five),
    // the first bringing them into the L2 as far as it holds them.
    private (double Median, double Spread) SecondRead(Storage block, long bytes)
    {
        int floats = (int)(bytes / sizeof(float));
        var times = new double[9];                                         // (5 let one slow read of a block end the run)
        for (int r = 0; r < times.Length; r++)
        {
            ReadThrough(block, floats);                                    // brings it into the L2 as far as it fits
            WriteTimestamp(TimerStart, serial: true);
            ReadThrough(block, floats);
            WriteTimestamp(TimerEnd, serial: false);
            lock (_gate)
            {
                SubmitAndWait();
            }

            times[r] = Elapsed(TimerStart, TimerEnd);
        }

        Array.Sort(times);
        return (times[4], times[6] - times[2]);
    }

    // The device's memory (its device-local heaps), for the probe's bound.
    private long DeviceMemoryBytes
    {
        get
        {
            ulong bytes = 0;
            var memory = _physical.Memory;
            for (int heap = 0; heap < (int)memory.MemoryHeapCount; heap++)
            {
                if ((memory.HeapFlags(heap) & HeapDeviceLocal) != 0)
                {
                    bytes = Math.Max(bytes, memory.HeapSize(heap));
                }
            }

            return (long)Math.Min(bytes, long.MaxValue);
        }
    }

    // The pass's marks on the queue (PassRetimes): timestamps; a mark is passed once its batch's fence has signalled.
    private sealed class PassClock(VulkanBackend backend) : IPassClock
    {
        public void Mark(int slot) => backend.WriteTimestamp((uint)slot, serial: false);

        public bool Reached(int slot)
        {
            ulong number = backend._markNumber[slot];
            return number <= backend._completed || number < backend._recording && vkGetFenceStatus(backend._device, backend._markFence[slot]) == 0;
        }

        public float Between(int from, int to) => (float)backend.Elapsed((uint)from, (uint)to);

        public void Await(int slot)
        {
            lock (backend._gate)
            {
                if (backend._markNumber[slot] >= backend._recording)
                {
                    backend.Submit();
                }

                backend.WaitUntil(backend._markNumber[slot]);
            }
        }
    }

    private PassClock? _passClock;

    // Frees the query pool (the backend's disposal).
    private void FreeTimestamps()
    {
        if (_timestamps != 0)
        {
            vkDestroyQueryPool(_device, _timestamps, null);
            _timestamps = 0;
        }
    }
}
