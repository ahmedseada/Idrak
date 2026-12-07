// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// The tuner's device times (VulkanBackend.KernelTuning.cs): timestamps written on the queue (vkCmdWriteTimestamp, one
// query pool: the pass's marks of PassRetimes, then the tuner's own pair), read in nanoseconds by the queue family's
// period and valid bits; the host's stopwatch around a drained queue only where the device reports no timestamps. The L2
// size, which Vulkan does not report, measured once by reading growing blocks twice (L2Bytes). Cold timings read twice
// the L2 before each timed run, so a product reads its weights from memory as a pass does.
internal sealed unsafe partial class VulkanBackend
{
    // The query pool (0: none, or not made yet), the nanoseconds a tick, the valid bits' mask; made at the first timing.
    private ulong _timestamps;
    private double _tickNs;
    private ulong _tickMask;
    private bool _timestampsTried;

    // The tuner's pair of timestamps, after the pass's marks.
    private const uint TimerStart = PassRetimes.Points, TimerEnd = PassRetimes.Points + 1, TimestampSlots = PassRetimes.Points + 2;

    // Each pass mark's batch (its number and fence: whether the device has passed it).
    private readonly ulong[] _markNumber = new ulong[PassRetimes.Points];
    private readonly ulong[] _markFence = new ulong[PassRetimes.Points];

    /// <summary>Whether the tuner times on the device (timestamps reported by the queue family), else the host's stopwatch.</summary>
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

    // Reads the first `floats` of `block` (all of it by default): the first pass of a sum, into partial sums of the tuner's
    // own (never the sums' shared scratch: a measurement may start inside an operation whose partial sums are queued
    // there, between its two passes). What a cold timing runs before each run, and the L2 probe's read.
    private void ReadThrough(Storage block, int floats = -1)
    {
        int n = floats < 0 ? block.Length : floats;
        Span<byte> push = stackalloc byte[4];
        Run("sum_partials", (uint)SumGroups(n), 1, 1, [block, _readPartials.Get(this, MostSumGroups)], new Push(push).I(n).Bytes);
    }

    private readonly KeptScratch _readPartials = new();

    // The L2 size in bytes (0 where it cannot be measured), measured once.
    private long _l2Bytes = -1;

    /// <summary>
    /// The L2 size the tuner rotates past and flushes (bytes; 0 where none is measured): Vulkan does not report it, so it is
    /// measured once, on the device's timestamps: blocks of 1 MiB doubling to 256 MiB (at most an eighth of the device's
    /// memory) are read twice (the median of 5), and the second read of a block the L2 holds runs faster per byte than
    /// one from memory; the L2 is the largest of the blocks from the smallest up that are all read again at least 1.5
    /// times as fast per byte as the slower of the two largest.
    /// </summary>
    internal long L2Bytes
    {
        get
        {
            if (_l2Bytes < 0)
            {
                _l2Bytes = MeasureL2();
                if (LogTuning)
                {
                    Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"idrak tune L2 of {Name}: {_l2Bytes >> 20} MiB as measured"));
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

        long most = Math.Min(256L << 20, Math.Min((long)_physical.Properties.MaxStorageBufferRange, DeviceMemoryBytes / 8));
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
            var perByte = new double[sizes.Count];
            for (int i = 0; i < sizes.Count; i++)
            {
                int floats = (int)(sizes[i] / sizeof(float));
                var times = new double[5];
                for (int r = 0; r < times.Length; r++)
                {
                    ReadThrough(block, floats);                            // brings it into the L2 as far as it fits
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
                perByte[i] = times[2] / sizes[i];
            }

            // From memory: the slower of the two largest blocks' rates; the L2: the run of blocks from the smallest read again
            // at least 1.5 times as fast per byte (a block timed slow by other work on the device ends the run, never
            // stretches it).
            double memory = Math.Max(perByte[^1], perByte[^2]);
            long l2 = 0;
            for (int i = 0; i < sizes.Count - 2 && perByte[i] * 1.5 < memory; i++)
            {
                l2 = sizes[i];
            }

            return l2;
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
