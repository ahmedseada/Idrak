// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using Idrak.Gpu.Cuda;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// HIP's measurements made as CUDA's and Vulkan's are (HipBackend.Tuning.cs):
// - Cold timings for a prompt's products (Tune's cold): a read of twice the device's L2 (its reported size,
//   CudaBackend.L2FlushFloats) by sum_f32 before each timed run, each run timed alone, at most 4 a timing
//   (CudaBackend.TimingRepeats); warm where the device reports no L2, the block does not fit, or sum_f32 is not loaded. A
//   cold choice's tie is re-timed in the real pass only where it was timed cold (CUDA's and Vulkan's inPass = pass &&
//   flush != 0); a warm-by-design choice's (a decoding step's, a few rows' group's) as before.
// - IDRAK_TUNE_BUSY: a calibration read of the same block timed as each measurement starts and ends against its idle
//   time (the median of 9 after a warm-up, at the first measurement); past three times its idle spread (at least 3 %)
//   the device was busy, and the choice is used in this process only (not saved) and measured again, at most
//   TuneTiming.BusyAttempts times. Past the limit at the start, the device is kept reading the block until it is back
//   within it, at most SettleMs. The same variable, rule and log words as CUDA's and Vulkan's.
// - The device's warm-up (WarmDevice): before a process's first measurement on the device, and the first after the device
//   ran nothing for TuneTiming.DeviceIdleMs (no launch nor replay), the calibration read is run in passes until its time
//   settles over TuneTiming.DeviceWarm's long windows (or its cap): a device still raising its clocks after idling (an
//   APU's, in steps) can hold a while part way up, which a measurement's own settle (25 ms, 5 ms windows within 3 %) takes
//   for settled, its first choices then measured at another clock than they run at. Where the read cannot run here, the
//   measurement's own candidates warm it with the same windows. Its device time goes on the measurement's log line.
internal sealed unsafe partial class HipBackend
{
    /// <summary>
    /// Refuse a measurement made while the device was busy and measure it again (IDRAK_TUNE_BUSY=1; off by default), as
    /// CUDA's and Vulkan's tuners do: a calibration read of twice the L2 is timed as each measurement starts and ends
    /// against its idle time, and past three times its idle spread (at least 3 %) the choice is used in this process only
    /// and measured again, at most <see cref="TuneTiming.BusyAttempts"/> times (a device busy through all of them leaves it
    /// unsaved).
    /// </summary>
    internal static bool BusyCheck = Environment.GetEnvironmentVariable("IDRAK_TUNE_BUSY") is "1" or "true";

    // The block cold timings and the calibration read: twice the L2, then sum_f32's partials and its result (kept).
    private readonly KeptScratch _flushBlock = new();

    // The calibration's idle time (us) and limit (a fraction), the time it took as the measurement started, and when it
    // last ran (a Stopwatch timestamp: a pause past BusyMs warms it up again).
    private float _calibrationIdle = float.NaN, _calibrationLimit, _calibrationStart = float.NaN;
    private long _calibratedAt;
    private const double BusyMs = 200, SettleMs = 2000;

    // The device's warm-up (WarmDevice): when the device last had work queued (Environment.TickCount64: a launch or a
    // replay), whether a measurement warmed it yet, and the latest measurement's warm-up for its log (device ms, NaN:
    // none; capped: it ran to TuneTiming.DeviceWarmMaxMs) or whether its candidates warm it (no calibration read here).
    private long _lastLaunchMs;
    private bool _deviceWarmedOnce, _deviceWarmCapped, _warmWithCandidates;
    private float _deviceWarmedMs = float.NaN;

    // Reads of the block a warm-up pass times (after an untimed lead read): enough that the host's wait between passes is
    // a small part of the device's time.
    private const int WarmPassReads = 4;

    /// <summary>
    /// Whether a measurement warms the device up first (<see cref="TuneTiming.DeviceWarm"/>): the first one
    /// (<paramref name="warmedBefore"/> false), or the first after the device ran nothing for <paramref name="idleMs"/>
    /// (now <paramref name="nowMs"/>, its latest work at <paramref name="lastLaunchMs"/>, Environment.TickCount64's).
    /// </summary>
    internal static bool DeviceWarmDue(bool warmedBefore, long nowMs, long lastLaunchMs, float idleMs = TuneTiming.DeviceIdleMs) =>
        !warmedBefore || nowMs - lastLaunchMs >= idleMs;

    // The device's warm-up before a measurement, where it is due (DeviceWarmDue): the calibration read in passes until it
    // settles (TuneTiming.DeviceWarm), or, where the read cannot run here, the measurement's candidates with the same
    // windows (_warmWithCandidates). Before the busy check's calibration and every run of the measurement.
    private void WarmDevice()
    {
        (_deviceWarmedMs, _deviceWarmCapped, _warmWithCandidates) = (float.NaN, false, false);
        if (!DeviceWarmDue(_deviceWarmedOnce, Environment.TickCount64, Volatile.Read(ref _lastLaunchMs)))
        {
            return;
        }

        _deviceWarmedOnce = true;
        using var use = UseStream();
        MakeCurrent();
        var (block, floats) = FlushBlock();
        if (block == 0)
        {
            _warmWithCandidates = true;
            return;
        }

        MakeTuneEvents();
        float spent = TuneTiming.DeviceWarm(() => WarmPass(block, floats));
        (_deviceWarmedMs, _deviceWarmCapped) = (spent, spent >= TuneTiming.DeviceWarmMaxMs);
    }

    // One pass of the device's warm-up: an untimed lead read of the block, then WarmPassReads reads between the tuner's
    // events (queued while the lead runs, so the device is kept busy); their device time (ms). The caller holds the stream.
    private float WarmPass(ulong block, int floats)
    {
        FlushRead(block, floats);
        Check(hipEventRecord(_tuneEvents.Start, _stream), nameof(hipEventRecord));
        for (int i = 0; i < WarmPassReads; i++)
        {
            FlushRead(block, floats);
        }

        Check(hipEventRecord(_tuneEvents.End, _stream), nameof(hipEventRecord));
        Check(hipEventSynchronize(_tuneEvents.End), nameof(hipEventSynchronize));
        float ms;
        Check(hipEventElapsedTime(&ms, _tuneEvents.Start, _tuneEvents.End), nameof(hipEventElapsedTime));
        return ms;
    }

    /// <summary>The floats of the flushing read's block for an L2 of <paramref name="l2Bytes"/> (twice the L2, CudaBackend.L2FlushFloats), 0 where none is reported or it would not fit a block; the block holds sum_f32's partials and result after them.</summary>
    internal static long FlushFloats(int l2Bytes)
    {
        long floats = CudaBackend.L2FlushFloats(l2Bytes);
        return floats > 0 && floats + SumBlocks + 1 < int.MaxValue ? floats : 0;
    }

    // The flushing read's block (address) and its floats, or (0, 0) where cold timings cannot run here (no L2 reported, no
    // sum_f32, no room: warm timings). Made before the measurement's runs, outside its timing.
    private (ulong Block, int Floats) FlushBlock()
    {
        long floats = FlushFloats(DeviceLimits.L2CacheBytes);
        if (floats <= 0 || Gcn(Kernel.SumF32) is null)
        {
            return (0, 0);
        }

        try
        {
            var block = _flushBlock.Get(this, (int)floats + SumBlocks + 1);
            return (P(block), (int)floats);
        }
        catch (ResourceLimitExceededException)
        {
            return (0, 0);                                                 // no room for it: warm timings
        }
    }

    // A read of the block's `floats` floats by sum_f32 (its partials and result in the block's tail): what empties the L2
    // before a cold run, and the calibration's read. On the work stream; the caller holds it (UseStream).
    private void FlushRead(ulong block, int floats)
    {
        var f = Gcn(Kernel.SumF32)!;
        uint blocks = (uint)Math.Min((floats + GcnKernels.RowThreads - 1) / GcnKernels.RowThreads, SumBlocks);
        ulong partials = block + (ulong)floats * sizeof(float), result = block + (ulong)(floats + SumBlocks) * sizeof(float);
        LaunchKernel(f, blocks, 1, block, result, partials, U(floats), F(1f));
    }

    // The tuner's events on the work stream, made the first time (the caller holds the stream: UseStream).
    private void MakeTuneEvents()
    {
        if (_tuneEvents.Start == IntPtr.Zero)
        {
            IntPtr start, end;
            Check(hipEventCreate(&start), nameof(hipEventCreate));
            Check(hipEventCreate(&end), nameof(hipEventCreate));
            _tuneEvents = (start, end);
        }
    }

    // IDRAK_TUNE_BUSY: the calibration as a measurement starts, the device kept reading until it is back within the limit
    // (at most SettleMs: after a model's load the clocks stay low through small kernels, a plateau TuneTiming.Warm's
    // settled test can take for settled). Nothing without IDRAK_TUNE_BUSY.
    private void CalibrateBefore()
    {
        if (!BusyCheck)
        {
            return;
        }

        var waited = Stopwatch.StartNew();
        float start = CalibrationTime();
        while (TuneTiming.Busy(start, start, _calibrationIdle, _calibrationLimit) && waited.Elapsed.TotalMilliseconds < SettleMs)
        {
            start = CalibrationTime();
        }

        _calibrationStart = start;
    }

    // The reason the device was busy during the measurement now kept, or null (always null without IDRAK_TUNE_BUSY).
    private string? CalibrateAfter()
    {
        if (!BusyCheck)
        {
            return null;
        }

        try
        {
            float end = CalibrationTime(), start = float.IsNaN(_calibrationStart) ? end : _calibrationStart;
            return TuneTiming.Busy(start, end, _calibrationIdle, _calibrationLimit)
                ? string.Create(CultureInfo.InvariantCulture,
                    $"calibration {start:F1} us at the start, {end:F1} at the end against {_calibrationIdle:F1} idle (+{100 * (Math.Max(start, end) / _calibrationIdle - 1f):F1} % past +{100 * _calibrationLimit:F1} %)")
                : null;
        }
        finally
        {
            _calibrationStart = float.NaN;
        }
    }

    // The calibration's time (us): the median of 3 reads of the block (the idle time and limit measured first, at the first
    // call; a warm-up first after a pause of BusyMs); NaN where the block cannot be read here (no busy test then).
    private float CalibrationTime()
    {
        using var use = UseStream();
        MakeCurrent();
        var (block, floats) = FlushBlock();
        if (block == 0)
        {
            return float.NaN;
        }

        MakeTuneEvents();
        float Once()
        {
            // A lead read first, untimed: the timed one is queued while it runs, so a host that launches late does not leave
            // the device idle inside the timing; only the device's own speed is timed.
            FlushRead(block, floats);
            Check(hipEventRecord(_tuneEvents.Start, _stream), nameof(hipEventRecord));
            FlushRead(block, floats);
            Check(hipEventRecord(_tuneEvents.End, _stream), nameof(hipEventRecord));
            Check(hipEventSynchronize(_tuneEvents.End), nameof(hipEventSynchronize));
            float ms;
            Check(hipEventElapsedTime(&ms, _tuneEvents.Start, _tuneEvents.End), nameof(hipEventElapsedTime));
            return 1000f * ms;
        }

        if (float.IsNaN(_calibrationIdle))
        {
            TuneTiming.Warm(() => Once() / 1000f);
            var idle = new float[9];
            for (int i = 0; i < idle.Length; i++)
            {
                idle[i] = Once();
            }

            Array.Sort(idle);
            _calibrationIdle = idle[4];
            _calibrationLimit = Math.Max(3f * (idle[^1] - idle[0]) / idle[4], 0.03f);
        }
        else if (Stopwatch.GetElapsedTime(Volatile.Read(ref _calibratedAt)).TotalMilliseconds >= BusyMs)
        {
            TuneTiming.Warm(() => Once() / 1000f);
        }

        var times = new float[3];
        for (int i = 0; i < times.Length; i++)
        {
            times[i] = Once();
        }

        Volatile.Write(ref _calibratedAt, Stopwatch.GetTimestamp());
        Array.Sort(times);
        return times[1];
    }
}
