// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// The device's own clock (IDeviceTiming): two HIP events of its own on the device's stream around the queued runs, apart
// from the tuner's (a run that measures a choice inside them times with the tuner's own events); none where the runtime
// lacks events. The L2 the device reports.
internal sealed unsafe partial class HipBackend : IDeviceTiming
{
    // The clock's events, made at its first use.
    private (IntPtr Start, IntPtr End) _clockEvents;

    double? IDeviceTiming.TimeQueued(Action run, int runs)
    {
        ArgumentNullException.ThrowIfNull(run);
        if (hipEventCreate == null || hipEventRecord == null || hipEventSynchronize == null || hipEventElapsedTime == null)
        {
            return null;
        }

        using var use = UseStream();                                             // its events and runs: no recording begins among them
        MakeCurrent();
        if (_clockEvents.Start == IntPtr.Zero)
        {
            IntPtr start, end;
            Check(hipEventCreate(&start), nameof(hipEventCreate));
            Check(hipEventCreate(&end), nameof(hipEventCreate));
            _clockEvents = (start, end);
        }

        Check(hipEventRecord(_clockEvents.Start, _stream), nameof(hipEventRecord));
        for (int i = 0; i < runs; i++)
        {
            run();
        }

        MakeCurrent();
        Check(hipEventRecord(_clockEvents.End, _stream), nameof(hipEventRecord));
        Check(hipEventSynchronize(_clockEvents.End), nameof(hipEventSynchronize));
        float ms;
        Check(hipEventElapsedTime(&ms, _clockEvents.Start, _clockEvents.End), nameof(hipEventElapsedTime));
        return ms;
    }

    long IDeviceTiming.LastCacheBytes => Math.Max(0, DeviceLimits.L2CacheBytes);
}
