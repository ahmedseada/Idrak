// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// The device's own clock (IDeviceTiming): two events of its own on the work stream around the queued runs, apart from the
// tuner's (a run that measures a choice inside them times with the tuner's own events), and the L2 the device reports.
internal sealed unsafe partial class CudaBackend : IDeviceTiming
{
    // The clock's events, made at its first use.
    private (IntPtr Start, IntPtr End) _clockEvents;

    double? IDeviceTiming.TimeQueued(Action run, int runs)
    {
        ArgumentNullException.ThrowIfNull(run);
        MakeCurrent();
        if (_clockEvents.Start == IntPtr.Zero)
        {
            Check(cuEventCreate(out var start, 0), nameof(cuEventCreate));
            Check(cuEventCreate(out var end, 0), nameof(cuEventCreate));
            _clockEvents = (start, end);
        }

        using (UseStream())
        {
            Check(cuEventRecord(_clockEvents.Start, _stream), nameof(cuEventRecord));
        }

        for (int i = 0; i < runs; i++)
        {
            run();
        }

        MakeCurrent();
        using (UseStream())
        {
            Check(cuEventRecord(_clockEvents.End, _stream), nameof(cuEventRecord));
        }

        Check(cuEventSynchronize(_clockEvents.End), nameof(cuEventSynchronize));
        Check(cuEventElapsedTime(out float ms, _clockEvents.Start, _clockEvents.End), nameof(cuEventElapsedTime));
        return ms;
    }

    long IDeviceTiming.LastCacheBytes => Math.Max(0, _limits.L2Bytes);
}
