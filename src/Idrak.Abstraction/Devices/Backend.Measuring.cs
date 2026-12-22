// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

// A span in which a device's tuner measures nothing: the proof's cases run each lane themselves (StoredProductWay), so the
// products they run besides take a choice without measuring one for shapes no model runs.
public abstract partial class Backend
{
    // Spans of HoldMeasurements open on this device.
    private int _measurementsHeld;

    /// <summary>
    /// Holds this device's measured choices until the result is disposed: a choice asked meanwhile takes its standing one
    /// (measured, kept or lent) or, where it has none, its formula's, and nothing is measured or kept for it (a later ask,
    /// outside the span, measures it as usual). A device's proof holds them over its cases (DeviceProof). Spans nest.
    /// </summary>
    internal MeasurementHold HoldMeasurements()
    {
        Interlocked.Increment(ref _measurementsHeld);
        return new MeasurementHold(this);
    }

    /// <summary>Whether a span of <see cref="HoldMeasurements"/> is open on this device: its tuner then measures nothing.</summary>
    internal bool MeasurementsHeld => Volatile.Read(ref _measurementsHeld) > 0;

    /// <summary>A span of <see cref="HoldMeasurements"/>: disposing it ends the span.</summary>
    internal readonly struct MeasurementHold : IDisposable
    {
        private readonly Backend? _backend;

        internal MeasurementHold(Backend backend) => _backend = backend;

        /// <summary>Ends the span.</summary>
        public void Dispose()
        {
            if (_backend is { } backend)
            {
                Interlocked.Decrement(ref backend._measurementsHeld);
            }
        }
    }
}
