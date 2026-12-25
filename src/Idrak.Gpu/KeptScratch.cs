// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Gpu;

/// <summary>
/// Device memory that one kind of work writes and reads within its own queued work (the split partial sums of a few-row
/// product, added by its last block or by a reduction queued right after it): one block kept and reused in queue
/// order, as the pool would hand the same block back on the next call anyway, so a decoding step allocates no storage for
/// it. A larger piece replaces the block and the one outgrown stays alive, unreleased: work recorded into a graph, and
/// work other threads have queued, may still use it (shapes repeat, so it grows a few times and then stays).
/// </summary>
internal sealed class KeptScratch
{
    private readonly Lock _gate = new();
    private Storage? _current;
    private List<Storage>? _outgrown;

    // The block a measurement grew past the kept one (Get with `measuring`) and the ones it outgrew: released when the
    // measurement ends (EndMeasuring), so a candidate's scratch for a lane the run may never choose is not kept past it.
    private Storage? _measured;
    private List<Storage>? _measuredOutgrown;

    /// <summary>
    /// A block of at least <paramref name="length"/> floats for work inside a device's measurement (<paramref name="measuring"/>,
    /// work no graph records): the kept block where it is large enough, else one kept only until <see cref="EndMeasuring"/>;
    /// outside a measurement, <see cref="Get(Backend, int)"/>.
    /// </summary>
    public Storage Get(Backend backend, int length, bool measuring)
    {
        if (!measuring)
        {
            return Get(backend, length);
        }

        var current = Volatile.Read(ref _current);
        if (current is not null && current.Length >= length)
        {
            return current;
        }

        lock (_gate)
        {
            if (_measured is { } measured && measured.Length >= length)
            {
                return measured;
            }

            var grown = backend.Allocate(length, zeroed: false);
            if (_measured is not null)
            {
                (_measuredOutgrown ??= []).Add(_measured);
            }

            _measured = grown;
            return grown;
        }
    }

    /// <summary>The floats of the kept block (0: none yet; tests).</summary>
    public int KeptLength => Volatile.Read(ref _current)?.Length ?? 0;

    /// <summary>
    /// The blocks a measurement grew (<see cref="Get(Backend, int, bool)"/>) given back to their device's pool, once the
    /// measurement has ended: the work queued on them runs first, in the queue's order.
    /// </summary>
    public void EndMeasuring()
    {
        lock (_gate)
        {
            _measured?.Release();
            _measured = null;
            foreach (var outgrown in _measuredOutgrown ?? [])
            {
                outgrown.Release();
            }

            _measuredOutgrown = null;
        }
    }

    /// <summary>A block of at least <paramref name="length"/> floats on <paramref name="backend"/>, kept for the next call.</summary>
    public Storage Get(Backend backend, int length)
    {
        var current = Volatile.Read(ref _current);
        if (current is not null && current.Length >= length)
        {
            return current;
        }

        lock (_gate)
        {
            current = _current;
            if (current is not null && current.Length >= length)
            {
                return current;
            }

            var grown = backend.Allocate(length, zeroed: false);
            if (current is not null)
            {
                (_outgrown ??= []).Add(current);
            }

            Volatile.Write(ref _current, grown);
            return grown;
        }
    }
}
