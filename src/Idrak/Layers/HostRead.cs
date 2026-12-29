// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Idrak.Layers;

/// <summary>
/// A tensor's values read by the host in two steps: <see cref="Begin"/> queues the copy, <see cref="Values"/> waits for it
/// alone. Work queued between the two does not delay the values, and the device runs it while the host waits and works on
/// them. Only on a device that copies in the background (<see cref="Backend.CreateHostStaging"/>).
/// </summary>
internal sealed class HostRead : IDisposable
{
    // The buffers not in use, per backend: a pass reads one tensor at a time, so a process holds one or two, each as large as
    // the largest read it took.
    private static readonly ConditionalWeakTable<Backend, ConcurrentBag<IHostStaging>> s_free = [];

    private readonly ConcurrentBag<IHostStaging> _free;
    private readonly int _size;
    private IHostStaging? _staging;

    private HostRead(ConcurrentBag<IHostStaging> free, IHostStaging staging, int size) => (_free, _staging, _size) = (free, staging, size);

    /// <summary>Queues the read of <paramref name="tensor"/> (float32), or returns null where the device has no copies in the background.</summary>
    public static HostRead? Begin(Tensor tensor)
    {
        if (!ReferenceEquals(tensor.ElementType, ElementType.Float32))
        {
            return null;
        }

        var free = s_free.GetValue(tensor.Backend, static _ => []);
        if (free.TryTake(out var staging) && staging.SlotFloats < tensor.Size)
        {
            staging.Dispose();
            staging = null;
        }

        staging ??= tensor.Backend.CreateHostStaging(1, (int)Math.Min(BitOperations.RoundUpToPowerOf2((uint)tensor.Size), int.MaxValue));
        if (staging is null)
        {
            return null;
        }

        try
        {
            staging.Download(tensor.Storage, 0, 0, tensor.Size);
        }
        catch
        {
            staging.Dispose();
            throw;
        }

        return new HostRead(free, staging, tensor.Size);
    }

    /// <summary>Waits for the copy and returns the values; valid until <see cref="Dispose"/>.</summary>
    public ReadOnlySpan<float> Values()
    {
        var staging = _staging ?? throw new ObjectDisposedException(nameof(HostRead));
        staging.Wait(0);
        return staging.Slot(0)[.._size];
    }

    /// <summary>Gives the buffer to the next read (whose copy into it is queued after this one).</summary>
    public void Dispose()
    {
        if (_staging is { } staging)
        {
            _staging = null;
            _free.Add(staging);
        }
    }
}
