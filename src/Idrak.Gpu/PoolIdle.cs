// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction;

namespace Idrak.Gpu;

/// <summary>
/// The idle give-back of a CUDA, Vulkan or HIP device's pool of cached blocks (<see cref="ComputeResources.GpuPoolIdle"/>):
/// when each of its classes (a size class of device blocks, or of pinned system blocks) was last touched, a block taken
/// from it or given back to it, and the backend's one timer, one shot, armed only while a cached class can turn idle. Its
/// tick (the backend's) gives back the blocks of the classes untouched for the idle time that the device has finished
/// with, never waiting for the device; a running model's classes, taken and given back every step, stay. Every member but
/// <see cref="IdleMilliseconds"/> and <see cref="IdleClasses"/> runs under the backend's pool lock.
/// </summary>
internal sealed class PoolIdle(int classes, Action tick) : IDisposable
{
    /// <summary>
    /// The milliseconds a class stays cached untouched before its blocks go (ComputeResources.GpuPoolIdle: 30 seconds by
    /// default); 0: no idle give-back.
    /// </summary>
    public static long IdleMilliseconds => ComputeResources.GpuPoolIdle is not { } set ? DefaultIdleMilliseconds
        : set > TimeSpan.Zero ? (long)Math.Min(set.TotalMilliseconds, MostWaitMilliseconds) : 0;

    /// <summary>
    /// How soon a tick looks again where it left blocks the device had not finished with, or waits for the device to reach
    /// a mark (CUDA's and HIP's event): short against the idle time, long against a step.
    /// </summary>
    public const long FollowUpMilliseconds = 1_000;

    // As the CPU pool's: long against a running model's steps and a person's pause between requests, short against a model
    // released and never loaded again.
    private const long DefaultIdleMilliseconds = 30_000;

    // The longest wait the timer takes at once (a timer's limit is just under 2^32 ms).
    private const long MostWaitMilliseconds = uint.MaxValue - 1L;

    private readonly long[] _touched = new long[classes];
    private Timer? _timer;
    private long _due = long.MaxValue;

    /// <summary>Whether the backend is being disposed: the timer is gone and a tick does nothing.</summary>
    public bool Disposed { get; private set; }

    /// <summary>When class <paramref name="cls"/> was last touched (Environment.TickCount64).</summary>
    public long Touched(int cls) => _touched[cls];

    /// <summary>A block taken from class <paramref name="cls"/> now.</summary>
    public void Taken(int cls) => _touched[cls] = Environment.TickCount64;

    /// <summary>A block given back to class <paramref name="cls"/> now: touched, and the timer armed for the class's idle time where nothing is due sooner.</summary>
    public void Returned(int cls)
    {
        long now = Environment.TickCount64;
        _touched[cls] = now;
        if (IdleMilliseconds is var idle and > 0)
        {
            ArmBy(now + idle, now);
        }
    }

    /// <summary>Arms the timer for <paramref name="due"/> (Environment.TickCount64) unless it is armed sooner.</summary>
    public void ArmBy(long due, long now)
    {
        if (Disposed || due >= _due)
        {
            return;
        }

        _due = due;
        _timer ??= new Timer(static state => ((Action)state!)(), tick, Timeout.Infinite, Timeout.Infinite);
        _timer.Change(Math.Clamp(due - now, 0, MostWaitMilliseconds), Timeout.Infinite);
    }

    /// <summary>The tick has begun: the timer is no longer armed (the tick arms it again for what is due next).</summary>
    public void Fired() => _due = long.MaxValue;

    /// <summary>
    /// The classes holding blocks (<paramref name="counts"/>: each class's cached blocks) untouched for
    /// <paramref name="idle"/> milliseconds by <paramref name="now"/>, set in <paramref name="due"/>; returns when the next
    /// class holding blocks turns idle (long.MaxValue: none, or no idle time). The same decision every backend's tick takes.
    /// </summary>
    internal static long IdleClasses(ReadOnlySpan<long> touched, ReadOnlySpan<int> counts, long now, long idle, Span<bool> due)
    {
        long next = long.MaxValue;
        for (int cls = 0; cls < counts.Length; cls++)
        {
            due[cls] = false;
            if (idle <= 0 || counts[cls] == 0)
            {
                continue;
            }

            if (now - touched[cls] >= idle)
            {
                due[cls] = true;
            }
            else
            {
                next = Math.Min(next, touched[cls] + idle);
            }
        }

        return next;
    }

    /// <summary>The backend is being disposed: no tick does anything from now (under the pool lock, so a tick inside it ends first).</summary>
    public void Dispose()
    {
        Disposed = true;
        _timer?.Dispose();
        _timer = null;
    }
}
