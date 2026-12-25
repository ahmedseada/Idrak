// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// The pool's idle give-back (PoolIdle, ComputeResources.GpuPoolIdle), as CUDA's: a size class of cached device blocks, or
// of pinned system blocks kept for reuse (coherent and not, each its own), that none has taken or given back for the idle
// time gives them back to the runtime. Kernels queued before a block was given back to the pool may still use it, and
// the stream is never waited for: a tick marks the classes idle then and records an event on the work stream, and a
// later tick, once the device has reached the event, frees the marked classes untouched since. Nothing is marked or
// freed while a graph is recorded, nor on a runtime without hipEventCreate, hipEventRecord and hipEventQuery.
internal sealed unsafe partial class HipBackend
{
    // The pool's classes' touched times and its timer (under the pool lock): the device pool's classes, then the pinned
    // host pool's (its two kinds: 2 · SizeClasses.Count more).
    private PoolIdle? _idleTrim;

    private PoolIdle IdleTrim => _idleTrim ??= new PoolIdle(3 * SizeClasses.Count, IdleTick);

    // The pool's cached device blocks by size class now (an outermost measurement's start: GiveBackMeasured).
    private int[] PoolCounts()
    {
        var counts = new int[SizeClasses.Count];
        lock (_pool)
        {
            for (int cls = 0; cls < counts.Length; cls++)
            {
                counts[cls] = _pool[cls]?.Count ?? 0;
            }
        }

        return counts;
    }

    // An outermost measurement ended (ComputeResources.TuningGivesBack): each size class of the device pool back to the
    // blocks it held when the measurement began (`before`), the blocks returned since (the top of each class's stack: the
    // candidates' outputs and scratch, the replays' operand copies) given back to the driver once the stream has finished
    // with them. Nothing while a graph is recorded (its freed blocks are the graph's).
    private void GiveBackMeasured(int[] before, string operation)
    {
        if (IsDisposed || Volatile.Read(ref _recordingThread) != 0)
        {
            return;
        }

        MakeCurrent();
        WaitStream();
        long freed = 0;
        lock (_pool)
        {
            for (int cls = 0; cls < before.Length; cls++)
            {
                while (_pool[cls] is { } bucket && bucket.Count > before[cls])
                {
                    var block = bucket.Pop();
                    Check(GiveToDriver(block.Pointer, BlockBytes(block.Capacity)), nameof(hipFree));
                    _deviceBlocks.Remove(block);
                    long bytes = BlockBytes(block.Capacity);
                    _memory.Freed(bytes);
                    freed += bytes;
                }
            }
        }

        if (LogTuning && freed > 0)
        {
            Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"idrak tune {operation} (its measurement's blocks given back: {freed / 1048576.0:F1} MiB; pool now {_memory.Usage})"));
        }
    }

    // The event the device must reach before the marked classes go (made at the first mark), whether one is recorded and
    // not yet reached, and each marked class's touched time when it was marked (-1: not marked).
    private IntPtr _idleEvent;
    private bool _idleMarked;
    private long[]? _idleMarks;

    // The timer fired (a thread of its own): the marked classes freed where the device reached the mark, the classes idle
    // now marked, the timer armed again for what is due next. A failure leaves the pool as it is.
    private void IdleTick()
    {
        long freed = 0;
        try
        {
            if (IsDisposed || hipEventCreate == null || hipEventRecord == null || hipEventQuery == null)
            {
                return;                                                    // no events: blocks kept until a release or a miss
            }

            MakeCurrent();
            using var use = UseStream();
            lock (_pool)
            {
                var trim = IdleTrim;
                trim.Fired();
                long now = Environment.TickCount64, idle = PoolIdle.IdleMilliseconds;
                if (trim.Disposed)
                {
                    return;
                }

                if (Volatile.Read(ref _recordingThread) != 0)
                {
                    trim.ArmBy(now + PoolIdle.FollowUpMilliseconds, now);    // a graph is recorded: after it
                    return;
                }

                int n = SizeClasses.Count, all = 3 * n;
                var marks = _idleMarks ??= NewMarks(all);
                if (_idleMarked)
                {
                    int reached = hipEventQuery(_idleEvent);
                    if (reached == ErrorNotReady)
                    {
                        trim.ArmBy(now + PoolIdle.FollowUpMilliseconds, now);    // the work before the mark still running
                        return;
                    }

                    Check(reached, nameof(hipEventQuery));
                    _idleMarked = false;
                    for (int cls = 0; cls < all; cls++)
                    {
                        if (marks[cls] >= 0 && trim.Touched(cls) == marks[cls])
                        {
                            freed += cls < n ? FreeDeviceClassLocked(cls) : FreeHostClassLocked(cls - n);
                        }

                        marks[cls] = -1;
                    }
                }

                Span<int> counts = stackalloc int[all];
                Span<long> touched = stackalloc long[all];
                Span<bool> due = stackalloc bool[all];
                for (int cls = 0; cls < all; cls++)
                {
                    counts[cls] = (cls < n ? _pool[cls]?.Count : _hostPool[cls - n]?.Count) ?? 0;
                    touched[cls] = trim.Touched(cls);
                }

                long next = PoolIdle.IdleClasses(touched, counts, now, idle, due);
                bool marked = false;
                for (int cls = 0; cls < all; cls++)
                {
                    if (due[cls])
                    {
                        marks[cls] = touched[cls];
                        marked = true;
                    }
                }

                if (marked)
                {
                    if (_idleEvent == IntPtr.Zero)
                    {
                        IntPtr made;
                        Check(hipEventCreate(&made), nameof(hipEventCreate));
                        _idleEvent = made;
                    }

                    Check(hipEventRecord(_idleEvent, _stream), nameof(hipEventRecord));
                    _idleMarked = true;
                    next = Math.Min(next, now + PoolIdle.FollowUpMilliseconds);
                }

                if (next != long.MaxValue)
                {
                    trim.ArmBy(next, now);
                }
            }
        }
        catch (Exception e) when (e is DeviceException or ObjectDisposedException)
        {
            return;                                                        // the pool as it is: the next operation reports it
        }

        if (freed > 0)
        {
            _memory.IdleGivenBack(freed);
        }
    }

    private static long[] NewMarks(int count)
    {
        var marks = new long[count];
        Array.Fill(marks, -1L);
        return marks;
    }

    // Every cached device block of class `cls` back to the runtime; the bytes. Under the pool lock, the device past every use of them.
    private long FreeDeviceClassLocked(int cls)
    {
        long bytes = 0;
        while (_pool[cls] is { Count: > 0 } bucket)
        {
            var block = bucket.Pop();
            long size = BlockBytes(block.Capacity);
            Check(GiveToDriver(block.Pointer, size), nameof(hipFree));
            _deviceBlocks.Remove(block);
            _memory.Freed(size);
            bytes += size;
        }

        return bytes;
    }

    // Every pooled pinned block at `index` (HostPoolIndex) back to the runtime; the bytes. Under the pool lock, the device
    // past every use of them.
    private long FreeHostClassLocked(int index)
    {
        long bytes = 0;
        while (_hostPool[index] is { Count: > 0 } bucket)
        {
            var block = bucket.Pop();
            long size = BlockBytes(block.Capacity);
            _hostBlocks.Remove(block);
            _memory.HostCachedBlocks(-size);
            Check(hipHostFree((void*)block.Host), nameof(hipHostFree));
            bytes += size;
        }

        return bytes;
    }
}
