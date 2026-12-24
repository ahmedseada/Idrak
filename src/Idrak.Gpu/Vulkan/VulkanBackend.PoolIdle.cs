// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;

namespace Idrak.Gpu.Vulkan;

// The pool's idle give-back (PoolIdle, ComputeResources.GpuPoolIdle): a size class whose cached blocks none has taken or
// given back for the idle time gives them back to the driver, and the pages left empty go with them (on a device sharing
// the system's memory, back to the system). A block goes once the device has finished the work using it (its last use
// at or below the batches known finished, those read from their fences without waiting); one still in flight waits for
// a later tick, and one used by the batch being recorded sends that batch to the device. Nothing is freed while a graph
// is recorded (its freed blocks are the graph's).
internal sealed unsafe partial class VulkanBackend
{
    // The pool's classes' touched times and its timer (under the pool lock).
    private PoolIdle? _idleTrim;

    private PoolIdle IdleTrim => _idleTrim ??= new PoolIdle(SizeClasses.Count, IdleTick);

    // A split's partial sums held while a measurement runs (PartialSums), and its lock.
    private Storage? _measuredParts;
    private readonly Lock _partsGate = new();

    // The storage of a split's partial sums (`values` floats: planes · m · n; Described.Prompt's split lanes). Outside a
    // measurement, a block of its own from the pool. While one runs on this thread, its candidates (run one after another,
    // in queue order) share one storage, grown to the largest any asks: each candidate's own size kept in the pool until the
    // measurement ended would add up (a model's head over a prompt: hundreds of MiB a plane, one size a split), on a device
    // sharing the system's memory the system's. A storage grown past goes straight back to the driver first (Discard: the
    // two are never held at once); the one held is released when the outermost measurement ends (ReleaseMeasuredParts).
    // The caller releases what it gets.
    private Storage PartialSums(long values)
    {
        if (TuningDepth == 0)
        {
            return Allocate((int)values, zeroed: false);
        }

        Storage? grown;
        lock (_partsGate)
        {
            if (_measuredParts is { } kept && kept.Length >= values)
            {
                kept.AddRef();                                             // the caller's reference; the field keeps its own
                return kept;
            }

            (grown, _measuredParts) = (_measuredParts, null);
        }

        if (grown is not null)
        {
            Discard(grown);                                                // the smaller one gone before the larger is made
        }

        var fresh = Allocate((int)values, zeroed: false);
        fresh.AddRef();
        Storage? raced;
        lock (_partsGate)
        {
            (raced, _measuredParts) = (_measuredParts, fresh);
        }

        raced?.Release();                                                  // another measurement's, set meanwhile
        return fresh;
    }

    // The outermost measurement ended: the partial sums it held released (into the pool, which GiveBackMeasured then trims).
    private void ReleaseMeasuredParts()
    {
        Storage? held;
        lock (_partsGate)
        {
            (held, _measuredParts) = (_measuredParts, null);
        }

        held?.Release();
    }

    // Releases `storage` and gives its block straight back to the driver once the device has finished the work queued on
    // it, not to the pool (a size no later work takes); one another reference still holds goes to the pool as any.
    private void Discard(Storage storage)
    {
        var block = ((VulkanStorage)storage).Block;
        storage.Release();
        if (block is null)
        {
            return;
        }

        lock (_gate)
        {
            if (IsDisposed || _capture is not null)
            {
                return;
            }

            WaitFor(block);                                                // the work queued on it finished first
            bool freed = false;
            lock (_pool)
            {
                int cls = SizeClasses.Below(block.Capacity);
                if (_pool[cls] is { Count: > 0 } bucket && ReferenceEquals(bucket.Peek(), block))
                {
                    bucket.Pop();
                    DestroyBlock(block);
                    _memory.Freed(BlockBytes(block.Capacity));
                    freed = true;
                }
            }

            if (freed)
            {
                FreeEmptyPages();
            }
        }
    }

    // The pool's cached blocks by size class now (an outermost measurement's start: GiveBackMeasured).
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

    // An outermost measurement ended (ComputeResources.TuningGivesBack): each size class of the pool back to the blocks it
    // held when the measurement began (`before`), the blocks returned since (the top of each class's stack: the candidates'
    // outputs and scratch, the replays' operand copies and graphs' blocks) given back to the driver once the device has
    // finished the work on them, and the pages left empty with them. Nothing while a graph is recorded (its freed blocks are
    // the graph's).
    private void GiveBackMeasured(int[] before, string operation)
    {
        long freed = 0;
        lock (_gate)
        {
            if (IsDisposed || _capture is not null)
            {
                return;
            }

            SubmitAndWait();
            lock (_pool)
            {
                for (int cls = 0; cls < before.Length; cls++)
                {
                    while (_pool[cls] is { } bucket && bucket.Count > before[cls])
                    {
                        var block = bucket.Pop();
                        DestroyBlock(block);
                        long bytes = BlockBytes(block.Capacity);
                        _memory.Freed(bytes);
                        freed += bytes;
                    }
                }
            }

            if (freed > 0)
            {
                FreeEmptyPages();
            }
        }

        if (LogTuning && freed > 0)
        {
            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"idrak tune {operation} (its measurement's blocks given back: {freed / 1048576.0:F1} MiB; pool now {_memory.Usage})"));
        }
    }

    // The timer fired (a thread of its own): what the idle time and the device allow given back, the timer armed again
    // for what is due next. A failure leaves the pool as it is (the next operation reports a lost device).
    private void IdleTick()
    {
        long freed = 0;
        try
        {
            lock (_gate)
            {
                if (IsDisposed)
                {
                    return;
                }

                bool capturing = _capture is not null, submit = false;
                if (!capturing)
                {
                    RetireFinished();
                }

                long now = Environment.TickCount64, idle = PoolIdle.IdleMilliseconds;
                lock (_pool)
                {
                    var trim = IdleTrim;
                    trim.Fired();
                    if (trim.Disposed)
                    {
                        return;
                    }

                    if (capturing)
                    {
                        trim.ArmBy(now + PoolIdle.FollowUpMilliseconds, now);    // a graph is recorded: after it
                        return;
                    }

                    Span<int> counts = stackalloc int[SizeClasses.Count];
                    Span<long> touched = stackalloc long[SizeClasses.Count];
                    Span<bool> due = stackalloc bool[SizeClasses.Count];
                    for (int cls = 0; cls < counts.Length; cls++)
                    {
                        (counts[cls], touched[cls]) = (_pool[cls]?.Count ?? 0, trim.Touched(cls));
                    }

                    long next = PoolIdle.IdleClasses(touched, counts, now, idle, due);
                    var left = new List<VulkanBlock>();
                    for (int cls = 0; cls < due.Length; cls++)
                    {
                        if (!due[cls] || _pool[cls] is not { } bucket)
                        {
                            continue;
                        }

                        left.Clear();
                        while (bucket.Count > 0)
                        {
                            var block = bucket.Pop();
                            if (block.LastUse <= _completed)
                            {
                                DestroyBlock(block);
                                long bytes = BlockBytes(block.Capacity);
                                _memory.Freed(bytes);
                                freed += bytes;
                            }
                            else
                            {
                                submit |= block.LastUse == _recording;             // in the batch being recorded: sent below
                                left.Add(block);
                            }
                        }

                        for (int i = left.Count - 1; i >= 0; i--)
                        {
                            bucket.Push(left[i]);                                  // in their order, for a later tick
                        }

                        if (left.Count > 0)
                        {
                            next = Math.Min(next, now + PoolIdle.FollowUpMilliseconds);
                        }
                    }

                    if (next != long.MaxValue)
                    {
                        trim.ArmBy(next, now);
                    }
                }

                if (submit)
                {
                    Submit();                                                      // not waited for: its fence read next time
                }

                if (freed > 0)
                {
                    FreeEmptyPages();
                }
            }
        }
        catch (Exception e) when (e is DeviceException or ObjectDisposedException)
        {
            return;                                                                // the pool as it is: the next operation reports it
        }

        if (freed > 0)
        {
            _memory.IdleGivenBack(freed);
        }
    }
}
