// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction.Devices.Cpu;

// The CPU kernels' scratch: each worker's own pinned buffers (CpuWorker), handed to the parallel loop's body by the crew
// (a buffer set its caller's and each member's) or rented for a thread outside it; given back when idle.
internal sealed partial class CpuBackend
{
    /// <summary>
    /// One worker's pinned scratch buffers, grown as asked and kept for the worker: an operand's ranges read through its type
    /// and a kernel's working rows (<see cref="RangeSlots"/> slots: <see cref="TypedRanges"/>, <see cref="WorkRow"/>,
    /// <see cref="RowsIn"/>'s gathered rows, <see cref="TypedInOut"/>), an operation's staged typed inputs
    /// (<see cref="TypedInput"/>, 4 slots), float64 chunks (8 slots: slot 3 is <see cref="ReadDoubles"/>' own) and an
    /// attention row's scores. Used by one thread at a time: the crew's caller or one of its members during a call (the
    /// crew holds one each, <see cref="CpuRanges"/>), or whoever rented it (<see cref="RentWorker"/>, given back with
    /// <see cref="ReturnWorker"/>). Pinned, so a kernel holds a pointer into a buffer while it reads it.
    /// </summary>
    internal sealed unsafe class CpuWorker
    {
        private const int StageSlots = 4, DoubleSlots = 8;

        private readonly float[]?[] _ranges = new float[RangeSlots][];
        private readonly float[]?[] _stage = new float[StageSlots][];
        private readonly double[]?[] _doubles = new double[DoubleSlots][];
        private float[]? _scores;

        /// <summary>
        /// Whether the worker runs a parallel call's chunks (the crew's caller or member, a thread pool helper): a loop
        /// started inside its body and handed it (CpuRanges.Run's <c>within</c>) runs its chunks in order on it.
        /// </summary>
        public bool Inside { get; internal set; }

        /// <summary>The bytes its buffers hold.</summary>
        public long Held { get; private set; }

        // When it was last given back to the pool (Environment.TickCount64): a worker idle in the pool that long gives its
        // buffers back (TrimWorkers).
        internal long Returned;

        /// <summary>Buffer <paramref name="slot"/> (0 to <see cref="RangeSlots"/> - 1) of ranges and working rows, at least <paramref name="count"/> floats.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float* Ranges(int slot, long count)
        {
            var buffer = _ranges[slot];
            if (buffer is null || buffer.Length < count)
            {
                buffer = GrowRanges(slot, count);
            }

            return (float*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(buffer));
        }

        /// <summary>The array of ranges slot <paramref name="slot"/>, at least <paramref name="count"/> floats (kernels written over managed arrays).</summary>
        public float[] RangesArray(int slot, long count)
        {
            var buffer = _ranges[slot];
            return buffer is null || buffer.Length < count ? GrowRanges(slot, count) : buffer;
        }

        /// <summary>A working row (slot 0 to 3) of at least <paramref name="count"/> floats: a kernel's partial sums kept across the ranges it reads.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float* WorkRow(int slot, long count) => Ranges(8 + slot, count);

        /// <summary>Staging slot <paramref name="slot"/> (0 to 3) of a typed input, at least <paramref name="count"/> floats (at least <paramref name="least"/> when made).</summary>
        public float* Stage(int slot, long count, long least)
        {
            var buffer = _stage[slot];
            if (buffer is null || buffer.Length < count)
            {
                _stage[slot] = buffer = Allocate<float>(buffer, Math.Max(count, least));
            }

            return (float*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(buffer));
        }

        /// <summary>Float64 slot <paramref name="slot"/> (0 to 7), at least <paramref name="count"/> values.</summary>
        public double* Doubles(int slot, long count)
        {
            var buffer = _doubles[slot];
            if (buffer is null || buffer.Length < count)
            {
                _doubles[slot] = buffer = Allocate<double>(buffer, Math.Max(count, ChunkValues));
            }

            return (double*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(buffer));
        }

        /// <summary>An attention row's scores, at least <paramref name="count"/> floats.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float[] Scores(int count)
        {
            var buffer = _scores;
            if (buffer is null || buffer.Length < count)
            {
                _scores = buffer = Allocate<float>(buffer, Math.Max(count, 256));
            }

            return buffer;
        }

        /// <summary>Drops every buffer (its owner holds the worker, so none is in use); returns the bytes they held.</summary>
        internal long Release()
        {
            long held = Held;
            Array.Clear(_ranges);
            Array.Clear(_stage);
            Array.Clear(_doubles);
            _scores = null;
            Held = 0;
            if (held > 0)
            {
                Interlocked.Add(ref WorkerPool.Held, -held);
            }

            return held;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private float[] GrowRanges(int slot, long count)
        {
            if (count > int.MaxValue)
            {
                throw new NotSupportedException($"The CPU reads {count} values of an operand at once: past one buffer.");
            }

            return _ranges[slot] = Allocate<float>(_ranges[slot], Math.Max(count, 256));
        }

        // A new pinned buffer of `count` values in place of `old` (dropped), counted among the workers' held bytes and
        // flagged for the CPU pool's idle trim (WorkerPool.Grown: the pool's next give-back arms its timer).
        [MethodImpl(MethodImplOptions.NoInlining)]
        private T[] Allocate<T>(T[]? old, long count) where T : unmanaged
        {
            if (count > int.MaxValue)
            {
                throw new NotSupportedException($"The CPU's scratch of {count} values: past one buffer.");
            }

            var buffer = GC.AllocateUninitializedArray<T>((int)count, pinned: true);
            long grown = (long)buffer.Length * sizeof(T) - (old is null ? 0 : (long)old.Length * sizeof(T));
            Held += grown;
            Interlocked.Add(ref WorkerPool.Held, grown);
            WorkerPool.Grown = true;
            return buffer;
        }
    }

    // The workers' shared state, a class of its own: the code a kernel runs (CpuCode's walk of it, a choice's fingerprint)
    // reads these and nothing of the pool's (its timer, its trims), which the walk would follow into every operation.
    private static class WorkerPool
    {
        // Workers for threads outside the crew (a call while another caller holds the crew, its thread pool helpers, a loop
        // run in order, an operation's serial part), taken and put back by index: no lock, nothing allocated once warm.
        public static readonly CpuWorker?[] Workers = new CpuWorker?[2 * Math.Max(1, Environment.ProcessorCount)];

        // The bytes every worker's buffers hold (the crew's, the pool's and those rented now).
        public static long Held;

        // Whether a worker's buffer grew since a pool's give-back last saw it: that give-back arms the CPU's own backend's
        // idle trim (CpuBackend.Return, ArmScratchTrim).
        public static volatile bool Grown;
    }

    /// <summary>The bytes the CPU kernels' scratch buffers hold now, every worker's together (the crew's, the pool's, those rented).</summary>
    internal static long ScratchBytes => Volatile.Read(ref WorkerPool.Held);

    /// <summary>A worker of the pool's (or a new one), for one thread until <see cref="ReturnWorker"/>; <paramref name="inside"/>: it runs a parallel call's chunks.</summary>
    internal static CpuWorker RentWorker(bool inside = false)
    {
        var workers = WorkerPool.Workers;
        for (int i = 0; i < workers.Length; i++)
        {
            if (Volatile.Read(ref workers[i]) is not null && Interlocked.Exchange(ref workers[i], null) is { } worker)
            {
                worker.Inside = inside;
                return worker;
            }
        }

        return new CpuWorker { Inside = inside };
    }

    /// <summary>Gives <paramref name="worker"/> back to the pool (its buffers kept for the next renter until idle; dropped where the pool is full).</summary>
    internal static void ReturnWorker(CpuWorker worker)
    {
        worker.Inside = false;
        worker.Returned = Environment.TickCount64;
        var workers = WorkerPool.Workers;
        for (int i = 0; i < workers.Length; i++)
        {
            if (Volatile.Read(ref workers[i]) is null && Interlocked.CompareExchange(ref workers[i], worker, null) is null)
            {
                return;
            }
        }

        worker.Release();                                                  // no room: its buffers are the runtime's
    }

    /// <summary>A worker rented for a scope (<c>using var lease = LeaseWorker();</c>): an operation's serial part, a loop's body on the thread pool.</summary>
    internal readonly ref struct WorkerLease(CpuWorker worker)
    {
        /// <summary>The rented worker.</summary>
        public readonly CpuWorker Worker = worker;

        /// <summary>Gives the worker back.</summary>
        public void Dispose() => ReturnWorker(Worker);
    }

    /// <summary>A worker rented until the lease is disposed.</summary>
    internal static WorkerLease LeaseWorker() => new(RentWorker());

    /// <summary>
    /// Frees the buffers of the workers idle for <paramref name="idle"/> milliseconds by <paramref name="now"/> (the crew's
    /// when no call has run on it that long and none runs now, the pool's given back that long ago); every one free when
    /// <paramref name="idle"/> is 0 or less (an explicit release). Returns the bytes freed, and in <paramref name="next"/>
    /// when the next of them turns idle (long.MaxValue: none holds any).
    /// </summary>
    internal static long TrimWorkers(long now, long idle, out long next)
    {
        bool all = idle <= 0;
        next = long.MaxValue;
        long freed = CpuRanges.TrimCrew(now, idle, ref next);
        var workers = WorkerPool.Workers;
        for (int i = 0; i < workers.Length; i++)
        {
            if (Volatile.Read(ref workers[i]) is not { Held: > 0 } worker)
            {
                continue;
            }

            if (!all && now - worker.Returned < idle)
            {
                next = Math.Min(next, worker.Returned + idle);
            }
            else if (Interlocked.CompareExchange(ref workers[i], null, worker) == worker)
            {
                freed += worker.Release();                                 // taken out first: nobody rents it meanwhile
                _ = Interlocked.CompareExchange(ref workers[i], worker, null);   // put back empty (dropped where its place was taken meanwhile)
            }
        }

        // Workers rented now (or a crew in a call) still hold theirs: looked at again an idle time on.
        if (!all && ScratchBytes > 0)
        {
            next = Math.Min(next, now + idle);
        }

        return freed;
    }
}
