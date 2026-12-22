// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

/// <summary>
/// The gate of a HIP device's streams, as CUDA's (CudaBackend's StreamGates): work on a stream (a launch, a copy, a fill, an
/// event, a wait) holds it for reading (<see cref="Use"/>); recording a graph holds it for writing from its begin to its end
/// (<see cref="BeginRecording"/>, <see cref="EndRecording"/>). A recording captures everything issued on its stream, so
/// another thread's work waits until the recording ends rather than landing in the graph, and two recordings on one device
/// never overlap; the recording thread's own work goes through (the gate is recursive). One gate a device ordinal, shared by
/// its backends (HipBackend.CreateSeparate: a simulated cluster's ranks carved from one device).
/// <para>
/// Unlike CUDA's, HIP's runtime is not left to keep two threads' work apart on one stream. A graph's replay holds the gate
/// for writing while its launch is queued (<see cref="Exclusive"/>), so its work enters the stream together, as CUDA's
/// one launch of a graph does. A copy between device memory and pageable host memory, with the wait that ends it, holds the
/// device's host copy lock (<see cref="HostCopy"/>), one such copy on the device at a time: the runtime stages those copies
/// itself, and two in flight on one stream at once (two threads decoding, one replaying a graph) faulted in the runtime's
/// own thread or delivered one thread's values to the other.
/// </para>
/// </summary>
internal sealed class HipStreamGate
{
    private readonly ReaderWriterLockSlim _gate = new(LockRecursionPolicy.SupportsRecursion);
    private readonly Lock _hostCopies = new();

    // The gates by device ordinal, made as asked (no HIP runtime needed to make one: tests use them without a device).
    private static HipStreamGate[] s_gates = [];
    private static readonly Lock s_gatesLock = new();

    /// <summary>The gate of the device of runtime ordinal <paramref name="ordinal"/> (the same object for every backend of it).</summary>
    internal static HipStreamGate Of(int ordinal)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(ordinal);
        var gates = Volatile.Read(ref s_gates);
        if (ordinal < gates.Length)
        {
            return gates[ordinal];
        }

        lock (s_gatesLock)
        {
            if (ordinal >= s_gates.Length)
            {
                var grown = new HipStreamGate[ordinal + 1];
                s_gates.CopyTo(grown, 0);
                for (int i = s_gates.Length; i < grown.Length; i++)
                {
                    grown[i] = new HipStreamGate();
                }

                Volatile.Write(ref s_gates, grown);
            }

            return s_gates[ordinal];
        }
    }

    /// <summary>Holds the gate for reading until disposed: waits while another thread records; the recording thread passes.</summary>
    internal Reading Use()
    {
        _gate.EnterReadLock();
        return new Reading(_gate);
    }

    /// <summary>Holds the gate for writing (a recording): waits until no other thread works on the device's streams or records.</summary>
    internal void BeginRecording() => _gate.EnterWriteLock();

    /// <summary>
    /// Holds the gate for writing until disposed (a graph's replay while its launch is queued: no other thread's work enters
    /// the stream among it); where this thread holds it for reading already (a hold that cannot be raised), for reading again.
    /// </summary>
    internal Holding Exclusive()
    {
        if (_gate.IsReadLockHeld && !_gate.IsWriteLockHeld)
        {
            _gate.EnterReadLock();
            return new Holding(_gate, Write: false);
        }

        _gate.EnterWriteLock();
        return new Holding(_gate, Write: true);
    }

    /// <summary>Holds the device's host copy lock until disposed: one copy between device memory and pageable host memory (with its wait) at a time.</summary>
    internal Lock.Scope HostCopy() => _hostCopies.EnterScope();

    /// <summary>Whether this thread holds the host copy lock now (tests).</summary>
    internal bool HostCopyHere => _hostCopies.IsHeldByCurrentThread;

    /// <summary>Ends this thread's recording (nothing where it holds none).</summary>
    internal void EndRecording()
    {
        if (_gate.IsWriteLockHeld)
        {
            _gate.ExitWriteLock();
        }
    }

    /// <summary>Whether this thread records now.</summary>
    internal bool RecordingHere => _gate.IsWriteLockHeld;

    /// <summary>Whether this thread holds the gate, for reading or writing (a lookup table placement then does not wait: HipBackend.LookupTables.cs).</summary>
    internal bool HeldHere => _gate.IsReadLockHeld || _gate.IsWriteLockHeld;

    /// <summary>A read hold of the gate (<see cref="Use"/>), released when disposed.</summary>
    internal readonly struct Reading(ReaderWriterLockSlim gate) : IDisposable
    {
        public void Dispose() => gate.ExitReadLock();
    }

    /// <summary>A hold of the gate (<see cref="Exclusive"/>: for writing, or for reading where it could not be raised), released when disposed.</summary>
    internal readonly record struct Holding(ReaderWriterLockSlim Gate, bool Write) : IDisposable
    {
        public void Dispose()
        {
            if (Write)
            {
                Gate.ExitWriteLock();
            }
            else
            {
                Gate.ExitReadLock();
            }
        }
    }
}
