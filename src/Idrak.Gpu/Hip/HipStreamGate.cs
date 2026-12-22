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
/// </summary>
internal sealed class HipStreamGate
{
    private readonly ReaderWriterLockSlim _gate = new(LockRecursionPolicy.SupportsRecursion);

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
}
