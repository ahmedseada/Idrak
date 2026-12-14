// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices.Cpu;

/// <summary>
/// The described lanes settled for one weight's products (CpuBackend.Chosen), held by the weight's storage itself: a
/// fixed array by the rows' class (CpuBackend.RowsClass), each lane with the vector paths, threads, generation and count
/// of decided ties it was settled under; under any other, the machine's record (CpuChoices) answers again. A tie's code
/// (CpuRetimes) stays through other ties' decisions until its own.
/// </summary>
internal sealed class ProductLanes
{
    // The rows' classes (exact up to 8, then powers of two up to 2^31).
    private const int RowsClasses = 40;

    private readonly Settled?[] _byRows = new Settled?[RowsClasses];

    private sealed record Settled(int Lane, CpuVectorPaths Vectors, int Threads, int Generation, int Decided);

    /// <summary>The lane (or a tie's code) settled at <paramref name="rows"/> for this generation and count of decided ties.</summary>
    public bool TryGet(int rows, int generation, int decided, out int lane)
    {
        if ((uint)rows < RowsClasses && Volatile.Read(ref _byRows[rows]) is { } settled && settled.Vectors == ComputeResources.CpuVectors
            && settled.Threads == ComputeResources.MaxCpuThreads && settled.Generation == generation
            && (settled.Decided == decided || CpuRetimes.IsCode(settled.Lane)))
        {
            lane = settled.Lane;
            return true;
        }

        lane = 0;
        return false;
    }

    /// <summary>Settles a lane (or a tie's code) at <paramref name="rows"/>.</summary>
    public void Keep(int rows, int generation, int decided, int lane)
    {
        if ((uint)rows < RowsClasses)
        {
            Volatile.Write(ref _byRows[rows], new Settled(lane, ComputeResources.CpuVectors, ComputeResources.MaxCpuThreads, generation, decided));
        }
    }
}
