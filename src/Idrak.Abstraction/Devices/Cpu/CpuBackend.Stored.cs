// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices.Cpu;

// Weights stored as their file lays them out on the CPU: the product by the described lane (CpuBackend.Lanes.cs), which
// reads any type from its description alone and writes no weight's value anywhere; where it does not read a weight (a
// description or a row length it has no plan for, a float32 weight), the default: the product reading W through its type
// as it packs it (y = x · Wᵀ, W [n, k]), in float64 where W's values need it.
internal sealed partial class CpuBackend
{
    // Float32 rows are read where they lie by the float32 product (CpuBackend.Lanes.cs, ProductOverRows: W's rows packed a
    // block at a time as it reads them), MatMul's sums; for a few rows of x faster than MatMul over the values transposed.
    // (The described lane read them faster for a decoding step's rows while they stayed in the cache, its sums in an order
    // of its own: not taken, so a float32 weight's outputs never hang on a measured choice.)
    public override bool StoredFloat32 => true;

    // The rate the CPU reads a type at is kept by the description (its CPU slot), as the lane's plan of it is.
    public override double ReadRate(TypeDescription description, Func<double> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        return description.CpuReadRate(measure);
    }

    // The CPU reads every type where it lives: its described lane, or the type's own reader a chunk at a time.
    public override bool Reads(TypeDescription description) => description is not null;

    public override void StoredMatMulKernel(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (m == 0 || n == 0)
        {
            return;
        }

        if (k == 0)
        {
            D(y).AsSpan(0, m * n).Clear();
            return;
        }

        if (StoredRouted(x, weight, y, m, n, k))
        {
            return;
        }

        if (weight is MappedStorage)
        {
            throw new NotSupportedException($"The CPU's described lane does not read this weight: rows of {k} values of its description, read from a file's mapping.");
        }

        BatchedMatMulKernel(x, weight, y, 1, m, n, k, false, true, 0f);
    }
}
