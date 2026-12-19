// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Devices;

// The input's gradient through a weight kept as stored: x · Wᵀ's backward, dx += dy · W, W read by its description alone
// (blocks, rows with their scales, any per-element type), never widened. tools/operations/generate.py reads this file
// after Backend.Digits.cs: its operations come after every other in the slot order.
public abstract partial class Backend
{
    /// <summary>
    /// dx [m, k] += dy [m, n] · W, W [n, k] stored as <paramref name="weight"/>: n rows of k values read by its description
    /// (<see cref="Storage.Description"/>) alone, never widened into a copy (the input's gradient through x · Wᵀ). dy and dx
    /// are float32; each output adds its n terms in W's row order, one fused multiply-add a term.
    /// </summary>
    public virtual void StoredGradientKernel(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        using var h = new HostCall(this, Ops.StoredGradient);
        Cpu.CpuBackend.Instance.StoredGradient(h[dy], h[weight], h[dx], m, n, k);
    }
}
