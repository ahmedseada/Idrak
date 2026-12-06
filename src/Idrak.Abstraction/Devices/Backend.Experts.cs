// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Devices;

// The mixture-of-experts products over experts whose weights are kept as stored (Backend.Routing.cs's over rows grouped
// by expert, the offsets RouteTopK wrote read where they are): each expert's projections [n, k] of its own type, read
// through its description by the device's product of stored weights (StoredMatMul's lanes), never widened. Their default
// bodies are the host fallback; a device without kernels of its own for them (RoutesStoredExperts false) leaves such a
// mixture to its host routing, each expert's own layers over its rows. tools/operations/generate.py reads this file after
// Backend.Routes.cs: these operations come after every other in the slot order.
public abstract partial class Backend
{
    /// <summary>
    /// The gate and up projections of a mixture's experts kept as stored, over rows grouped by expert, and their gated
    /// activation: for each expert e, rows offsets[e] to offsets[e + 1] of x [rows, k] (the offsets as
    /// <see cref="RouteTopK"/> writes them, read where they are; no expert has more than <paramref name="most"/> rows) give
    /// those rows of hidden [rows, n] = act(x·gate_eᵀ) · (x·up_eᵀ), gate_e and up_e stored as their checkpoint stores them
    /// ([n, k] of their type, every gate of one description and every up of one), act as <see cref="GatedActivation"/>'s
    /// <paramref name="activation"/>. Each expert's rows hold what the device's product of stored weights
    /// (<see cref="StoredMatMul"/>) by one of its lanes over just those rows, then <see cref="GatedActivation"/>, give.
    /// </summary>
    public virtual void ExpertStoredGatedPairKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Gate, Storage Up)> experts, Storage hidden,
        int rows, int most, int k, int n, int activation)
    {
        using var h = new HostCall(this, nameof(ExpertStoredGatedPair));
        var onExperts = new (Storage Gate, Storage Up)[experts.Length];
        for (int i = 0; i < experts.Length; i++)
        {
            onExperts[i] = (h[experts[i].Gate], h[experts[i].Up]);
        }

        Cpu.CpuBackend.Instance.ExpertStoredGatedPair(h[x], h[offsets], onExperts, h[hidden], rows, most, k, n, activation);
    }

    /// <summary>
    /// The products of a mixture's experts kept as stored, over rows grouped by expert: for each expert e, rows offsets[e]
    /// to offsets[e + 1] of x [rows, k] (the offsets as <see cref="RouteTopK"/> writes them, read where they are; no expert
    /// has more than <paramref name="most"/> rows) give those rows of y [rows, n] = x·weight_eᵀ, weight_e stored as its
    /// checkpoint stores it ([n, k] of its type, every expert's of one description). Each expert's rows hold what the
    /// device's product of stored weights (<see cref="StoredMatMul"/>) by one of its lanes over just those rows gives.
    /// </summary>
    public virtual void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<Storage> experts, Storage y, int rows, int most, int k, int n)
    {
        using var h = new HostCall(this, nameof(ExpertStoredMatMul));
        var onExperts = new Storage[experts.Length];
        for (int i = 0; i < experts.Length; i++)
        {
            onExperts[i] = h[experts[i]];
        }

        Cpu.CpuBackend.Instance.ExpertStoredMatMul(h[x], h[offsets], onExperts, h[y], rows, most, k, n);
    }

    /// <summary>
    /// Whether this device runs the mixture-of-experts operations over experts kept as stored (<see cref="RouteTopK"/>,
    /// <see cref="ExpertStoredGatedPair"/> and <see cref="ExpertStoredMatMul"/>) with kernels of its own. Where it does not, a
    /// mixture of such experts reads its routing back and runs each expert's own layers over its rows (counted as a host
    /// fallback of <see cref="RouteTopK"/>), the experts' weights never copied.
    /// </summary>
    public bool RoutesStoredExperts =>
        OwnsKernel(OperationIndex.RouteTopK) && OwnsKernel(OperationIndex.ExpertStoredGatedPair) && OwnsKernel(OperationIndex.ExpertStoredMatMul);
}
