// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices.Cpu;

namespace Idrak.Abstraction.Devices;

// Weights kept in their file's format: the product of a weight stored as a registered element type (a GGUF
// block format, float8 or int8 codes with scales) expanded a tile at a time inside the kernel, and the whole matrix
// expanded to float32. A device that runs them with kernels of its own says so for each type (SupportsStoredType, by default
// from its capabilities); a load expands weights of other types at load for it, so the host
// fallbacks below run only for a caller that asks for them. tools/operations/generate.py reads this file after
// Backend.Elements.cs: its operations come after those in the slot order.
public abstract partial class Backend
{
    /// <summary>
    /// Whether this device runs the operations over values kept as stored (<see cref="StoredMatMul"/> and those after it, and
    /// where the type has an <see cref="ElementType.Encoder"/> a key/value cache's) with kernels of its own for
    /// <paramref name="type"/>: what a load, a cache, experts and an embedding table ask before they keep values of the type
    /// (<see cref="Generation.WeightStorage.Multiplies"/>, which also counts an app's registered kernels), and make them float32 where
    /// the answer is no. By default what <see cref="Capabilities"/> say: any type that widens to float32
    /// (<see cref="BackendCapabilities.StoresAnyFormat"/>), one that describes its blocks
    /// (<see cref="BackendCapabilities.StoresDecodedFormats"/>), or one named (<see cref="BackendCapabilities.StoredFormats"/>). A device
    /// that makes its kernels from the description overrides it to say no where a type's own does not fit it (a program that
    /// takes more registers than the device has). The answer for a type does not change while the device lives.
    /// </summary>
    public virtual bool SupportsStoredType(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        var capabilities = Capabilities;

        // Kernels chosen by name read the format the library knows by it: an app's type registered under a built-in's name, with
        // a layout of its own, is not the one they read.
        return type.ToFloat32 is not null && (capabilities.StoresAnyFormat || (capabilities.StoresDecodedFormats && type.Decoder is not null)
            || (capabilities.StoredFormats.Contains(type.Name) && (ElementTypes.Default(type.Name) is not { } known || ReferenceEquals(known, type))));
    }

    /// <summary>
    /// y [m, n] = x [m, k] · W, W [k, n] stored as <paramref name="weight"/>: n rows of k values of its element type
    /// (<see cref="Storage.ElementType"/>, which widens them to float32), each value times its scale from
    /// <paramref name="scales"/> as <paramref name="layout"/> places them (minus its zero point from
    /// <paramref name="zeros"/> first, when given), as <see cref="ExpandStored"/> expands them. Every element of y is what
    /// <see cref="MatMul"/> gives over the expanded weights, bit for bit (the same values, each element one FMA chain over k
    /// from zero on the CPU): the weights are expanded a tile of outputs at a time, never whole.
    /// </summary>
    public virtual void StoredMatMulKernel(Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y, int m, int n, int k, StoredScales layout)
    {
        using var h = new HostCall(this, nameof(StoredMatMul));
        CpuBackend.Instance.StoredMatMul(h[x], h[weight], h.Maybe(scales), h.Maybe(zeros), h[y], m, n, k, layout);
    }

    /// <summary>
    /// w [k, n] = the float32 weights of <paramref name="weight"/> (n stored rows of k values of its element type, as
    /// <see cref="StoredMatMul"/> reads them), transposed to the layer's [inputs, outputs]: each value widened by its type,
    /// then (value − zero) · scale where <paramref name="scales"/> are given (the value times its scale without zero
    /// points), in float32, as the stores compute them when they read the weights as float32.
    /// </summary>
    public virtual void ExpandStoredKernel(Storage weight, Storage? scales, Storage? zeros, Storage w, int n, int k, StoredScales layout)
    {
        using var h = new HostCall(this, nameof(ExpandStored));
        CpuBackend.Instance.ExpandStored(h[weight], h.Maybe(scales), h.Maybe(zeros), h[w], n, k, layout);
    }

    /// <summary>
    /// dx [m, k] += g [m, n] · Wᵀ, W [k, n] stored as <see cref="StoredMatMul"/> reads it: the input's gradient of a stored
    /// product. Every element is what <c>BatchedMatMul(g, W, dx, 1, m, k, n, false, true, 1)</c> gives over the expanded weights
    /// on this device where its product's sums do not depend on how it is cut (on the CPU bit for bit). The weights are
    /// expanded a tile of inputs at a time (whole blocks of every row), never whole.
    /// </summary>
    public virtual void StoredMatMulTransposedKernel(Storage g, Storage weight, Storage? scales, Storage? zeros, Storage dx, int m, int n, int k, StoredScales layout)
    {
        using var h = new HostCall(this, nameof(StoredMatMulTransposed));
        CpuBackend.Instance.StoredMatMulTransposed(h[g], h[weight], h.Maybe(scales), h.Maybe(zeros), h[dx], m, n, k, layout);
    }

    /// <summary>
    /// Embedding lookup from a stored table: y[i, :] = row indices[i] of <paramref name="weight"/> [vocabulary, dim], widened and
    /// scaled as <see cref="ExpandStored"/> does (without its transposition).
    /// </summary>
    public virtual void StoredGatherKernel(Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim, int vocabulary, StoredScales layout)
    {
        using var h = new HostCall(this, nameof(StoredGather));
        CpuBackend.Instance.StoredGather(h[weight], h.Maybe(scales), h.Maybe(zeros), h[indices], h[y], count, dim, vocabulary, layout);
    }

    /// <summary>
    /// <see cref="ExpertMatMul"/> over experts' weights kept as stored: for each expert e, its rows of y [rows, n] =
    /// x · weight_e + bias_e, each weight [k, n] read as <see cref="StoredMatMul"/> reads it, all of one type and layout.
    /// </summary>
    public virtual void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y,
        int rows, int k, int n, StoredScales layout)
    {
        using var h = new HostCall(this, nameof(ExpertStoredMatMul));
        var mirrored = new (Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)[experts.Length];
        for (int e = 0; e < experts.Length; e++)
        {
            var (weight, scales, zeros, bias) = experts[e];
            mirrored[e] = (h[weight], h.Maybe(scales), h.Maybe(zeros), h.Maybe(bias));
        }

        CpuBackend.Instance.ExpertStoredMatMul(h[x], h[offsets], mirrored, h[y], rows, k, n, layout);
    }

    /// <summary>
    /// <see cref="KeyValueWrite"/> into a cache of <paramref name="type"/>'s blocks: source [heads·steps, dim] stored with the
    /// type's encoder at positions position[0] + step of cache [heads, capacity, words], each cached row whole blocks from a
    /// whole word (<see cref="ElementType.RowWords"/>), a row's values past <paramref name="dim"/> zeros. A device's kernel runs
    /// the type's <see cref="ElementType.Encoder"/>; for a type without one it calls this, the host's way, so the bytes are the
    /// CPU's and the fallback names the type and what writes it.
    /// </summary>
    public virtual void KeyValueWriteStoredKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim, ElementType type)
    {
        using var h = new HostCall(this, nameof(KeyValueWriteStored), type);
        CpuBackend.Instance.KeyValueWriteStored(h[source], h[cache], h[position], heads, steps, capacity, dim, type);
    }

    /// <summary>y [rows, dim] = the first <paramref name="dim"/> values of <paramref name="rows"/> cached rows as <see cref="KeyValueWriteStored"/> stores them, widened to float32.</summary>
    public virtual void KeyValueExpandStoredKernel(Storage cache, Storage y, int rows, int dim, ElementType type)
    {
        using var h = new HostCall(this, nameof(KeyValueExpandStored));
        CpuBackend.Instance.KeyValueExpandStored(h[cache], h[y], rows, dim, type);
    }

    /// <summary>
    /// <see cref="AttentionDecode"/> (tiled: <paramref name="tiled"/>, for many query rows) over a cache of
    /// <paramref name="type"/>'s blocks, keys and values [heads, capacity, words] as <see cref="KeyValueWriteStored"/> stores
    /// them, decoded as they are read.
    /// </summary>
    public virtual void AttentionStoredKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, bool tiled, ElementType type, AttentionVariant variant = default)
    {
        using var h = new HostCall(this, nameof(AttentionStored));
        CpuBackend.Instance.AttentionStored(h[q], h[keys], h[values], h[position], h[y], heads, rowsPerHead, steps, capacity, dim, scale, tiled, type, variant);
    }
}
