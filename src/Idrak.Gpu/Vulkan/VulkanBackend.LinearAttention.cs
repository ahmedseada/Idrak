// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;

namespace Idrak.Gpu.Vulkan;

// The fused linear attention of the library's form pairs (rule additive or delta, gate none, per head or per key channel)
// and the short causal convolution with its carry, on the device (VulkanKernels.LinearAttention.cs). A call runs one
// dispatch: a workgroup a (value-column block, state head, sequence) over every token of its sequence, a prompt in chunks
// (a token alone, or a chunk of 1, by the recurrence). A prompt's chunk length is the caller's where given (the setting
// ComputeResources.LinearAttentionChunk, IDRAK_LINEAR_ATTENTION_CHUNK), else measured per shape (VulkanTuneOp.LinearAttention:
// the rule and gate, heads, key and value dims, the tokens' and sequences' classes) among the chunk capacities whose
// workgroup memory fits the device's, the call's state and output replaced by scratch while it is measured. A shape no kernel
// here takes (a key dim past the row slots, a grid past the device's, a storage past a binding, an operand kept in a type
// of its own) runs as the base class has it.
internal sealed partial class VulkanBackend
{
    // The chunk capacities a kernel is made for (1: the recurrence alone), each offered where its workgroup memory fits.
    private static readonly int[] LinearCapacities = [1, 8, 16, 32];

    // The row-slot classes (powers of two up to VulkanKernels.LinearRowSlotsMost).
    private static readonly int LinearSlotClasses = BitOperations.Log2(VulkanKernels.LinearRowSlotsMost) + 1;

    // The kernels by (rule, gate kind, capacity, row slots), each made the first time it is asked (null where its workgroup
    // memory or bindings pass the device's: `_linearMade` says it was tried); and the convolution's by activation.
    private readonly VulkanKernel?[] _linearKernels = new VulkanKernel?[2 * 3 * LinearCapacities.Length * LinearSlotClasses];
    private readonly bool[] _linearMade = new bool[2 * 3 * LinearCapacities.Length * LinearSlotClasses];
    private readonly VulkanKernel?[] _causalConvKernels = new VulkanKernel?[Enum.GetValues<ConvActivation>().Length];
    private readonly Lock _linearLock = new();

    // The chunk length a measured prompt starts from where nothing is measured (the largest offered at most this).
    private const int LinearFormulaChunk = 16;

    /// <inheritdoc />
    public override bool LinearAttentionKernel(Storage q, Storage k, Storage v, Storage? gate, Storage? beta, Storage state, Storage y, in LinearAttentionShape shape,
        int sequences, int tokens, int chunk, int[]? starts)
    {
        bool delta = shape.Rule.Equals(LinearAttentionRules.Delta.Name, StringComparison.OrdinalIgnoreCase);
        if (!delta && !shape.Rule.Equals(LinearAttentionRules.Additive.Name, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        int gateKind = shape.Gate.Equals(LinearAttentionGates.None.Name, StringComparison.OrdinalIgnoreCase) ? 0
            : shape.Gate.Equals(LinearAttentionGates.PerHead.Name, StringComparison.OrdinalIgnoreCase) ? 1
            : shape.Gate.Equals(LinearAttentionGates.PerKeyChannel.Name, StringComparison.OrdinalIgnoreCase) ? 2 : -1;
        if (gateKind < 0 || gateKind > 0 && gate is null)
        {
            return false;
        }

        shape.Check();
        if (sequences <= 0 || tokens <= 0)
        {
            return true;
        }

        int slots = LinearRowSlots(shape.KeyDim);
        long blocks = (shape.ValueDim + LinearBlockColumns - 1) / LinearBlockColumns;
        if (slots == 0 || blocks > Limits.MaxGroupsX || shape.Heads > Limits.MaxGroupsY || sequences > Limits.MaxGroupsZ || !Fit(q, k, v, state, y)
            || gate is { } g && !Fit(g) || beta is { } bt && !Fit(bt) || StoredOperand(q) || StoredOperand(k) || StoredOperand(v) || StoredOperand(state)
            || StoredOperand(gate) || StoredOperand(beta) || LinearKernel(delta, gateKind, 1, slots) is null)
        {
            return base.LinearAttentionKernel(q, k, v, gate, beta, state, y, shape, sequences, tokens, chunk, starts);
        }

        var startStorage = starts is null ? null : Allocate(Idrak.Abstraction.Types.I32.Type, sequences, zeroed: false);
        try
        {
            if (startStorage is not null)
            {
                Upload(MemoryMarshal.Cast<int, float>(starts.AsSpan()), startStorage);
            }

            var copy = shape;
            Storage[] storages = [q, k, v, gate ?? q, beta ?? q, state, y, startStorage ?? q];
            int flags = (shape.QueryKeyNorm == LinearQueryKeyNorm.L2 ? 1 : 0) | (beta is not null ? 2 : 0) | (starts is not null ? 4 : 0)
                        | (shape.KeySharing == LinearHeadSharing.Tiled ? 8 : 0);
            int length = tokens <= 1 ? 1 : chunk > 0 ? chunk : MeasuredLinearChunk(delta, gateKind, slots, copy, sequences, tokens, storages, flags);
            RunLinear(delta, gateKind, slots, length, copy, sequences, tokens, storages, flags);
        }
        finally
        {
            startStorage?.Release();                                          // reused in queue order
        }

        return true;
    }

    /// <inheritdoc />
    public override void CausalConvKernel(Storage x, Storage weight, Storage? bias, Storage carry, Storage y, int sequences, int tokens, int channels, int width,
        ConvActivation activation, int[]? starts)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        int keep = width - 1;
        long outputs = (long)sequences * tokens * channels, carries = (long)sequences * keep * channels;
        if (outputs + carries > int.MaxValue || (int)activation < 0 || (int)activation >= _causalConvKernels.Length || !Fit(x, weight, carry, y)
            || bias is { } b && !Fit(b) || StoredOperand(x) || StoredOperand(weight) || StoredOperand(bias) || StoredOperand(carry))
        {
            base.CausalConvKernel(x, weight, bias, carry, y, sequences, tokens, channels, width, activation, starts);
            return;
        }

        if (outputs + carries == 0)
        {
            return;
        }

        var next = carries > 0 ? Allocate((int)carries, zeroed: false) : null;
        var startStorage = starts is null ? null : Allocate(Idrak.Abstraction.Types.I32.Type, sequences, zeroed: false);
        try
        {
            if (startStorage is not null)
            {
                Upload(MemoryMarshal.Cast<int, float>(starts.AsSpan()), startStorage);
            }

            Span<byte> bytes = stackalloc byte[20];
            int flags = (bias is not null ? 1 : 0) | (starts is not null ? 2 : 0);
            var push = new Push(bytes).I(sequences).I(tokens).I(channels).I(width).I(flags).Bytes;
            DispatchKernel(CausalConvKernelOf(activation), GridGroups(outputs + carries), 1, 1, [x, weight, bias ?? x, carry, y, next ?? y, startStorage ?? x], push);
            if (next is not null)
            {
                Span<byte> copyBytes = stackalloc byte[4];
                Grid(VulkanKernels.CopyKernel, carries, [next, carry], new Push(copyBytes).I((int)carries).Bytes);   // the carry, after its last read
            }
        }
        finally
        {
            next?.Release();
            startStorage?.Release();
        }
    }

    // The value columns a workgroup takes at this backend's width.
    private int LinearBlockColumns => Math.Min(VulkanKernels.LinearColumns, Width);

    // The row slots (a power of two) a key dim takes at this backend's width, or 0 past the most.
    private int LinearRowSlots(int keyDim)
    {
        int groups = Width / LinearBlockColumns, need = (keyDim + groups - 1) / groups;
        int slots = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, need));
        return slots <= VulkanKernels.LinearRowSlotsMost ? slots : 0;
    }

    // The kernel of (rule, gate kind, capacity, row slots), made the first time; null where it does not fit the device.
    private VulkanKernel? LinearKernel(bool delta, int gateKind, int capacity, int slots)
    {
        int at = Array.IndexOf(LinearCapacities, capacity);
        int slot = ((((delta ? 1 : 0) * 3 + gateKind) * LinearCapacities.Length + at) * LinearSlotClasses) + BitOperations.Log2((uint)slots);
        if (Volatile.Read(ref _linearMade[slot]))
        {
            return _linearKernels[slot];
        }

        lock (_linearLock)
        {
            if (!_linearMade[slot])
            {
                // A chunk's norm factors take two invocations a token: a capacity past half the width is not made.
                if (2 * capacity <= Width)
                {
                    var spirv = VulkanKernels.LinearAttention(delta, gateKind, capacity, slots, Width);
                    _linearKernels[slot] = spirv.SharedBytes <= Limits.SharedBytes && spirv.Bindings <= _physical.Properties.MaxPerStageDescriptorStorageBuffers
                        ? new VulkanKernel(spirv) : null;
                }

                Volatile.Write(ref _linearMade[slot], true);
            }

            return _linearKernels[slot];
        }
    }

    private VulkanKernel CausalConvKernelOf(ConvActivation activation)
    {
        int slot = (int)activation;
        if (Volatile.Read(ref _causalConvKernels[slot]) is { } made)
        {
            return made;
        }

        lock (_linearLock)
        {
            return _causalConvKernels[slot] ??= new VulkanKernel(VulkanKernels.CausalConv(activation, Width));
        }
    }

    // The capacities offered for a prompt of `tokens`: 1 and each fitting one below the prompt's length (the first at or
    // past it too), in order.
    private int[] LinearCandidates(bool delta, int gateKind, int slots, int tokens)
    {
        var offered = new List<int>(LinearCapacities.Length);
        foreach (int capacity in LinearCapacities)
        {
            if (LinearKernel(delta, gateKind, capacity, slots) is not null)
            {
                offered.Add(capacity);
                if (capacity >= tokens)
                {
                    break;
                }
            }
        }

        return [.. offered];
    }

    // The chunk length of a prompt where the caller gave none: the measured one at the shape (measured here the first time,
    // the state and the output replaced by scratch), else the largest offered at most LinearFormulaChunk.
    private int MeasuredLinearChunk(bool delta, int gateKind, int slots, LinearAttentionShape shape, int sequences, int tokens, Storage[] storages, int flags)
    {
        var candidates = LinearCandidates(delta, gateKind, slots, tokens);
        int formula = 0;
        for (int i = 0; i < candidates.Length; i++)
        {
            formula = candidates[i] <= LinearFormulaChunk ? i : formula;
        }

        if (candidates.Length == 1)
        {
            return candidates[0];
        }

        var key = new VulkanTuneKey(VulkanTuneOp.LinearAttention, (delta ? 3 : 0) + gateKind, shape.Heads, shape.KeyDim, shape.ValueDim, TuneSizes.Class(tokens),
            TuneSizes.Class(sequences), shape.KeyHeads * 1024 + shape.ValueHeads);
        if (TryTuned(key, out int chosen) && Array.IndexOf(candidates, chosen) >= 0)
        {
            return chosen;
        }

        if (!CanTune)
        {
            return candidates[formula];
        }

        return TuneWithScratch(key, candidates, formula, storages, (1UL << 5) | (1UL << 6),
            (capacity, bound) => RunLinear(delta, gateKind, slots, capacity, shape, sequences, tokens, bound, flags));
    }

    // One dispatch at chunk length `length` (a kernel of the smallest capacity at or past it that fits, else the largest).
    private void RunLinear(bool delta, int gateKind, int slots, int length, LinearAttentionShape shape, int sequences, int tokens, Storage[] storages, int flags)
    {
        VulkanKernel? kernel = null;
        int capacity = 1;
        foreach (int c in LinearCapacities)
        {
            if (LinearKernel(delta, gateKind, c, slots) is { } made)
            {
                (kernel, capacity) = (made, c);
                if (c >= length)
                {
                    break;
                }
            }
        }

        Span<byte> bytes = stackalloc byte[40];
        var push = new Push(bytes).I(shape.Heads).I(shape.KeyHeads).I(shape.ValueHeads).I(shape.KeyDim).I(shape.ValueDim).I(tokens).I(Math.Clamp(length, 1, capacity))
            .I(flags).F(shape.NormEps).F(shape.Scale).Bytes;
        uint blocks = (uint)((shape.ValueDim + LinearBlockColumns - 1) / LinearBlockColumns);
        DispatchKernel(kernel!, blocks, (uint)shape.Heads, (uint)sequences, storages, push);
    }
}
