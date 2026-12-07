// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Abstraction.Devices.Cpu;

namespace Idrak.Gpu.Vulkan;

// The copy that makes a strided view contiguous (Backend.StridedCopy) on the device: a storage of floats, or a view kept in
// its own type (both storages one description whose values are codes of whole bytes, one a block), each element copied as
// it is (VulkanKernels.StridedCopy). Any other pair (a typed view read into floats, codes in blocks), more than six
// dimensions, or indices past 32 bits stay the host's.
internal sealed partial class VulkanBackend
{
    // The kernel, made the first time a copy needs it.
    private VulkanKernel? _strided;
    private readonly Lock _stridedGate = new();

    public override void StridedCopyKernel(Storage x, long offset, ReadOnlySpan<int> shape, ReadOnlySpan<long> strides, Storage y)
    {
        if (StridedBytes(x, y) is not int bytes || !StridedCopied(x, offset, shape, strides, y, bytes))
        {
            base.StridedCopyKernel(x, offset, shape, strides, y);
        }
    }

    // The bytes of an element both storages hold alike (4 for floats), or null where the kernel does not copy them.
    private static int? StridedBytes(Storage x, Storage y)
    {
        if (CpuBackend.NativeFloats(x) && CpuBackend.NativeFloats(y))
        {
            return 4;
        }

        if (!x.Typed || !y.Typed || x.Type.Description != y.Type.Description)
        {
            return null;
        }

        var d = x.Type.Description;
        return d is { Values: 1, Bytes: 1 or 2 or 4 or 8 } && x.Type.ByteCount(2) == 2L * d.Bytes ? d.Bytes : null;
    }

    private bool StridedCopied(Storage x, long offset, ReadOnlySpan<int> shape, ReadOnlySpan<long> strides, Storage y, int bytes)
    {
        const int Rank = VulkanKernels.StridedRank;
        if (shape.Length > Rank || shape.Length != strides.Length || !Fit(x, y))
        {
            return false;
        }

        // Every element read within x and every index within 32 bits (the kernel's arithmetic).
        long total = 1, lowest = offset, highest = offset;
        foreach (int size in shape)
        {
            total *= size;
        }

        if (total == 0)
        {
            return true;
        }

        for (int d = 0; d < shape.Length; d++)
        {
            long reach = (long)(shape[d] - 1) * strides[d];
            (lowest, highest) = (lowest + Math.Min(reach, 0), highest + Math.Max(reach, 0));
            if (strides[d] is > int.MaxValue or < int.MinValue)
            {
                return false;
            }
        }

        long elements = 4L * x.Length / bytes;
        if (lowest < 0 || highest >= elements || offset > int.MaxValue || total * bytes > int.MaxValue || highest * bytes > uint.MaxValue)
        {
            return false;
        }

        int pad = Rank - shape.Length;
        Span<byte> b = stackalloc byte[4 * (2 * Rank + 3)];
        var push = new Push(b);
        for (int d = 0; d < Rank; d++)
        {
            push = push.I(d < pad ? 1 : shape[d - pad]);
        }

        for (int d = 0; d < Rank; d++)
        {
            push = push.I(d < pad ? 0 : (int)strides[d - pad]);
        }

        long units = bytes == 8 ? total : (total * bytes + 3) / 4;
        DispatchKernel(StridedKernel(), GridGroups(units), 1, 1, [x, y], push.I((int)offset).I(bytes).I((int)total).Bytes);
        return true;
    }

    // The kernel at the device's width, made the first time.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private VulkanKernel StridedKernel()
    {
        if (Volatile.Read(ref _strided) is { } made)
        {
            return made;
        }

        lock (_stridedGate)
        {
            if (_strided is null)
            {
                var built = VulkanKernels.StridedCopy(Width);
                Volatile.Write(ref _strided, new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes));
            }

            return _strided!;
        }
    }
}
