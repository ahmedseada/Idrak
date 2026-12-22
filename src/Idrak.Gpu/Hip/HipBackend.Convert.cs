// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// A copy between element types on HIP's own GCN kernels (Backend.Copy where the two storages' types differ: x's values
// written in y's type; GcnKernels.Convert.cs), the bits the CPU's copy gives: the conversions the library makes, float32
// (a storage of floats, or one typed as binary32) to and from bfloat16, float16 and int32, each side told by its type's
// description (NativeKinds: one value a block, its code whole bytes). The int32-to-float32 copy HistoryPush's float side
// makes and an embedding's position ids made int32 so stay on the device. Any other pair is the host's copy.
internal sealed unsafe partial class HipBackend
{
    // The kernel that writes x's values in y's type, or null where none here does.
    internal static string? ConvertKernelName(NativeKind from, NativeKind to) => ConvertKernel(from, to)?.Name;

    // The copy's kernel from one native kind to another, or null where none here takes the pair.
    private static GcnKernelRef? ConvertKernel(NativeKind from, NativeKind to) => (from, to) switch
    {
        (NativeKind.Float32, NativeKind.Float16) => Kernel.ConvertF32F16,
        (NativeKind.Float32, NativeKind.BFloat16) => Kernel.ConvertF32Bf16,
        (NativeKind.Float16, NativeKind.Float32) => Kernel.ConvertF16F32,
        (NativeKind.BFloat16, NativeKind.Float32) => Kernel.ConvertBf16F32,
        (NativeKind.Float32, NativeKind.Int32) => Kernel.ConvertF32I32,
        (NativeKind.Int32, NativeKind.Float32) => Kernel.ConvertI32F32,
        _ => null,
    };

    // A side of the copy as its description reads it: floats (untyped) binary32; a typed storage its native kind (None
    // where it has none, or the host is not little-endian, as the kernels read the bytes).
    private static NativeKind ConvertSide(Storage s) =>
        !s.Typed ? NativeKind.Float32 : BitConverter.IsLittleEndian ? NativeKinds.Of(s.Type.Description) : NativeKind.None;

    // Copies x's first n values into y in y's type where a kernel here takes the pair; false where none does (the host's).
    private bool ConvertCopy(Storage x, Storage y, int n)
    {
        if (ConvertKernel(ConvertSide(x), ConvertSide(y)) is not { } name || !ShapeFits(n) || ShapeKernel(name) is not { } f)
        {
            return false;
        }

        using (EnterOperation())
        {
            LaunchShape(f, n, Cost(f.Name).Flops * n, P(x), P(y), U(n));
        }

        return true;
    }
}
