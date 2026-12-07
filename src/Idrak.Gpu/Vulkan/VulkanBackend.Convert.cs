// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Vulkan;

// A copy between element types on the device (Backend.Copy where the two storages' types differ: x's values written in
// y's type), by one kernel (VulkanKernels.ConvertValues) reading and writing each side as the host does, so the bits are the
// host's: decided from the two types' descriptions (a number a value, its code whole bytes: an integer of 8, 16, 32 or 64
// bits, a float of 8 or 16 bits by its fields, binary32 and binary64), a storage of floats as binary32. Any other pair
// (codes in blocks, scales, a codebook, a field not of whole bytes) is the host's copy. A decoding step that converts its
// position ids to int32 (an embedding of positions) is so recorded as a graph: the host's copy reads back, which a
// recording refuses. The kernel is 32-bit integer arithmetic only: every Vulkan device runs it (nothing to hide).
internal sealed partial class VulkanBackend
{
    // The kernel, made the first time a copy needs it.
    private VulkanKernel? _convert;
    private readonly Lock _convertGate = new();

    // Copies x's first n values into y in y's type where the kernel takes both types; false where it does not (the host's).
    private bool ConvertCopy(Storage x, Storage y, int n)
    {
        if (n <= 0 || ConvertSide(x) is not { } from || ConvertSide(y) is not { } to || !Fit(x, y))
        {
            return n <= 0;
        }

        uint toField = to.Field, largest = 0, overHi = 0, overLo = 0, inf = 0, nan = 0, sign = 0, zero = 0, zeroNegative = 0;
        int overExponent = 0, flags = 0;
        if ((toField & 15) == SmallFloat)
        {
            // A small float written as the host writes it (WideNumber): its codes past the range, of a NaN and of the zeros,
            // and the magnitude past which a value is out of range as an exponent and a significand (its leading one at bit 63).
            var wide = WideNumber.Of(y.Type.Description.Code)!;
            (largest, inf, nan, sign) = ((uint)wide.LargestCode, (uint)wide.OverflowCode, (uint)wide.NanCode, (uint)wide.SignBit);
            (zero, zeroNegative) = ((uint)wide.ZeroCode(false), (uint)wide.ZeroCode(true));
            toField |= wide.NanSigned ? 1u << 12 : 0;
            if (wide.Overflow > 0)
            {
                flags = 1;
                overExponent = Math.ILogB(wide.Overflow);
                ulong significand = (ulong)Math.ScaleB(wide.Overflow, 63 - overExponent);   // exact: at most 53 bits, below 2^64
                (overHi, overLo) = ((uint)(significand >> 32), (uint)significand);
            }
        }

        Span<byte> b = stackalloc byte[60];
        var push = new Push(b).I(n).U(from.Field).I(from.Bias).U(toField).I(to.Bias).U(largest).I(overExponent).U(overHi).U(overLo)
            .U(inf).U(nan).U(sign).U(zero).U(zeroNegative).I(flags).Bytes;
        long units = (to.Field >> 4 & 15) == 8 ? n : ((long)n * (to.Field >> 4 & 15) + 3) / 4;
        DispatchKernel(ConvertKernel(), GridGroups(units), 1, 1, [x, y], push);
        return true;
    }

    // The kernel's form of a small float (its fields read and written by arithmetic).
    private const uint SmallFloat = 3;

    // A side of the copy as the kernel takes it (VulkanKernels.ConvertValues: its field of bits and exponent bias), from the
    // storage's description; null where the kernel does not take it.
    private static (uint Field, int Bias)? ConvertSide(Storage s)
    {
        if (!s.Typed)
        {
            return (0u | 4u << 4, 0);                                        // floats: binary32
        }

        var d = s.Type.Description;
        if (!BitConverter.IsLittleEndian || d is not { Values: 1, CodeOffset: 0, Group: 1, GroupBytes: 0, Planes: [{ Offset: 0, Group: 1, Stride: 0, Stream: false, Places: null, Radix: 0 } plane] }
            || (d.Scales?.Count ?? 0) != 0 || (d.Mins?.Count ?? 0) != 0 || (d.Sums?.Count ?? 0) != 0)
        {
            return null;
        }

        var c = d.Code;
        if (c.Width != 1 || plane.Bits != c.Bits || c.Bits is not (8 or 16 or 32 or 64) || d.Bytes != c.Bits / 8)
        {
            return null;
        }

        uint bytes = (uint)(c.Bits / 8) << 4, signed = c.Signed ? 1u << 8 : 0;
        if (c.Kind == NumberKind.Integer)
        {
            return (2u | bytes | signed, 0);
        }

        if (c.Kind != NumberKind.Float)
        {
            return null;
        }

        bool ieee = c.Signed && c.Subnormals && c.Specials == FloatSpecials.Ieee;
        if (ieee && c is { Bits: 32, Exponent: 8, Mantissa: 23, ExponentBias: 127 })
        {
            return (0u | bytes, 0);
        }

        if (ieee && c is { Bits: 64, Exponent: 11, Mantissa: 52, ExponentBias: 1023 })
        {
            return (1u | bytes, 0);
        }

        uint specials = c.Specials switch { FloatSpecials.None => 0u, FloatSpecials.Ieee => 1u, FloatSpecials.AllOnesNaN => 2u, _ => 3u };
        if (c.Bits > 16 || specials == 3 || c.Exponent + c.Mantissa + (c.Signed ? 1 : 0) != c.Bits || c.Exponent is < 1 or > 8)
        {
            return null;
        }

        return (SmallFloat | bytes | signed | (c.Subnormals ? 1u << 9 : 0) | specials << 10 | (uint)c.Exponent << 16 | (uint)c.Mantissa << 24, c.ExponentBias);
    }

    // The kernel at the device's width, made the first time.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private VulkanKernel ConvertKernel()
    {
        if (Volatile.Read(ref _convert) is { } made)
        {
            return made;
        }

        lock (_convertGate)
        {
            if (_convert is null)
            {
                var built = VulkanKernels.ConvertValues(Width);
                Volatile.Write(ref _convert, new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes));
            }

            return _convert!;
        }
    }
}
