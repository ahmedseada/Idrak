// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// A copy between element types on the device (Backend.Copy where the two storages' types differ: x's values written in
// y's type), by one kernel (PtxKernels.ConvertValues) reading and writing each side as the host does, so the bits are the
// host's: decided from the two types' descriptions (a number a value, its code whole bytes: an integer of 8, 16, 32 or 64
// bits, a float of 8 or 16 bits by its fields, binary32 and binary64), a storage of floats as binary32. Any other pair
// (codes in blocks, scales, a codebook, a field not of whole bytes) is the host's copy. A decoding step that converts its
// position ids to int32 (an embedding of positions) is so recorded as a graph: the host's copy reads back, which a
// recording refuses.
internal sealed unsafe partial class CudaBackend
{
    // The kernel (zero until loaded), or why it did not load.
    private IntPtr _convert;
    private string? _convertRefused;

    // Copies x's first n values into y in y's type where the kernel takes both types; false where it does not (the host's).
    private bool ConvertCopy(Storage x, Storage y, int n)
    {
        if (ConvertSide(x) is not { } from || ConvertSide(y) is not { } to)
        {
            return false;
        }

        ulong largest = 0, overflowCode = 0, nan = 0, sign = 0, zero = 0, negativeZero = 0;
        double overflow = 0;
        uint toField = to.Field;
        if ((toField & 15) == SmallFloat)
        {
            // A small float written as the host writes it (WideNumber): its codes past the range, of a NaN and of the zeros.
            var wide = WideNumber.Of(y.Type.Description.Code)!;
            (largest, overflow, overflowCode, nan, sign) = (wide.LargestCode, wide.Overflow, wide.OverflowCode, wide.NanCode, wide.SignBit);
            (zero, negativeZero) = (wide.ZeroCode(false), wide.ZeroCode(true));
            toField |= wide.NanSigned ? 1u << 12 : 0;
        }

        IntPtr kernel = ConvertKernel();
        if (kernel == IntPtr.Zero)
        {
            return false;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        Launch1D(kernel, n, P(x), P(y), U(n), from.Field, U(from.Bias), toField, U(to.Bias), largest, BitConverter.DoubleToUInt64Bits(overflow),
            overflowCode, nan, sign, zero, negativeZero);
        return true;
    }

    // The kernel's form of a small float (its fields read and written by arithmetic).
    private const uint SmallFloat = 3;

    // A side of the copy as the kernel takes it (PtxKernels.ConvertValues: its field of bits and exponent bias), from the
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
        if (c.Bits > 16 || specials == 3 || c.Exponent + c.Mantissa + (c.Signed ? 1 : 0) != c.Bits || c.Exponent is < 1 or > 11)
        {
            return null;
        }

        return (SmallFloat | bytes | signed | (c.Subnormals ? 1u << 9 : 0) | specials << 10 | (uint)c.Exponent << 16 | (uint)c.Mantissa << 24, c.ExponentBias);
    }

    // The kernel, loaded the first time (zero where it does not load: _convertRefused says why; the copy is then the host's).
    // Plain PTX: a refusal is the generator's fault (a failure the proof reports).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private IntPtr ConvertKernel()
    {
        if (_convert != IntPtr.Zero || _convertRefused is not null)
        {
            return _convert;
        }

        lock (_typedLock)
        {
            if (_convert != IntPtr.Zero || _convertRefused is not null)
            {
                return _convert;
            }

            string what = "the copy between element types";
            if (LoadModuleText(what, PtxKernels.ConvertValues(), out string? reason) is { } loaded)
            {
                using var quiet = DeviceException.Handled();
                try
                {
                    var function = loaded.Function(PtxKernels.ConvertValuesName, 14, 0, -1);
                    loaded.Publish();
                    _convert = function;
                }
                catch (CudaException e)
                {
                    reason = e.Message;
                }
            }

            if (_convert == IntPtr.Zero)
            {
                _convertRefused = reason ?? "not loaded";
                KeepFailure($"{what}: {_convertRefused}");
            }

            return _convert;
        }
    }
}
