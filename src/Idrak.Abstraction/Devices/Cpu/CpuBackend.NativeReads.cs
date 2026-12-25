// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction.Devices.Cpu;

// The 16-bit floats of a machine format (a type whose native kind is bfloat16 or float16, IElementType.Native) read by
// their bits in the vector lanes: a candidate against the type's default read (IElementType.Read), the faster at each size
// measured once for the machine and kept (CpuChoices), with the same bits (every finite value, ±0 and ±∞ exact, a NaN as
// the type's own read gives it). .NET 10 offers no instruction of AVX-512 FP16 or BF16 or of Arm's FP16 arithmetic to
// compute such values directly, nor F16C's or AVX-512's conversions, so this lane converts them in registers; where it is
// slower, the type's read serves. A float16 cache's rows are written the same way (HalvesOf: the runtime's conversion to
// float16 made lane by lane).
internal sealed unsafe partial class CpuBackend
{
    // A choice of how a native kind's values are read: by the kind's size class and the vector paths setting.
    private readonly record struct ReadKey(NativeKind Kind, int Size, CpuVectorPaths Vectors);

    // The kinds and vector paths settings a read's choice is kept for (declared before the slots: static fields are made
    // in their order here).
    private static readonly int ReadKinds = (int)Enum.GetValues<NativeKind>().Max() + 1, ReadVectors = (int)Enum.GetValues<CpuVectorPaths>().Max() + 1;

    // (1: the kind's lane, 0: the type's read, or an open tie's code while the pass re-times it: CpuRetimes; Unchosen: not
    // chosen yet), at the key's place (ReadSlot): one slot for every kind, size class and vector paths setting, made up front.
    private static readonly int[] s_readChosen = NewReadChoices();

    // A slot no choice was made for, and one whose choice a thread is measuring now (the others read through the type
    // meanwhile). Neither is a lane (0, 1) nor an open tie's code (PassRetimes.Code: int.MinValue and the places above it):
    // as int.MinValue, "unchosen" was the code of a tie opened at the re-time's first place, so that tie was lost and the
    // read measured again at every call.
    private const int Unchosen = -1, Measuring = -2;

    private static int[] NewReadChoices()
    {
        var slots = new int[ReadKinds * 64 * ReadVectors];
        Array.Fill(slots, Unchosen);
        return slots;
    }

    // The place of a read's choice: its kind, its size class (0 to 63) and the vector paths setting.
    private static int ReadSlot(in ReadKey key) => ((int)key.Kind * 64 + key.Size) * ReadVectors + (int)key.Vectors;

    /// <summary>Whether typed reads take the native kind's lane (true), the type's read (false), or the measured choice (null). For tests.</summary>
    internal static bool? ForcedNativeRead;

    // Whether the native kind's lane reads `count` values here (measured where it was not, on these bytes).
    private static bool NativeReadChosen(IElementType type, NativeKind kind, ReadOnlySpan<byte> stored, int count)
    {
        if (ForcedNativeRead is { } forced)
        {
            return forced;
        }

        var key = new ReadKey(kind, SizeClass(count), ComputeResources.CpuVectors);
        int slot = ReadSlot(key), seen = Volatile.Read(ref s_readChosen[slot]);
        if (seen >= 0)
        {
            return seen == 1;
        }

        if (seen == Measuring)
        {
            return false;                                                  // another thread measures it: the type's read meanwhile
        }

        if (seen != Unchosen && CpuRetimes.Use(seen) is var lane and >= 0)
        {
            return lane == 1;                                              // a tie re-timed in the pass: its turn's
        }

        // Unchosen, or its tie's set gone: one thread measures it (a parallel call's units ask at once), the others read
        // through the type meanwhile; where the measurement keeps nothing (held: a device's proof), the slot is unchosen again.
        if (Interlocked.CompareExchange(ref s_readChosen[slot], Measuring, seen) != seen)
        {
            return false;
        }

        try
        {
            return MeasureRead(key, type, stored, count);
        }
        finally
        {
            Interlocked.CompareExchange(ref s_readChosen[slot], Unchosen, Measuring);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool MeasureRead(ReadKey key, IElementType type, ReadOnlySpan<byte> stored, int count)
    {
        string shape = string.Create(CultureInfo.InvariantCulture, $"read {key.Kind} 2^{key.Size}");
        string fileKey = string.Create(CultureInfo.InvariantCulture, $"{shape} {key.Vectors}");
        // What the candidates are: the code of both reads (CpuCode: the kind's lane and the type's own read).
        string variant = "c" + CpuCode.Of(typeof(ReadCandidates), type.GetType()) + "/type.kind";
        bool native = false;
        var tie = new List<int>();
        if (CpuChoices.TryGet(fileKey, variant, out var kept) && kept is "kind" or "type")
        {
            native = kept == "kind";
        }
        else if (CpuTuning.Held && CpuTuning.Autotune)
        {
            return native;                                                  // held (a device's proof): unmeasured, nothing kept
        }
        else if (CpuTuning.Autotune)
        {
            var scratch = GC.AllocateUninitializedArray<float>(Math.Max(1, count), pinned: true);
            fixed (byte* s = stored)
            fixed (float* v = scratch)
            {
                var each = new ReadCandidates(type, key.Kind, s, stored.Length, v, count);
                // (A read's candidates belong to its kind and its type together: no owner of their own holds whether they
                // settled before, so each read waits for the runtime's quiet in full.)
                bool unsettled = false;
                double[] times;
                long began = TuningBegan();                                 // the library's tuning events, as CUDA's and Vulkan's
                try
                {
                    times = CpuChoices.RoundTimes(ref each, 2, ref unsettled);
                    native = CpuChoices.Pick(ref each, times, tie) == 1;
                }
                finally
                {
                    TuningMeasured("cpu", shape, 2, began);
                }

                ProductRoutes.Chose("cpu", shape, string.Create(CultureInfo.InvariantCulture,
                    $"{(native ? "the kind's lane" : "the type's read")} (the type's read {times[0]:0.####} ms, the kind's lane {times[1]:0.####} ms)"));
            }

            CpuChoices.Keep(fileKey, variant, native ? "kind" : "type");
            if (tie.Count > 1)
            {
                // The tie re-timed again inside the real pass (CpuRetimes): kept as its code until the pass decides.
                Volatile.Write(ref s_readChosen[ReadSlot(key)], CpuRetimes.Open([tie[0], tie[1]], (lane, how) =>
                {
                    Volatile.Write(ref s_readChosen[ReadSlot(key)], lane);
                    CpuChoices.Keep(fileKey, variant, lane == 1 ? "kind" : "type");
                    ProductRoutes.Chose("cpu", shape, $"{(lane == 1 ? "the kind's lane" : "the type's read")} (a tie re-timed in the pass: {how})");
                }, shape));
                return native;
            }
        }

        Volatile.Write(ref s_readChosen[ReadSlot(key)], native ? 1 : 0);
        return native;
    }

    private readonly struct ReadCandidates(IElementType type, NativeKind kind, byte* stored, int bytes, float* values, int count) : CpuChoices.ICandidates
    {
        public void Run(int index)
        {
            if (index == 0)
            {
                type.Read(new ReadOnlySpan<byte>(stored, bytes), new Span<float>(values, count));
            }
            else
            {
                NativeRead(type, kind, (ushort*)stored, values, count);
            }
        }
    }

    /// <summary>The 16-bit floats <paramref name="codes"/> of <paramref name="type"/>'s native kind as float32 by the kind's lane (tests).</summary>
    internal static void NativeRead(IElementType type, ReadOnlySpan<ushort> codes, Span<float> values)
    {
        fixed (ushort* s = codes)
        fixed (float* v = values)
        {
            NativeRead(type, type.Native, s, v, Math.Min(codes.Length, values.Length));
        }
    }

    /// <summary>
    /// <paramref name="count"/> 16-bit floats of <paramref name="kind"/> at <paramref name="stored"/> as float32 by their
    /// bits: bfloat16 shifted into float32's high half; float16's exponent rebiased (a subnormal its mantissa times 2^-24,
    /// exact); a NaN as the type's own read gives a NaN of its sign (read through the type only where a NaN is there).
    /// </summary>
    internal static void NativeRead(IElementType type, NativeKind kind, ushort* stored, float* values, int count)
    {
        bool brain = kind == NativeKind.BFloat16;
        if (brain ? BrainsRead(stored, values, count) : HalvesRead(stored, values, count))
        {
            NaNsRead(type, brain, stored, values, count);
        }
    }

    // A NaN's code of either kind (its magnitude above infinity's) set to what the type's own read gives a NaN of its sign.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void NaNsRead(IElementType type, bool brain, ushort* stored, float* values, int count)
    {
        ushort* codes = stackalloc ushort[2];
        codes[0] = brain ? (ushort)0x7FC0 : (ushort)0x7E00;
        codes[1] = brain ? (ushort)0xFFC0 : (ushort)0xFE00;
        float* nans = stackalloc float[2];
        type.Read(new ReadOnlySpan<byte>(codes, 4), new Span<float>(nans, 2));
        uint top = brain ? 0x7F80u : 0x7C00u;
        for (int i = 0; i < count; i++)
        {
            uint w = stored[i];
            if ((w & 0x7FFF) > top)
            {
                values[i] = nans[(w & 0x8000) != 0 ? 1 : 0];
            }
        }
    }

    // bfloat16 codes as float32 (a NaN's lanes as their bits shifted: set after, NaNsRead); whether a NaN is there.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool BrainsRead(ushort* stored, float* values, int count)
    {
        int i = 0;
        bool nan = false;
        if (VectorsAllowed && Vector256.IsHardwareAccelerated)
        {
            var marks = Vector256<uint>.Zero;
            var top = Vector256.Create(0x7F80u);
            for (; i + 8 <= count; i += 8)
            {
                var h = Vector128.Load(stored + i);
                var w = Vector256.Create(Vector128.WidenLower(h), Vector128.WidenUpper(h));
                marks |= Vector256.GreaterThan(w & Vector256.Create(0x7FFFu), top);
                Vector256.ShiftLeft(w, 16).AsSingle().Store(values + i);
            }

            nan = marks != Vector256<uint>.Zero;
        }

        for (; i < count; i++)
        {
            uint w = stored[i];
            nan |= (w & 0x7FFF) > 0x7F80u;
            values[i] = BitConverter.UInt32BitsToSingle(w << 16);
        }

        return nan;
    }

    // float16 codes as float32, 16 a round in 256-bit vectors or 8 in 128-bit ones where the runtime accelerates them, the
    // tail a code at a time (a NaN's lanes as infinity's: set after, NaNsRead); whether a NaN is there.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool HalvesRead(ushort* stored, float* values, int count)
    {
        int i = 0;
        bool nan = false;
        if (VectorsAllowed && Vector256.IsHardwareAccelerated)
        {
            var marks = Vector256<uint>.Zero;
            for (; i + 16 <= count; i += 16)
            {
                var h = Vector256.Load(stored + i);
                FloatsOfHalves(Vector256.WidenLower(h), ref marks).AsSingle().Store(values + i);
                FloatsOfHalves(Vector256.WidenUpper(h), ref marks).AsSingle().Store(values + i + 8);
            }

            if (i + 8 <= count)
            {
                var h = Vector128.Load(stored + i);
                FloatsOfHalves(Vector256.Create(Vector128.WidenLower(h), Vector128.WidenUpper(h)), ref marks).AsSingle().Store(values + i);
                i += 8;
            }

            nan = marks != Vector256<uint>.Zero;
        }
        else if (VectorsAllowed && Vector128.IsHardwareAccelerated)
        {
            var marks = Vector128<uint>.Zero;
            for (; i + 8 <= count; i += 8)
            {
                var h = Vector128.Load(stored + i);
                FloatsOfHalves(Vector128.WidenLower(h), ref marks).AsSingle().Store(values + i);
                FloatsOfHalves(Vector128.WidenUpper(h), ref marks).AsSingle().Store(values + i + 4);
            }

            nan = marks != Vector128<uint>.Zero;
        }

        for (; i < count; i++)
        {
            uint w = stored[i];
            nan |= (w & 0x7FFF) > 0x7C00u;
            values[i] = BitConverter.UInt32BitsToSingle(HalfBits(w));
        }

        return nan;
    }

    // float16's bits as float32's, a NaN's lanes marked in `marks` (their bits infinity's with the payload's): the magnitude
    // moved up 13 bits and its exponent rebiased by an integer add (±∞ rebiased to 255), ±0 and subnormals by one float32
    // subtraction of two normal numbers, (2^-14 + m · 2^-24) − 2^-14 = m · 2^-24, exact (no subnormal operand, so no
    // assist and no flush where a thread treats subnormals as zero).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<uint> FloatsOfHalves(Vector256<uint> w, ref Vector256<uint> marks)
    {
        var magnitude = w & Vector256.Create(0x7FFFu);
        var bits = Vector256.ShiftLeft(magnitude, 13);
        var exponent = bits & Vector256.Create(0x0F80_0000u);
        bits += Vector256.Create(0x3800_0000u);
        bits |= Vector256.Equals(exponent, Vector256.Create(0x0F80_0000u)) & Vector256.Create(0x7F80_0000u);
        var small = ((bits + Vector256.Create(0x0080_0000u)).AsSingle() - Vector256.Create(0x3880_0000u).AsSingle()).AsUInt32();
        bits = Vector256.ConditionalSelect(Vector256.Equals(exponent, Vector256<uint>.Zero), small, bits);
        marks |= Vector256.GreaterThan(magnitude, Vector256.Create(0x7C00u));
        return bits | Vector256.ShiftLeft(w & Vector256.Create(0x8000u), 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<uint> FloatsOfHalves(Vector128<uint> w, ref Vector128<uint> marks)
    {
        var magnitude = w & Vector128.Create(0x7FFFu);
        var bits = Vector128.ShiftLeft(magnitude, 13);
        var exponent = bits & Vector128.Create(0x0F80_0000u);
        bits += Vector128.Create(0x3800_0000u);
        bits |= Vector128.Equals(exponent, Vector128.Create(0x0F80_0000u)) & Vector128.Create(0x7F80_0000u);
        var small = ((bits + Vector128.Create(0x0080_0000u)).AsSingle() - Vector128.Create(0x3880_0000u).AsSingle()).AsUInt32();
        bits = Vector128.ConditionalSelect(Vector128.Equals(exponent, Vector128<uint>.Zero), small, bits);
        marks |= Vector128.GreaterThan(magnitude, Vector128.Create(0x7C00u));
        return bits | Vector128.ShiftLeft(w & Vector128.Create(0x8000u), 16);
    }

    // One float16's bits as float32's (no NaN).
    private static uint HalfBits(uint w)
    {
        uint sign = (w & 0x8000) << 16, e = w >> 10 & 0x1F, m = w & 0x3FF;
        uint magnitude = e == 0 ? BitConverter.SingleToUInt32Bits(m * 5.9604645E-08f) : e == 31 ? 0x7F800000u : (e + 112) << 23 | m << 13;
        return sign | magnitude;
    }

    /// <summary>
    /// The nearest float16 of each of <paramref name="values"/> (a tie to the even one, as the runtime's conversion to
    /// <see cref="System.Half"/> gives) into <paramref name="halves"/>'s first values: that conversion's own operations made
    /// lane by lane, 16 values a round in 256-bit vectors or 8 in 128-bit ones where the runtime accelerates them (the same
    /// operations on each lane, so the same bits; the vector paths setting's scalar loops convert a value at a time), the
    /// tail a value at a time. False where a value is a NaN (the halves then partly written: the caller's writer gives a
    /// NaN's payload, over the whole row). Compiled optimized from its first call (a process's first prompt writes its
    /// cache through it, where the first tier's vector operations are calls).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool HalvesOf(ReadOnlySpan<float> values, Span<ushort> halves)
    {
        int count = Math.Min(values.Length, halves.Length);
        fixed (float* x = values)
        fixed (ushort* h = halves)
        {
            int i = 0;
            if (VectorsAllowed && Vector256.IsHardwareAccelerated)
            {
                var nan = Vector256<uint>.Zero;
                for (; i + 16 <= count; i += 16)
                {
                    var a = Vector256.Load(x + i);
                    var b = Vector256.Load(x + i + 8);
                    nan |= ~(Vector256.Equals(a, a) & Vector256.Equals(b, b)).AsUInt32();
                    Vector256.Narrow(NearestHalf(a), NearestHalf(b)).Store(h + i);
                }

                if (i + 8 <= count)
                {
                    var a = Vector256.Load(x + i);
                    nan |= ~Vector256.Equals(a, a).AsUInt32();
                    var bits = NearestHalf(a);
                    Vector128.Narrow(bits.GetLower(), bits.GetUpper()).Store(h + i);
                    i += 8;
                }

                if (nan != Vector256<uint>.Zero)
                {
                    return false;
                }
            }
            else if (VectorsAllowed && Vector128.IsHardwareAccelerated)
            {
                var nan = Vector128<uint>.Zero;
                for (; i + 8 <= count; i += 8)
                {
                    var a = Vector128.Load(x + i);
                    var b = Vector128.Load(x + i + 4);
                    nan |= ~(Vector128.Equals(a, a) & Vector128.Equals(b, b)).AsUInt32();
                    Vector128.Narrow(NearestHalf(a), NearestHalf(b)).Store(h + i);
                }

                if (nan != Vector128<uint>.Zero)
                {
                    return false;
                }
            }

            for (; i < count; i++)
            {
                float v = x[i];
                if (float.IsNaN(v))
                {
                    return false;
                }

                h[i] = BitConverter.HalfToUInt16Bits((System.Half)v);
            }
        }

        return true;
    }

    // The runtime's conversion of a float32 to float16 (Half's explicit operator), lane by lane, for lanes that hold no
    // NaN, its bits in each lane's low 16: the magnitude capped below float16's infinity's rounding edge (65520) and raised
    // to the smallest normal's exponent's floor, an addend of the value's exponent plus 13 (so float32's addition rounds the
    // value to float16's precision, a tie to even), then its exponent rebiased by 126 and the fraction's carry added in.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<uint> NearestHalf(Vector256<float> value)
    {
        var bits = value.AsUInt32();
        var sign = Vector256.ShiftRightLogical(bits & Vector256.Create(0x8000_0000u), 16);
        var v = Vector256.MinNative(Vector256.Create(65520.0f), (bits & Vector256.Create(0x7FFF_FFFFu)).AsSingle());
        var addend = (Vector256.MaxNative(v, Vector256.Create(0x3880_0000u).AsSingle()).AsUInt32() & Vector256.Create(0x7F80_0000u)) + Vector256.Create(0x0680_0000u);
        var rounded = (v + addend.AsSingle()).AsUInt32() - Vector256.Create(0x3F00_0000u);
        return (rounded + Vector256.ShiftRightLogical(rounded, 13)) | sign;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<uint> NearestHalf(Vector128<float> value)
    {
        var bits = value.AsUInt32();
        var sign = Vector128.ShiftRightLogical(bits & Vector128.Create(0x8000_0000u), 16);
        var v = Vector128.MinNative(Vector128.Create(65520.0f), (bits & Vector128.Create(0x7FFF_FFFFu)).AsSingle());
        var addend = (Vector128.MaxNative(v, Vector128.Create(0x3880_0000u).AsSingle()).AsUInt32() & Vector128.Create(0x7F80_0000u)) + Vector128.Create(0x0680_0000u);
        var rounded = (v + addend.AsSingle()).AsUInt32() - Vector128.Create(0x3F00_0000u);
        return (rounded + Vector128.ShiftRightLogical(rounded, 13)) | sign;
    }
}
