// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;

namespace Idrak.Gpu.Vulkan;

// The described reader on Vulkan: any type's values decoded in registers from its stored words, by its description alone
// (TypeDescription: no type's name, nothing widened in memory). VulkanReader is the description compiled once (held by
// the type's VulkanTypePlan): how a pattern block's values lie (a whole number of the type's units and of 16 values), how
// its code and each factor become numbers (an integer by the 2^23 add, a float by its bits: bfloat16 shifted, float16
// unpacked, a small float by bit arithmetic; a table only in its narrowest exact form: int8s at a power of two, four to a
// word, in registers where they fit in four words, else in the kernel's own constant words copied to workgroup memory;
// float16s two to a word where the numbers are not int8s), and which factors share a product. DescribedBlock emits one
// pattern block's values over a word source (DescribedWords: a storage buffer or workgroup words, the block's first word
// given, at a byte offset within it where the block is not word-aligned): every kernel that reads a stored type (the rows
// lane, the gather, P2's tiles, P4's stored operands) decodes through it.

/// <summary>How a code's or a factor's bits become a number in the kernels.</summary>
internal enum NumberRead : byte
{
    /// <summary>An integer of at most 24 bits, signed or not: exact in float32.</summary>
    Integer,

    /// <summary>An integer of 25 to 32 bits: in float64.</summary>
    WideInteger,

    /// <summary>A 64-bit integer: in float64 (rounded as the CPU rounds it).</summary>
    Long,

    /// <summary>A float with float32's exponent and sign (bfloat16 and the like): its bits are float32's high bits.</summary>
    High,

    /// <summary>IEEE 754 binary16 (float16).</summary>
    Half,

    /// <summary>float32 as stored.</summary>
    Float32,

    /// <summary>IEEE 754 binary64 (float64), as stored.</summary>
    Double,

    /// <summary>A float of at most 16 bits whose every number float32 holds: by bit arithmetic (exponent re-biased, mantissa shifted).</summary>
    MiniFloat,

    /// <summary>A table whose numbers are int8s at a power of two (each number its int8 · 2^-Shift), four to a word.</summary>
    Bytes,

    /// <summary>A table whose numbers are float16s, two to a word.</summary>
    Halves,

    /// <summary>
    /// A table of at most 16 distinct numbers, int8s at a power of two: each entry its 4-bit place in the palette (eight to a
    /// word), the palette's int8s four to a word in registers (<see cref="NumberReading.Palette"/>): half an int8 table's words.
    /// </summary>
    Palette,
}

/// <summary>
/// How one number type of a description reads (its code's, or a factor's): <see cref="Read"/>, the type, and for a table
/// its words (int8s four to a word or float16s two) and the power of two of its int8s; <see cref="TableAt"/> its first word
/// in the kernel's workgroup tables (where it is not held in registers).
/// </summary>
internal sealed record NumberReading(NumberRead Read, NumberType Type, uint[]? Words = null, int Shift = 0, uint[]? Palette = null)
{
    /// <summary>The table's first word among the kernel's workgroup tables (-1: none, or held in registers).</summary>
    public int TableAt { get; init; } = -1;

    /// <summary>Whether the table's words are constants in the code (four words or fewer of int8s).</summary>
    public bool InRegisters => Read == NumberRead.Bytes && Words!.Length <= 4;

    /// <summary>Whether the number is float64 (a wide integer, a 64-bit integer, a float64).</summary>
    public bool Wide => Read is NumberRead.WideInteger or NumberRead.Long or NumberRead.Double;
}

/// <summary>
/// A description compiled for the Vulkan kernels (<see cref="Of"/>): the pattern block (whole units and a whole number of 16
/// values), how its code and factors read (<see cref="NumberReading"/>), the tables the kernels hold in workgroup memory
/// (<see cref="TableWords"/>) and the steps its factor products repeat at. Null with the reason where a value does not read
/// so; float64 values (<see cref="Wide"/>) only on a device with shaderFloat64 (and shaderInt64 for 64-bit integers).
/// </summary>
internal sealed class VulkanReader
{
    private VulkanReader(TypeDescription description, int patternValues, int patternBytes, NumberReading code, NumberReading[] factors, uint[] tables)
    {
        Description = description;
        PatternValues = patternValues;
        PatternBytes = patternBytes;
        Code = code;
        Factors = factors;
        TableWords = tables;
        ScaleCount = description.Scales?.Count ?? 0;
        Wide = code.Wide || factors.Any(f => f.Wide);
        int step = 0;
        for (int q = 0; q < ScaleCount; q++)
        {
            step = Factor(q).Type.Width == 1 ? (int)BigInteger.GreatestCommonDivisor(step, Factor(q).Values) : step;
        }

        ScaleStep = step;
        step = 0;
        for (int q = ScaleCount; q < factors.Length; q++)
        {
            step = (int)BigInteger.GreatestCommonDivisor(step, Factor(q).Values);
        }

        MinStep = step;
    }

    /// <summary>The description read.</summary>
    public TypeDescription Description { get; }

    /// <summary>Values a pattern block holds: whole units of the type, a multiple of 16.</summary>
    public int PatternValues { get; }

    /// <summary>Bytes a pattern block takes.</summary>
    public int PatternBytes { get; }

    /// <summary>How the code reads.</summary>
    public NumberReading Code { get; }

    /// <summary>How each factor reads: the scales, then the minimums (each its bias added after).</summary>
    public NumberReading[] Factors { get; }

    /// <summary>The scales among <see cref="Factors"/> (the first ones).</summary>
    public int ScaleCount { get; }

    /// <summary>Whether the values are float64 (a wide integer, a 64-bit code or factor): never narrowed to float32.</summary>
    public bool Wide { get; }

    /// <summary>The words of the tables held in workgroup memory (each table at its reading's <see cref="NumberReading.TableAt"/>), none where none is.</summary>
    public uint[] TableWords { get; }

    /// <summary>Values the product of the scales of one number (not vectors) repeats over: values u and u' share it where u / ScaleStep = u' / ScaleStep (0: no scale).</summary>
    public int ScaleStep { get; }

    /// <summary>Values the product of the minimums repeats over (0: none).</summary>
    public int MinStep { get; }

    /// <summary>Whether the 64-bit integers of a code or factor need shaderInt64.</summary>
    public bool Longs => Code.Read == NumberRead.Long || Factors.Any(f => f.Read == NumberRead.Long);

    /// <summary>The device features the values need: float64 for wide values, int64 for 64-bit integers.</summary>
    public VulkanFeatures Needs => (Wide ? VulkanFeatures.Float64 : 0) | (Longs ? VulkanFeatures.Int64 : 0);

    /// <summary>The scale or minimum <paramref name="q"/> of the description (scales first).</summary>
    public BlockScale Factor(int q) => q < ScaleCount ? Description.Scales![q] : Description.Mins![q - ScaleCount];

    /// <summary>The reading of <paramref name="d"/>, or null with <paramref name="reason"/> where a value does not read so.</summary>
    public static VulkanReader? Of(TypeDescription d, out string? reason)
    {
        reason = null;
        if (!d.Valid)
        {
            reason = "the description does not hold together";
            return null;
        }

        if (d.Code.Bits > 32 && !(d.Planes.Count == 1 && d.Code.Bits == 64 && d.Planes[0].Radix == 0))
        {
            reason = "a code of more than 32 bits in more than one plane";
            return null;
        }

        int patternValues = d.UnitValues / (int)BigInteger.GreatestCommonDivisor(d.UnitValues, 16) * 16;
        long patternBytes = (long)(patternValues / d.UnitValues) * d.UnitBytes;
        if (patternValues > 1024 || patternBytes > 2048)
        {
            reason = string.Create(CultureInfo.InvariantCulture, $"a pattern block of {patternValues} values takes {patternBytes} bytes (at most 1024 values in 2048 bytes)");
            return null;
        }

        var tables = new List<uint>();
        if (ReadingOf(d.Code, tables, out string? why) is not { } code)
        {
            reason = "the code: " + why;
            return null;
        }

        var all = (d.Scales ?? []).Concat(d.Mins ?? []).ToList();
        var factors = new NumberReading[all.Count];
        for (int q = 0; q < all.Count; q++)
        {
            if (ReadingOf(all[q].Type, tables, out why) is not { } factor)
            {
                reason = string.Create(CultureInfo.InvariantCulture, $"factor {q}: {why}");
                return null;
            }

            if (factor.Read == NumberRead.Long || factor.Read == NumberRead.Double)
            {
                reason = string.Create(CultureInfo.InvariantCulture, $"factor {q} is a 64-bit number");
                return null;
            }

            factors[q] = factor;
        }

        if (all.Any(s => s.Type.Width > 1 && (d.Mins?.Contains(s) ?? false)))
        {
            reason = "a minimum of a vector of factors (a codebook minimum) has no reading here";
            return null;
        }

        return new VulkanReader(d, patternValues, (int)patternBytes, code, factors, [.. tables]);
    }

    // How number type `n` reads: its own bits where they are a number float32 or float64 holds as they are, else a
    // table's narrowest exact form (int8s at a power of two, else float16s), its words added to `tables` where they do not
    // fit in four words; null with the reason where none.
    private static NumberReading? ReadingOf(NumberType n, List<uint> tables, out string? why)
    {
        why = null;
        if (n.Kind == NumberKind.Integer)
        {
            return n.Bits switch
            {
                <= 24 => new NumberReading(NumberRead.Integer, n),
                <= 32 => new NumberReading(NumberRead.WideInteger, n),
                64 => new NumberReading(NumberRead.Long, n),
                _ => Refused(out why, string.Create(CultureInfo.InvariantCulture, $"an integer of {n.Bits} bits")),
            };
        }

        if (n.Kind == NumberKind.Float && n.Width == 1)
        {
            bool ieee = n.Signed && n.Subnormals && n.Specials == FloatSpecials.Ieee;
            if (ieee && n is { Exponent: 8, ExponentBias: 127 } && n.Bits is > 8 and <= 32)
            {
                return new NumberReading(n.Bits == 32 ? NumberRead.Float32 : NumberRead.High, n);
            }

            if (ieee && n is { Exponent: 5, Mantissa: 10, ExponentBias: 15 })
            {
                return new NumberReading(NumberRead.Half, n);
            }

            if (ieee && n is { Exponent: 11, Mantissa: 52, ExponentBias: 1023 })
            {
                return new NumberReading(NumberRead.Double, n);
            }

            if (n.Bits <= 16 && MiniFloatExact(n))
            {
                return new NumberReading(NumberRead.MiniFloat, n);
            }
        }

        if (n.Bits > 16 || n.Width > 1 && n.Table is null)
        {
            return Refused(out why, string.Create(CultureInfo.InvariantCulture, $"a {n.Kind} of {n.Bits} bits that float32 does not hold by its bits, and too wide for a table"));
        }

        // A table: the numbers of every code (a codebook's every entry's values).
        double[] numbers = n.Width > 1 ? [.. n.Table!] : [.. Enumerable.Range(0, 1 << n.Bits).Select(c => n.Value((ulong)c))];
        for (int shift = 0; shift <= 7; shift++)
        {
            // (A -0 entry reads +0: equal as numbers, in every product and sum.)
            if (numbers.All(v => double.IsFinite(v) && Math.ScaleB(v, shift) == Math.Round(Math.ScaleB(v, shift)) && Math.ScaleB(v, shift) is >= -128 and <= 127))
            {
                var words = new uint[(numbers.Length + 3) / 4];
                for (int i = 0; i < numbers.Length; i++)
                {
                    words[i / 4] |= (uint)(byte)(sbyte)Math.ScaleB(numbers[i], shift) << (8 * (i % 4));
                }

                var reading = new NumberReading(NumberRead.Bytes, n, words, shift);
                if (reading.InRegisters)
                {
                    return reading;
                }

                // A large table of few numbers: their 4-bit places in a palette of int8s (half the words).
                // (Each int8 its place by the int8 itself: an array of 256 by the byte, the palette in the int8s' order.)
                var placeOf = new int[256];
                Array.Fill(placeOf, -1);
                foreach (double v in numbers)
                {
                    placeOf[(byte)(sbyte)Math.ScaleB(v, shift)] = 0;
                }

                var palette = new List<sbyte>();
                for (int b = -128; b <= 127; b++)
                {
                    if (placeOf[(byte)(sbyte)b] == 0)
                    {
                        placeOf[(byte)(sbyte)b] = palette.Count;
                        palette.Add((sbyte)b);
                    }
                }

                if (palette.Count <= 16)
                {
                    var places = new uint[(numbers.Length + 7) / 8];
                    for (int i = 0; i < numbers.Length; i++)
                    {
                        places[i / 8] |= (uint)placeOf[(byte)(sbyte)Math.ScaleB(numbers[i], shift)] << (4 * (i % 8));
                    }

                    var paletteWords = new uint[(palette.Count + 3) / 4];
                    for (int i = 0; i < palette.Count; i++)
                    {
                        paletteWords[i / 4] |= (uint)(byte)palette[i] << (8 * (i % 4));
                    }

                    return Placed(new NumberReading(NumberRead.Palette, n, places, shift, paletteWords), tables);
                }

                return Placed(reading, tables);
            }
        }

        if (numbers.All(v => (double)(Half)v == v || double.IsNaN(v)))
        {
            var words = new uint[(numbers.Length + 1) / 2];
            for (int i = 0; i < numbers.Length; i++)
            {
                words[i / 2] |= (uint)BitConverter.HalfToUInt16Bits((Half)numbers[i]) << (16 * (i % 2));
            }

            return Placed(new NumberReading(NumberRead.Halves, n, words), tables);
        }

        return Refused(out why, "a table whose numbers are neither int8s at a power of two nor float16s (no float32 table is held)");
    }

    // The reading with its words placed after the tables already held.
    private static NumberReading Placed(NumberReading reading, List<uint> tables)
    {
        int at = tables.Count;
        tables.AddRange(reading.Words!);
        return reading with { TableAt = at };
    }

    private static NumberReading? Refused(out string? why, string reason)
    {
        why = reason;
        return null;
    }

    /// <summary>
    /// The float32 bits of code <paramref name="bits"/> of the small float <paramref name="n"/> as the kernels' bit
    /// arithmetic makes them (<see cref="DescribedBlock"/>): the exponent re-biased to float32's, the mantissa shifted to its
    /// top, a float32 subnormal where the number is below float32's normal range, the subnormals by the power of two of
    /// their place, infinities and NaNs by the type's specials, the sign last.
    /// </summary>
    internal static uint MiniFloatBits(NumberType n, uint bits)
    {
        int m = n.Mantissa, sign = n.Signed ? 1 : 0;
        uint magnitude = bits & ((1u << (n.Bits - sign)) - 1), e = magnitude >> m, mantissa = magnitude & ((1u << m) - 1);
        uint top = (1u << n.Exponent) - 1;
        int biased = (int)e + 127 - n.ExponentBias;
        uint result;
        if (n.Specials == FloatSpecials.Ieee && e == top)
        {
            result = mantissa == 0 ? 0x7F800000u : 0x7FC00000u;
        }
        else if (n.Specials == FloatSpecials.AllOnesNaN && magnitude == (1u << (n.Bits - sign)) - 1)
        {
            result = 0x7FC00000u;
        }
        else if (e == 0 && n.Subnormals)
        {
            result = BitConverter.SingleToUInt32Bits(mantissa * MathF.ScaleB(1f, 1 - n.ExponentBias - m));
        }
        else if (biased >= 1)
        {
            result = (uint)biased << 23 | mantissa << (23 - m);
        }
        else
        {
            result = (0x800000u | mantissa << (23 - m)) >> (1 - biased);
        }

        return result | (bits >> (n.Bits - 1) & (uint)sign) << 31;
    }

    // Whether the bit arithmetic gives every code's number exactly (NaN for NaN).
    private static bool MiniFloatExact(NumberType n)
    {
        if (n.Exponent > 8 || n.Mantissa > 23 || n.Bits > 16)
        {
            return false;
        }

        int sign = n.Signed ? 1 : 0;
        for (uint c = 0; c < 1u << n.Bits; c++)
        {
            uint e = (c & ((1u << (n.Bits - sign)) - 1)) >> n.Mantissa;
            int biased = (int)e + 127 - n.ExponentBias;
            if (biased < 1 && !(e == 0 && n.Subnormals) && 1 - biased > 31)
            {
                return false;                                              // a shift past the word: not this arithmetic
            }

            double expected = n.Value(c);
            float got = BitConverter.UInt32BitsToSingle(MiniFloatBits(n, c));
            if (double.IsNaN(expected) ? !float.IsNaN(got) : (double)got != expected || BitConverter.SingleToUInt32Bits(got) != BitConverter.SingleToUInt32Bits((float)expected))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Plane <paramref name="p"/>'s field of value <paramref name="u"/> of a pattern block: its first bit from the block's
    /// first byte (a plane of digits: its byte's first bit) and, for a plane of digits, the digit.
    /// </summary>
    public (int Bit, int Digit) Field(int u, int p)
    {
        var d = Description;
        var plane = d.Planes[p];
        var (at, shift) = plane.Place(u % d.Values / d.Code.Width);
        int start = u / d.UnitValues * d.UnitBytes + d.BlockStart(u) + at;
        return plane.Radix != 0 ? (8 * start, shift) : (8 * start + shift, 0);
    }

    /// <summary>Factor <paramref name="q"/>'s pieces for value <paramref name="u"/>: each its first bit from the pattern block's first byte, its bits and where they land.</summary>
    public (int Bit, int Bits, int Low)[] FactorPieces(int u, int q)
    {
        var d = Description;
        var scale = Factor(q);
        int index = d.ScaleIndex(scale, u), origin = u / d.UnitValues * d.UnitBytes + d.ScaleBase(scale, u);
        var pieces = new List<(int, int, int)>();
        if (scale.Pieces is { } own)
        {
            int low = 0;
            foreach (var piece in own[index])
            {
                pieces.Add((8 * (origin + piece.Offset) + piece.Shift, piece.Bits, low));
                low += piece.Bits;
            }
        }
        else
        {
            pieces.Add((8 * (origin + scale.Offset) + index * scale.Type.Bits, scale.Type.Bits, 0));
        }

        return [.. pieces];
    }

    /// <summary>
    /// The kernel's workgroup tables (<see cref="TableWords"/>): its own constant words copied to workgroup memory by its
    /// invocations (<paramref name="invocations"/> a workgroup, <paramref name="lane"/> this one's), then a barrier; null
    /// where the description holds none there. Uniform control flow only: at the kernel's start.
    /// </summary>
    public SharedWords? Tables(KernelBuilder k, Val lane, int invocations)
    {
        if (TableWords.Length == 0)
        {
            return null;
        }

        var shared = k.SharedWords("tables", TableWords.Length);
        uint constants = k.Module.ConstantWords(TableWords);
        uint pointer = k.Module.TypePointer(StorageClass.Private, k.TypeOf(ScalarKind.UInt));
        k.For(lane, k.Int(TableWords.Length), invocations, i =>
            shared[i] = new Val(k, k.Module.Value(SpirvOp.Load, k.TypeOf(ScalarKind.UInt), k.Module.Value(SpirvOp.AccessChain, pointer, constants, i.Id)), ScalarKind.UInt));
        k.Barrier();
        return shared;
    }
}

/// <summary>
/// A source of 32-bit words a pattern block is read from (a storage buffer's, or workgroup memory's): <c>load(i)</c> reads
/// word i; the block's first byte is byte <paramref name="shiftBytes"/> (0 to 3; null: 0, known so) of word
/// <paramref name="baseWord"/>. Where it is not word-aligned each word the block's fields read is joined from two words
/// once, the second never past <paramref name="lastWord"/> (the last word holding the block's bytes: no read past a
/// storage). Each word is loaded once in a block's decode; one straight-line region only (no branch between its loads
/// and their uses).
/// </summary>
internal sealed class DescribedWords(KernelBuilder k, Func<Val, Val> load, Val baseWord, Val? shiftBytes = null, Val? lastWord = null)
{
    private Val?[] _raw = new Val?[8];
    private Val?[] _aligned = new Val?[8];
    private Val? _shift, _inverse;

    /// <summary>The kernel.</summary>
    public KernelBuilder Kernel => k;

    /// <summary>Word <paramref name="j"/> of the block (its bytes 4j to 4j + 3), loaded once.</summary>
    public Val Word(int j)
    {
        if (shiftBytes is not { } bytes)
        {
            return Raw(j);
        }

        Grow(ref _aligned, j);
        if (_aligned[j] is { } made)
        {
            return made;
        }

        // (raw j >> s) | (raw j+1 << (32 - s)), s = 8 · shift: the second shift in two steps so s = 0 shifts it out whole.
        _shift ??= (bytes * 8).AsUInt();
        _inverse ??= k.UInt(31) - _shift.Value;
        var low = Raw(j).ShiftRight(_shift.Value);
        var high = (Raw(j + 1) << 1).ShiftLeft(_inverse.Value);
        var word = low | high;
        _aligned[j] = word;
        return word;
    }

    private Val Raw(int j)
    {
        Grow(ref _raw, j);
        if (_raw[j] is { } made)
        {
            return made;
        }

        var index = baseWord + j;
        if (lastWord is { } last)
        {
            index = k.Min(index, last);
        }

        var word = load(index).AsUInt();
        _raw[j] = word;
        return word;
    }

    private static void Grow(ref Val?[] words, int j)
    {
        if (j >= words.Length)
        {
            Array.Resize(ref words, Math.Max(2 * words.Length, j + 1));
        }
    }

    /// <summary>Bits [<paramref name="bit"/>, + <paramref name="count"/>) of the block (count 1 to 32), as an unsigned integer.</summary>
    public Val Bits(int bit, int count)
    {
        int j = bit >> 5, s = bit & 31;
        if (s + count <= 32)
        {
            return count == 32 ? Word(j) : s == 0 && count < 32 ? Word(j) & (int)((1u << count) - 1) : k.BitFieldUExtract(Word(j), s, count);
        }

        var joined = (Word(j) >> s) | (Word(j + 1) << (32 - s));
        return count == 32 ? joined : joined & (int)((1u << count) - 1);
    }
}

/// <summary>
/// One pattern block's values decoded in registers (<see cref="Value"/>), from a word source, through the description's
/// reading: value u = (its code's number + the code offset) · the product of its scales ∓ the product of its minimums,
/// float32 (float64 for a wide reading). Each factor product is made once for the values it covers (an array by the
/// value's place: nothing looked up); one straight-line region, as its words.
/// </summary>
internal sealed class DescribedBlock(VulkanReader reader, DescribedWords words, SharedWords? tables)
{
    // 1.5 · 2^23 as float32 bits and as a number: an integer v in [-2^22, 2^22) added to the bits is 1.5 · 2^23 + v.
    private const int MagicBits = 0x4B400000;
    private const float MagicValue = 12582912f;

    private readonly KernelBuilder _k = words.Kernel;

    // A float32 number made float64 where the reading is wide (its values all float64).
    private Val Widen(Val v) => reader.Wide && v.Kind == ScalarKind.Float ? _k.Convert(v, ScalarKind.Double) : v;
    private readonly Val?[] _scales = new Val?[reader.ScaleStep > 0 ? reader.PatternValues / reader.ScaleStep : 0];
    private readonly Val?[] _mins = new Val?[reader.MinStep > 0 ? reader.PatternValues / reader.MinStep : 0];

    /// <summary>The kind of the values (float32, or float64 for a wide reading).</summary>
    public ScalarKind Kind => reader.Wide ? ScalarKind.Double : ScalarKind.Float;

    /// <summary>Value <paramref name="u"/> of the block (0 ≤ u &lt; the pattern's values).</summary>
    public Val Value(int u)
    {
        var d = reader.Description;
        var value = Widen(Number(reader.Code, CodeBits(u), u % d.Code.Width));
        if (d.CodeOffset != 0)
        {
            value = _k.AddRounded(value, _k.Constant(value.Kind, d.CodeOffset));
        }

        // The scales of one number: their product made once a step; a vector's own number of the value multiplies apart.
        if (reader.ScaleStep > 0)
        {
            int at = u / reader.ScaleStep;
            _scales[at] ??= Widen(Product(u, 0, reader.ScaleCount));
            value = _k.MulRounded(value, _scales[at]!.Value);
        }

        for (int q = 0; q < reader.ScaleCount; q++)
        {
            if (reader.Factor(q).Type.Width > 1)
            {
                value = _k.MulRounded(value, Widen(FactorValue(u, q)));
            }
        }

        if (reader.MinStep > 0)
        {
            int at = u / reader.MinStep;
            _mins[at] ??= Widen(Product(u, reader.ScaleCount, reader.Factors.Length));
            value = d.MinsAdded ? _k.AddRounded(value, _mins[at]!.Value) : _k.AddRounded(value, -_mins[at]!.Value);
        }

        return value;
    }

    /// <summary>Value <paramref name="u"/>'s code bits (its planes' fields joined, the first the lowest; a codebook's: its entry's index); a 64-bit code's low word and high word.</summary>
    public (Val Low, Val? High) CodeBits(int u)
    {
        var d = reader.Description;
        if (d.Code.Bits == 64)
        {
            var (bit, _) = reader.Field(u, 0);
            return (words.Bits(bit, 32), words.Bits(bit + 32, 32));
        }

        Val? code = null;
        int low = 0;
        for (int p = 0; p < d.Planes.Count; p++)
        {
            var plane = d.Planes[p];
            var (bit, digit) = reader.Field(u, p);
            Val field;
            if (plane.Radix != 0)
            {
                // Digit i of byte b read as a fraction: ⌊Radix · ((b · Radix^i) mod 256) / 256⌋, by integer arithmetic.
                int power = 1;
                for (int i = 0; i < digit; i++)
                {
                    power *= plane.Radix;
                }

                var b = words.Bits(bit, 8);
                field = (((b * power) & 0xFF) * plane.Radix) >> 8;
            }
            else
            {
                field = words.Bits(bit, plane.Bits);
            }

            code = code is { } before ? before | (low == 0 ? field : field << low) : low == 0 ? field : field << low;
            low += plane.Bits;
        }

        return (code!.Value, null);
    }

    // The product of factors [from, to) (those of one number each) covering value u.
    private Val Product(int u, int from, int to)
    {
        Val? product = null;
        for (int q = from; q < to; q++)
        {
            if (reader.Factor(q).Type.Width > 1)
            {
                continue;
            }

            var factor = FactorValue(u, q);
            product = product is { } before ? _k.MulRounded(Widen(before), Widen(factor)) : factor;
        }

        return product!.Value;
    }

    // Factor q's number for value u, its bias added (a vector's: the value's own place in its entry).
    private Val FactorValue(int u, int q)
    {
        var scale = reader.Factor(q);
        Val? bits = null;
        foreach (var (bit, count, low) in reader.FactorPieces(u, q))
        {
            var piece = words.Bits(bit, count);
            bits = bits is { } before ? before | (piece << low) : low == 0 ? piece : piece << low;
        }

        var number = Number(reader.Factors[q], (bits!.Value, null), u % scale.Values % scale.Type.Width);
        return scale.Bias != 0 ? _k.AddRounded(number, _k.Constant(number.Kind, scale.Bias)) : number;
    }

    // The number of `bits` as `reading` reads it (`within`: a codebook entry's place).
    private Val Number(NumberReading reading, (Val Low, Val? High) bits, int within)
    {
        var k = _k;
        var n = reading.Type;
        var code = bits.Low;
        switch (reading.Read)
        {
            case NumberRead.Integer:
            {
                if (n.Bits <= 22)
                {
                    var integer = n.Signed && n.Bits < 32 ? k.BitFieldSExtract(code.AsInt(), 0, n.Bits) : code.AsInt();
                    return (integer + MagicBits).AsFloat() - MagicValue;
                }

                return n.Signed ? k.BitFieldSExtract(code.AsInt(), 0, n.Bits).ToFloat() : code.ToFloat();
            }

            case NumberRead.WideInteger:
                return k.Convert(n.Signed && n.Bits < 32 ? k.BitFieldSExtract(code.AsInt(), 0, n.Bits) : n.Signed ? code.AsInt() : code, ScalarKind.Double);
            case NumberRead.Long:
                return k.Convert(k.FromWords(code, bits.High!.Value, n.Signed ? ScalarKind.Long : ScalarKind.ULong), ScalarKind.Double);
            case NumberRead.Double:
                return k.FromWords(code, bits.High!.Value, ScalarKind.Double);
            case NumberRead.Float32:
                return code.AsFloat();
            case NumberRead.High:
                return (code << (32 - n.Bits)).AsFloat();
            case NumberRead.Half:
                return k.UnpackHalf2x16(code).Low;
            case NumberRead.MiniFloat:
                return MiniFloat(n, code);
            case NumberRead.Bytes:
            {
                var index = n.Width > 1 ? code * n.Width + within : code;
                Val word;
                if (reading.InRegisters)
                {
                    var w = reading.Words!;
                    word = k.UInt(w[0]);
                    var quarter = index >> 2;
                    for (int i = 1; i < w.Length; i++)
                    {
                        word = k.Select(quarter.Eq(i), k.UInt(w[i]), word);
                    }
                }
                else
                {
                    word = tables![(index >> 2) + reading.TableAt];
                }

                var number = (k.BitFieldSExtract(word.AsInt(), ((index & 3) << 3).AsInt(), k.Int(8)) + MagicBits).AsFloat() - MagicValue;
                return reading.Shift == 0 ? number : number * MathF.ScaleB(1f, -reading.Shift);
            }

            case NumberRead.Palette:
            {
                var index = n.Width > 1 ? code * n.Width + within : code;
                var place = k.BitFieldUExtract(tables![(index >> 3) + reading.TableAt], ((index & 7) << 2).AsInt(), k.Int(4));
                var p = reading.Palette!;
                Val word = k.UInt(p[0]);
                var quarter = place >> 2;
                for (int i = 1; i < p.Length; i++)
                {
                    word = k.Select(quarter.Eq(i), k.UInt(p[i]), word);
                }

                var number = (k.BitFieldSExtract(word.AsInt(), ((place & 3) << 3).AsInt(), k.Int(8)) + MagicBits).AsFloat() - MagicValue;
                return reading.Shift == 0 ? number : number * MathF.ScaleB(1f, -reading.Shift);
            }

            default:
            {
                var index = n.Width > 1 ? code * n.Width + within : code;
                var word = tables![(index >> 1) + reading.TableAt];
                var (low, high) = k.UnpackHalf2x16(word);
                return k.Select((index & 1).Eq(0), low, high);
            }
        }
    }

    // A small float's number by bit arithmetic (VulkanReader.MiniFloatBits: the same steps on the device).
    private Val MiniFloat(NumberType n, Val code)
    {
        var k = _k;
        int m = n.Mantissa, sign = n.Signed ? 1 : 0;
        uint magnitudeMask = (1u << (n.Bits - sign)) - 1;
        var magnitude = code & (int)magnitudeMask;
        var e = magnitude >> m;
        var mantissa = m == 0 ? k.UInt(0) : magnitude & (int)((1u << m) - 1);
        var biased = e.AsInt() + (127 - n.ExponentBias);
        var shifted = m == 0 ? mantissa : mantissa << (23 - m);
        Val result = (biased.AsUInt() << 23) | shifted;
        if (127 - n.ExponentBias < 1)
        {
            // Below float32's normal range: a float32 subnormal (the implicit bit shifted down; MiniFloatExact checked none is lost).
            var below = (shifted | 0x800000).ShiftRight((1 - biased).AsUInt());
            result = k.Select(biased < 1, below, result);
        }

        if (n.Subnormals)
        {
            var subnormal = (mantissa.ToFloat() * MathF.ScaleB(1f, 1 - n.ExponentBias - m)).AsUInt();
            result = k.Select(e.Eq(0), subnormal, result);
        }

        uint top = (1u << n.Exponent) - 1;
        if (n.Specials == FloatSpecials.Ieee)
        {
            result = k.Select(e.Eq((int)top), k.Select(mantissa.Eq(0), k.UInt(0x7F800000), k.UInt(0x7FC00000)), result);
        }
        else if (n.Specials == FloatSpecials.AllOnesNaN)
        {
            result = k.Select(magnitude.Eq((int)magnitudeMask), k.UInt(0x7FC00000), result);
        }

        if (sign != 0)
        {
            result = result | ((code >> (n.Bits - 1)) << 31);
        }

        return result.AsFloat();
    }
}
