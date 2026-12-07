// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Cuda;

// How the kernels hold a table of numbers a code or a factor reads through (a code of at most 8 bits, a factor of a table's
// kind, a per-element read): in its narrowest exact form, read from the description alone and made float32 in registers
// where a value is read. A float's code by bit arithmetic (no table); int8s at a power of two picked by a byte permute
// from words in registers (16 entries at most) or read from a shared copy of the bytes; a codebook of signs as each
// entry's mask (none where the mask is the code); float16s, else int16s at a power of two, two bytes a number; float32
// words only where no narrower form holds every number exactly.
internal sealed partial class DescribedPlan
{
    /// <summary>How a table's numbers are held (<see cref="HeldTable"/>).</summary>
    internal enum Held : byte
    {
        /// <summary>float32 words in a shared copy: no narrower form holds every number exactly.</summary>
        Floats,

        /// <summary>No table: a float's bits made float32's by bit arithmetic, the codes it does not make exactly set one by one.</summary>
        Bits,

        /// <summary>At most 16 int8s (each number · 2^Shift) as words in registers, an entry picked by a byte permute.</summary>
        Permute,

        /// <summary>int8s (each number · 2^Shift) in a shared copy.</summary>
        Bytes,

        /// <summary>A codebook of ±1: each entry's mask (bit i set: value i is −1) in a shared copy, a byte an entry, or none where every entry's mask is its code.</summary>
        Signs,

        /// <summary>float16s in a shared copy, two bytes a number: every number one exactly, not every one an int8 at a power of two.</summary>
        Halves,

        /// <summary>int16s (each number · 2^Shift) in a shared copy, two bytes a number: every number one exactly, not every one a float16.</summary>
        Shorts,
    }

    // The most ranges of codes the bit arithmetic of a float sets by selection (an infinity's, a NaN's, a code without a
    // subnormal); a float with more is held otherwise.
    private const int MostFixes = 8;

    // The most fraction bits an int16 table's numbers take (2^-24 the smallest step: every int16 · 2^-s a normal float32).
    private const int MostShortShift = 24;

    /// <summary>
    /// A table of numbers (a code's or a factor's, <see cref="Read.Table"/>) in its narrowest exact form: every number it
    /// gives is the float32 the table's own number is (<see cref="Numbers"/>), bit for bit.
    /// </summary>
    internal sealed class HeldTable
    {
        private HeldTable(Held held, double[] numbers, int width)
        {
            (Held, Numbers, Width) = (held, numbers, width);
        }

        /// <summary>How the numbers are held.</summary>
        public Held Held { get; }

        /// <summary>The table's numbers (a codebook's: Width an entry).</summary>
        public double[] Numbers { get; }

        /// <summary>Values an entry gives (1: a number a code).</summary>
        public int Width { get; }

        /// <summary><see cref="Held.Permute"/>, <see cref="Held.Bytes"/>: each number · 2^<see cref="Shift"/> as an int8.</summary>
        public sbyte[]? Bytes { get; private init; }

        /// <summary><see cref="Held.Halves"/>: each number's float16 bits; <see cref="Held.Shorts"/>: each number · 2^<see cref="Shift"/> as an int16's bits.</summary>
        public ushort[]? Halfwords { get; private init; }

        /// <summary>The power of two that makes the numbers whole int8s (<see cref="Held.Shorts"/>: whole int16s).</summary>
        public int Shift { get; private init; }

        /// <summary><see cref="Held.Signs"/>: each entry's mask (bit i set: value i is −1); null where every entry's mask is its code.</summary>
        public byte[]? Masks { get; private init; }

        /// <summary><see cref="Held.Bits"/>: the code's bits, whether its top bit is a sign, its mantissa's bits.</summary>
        public int CodeBits { get; private init; }

        /// <inheritdoc cref="CodeBits"/>
        public bool Signed { get; private init; }

        /// <inheritdoc cref="CodeBits"/>
        public int Mantissa { get; private init; }

        /// <summary><see cref="Held.Bits"/>: the power of two the placed bits are multiplied by (127 less the exponent's bias).</summary>
        public int Exponent { get; private init; }

        /// <summary><see cref="Held.Bits"/>: the ranges of codes [Low, High] whose float32 bits are set as they are (the arithmetic does not make them).</summary>
        public (uint Low, uint High, uint Bits)[] Fixes { get; private init; } = [];

        /// <summary>What a shared copy of the table holds (empty: none, the numbers made in registers).</summary>
        public byte[] Image { get; private init; } = [];

        /// <summary>The narrowest exact form of <paramref name="numbers"/>, the table of <paramref name="type"/>'s codes.</summary>
        public static HeldTable Of(NumberType type, double[] numbers)
        {
            int width = type.Width;
            if (type.Kind == NumberKind.Float && width == 1 && FloatBits(type, numbers) is { } bits)
            {
                return bits;
            }

            if (width > 1 && width <= 8 && numbers.All(v => v is 1.0 or -1.0))
            {
                // A codebook of signs: an entry's mask; none where every entry's mask is its own code.
                int entries = numbers.Length / width;
                var masks = new byte[entries];
                for (int s = 0; s < entries; s++)
                {
                    for (int i = 0; i < width; i++)
                    {
                        masks[s] |= (byte)(numbers[s * width + i] < 0 ? 1 << i : 0);
                    }
                }

                bool own = Enumerable.Range(0, entries).All(s => masks[s] == s);
                return new HeldTable(Held.Signs, numbers, width) { Masks = own ? null : masks, Image = own ? [] : masks };
            }

            for (int s = 0; s <= 7; s++)
            {
                if (numbers.All(v => double.IsFinite(v) && !(v == 0 && double.IsNegative(v)) && Math.ScaleB(v, s) == Math.Round(Math.ScaleB(v, s))
                    && Math.ScaleB(v, s) is >= -128 and <= 127))
                {
                    sbyte[] bytes = [.. numbers.Select(v => (sbyte)Math.ScaleB(v, s))];
                    return width == 1 && numbers.Length <= 16
                        ? new HeldTable(Held.Permute, numbers, width) { Bytes = bytes, Shift = s }
                        : new HeldTable(Held.Bytes, numbers, width) { Bytes = bytes, Shift = s, Image = [.. bytes.Select(b => (byte)b)] };
                }
            }

            // float16s: each number's float32 that of a float16 (an infinity and a signed zero as they are; no NaN, whose bits
            // a conversion need not keep).
            if (numbers.All(v => !double.IsNaN(v) && BitConverter.SingleToUInt32Bits((float)(Half)(float)v) == BitConverter.SingleToUInt32Bits((float)v)))
            {
                ushort[] halves = [.. numbers.Select(v => BitConverter.HalfToUInt16Bits((Half)(float)v))];
                return new HeldTable(Held.Halves, numbers, width) { Halfwords = halves, Image = ImageOf(halves) };
            }

            // int16s at a power of two: each number int16 · 2^-s exactly (float32 holds it: at most 15 bits from 2^-s on).
            for (int s = 0; s <= MostShortShift; s++)
            {
                if (numbers.All(v => double.IsFinite(v) && !(v == 0 && double.IsNegative(v)) && Math.ScaleB(v, s) == Math.Round(Math.ScaleB(v, s))
                    && Math.ScaleB(v, s) is >= short.MinValue and <= short.MaxValue))
                {
                    ushort[] shorts = [.. numbers.Select(v => (ushort)(short)Math.ScaleB(v, s))];
                    return new HeldTable(Held.Shorts, numbers, width) { Halfwords = shorts, Shift = s, Image = ImageOf(shorts) };
                }
            }

            return new HeldTable(Held.Floats, numbers, width) { Image = [.. numbers.SelectMany(v => BitConverter.GetBytes(BitConverter.SingleToUInt32Bits((float)v)))] };
        }

        // Two bytes a number, the low byte first (a shared copy's image).
        private static byte[] ImageOf(ushort[] halfwords)
        {
            var image = new byte[2 * halfwords.Length];
            for (int i = 0; i < halfwords.Length; i++)
            {
                (image[2 * i], image[2 * i + 1]) = ((byte)halfwords[i], (byte)(halfwords[i] >> 8));
            }

            return image;
        }

        // A float of at most 8 exponent bits by bit arithmetic: its sign to bit 31, its exponent and mantissa under float32's
        // (the mantissa's top bit at bit 22), the word as float32 times 2^(127 − bias): every finite code whose number that
        // makes exactly (a subnormal's too: float32's subnormal scaled up), the others (an infinity, a NaN, a code without a
        // subnormal) set as the table's float32 bits are, in at most MostFixes ranges of codes. Null where it does not read so.
        private static HeldTable? FloatBits(NumberType type, double[] numbers)
        {
            int exponent = 127 - type.ExponentBias, bits = type.Bits;
            if (type.Exponent > 8 || type.Mantissa > 23 || bits > 16 || exponent is < -126 or > 127 || numbers.Length != 1 << bits)
            {
                return null;
            }

            var fixes = new List<(uint Low, uint High, uint Bits)>();
            for (uint c = 0; c < numbers.Length; c++)
            {
                uint table = BitConverter.SingleToUInt32Bits((float)numbers[c]);
                float made = BitConverter.UInt32BitsToSingle(Placed(c, bits, type.Signed, type.Mantissa)) * MathF.ScaleB(1f, exponent);
                if (double.IsFinite(numbers[c]) && float.IsFinite(made) && BitConverter.SingleToUInt32Bits(made) == table)
                {
                    continue;
                }

                if (fixes.Count > 0 && fixes[^1].High == c - 1 && fixes[^1].Bits == table)
                {
                    fixes[^1] = (fixes[^1].Low, c, table);
                }
                else
                {
                    fixes.Add((c, c, table));
                }
            }

            return fixes.Count > MostFixes ? null
                : new HeldTable(Held.Bits, numbers, 1) { CodeBits = bits, Signed = type.Signed, Mantissa = type.Mantissa, Exponent = exponent, Fixes = [.. fixes] };
        }

        /// <summary>A code's bits placed as float32's: its sign (a signed code's top bit) at bit 31, the rest from bit 23 − mantissa.</summary>
        public static uint Placed(uint code, int bits, bool signed, int mantissa) => signed
            ? (code >> (bits - 1) & 1) << 31 | (code & ((1u << (bits - 1)) - 1)) << (23 - mantissa)
            : code << (23 - mantissa);
    }

    /// <summary>The code's table (a code read through one, not the module's global array) in its narrowest exact form, else null.</summary>
    public HeldTable? CodeHeld { get; private set; }

    /// <summary>
    /// What a block copies into the first bytes of its shared memory from the module's constant array, as 32-bit words: each
    /// held table's image (<see cref="HeldTable.Image"/>; the code's, then each factor's in order), each from a multiple of 4
    /// bytes. Empty where every table is made in registers.
    /// </summary>
    public uint[] TableWords { get; private set; } = [];

    /// <summary>The code table's byte in the shared copy (-1: not there).</summary>
    public int CodeTableAt { get; private set; } = -1;

    /// <summary>Each factor's table's byte in the shared copy (-1: not there).</summary>
    public int[] FactorTableAt { get; private set; } = [];

    // The tables' narrowest exact forms (CodeHeld; each factor's own, made with it) and their shared copy's words.
    private void MakeHeld()
    {
        CodeHeld = CodeTable is { } table && !BookGlobal ? HeldTable.Of(Description.Code, table) : null;
        var image = new List<byte>();
        int Place(HeldTable? held)
        {
            if (held is not { Image.Length: > 0 } own)
            {
                return -1;
            }

            int at = image.Count;
            image.AddRange(own.Image);
            while (image.Count % 4 != 0)
            {
                image.Add(0);
            }

            return at;
        }

        CodeTableAt = Place(CodeHeld);
        FactorTableAt = [.. Factors.Select(f => Place(f.Held))];
        TableWords = [.. Enumerable.Range(0, image.Count / 4).Select(w => BitConverter.ToUInt32([.. image.Skip(4 * w).Take(4)]))];
    }
}

// The held tables' reads as instructions (the described lane's DescribedBlock, the per-element reads' text).
internal static partial class PtxKernels
{
    // 1.5 · 2^(23 − shift) as float32 bits and as a number: an integer v in [-2^22, 2^22) added to the bits is
    // 1.5 · 2^(23 − shift) + v · 2^−shift (its ulp there 2^−shift).
    private static int MagicBitsAt(int shift) => ((150 - shift) << 23) | 0x400000;

    private static double MagicValueAt(int shift) => Math.ScaleB(1.5, 23 - shift);

    /// <summary>
    /// The lines making float32 register <paramref name="target"/> int8 <paramref name="value"/> (a 32-bit register, sign
    /// extended) times 2^−<paramref name="shift"/>, exactly: the integer added to a float's bits whose ulp is 2^−shift, less
    /// that float. <paramref name="scratch"/> a 32-bit register; each line under <paramref name="guard"/>.
    /// </summary>
    internal static IEnumerable<string> WholeLines(string value, string target, int shift, string scratch, string guard = "")
    {
        var inv = CultureInfo.InvariantCulture;
        yield return string.Create(inv, $"{guard}add.s32 {scratch}, {value}, {MagicBitsAt(shift)};");
        yield return string.Create(inv, $"{guard}mov.b32 {target}, {scratch};");
        yield return string.Create(inv, $"{guard}sub.rn.f32 {target}, {target}, 0f{BitConverter.SingleToUInt32Bits((float)MagicValueAt(shift)):X8};");
    }

    /// <summary>
    /// The lines making float32 register <paramref name="target"/> the number of a float's code in <paramref name="code"/>
    /// (its bits, zero above) by bit arithmetic (<see cref="DescribedPlan.Held.Bits"/>): its bits placed as float32's, times
    /// 2^Exponent, then each range of codes the arithmetic does not make set to the table's bits. <paramref name="bits"/>
    /// and <paramref name="sign"/> 32-bit registers, <paramref name="fix"/> a predicate; each line under
    /// <paramref name="guard"/>.
    /// </summary>
    internal static IEnumerable<string> FloatBitsLines(DescribedPlan.HeldTable held, string code, string target, string bits, string sign, string fix, string guard = "")
    {
        var inv = CultureInfo.InvariantCulture;
        int up = 23 - held.Mantissa;
        yield return string.Create(inv, $"{guard}shl.b32 {bits}, {code}, {up};");
        if (held.Signed)
        {
            yield return string.Create(inv, $"{guard}and.b32 {bits}, {bits}, {((1u << (held.CodeBits - 1)) - 1) << up};");
            yield return string.Create(inv, $"{guard}shr.b32 {sign}, {code}, {held.CodeBits - 1};");
            yield return string.Create(inv, $"{guard}bfi.b32 {bits}, {sign}, {bits}, 31, 1;");
        }

        if (held.Exponent != 0)
        {
            yield return string.Create(inv, $"{guard}mov.b32 {target}, {bits};");
            yield return string.Create(inv, $"{guard}mul.rn.f32 {target}, {target}, 0f{BitConverter.SingleToUInt32Bits(MathF.ScaleB(1f, held.Exponent)):X8};");
            if (held.Fixes.Length == 0)
            {
                yield break;
            }

            yield return string.Create(inv, $"{guard}mov.b32 {bits}, {target};");
        }

        foreach (var (low, high, value) in held.Fixes)
        {
            if (low == high)
            {
                yield return string.Create(inv, $"{guard}setp.eq.u32 {fix}, {code}, {low};");
            }
            else
            {
                yield return string.Create(inv, $"{guard}setp.ge.u32 {fix}, {code}, {low};");
                yield return string.Create(inv, $"{guard}setp.le.and.u32 {fix}, {code}, {high}, {fix};");
            }

            yield return string.Create(inv, $"{guard}selp.b32 {bits}, {value}, {bits}, {fix};");
        }

        yield return string.Create(inv, $"{guard}mov.b32 {target}, {bits};");
    }

    /// <summary>
    /// The lines making 32-bit register <paramref name="target"/> entry <paramref name="index"/> (below 16) of
    /// <paramref name="bytes"/> (at most 16 int8s, <see cref="DescribedPlan.Held.Permute"/>) sign extended: the entries as
    /// words in registers (<paramref name="words"/>: as many as 2 for 8 entries or fewer, else 4), a byte permute picking
    /// the entry into byte 0 and its sign into bytes 1 - 3 (entries 0 - 7, and 8 - 15 where there are more, then the one
    /// bit 3 of the index picks). <paramref name="selector"/>, <paramref name="other"/> 32-bit registers,
    /// <paramref name="high"/> a predicate.
    /// </summary>
    internal static IEnumerable<string> PermuteLines(sbyte[] bytes, string index, string target, string[] words, string selector, string other, string high)
    {
        var inv = CultureInfo.InvariantCulture;
        var packed = new uint[4];
        for (int i = 0; i < bytes.Length; i++)
        {
            packed[i / 4] |= (uint)(byte)bytes[i] << (8 * (i % 4));
        }

        bool sixteen = bytes.Length > 8;
        if (sixteen)
        {
            yield return string.Create(inv, $"and.b32 {selector}, {index}, 7;");
        }

        // Each nibble the entry's index; nibbles 1 - 3 with bit 3 set (its byte's sign replicated).
        yield return string.Create(inv, $"mad.lo.u32 {selector}, {(sixteen ? selector : index)}, 4369, 34944;");
        for (int w = 0; w < (sixteen ? 4 : 2); w++)
        {
            yield return string.Create(inv, $"mov.b32 {words[w]}, 0x{packed[w]:X8};");
        }

        yield return string.Create(inv, $"prmt.b32 {target}, {words[0]}, {words[1]}, {selector};");
        if (sixteen)
        {
            yield return string.Create(inv, $"prmt.b32 {other}, {words[2]}, {words[3]}, {selector};");
            yield return string.Create(inv, $"setp.gt.u32 {high}, {index}, 7;");
            yield return string.Create(inv, $"selp.b32 {target}, {other}, {target}, {high};");
        }
    }
}
