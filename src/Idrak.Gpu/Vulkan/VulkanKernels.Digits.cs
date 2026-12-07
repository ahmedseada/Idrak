// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// The form the integer lanes take x in (XForm.Int8Blocks, as ProductPrecision's emulation and the proof's host rounding
/// take it): each row of x in blocks of <see cref="Block"/> values, each block's scale its largest magnitude / 127 and its
/// inverse 127 / that (0 for a block of zeros), each value's first digit rint(x · inverse) within ±127 (ties to even), each
/// next digit the rest times 254 so rounded; every operation float32, each rounded on its own (the divisions exact: by
/// integer long division, not the driver's). Three storages:
/// <list type="bullet">
/// <item>digits: [<see cref="Digits"/>, rows, cols] int8s, four to a 32-bit word (value j's at byte j mod 4, little-endian):
/// digit d of row r, values j to j + 3 (j a multiple of 4), at word ((d · rows + r) · cols + j) / 4;</item>
/// <item>scales: [rows, cols / 32] float32, each block's scale;</item>
/// <item>sums (where <see cref="Chunk"/> is 16 or 32): [rows, cols / Chunk] float32, each chunk's digits summed apart (in
/// int32) and joined d₁ + (d₂ + (d₃ + …) / 254) / 254 from the last digit's sum down, each division exact, each addition
/// rounded once: what a lane multiplies a chunk's minimum by.</item>
/// </list>
/// The standalone kernel (<see cref="VulkanKernels.XDigitsKernel"/>) writes it; P2's tiles and the dot lanes read it; P4's
/// writers write it as they write x.
/// </summary>
/// <param name="Digits">The int8 digits a value (1 to <see cref="ProductPrecision.MostTerms"/>).</param>
/// <param name="Chunk">The values a chunk sum covers (16 or 32), or 0 where none is kept.</param>
internal sealed record XDigitFormat(int Digits, int Chunk)
{
    /// <summary>Values a block's scale covers.</summary>
    public const int Block = 32;

    /// <summary>The words of the digits of x [rows, cols].</summary>
    public long DigitWords(int rows, int cols) => (long)Digits * rows * cols / 4;

    /// <summary>The block scales of x [rows, cols].</summary>
    public long ScaleCount(int rows, int cols) => (long)rows * cols / Block;

    /// <summary>The chunk sums of x [rows, cols] (0 where none is kept).</summary>
    public long SumCount(int rows, int cols) => Chunk > 0 ? (long)rows * cols / Chunk : 0;

    /// <summary>The word of digit <paramref name="digit"/> of row <paramref name="row"/>, values <paramref name="j"/> to j + 3 (j a multiple of 4).</summary>
    public long DigitWord(int digit, int row, int j, int rows, int cols) => ((long)(digit * rows + row) * cols + j) / 4;

    /// <summary>Whether x [rows, cols] takes this form: whole blocks of 32 values a row.</summary>
    public static bool Takes(int cols) => cols > 0 && cols % Block == 0;
}

internal static partial class VulkanKernels
{
    /// <summary>
    /// a / b correctly rounded to float32 (round to nearest, ties to even), by integer long division: <paramref name="a"/> a
    /// float32 of either sign, <paramref name="b"/> a positive normal float32. A zero or subnormal a gives a zero of a's sign
    /// (a device may flush subnormals: none is made); a quotient past float32's range infinity, below its normal range zero.
    /// The driver's own division is not exact on every device.
    /// </summary>
    internal static Val ExactQuotient(KernelBuilder k, Val a, Val b)
    {
        var ua = a.AsUInt();
        var sign = ua & unchecked((int)0x80000000);
        var magnitude = ua & 0x7FFFFFFF;
        var ub = b.AsUInt() & 0x7FFFFFFF;
        var ea = (magnitude >> 23).AsInt();
        var eb = (ub >> 23).AsInt();
        var ma = (magnitude & 0x7FFFFF) | 0x800000;
        var mb = (ub & 0x7FFFFF) | 0x800000;
        var below = ma < mb;
        var numerator = k.Select(below, ma << 1, ma);                     // numerator / mb in [1, 2)
        var exponent = ea - eb + 127 - k.Select(below, k.Int(1), k.Int(0));

        // The quotient's 25 bits (its 24 and one more) a byte at a time after the first: numerator · 2^24 = q · mb + r.
        var rest = numerator - mb;
        var quotient = k.UInt(1);
        for (int step = 0; step < 3; step++)
        {
            var shifted = rest << 8;
            var digit = shifted / mb;
            rest = shifted - digit * mb;
            quotient = (quotient << 8) | digit;
        }

        var mantissa = quotient >> 1;
        var guard = (quotient & 1).Ne(0);
        var up = guard & (rest.Ne(0) | (mantissa & 1).Ne(0));
        mantissa = mantissa + k.Select(up, k.UInt(1), k.UInt(0));
        var bits = ((exponent - 1).AsUInt() << 23) + mantissa;          // a carry into 2^24 raises the exponent itself
        bits = k.Select(exponent >= 255, k.UInt(0x7F800000), bits);
        bits = k.Select((exponent < 1) | ea.Eq(0), k.UInt(0), bits);
        return (bits | sign).AsFloat();
    }

    /// <summary>
    /// The kernel writing x [rows, cols] in <paramref name="format"/> (<see cref="XDigitFormat"/>): one invocation a block of
    /// 32 values (its 32 values in eight 16-byte loads), over the grid in strides. Bindings x, digits, scales (and sums where
    /// the format keeps them); push constants rows, cols.
    /// </summary>
    internal static SpirvKernel XDigitsKernel(XDigitFormat format, int width = 64)
    {
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"x_digits_d{format.Digits}_c{format.Chunk}"), width);
        var x = k.Buffer("x");
        var digits = k.Buffer("digits");
        var scales = k.Buffer("scales");
        var sums = format.Chunk > 0 ? k.Buffer("sums") : null;
        var rows = k.PushInt("rows");
        var cols = k.PushInt("cols");
        var perRow = cols / XDigitFormat.Block;
        k.For(k.GlobalX, rows * perRow, block =>
        {
            var row = block / perRow;
            var j0 = (block % perRow) * XDigitFormat.Block;
            var first = row * cols + j0;
            var values = new Val[XDigitFormat.Block];
            for (int q = 0; q < XDigitFormat.Block / 4; q++)
            {
                var (a, b, c, d) = x.UInt4((first >> 2) + q);
                (values[4 * q], values[4 * q + 1], values[4 * q + 2], values[4 * q + 3]) = (a.AsFloat(), b.AsFloat(), c.AsFloat(), d.AsFloat());
            }

            XBlock(k, format, values, digits, scales, sums, row, rows, cols, j0, block);
        }, k.GridStrideX);

        return k.Build();
    }

    /// <summary>
    /// The storages a writer of x writes its digits into, after its own (<see cref="XDigitFormat"/>): digits, scales, and
    /// sums where the format keeps them.
    /// </summary>
    internal sealed record XDigitBindings(Buf Digits, Buf Scales, Buf? Sums)
    {
        /// <summary>Declares the three (or two) bindings, in that order.</summary>
        public static XDigitBindings Declare(KernelBuilder k, XDigitFormat format) =>
            new(k.Buffer("digits"), k.Buffer("scales"), format.Chunk > 0 ? k.Buffer("sums") : null);
    }

    /// <summary>
    /// A block of 32 values a writer of x computed and wrote (in <paramref name="local"/> from <paramref name="offset"/>),
    /// rounded in <paramref name="format"/> and written as the standalone kernel does (<see cref="XBlock"/>, the same
    /// code): row <paramref name="row"/> of <paramref name="rows"/>, columns <paramref name="j0"/> to j0 + 31 of
    /// <paramref name="cols"/>.
    /// </summary>
    internal static void XBlockOf(KernelBuilder k, XDigitFormat format, SharedArray local, int offset, XDigitBindings to, Val row, Val rows, Val cols, Val j0)
    {
        var values = new Val[XDigitFormat.Block];
        for (int q = 0; q < values.Length; q++)
        {
            values[q] = local[k.Int(offset + q)];
        }

        XBlock(k, format, values, to.Digits, to.Scales, to.Sums, row, rows, cols, j0, (row * cols + j0) / XDigitFormat.Block);
    }

    // One block of 32 values of x [rows, cols] rounded in `format` and written: row `row`, first column `j0`, its scale at
    // `block` (row · cols / 32 + j0 / 32). The standalone kernel's body and every writer's: one rounding.
    private static void XBlock(KernelBuilder k, XDigitFormat format, Val[] values, Buf digits, Buf scales, Buf? sums, Val row, Val rows, Val cols, Val j0, Val block)
    {
        var most = k.Abs(values[0]);
        for (int i = 1; i < values.Length; i++)
        {
            most = k.Max(most, k.Abs(values[i]));
        }

        var zero = most.Eq(0);
        var inverse = k.Select(zero, k.Float(0f), ExactQuotient(k, k.Float(127f), most));
        scales[block] = k.Select(zero, k.Float(0f), ExactQuotient(k, most, k.Float(127f)));

        // The digits of each value, packed four to a word a digit; each digit's sum over each chunk (int32).
        int chunks = format.Chunk > 0 ? XDigitFormat.Block / format.Chunk : 0;
        var chunkSums = new Val?[format.Digits, Math.Max(1, chunks)];
        var words = new Val?[format.Digits, XDigitFormat.Block / 4];
        for (int i = 0; i < values.Length; i++)
        {
            var rest = k.MulRounded(values[i], inverse);
            for (int dg = 0; dg < format.Digits; dg++)
            {
                var digit = k.Clamp(k.RoundEven(rest), k.Float(-127f), k.Float(127f));
                var integer = digit.ToInt();
                var lane = (integer & 0xFF).AsUInt();
                int w = i / 4, shift = 8 * (i % 4);
                words[dg, w] = words[dg, w] is { } before ? before | (lane << shift) : lane;
                if (chunks > 0)
                {
                    int c = i / format.Chunk;
                    chunkSums[dg, c] = chunkSums[dg, c] is { } sum ? sum + integer : integer;
                }

                if (dg + 1 < format.Digits)
                {
                    rest = k.MulRounded(k.AddRounded(rest, -digit), k.Float(254f));
                }
            }
        }

        for (int dg = 0; dg < format.Digits; dg++)
        {
            var at = (((dg * rows + row) * cols + j0) >> 2);
            for (int w = 0; w < XDigitFormat.Block / 4; w++)
            {
                digits[at + w] = words[dg, w]!.Value;
            }
        }

        if (sums is not null)
        {
            for (int c = 0; c < chunks; c++)
            {
                var sum = chunkSums[format.Digits - 1, c]!.Value.ToFloat();
                for (int dg = format.Digits - 2; dg >= 0; dg--)
                {
                    sum = k.AddRounded(chunkSums[dg, c]!.Value.ToFloat(), ExactQuotient(k, sum, k.Float(254f)));
                }

                sums[(row * cols + j0) / format.Chunk + c] = sum;
            }
        }
    }
}
