// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Cuda;

// The block-scaled float4 lane's reading of a plan (PtxKernels.Float4.cs, CudaBackend.Float4.cs): the codes multiplied as
// they are stored by mma.sync kind::mxf4nvf4 (E2M1 by E2M1, a UE4M3 scale every 16 of k on both sides), x carried in E2M1
// digits a block of 16 (XForm.E2M1Blocks16). Everything from the description: the codes' numbers E2M1's code by code, one
// scale a block whose numbers are powers of two, and the int8 fragments' places (the integer lane's, NarrowFields) one
// word of four bytes a thread.
internal sealed partial class DescribedPlan
{
    // The tensor cores' float4 kind, described as a type's code is: 2 exponent bits biased by 1, 1 mantissa bit, a sign, the
    // exponent 0 a subnormal, every code finite (E2M1). A code reads as it is stored where its number is this one's.
    private static readonly NumberType KindE2M1 = NumberType.Floating(2, 1, bias: 1, specials: FloatSpecials.None);

    /// <summary>
    /// The E2M1 digits the block-scaled float4 lane carries x in (a block of 16 values, each digit's scale a UE4M3 under
    /// the row's power of two: <see cref="XForm.E2M1Blocks16"/>), the fewest whose rounding passes the type's gate
    /// (ProductPrecision.Terms, from the description); 0 where the lane does not read the plan (<see cref="Float4Reason"/>).
    /// </summary>
    public int Float4Digits { get; private set; }

    /// <summary>Why the block-scaled float4 lane does not read the plan, or null where it does.</summary>
    public string? Float4Reason { get; private set; }

    /// <summary>
    /// Per step of 32 values of a pattern block: thread 0's first byte of its word of codes in the pattern block (the four
    /// bytes from it hold values 0 .. 3 in their low halves and 16 .. 19 in their high halves; thread t's word 4t bytes on):
    /// the word is the kind's A register as stored, its k order 8t + 2i value 4t + i, 8t + 2i + 1 value 16 + 4t + i.
    /// </summary>
    public int[] Float4Codes { get; private set; } = [];

    /// <summary>Per step of 32 values of a pattern block: the byte of the step's scale (its bits from bit 0 of that byte).</summary>
    public int[] Float4Scales { get; private set; } = [];

    /// <summary>The scale's bits.</summary>
    public int Float4ScaleBits { get; private set; }

    /// <summary>The scale code whose number is 1: a finite code c's number is 2^(c − Float4One).</summary>
    public int Float4One { get; private set; }

    /// <summary>Whether each scale code (by its bits) is finite; a weight holding a code that is not is not read by the lane.</summary>
    public bool[] Float4Finite { get; private set; } = [];

    // The lane's reading of the plan (Float4Codes and the rest), or why it does not read it.
    private string? Float4()
    {
        var d = Description;
        if (NarrowReason is not null || NarrowChunk != 32 || NarrowBook || NarrowRadix is not null)
        {
            return "the integer lane over narrow codes does not read the plan a chunk of 32 values (the float4 lane takes its fragments' places)";
        }

        if (d.Code.Bits != 4 || d.Code.Width != 1 || d.Planes.Count != 1 || PtxKernels.Float4LeastStage % PatternValues != 0
            || PtxKernels.Float4LeastStage / PatternValues * PatternBytes % 4 != 0)
        {
            return "the codes are not of 4 bits in one plane, or a pattern block does not divide the lane's stages (multiples of 128 values) into whole words";
        }

        for (ulong c = 0; c < 16; c++)
        {
            double number = d.Code.Value(c) + d.CodeOffset;
            if (number != KindE2M1.Value(c))
            {
                return string.Create(CultureInfo.InvariantCulture, $"code {c}'s number {number} is not E2M1's (the tensor cores' float4 kind) for the same bits");
            }
        }

        if (d.Scales is not [var scale] || d.Mins is { Count: > 0 } || Factors.Length != 1 || Factors[0].Width != 1 || scale.Type.Bits > 8)
        {
            return "not one scale of at most 8 bits a block (and no minimum)";
        }

        // Each finite scale code's number a power of two, 2^(c − one) for one `one` (the code's own steps, read from its numbers).
        int? one = null;
        var finite = new bool[1 << scale.Type.Bits];
        for (int c = 0; c < finite.Length; c++)
        {
            double number = scale.Type.Value((ulong)c) + scale.Bias;
            if (!double.IsFinite(number))
            {
                continue;
            }

            int exponent = Math.ILogB(number);
            if (number <= 0 || Math.ScaleB(1.0, exponent) != number || one is { } known && known != c - exponent)
            {
                return string.Create(CultureInfo.InvariantCulture, $"scale code {c}'s number {number} is not 2^(code − a constant)");
            }

            one = c - exponent;
            finite[c] = true;
        }

        if (one is null)
        {
            return "no scale code is finite";
        }

        // Each step's int8 fragment words (values 4t .. 4t + 3, 16 + 4t ..) one word of four bytes: value i the low half of
        // byte i, value 16 + i its high half, thread t's four bytes 4t on; its chunk's scale whole at a byte's bit 0.
        if (NarrowDeltaBytes[0] is not [0, 4, 8, 12] || NarrowDeltaShifts[0].Any(s => s != 0))
        {
            return "the four threads' codes of a step are not four bytes apart";
        }

        int steps = PatternValues / 32;
        var (codes, scales) = (new int[steps], new int[steps]);
        for (int s = 0; s < steps; s++)
        {
            var fields = NarrowFields[s];
            int first = fields[0][0].Byte;
            for (int i = 0; i < 4; i++)
            {
                if (fields[i][0] != new Field(0, first + i, 0, 4, 0) || fields[4 + i][0] != new Field(0, first + i, 4, 4, 0))
                {
                    return string.Create(CultureInfo.InvariantCulture, $"step {s}'s values 0 .. 3 and 16 .. 19 are not the low and high halves of four consecutive bytes");
                }
            }

            if (NarrowGroups[s][0] != NarrowGroups[s][1] || Groups[NarrowGroups[s][0]][0] is not [{ Shift: 0 } piece] || piece.Bits != scale.Type.Bits)
            {
                return string.Create(CultureInfo.InvariantCulture, $"step {s}'s scale is not one field at a byte's bit 0");
            }

            (codes[s], scales[s]) = (first, piece.Byte);
        }

        int digits = ProductPrecision.Terms(d, XForm.E2M1Blocks16);
        if (digits == 0)
        {
            return string.Create(CultureInfo.InvariantCulture, $"no count of E2M1 digits of x up to {ProductPrecision.MostTerms} passes the type's gate ({Gate:E2})");
        }

        (Float4Codes, Float4Scales, Float4ScaleBits, Float4One, Float4Finite, Float4Digits) = (codes, scales, scale.Type.Bits, one.Value, finite, digits);
        return null;
    }
}
