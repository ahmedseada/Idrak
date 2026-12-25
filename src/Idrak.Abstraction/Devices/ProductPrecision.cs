// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>What a product's route rounds x to before it multiplies (<see cref="XRounding"/>).</summary>
public enum XForm : byte
{
    /// <summary>x as it is (float32): nothing rounded.</summary>
    Exact,

    /// <summary>
    /// int8 digits a block of 32 values: the block's scale its largest magnitude / 127, the first digit round(x / scale)
    /// within ±127, each next digit the rest times 254 rounded so (x / scale = d₁ + d₂ / 254 + d₃ / 254² …).
    /// </summary>
    Int8Blocks,

    /// <summary>
    /// float16 terms, each row (or each block of a row's values) brought into float16's range by a power of two: x = t₁ + t₂
    /// + …, each term the rest rounded to float16.
    /// </summary>
    Float16,

    /// <summary>bfloat16 terms: x = t₁ + t₂ + …, each term the rest rounded to bfloat16.</summary>
    BFloat16,

    /// <summary>E4M3 terms a block of 32 values, each block's power-of-two scale putting its largest magnitude within E4M3's range (MX).</summary>
    E4M3Blocks,

    /// <summary>
    /// E2M1 digits a block of 32 values, each digit's scale the least power of two (UE8M0) at or above its block's largest
    /// magnitude / 6: the first digit x rounded to E2M1 at that scale, each next digit the rest so (kind::mxf4's x).
    /// </summary>
    E2M1Blocks,

    /// <summary>
    /// E2M1 digits a block of 16 values, each digit's scale an unsigned E4M3 (UE4M3, rounded up) at or above its block's
    /// largest magnitude / 6 under the row's power of two: the first digit x rounded to E2M1 at that scale, each next digit
    /// the rest so (kind::mxf4nvf4's x). The row's power of two is the least G with G · 6 · 448 (UE4M3's largest) at or
    /// above the row's largest magnitude; the blocks of 16 are, of each 32 values, values 0 .. 7 with 16 .. 23 and 8 .. 15
    /// with 24 .. 31 (the kind's k order over codes stored a value and the value 16 on in a byte); each code the rest times
    /// its scale's reciprocal (rounded to float32: within 2⁻²⁴ of the quotient, which the bound's half step does not see)
    /// rounded to nearest, ties to even, saturated at 6.
    /// </summary>
    E2M1Blocks16,
}

/// <summary>How a product's route takes x: its form and the digits or terms x is carried in (<see cref="ProductPrecision"/>).</summary>
/// <param name="Form">The form.</param>
/// <param name="Terms">The digits or terms (1: x rounded once; 0 for <see cref="XForm.Exact"/>).</param>
public readonly record struct XRounding(XForm Form, int Terms)
{
    /// <summary>x as it is.</summary>
    public static XRounding Exact => new(XForm.Exact, 0);

    /// <inheritdoc />
    public override string ToString() => Form == XForm.Exact ? "x exact (float32)" : $"x as {Terms} {Form} term{(Terms == 1 ? "" : "s")}";
}

/// <summary>
/// The precision gate of a product that rounds x: the error a route adds stays at most a share of the error the type's
/// own weights carry (an eighth by default, and <see cref="Int8Share"/> for x's int8 digits over a scaled integer block
/// type of codes up to 8 bits: one digit, as the CPU's integer lanes round x; <see cref="ComputeResources.PrecisionShare"/>
/// and <see cref="ComputeResources.Int8PrecisionShare"/> set them: <see cref="ShareOf"/>), and never needs to be
/// below float32 arithmetic (<see cref="Floor"/>, the gate of a type whose values
/// are stored as themselves). Everything here follows from the type's description and the rounding's own arithmetic,
/// never from a type's name: the type's error scale from its codes' step against the block scale that puts a block's
/// extreme at the codes' extreme (<see cref="WeightError"/>), each rounding's error from its digits' or terms' width
/// (<see cref="XError"/>), and the digits or terms a form needs from the two (<see cref="Terms"/>).
/// </summary>
public static class ProductPrecision
{
    /// <summary>The gate's floor: float32 arithmetic's (the bound of a type whose values carry no rounding of their own).</summary>
    public const double Floor = 1e-6;

    /// <summary>
    /// The default share of the type's own error a route may add (the total error then grows by under 1 %): the gate's
    /// share unless <see cref="ComputeResources.PrecisionShare"/> sets another.
    /// </summary>
    public const double Share = 1.0 / 8;

    /// <summary>
    /// The default share of x's int8 digits over a scaled integer block type of codes up to 8 bits (<see cref="IntegerBlocks"/>):
    /// one int8 digit a block of 32 passes every such type at it (an 8-bit code's error, 1/255, times 4 is above one
    /// digit's √32 / (√12 · 127) = 1.29e-2), as the CPU's integer lanes round x; unless
    /// <see cref="ComputeResources.Int8PrecisionShare"/> or <see cref="ComputeResources.PrecisionShare"/> is set.
    /// </summary>
    public const double Int8Share = 4;

    /// <summary>The most digits or terms <see cref="Terms"/> tries.</summary>
    public const int MostTerms = 4;

    /// <summary>
    /// The relative error the type's rounding of its values carries, from its description: a block's scale puts the
    /// block's extreme at the codes' extreme number, so a value is off by up to half the codes' step there, of the block's
    /// half range: the step at the extremes (the larger of the two ends') over the range of the codes' numbers (each code's
    /// number plus the code offset; a codebook's every entry; a plane of digits only its digits' codes). 0 for a type with
    /// no scale: its values are its codes' numbers themselves, nothing rounded (its gate is <see cref="Floor"/>).
    /// </summary>
    public static double WeightError(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        if (description.Scales is not { Count: > 0 } || description.Code.Bits > 16)
        {
            return description.Scales is { Count: > 0 } && description.Code.Kind == NumberKind.Float ? Math.ScaleB(1, -description.Code.Mantissa - 1)
                : description.Scales is { Count: > 0 } ? 1.0 / Math.Max(1, Math.ScaleB(1, description.Code.Bits) - 1) : 0;
        }

        var numbers = new List<double>();
        var code = description.Code;
        for (ulong c = 0; c < 1UL << code.Bits; c++)
        {
            if (!Reachable(description, c))
            {
                continue;
            }

            for (int i = 0; i < code.Width; i++)
            {
                double v = code.Value(c, i) + description.CodeOffset;
                if (double.IsFinite(v))
                {
                    numbers.Add(v);
                }
            }
        }

        // The distinct numbers in order: sorted, equal neighbours walked past.
        numbers.Sort();
        int distinct = 0;
        for (int i = 0; i < numbers.Count; i++)
        {
            if (distinct == 0 || numbers[i] != numbers[distinct - 1])
            {
                numbers[distinct++] = numbers[i];
            }
        }

        if (distinct < 2)
        {
            return 0;
        }

        double top = numbers[distinct - 1], bottom = numbers[0];
        double topStep = top - numbers[distinct - 2];
        double bottomStep = numbers[1] - bottom;
        return Math.Max(topStep, bottomStep) / (top - bottom);
    }

    // Whether code bits `c` can be stored: a plane of digits holds digits below its radix only.
    private static bool Reachable(TypeDescription d, ulong c)
    {
        int low = 0;
        foreach (var plane in d.Planes)
        {
            if (plane.Radix != 0 && (c >> low & ((1UL << plane.Bits) - 1)) >= (ulong)plane.Radix)
            {
                return false;
            }

            low += plane.Bits;
        }

        return true;
    }

    /// <summary>
    /// The gate of <paramref name="description"/> for every form of x but the int8 digits of a scaled integer block type
    /// (<see cref="Gate(TypeDescription, XForm)"/> gives each form's): the most relative error a route may add, the share
    /// in use (<see cref="ComputeResources.PrecisionShare"/>, <see cref="Share"/> by default) of <see cref="WeightError"/>,
    /// at least <see cref="Floor"/>.
    /// </summary>
    public static double Gate(TypeDescription description) => Math.Max(ComputeResources.PrecisionShare * WeightError(description), Floor);

    /// <summary>
    /// The gate of <paramref name="description"/> for x taken as <paramref name="form"/>: that form's share (<see cref="ShareOf"/>)
    /// of <see cref="WeightError"/>, at least <see cref="Floor"/>.
    /// </summary>
    public static double Gate(TypeDescription description, XForm form) => Math.Max(ShareOf(description, form) * WeightError(description), Floor);

    /// <summary>
    /// The share of the type's own error x taken as <paramref name="form"/> may add: for int8 digits over a scaled integer
    /// block type (<see cref="IntegerBlocks"/>), <see cref="ComputeResources.Int8PrecisionShare"/> where it is set, else
    /// <see cref="ComputeResources.PrecisionShare"/> where that is set, else <see cref="Int8Share"/>; for every other form
    /// and type, <see cref="ComputeResources.PrecisionShare"/> (<see cref="Share"/> by default).
    /// </summary>
    public static double ShareOf(TypeDescription description, XForm form)
    {
        ArgumentNullException.ThrowIfNull(description);
        return form == XForm.Int8Blocks && IntegerBlocks(description)
            ? ComputeResources.Int8PrecisionShare ?? ComputeResources.PrecisionShareSetting ?? Int8Share : ComputeResources.PrecisionShare;
    }

    /// <summary>
    /// Whether <paramref name="description"/> is a scaled integer block type of codes up to 8 bits: a type with scales
    /// that the CPU's integer lanes take a byte a code (its codes' numbers whole multiples of a unit within a byte's span:
    /// Q4_K, Q8_0, the 2- to 6-bit K types, the IQ and TQ types), where the CPU rounds x to one int8 digit a block.
    /// </summary>
    public static bool IntegerBlocks(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        return description.Scales is { Count: > 0 } && description.CpuPlan is { Mode: Cpu.CpuBackend.DescribedMode.Integer, P: 1 };
    }

    /// <summary>
    /// What a record made under the shares in effect names them by (a device proof's, a CUDA, Vulkan or HIP device's
    /// measured choices): empty where every form takes <see cref="Share"/> (an eighth set, the shares before the int8
    /// default), else "; precision share S" and, where the int8 digits of integer block types take another share, ", int8 I",
    /// so a record made under other shares is not read.
    /// </summary>
    internal static string ShareNote
    {
        get
        {
            double share = ComputeResources.PrecisionShare, int8 = ComputeResources.Int8PrecisionShare ?? ComputeResources.PrecisionShareSetting ?? Int8Share;
            return share == Share && int8 == Share ? ""
                : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"; precision share {share:R}{(int8 == share ? "" : $", int8 {int8:R}")}");
        }
    }

    /// <summary>
    /// The most relative error (of the RMS) <paramref name="rounding"/> puts in x: int8 digits a block of 32, √32 / (√12 ·
    /// 127 · 254^(D−1)) (a digit's rounding uniform within half its step, s / (2 · 254^(D−1)), s the block's largest
    /// magnitude / 127, and a block's RMS at least its largest magnitude / √32); float terms of p significand bits,
    /// (2^(1−p) / √12)^D (each term's rounding uniform within half an ulp, at most 2^(1−p) of the rest); E4M3 a block of 32
    /// as float terms of 4 bits (its block scale keeps a block's values at or above E4M3's normal numbers but for those far
    /// below the block's largest, which the int8 form's bound covers); E2M1 digits a block of B values as the int8 form's
    /// bound is made (E2M1's numbers span only 12 times, so no float-terms reading holds): a block's RMS at least its largest
    /// magnitude / √B, a digit's error uniform within half the step at the codes' extreme (step 2 at 6: within ± the
    /// scale s, RMS 2s / √12), the rest's largest magnitude at most that half step, and the scale at most r times the
    /// block's largest (its own rounding included: r = 1/3 for a power of two at or above it / 6, (1 + 2⁻³) / 6 for a UE4M3
    /// rounded up), so √B · 2 / √12 · r^D. 0 for x as it is.
    /// </summary>
    public static double XError(XRounding rounding) => rounding.Form switch
    {
        XForm.Exact => 0,
        XForm.Int8Blocks => Math.Sqrt(32) / (Math.Sqrt(12) * 127) / Math.Pow(254, rounding.Terms - 1),
        XForm.Float16 => Math.Pow(Math.ScaleB(1, 1 - 11) / Math.Sqrt(12), rounding.Terms),
        XForm.BFloat16 => Math.Pow(Math.ScaleB(1, 1 - 8) / Math.Sqrt(12), rounding.Terms),
        XForm.E4M3Blocks => Math.Pow(Math.ScaleB(1, 1 - 4) / Math.Sqrt(12), rounding.Terms),
        XForm.E2M1Blocks => Math.Sqrt(32) * 2 / Math.Sqrt(12) * Math.Pow(1.0 / 3, rounding.Terms),
        XForm.E2M1Blocks16 => Math.Sqrt(16) * 2 / Math.Sqrt(12) * Math.Pow((1 + Math.ScaleB(1, -3)) / 6, rounding.Terms),
        _ => double.PositiveInfinity,
    };

    /// <summary>Whether <paramref name="rounding"/> passes the gate of <paramref name="description"/> for its form (<see cref="Gate(TypeDescription, XForm)"/>).</summary>
    public static bool Passes(TypeDescription description, XRounding rounding) => XError(rounding) <= Gate(description, rounding.Form);

    /// <summary>The fewest digits or terms of <paramref name="form"/> that pass the gate of <paramref name="description"/> for that form (1 to <see cref="MostTerms"/>), or 0 where none does.</summary>
    public static int Terms(TypeDescription description, XForm form)
    {
        if (form == XForm.Exact)
        {
            return 0;
        }

        double gate = Gate(description, form);
        for (int terms = 1; terms <= MostTerms; terms++)
        {
            if (XError(new XRounding(form, terms)) <= gate)
            {
                return terms;
            }
        }

        return 0;
    }
}
