// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Types;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Text.Plugins.Qwen;

// The type abstraction (IElementType): every type, the library's and any other, read and written through the interface's
// defaults from its description alone. The proofs: alien descriptions (a generator of types no file uses) read bit for bit
// as their descriptions decode; the encoder writes each of them, every code reachable, its error measured against the
// least-squares bound of the codes it chose; a type defined outside the library read, written and multiplied by the CPU.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] TypeGroup =
    [
        ("types: the built-in list holds each type once, each valid and written, its native kind from its description; every description equal by value to a copy of itself and to no other type's", TypesBuiltInList),
        ("types: every built-in and alien type read through the default matches its description's own decode, bit for bit", TypesReadAsDescribed),
        ("types: a described type's reading of many values (spread over the threads) is its reading group by group, bit for bit, as float32 and as float64, a last group of fewer values too", TypesReadSpread),
        ("types: the arithmetic rounding of wide codes is the table's rounding on every narrow float and integer", TypesWideRounding),
        ("types: an evenly spaced grid's targets eight at a time in float32 (a grid exact in floats) and four at a time take the ranks one at a time takes (midpoints, ties, ends, NaN)", TypesUniformFours),
        ("types: the encoder writes every alien type: finite, every code reachable, its error against the least-squares bound", TypesEncoderWrites),
        ("types: wide scale levels' numbers ordered, stored and rounded by their own arithmetic", TypesWideLevels),
        ("types: Q8_1's and Q8_K's sums written from the values stored and read back", TypesSums),
        ("types: int8 and int16 rows carry their own float32 scale, equal by description a length, read, written and multiplied", TypesRowScale),
        ("types: 32- and 64-bit machine formats written from float64 and read back without narrowing", TypesNoNarrowing),
        ("types: a type defined outside the library is read, written and multiplied through the interface alone", TypesOutside),
        ("types: a float16 or bfloat16 prompt's product against a float64 reference, a row of x past float16's range and a row of tiny values included", TypesHalfPrompt),
        ("types: CUDA's float tile at widths off its grid of 8 (k's tail of 1 to 7 values; float32 rows of 4-, 8- and 16-byte alignment, float16 and bfloat16 rows of 2, 4 and 8; m and n past its tiles): every tile shape and k split offered and taking the product, each output within float32's rounding of the float64 sum, the bits the same lane gives over x and W with zero columns to the next multiple of 8", TypesFloatTileOffGrid),
        ("types: a typed tensor holds its type's bytes and reads back through its type", TypesTypedTensors),
        ("types: a stored tensor made a piece of rows at a time holds the bytes every built-in type writes whole, and reads back a piece at a time", TypesStoredPieces),
        ("types: a stored tensor past 2 GiB (int64, float64, float32) is made, read back, looked up and multiplied by every lane, every output exact", TypesPastTwoGiB),
        ("types: safetensors tensors read as their dtypes' types, their bytes as stored", TypesSafetensors),
        ("types: a Qwen3 checkpoint in bfloat16 loads its projections and table as stored, or written as any type", TypesLoadTyped),
        ("types: a checkpoint loaded onto a device whose memory is not the host's makes its weights there a bounded piece at a time: float32 values (a weight as float32 where the device's products read no float32 rows) and a type's encoder's bytes, each bit for bit the reference's; a transposed weight laid out on the device through a scratch where it reports room, else on the host; the host makes under a quarter of the weights' bytes", TypesDeviceLoadPieces),
        ("types: norm gains and biases load as their checkpoint stores them (bfloat16 kept, never written as the weights' type), the logits and greedy text a float32 twin's", TypesStoredVectors),
        ("types: a bfloat16 Qwen3 checkpoint saved keeps every tensor's type and bytes, kept as stored or as float32 masters rounded back (SavedTypes.AsStored, the default), and loads back to the same logits bit for bit; AsHeld writes the masters whole as float32 and Float32 every tensor; weights written as q8_0 at load are refused naming q8_0 and SavedTypes.Float32 (no file left), and written as float32 values with it", TypesSaveKeepsTypes),
        ("types: the precision gate follows from each description: the weights' error from the codes' step at their extremes, x's digits and terms from it (an eighth set: two int8 digits for Q8_0, Q4_K, Q4_1, Q5_0 and IQ4_NL); at the default every scaled integer block type of codes up to 8 bits (ProductPrecision.IntegerBlocks: the CPU's integer lanes' types) takes x as one int8 digit, every other form and type as under an eighth", TypesPrecisionGate),
        ("types: the precision gate's shares are settings (ComputeResources.PrecisionShare, IDRAK_PRECISION_SHARE; ComputeResources.Int8PrecisionShare, IDRAK_INT8_PRECISION_SHARE): read from a number or a fraction, not set by default, a share that is not a positive number refused; at the default one int8 digit for Q4_K and Q8_0 and an eighth for every other form; a share set applies to every form (1/8: two digits), the int8 share set to the int8 digits alone; a type with no scale keeping float32's floor; records naming the shares where they are not an eighth for every form", TypesPrecisionShare),
    ];

    // The gate of the built-in types, from their descriptions alone (ProductPrecision): each type's own error the step at the
    // codes' extremes over their range (IQ1_S's codebook its grid's values ±1/8: 0.25 over 2.25; a type of no scale: none,
    // its gate float32's), and the digits or terms of x each form
    // needs (routes.md's measurements on Qwen3-1.7B: one int8 digit fails Q4_K, Q8_0, IQ4_NL, Q4_1 and Q5_0, passes MXFP4 and
    // IQ1_S; float16 needs two terms, bfloat16 three).
    private static void TypesPrecisionGate(Device device)
    {
        _ = device;
        double? saved = ComputeResources.PrecisionShareSetting, savedInt8 = ComputeResources.Int8PrecisionShare;
        try
        {
            (ComputeResources.PrecisionShareSetting, ComputeResources.Int8PrecisionShare) = (ProductPrecision.Share, null);
            PrecisionGateAtAnEighth();

            // The default: one int8 digit for every scaled integer block type of codes up to 8 bits, every other form and type
            // as under an eighth (each type's digits listed, an eighth's and the default's).
            ComputeResources.PrecisionShareSetting = null;
            XForm[] others = [XForm.Float16, XForm.BFloat16, XForm.E4M3Blocks, XForm.E2M1Blocks, XForm.E2M1Blocks16];
            var eighth = new Dictionary<string, (int Int8, int[] Others)>();
            foreach (var type in BuiltInTypes.All.Types)
            {
                ComputeResources.PrecisionShareSetting = ProductPrecision.Share;
                eighth[type.Name] = (ProductPrecision.Terms(type.Description, XForm.Int8Blocks), [.. others.Select(f => ProductPrecision.Terms(type.Description, f))]);
                ComputeResources.PrecisionShareSetting = null;
            }

            foreach (var type in BuiltInTypes.All.Types)
            {
                var d = type.Description;
                bool blocks = ProductPrecision.IntegerBlocks(d);
                int int8 = ProductPrecision.Terms(d, XForm.Int8Blocks);
                Console.WriteLine($"  {type.Name}: {(blocks ? "an integer block type" : "not an integer block type")}; int8 digits of x {eighth[type.Name].Int8} at an eighth, {int8} at the default");
                Check(!blocks || int8 == 1, $"{type.Name}: an integer block type takes x as one int8 digit at the default ({int8})");
                Check(blocks || int8 == eighth[type.Name].Int8, $"{type.Name}: not an integer block type, its int8 digits as at an eighth ({int8}, {eighth[type.Name].Int8})");
                Check(others.Select(f => ProductPrecision.Terms(d, f)).SequenceEqual(eighth[type.Name].Others), $"{type.Name}: every other form as at an eighth");
            }

            foreach (var type in new IElementType[] { Idrak.Types.Q8_0.Type, Idrak.Types.Q4_K.Type, Idrak.Types.Q4_1.Type, Idrak.Types.Q5_0.Type, Idrak.Types.IQ4_NL.Type, Idrak.Types.TQ1_0.Type })
            {
                Check(ProductPrecision.IntegerBlocks(type.Description) && ProductPrecision.Terms(type.Description, XForm.Int8Blocks) == 1, $"{type}: one int8 digit of x at the default");
            }

            Check(!ProductPrecision.IntegerBlocks(F32.Type.Description) && !ProductPrecision.IntegerBlocks(F16.Type.Description) && !ProductPrecision.IntegerBlocks(BF16.Type.Description),
                "float32, float16 and bfloat16: no integer block types");
        }
        finally
        {
            (ComputeResources.PrecisionShareSetting, ComputeResources.Int8PrecisionShare) = (saved, savedInt8);
        }
    }

    // TypesPrecisionGate's checks under a share of an eighth set (the shares before the int8 default).
    private static void PrecisionGateAtAnEighth()
    {
        static bool Close(double a, double b) => Math.Abs(a - b) <= 1e-12 * Math.Max(1, Math.Abs(b));
        var errors = new (IElementType Type, double Error)[]
        {
            (Idrak.Types.Q8_0.Type, 1.0 / 255), (Idrak.Types.Q4_K.Type, 1.0 / 15), (Idrak.Types.Q4_1.Type, 1.0 / 15), (Idrak.Types.Q5_0.Type, 1.0 / 31),
            (Idrak.Types.IQ4_NL.Type, 24.0 / 240), (Idrak.Types.MXFP4.Type, 2.0 / 12), (Idrak.Types.IQ1_S.Type, 0.25 / 2.25),
            (F16.Type, 0), (BF16.Type, 0), (F32.Type, 0),
        };
        foreach (var (type, error) in errors)
        {
            double got = ProductPrecision.WeightError(type.Description);
            Check(Close(got, error), $"{type}: its error {got:E3}, expected {error:E3}");
            Check(Close(ProductPrecision.Gate(type.Description), Math.Max(error / 8, ProductPrecision.Floor)), $"{type}: its gate");
        }

        foreach (var type in new IElementType[] { Idrak.Types.Q8_0.Type, Idrak.Types.Q4_K.Type, Idrak.Types.Q4_1.Type, Idrak.Types.Q5_0.Type, Idrak.Types.IQ4_NL.Type })
        {
            Check(ProductPrecision.Terms(type.Description, XForm.Int8Blocks) == 2, $"{type}: two int8 digits of x");
        }

        foreach (var type in new IElementType[] { Idrak.Types.MXFP4.Type, Idrak.Types.IQ1_S.Type })
        {
            Check(ProductPrecision.Terms(type.Description, XForm.Int8Blocks) == 1, $"{type}: one int8 digit of x");
        }

        Check(ProductPrecision.Terms(F16.Type.Description, XForm.Float16) == 2, "F16: two float16 terms of x");
        Check(ProductPrecision.Terms(BF16.Type.Description, XForm.BFloat16) == 3, "BF16: three bfloat16 terms of x");
        Check(ProductPrecision.Terms(Idrak.Types.MXFP4.Type.Description, XForm.E4M3Blocks) == 2, "MXFP4: two E4M3 terms of x");
        Check(ProductPrecision.Terms(Idrak.Types.MXFP4.Type.Description, XForm.E2M1Blocks16) == 3, "MXFP4: three E2M1 digits of x a block of 16 (UE4M3)");
        Check(ProductPrecision.Terms(Idrak.Types.TQ1_0.Type.Description, XForm.E2M1Blocks16) == 3, "TQ1_0: three E2M1 digits of x a block of 16 (UE4M3)");
        Check(ProductPrecision.Terms(Idrak.Types.TQ1_0.Type.Description, XForm.E2M1Blocks) == 4, "TQ1_0: four E2M1 digits of x a block of 32 (UE8M0)");
        Check(ProductPrecision.Terms(Idrak.Types.MXFP4.Type.Description, XForm.E2M1Blocks) == 0, "MXFP4: no E2M1 digits of x a block of 32 within four pass");
        Check(ProductPrecision.Terms(F32.Type.Description, XForm.Int8Blocks) == 3, "F32: three int8 digits of x");
        Check(ProductPrecision.XError(XRounding.Exact) == 0 && ProductPrecision.Passes(F32.Type.Description, XRounding.Exact), "x as it is passes every gate");
    }

    // The precision gate's share as a setting (ComputeResources.PrecisionShare): its text read (ParsePrecisionShare), its
    // setter's bounds, and the gate and x's digits it gives (ProductPrecision.Gate, Terms; Q4_K's error 1/15 and Q8_0's
    // 1/255: one int8 digit, √32 / (√12 · 127) = 1.29e-2, passes from a share of 0.193 and 3.28), a type of no scale its
    // floor at any share; the note a record names a share by, none at the default.
    private static void TypesPrecisionShare(Device device)
    {
        _ = device;
        Check(ComputeResources.ParsePrecisionShare(null) == ProductPrecision.Share && ComputeResources.ParsePrecisionShare(" ") == ProductPrecision.Share
              && ComputeResources.ParsePrecisionShare("Default") == ProductPrecision.Share && ProductPrecision.Share == 0.125, "no text or default: an eighth");
        Check(ComputeResources.ParsePrecisionShare("0.25") == 0.25 && ComputeResources.ParsePrecisionShare(" 4 ") == 4 && ComputeResources.ParsePrecisionShare("1/4") == 0.25
              && ComputeResources.ParsePrecisionShare("1e-1") == 0.1 && ComputeResources.ParsePrecisionShare("3/2") == 1.5, "numbers and fractions read");
        foreach (string wrong in (string[])["0", "-1", "abc", "1/0", "0/4", "1/", "/4", "NaN", "Infinity", "1,5"])
        {
            Check(Throws<ArgumentException>(() => ComputeResources.ParsePrecisionShare(wrong)), $"'{wrong}' refused");
        }

        double? saved = ComputeResources.PrecisionShareSetting, savedInt8 = ComputeResources.Int8PrecisionShare;
        try
        {
            foreach (double wrong in (double[])[0, -0.5, double.NaN, double.PositiveInfinity])
            {
                Check(Throws<ArgumentOutOfRangeException>(() => ComputeResources.PrecisionShare = wrong) && ComputeResources.PrecisionShareSetting == saved, $"a share of {wrong} refused");
                Check(Throws<ArgumentOutOfRangeException>(() => ComputeResources.Int8PrecisionShare = wrong) && ComputeResources.Int8PrecisionShare == savedInt8, $"an int8 share of {wrong} refused");
            }

            var q4 = Idrak.Types.Q4_K.Type.Description;
            var q8 = Idrak.Types.Q8_0.Type.Description;
            (ComputeResources.PrecisionShareSetting, ComputeResources.Int8PrecisionShare) = (null, null);
            Check(ComputeResources.PrecisionShare == ProductPrecision.Share && ProductPrecision.Int8Share == 4, "nothing set: an eighth, and 4 for the int8 digits of integer block types");
            Check(ProductPrecision.Terms(q4, XForm.Int8Blocks) == 1 && ProductPrecision.Terms(q8, XForm.Int8Blocks) == 1, "the default: one int8 digit of x for Q4_K and Q8_0");
            Check(ProductPrecision.ShareOf(q8, XForm.Int8Blocks) == 4 && ProductPrecision.ShareOf(q8, XForm.Float16) == ProductPrecision.Share
                  && ProductPrecision.ShareOf(F32.Type.Description, XForm.Int8Blocks) == ProductPrecision.Share, "the default: 4 for an integer block type's int8 digits, an eighth for its other forms and for other types");
            Check(ProductPrecision.ShareNote == "; precision share 0.125, int8 4", $"the default: its note '{ProductPrecision.ShareNote}'");
            ComputeResources.Int8PrecisionShare = ProductPrecision.Share;
            Check(ProductPrecision.Terms(q4, XForm.Int8Blocks) == 2 && ProductPrecision.Terms(q8, XForm.Int8Blocks) == 2 && ProductPrecision.ShareNote.Length == 0,
                "the int8 share set to an eighth: two digits, no note");
            ComputeResources.Int8PrecisionShare = null;
            ComputeResources.PrecisionShare = ProductPrecision.Share;
            Check(ComputeResources.PrecisionShareSetting == ProductPrecision.Share && ProductPrecision.ShareNote.Length == 0, "an eighth set: no note");
            Check(ProductPrecision.Terms(q4, XForm.Int8Blocks) == 2 && ProductPrecision.Terms(q8, XForm.Int8Blocks) == 2, "an eighth set: two int8 digits of x for Q4_K and Q8_0");
            ComputeResources.Int8PrecisionShare = 4;
            Check(ProductPrecision.Terms(q8, XForm.Int8Blocks) == 1 && ProductPrecision.ShareOf(q8, XForm.Float16) == ProductPrecision.Share && ProductPrecision.ShareNote == "; precision share 0.125, int8 4",
                "an eighth set and the int8 share 4: one int8 digit, the int8 share its own");
            ComputeResources.Int8PrecisionShare = null;
            foreach (var (share, q4Digits, q8Digits) in new (double, int, int)[] { (0.19, 2, 2), (0.25, 1, 2), (3.2, 1, 2), (4, 1, 1), (0.01, 2, 3) })
            {
                ComputeResources.PrecisionShare = share;
                Check(Math.Abs(ProductPrecision.Gate(q4) - share / 15) <= 1e-15 && Math.Abs(ProductPrecision.Gate(q8) - share / 255) <= 1e-15, $"share {share}: the gates");
                Check(ProductPrecision.Terms(q4, XForm.Int8Blocks) == q4Digits && ProductPrecision.Terms(q8, XForm.Int8Blocks) == q8Digits,
                    $"share {share}: Q4_K {ProductPrecision.Terms(q4, XForm.Int8Blocks)} int8 digits (expected {q4Digits}), Q8_0 {ProductPrecision.Terms(q8, XForm.Int8Blocks)} (expected {q8Digits})");
                Check(ProductPrecision.Gate(F16.Type.Description) == ProductPrecision.Floor && ProductPrecision.Terms(F16.Type.Description, XForm.Float16) == 2,
                    $"share {share}: float16's gate the floor, two float16 terms of x");
                Check(ProductPrecision.ShareNote == string.Create(CultureInfo.InvariantCulture, $"; precision share {share:R}"), $"share {share}: its note '{ProductPrecision.ShareNote}'");
            }
        }
        finally
        {
            (ComputeResources.PrecisionShareSetting, ComputeResources.Int8PrecisionShare) = (saved, savedInt8);
        }
    }

    // A type given by a description (the aliens below, and the type defined outside the library): the interface's two
    // members, every other one its default.
    private sealed class TestType(string name, TypeDescription description) : IElementType
    {
        public TypeDescription Description { get; } = description;

        public string Name { get; } = name;

        public override string ToString() => Name;
    }

    private static readonly NumberType HalfNumber = NumberType.Floating(5, 10);

    private static readonly NumberType E4M3Number = NumberType.Floating(4, 3, specials: FloatSpecials.AllOnesNaN);

    private static readonly NumberType F32Number = NumberType.Floating(8, 23);

    // Alien descriptions: per-element codes of 3, 5, 6, 7 and 24 bits packed tight, floats of 3, 5, 6 and 24 bits, 3- and
    // 5-bit block codes with E4M3 or 6-bit integer scales, codes over 3 planes, digits of radix 5 and 7, a 12-bit codebook,
    // three levels of scales (one shared over a group of blocks), a minimum of its own, E2M1 codes under E4M3 scales; float32
    // levels (the coarsest, a child under a float16, a minimum) and a float32 scale shared over a group of 128 blocks.
    private static IReadOnlyList<IElementType> AlienTypes()
    {
        var book = new Random(12);
        var codebook = NumberType.Codebook(12, 2, [.. Enumerable.Range(0, 2 * 4096).Select(_ => Math.Round(book.NextDouble() * 2 - 1, 3))]);
        return
        [
            new TestType("int3 (8 in 3 bytes)", new(8, 3, NumberType.Integer(3, signed: true), [new CodePlane(0, 3, 1, Stream: true)])),
            new TestType("int5 (8 in 5 bytes)", new(8, 5, NumberType.Integer(5, signed: true), [new CodePlane(0, 5, 1, Stream: true)])),
            new TestType("int6 (4 in 3 bytes)", new(4, 3, NumberType.Integer(6, signed: true), [new CodePlane(0, 6, 1, Stream: true)])),
            new TestType("uint7 (8 in 7 bytes)", new(8, 7, NumberType.Integer(7, signed: false), [new CodePlane(0, 7, 1, Stream: true)])),
            new TestType("int24", new(1, 3, NumberType.Integer(24, signed: true), [new CodePlane(0, 24, 1)])),
            new TestType("fp6 e2m3", new(4, 3, NumberType.Floating(2, 3, specials: FloatSpecials.None), [new CodePlane(0, 6, 1, Stream: true)])),
            new TestType("fp6 e3m2", new(4, 3, NumberType.Floating(3, 2, specials: FloatSpecials.None), [new CodePlane(0, 6, 1, Stream: true)])),
            new TestType("fp5 e2m2", new(8, 5, NumberType.Floating(2, 2, specials: FloatSpecials.None), [new CodePlane(0, 5, 1, Stream: true)])),
            new TestType("fp3 e1m1", new(8, 3, NumberType.Floating(1, 1, specials: FloatSpecials.None), [new CodePlane(0, 3, 1, Stream: true)])),
            new TestType("fp24 e8m15", new(1, 3, NumberType.Floating(8, 15), [new CodePlane(0, 24, 1)])),
            new TestType("int3 blocks of 32, an E4M3 scale", new(32, 13, NumberType.Integer(3, signed: true), [new CodePlane(1, 3, 1, Stream: true)], Scales: [new BlockScale(E4M3Number, 32, 0)])),
            new TestType("5-bit blocks of 64, int6 scales of 16 under a float16", new(64, 45, NumberType.Integer(5, signed: false), [new CodePlane(5, 5, 1, Stream: true)], -16,
                [new BlockScale(HalfNumber, 64, 0), new BlockScale(NumberType.Integer(6, signed: false), 16, 2)])),
            new TestType("6-bit codes over 3 planes", new(32, 26, NumberType.Integer(6, signed: false), [new CodePlane(2, 2, 32), new CodePlane(10, 2, 32), new CodePlane(18, 2, 32)], -32,
                [new BlockScale(HalfNumber, 32, 0)])),
            new TestType("radix-5 digits, 3 a byte", new(24, 10, NumberType.Integer(3, signed: false),
                [new CodePlane(0, 3, 1, Places: [.. Enumerable.Range(0, 24).Select(v => new FieldPlace(2 + v / 3, v % 3))], Radix: 5)], -2, [new BlockScale(HalfNumber, 24, 0)])),
            new TestType("radix-7 digits, 2 a byte", new(16, 9, NumberType.Integer(3, signed: false),
                [new CodePlane(0, 3, 1, Places: [.. Enumerable.Range(0, 16).Select(v => new FieldPlace(1 + v / 2, v % 2))], Radix: 7)], -3, [new BlockScale(E4M3Number, 16, 0)])),
            new TestType("12-bit codebook of pairs", new(32, 26, codebook, [new CodePlane(2, 8, 1), new CodePlane(18, 4, 2)], Scales: [new BlockScale(HalfNumber, 32, 0)])),
            new TestType("three levels of scales", new(256, 133, NumberType.Integer(4, signed: true), [new CodePlane(5, 4, 2)],
                Scales: [new BlockScale(HalfNumber, 512, 266), new BlockScale(NumberType.Integer(8, signed: false), 256, 0), new BlockScale(NumberType.Integer(4, signed: false), 32, 1)], Group: 2, GroupBytes: 268)),
            new TestType("4-bit codes, a float16 scale and a 6-bit minimum", new(32, 19, NumberType.Integer(4, signed: false), [new CodePlane(3, 4, 32)],
                Scales: [new BlockScale(HalfNumber, 32, 0)], Mins: [new BlockScale(NumberType.Integer(6, signed: false), 32, 2)])),
            new TestType("E2M1 codes, 16 a block, an E4M3 scale", new(16, 9, NumberType.Floating(2, 1, bias: 1, specials: FloatSpecials.None), [new CodePlane(1, 4, 16)],
                Scales: [new BlockScale(E4M3Number, 16, 0)])),
            new TestType("int8 blocks of 64, a float32 scale", new(64, 68, NumberType.Integer(8, signed: true), [new CodePlane(4, 8, 1)], Scales: [new BlockScale(F32Number, 64, 0)])),
            new TestType("4-bit codes, 6-bit scales of 16 under a float32", new(64, 39, NumberType.Integer(4, signed: false), [new CodePlane(7, 4, 2)], -8,
                [new BlockScale(F32Number, 64, 0), new BlockScale(NumberType.Integer(6, signed: false), 16, 4)])),
            new TestType("4-bit codes, float32 scales of 16 under a float16", new(64, 50, NumberType.Integer(4, signed: true), [new CodePlane(18, 4, 2)],
                Scales: [new BlockScale(HalfNumber, 64, 0), new BlockScale(F32Number, 16, 2)])),
            new TestType("4-bit codes, a float32 scale and a float32 minimum", new(32, 24, NumberType.Integer(4, signed: false), [new CodePlane(8, 4, 2)],
                Scales: [new BlockScale(F32Number, 32, 0)], Mins: [new BlockScale(F32Number, 32, 4)])),
            new TestType("int8 groups of 128, a float32 scale after them", new(1, 1, NumberType.Integer(8, signed: true), [new CodePlane(0, 8, 1)],
                Scales: [new BlockScale(F32Number, 128, 128)], Group: 128, GroupBytes: 132)),
        ];
    }

    private static void TypesBuiltInList(Device device)
    {
        CpuOnly(device);
        var types = BuiltInTypes.All.Types;
        Check(types.Count == types.Distinct().Count() && types.Select(t => t.Name).Distinct(StringComparer.OrdinalIgnoreCase).Count() == types.Count,
            "each type once, each its own name");
        Check(types.All(t => t.Description.Valid), $"invalid: {string.Join(", ", types.Where(t => !t.Description.Valid))}");
        // Every type written (Q8_K's float32 scale level searched by its own arithmetic).
        var unwritten = types.Where(t => t.Unwritable is not null).ToList();
        Check(unwritten.Count == 0, $"unwritten: {string.Join("; ", unwritten.Select(t => $"{t}: {t.Unwritable}"))}");
        var natives = types.ToDictionary(t => t, t => t.Native);
        Check(natives[F32.Type] == NativeKind.Float32 && natives[F64.Type] == NativeKind.Float64 && natives[F16.Type] == NativeKind.Float16 && natives[BF16.Type] == NativeKind.BFloat16
              && natives[F8E4M3.Type] == NativeKind.Float8E4M3 && natives[F8E5M2.Type] == NativeKind.Float8E5M2 && natives[I8.Type] == NativeKind.Int8 && natives[U8.Type] == NativeKind.UInt8
              && natives[I16.Type] == NativeKind.Int16 && natives[U16.Type] == NativeKind.UInt16 && natives[I32.Type] == NativeKind.Int32 && natives[U32.Type] == NativeKind.UInt32
              && natives[I64.Type] == NativeKind.Int64 && natives[U64.Type] == NativeKind.UInt64,
            "the machine formats' native kinds");
        var none = types.Where(t => t.Native == NativeKind.None).Select(t => t.Name).ToList();
        Check(none.Count == types.Count - 14 && !none.Contains("float32"), $"the rest none: {string.Join(", ", none)}");

        // A description alike to a native one is that native kind, whatever the type says of itself.
        Check(((IElementType)new TestType("anything", BF16.Type.Description with { })).Native == NativeKind.BFloat16, "a native kind from the description alone");

        // A description is its value: each equals a copy of every list it holds (its hash too), and no two types are equal.
        var all = types.Concat(AlienTypes()).ToList();
        var unlike = all.Where(t => t.Description != Copied(t.Description) || t.Description.GetHashCode() != Copied(t.Description).GetHashCode()).ToList();
        Check(unlike.Count == 0, $"not equal to a copy of itself: {string.Join(", ", unlike)}");
        var alike = all.SelectMany((t, i) => all.Skip(i + 1).Where(o => o.Description == t.Description).Select(o => $"{t} and {o}")).ToList();
        Check(alike.Count == 0, $"described alike: {string.Join(", ", alike)}");
        Console.WriteLine($"  {types.Count} built-in types, {types.Count - none.Count} native, every one written; {all.Count} descriptions equal to their copies, no two alike");
    }

    // A description with every list (and every number type's table) copied: equal to the original by value alone.
    private static TypeDescription Copied(TypeDescription d)
    {
        static NumberType Number(NumberType n) => n with { Table = n.Table is null ? null : [.. n.Table] };
        static BlockScale[]? Scales(IReadOnlyList<BlockScale>? scales) => scales is null ? null
            : [.. scales.Select(s => s with { Type = Number(s.Type), Pieces = s.Pieces is null ? null : [.. s.Pieces.Select(p => (IReadOnlyList<ScalePiece>)[.. p])] })];
        return d with
        {
            Code = Number(d.Code),
            Planes = [.. d.Planes.Select(p => p with { Places = p.Places is null ? null : [.. p.Places] })],
            Scales = Scales(d.Scales),
            Mins = Scales(d.Mins),
            Sums = d.Sums is null ? null : [.. d.Sums.Select(s => s with { Type = Number(s.Type) })],
        };
    }

    private static void TypesReadAsDescribed(Device device)
    {
        CpuOnly(device);
        var random = new Random(7);
        long values = 0;
        int count = 0;
        foreach (var type in BuiltInTypes.All.Types.Concat(AlienTypes()))
        {
            var d = type.Description;
            int units = d.UnitValues >= 256 ? 9 : 41;
            var stored = new byte[units * d.UnitBytes];
            random.NextBytes(stored);
            int n = units * d.UnitValues - (d.UnitValues > 1 ? 1 : 0);          // a last group of fewer values
            var floats = new float[n];
            var doubles = new double[n];
            type.Read(stored, floats);
            type.Read(stored, doubles);
            for (int i = 0; i < n; i++)
            {
                double reference = d.ValueOf(stored.AsSpan(i / d.UnitValues * d.UnitBytes, d.UnitBytes), i % d.UnitValues);
                bool same = double.IsNaN(reference) ? double.IsNaN(doubles[i]) && float.IsNaN(floats[i])
                    : BitConverter.DoubleToInt64Bits(reference) == BitConverter.DoubleToInt64Bits(doubles[i])
                      && BitConverter.SingleToInt32Bits((float)reference) == BitConverter.SingleToInt32Bits(floats[i]);
                Check(same, $"{type}: value {i} reads {floats[i]} and {doubles[i]}; its description gives {reference}");
            }

            values += n;
            count++;
        }

        Console.WriteLine($"  {count} types, {values} values: every one the description's own decode, bit for bit (NaN as NaN)");
    }

    private static void TypesReadSpread(Device device)
    {
        CpuOnly(device);
        var random = new Random(11);
        int count = 0;
        foreach (var type in BuiltInTypes.All.Types.Concat(AlienTypes()).Where(t => t.Native == NativeKind.None))
        {
            var d = type.Description;
            int units = (int)Math.Max(2, (1L << 17) / d.UnitValues + 3);       // past the spread's threshold
            var stored = new byte[units * d.UnitBytes];
            random.NextBytes(stored);
            int n = units * d.UnitValues - (d.UnitValues > 1 ? 1 : 0);          // a last group of fewer values
            var floats = new float[n];
            var doubles = new double[n];
            type.Read(stored, floats);
            type.Read(stored, doubles);
            var oneFloats = new float[d.UnitValues];
            var oneDoubles = new double[d.UnitValues];
            for (int g = 0; g < units; g++)
            {
                int values = Math.Min(d.UnitValues, n - g * d.UnitValues);
                var unit = stored.AsSpan(g * d.UnitBytes, d.UnitBytes);
                type.Read(unit, oneFloats.AsSpan(0, values));
                type.Read(unit, oneDoubles.AsSpan(0, values));
                bool same = System.Runtime.InteropServices.MemoryMarshal.AsBytes(floats.AsSpan(g * d.UnitValues, values)).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(oneFloats.AsSpan(0, values)))
                    && System.Runtime.InteropServices.MemoryMarshal.AsBytes(doubles.AsSpan(g * d.UnitValues, values)).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(oneDoubles.AsSpan(0, values)));
                Check(same, $"{type}: group {g} of {units} read in one call differs from its reading alone");
            }

            count++;
        }

        Check(count > 0, "no described type read");
        Console.WriteLine($"  {count} described types, each over {1 << 17:N0} values and more: the one call's values those of each group read alone, bit for bit");
    }

    private static void TypesWideRounding(Device device)
    {
        CpuOnly(device);
        var random = new Random(3);
        var numbers = new List<NumberType>
        {
            NumberType.Floating(5, 10), NumberType.Floating(8, 7), NumberType.Floating(4, 3, specials: FloatSpecials.AllOnesNaN), NumberType.Floating(5, 2),
            NumberType.Floating(2, 1, bias: 1, specials: FloatSpecials.None), NumberType.Floating(8, 0, signed: false, bias: 127, subnormals: false, specials: FloatSpecials.AllOnesNaN),
            NumberType.Floating(2, 3, specials: FloatSpecials.None), NumberType.Floating(3, 2, specials: FloatSpecials.None), NumberType.Floating(1, 1, specials: FloatSpecials.None),
            NumberType.Floating(4, 3), NumberType.Floating(5, 0), NumberType.Floating(3, 4, signed: false), NumberType.Floating(4, 2, subnormals: false, specials: FloatSpecials.None),
            NumberType.Floating(5, 10, bias: 7), NumberType.Floating(6, 9), NumberType.Floating(4, 11, specials: FloatSpecials.AllOnesNaN),
        };
        numbers.AddRange(Enumerable.Range(1, 16).SelectMany(b => new[] { NumberType.Integer(b, signed: true), NumberType.Integer(b, signed: false) }));
        long samples = 0;
        foreach (var t in numbers)
        {
            var grid = DescribedEncoder.Grid.Of(t, 0)!;
            var wide = WideNumber.Of(t)!;
            var xs = new List<double> { 0, -0.0, double.NaN, -double.NaN, double.PositiveInfinity, double.NegativeInfinity, 1e300, -1e300, 1e-300, -1e-300 };
            var v = grid.Values;
            for (int i = 0; i < v.Length; i++)
            {
                xs.Add(v[i]);
                if (i + 1 < v.Length)
                {
                    double mid = (v[i] + v[i + 1]) / 2;
                    xs.AddRange([mid, Math.BitDecrement(mid), Math.BitIncrement(mid)]);
                }
            }

            double top = v[^1], step = v.Length > 1 ? v[^1] - v[^2] : 1;
            xs.AddRange([top + step / 2, top + step / 2 * 0.999, top + step / 2 * 1.001, -top - step / 2, v[0] - step]);
            for (int i = 0; i < 2000; i++)
            {
                xs.Add((random.NextDouble() * 2 - 1) * Math.Max(Math.Abs(top), Math.Abs(v[0])) * 1.2);
                xs.Add(Math.ScaleB(random.NextDouble() * 2 - 1, random.Next(-40, 20)));
            }

            foreach (double x in xs)
            {
                ulong a = grid.Round(x), b = wide.Round(x);
                Check(a == b, $"{t}: {x.ToString("R", CultureInfo.InvariantCulture)} rounds to code {a:X} by the table, {b:X} by arithmetic");
            }

            samples += xs.Count;
        }

        Console.WriteLine($"  {numbers.Count} number types, {samples} values: the arithmetic rounding is the table's on every one");
    }

    // The encoder's grids of evenly spaced numbers (integers of every width, signed or not, with and without a bias)
    // quantize targets four at a time (Grid.Quantize's vectors, where they are accelerated): each target's rank and number
    // the ones its own call takes (a target alone takes the one-at-a-time way), over targets at every number, every
    // midpoint and its neighbours, past both ends, zeros, NaN and infinities, under scales and offsets.
    private static void TypesUniformFours(Device device)
    {
        CpuOnly(device);
        var random = new Random(17);
        long targets = 0;
        int grids = 0;
        foreach (int bits in Enumerable.Range(1, 12))
        {
            foreach (bool signed in new[] { true, false })
            {
                foreach (double bias in new[] { 0, -0.5, 3.25 })
                {
                    var grid = DescribedEncoder.Grid.Of(NumberType.Integer(bits, signed), bias)!;
                    grids++;
                    var v = grid.Values;
                    var ys = new List<float> { 0f, -0f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, 1e30f, -1e30f };
                    for (int i = 0; i < v.Length; i++)
                    {
                        ys.Add((float)v[i]);
                        if (i + 1 < v.Length)
                        {
                            float mid = (float)((v[i] + v[i + 1]) / 2);
                            ys.AddRange([mid, MathF.BitDecrement(mid), MathF.BitIncrement(mid)]);
                        }
                    }

                    ys.AddRange([(float)(v[0] - 1), (float)(v[^1] + 1), (float)(v[^1] + 0.5), (float)(v[0] - 0.5)]);
                    for (int i = 0; i < 400; i++)
                    {
                        ys.Add((float)((random.NextDouble() * 2.4 - 1.2) * Math.Max(Math.Abs(v[0]), Math.Abs(v[^1]))));
                    }

                    foreach (var (t, c0) in new[] { (1f, 0f), (0.37f, 0.25f), (2.5f, -1.75f) })
                    {
                        // y = x / t + c0, so (y − c0) · t lands near the grid's numbers and midpoints.
                        var y = ys.Select(x => x / t + c0).ToArray();
                        var numbers = new float[y.Length];
                        var ranks = new int[y.Length];
                        grid.Quantize(y, t, c0, numbers, ranks);
                        var one = new float[1];
                        var rank = new int[1];
                        for (int i = 0; i < y.Length; i++)
                        {
                            grid.Quantize(y.AsSpan(i, 1), t, c0, one, rank);
                            Check(rank[0] == ranks[i] && BitConverter.SingleToInt32Bits(one[0]) == BitConverter.SingleToInt32Bits(numbers[i]),
                                $"{bits}-bit {(signed ? "signed" : "unsigned")} + {bias}: target {y[i].ToString("R", CultureInfo.InvariantCulture)} (t {t}, c0 {c0}) takes rank {ranks[i]} four at a time, {rank[0]} alone");
                        }

                        targets += y.Length;
                    }
                }
            }
        }

        Console.WriteLine($"  {grids} grids, {targets} targets: four at a time the ranks one at a time takes");
    }

    private static void TypesEncoderWrites(Device device)
    {
        CpuOnly(device);
        var random = new Random(11);
        foreach (var type in AlienTypes())
        {
            var d = type.Description;
            Check(type.Unwritable is null, $"{type}: not written: {type.Unwritable}");
            // Values enough for every code to be some value's nearest: 8-bit codes under a scale take more (their outer
            // codes are few values' nearest).
            int values = d.Code.Bits >= 8 && d.Code.Width == 1 && (d.Scales?.Count ?? 0) > 0 ? 1 << 16 : 6144;
            int units = d.UnitValues >= 256 ? Math.Max(24, values / d.UnitValues) : Math.Max(64, values / d.UnitValues), n = units * d.UnitValues;
            var x = new float[n];
            for (int u = 0; u < units; u++)
            {
                double magnitude = Math.Pow(10, random.NextDouble() * 4 - 2);         // each group its own range
                for (int v = 0; v < d.UnitValues; v++)
                {
                    double g = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
                    x[u * d.UnitValues + v] = (float)(random.Next(40) == 0 ? 0 : magnitude * g * (random.Next(16) == 0 ? 4 : 1));
                }
            }

            var stored = new byte[type.ByteCount(n)];
            type.Write(x, stored);
            var y = new float[n];
            type.Read(stored, y);
            Check(y.All(float.IsFinite), $"{type}: a value written is not finite");

            // Every code reachable: the distinct finite numbers of the code (a codebook's entries) each written somewhere.
            var seen = new HashSet<long>();
            for (int i = 0; i < n; i++)
            {
                var unit = stored.AsSpan(i / d.UnitValues * d.UnitBytes, d.UnitBytes);
                ulong code = d.CodeBits(unit, i % d.UnitValues);
                seen.Add(d.Code.Width > 1 ? (long)code : BitConverter.DoubleToInt64Bits(d.Code.Value(code)));
            }

            var all = new HashSet<long>();
            for (ulong c = 0; c < 1UL << d.Code.Bits && d.Code.Bits <= 16; c++)
            {
                double number = d.Code.Value(c);
                if ((d.Code.Width > 1 || double.IsFinite(number)) && Holds(d, c))
                {
                    all.Add(d.Code.Width > 1 ? (long)c : BitConverter.DoubleToInt64Bits(number));
                }
            }

            int codes = all.Count;
            if ((d.Scales?.Count ?? 0) + (d.Mins?.Count ?? 0) == 0)
            {
                codes = DirectReachable(type);                                   // a per-element type: each code written by its own value
            }
            else if (d.Code.Width > 1)
            {
                // A codebook's entries by their own vectors: a block of entry e's values (times 2, a scale the type stores)
                // after the entry holding the codebook's largest first value, each slot of e written back to e's values.
                int width = d.Code.Width, entries = 1 << d.Code.Bits, anchor = 0, exact = 0;
                double largest = double.MinValue;
                for (int e = 0; e < entries; e++)
                {
                    for (int i = 0; i < width; i++)
                    {
                        (anchor, largest) = d.Code.Value((ulong)e, i) > largest ? (e, d.Code.Value((ulong)e, i)) : (anchor, largest);
                    }
                }

                var probe = new float[d.UnitValues];
                var back = new byte[d.UnitBytes];
                var read = new float[d.UnitValues];
                for (int e = 0; e < entries; e++)
                {
                    for (int v = 0; v < d.UnitValues; v++)
                    {
                        probe[v] = (float)d.Code.Value((ulong)(v < width ? anchor : e), v % width) * 2;
                    }

                    type.Write(probe, back);
                    type.Read(back, read);
                    bool same = true;
                    for (int v = width; v < d.UnitValues; v++)
                    {
                        same &= read[v] == probe[v];
                    }

                    exact += same ? 1 : 0;
                    seen.Add((long)d.CodeBits(back, width));
                }

                Console.WriteLine($"  {type}: {exact} of {entries} entries written back exactly from their own vectors");
                Check(exact == entries, $"{type}: {entries - exact} entries not written back from their own vectors");
            }
            else
            {
                var missing = all.Except(seen).Select(b => BitConverter.Int64BitsToDouble(b)).ToList();
                Check(missing.Count == 0, $"{type}: codes never written: {string.Join(", ", missing.Take(8).Select(m => m.ToString("R", CultureInfo.InvariantCulture)))}");
            }

            // The least-squares bound: in each unit (the values the finest scale or minimum covers), the error of the best
            // continuous scale (and minimum) for the codes the encoder chose; the stored, quantized ones can do no better.
            var (error2, bound, energy2) = LeastSquares(d, x, stored);
            bool blocks = (d.Scales?.Count ?? 0) + (d.Mins?.Count ?? 0) > 0;
            Console.WriteLine(blocks
                ? string.Create(CultureInfo.InvariantCulture, $"  {type}: {codes} codes all written; relative error {error2 / energy2:0.000000}, least-squares bound {bound / energy2:0.000000}, ratio {error2 / Math.Max(bound, 1e-300):0.000}")
                : string.Create(CultureInfo.InvariantCulture, $"  {type}: {codes} codes all written; each value rounded to its nearest, relative error {error2 / energy2:0.000000}"));
            Check(error2 < energy2 && error2 >= bound * 0.999999, $"{type}: error {error2} against the bound {bound} and the energy {energy2}");
        }
    }

    // Whether the planes hold code c (a plane of a radix's digits holds digits below the radix).
    private static bool Holds(TypeDescription d, ulong c)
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

    // A per-element type (no scale or minimum): every finite code's own value written, and that code (its number) back.
    private static int DirectReachable(IElementType type)
    {
        var d = type.Description;
        int total = 1 << d.Code.Bits, count = 0;
        var codes = new uint[total];
        var values = new float[total];
        for (uint c = 0; c < total; c++)
        {
            double v = d.CodeOffset == 0 ? d.Code.Value(c) : d.Code.Value(c) + d.CodeOffset;
            if (double.IsFinite(v))
            {
                codes[count] = c;
                values[count++] = (float)v;
            }
        }

        var stored = new byte[type.ByteCount(count)];
        type.Write(values.AsSpan(0, count), stored);
        for (int i = 0; i < count; i++)
        {
            ulong got = d.CodeBits(stored.AsSpan(i / d.UnitValues * d.UnitBytes, d.UnitBytes), i % d.UnitValues);
            Check(BitConverter.DoubleToInt64Bits(d.Code.Value(got)) == BitConverter.DoubleToInt64Bits(d.Code.Value(codes[i])), $"{type}: the value of code {codes[i]:X} written as code {got:X}");
        }

        return count;
    }

    // The squared error of the written values, the least-squares bound of the codes chosen and the values' energy.
    private static (double Error, double Bound, double Energy) LeastSquares(TypeDescription d, float[] x, byte[] stored)
    {
        var factors = (d.Scales ?? []).Where(s => s.Type.Width == 1).Concat(d.Mins ?? []).ToList();
        int unit = factors.Count == 0 ? 1 : factors.Min(s => s.Values);
        bool affine = (d.Mins?.Count ?? 0) > 0;
        double error = 0, bound = 0, energy = 0;
        for (int u0 = 0; u0 < x.Length; u0 += unit)
        {
            double sw = 0, sg = 0, sgg = 0, sy = 0, syg = 0, syy = 0;
            for (int i = u0; i < u0 + unit; i++)
            {
                var block = stored.AsSpan(i / d.UnitValues * d.UnitBytes, d.UnitBytes);
                int v = i % d.UnitValues;
                double g = d.Code.Value(d.CodeBits(block, v), v % d.Code.Width) + d.CodeOffset;
                foreach (var s in (d.Scales ?? []).Where(s => s.Type.Width > 1))
                {
                    g *= s.Value(block[d.ScaleBase(s, v)..], d.ScaleIndex(s, v), v % s.Values);
                }

                double y = x[i], r = y - d.ValueOf(block, v);
                error += r * r;
                energy += y * y;
                sw++;
                sg += g;
                sgg += g * g;
                sy += y;
                syg += y * g;
                syy += y * y;
            }

            double a = sgg > 0 ? syg / sgg : 0, c = 0;
            if (affine && sw * sgg - sg * sg > 1e-12 * sw * sgg)
            {
                a = (sw * syg - sy * sg) / (sw * sgg - sg * sg);
                c = (sy - a * sg) / sw;
            }

            bound += Math.Max(0, syy - 2 * a * syg - 2 * c * sy + a * a * sgg + 2 * a * c * sg + c * c * sw);
        }

        return (error, bound, energy);
    }

    // Wide level numbers (WideLevel): every rank's number stored by its code and rounded back to its rank, ranks in the
    // numbers' order, ±0 apart, any value in range rounded as WideNumber rounds it, past the extremes the extreme.
    private static void TypesWideLevels(Device device)
    {
        CpuOnly(device);
        var random = new Random(13);
        NumberType[] types =
        [
            F32Number, NumberType.Floating(11, 52), NumberType.Floating(8, 11), NumberType.Floating(6, 12, signed: false), NumberType.Floating(8, 15, specials: FloatSpecials.AllOnesNaN),
            NumberType.Integer(32, signed: true), NumberType.Integer(32, signed: false), NumberType.Integer(64, signed: true), NumberType.Integer(64, signed: false), NumberType.Integer(24, signed: true),
        ];
        long checks = 0;
        foreach (var t in types)
        {
            var level = DescribedEncoder.WideLevel.Of(t, 0)!;
            var wide = WideNumber.Of(t)!;
            bool integer = t.Kind == NumberKind.Integer;
            // An integer's ranks where float64 holds its numbers exactly (an unsigned 64-bit one's ranks moved by 2^63).
            long origin = t is { Kind: NumberKind.Integer, Signed: false, Bits: 64 } ? long.MinValue : 0;
            long low = !integer ? level.First : origin == long.MinValue ? origin : Math.Max(level.First, -(1L << 52)), high = integer ? Math.Min(level.Last, origin + (1L << 52)) : level.Last;
            var ranks = new List<long> { low, low + 1, high - 1, high, -2, -1, 0, 1, 2 };
            for (int i = 0; i < 4000; i++)
            {
                ranks.Add(random.NextInt64(low, high));
            }

            foreach (long r in ranks.Where(r => r >= low && r <= high).Distinct())
            {
                double v = level.NumberOf(r);
                Check(double.IsFinite(v) && BitConverter.DoubleToInt64Bits(t.Value(level.CodeOf(r))) == BitConverter.DoubleToInt64Bits(v), $"{t}: rank {r}'s code stores its number {v}");
                Check(level.RankNearest(v) == r, $"{t}: rank {r}'s number {v} rounds to rank {level.RankNearest(v)}");
                if (r < high)
                {
                    double next = level.NumberOf(r + 1);
                    Check(next > v || next == 0 && v == 0 && double.IsNegative(v) && !double.IsNegative(next), $"{t}: rank {r + 1}'s number {next} after rank {r}'s {v}");
                }

                checks++;
            }

            // Values within the finite numbers (past the largest the level keeps its largest, where the arithmetic gives the
            // type's overflow).
            double largest = level.NumberOf(level.Last);
            for (int i = 0; i < 4000; i++)
            {
                double x = integer ? (random.NextDouble() * 2 - 1) * Math.ScaleB(1, t.Bits - 1) : Math.ScaleB(random.NextDouble() * 2 - 1, random.Next(-60, 60));
                x = t.Signed ? x : Math.Abs(x);
                if (!integer && Math.Abs(x) >= largest)
                {
                    continue;
                }

                Check(level.CodeOf(level.RankNearest(x)) == wide.Round(x), $"{t}: {x.ToString("R", CultureInfo.InvariantCulture)} rounds to code {level.CodeOf(level.RankNearest(x)):X}, the arithmetic's {wide.Round(x):X}");
                checks++;
            }

            Check(level.RankNearest(double.PositiveInfinity) == level.Last && level.RankNearest(double.MaxValue) == level.Last && level.RankNearest(double.NaN) == level.RankNearest(0)
                  && level.RankNearest(double.NegativeInfinity) == level.First, $"{t}: past the extremes the extreme, NaN as 0");
        }

        Console.WriteLine($"  {types.Length} wide number types, {checks} ranks and values: each rank's code its number, ordered, and rounded as the arithmetic rounds");
    }

    // Q8_1's and Q8_K's sums: written from the values the encoder stored (Q8_1's s their sum, d · Σq, as float16; Q8_K's 16
    // sums of 16 codes, signed 16-bit), read back by the description's sums; Q8_K's scale a float32 of its own.
    private static void TypesSums(Device device)
    {
        CpuOnly(device);
        var random = new Random(14);
        foreach (var type in new[] { Idrak.Types.Q8_1.Type, Idrak.Types.Q8_K.Type })
        {
            var d = type.Description;
            int blocks = 48, n = blocks * d.Values;
            var x = new float[n];
            for (int b = 0; b < blocks; b++)
            {
                double magnitude = Math.Pow(10, random.NextDouble() * 4 - 2);
                for (int v = 0; v < d.Values; v++)
                {
                    x[b * d.Values + v] = (float)(magnitude * (random.NextDouble() * 2 - 1 + (b % 3 == 0 ? 0.4 : 0)));
                }
            }

            var stored = new byte[type.ByteCount(n)];
            type.Write(x, stored);
            var y = new float[n];
            type.Read(stored, y);
            double error = 0, energy = 0;
            for (int i = 0; i < n; i++)
            {
                error += (x[i] - y[i]) * (double)(x[i] - y[i]);
                energy += x[i] * (double)x[i];
            }

            Check(error < 1e-4 * energy, $"{type}: relative error {error / energy}");
            int sums = 0, nonzero = 0, ownScales = 0;
            for (int b = 0; b < blocks; b++)
            {
                var block = stored.AsSpan(b * d.Bytes, d.Bytes);
                double scale = d.Scales![0].Value(block, 0);
                ownScales += (double)(Half)scale != scale ? 1 : 0;
                foreach (var sum in d.Sums!)
                {
                    for (int i = 0; i < d.Values / sum.Values; i++)
                    {
                        long codes = 0;
                        for (int v = i * sum.Values; v < (i + 1) * sum.Values; v++)
                        {
                            codes += (long)d.Code.Value(d.CodeBits(block, v));
                        }

                        double expected = sum.OfValues ? (double)(Half)(scale * codes) : codes;
                        Check(sum.Value(block, i) == expected, $"{type}: block {b}'s sum {i} reads {sum.Value(block, i)}; its {(sum.OfValues ? "values'" : "codes'")} sum is {expected}");
                        sums++;
                        nonzero += expected != 0 ? 1 : 0;
                    }
                }
            }

            Check(nonzero > sums / 2, $"{type}: {nonzero} of {sums} sums nonzero");
            Check(type == Idrak.Types.Q8_1.Type || ownScales > blocks / 2, $"{type}: {ownScales} of {blocks} scales float32 of their own (not a float16's)");
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {type}: {sums} sums written and read back as the values stored give them, relative error {error / energy:0.0000000}"));
        }
    }

    // int8 and int16 rows: each row a block of its float32 scale and its codes (RowScale, ForRow), equal by description a
    // length (an object each ask), read, written and multiplied by the CPU through the description alone.
    private static void TypesRowScale(Device device)
    {
        CpuOnly(device);
        var random = new Random(15);
        Check(F16.Type.ForRow(96) == F16.Type && Idrak.Types.Q8_0.Type.ForRow(96) == Idrak.Types.Q8_0.Type, "a type whose description holds for any row is its own row's");
        var wrong = new List<string>();
        foreach (var (element, k) in new[] { (I8.Type, 96), (I8.Type, 64), (I8.Type, 2048), (I16.Type, 96), (I16.Type, 2048) })
        {
            int m = 3, n = 5, bytes = element.Description.Bytes, rowBytes = k * bytes + 4;
            var row = element.ForRow(k);
            var again = element.ForRow(k);
            Check(row.Description == again.Description && row.Description.GetHashCode() == again.Description.GetHashCode() && row.Description != element.ForRow(k + 32).Description
                  && row.ForRow(k) == row && row.ForRow(k + 32).Description == element.ForRow(k + 32).Description && row.Description == (row.Description with { Planes = [.. row.Description.Planes] }),
                $"{element}: rows of one length describe themselves alike, by value (whatever object each is), another length not");
            Check(row.Description.Valid && row.Native == NativeKind.None && row.Unwritable is null && row.ByteCount((long)n * k) == n * rowBytes,
                $"{row}: valid, read through its description, written, {row.ByteCount((long)n * k)} bytes for {n} rows");
            var w = new float[n * k];
            for (int r = 0; r < n; r++)
            {
                double magnitude = Math.Pow(10, random.NextDouble() * 4 - 3);
                for (int j = 0; j < k; j++)
                {
                    w[r * k + j] = (float)(magnitude * (random.NextDouble() * 2 - 1));
                }
            }

            var stored = new byte[row.ByteCount(w.Length)];
            row.Write(w, stored);
            var back = new float[w.Length];
            row.Read(stored, back);
            double error = 0, energy = 0;
            for (int r = 0; r < n; r++)
            {
                double scale = BitConverter.ToSingle(stored, r * rowBytes);
                for (int j = 0; j < k; j++)
                {
                    double code = element.Description.ValueOf(stored.AsSpan(r * rowBytes + 4 + j * bytes, bytes), 0);
                    Check(back[r * k + j] == (float)(code * scale), $"{row}: row {r}'s value {j} is its code {code} times the row's scale {scale}");
                    error += (w[r * k + j] - back[r * k + j]) * (double)(w[r * k + j] - back[r * k + j]);
                    energy += w[r * k + j] * (double)w[r * k + j];
                }
            }

            Check(error < (bytes == 1 ? 1e-4 : 1e-8) * energy, $"{row}: relative error {error / energy}");

            // int8 rows by the described lane's plan of the row; int16 rows by its plan of the codes alone, each row's scale
            // after (the scale covers the row, so it factors out of the row's sum).
            Check(CpuBackend.DescribedRoute(row.Description, k) is not null, $"{row}: the CPU's described lane reads it");
            var xs = Enumerable.Range(0, m * k).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            using var weight = Tensor.Stored(again, stored, [n, k], device);                 // another object of the same description
            using var x = Tensor.From(xs, [m, k], device);
            using var y = Tensor.Zeros([m, n], device);
            device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, m, n, k);
            var product = y.ToArray();
            double worst = 0;
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    double reference = 0, magnitude = 0;
                    for (int p = 0; p < k; p++)
                    {
                        reference += (double)xs[i * k + p] * back[j * k + p];
                        magnitude += Math.Abs((double)xs[i * k + p] * back[j * k + p]);
                    }

                    worst = Math.Max(worst, Math.Abs(product[i * n + j] - reference) / magnitude);
                }
            }

            // The CPU's integer lane takes x's chunks as int8 too: its products within their rounding.
            if (!(worst < 5e-3))
            {
                wrong.Add($"{row}: worst error {worst} of the magnitudes");
            }

            // The plans are each description object's own: made the first time, then held (the same object again); an equal
            // description made apart, or a copy, makes its own; none kept by the value.
            var (mine, theirs, copy) = (row.Description, again.Description, row.Description with { });
            Check(ReferenceEquals(mine.Reader, mine.Reader) && !ReferenceEquals(mine.Reader, theirs.Reader) && !ReferenceEquals(mine.Reader, copy.Reader)
                  && mine.Encoder is not null && ReferenceEquals(mine.Encoder, mine.Encoder) && !ReferenceEquals(mine.Encoder, theirs.Encoder) && !ReferenceEquals(mine.Encoder, copy.Encoder)
                  && (mine.CpuPlan is null ? theirs.CpuPlan is null : ReferenceEquals(mine.CpuPlan, mine.CpuPlan) && theirs.CpuPlan is not null && !ReferenceEquals(mine.CpuPlan, theirs.CpuPlan))
                  && ReferenceEquals(mine.CpuFingerprint, mine.CpuFingerprint) && mine.CpuFingerprint == theirs.CpuFingerprint && !ReferenceEquals(mine.CpuFingerprint, theirs.CpuFingerprint),
                $"{row}: each description object makes and holds its own reader, writer and lane plan; an equal one made apart, or a copy, its own");

            // The code's grid (no bias) is the number type's own: rows of every length hold their element type's code object,
            // so their encoders share one grid; a copy of the number type makes its own; neither takes part in its value.
            var (rowCode, copiedCode) = (mine.Code, mine.Code with { });
            Check(ReferenceEquals(rowCode, theirs.Code) && ReferenceEquals(rowCode, element.Description.Code) && rowCode.Grid is not null
                  && ReferenceEquals(DescribedEncoder.Grid.Of(rowCode, 0), DescribedEncoder.Grid.Of(element.ForRow(k + 32).Description.Code, 0)) && ReferenceEquals(rowCode.Grid, rowCode.Grid)
                  && !ReferenceEquals(rowCode.Grid, copiedCode.Grid) && rowCode == copiedCode && rowCode.GetHashCode() == copiedCode.GetHashCode(),
                $"{row}: its code's grid is held by the number type, one for its rows of every length; a copy of the type makes its own, equal by value");

            // The lanes measured for its shapes are its weight's own: the product above kept its lane on its weight's storage
            // (CpuStorage.Lanes), none on another weight of an equal description.
            using var other = Tensor.Stored(row, stored, [n, k], device);
            Check(((CpuStorage)weight.Storage).Lanes is not null && ((CpuStorage)other.Storage).Lanes is null,
                $"{row}: the product's lane is kept by its own weight's storage, not by another weight of an equal description");

            Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {row}: {stored.Length} bytes for {n} rows, relative error {error / energy:0.0e+0}, the CPU's product within {worst:0.0e+0}"));
        }

        Check(wrong.Count == 0, $"the CPU's product of a row's scale and codes: {string.Join("; ", wrong)}");
    }

    private static void TypesNoNarrowing(Device device)
    {
        CpuOnly(device);
        var random = new Random(5);
        var doubles = new double[4096];
        for (int i = 0; i < doubles.Length; i++)
        {
            doubles[i] = BitConverter.Int64BitsToDouble(random.NextInt64());
            if (double.IsNaN(doubles[i]))
            {
                doubles[i] = Math.ScaleB(random.NextDouble(), -1070);              // a subnormal instead
            }
        }

        var stored = new byte[F64.Type.ByteCount(doubles.Length)];
        F64.Type.Write(doubles, stored);
        var back = new double[doubles.Length];
        F64.Type.Read(stored, back);
        Check(back.AsSpan().SequenceEqual(doubles), "float64 written from float64 and read back, bit for bit");

        var longs = Enumerable.Range(0, 4096).Select(_ => (double)random.NextInt64(-(1L << 53), 1L << 53)).ToArray();
        var integers = new byte[I64.Type.ByteCount(longs.Length)];
        I64.Type.Write(longs, integers);
        I64.Type.Read(integers, back);
        Check(back.AsSpan().SequenceEqual(longs) && BitConverter.ToInt64(integers, 8) == (long)longs[1], "int64 written and read back exactly, its bytes the integer");

        var ints = Enumerable.Range(0, 4096).Select(_ => (double)random.Next(int.MinValue, int.MaxValue)).Append(int.MaxValue).Append(int.MinValue).Append(1e12).ToArray();
        var words = new byte[I32.Type.ByteCount(ints.Length)];
        I32.Type.Write(ints, words);
        var read = new double[ints.Length];
        I32.Type.Read(words, read);
        Check(read.AsSpan(0, ints.Length - 1).SequenceEqual(ints.AsSpan(0, ints.Length - 1)) && read[^1] == int.MaxValue, "int32 exact over its range, past it its largest");

        var singles = new byte[F32.Type.ByteCount(doubles.Length)];
        F32.Type.Write(doubles, singles);
        var floats = new float[doubles.Length];
        F32.Type.Read(singles, floats);
        Check(Enumerable.Range(0, doubles.Length).All(i => BitConverter.SingleToInt32Bits(floats[i]) == BitConverter.SingleToInt32Bits((float)doubles[i])),
            "float32 written from float64 rounded once, as the machine rounds");
        Console.WriteLine("  float64, int64 (to 2^53), int32 and float32 written from float64 and read back as stored");
    }

    // A type the library does not know: fp5 E2M2 codes packed tight, 32 a block under a float16 scale.
    private static TestType OutsideType() => new("fp5 e2m2 blocks of 32 (outside the library)",
        new(32, 22, NumberType.Floating(2, 2, specials: FloatSpecials.None), [new CodePlane(2, 5, 1, Stream: true)], Scales: [new BlockScale(HalfNumber, 32, 0)]));

    private static void TypesOutside(Device device)
    {
        CpuOnly(device);
        IElementType type = OutsideType();
        var random = new Random(9);
        int m = 3, n = 5, k = 96;
        var w = Enumerable.Range(0, n * k).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        var xs = Enumerable.Range(0, m * k).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
        using var weight = Tensor.Stored(type, w, [n, k], device);
        Check(weight.Type == type && weight.Size == n * k, "the weight holds its type");
        var decoded = weight.ToArray();
        double error = 0, energy = 0;
        for (int i = 0; i < w.Length; i++)
        {
            error += (w[i] - decoded[i]) * (double)(w[i] - decoded[i]);
            energy += w[i] * (double)w[i];
        }

        Check(error < 0.01 * energy, $"written and read back: relative error {error / energy}");
        using var x = Tensor.From(xs, [m, k], device);
        using var y = Tensor.Zeros([m, n], device);
        device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, m, n, k);
        var product = y.ToArray();
        double worst = 0;
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double reference = 0, scale = 0;
                for (int p = 0; p < k; p++)
                {
                    reference += (double)xs[i * k + p] * decoded[j * k + p];
                    scale += Math.Abs((double)xs[i * k + p] * decoded[j * k + p]);
                }

                worst = Math.Max(worst, Math.Abs(product[i * n + j] - reference) / scale);
            }
        }

        Check(worst < 0.02, $"the CPU's product of the outside type: worst error {worst} of the products' magnitudes");
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"  {type}: written (relative error {error / energy:0.0000}), read, multiplied by the CPU (worst {worst:0.00000} of the magnitudes)"));
    }

    // A prompt's rows (a CUDA or Vulkan device's tensor-core lanes: float16 values in float16, bfloat16 in bfloat16, x rounded to the kind,
    // float16's rows scaled into its range) against the float64 product of x and the stored values: each output's error
    // over the sum of its terms' magnitudes; row 5 holds values to 2e5 (past float16's 65504), row 9 values near 1e-6.
    private static void TypesHalfPrompt(Device device)
    {
        const int m = 128, n = 192, k = 2048;
        var random = new Random(17);
        var report = new List<string>();
        foreach (var type in new IElementType[] { F16.Type, BF16.Type })
        {
            var w = Enumerable.Range(0, n * k).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            var xs = Enumerable.Range(0, m * k).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            for (int p = 0; p < k; p++)
            {
                xs[5 * k + p] *= p % 7 == 0 ? 2e5f : 300f;
                xs[9 * k + p] *= 1e-6f;
            }

            using var weight = Tensor.Stored(type, w, [n, k], device);
            var stored = weight.ToArray();
            using var x = Tensor.From(xs, [m, k], device);
            using var y = Tensor.Zeros([m, n], device);
            device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, m, n, k);
            var product = y.ToArray();
            double sum = 0, worst = 0, worstOutlier = 0, worstTiny = 0;
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    double reference = 0, scale = 0;
                    for (int p = 0; p < k; p++)
                    {
                        reference += (double)xs[i * k + p] * stored[j * k + p];
                        scale += Math.Abs((double)xs[i * k + p] * stored[j * k + p]);
                    }

                    double error = Math.Abs(product[i * n + j] - reference) / scale;
                    error = double.IsFinite(error) ? error : double.PositiveInfinity;
                    sum += error;
                    worst = Math.Max(worst, error);
                    worstOutlier = i == 5 ? Math.Max(worstOutlier, error) : worstOutlier;
                    worstTiny = i == 9 ? Math.Max(worstTiny, error) : worstTiny;
                }
            }

            double mean = sum / (m * n);
            report.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name}: mean {mean:0.00e+0}, max {worst:0.00e+0}, the outlier row's max {worstOutlier:0.00e+0}, the tiny row's {worstTiny:0.00e+0}"));
            Check(worst < 1e-2 && worstOutlier < 1e-2 && worstTiny < 1e-2,
                $"{type.Name} on {device}: the product's error against float64 (of the terms' magnitudes): {report[^1]}");
        }

        Console.WriteLine($"  {device}, {m}x{k}->{n} against float64: {string.Join("; ", report)}");
    }

    // CUDA's float tile (a plain float weight's prompts: PtxKernels.DescribedTile) at widths off its grid of 8: k one step
    // and a tail, a few steps and a tail, about a thousand values and a tail of each length, so its loads are as narrow as
    // the rows' alignment makes them (float32 rows 4-, 8- and 16-byte aligned, the last with half a step past k; 16-bit rows
    // 2-, 4- and 8-byte aligned), m and n past its tiles' edges. Each tile shape by its k splits is among the measured
    // choice's candidates (where each part holds two steps), takes the product, and gives every output within float32's
    // rounding of the float64 sum of the stored values times x (each block's sums in k's order), and the bits it gives over
    // x and W with zero columns to the next multiple of 8 (the aligned lane in the same order: the zeros add nothing; the
    // widened copies are the test's own, the lane reads the rows as stored).
    private static void TypesFloatTileOffGrid(Device device)
    {
        if (device.Backend is not Idrak.Gpu.Cuda.CudaBackend cuda)
        {
            Console.WriteLine($"  {device.Backend.Name}: CUDA's float tile only");
            return;
        }

        const int M = 37, N = 75;
        int[] splits = [1, 2, 4, 8];
        int shapes = Idrak.Gpu.Cuda.PtxKernels.DescribedTiles.Length, runs = 0;
        var random = new Random(31);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        foreach (var type in new IElementType[] { F32.Type, F16.Type, BF16.Type })
        {
            foreach (int k in (int[])[5, 19, 1025, 1026, 1028, 1031, 1036])
            {
                int wide = (k + 7) / 8 * 8;
                using var weight = Tensor.Stored(type, Values(N * k), [N, k], device);
                var stored = weight.ToArray();
                var xs = Values(M * k);
                float[] storedWide = new float[N * wide], xsWide = new float[M * wide];
                for (int j = 0; j < N; j++)
                {
                    Array.Copy(stored, j * k, storedWide, j * wide, k);
                }

                for (int i = 0; i < M; i++)
                {
                    Array.Copy(xs, i * k, xsWide, i * wide, k);
                }

                using var weightWide = Tensor.Stored(type, storedWide, [N, wide], device);
                using var x = Tensor.From(xs, [M, k], device);
                using var xWide = Tensor.From(xsWide, [M, wide], device);
                var sums = new double[M * N];
                var sizes = new double[M * N];
                for (int o = 0; o < M * N; o++)
                {
                    for (int p = 0; p < k; p++)
                    {
                        double t = (double)xs[o / N * k + p] * stored[o % N * k + p];
                        sums[o] += t;
                        sizes[o] += Math.Abs(t);
                    }
                }

                int offered = cuda.FloatTileLanes(type.Description, M, k), expected = shapes * splits.Count(s => s == 1 || (k + 7) / 8 >= 2 * s);
                Check(offered == expected, $"{type.Name}, {M}x{k}->{N}: {offered} of the float tile's lanes among the candidates, {expected} expected");
                for (int shape = 0; shape < shapes; shape++)
                {
                    foreach (int split in splits)
                    {
                        using var y = Tensor.Zeros([M, N], device);
                        using var yWide = Tensor.Zeros([M, N], device);
                        string what = $"{type.Name}, {M}x{k}->{N}, tile shape {shape}, k split in {split}";
                        Check(cuda.FloatTile(shape, split, x.Storage, weight.Storage, y.Storage, M, N, k), $"{what}: the tile does not take the product");
                        Check(cuda.FloatTile(shape, split, xWide.Storage, weightWide.Storage, yWide.Storage, M, N, wide), $"{what}: the tile does not take it at k {wide}");
                        float[] got = y.ToArray(), aligned = yWide.ToArray();
                        int off = -1, apart = -1;
                        for (int o = 0; o < M * N && (off < 0 || apart < 0); o++)
                        {
                            off = off < 0 && !(Math.Abs(got[o] - sums[o]) <= 1e-5 * sizes[o] + 1e-30) ? o : off;
                            apart = apart < 0 && BitConverter.SingleToInt32Bits(got[o]) != BitConverter.SingleToInt32Bits(aligned[o]) ? o : apart;
                        }

                        Check(off < 0, off < 0 ? "" : $"{what}: output ({off / N}, {off % N}) is {got[off]:R}, the float64 sum {sums[off]:R} (terms' size {sizes[off]:R})");
                        Check(apart < 0, apart < 0 ? "" : $"{what}: output ({apart / N}, {apart % N}) is {got[apart]:R}, {aligned[apart]:R} over zero columns to k {wide}");
                        runs++;
                    }
                }
            }
        }

        Console.WriteLine($"  {runs} runs of the float tile at widths off its grid: every output within float32's rounding of the float64 sum, the bits of the same lane over zero columns to the grid");
    }

    private static void TypesTypedTensors(Device device)
    {
        var random = new Random(4);
        foreach (var type in new IElementType[] { BF16.Type, Idrak.Types.Q4_K.Type, F32.Type, I4.Type, OutsideType() })
        {
            int count = 512;
            var stored = new byte[type.ByteCount(count)];
            random.NextBytes(stored);
            if (type.Native == NativeKind.Float32)
            {
                var values = Enumerable.Range(0, count).Select(_ => (float)random.NextDouble()).ToArray();
                Buffer.BlockCopy(values, 0, stored, 0, stored.Length);
            }

            using var tensor = Tensor.Stored(type, stored, [8, 64], device);
            Check(tensor.Type == type && tensor.Size == count && tensor.Storage.Typed && tensor.Storage.ElementCount == count, $"{type}: the tensor's type and size");
            Check(tensor.ToBytes().AsSpan().SequenceEqual(stored), $"{type}: its bytes as stored");
            var expected = new float[count];
            type.Read(stored, expected);
            var values2 = tensor.ToArray();
            Check(Enumerable.Range(0, count).All(i => BitConverter.SingleToInt32Bits(values2[i]) == BitConverter.SingleToInt32Bits(expected[i]) || float.IsNaN(values2[i]) && float.IsNaN(expected[i])),
                $"{type}: read back through its type");
        }

        using var plain = Tensor.From([1f, 2f], [2], device);
        Check(plain.Type == F32.Type && !plain.Storage.Typed && plain.Storage.Description is null, "an operation's tensor is the device's own float32");
    }

    // Every built-in type's tensor of 1,064,960 values (past one piece's values or bytes, so made in two or more pieces of
    // rows) written by Tensor.Stored a piece of rows at a time: the bytes the type writes the values as whole; the same made
    // from those bytes and by a writer of rows; rows read back a piece at a time (ReadStoredRows) the same bytes; and a shape
    // whose rows are inside a block (one piece) the same.
    private static void TypesStoredPieces(Device device)
    {
        CpuOnly(device);
        const int N = 520, K = 2048;
        var random = new Random(9);
        var values = new float[N * K];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()) * 0.02);
        }

        foreach (var type in BuiltInTypes.All.Types)
        {
            var whole = new byte[type.ByteCount(values.Length)];
            type.Write(values, whole);
            long rowBytes = type.ByteCount(K);
            using (var written = Tensor.Stored(type, values, [N, K], device))
            {
                Check(written.ToBytes().AsSpan().SequenceEqual(whole), $"{type}: the bytes written a piece of rows at a time are the bytes written whole");
                var rows = new byte[7 * rowBytes];
                written.ReadStoredRows(300, 7, rows);
                Check(rows.AsSpan().SequenceEqual(whole.AsSpan((int)(300 * rowBytes), rows.Length)), $"{type}: rows 300 to 306 read back as stored");
            }

            using (var copied = Tensor.Stored(type, whole, [N, K], device))
            using (var byRows = Tensor.Stored(type, [N, K], (first, count, destination) => whole.AsSpan((int)(first * rowBytes), destination.Length).CopyTo(destination), device))
            {
                Check(copied.ToBytes().AsSpan().SequenceEqual(whole) && byRows.ToBytes().AsSpan().SequenceEqual(whole), $"{type}: made from its bytes, and by a writer of rows, the same bytes");
            }

            // Rows of 2 values: inside a block for most types (made and read as one piece), whole for the rest.
            var few = values.AsSpan(0, 4096);
            var fewBytes = new byte[type.ByteCount(few.Length)];
            type.Write(few, fewBytes);
            using var pairs = Tensor.Stored(type, few, [2048, 2], device);
            var back = new byte[fewBytes.Length];
            pairs.ReadStoredRows(0, 2048, back);
            Check(pairs.ToBytes().AsSpan().SequenceEqual(fewBytes) && back.AsSpan().SequenceEqual(fewBytes), $"{type}: rows of 2 values, the bytes written whole");
        }
    }

    // A stored tensor past what one array of bytes holds (2³¹ bytes and 64 rows more of 2048 values): made in place a piece
    // of rows at a time, its last rows read back, its rows looked up (the table's gather and the embedding layer's) and
    // multiplied by the device's stored product and by every lane of the described lane, at 1 and 5 rows of x. The weights
    // are small integers and x integers whose every 32 values hold ±127 (the integer lanes' codes of x exact under a scale of
    // one), so every output is its exact integer sum; outputs checked at the start, the middle and every row past 2 GiB.
    private static void TypesPastTwoGiB(Device device)
    {
        CpuOnly(device);
        const int K = 2048;
        static int W(long row, int p) => (int)((row * 31 + p * 7) % 13) - 6;
        foreach (var type in new IElementType[] { I64.Type, F64.Type, F32.Type })
        {
            int size = (int)type.ByteCount(1);
            int n = (int)((1L << 31) / ((long)K * size)) + 64;
            long bytes = (long)n * K * size;
            var native = type.Native;
            Tensor? owned = Tensor.Stored(type, [n, K], (first, count, destination) =>
            {
                for (int r = 0; r < count; r++)
                {
                    for (int p = 0; p < K; p++)
                    {
                        var at = destination.Slice((r * K + p) * size, size);
                        int w = W(first + r, p);
                        switch (native)
                        {
                            case NativeKind.Int64: System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(at, w); break;
                            case NativeKind.Float64: System.Buffers.Binary.BinaryPrimitives.WriteDoubleLittleEndian(at, w); break;
                            default: System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(at, w); break;
                        }
                    }
                }
            }, device);
            var tensor = owned;
            try
            {
                Check(tensor.Storage.ByteLength >= bytes && bytes > int.MaxValue && tensor.Storage.ElementCount == (long)n * K, $"{type}: {bytes} bytes held");
                var last = new byte[3 * K * size];
                tensor.ReadStoredRows(n - 3, 3, last);
                var read = new double[3 * K];
                type.Read(last, read);
                Check(Enumerable.Range(0, 3 * K).All(q => read[q] == W(n - 3 + q / K, q % K)), $"{type}: its last rows read back as written");
                bool refused = false;
                try
                {
                    tensor.ToBytes();
                }
                catch (InvalidOperationException)
                {
                    refused = true;
                }

                Check(refused, $"{type}: ToBytes refuses bytes past one array");

                int[] ids = [0, 1, n / 2, n - 65, n - 1];
                using (var index = Tensor.Indices(ids, device))
                using (var rows = tensor.EmbeddingLookup(index))
                {
                    var got = rows.ToArray();
                    Check(Enumerable.Range(0, ids.Length * K).All(q => got[q] == W(ids[q / K], q % K)), $"{type}: its rows looked up (the gather) as written");
                }

                // Outputs checked: the first rows, the middle and every row past 2 GiB.
                int past = (int)((1L << 31) / ((long)K * size));
                int[] columns = [.. new[] { 0, 1, 2, n / 2 }.Concat(Enumerable.Range(past - 1, n - past + 1))];
                var d = type.Description;
                var lanes = CpuBackend.DescribedLanesOf(d, K);
                foreach (int m in (int[])[1, 5])
                {
                    var x = new float[m * K];
                    for (int i = 0; i < m; i++)
                    {
                        for (int p = 0; p < K; p++)
                        {
                            x[i * K + p] = p % 32 == 0 ? (i % 2 == 0 ? 127 : -127) : (i * 5 + p * 3) % 255 - 127;
                        }
                    }

                    var expected = new double[m * columns.Length];
                    for (int i = 0; i < m; i++)
                    {
                        for (int c = 0; c < columns.Length; c++)
                        {
                            double s = 0;
                            for (int p = 0; p < K; p++)
                            {
                                s += (double)x[i * K + p] * W(columns[c], p);
                            }

                            expected[i * columns.Length + c] = s;
                        }
                    }

                    void Outputs(float[] y, string by)
                    {
                        for (int i = 0; i < m; i++)
                        {
                            for (int c = 0; c < columns.Length; c++)
                            {
                                float got = y[(long)i * n + columns[c]];
                                Check(got == expected[i * columns.Length + c], $"{type} by {by}, {m} rows: output ({i}, {columns[c]}) is {got:R}, the exact sum {expected[i * columns.Length + c]:R}");
                            }
                        }
                    }

                    for (int lane = 0; lane < lanes.Count; lane++)
                    {
                        var y = new float[(long)m * n];
                        Check(CpuBackend.DescribedRowLane(lane, d, CpuBackend.D(tensor.Storage), tensor.Storage.Length, x, y, m, n, K), $"{type}: its {lanes[lane]} does not run here");
                        Outputs(y, lanes[lane]);
                    }

                    using var input = Tensor.From(x, [m, K], device);
                    using var product = Tensor.Empty([m, n], device);
                    device.Backend.StoredMatMul(input.Storage, tensor.Storage, product.Storage, m, n, K);
                    Outputs(product.ToArray(), "the stored product");
                }

                // The embedding layer's lookup (its rows read through the table's type one by one); the layer owns the table.
                using var embedding = Embedding.FromWeights(tensor);
                owned = null;
                using var tokens = Tensor.From([.. ids.Select(i => (float)i)], [ids.Length], device);
                using var looked = embedding.Forward(tokens);
                var embedded = looked.ToArray();
                Check(Enumerable.Range(0, ids.Length * K).All(q => embedded[q] == W(ids[q / K], q % K)), $"{type}: its rows looked up by the embedding layer as written");
            }
            finally
            {
                owned?.Dispose();
                device.Backend.ReleaseCachedMemory();
            }
        }
    }

    // A safetensors file of float32 tensors written again with each tensor stored as `type` (safetensors' dtype `dtype`).
    // sFloat32: the tensors (by name and shape) stored as float32 of the values 	ype gives them (its rounding, exactly).
    internal static void RewriteSafetensors(string file, string dtype, IElementType type, Func<string, int, bool>? asFloat32 = null)
    {
        var bytes = File.ReadAllBytes(file);
        long length = BitConverter.ToInt64(bytes, 0);
        var header = JsonNode.Parse(bytes.AsSpan(8, (int)length))!.AsObject();
        var rewritten = new JsonObject();
        var data = new List<byte[]>();
        long offset = 0;
        foreach (var (name, node) in header)
        {
            if (name == "__metadata__")
            {
                rewritten[name] = node!.DeepClone();
                continue;
            }

            var offsets = node!["data_offsets"]!.AsArray();
            long begin = (long)offsets[0]!, end = (long)offsets[1]!;
            var values = new float[(end - begin) / 4];
            Buffer.BlockCopy(bytes, (int)(8 + length + begin), values, 0, (int)(end - begin));
            var stored = new byte[type.ByteCount(values.Length)];
            type.Write(values, stored);
            bool wide = asFloat32?.Invoke(name, node["shape"]!.AsArray().Count) == true;
            if (wide)
            {
                type.Read(stored, values);                                       // the type's values, kept as float32
                stored = new byte[4 * values.Length];
                Buffer.BlockCopy(values, 0, stored, 0, stored.Length);
            }

            data.Add(stored);
            rewritten[name] = new JsonObject { ["dtype"] = wide ? "F32" : dtype, ["shape"] = node["shape"]!.DeepClone(), ["data_offsets"] = new JsonArray(offset, offset + stored.Length) };
            offset += stored.Length;
        }

        var json = System.Text.Encoding.UTF8.GetBytes(rewritten.ToJsonString());
        using var output = File.Create(file);
        output.Write(BitConverter.GetBytes((long)json.Length));
        output.Write(json);
        foreach (var part in data)
        {
            output.Write(part);
        }
    }

    private static void TypesSafetensors(Device device)
    {
        CpuOnly(device);
        string folder = TempFolder();
        try
        {
            var random = new Random(8);
            string file = Path.Combine(folder, "model.safetensors");
            var values = Enumerable.Range(0, 64).Select(_ => (float)(random.NextDouble() * 4 - 2)).ToArray();
            foreach (var (dtype, type) in new (string, IElementType)[] { ("BF16", BF16.Type), ("F16", F16.Type), ("F8_E4M3", F8E4M3.Type), ("I8", I8.Type), ("I64", I64.Type), ("BOOL", Bool.Type), ("F64", F64.Type) })
            {
                SafeTensorsWriter.Write(file, [("w", [8, 8], values)]);
                RewriteSafetensors(file, dtype, type);
                using var reader = SafeTensorsReader.Open(file);
                var expected = new byte[type.ByteCount(values.Length)];
                type.Write(values, expected);
                var decoded = new float[values.Length];
                type.Read(expected, decoded);
                Check(reader.TypeOf("w") == type && SafeTensorsReader.TypeOfDtype(dtype) == type, $"{dtype}: the dtype's type");
                Check(reader.ReadStored("w").AsSpan().SequenceEqual(expected), $"{dtype}: the bytes as stored");
                Check(reader.Read("w").AsSpan().SequenceEqual(decoded), $"{dtype}: the values read through the type");
                var rows = new float[16];
                Check(reader.ReadRows("w", 3, 2, rows) && rows.AsSpan().SequenceEqual(decoded.AsSpan(24, 16)), $"{dtype}: rows read through the type");
                Check(((Idrak.Abstraction.Formats.ITensorStore)reader).TypeOf("w") == type, $"{dtype}: the store presents the type");
            }

            Console.WriteLine("  BF16, F16, F8_E4M3, I8, I64, BOOL and F64 tensors read as their types: bytes as stored, values and rows through the type");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void TypesLoadTyped(Device device)
    {
        CpuOnly(device);
        var spec = TinyChatSpec();
        string folder = WriteChatModel(spec);
        try
        {
            string file = Path.Combine(folder, "model.safetensors");
            RewriteSafetensors(file, "BF16", BF16.Type);
            using var stored = SafeTensorsReader.Open(file);

            using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Family = QwenArchitectures.Qwen3() });
            Check(model.Tokenizer is not null && model.Tokenizer.Encode("hi").Count > 0, "the tokenizer read from tokenizer.json directly");
            var linears = Linears(model.Network).ToList();
            var projections = linears.Where(l => l.TiedTo is null).ToList();
            Check(projections.Count == spec.Layers * 7 && projections.All(l => l.Stored is { } w && w.Type == BF16.Type && w.Storage.ByteLength == 2L * w.Size),
                $"every projection kept as stored, bfloat16 (2 bytes a value): {string.Join(", ", projections.Select(l => l.ToString()))}");
            var q = projections[0];
            Check(q.Stored!.ToBytes().AsSpan().SequenceEqual(stored.ReadStored("model.layers.0.self_attn.q_proj.weight")), "the first projection's bytes are the file's");
            var head = linears.Single(l => l.TiedTo is not null);
            Check(head.TiedTo!.Weight.Type == BF16.Type, "the token table kept as stored; the tied head multiplies by it as stored");

            // The stored projection and the table run: x · Wᵀ against the weight read through its type, a row looked up.
            var random = new Random(2);
            var xs = Enumerable.Range(0, 2 * spec.Dim).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            using var x = Tensor.From(xs, [2, spec.Dim], device);
            var w = q.Stored.ToArray();
            using (var y = q.Forward(x))
            {
                var got = y.ToArray();
                int n = q.OutFeatures;
                double worst = 0;
                for (int i = 0; i < 2; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        double reference = 0, scale = 0;
                        for (int p = 0; p < spec.Dim; p++)
                        {
                            reference += (double)xs[i * spec.Dim + p] * w[j * spec.Dim + p];
                            scale += Math.Abs((double)xs[i * spec.Dim + p] * w[j * spec.Dim + p]);
                        }

                        worst = Math.Max(worst, Math.Abs(got[i * n + j] - reference) / Math.Max(scale, 1e-30));
                    }
                }

                Check(worst < 1e-5, $"the stored bfloat16 projection's product: worst error {worst} of the magnitudes");
            }

            using (var ids = Tensor.Indices([5, 0, 259], device))
            using (var rows = head.TiedTo.Forward(ids))
            {
                var table = head.TiedTo.Weight.ToArray();
                var got = rows.ToArray();
                Check(rows.Shape.SequenceEqual([3, spec.Dim]) && got.AsSpan(0, spec.Dim).SequenceEqual(table.AsSpan(5 * spec.Dim, spec.Dim))
                      && got.AsSpan(2 * spec.Dim, spec.Dim).SequenceEqual(table.AsSpan(259 * spec.Dim, spec.Dim)), "rows looked up through the table's type");
            }

            // Written as any type: every projection (and the table) by that type's encoder.
            using var written = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Family = QwenArchitectures.Qwen3(), Weights = Idrak.Types.Q8_0.Type });
            var writtenLinears = Linears(written.Network).ToList();
            Check(writtenLinears.Where(l => l.TiedTo is null).All(l => l.Stored?.Type == Idrak.Types.Q8_0.Type) && writtenLinears.Single(l => l.TiedTo is not null).TiedTo!.Weight.Type == Idrak.Types.Q8_0.Type,
                "written as q8_0 by its encoder");

            // Written as int8: each weight's rows as int8 gives them (its codes and a float32 scale a row), and the model runs.
            // Its family the one of the built-in families that states the name config.json gives (Qwen3ForCausalLM).
            using var int8 = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = Idrak.Text.Plugins.BuiltInFamilies.All, Weights = I8.Type });
            Check(int8.Architecture.Names.SequenceEqual(["Qwen3ForCausalLM"]) && Idrak.Text.Plugins.BuiltInFamilies.All.Families.Contains(int8.Architecture), "the family found by the checkpoint's own name");
            var rowLinears = Linears(int8.Network).ToList();
            var rowTable = rowLinears.Single(l => l.TiedTo is not null).TiedTo!.Weight;
            Check(rowLinears.Where(l => l.TiedTo is null).All(l => l.Stored is { } s && s.Type.Description == I8.Type.ForRow(s.Shape[1]).Description && s.Storage.ElementCount == s.Size
                      && s.Type.ByteCount(s.Size) == (long)s.Shape[0] * (s.Shape[1] + 4))
                  && rowTable.Type.Description == I8.Type.ForRow(spec.Dim).Description,
                $"written as int8 rows, a float32 scale a row: {string.Join(", ", rowLinears.Select(l => l.Stored?.Type.Name ?? l.TiedTo?.Weight.Type.Name))}");
            var generated = new Idrak.Generation.TextGenerator(int8.Network, int8.Tokenizer!, 64).Generate("hi", new Idrak.Abstraction.Generation.GenerationOptions { TopK = 1, NumPredict = 4, Seed = 1 });
            Check(generated.Text is not null, "the int8 model generates");
            Console.WriteLine($"  {projections.Count} projections and the table loaded as bfloat16 as stored (2 bytes a value, the file's bytes), run, looked up; written as q8_0 and as int8 rows too, the int8 model generating");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // Norm gains and biases kept as their checkpoint stores them (never widened, never written as the weights' type): a
    // bfloat16 Qwen3 checkpoint (query and key norms) and a Qwen2 one (query, key and value biases), each against its twin
    // whose vectors are float32 of the same values: the same logits bit for bit and the same greedy text.
    private static void TypesStoredVectors(Device device)
    {
        CpuOnly(device);
        var families = Idrak.Text.Plugins.BuiltInFamilies.All;
        foreach (var (spec, architecture) in new[] { (TinyChatSpec(), "Qwen3ForCausalLM"), (TinyChatSpec() with { QkNorm = false, QkvBias = true }, "Qwen2ForCausalLM") })
        {
            string typed = WriteChatModel(spec), twin = TempFolder();
            try
            {
                string config = Path.Combine(typed, "config.json");
                var json = JsonNode.Parse(File.ReadAllText(config))!.AsObject();
                json["architectures"] = new JsonArray(architecture);
                File.WriteAllText(config, json.ToJsonString());
                foreach (string file in Directory.GetFiles(typed))
                {
                    File.Copy(file, Path.Combine(twin, Path.GetFileName(file)), overwrite: true);
                }

                RewriteSafetensors(Path.Combine(typed, "model.safetensors"), "BF16", BF16.Type);
                RewriteSafetensors(Path.Combine(twin, "model.safetensors"), "BF16", BF16.Type, asFloat32: (_, rank) => rank == 1);
                using var model = PretrainedModel.Load(typed, new PretrainedOptions { Device = device, Families = families });
                using var wide = PretrainedModel.Load(twin, new PretrainedOptions { Device = device, Families = families });
                using var written = PretrainedModel.Load(typed, new PretrainedOptions { Device = device, Families = families, Weights = Idrak.Types.Q8_0.Type });
                static List<Tensor> Vectors(Module network) => [.. network.Descendants().Distinct().SelectMany(m => m switch
                {
                    RMSNorm norm => [norm.Gain],
                    Linear { Bias: { } bias } => [bias],
                    _ => Array.Empty<Tensor>(),
                })];
                var vectors = Vectors(model.Network);
                int expected = 2 * spec.Layers + 1 + (spec.QkNorm ? 2 * spec.Layers : 0) + (spec.QkvBias ? 3 * spec.Layers : 0);
                Check(vectors.Count == expected && vectors.All(v => v.Type == BF16.Type && v.Storage.Typed),
                    $"{architecture}: {vectors.Count} of {expected} norm gains and biases kept as stored, bfloat16: {string.Join(", ", vectors.Select(v => v.Type.Name).Distinct())}");
                Check(Vectors(written.Network) is { Count: > 0 } kept && kept.All(v => v.Type == BF16.Type), $"{architecture}: kept bfloat16 when the weights are written as q8_0");
                Check(Vectors(wide.Network).All(v => !v.Storage.Typed), $"{architecture}: the twin's float32 vectors read as float32");
                using (var reader = SafeTensorsReader.Open(Path.Combine(typed, "model.safetensors")))
                {
                    var final = model.Network.Descendants().OfType<RMSNorm>().Single(n => n.Name == "norm");
                    Check(final.Gain.ToBytes().AsSpan().SequenceEqual(reader.ReadStored("model.norm.weight")), $"{architecture}: the final norm's bytes are the file's");
                }

                int[] ids = [1, 5, 9, 200, 7, 33];
                using var input = Tensor.From([.. ids.Select(i => (float)i)], [1, ids.Length], device);
                var logits = model.Network.Predict(input).ToArray();
                var reference = wide.Network.Predict(input).ToArray();
                Check(logits.Select(BitConverter.SingleToInt32Bits).SequenceEqual(reference.Select(BitConverter.SingleToInt32Bits)),
                    $"{architecture}: the logits are the float32 twin's, bit for bit");
                var options = new Idrak.Abstraction.Generation.GenerationOptions { TopK = 1, NumPredict = 12, Seed = 1 };
                string text = new Idrak.Generation.TextGenerator(model.Network, model.Tokenizer!, 64).Generate("hi", options).Text;
                string twinText = new Idrak.Generation.TextGenerator(wide.Network, wide.Tokenizer!, 64).Generate("hi", options).Text;
                Check(text == twinText, $"{architecture}: the same greedy text as the twin's ('{text}', '{twinText}')");
                Console.WriteLine($"  {architecture}: {vectors.Count} norm gains and biases kept bfloat16 as stored (also with the weights written as q8_0); the logits and greedy text the float32 twin's");
            }
            finally
            {
                Directory.Delete(typed, recursive: true);
                Directory.Delete(twin, recursive: true);
            }
        }
    }
    private static void TypesSaveKeepsTypes(Device device)
    {
        var spec = TinyChatSpec();
        string folder = WriteChatModel(spec), saved = TempFolder();
        try
        {
            string file = Path.Combine(folder, "model.safetensors");
            RewriteSafetensors(file, "BF16", BF16.Type);
            PretrainedModel Load(string from, IElementType? weights = null) =>
                PretrainedModel.Load(from, new PretrainedOptions { Device = device, Family = QwenArchitectures.Qwen3(), Weights = weights });
            int[] ids = [1, 5, 9, 200, 7, 33];
            float[] Logits(PretrainedModel model)
            {
                using var input = Tensor.From([.. ids.Select(i => (float)i)], [1, ids.Length], device);
                using var output = model.Network.Predict(input);
                return output.ToArray();
            }

            using var originalFile = SafeTensorsReader.Open(file);
            ITensorStore original = originalFile;
            List<string> names = [];                                        // the tensors the model holds (the checkpoint's inv_freq is not one)

            // Every tensor of `written` of `type` (null: the original's own) with the original's values; its bytes the original's when of its type.
            void Compare(string path, IElementType? type, string what)
            {
                using var writtenFile = SafeTensorsReader.Open(path);
                ITensorStore written = writtenFile;
                Check(written.Names.Order(StringComparer.Ordinal).SequenceEqual(names),
                    $"{what}: the tensors are the model's, under the checkpoint's names: {string.Join(", ", written.Names.Except(names))} written beyond them, {string.Join(", ", names.Except(written.Names))} missing");
                foreach (string name in names)
                {
                    var expected = type ?? original.TypeOf(name);
                    Check(written.TypeOf(name).Name == expected.Name && written.ShapeOf(name).SequenceEqual(original.ShapeOf(name)),
                        $"{what}: '{name}' is {written.TypeOf(name).Name} {Tensor.FormatShape(written.ShapeOf(name))}, {expected.Name} {Tensor.FormatShape(original.ShapeOf(name))} expected");
                    Check(written.TypeOf(name).Name == original.TypeOf(name).Name ? written.ReadStored(name).AsSpan().SequenceEqual(original.ReadStored(name))
                        : written.Read(name).AsSpan().SequenceEqual(original.Read(name)), $"{what}: '{name}' holds the checkpoint's {(type is null ? "bytes" : "values")}");
                }
            }

            // As stored: the model's bfloat16 tensors written as their bytes; the folder loads back to the same model.
            float[] logits;
            using (var model = Load(folder))
            {
                names = [.. model.StoredTensors().Select(t => t.Name).Order(StringComparer.Ordinal)];
                Check(names.Count > 0 && names.All(original.Contains) && original.Names.Except(names).All(n => n.EndsWith(".inv_freq", StringComparison.Ordinal)),
                    $"the model holds the checkpoint's tensors but its rotary inv_freq: {string.Join(", ", original.Names.Except(names))} left out");
                logits = Logits(model);
                model.SaveHuggingFace(Path.Combine(saved, "as-stored"));
            }

            Compare(Path.Combine(saved, "as-stored", "model.safetensors"), null, "saved as stored");
            Check(new FileInfo(Path.Combine(saved, "as-stored", "model.safetensors")).Length <= new FileInfo(file).Length + 4096,
                $"the saved file is the bfloat16 checkpoint's size: {new FileInfo(Path.Combine(saved, "as-stored", "model.safetensors")).Length} bytes, {new FileInfo(file).Length}");
            using (var again = Load(Path.Combine(saved, "as-stored")))
            {
                Check(SameBits(Logits(again), logits), "the saved folder loads back to the same logits, bit for bit");
            }

            // Float32 masters (a model made to train): rounded back to bfloat16 by default, whole with AsHeld, every tensor float32 with Float32.
            using (var model = Load(folder))
            {
                model.Network.TrainStoredWeights();
                Check(!StoredWeights.HoldsStored(model.Network), "every weight is a float32 master");
                model.SaveHuggingFace(Path.Combine(saved, "masters"));
                model.SaveHuggingFace(Path.Combine(saved, "held"), new PretrainedSaveOptions { Types = SavedTypes.AsHeld });
                model.SaveHuggingFace(Path.Combine(saved, "float32"), new PretrainedSaveOptions { Types = SavedTypes.Float32 });
            }

            Compare(Path.Combine(saved, "masters", "model.safetensors"), null, "float32 masters saved as stored");
            Compare(Path.Combine(saved, "held", "model.safetensors"), F32.Type, "float32 masters saved as held");
            Compare(Path.Combine(saved, "float32", "model.safetensors"), F32.Type, "saved as float32");

            // Weights written as q8_0 at load: a type safetensors does not hold, refused unless asked for float32.
            using (var model = Load(folder, Idrak.Types.Q8_0.Type))
            {
                string refused = Path.Combine(saved, "q8_0");
                ThrowsNaming<NotSupportedException>(() => model.SaveHuggingFace(refused), "a q8_0 weight saved as stored", "q8_0", "safetensors does not hold", "SavedTypes.Float32");
                Check(!Directory.Exists(refused) || Directory.GetFiles(refused, "*.safetensors*").Length == 0, "the refused save leaves no weights file");
                string wide = Path.Combine(saved, "q8_0-float32");
                model.SaveHuggingFace(wide, new PretrainedSaveOptions { Types = SavedTypes.Float32 });
                using var writtenFile = SafeTensorsReader.Open(Path.Combine(wide, "model.safetensors"));
                ITensorStore written = writtenFile;
                var q = Linears(model.Network).First(l => l.TiedTo is null);     // layer 0's query projection, as stored
                Check(names.All(n => written.TypeOf(n).Name == F32.Type.Name)
                      && written.Read("model.layers.0.self_attn.q_proj.weight").AsSpan().SequenceEqual(q.Stored!.ToArray()),
                    "with SavedTypes.Float32 every tensor is float32, a q8_0 projection's values read through its type");
            }

            Console.WriteLine($"  {names.Count} tensors saved: as stored (bfloat16, their bytes), the masters rounded back, held and float32; q8_0 refused unless float32");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            Directory.Delete(saved, recursive: true);
        }
    }

    // A copy of `folder`'s files (not its subfolders) in `target`, its safetensors files `weights` rewritten as bfloat16.
    internal static string BFloat16Copy(string folder, string target, IReadOnlyList<string> weights)
    {
        Directory.CreateDirectory(target);
        foreach (string file in Directory.GetFiles(folder))
        {
            File.Copy(file, Path.Combine(target, Path.GetFileName(file)), overwrite: true);
        }

        foreach (string name in weights)
        {
            RewriteSafetensors(Path.Combine(target, name), "BF16", BF16.Type);
        }

        return target;
    }

    // Every tensor of the safetensors file `saved` is `checkpoint`'s under its name: of its type with its bytes, or (`exact`
    // false) with its values, of its type or float32 (masters kept whole).
    internal static void CheckSaved(string checkpoint, string saved, bool exact, string what)
    {
        using var originalFile = SafeTensorsReader.Open(checkpoint);
        using var writtenFile = SafeTensorsReader.Open(saved);
        ITensorStore original = originalFile, written = writtenFile;
        var names = original.Names.Order(StringComparer.Ordinal).ToList();
        Check(written.Names.Order(StringComparer.Ordinal).SequenceEqual(names),
            $"{what}: {string.Join(", ", written.Names.Except(names))} written beyond the checkpoint's tensors, {string.Join(", ", names.Except(written.Names))} missing");
        int kept = 0;
        foreach (string name in names)
        {
            var type = written.TypeOf(name);
            bool same = type.Name == original.TypeOf(name).Name;
            Check(same || !exact && type.Name == F32.Type.Name, $"{what}: '{name}' is {type.Name}, the checkpoint's {original.TypeOf(name).Name}");
            Check(same ? written.ReadStored(name).AsSpan().SequenceEqual(original.ReadStored(name)) : written.Read(name).AsSpan().SequenceEqual(original.Read(name)),
                $"{what}: '{name}' holds the checkpoint's {(same ? "bytes" : "values")}");
            kept += same ? 1 : 0;
        }

        Console.WriteLine($"    {what}: {names.Count} tensors, {kept} in the checkpoint's own type with its bytes, {names.Count - kept} as float32 with its values");
    }

    // `folder` copied with its safetensors files `weights` as bfloat16, read by `open` and saved by `save` as stored (the
    // default) and as held: as stored, every tensor written back as the copy's (bfloat16, its bytes); as held, each with
    // the copy's values, a master as float32.
    internal static void SavedRoundTrip<T>(string what, string folder, IReadOnlyList<string> weights, Func<string, T> open, Action<T, string, SavedTypes> save)
        where T : IDisposable
    {
        string root = TempFolder("saved-types");
        try
        {
            string copy = BFloat16Copy(folder, Path.Combine(root, "bf16"), weights);
            using (var model = open(copy))
            {
                save(model, Path.Combine(root, "as-stored"), SavedTypes.AsStored);
                save(model, Path.Combine(root, "held"), SavedTypes.AsHeld);
            }

            foreach (string file in weights)
            {
                CheckSaved(Path.Combine(copy, file), Path.Combine(root, "as-stored", file), exact: true, $"{what} {file} saved as stored");
                CheckSaved(Path.Combine(copy, file), Path.Combine(root, "held", file), exact: false, $"{what} {file} saved as held");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // Every linear layer of a network, depth first.
    private static IEnumerable<Linear> Linears(Module module) =>
        module is Linear linear ? [linear] : module.Children().SelectMany(Linears);
}
