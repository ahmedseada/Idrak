// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;

namespace Idrak.Gpu.Vulkan;

// The described reader on Vulkan: any type's values decoded in registers from its stored words, by its description alone
// (TypeDescription: no type's name, no widened copy of a weight). VulkanReader is the description compiled once (held by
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

    /// <summary>Whether the table's words are constants in the code (four words or fewer of int8s, not placed among the workgroup tables).</summary>
    public bool InRegisters => Read == NumberRead.Bytes && Words!.Length <= 4 && TableAt < 0;

    /// <summary>Whether the number is float64 (a wide integer, a 64-bit integer, a float64).</summary>
    public bool Wide => Read is NumberRead.WideInteger or NumberRead.Long or NumberRead.Double;
}

/// <summary>How the integer lanes map a code to its int8.</summary>
internal enum NarrowMap : byte
{
    /// <summary>An 8-bit two's complement code is its int8.</summary>
    Identity,

    /// <summary>(code XOR Flip) + Offset.</summary>
    FlipOffset,

    /// <summary>A table of at most 16 codes' int8s in four register words.</summary>
    Table,

    /// <summary>A codebook's entries: the reader's own table (int8s at the same power of two).</summary>
    Book,
}

/// <summary>
/// The int8 reading of a description (<see cref="VulkanReader.Narrow"/>): each code's number plus the code offset is its
/// int8 · 2^-<paramref name="Shift"/> (mapped by <paramref name="Map"/>: DescribedBlock.Int8); the factors are constant over
/// chunks of <paramref name="Chunk"/> values (16 or 32; 0 where they change more often); <paramref name="Digits"/> the
/// fewest int8 digits of x that pass the type's gate (ProductPrecision.Terms: 0 where none up to its most);
/// <paramref name="VectorFactors"/> whether a factor is a vector (a value's own, applied apart from the chunk's).
/// </summary>
internal sealed record NarrowReading(int Shift, int Chunk, int Digits, NarrowMap Map, uint[]? Words, int Flip, int Offset, bool VectorFactors = false)
{
    /// <summary>Whether the integer lanes read it: chunks of 16 or 32, no vector of factors, 1 or 2 digits of x.</summary>
    public bool Lanes => Chunk >= 16 && !VectorFactors && Digits is 1 or 2;
}

/// <summary>
/// The float16 reading of a description (<see cref="VulkanReader.Half"/>): the values of k a step of the cooperative_matrix2
/// float16 lane takes (<paramref name="Depth"/>: 32, or 16 where the pattern block is not a whole number of 32) and x's
/// float16 terms that pass the type's gate (<paramref name="XTerms"/>).
/// </summary>
internal sealed record HalfReading(int Depth, int XTerms);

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
        (Narrow, NarrowReason) = NarrowOf(this);
        CodeBytes = CodeBytesOf(this);
        Half = HalfOf(this);
        (PlaceWords, _places) = PlacesOf(description);
        SplitSteps = new int[]?[VulkanKernels.DescribedSplits.Length];
        for (int s = 0; s < SplitSteps.Length; s++)
        {
            SplitSteps[s] = SplitBits(VulkanKernels.DescribedSplits[s], SplitRun);
        }
    }

    /// <summary>
    /// The plane steps of each of the rows lane's splits (VulkanKernels.DescribedSplits, by its place) at <see cref="SplitRun"/>:
    /// <see cref="SplitBits"/>, made once with the reader (a product asks at every call); null where the description does
    /// not split so.
    /// </summary>
    public int[]?[] SplitSteps { get; }

    /// <summary>
    /// The listed field places (<see cref="CodePlane.Places"/>) as a read at a run-time position takes them, in their
    /// narrowest exact form: each field's place a number, 8 · its byte + its shift (a plane of digits: its digit), int8s
    /// four to a word where every place of the plane is below 256, else 16-bit numbers two to a word, plane after plane;
    /// none where no plane lists its places. A kernel holds them in workgroup memory (<see cref="PlaceTables"/>).
    /// </summary>
    public uint[] PlaceWords { get; }

    // By plane: its listed places' first word in PlaceWords and the bits of each (0: a plane placed by its arithmetic).
    private readonly (int At, int Bits)[] _places;

    // The listed places of every plane, narrowest first (8 bits where they fit, else 16).
    private static (uint[], (int, int)[]) PlacesOf(TypeDescription d)
    {
        var words = new List<uint>();
        var layout = new (int, int)[d.Planes.Count];
        for (int p = 0; p < d.Planes.Count; p++)
        {
            if (d.Planes[p].Places is not { } places)
            {
                continue;
            }

            int bits = places.All(f => 8 * f.Byte + f.Shift < 256) ? 8 : 16, per = 32 / bits;
            var own = new uint[(places.Count + per - 1) / per];
            for (int v = 0; v < places.Count; v++)
            {
                own[v / per] |= (uint)(8 * places[v].Byte + places[v].Shift) << (bits * (v % per));
            }

            layout[p] = (words.Count, bits);
            words.AddRange(own);
        }

        return ([.. words], layout);
    }

    /// <summary>
    /// The kernel's workgroup copy of <see cref="PlaceWords"/> (its own constant words copied by its invocations, then a
    /// barrier); null where no plane lists its places. Uniform control flow only: at the kernel's start.
    /// </summary>
    public SharedWords? PlaceTables(KernelBuilder k, Val lane, int invocations)
    {
        if (PlaceWords.Length == 0)
        {
            return null;
        }

        var shared = k.SharedWords("places", PlaceWords.Length);
        uint constants = k.Module.ConstantWords(PlaceWords);
        uint pointer = k.Module.TypePointer(StorageClass.Private, k.TypeOf(ScalarKind.UInt));
        k.For(lane, k.Int(PlaceWords.Length), invocations, i =>
            shared[i] = new Val(k, k.Module.Value(SpirvOp.Load, k.TypeOf(ScalarKind.UInt), k.Module.Value(SpirvOp.AccessChain, pointer, constants, i.Id)), ScalarKind.UInt));
        k.Barrier();
        return shared;
    }

    /// <summary>
    /// <see cref="Field"/> at a run-time value <paramref name="u"/> of a pattern block (0 ≤ u &lt; the pattern's values):
    /// plane <paramref name="p"/>'s field's first bit from the block's first byte (a plane of digits: its byte's first bit,
    /// and the digit), by the plane's own arithmetic (its groups and stride, or its stream) or, for listed places, their
    /// table in workgroup memory (<paramref name="places"/>: <see cref="PlaceTables"/>).
    /// </summary>
    public (Val Bit, Val? Digit) FieldAt(Val u, int p, SharedWords? places)
    {
        var d = Description;
        var plane = d.Planes[p];
        var at = u.AsUInt();
        var value = at % d.Values / d.Code.Width;
        Val place, shift;
        if (plane.Places is not null)
        {
            var (first, bits) = _places[p];
            int per = 32 / bits;
            var k = u.Builder;
            var entry = k.BitFieldUExtract(places![value / per + first], (value % per * bits).AsInt(), k.Int(bits));
            (place, shift) = (entry >> 3, entry & 7);
        }
        else if (plane.Stream)
        {
            var bit = value * plane.Bits + 8 * plane.Offset;
            (place, shift) = (bit >> 3, bit & 7);
        }
        else
        {
            int per = plane.Group * plane.Bits / 8, step = plane.Stride > 0 ? plane.Stride : per;
            var w = value % plane.Group;
            (place, shift) = (value / plane.Group * step + w % per + plane.Offset, w / per * plane.Bits);
        }

        var start = at / d.UnitValues * d.UnitBytes + at % d.UnitValues / d.Values * d.Bytes + place;
        return plane.Radix != 0 ? (start * 8, shift) : (start * 8 + shift, null);
    }

    /// <summary>The integer lanes' reading (each value's code as an int8, dot products with x's int8 digits), or null (<see cref="NarrowReason"/>).</summary>
    public NarrowReading? Narrow { get; }

    /// <summary>
    /// Where the codes lie where they are their own int8s as stored (the int8 reading's identity map at Shift 0: one plane
    /// of 8-bit two's complement codes, no code offset) and each run of 32 values' codes is 32 bytes in a row: the first
    /// byte of run c (values 32c to 32c + 31) from the pattern block's first byte; null where the codes are not so (a lane
    /// that multiplies the stored bytes as they are, int8 matrices, reads only such a type).
    /// </summary>
    public int[]? CodeBytes { get; }

    // The first byte of each run of 32 values' codes, where every code is its int8 as stored and the runs' bytes are
    // consecutive: from the description's field places alone.
    private static int[]? CodeBytesOf(VulkanReader r)
    {
        var d = r.Description;
        if (r.Narrow is not { Map: NarrowMap.Identity, Shift: 0 } || d.Planes.Count != 1 || d.Planes[0].Bits != 8 || r.PatternValues % 32 != 0)
        {
            return null;
        }

        var starts = new int[r.PatternValues / 32];
        for (int c = 0; c < starts.Length; c++)
        {
            int first = r.Field(32 * c, 0).Bit;
            if (first % 8 != 0)
            {
                return null;
            }

            for (int u = 1; u < 32; u++)
            {
                if (r.Field(32 * c + u, 0).Bit != first + 8 * u)
                {
                    return null;
                }
            }

            starts[c] = first / 8;
        }

        return starts;
    }

    /// <summary>Why the integer lanes do not read the description, or null where they do.</summary>
    public string? NarrowReason { get; }

    /// <summary>
    /// The float16 reading of the cooperative_matrix2 float16 lane (VulkanKernels.Coop2Half.cs), or null where the
    /// description does not read so: B is each value's int8 code (<see cref="Narrow"/>) as a float16 (exact: within ±127),
    /// every scale one number a pattern block (applied once a block), no minimums.
    /// </summary>
    public HalfReading? Half { get; }

    // The float16 reading: the codes exact int8s (Narrow, no vector factor), some scale and no minimums (with them the lane
    // takes a second product a step for the minimums' term, and was measured no faster than the int8 lanes), every scale
    // constant over the pattern block (none changes inside it: a scale that does would be part of B, read again for every
    // value, where it was measured to cost more than the int8 lanes' chunk factors), x's float16 terms that pass the type's
    // gate, and x more than one int8 digit by the gate (with one, the int8 lanes take half the products and digits, and they
    // were measured faster).
    private static HalfReading? HalfOf(VulkanReader r)
    {
        if (r.Narrow is not { VectorFactors: false, Digits: not 1 } || r.Wide || r.ScaleCount == 0 || r.Factors.Length != r.ScaleCount
            || r.PatternValues % 16 != 0)
        {
            return null;
        }

        for (int q = 0; q < r.Factors.Length; q++)
        {
            if (r.Factor(q).Values < r.PatternValues)
            {
                return null;
            }
        }

        int xTerms = ProductPrecision.Terms(r.Description, XForm.Float16);
        return xTerms is 1 or 2 ? new HalfReading(r.PatternValues % 32 == 0 ? 32 : 16, xTerms) : null;
    }

    // The int8 reading: every code's number plus the code offset an int8 at one power of two (a code of at most 8 bits read
    // as an integer, a table or a small float; a radix's digit; a codebook entry's value), values not float64. With it what
    // the integer lanes also need: the factors constant over chunks of 16 or 32 values (Chunk, 0 where not), no vector of
    // factors, x's int8 digits that pass the type's gate (Digits: ProductPrecision.Terms).
    private static (NarrowReading?, string?) NarrowOf(VulkanReader r)
    {
        var d = r.Description;
        if (r.Wide)
        {
            return (null, "float64 values");
        }

        int chunk = (int)BigInteger.GreatestCommonDivisor(32, BigInteger.GreatestCommonDivisor(r.ScaleStep == 0 ? 32 : r.ScaleStep, r.MinStep == 0 ? 32 : r.MinStep));
        chunk = chunk >= 16 && r.PatternValues % 32 == 0 ? chunk : 0;
        int digits = ProductPrecision.Terms(d, XForm.Int8Blocks);
        bool vectors = r.Factors.Any(f => f.Type.Width > 1);

        bool book = d.Code.Width > 1, radix = d.Planes.Any(p => p.Radix != 0);
        if (book)
        {
            return r.Code.Read is NumberRead.Bytes or NumberRead.Palette && d.CodeOffset == 0
                ? (new NarrowReading(r.Code.Shift, chunk, digits, NarrowMap.Book, null, 0, 0, vectors), null)
                : (null, "a codebook whose entries are not int8s at a power of two");
        }

        int count = radix ? d.Planes[0].Radix : d.Code.Bits <= 8 ? 1 << d.Code.Bits : 0;
        if (count == 0 || r.Code.Read is not (NumberRead.Integer or NumberRead.Bytes or NumberRead.Palette or NumberRead.MiniFloat))
        {
            return (null, "the codes are not of 8 bits or fewer read as integers, a table or small floats");
        }

        // −0 kept, as the type reads it (−0 + 0 is +0); an int8 holds no −0, so the reading's bytes are the same either way.
        var numbers = Enumerable.Range(0, count).Select(c => d.CodeOffset == 0 ? d.Code.Value((ulong)c) : d.Code.Value((ulong)c) + d.CodeOffset).ToArray();
        for (int shift = 0; shift <= 7; shift++)
        {
            if (!numbers.All(v => double.IsFinite(v) && Math.ScaleB(v, shift) == Math.Round(Math.ScaleB(v, shift)) && Math.ScaleB(v, shift) is >= -128 and <= 127))
            {
                continue;
            }

            var bytes = numbers.Select(v => (sbyte)Math.ScaleB(v, shift)).ToArray();
            if (!radix && count == 256 && Enumerable.Range(0, count).All(c => bytes[c] == (sbyte)c))
            {
                return (new NarrowReading(shift, chunk, digits, NarrowMap.Identity, null, 0, 0, vectors), null);
            }

            foreach (int flip in (int[])[0, count / 2])
            {
                int offset = bytes[flip];
                if (Enumerable.Range(0, count).All(c => bytes[c] == (c ^ flip) + offset))
                {
                    return (new NarrowReading(shift, chunk, digits, NarrowMap.FlipOffset, null, flip, offset, vectors), null);
                }
            }

            if (count <= 16)
            {
                var words = new uint[(count + 3) / 4];
                for (int c = 0; c < count; c++)
                {
                    words[c / 4] |= (uint)(byte)bytes[c] << (8 * (c % 4));
                }

                return (new NarrowReading(shift, chunk, digits, NarrowMap.Table, words, 0, 0, vectors), null);
            }

            return (null, "a table of more than 16 codes' int8s");
        }

        return (null, "the codes' numbers are not whole multiples of a power of two within int8");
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

    /// <summary>
    /// The device features the values need: float64 for wide values. A 64-bit integer is read as two 32-bit words made
    /// float64 (NumberRead.Long), so it needs no shaderInt64.
    /// </summary>
    public VulkanFeatures Needs => Wide ? VulkanFeatures.Float64 : 0;

    /// <summary>The scale or minimum <paramref name="q"/> of the description (scales first).</summary>
    public BlockScale Factor(int q) => q < ScaleCount ? Description.Scales![q] : Description.Mins![q - ScaleCount];

    /// <summary>Whether a table of the code or of a factor is held in registers (four words or fewer of int8s).</summary>
    public bool RegisterTables => Code.InRegisters || Factors.Any(f => f.InRegisters);

    /// <summary>
    /// The reading of <paramref name="d"/>, or null with <paramref name="reason"/> where a value does not read so.
    /// <paramref name="tablesShared"/>: every table among the kernels' workgroup tables, the small int8 ones too (the rows
    /// lane's reading, VulkanTypePlan.RowsReader: a lane of a split block decodes a few values a block, and one workgroup
    /// read an entry ran faster than the select over four register words).
    /// </summary>
    public static VulkanReader? Of(TypeDescription d, out string? reason, bool tablesShared = false)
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
        if (ReadingOf(d.Code, tables, out string? why, tablesShared) is not { } code)
        {
            reason = "the code: " + why;
            return null;
        }

        var all = (d.Scales ?? []).Concat(d.Mins ?? []).ToList();
        var factors = new NumberReading[all.Count];
        for (int q = 0; q < all.Count; q++)
        {
            if (ReadingOf(all[q].Type, tables, out why, tablesShared) is not { } factor)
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

        if ((d.Mins ?? []).Any(s => s.Type.Width > 1))
        {
            reason = "a minimum of a vector of factors (a codebook minimum) has no reading here";
            return null;
        }

        return new VulkanReader(d, patternValues, (int)patternBytes, code, factors, [.. tables]);
    }

    // How number type `n` reads: its own bits where they are a number float32 or float64 holds as they are, else a
    // table's narrowest exact form (int8s at a power of two, else float16s), its words added to `tables` where they do not
    // fit in four words (`tablesShared`: those too); null with the reason where none.
    private static NumberReading? ReadingOf(NumberType n, List<uint> tables, out string? why, bool tablesShared = false)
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
                    return tablesShared ? Placed(reading, tables) : reading;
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

    /// <summary>
    /// The values a lane of a split pattern block takes in a run (<see cref="SplitBits"/>): four (one 16-byte read of x),
    /// or a codebook entry's whole values where an entry holds more (a multiple of 4).
    /// </summary>
    public int SplitRun => Description.Code.Width <= 4 ? 4 : (Description.Code.Width + 3) / 4 * 4;

    /// <summary>
    /// Where a pattern block shared by <paramref name="split"/> lanes puts each lane's values: lane t takes runs of
    /// <paramref name="run"/> values, value c · run · split + t · run + i (i &lt; run) of each run c, and decodes them as
    /// lane 0's values at the same compile-time places, each plane's fields <c>t · bits[p]</c> bits further (whole words,
    /// or within them: the plane's words then joined at the lane's bit). Null where the description does not lie so: a
    /// plane's field (or a digit's place) a lane's offset does not shift alike for every value, a factor, a codebook place
    /// or a vector factor's place that differs between the lanes of a value, a 64-bit code, or runs that do not tile the
    /// block. Split 1: every plane 0 bits (the block a lane's).
    /// </summary>
    public int[]? SplitBits(int split, int run)
    {
        var d = Description;
        var steps = new int[d.Planes.Count];
        if (split == 1)
        {
            return steps;
        }

        if (split < 1 || run < 1 || PatternValues % (split * run) != 0 || d.Code.Bits > 32)
        {
            return null;
        }

        for (int p = 0; p < d.Planes.Count; p++)
        {
            int? step = null;
            for (int u0 = 0; u0 < PatternValues; u0 += split * run)
            {
                for (int i = 0; i < run; i++)
                {
                    var (bit0, digit0) = Field(u0 + i, p);
                    for (int t = 1; t < split; t++)
                    {
                        var (bit, digit) = Field(u0 + t * run + i, p);
                        int delta = bit - bit0;
                        if (digit != digit0 || delta < 0 || delta % t != 0 || (step ??= delta / t) != delta / t)
                        {
                            return null;
                        }
                    }
                }
            }

            steps[p] = step ?? 0;
        }

        for (int u0 = 0; u0 < PatternValues; u0 += split * run)
        {
            for (int i = 0; i < run; i++)
            {
                int u = u0 + i;
                for (int t = 1; t < split; t++)
                {
                    int v = u + t * run;
                    if (v % d.Values % d.Code.Width != u % d.Values % d.Code.Width
                        || ScaleStep > 0 && v / ScaleStep != u / ScaleStep || MinStep > 0 && v / MinStep != u / MinStep)
                    {
                        return null;
                    }

                    for (int q = 0; q < Factors.Length; q++)
                    {
                        var f = Factor(q);
                        if (v % f.Values % f.Type.Width != u % f.Values % f.Type.Width || !FactorPieces(v, q).SequenceEqual(FactorPieces(u, q)))
                        {
                            return null;
                        }
                    }
                }
            }
        }

        return steps;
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
/// and their uses). With <paramref name="quads"/> (a block on a 16-byte boundary: <paramref name="baseWord"/> a multiple of
/// 4, every run of 4 words it reads within the storage) its words are loaded four at a time, each run once.
/// </summary>
internal sealed class DescribedWords(KernelBuilder k, Func<Val, Val> load, Val baseWord, Val? shiftBytes = null, Val? lastWord = null,
    Func<Val, (Val X, Val Y, Val Z, Val W)>? quads = null, Val? shiftBits = null)
{
    private Val?[] _raw = new Val?[8];
    private Val?[] _aligned = new Val?[8];
    private Val[]?[] _quads = new Val[]?[2];
    private Val? _shift, _inverse;

    // Whether the block starts within a word (at a byte, or with shiftBits at a bit: a lane's plane of a split block).
    private bool Shifted => shiftBytes is not null || shiftBits is not null;

    /// <summary>The kernel.</summary>
    public KernelBuilder Kernel => k;

    /// <summary>Word <paramref name="j"/> of the block (its bytes 4j to 4j + 3), loaded once.</summary>
    public Val Word(int j)
    {
        if (!Shifted)
        {
            return Raw(j);
        }

        Grow(ref _aligned, j);
        if (_aligned[j] is { } made)
        {
            return made;
        }

        // (raw j >> s) | (raw j+1 << (32 - s)), s = 8 · shift (or the bits given): the second shift in two steps so s = 0
        // shifts it out whole.
        _shift ??= shiftBits is { } bits ? bits.AsUInt() : (shiftBytes!.Value * 8).AsUInt();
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

        if (quads is not null && !Shifted && lastWord is null)
        {
            // Four words at once (the block starts on 16 bytes: baseWord a multiple of 4), each run of four loaded once.
            int q = j >> 2;
            if (q >= _quads.Length)
            {
                Array.Resize(ref _quads, Math.Max(2 * _quads.Length, q + 1));
            }

            if (_quads[q] is not { } quad)
            {
                var (x0, x1, x2, x3) = quads((baseWord >> 2) + q);
                quad = [x0.AsUInt(), x1.AsUInt(), x2.AsUInt(), x3.AsUInt()];
                _quads[q] = quad;
            }

            _raw[j] = quad[j & 3];
            return quad[j & 3];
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

    /// <summary>
    /// Word <paramref name="j"/> of the block at a run-time index (its bytes 4j to 4j + 3, joined as <see cref="Word"/> where
    /// the block is not word-aligned), loaded at each call: what a read at a run-time position takes.
    /// </summary>
    public Val WordAt(Val j)
    {
        Val Raw(Val at)
        {
            var index = baseWord + at;
            return load(lastWord is { } last ? k.Min(index, last) : index).AsUInt();
        }

        if (!Shifted)
        {
            return Raw(j);
        }

        var shift = shiftBits is { } bits ? bits.AsUInt() : (shiftBytes!.Value * 8).AsUInt();
        return Raw(j).ShiftRight(shift) | (Raw(j + 1) << 1).ShiftLeft(k.UInt(31) - shift);
    }

    /// <summary>Bits [<paramref name="bit"/>, + <paramref name="count"/>) of the block at a run-time first bit (count 1 to 32), as an unsigned integer.</summary>
    public Val BitsAt(Val bit, int count)
    {
        var joined = JoinedAt(bit);
        return count == 32 ? joined : k.BitFieldUExtract(joined, 0, count);
    }

    /// <summary>Bits [<paramref name="bit"/>, + <paramref name="count"/>) of the block, both at run time (count 0 to 32: none gives 0).</summary>
    public Val BitsAt(Val bit, Val count) => k.BitFieldUExtract(JoinedAt(bit), k.Int(0), count.AsInt());

    // The 32 bits from run-time bit `bit` of the block: its word's from the bit, the next word's above (s = 0: the second
    // shifted out whole, in two steps).
    private Val JoinedAt(Val bit)
    {
        var at = bit.AsUInt();
        var (j, s) = ((at >> 5).AsInt(), at & 31);
        return WordAt(j).ShiftRight(s) | (WordAt(j + 1) << 1).ShiftLeft(k.UInt(31) - s);
    }

    /// <summary>Bits [<paramref name="bit"/>, + <paramref name="count"/>) of the block (count 1 to 32), as an unsigned integer.</summary>
    public Val Bits(int bit, int count)
    {
        int j = bit >> 5, s = bit & 31;
        if (s + count <= 32)
        {
            return count == 32 ? Word(j) : k.BitFieldUExtract(Word(j), s, count);
        }

        var joined = (Word(j) >> s) | (Word(j + 1) << (32 - s));
        return count == 32 ? joined : k.BitFieldUExtract(joined, 0, count);
    }
}

/// <summary>
/// One pattern block's values decoded in registers (<see cref="Value"/>), from a word source, through the description's
/// reading: value u = (its code's number + the code offset) · the product of its scales ∓ the product of its minimums,
/// float32 (float64 for a wide reading). Each factor product is made once for the values it covers (an array by the
/// value's place: nothing looked up); one straight-line region, as its words.
/// </summary>
/// <remarks>
/// The reads at a run-time position (<see cref="Int8At"/>, <see cref="ScaleProductAt"/>, <see cref="MinProductAt"/>: a
/// value whose place in the block a kernel knows only as it runs, as a per-element function's row) place each field by the
/// description's arithmetic at run time (VulkanReader.FieldAt; listed places through <paramref name="places"/>, the
/// kernel's copy of VulkanReader.PlaceTables) and give the reads at each compile-time position's numbers bit for bit;
/// they load their words at each call (no straight-line region asked).
/// </remarks>
internal sealed class DescribedBlock(VulkanReader reader, DescribedWords words, SharedWords? tables, SharedWords? places = null, DescribedWords[]? planes = null)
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

    /// <summary>
    /// Value <paramref name="u"/> before its step's scales and minimums (<see cref="ScaleProduct"/>, <see cref="MinProduct"/>):
    /// its number plus the code offset, times a vector factor's own number of it where the description has one.
    /// </summary>
    public Val Unscaled(int u)
    {
        var d = reader.Description;
        var value = Widen(Number(reader.Code, CodeBits(u), u % d.Code.Width));
        if (d.CodeOffset != 0)
        {
            value = _k.AddRounded(value, _k.Constant(value.Kind, d.CodeOffset));
        }

        for (int q = 0; q < reader.ScaleCount; q++)
        {
            if (reader.Factor(q).Type.Width > 1)
            {
                value = _k.MulRounded(value, Widen(FactorValue(u, q)));
            }
        }

        return value;
    }

    /// <summary>The product of value <paramref name="u"/>'s scales (each of one number), or null where the description has none; made once a step.</summary>
    public Val? ScaleProduct(int u) => reader.ScaleStep > 0 ? _scales[u / reader.ScaleStep] ??= Widen(Product(u, 0, reader.ScaleCount)) : null;

    /// <summary>The product of value <paramref name="u"/>'s minimums, or null where the description has none; made once a step.</summary>
    public Val? MinProduct(int u) => reader.MinStep > 0 ? _mins[u / reader.MinStep] ??= Widen(Product(u, reader.ScaleCount, reader.Factors.Length)) : null;

    /// <summary>
    /// Value <paramref name="u"/>'s code as an exact int8 (<see cref="VulkanReader.Narrow"/>): its number plus the code
    /// offset is Code · 2^-Shift (a signed 32-bit integer within ±127, the table's, palette's or small float's power of two:
    /// e2m1 doubled, Shift 1); its factors apart (<see cref="ScaleProduct"/>, <see cref="MinProduct"/>, a vector factor's
    /// own). Null where the description's codes are not exact int8s.
    /// </summary>
    public (Val Code, int Shift)? Int8(int u) => reader.Narrow is { } narrow ? (Int8Code(u, narrow), narrow.Shift) : null;

    private Val Int8Code(int u, NarrowReading narrow)
    {
        var k = _k;
        var code = CodeBits(u).Low;
        switch (narrow.Map)
        {
            case NarrowMap.Identity:
                return k.BitFieldSExtract(code.AsInt(), 0, 8);
            case NarrowMap.FlipOffset:
                return (narrow.Flip == 0 ? code : code ^ narrow.Flip).AsInt() + narrow.Offset;
            case NarrowMap.Table:
                return TableInt8(narrow.Words!, null, -1, code);
            default:
            {
                var n = reader.Description.Code;
                var index = code * n.Width + u % reader.Description.Values % n.Width;
                return reader.Code.Read == NumberRead.Palette
                    ? PaletteInt8(reader.Code, index)
                    : TableInt8(reader.Code.Words!, reader.Code.InRegisters ? null : tables, reader.Code.TableAt, index);
            }
        }
    }

    /// <summary>
    /// <see cref="Int8"/> at a run-time value <paramref name="u"/> of the block (0 ≤ u &lt; the pattern's values): its code's
    /// fields placed at run time, mapped as <see cref="Int8"/> maps them. Null where the codes are not exact int8s.
    /// </summary>
    public (Val Code, int Shift)? Int8At(Val u) => reader.Narrow is { } narrow ? (Int8CodeAt(CodeBitsAt(u), u, narrow), narrow.Shift) : null;

    /// <summary>
    /// <see cref="Int8At"/> of value <paramref name="first"/> + <paramref name="r"/> of a run of <paramref name="count"/>
    /// values whose first a kernel knows as it is made and <paramref name="r"/> only as it runs (a per-element function's
    /// row within a step): where every plane's field over the run lies at bit a + c · r of the block, within one word (the
    /// description's own placement, <see cref="VulkanReader.Field"/>, checked value by value), each field is that word's
    /// bits there (one word read, no run-time placement); else <see cref="Int8At"/>. The same int8 bit for bit. Null where
    /// the codes are not exact int8s.
    /// </summary>
    public (Val Code, int Shift)? Int8InRun(Val r, int first, int count)
    {
        if (reader.Narrow is not { } narrow)
        {
            return null;
        }

        var k = _k;
        var d = reader.Description;
        var u = r.AsInt() + first;
        if (d.Code.Bits > 32 || count < 2)
        {
            return Int8At(u);
        }

        var steps = new (int At, int Step)[d.Planes.Count];
        for (int p = 0; p < steps.Length; p++)
        {
            var plane = d.Planes[p];
            int at = reader.Field(first, p).Bit, step = reader.Field(first + 1, p).Bit - at;
            for (int v = 0; v < count; v++)
            {
                int bit = reader.Field(first + v, p).Bit;
                if (plane.Radix != 0 || bit != at + step * v || (bit & 31) + plane.Bits > 32)
                {
                    return Int8At(u);                                        // not affine within words: placed at run time
                }
            }

            steps[p] = (at, step);
        }

        Val? code = null;
        int low = 0;
        for (int p = 0; p < steps.Length; p++)
        {
            var (at, step) = steps[p];
            var bit = r.AsInt() * step + at;                                 // at least 0: every value's field is in the block
            var field = k.BitFieldUExtract(words.WordAt(bit >> 5), bit & 31, k.Int(d.Planes[p].Bits));
            code = code is { } before ? before | (low == 0 ? field : field << low) : low == 0 ? field : field << low;
            low += d.Planes[p].Bits;
        }

        return (Int8CodeAt(code!.Value, u, narrow), narrow.Shift);
    }

    /// <summary><see cref="ScaleProduct"/> at a run-time value <paramref name="u"/> (each factor's field placed at run time), or null where the description has none.</summary>
    public Val? ScaleProductAt(Val u) => reader.ScaleStep > 0 ? Widen(ProductAt(u, 0, reader.ScaleCount)) : null;

    /// <summary><see cref="MinProduct"/> at a run-time value <paramref name="u"/>, or null where the description has none.</summary>
    public Val? MinProductAt(Val u) => reader.MinStep > 0 ? Widen(ProductAt(u, reader.ScaleCount, reader.Factors.Length)) : null;

    // A code's int8 as Int8Code maps it (a codebook's entry by the value's run-time place in it).
    private Val Int8CodeAt(Val code, Val u, NarrowReading narrow)
    {
        var k = _k;
        switch (narrow.Map)
        {
            case NarrowMap.Identity:
                return k.BitFieldSExtract(code.AsInt(), 0, 8);
            case NarrowMap.FlipOffset:
                return (narrow.Flip == 0 ? code : code ^ narrow.Flip).AsInt() + narrow.Offset;
            case NarrowMap.Table:
                return TableInt8(narrow.Words!, null, -1, code);
            default:
            {
                var n = reader.Description.Code;
                var index = code * n.Width + u.AsUInt() % reader.Description.Values % n.Width;
                return reader.Code.Read == NumberRead.Palette
                    ? PaletteInt8(reader.Code, index)
                    : TableInt8(reader.Code.Words!, reader.Code.InRegisters ? null : tables, reader.Code.TableAt, index);
            }
        }
    }

    // The code bits of run-time value u (its planes' fields joined, the first the lowest; a codebook's: its entry's index),
    // codes of at most 32 bits. A digit's power of the radix picked among the plane's few (constants in registers).
    private Val CodeBitsAt(Val u)
    {
        var k = _k;
        var d = reader.Description;
        Val? code = null;
        int low = 0;
        for (int p = 0; p < d.Planes.Count; p++)
        {
            var plane = d.Planes[p];
            var (bit, digit) = reader.FieldAt(u, p, places);
            Val field;
            if (plane.Radix != 0)
            {
                Val power = k.UInt(1);
                for (int i = 1, value = plane.Radix; i < plane.Digits; i++, value *= plane.Radix)
                {
                    power = k.Select(digit!.Value.Eq(i), k.UInt((uint)value), power);
                }

                var b = words.BitsAt(bit, 8);
                field = (((b * power) & 0xFF) * plane.Radix) >> 8;
            }
            else
            {
                field = words.BitsAt(bit, plane.Bits);
            }

            code = code is { } before ? before | (low == 0 ? field : field << low) : low == 0 ? field : field << low;
            low += plane.Bits;
        }

        return code!.Value;
    }

    // The product of factors [from, to) (those of one number each) covering run-time value u, in Product's order.
    private Val ProductAt(Val u, int from, int to)
    {
        Val? product = null;
        for (int q = from; q < to; q++)
        {
            if (reader.Factor(q).Type.Width > 1)
            {
                continue;
            }

            var factor = FactorValueAt(u, q);
            product = product is { } before ? _k.MulRounded(Widen(before), Widen(factor)) : factor;
        }

        return product!.Value;
    }

    // Factor q's number for run-time value u (a factor of one number), its bias added.
    private Val FactorValueAt(Val u, int q)
    {
        var scale = reader.Factor(q);
        var number = Number(reader.Factors[q], (FactorBitsAt(u, q), null), 0);
        return scale.Bias != 0 ? _k.AddRounded(number, _k.Constant(number.Kind, scale.Bias)) : number;
    }

    // Factor q's bits for run-time value u (VulkanReader.FactorPieces at run time): its index among the block's (or the
    // group's) and its origin by the description's arithmetic; listed pieces each picked by the index among the factor's
    // few (their place, bits and where they land: constants in registers), a piece an index lacks of no bits.
    private Val FactorBitsAt(Val u, int q)
    {
        var k = _k;
        var d = reader.Description;
        var scale = reader.Factor(q);
        var at = u.AsUInt();
        bool shared = d.Shared(scale);
        var index = (shared ? at % d.UnitValues : at % d.Values) / scale.Values;
        var origin = at / d.UnitValues * d.UnitBytes;
        if (!shared)
        {
            origin = origin + at % d.UnitValues / d.Values * d.Bytes;
        }

        if (scale.Pieces is not { } pieces)
        {
            return words.BitsAt((origin + scale.Offset) * 8 + index * scale.Type.Bits, scale.Type.Bits);
        }

        int slots = pieces.Max(own => own.Count);
        Val? bits = null;
        for (int j = 0; j < slots; j++)
        {
            Val place = k.UInt(0), count = k.UInt(0), lands = k.UInt(0);
            for (int i = 0; i < pieces.Count; i++)
            {
                var own = pieces[i];
                int below = 0;
                for (int t = 0; t < j && t < own.Count; t++)
                {
                    below += own[t].Bits;
                }

                var (bit, size) = j < own.Count ? (8 * own[j].Offset + own[j].Shift, own[j].Bits) : (0, 0);
                var hit = index.Eq(i);
                (place, count, lands) = (k.Select(hit, k.UInt((uint)bit), place), k.Select(hit, k.UInt((uint)size), count), k.Select(hit, k.UInt((uint)below), lands));
            }

            var piece = words.BitsAt(origin * 8 + place, count).ShiftLeft(lands);
            bits = bits is { } before ? before | piece : piece;
        }

        return bits!.Value;
    }

    // Entry `index` of an int8 table (four to a word): in registers (`shared` null) or the kernel's workgroup words at `at`.
    private Val TableInt8(uint[] words, SharedWords? shared, int at, Val index)
    {
        var k = _k;
        Val word;
        if (shared is null)
        {
            word = k.UInt(words[0]);
            var quarter = index >> 2;
            for (int i = 1; i < words.Length; i++)
            {
                word = k.Select(quarter.Eq(i), k.UInt(words[i]), word);
            }
        }
        else
        {
            word = shared[(index >> 2) + at];
        }

        return k.BitFieldSExtract(word.AsInt(), ((index & 3) << 3).AsInt(), k.Int(8));
    }

    // Entry `index` of a palette table: its 4-bit place in the workgroup words, its int8 in the palette's register words.
    private Val PaletteInt8(NumberReading reading, Val index)
    {
        var k = _k;
        var place = k.BitFieldUExtract(tables![(index >> 3) + reading.TableAt], ((index & 7) << 2).AsInt(), k.Int(4));
        return TableInt8(reading.Palette!, null, -1, place);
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
            var source = planes?[p] ?? words;                                 // a lane's share of a split block: the plane's own words
            Val field;
            if (plane.Radix != 0)
            {
                // Digit i of byte b read as a fraction: ⌊Radix · ((b · Radix^i) mod 256) / 256⌋, by integer arithmetic.
                int power = 1;
                for (int i = 0; i < digit; i++)
                {
                    power *= plane.Radix;
                }

                var b = source.Bits(bit, 8);
                field = (((b * power) & 0xFF) * plane.Radix) >> 8;
            }
            else
            {
                field = source.Bits(bit, plane.Bits);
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
            {
                // high · 2^32 + low in float64, no 64-bit integer: the product is exact (|high| < 2^32), so the sum's one
                // rounding is the direct conversion's, the same bits. One vendor's driver, reporting shaderInt64, turned a
                // 64-bit integer made of the two words (bitcast, then converted) into wrong numbers, where the same words
                // bitcast to a float64 read right.
                var high = k.Convert(n.Signed ? bits.High!.Value.AsInt() : bits.High!.Value.AsUInt(), ScalarKind.Double);
                var low = k.Convert(code.AsUInt(), ScalarKind.Double);
                return high * k.Constant(ScalarKind.Double, 4294967296.0) + low;
            }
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
            case NumberRead.Palette:
            {
                var index = n.Width > 1 ? code * n.Width + within : code;
                var int8 = reading.Read == NumberRead.Palette ? PaletteInt8(reading, index)
                    : TableInt8(reading.Words!, reading.InRegisters ? null : tables, reading.TableAt, index);
                var number = (int8 + MagicBits).AsFloat() - MagicValue;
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

    // A small float's number by bit arithmetic (VulkanReader.MiniFloatBits: the same steps on the device). Every field is
    // read by OpBitFieldUExtract, never by a mask after a shift: one vendor's driver folded a code's shift out of its word
    // and the masks after it into the masks alone, leaving the mantissa at its byte's place in the word.
    private Val MiniFloat(NumberType n, Val code)
    {
        var k = _k;
        int m = n.Mantissa, sign = n.Signed ? 1 : 0;
        uint magnitudeMask = (1u << (n.Bits - sign)) - 1;
        var magnitude = k.BitFieldUExtract(code, 0, n.Bits - sign);
        var e = k.BitFieldUExtract(magnitude, m, n.Exponent);
        var mantissa = m == 0 ? k.UInt(0) : k.BitFieldUExtract(magnitude, 0, m);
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
            result = result | (k.BitFieldUExtract(code, n.Bits - 1, 1) << 31);
        }

        return result.AsFloat();
    }
}

internal static partial class VulkanKernels
{
    /// <summary>The weight rows' lanes a row takes in the rows product (its candidates: each a kernel of its own).</summary>
    internal static ReadOnlySpan<int> DescribedGroups => [4, 8, 16, 32];

    /// <summary>
    /// The lanes a pattern block is shared by in the rows lane (its candidates beside the groups): 1, a lane a block, or a
    /// split block's lanes reading consecutive words of it and consecutive x (VulkanReader.SplitBits).
    /// </summary>
    internal static ReadOnlySpan<int> DescribedSplits => [1, 4, 8];

    /// <summary>The rows lane's places: a split's place times the groups' count plus a group's place.</summary>
    internal static int DescribedPlaces => DescribedSplits.Length * DescribedGroups.Length;

    /// <summary>Whether the rows lane runs at split place <paramref name="splitAt"/> (DescribedSplits) and <paramref name="group"/> lanes a row for <paramref name="reader"/>'s type.</summary>
    internal static bool SplitOffered(VulkanReader reader, int splitAt, int group) =>
        (uint)splitAt < (uint)DescribedSplits.Length && DescribedSplits[splitAt] <= group && reader.SplitSteps[splitAt] is not null;

    /// <summary>
    /// The values a factored rows lane's chunk holds for <paramref name="reader"/>'s type (<see cref="DescribedRows"/>'
    /// factored form): the step its scales' and minimums' products repeat over (both where it has both); 0 where the rows
    /// lane takes no factored form (no such factors, a chunk of fewer than 8 values or not whole fours, float64 values).
    /// </summary>
    internal static int FactoredStep(VulkanReader reader)
    {
        int step = reader.ScaleStep > 0 && reader.MinStep > 0 ? Divisor(reader.ScaleStep, reader.MinStep) : Math.Max(reader.ScaleStep, reader.MinStep);
        return reader.Wide || step < 8 || step % 4 != 0 ? 0 : step;

        static int Divisor(int a, int b) => b == 0 ? a : Divisor(b, a % b);
    }

    /// <summary>The rows of x the rows product is generated for (m up to the class; more in passes of the last).</summary>
    internal static ReadOnlySpan<int> DescribedRowClasses => [1, 2, 4, 8];

    /// <summary>
    /// The rows product y [m, n] = x [m, k] � W? of a stored weight (n rows of k values, read through
    /// <paramref name="reader"/>), x exact (float32, float64 for a wide reading): a group of <paramref name="group"/>
    /// invocations a weight row, each over the row's pattern blocks in turn (lane, lane + group, �), each block's values
    /// decoded in registers from its words (16-byte x loads, every x row of the class at once), the lanes' sums added in a
    /// fixed order (a xor butterfly in subgroups where <paramref name="subgroups"/>, else through workgroup memory, lane 0
    /// adding them in lane order); the workgroup's <paramref name="width"/> / group rows, the grid over the rows in strides.
    /// <paramref name="aligned"/>: every pattern block starts on a whole word (its fields at fixed bits); a block of whole
    /// 16-byte runs is then read 16 bytes at a time (its rows start on 16 bytes, so nothing past a storage). Rows of x past m
    /// read its last row and write nothing; push constants m, n, k, the row's bytes, its pattern blocks and the first row of
    /// x and y (passes of <paramref name="rowClass"/> rows).
    /// </summary>
    /// <remarks>
    /// With <paramref name="splitAt"/> past 0 (<see cref="DescribedSplits"/>' place: split = 4 or 8 lanes, at most the group;
    /// <see cref="SplitOffered"/>) a pattern block is shared by split lanes, the group's lanes taking group / split blocks
    /// at a time: lane t of a block takes its runs of R values
    /// (VulkanReader.SplitRun), values c · R · split + t · R + i of each run c, decoded at lane 0's compile-time places from
    /// each plane's words read t · step bits further (VulkanReader.SplitBits; whole words, else joined at the lane's bit),
    /// the factors from the block's own words, x 16 bytes at a time at the lane's values: neighbouring lanes read
    /// neighbouring words of the block and of x (with a lane a block, neighbours read a pattern block apart, and a line of
    /// x each). Each lane's sums in its values' order, then the group's butterfly.
    /// <para>
    /// With <paramref name="digits"/> (1 or 2) the integer lane instead (<see cref="VulkanReader.Narrow"/>): x as int8 digits in
    /// <see cref="XDigitFormat"/> (bindings digits, scales and, where the description has minimums, sums, before w and y), each
    /// chunk of 16 or 32 values' codes as int8s four to a word, 4×8-bit packed dot products with x's digit words (the second
    /// digit's sum joined as 254 · s₁ + s₂ in int32), the chunk's factors applied after: the scales' product times x's block
    /// scale, less the minimums' product times x's chunk sum.
    /// </para>
    /// <para>
    /// With <paramref name="products"/> 2 or 3 (the rows lane): that many weights of the description sharing x in one
    /// dispatch (bindings x, the weights, then their outputs; push constants m, each weight's rows, then k and the rest):
    /// a workgroup's rows all of one weight (each weight's rows in whole workgroups, the workgroups in the weights' order),
    /// the same body over that weight and its output, so each output is exactly what its own dispatch at this group gives.
    /// </para>
    /// <para>
    /// <paramref name="gated"/> (2 products, the gate's and the up's of equal rows): each workgroup's rows of both weights,
    /// each by the same body, the two outputs written and hidden = act(gate) · up beside them (a binding after the outputs;
    /// push constant activation last: 0 SiLU, 1 tanh GELU, else ReLU), act and up's side as the gated_activation kernel
    /// computes them on the outputs' float32 values.
    /// </para>
    /// <para>
    /// <paramref name="addNorm"/> (one weight, x exact; the Vulkan memory model, <see cref="KernelBuilder.DeviceOrdering"/>):
    /// y, sum = residual + y and normalized = sum's RMS norm with a float32 gain, as CUDA's count of finished blocks (bindings
    /// x, w, y, residual, sum, gain, normalized, count; push constants eps and offset last). Each workgroup writes its rows
    /// of y and sum with non-private stores; a device-scope barrier; its invocation 0 adds 1 to count (one word, zero between
    /// dispatches). The workgroup that sees the count of workgroups less one sets it back to 0 and normalizes every row of
    /// the pass over sum read with non-private loads, in add_rms_norm_affine's own order (RowWork: the same bits at any
    /// width), so normalized holds what the rows dispatch then add_rms_norm_affine give. Built at the kernel's width
    /// (BuiltAt) for the norm's reductions. With <paramref name="heldTail"/> (_held) a row the last workgroup can hold
    /// (RowWork.Holds) is read once into registers, its sums and gains in one round of loads, and normalized from there
    /// (RowWork.Held: the same order, the same bits).
    /// </para>
    /// </remarks>
    internal static SpirvKernel DescribedRows(VulkanReader reader, int group, int rowClass, bool aligned, bool subgroups, int width, int digits = 0, int products = 1,
        bool gated = false, bool addNorm = false, int splitAt = 0, bool heldTail = false, bool factored = false)
    {
        int factorStep = factored ? FactoredStep(reader) : 0;
        if (factored && (factorStep == 0 || digits > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(factored), factored, "The factored form of the rows lane: x exact, a type whose factors repeat over chunks of whole fours (FactoredStep).");
        }

        // A pattern block of whole 16-byte runs (its rows of them too) is read 16 bytes at a time: a quarter of the loads.
        bool vector = aligned && reader.PatternBytes % 16 == 0;
        if (!SplitOffered(reader, splitAt, group) || splitAt > 0 && digits > 0)
        {
            throw new ArgumentOutOfRangeException(nameof(splitAt), splitAt, "A split the description's places take, at most the group, of the rows lane.");
        }

        int split = DescribedSplits[splitAt], run = reader.SplitRun;
        var planeSteps = reader.SplitSteps[splitAt]!;

        if (gated && products != 2)
        {
            throw new ArgumentOutOfRangeException(nameof(products), products, "The gated pass reads 2 weights.");
        }

        if (addNorm && (products != 1 || digits != 0 || Block != width))
        {
            throw new ArgumentOutOfRangeException(nameof(addNorm), addNorm, "The residual and norm pass reads one weight, x exact, built at its width.");
        }

        var narrow = digits > 0 ? reader.Narrow is { Lanes: true } lanes ? lanes : throw new ArgumentException("No integer lane: " + (reader.NarrowReason ?? "its chunks, vectors or digits"), nameof(reader)) : null;
        if (products is < 1 or > 3 || products > 1 && digits > 0)
        {
            throw new ArgumentOutOfRangeException(nameof(products), products, "One weight, or 2 or 3 in the rows lane.");
        }

        bool mins = narrow is not null && reader.MinStep > 0;
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture,
            $"described_{(digits > 0 ? $"dot{digits}" : "rows")}_{reader.Description.KeyNumber:x8}_m{rowClass}_g{group}{(split > 1 ? $"_s{split}" : "")}{(aligned ? "" : "_any")}{(subgroups ? "" : "_plain")}{(products > 1 ? $"_x{products}" : "")}{(gated ? "_gated" : "")}{(addNorm ? "_addnorm" : "")}{(addNorm && heldTail ? "_held" : "")}{(factored ? "_f" : "")}"), width);
        if (addNorm)
        {
            k.DeviceOrdering();                                            // before any barrier or workgroup-memory access
        }

        var x = narrow is null ? k.Buffer("x") : k.Buffer("digits");
        var xScales = narrow is null ? null : k.Buffer("scales");
        var xSums = mins ? k.Buffer("sums") : null;
        var ws = new Buf[products];
        var ys = new Buf[products];
        var ns = new Val[products];
        for (int p = 0; p < products; p++)
        {
            ws[p] = k.Buffer(products == 1 ? "w" : $"w{p}");
        }

        for (int p = 0; p < products; p++)
        {
            ys[p] = k.Buffer(products == 1 ? "y" : $"y{p}");
        }

        var hidden = gated ? k.Buffer("hidden") : null;
        var (residual, sum, gain, normalized, count) = addNorm
            ? (k.Buffer("residual"), k.Buffer("sum"), k.Buffer("gain"), k.Buffer("normalized"), k.Buffer("count"))
            : default((Buf?, Buf?, Buf?, Buf?, Buf?));
        var m = k.PushInt("m");
        for (int p = 0; p < products; p++)
        {
            ns[p] = k.PushInt(products == 1 ? "n" : $"n{p}");
        }

        var depth = k.PushInt("k");
        var rowBytes = k.PushUInt("row_bytes");
        var blocks = k.PushInt("blocks");
        var first = k.PushInt("first");
        Val? activation = gated ? k.PushInt("activation") : null;
        var (eps, offset) = addNorm ? (k.PushFloat("eps"), k.PushFloat("offset")) : default((Val, Val));
        var kind = reader.Wide ? ScalarKind.Double : ScalarKind.Float;
        var tables = reader.Tables(k, k.LocalX, width);
        int rowsPer = width / group;
        int wordsPer = reader.Wide ? 2 : 1;
        var scratch = subgroups ? null : k.SharedWords("partials", width * rowClass * wordsPer);
        var lane = k.LocalX % group;
        var slot = k.LocalX / group;
        var rows = k.Min(m - first, k.Int(rowClass));
        if (products == 1 || gated)
        {
            var groups = (ns[0] + (rowsPer - 1)) / rowsPer;
            k.For(k.GroupX, groups, g =>
            {
                if (gated)
                {
                    Gated(g);
                }
                else
                {
                    Rows(g, ws[0], ys[0], ns[0]);
                }
            }, k.GroupsX);
            if (addNorm)
            {
                Counted();
            }
        }
        else
        {
            // Workgroup g's weight: the first whose workgroups (its rows over rowsPer, rounded up) reach past g.
            var counts = ns.Select(count => (count + (rowsPer - 1)) / rowsPer).ToArray();
            var total = counts[0];
            for (int p = 1; p < products; p++)
            {
                total = total + counts[p];
            }

            k.For(k.GroupX, total, g => Weight(g, 0), k.GroupsX);

            void Weight(Val g, int p)
            {
                if (p == products - 1)
                {
                    Rows(g, ws[p], ys[p], ns[p]);
                    return;
                }

                k.If(g < counts[p], () => Rows(g, ws[p], ys[p], ns[p]), () => Weight(g - counts[p], p + 1));
            }
        }

        return k.Build();

        // Workgroup g's rows of weight w (n rows) into y.
        void Rows(Val g, Buf w, Buf y, Val n)
        {
            var row = g * rowsPer + slot;
            var totals = Totals(row, w, n);
            k.If(lane.Eq(0) & (row < n), () =>
            {
                for (int r = 0; r < rowClass; r++)
                {
                    int rr = r;
                    if (!addNorm)
                    {
                        k.If(k.Int(rr) < rows, () => y[(first + rr) * n + row] = Narrowed(totals[rr]));
                        continue;
                    }

                    k.If(k.Int(rr) < rows, () =>
                    {
                        var at = (first + rr) * n + row;
                        var value = Narrowed(totals[rr]);
                        y.Publish(at, value);
                        sum!.Publish(at, residual![at] + value);           // add_rms_norm_affine's a + b: the residual, then y
                    });
                }
            });
        }

        // The count of finished workgroups (addNorm): the last to finish normalizes the pass's rows.
        void Counted()
        {
            // The count as an unsigned word: a small count's bits are a subnormal float, which a driver may flush (no
            // DenormPreserve), so it never passes through a float.
            var counted = k.SharedWords("counted", 1);
            k.DeviceBarrier();                                             // this workgroup's rows of y and sum available at device scope
            k.If(k.LocalX.Eq(0), () => counted[k.Int(0)] = count!.AtomicAdd(k.Int(0), k.UInt(1)));
            k.DeviceBarrier();                                             // the count, and the writes before it, seen by the whole workgroup
            k.If(counted[k.Int(0)].AsInt().Eq(k.GroupsX - 1), () =>
            {
                k.If(k.LocalX.Eq(0), () => count!.Publish(k.Int(0), k.Float(0f)));   // zero for the next dispatch
                var work = new RowWork(k, narrow: false);
                var read = GainRead.Of(k, null);
                var n = ns[0];
                for (int r = 0; r < rowClass; r++)
                {
                    int rr = r;
                    k.If(k.Int(rr) < rows, () =>
                    {
                        var o = (first + rr) * n;
                        void Composed()
                        {
                            var squares = work.RowSumOfSquares(n, j => sum!.Visible(o + j));
                            var scale = 1f / k.Sqrt(squares / n.ToFloat() + eps);
                            read.Each(gain!, null, n, work.Columns, (j, g) => normalized![o + j] = sum!.Visible(o + j) * scale * (g() + offset));
                        }

                        if (!heldTail)
                        {
                            Composed();
                            return;
                        }

                        // The row held: its sums and gains loaded at once, normalized from registers (the same bits).
                        k.If(work.Holds(n), () => work.Held(n, j => [sum!.Visible(o + j), gain![j]], loaded => loaded[0], null,
                            squares => 1f / k.Sqrt(squares / n.ToFloat() + eps), (j, v, loaded, scale) => normalized![o + j] = v * scale * (loaded[1] + offset)), Composed);
                    });
                }
            });
        }

        // Workgroup g's rows of the gate's and the up's weights, their outputs and act(gate) · up.
        void Gated(Val g)
        {
            var row = g * rowsPer + slot;
            var gate = Totals(row, ws[0], ns[0]);
            var up = Totals(row, ws[1], ns[0]);
            k.If(lane.Eq(0) & (row < ns[0]), () =>
            {
                for (int r = 0; r < rowClass; r++)
                {
                    int rr = r;
                    k.If(k.Int(rr) < rows, () =>
                    {
                        var at = (first + rr) * ns[0] + row;
                        var (gateValue, upValue) = (Narrowed(gate[rr]), Narrowed(up[rr]));
                        ys[0][at] = gateValue;
                        ys[1][at] = upValue;
                        var (acted, _) = Activation(k, gateValue, activation!.Value, slope: false);
                        var (upSide, _) = UpSide(k, upValue, activation!.Value, slope: false);
                        hidden![at] = acted.V * upSide.V;
                    });
                }
            });
        }

        // A total as the float32 an output holds.
        Val Narrowed(Val total) => total.Kind == ScalarKind.Float ? total : k.Convert(total, ScalarKind.Float);

        // The sums of weight w's row `row` (n rows) with each row of x of the pass, returned to every lane of its group.
        Val[] Totals(Val row, Buf w, Val n)
        {
            var acc = new Var[rowClass];
            for (int r = 0; r < rowClass; r++)
            {
                acc[r] = k.Local(kind);
                acc[r].V = k.Constant(kind, 0L);
            }

            // The factored form's chunk sums: each row's of the values before their factors times x, and of x where the
            // description has minimums (folded into acc at each chunk's end, then set back to 0).
            var chunkAcc = new Var[factored ? rowClass : 0];
            var xAcc = new Var[factored && reader.MinStep > 0 ? rowClass : 0];
            for (int r = 0; r < chunkAcc.Length; r++)
            {
                chunkAcc[r] = k.Local(kind);
                chunkAcc[r].V = k.Constant(kind, 0L);
            }

            for (int r = 0; r < xAcc.Length; r++)
            {
                xAcc[r] = k.Local(kind);
                xAcc[r].V = k.Constant(kind, 0L);
            }

            // A block's lanes (split): lane `part` of the block takes its runs of `run` values at run · part on (DescribedRows'
            // remarks), the group's lanes `group / split` blocks at a time.
            var part = split > 1 ? lane % split : k.Int(0);
            var slotLane = split > 1 ? lane / split : lane;
            k.If(row < n, () => k.For(slotLane, blocks, group / split, Block));

            void Block(Val j)
            {
                var start = row.AsUInt() * rowBytes + j.AsUInt() * k.UInt((uint)reader.PatternBytes);
                var words = aligned
                    ? new DescribedWords(k, i => w.UInt(i), (start >> 2).AsInt(), quads: vector ? q => w.UInt4(q) : null)
                    : new DescribedWords(k, i => w.UInt(i), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(reader.PatternBytes - 1))) >> 2).AsInt());
                DescribedWords[]? planeWords = null;
                if (split > 1)
                {
                    // Each plane's words from the lane's first bit of it: whole words further where the block starts on a word
                    // and the plane's step is whole words, else joined at the lane's bit (never past the block's last word).
                    planeWords = new DescribedWords[planeSteps.Length];
                    var last = ((start + k.UInt((uint)(reader.PatternBytes - 1))) >> 2).AsInt();
                    for (int p = 0; p < planeSteps.Length; p++)
                    {
                        int step = planeSteps[p];
                        if (aligned && step % 32 == 0)
                        {
                            // Read 16 bytes at a time where the block is whole 16-byte words and the part's step too (its
                            // words then start on 16 bytes, every run of 4 within the block): the same words, a quarter of
                            // the loads.
                            var at = (start >> 2).AsInt() + part * (step / 32);
                            planeWords[p] = vector && step % 128 == 0
                                ? new DescribedWords(k, i => w.UInt(i), at, quads: q => w.UInt4(q))
                                : new DescribedWords(k, i => w.UInt(i), at);
                            continue;
                        }

                        var bit = (aligned ? k.Int(0) : (start & 3).AsInt() * 8) + part * step;
                        planeWords[p] = new DescribedWords(k, i => w.UInt(i), (start >> 2).AsInt() + (bit >> 5), lastWord: last, shiftBits: bit & 31);
                    }
                }

                var block = new DescribedBlock(reader, words, tables, planes: planeWords);
                if (narrow is not null)
                {
                    DotBlock(k, reader, narrow, digits, block, x, xScales!, xSums, acc, rowClass, first, rows, m, depth, j);
                    return;
                }

                var xFirst = new Val[rowClass];
                for (int r = 0; r < rowClass; r++)
                {
                    xFirst[r] = ((first + k.Min(k.Int(r), rows - 1)) * depth + j * reader.PatternValues + part * run) >> 2;
                }

                int turn = split > 1 ? run : 4;                               // a lane's values a run (the whole block's, unsplit)
                var places = new List<int>();
                for (int u = 0; u < reader.PatternValues; u += turn * split)
                {
                    for (int i0 = 0; i0 < turn; i0 += 4)
                    {
                        places.Add(u + i0);
                    }
                }

                for (int i = 0; i < places.Count; i++)
                {
                    Values(places[i]);
                    if (factored && (i == places.Count - 1 || places[i + 1] / factorStep != places[i] / factorStep))
                    {
                        Fold(places[i]);                                       // the chunk's last values here
                    }
                }

                // Lane values u .. u + 3 (lane 0's places) times x there, into each row's sum in turn (factored: before their
                // factors, into each row's chunk sums).
                void Values(int u)
                {
                    var values = new Val[4];
                    for (int q = 0; q < 4; q++)
                    {
                        values[q] = factored ? block.Unscaled(u + q) : block.Value(u + q);
                    }

                    for (int r = 0; r < rowClass; r++)
                    {
                        var (a, b, c, d) = x.UInt4(xFirst[r] + u / 4);
                        Val[] xs = [a.AsFloat(), b.AsFloat(), c.AsFloat(), d.AsFloat()];
                        var into = factored ? chunkAcc[r] : acc[r];
                        var sum = into.V;
                        var xSum = xAcc.Length > 0 ? xAcc[r].V : default;
                        for (int q = 0; q < 4; q++)
                        {
                            var xq = kind == ScalarKind.Float ? xs[q] : k.Convert(xs[q], kind);
                            sum = sum + values[q] * xq;
                            if (xAcc.Length > 0)
                            {
                                xSum = xSum + xq;
                            }
                        }

                        into.V = sum;
                        if (xAcc.Length > 0)
                        {
                            xAcc[r].V = xSum;
                        }
                    }
                }

                // The factored form's chunk at lane 0's place u into each row's sum: its scales' product times the chunk's
                // sum, less (or plus, where the minimums are added) its minimums' product times x's sum there.
                void Fold(int u)
                {
                    var (scale, minimum) = (block.ScaleProduct(u), block.MinProduct(u));
                    for (int r = 0; r < rowClass; r++)
                    {
                        var term = scale is { } sc ? chunkAcc[r].V * sc : chunkAcc[r].V;
                        if (minimum is { } mn)
                        {
                            term = reader.Description.MinsAdded ? term + mn * xAcc[r].V : term - mn * xAcc[r].V;
                        }

                        acc[r].V = acc[r].V + term;
                        chunkAcc[r].V = k.Constant(kind, 0L);
                        if (xAcc.Length > 0)
                        {
                            xAcc[r].V = k.Constant(kind, 0L);
                        }
                    }
                }
            }

            // The lanes' sums, in a fixed order whatever the device.
            var totals = new Val[rowClass];
            if (subgroups)
            {
                for (int r = 0; r < rowClass; r++)
                {
                    var total = acc[r].V;
                    for (int mask = group / 2; mask >= 1; mask /= 2)
                    {
                        total = total + ShuffleAny(k, total, (uint)mask);
                    }

                    totals[r] = total;
                }
            }
            else
            {
                for (int r = 0; r < rowClass; r++)
                {
                    var (low, high) = Words(k, acc[r].V);
                    scratch![(k.LocalX * rowClass + r) * wordsPer] = low;
                    if (high is { } h)
                    {
                        scratch[(k.LocalX * rowClass + r) * wordsPer + 1] = h;
                    }
                }

                k.Barrier();
                Val Partial(Val at) => wordsPer == 1 ? scratch![at * wordsPer].AsFloat() : k.FromWords(scratch![at * wordsPer], scratch[at * wordsPer + 1], ScalarKind.Double);
                for (int r = 0; r < rowClass; r++)
                {
                    var total = Partial((slot * group) * rowClass + r);
                    for (int l = 1; l < group; l++)
                    {
                        total = total + Partial((slot * group + l) * rowClass + r);
                    }

                    totals[r] = total;
                }

                k.Barrier();
            }

            return totals;
        }
    }

    // The integer lane's pattern block j of a weight row: each chunk of x's block of 32 values (or each half of it, where the
    // factors change every 16) as dot products of the codes' int8s with x's digits, its factors after.
    private static void DotBlock(KernelBuilder k, VulkanReader reader, NarrowReading narrow, int digits, DescribedBlock block, Buf x, Buf xScales, Buf? xSums,
        Var[] acc, int rowClass, Val first, Val rows, Val m, Val depth, Val j)
    {
        int parts = XDigitFormat.Block / narrow.Chunk;
        float unshift = MathF.ScaleB(1f, -narrow.Shift);
        for (int c = 0; c < reader.PatternValues / XDigitFormat.Block; c++)
        {
            int u0 = c * XDigitFormat.Block;
            var xBlock = (j * reader.PatternValues + u0) / XDigitFormat.Block;
            for (int part = 0; part < parts; part++)
            {
                int from = u0 + part * narrow.Chunk;
                var codes = new Val[narrow.Chunk / 4];
                for (int q = 0; q < codes.Length; q++)
                {
                    Val word = (block.Int8(from + 4 * q)!.Value.Code & 0xFF).AsUInt();
                    for (int b = 1; b < 4; b++)
                    {
                        word = word | ((block.Int8(from + 4 * q + b)!.Value.Code & 0xFF).AsUInt() << (8 * b));
                    }

                    codes[q] = word;
                }

                var scale = block.ScaleProduct(from);
                var min = block.MinProduct(from);
                for (int r = 0; r < rowClass; r++)
                {
                    var xRow = first + k.Min(k.Int(r), rows - 1);
                    var digitWord = (xRow * depth + j * reader.PatternValues + from) >> 2;
                    Val? sum = null;
                    for (int d = 0; d < digits; d++)
                    {
                        var plane = digitWord + d * ((m * depth) >> 2);
                        Val? s = null;
                        for (int q = 0; q < codes.Length; q++)
                        {
                            var dot = k.Dot4x8(codes[q], x.UInt(plane + q), signedA: true, signedB: true);
                            s = s is { } before ? before + dot : dot;
                        }

                        sum = sum is { } joined ? joined * 254 + s!.Value : s;
                    }

                    var xScale = xScales[xRow * (depth / XDigitFormat.Block) + xBlock];
                    var term = sum!.Value.ToFloat() * (digits == 2 ? xScale * (1f / 254f) : xScale);
                    var weighted = term * (scale is { } sc ? sc * unshift : k.Float(unshift));
                    if (min is { } mn)
                    {
                        var chunkSum = xSums![xRow * (depth / narrow.Chunk) + (j * reader.PatternValues + from) / narrow.Chunk];
                        weighted = reader.Description.MinsAdded ? weighted + mn * (xScale * chunkSum) : weighted - mn * (xScale * chunkSum);
                    }

                    acc[r].V = acc[r].V + weighted;
                }
            }
        }
    }

    // A value of the invocation whose subgroup index differs by `mask` (a float64 as its two words).
    private static Val ShuffleAny(KernelBuilder k, Val value, uint mask)
    {
        if (value.Kind != ScalarKind.Double)
        {
            return k.ShuffleXor(value, mask);
        }

        var (low, high) = Words(k, value);
        return k.FromWords(k.ShuffleXor(low, mask), k.ShuffleXor(high!.Value, mask), ScalarKind.Double);
    }

    // A float32's word, or a float64's low and high words.
    private static (Val Low, Val? High) Words(KernelBuilder k, Val value)
    {
        if (value.Kind != ScalarKind.Double)
        {
            return (value.AsUInt(), null);
        }

        uint pair = k.Module.Value(SpirvOp.Bitcast, k.Module.TypeVector(k.TypeOf(ScalarKind.UInt), 2), value.Id);
        return (new Val(k, k.Module.Value(SpirvOp.CompositeExtract, k.TypeOf(ScalarKind.UInt), pair, 0), ScalarKind.UInt),
            new Val(k, k.Module.Value(SpirvOp.CompositeExtract, k.TypeOf(ScalarKind.UInt), pair, 1), ScalarKind.UInt));
    }
}
