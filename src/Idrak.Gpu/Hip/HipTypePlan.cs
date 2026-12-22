// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;

namespace Idrak.Gpu.Hip;

// HIP's described lane reads a stored type from its description alone (TypeDescription: no type's name, nothing widened in
// memory), as the CPU's, CUDA's and Vulkan's described lanes do. HipTypePlan is the description compiled once (held by the
// description itself, TypeDescription.HipPlan) for a pattern: a whole number of the type's units (a unit a group of blocks,
// UnitValues values in UnitBytes bytes; a pattern at least 32 values where units of fewer divide 32, and doubled while it
// is not a whole number of words; a row that is whole units but not whole patterns, such as q8_0's 34-byte units an odd
// number of them, is read by the description's plan of fewer units a pattern, For: half or a quarter of its own, whose
// patterns need not start on whole words), each value's code as its planes' fields at fixed places from the pattern's first byte,
// how the code becomes a number, and each scale's and minimum's number of the value's chunk at its fixed places;
// GcnKernels.Described.cs writes the kernels that decode a pattern in registers from it. A number is read by its kind
// where a GCN instruction reads it exactly (an integer of up to 32 bits, IEEE binary16 by v_cvt_f32_f16, a float with
// float32's exponent by a shift, float32 as stored), else through its table (every number of up to 16 bits, codebooks
// among them: the table's floats in the type's table buffer, the code offset or the bias added in them). A value is its
// number (plus the code offset) times each scale's number, less (or plus) the minimums' product, in float32. Not read
// (Reason): an invalid description, a pattern of more than MostUnitValues values, a code or a factor of more than 32 bits,
// a number of more than 16 bits no instruction reads.

/// <summary>How a code's or a factor's bits become a number in a HIP kernel.</summary>
internal enum HipRead : byte
{
    /// <summary>An unsigned integer of up to 32 bits (v_cvt_f32_u32).</summary>
    Unsigned,

    /// <summary>A signed integer of up to 32 bits (sign-extended, then v_cvt_f32_i32).</summary>
    Signed,

    /// <summary>IEEE 754 binary16 (v_cvt_f32_f16).</summary>
    Half,

    /// <summary>A float with float32's sign, exponent and bias and fewer mantissa bits (bfloat16): its bits are float32's high bits.</summary>
    High,

    /// <summary>float32 as stored.</summary>
    Float32,

    /// <summary>Through its table in the type's table buffer: each code's numbers (a codebook's entry its Width numbers).</summary>
    Table,
}

/// <summary>
/// How one number of a description reads: <paramref name="Read"/>, its <paramref name="Bits"/>, the numbers an entry gives
/// (<paramref name="Width"/>: a codebook's), its table's first float in the type's table buffer (<paramref name="TableAt"/>,
/// −1: none) and what is added to it after it is read (<paramref name="Add"/>: the code offset or a factor's bias, 0 for a
/// table, which holds it).
/// </summary>
internal readonly record struct HipNumber(HipRead Read, int Bits, int Width, int TableAt, float Add);

/// <summary>
/// A field of a value's code: <paramref name="Bits"/> bits at bit <paramref name="Shift"/> of byte <paramref name="Byte"/> of
/// the unit, landing at the code's bit <paramref name="Low"/>; a radix's digit (<paramref name="Radix"/> over 0): digit
/// <paramref name="Digit"/> of the byte.
/// </summary>
internal readonly record struct HipField(int Byte, int Shift, int Bits, int Low, int Radix = 0, int Digit = 0);

/// <summary>
/// A scale or a minimum of a description: its number, the values a number covers, and each chunk's bits (a chunk the values
/// one number covers, the unit's chunks in order) as pieces from the unit's first byte, the lowest bits first.
/// </summary>
internal sealed record HipFactor(HipNumber Number, int Values, HipField[][] Chunks)
{
    /// <summary>Whether the pieces count from the unit's first byte, the same for every pattern of it (a periodic plan's factor of the whole unit).</summary>
    public bool Fixed { get; init; }
}

/// <summary>HIP's plan of a type description (see the file's header).</summary>
internal sealed class HipTypePlan
{
    /// <summary>The most values a unit may hold for the kernels to decode it in straight-line code.</summary>
    internal const int MostUnitValues = 512;

    // The plans made so far, numbered in order: a backend keeps its own state of a plan at the plan's number.
    private static int s_count;

    // The description's plans of fewer units a pattern (rows not a whole number of its own patterns): the one of half its
    // pattern's units first, then a quarter's, and so on down to the fewest (FewestPattern); made the first time a row asks
    // (For), each a plan of its own number. Empty for a plan of fewer units a pattern itself.
    private readonly HipTypePlan?[] _narrower;

    // SplitSteps' answers for 2, 4, 8 and 16 lanes a pattern, worked out once (a product's lanes ask on every call).
    private readonly int[]?[] _splitSteps;

    private HipTypePlan(TypeDescription d, int pattern = 0, HipTypePlan? main = null)
    {
        Description = d;
        Main = main ?? this;
        Number = Interlocked.Increment(ref s_count) - 1;
        KeyNumber = d.KeyNumber;
        UnitValues = d.UnitValues;
        UnitBytes = d.UnitBytes;
        Pattern = pattern > 0 ? pattern : PatternOf(d.UnitValues, d.UnitBytes);
        (PatternValues, PatternBytes) = (Pattern * d.UnitValues, Pattern * d.UnitBytes);
        int halvings = 0;
        for (int p = Pattern, fewest = FewestPattern(d.UnitValues, d.UnitBytes); main is null && p % 2 == 0 && p / 2 >= fewest; p /= 2)
        {
            halvings++;
        }

        _narrower = new HipTypePlan?[halvings];
        NamePart = main is null
            ? string.Create(CultureInfo.InvariantCulture, $"{KeyNumber:x8}")
            : string.Create(CultureInfo.InvariantCulture, $"{KeyNumber:x8}_p{Pattern}");
        var tables = new List<float>();
        Reason = Compile(d, tables);
        Tables = [.. tables];
        _splitSteps = new int[]?[4];
        for (int i = 0; i < _splitSteps.Length; i++)
        {
            _splitSteps[i] = StepsOf(2 << i);
        }

        DigitsReason = Readable ? DigitsReading(d) : Reason;
    }

    /// <summary>The plan <paramref name="description"/> holds, made the first time.</summary>
    public static HipTypePlan Of(TypeDescription description) => description.HipPlan(static d => new HipTypePlan(d))!;

    /// <summary>The description's own plan (<see cref="Of"/>'s): this one, or the one a plan of fewer units a pattern came from.</summary>
    public HipTypePlan Main { get; }

    /// <summary>The plan's part of its kernels' names: the description's number, and a pattern's units where it is a plan of fewer units a pattern than the description's own.</summary>
    public string NamePart { get; }

    /// <summary>
    /// The plan that reads rows of <paramref name="k"/> values: this one where a row is a whole number of its patterns (<see cref="Holds"/>); else, for the
    /// description's own plan and a row of whole units, its plan of the most units a pattern (half its own, then a quarter,
    /// and so on, never fewer than one unit, nor, where units of fewer than 32 values divide 32, fewer than make whole
    /// words: 16 bfloat16 values' row two patterns of 8) that divide a row's units, whose patterns need not be whole words
    /// (read where they start, <see cref="WordPatterns"/>); null where none reads it.
    /// </summary>
    public HipTypePlan? For(int k)
    {
        if (Holds(k))
        {
            return this;
        }

        if (!ReferenceEquals(Main, this) || Periodic || k <= 0 || k % UnitValues != 0)
        {
            return null;
        }

        int units = k / UnitValues;
        for (int i = 0, pattern = Pattern / 2; i < _narrower.Length; i++, pattern /= 2)
        {
            if (units % pattern == 0)
            {
                return Volatile.Read(ref _narrower[i]) ?? Interlocked.CompareExchange(ref _narrower[i], new HipTypePlan(Description, pattern, this), null) ?? _narrower[i];
            }
        }

        return null;
    }

    /// <summary>The description planned.</summary>
    public TypeDescription Description { get; }

    /// <summary>The plan's number among the plans made in this process (a backend's own state of it is kept at it).</summary>
    public int Number { get; }

    /// <summary>The description's number for the measured choices' keys (<see cref="TypeDescription.KeyNumber"/>).</summary>
    public int KeyNumber { get; }

    /// <summary>Why the kernels do not read the description, or null where they do.</summary>
    public string? Reason { get; }

    /// <summary>Whether the kernels read the description.</summary>
    public bool Readable => Reason is null;

    /// <summary>Values a unit (a group of blocks) holds.</summary>
    public int UnitValues { get; }

    /// <summary>Bytes a unit takes.</summary>
    public int UnitBytes { get; }

    /// <summary>
    /// Units a pattern takes: the kernels decode a pattern at a time (at least 32 values where units of fewer divide 32,
    /// doubled while its bytes are not a whole number of words, up to four times so), a row a whole number of them (a row of
    /// whole units that is not: <see cref="For"/>'s plan of fewer units a pattern; that plan's own pattern as given).
    /// </summary>
    public int Pattern { get; }

    /// <summary>Values a pattern holds.</summary>
    public int PatternValues { get; private set; }

    /// <summary>Bytes a pattern takes (a periodic plan's: the stride from one pattern's fields to the next's).</summary>
    public int PatternBytes { get; private set; }

    /// <summary>
    /// Whether a unit is too long to decode at once and is read in patterns of <see cref="PeriodValues"/> values whose
    /// fields repeat a stride apart, its factors the whole unit's (int8's rows under a float32 scale): a row then one unit.
    /// </summary>
    public bool Periodic { get; private set; }

    /// <summary>A periodic plan's values a pattern.</summary>
    internal const int PeriodValues = 32;

    /// <summary>Whether every pattern starts on a whole word where its row does (its bytes, and a periodic plan's units, a multiple of 4).</summary>
    public bool WordPatterns => PatternBytes % 4 == 0 && (!Periodic || UnitBytes % 4 == 0);

    /// <summary>The bytes a row of <paramref name="k"/> values takes (a whole number of units).</summary>
    public long RowBytes(int k) => (long)k / UnitValues * UnitBytes;

    /// <summary>Whether a row of <paramref name="k"/> values is read: a whole number of patterns (a periodic plan's row one unit).</summary>
    public bool Holds(int k) => k > 0 && k % PatternValues == 0 && k % UnitValues == 0 && (!Periodic || k == UnitValues);

    /// <summary>The values a lane of a split pattern takes in a run (<see cref="SplitSteps"/>): four, one 16-byte read of x.</summary>
    internal const int SplitRun = 4;

    /// <summary>
    /// Where a pattern shared by <paramref name="split"/> lanes puts each lane's values (GcnKernels' split few-row
    /// kernels): lane t takes runs of <see cref="SplitRun"/> values, value c · 4 · split + 4t + i (i &lt; 4) of each run c,
    /// and decodes them as lane 0's values at the same places, each code field (by its index among a value's fields)
    /// that many bits further on (the result's item at that index, in bits: whole words read as they are, else joined at
    /// the lane's bit), the factors at lane 0's own (a run of every lane within one chunk of each). Null where the pattern
    /// does not lie so: a periodic plan or one not on whole words, runs that do not tile the pattern, a code read as
    /// several values or a radix's digits, values of other field lists, a field a lane's offset does not move alike for
    /// every value, a factor whose chunk differs between the lanes of a run or that reads a value at a time. The array is
    /// shared: not to be written.
    /// </summary>
    public int[]? SplitSteps(int split) => split is 2 or 4 or 8 or 16 ? _splitSteps[BitOperations.Log2((uint)split) - 1] : StepsOf(split);

    // SplitSteps worked out.
    private int[]? StepsOf(int split)
    {
        if (!Readable || Periodic || !WordPatterns || split < 2 || PatternValues % (SplitRun * split) != 0 || Code.Width != 1 || Fields.Length != PatternValues)
        {
            return null;
        }

        int count = Fields[0].Length;
        var steps = new int[count];
        for (int j = 0; j < count; j++)
        {
            int? step = null;
            for (int c = 0; c < PatternValues; c += SplitRun * split)
            {
                for (int i = 0; i < SplitRun; i++)
                {
                    var first = Fields[c + i];
                    for (int t = 1; t < split; t++)
                    {
                        var other = Fields[c + SplitRun * t + i];
                        if (first.Length != count || other.Length != count || first[j].Radix != 0 || other[j].Radix != 0 || first[j].Bits != other[j].Bits
                            || first[j].Low != other[j].Low)
                        {
                            return null;
                        }

                        int moved = 8 * (other[j].Byte - first[j].Byte) + other[j].Shift - first[j].Shift;
                        if (moved % t != 0 || (step ??= moved / t) != moved / t)
                        {
                            return null;
                        }
                    }
                }
            }

            if (step is not int s || s <= 0)
            {
                return null;
            }

            steps[j] = s;
        }

        foreach (var factor in Scales.Concat(Mins))
        {
            if (factor.Fixed || factor.Number.Width > 1 || factor.Values % (SplitRun * split) != 0)
            {
                return null;                                                // a run's lanes would read another chunk, or a value's own
            }
        }

        return steps;
    }

    /// <summary>How a value's code becomes its number.</summary>
    public HipNumber Code { get; private set; }

    /// <summary>Each value's code fields (the pattern's value v's at v, from the pattern's first byte), the lowest bits first.</summary>
    public HipField[][] Fields { get; private set; } = [];

    /// <summary>The scales, in the description's order.</summary>
    public HipFactor[] Scales { get; private set; } = [];

    /// <summary>The minimums, in the description's order.</summary>
    public HipFactor[] Mins { get; private set; } = [];

    /// <summary>Whether the minimums' product is added (rather than taken from the value).</summary>
    public bool MinsAdded { get; private set; }

    /// <summary>
    /// Why the digits lane (x as int8 digits a block of 32 against each value's code as an int8, by the dot products of four
    /// bytes: GcnKernels.Digits.cs) does not read the plan, or null where it does.
    /// </summary>
    public string? DigitsReason { get; private set; }

    /// <summary>Whether the digits lane reads the plan.</summary>
    public bool DigitsReadable => DigitsReason is null;

    /// <summary>
    /// The values a chunk of the digits lane takes (16 or 32): each factor's number the same over a chunk, so a chunk's
    /// integer sum is scaled once; 0 where the lane does not read the plan.
    /// </summary>
    public int DigitsChunk { get; private set; }

    /// <summary>The int8 digits the digits lane carries x in: the fewest that pass the type's gate (ProductPrecision.Terms of XForm.Int8Blocks).</summary>
    public int XDigits { get; private set; }

    /// <summary>The integer added to a code's number to make its int8 (the code offset, whole).</summary>
    public int DigitsAdd { get; private set; }

    // The digits lane's reading of the plan (DigitsChunk, XDigits, DigitsAdd), or why it does not read it: codes read as
    // integers whose number plus the code offset (whole) lies within int8 for every code, no codebook or digits' plane, a
    // pattern not periodic and of whole blocks of 32 values, factors of one number a chunk, each covering a whole number of
    // chunks of 16 or 32 values, and x's int8 digits passing the type's gate within two.
    private string? DigitsReading(TypeDescription d)
    {
        if (Periodic || Code.Width != 1 || Code.Read is not (HipRead.Unsigned or HipRead.Signed) || Code.Bits > 16)
        {
            return "the codes are not integers read one a value (a float, a table, a codebook, a unit too long to decode at once)";
        }

        if (Fields.Any(v => v.Any(f => f.Radix != 0)))
        {
            return "the codes are digits of a radix";
        }

        if (Code.Add != MathF.Round(Code.Add))
        {
            return "the code offset is not a whole number";
        }

        int add = (int)Code.Add;
        long lowest = (Code.Read == HipRead.Signed ? -(1L << (Code.Bits - 1)) : 0) + add;
        long highest = (Code.Read == HipRead.Signed ? (1L << (Code.Bits - 1)) - 1 : (1L << Code.Bits) - 1) + add;
        if (lowest < sbyte.MinValue || highest > sbyte.MaxValue)
        {
            return string.Create(CultureInfo.InvariantCulture, $"its codes' integers ({lowest} to {highest}) are not within int8");
        }

        if (PatternValues % 32 != 0)
        {
            return "a pattern is not whole blocks of 32 values";
        }

        var factors = Scales.Concat(Mins).ToArray();
        if (factors.Any(f => f.Number.Width != 1))
        {
            return "a factor is a vector of numbers";
        }

        int chunk = factors.Length == 0 ? 32 : Math.Min(32, factors.Min(f => f.Values));
        if (chunk is not (16 or 32) || factors.Any(f => f.Values % chunk != 0))
        {
            return string.Create(CultureInfo.InvariantCulture, $"its factors' values ({string.Join(", ", factors.Select(f => f.Values))}) are not whole chunks of 16 or 32");
        }

        int digits = ProductPrecision.Terms(d, XForm.Int8Blocks);
        if (digits is < 1 or > 2)
        {
            return "x's int8 digits that pass the type's gate are more than two";
        }

        (DigitsChunk, XDigits, DigitsAdd) = (chunk, digits, add);
        return null;
    }

    /// <summary>The type's tables (every table read: a code's numbers, a factor's), in one buffer a device holds.</summary>
    public float[] Tables { get; }

    // The fewest units a pattern takes: 32 values where units of fewer divide 32, else one unit.
    private static int SmallestPattern(int values) => values < 32 && 32 % values == 0 ? 32 / values : 1;

    // The fewest units a plan of fewer units a pattern takes (For): where units of fewer than 32 values divide 32, the
    // fewest whose bytes are whole words (a row of them whole words, as the description's own patterns are), else one unit.
    private static int FewestPattern(int values, int bytes) =>
        values < 32 && 32 % values == 0 ? Math.Min(SmallestPattern(values), bytes % 4 == 0 ? 1 : bytes % 2 == 0 ? 2 : 4) : 1;

    // Units a pattern takes (see Pattern).
    private static int PatternOf(int values, int bytes)
    {
        int first = SmallestPattern(values), pattern = first;
        while (pattern * bytes % 4 != 0 && pattern < 4 * first && 2L * pattern * values <= MostUnitValues)
        {
            pattern *= 2;
        }

        return pattern * bytes % 4 == 0 ? pattern : first;
    }

    // Compiles the description; the reason it is not read, or null.
    private string? Compile(TypeDescription d, List<float> tables)
    {
        if (!d.Valid)
        {
            return "the description does not hold together";
        }

        if (d.Code.Bits > 32)
        {
            return string.Create(CultureInfo.InvariantCulture, $"a code of {d.Code.Bits} bits (at most 32 are read)");
        }

        if ((long)Pattern * d.UnitValues > MostUnitValues)
        {
            return CompilePeriodic(d, tables);
        }

        if (Reading(d.Code, d.CodeOffset, tables) is not { } code)
        {
            return string.Create(CultureInfo.InvariantCulture, $"its code ({d.Code.Kind}, {d.Code.Bits} bits) is not a number a kernel reads");
        }

        Code = code;
        int width = d.Code.Width;
        var lows = new int[d.Planes.Count];
        for (int p = 1; p < lows.Length; p++)
        {
            lows[p] = lows[p - 1] + d.Planes[p - 1].Bits;
        }

        var fields = new HipField[Pattern * d.UnitValues][];
        for (int pv = 0; pv < fields.Length; pv++)
        {
            int v = pv % d.UnitValues, block = pv / d.UnitValues * d.UnitBytes + d.BlockStart(v), entry = v % d.Values / width;
            fields[pv] = new HipField[d.Planes.Count];
            for (int p = 0; p < d.Planes.Count; p++)
            {
                var plane = d.Planes[p];
                var (at, shift) = plane.Place(entry);
                fields[pv][p] = plane.Radix != 0
                    ? new HipField(block + at, 0, plane.Bits, lows[p], plane.Radix, shift)
                    : new HipField(block + at, shift, plane.Bits, lows[p]);
                if (plane.Radix == 0 && plane.Bits > 32)
                {
                    return string.Create(CultureInfo.InvariantCulture, $"a code field of {plane.Bits} bits");
                }
            }
        }

        Fields = fields;
        var scales = new HipFactor[d.Scales?.Count ?? 0];
        for (int f = 0; f < scales.Length; f++)
        {
            if (Factor(d, Pattern, d.Scales![f], tables, out var made) is { } why)
            {
                return why;
            }

            scales[f] = made!;
        }

        var mins = new HipFactor[d.Mins?.Count ?? 0];
        for (int f = 0; f < mins.Length; f++)
        {
            if (Factor(d, Pattern, d.Mins![f], tables, out var made) is { } why)
            {
                return why;
            }

            mins[f] = made!;
        }

        (Scales, Mins, MinsAdded) = (scales, mins, d.MinsAdded);
        return null;
    }

    // A unit too long to decode at once, read in patterns of PeriodValues values: its planes' fields a stride apart from one
    // pattern to the next (the same shifts), its factors the whole unit's (one number a unit, read from the unit's first
    // byte); the reason it is not read so, or null.
    private string? CompilePeriodic(TypeDescription d, List<float> tables)
    {
        const int S = PeriodValues;
        string many = string.Create(CultureInfo.InvariantCulture, $"a unit of {d.UnitValues} values");
        if (d.UnitValues % S != 0 || d.Code.Width != 1 || (d.Scales ?? []).Concat(d.Mins ?? []).Any(f => f.Values != d.UnitValues || f.Type.Width != 1 || f.Type.Bits > 32))
        {
            return many + " whose fields or factors do not repeat a pattern at a time";
        }

        if (Reading(d.Code, d.CodeOffset, tables) is not { } code)
        {
            return string.Create(CultureInfo.InvariantCulture, $"its code ({d.Code.Kind}, {d.Code.Bits} bits) is not a number a kernel reads");
        }

        (int Byte, int Shift) Place(CodePlane plane, int v)
        {
            var (at, shift) = plane.Place(v % d.Values);
            return (d.BlockStart(v) + at, shift);
        }

        int stride = -1;
        foreach (var plane in d.Planes)
        {
            if (plane.Radix != 0 || plane.Bits > 32)
            {
                return many + " of digits or of wide fields";
            }

            for (int v = 0; v + S < d.UnitValues; v++)
            {
                var (now, next) = (Place(plane, v), Place(plane, v + S));
                stride = stride < 0 ? next.Byte - now.Byte : stride;
                if (next.Shift != now.Shift || next.Byte - now.Byte != stride)
                {
                    return many + " whose fields do not repeat a pattern at a time";
                }
            }
        }

        if (stride <= 0 || stride % 4 != 0 || d.UnitBytes % 4 != 0)
        {
            return many + " whose patterns or rows are not whole words";
        }

        var lows = new int[d.Planes.Count];
        for (int p = 1; p < lows.Length; p++)
        {
            lows[p] = lows[p - 1] + d.Planes[p - 1].Bits;
        }

        var fields = new HipField[S][];
        for (int v = 0; v < S; v++)
        {
            fields[v] = new HipField[d.Planes.Count];
            for (int p = 0; p < d.Planes.Count; p++)
            {
                var (at, shift) = Place(d.Planes[p], v);
                fields[v][p] = new HipField(at, shift, d.Planes[p].Bits, lows[p]);
            }
        }

        HipFactor[] Factors(IReadOnlyList<BlockScale>? list, out string? why)
        {
            why = null;
            var made = new HipFactor[list?.Count ?? 0];
            for (int f = 0; f < made.Length && why is null; f++)
            {
                why = Factor(d, 1, list![f], tables, out var factor);
                if (factor is not null)
                {
                    made[f] = factor with { Values = S, Chunks = [factor.Chunks[0]], Fixed = true };
                }
            }

            return made;
        }

        var scales = Factors(d.Scales, out string? scaleWhy);
        var mins = Factors(d.Mins, out string? minWhy);
        if ((scaleWhy ?? minWhy) is { } reason)
        {
            return reason;
        }

        (Code, Fields, Scales, Mins, MinsAdded) = (code, fields, scales, mins, d.MinsAdded);
        (PatternValues, PatternBytes, Periodic) = (S, stride, true);
        return null;
    }

    // A scale or a minimum compiled: each chunk's pieces from the pattern's first byte (`pattern` units); the reason it is
    // not read, or null.
    private static string? Factor(TypeDescription d, int pattern, BlockScale s, List<float> tables, out HipFactor? made)
    {
        made = null;
        if (s.Type.Bits > 32)
        {
            return string.Create(CultureInfo.InvariantCulture, $"a factor of {s.Type.Bits} bits (at most 32 are read)");
        }

        if (Reading(s.Type, s.Bias, tables) is not { } number)
        {
            return string.Create(CultureInfo.InvariantCulture, $"a factor ({s.Type.Kind}, {s.Type.Bits} bits) is not a number a kernel reads");
        }

        int chunks = d.UnitValues / s.Values;
        var pieces = new HipField[pattern * chunks][];
        for (int pj = 0; pj < pieces.Length; pj++)
        {
            int j = pj % chunks, v = j * s.Values, start = pj / chunks * d.UnitBytes + d.ScaleBase(s, v), index = d.ScaleIndex(s, v);
            if (s.Pieces is { } listed)
            {
                var own = listed[index];
                pieces[pj] = new HipField[own.Count];
                int low = 0;
                for (int i = 0; i < own.Count; i++)
                {
                    pieces[pj][i] = new HipField(start + own[i].Offset, own[i].Shift, own[i].Bits, low);
                    low += own[i].Bits;
                }
            }
            else
            {
                long bit = 8L * (start + s.Offset) + (long)index * s.Type.Bits;
                pieces[pj] = [new HipField((int)(bit >> 3), (int)(bit & 7), s.Type.Bits, 0)];
            }
        }

        made = new HipFactor(number, s.Values, pieces);
        return null;
    }

    // How a number of type `t` reads (`add` added: the code offset or the bias), its table appended to `tables`; null where
    // no kernel reads it.
    private static HipNumber? Reading(NumberType t, double add, List<float> tables)
    {
        if (t.Width == 1 && t.Kind == NumberKind.Integer && t.Bits <= 32)
        {
            return new HipNumber(t.Signed ? HipRead.Signed : HipRead.Unsigned, t.Bits, 1, -1, (float)add);
        }

        bool ieee = t.Width == 1 && t.Kind == NumberKind.Float && t.Signed && t.Subnormals && t.Specials == FloatSpecials.Ieee;
        if (ieee && t is { Exponent: 5, Mantissa: 10, ExponentBias: 15 })
        {
            return new HipNumber(HipRead.Half, 16, 1, -1, (float)add);
        }

        if (ieee && t is { Exponent: 8, ExponentBias: 127 } && t.Mantissa <= 23 && t.Bits == 1 + 8 + t.Mantissa)
        {
            return new HipNumber(t.Bits == 32 ? HipRead.Float32 : HipRead.High, t.Bits, 1, -1, (float)add);
        }

        if (t.Bits > 16)
        {
            return null;
        }

        int at = tables.Count;
        for (int code = 0; code < 1 << t.Bits; code++)
        {
            for (int within = 0; within < t.Width; within++)
            {
                double value = t.Value((ulong)code, within);
                tables.Add((float)(add == 0 ? value : value + add));                // −0 kept (−0 + 0 is +0), as the type reads it
            }
        }

        return new HipNumber(HipRead.Table, t.Bits, t.Width, at, 0f);
    }
}
