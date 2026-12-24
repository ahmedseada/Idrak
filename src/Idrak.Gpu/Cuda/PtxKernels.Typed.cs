// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The few-row variants' rows (the described lane's few-row kernels and the grouped products take them) and the registers'
// names the kernels' generators write.
internal static partial class PtxKernels
{
    /// <summary>The row counts the few-row variants are compiled for (the fewest that hold m runs).</summary>
    internal static ReadOnlySpan<int> TypedGemvRows => [1, 2, 4, 8];

    // A numbered register's name ("%v3"), formatted alike on every machine.
    private static string R(string prefix, int number) => string.Create(CultureInfo.InvariantCulture, $"{prefix}{number}");

    /// <summary>
    /// The split sums' module: split_sum_parts, y[e] = part[0, e] + part[1, e] + ... in split order (a product's k splits,
    /// [splits, count], added once); and split_add_parts, y[e] = y[e] · beta + (part[0, e] + part[1, e] + ...), the splits
    /// added in order and then to what y holds once, as an unsplit product with beta adds its sum (fma.rn).
    /// </summary>
    internal static (string Name, string Source) SplitSum(PtxHeader header) => ("split_sum_parts", $".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n" + $$"""
        .visible .entry split_sum_parts(
            .param .u64 p_part, .param .u64 p_y, .param .u32 p_count, .param .u32 p_splits
        )
        .maxntid 256, 1, 1
        {{EntryOpen()}}
            .reg .pred %p<4>;
            .reg .b32 %r<8>;
            .reg .f32 %f<4>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [p_part];
            ld.param.u64 %rd2, [p_y];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            ld.param.u32 %r1, [p_count];
            ld.param.u32 %r2, [p_splits];
            mov.u32 %r3, %ctaid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.u32 %r3, %r3, 256, %r4;
            setp.ge.u32 %p0, %r3, %r1;
            @%p0 bra DONE;
            mul.wide.u32 %rd3, %r3, 4;
            add.u64 %rd4, %rd3, %rd1;
            mul.wide.u32 %rd5, %r1, 4;
            ld.global.f32 %f1, [%rd4];
            mov.u32 %r5, 1;
        SPLIT:
            setp.ge.u32 %p1, %r5, %r2;
            @%p1 bra STORE;
            add.u64 %rd4, %rd4, %rd5;
            ld.global.f32 %f2, [%rd4];
            add.rn.f32 %f1, %f1, %f2;
            add.u32 %r5, %r5, 1;
            bra SPLIT;
        STORE:
            add.u64 %rd6, %rd3, %rd2;
            st.global.f32 [%rd6], %f1;
        DONE:
            ret;
        }

        .visible .entry split_add_parts(
            .param .u64 p_part, .param .u64 p_y, .param .u32 p_count, .param .u32 p_splits, .param .f32 p_beta
        )
        .maxntid 256, 1, 1
        {{EntryOpen()}}
            .reg .pred %p<4>;
            .reg .b32 %r<8>;
            .reg .f32 %f<6>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [p_part];
            ld.param.u64 %rd2, [p_y];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            ld.param.u32 %r1, [p_count];
            ld.param.u32 %r2, [p_splits];
            ld.param.f32 %f4, [p_beta];
            mov.u32 %r3, %ctaid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.u32 %r3, %r3, 256, %r4;
            setp.ge.u32 %p0, %r3, %r1;
            @%p0 bra DONE;
            mul.wide.u32 %rd3, %r3, 4;
            add.u64 %rd4, %rd3, %rd1;
            mul.wide.u32 %rd5, %r1, 4;
            ld.global.f32 %f1, [%rd4];
            mov.u32 %r5, 1;
        SPLIT:
            setp.ge.u32 %p1, %r5, %r2;
            @%p1 bra STORE;
            add.u64 %rd4, %rd4, %rd5;
            ld.global.f32 %f2, [%rd4];
            add.rn.f32 %f1, %f1, %f2;
            add.u32 %r5, %r5, 1;
            bra SPLIT;
        STORE:
            add.u64 %rd6, %rd3, %rd2;
            ld.global.f32 %f3, [%rd6];
            fma.rn.f32 %f1, %f3, %f4, %f1;
            st.global.f32 [%rd6], %f1;
        DONE:
            ret;
        }

        """);
}

/// <summary>
/// How CUDA's described lane reads a type: its <see cref="TypeDescription"/> (the description the CPU's described lane
/// reads, <see cref="TypeDescription"/>), compiled once into what the generated kernels decode, never the type's
/// name. A row's values are read a pattern block at a time (<see cref="PatternValues"/>: whole blocks, a multiple of 16
/// values); in each step of 16 values thread t of a group of four (t = 0 .. 3) reads values 2t, 2t + 1, 2t + 8 and 2t + 9
/// (the k positions of an mma.sync m16n8k16 fragment, so the tensor-core product reads x as stored and the rows product
/// reads x in pairs): each value's code from its planes' fields at thread 0's byte and bit plus the thread's own offset
/// of the plane (<see cref="DeltaBytes"/>, <see cref="DeltaShifts"/>), its scales and minimums (one group, the same for
/// the four threads) from their bits. Every value is (number + CodeOffset) · the scales' product ∓ the minimums', its
/// number by its kind (an integer, a float by its bits, a table's entry); a 64-bit code (or an integer of more than 24
/// bits) in float64, never narrowed. Null, with the reason, where the description does not read so.
/// </summary>
internal sealed partial class DescribedPlan
{
    /// <summary>The type's CUDA plan holding this plan (<see cref="CudaTypePlan"/>): its key number and what each device keeps of it; set once, by it.</summary>
    internal CudaTypePlan? Owner { get; set; }

    /// <summary>How a code's or a factor's bits become a number in the kernels.</summary>
    internal enum Read : byte
    {
        /// <summary>A signed integer of at most 24 bits (exact in float32).</summary>
        Signed,

        /// <summary>An unsigned integer of at most 24 bits.</summary>
        Unsigned,

        /// <summary>A float of 8 exponent bits, IEEE's: its bits are float32's high bits (bfloat16).</summary>
        High,

        /// <summary>IEEE 754's binary16 (float16).</summary>
        Half,

        /// <summary>A code through a table of its numbers (at most 8 bits: held in its narrowest exact form, CodeHeld; 9 to 16: the module's global array).</summary>
        Table,

        /// <summary>float32 as stored.</summary>
        Float32,

        /// <summary>A signed integer of 25 to 32 bits, in float64.</summary>
        WideSigned,

        /// <summary>An unsigned integer of 25 to 32 bits, in float64.</summary>
        WideUnsigned,

        /// <summary>A signed 64-bit integer, in float64.</summary>
        Long,

        /// <summary>An unsigned 64-bit integer, in float64.</summary>
        ULong,

        /// <summary>IEEE 754's binary64 (float64) as stored.</summary>
        Double,
    }

    /// <summary>A field of a value's code: plane <paramref name="Plane"/>'s <paramref name="Bits"/> bits at thread 0's byte (from the pattern block's first) and bit, landing at the code's bit <paramref name="Low"/>.</summary>
    internal readonly record struct Field(int Plane, int Byte, int Shift, int Bits, int Low);

    /// <summary>A piece of a factor's bits: <paramref name="Bits"/> bits at bit <paramref name="Shift"/> of byte <paramref name="Byte"/> (from the pattern block's first), landing at bit <paramref name="Low"/>.</summary>
    internal readonly record struct Piece(int Byte, int Shift, int Bits, int Low);

    /// <summary>A value a thread reads in a step: its code's fields and its factors' group.</summary>
    /// <param name="Fields">The code's fields (a codebook's: its entry's index's).</param>
    /// <param name="Group">The factors' group.</param>
    /// <param name="Within">Thread 0's value's place in its codebook entry (0: not a codebook), and in each factor's vector (<paramref name="FactorWithin"/>[q]).</param>
    /// <param name="FactorWithin">Each factor's place of thread 0's value in its vector (0 for a factor of one number).</param>
    internal sealed record Slot(Field[] Fields, int Group, int Within = 0, int[]? FactorWithin = null);

    /// <summary>
    /// A scale or minimum of the description: how its bits read, its table (a <see cref="Read.Table"/>; a vector factor's
    /// every entry's values), its bits, whether a signed integer, its bias, whether a minimum, its width (values an entry
    /// gives: more than 1, a vector factor, its value read for each value apart from the group's product), and its table
    /// as the kernels hold it (<see cref="HeldTable"/>: its narrowest exact form).
    /// </summary>
    internal sealed record Factor(Read Read, double[]? Table, int Bits, bool Signed, double Bias, bool Min, int Width = 1, HeldTable? Held = null);

    /// <summary>Each thread's offset of its values' place in their codebook entry from thread 0's ([t]); and of each factor's ([q][t]).</summary>
    public int[] WithinDeltas { get; private set; } = new int[4];

    /// <inheritdoc cref="WithinDeltas"/>
    public int[][] FactorWithinDeltas { get; private set; } = [];

    /// <summary>The k positions of a step a thread reads, after its own 2t: the mma fragment's.</summary>
    internal static readonly int[] Columns = [0, 1, 8, 9];

    private DescribedPlan(TypeDescription description, string code, Read read, double[]? table, int patternValues, int patternBytes, int[][] deltaBytes,
        int[][] deltaShifts, Slot[] slots, Piece[][][] groups, Factor[] factors)
    {
        (Description, Code, CodeRead, CodeTable, PatternValues, PatternBytes, DeltaBytes, DeltaShifts, Slots, Groups, Factors) =
            (description, code, read, table, patternValues, patternBytes, deltaBytes, deltaShifts, slots, groups, factors);
        Wide = read is Read.WideSigned or Read.WideUnsigned or Read.Long or Read.ULong or Read.Double;
        Gate = ProductPrecision.Gate(description);
        Int8Gate = ProductPrecision.Gate(description, XForm.Int8Blocks);
        IntegerBytes = description is { Values: 1, Code.Kind: NumberKind.Integer, CodeOffset: 0, Planes: [{ Offset: 0, Group: 1, Places: null, Radix: 0 } plane] } && (description.Scales?.Count ?? 0) == 0
            && (description.Mins?.Count ?? 0) == 0 && plane.Bits == description.Code.Bits && plane.Bits % 8 == 0 && plane.Bits <= 64 && description.Bytes == plane.Bits / 8
            ? plane.Bits / 8 : 0;
    }

    /// <summary>
    /// The bytes of a whole-byte integer code (a value a block, one plane, no factors: int8, int16, int32, int64), else 0:
    /// such codes also multiply by their byte planes exactly in int8 tensor cores (x rounded to int8 a block of 32 values),
    /// the top plane two's complement where the code is signed, the planes weighted 2^(8p).
    /// </summary>
    public int IntegerBytes { get; }

    /// <summary>The description read.</summary>
    public TypeDescription Description { get; }

    /// <summary>
    /// The most relative error a lane's rounding of x may add to the type's products for every form but int8 digits
    /// (<see cref="ProductPrecision.Gate(TypeDescription)"/>, from the description, under the shares when the plan was made).
    /// </summary>
    public double Gate { get; }

    /// <summary>The gate of x's int8 digits (<see cref="ProductPrecision.Gate(TypeDescription, XForm)"/>: an integer block type's own share), under the shares when the plan was made.</summary>
    public double Int8Gate { get; }

    /// <summary>Whether a lane taking x as <paramref name="rounding"/> passes the type's gate for that form, as the plan was made (its digits and lanes the shares' then).</summary>
    public bool Admits(XRounding rounding) => ProductPrecision.XError(rounding) <= (rounding.Form == XForm.Int8Blocks ? Int8Gate : Gate);

    /// <summary>The description as a kernel's name part: a stable hash of its canonical text (the same description, the same kernels).</summary>
    public string Code { get; }

    /// <summary>How a value's code becomes a number.</summary>
    public Read CodeRead { get; }

    /// <summary>The numbers of a <see cref="Read.Table"/> code, or null.</summary>
    public double[]? CodeTable { get; }

    /// <summary>Whether the values multiply in float64 (a 64-bit code, an integer of more than 24 bits): never narrowed to float32.</summary>
    public bool Wide { get; }

    /// <summary>Values a pattern block holds: whole blocks, a multiple of 16.</summary>
    public int PatternValues { get; }

    /// <summary>Bytes a pattern block takes.</summary>
    public int PatternBytes { get; }

    /// <summary>Steps of 16 values a pattern block holds.</summary>
    public int Steps => PatternValues / 16;

    /// <summary>Each plane's byte offset of thread t's fields from thread 0's ([plane][t]).</summary>
    public int[][] DeltaBytes { get; }

    /// <summary>Each plane's bit offset of thread t's fields from thread 0's, within the bytes ([plane][t]).</summary>
    public int[][] DeltaShifts { get; }

    /// <summary>The values a thread reads: step s's at s · 4 + i, i for its 2t + <see cref="Columns"/>[i].</summary>
    public Slot[] Slots { get; }

    /// <summary>Each factor group's pieces: [group][factor][piece].</summary>
    public Piece[][][] Groups { get; }

    /// <summary>The description's scales, then its minimums.</summary>
    public Factor[] Factors { get; }

    /// <summary>The largest bit offset of a plane's fields over the four threads.</summary>
    public int MaxDeltaShift(int plane) => DeltaShifts[plane].Max();

    /// <summary>The largest power of two (at most 16) dividing every thread's byte offset of a plane.</summary>
    public int DeltaAlign(int plane)
    {
        int align = 16;
        foreach (int d in DeltaBytes[plane])
        {
            while (align > 1 && d % align != 0)
            {
                align /= 2;
            }
        }

        return align;
    }

    /// <summary>The plan of <paramref name="d"/>, or null with <paramref name="reason"/> where its values do not read so.</summary>
    public static DescribedPlan? Of(TypeDescription d, out string? reason)
    {
        reason = null;
        if (!d.Valid)
        {
            reason = "the description does not hold together";
            return null;
        }

        // A plane of a radix's digits (CodePlane.Radix: each code a digit of its byte read as a fraction) is read only by the
        // integer lanes over narrow codes, a byte's digits at once through its table (Narrow: NarrowRadix); its fields'
        // places need follow no offset a thread (the rows lanes' reading), so the plan has no rows lanes (RowsReason).
        bool digits = d.Planes.Any(p => p.Radix != 0);
        if (digits && (d.Planes.Count != 1 || d.Code.Width != 1 || d.Planes[0].Digits is < 1 or > 8))
        {
            reason = "a plane of a radix's digits beside other planes, in a codebook, or of more than 8 digits a byte has no reading here";
            return null;
        }

        if (ReadOf(d.Code, out var table) is not { } read)
        {
            reason = $"a code of {d.Code.Bits} bits read as {d.Code.Kind} has no reading here (a float of 9 to 63 bits other than float16, bfloat16 and float32, a table of more than 8 bits)";
            return null;
        }

        if (d.Code.Bits > 32 && !(d.Planes.Count == 1 && d.Code.Bits == 64))
        {
            reason = "a code of more than 32 bits in more than one plane";
            return null;
        }

        var factors = new List<Factor>();
        foreach (var (scale, min) in (d.Scales ?? []).Select(s => (s, false)).Concat((d.Mins ?? []).Select(s => (s, true))))
        {
            var factorRead = ReadOf(scale.Type, out var factorTable);
            if (factorRead is not (Read.Signed or Read.Unsigned or Read.High or Read.Half or Read.Table or Read.Float32))
            {
                reason = $"a scale of {scale.Type.Bits} bits read as {scale.Type.Kind} has no float32 reading here";
                return null;
            }

            factors.Add(new Factor(factorRead.Value, factorTable, scale.Type.Bits, scale.Type.Kind == NumberKind.Integer && scale.Type.Signed, scale.Bias, min, scale.Type.Width,
                factorTable is null ? null : HeldTable.Of(scale.Type, factorTable)));
        }

        if (factors.Any(f => f.Width > 1 && f.Min))
        {
            reason = "a minimum of a vector of factors (a codebook minimum) has no reading here";
            return null;
        }

        int patternValues = d.UnitValues / Gcd(d.UnitValues, 16) * 16;
        long patternBytes = (long)(patternValues / d.UnitValues) * d.UnitBytes;
        if (patternValues > 1024 || patternBytes > 2048)
        {
            reason = $"a pattern block of {patternValues} values takes {patternBytes} bytes (at most 1024 values in 2048 bytes)";
            return null;
        }

        int planes = d.Planes.Count, steps = patternValues / 16;
        var deltaBytes = new int[planes][];
        var deltaShifts = new int[planes][];
        for (int p = 0; p < planes; p++)
        {
            (deltaBytes[p], deltaShifts[p]) = (new int[4], new int[4]);
        }

        var slots = new Slot[steps * 4];
        var groups = new List<Piece[][]>();
        // A codebook's values: each entry's index's fields (entry v / Width), the value's place in its entry (v mod Width) and
        // in each vector factor's (v mod its Values), each thread's place a fixed offset from thread 0's.
        var scalesAll = (d.Scales ?? []).Concat(d.Mins ?? []).ToList();
        int width = d.Code.Width;
        var withinDeltas = new int[4];
        var factorWithinDeltas = scalesAll.Select(_ => new int[4]).ToArray();
        for (int s = 0; s < steps; s++)
        {
            for (int i = 0; i < 4; i++)
            {
                Field[] fields = [];
                string key = "";
                int within0 = 0;
                int[] factorWithin0 = new int[scalesAll.Count];
                for (int t = 0; t < 4; t++)
                {
                    int u = 16 * s + 2 * t + Columns[i], v = u % d.Values;
                    var own = new Field[planes];
                    int low = 0;
                    for (int p = 0; p < planes; p++)
                    {
                        var plane = d.Planes[p];
                        var (at, shift) = plane.Place(v / width);
                        own[p] = new Field(p, u / d.UnitValues * d.UnitBytes + d.BlockStart(u) + at, shift, plane.Bits, low);
                        low += plane.Bits;
                    }

                    int within = v % width;
                    var factorWithin = scalesAll.Select(f => v % f.Values % f.Type.Width).ToArray();
                    if (t == 0)
                    {
                        (within0, factorWithin0) = (within, factorWithin);
                    }
                    else if (s == 0 && i == 0)
                    {
                        withinDeltas[t] = within - within0;
                        for (int q = 0; q < scalesAll.Count; q++)
                        {
                            factorWithinDeltas[q][t] = factorWithin[q] - factorWithin0[q];
                        }
                    }
                    else if (within - within0 != withinDeltas[t] || Enumerable.Range(0, scalesAll.Count).Any(q => factorWithin[q] - factorWithin0[q] != factorWithinDeltas[q][t]))
                    {
                        reason = $"a value's place in its codebook entry does not follow one offset a thread (step {s}, value {Columns[i]}, thread {t})";
                        return null;
                    }

                    var ownPieces = FactorPieces(d, u);
                    string ownKey = GroupKey(ownPieces);
                    if (t == 0)
                    {
                        (fields, key) = (own, ownKey);
                        continue;
                    }

                    if (ownKey != key)
                    {
                        reason = "a scale or minimum differs between the four threads' values of a step (a block of fewer than 16 values with factors)";
                        return null;
                    }

                    for (int p = 0; p < planes && !digits; p++)
                    {
                        int db = own[p].Byte - fields[p].Byte, ds = own[p].Shift - fields[p].Shift;
                        if (s == 0 && i == 0)
                        {
                            (deltaBytes[p][t], deltaShifts[p][t]) = (db, ds);
                        }
                        else if (deltaBytes[p][t] != db || deltaShifts[p][t] != ds)
                        {
                            reason = $"plane {p}'s fields do not follow one offset a thread (step {s}, value {Columns[i]}, thread {t})";
                            return null;
                        }
                    }
                }

                slots[s * 4 + i] = new Slot(fields, -1, within0, factorWithin0);                     // its group below
            }
        }

        var valueGroups = FactorGroups(d, patternValues, steps, groups);
        for (int s = 0; s < steps; s++)
        {
            for (int i = 0; i < 4; i++)
            {
                slots[s * 4 + i] = slots[s * 4 + i] with { Group = valueGroups[16 * s + Columns[i]] };
            }
        }

        var plan = new DescribedPlan(d, Canonical(d), read, table, patternValues, (int)patternBytes, deltaBytes, deltaShifts, slots, [.. groups], [.. factors]);
        (plan.WithinDeltas, plan.FactorWithinDeltas) = (withinDeltas, factorWithinDeltas);
        plan.MakeBook();
        plan.MakeHeld();
        plan.MakeExact();
        plan.MakePermute();
        plan.NarrowReason = plan.Narrow(valueGroups);
        plan.Float4Reason = plan.Float4();
        if (digits)
        {
            plan.RowsReason = "a plane of a radix's digits is read only by the integer lanes over narrow codes (a byte's digits at once through its table)";
            if (plan.NarrowReason is { } narrow)
            {
                reason = $"a plane of a radix's digits, and the integer lane does not read it: {narrow}";
                return null;
            }
        }

        return plan;
    }

    /// <summary>
    /// Why the rows lanes (the rows products, their fused and grouped forms, the lookup, the float tensor cores) do not read
    /// the plan, or null where they do: a plane of digits is read only by the integer lanes over narrow codes.
    /// </summary>
    public string? RowsReason { get; private set; }

    // A value's factor pieces as a key (the groups' identity).
    // Each of the `values` values' factor group (its scales' and minimums' pieces, GroupKey), the groups numbered in the
    // order the slots first read them (slot s · 4 + i: its first thread's value 16s + Columns[i]) and their pieces added
    // to `groups` in that order; −1 for a value whose group no slot reads. Values of equal keys lie side by side once
    // sorted (each run a class), so nothing is looked up.
    private static int[] FactorGroups(TypeDescription d, int values, int steps, List<Piece[][]> groups)
    {
        var keys = new string[values];
        var order = new int[values];
        for (int u = 0; u < values; u++)
        {
            (keys[u], order[u]) = (GroupKey(FactorPieces(d, u)), u);
        }

        Array.Sort(order, (a, b) => string.CompareOrdinal(keys[a], keys[b]) is int c and not 0 ? c : a.CompareTo(b));
        var classOf = new int[values];
        int classes = 0;
        for (int i = 0; i < values; i++)
        {
            classOf[order[i]] = i > 0 && keys[order[i]] == keys[order[i - 1]] ? classOf[order[i - 1]] : classes++;
        }

        var idOf = new int[classes];
        Array.Fill(idOf, -1);
        for (int s = 0; s < steps; s++)
        {
            for (int i = 0; i < 4; i++)
            {
                int u = 16 * s + Columns[i];
                if (idOf[classOf[u]] < 0)
                {
                    idOf[classOf[u]] = groups.Count;
                    groups.Add(FactorPieces(d, u));
                }
            }
        }

        var valueGroups = new int[values];
        for (int u = 0; u < values; u++)
        {
            valueGroups[u] = idOf[classOf[u]];
        }

        return valueGroups;
    }

    private static string GroupKey(Piece[][] pieces) => string.Join(";", pieces.Select(f => string.Join(",", f.Select(x => x.ToString()))));

    /// <summary>
    /// The chunk the integer lane over narrow codes takes (32 or 16 values: one scale and minimum each), or 0 where it does
    /// not read the plan (NarrowReason says why): codes of at most 8 bits whose numbers times 2^NarrowShift are whole and
    /// within int8, made int8 in registers (NarrowFlip, NarrowOffset, or through NarrowTable) and fed to int8 tensor cores
    /// with x rounded to int8 a block of 32 values, the factors applied a chunk at a time.
    /// </summary>
    public int NarrowChunk { get; private set; }

    /// <summary>Why the integer lane over narrow codes does not read the plan, or null.</summary>
    public string? NarrowReason { get; private set; }

    /// <summary>
    /// The int8 digits the integer lane over narrow codes carries x in (x / s = d₁ + d₂ / 254 + …, s a block of 32's largest
    /// magnitude / 127): the fewest whose rounding passes the type's gate (ProductPrecision.Terms, from the description).
    /// </summary>
    public int XDigits { get; private set; }

    /// <summary>
    /// Whether the integer lane's codes are a codebook's indices (entries of whole fours of int8s at a power of two,
    /// BookBytes): a thread's four values one word of its entry in the module's global array.
    /// </summary>
    public bool NarrowBook { get; private set; }

    /// <summary>Each thread's offset of its four values' place in their codebook entry from thread 0's (NarrowBook).</summary>
    public int[] NarrowWithinDeltas { get; private set; } = new int[4];

    /// <summary>The power of two that makes the codes' numbers whole: each int8 is number · 2^NarrowShift.</summary>
    public int NarrowShift { get; private set; }

    /// <summary>A code's int8 is (code XOR NarrowFlip) + NarrowOffset, where NarrowTable is null.</summary>
    public int NarrowFlip { get; private set; }

    /// <summary>Added to a code (after NarrowFlip) to make its int8.</summary>
    public int NarrowOffset { get; private set; }

    /// <summary>Each code's int8, where it is not (code XOR flip) + offset; else null.</summary>
    public sbyte[]? NarrowTable { get; private set; }

    /// <summary>
    /// Per step of 32 values of a pattern block, thread 0's fields of the 8 values a thread gives an int8 tensor-core
    /// fragment (values 4t + 0 .. 3 and 16 + 4t + 0 .. 3 for thread t), by plane.
    /// </summary>
    public Field[][][] NarrowFields { get; private set; } = [];

    /// <summary>Each plane's byte and bit offset of thread t's fields from thread 0's in the integer lane ([plane][t]).</summary>
    public int[][] NarrowDeltaBytes { get; private set; } = [];

    /// <inheritdoc cref="NarrowDeltaBytes"/>
    public int[][] NarrowDeltaShifts { get; private set; } = [];

    /// <summary>Per step of 32 values, each chunk's factor group (one for a chunk of 32, the two halves' for 16).</summary>
    public int[][] NarrowGroups { get; private set; } = [];

    /// <summary>
    /// The integer lane's codes read wide (RowsForm.Wide): per step of 32 values, thread 0's fields of the 8 contiguous
    /// values a thread takes (values 8t + 0 .. 7 for thread t), by plane; each plane's byte and bit offset of thread t's
    /// fields from thread 0's in WideDeltaBytes and WideDeltaShifts. Empty where the codes have no wide reading (WideReason).
    /// </summary>
    public Field[][][] WideFields { get; private set; } = [];

    /// <inheritdoc cref="WideFields"/>
    public int[][] WideDeltaBytes { get; private set; } = [];

    /// <inheritdoc cref="WideFields"/>
    public int[][] WideDeltaShifts { get; private set; } = [];

    // Why the integer lane's codes have no wide reading, where they have the narrow one.
    private string? _wideReason = "the integer lane does not read the plan";

    /// <summary>
    /// Why the generation products over the integer lane's int8s read wide against x as it is (RowsForm.Wide: each thread's
    /// 8 contiguous values of a step, its codes in one load a plane where they lie in 8 bytes) do not read the plan, or null
    /// where they do: the words form's reading (<see cref="WordsReason"/>), its codes neither a codebook's entries nor a
    /// plane of digits, each plane's fields following one offset a thread.
    /// </summary>
    public string? WideReason => WordsReason is { } words ? words : NarrowBook ? "a codebook's entries are read four values a word" : _wideReason;

    /// <summary>The largest power of two (at most 16) dividing every thread's byte offset of a plane in the wide reading.</summary>
    public int WideDeltaAlign(int plane)
    {
        int align = 16;
        foreach (int d in WideDeltaBytes[plane])
        {
            while (align > 1 && d % align != 0)
            {
                align /= 2;
            }
        }

        return align;
    }

    // The integer lane's reading of the plan (NarrowChunk and the rest), or why it does not read it.
    private string? Narrow(int[] valueGroups)
    {
        var d = Description;
        int width = d.Code.Width;
        bool book = width > 1;
        if (book && (width % 4 != 0 || 32 % width != 0 || BookBytes is null || Factors.Any(f => f.Width > 1) || CodeRead != Read.Table))
        {
            return "a codebook whose entries are not whole fours of int8s at a power of two (32 values a whole number of entries), or vectors of factors, has no int8 reading here";
        }

        if (!book && d.HasCodebook)
        {
            return "vectors of factors (a codebook scale) have no int8 reading here";
        }

        if (Wide || !book && d.Code.Bits > 8 || PatternValues % 32 != 0 || CodeRead is not (Read.Signed or Read.Unsigned or Read.Table))
        {
            return "the codes are not of 8 bits or fewer read as integers or a table, or a pattern block is not whole steps of 32 values";
        }

        XDigits = ProductPrecision.Terms(d, XForm.Int8Blocks);
        if (XDigits == 0)
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"no count of int8 digits of x up to {ProductPrecision.MostTerms} passes the type's gate ({Int8Gate:E2})");
        }

        if (book)
        {
            // A codebook's entries are its int8s at BookShift already (BookBytes): a thread's four values are one word of an
            // entry, at the place its value 4t takes in it.
            (NarrowShift, NarrowFlip, NarrowOffset, NarrowTable, NarrowBook) = (BookShift, 0, 0, null, true);
            NarrowWithinDeltas = [0, 4 % width, 8 % width, 12 % width];
        }

        int count = book ? 1 : 1 << d.Code.Bits;
        // −0 kept, as the type reads it (−0 + 0 is +0); an int8 holds no −0, so the lane's bytes are the same either way.
        var numbers = book ? new[] { 0.0 } : Enumerable.Range(0, count).Select(c => d.CodeOffset == 0 ? d.Code.Value((ulong)c) : d.Code.Value((ulong)c) + d.CodeOffset).ToArray();
        int shift = book ? NarrowShift : -1;
        for (int s = 0; s <= 7 && shift < 0 && !book && numbers.All(double.IsFinite); s++)
        {
            if (numbers.All(v => Math.ScaleB(v, s) == Math.Round(Math.ScaleB(v, s)) && Math.ScaleB(v, s) is >= -128 and <= 127))
            {
                shift = s;
            }
        }

        if (shift < 0)
        {
            return "the codes' numbers are not whole multiples of a power of two within int8";
        }

        var bytes = numbers.Select(v => (int)Math.ScaleB(v, shift)).ToArray();
        NarrowShift = shift;
        (NarrowFlip, NarrowOffset, NarrowTable) = (0, 0, null);
        // A code whose bits are its int8 already (8-bit two's complement codes): no map. (A codebook's: its entries'.)
        bool found = book || Enumerable.Range(0, count).All(c => (byte)bytes[c] == c);
        foreach (int flip in new[] { 0, count / 2 })
        {
            int offset = bytes[flip];
            if (!found && Enumerable.Range(0, count).All(c => bytes[c] == (c ^ flip) + offset))
            {
                (NarrowFlip, NarrowOffset, found) = (flip, offset, true);
            }
        }

        if (!found)
        {
            NarrowTable = [.. bytes.Select(b => (sbyte)b)];
        }

        int planes = d.Planes.Count, steps = PatternValues / 32;
        var fields = new Field[steps][][];
        var deltaBytes = new int[planes][];
        var deltaShifts = new int[planes][];
        for (int p = 0; p < planes; p++)
        {
            (deltaBytes[p], deltaShifts[p]) = (new int[4], new int[4]);
        }

        Field[] FieldsOf(int u)
        {
            int v = u % d.Values, low = 0;
            var own = new Field[planes];
            for (int p = 0; p < planes; p++)
            {
                var (at, s) = d.Planes[p].Place(v / width);
                own[p] = new Field(p, u / d.UnitValues * d.UnitBytes + d.BlockStart(u) + at, s, d.Planes[p].Bits, low);
                low += d.Planes[p].Bits;
            }

            return own;
        }

        if (d.Planes[0].Radix != 0)
        {
            // A plane of digits: a byte's digits as int8s in one entry of NarrowRadix (digit i in byte i), and each word of a
            // thread's fragment four consecutive bytes' one digit (NarrowRadixWords), its first byte and digit any per thread.
            var plane = d.Planes[0];
            NarrowRadix = new ulong[256];
            for (int b = 0; b < 256; b++)
            {
                ulong entry = 0;
                for (int i = 0; i < plane.Digits; i++)
                {
                    entry |= (ulong)(byte)bytes[plane.Digit((byte)b, i)] << (8 * i);
                }

                NarrowRadix[b] = entry;
            }

            NarrowRadixWords = new (int[] Bytes, int[] Digits)[steps][];
            for (int s = 0; s < steps; s++)
            {
                fields[s] = new Field[8][];
                NarrowRadixWords[s] = new (int[], int[])[2];
                for (int h = 0; h < 2; h++)
                {
                    var (first, digit) = (new int[4], new int[4]);
                    for (int t = 0; t < 4; t++)
                    {
                        for (int i = 0; i < 4; i++)
                        {
                            var f = FieldsOf(32 * s + 16 * h + 4 * t + i)[0];
                            if (t == 0)
                            {
                                fields[s][4 * h + i] = [f];
                            }

                            if (i == 0)
                            {
                                (first[t], digit[t]) = (f.Byte, f.Shift);
                            }
                            else if (f.Byte != first[t] + i || f.Shift != digit[t])
                            {
                                return $"a word of the int8 fragments is not one digit of four consecutive bytes (step {s}, half {h}, thread {t})";
                            }
                        }
                    }

                    NarrowRadixWords[s][h] = (first, digit);
                }
            }

            // Each word's set of bytes at the byte of the pattern block its thread 0 starts at (its own first byte: the place is
            // the word's arithmetic, nothing searched): the words that read one set (TQ1_0: steps 0 - 4 bytes 0 - 31, a digit
            // each) start at one byte. Two words starting at one byte whose other threads read other bytes: not read here.
            NarrowRadixSets = new int[]?[PatternBytes];
            for (int s = 0; s < steps; s++)
            {
                for (int h = 0; h < 2; h++)
                {
                    var first = NarrowRadixWords[s][h].Bytes;
                    if (NarrowRadixSets[first[0]] is { } before && (before[1] != first[1] || before[2] != first[2] || before[3] != first[3]))
                    {
                        return $"two words of the int8 fragments start at byte {first[0]} and read other bytes in another thread (step {s}, half {h})";
                    }

                    NarrowRadixSets[first[0]] = first;
                }
            }

            (NarrowFlip, NarrowOffset, NarrowTable) = (0, 0, null);
        }
        else
        {
            string? fragments = NarrowFragments(fields, deltaBytes, deltaShifts, steps, planes, FieldsOf);
            if (fragments is not null)
            {
                return fragments;
            }

            // The wide reading (RowsForm.Wide): thread t's values 8t + 0 .. 7 of each step.
            var wideFields = new Field[steps][][];
            var (wideBytes, wideShifts) = (new int[planes][], new int[planes][]);
            for (int q = 0; q < planes; q++)
            {
                (wideBytes[q], wideShifts[q]) = (new int[4], new int[4]);
            }

            _wideReason = NarrowFragments(wideFields, wideBytes, wideShifts, steps, planes, FieldsOf, wide: true);
            if (_wideReason is null)
            {
                (WideFields, WideDeltaBytes, WideDeltaShifts) = (wideFields, wideBytes, wideShifts);
            }
        }

        // Each chunk's values share one factor group: of 32 where every step's do, else of 16.
        int GroupOf(int u) => u < valueGroups.Length ? valueGroups[u] : -1;
        bool Shares(int from, int length) => Enumerable.Range(from, length).All(u => GroupOf(u) == GroupOf(from) && GroupOf(u) >= 0);
        int chunk = Enumerable.Range(0, steps).All(s => Shares(32 * s, 32)) ? 32 : Enumerable.Range(0, 2 * steps).All(h => Shares(16 * h, 16)) ? 16 : 0;
        if (chunk == 0)
        {
            return "a scale or minimum covers fewer than 16 values";
        }

        NarrowGroups = [.. Enumerable.Range(0, steps).Select(s => new[] { GroupOf(32 * s), GroupOf(32 * s + 16) })];
        (NarrowFields, NarrowDeltaBytes, NarrowDeltaShifts, NarrowChunk) = (fields, deltaBytes, deltaShifts, chunk);
        return null;
    }

    /// <summary>
    /// A plane of digits' table (the integer lane over narrow codes): byte b's digits as the int8s they map to, digit i in
    /// byte i of entry b; null for planes of bits.
    /// </summary>
    public ulong[]? NarrowRadix { get; private set; }

    /// <summary>
    /// With <see cref="NarrowRadix"/>: [step of 32][half (values 4t .. 4t + 3, 16 + 4t ..)]: thread t's word's first byte in
    /// the pattern block (its four values the four bytes from it) and its digit.
    /// </summary>
    public (int[] Bytes, int[] Digits)[][] NarrowRadixWords { get; private set; } = [];

    /// <summary>
    /// With <see cref="NarrowRadix"/>: [byte of the pattern block]: the four threads' first bytes of the words whose thread
    /// 0 starts at that byte (the set of four bytes each thread reads for them), null where no word starts; a word's set is
    /// at its own <see cref="NarrowRadixWords"/> first byte of thread 0.
    /// </summary>
    public int[]?[] NarrowRadixSets { get; private set; } = [];

    // The planes of bits' fields in the int8 fragments (Narrow): each step's values' fields and each plane's offset a thread.
    // `wide`: the wide reading's values (thread t's 8t + 0 .. 7 of each step, RowsForm.Wide), else the fragments' (4t + 0 .. 3,
    // 16 + 4t + 0 .. 3).
    private static string? NarrowFragments(Field[][][] fields, int[][] deltaBytes, int[][] deltaShifts, int steps, int planes, Func<int, Field[]> FieldsOf, bool wide = false)
    {
        // Each thread's offset of a plane's fields from thread 0's: one (byte, bit) pair for every field; else (a plane of
        // fields packed across bytes, as IQ1_S's 3-bit high bits in 16-bit words: +3 bits a thread for one value, +1 byte
        // -5 bits for another) one offset in bits, kept as whole bytes and the bits past them.
        var bitDeltas = new int[planes][];
        bool sameBytes = true;
        for (int p = 0; p < planes; p++)
        {
            bitDeltas[p] = new int[4];
        }

        for (int s = 0; s < steps; s++)
        {
            fields[s] = new Field[8][];
            for (int i = 0; i < 8; i++)
            {
                int u = 32 * s + (wide || i < 4 ? i : 12 + i);
                fields[s][i] = FieldsOf(u);
                for (int t = 1; t < 4; t++)
                {
                    var other = FieldsOf(u + (wide ? 8 : 4) * t);
                    for (int p = 0; p < planes; p++)
                    {
                        int db = other[p].Byte - fields[s][i][p].Byte, ds = other[p].Shift - fields[s][i][p].Shift;
                        if (s == 0 && i == 0)
                        {
                            (deltaBytes[p][t], deltaShifts[p][t], bitDeltas[p][t]) = (db, ds, 8 * db + ds);
                        }
                        else if (bitDeltas[p][t] != 8 * db + ds)
                        {
                            return $"plane {p}'s fields do not follow one offset a thread in the int8 {(wide ? "wide reading" : "fragments")} (step {s}, value {i}, thread {t})";
                        }
                        else
                        {
                            sameBytes &= deltaBytes[p][t] == db && deltaShifts[p][t] == ds;
                        }
                    }
                }
            }
        }

        if (!sameBytes)
        {
            for (int p = 0; p < planes; p++)
            {
                for (int t = 0; t < 4; t++)
                {
                    (deltaBytes[p][t], deltaShifts[p][t]) = (bitDeltas[p][t] >> 3, bitDeltas[p][t] & 7);
                }
            }
        }

        return null;
    }

    /// <summary>The largest power of two (at most 16) dividing every thread's byte offset of a plane in the integer lane.</summary>
    public int NarrowDeltaAlign(int plane)
    {
        int align = 16;
        foreach (int d in NarrowDeltaBytes[plane])
        {
            while (align > 1 && d % align != 0)
            {
                align /= 2;
            }
        }

        return align;
    }

    // How a number type's bits read in the kernels, with its table where it is read through one.
    private static Read? ReadOf(NumberType n, out double[]? table)
    {
        table = null;
        switch (n.Kind)
        {
            case NumberKind.Integer:
                return n.Bits switch
                {
                    <= 24 => n.Signed ? Read.Signed : Read.Unsigned,
                    <= 32 => n.Signed ? Read.WideSigned : Read.WideUnsigned,
                    64 => n.Signed ? Read.Long : Read.ULong,
                    _ => null,
                };
            case NumberKind.Float:
                bool ieee = n.Signed && n.Subnormals && n.Specials == FloatSpecials.Ieee;
                if (ieee && n.Exponent == 8 && n.ExponentBias == 127 && n.Mantissa <= 23 && n.Bits > 8)
                {
                    return n.Bits == 32 ? Read.Float32 : Read.High;
                }

                if (ieee && n is { Exponent: 5, Mantissa: 10, ExponentBias: 15 })
                {
                    return Read.Half;
                }

                if (ieee && n is { Exponent: 11, Mantissa: 52, ExponentBias: 1023 })
                {
                    return Read.Double;
                }

                break;
        }

        // A table of the codes' numbers (a codebook's entries, Width numbers an index) of up to 16 bits, read from the
        // module's own global array (its narrowest exact form: BookBytes, BookHalfwords or BookWords), never staged.
        if (n.Bits > 16 || n.Width > 1 && n.Table is null)
        {
            return null;
        }

        table = n.Width > 1 ? [.. n.Table!] : [.. Enumerable.Range(0, 1 << n.Bits).Select(c => n.Value((ulong)c))];
        return Read.Table;
    }

    /// <summary>
    /// The code table's numbers as the module's global array holds them (null without a table): int8s where every number
    /// times 2^<see cref="BookShift"/> is whole within int8 (the narrowest exact form); else null, the table's float16s or
    /// int16s held (<see cref="BookHalfwords"/>), else its float32 words (<see cref="BookWords"/>).
    /// </summary>
    public sbyte[]? BookBytes { get; private set; }

    /// <summary>The power of two that makes the table's numbers whole int8s (<see cref="BookBytes"/>), or whole int16s (<see cref="BookHalfwords"/> of int16s): each number is its integer · 2^-BookShift.</summary>
    public int BookShift { get; private set; }

    /// <summary>
    /// The code table's two bytes a number where its numbers are not whole int8s at a power of two but each is a float16
    /// (<see cref="BookHalves"/>: its float16 bits) or an int16 at a power of two (each number · 2^<see cref="BookShift"/>
    /// as an int16's bits); null otherwise.
    /// </summary>
    public ushort[]? BookHalfwords { get; private set; }

    /// <summary>Whether <see cref="BookHalfwords"/> are float16s (else int16s).</summary>
    public bool BookHalves { get; private set; }

    /// <summary>The code table's float32 words where no narrower form holds its numbers exactly (null otherwise).</summary>
    public uint[]? BookWords { get; private set; }

    /// <summary>
    /// Whether the code's table is read from the module's global array (a code of 9 to 16 bits: a copy in every block's
    /// shared memory would pass what a block may take, and a block would copy far more than it reads), else as
    /// <see cref="CodeHeld"/> holds it (a code of 8 bits or fewer: in registers, or a block's shared copy of its
    /// narrowest exact form).
    /// </summary>
    public bool BookGlobal => CodeTable is not null && Description.Code.Bits > 8;

    /// <summary>Whether every value is exactly a float16 (no factors, each code's number so): float16 tensor cores read it as it is.</summary>
    public bool ExactHalf { get; private set; }

    /// <summary>Whether every value is exactly a bfloat16 (no factors, each code's number so): bfloat16 tensor cores read it as it is.</summary>
    public bool ExactBFloat16 { get; private set; }

    // Which 16-bit floats hold every value exactly: a plan with no factors whose code's numbers (every code of up to 16
    // bits, a codebook's entries) plus the code offset are each one (NaN and the infinities are each).
    private void MakeExact()
    {
        var d = Description;
        if (Factors.Length > 0 || Wide || d.Code.Bits > 16 && CodeTable is null)
        {
            return;
        }

        var numbers = CodeTable ?? [.. Enumerable.Range(0, 1 << d.Code.Bits).Select(c => d.Code.Value((ulong)c))];
        bool half = true, brain = true;
        foreach (double n in numbers)
        {
            double v = n + d.CodeOffset;
            if (double.IsNaN(v))
            {
                continue;
            }

            half &= (double)(Half)v == v;
            brain &= (float)v == v && (BitConverter.SingleToUInt32Bits((float)v) & 0xFFFF) == 0;
        }

        (ExactHalf, ExactBFloat16) = (half, brain);
    }

    /// <summary>
    /// The code table's numbers as int8s at <see cref="PermuteShift"/> (each number its int8 · 2^-PermuteShift), where the
    /// code is one table entry of at most 4 bits (16 entries: four words a byte permute picks from) and every number is a
    /// whole int8 at a power of two; else null. The generation products' exact decode reads a code's number so (two byte
    /// permutes and a select for four codes, then each int8 under a float's exponent less its bias), the same number as the
    /// table's but for a -0 entry, read as +0 (equal as numbers).
    /// </summary>
    public sbyte[]? PermuteBytes { get; private set; }

    /// <summary>The power of two that makes the table's numbers whole int8s (<see cref="PermuteBytes"/>).</summary>
    public int PermuteShift { get; private set; }

    /// <summary>
    /// Whether the code is a float4 E2M1 number (one sign, two exponent bits of bias 1, one mantissa bit, subnormals, every
    /// code finite: the format cvt.rn.bf16x2.e2m1x2 reads), read from the description's fields alone.
    /// </summary>
    public bool E2M1Code => Description.Code is { Kind: NumberKind.Float, Bits: 4, Exponent: 2, Mantissa: 1, ExponentBias: 1, Signed: true, Subnormals: true, Specials: FloatSpecials.None, Width: 1 }
        && CodeRead == Read.Table;

    // The table's int8s for the byte permutes (PermuteBytes), where they hold its numbers.
    private void MakePermute()
    {
        if (CodeTable is not { Length: <= 16 } table || CodeRead != Read.Table || Description.Code.Width != 1 || Description.Code.Bits > 4)
        {
            return;
        }

        for (int s = 0; s <= 7; s++)
        {
            var scaled = table.Select(v => Math.ScaleB(v, s)).ToArray();
            if (scaled.All(v => double.IsFinite(v) && v == Math.Round(v) && v is >= -128 and <= 127))
            {
                (PermuteBytes, PermuteShift) = ([.. scaled.Select(v => (sbyte)v)], s);
                return;
            }
        }
    }

    /// <summary>
    /// Why the generation products with x as int8 digits (dp4a, the integer lane's reading of the codes: NarrowFields) do not
    /// read the plan, or null where they do: they read the integer lane's int8s where the rows lanes read the plan, a table
    /// of codes' int8s at most 16 entries (byte permutes, no shared copy), and x's digits pass the gate.
    /// </summary>
    public string? DotReason => WordsReason is { } words ? words
        : !Admits(new XRounding(XForm.Int8Blocks, Math.Max(1, XDigits))) ? "x's int8 digits do not pass the type's gate" : null;

    /// <summary>
    /// Why the generation products over the integer lane's int8s with x as it is (RowsForm.Words: each word's four values
    /// made float32 by byte permutes) do not read the plan, or null where they do: the dp4a form's reading of the codes
    /// (<see cref="DotReason"/>) without its gate on x's digits, x being taken as it is.
    /// </summary>
    public string? WordsReason => NarrowReason is { } narrow ? narrow : RowsReason is { } rows ? rows
        : NarrowTable is { Length: > 16 } ? "a table of more than 16 codes' int8s has no byte-permute reading here"
        : NarrowRadix is not null ? "a plane of digits is read by the integer lanes alone" : null;

    // The table's narrowest exact form (BookBytes, else BookHalfwords as HeldTable holds a table's float16s or int16s, else
    // BookWords), where it is read from global memory.
    private void MakeBook()
    {
        if (CodeTable is not { } table || !BookGlobal)
        {
            return;
        }

        for (int s = 0; s <= 7; s++)
        {
            var scaled = table.Select(v => Math.ScaleB(v, s)).ToArray();
            if (scaled.All(v => double.IsFinite(v) && v == Math.Round(v) && v is >= -128 and <= 127))
            {
                (BookBytes, BookShift) = ([.. scaled.Select(v => (sbyte)v)], s);
                return;
            }
        }

        if (HeldTable.Of(Description.Code, table) is { Held: Held.Halves or Held.Shorts } halfwords)
        {
            (BookHalfwords, BookHalves, BookShift) = (halfwords.Halfwords, halfwords.Held == Held.Halves, halfwords.Shift);
            return;
        }

        BookWords = [.. table.Select(v => BitConverter.SingleToUInt32Bits((float)v))];
    }

    // Each factor's pieces for value u of a pattern block (the scales, then the minimums), from the pattern block's first
    // byte: a block's from its block's, a shared level's from its group's.
    private static Piece[][] FactorPieces(TypeDescription d, int u)
    {
        var all = (d.Scales ?? []).Concat(d.Mins ?? []).ToList();
        var result = new Piece[all.Count][];
        for (int q = 0; q < all.Count; q++)
        {
            var scale = all[q];
            int index = d.ScaleIndex(scale, u), origin = u / d.UnitValues * d.UnitBytes + d.ScaleBase(scale, u);
            var pieces = new List<Piece>();
            int low = 0;
            if (scale.Pieces is { } own)
            {
                foreach (var piece in own[index])
                {
                    pieces.Add(new Piece(origin + piece.Offset, piece.Shift, piece.Bits, low));
                    low += piece.Bits;
                }
            }
            else
            {
                long bit = 8L * scale.Offset + (long)index * scale.Type.Bits;
                for (int left = scale.Type.Bits; left > 0;)
                {
                    int shift = (int)(bit % 8), take = Math.Min(left, 8 - shift);
                    pieces.Add(new Piece(origin + (int)(bit / 8), shift, take, low));
                    (bit, left, low) = (bit + take, left - take, low + take);
                }
            }

            result[q] = [.. pieces];
        }

        return result;
    }

    // The description's canonical text, hashed (FNV-1a, 64 bits) into a name part.
    private static string Canonical(TypeDescription d)
    {
        static string Number(NumberType n) => string.Create(CultureInfo.InvariantCulture,
            $"{n.Bits}{n.Kind}{(n.Signed ? 's' : 'u')}e{n.Exponent}m{n.Mantissa}b{n.ExponentBias}{(n.Subnormals ? 'n' : 'x')}{n.Specials}w{n.Width}[{string.Join(",", (n.Table ?? []).Select(e => e.ToString("R", CultureInfo.InvariantCulture)))}]");
        static string Scale(BlockScale s) => string.Create(CultureInfo.InvariantCulture,
            $"{Number(s.Type)}/{s.Values}/{s.Offset}/{s.Bias.ToString("R", CultureInfo.InvariantCulture)}/{string.Join("|", (s.Pieces ?? []).Select(p => string.Join(",", p.Select(x => string.Create(CultureInfo.InvariantCulture, $"{x.Offset}.{x.Shift}.{x.Bits}")))))}");
        // (A plane's listed places and radix only where it has them: the text of every description without them as before.)
        static string Listed(CodePlane p) => p.Places is { } places
            ? string.Create(CultureInfo.InvariantCulture, $"[{string.Join(",", places.Select(f => string.Create(CultureInfo.InvariantCulture, $"{f.Byte}.{f.Shift}")))}]r{p.Radix}")
            : p.Radix != 0 ? string.Create(CultureInfo.InvariantCulture, $"r{p.Radix}") : "";
        string planes = string.Join(",", d.Planes.Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.Offset}.{p.Bits}.{p.Group}.{p.Stride}{(p.Stream ? "s" : "")}{Listed(p)}")));
        string text = string.Create(CultureInfo.InvariantCulture,
            $"{d.Values}x{d.Bytes}g{d.Group}.{d.UnitBytes};{Number(d.Code)};{planes};{d.CodeOffset.ToString("R", CultureInfo.InvariantCulture)};{string.Join(";", (d.Scales ?? []).Select(Scale))};-{string.Join(";", (d.Mins ?? []).Select(Scale))};{d.MinsAdded}");
        ulong hash = 14695981039346656037UL;
        foreach (char c in text)
        {
            hash = (hash ^ c) * 1099511628211UL;
        }

        return hash.ToString("x16", CultureInfo.InvariantCulture);
    }

    internal static int Gcd(int a, int b) => b == 0 ? Math.Abs(a) : Gcd(b, a % b);
}

// The described lane's kernels (CudaBackend.Typed.cs: the measured route's candidate of every type a DescribedPlan reads),
// generated from the plan alone, one module per plan and alignment of its rows: the rows product (rows of x a block of
// 256 threads, 8 weight rows a block, a group of four lanes a weight row, the block's 8 warps over the rows' spans of
// pattern blocks: each warp's spans copied as stored into its shared memory by 16-byte cp.async, the next while this one
// is read, each value decoded in registers and multiplied with x's float32 values, or float64 ones for a wide plan; the
// parts added in a fixed order: the four lanes, then the warps) and the tensor-core product (a bfloat16 run's prompts:
// 64 × 64 outputs a block of 4 warps, each 32 × 32 as mma.sync m16n8k16 tiles; x packed to bfloat16 once and staged by
// cp.async, W's spans staged as stored; each B fragment's four values decoded in registers from the stored bytes and
// rounded to bfloat16 pairs; k split over the grid's z with the parts added in order). Nothing of a weight is written
// anywhere decoded: not in memory, not in shared memory.
internal static partial class PtxKernels
{
    /// <summary>The rows staged a warp's stage (a warp's 8 groups of four lanes: each group's own row of a span).</summary>
    internal const int DescribedRowsBlock = 8;

    // 1.5 · 2^23 as float32 bits and as a number: an integer v in [-2^22, 2^22) added to the bits is 1.5 · 2^23 + v.
    private const int MagicBits = 0x4B400000;

    private const double MagicValue = 12582912.0;

    /// <summary>The rows of x the rows product is compiled for (more: the grid's y over chunks of the last).</summary>
    internal static ReadOnlySpan<int> DescribedRowCounts => [1, 2, 4, 8, 16];

    /// <summary>
    /// The rows product's sizes, each a kernel of its own: <see cref="RowsSizes.Stages"/> the ring of spans a warp stages
    /// (the staged kernels), <see cref="RowsSizes.Span"/> the pattern blocks a span, <see cref="RowsSizes.Turn"/> the pattern
    /// blocks a warp reads where they lie a turn and <see cref="RowsSizes.Ahead"/> those it asks the L2 for before the wait
    /// for the kernels before (the direct ones), <see cref="RowsSizes.Lanes"/> the lanes a weight row takes in a warp (4, 8,
    /// 16 or 32: 8, 4, 2 or 1 rows a warp, each row's groups of four lanes over its pattern blocks in turn, their sums added
    /// by a butterfly) and <see cref="RowsSizes.Warps"/> the warps a block. The module's kernels are in
    /// <see cref="RowsSizes.First"/>; the others are candidates measured for each shape and lane on the device
    /// (CudaBackend.Typed.cs, RowsSizesFor).
    /// </summary>
    internal readonly record struct RowsSizes(int Stages, int Span, int Turn, int Ahead, int Lanes = 4, int Warps = 8)
    {
        /// <summary>The sizes of the module's own kernels, used before (or without) a measurement: two stages, a span of about 128 bytes a row, two pattern blocks a turn and ahead, four lanes a row, 8 warps a block.</summary>
        public static RowsSizes First(DescribedPlan p) => new(2, DescribedSpan(p), 2, 2);

        /// <summary>
        /// The largest of each size a measurement offers (CudaBackend.SizeCandidates: stages 1 to 4, the span halved or
        /// doubled from the module's, at most 128, turn 1 to 4, ahead 0 to 4, lanes and warps 4 to 32; the module's own
        /// within them): the bounds of a loaded variant's place (CudaTypePlan.VariantAt).
        /// </summary>
        public const int MostStages = 4, MostSpan = 2 * 128, MostTurn = 4, MostAhead = 4, MostLanes = 32, MostWarps = 32;

        /// <summary>The weight rows a warp takes (its groups of four lanes a row: <see cref="Lanes"/> / 4 of them).</summary>
        public int Rows => 32 / Lanes;

        /// <summary>The threads a block.</summary>
        public int Threads => 32 * Warps;

        /// <summary>The weight rows a block of <paramref name="split"/> (log2 of the warps a group of rows takes).</summary>
        public int PerBlock(int split) => Warps * Rows >> split;

        /// <summary>Whether a block holds a group of 2^<paramref name="split"/> warps.</summary>
        public bool Holds(int split) => split >= 0 && 1 << split <= Warps;

        /// <summary>The kernel names' suffix of these sizes: none for the module's own.</summary>
        public string Suffix(DescribedPlan p) => this == First(p) ? "" : string.Create(CultureInfo.InvariantCulture,
            $"_s{Stages}p{Span}t{Turn}a{Ahead}{(Lanes == 4 && Warps == 8 ? "" : $"l{Lanes}w{Warps}")}");
    }

    /// <summary>
    /// How a rows product kernel reads the codes and takes x: <see cref="Float"/> the default (each code's number by its
    /// kind, a table's as the plan holds it: DescribedPlan.CodeHeld; x as it is), <see cref="Decode"/> the same numbers
    /// decoded four at a time by one instruction (an e2m1 pair by cvt.rn.bf16x2.e2m1x2, else a table of int8s by byte
    /// permutes: DescribedPlan.PermuteBytes; x as it is), <see cref="Dot"/> the integer lane's int8s (DescribedPlan.
    /// NarrowFields) against x's int8 digits a block of 32 by dp4a (x as DescribedQuant rounds it, DescribedPlan.XDigits
    /// digits). The latter two are the generation lanes' (few rows: their own module, DescribedGenerationModule), each a
    /// measured candidate.
    /// </summary>
    internal enum RowsForm : byte
    {
        Float, Decode, Dot,

        /// <summary>
        /// The integer lane's int8s (DescribedPlan.NarrowFields, as <see cref="Dot"/> reads them: a lane's four values a
        /// 32-bit word) against x as it is: each word's values made float32 by byte permutes under a float of their unit
        /// (exact), a chunk's lane values times x in k's order into a fresh partial, then times the chunk's scale (and the
        /// chunk's minimum times the lane's sum of x there) into the row's sum. A generation lane of its own.
        /// </summary>
        Words,

        /// <summary>
        /// The words form over the integer lane's wide reading (DescribedPlan.WideFields): each thread takes 8 contiguous
        /// values of a step (8t + 0 .. 7), its codes of a plane in one load where they lie in 8 bytes, and x's 8 values
        /// contiguous; a thread's values one chunk's (its scale and minimum chosen by its place where a chunk is 16
        /// values). Reading the weights where they lie only. A generation lane of its own.
        /// </summary>
        Wide,

        /// <summary>
        /// The wide form with x staged in shared memory: each block copies its rows of x (k floats each) into shared
        /// memory once, after the kernels before, and every step reads x's values there (its loads off the global load
        /// queue the weights' take). The same values in the same order as the wide form: its bits. Reading the weights
        /// where they lie only; offered where x's rows fit a block's shared memory (DescribedXBytes).
        /// </summary>
        WideShared,
    }

    /// <summary>The kinds of a rows product kernel in sizes of its own (its name's part, RowsKindSuffix): the plain and direct
    /// rows, a group's many and many direct, the two epilogues, and the generation forms plain and direct.</summary>
    internal enum RowsKind : byte
    {
        Plain, Direct, Many, ManyDirect, Gated, AddNorm, Decode, DecodeDirect, Dot, DotDirect, Words, WordsDirect, Wide, WideDirect, WideShared, WideSharedDirect,
    }

    /// <summary>The kinds RowsKind has.</summary>
    internal const int RowsKinds = 16;

    /// <summary>A rows kind's part of the kernel's name.</summary>
    internal static string RowsKindSuffix(RowsKind kind) => kind switch
    {
        RowsKind.Direct => "_direct", RowsKind.Many => "_many", RowsKind.ManyDirect => "_many_direct", RowsKind.Gated => "_gated", RowsKind.AddNorm => "_addnorm",
        RowsKind.Decode => "_decode", RowsKind.DecodeDirect => "_decode_direct", RowsKind.Dot => "_dot", RowsKind.DotDirect => "_dot_direct",
        RowsKind.Words => "_words", RowsKind.WordsDirect => "_words_direct", RowsKind.Wide => "_wide", RowsKind.WideDirect => "_wide_direct",
        RowsKind.WideShared => "_widex", RowsKind.WideSharedDirect => "_widex_direct", _ => "",
    };

    /// <summary>The rows kind of a generation form, direct or not.</summary>
    internal static RowsKind FormKind(RowsForm form, bool direct) => form switch
    {
        RowsForm.Decode => direct ? RowsKind.DecodeDirect : RowsKind.Decode,
        RowsForm.Dot => direct ? RowsKind.DotDirect : RowsKind.Dot,
        RowsForm.Words => direct ? RowsKind.WordsDirect : RowsKind.Words,
        RowsForm.Wide => direct ? RowsKind.WideDirect : RowsKind.Wide,
        RowsForm.WideShared => direct ? RowsKind.WideSharedDirect : RowsKind.WideShared,
        _ => direct ? RowsKind.Direct : RowsKind.Plain,
    };

    /// <summary>The kernel names' part of a rows form ("" for the default's).</summary>
    internal static string FormSuffix(RowsForm form) => form switch { RowsForm.Dot => "_dot", RowsForm.Decode => "_decode", RowsForm.Words => "_words", RowsForm.Wide => "_wide", RowsForm.WideShared => "_widex", _ => "" };

    // A generation module's head: the arch-specific target where it converts float4 pairs (ConvertFloat4: PTX 9.2), sm_80
    // where it copies by cp.async, sm_61 where it has dp4a, else sm_50.
    private static string GenerationHeader(PtxHeader header, bool dot, bool convert, string? specific) =>
        convert && specific is not null ? $".version {header.Version("9.2")}\n.target {header.Target(specific)}\n.address_size 64\n"
        : t_asyncCopy ? $".version {header.Version("7.0")}\n.target {header.Target(TensorCoreTarget)}\n.address_size 64\n"
        : dot ? $".version {header.Version("6.0")}\n.target {header.Target("sm_61")}\n.address_size 64\n" : $".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n";

    /// <summary>Whether the plan's generation decode converts e2m1 pairs (ConvertFloat4 here, an arch-specific target that loads).</summary>
    internal static bool DecodeConverts(DescribedPlan p, CudaFeatures features, string? specific) =>
        (features & CudaFeatures.ConvertFloat4) != 0 && specific is not null && p.E2M1Code;

    /// <summary>Whether the generation lanes' exact decode reads the plan (an e2m1 code converted here, or a table of int8s by byte permutes).</summary>
    internal static bool DecodeReads(DescribedPlan p, CudaFeatures features, string? specific) =>
        p.RowsReason is null && !p.Wide && (DecodeConverts(p, features, specific) || p.PermuteBytes is not null);

    /// <summary>Whether the generation lanes' dp4a product reads the plan here (DescribedPlan.DotReason, the device's dp4a).</summary>
    internal static bool DotReads(DescribedPlan p, CudaFeatures features) => (features & CudaFeatures.Dot4) != 0 && p.DotReason is null;

    /// <summary>
    /// Whether the generation lanes' words product (RowsForm.Words: the integer lane's int8s against x as it is) reads the
    /// plan here (DescribedPlan.WordsReason; IDRAK_CUDA_HIDE's rows.words hides it: CudaFeatures.RowsWords).
    /// </summary>
    internal static bool WordsReads(DescribedPlan p, CudaFeatures features) => (features & CudaFeatures.RowsWords) != 0 && p.WordsReason is null;

    /// <summary>
    /// Whether the generation lanes' wide product (RowsForm.Wide: the words form over the integer lane's wide reading, the
    /// weights read where they lie) reads the plan here (DescribedPlan.WideReason; IDRAK_CUDA_HIDE's rows.wide hides it:
    /// CudaFeatures.RowsWide).
    /// </summary>
    internal static bool WideReads(DescribedPlan p, CudaFeatures features) => (features & CudaFeatures.RowsWide) != 0 && p.WideReason is null;

    /// <summary>
    /// Whether the generation lanes' wide product with x staged in shared memory (RowsForm.WideShared) reads the plan here:
    /// the wide form's reading (<see cref="WideReads"/>) and IDRAK_CUDA_HIDE's rows.xshared not given (CudaFeatures.RowsXShared).
    /// </summary>
    internal static bool WideSharedReads(DescribedPlan p, CudaFeatures features) => (features & CudaFeatures.RowsXShared) != 0 && WideReads(p, features);

    /// <summary>
    /// The shared memory a block of the wide form with x staged (RowsForm.WideShared) takes for x past the kernel's own
    /// (<see cref="DescribedRowsShared"/>, rounded up to 16 bytes): its <paramref name="rows"/> rows of
    /// <paramref name="k"/> floats.
    /// </summary>
    internal static long DescribedXBytes(int rows, int k) => (long)rows * k * 4;

    /// <summary>Where the wide form's staged x starts in a block's shared memory: past the kernel's own, on 16 bytes.</summary>
    internal static int DescribedXAt(DescribedPlan p, int align, int rows, RowsSizes? sizes = null) =>
        (DescribedRowsShared(p, align, rows, Epilogue.None, direct: true, sizes) + 15) / 16 * 16;

    /// <summary>
    /// The generation module of a plan (few rows: DescribedRowCounts up to TypedGemvRows' last): the rows product in the
    /// decode form (RowsForm.Decode), the dp4a form (RowsForm.Dot) and the words form (RowsForm.Words), staged and reading
    /// the weights where they lie, and the wide form (RowsForm.Wide) reading them where they lie, at the module's sizes
    /// (other sizes: DescribedRowsModule's kinds "_dot", "_decode", "_words", "_wide" and their "_direct"), where each reads the
    /// plan and fits <paramref name="sharedLimit"/>; with <paramref name="quant"/>, x's rounding to int8 (DescribedQuant:
    /// butterflies below sm_80) for a device whose described module has none. Null kernels where it has none.
    /// </summary>
    internal static (DescribedKernel[] Kernels, string Source) DescribedGenerationModule(PtxHeader header, DescribedPlan p, int align, bool pairs, int sharedLimit, CudaFeatures features,
        string? specific, bool quant)
    {
        bool before = t_asyncCopy;
        t_asyncCopy = (features & CudaFeatures.AsyncCopy) != 0;
        try
        {
            bool dot = DotReads(p, features), convert = DecodeConverts(p, features, specific), decode = DecodeReads(p, features, specific), wordsForm = WordsReads(p, features),
                wideForm = WideReads(p, features), wideShared = WideSharedReads(p, features);
            var sb = new StringBuilder(GenerationHeader(header, dot, convert && decode, specific));
            int words = DescribedModuleTables(sb, p);
            var kernels = new List<DescribedKernel>();
            int start = sb.Length;
            void Made(string name, DescribedRole role, int index, int sharedBytes)
            {
                kernels.Add(Declared(sb, start, name, role, index, sharedBytes));
                start = sb.Length;
            }

            for (int r = 0; r < DescribedRowCounts.Length && DescribedRowCounts[r] <= TypedGemvRows[^1]; r++)
            {
                int rows = DescribedRowCounts[r];
                foreach (var (form, on) in (ReadOnlySpan<(RowsForm, bool)>)[(RowsForm.Dot, dot), (RowsForm.Decode, decode), (RowsForm.Words, wordsForm), (RowsForm.Wide, wideForm),
                    (RowsForm.WideShared, wideShared)])
                {
                    foreach (bool direct in (ReadOnlySpan<bool>)[false, true])
                    {
                        int shared = DescribedRowsShared(p, align, rows, Epilogue.None, direct);
                        if (!on || shared > sharedLimit || form is RowsForm.Wide or RowsForm.WideShared && !direct)
                        {
                            continue;
                        }

                        if (form == RowsForm.WideShared)
                        {
                            shared = sharedLimit;                      // x's rows past the kernel's own: up to what a block may take
                        }

                        DescribedRows(sb, p, align, pairs, rows, words, direct: direct, form: form, convert: convert);
                        Made(DescribedRowsName(p, align, pairs, rows) + FormSuffix(form) + (direct ? "_direct" : ""), form switch
                        {
                            RowsForm.Dot => direct ? DescribedRole.DotDirect : DescribedRole.Dot,
                            RowsForm.Words => direct ? DescribedRole.WordsDirect : DescribedRole.Words,
                            RowsForm.Wide => DescribedRole.WideDirect,
                            RowsForm.WideShared => DescribedRole.WideSharedDirect,
                            _ => direct ? DescribedRole.DecodeDirect : DescribedRole.Decode,
                        }, r, shared);
                    }
                }
            }

            if (dot && quant)
            {
                DescribedQuant(sb, p, redux: t_asyncCopy);
                Made(DescribedQuantName(p), DescribedRole.Quant, 0, 0);
            }

            return ([.. kernels], sb.ToString());
        }
        finally
        {
            t_asyncCopy = before;
        }
    }

    /// <summary>The tensor-core product's threads, and its tile of x rows and weight rows.</summary>
    internal const int DescribedMmaThreads = 128, DescribedMmaTile = 64;

    // x's staged rows in the tensor-core product: 64 bfloat16 values and 16 bytes of padding (ldmatrix rows in distinct banks).
    private const int DescribedXRow = 144;

    /// <summary>The rows product's span before it is measured (RowsSizes.First): pattern blocks a warp stages at once, about 128 bytes a row.</summary>
    internal static int DescribedSpan(DescribedPlan p) => 1 << (int)Math.Floor(Math.Log2(Math.Max(1, 128 / p.PatternBytes)));

    /// <summary>The tensor-core product's span of W: values staged at once (whole pattern blocks, a multiple of 64).</summary>
    internal static int DescribedMmaSpan(DescribedPlan p) => p.PatternValues / DescribedPlan.Gcd(p.PatternValues, 64) * 64;

    /// <summary>The module's name of a plan's kernels for rows aligned to <paramref name="align"/> bytes, x read in pairs or not.</summary>
    internal static string DescribedModuleName(DescribedPlan p, int align, bool pairs) =>
        string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_a{align}{(pairs ? "" : "_s")}");

    internal static string DescribedRowsName(DescribedPlan p, int align, bool pairs, int rows) =>
        DescribedModuleName(p, align, pairs) + string.Create(CultureInfo.InvariantCulture, $"_rows{rows}");

    /// <summary>
    /// The name of a rows product kernel in sizes <paramref name="sizes"/>: <paramref name="kind"/> its suffix ("", "_direct",
    /// "_many", "_many_direct", an epilogue's), the sizes' own where they are not the module's (RowsSizes.First).
    /// </summary>
    internal static string DescribedRowsName(DescribedPlan p, int align, bool pairs, int rows, string kind, RowsSizes sizes) =>
        DescribedRowsName(p, align, pairs, rows) + kind + sizes.Suffix(p);

    internal static string DescribedMmaName(DescribedPlan p, int align, int shape) => DescribedModuleName(p, align, true) + string.Create(CultureInfo.InvariantCulture, $"_mma{NarrowTiles[shape].RowsW}x{NarrowTiles[shape].RowsX}");

    internal static string DescribedPackName(DescribedPlan p, int align) => DescribedModuleName(p, align, true) + "_pack";

    internal static string DescribedHalfMmaName(DescribedPlan p, int align, int shape) => DescribedModuleName(p, align, true) + string.Create(CultureInfo.InvariantCulture, $"_mmah{NarrowTiles[shape].RowsW}x{NarrowTiles[shape].RowsX}");

    internal static string DescribedHalfPackName(DescribedPlan p, int align) => DescribedModuleName(p, align, true) + "_packh";

    // x's float32 rows packed to float16 pairs for the float16 tensor-core product (once a call), a block of 256 threads a
    // row: the row's largest magnitude, then the power of two s that brings it into [2^14, 2^15) (1 for a row of zeros or
    // a non-finite one), each pair (x[r, c] · s, x[r, c + 1] · s) rounded to nearest even as one word (zeros past k), and
    // 1 / s into xs[r] for the product's outputs. Within float16's range whatever x's own range; the scaling is exact.
    private static void DescribedHalfPack(StringBuilder sb, DescribedPlan p, int align) => sb.AppendLine(CultureInfo.InvariantCulture, $$"""
        .visible .entry {{DescribedHalfPackName(p, align)}}(
            .param .u64 p_x, .param .u64 p_px, .param .u64 p_xs, .param .u32 p_m, .param .u32 p_k, .param .u32 p_kp
        )
        .maxntid 256, 1, 1
        {{EntryOpen()}}
            .reg .pred %p<6>;
            .reg .b32 %r<16>;
            .reg .f32 %f<12>;
            .reg .b64 %rd<10>;
            .shared .align 4 .f32 most[8];
            ld.param.u64 %rd1, [p_x];
            ld.param.u64 %rd2, [p_px];
            ld.param.u64 %rd3, [p_xs];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            cvta.to.global.u64 %rd3, %rd3;
            ld.param.u32 %r2, [p_k];
            ld.param.u32 %r3, [p_kp];
            mov.u32 %r4, %ctaid.x;
            mov.u32 %r5, %tid.x;
            mul.wide.u32 %rd4, %r4, %r2;
            shl.b64 %rd4, %rd4, 2;
            add.u64 %rd4, %rd4, %rd1;
            mov.f32 %f1, 0f00000000;
            mov.u32 %r6, %r5;
        MOST:
            setp.ge.u32 %p0, %r6, %r2;
            @%p0 bra MOST_DONE;
            mul.wide.u32 %rd5, %r6, 4;
            add.u64 %rd5, %rd5, %rd4;
            ld.global.nc.f32 %f2, [%rd5];
            abs.f32 %f2, %f2;
            max.f32 %f1, %f1, %f2;
            add.u32 %r6, %r6, 256;
            bra MOST;
        MOST_DONE:
            shfl.sync.bfly.b32 %f2, %f1, 16, 31, -1;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 8, 31, -1;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 4, 31, -1;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 2, 31, -1;
            max.f32 %f1, %f1, %f2;
            shfl.sync.bfly.b32 %f2, %f1, 1, 31, -1;
            max.f32 %f1, %f1, %f2;
            and.b32 %r7, %r5, 31;
            shr.u32 %r8, %r5, 5;
            setp.eq.u32 %p1, %r7, 0;
            mov.u32 %r9, most;
            shl.b32 %r10, %r8, 2;
            add.u32 %r10, %r10, %r9;
            @%p1 st.shared.f32 [%r10], %f1;
            bar.sync 0;
            ld.shared.f32 %f1, [%r9];
            ld.shared.f32 %f2, [%r9+4];
            max.f32 %f1, %f1, %f2;
            ld.shared.f32 %f2, [%r9+8];
            max.f32 %f1, %f1, %f2;
            ld.shared.f32 %f2, [%r9+12];
            max.f32 %f1, %f1, %f2;
            ld.shared.f32 %f2, [%r9+16];
            max.f32 %f1, %f1, %f2;
            ld.shared.f32 %f2, [%r9+20];
            max.f32 %f1, %f1, %f2;
            ld.shared.f32 %f2, [%r9+24];
            max.f32 %f1, %f1, %f2;
            ld.shared.f32 %f2, [%r9+28];
            max.f32 %f1, %f1, %f2;
            // s = 2^(14 - e), e the largest magnitude's exponent (its bits 23..30 less 127): 1 for a row of zeros or
            // subnormals, and for +inf or NaN (they stay as they are).
            mov.b32 %r11, %f1;
            shr.u32 %r11, %r11, 23;
            and.b32 %r11, %r11, 255;
            setp.eq.u32 %p2, %r11, 0;
            setp.eq.u32 %p3, %r11, 255;
            max.u32 %r11, %r11, 1;
            mov.u32 %r12, 268;
            sub.u32 %r12, %r12, %r11;
            min.u32 %r12, %r12, 254;
            max.u32 %r12, %r12, 1;
            shl.b32 %r12, %r12, 23;
            mov.b32 %f3, %r12;
            @%p2 mov.f32 %f3, 0f3F800000;
            @%p3 mov.f32 %f3, 0f3F800000;
            rcp.rn.f32 %f4, %f3;
            setp.eq.u32 %p4, %r5, 0;
            mul.wide.u32 %rd6, %r4, 4;
            add.u64 %rd6, %rd6, %rd3;
            @%p4 st.global.f32 [%rd6], %f4;
            shr.u32 %r14, %r3, 1;
            mul.wide.u32 %rd7, %r4, %r14;
            shl.b64 %rd7, %rd7, 2;
            add.u64 %rd7, %rd7, %rd2;
            mov.u32 %r6, %r5;
        PACK:
            setp.ge.u32 %p0, %r6, %r14;
            @%p0 bra DONE;
            shl.b32 %r15, %r6, 1;
            mov.f32 %f5, 0f00000000;
            mov.f32 %f6, 0f00000000;
            mul.wide.u32 %rd5, %r15, 4;
            add.u64 %rd5, %rd5, %rd4;
            setp.lt.u32 %p1, %r15, %r2;
            @%p1 ld.global.nc.f32 %f5, [%rd5];
            add.u32 %r15, %r15, 1;
            setp.lt.u32 %p1, %r15, %r2;
            @%p1 ld.global.nc.f32 %f6, [%rd5+4];
            mul.rn.f32 %f5, %f5, %f3;
            mul.rn.f32 %f6, %f6, %f3;
            cvt.rn.f16x2.f32 %r15, %f6, %f5;
            mul.wide.u32 %rd8, %r6, 4;
            add.u64 %rd8, %rd8, %rd7;
            st.global.b32 [%rd8], %r15;
            add.u32 %r6, %r6, 256;
            bra PACK;
        DONE:
            ret;
        }

        """);

    // x's float32 rows packed to bfloat16 pairs for the tensor-core product (once a call): px [m, kp] (kp even), each pair
    // (x[r, c], x[r, c + 1]) rounded to nearest even as one 32-bit word, the first value in its low half, zeros past k.
    private static void DescribedPack(StringBuilder sb, DescribedPlan p, int align) => sb.AppendLine(CultureInfo.InvariantCulture, $$"""
        .visible .entry {{DescribedPackName(p, align)}}(
            .param .u64 p_x, .param .u64 p_px, .param .u32 p_m, .param .u32 p_k, .param .u32 p_kp
        )
        .maxntid 256, 1, 1
        {{EntryOpen()}}
            .reg .pred %p<4>;
            .reg .b32 %r<12>;
            .reg .f32 %f<4>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [p_x];
            ld.param.u64 %rd2, [p_px];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            ld.param.u32 %r1, [p_m];
            ld.param.u32 %r2, [p_k];
            ld.param.u32 %r3, [p_kp];
            mov.u32 %r4, %ctaid.x;
            mov.u32 %r5, %tid.x;
            mad.lo.u32 %r4, %r4, 256, %r5;
            shr.u32 %r6, %r3, 1;
            mul.lo.u32 %r7, %r6, %r1;
            setp.ge.u32 %p0, %r4, %r7;
            @%p0 bra DONE;
            div.u32 %r8, %r4, %r6;
            rem.u32 %r9, %r4, %r6;
            shl.b32 %r9, %r9, 1;
            mov.f32 %f1, 0f00000000;
            mov.f32 %f2, 0f00000000;
            mul.wide.u32 %rd3, %r8, %r2;
            cvt.u64.u32 %rd4, %r9;
            add.u64 %rd3, %rd3, %rd4;
            shl.b64 %rd3, %rd3, 2;
            add.u64 %rd3, %rd3, %rd1;
            setp.lt.u32 %p1, %r9, %r2;
            @%p1 ld.global.nc.f32 %f1, [%rd3];
            add.u32 %r10, %r9, 1;
            setp.lt.u32 %p2, %r10, %r2;
            @%p2 ld.global.nc.f32 %f2, [%rd3+4];
            cvt.rn.bf16x2.f32 %r11, %f2, %f1;
            mul.wide.u32 %rd5, %r4, 4;
            add.u64 %rd5, %rd5, %rd2;
            st.global.b32 [%rd5], %r11;
        DONE:
            ret;
        }

        """);

    internal static string DescribedWidenName(DescribedPlan p, int align, bool pairs) => DescribedModuleName(p, align, pairs) + "_widen";

    // The tables a block copies into shared memory (DescribedPlan.TableWords: each held in its narrowest exact form), 16-byte
    // aligned; a 9 to 16-bit code's table is the module's global array (described_book), read where it is.
    private static int DescribedTablesBytes(DescribedPlan p) => (4 * p.TableWords.Length + 15) / 16 * 16;

    // A staged row of `bytes` bytes from an offset a multiple of `align`: whole 16-byte chunks from the window's start (the
    // offset at most 16 - align), 8 bytes past the last (a load wider than a field), an odd number of 16-byte units (8 rows'
    // reads in distinct banks).
    private static (int Chunks, int Stride) DescribedRow(int bytes, int align)
    {
        int chunks = ((align >= 16 ? 0 : 16 - align) + bytes + 15) / 16;
        int stride = (chunks * 16 + 8 + 15) / 16 * 16;
        if (stride / 16 % 2 == 0)
        {
            stride += 16;
        }

        return (chunks, stride);
    }

    /// <summary>
    /// Dynamic shared memory of the rows product of <paramref name="rows"/> rows of x: with <paramref name="epilogue"/> Gated
    /// two weights' stages and sums (the gate's and the up's), with AddNorm the outputs' squares and the last block's tree too.
    /// </summary>
    internal static int DescribedRowsShared(DescribedPlan p, int align, int rows, Epilogue epilogue = Epilogue.None, bool direct = false, RowsSizes? sizes = null)
    {
        var z = sizes ?? RowsSizes.First(p);
        int weights = epilogue == Epilogue.Gated ? 2 : 1;
        int bytes = DescribedTablesBytes(p) + weights * (z.Warps * (direct ? 0 : z.Stages) * DescribedRowsBlock * DescribedRow(z.Span * p.PatternBytes, align).Stride
            + z.Warps * z.Rows * rows * (p.Wide ? 8 : 4));
        return epilogue == Epilogue.AddNorm ? bytes + DescribedNormBytes(rows, z) : bytes;
    }

    /// <summary>
    /// A module of one rows product kernel (<paramref name="kind"/> as <see cref="DescribedRowsName(DescribedPlan, int, bool, int, string, RowsSizes)"/>
    /// names it) in sizes <paramref name="sizes"/>, with the plan's tables: a measured candidate's kernel, loaded only where
    /// it is timed or chosen. Its features as <see cref="DescribedModule"/>'s.
    /// </summary>
    internal static (string Name, string Source) DescribedRowsModule(PtxHeader header, DescribedPlan p, int align, bool pairs, int rows, string kind, RowsSizes sizes,
        CudaFeatures features = CudaFeatures.Every, string? specific = null)
    {
        bool before = t_asyncCopy;
        t_asyncCopy = (features & CudaFeatures.AsyncCopy) != 0;
        try
        {
            // A generation form's kind ("_dot", "_decode", "_words", "_wide", each with its "_direct"): its head as the generation module's.
            var form = kind.StartsWith(FormSuffix(RowsForm.Dot), StringComparison.Ordinal) ? RowsForm.Dot
                : kind.StartsWith(FormSuffix(RowsForm.Decode), StringComparison.Ordinal) ? RowsForm.Decode
                : kind.StartsWith(FormSuffix(RowsForm.Words), StringComparison.Ordinal) ? RowsForm.Words
                : kind.StartsWith(FormSuffix(RowsForm.WideShared), StringComparison.Ordinal) ? RowsForm.WideShared
                : kind.StartsWith(FormSuffix(RowsForm.Wide), StringComparison.Ordinal) ? RowsForm.Wide : RowsForm.Float;
            bool convert = form == RowsForm.Decode && DecodeConverts(p, features, specific);
            var sb = new StringBuilder(form == RowsForm.Float ? (t_asyncCopy ? $".version {header.Version("7.0")}\n.target {header.Target(TensorCoreTarget)}\n.address_size 64\n" : $".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n")
                : GenerationHeader(header, form == RowsForm.Dot, convert, specific));
            int words = DescribedModuleTables(sb, p);
            bool direct = kind.EndsWith("_direct", StringComparison.Ordinal), many = kind.StartsWith("_many", StringComparison.Ordinal);
            var epilogue = kind == EpilogueSuffix(Epilogue.Gated) ? Epilogue.Gated : kind == EpilogueSuffix(Epilogue.AddNorm) ? Epilogue.AddNorm : Epilogue.None;
            DescribedRows(sb, p, align, pairs, rows, words, many, epilogue, direct, sizes, form, convert);
            return (DescribedRowsName(p, align, pairs, rows, kind, sizes), sb.ToString());
        }
        finally
        {
            t_asyncCopy = before;
        }
    }

    // The fused residual and norm's own shared memory: each output's square (the block's rows of W at most by the rows of x),
    // the last block's tree of a partial sum a thread, and its flag.
    private static int DescribedNormBytes(int rows, RowsSizes sizes) => 4 * sizes.Warps * sizes.Rows * rows + 4 * sizes.Threads + 16;

    /// <summary>The fused variants' names of the rows product (few rows): the gate/up pair's act(gate) · up, a product's residual and RMS norm.</summary>
    internal static string DescribedFusedName(DescribedPlan p, int align, bool pairs, int rows, Epilogue epilogue) =>
        DescribedRowsName(p, align, pairs, rows) + EpilogueSuffix(epilogue);

    /// <summary>Dynamic shared memory of the tensor-core product in tile shape <paramref name="shape"/> (NarrowTiles): the tables, two x stages and two W stages.</summary>
    internal static int DescribedMmaShared(DescribedPlan p, int align, int shape) =>
        DescribedTablesBytes(p) + 2 * NarrowTiles[shape].RowsX * DescribedXRow + 2 * NarrowTiles[shape].RowsW * DescribedRow(DescribedMmaSpan(p) / p.PatternValues * p.PatternBytes, align).Stride;

    /// <summary>
    /// The module of a plan's kernels: the rows products (and, for few rows, their fused variants whose shared memory fits
    /// <paramref name="sharedLimit"/>, the device's most a block may take), the tensor-core products (a float32 plan, x in
    /// pairs) of the kinds <paramref name="features"/> has, the widening of x to float64 (a wide plan). Copies into shared
    /// memory are cp.async where the features have it, else a load and a store; the module declares sm_80 where any of
    /// its instructions needs it (cp.async, the mma shapes, ldmatrix), else sm_50 as the main module does.
    /// </summary>
    internal static (DescribedKernel[] Kernels, string Source) DescribedModule(PtxHeader header, DescribedPlan p, int align, bool pairs, int sharedLimit = int.MaxValue,
        CudaFeatures features = CudaFeatures.Every)
    {
        bool before = t_asyncCopy;
        t_asyncCopy = (features & CudaFeatures.AsyncCopy) != 0;
        try
        {
            return DescribedModuleText(header, p, align, pairs, sharedLimit, features);
        }
        finally
        {
            t_asyncCopy = before;
        }
    }

    /// <summary>
    /// The module of a plan's fused gate/up tile (a prompt's pair: CudaBackend.PromptGated.cs): the narrow product in tile
    /// shape <paramref name="shape"/> and variant <paramref name="variant"/> (no stream-k) over a gate and an up weight with
    /// act(gate) · up of activation <paramref name="activation"/> as its epilogue (DescribedNarrow's `gated`), in the
    /// described module's header, tables and copies for <paramref name="features"/>; no kernel where the plan has no narrow
    /// lane, the shape has no pair form, the device lacks the int8 tensor cores or ldmatrix, the pragma's variant is asked
    /// without the pragma, or its shared memory passes <paramref name="sharedLimit"/>.
    /// </summary>
    internal static (DescribedKernel[] Kernels, string Source) DescribedNarrowGatedModule(PtxHeader header, DescribedPlan p, int align, int shape, int variant, int activation,
        int sharedLimit, CudaFeatures features)
    {
        bool before = t_asyncCopy;
        t_asyncCopy = (features & CudaFeatures.AsyncCopy) != 0;
        try
        {
            bool throughput = (variant & NarrowThroughput) != 0;
            bool takes = (features & (CudaFeatures.MmaInt8 | CudaFeatures.LoadMatrix)) == (CudaFeatures.MmaInt8 | CudaFeatures.LoadMatrix) && p.NarrowChunk > 0
                && NarrowPairs(shape) && (variant & NarrowStreamed) == 0 && activation is >= 0 and <= 3 && (!throughput || (features & CudaFeatures.MmaThroughput) != 0)
                && DescribedNarrowShared(p, align, shape) <= sharedLimit;
            var sb = new StringBuilder($".version {header.Version(throughput ? "9.3" : "7.0")}\n.target {header.Target(TensorCoreTarget)}\n.address_size 64\n");
            if (!takes)
            {
                return ([], sb.ToString());
            }

            int tableWords = DescribedModuleTables(sb, p);
            if (p.NarrowTable is { } table)
            {
                sb.AppendLine(CultureInfo.InvariantCulture, $".const .align 4 .b8 described_narrow[{table.Length}] = {{{string.Join(", ", table.Select(v => ((byte)v).ToString(CultureInfo.InvariantCulture)))}}};");
            }

            int start = sb.Length;
            DescribedNarrow(sb, p, align, tableWords, shape, variant, activation);
            return ([Declared(sb, start, DescribedNarrowGatedName(p, align, shape, variant, activation), DescribedRole.NarrowGated, shape * NarrowVariants + variant,
                DescribedNarrowShared(p, align, shape))], sb.ToString());
        }
        finally
        {
            t_asyncCopy = before;
        }
    }

    // Whether the described kernels being generated on this thread copy by cp.async (DescribedModule's features).
    [ThreadStatic]
    private static bool t_asyncCopy;

    /// <summary>How the tensor-core product of a kind takes x: one term of float16 (each row in its power of two) or of bfloat16.</summary>
    internal static XRounding MmaRounding(bool half) => new(half ? XForm.Float16 : XForm.BFloat16, 1);

    /// <summary>How the whole-byte integer product takes x: one int8 digit a block of 32.</summary>
    internal static XRounding IntRounding => new(XForm.Int8Blocks, 1);

    /// <summary>What a kernel of a described module is to the lanes (CudaBackend's DescribedFunctions: one slot each).</summary>
    internal enum DescribedRole : byte
    {
        Rows, RowsDirect, RowsMany, RowsManyDirect, RowsGated, RowsAddNorm, Mma, Pack, HalfMma, HalfPack, Widen, Gather, Quant, Int, Narrow, Tile, Float4Quant,
        Float4Mma,

        /// <summary>The term product's (PtxKernels.TermTile.cs): a tile shape split over the grid's z or stream-k.</summary>
        Terms,

        /// <summary>The generation module's (DescribedGenerationModule): the rows product's dp4a and decode forms, staged and direct.</summary>
        Dot, DotDirect, Decode, DecodeDirect,

        /// <summary>The float4 lane's module (Float4Module): the residual and norm, and the gated activation, rounding x to its digits as they write it.</summary>
        Float4Norm, Float4Gated,

        /// <summary>The gradient module's (DescribedGradientModule): the input's gradient through the stored weight, dx += dy · W.</summary>
        Gradient,

        /// <summary>The fused gate/up tile's module (DescribedNarrowGatedModule): the narrow product of a gate and an up weight with act(gate) · up as its epilogue.</summary>
        NarrowGated,

        /// <summary>The generation module's (DescribedGenerationModule): the rows product's words form (RowsForm.Words), staged and direct.</summary>
        Words, WordsDirect,

        /// <summary>The generation module's: the rows product's wide form (RowsForm.Wide), reading the weights where they lie.</summary>
        WideDirect,

        /// <summary>The generation module's: the wide form with x staged in shared memory (RowsForm.WideShared).</summary>
        WideSharedDirect,
    }

    /// <summary>
    /// A kernel a described module declares, as its generator made it: its name, its role and place among its role's (the
    /// index of its rows in DescribedRowCounts, its tile shape, or a narrow kernel's shape · NarrowVariants + variant; 0 for
    /// the rest), its parameters and the dynamic shared memory it takes at most.
    /// </summary>
    internal readonly record struct DescribedKernel(string Name, DescribedRole Role, int Index, int Parameters, int SharedBytes);

    // The kernel the generator appended to `sb` since `start` (one .entry): its parameters counted in its declaration.
    private static DescribedKernel Declared(StringBuilder sb, int start, string name, DescribedRole role, int index, int sharedBytes)
    {
        string text = sb.ToString(start, sb.Length - start);
        var entries = Entries(text);
        if (entries is not [var entry] || entry.Name != name || entry.Parameters is not { } parameters)
        {
            throw new InvalidOperationException($"The described generator appended {entries.Count} kernels where it made {name} alone.");
        }

        return new DescribedKernel(name, role, index, CountParams(text.AsSpan(parameters)), sharedBytes);
    }

    private static (DescribedKernel[] Kernels, string Source) DescribedModuleText(PtxHeader header, DescribedPlan p, int align, bool pairs, int sharedLimit, CudaFeatures features)
    {
        bool matrix = (features & CudaFeatures.LoadMatrix) != 0;
        // A kernel no lane can offer is not made: the tensor-core products and the whole-byte integer product only where the
        // plan's gate admits the rounding of x they take (DescribedPlan.Admits; the lanes offered by the same test).
        bool bf16 = matrix && (features & CudaFeatures.MmaBFloat16) != 0 && p.Admits(MmaRounding(false));
        bool f16 = matrix && (features & CudaFeatures.MmaHalf) != 0 && p.Admits(MmaRounding(true));
        bool int8 = matrix && (features & CudaFeatures.MmaInt8) != 0;
        bool rowsRead = p.RowsReason is null;                              // (a plane of digits: the integer lanes alone)
        var floatShapes = Enumerable.Range(0, PromptTiles).Where(s => rowsRead && !p.Wide && pairs && p.Factors.Length == 0 && DescribedMmaShared(p, align, s) <= sharedLimit).ToArray();
        bool mma = floatShapes.Length > 0 && (bf16 && p.ExactBFloat16 || f16 && p.ExactHalf);
        bool whole = int8 && p.IntegerBytes > 0 && pairs && align == 16 && DescribedIntShared(p) <= sharedLimit && p.Admits(IntRounding);
        // The few-rows tile (FewTile) only where the integer lanes are the plan's only ones (no rows product for few rows).
        var shapes = Enumerable.Range(0, NarrowTiles.Length).Where(s => int8 && p.NarrowChunk > 0 && pairs && DescribedNarrowShared(p, align, s) <= sharedLimit
            && (s < PromptTiles || !rowsRead)).ToArray();
        bool narrow = shapes.Length > 0;
        bool throughput = narrow && (features & CudaFeatures.MmaThroughput) != 0;
        // The least ISA and target the module's instructions need (the loader raises both to the driver's and the device's):
        // PTX 9.3 where a kernel carries the mma_throughput pragma.
        bool newer = t_asyncCopy || mma || whole || narrow;
        var sb = new StringBuilder(newer ? $".version {header.Version(throughput ? "9.3" : "7.0")}\n.target {header.Target(TensorCoreTarget)}\n.address_size 64\n" : $".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n");
        int tableWords = DescribedModuleTables(sb, p);
        var words = new int[tableWords];
        var kernels = new List<DescribedKernel>();
        int start = sb.Length;
        void Made(string name, DescribedRole role, int index, int sharedBytes)
        {
            kernels.Add(Declared(sb, start, name, role, index, sharedBytes));
            start = sb.Length;
        }

        for (int r = 0; r < (rowsRead ? DescribedRowCounts.Length : 0); r++)
        {
            int rows = DescribedRowCounts[r];
            DescribedRows(sb, p, align, pairs, rows, words.Length);
            Made(DescribedRowsName(p, align, pairs, rows), DescribedRole.Rows, r, DescribedRowsShared(p, align, rows));
            if (rows <= TypedGemvRows[^1])
            {
                DescribedRows(sb, p, align, pairs, rows, words.Length, direct: true);
                Made(DescribedRowsName(p, align, pairs, rows) + "_direct", DescribedRole.RowsDirect, r, DescribedRowsShared(p, align, rows, direct: true));
                DescribedRows(sb, p, align, pairs, rows, words.Length, many: true);
                Made(DescribedRowsName(p, align, pairs, rows) + "_many", DescribedRole.RowsMany, r, DescribedRowsShared(p, align, rows));
                DescribedRows(sb, p, align, pairs, rows, words.Length, many: true, direct: true);
                Made(DescribedRowsName(p, align, pairs, rows) + "_many_direct", DescribedRole.RowsManyDirect, r, DescribedRowsShared(p, align, rows, direct: true));
                foreach (var epilogue in new[] { Epilogue.Gated, Epilogue.AddNorm })
                {
                    if (DescribedRowsShared(p, align, rows, epilogue) <= sharedLimit)
                    {
                        DescribedRows(sb, p, align, pairs, rows, words.Length, epilogue: epilogue);
                        Made(DescribedFusedName(p, align, pairs, rows, epilogue), epilogue == Epilogue.Gated ? DescribedRole.RowsGated : DescribedRole.RowsAddNorm, r,
                            DescribedRowsShared(p, align, rows, epilogue));
                    }
                }
            }
        }

        if (mma && bf16 && p.ExactBFloat16)
        {
            foreach (int shape in floatShapes)
            {
                DescribedMma(sb, p, align, words.Length, shape);
                Made(DescribedMmaName(p, align, shape), DescribedRole.Mma, shape, DescribedMmaShared(p, align, shape));
            }

            DescribedPack(sb, p, align);
            Made(DescribedPackName(p, align), DescribedRole.Pack, 0, 0);
        }

        if (mma && f16 && p.ExactHalf)
        {
            foreach (int shape in floatShapes)
            {
                DescribedMma(sb, p, align, words.Length, shape, half: true);
                Made(DescribedHalfMmaName(p, align, shape), DescribedRole.HalfMma, shape, DescribedMmaShared(p, align, shape));
            }

            DescribedHalfPack(sb, p, align);
            Made(DescribedHalfPackName(p, align), DescribedRole.HalfPack, 0, 0);
        }

        if (p.Wide)
        {
            DescribedWiden(sb, p, align, pairs);
            Made(DescribedWidenName(p, align, pairs), DescribedRole.Widen, 0, 0);
        }

        // The float tile in every module of a plan it reads: its loads as wide as the module's rows' alignment lets them be.
        if (DescribedTileReads(p) && align >= p.Description.Bytes)
        {
            for (int shape = 0; shape < DescribedTiles.Length; shape++)
            {
                DescribedTile(sb, p, align, shape);
                Made(DescribedTileName(p, align, shape), DescribedRole.Tile, shape, 0);
            }
        }

        if ((rowsRead || p.NarrowRadix is not null && p.NarrowChunk > 0) && DescribedGatherShared(p, 32) <= sharedLimit)
        {
            // The lookup's blocks the most threads whose shared memory fits (its launch measures fewer: CudaBackend's MeasureGather).
            int threads = DescribedGatherThreads;
            while (threads > 32 && DescribedGatherShared(p, threads) > sharedLimit)
            {
                threads /= 2;
            }

            DescribedGather(sb, p, align, pairs, words.Length);
            Made(DescribedGatherName(p, align, pairs), DescribedRole.Gather, 0, DescribedGatherShared(p, threads));
        }

        if (whole || narrow)
        {
            DescribedQuant(sb, p);
            Made(DescribedQuantName(p), DescribedRole.Quant, 0, 0);
        }

        if (whole)
        {
            DescribedInt(sb, p);
            Made(DescribedIntName(p), DescribedRole.Int, 0, DescribedIntShared(p));
        }

        if (narrow)
        {
            if (p.NarrowTable is { } table)
            {
                sb.AppendLine(CultureInfo.InvariantCulture, $".const .align 4 .b8 described_narrow[{table.Length}] = {{{string.Join(", ", table.Select(v => ((byte)v).ToString(CultureInfo.InvariantCulture)))}}};");
            }

            foreach (int shape in shapes)
            {
                for (int variant = 0; variant < NarrowVariants; variant++)
                {
                    if (((variant & NarrowThroughput) == 0 || throughput) && ((variant & NarrowStreamed) == 0 || NarrowTiles[shape].SplitWarps == 1 && !NarrowTiles[shape].Direct))
                    {
                        DescribedNarrow(sb, p, align, words.Length, shape, variant);
                        Made(DescribedNarrowName(p, align, shape, variant), DescribedRole.Narrow, shape * NarrowVariants + variant, DescribedNarrowShared(p, align, shape));
                    }
                }
            }
        }

        return ([.. kernels], sb.ToString());
    }

    // A module's shared memory and the plan's tables: the tables a block copies (DescribedPlan.TableWords: the code's and
    // the factors' held in shared memory, each in its narrowest exact form) as one constant array, and a 9 to 16-bit code's
    // table in its narrowest exact form where it is read through the cache (described_book: no copy of it a block). Returns
    // the constant array's words.
    private static int DescribedModuleTables(StringBuilder sb, DescribedPlan p)
    {
        sb.AppendLine();
        sb.AppendLine(".extern .shared .align 16 .b8 described_smem[];");
        var words = p.TableWords;
        if (words.Length > 0)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $".const .align 4 .b32 described_tables[{words.Length}] = {{{string.Join(", ", words.Select(w => w.ToString(CultureInfo.InvariantCulture)))}}};");
        }

        if (p.BookBytes is { } book)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $".global .align 16 .b8 described_book[{book.Length}] = {{{string.Join(", ", book.Select(v => ((byte)v).ToString(CultureInfo.InvariantCulture)))}}};");
        }
        else if (p.BookHalfwords is { } halfwords)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $".global .align 16 .b16 described_book[{halfwords.Length}] = {{{string.Join(", ", halfwords.Select(w => w.ToString(CultureInfo.InvariantCulture)))}}};");
        }
        else if (p.BookWords is { } bookWords)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $".global .align 16 .b32 described_book[{bookWords.Length}] = {{{string.Join(", ", bookWords.Select(w => w.ToString(CultureInfo.InvariantCulture)))}}};");
        }

        // A plane of digits' table (NarrowRadix), declared before every kernel that reads it (the lookup's and the narrow product's).
        if (p.NarrowRadix is { } radix)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $".global .align 16 .b64 described_radix[{radix.Length}] = {{{string.Join(", ", radix.Select(v => v.ToString(CultureInfo.InvariantCulture)))}}};");
        }

        sb.AppendLine();
        return words.Length;
    }

    // A kernel body's instructions with registers named as it asks for them (declared once it is written). `prefix`: a
    // part of each register's name after the %, for instructions written into a kernel that names its own registers.
    private sealed class DescribedEmit(string prefix = "")
    {
        private readonly StringBuilder _s = new();
        private readonly string _e = "%" + prefix + "e", _f32 = "%" + prefix + "f", _w64 = "%" + prefix + "w", _g64 = "%" + prefix + "g", _q = "%" + prefix + "q",
            _s16 = "%" + prefix + "s", _c8 = "%" + prefix + "c";
        private int _b, _f, _w, _g, _p, _h, _c, _label;

        public string B() => R(_e, _b++);

        public string F() => R(_f32, _f++);

        public string W() => R(_w64, _w++);

        public string G() => R(_g64, _g++);

        public string P() => R(_q, _p++);

        public string H() => R(_s16, _h++);

        // An 8-bit register (declared only where one is asked for).
        public string C() => R(_c8, _c++);

        public string Label(string name) => string.Create(CultureInfo.InvariantCulture, $"{name}_{_label++}");

        public void L(FormattableString line) => _s.Append("    ").AppendLine(line.ToString(CultureInfo.InvariantCulture));

        /// <summary>Whether the kernel places its own wait for the kernels before it (<see cref="Wait"/>): it opens with EntryOpen(ownWait: true).</summary>
        public bool Waits { get; private set; }

        /// <summary>The kernel's wait for the kernels before it, here (WaitPoint: after reads of what no kernel writes).</summary>
        public void Wait()
        {
            Waits = true;
            _s.Append("    ").AppendLine(WaitPoint);
        }

        public void Mark(string label) => _s.Append(label).AppendLine(":");

        // Instructions and labels as their generator wrote them (GatedActivationText with this kernel's registers), as they are.
        public void Block(string text) => _s.AppendLine(text);

        public string Declarations() => string.Create(CultureInfo.InvariantCulture,
            $"    .reg .b32 {_e}<{Math.Max(1, _b)}>;\n    .reg .f32 {_f32}<{Math.Max(1, _f)}>;\n    .reg .b64 {_w64}<{Math.Max(1, _w)}>;\n    .reg .f64 {_g64}<{Math.Max(1, _g)}>;\n    .reg .pred {_q}<{Math.Max(1, _p)}>;\n    .reg .b16 {_s16}<{Math.Max(1, _h)}>;\n")
            + (_c > 0 ? string.Create(CultureInfo.InvariantCulture, $"    .reg .b8 {_c8}<{_c}>;\n") : "");

        // The instructions written since the last take (for a kernel that splices them among its own).
        public string Take()
        {
            string text = _s.ToString();
            _s.Clear();
            return text;
        }

        public override string ToString() => _s.ToString();

        // Whether this kernel's copies into shared memory are cp.async (DescribedModule's features), else loads and stores.
        public bool Async { get; } = t_asyncCopy;

        // A copy of `bytes` (16 or 4) bytes at global `src` into shared `dst`, of which the first `size` (a register, or a
        // number) are read and the rest written as zeros, where `guard` holds (null: always). cp.async (`cache`: cg or ca)
        // where the device has it; else a load the thread waits for (none where size is 0; a window of 16 aligned bytes
        // lies in one granule of the allocation, so a load of it with any byte inside reads mapped memory), its bytes past
        // size zeroed, and a store.
        public void Copy(string? guard, string dst, string src, int bytes, string size, string cache = "cg")
        {
            string at = guard is null ? "" : $"@{guard} ";
            if (Async)
            {
                L($"{at}cp.async.{cache}.shared.global [{dst}], [{src}], {bytes}, {size};");
                return;
            }

            int words = bytes / 4;
            var v = new string[words];
            for (int i = 0; i < words; i++)
            {
                v[i] = B();
                L($"mov.b32 {v[i]}, 0;");
            }

            string regs = words == 1 ? v[0] : "{" + string.Join(", ", v) + "}", op = words == 1 ? "u32" : $"v{words}.u32";
            bool whole = size == bytes.ToString(CultureInfo.InvariantCulture);
            string? read = guard;
            if (!whole)
            {
                read = P();
                L($"setp.ne.u32 {read}, {size}, 0;");
                if (guard is not null)
                {
                    L($"and.pred {read}, {read}, {guard};");
                }
            }

            L($"{(read is null ? "" : $"@{read} ")}ld.global.{op} {regs}, [{src}];");
            if (!whole)
            {
                string all = B();
                L($"mov.b32 {all}, -1;");
                for (int i = 0; i < words; i++)
                {
                    string left = B(), keep = B();
                    L($"sub.s32 {left}, {size}, {4 * i};");
                    L($"max.s32 {left}, {left}, 0;");
                    L($"min.s32 {left}, {left}, 4;");
                    L($"shl.b32 {left}, {left}, 3;");
                    L($"shl.b32 {keep}, {all}, {left};");                   // a shift of 32 gives 0: every byte kept
                    L($"not.b32 {keep}, {keep};");
                    L($"and.b32 {v[i]}, {v[i]}, {keep};");
                }
            }

            L($"{at}st.shared.{op} [{dst}], {regs};");
        }

        // The end of a stage's copies (cp.async.commit_group), and the wait until all but the last `pending` stages have
        // landed (cp.async.wait_group): nothing where the copies are loads and stores (they land before the thread goes on).
        public void Commit()
        {
            if (Async)
            {
                L($"cp.async.commit_group;");
            }
        }

        public void WaitGroup(int pending)
        {
            if (Async)
            {
                L($"cp.async.wait_group {pending};");
            }
        }

        // A per-thread constant of t (0 .. 3): `values[t]`, by a product where they are a multiple of t, else selections;
        // null where every thread's is 0.
        public string? OfThread(string t, int[] values)
        {
            if (values.All(v => v == 0))
            {
                return null;
            }

            string r = B();
            if (values[0] == 0 && values.Select((v, i) => (v, i)).All(x => x.v == values[1] * x.i))
            {
                L($"mul.lo.u32 {r}, {t}, {values[1]};");
                return r;
            }

            L($"mov.u32 {r}, {values[0]};");
            for (int i = 1; i < 4; i++)
            {
                string q = P();
                L($"setp.eq.u32 {q}, {t}, {i};");
                L($"selp.u32 {r}, {values[i]}, {r}, {q};");
            }

            return r;
        }

        // A float32 or float64 immediate.
        public static string Immediate(double value, bool wide) => wide
            ? string.Create(CultureInfo.InvariantCulture, $"0d{BitConverter.DoubleToUInt64Bits(value):X16}")
            : string.Create(CultureInfo.InvariantCulture, $"0f{BitConverter.SingleToUInt32Bits((float)value):X8}");
    }

    // One pattern block's values for this thread of one weight row, decoded in registers from its staged bytes: each
    // plane's fields from `planeBase[p] + origin` (the row's staged pattern block plus the thread's offset of the plane),
    // the factors from `groupBase + origin`; a load of 1, 2, 4 or 8 bytes as the bases' alignment allows, each kept for
    // the values that read the same bytes.
    // `maxShift`: each plane's largest bit offset of a thread's fields from thread 0's (null: the plan's, MaxDeltaShift);
    // `within`, `factorWithin`: the thread's offset of its values' place in their codebook entry and in each factor's vector
    // (DescribedPlan.WithinDeltas; null: 0).
    private sealed class DescribedBlock(DescribedEmit e, DescribedPlan plan, string[] planeBase, string groupBase, int origin, int[] planeAlign, int groupAlign,
        string?[] deltaShift, string? codeTable, string?[] factorTables, int[]? maxShift = null, string? within = null, string?[]? factorWithin = null, string space = "shared")
    {
        private readonly List<(int Which, int Start, int Width, string Reg)> _loads = [];
        // Each group's factors and products as first read, at the group's index (the plan's Groups), made then.
        private readonly (string? S, string? B)?[] _groups = new (string? S, string? B)?[plan.Groups.Length];
        private readonly (string? Scale, string? Min)?[] _products = new (string? Scale, string? Min)?[plan.Groups.Length];

        private int MaxShift(int plane) => maxShift?[plane] ?? plan.MaxDeltaShift(plane);

        // Bytes [b, b + count) of base `which` (a plane, or -1: the factors') in one register: the register, the bit of byte b in it, whether it is 64-bit.
        private (string Reg, int Bit, bool Wide) Bytes(int which, int b, int count)
        {
            foreach (var (w, start, width, reg) in _loads)
            {
                if (w == which && start <= b && b + count <= start + width)
                {
                    return (reg, 8 * (b - start), width == 8);
                }
            }

            string address = which < 0 ? groupBase : planeBase[which];
            int align = which < 0 ? groupAlign : planeAlign[which];
            for (int width = count > 4 ? 8 : 4; width >= count; width /= 2)
            {
                int start = b / width * width;
                if (width <= align && b + count <= start + width)
                {
                    string reg = width == 8 ? e.W() : e.B();
                    string op = width switch { 1 => "u8", 2 => "u16", 4 => "u32", _ => "u64" };
                    e.L($"ld.{space}.{op} {reg}, [{address}+{origin + start}];");
                    _loads.Add((which, start, width, reg));
                    return (reg, 8 * (b - start), width == 8);
                }
            }

            // Not aligned for one load: the bytes in the widest aligned pieces the alignment allows (one at a time at worst).
            bool wide = count > 4;
            string into = wide ? e.W() : e.B();
            e.L($"mov.{(wide ? "b64" : "b32")} {into}, 0;");
            for (int j = 0; j < count;)
            {
                int piece = 1;
                while (piece * 2 <= Math.Min(align, 4) && j + piece * 2 <= count && (origin + b + j) % (piece * 2) == 0)
                {
                    piece *= 2;
                }

                string one = e.B();
                e.L($"ld.{space}.{(piece switch { 1 => "u8", 2 => "u16", _ => "u32" })} {one}, [{address}+{origin + b + j}];");
                if (wide)
                {
                    string w64 = e.W();
                    e.L($"cvt.u64.u32 {w64}, {one};");
                    e.L($"shl.b64 {w64}, {w64}, {8 * j};");
                    e.L($"or.b64 {into}, {into}, {w64};");
                }
                else
                {
                    e.L($"bfi.b32 {into}, {one}, {into}, {8 * j}, {8 * piece};");
                }

                j += piece;
            }

            _loads.Add((which, b, count, into));
            return (into, 0, wide);
        }

        /// <summary>Bytes [b, b + count) of plane `plane` loaded now (at most 8), for the fields read after to take their parts of.</summary>
        public void Hold(int plane, int b, int count) => _ = Bytes(plane, b, count);

        // A field's bits in a 32-bit register (a 64-bit field: its 64-bit register), sign-extended where `signed`.
        private string FieldBits(DescribedPlan.Field f, bool signed)
        {
            int count = (f.Shift + MaxShift(f.Plane) + f.Bits + 7) / 8;
            var (reg, bit, wide) = Bytes(f.Plane, f.Byte, count);
            if (f.Bits == 64)
            {
                return reg;
            }

            string at = (bit + f.Shift).ToString(CultureInfo.InvariantCulture);
            if (deltaShift[f.Plane] is { } shift)
            {
                at = e.B();
                e.L($"add.u32 {at}, {shift}, {bit + f.Shift};");
            }

            string field = e.B();
            if (wide)
            {
                string w64 = e.W();
                e.L($"bfe.{(signed ? "s64" : "u64")} {w64}, {reg}, {at}, {f.Bits};");
                e.L($"cvt.u32.u64 {field}, {w64};");
            }
            else if (f.Bits == 32 && at == "0")
            {
                return reg;
            }
            else
            {
                e.L($"bfe.{(signed ? "s32" : "u32")} {field}, {reg}, {at}, {f.Bits};");
            }

            return field;
        }

        // An integer field's number (float32) straight from its loaded bytes, where it lies at a fixed bit `at` of a 32-bit
        // register with at + bits <= 23: its bits masked in place under the exponent whose unit there is 1 (2^(23 - at): a
        // signed field's top bit flipped, the code plus 2^(bits - 1)) read as the float 2^(23 - at) + u, less 2^(23 - at)
        // (and the flip's 2^(bits - 1)): the code exactly, by one logical operation and one subtraction, no field extraction
        // and no conversion. Null where the field does not lie so (a thread's own bit offset, a 64-bit load, too high a bit).
        private string? WholeNumber(DescribedPlan.Field f, bool signed)
        {
            if (deltaShift[f.Plane] is not null || f.Bits > 22)
            {
                return null;
            }

            int count = (f.Shift + MaxShift(f.Plane) + f.Bits + 7) / 8;
            var (reg, bit, wide) = Bytes(f.Plane, f.Byte, count);
            int at = bit + f.Shift;
            if (wide || at + f.Bits > 23)
            {
                return null;
            }

            uint mask = ((1u << f.Bits) - 1) << at, top = ((uint)(150 - at) << 23) | (signed ? 1u << (at + f.Bits - 1) : 0u);
            string word = e.B(), asFloat = e.F(), number = e.F();
            e.L($"and.b32 {word}, {reg}, {mask};");
            e.L($"{(signed ? "xor" : "or")}.b32 {word}, {word}, {top};");
            e.L($"mov.b32 {asFloat}, {word};");
            double less = Math.ScaleB(1.0, 23 - at) + (signed ? Math.ScaleB(1.0, f.Bits - 1) : 0);
            e.L($"sub.rn.f32 {number}, {asFloat}, {DescribedEmit.Immediate(less, false)};");
            return number;
        }

        // The number of bits `bits` read as `read` (float32; float64 for a wide read); a table's through `held` (its numbers'
        // narrowest exact form) and its shared copy at `table`, or the global array at `table` (`book`).
        private string Number(string bits, DescribedPlan.Read read, int width, string? table, DescribedPlan.HeldTable? held, bool book = false)
        {
            string f;
            switch (read)
            {
                case DescribedPlan.Read.Signed or DescribedPlan.Read.Unsigned:
                    f = e.F();
                    if (width <= (read == DescribedPlan.Read.Signed ? 23 : 22))
                    {
                        // An integer v in [-2^22, 2^22) added to 1.5 · 2^23's bits is 1.5 · 2^23 + v as a float (its ulp
                        // there is 1), less 1.5 · 2^23: v exactly, by an integer add and a float subtraction at the full
                        // rate, not a conversion's.
                        string biased = e.B(), asFloat = e.F();
                        e.L($"add.s32 {biased}, {bits}, {MagicBits};");
                        e.L($"mov.b32 {asFloat}, {biased};");
                        e.L($"sub.rn.f32 {f}, {asFloat}, {DescribedEmit.Immediate(MagicValue, false)};");
                        return f;
                    }

                    e.L($"cvt.rn.f32.{(read == DescribedPlan.Read.Signed ? "s32" : "u32")} {f}, {bits};");
                    return f;
                case DescribedPlan.Read.High or DescribedPlan.Read.Float32:
                    f = e.F();
                    if (width < 32)
                    {
                        string high = e.B();
                        e.L($"shl.b32 {high}, {bits}, {32 - width};");
                        bits = high;
                    }

                    e.L($"mov.b32 {f}, {bits};");
                    return f;
                case DescribedPlan.Read.Half:
                    string h = e.H();
                    f = e.F();
                    e.L($"cvt.u16.u32 {h}, {bits};");
                    e.L($"cvt.f32.f16 {f}, {h};");
                    return f;
                case DescribedPlan.Read.Table:
                    return book ? BookEntry(bits, table!) : HeldEntry(bits, held!, table);
                case DescribedPlan.Read.WideSigned or DescribedPlan.Read.WideUnsigned:
                    f = e.G();
                    e.L($"cvt.rn.f64.{(read == DescribedPlan.Read.WideSigned ? "s32" : "u32")} {f}, {bits};");
                    return f;
                case DescribedPlan.Read.Long or DescribedPlan.Read.ULong:
                    f = e.G();
                    e.L($"cvt.rn.f64.{(read == DescribedPlan.Read.Long ? "s64" : "u64")} {f}, {bits};");
                    return f;
                default:
                    f = e.G();
                    e.L($"mov.b64 {f}, {bits};");
                    return f;
            }
        }

        // Group g's factors: S the product of its scales (null: none), B the code offset times S less (or plus) the product of
        // its minimums (null: 0), float32; float64 for a wide plan.
        private (string? S, string? B) Factors(int g)
        {
            if (_groups[g] is { } known)
            {
                return known;
            }

            var (scale, min) = ScaleAndMin(g);
            double offset = plan.Description.CodeOffset;
            bool added = plan.Description.MinsAdded;
            string? sum = null;
            if (min is not null)
            {
                sum = e.F();
                if (offset != 0)
                {
                    string signedMin = min;
                    if (!added)
                    {
                        signedMin = e.F();
                        e.L($"neg.f32 {signedMin}, {min};");
                    }

                    e.L($"fma.rn.f32 {sum}, {scale ?? DescribedEmit.Immediate(1, false)}, {DescribedEmit.Immediate(offset, false)}, {signedMin};");
                }
                else if (added)
                {
                    e.L($"mov.f32 {sum}, {min};");
                }
                else
                {
                    e.L($"neg.f32 {sum}, {min};");
                }
            }
            else if (offset != 0)
            {
                if (scale is null)
                {
                    sum = DescribedEmit.Immediate(offset, plan.Wide);
                }
                else
                {
                    sum = e.F();
                    e.L($"mul.rn.f32 {sum}, {scale}, {DescribedEmit.Immediate(offset, false)};");
                }
            }

            if (plan.Wide)
            {
                if (scale is not null)
                {
                    string wideScale = e.G();
                    e.L($"cvt.f64.f32 {wideScale}, {scale};");
                    scale = wideScale;
                }

                if (sum is not null && !sum.StartsWith("0d", StringComparison.Ordinal))
                {
                    string wideSum = e.G();
                    e.L($"cvt.f64.f32 {wideSum}, {sum};");
                    sum = wideSum;
                }
            }

            _groups[g] = (scale, sum);
            return (scale, sum);
        }

        /// <summary>
        /// Four values' codes (<paramref name="four"/>[i]: value i's fields, by plane, the first the lowest bits) as the
        /// bytes of one register: where each plane's four fields lie in four consecutive bytes at one bit (no thread's own
        /// bit offset), one load a plane shifted and masked at once; else each field by itself.
        /// </summary>
        public string CodeWord(DescribedPlan.Field[][] four)
        {
            int planes = four[0].Length;
            bool together = Enumerable.Range(0, planes).All(q => MaxShift(q) == 0 && deltaShift[q] is null
                && Enumerable.Range(0, 4).All(i => four[i][q].Byte == four[0][q].Byte + i && four[i][q].Shift == four[0][q].Shift && four[0][q].Shift + four[0][q].Bits <= 8));
            string? word = null;
            if (together)
            {
                for (int q = 0; q < planes; q++)
                {
                    var f = four[0][q];
                    var (reg, bit, wide) = Bytes(q, f.Byte, 4);
                    string part = e.B();
                    if (wide)
                    {
                        string w64 = e.W();
                        e.L($"shr.b64 {w64}, {reg}, {bit + f.Shift};");
                        e.L($"cvt.u32.u64 {part}, {w64};");
                    }
                    else
                    {
                        e.L($"shr.b32 {part}, {reg}, {bit + f.Shift};");
                    }

                    string masked = e.B();
                    e.L($"and.b32 {masked}, {part}, {0x01010101u * (uint)((1 << f.Bits) - 1)};");
                    if (f.Low > 0)
                    {
                        string up = e.B();
                        e.L($"shl.b32 {up}, {masked}, {f.Low};");
                        masked = up;
                    }

                    if (word is null)
                    {
                        word = masked;
                    }
                    else
                    {
                        string joined = e.B();
                        e.L($"or.b32 {joined}, {word}, {masked};");
                        word = joined;
                    }
                }

                return word!;
            }

            word = e.B();
            e.L($"mov.b32 {word}, 0;");
            for (int i = 0; i < 4; i++)
            {
                string code = FieldBits(four[i][0], false);
                for (int q = 1; q < planes; q++)
                {
                    string field = FieldBits(four[i][q], false), joined = e.B();
                    e.L($"bfi.b32 {joined}, {field}, {code}, {four[i][q].Low}, {four[i][q].Bits};");
                    code = joined;
                }

                string into = e.B();
                e.L($"bfi.b32 {into}, {code}, {word}, {8 * i}, 8;");
                word = into;
            }

            return word;
        }

        /// <summary>A value's code from its planes' fields (the first the lowest bits): a codebook's, its entry's index.</summary>
        public string CodeOf(DescribedPlan.Field[] fields)
        {
            string code = FieldBits(fields[0], false);
            for (int q = 1; q < fields.Length; q++)
            {
                string field = FieldBits(fields[q], false), joined = e.B();
                e.L($"bfi.b32 {joined}, {field}, {code}, {fields[q].Low}, {fields[q].Bits};");
                code = joined;
            }

            return code;
        }

        /// <summary>Group g's product of its scales (null: none) and of its minimums (null: none), float32, each read from its bits.</summary>
        public (string? Scale, string? Min) ScaleAndMin(int g)
        {
            if (_products[g] is { } known)
            {
                return known;
            }

            var pieces = plan.Groups[g];
            string? scale = null, min = null;
            for (int q = 0; q < plan.Factors.Length; q++)
            {
                var factor = plan.Factors[q];
                if (factor.Width > 1)
                {
                    continue;                                             // a vector factor: each value's own (Value)
                }

                string number = FactorNumber(pieces[q], q, null);
                ref string? product = ref factor.Min ? ref min : ref scale;
                if (product is null)
                {
                    product = number;
                }
                else
                {
                    string times = e.F();
                    e.L($"mul.rn.f32 {times}, {product}, {number};");
                    product = times;
                }
            }

            _products[g] = (scale, min);
            return (scale, min);
        }

        // Factor q's number from its pieces (its bias added): a vector factor's, its entry's value at `place` (thread 0's
        // place, plus the thread's offset).
        private string FactorNumber(DescribedPlan.Piece[] pieces, int q, int? place)
        {
            var factor = plan.Factors[q];
            {
                string bits = "";
                foreach (var piece in pieces)
                {
                    var (reg, bit, wide) = Bytes(-1, piece.Byte, 1);
                    string part = e.B();
                    if (wide)
                    {
                        string w64 = e.W();
                        e.L($"bfe.u64 {w64}, {reg}, {bit + piece.Shift}, {piece.Bits};");
                        e.L($"cvt.u32.u64 {part}, {w64};");
                    }
                    else
                    {
                        e.L($"bfe.u32 {part}, {reg}, {bit + piece.Shift}, {piece.Bits};");
                    }

                    if (bits.Length == 0)
                    {
                        bits = part;
                        continue;
                    }

                    string joined = e.B();
                    e.L($"bfi.b32 {joined}, {part}, {bits}, {piece.Low}, {piece.Bits};");
                    bits = joined;
                }

                if (factor.Signed && factor.Bits < 32)
                {
                    string extended = e.B();
                    e.L($"bfe.s32 {extended}, {bits}, 0, {factor.Bits};");
                    bits = extended;
                }

                string number = place is { } at ? Entry(bits, factor.Width, at, factorWithin?[q], factorTables[q], factor.Held, book: false)
                    : Number(bits, factor.Read, factor.Bits, factorTables[q], factor.Held);
                if (factor.Bias != 0)
                {
                    string biased = e.F();
                    e.L($"add.rn.f32 {biased}, {number}, {DescribedEmit.Immediate(factor.Bias, false)};");
                    number = biased;
                }

                return number;
            }
        }

        // A codebook's value: entry `bits`'s value at `place` (+ the thread's offset `delta`) of its `width`, from `table` (the
        // global array's, `book`) or as `held` holds it.
        private string Entry(string bits, int width, int place, string? delta, string? table, DescribedPlan.HeldTable? held, bool book = true)
        {
            if (!book && held is { Held: DescribedPlan.Held.Signs })
            {
                return SignEntry(bits, place, delta, held, table);
            }

            string index = e.B();
            e.L($"mad.lo.u32 {index}, {bits}, {width}, {place};");
            if (delta is not null)
            {
                e.L($"add.u32 {index}, {index}, {delta};");
            }

            return book ? BookEntry(index, table!) : HeldEntry(index, held!, table);
        }

        // Entry `index`'s number of a table held as `held` (DescribedPlan.HeldTable: its narrowest exact form), in float32:
        // float32 words, float16s, int16s or int8s from its shared copy at `table` (a 32-bit shared address), an int8 of words
        // in registers picked by a byte permute, or a float's bits made by arithmetic; an int8 or int16 made float32 exactly
        // (WholeLines), a float16 by its conversion (exact).
        private string HeldEntry(string index, DescribedPlan.HeldTable held, string? table)
        {
            string f;
            switch (held.Held)
            {
                case DescribedPlan.Held.Floats:
                    return SharedEntry(index, table!);
                case DescribedPlan.Held.Bytes:
                    string address = e.B(), value = e.B();
                    e.L($"add.u32 {address}, {index}, {table};");
                    e.L($"ld.shared.s8 {value}, [{address}];");
                    return Whole(value, held.Shift);
                case DescribedPlan.Held.Halves or DescribedPlan.Held.Shorts:
                    string at = e.B();
                    e.L($"shl.b32 {at}, {index}, 1;");
                    e.L($"add.u32 {at}, {at}, {table};");
                    if (held.Held == DescribedPlan.Held.Shorts)
                    {
                        string whole = e.B();
                        e.L($"ld.shared.s16 {whole}, [{at}];");
                        return Whole(whole, held.Shift);
                    }

                    string half = e.H();
                    f = e.F();
                    e.L($"ld.shared.b16 {half}, [{at}];");
                    e.L($"cvt.f32.f16 {f}, {half};");
                    return f;
                case DescribedPlan.Held.Permute:
                    string picked = e.B(), selector = e.B(), other = e.B(), high = e.P();
                    string[] words = [e.B(), e.B(), e.B(), e.B()];
                    foreach (string line in PermuteLines(held.Bytes!, index, picked, words, selector, other, high))
                    {
                        e.L($"{line}");
                    }

                    return Whole(picked, held.Shift);
                default:
                    f = e.F();
                    string bits = e.B(), sign = e.B(), fix = e.P();
                    foreach (string line in FloatBitsLines(held, index, f, bits, sign, fix))
                    {
                        e.L($"{line}");
                    }

                    return f;
            }
        }

        // An int8 or int16 in a 32-bit register (sign extended) times 2^-shift in float32, exactly.
        private string Whole(string value, int shift)
        {
            string scratch = e.B(), f = e.F();
            foreach (string line in WholeLines(value, f, shift, scratch))
            {
                e.L($"{line}");
            }

            return f;
        }

        // A codebook of signs' value (DescribedPlan.Held.Signs): bit `place` (+ the thread's offset `delta`) of entry `bits`'s
        // mask (the code itself where every entry's mask is its code, else its byte of the shared copy at `table`) as float32's
        // sign of 1: the table's ±1 exactly.
        private string SignEntry(string bits, int place, string? delta, DescribedPlan.HeldTable held, string? table)
        {
            string mask = bits;
            if (held.Masks is not null)
            {
                string address = e.B();
                mask = e.B();
                e.L($"add.u32 {address}, {bits}, {table};");
                e.L($"ld.shared.u8 {mask}, [{address}];");
            }

            string at = place.ToString(CultureInfo.InvariantCulture);
            if (delta is not null)
            {
                at = e.B();
                e.L($"add.u32 {at}, {delta}, {place};");
            }

            string bit = e.B(), word = e.B(), f = e.F();
            e.L($"bfe.u32 {bit}, {mask}, {at}, 1;");
            e.L($"shl.b32 {word}, {bit}, 31;");
            e.L($"or.b32 {word}, {word}, 1065353216;");                        // 0x3F800000: 1
            e.L($"mov.b32 {f}, {word};");
            return f;
        }

        // A factor table's number `index` in float32, from its shared copy at `table` (a 32-bit shared address).
        private string SharedEntry(string index, string table)
        {
            string address = e.B(), f = e.F();
            e.L($"shl.b32 {address}, {index}, 2;");
            e.L($"add.u32 {address}, {address}, {table};");
            e.L($"ld.shared.f32 {f}, [{address}];");
            return f;
        }

        // The code table's number `index` in float32, read where the module's global array holds it (`book`, a 64-bit
        // address) through the cache: an int8 or int16 times 2^-BookShift, a float16, or a float32 word.
        private string BookEntry(string index, string book)
        {
            string wide = e.W(), address = e.W(), f = e.F();
            e.L($"cvt.u64.u32 {wide}, {index};");
            if (plan.BookHalfwords is not null)
            {
                e.L($"shl.b64 {wide}, {wide}, 1;");
                e.L($"add.u64 {address}, {wide}, {book};");
                if (plan.BookHalves)
                {
                    string h = e.H();
                    e.L($"ld.global.nc.b16 {h}, [{address}];");
                    e.L($"cvt.f32.f16 {f}, {h};");
                    return f;
                }

                string whole = e.B();
                e.L($"ld.global.nc.s16 {whole}, [{address}];");
                e.L($"cvt.rn.f32.s32 {f}, {whole};");
                if (plan.BookShift != 0)
                {
                    string scaled = e.F();
                    e.L($"mul.rn.f32 {scaled}, {f}, {DescribedEmit.Immediate(Math.ScaleB(1.0, -plan.BookShift), false)};");
                    f = scaled;
                }

                return f;
            }

            if (plan.BookBytes is not null)
            {
                string b = e.B();
                e.L($"add.u64 {address}, {wide}, {book};");
                e.L($"ld.global.nc.s8 {b}, [{address}];");
                e.L($"cvt.rn.f32.s32 {f}, {b};");
                if (plan.BookShift != 0)
                {
                    string scaled = e.F();
                    e.L($"mul.rn.f32 {scaled}, {f}, {DescribedEmit.Immediate(Math.ScaleB(1.0, -plan.BookShift), false)};");
                    f = scaled;
                }

                return f;
            }

            e.L($"shl.b64 {wide}, {wide}, 2;");
            e.L($"add.u64 {address}, {wide}, {book};");
            e.L($"ld.global.nc.f32 {f}, [{address}];");
            return f;
        }

        // The next slot's number where the last Value read two of an entry's bytes at once (Paired), else -1.
        private int _pairedIndex = -1;
        private string _pairedNumber = "";

        // Whether slot `index` and the next read the same entry at adjacent places, the first at an even byte of an entry of
        // the global array's bytes (a codebook's values 2t and 2t + 1): both from one 16-bit load.
        private bool Paired(int index) =>
            plan.BookGlobal && plan.BookBytes is not null && plan.Description.Code.Width % 2 == 0 && index % 2 == 0 && index + 1 < plan.Slots.Length
            && plan.Slots[index].Within % 2 == 0 && plan.Slots[index + 1].Within == plan.Slots[index].Within + 1
            && plan.Slots[index].Fields.SequenceEqual(plan.Slots[index + 1].Fields) && plan.WithinDeltas.All(d => d % 2 == 0);

        /// <summary>Slot <paramref name="index"/>'s value in a register (float32; float64 for a wide plan).</summary>
        /// <summary>
        /// Values <paramref name="index"/> and index + 1 as one register of two 16-bit numbers of the tensor-core kind
        /// (<paramref name="half"/>: float16, else bfloat16), straight from their stored bits where they are that kind's
        /// bits: no factors, no codebook, no code offset, each one 16-bit field at bit 0 of one plane at no thread's own
        /// bit, the second the two bytes after the first. Null where they are not.
        /// </summary>
        public string? KindPair(int index, bool half)
        {
            if (plan.Factors.Length != 0 || plan.Description.Code.Width != 1 || plan.Description.CodeOffset != 0 || plan.Description.Code.Bits != 16
                || plan.CodeRead != (half ? DescribedPlan.Read.Half : DescribedPlan.Read.High)
                || plan.Slots[index].Fields is not [var first] || plan.Slots[index + 1].Fields is not [var second]
                || first.Plane != second.Plane || first.Shift != 0 || second.Shift != 0 || first.Bits != 16 || second.Bits != 16
                || second.Byte != first.Byte + 2 || deltaShift[first.Plane] is not null || MaxShift(first.Plane) != 0)
            {
                return null;
            }

            var (reg, bit, wide) = Bytes(first.Plane, first.Byte, 4);
            if (!wide && bit == 0)
            {
                return reg;
            }

            string word = e.B();
            if (wide)
            {
                string shifted = e.W();
                e.L($"shr.b64 {shifted}, {reg}, {bit};");
                e.L($"cvt.u32.u64 {word}, {shifted};");
            }
            else
            {
                e.L($"shr.b32 {word}, {reg}, {bit};");
            }

            return word;
        }
        public string Value(int index)
        {
            var slot = plan.Slots[index];
            if (_pairedIndex == index)
            {
                _pairedIndex = -1;
                return Factored(slot, _pairedNumber);
            }

            bool signed = plan.CodeRead is DescribedPlan.Read.Signed or DescribedPlan.Read.WideSigned;
            if (slot.Fields.Length == 1 && plan.Description.Code.Width == 1 && plan.CodeRead is DescribedPlan.Read.Signed or DescribedPlan.Read.Unsigned
                && WholeNumber(slot.Fields[0], signed) is { } whole)
            {
                return Factored(slot, whole);
            }

            string code;
            if (slot.Fields.Length == 1)
            {
                code = FieldBits(slot.Fields[0], signed);
            }
            else
            {
                code = FieldBits(slot.Fields[0], false);
                for (int i = 1; i < slot.Fields.Length; i++)
                {
                    string field = FieldBits(slot.Fields[i], false), joined = e.B();
                    e.L($"bfi.b32 {joined}, {field}, {code}, {slot.Fields[i].Low}, {slot.Fields[i].Bits};");
                    code = joined;
                }

                if (signed)
                {
                    string extended = e.B();
                    e.L($"bfe.s32 {extended}, {code}, 0, {plan.Description.Code.Bits};");
                    code = extended;
                }
            }

            string number;
            if (Paired(index))
            {
                // The entry's two bytes at once: this slot's the low byte, the next slot's the high one.
                string at = e.B(), wide = e.W(), address = e.W(), pair = e.B(), low = e.B(), high = e.B(), f0 = e.F(), f1 = e.F();
                e.L($"mad.lo.u32 {at}, {code}, {plan.Description.Code.Width}, {slot.Within};");
                if (within is not null)
                {
                    e.L($"add.u32 {at}, {at}, {within};");
                }

                e.L($"cvt.u64.u32 {wide}, {at};");
                e.L($"add.u64 {address}, {wide}, {codeTable};");
                e.L($"ld.global.nc.u16 {pair}, [{address}];");
                e.L($"bfe.s32 {low}, {pair}, 0, 8;");
                e.L($"bfe.s32 {high}, {pair}, 8, 8;");
                e.L($"cvt.rn.f32.s32 {f0}, {low};");
                e.L($"cvt.rn.f32.s32 {f1}, {high};");
                if (plan.BookShift != 0)
                {
                    string s0 = e.F(), s1 = e.F(), unit = DescribedEmit.Immediate(Math.ScaleB(1.0, -plan.BookShift), false);
                    e.L($"mul.rn.f32 {s0}, {f0}, {unit};");
                    e.L($"mul.rn.f32 {s1}, {f1}, {unit};");
                    (f0, f1) = (s0, s1);
                }

                (number, _pairedIndex, _pairedNumber) = (f0, index + 1, f1);
            }
            else
            {
                number = plan.Description.Code.Width > 1 ? Entry(code, plan.Description.Code.Width, slot.Within, within, codeTable, plan.CodeHeld, plan.BookGlobal)
                    : Number(code, plan.CodeRead, plan.Description.Code.Bits, codeTable, plan.CodeHeld, plan.BookGlobal);
            }

            return Factored(slot, number);
        }

        /// <summary>Slot <paramref name="index"/>'s value from its code's number <paramref name="number"/> decoded elsewhere (the decode form's).</summary>
        public string Factor(int index, string number) => Factored(plan.Slots[index], number);

        // A slot's value from its code's number: its vector factors, then its group's scale and offset.
        private string Factored(DescribedPlan.Slot slot, string number)
        {
            for (int q = 0; q < plan.Factors.Length; q++)
            {
                if (plan.Factors[q].Width > 1)
                {
                    // A vector factor (a codebook scale: a sign mask's ±1): this value's own, times the code's number.
                    string factor = FactorNumber(plan.Groups[slot.Group][q], q, slot.FactorWithin![q]), times = e.F();
                    e.L($"mul.rn.f32 {times}, {number}, {factor};");
                    number = times;
                }
            }

            var (scale, sum) = Factors(slot.Group);
            string type = plan.Wide ? "f64" : "f32";
            if (scale is null && sum is null)
            {
                return number;
            }

            string value = plan.Wide ? e.G() : e.F();
            if (scale is null)
            {
                e.L($"add.rn.{type} {value}, {number}, {sum};");
            }
            else if (sum is null)
            {
                e.L($"mul.rn.{type} {value}, {number}, {scale};");
            }
            else
            {
                e.L($"fma.rn.{type} {value}, {number}, {scale}, {sum};");
            }

            return value;
        }
    }

    // Copies the plan's tables (`words` 32-bit entries) from constant memory into the first bytes of shared memory: each
    // thread every `threads`-th entry, then a barrier.
    private static void DescribedTables(DescribedEmit e, string tid, string smem, int words, int threads) =>
        DescribedTables(e, tid, smem, words, threads.ToString(CultureInfo.InvariantCulture));

    // The same, the block's threads in a register (or an immediate).
    private static void DescribedTables(DescribedEmit e, string tid, string smem, int words, string threads)
    {
        if (words == 0)
        {
            return;
        }

        string i = e.B(), p = e.P(), at = e.B(), value = e.B(), address = e.B(), table = e.W(), wideAt = e.W();
        string loop = e.Label("TABLES"), done = e.Label("TABLES_DONE");
        e.L($"mov.u64 {table}, described_tables;");
        e.L($"mov.u32 {i}, {tid};");
        e.Mark(loop);
        e.L($"setp.ge.u32 {p}, {i}, {words};");
        e.L($"@{p} bra {done};");
        e.L($"shl.b32 {at}, {i}, 2;");
        e.L($"cvt.u64.u32 {wideAt}, {at};");
        e.L($"add.u64 {wideAt}, {wideAt}, {table};");
        e.L($"ld.const.b32 {value}, [{wideAt}];");
        e.L($"add.u32 {address}, {smem}, {at};");
        e.L($"st.shared.b32 [{address}], {value};");
        e.L($"add.u32 {i}, {i}, {threads};");
        e.L($"bra {loop};");
        e.Mark(done);
        e.L($"bar.sync 0;");
    }

    // The tables' addresses: the code's (its shared copy's, a 32-bit register, or the global array's, a 64-bit one), then
    // each factor's shared copy's; null where a table has none (none, or its numbers made in registers: DescribedPlan.Held).
    private static (string? Code, string?[] Factors) DescribedTableBases(DescribedEmit e, DescribedPlan p, string smem)
    {
        string? code = null;
        if (p.CodeTableAt == 0)
        {
            code = smem;
        }
        else if (p.CodeTableAt > 0)
        {
            code = e.B();
            e.L($"add.u32 {code}, {smem}, {p.CodeTableAt};");
        }
        else if (p.BookGlobal)
        {
            code = e.W();
            e.L($"mov.u64 {code}, described_book;");
        }

        var factors = new string?[p.Factors.Length];
        for (int q = 0; q < p.Factors.Length; q++)
        {
            if (p.FactorTableAt[q] >= 0)
            {
                factors[q] = e.B();
                e.L($"add.u32 {factors[q]}, {smem}, {p.FactorTableAt[q]};");
            }
        }

        return (code, factors);
    }

    // The thread's offset of each plane (null: 0), its shift (null: 0) and the planes' alignment there.
    private static (string?[] Bytes, string?[] Shifts, int[] Align) DescribedDeltas(DescribedEmit e, DescribedPlan p, string t, int align)
    {
        int planes = p.Description.Planes.Count;
        var bytes = new string?[planes];
        var shifts = new string?[planes];
        var aligns = new int[planes];
        for (int q = 0; q < planes; q++)
        {
            bytes[q] = e.OfThread(t, p.DeltaBytes[q]);
            shifts[q] = e.OfThread(t, p.DeltaShifts[q]);
            aligns[q] = Math.Min(Math.Min(align, 16), p.DeltaAlign(q));
        }

        return (bytes, shifts, aligns);
    }

    // The same in the integer lane's reading (NarrowDeltaBytes, NarrowDeltaShifts): the dp4a form's; `wide`, its wide reading's
    // (WideDeltaBytes, WideDeltaShifts: RowsForm.Wide).
    private static (string?[] Bytes, string?[] Shifts, int[] Align) DescribedNarrowDeltas(DescribedEmit e, DescribedPlan p, string t, int align, bool wide = false)
    {
        int planes = p.Description.Planes.Count;
        var bytes = new string?[planes];
        var shifts = new string?[planes];
        var aligns = new int[planes];
        for (int q = 0; q < planes; q++)
        {
            bytes[q] = e.OfThread(t, (wide ? p.WideDeltaBytes : p.NarrowDeltaBytes)[q]);
            shifts[q] = e.OfThread(t, (wide ? p.WideDeltaShifts : p.NarrowDeltaShifts)[q]);
            aligns[q] = Math.Min(Math.Min(align, 16), wide ? p.WideDeltaAlign(q) : p.NarrowDeltaAlign(q));
        }

        return (bytes, shifts, aligns);
    }

    // A table of at most 16 int8s looked up by the four codes in `codes`' bytes (each below the table's length) at once:
    // its entries as four words, the codes' three low bits as one selector, a byte permute over entries 0 - 7 and one
    // over 8 - 15, each byte then taken from the second where its code's bit 3 is set (a table of 8 or fewer: one permute).
    private static string PermuteLookup(DescribedEmit e, string codes, sbyte[] table)
    {
        var words = new uint[4];
        for (int i = 0; i < table.Length; i++)
        {
            words[i / 4] |= (uint)(byte)table[i] << (8 * (i % 4));
        }

        string sel = e.B(), low = e.B();
        e.L($"and.b32 {sel}, {codes}, 7;");
        for (int b = 1; b < 4; b++)
        {
            string piece = e.B(), joined = e.B();
            e.L($"shr.b32 {piece}, {codes}, {4 * b};");
            e.L($"and.b32 {piece}, {piece}, {7 << (4 * b)};");
            e.L($"or.b32 {joined}, {sel}, {piece};");
            sel = joined;
        }

        var entries = new string[table.Length <= 8 ? 2 : 4];
        for (int i = 0; i < entries.Length; i++)
        {
            entries[i] = e.B();
            e.L($"mov.b32 {entries[i]}, 0x{words[i]:X8};");
        }

        e.L($"prmt.b32 {low}, {entries[0]}, {entries[1]}, {sel};");
        if (table.Length <= 8)
        {
            return low;
        }

        string high = e.B(), mask = e.B(), result = e.B();
        e.L($"prmt.b32 {high}, {entries[2]}, {entries[3]}, {sel};");
        e.L($"shr.b32 {mask}, {codes}, 3;");
        e.L($"and.b32 {mask}, {mask}, 16843009;");                           // 0x01010101: each code's bit 3
        e.L($"mul.lo.u32 {mask}, {mask}, 255;");
        e.L($"lop3.b32 {result}, {low}, {high}, {mask}, 0xD8;");               // (low & ~mask) | (high & mask)
        return result;
    }

    // The thread's offset of its values' place in their codebook entry and in each vector factor's (null: 0, or not a codebook).
    private static (string? Within, string?[] FactorWithin) DescribedWithin(DescribedEmit e, DescribedPlan p, string t) =>
        (p.Description.Code.Width > 1 ? e.OfThread(t, p.WithinDeltas) : null,
            [.. p.Factors.Select((f, q) => f.Width > 1 ? e.OfThread(t, p.FactorWithinDeltas[q]) : null)]);

    // Each plane's base for a row's pattern block at `block`: the block plus the thread's offset of the plane.
    private static string[] DescribedPlaneBases(DescribedEmit e, string?[] deltaBytes, string block)
    {
        var bases = new string[deltaBytes.Length];
        for (int q = 0; q < bases.Length; q++)
        {
            bases[q] = block;
            if (deltaBytes[q] is { } delta)
            {
                bases[q] = e.B();
                e.L($"add.u32 {bases[q]}, {block}, {delta};");
            }
        }

        return bases;
    }

    // The 16-byte cp.async copies of a staged row's window: each copy (rr, cc) of `rows` rows of `chunks` chunks, from
    // `count` copies a thread (`threads` threads), with row rr at n0 + rr of W (rows past n not copied), its address, the
    // row's end and the copy's place in a stage. `distinct` rows of W where fewer than `rows`: staged row rr is W's row n0
    // + rr % distinct, at the span rr / distinct of the turn's (`spanBytes` apart). `second` (a pair of weights, each warp
    // `pairRows` staged rows): staged row rr of warp rr / pairRows, place p = rr % pairRows, is the first weight's row
    // where p < pairRows / 2, else the second's, row n0 + (rr / pairRows) · pairRows / 2 + p % (pairRows / 2) of it.
    private static (string Valid, string At, string End, string Dst)[] DescribedCopies(DescribedEmit e, string thread, int threads, int rows, int chunks, int stride,
        string first, string n, string lastRow, string rb, string w, int distinct = 0, int spanBytes = 0, string? second = null, int pairRows = 0)
    {
        int count = (rows * chunks + threads - 1) / threads;
        var copies = new (string, string, string, string)[count];
        bool turned = distinct > 0 && distinct < rows;
        for (int j = 0; j < count; j++)
        {
            string index = e.B(), rr = e.B(), cc = e.B(), valid = e.P(), inside = e.P(), r = e.B(), at = e.W(), end = e.W(), dst = e.B(), ccBytes = e.W();
            e.L($"add.u32 {index}, {thread}, {threads * j};");
            e.L($"div.u32 {rr}, {index}, {chunks};");
            e.L($"rem.u32 {cc}, {index}, {chunks};");
            e.L($"setp.lt.u32 {valid}, {index}, {rows * chunks};");
            string own = rr, weight = w;
            if (turned)
            {
                own = e.B();
                e.L($"rem.u32 {own}, {rr}, {distinct};");
            }

            if (second is not null)
            {
                string place = e.B(), upper = e.P(), base0 = e.W();
                own = e.B();
                e.L($"div.u32 {own}, {rr}, {pairRows};");
                e.L($"mul.lo.u32 {own}, {own}, {pairRows / 2};");
                e.L($"rem.u32 {place}, {rr}, {pairRows / 2};");
                e.L($"add.u32 {own}, {own}, {place};");
                e.L($"rem.u32 {place}, {rr}, {pairRows};");
                e.L($"setp.ge.u32 {upper}, {place}, {pairRows / 2};");
                e.L($"selp.b64 {base0}, {second}, {w}, {upper};");
                weight = base0;
            }

            e.L($"add.u32 {r}, {first}, {own};");
            e.L($"setp.lt.u32 {inside}, {r}, {n};");
            e.L($"and.pred {valid}, {valid}, {inside};");
            e.L($"min.u32 {r}, {r}, {lastRow};");
            e.L($"mul.wide.u32 {at}, {r}, {rb};");
            e.L($"add.u64 {at}, {at}, {weight};");
            e.L($"cvt.u64.u32 {end}, {rb};");
            e.L($"add.u64 {end}, {end}, {at};");
            e.L($"mul.wide.u32 {ccBytes}, {cc}, 16;");
            e.L($"add.u64 {at}, {at}, {ccBytes};");
            if (turned)
            {
                string which = e.B(), past = e.W();
                e.L($"div.u32 {which}, {rr}, {distinct};");
                e.L($"mul.wide.u32 {past}, {which}, {spanBytes};");
                e.L($"add.u64 {at}, {at}, {past};");
            }

            e.L($"mul.lo.u32 {dst}, {rr}, {stride};");
            e.L($"shl.b32 {cc}, {cc}, 4;");
            e.L($"add.u32 {dst}, {dst}, {cc};");
            copies[j] = (valid, at, end, dst);
        }

        return copies;
    }

    // Issues the copies of the span at byte `spanAt` of each row (a 64-bit register) into the stage at `stage`: each chunk
    // of the row's 16-byte window from the span's first byte rounded down; bytes past the row zero (src-size).
    private static void DescribedIssue(DescribedEmit e, (string Valid, string At, string End, string Dst)[] copies, string spanAt, string stage)
    {
        foreach (var (valid, at, end, dst) in copies)
        {
            string src = e.W(), left = e.W(), size = e.B(), to = e.B();
            e.L($"add.u64 {src}, {at}, {spanAt};");
            e.L($"and.b64 {src}, {src}, -16;");
            e.L($"sub.s64 {left}, {end}, {src};");
            e.L($"max.s64 {left}, {left}, 0;");
            e.L($"min.s64 {left}, {left}, 16;");
            e.L($"cvt.u32.u64 {size}, {left};");
            e.L($"add.u32 {to}, {stage}, {dst};");
            e.Copy(valid, to, src, 16, size);
        }
    }

    // The kernel's parameters loaded: the pointers (global), then the 32-bit values.
    private static (string[] Pointers, string[] Values) DescribedParameters(DescribedEmit e, string[] pointers, string[] values)
    {
        var p = new string[pointers.Length];
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = e.W();
            e.L($"ld.param.u64 {p[i]}, [{pointers[i]}];");
        }

        for (int i = 0; i < p.Length; i++)
        {
            e.L($"cvta.to.global.u64 {p[i]}, {p[i]};");
        }

        var v = new string[values.Length];
        for (int i = 0; i < v.Length; i++)
        {
            v[i] = e.B();
            e.L($"ld.param.u32 {v[i]}, [{values[i]}];");
        }

        return (p, v);
    }

    // The rows product: y [m, n] = x [m, k] · Wᵀ for up to `rows` rows of x a
    // block (the grid's y over chunks of rows), W n rows of p_rb bytes as stored. A warp stages its spans of 8 weight rows
    // (DescribedSpan pattern blocks a span) into its two shared stages in turn; lane (g, t) reads weight row g's values of
    // each step at 2t + 0, 1, 8, 9, with x's values there (pairs where k is even). Each lane's sums in k's order; the four
    // lanes added by a butterfly; the 8 warps' sums added in warp order by one thread an output. With `epilogue` (few rows,
    // not `many`): Gated, a gate/up pair's same rows (p_w the gate's, p_w1 the up's), each lane decoding both rows' values
    // against x's one load, each output's two sums as their own launches add them, then act(gate) · up (p_act: 0 SiLU,
    // 1 tanh GELU, 2 ReLU, as gated_act_f32 computes it) stored into p_h, neither product stored; AddNorm, each output's
    // residual + y (p_r) in registers, stored into p_sum, its square kept: the block's squares of each row of x added in
    // row order into p_part, then the last block to finish (p_count) adds every block's in block order (a thread's blocks
    // in turn, then a fixed tree) and stores sum · 1 / sqrt(squares / n + eps) · (gain + offset) into p_out, as
    // add_rms_norm_affine_f32 computes it. `form` (RowsForm; the plain product only): Decode, each step's four numbers of
    // a lane decoded at once (`convert`: e2m1 pairs by cvt.rn.bf16x2.e2m1x2, else the table's int8s by byte permutes),
    // the rest as the default's; Dot, lane (g, t) reads weight row g's int8s of each step of 32 at 4t + 0 .. 3 and 16 + 4t
    // + 0 .. 3 (the integer lane's reading: NarrowFields) and x's digits there (p_x their planes [digit][m][p_kp], p_xs
    // the blocks' scales and p_xsum the chunks' code sums, [block or chunk][m rounded up to 4], as DescribedQuant lays them
    // out): each digit's dp4a sums, joined d₁ + d₂ / 254, times the chunk's scale (and its minimum times the chunk's sum
    // of x, by lane t = 0 alone), times x's block scale, into the row's sum.
    // `experts` (ExpertRowsModule; the plain product and the Gated epilogue): a mixture's experts kept as stored, each its
    // own weights (slot j of the launch's ExpertsPerStoredLaunch: p_w{j}, and the up's p_u{j} for Gated) over its own rows
    // of x, grouped by expert as p_off says (offsets[p_first + j] to offsets[p_first + j + 1]: RouteTopK's): the grid's z
    // the launch's expert j, its y the chunks of the expert's rows (a block whose chunk starts past them ends at once),
    // its x the weight rows. The expert's rows are read after the wait for the kernels before (they write the offsets);
    // then the block is the product's over those rows, x and y from the expert's first row, the same instructions and so
    // the same bits as the product over just those rows.
    private static void DescribedRows(StringBuilder sb, DescribedPlan p, int align, bool pairs, int rows, int tableWords, bool many = false, Epilogue epilogue = Epilogue.None,
        bool direct = false, RowsSizes? rowsSizes = null, RowsForm form = RowsForm.Float, bool convert = false, bool experts = false)
    {
        bool dot = form == RowsForm.Dot, xShared = form == RowsForm.WideShared, wideRead = form == RowsForm.Wide || xShared, words = form == RowsForm.Words || wideRead,
            narrowRead = dot || words;
        if (form != RowsForm.Float && (many || epilogue != Epilogue.None || p.Wide))
        {
            throw new ArgumentException("The generation forms are of the plain product of a plan read in float32.", nameof(form));
        }

        if (wideRead && !direct)
        {
            throw new ArgumentException("The wide forms read the weights where they lie.", nameof(form));
        }

        if (experts && (form != RowsForm.Float || many || epilogue == Epilogue.AddNorm))
        {
            throw new ArgumentException("The experts' rows product is the plain product's or the gated pair's.", nameof(experts));
        }

        var e = new DescribedEmit();
        var sizes = rowsSizes ?? RowsSizes.First(p);
        bool wide = p.Wide;
        string ft = wide ? "f64" : "f32";
        int weights = epilogue == Epilogue.Gated ? 2 : 1;
        int eb = wide ? 8 : 4, span = sizes.Span, spanBytes = span * p.PatternBytes;
        var (chunks, stride) = DescribedRow(spanBytes, align);
        // R weight rows a warp, each by H groups of four lanes (group g: row g % R, the H groups' pattern blocks in turn),
        // W warps a block of `threads`.
        int warpRows = sizes.Rows, turns = DescribedRowsBlock / warpRows, blockWarps = sizes.Warps, threads = sizes.Threads;
        int rowsLog = BitOperations.Log2((uint)(blockWarps * warpRows));
        int stages = direct ? 0 : sizes.Stages, stageBytes = DescribedRowsBlock * stride, tables = DescribedTablesBytes(p), redAt = tables + weights * blockWarps * stages * stageBytes;
        int redBytes = blockWarps * warpRows * rows * eb, normAt = redAt + weights * redBytes;

        // p_split: log2 of the warps a group of R weight rows takes (1, 2, 4, ... up to W, measured per shape): the block's
        // W warps are W >> p_split groups, each over its rows' spans; the block W · R >> p_split rows.
        string x, w, y, m, n, k, rb, row0 = e.B(), blockRow0 = e.B(), split = e.B(), rowShift = e.B();
        string xs = "", xsum = "", kp = "";
        string[] ws;
        string act = "", residual = "", sumOut = "", gain = "", normOut = "", partials = "", counter = "", eps = "", offset0 = "";
        if (experts)
        {
            bool gated = epilogue == Epilogue.Gated;
            var (pointers, values) = DescribedParameters(e, ["p_x", "p_off", gated ? "p_h" : "p_y"],
                gated ? ["p_n", "p_k", "p_rb", "p_split", "p_first", "p_act"] : ["p_n", "p_k", "p_rb", "p_split", "p_first"]);
            (x, y, n, k, rb) = (pointers[0], pointers[2], values[0], values[1], values[2]);
            if (gated)
            {
                act = values[5];
            }

            e.L($"mov.u32 {split}, {values[3]};");
            e.L($"mov.u32 {row0}, %ctaid.x;");

            // The launch's expert j: its rows (read once the kernels before have written them), none in this block's chunk
            // the block's end; x and y from its first row; its weights from its slot.
            string j = e.B(), expert = e.B(), firstRow = e.B(), endRow = e.B(), chunk = e.B(), none = e.P();
            string offAt = e.W(), xFrom = e.W(), yFrom = e.W();
            e.Wait();
            e.L($"mov.u32 {j}, %ctaid.z;");
            e.L($"add.u32 {expert}, {values[4]}, {j};");
            e.L($"mul.wide.u32 {offAt}, {expert}, 4;");
            e.L($"add.u64 {offAt}, {offAt}, {pointers[1]};");
            e.L($"ld.global.u32 {firstRow}, [{offAt}];");
            e.L($"ld.global.u32 {endRow}, [{offAt}+4];");
            m = e.B();
            e.L($"sub.u32 {m}, {endRow}, {firstRow};");
            e.L($"mov.u32 {chunk}, %ctaid.y;");
            e.L($"mul.lo.u32 {chunk}, {chunk}, {rows};");
            e.L($"setp.ge.u32 {none}, {chunk}, {m};");
            e.L($"@{none} ret;");
            e.L($"mul.wide.u32 {xFrom}, {firstRow}, {k};");
            e.L($"mul.lo.u64 {xFrom}, {xFrom}, {eb};");
            e.L($"add.u64 {x}, {x}, {xFrom};");
            e.L($"mul.wide.u32 {yFrom}, {firstRow}, {n};");
            e.L($"shl.b64 {yFrom}, {yFrom}, 2;");
            e.L($"add.u64 {y}, {y}, {yFrom};");
            string pick = e.P();
            w = e.W();
            string up = gated ? e.W() : "";
            for (int slot = 0; slot < ExpertsPerStoredLaunch; slot++)
            {
                e.L($"setp.eq.u32 {pick}, {j}, {slot};");
                e.L($"@{pick} ld.param.u64 {w}, [p_w{slot}];");
                if (gated)
                {
                    e.L($"@{pick} ld.param.u64 {up}, [p_u{slot}];");
                }
            }

            e.L($"cvta.to.global.u64 {w}, {w};");
            if (gated)
            {
                e.L($"cvta.to.global.u64 {up}, {up};");
            }

            ws = gated ? [w, up] : [w];
        }
        else if (epilogue == Epilogue.Gated)
        {
            var (pointers, values) = DescribedParameters(e, ["p_x", "p_w", "p_h", "p_w1"], ["p_m", "p_n", "p_k", "p_rb", "p_split", "p_act"]);
            (x, w, y) = (pointers[0], pointers[1], pointers[2]);
            ws = [pointers[1], pointers[3]];
            (m, n, k, rb, act) = (values[0], values[1], values[2], values[3], values[5]);
            e.L($"mov.u32 {split}, {values[4]};");
            e.L($"mov.u32 {row0}, %ctaid.x;");
        }
        else if (epilogue == Epilogue.AddNorm)
        {
            var (pointers, values) = DescribedParameters(e, ["p_x", "p_w", "p_r", "p_sum", "p_gain", "p_out", "p_part", "p_count"],
                ["p_m", "p_n", "p_k", "p_rb", "p_split"]);
            (x, w, y) = (pointers[0], pointers[1], pointers[3]);
            ws = [w];
            (residual, sumOut, gain, normOut, partials, counter) = (pointers[2], pointers[3], pointers[4], pointers[5], pointers[6], pointers[7]);
            (m, n, k, rb) = (values[0], values[1], values[2], values[3]);
            (eps, offset0) = (e.F(), e.F());
            e.L($"ld.param.f32 {eps}, [p_eps];");
            e.L($"ld.param.f32 {offset0}, [p_offset];");
            e.L($"mov.u32 {split}, {values[4]};");
            e.L($"mov.u32 {row0}, %ctaid.x;");
        }
        else if (!many)
        {
            var (pointers, values) = dot ? DescribedParameters(e, ["p_x", "p_w", "p_y", "p_xs", "p_xsum"], ["p_m", "p_n", "p_k", "p_rb", "p_split", "p_kp"])
                : DescribedParameters(e, ["p_x", "p_w", "p_y"], ["p_m", "p_n", "p_k", "p_rb", "p_split"]);
            (x, w, y) = (pointers[0], pointers[1], pointers[2]);
            if (dot)
            {
                (xs, xsum, kp) = (pointers[3], pointers[4], values[5]);
            }

            ws = [w];
            (m, n, k, rb) = (values[0], values[1], values[2], values[3]);
            e.L($"mov.u32 {split}, {values[4]};");
            e.L($"mov.u32 {row0}, %ctaid.x;");
        }
        else
        {
            // A group of up to three weights sharing x (p_n2 0 for two): the block's weight by its index among their blocks.
            var (pointers, values) = DescribedParameters(e, ["p_x", "p_w0", "p_y0", "p_w1", "p_y1", "p_w2", "p_y2"],
                ["p_m", "p_k", "p_rb", "p_n0", "p_n1", "p_n2", "p_split"]);
            (x, m, k, rb) = (pointers[0], values[0], values[1], values[2]);
            (w, y, n) = (pointers[1], pointers[2], values[3]);
            e.L($"mov.u32 {split}, {values[6]};");
            string blockIndex = e.B(), first = e.B(), second = e.B(), p1 = e.P(), p2 = e.P(), perBlock = e.B();
            e.L($"neg.s32 {rowShift}, {split};");
            e.L($"add.s32 {rowShift}, {rowShift}, {rowsLog};");
            e.L($"mov.u32 {perBlock}, 1;");
            e.L($"shl.b32 {perBlock}, {perBlock}, {rowShift};");
            e.L($"sub.u32 {perBlock}, {perBlock}, 1;");
            e.L($"mov.u32 {blockIndex}, %ctaid.x;");
            e.L($"add.u32 {first}, {values[3]}, {perBlock};");
            e.L($"shr.u32 {first}, {first}, {rowShift};");
            e.L($"add.u32 {second}, {values[4]}, {perBlock};");
            e.L($"shr.u32 {second}, {second}, {rowShift};");
            e.L($"add.u32 {second}, {second}, {first};");
            e.L($"setp.ge.u32 {p1}, {blockIndex}, {first};");
            e.L($"setp.ge.u32 {p2}, {blockIndex}, {second};");
            e.L($"@{p1} mov.u64 {w}, {pointers[3]};");
            e.L($"@{p1} mov.u64 {y}, {pointers[4]};");
            e.L($"@{p1} mov.u32 {n}, {values[4]};");
            e.L($"@{p1} sub.u32 {blockIndex}, {blockIndex}, {first};");
            e.L($"@{p2} mov.u64 {w}, {pointers[5]};");
            e.L($"@{p2} mov.u64 {y}, {pointers[6]};");
            e.L($"@{p2} mov.u32 {n}, {values[5]};");
            string less = e.B();
            e.L($"sub.u32 {less}, {second}, {first};");
            e.L($"@{p2} sub.u32 {blockIndex}, {blockIndex}, {less};");
            e.L($"mov.u32 {row0}, {blockIndex};");
            ws = [w];
        }

        string tid = e.B(), lane = e.B(), warp = e.B(), g = e.B(), t = e.B(), xr0 = e.B(), smem = e.B(), group = e.B(), sub = e.B(), warps = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"and.b32 {lane}, {tid}, 31;");
        e.L($"shr.u32 {warp}, {tid}, 5;");
        e.L($"shr.u32 {g}, {lane}, 2;");
        e.L($"and.b32 {t}, {lane}, 3;");
        e.L($"neg.s32 {rowShift}, {split};");
        e.L($"add.s32 {rowShift}, {rowShift}, {rowsLog};");
        e.L($"shl.b32 {blockRow0}, {row0}, {rowShift};");
        e.L($"shr.u32 {group}, {warp}, {split};");
        e.L($"mov.u32 {warps}, 1;");
        e.L($"shl.b32 {warps}, {warps}, {split};");
        e.L($"sub.u32 {sub}, {warps}, 1;");
        e.L($"and.b32 {sub}, {warp}, {sub};");
        e.L($"mad.lo.u32 {row0}, {group}, {warpRows}, {blockRow0};");
        e.L($"mov.u32 {xr0}, %ctaid.y;");
        e.L($"mul.lo.u32 {xr0}, {xr0}, {rows};");
        e.L($"mov.u32 {smem}, described_smem;");
        DescribedTables(e, tid, smem, tableWords, threads);
        var (codeTable, factorTables) = DescribedTableBases(e, p, smem);

        // The group's row in the warp (gr) and its turn among the row's groups (gh), where a row takes more than one group.
        string gr = g, gh = "";
        if (turns > 1)
        {
            (gr, gh) = (e.B(), e.B());
            e.L($"and.b32 {gr}, {g}, {warpRows - 1};");
            e.L($"shr.u32 {gh}, {g}, {BitOperations.Log2((uint)warpRows)};");
        }

        // Pattern blocks a row, spans a row (a warp's turn of `turns` spans where a row takes more than one group).
        string blocks = e.B(), spans = e.B();
        e.L($"add.u32 {blocks}, {k}, {p.PatternValues - 1};");
        e.L($"div.u32 {blocks}, {blocks}, {p.PatternValues};");
        e.L($"add.u32 {spans}, {blocks}, {span * turns - 1};");
        e.L($"div.u32 {spans}, {spans}, {span * turns};");

        // This lane's weight row (clamped into the matrix: rows past n read row n - 1 and are not written).
        string own = e.B(), last = e.B();
        e.L($"add.u32 {own}, {row0}, {gr};");
        e.L($"sub.u32 {last}, {n}, 1;");
        e.L($"min.u32 {own}, {own}, {last};");
        var ownAt = new string[weights];
        var copies = new (string Valid, string At, string End, string Dst)[weights][];
        for (int wi = 0; wi < weights; wi++)
        {
            ownAt[wi] = e.W();
            e.L($"mul.wide.u32 {ownAt[wi]}, {own}, {rb};");
            e.L($"add.u64 {ownAt[wi]}, {ownAt[wi]}, {ws[wi]};");
            copies[wi] = direct ? [] : DescribedCopies(e, lane, 32, DescribedRowsBlock, chunks, stride, row0, n, last, rb, ws[wi], warpRows, spanBytes);
        }

        // The warp's ring of stages (a pair: the gate's, then the up's).
        string ring = e.B();
        e.L($"mul.lo.u32 {ring}, {warp}, {weights * stages * stageBytes};");
        e.L($"add.u32 {ring}, {ring}, {smem};");
        e.L($"add.u32 {ring}, {ring}, {tables};");
        var (deltaByte, deltaShift, planeAlign) = narrowRead ? DescribedNarrowDeltas(e, p, t, align, wideRead) : DescribedDeltas(e, p, t, align);
        var (within, factorWithin) = narrowRead ? ((string?)null, new string?[p.Factors.Length]) : DescribedWithin(e, p, t);
        int[]? narrowShift = narrowRead ? [.. (wideRead ? p.WideDeltaShifts : p.NarrowDeltaShifts).Select(d => d.Max())] : null;

        // The dp4a form: the codebook's global array and the thread's place in an entry (NarrowBook), lane t = 0 (the one
        // that adds a chunk's minimum term), the digits' planes' stride (m · p_kp bytes) and the scales' rows' (ms floats).
        string? bookAt = null, bookWithin = null;
        string isFirst = "", planeBytes = "", msBytes = "";
        if (words && p.NarrowBook)
        {
            // The words form reads a codebook's entries as the dp4a form does.
            bookAt = e.W();
            e.L($"mov.u64 {bookAt}, described_book;");
            bookWithin = e.OfThread(t, p.NarrowWithinDeltas);
        }

        if (dot)
        {
            if (p.NarrowBook)
            {
                bookAt = e.W();
                e.L($"mov.u64 {bookAt}, described_book;");
                bookWithin = e.OfThread(t, p.NarrowWithinDeltas);
            }

            (isFirst, planeBytes, msBytes) = (e.P(), e.W(), e.W());
            string ms = e.B();
            e.L($"setp.eq.u32 {isFirst}, {t}, 0;");
            e.L($"mul.wide.u32 {planeBytes}, {m}, {kp};");
            e.L($"add.u32 {ms}, {m}, 3;");
            e.L($"and.b32 {ms}, {ms}, -4;");
            e.L($"mul.wide.u32 {msBytes}, {ms}, 4;");
        }

        // x's rows of this block (clamped into x: rows past m read row m - 1 and are not written); the dp4a form's codes'
        // rows (p_kp bytes), and its scales' and sums' columns (a float a row).
        var xRow = new string[rows];
        var xsRow = new string[rows];
        var xsumRow = new string[rows];
        string lastX = e.B();
        e.L($"sub.u32 {lastX}, {m}, 1;");
        for (int r = 0; r < rows; r++)
        {
            string xr = e.B();
            xRow[r] = e.W();
            e.L($"add.u32 {xr}, {xr0}, {r};");
            e.L($"min.u32 {xr}, {xr}, {lastX};");
            if (dot)
            {
                (xsRow[r], xsumRow[r]) = (e.W(), e.W());
                e.L($"mul.wide.u32 {xRow[r]}, {xr}, {kp};");
                e.L($"add.u64 {xRow[r]}, {xRow[r]}, {x};");
                e.L($"mul.wide.u32 {xsRow[r]}, {xr}, 4;");
                e.L($"add.u64 {xsumRow[r]}, {xsRow[r]}, {xsum};");
                e.L($"add.u64 {xsRow[r]}, {xsRow[r]}, {xs};");
                continue;
            }

            e.L($"mul.wide.u32 {xRow[r]}, {xr}, {k};");
            e.L($"mul.lo.u64 {xRow[r]}, {xRow[r]}, {eb};");
            e.L($"add.u64 {xRow[r]}, {xRow[r]}, {x};");
        }

        // x's bytes a value at the thread's k; its first value of a step (2t of 16; the dp4a form's 4t of 32). The dp4a
        // form's places of the pattern block being read (DotPlaces).
        int xb = dot ? 1 : eb, firstShift = wideRead ? 3 : narrowRead ? 2 : 1;
        string[] xsAt = [], xsumAt = [];
        string[][] xDigit = [];

        // Each row's two sums (the pairs' first values, their second: two FMA chains), added once the spans are done.
        var acc = new string[weights][];
        var acc1 = new string[weights][];
        for (int wi = 0; wi < weights; wi++)
        {
            (acc[wi], acc1[wi]) = (new string[rows], new string[rows]);
            for (int r = 0; r < rows; r++)
            {
                acc[wi][r] = wide ? e.G() : e.F();
                acc1[wi][r] = wide ? e.G() : e.F();
                e.L($"mov.{ft} {acc[wi][r]}, {DescribedEmit.Immediate(0, wide)};");
                e.L($"mov.{ft} {acc1[wi][r]}, {DescribedEmit.Immediate(0, wide)};");
            }
        }

        // Span `which`'s copies into stage offset `so` (each weight's into its own stages).
        void Issue(string which, string so)
        {
            string first = e.W();
            e.L($"mul.wide.u32 {first}, {which}, {spanBytes * turns};");
            for (int wi = 0; wi < weights; wi++)
            {
                string stage = e.B();
                e.L($"add.u32 {stage}, {ring}, {so};");
                if (wi > 0)
                {
                    e.L($"add.u32 {stage}, {stage}, {wi * stages * stageBytes};");
                }

                DescribedIssue(e, copies[wi], first, stage);
            }
        }

        string[] block = [], xAt = [];

        // The wide form with x staged (RowsForm.WideShared): x's rows' and this thread's places in shared memory.
        string[] stagedRow = [], stagedAt = [];
        string[][] planeBase = [];
        string kThread = "";
        if (!direct)
        {
            // The warp's spans i = sub, sub + warps, ... through its ring of `stages` stages: span i read while the next
            // stages - 1 are copied (the first stages - 1 issued before the wait for the kernels before: weights).
            string i = e.B(), so = e.B(), next = e.B(), soNext = e.B(), ahead = e.B(), soAhead = e.B(), any = e.P(), more = e.P(), wrap = e.P();
            string loop = e.Label("SPAN"), end = e.Label("SPANS_DONE"), noIssue = e.Label("NO_ISSUE");
            int ringBytes = stages * stageBytes;
            e.L($"mov.u32 {i}, {sub};");
            e.L($"mov.u32 {so}, 0;");
            for (int a = 0; a < stages - 1; a++)
            {
                string noFirst = e.Label("NO_FIRST"), first = e.B();
                e.L($"mad.lo.u32 {first}, {warps}, {a}, {i};");
                e.L($"setp.ge.u32 {any}, {first}, {spans};");
                e.L($"@{any} bra {noFirst};");
                Issue(first, (a * stageBytes).ToString(CultureInfo.InvariantCulture));
                e.Mark(noFirst);
                e.Commit();
            }

            e.Wait();                                              // x and the outputs after the kernels before
            e.Mark(loop);
            e.L($"setp.ge.u32 {any}, {i}, {spans};");
            e.L($"@{any} bra {end};");
            e.L($"add.u32 {next}, {i}, {warps};");
            e.L($"add.u32 {soNext}, {so}, {stageBytes};");
            e.L($"setp.ge.u32 {wrap}, {soNext}, {ringBytes};");
            e.L($"@{wrap} sub.u32 {soNext}, {soNext}, {ringBytes};");
            e.L($"mad.lo.u32 {ahead}, {warps}, {stages - 1}, {i};");
            e.L($"add.u32 {soAhead}, {so}, {(stages - 1) * stageBytes};");
            e.L($"setp.ge.u32 {wrap}, {soAhead}, {ringBytes};");
            e.L($"@{wrap} sub.u32 {soAhead}, {soAhead}, {ringBytes};");
            e.L($"setp.ge.u32 {more}, {ahead}, {spans};");
            e.L($"@{more} bra {noIssue};");
            Issue(ahead, soAhead);
            e.Mark(noIssue);
            e.Commit();
            e.WaitGroup(stages - 1);
            e.L($"bar.warp.sync -1;");

            // Span i (the group's span of turn i): its pattern blocks j = 0 .. count - 1 at this row's offset in the stage.
            string pb0 = e.B(), count = e.B(), firstWide = e.W();
            if (turns > 1)
            {
                e.L($"mad.lo.u32 {pb0}, {i}, {turns}, {gh};");
                e.L($"mul.lo.u32 {pb0}, {pb0}, {span};");
                e.L($"sub.s32 {count}, {blocks}, {pb0};");
                e.L($"max.s32 {count}, {count}, 0;");
            }
            else
            {
                e.L($"mul.lo.u32 {pb0}, {i}, {span};");
                e.L($"sub.u32 {count}, {blocks}, {pb0};");
            }

            e.L($"min.u32 {count}, {count}, {span};");
            e.L($"mul.wide.u32 {firstWide}, {pb0}, {p.PatternBytes};");
            var rowBase = new string[weights];
            for (int wi = 0; wi < weights; wi++)
            {
                string firstAt = e.W(), offset = e.B();
                rowBase[wi] = e.B();
                e.L($"add.u64 {firstAt}, {firstWide}, {ownAt[wi]};");
                e.L($"cvt.u32.u64 {offset}, {firstAt};");
                e.L($"and.b32 {offset}, {offset}, 15;");
                e.L($"mad.lo.u32 {rowBase[wi]}, {g}, {stride}, {ring};");
                e.L($"add.u32 {rowBase[wi]}, {rowBase[wi]}, {so};");
                e.L($"add.u32 {rowBase[wi]}, {rowBase[wi]}, {offset};");
                if (wi > 0)
                {
                    e.L($"add.u32 {rowBase[wi]}, {rowBase[wi]}, {wi * stages * stageBytes};");
                }
            }

            string j0 = e.B(), blockLoop = e.Label("BLOCK"), blockDone = e.Label("BLOCKS_DONE"), maskedLabel = e.Label("MASKED"), blockNext = e.Label("BLOCK_NEXT");
            e.L($"mov.u32 {j0}, 0;");
            e.Mark(blockLoop);
            e.L($"setp.ge.u32 {any}, {j0}, {count};");
            e.L($"@{any} bra {blockDone};");
            string kIndex = e.B();
            kThread = e.B();
            block = new string[weights];
            planeBase = new string[weights][];
            for (int wi = 0; wi < weights; wi++)
            {
                block[wi] = e.B();
                e.L($"mad.lo.u32 {block[wi]}, {j0}, {p.PatternBytes}, {rowBase[wi]};");
            }

            e.L($"add.u32 {kIndex}, {pb0}, {j0};");
            e.L($"mul.lo.u32 {kIndex}, {kIndex}, {p.PatternValues};");
            e.L($"shl.b32 {kThread}, {t}, {firstShift};");
            e.L($"add.u32 {kThread}, {kThread}, {kIndex};");
            for (int wi = 0; wi < weights; wi++)
            {
                planeBase[wi] = DescribedPlaneBases(e, deltaByte, block[wi]);
            }
            xAt = new string[rows];
            string kBytes = e.W();
            e.L($"mul.wide.u32 {kBytes}, {kThread}, {xb};");
            for (int r = 0; r < rows; r++)
            {
                xAt[r] = e.W();
                e.L($"add.u64 {xAt[r]}, {xRow[r]}, {kBytes};");
            }

            if (dot)
            {
                // x's codes are zeros past k (padded to p_kp): a partial pattern block's values past k add nothing.
                DotPlaces(kIndex);
                RowsBody(false);
            }
            else if (words)
            {
                RowsBody(false);                                       // (rows of whole pattern blocks: WordsTakes)
            }
            else
            {
                string kEnd = e.B(), partial = e.P();
                e.L($"add.u32 {kEnd}, {kIndex}, {p.PatternValues};");
                e.L($"setp.gt.u32 {partial}, {kEnd}, {k};");
                e.L($"@{partial} bra {maskedLabel};");
                RowsBody(false);
                e.L($"bra {blockNext};");
                e.Mark(maskedLabel);
                RowsBody(true);
            }

            e.Mark(blockNext);
            e.L($"add.u32 {j0}, {j0}, 1;");
            e.L($"bra {blockLoop};");
            e.Mark(blockDone);
            e.L($"bar.warp.sync -1;");
            e.L($"mov.u32 {so}, {soNext};");
            e.L($"mov.u32 {i}, {next};");
            e.L($"bra {loop};");
            e.Mark(end);
            e.WaitGroup(0);
        }
        else
        {
            // Direct: the warp's pattern blocks pb = sub, sub + warps, ... read where they lie (through the cache), sizes.Turn
            // a turn (each lane's loads of them in one stretch, the later ones' issued before the first's are used), then
            // the last ones one at a time; rows of whole pattern blocks only (the caller's).
            string pb = e.B(), lastOfTurn = e.B(), anyBlock = e.P();
            string loop = e.Label("DPAIR"), single = e.Label("DSINGLE"), end = e.Label("DBLOCKS_DONE");

            // Pattern block `which`'s addresses (its plane bases, x's at its values), then its values times x's.
            void Direct(string which)
            {
                block = new string[weights];
                planeBase = new string[weights][];
                for (int wi = 0; wi < weights; wi++)
                {
                    block[wi] = e.W();
                    e.L($"mad.wide.u32 {block[wi]}, {which}, {p.PatternBytes}, {ownAt[wi]};");
                    planeBase[wi] = new string[deltaByte.Length];
                    for (int q = 0; q < deltaByte.Length; q++)
                    {
                        planeBase[wi][q] = block[wi];
                        if (deltaByte[q] is { } delta)
                        {
                            string wideDelta = e.W();
                            planeBase[wi][q] = e.W();
                            e.L($"cvt.u64.u32 {wideDelta}, {delta};");
                            e.L($"add.u64 {planeBase[wi][q]}, {block[wi]}, {wideDelta};");
                        }
                    }
                }

                string kIndex = e.B(), kBytes = e.W();
                kThread = e.B();
                xAt = new string[rows];
                e.L($"mul.lo.u32 {kIndex}, {which}, {p.PatternValues};");
                e.L($"shl.b32 {kThread}, {t}, {firstShift};");
                e.L($"add.u32 {kThread}, {kThread}, {kIndex};");
                e.L($"mul.wide.u32 {kBytes}, {kThread}, {xb};");
                for (int r = 0; r < rows; r++)
                {
                    xAt[r] = e.W();
                    e.L($"add.u64 {xAt[r]}, {xRow[r]}, {kBytes};");
                }

                if (xShared)
                {
                    // x's staged rows in shared memory at this thread's values (WordsX reads them there).
                    stagedAt = new string[rows];
                    for (int r = 0; r < rows; r++)
                    {
                        stagedAt[r] = e.B();
                        e.L($"mad.lo.u32 {stagedAt[r]}, {kThread}, 4, {stagedRow[r]};");
                    }
                }

                if (dot)
                {
                    DotPlaces(kIndex);
                }

                RowsBody(false);
            }

            // Where a row takes `turns` groups of a warp, each group is a warp of its own over the row's pattern blocks
            // (sub · turns + gh, stepping by warps · turns).
            string dsub = sub, dwarps = warps;
            if (turns > 1)
            {
                (dsub, dwarps) = (e.B(), e.B());
                e.L($"mad.lo.u32 {dsub}, {sub}, {turns}, {gh};");
                e.L($"mul.lo.u32 {dwarps}, {warps}, {turns};");
            }

            e.L($"mov.u32 {pb}, {dsub};");

            // The lane's first sizes.Ahead pattern blocks into the L2 (weights: no kernel writes them) before the wait for
            // the kernels before: a programmatic dependent's blocks read them while those end.
            for (int ahead = 0; ahead < sizes.Ahead; ahead++)
            {
                string at = e.B(), early = e.W(), beyond = e.P();
                e.L($"mad.lo.u32 {at}, {dwarps}, {ahead}, {pb};");
                e.L($"setp.ge.u32 {beyond}, {at}, {blocks};");
                e.L($"min.u32 {at}, {at}, {blocks};");
                for (int wi = 0; wi < weights; wi++)
                {
                    e.L($"mad.wide.u32 {early}, {at}, {p.PatternBytes}, {ownAt[wi]};");
                    for (int line = 0; line < p.PatternBytes; line += 128)
                    {
                        e.L($"@!{beyond} prefetch.global.L2 [{early}+{line}];");
                    }
                }
            }

            e.Wait();
            if (xShared)
            {
                // The block's rows of x (rows past m read row m - 1, as x's rows do) into shared memory past the kernel's
                // own, 16 bytes a copy (k a whole number of pattern blocks: no copy crosses a row), once, after the kernels
                // before: cp.async where the device has it (every copy issued before the one wait), else a load and a store;
                // through L1 either way (cp.async.ca), where the SM's other blocks' copies of the same x hit (through L2
                // alone, cp.async.cg, a head of many small blocks read x's copies from L2 past its weights' bytes).
                string xsBase = e.B(), total = e.B(), i = e.B(), past = e.P(), xr = e.B(), column = e.B(), from = e.W(), to = e.B();
                string copy = e.Label("XCOPY"), copied = e.Label("XCOPIED");
                e.L($"add.u32 {xsBase}, {smem}, {DescribedXAt(p, align, rows, sizes)};");
                e.L($"mul.lo.u32 {total}, {k}, {rows};");
                e.L($"shl.b32 {i}, {tid}, 2;");
                e.Mark(copy);
                e.L($"setp.ge.u32 {past}, {i}, {total};");
                e.L($"@{past} bra {copied};");
                e.L($"div.u32 {xr}, {i}, {k};");
                e.L($"mul.lo.u32 {column}, {xr}, {k};");
                e.L($"sub.u32 {column}, {i}, {column};");
                e.L($"add.u32 {xr}, {xr}, {xr0};");
                e.L($"min.u32 {xr}, {xr}, {lastX};");
                e.L($"mad.lo.u32 {xr}, {xr}, {k}, {column};");
                e.L($"mul.wide.u32 {from}, {xr}, 4;");
                e.L($"add.u64 {from}, {from}, {x};");
                e.L($"mad.lo.u32 {to}, {i}, 4, {xsBase};");
                e.Copy(null, to, from, 16, "16", cache: "ca");
                e.L($"add.u32 {i}, {i}, {4 * threads};");
                e.L($"bra {copy};");
                e.Mark(copied);
                e.Commit();
                e.WaitGroup(0);
                e.L($"bar.sync 0;");
                stagedRow = new string[rows];
                for (int r = 0; r < rows; r++)
                {
                    stagedRow[r] = e.B();
                    e.L($"mad.lo.u32 {stagedRow[r]}, {k}, {4 * r}, {xsBase};");
                }
            }

            e.Mark(loop);
            e.L($"mad.lo.u32 {lastOfTurn}, {dwarps}, {sizes.Turn - 1}, {pb};");
            e.L($"setp.ge.u32 {anyBlock}, {lastOfTurn}, {blocks};");
            e.L($"@{anyBlock} bra {single};");
            Direct(pb);
            for (int j = 1; j < sizes.Turn; j++)
            {
                string which = e.B();
                e.L($"mad.lo.u32 {which}, {dwarps}, {j}, {pb};");
                Direct(which);
            }

            e.L($"mad.lo.u32 {pb}, {dwarps}, {sizes.Turn}, {pb};");
            e.L($"bra {loop};");
            e.Mark(single);
            e.L($"setp.ge.u32 {anyBlock}, {pb}, {blocks};");
            e.L($"@{anyBlock} bra {end};");
            Direct(pb);
            e.L($"add.u32 {pb}, {pb}, {dwarps};");
            e.L($"bra {single};");
            e.Mark(end);
        }

        // The dp4a form's places of a pattern block at k index `kIndex` (a multiple of 32): each row's block scales and
        // chunk sums from the block's first, and its digits' codes (plane d at d · m · p_kp bytes past the first's).
        void DotPlaces(string kIndex)
        {
            int digits = Math.Max(1, p.XDigits);
            string blockIndex = e.B(), chunkIndex = e.B(), blockOff = e.W(), chunkOff = e.W();
            e.L($"shr.u32 {blockIndex}, {kIndex}, 5;");
            e.L($"shr.u32 {chunkIndex}, {kIndex}, {BitOperations.Log2((uint)p.NarrowChunk)};");
            e.L($"cvt.u64.u32 {blockOff}, {blockIndex};");
            e.L($"mul.lo.u64 {blockOff}, {blockOff}, {msBytes};");
            e.L($"cvt.u64.u32 {chunkOff}, {chunkIndex};");
            e.L($"mul.lo.u64 {chunkOff}, {chunkOff}, {msBytes};");
            (xsAt, xsumAt, xDigit) = (new string[rows], new string[rows], new string[rows][]);
            for (int r = 0; r < rows; r++)
            {
                (xsAt[r], xsumAt[r]) = (e.W(), e.W());
                e.L($"add.u64 {xsAt[r]}, {xsRow[r]}, {blockOff};");
                e.L($"add.u64 {xsumAt[r]}, {xsumRow[r]}, {chunkOff};");
                xDigit[r] = new string[digits];
                xDigit[r][0] = xAt[r];
                for (int d = 1; d < digits; d++)
                {
                    xDigit[r][d] = e.W();
                    e.L($"add.u64 {xDigit[r][d]}, {xDigit[r][d - 1]}, {planeBytes};");
                }
            }
        }

        // The dp4a form's int8 word of four values (half 0: 4t .. 4t + 3 of step s32's 32, half 1: 16 + 4t ..): a codebook's
        // entry word, a table's int8s by byte permutes, or the codes made int8 in registers (NarrowInt8).
        string DotWord(DescribedBlock read, DescribedPlan.Field[][] fields, int half, int s32)
        {
            if (p.NarrowBook)
            {
                int width = p.Description.Code.Width;
                string index = read.CodeOf(fields[4 * half]), at = e.W(), word = e.B();
                e.L($"mul.wide.u32 {at}, {index}, {width};");
                e.L($"add.u64 {at}, {at}, {bookAt};");
                if (bookWithin is not null)
                {
                    string wide = e.W();
                    e.L($"cvt.u64.u32 {wide}, {bookWithin};");
                    e.L($"add.u64 {at}, {at}, {wide};");
                }

                e.L($"ld.global.nc.b32 {word}, [{at}+{(32 * s32 + 16 * half) % width}];");
                return word;
            }

            string codes = read.CodeWord(fields[(4 * half)..(4 * half + 4)]);
            return p.NarrowTable is { } table ? PermuteLookup(e, codes, table) : NarrowInt8(e, p, codes, null);
        }

        // The dp4a form's pattern block: each step of 32's two int8 words, its chunks' factors, then each row's digits'
        // dp4a sums of the chunk, joined and scaled, into the row's sum (its running places past the block's first).
        void DotBody(DescribedBlock read)
        {
            int chunk = p.NarrowChunk, parts = chunk == 32 ? 1 : 2, digits = Math.Max(1, p.XDigits);
            bool mins = p.Factors.Any(f => f.Min);
            float unit = MathF.ScaleB(1f, -p.NarrowShift);
            var sAt = (string[])xsAt.Clone();
            var sumAt = (string[])xsumAt.Clone();
            string zero = e.B();
            e.L($"mov.b32 {zero}, 0;");
            for (int s32 = 0; s32 < p.PatternValues / 32; s32++)
            {
                var fields = p.NarrowFields[s32];
                string low = DotWord(read, fields, 0, s32), high = DotWord(read, fields, 1, s32);
                var scale = new string[parts];
                var minimum = new string?[parts];
                for (int part = 0; part < parts; part++)
                {
                    var (sc, mn) = read.ScaleAndMin(p.NarrowGroups[s32][part]);
                    scale[part] = e.F();
                    e.L($"{(sc is null ? $"mov.f32 {scale[part]}, " : $"mul.rn.f32 {scale[part]}, {sc}, ")}{DescribedEmit.Immediate(unit, false)};");
                    if (mn is not null)
                    {
                        minimum[part] = mn;
                        if (!p.Description.MinsAdded)
                        {
                            minimum[part] = e.F();
                            e.L($"neg.f32 {minimum[part]}, {mn};");
                        }
                    }
                }

                for (int r = 0; r < rows; r++)
                {
                    if (s32 > 0)
                    {
                        string next = e.W();
                        e.L($"add.u64 {next}, {sAt[r]}, {msBytes};");
                        sAt[r] = next;
                    }

                    string xScale = e.F();
                    e.L($"ld.global.nc.f32 {xScale}, [{sAt[r]}];");
                    var xl = new string[digits];
                    var xh = new string[digits];
                    for (int d = 0; d < digits; d++)
                    {
                        (xl[d], xh[d]) = (e.B(), e.B());
                        e.L($"ld.global.nc.u32 {xl[d]}, [{xDigit[r][d]}+{32 * s32}];");
                        e.L($"ld.global.nc.u32 {xh[d]}, [{xDigit[r][d]}+{32 * s32 + 16}];");
                    }

                    for (int part = 0; part < parts; part++)
                    {
                        // Each digit's sum of the lane's values exact in int32 (8 int8 products), joined d₁ + (d₂ + …) / 254.
                        string dotSum = "";
                        for (int d = digits - 1; d >= 0; d--)
                        {
                            string si = e.B(), f = e.F();
                            if (chunk == 32)
                            {
                                e.L($"dp4a.s32.s32 {si}, {low}, {xl[d]}, {zero};");
                                e.L($"dp4a.s32.s32 {si}, {high}, {xh[d]}, {si};");
                            }
                            else
                            {
                                e.L($"dp4a.s32.s32 {si}, {(part == 0 ? low : high)}, {(part == 0 ? xl[d] : xh[d])}, {zero};");
                            }

                            e.L($"cvt.rn.f32.s32 {f}, {si};");
                            if (d == digits - 1)
                            {
                                dotSum = f;
                            }
                            else
                            {
                                string joined = e.F();
                                e.L($"fma.rn.f32 {joined}, {dotSum}, {DescribedEmit.Immediate(1.0 / 254, false)}, {f};");
                                dotSum = joined;
                            }
                        }

                        string value = e.F();
                        e.L($"mul.rn.f32 {value}, {dotSum}, {scale[part]};");
                        if (mins && (s32 > 0 || part > 0))
                        {
                            string next = e.W();
                            e.L($"add.u64 {next}, {sumAt[r]}, {msBytes};");
                            sumAt[r] = next;
                        }

                        if (minimum[part] is { } mnc)
                        {
                            // The chunk's minimum times the chunk's sum of x: once a chunk (lane t = 0 of the group reading it).
                            string xSum = e.F();
                            e.L($"mov.f32 {xSum}, 0f00000000;");
                            e.L($"@{isFirst} ld.global.nc.f32 {xSum}, [{sumAt[r]}];");
                            e.L($"fma.rn.f32 {value}, {mnc}, {xSum}, {value};");
                        }

                        e.L($"fma.rn.f32 {acc[0][r]}, {value}, {xScale}, {acc[0][r]};");
                    }
                }
            }
        }

        // The words form's x of step s32 for each row: its eight values, two vector loads at xAt.
        string[][] WordsX(int s32)
        {
            var xs = new string[rows][];
            for (int r = 0; r < rows; r++)
            {
                xs[r] = new string[8];
                for (int i = 0; i < 8; i++)
                {
                    xs[r][i] = e.F();
                }

                for (int half = 0; half < 2; half++)
                {
                    // (the wide reading's 8 values are contiguous: 8t + 0 .. 7; the fragments' 4t + 0 .. 3 and 16 + 4t ..;
                    // the staged x's in shared memory)
                    e.L($"ld.{(xShared ? "shared" : "global.nc")}.v4.f32 {{{xs[r][4 * half]}, {xs[r][4 * half + 1]}, {xs[r][4 * half + 2]}, {xs[r][4 * half + 3]}}}, [{(xShared ? stagedAt[r] : xAt[r])}+{4 * (32 * s32 + (wideRead ? 4 : 16) * half)}];");
                }
            }

            return xs;
        }

        // The words form's pattern block (RowsForm.Words): each step of 32's two int8 words (DotWord: the lane's values 4t ..
        // 4t + 3 and 16 + 4t .. 16 + 4t + 3), each value made float32 by a byte permute under 2^23 (its int8 + 128 the
        // float's low byte, less 2^23 + 128: exact), its chunks' factors as the dp4a form reads them; then for each row of
        // x, its eight values (two vector loads, issued a step ahead), and for each chunk its values times x's in k's order
        // into a fresh partial (the first a product), times the chunk's scale, plus the chunk's minimum times the lane's sum
        // of its x values (in k's order), added to the row's sum. Each lane's sums in k's order; the four lanes then added as
        // the other forms'.
        void WordsBody(DescribedBlock read)
        {
            int chunk = p.NarrowChunk, parts = chunk == 32 ? 1 : 2;
            float unit = MathF.ScaleB(1f, -p.NarrowShift);
            string exponent = e.B();
            e.L($"mov.b32 {exponent}, 0x4B000000;");

            // Each step's x loaded a step ahead of its use (WordsX): the step's loads are in flight while the step before
            // it decodes its codes and sums (x is read through L1 and L2, whose latency the products waited on).
            int steps = p.PatternValues / 32;
            var current = WordsX(0);

            // The wide reading (RowsForm.Wide): a thread's 8 values lie in one chunk; where a chunk is 16 values, threads 2
            // and 3 take the step's second.
            string? upper = null;
            if (wideRead && parts == 2)
            {
                upper = e.P();
                e.L($"setp.ge.u32 {upper}, {t}, 2;");
            }

            for (int s32 = 0; s32 < steps; s32++)
            {
                var ahead = s32 + 1 < steps ? WordsX(s32 + 1) : null;
                var fields = wideRead ? p.WideFields[s32] : p.NarrowFields[s32];
                var numbers = new string[8];
                if (wideRead)
                {
                    // Each plane's bytes of the thread's 8 values in one load where they lie in 5 to 8 bytes (the words
                    // below read their parts of it).
                    for (int q = 0; q < fields[0].Length; q++)
                    {
                        int low = int.MaxValue, high = 0;
                        foreach (var own in fields)
                        {
                            var f = own[q];
                            low = Math.Min(low, f.Byte);
                            high = Math.Max(high, f.Byte + (f.Shift + narrowShift![q] + f.Bits + 7) / 8);
                        }

                        if (high - low is > 4 and <= 8)
                        {
                            read.Hold(q, low, high - low);
                        }
                    }
                }

                for (int half = 0; half < 2; half++)
                {
                    string word = DotWord(read, fields, half, s32), biased = e.B();
                    e.L($"xor.b32 {biased}, {word}, -2139062144;");             // 0x80808080: each int8 + 128
                    for (int i = 0; i < 4; i++)
                    {
                        string bits = e.B(), asFloat = e.F();
                        numbers[4 * half + i] = e.F();
                        e.L($"prmt.b32 {bits}, {biased}, {exponent}, {0x7650 | i};");
                        e.L($"mov.b32 {asFloat}, {bits};");
                        e.L($"sub.rn.f32 {numbers[4 * half + i]}, {asFloat}, 0f4B000080;");   // 2^23 + 128
                    }
                }

                var scale = new string[parts];
                var minimum = new string?[parts];
                for (int part = 0; part < parts; part++)
                {
                    var (sc, mn) = read.ScaleAndMin(p.NarrowGroups[s32][part]);
                    scale[part] = e.F();
                    e.L($"{(sc is null ? $"mov.f32 {scale[part]}, " : $"mul.rn.f32 {scale[part]}, {sc}, ")}{DescribedEmit.Immediate(unit, false)};");
                    if (mn is not null)
                    {
                        minimum[part] = mn;
                        if (!p.Description.MinsAdded)
                        {
                            minimum[part] = e.F();
                            e.L($"neg.f32 {minimum[part]}, {mn};");
                        }
                    }
                }

                if (upper is not null)
                {
                    // The wide reading's thread takes its chunk's factors: the step's first chunk's, or its second's.
                    string chosen = e.F();
                    e.L($"selp.f32 {chosen}, {scale[1]}, {scale[0]}, {upper};");
                    scale = [chosen];
                    if (minimum[0] is { } first && minimum[1] is { } second)
                    {
                        string min = e.F();
                        e.L($"selp.f32 {min}, {second}, {first}, {upper};");
                        minimum = [min];
                    }
                    else
                    {
                        minimum = [null];
                    }
                }

                for (int r = 0; r < rows; r++)
                {
                    var xs8 = current[r];
                    for (int part = 0; part < scale.Length; part++)
                    {
                        // The chunk's values among the lane's eight: all of them (a chunk of 32, or the wide reading's), else
                        // each half's four.
                        int from = chunk == 32 || wideRead ? 0 : 4 * part, count = chunk == 32 || wideRead ? 8 : 4;
                        string partial = e.F();
                        e.L($"mul.rn.f32 {partial}, {numbers[from]}, {xs8[from]};");
                        for (int i = from + 1; i < from + count; i++)
                        {
                            e.L($"fma.rn.f32 {partial}, {numbers[i]}, {xs8[i]}, {partial};");
                        }

                        string value = e.F();
                        e.L($"mul.rn.f32 {value}, {partial}, {scale[part]};");
                        if (minimum[part] is { } mnc)
                        {
                            string xSum = e.F();
                            e.L($"add.rn.f32 {xSum}, {xs8[from]}, {xs8[from + 1]};");
                            for (int i = from + 2; i < from + count; i++)
                            {
                                e.L($"add.rn.f32 {xSum}, {xSum}, {xs8[i]};");
                            }

                            e.L($"fma.rn.f32 {value}, {mnc}, {xSum}, {value};");
                        }

                        e.L($"add.rn.f32 {acc[0][r]}, {acc[0][r]}, {value};");
                    }
                }

                current = ahead!;
            }
        }

        // The decode form's four numbers of step s (the slots 4s .. 4s + 3: values 2t, 2t + 1, 2t + 8, 2t + 9): two e2m1
        // pairs each by one conversion to bfloat16 (its halves float32 by a shift and a mask), or the table's int8s of the
        // four codes by byte permutes, each under the float whose unit is its 2^-PermuteShift less that float's bias:
        // exactly the table's numbers (a -0 entry read as +0).
        string[] DecodedFour(DescribedBlock read, int s)
        {
            DescribedPlan.Field[][] fields = [p.Slots[4 * s].Fields, p.Slots[4 * s + 1].Fields, p.Slots[4 * s + 2].Fields, p.Slots[4 * s + 3].Fields];
            var numbers = new string[4];
            if (convert)
            {
                for (int pair = 0; pair < 2; pair++)
                {
                    string c0 = read.CodeOf(fields[2 * pair]), c1 = read.CodeOf(fields[2 * pair + 1]), both = e.B(), halves = e.B(), lo = e.B(), hi = e.B();
                    e.L($"bfi.b32 {both}, {c1}, {c0}, 4, 4;");
                    e.L($"{{ .reg .b8 %fp4; cvt.u8.u32 %fp4, {both}; cvt.rn.bf16x2.e2m1x2 {halves}, %fp4; }}");
                    e.L($"shl.b32 {lo}, {halves}, 16;");
                    e.L($"and.b32 {hi}, {halves}, -65536;");
                    (numbers[2 * pair], numbers[2 * pair + 1]) = (e.F(), e.F());
                    e.L($"mov.b32 {numbers[2 * pair]}, {lo};");
                    e.L($"mov.b32 {numbers[2 * pair + 1]}, {hi};");
                }

                return numbers;
            }

            string codes = read.CodeWord(fields), bytes = PermuteLookup(e, codes, p.PermuteBytes!), biased = e.B();
            e.L($"xor.b32 {biased}, {bytes}, -2139062144;");                 // 0x80808080: each int8 + 128
            uint under = (uint)(150 - p.PermuteShift) << 23;
            double bias = Math.ScaleB(1.0, 23 - p.PermuteShift) + Math.ScaleB(128.0, -p.PermuteShift);
            string exponent = e.B();
            e.L($"mov.b32 {exponent}, 0x{under:X8};");
            for (int i = 0; i < 4; i++)
            {
                string word = e.B(), asFloat = e.F();
                numbers[i] = e.F();
                e.L($"prmt.b32 {word}, {biased}, {exponent}, {0x7650 | i};");
                e.L($"mov.b32 {asFloat}, {word};");
                e.L($"sub.rn.f32 {numbers[i]}, {asFloat}, {DescribedEmit.Immediate(bias, false)};");
            }

            return numbers;
        }

        // A pattern block's values times x's, into each row's sum; `masked`: x's values past k read as 0.
        void RowsBody(bool masked)
        {
            var read = new DescribedBlock[weights];
            for (int wi = 0; wi < weights; wi++)
            {
                read[wi] = new DescribedBlock(e, p, planeBase[wi], block[wi], 0, planeAlign, Math.Min(align, 16), deltaShift, codeTable, factorTables, maxShift: narrowShift,
                    within: within, factorWithin: factorWithin, space: direct ? "global.nc" : "shared");
            }

            if (dot)
            {
                DotBody(read[0]);
                return;
            }

            if (words)
            {
                WordsBody(read[0]);
                return;
            }

            for (int s = 0; s < p.Steps; s++)
            {
                var four = form == RowsForm.Decode ? read.Select(one => DecodedFour(one, s)).ToArray() : null;
                for (int half = 0; half < 2; half++)
                {
                    var v0 = new string[weights];
                    var v1 = new string[weights];
                    for (int wi = 0; wi < weights; wi++)
                    {
                        (v0[wi], v1[wi]) = four is null ? (read[wi].Value(4 * s + 2 * half), read[wi].Value(4 * s + 2 * half + 1))
                            : (read[wi].Factor(4 * s + 2 * half, four[wi][2 * half]), read[wi].Factor(4 * s + 2 * half + 1, four[wi][2 * half + 1]));
                    }

                    int at = 16 * s + 8 * half;
                    string inK = "", inK1 = "";
                    if (masked)
                    {
                        string idx = e.B();
                        inK = e.P();
                        e.L($"add.u32 {idx}, {kThread}, {at};");
                        e.L($"setp.lt.u32 {inK}, {idx}, {k};");
                        if (!pairs)
                        {
                            string idx1 = e.B();
                            inK1 = e.P();
                            e.L($"add.u32 {idx1}, {idx}, 1;");
                            e.L($"setp.lt.u32 {inK1}, {idx1}, {k};");
                        }
                    }

                    for (int r = 0; r < rows; r++)
                    {
                        string xa = wide ? e.G() : e.F(), xb = wide ? e.G() : e.F();
                        if (masked)
                        {
                            e.L($"mov.{ft} {xa}, {DescribedEmit.Immediate(0, wide)};");
                            e.L($"mov.{ft} {xb}, {DescribedEmit.Immediate(0, wide)};");
                        }

                        string guard = masked ? $"@{inK} " : "", guard1 = masked ? $"@{(pairs ? inK : inK1)} " : "";
                        if (pairs)
                        {
                            e.L($"{guard}ld.global.nc.v2.{ft} {{{xa}, {xb}}}, [{xAt[r]}+{eb * at}];");
                        }
                        else
                        {
                            e.L($"{guard}ld.global.nc.{ft} {xa}, [{xAt[r]}+{eb * at}];");
                            e.L($"{guard1}ld.global.nc.{ft} {xb}, [{xAt[r]}+{eb * (at + 1)}];");
                        }

                        for (int wi = 0; wi < weights; wi++)
                        {
                            e.L($"fma.rn.{ft} {acc[wi][r]}, {xa}, {v0[wi]}, {acc[wi][r]};");
                            e.L($"fma.rn.{ft} {acc1[wi][r]}, {xb}, {v1[wi]}, {acc1[wi][r]};");
                        }
                    }
                }
            }
        }

        // The two chains added; the four lanes of a row added (a butterfly), then each warp's sums into shared memory, added
        // in warp order.
        for (int wi = 0; wi < weights; wi++)
        {
            for (int r = 0; r < rows; r++)
            {
                e.L($"add.rn.{ft} {acc[wi][r]}, {acc[wi][r]}, {acc1[wi][r]};");
            }
        }

        // The four lanes of a group, then (where a row takes more than one) the row's groups: lanes 4 · R apart.
        var widths = new List<int> { 1, 2 };
        for (int width = 4 * warpRows; width < 32; width *= 2)
        {
            widths.Add(width);
        }

        foreach (int width in widths)
        {
            for (int wi = 0; wi < weights; wi++)
            {
                for (int r = 0; r < rows; r++)
                {
                    if (wide)
                    {
                        string lo = e.B(), hi = e.B(), lo2 = e.B(), hi2 = e.B(), other = e.G();
                        e.L($"mov.b64 {{{lo}, {hi}}}, {acc[wi][r]};");
                        e.L($"shfl.sync.bfly.b32 {lo2}, {lo}, {width}, 31, -1;");
                        e.L($"shfl.sync.bfly.b32 {hi2}, {hi}, {width}, 31, -1;");
                        e.L($"mov.b64 {other}, {{{lo2}, {hi2}}};");
                        e.L($"add.rn.f64 {acc[wi][r]}, {acc[wi][r]}, {other};");
                    }
                    else
                    {
                        string other = e.F();
                        e.L($"shfl.sync.bfly.b32 {other}, {acc[wi][r]}, {width}, 31, -1;");
                        e.L($"add.rn.f32 {acc[wi][r]}, {acc[wi][r]}, {other};");
                    }
                }
            }
        }

        // The first lane of each row's first group writes the row's sums.
        string skip = e.Label("NO_PART"), notFirst = e.P(), part = e.B();
        if (turns > 1)
        {
            string others = e.B();
            e.L($"and.b32 {others}, {lane}, {3 | (32 - 4 * warpRows)};");
            e.L($"setp.ne.u32 {notFirst}, {others}, 0;");
        }
        else
        {
            e.L($"setp.ne.u32 {notFirst}, {t}, 0;");
        }

        e.L($"@{notFirst} bra {skip};");
        e.L($"mad.lo.u32 {part}, {warp}, {warpRows}, {g};");
        e.L($"mul.lo.u32 {part}, {part}, {rows * eb};");
        e.L($"add.u32 {part}, {part}, {smem};");
        for (int wi = 0; wi < weights; wi++)
        {
            for (int r = 0; r < rows; r++)
            {
                e.L($"st.shared.{ft} [{part}+{redAt + wi * redBytes + r * eb}], {acc[wi][r]};");
            }
        }

        e.Mark(skip);
        e.L($"bar.sync 0;");
        // The block's outputs (its W · R >> p_split rows by its rows of x), each by one thread in turn: output o (row group,
        // row g, x row) its group's warps' sums added in warp order.
        string done = e.Label("DONE"), outside = e.P(), gg = e.B(), xi = e.B(), outRow = e.B(), outX = e.B(), outputs = e.B(), grp = e.B(), rem = e.B(), o = e.B();
        string outLoop = e.Label("OUTPUT"), outNext = e.Label("OUTPUT_NEXT");
        e.L($"mov.u32 {outputs}, {blockWarps * warpRows * rows};");
        e.L($"shr.u32 {outputs}, {outputs}, {split};");
        e.L($"mov.u32 {o}, {tid};");
        e.Mark(outLoop);
        e.L($"setp.ge.u32 {outside}, {o}, {outputs};");
        e.L($"@{outside} bra {done};");
        string squareAt = "";
        if (epilogue == Epilogue.AddNorm)
        {
            // Each output's square, 0 where it is past the matrix.
            squareAt = e.B();
            e.L($"shl.b32 {squareAt}, {o}, 2;");
            e.L($"add.u32 {squareAt}, {squareAt}, {smem};");
            e.L($"st.shared.f32 [{squareAt}+{normAt}], 0f00000000;");
        }

        e.L($"div.u32 {grp}, {o}, {warpRows * rows};");
        e.L($"rem.u32 {rem}, {o}, {warpRows * rows};");
        e.L($"div.u32 {gg}, {rem}, {rows};");
        e.L($"rem.u32 {xi}, {rem}, {rows};");
        e.L($"mad.lo.u32 {outRow}, {grp}, {warpRows}, {blockRow0};");
        e.L($"add.u32 {outRow}, {outRow}, {gg};");
        e.L($"add.u32 {outX}, {xr0}, {xi};");
        e.L($"setp.ge.u32 {outside}, {outRow}, {n};");
        e.L($"@{outside} bra {outNext};");
        e.L($"setp.ge.u32 {outside}, {outX}, {m};");
        e.L($"@{outside} bra {outNext};");
        string sumAt = e.B(), firstWarp = e.B();
        e.L($"shl.b32 {firstWarp}, {grp}, {split};");
        e.L($"mad.lo.u32 {sumAt}, {firstWarp}, {warpRows}, {gg};");
        e.L($"mad.lo.u32 {sumAt}, {sumAt}, {rows}, {xi};");
        e.L($"mul.lo.u32 {sumAt}, {sumAt}, {eb};");
        e.L($"add.u32 {sumAt}, {sumAt}, {smem};");
        var results = new string[weights];
        for (int wi = 0; wi < weights; wi++)
        {
            // This weight's output: its group's warps' sums added in warp order, times its row's scale where given.
            string total = wide ? e.G() : e.F(), sumsDone = e.Label("SUMS_DONE");
            int at = redAt + wi * redBytes;
            e.L($"ld.shared.{ft} {total}, [{sumAt}+{at}];");
            for (int wp = 1; wp < blockWarps; wp++)
            {
                string add = wide ? e.G() : e.F(), inGroup = e.P();
                e.L($"setp.gt.u32 {inGroup}, {warps}, {wp};");
                e.L($"@!{inGroup} bra {sumsDone};");
                e.L($"ld.shared.{ft} {add}, [{sumAt}+{at + wp * warpRows * rows * eb}];");
                e.L($"add.rn.{ft} {total}, {total}, {add};");
            }

            e.Mark(sumsDone);
            string result = e.F();
            if (wide)
            {
                e.L($"cvt.rn.f32.f64 {result}, {total};");
            }
            else
            {
                e.L($"mov.f32 {result}, {total};");
            }

            results[wi] = result;
        }

        string yAt = e.W(), col = e.W();
        e.L($"mul.wide.u32 {yAt}, {outX}, {n};");
        e.L($"cvt.u64.u32 {col}, {outRow};");
        e.L($"add.u64 {yAt}, {yAt}, {col};");
        e.L($"shl.b64 {yAt}, {yAt}, 2;");
        switch (epilogue)
        {
            case Epilogue.Gated:
                e.L($"add.u64 {yAt}, {yAt}, {y};");
                e.L($"st.global.f32 [{yAt}], {DescribedGatedAct(e, results[0], results[1], act)};");
                break;
            case Epilogue.AddNorm:
                // residual + y in registers (as add_rms_norm_affine_f32 adds them), stored, its square kept.
                string from = e.W(), r0 = e.F(), sum = e.F(), square = e.F();
                e.L($"add.u64 {from}, {yAt}, {residual};");
                e.L($"ld.global.f32 {r0}, [{from}];");
                e.L($"add.f32 {sum}, {r0}, {results[0]};");
                e.L($"add.u64 {yAt}, {yAt}, {sumOut};");
                e.L($"st.global.f32 [{yAt}], {sum};");
                e.L($"mul.rn.f32 {square}, {sum}, {sum};");
                e.L($"st.shared.f32 [{squareAt}+{normAt}], {square};");
                break;
            default:
                e.L($"add.u64 {yAt}, {yAt}, {y};");
                e.L($"st.global.f32 [{yAt}], {results[0]};");
                break;
        }

        e.Mark(outNext);
        e.L($"add.u32 {o}, {o}, {threads};");
        e.L($"bra {outLoop};");
        e.Mark(done);
        if (epilogue == Epilogue.AddNorm)
        {
            DescribedNormTail(e, tid, smem, normAt, rows, sizes, split, m, n, partials, counter, sumOut, gain, normOut, eps, offset0);
        }

        e.L($"ret;");

        string parameters = experts ? ExpertRowsParameters(epilogue == Epilogue.Gated) : epilogue switch
        {
            Epilogue.Gated => ".param .u64 p_w, .param .u64 p_h, .param .u64 p_w1,\n    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_rb, .param .u32 p_split, .param .u32 p_act",
            Epilogue.AddNorm => ".param .u64 p_w, .param .u64 p_r, .param .u64 p_sum, .param .u64 p_gain, .param .u64 p_out, .param .u64 p_part, .param .u64 p_count,\n    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_rb, .param .u32 p_split, .param .f32 p_eps, .param .f32 p_offset",
            _ when many => ".param .u64 p_w0, .param .u64 p_y0, .param .u64 p_w1, .param .u64 p_y1, .param .u64 p_w2, .param .u64 p_y2,\n    .param .u32 p_m, .param .u32 p_k, .param .u32 p_rb, .param .u32 p_n0, .param .u32 p_n1, .param .u32 p_n2, .param .u32 p_split",
            _ when dot => ".param .u64 p_w, .param .u64 p_y, .param .u64 p_xs, .param .u64 p_xsum,\n    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_rb, .param .u32 p_split, .param .u32 p_kp",
            _ => ".param .u64 p_w, .param .u64 p_y,\n    .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_rb, .param .u32 p_split",
        };
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{DescribedRowsName(p, align, pairs, rows)}}{{(many ? "_many" : EpilogueSuffix(epilogue))}}{{FormSuffix(form)}}{{(direct ? "_direct" : "")}}{{(experts ? ExpertsSuffix : "")}}{{sizes.Suffix(p)}}(
                .param .u64 p_x, {{parameters}}
            )
            .maxntid {{threads}}, 1, 1
            {{EntryOpen(e.Waits)}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }

    // act(gate) · up in a register, `act` (a register) 0 SiLU, 1 tanh GELU, 2 ReLU: the instructions gated_act_f32 runs
    // (PtxKernels.Decoder.cs, GatedActivation), so a fused output is the composed pass's.
    private static string DescribedGatedAct(DescribedEmit e, string gate, string up, string act)
    {
        string a = e.F(), q = e.P(), gelu = e.Label("ACT_GELU"), relu = e.Label("ACT_RELU"), done = e.Label("ACT_DONE");
        static string F(float v) => DescribedEmit.Immediate(v, false);
        string one = F(1f);
        e.L($"setp.eq.u32 {q}, {act}, 1;");
        e.L($"@{q} bra {gelu};");
        e.L($"setp.eq.u32 {q}, {act}, 2;");
        e.L($"@{q} bra {relu};");
        string s = e.F();
        e.L($"mul.f32 {s}, {gate}, {F(-1.4426950408889634f)};");
        e.L($"ex2.approx.ftz.f32 {s}, {s};");
        e.L($"add.f32 {s}, {s}, {one};");
        e.L($"rcp.rn.f32 {s}, {s};");
        e.L($"mul.f32 {a}, {gate}, {s};");
        e.L($"bra {done};");
        e.Mark(gelu);
        string g2 = e.F(), g3 = e.F(), t = e.F(), w = e.F();
        e.L($"mul.f32 {g2}, {gate}, {gate};");
        e.L($"mul.f32 {g3}, {g2}, {gate};");
        e.L($"fma.rn.f32 {g3}, {g3}, {F(0.044715f)}, {gate};");
        e.L($"mul.f32 {g3}, {g3}, {F(0.7978845608f)};");
        e.L($"mul.f32 {t}, {g3}, {F(2.8853900817779268f)};");
        e.L($"ex2.approx.ftz.f32 {t}, {t};");
        e.L($"add.f32 {t}, {t}, {one};");
        e.L($"rcp.rn.f32 {t}, {t};");
        e.L($"fma.rn.f32 {t}, {t}, {F(-2f)}, {one};");
        e.L($"add.f32 {w}, {t}, {one};");
        e.L($"mul.f32 {a}, {w}, {gate};");
        e.L($"mul.f32 {a}, {a}, {F(0.5f)};");
        e.L($"bra {done};");
        e.Mark(relu);
        e.L($"max.f32 {a}, {gate}, {F(0f)};");
        e.Mark(done);
        string h = e.F();
        e.L($"mul.f32 {h}, {a}, {up};");
        return h;
    }

    // The fused residual and norm's tail (every thread of the block reaches it): the block's squares of each row of x added
    // in row order into p_part [block, row]; then the last block to finish (the count, reset by it) adds each row's parts in
    // block order (thread t's blocks t, t + 256, … in turn, then a fixed tree), scale = 1 / sqrt(squares / n + eps), and
    // p_out = p_sum · scale · (gain + offset), as add_rms_norm_affine_f32 computes it.
    private static void DescribedNormTail(DescribedEmit e, string tid, string smem, int normAt, int rows, RowsSizes sizes, string split, string m, string n,
        string partials, string counter, string sums, string gain, string output, string eps, string offset)
    {
        int threads = sizes.Threads, treeAt = normAt + 4 * sizes.Warps * sizes.Rows * rows, flagAt = treeAt + 4 * threads;
        e.L($"bar.sync 0;");
        string mine = e.P(), noSquares = e.Label("NO_SQUARES");
        e.L($"setp.lt.u32 {mine}, {tid}, {m};");
        e.L($"@!{mine} bra {noSquares};");
        string perBlock = e.B(), j = e.B(), squares = e.F(), at = e.B(), loop = e.Label("SQUARES"), summed = e.Label("SQUARES_DONE"), past = e.P();
        e.L($"mov.u32 {perBlock}, {sizes.Warps * sizes.Rows};");
        e.L($"shr.u32 {perBlock}, {perBlock}, {split};");
        e.L($"mov.f32 {squares}, 0f00000000;");
        e.L($"mov.u32 {j}, 0;");
        e.Mark(loop);
        e.L($"setp.ge.u32 {past}, {j}, {perBlock};");
        e.L($"@{past} bra {summed};");
        string one = e.F();
        e.L($"mad.lo.u32 {at}, {j}, {rows}, {tid};");
        e.L($"shl.b32 {at}, {at}, 2;");
        e.L($"add.u32 {at}, {at}, {smem};");
        e.L($"ld.shared.f32 {one}, [{at}+{normAt}];");
        e.L($"add.rn.f32 {squares}, {squares}, {one};");
        e.L($"add.u32 {j}, {j}, 1;");
        e.L($"bra {loop};");
        e.Mark(summed);
        string block = e.B(), partAt = e.W();
        e.L($"mov.u32 {block}, %ctaid.x;");
        e.L($"mad.lo.u32 {block}, {block}, {m}, {tid};");
        e.L($"mul.wide.u32 {partAt}, {block}, 4;");
        e.L($"add.u64 {partAt}, {partAt}, {partials};");
        e.L($"st.global.f32 [{partAt}], {squares};");
        e.Mark(noSquares);

        // The block's stores seen before its count; the last block's reads after every block's.
        string first = e.P(), wait = e.Label("NORM_WAIT"), end = e.Label("NORM_END"), old = e.B(), blocks = e.B(), last = e.P(), flag = e.B(), notLast = e.P();
        e.L($"membar.gl;");
        e.L($"bar.sync 0;");
        e.L($"setp.eq.u32 {first}, {tid}, 0;");
        e.L($"@!{first} bra {wait};");
        e.L($"atom.global.add.u32 {old}, [{counter}], 1;");
        e.L($"mov.u32 {blocks}, %nctaid.x;");
        e.L($"sub.u32 {blocks}, {blocks}, 1;");
        e.L($"setp.eq.u32 {last}, {old}, {blocks};");
        e.L($"selp.u32 {flag}, 1, 0, {last};");
        e.L($"st.shared.u32 [{smem}+{flagAt}], {flag};");
        e.Mark(wait);
        e.L($"bar.sync 0;");
        e.L($"ld.shared.u32 {flag}, [{smem}+{flagAt}];");
        e.L($"setp.eq.u32 {notLast}, {flag}, 0;");
        e.L($"@{notLast} bra {end};");
        e.L($"membar.gl;");
        string count = e.F(), i = e.B(), rowLoop = e.Label("NORM_ROW"), finished = e.Label("NORM_FIN"), q = e.P(), all = e.B(), treeSlot = e.B();
        e.L($"cvt.rn.f32.u32 {count}, {n};");
        e.L($"mov.u32 {all}, %nctaid.x;");
        e.L($"shl.b32 {treeSlot}, {tid}, 2;");
        e.L($"add.u32 {treeSlot}, {treeSlot}, {smem};");
        e.L($"mov.u32 {i}, 0;");
        e.Mark(rowLoop);
        e.L($"setp.ge.u32 {q}, {i}, {m};");
        e.L($"@{q} bra {finished};");
        string part = e.F(), b = e.B(), blockLoop = e.Label("NORM_BLOCK"), blocksDone = e.Label("NORM_BLOCKS");
        e.L($"mov.f32 {part}, 0f00000000;");
        e.L($"mov.u32 {b}, {tid};");
        e.Mark(blockLoop);
        e.L($"setp.ge.u32 {q}, {b}, {all};");
        e.L($"@{q} bra {blocksDone};");
        string index = e.B(), from = e.W(), value = e.F();
        e.L($"mad.lo.u32 {index}, {b}, {m}, {i};");
        e.L($"mul.wide.u32 {from}, {index}, 4;");
        e.L($"add.u64 {from}, {from}, {partials};");
        e.L($"ld.global.cg.f32 {value}, [{from}];");
        e.L($"add.rn.f32 {part}, {part}, {value};");
        e.L($"add.u32 {b}, {b}, {threads};");
        e.L($"bra {blockLoop};");
        e.Mark(blocksDone);
        e.L($"st.shared.f32 [{treeSlot}+{treeAt}], {part};");
        e.L($"bar.sync 0;");
        for (int stride = threads / 2; stride >= 1; stride /= 2)
        {
            string inTree = e.P(), other = e.F(), self = e.F();
            e.L($"setp.lt.u32 {inTree}, {tid}, {stride};");
            e.L($"@{inTree} ld.shared.f32 {other}, [{treeSlot}+{treeAt + 4 * stride}];");
            e.L($"@{inTree} ld.shared.f32 {self}, [{treeSlot}+{treeAt}];");
            e.L($"@{inTree} add.rn.f32 {self}, {self}, {other};");
            e.L($"@{inTree} st.shared.f32 [{treeSlot}+{treeAt}], {self};");
            e.L($"bar.sync 0;");
        }

        string scale = e.F();
        e.L($"ld.shared.f32 {scale}, [{smem}+{treeAt}];");
        e.L($"div.rn.f32 {scale}, {scale}, {count};");
        e.L($"add.f32 {scale}, {scale}, {eps};");
        e.L($"sqrt.rn.f32 {scale}, {scale};");
        e.L($"rcp.rn.f32 {scale}, {scale};");
        string c = e.B(), colLoop = e.Label("NORM_COL"), colsDone = e.Label("NORM_COLS");
        e.L($"mov.u32 {c}, {tid};");
        e.Mark(colLoop);
        e.L($"setp.ge.u32 {q}, {c}, {n};");
        e.L($"@{q} bra {colsDone};");
        string cell = e.B(), cellAt = e.W(), gainAt = e.W(), v = e.F(), gg = e.F(), into = e.W();
        e.L($"mad.lo.u32 {cell}, {i}, {n}, {c};");
        e.L($"mul.wide.u32 {cellAt}, {cell}, 4;");
        e.L($"add.u64 {into}, {cellAt}, {sums};");
        e.L($"ld.global.cg.f32 {v}, [{into}];");
        e.L($"mul.wide.u32 {gainAt}, {c}, 4;");
        e.L($"add.u64 {gainAt}, {gainAt}, {gain};");
        e.L($"ld.global.f32 {gg}, [{gainAt}];");
        e.L($"add.f32 {gg}, {gg}, {offset};");
        e.L($"mul.f32 {v}, {v}, {scale};");
        e.L($"mul.f32 {v}, {v}, {gg};");
        e.L($"add.u64 {into}, {cellAt}, {output};");
        e.L($"st.global.f32 [{into}], {v};");
        e.L($"add.u32 {c}, {c}, {threads};");
        e.L($"bra {colLoop};");
        e.Mark(colsDone);
        e.L($"bar.sync 0;");
        e.L($"add.u32 {i}, {i}, 1;");
        e.L($"bra {rowLoop};");
        e.Mark(finished);
        e.L($"@{first} st.global.u32 [{counter}], 0;");
        e.Mark(end);
    }

    // The tensor-core product over 16-bit kinds (prompts of a plan with no factors whose values are exactly that kind's):
    // y [m, n] = x16 [m, kp] · Wᵀ, x16 x packed to the kind's pairs (rows of kp, zero past k), W n rows of p_rb bytes as
    // stored, k split over the grid's z (each split p_per of W's spans, its sums into y's plane z). A block of the tile's
    // warps computes RowsW weight rows by RowsX rows of x, each warp TilesW tiles of 16 weight rows (the mma's A: lane
    // (g, t) holds rows g and g + 8 at values 2t, 2t + 1, 2t + 8, 2t + 9 of each 16, decoded in registers from the stored
    // bytes, or their stored pairs themselves where the values are the kind's own bits) by TilesX tiles of 8 rows of x (the
    // B fragments by ldmatrix), as mma.sync m16n8k16 into float32 sums. W's spans (whole pattern blocks, a multiple of 64
    // values) are staged as stored, x's rows 64 values at a time, both in two stages (cp.async where the device has it).
    // `half`: float16 tensor cores (x as DescribedHalfPack packs it, each row scaled by a power of two its p_xs entry undoes
    // on the outputs), else bfloat16.
    private static void DescribedMma(StringBuilder sb, DescribedPlan p, int align, int tableWords, int shape, bool half = false)
    {
        var tile = NarrowTiles[shape];
        var e = new DescribedEmit();
        int threads = tile.Threads, rowsW = tile.RowsW, rowsX = tile.RowsX;
        int spanValues = DescribedMmaSpan(p), subs = spanValues / 64, spanBytes = spanValues / p.PatternValues * p.PatternBytes;
        var (chunks, stride) = DescribedRow(spanBytes, align);
        int xStage = rowsX * DescribedXRow, tables = DescribedTablesBytes(p), xBase = tables, wBase = tables + 2 * xStage, wStage = rowsW * stride;
        string kind = half ? "f16" : "bf16";

        var (pointers, values) = DescribedParameters(e, half ? ["p_x", "p_w", "p_y", "p_xs"] : ["p_x", "p_w", "p_y"], ["p_m", "p_n", "p_k", "p_kp", "p_rb", "p_per"]);
        var (x, w, y) = (pointers[0], pointers[1], pointers[2]);
        var (m, n, kp, rb, per) = (values[0], values[1], values[3], values[4], values[5]);
        string tid = e.B(), lane = e.B(), warp = e.B(), g = e.B(), t = e.B(), wa = e.B(), wb = e.B(), n0 = e.B(), m0 = e.B(), z = e.B(), smem = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"and.b32 {lane}, {tid}, 31;");
        e.L($"shr.u32 {warp}, {tid}, 5;");
        e.L($"shr.u32 {g}, {lane}, 2;");
        e.L($"and.b32 {t}, {lane}, 3;");
        e.L($"rem.u32 {wa}, {warp}, {tile.WarpsW};");
        e.L($"div.u32 {wb}, {warp}, {tile.WarpsW};");
        e.L($"mov.u32 {n0}, %ctaid.x;");
        e.L($"mul.lo.u32 {n0}, {n0}, {rowsW};");
        e.L($"mov.u32 {m0}, %ctaid.y;");
        e.L($"mul.lo.u32 {m0}, {m0}, {rowsX};");
        e.L($"mov.u32 {z}, %ctaid.z;");
        e.L($"mov.u32 {smem}, described_smem;");
        DescribedTables(e, tid, smem, tableWords, threads);
        var (codeTable, factorTables) = DescribedTableBases(e, p, smem);

        // This split's W spans [sp0, sp1).
        string all = e.B(), sp0 = e.B(), sp1 = e.B(), lastRow = e.B(), lastX = e.B();
        e.L($"div.u32 {all}, {kp}, {spanValues};");
        e.L($"mul.lo.u32 {sp0}, {z}, {per};");
        e.L($"add.u32 {sp1}, {sp0}, {per};");
        e.L($"min.u32 {sp1}, {sp1}, {all};");
        e.L($"sub.u32 {lastRow}, {n}, 1;");
        e.L($"sub.u32 {lastX}, {m}, 1;");
        var wCopies = DescribedCopies(e, tid, threads, rowsW, chunks, stride, n0, n, lastRow, rb, w);

        // x's copies: rowsX rows of 8 chunks of 16 bytes (64 values), (rr, cc) of copy index tid + threads · j.
        int xCopies = rowsX * 8 / threads;
        var xCopy = new (string Size, string At, string Dst)[xCopies];
        for (int j = 0; j < xCopies; j++)
        {
            string index = e.B(), rr = e.B(), cc = e.B(), inside = e.P(), r = e.B(), at = e.W(), size = e.B(), dst = e.B(), ccv = e.W();
            e.L($"add.u32 {index}, {tid}, {threads * j};");
            e.L($"shr.u32 {rr}, {index}, 3;");
            e.L($"and.b32 {cc}, {index}, 7;");
            e.L($"add.u32 {r}, {m0}, {rr};");
            e.L($"setp.lt.u32 {inside}, {r}, {m};");
            e.L($"selp.u32 {size}, 16, 0, {inside};");
            e.L($"min.u32 {r}, {r}, {lastX};");
            e.L($"mul.wide.u32 {at}, {r}, {kp};");
            e.L($"mul.wide.u32 {ccv}, {cc}, 8;");
            e.L($"add.u64 {at}, {at}, {ccv};");
            e.L($"shl.b64 {at}, {at}, 1;");
            e.L($"add.u64 {at}, {at}, {x};");
            e.L($"mul.lo.u32 {dst}, {rr}, {DescribedXRow};");
            e.L($"shl.b32 {cc}, {cc}, 4;");
            e.L($"add.u32 {dst}, {dst}, {cc};");
            xCopy[j] = (size, at, dst);
        }

        string xs = e.B(), ws = e.B();
        e.L($"add.u32 {xs}, {smem}, {xBase};");
        e.L($"add.u32 {ws}, {smem}, {wBase};");

        void IssueW(string which, string wso)
        {
            string first = e.W(), stage = e.B();
            e.L($"mul.wide.u32 {first}, {which}, {spanBytes};");
            e.L($"add.u32 {stage}, {ws}, {wso};");
            DescribedIssue(e, wCopies, first, stage);
        }

        void IssueX(string kAt, string xso)
        {
            string kb = e.W(), stage = e.B();
            e.L($"mul.wide.u32 {kb}, {kAt}, 2;");
            e.L($"add.u32 {stage}, {xs}, {xso};");
            foreach (var (size, at, dst) in xCopy)
            {
                string src = e.W(), to = e.B();
                e.L($"add.u64 {src}, {at}, {kb};");
                e.L($"add.u32 {to}, {stage}, {dst};");
                e.Copy(null, to, src, 16, size);
            }
        }

        // The lane's ldmatrix row of B (x row 16 · pair + (lane & 7) + 8 · (lane >> 4) of the warp's, byte 16 · ((lane >> 3) & 1)),
        // and its A rows (16 i + 8 h + g of the warp's weight rows) with their global rows.
        string bOff = e.B(), tmp = e.B(), xRow0 = e.B(), wRow0 = e.B();
        e.L($"mul.lo.u32 {xRow0}, {wb}, {8 * tile.TilesX};");
        e.L($"mul.lo.u32 {wRow0}, {wa}, {16 * tile.TilesW};");
        e.L($"and.b32 {bOff}, {lane}, 7;");
        e.L($"shr.u32 {tmp}, {lane}, 4;");
        e.L($"mad.lo.u32 {bOff}, {tmp}, 8, {bOff};");
        e.L($"add.u32 {bOff}, {bOff}, {xRow0};");
        e.L($"mul.lo.u32 {bOff}, {bOff}, {DescribedXRow};");
        e.L($"shr.u32 {tmp}, {lane}, 3;");
        e.L($"and.b32 {tmp}, {tmp}, 1;");
        e.L($"mad.lo.u32 {bOff}, {tmp}, 16, {bOff};");
        int aRows = 2 * tile.TilesW;
        var aRow = new string[aRows];
        var aAt = new string[aRows];
        for (int ar = 0; ar < aRows; ar++)
        {
            string r = e.B();
            aRow[ar] = e.B();
            aAt[ar] = e.W();
            e.L($"add.u32 {aRow[ar]}, {wRow0}, {g};");
            e.L($"add.u32 {aRow[ar]}, {aRow[ar]}, {16 * (ar / 2) + 8 * (ar % 2)};");
            e.L($"add.u32 {r}, {n0}, {aRow[ar]};");
            e.L($"min.u32 {r}, {r}, {lastRow};");
            e.L($"mul.wide.u32 {aAt[ar]}, {r}, {rb};");
            e.L($"add.u64 {aAt[ar]}, {aAt[ar]}, {w};");
            e.L($"mul.lo.u32 {aRow[ar]}, {aRow[ar]}, {stride};");
        }

        var (deltaByte, deltaShift, planeAlign) = DescribedDeltas(e, p, t, align);
        var (within, factorWithin) = DescribedWithin(e, p, t);
        var acc = new string[tile.TilesW * tile.TilesX * 4];
        for (int c = 0; c < acc.Length; c++)
        {
            acc[c] = e.F();
            e.L($"mov.f32 {acc[c]}, 0f00000000;");
        }

        // The pipeline over sub-spans of 64 values: x's stage toggles each sub-span, W's each span. The first span's weights
        // (which no kernel writes) are on their way before the wait for the kernels before (x is theirs).
        string i = e.B(), xso = e.B(), wso = e.B(), any = e.P(), kAt = e.B();
        string spanLoop = e.Label("SPAN"), spansDone = e.Label("SPANS_DONE"), noFirst = e.Label("NO_FIRST"), noFirstX = e.Label("NO_FIRST_X");
        e.L($"mov.u32 {i}, {sp0};");
        e.L($"mov.u32 {xso}, 0;");
        e.L($"mov.u32 {wso}, 0;");
        e.L($"setp.ge.u32 {any}, {i}, {sp1};");
        e.L($"@{any} bra {noFirst};");
        IssueW(i, wso);
        e.Mark(noFirst);
        e.Wait();
        e.L($"@{any} bra {noFirstX};");
        e.L($"mul.lo.u32 {kAt}, {i}, {spanValues};");
        IssueX(kAt, xso);
        e.Mark(noFirstX);
        e.Commit();
        e.Mark(spanLoop);
        e.L($"setp.ge.u32 {any}, {i}, {sp1};");
        e.L($"@{any} bra {spansDone};");

        var rowBase = new string[aRows];
        var planeBases = new string[aRows][];
        for (int ar = 0; ar < aRows; ar++)
        {
            string first = e.W(), offset = e.B();
            rowBase[ar] = e.B();
            e.L($"mul.wide.u32 {first}, {i}, {spanBytes};");
            e.L($"add.u64 {first}, {first}, {aAt[ar]};");
            e.L($"cvt.u32.u64 {offset}, {first};");
            e.L($"and.b32 {offset}, {offset}, 15;");
            e.L($"add.u32 {rowBase[ar]}, {ws}, {wso};");
            e.L($"add.u32 {rowBase[ar]}, {rowBase[ar]}, {aRow[ar]};");
            e.L($"add.u32 {rowBase[ar]}, {rowBase[ar]}, {offset};");
            planeBases[ar] = DescribedPlaneBases(e, deltaByte, rowBase[ar]);
        }

        string next = e.B(), xsoNext = e.B(), wsoNext = e.B(), last = e.P();
        e.L($"add.u32 {next}, {i}, 1;");
        e.L($"sub.u32 {wsoNext}, {wStage}, {wso};");
        for (int sub = 0; sub < subs; sub++)
        {
            e.L($"sub.u32 {xsoNext}, {xStage}, {xso};");
            if (sub < subs - 1)
            {
                e.L($"mul.lo.u32 {kAt}, {i}, {spanValues};");
                e.L($"add.u32 {kAt}, {kAt}, {64 * (sub + 1)};");
                IssueX(kAt, xsoNext);
            }
            else
            {
                string noNext = e.Label("NO_NEXT");
                e.L($"setp.ge.u32 {last}, {next}, {sp1};");
                e.L($"@{last} bra {noNext};");
                IssueW(next, wsoNext);
                e.L($"mul.lo.u32 {kAt}, {next}, {spanValues};");
                IssueX(kAt, xsoNext);
                e.Mark(noNext);
            }

            e.Commit();
            e.WaitGroup(1);
            e.L($"bar.sync 0;");
            string bAt = e.B();
            e.L($"add.u32 {bAt}, {xs}, {xso};");
            e.L($"add.u32 {bAt}, {bAt}, {bOff};");
            // Each A row's block of the pattern pb, at [row, pb less the first pattern's] (the four steps' values 0 to 48 past the first: at most 48 / PatternValues + 2 patterns), made
            // the first time it is read.
            var reads = new DescribedBlock?[aRows, 48 / p.PatternValues + 2];
            int pb0 = 64 * sub / p.PatternValues;
            for (int ks = 0; ks < 4; ks++)
            {
                int u = 64 * sub + 16 * ks, pb = u / p.PatternValues, step = u % p.PatternValues / 16;

                // Each A row's two pairs (values 2t, 2t + 1 and 2t + 8, 2t + 9 of the step) in the kind's format.
                var low = new string[aRows];
                var high = new string[aRows];
                for (int ar = 0; ar < aRows; ar++)
                {
                    if (reads[ar, pb - pb0] is not { } read)
                    {
                        read = new DescribedBlock(e, p, planeBases[ar], rowBase[ar], pb * p.PatternBytes, planeAlign, Math.Min(align, 16), deltaShift, codeTable, factorTables,
                            within: within, factorWithin: factorWithin);
                        reads[ar, pb - pb0] = read;
                    }

                    string Pair(int index)
                    {
                        if (read.KindPair(index, half) is { } stored)
                        {
                            return stored;
                        }

                        string v0 = read.Value(index), v1 = read.Value(index + 1), packed = e.B();
                        e.L($"cvt.rn.{kind}x2.f32 {packed}, {v1}, {v0};");
                        return packed;
                    }

                    low[ar] = Pair(4 * step);
                    high[ar] = Pair(4 * step + 2);
                }

                for (int pair = 0; pair < tile.TilesX / 2; pair++)
                {
                    string[] b = [e.B(), e.B(), e.B(), e.B()];
                    e.L($"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{b[0]}, {b[1]}, {b[2]}, {b[3]}}}, [{bAt}+{pair * 16 * DescribedXRow + ks * 32}];");
                    for (int h = 0; h < 2; h++)
                    {
                        int jx = 2 * pair + h;
                        for (int ia = 0; ia < tile.TilesW; ia++)
                        {
                            int c = (ia * tile.TilesX + jx) * 4;
                            e.L($"mma.sync.aligned.m16n8k16.row.col.f32.{kind}.{kind}.f32 {{{acc[c]}, {acc[c + 1]}, {acc[c + 2]}, {acc[c + 3]}}}, {{{low[2 * ia]}, {low[2 * ia + 1]}, {high[2 * ia]}, {high[2 * ia + 1]}}}, {{{b[2 * h]}, {b[2 * h + 1]}}}, {{{acc[c]}, {acc[c + 1]}, {acc[c + 2]}, {acc[c + 3]}}};");
                        }
                    }
                }
            }

            e.L($"bar.sync 0;");
            e.L($"mov.u32 {xso}, {xsoNext};");
        }

        e.L($"mov.u32 {wso}, {wsoNext};");
        e.L($"mov.u32 {i}, {next};");
        e.L($"bra {spanLoop};");
        e.Mark(spansDone);
        e.WaitGroup(0);

        // The outputs: tile (ia, jx)'s value c at x row m0 + xRow0 + 8 jx + 2t + (c & 1), weight row n0 + wRow0 + 16 ia + 8 (c >> 1) + g,
        // times the x row's scale (float16: 1 / its power of two).
        string yPlane = e.W(), zWide = e.W();
        e.L($"mul.wide.u32 {yPlane}, {m}, {n};");
        e.L($"cvt.u64.u32 {zWide}, {z};");
        e.L($"mul.lo.u64 {yPlane}, {yPlane}, {zWide};");
        e.L($"shl.b64 {yPlane}, {yPlane}, 2;");
        e.L($"add.u64 {y}, {y}, {yPlane};");
        for (int jx = 0; jx < tile.TilesX; jx++)
        {
            for (int cx = 0; cx < 2; cx++)
            {
                string rowX = e.B(), inX = e.P(), rowScale = e.F();
                e.L($"add.u32 {rowX}, {m0}, {xRow0};");
                e.L($"mad.lo.u32 {rowX}, {t}, 2, {rowX};");
                e.L($"add.u32 {rowX}, {rowX}, {8 * jx + cx};");
                e.L($"setp.lt.u32 {inX}, {rowX}, {m};");
                if (half)
                {
                    string scaleAt = e.W();
                    e.L($"mov.f32 {rowScale}, 0f3F800000;");
                    e.L($"mul.wide.u32 {scaleAt}, {rowX}, 4;");
                    e.L($"add.u64 {scaleAt}, {scaleAt}, {pointers[3]};");
                    e.L($"@{inX} ld.global.f32 {rowScale}, [{scaleAt}];");
                }

                for (int ia = 0; ia < tile.TilesW; ia++)
                {
                    for (int h = 0; h < 2; h++)
                    {
                        string colW = e.B(), inside = e.P(), at = e.W(), colWide = e.W();
                        e.L($"add.u32 {colW}, {n0}, {wRow0};");
                        e.L($"add.u32 {colW}, {colW}, {g};");
                        e.L($"add.u32 {colW}, {colW}, {16 * ia + 8 * h};");
                        e.L($"setp.lt.u32 {inside}, {colW}, {n};");
                        e.L($"and.pred {inside}, {inside}, {inX};");
                        e.L($"mul.wide.u32 {at}, {rowX}, {n};");
                        e.L($"cvt.u64.u32 {colWide}, {colW};");
                        e.L($"add.u64 {at}, {at}, {colWide};");
                        e.L($"shl.b64 {at}, {at}, 2;");
                        e.L($"add.u64 {at}, {at}, {y};");
                        string value = acc[(ia * tile.TilesX + jx) * 4 + 2 * h + cx];
                        if (half)
                        {
                            string scaled = e.F();
                            e.L($"mul.rn.f32 {scaled}, {value}, {rowScale};");
                            value = scaled;
                        }

                        e.L($"@{inside} st.global.f32 [{at}], {value};");
                    }
                }
            }
        }

        e.L($"ret;");
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{(half ? DescribedHalfMmaName(p, align, shape) : DescribedMmaName(p, align, shape))}}(
                .param .u64 p_x, .param .u64 p_w, .param .u64 p_y,{{(half ? " .param .u64 p_xs," : "")}}
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_kp, .param .u32 p_rb, .param .u32 p_per
            )
            .maxntid {{threads}}, 1, 1
            {{EntryOpen(e.Waits)}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }

    internal static string DescribedQuantName(DescribedPlan p) => string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_quant");

    internal static string DescribedIntName(DescribedPlan p) => string.Create(CultureInfo.InvariantCulture, $"described_{p.Code}_int");

    // The integer product's x stage (64 rows of 32 int8 values, 16 bytes of padding: ldmatrix rows in distinct banks), its
    // scales (64 floats), and W's stage (64 rows of 32 values' bytes and 16 of padding).
    private const int DescribedIntXRow = 48;

    private static int DescribedIntWRow(DescribedPlan p) => 32 * p.IntegerBytes + 16;

    private static int DescribedIntStage(DescribedPlan p) => DescribedMmaTile * DescribedIntXRow + 4 * DescribedMmaTile + DescribedMmaTile * DescribedIntWRow(p);

    /// <summary>Dynamic shared memory of the integer product: two stages.</summary>
    internal static int DescribedIntShared(DescribedPlan p) => 2 * DescribedIntStage(p);

    // x rounded to int8 a block of 32 values (the integer products' x, once a call), as the CPU's integer lanes round it:
    // each block's scale s = max |x| / 127 (0 for a block of zeros), each value round(x · 127 / max |x|) clamped to ±127;
    // q [m, kp] the int8 values (zero past k), s [kp / 32, ms] the scales (ms: m rounded up to 4, so a block's rows are
    // whole 16-byte groups), and where p_sums is given (not 0) the codes' sums of each chunk (the plan's NarrowChunk, 16
    // where it has none), [kp / chunk, ms] as floats (the integer lane over narrow codes: its minimums). A thread takes 4
    // consecutive values (one 16-byte load where k is a multiple of 4), the 8 threads of a block of 32 consecutive lanes:
    // the block's largest magnitude and the chunks' code sums each by one redux.sync over its lanes (the module is sm_80:
    // K2 measured it faster than butterflies at a prompt's rows), its codes stored as one word a thread. Without
    // `redux` (a module below sm_80: the generation module's on a device whose described module has no rounding) by
    // butterflies over the same lanes (the same maximum, the same exact sums).
    private static void DescribedQuant(StringBuilder sb, DescribedPlan p, bool redux = true)
    {
        int chunk = p.NarrowChunk > 0 ? p.NarrowChunk : 16;
        var e = new DescribedEmit();
        string x = e.W(), q = e.W(), s = e.W(), sums = e.W(), m = e.B(), k = e.B(), kp = e.B(), hasSums = e.P();
        e.L($"ld.param.u64 {x}, [p_x];");
        e.L($"ld.param.u64 {q}, [p_q];");
        e.L($"ld.param.u64 {s}, [p_s];");
        e.L($"ld.param.u64 {sums}, [p_sums];");
        e.L($"setp.ne.u64 {hasSums}, {sums}, 0;");
        e.L($"cvta.to.global.u64 {x}, {x};");
        e.L($"cvta.to.global.u64 {q}, {q};");
        e.L($"cvta.to.global.u64 {s}, {s};");
        e.L($"cvta.to.global.u64 {sums}, {sums};");
        e.L($"ld.param.u32 {m}, [p_m];");
        e.L($"ld.param.u32 {k}, [p_k];");
        e.L($"ld.param.u32 {kp}, [p_kp];");
        string index = e.B(), tid = e.B(), fours = e.B(), total = e.B(), outside = e.P(), row = e.B(), four = e.B(), first = e.B(), done = e.Label("DONE");
        e.L($"mov.u32 {index}, %ctaid.x;");
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"mad.lo.u32 {index}, {index}, 256, {tid};");
        e.L($"shr.u32 {fours}, {kp}, 2;");
        e.L($"mul.lo.u32 {total}, {fours}, {m};");
        e.L($"setp.ge.u32 {outside}, {index}, {total};");
        // The whole warp stays for the butterflies (its lanes past the end hold zeros): kp / 4 is a multiple of 8, so a
        // block's 8 lanes are all inside or all outside.
        e.L($"div.u32 {row}, {index}, {fours};");
        e.L($"rem.u32 {four}, {index}, {fours};");
        e.L($"shl.b32 {first}, {four}, 2;");
        string rowAt = e.W(), address = e.W(), at = e.W(), whole = e.P(), kFour = e.B(), past = e.B();
        e.L($"min.u32 {row}, {row}, {m};");
        e.L($"mul.wide.u32 {rowAt}, {row}, {k};");
        e.L($"cvt.u64.u32 {at}, {first};");
        e.L($"add.u64 {address}, {rowAt}, {at};");
        e.L($"shl.b64 {address}, {address}, 2;");
        e.L($"add.u64 {address}, {address}, {x};");
        var v = new string[4];
        for (int j = 0; j < 4; j++)
        {
            v[j] = e.F();
            e.L($"mov.f32 {v[j]}, 0f00000000;");
        }

        // One 16-byte load where the row's values are whole fours (k a multiple of 4) and this four lies inside k; else each
        // value by itself where it lies inside.
        string single = e.Label("SINGLE"), loaded = e.Label("LOADED");
        e.L($"and.b32 {kFour}, {k}, 3;");
        e.L($"add.u32 {past}, {first}, 4;");
        e.L($"setp.le.u32 {whole}, {past}, {k};");
        string aligned = e.P();
        e.L($"setp.eq.u32 {aligned}, {kFour}, 0;");
        e.L($"and.pred {whole}, {whole}, {aligned};");
        e.L($"@{outside} bra {loaded};");
        e.L($"@!{whole} bra {single};");
        e.L($"ld.global.nc.v4.f32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [{address}];");
        e.L($"bra {loaded};");
        e.Mark(single);
        for (int j = 0; j < 4; j++)
        {
            string col = e.B(), inside = e.P();
            e.L($"add.u32 {col}, {first}, {j};");
            e.L($"setp.lt.u32 {inside}, {col}, {k};");
            e.L($"@{inside} ld.global.nc.f32 {v[j]}, [{address}+{4 * j}];");
        }

        e.Mark(loaded);
        string most = e.F();
        e.L($"abs.f32 {most}, {v[0]};");
        for (int j = 1; j < 4; j++)
        {
            string magnitude = e.F();
            e.L($"abs.f32 {magnitude}, {v[j]};");
            e.L($"max.f32 {most}, {most}, {magnitude};");
        }

        // The block's largest magnitude over its 8 lanes by one redux.sync (sm_80, as the module: a non-negative float's
        // bits order as it does), each group of 8 lanes its own mask.
        string mask = e.B(), laneOf = e.B(), bits = e.B();
        e.L($"mov.u32 {laneOf}, %laneid;");
        e.L($"and.b32 {laneOf}, {laneOf}, 24;");
        e.L($"shl.b32 {mask}, 255, {laneOf};");
        e.L($"mov.b32 {bits}, {most};");
        if (redux)
        {
            e.L($"redux.sync.max.u32 {bits}, {bits}, {mask};");
        }
        else
        {
            for (int width = 1; width < 8; width *= 2)
            {
                string other = e.B();
                e.L($"shfl.sync.bfly.b32 {other}, {bits}, {width}, 31, -1;");
                e.L($"max.u32 {bits}, {bits}, {other};");
            }
        }

        e.L($"mov.b32 {most}, {bits};");

        string scale = e.F(), inverse = e.F(), zero = e.P();
        e.L($"div.rn.f32 {scale}, {most}, 0f42FE0000;");
        e.L($"div.rn.f32 {inverse}, 0f42FE0000, {most};");
        e.L($"setp.eq.f32 {zero}, {most}, 0f00000000;");
        e.L($"@{zero} mov.f32 {inverse}, 0f00000000;");
        // Each value's digits: the first rint(x · 127 / max) within ±127, each next the rest times 254 so rounded (the rest
        // of a digit exact in float32: |x · 127 / max| ≤ 127), digit d's codes in plane d of q (rows of kp a plane).
        int digits = Math.Max(1, p.XDigits);
        var words = new string[digits];
        var digitSums = new string[digits];
        for (int d = 0; d < digits; d++)
        {
            (words[d], digitSums[d]) = (e.B(), e.B());
            e.L($"mov.b32 {words[d]}, 0;");
            e.L($"mov.b32 {digitSums[d]}, 0;");
        }

        for (int j = 0; j < 4; j++)
        {
            string rest = e.F();
            e.L($"mul.rn.f32 {rest}, {v[j]}, {inverse};");
            for (int d = 0; d < digits; d++)
            {
                string code = e.B();
                e.L($"cvt.rni.s32.f32 {code}, {rest};");
                e.L($"max.s32 {code}, {code}, -127;");
                e.L($"min.s32 {code}, {code}, 127;");
                e.L($"bfi.b32 {words[d]}, {code}, {words[d]}, {8 * j}, 8;");
                e.L($"add.s32 {digitSums[d]}, {digitSums[d]}, {code};");
                if (d < digits - 1)
                {
                    string back = e.F(), left = e.F(), next = e.F();
                    e.L($"cvt.rn.f32.s32 {back}, {code};");
                    e.L($"sub.rn.f32 {left}, {rest}, {back};");
                    e.L($"mul.rn.f32 {next}, {left}, 0f437E0000;");
                    rest = next;
                }
            }
        }

        // The chunks' sums by butterflies while every lane of the warp is here (p_sums is the launch's: uniform), each
        // digit's apart (exact), then the digits' sum d₁ + d₂ / 254 + … of the chunk.
        int group = chunk / 4;
        string sumsDone = e.Label("SUMS_DONE");
        e.L($"@!{hasSums} bra {sumsDone};");
        string groupMask = e.B(), groupLane = e.B();
        e.L($"mov.u32 {groupLane}, %laneid;");
        e.L($"and.b32 {groupLane}, {groupLane}, {32 - group};");
        e.L($"shl.b32 {groupMask}, {(1 << group) - 1}, {groupLane};");
        for (int d = 0; d < digits; d++)
        {
            if (redux)
            {
                e.L($"redux.sync.add.s32 {digitSums[d]}, {digitSums[d]}, {groupMask};");    // the chunk's lanes, exact
                continue;
            }

            for (int width = 1; width < group; width *= 2)
            {
                string other = e.B();
                e.L($"shfl.sync.bfly.b32 {other}, {digitSums[d]}, {width}, 31, -1;");
                e.L($"add.s32 {digitSums[d]}, {digitSums[d]}, {other};");
            }
        }

        e.Mark(sumsDone);
        e.L($"@{outside} bra {done};");
        string qAt = e.W(), firstWide = e.W(), plane = e.W();
        e.L($"mul.wide.u32 {qAt}, {row}, {kp};");
        e.L($"cvt.u64.u32 {firstWide}, {first};");
        e.L($"add.u64 {qAt}, {qAt}, {firstWide};");
        e.L($"add.u64 {qAt}, {qAt}, {q};");
        e.L($"mul.wide.u32 {plane}, {m}, {kp};");
        for (int d = 0; d < digits; d++)
        {
            e.L($"st.global.b32 [{qAt}], {words[d]};");
            if (d < digits - 1)
            {
                e.L($"add.u64 {qAt}, {qAt}, {plane};");
            }
        }

        // The block's scale, and (p_sums) the chunk's sum of codes, by the first lane of each: at [block or chunk, row].
        string ms = e.B(), lead = e.B(), isLead = e.P(), block = e.B(), sAt = e.W();
        e.L($"add.u32 {ms}, {m}, 3;");
        e.L($"and.b32 {ms}, {ms}, -4;");
        e.L($"and.b32 {lead}, {four}, 7;");
        e.L($"setp.eq.u32 {isLead}, {lead}, 0;");
        e.L($"shr.u32 {block}, {four}, 3;");
        e.L($"mad.lo.u32 {block}, {block}, {ms}, {row};");
        e.L($"mul.wide.u32 {sAt}, {block}, 4;");
        e.L($"add.u64 {sAt}, {sAt}, {s};");
        e.L($"@{isLead} st.global.f32 [{sAt}], {scale};");
        string noSums = e.Label("NO_SUMS");
        e.L($"@!{hasSums} bra {noSums};");
        string sumLead = e.B(), isSumLead = e.P(), chunkAt = e.B(), sumAt = e.W(), sumF = e.F();
        e.L($"and.b32 {sumLead}, {four}, {group - 1};");
        e.L($"setp.eq.u32 {isSumLead}, {sumLead}, 0;");
        e.L($"shr.u32 {chunkAt}, {four}, {(chunk == 32 ? 3 : 2)};");
        e.L($"mad.lo.u32 {chunkAt}, {chunkAt}, {ms}, {row};");
        e.L($"mul.wide.u32 {sumAt}, {chunkAt}, 4;");
        e.L($"add.u64 {sumAt}, {sumAt}, {sums};");
        e.L($"cvt.rn.f32.s32 {sumF}, {digitSums[digits - 1]};");
        for (int d = digits - 2; d >= 0; d--)
        {
            string lower = e.F(), shifted = e.F(), joined = e.F();
            e.L($"cvt.rn.f32.s32 {lower}, {digitSums[d]};");
            e.L($"div.rn.f32 {shifted}, {sumF}, 0f437E0000;");
            e.L($"add.rn.f32 {joined}, {lower}, {shifted};");
            sumF = joined;
        }

        e.L($"@{isSumLead} st.global.f32 [{sumAt}], {sumF};");
        e.Mark(noSums);
        e.Mark(done);
        e.L($"ret;");
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{DescribedQuantName(p)}}(
                .param .u64 p_x, .param .u64 p_q, .param .u64 p_s, .param .u64 p_sums, .param .u32 p_m, .param .u32 p_k, .param .u32 p_kp
            )
            .maxntid 256, 1, 1
            {{EntryOpen(e.Waits)}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }

    // The integer product (a whole-byte integer code's prompts, a bfloat16 run): y [m, n] = Σ over x's blocks of 32 of the
    // block's scale · Σ over the code's byte planes of 2^(8p) · the int8 dot products of x's codes and the plane's bytes
    //; q, s: x as DescribedQuant rounds it (rows of kp), W n rows of p_rb bytes
    // (a multiple of 16) as stored; k split over the grid's z (each split p_per steps of 32, its sums into y's plane z). A
    // block of 4 warps (2 × 2) computes 64 × 64 outputs, each warp 32 × 32 as mma.sync m16n8k32 tiles (u8 × s8 for the low
    // planes, s8 × s8 for a signed code's top one); x's codes, scales and W's bytes of a step in two cp.async stages; each
    // B fragment's plane gathered from the stored bytes by byte permutes. Each step's plane sums are exact (32 · 127 · 255
    // at most), joined in pairs exactly (low + 256 · high), then in float32 (2^16 a pair) and added times the block's scale.
    private static void DescribedInt(StringBuilder sb, DescribedPlan p)
    {
        var e = new DescribedEmit();
        int bytes = p.IntegerBytes, wRow = DescribedIntWRow(p), stage = DescribedIntStage(p), xsAt = DescribedMmaTile * DescribedIntXRow,
            wAt = xsAt + 4 * DescribedMmaTile, chunks = 2 * bytes;
        bool signed = p.Description.Code.Signed;
        var (pointers, values) = DescribedParameters(e, ["p_q", "p_s", "p_w", "p_y"], ["p_m", "p_n", "p_k", "p_kp", "p_rb", "p_per"]);
        var (q, s, w, y) = (pointers[0], pointers[1], pointers[2], pointers[3]);
        var (m, n, kp, rb, per) = (values[0], values[1], values[3], values[4], values[5]);
        string tid = e.B(), lane = e.B(), warp = e.B(), g = e.B(), t = e.B(), wm = e.B(), wn = e.B(), n0 = e.B(), m0 = e.B(), z = e.B(), smem = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"and.b32 {lane}, {tid}, 31;");
        e.L($"shr.u32 {warp}, {tid}, 5;");
        e.L($"shr.u32 {g}, {lane}, 2;");
        e.L($"and.b32 {t}, {lane}, 3;");
        e.L($"and.b32 {wm}, {warp}, 1;");
        e.L($"shr.u32 {wn}, {warp}, 1;");
        e.L($"mov.u32 {n0}, %ctaid.x;");
        e.L($"shl.b32 {n0}, {n0}, 6;");
        e.L($"mov.u32 {m0}, %ctaid.y;");
        e.L($"shl.b32 {m0}, {m0}, 6;");
        e.L($"mov.u32 {z}, %ctaid.z;");
        e.L($"mov.u32 {smem}, described_smem;");

        // This split's steps [sp0, sp1) of 32 values.
        string all = e.B(), sp0 = e.B(), sp1 = e.B(), lastRow = e.B(), lastX = e.B(), blocks = e.B();
        e.L($"shr.u32 {all}, {kp}, 5;");
        e.L($"mov.u32 {blocks}, {all};");
        e.L($"mul.lo.u32 {sp0}, {z}, {per};");
        e.L($"add.u32 {sp1}, {sp0}, {per};");
        e.L($"min.u32 {sp1}, {sp1}, {all};");
        e.L($"sub.u32 {lastRow}, {n}, 1;");
        e.L($"sub.u32 {lastX}, {m}, 1;");

        // The copies of a step: x's codes (a chunk a thread: row tid / 2, half tid % 2), x's scales (threads below 64, one
        // float each, 4-byte copies), W's bytes (64 rows of 2 · bytes chunks).
        string xr = e.B(), xh = e.B(), xIn = e.P(), xSize = e.B(), xFrom = e.W(), xTo = e.B(), xRowClamped = e.B();
        e.L($"shr.u32 {xr}, {tid}, 1;");
        e.L($"and.b32 {xh}, {tid}, 1;");
        e.L($"add.u32 {xRowClamped}, {m0}, {xr};");
        e.L($"setp.lt.u32 {xIn}, {xRowClamped}, {m};");
        e.L($"selp.u32 {xSize}, 16, 0, {xIn};");
        e.L($"min.u32 {xRowClamped}, {xRowClamped}, {lastX};");
        e.L($"mul.wide.u32 {xFrom}, {xRowClamped}, {kp};");
        string half = e.W();
        e.L($"mul.wide.u32 {half}, {xh}, 16;");
        e.L($"add.u64 {xFrom}, {xFrom}, {half};");
        e.L($"add.u64 {xFrom}, {xFrom}, {q};");
        e.L($"mad.lo.u32 {xTo}, {xr}, {DescribedIntXRow}, {smem};");
        e.L($"shl.b32 {xh}, {xh}, 4;");
        e.L($"add.u32 {xTo}, {xTo}, {xh};");
        string sIn = e.P(), sRow = e.B(), sSize = e.B(), sFrom = e.W(), sTo = e.B(), sThread = e.P();
        e.L($"setp.lt.u32 {sThread}, {tid}, {DescribedMmaTile};");
        e.L($"add.u32 {sRow}, {m0}, {tid};");
        e.L($"setp.lt.u32 {sIn}, {sRow}, {m};");
        e.L($"selp.u32 {sSize}, 4, 0, {sIn};");
        e.L($"min.u32 {sRow}, {sRow}, {lastX};");
        e.L($"mul.wide.u32 {sFrom}, {sRow}, 4;");                       // s is [kp / 32, ms]: a step's scales a row of ms
        e.L($"add.u64 {sFrom}, {sFrom}, {s};");
        string msBytes = e.B();
        e.L($"add.u32 {msBytes}, {m}, 3;");
        e.L($"and.b32 {msBytes}, {msBytes}, -4;");
        e.L($"shl.b32 {msBytes}, {msBytes}, 2;");
        e.L($"shl.b32 {sTo}, {tid}, 2;");
        e.L($"add.u32 {sTo}, {sTo}, {smem};");
        e.L($"add.u32 {sTo}, {sTo}, {xsAt};");
        var wCopies = DescribedCopies(e, tid, DescribedMmaThreads, DescribedMmaTile, chunks, wRow, n0, n, lastRow, rb, w);

        // Issues step `step`'s copies into the stage at offset `so`.
        void Issue(string step, string so)
        {
            string xk = e.W(), xSrc = e.W(), xDst = e.B(), sSrc = e.W(), sDst = e.B(), stepWide = e.W(), wSpan = e.W(), wStage = e.B();
            e.L($"mul.wide.u32 {xk}, {step}, 32;");
            e.L($"add.u64 {xSrc}, {xFrom}, {xk};");
            e.L($"add.u32 {xDst}, {xTo}, {so};");
            e.Copy(null, xDst, xSrc, 16, xSize);
            e.L($"mul.wide.u32 {stepWide}, {step}, {msBytes};");
            e.L($"add.u64 {sSrc}, {sFrom}, {stepWide};");
            e.L($"add.u32 {sDst}, {sTo}, {so};");
            e.Copy(sThread, sDst, sSrc, 4, sSize, "ca");
            e.L($"mul.wide.u32 {wSpan}, {step}, {32 * bytes};");
            e.L($"add.u32 {wStage}, {smem}, {so};");
            e.L($"add.u32 {wStage}, {wStage}, {wAt};");
            DescribedIssue(e, wCopies, wSpan, wStage);
        }

        // The lane's ldmatrix offset of A; its B rows' offsets (row 32 wn + 8 nt + g, values 4t ...); its scales' rows.
        string aOff = e.B(), tmp = e.B();
        e.L($"and.b32 {aOff}, {lane}, 15;");
        e.L($"mad.lo.u32 {aOff}, {wm}, 32, {aOff};");
        e.L($"mul.lo.u32 {aOff}, {aOff}, {DescribedIntXRow};");
        e.L($"shr.u32 {tmp}, {lane}, 4;");
        e.L($"shl.b32 {tmp}, {tmp}, 4;");
        e.L($"add.u32 {aOff}, {aOff}, {tmp};");
        var bOff = new string[4];
        for (int nt = 0; nt < 4; nt++)
        {
            bOff[nt] = e.B();
            e.L($"mad.lo.u32 {bOff[nt]}, {wn}, 32, {g};");
            e.L($"add.u32 {bOff[nt]}, {bOff[nt]}, {8 * nt};");
            e.L($"mul.lo.u32 {bOff[nt]}, {bOff[nt]}, {wRow};");
            e.L($"mad.lo.u32 {bOff[nt]}, {t}, {4 * bytes}, {bOff[nt]};");
            e.L($"add.u32 {bOff[nt]}, {bOff[nt]}, {wAt};");
        }

        string sOff = e.B();
        e.L($"mad.lo.u32 {sOff}, {wm}, 32, {g};");
        e.L($"shl.b32 {sOff}, {sOff}, 2;");
        e.L($"add.u32 {sOff}, {sOff}, {xsAt};");
        var acc = new string[32];
        for (int c = 0; c < 32; c++)
        {
            acc[c] = e.F();
            e.L($"mov.f32 {acc[c]}, 0f00000000;");
        }

        string zero = e.B();
        e.L($"mov.b32 {zero}, 0;");

        string i = e.B(), so = e.B(), next = e.B(), soNext = e.B(), any = e.P(), more = e.P();
        string loop = e.Label("STEP"), done = e.Label("STEPS_DONE"), noFirst = e.Label("NO_FIRST"), noIssue = e.Label("NO_ISSUE");
        e.L($"mov.u32 {i}, {sp0};");
        e.L($"mov.u32 {so}, 0;");
        e.L($"setp.ge.u32 {any}, {i}, {sp1};");
        e.L($"@{any} bra {noFirst};");
        Issue(i, so);
        e.Mark(noFirst);
        e.Commit();
        e.Mark(loop);
        e.L($"setp.ge.u32 {any}, {i}, {sp1};");
        e.L($"@{any} bra {done};");
        e.L($"add.u32 {next}, {i}, 1;");
        e.L($"sub.u32 {soNext}, {stage}, {so};");
        e.L($"setp.ge.u32 {more}, {next}, {sp1};");
        e.L($"@{more} bra {noIssue};");
        Issue(next, soNext);
        e.Mark(noIssue);
        e.Commit();
        e.WaitGroup(1);
        e.L($"bar.sync 0;");
        string base0 = e.B(), aAt = e.B();
        e.L($"add.u32 {base0}, {smem}, {so};");
        e.L($"add.u32 {aAt}, {base0}, {aOff};");
        var a = new string[2][];
        var scales = new string[2][];
        for (int mt = 0; mt < 2; mt++)
        {
            a[mt] = [e.B(), e.B(), e.B(), e.B()];
            e.L($"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a[mt][0]}, {a[mt][1]}, {a[mt][2]}, {a[mt][3]}}}, [{aAt}+{mt * 16 * DescribedIntXRow}];");
            string sAtRow = e.B();
            scales[mt] = [e.F(), e.F()];
            e.L($"add.u32 {sAtRow}, {base0}, {sOff};");
            e.L($"ld.shared.f32 {scales[mt][0]}, [{sAtRow}+{64 * mt}];");
            e.L($"ld.shared.f32 {scales[mt][1]}, [{sAtRow}+{64 * mt + 32}];");
        }

        for (int nt = 0; nt < 4; nt++)
        {
            // The two halves' stored words (values 4t .. 4t + 3, then 16 + 4t ...), then each plane's bytes of them.
            string bAt = e.B();
            e.L($"add.u32 {bAt}, {base0}, {bOff[nt]};");
            var raw = new string[2][];
            for (int h = 0; h < 2; h++)
            {
                raw[h] = new string[bytes];
                for (int wd = 0; wd < bytes; wd++)
                {
                    raw[h][wd] = e.B();
                }

                int at = h * 16 * bytes;
                for (int wd = 0; wd < bytes; wd += 4)
                {
                    int count = Math.Min(4, bytes - wd);
                    string op = count switch { 4 => "v4.u32", 2 => "v2.u32", _ => "u32" };
                    string regs = count == 1 ? raw[h][wd] : "{" + string.Join(", ", raw[h][wd..(wd + count)]) + "}";
                    e.L($"ld.shared.{op} {regs}, [{bAt}+{at + 4 * wd}];");
                }
            }

            var planes = new string[bytes][];
            for (int pl = 0; pl < bytes; pl++)
            {
                planes[pl] = new string[2];
                for (int h = 0; h < 2; h++)
                {
                    // Byte pl of values 0 .. 3: byte (v · bytes + pl) of the half's words.
                    var at = Enumerable.Range(0, 4).Select(v => v * bytes + pl).ToArray();
                    int firstWord = at[0] / 4, lastWord = at[3] / 4;
                    string reg = e.B();
                    if (bytes == 1)
                    {
                        reg = raw[h][0];
                    }
                    else if (lastWord - firstWord <= 1)
                    {
                        int selector = at.Select((b, v) => (b - 4 * firstWord) << (4 * v)).Sum();
                        string second = lastWord == firstWord ? raw[h][firstWord] : raw[h][lastWord];
                        e.L($"prmt.b32 {reg}, {raw[h][firstWord]}, {second}, {selector};");
                    }
                    else
                    {
                        string low = e.B(), high = e.B();
                        e.L($"prmt.b32 {low}, {raw[h][at[0] / 4]}, {raw[h][at[1] / 4]}, {(at[0] % 4) | (4 + at[1] % 4) << 4};");
                        e.L($"prmt.b32 {high}, {raw[h][at[2] / 4]}, {raw[h][at[3] / 4]}, {(at[2] % 4) | (4 + at[3] % 4) << 4};");
                        e.L($"prmt.b32 {reg}, {low}, {high}, {0x5410};");
                    }

                    planes[pl][h] = reg;
                }
            }

            for (int mt = 0; mt < 2; mt++)
            {
                var sums = new string[bytes][];
                for (int pl = 0; pl < bytes; pl++)
                {
                    sums[pl] = [e.B(), e.B(), e.B(), e.B()];
                    string type = pl == bytes - 1 && signed ? "s8" : "u8";
                    e.L($"mma.sync.aligned.m16n8k32.row.col.s32.s8.{type}.s32 {{{sums[pl][0]}, {sums[pl][1]}, {sums[pl][2]}, {sums[pl][3]}}}, {{{a[mt][0]}, {a[mt][1]}, {a[mt][2]}, {a[mt][3]}}}, {{{planes[pl][0]}, {planes[pl][1]}}}, {{{zero}, {zero}, {zero}, {zero}}};");
                }

                for (int c = 0; c < 4; c++)
                {
                    // The planes joined: pairs exactly in int32, then in float32 from the top pair down; times the row's block scale.
                    string? value = null;
                    for (int pair = (bytes - 1) / 2; pair >= 0; pair--)
                    {
                        string joined = sums[2 * pair][c];
                        if (2 * pair + 1 < bytes)
                        {
                            joined = e.B();
                            e.L($"mad.lo.s32 {joined}, {sums[2 * pair + 1][c]}, 256, {sums[2 * pair][c]};");
                        }

                        string part = e.F();
                        e.L($"cvt.rn.f32.s32 {part}, {joined};");
                        if (value is null)
                        {
                            value = part;
                        }
                        else
                        {
                            string folded = e.F();
                            e.L($"fma.rn.f32 {folded}, {value}, 0f47800000, {part};");
                            value = folded;
                        }
                    }

                    int index = (mt * 4 + nt) * 4 + c;
                    e.L($"fma.rn.f32 {acc[index]}, {value}, {scales[mt][c / 2]}, {acc[index]};");
                }
            }
        }

        e.L($"bar.sync 0;");
        e.L($"mov.u32 {so}, {soNext};");
        e.L($"mov.u32 {i}, {next};");
        e.L($"bra {loop};");
        e.Mark(done);
        e.WaitGroup(0);
        DescribedStores(e, acc, y, m, n, z, wm, wn, m0, n0, g, t);
        e.L($"ret;");
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{DescribedIntName(p)}}(
                .param .u64 p_q, .param .u64 p_s, .param .u64 p_w, .param .u64 p_y,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_kp, .param .u32 p_rb, .param .u32 p_per
            )
            .maxntid {{DescribedMmaThreads}}, 1, 1
            {{EntryOpen(e.Waits)}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }

    /// <summary>
    /// A tile shape of the integer product over narrow codes (a measured candidate): its warps along W's rows and along x's,
    /// and each warp's 16-row tiles of W (the mma's A) and 8-row tiles of x (its B); split warps (a one-warp tile whose
    /// SplitWarps warps take its spans in turn); W in Stages stages; Direct (few rows: one 8-row tile of x), x's codes,
    /// scales and sums read straight from global memory into B's fragments by the lanes of its columns (nothing of x
    /// staged) and one wait a span.
    /// </summary>
    internal readonly record struct NarrowTile(int WarpsW, int WarpsX, int TilesW, int TilesX, int SplitWarps = 1, int Stages = 2, bool Direct = false)
    {

        /// <summary>
        /// The block's threads: its tile's warps, each a group of SplitWarps warps that take its spans in turn (each its own
        /// stages; their sums added in warp order after the last span), as R1's gemvmma research kernel's warps split k.
        /// </summary>
        public int Threads => 32 * WarpsW * WarpsX * SplitWarps;

        /// <summary>The weight rows a block computes.</summary>
        public int RowsW => 16 * TilesW * WarpsW;

        /// <summary>The rows of x a block computes.</summary>
        public int RowsX => 8 * TilesX * WarpsX;
    }

    /// <summary>
    /// The tile shapes the integer product over narrow codes is compiled in, each a measured candidate (with its k splits):
    /// 64 or 128 weight rows by 128 rows of x a block of 8 warps, and 64 by 64 a block of 4; for few rows, 16 weight rows
    /// a block whose 8 warps take the spans in turn, by 16 rows of x staged, and by one 8-row tile of x read directly (4 or 8
    /// warps). A shape whose shared memory passes what the device lets a block take is not compiled.
    /// </summary>
    internal static readonly NarrowTile[] NarrowTiles = [new(4, 2, 1, 8), new(4, 2, 2, 8), new(2, 2, 2, 4), new(1, 1, 1, 2, 8),
        new(1, 1, 1, 1, 4, 2, true), new(1, 1, 1, 1, 8, 2, true)];

    /// <summary>
    /// The tile shapes for prompts (NarrowTiles' first PromptTiles); from FewTile on, the few-rows tiles (offered for few
    /// rows only), compiled only where the integer lanes are a plan's only ones (a plane of digits: no rows product reads it).
    /// </summary>
    internal const int PromptTiles = 3, FewTile = 3;

    /// <summary>
    /// The integer lane over narrow codes (DescribedPlan.NarrowChunk): its kernel's name in tile shape <paramref name="shape"/>
    /// and variant <paramref name="variant"/> (<see cref="NarrowStreamed"/>, <see cref="NarrowThroughput"/>).
    /// </summary>
    internal static string DescribedNarrowName(DescribedPlan p, int align, int shape, int variant = 0) =>
        DescribedModuleName(p, align, true) + string.Create(CultureInfo.InvariantCulture,
            $"_narrow{NarrowTiles[shape].RowsW}x{NarrowTiles[shape].RowsX}{(NarrowTiles[shape].SplitWarps > 1 ? $"w{NarrowTiles[shape].SplitWarps}" : "")}{(NarrowTiles[shape].Direct ? $"d{NarrowTiles[shape].Stages}" : "")}{((variant & NarrowStreamed) != 0 ? "_sk" : "")}{((variant & NarrowThroughput) != 0 ? "_mt" : "")}");

    /// <summary>
    /// The fused gate/up tile of the narrow product in tile shape <paramref name="shape"/> and variant
    /// <paramref name="variant"/> (no stream-k) with activation <paramref name="activation"/> (GatedActivation's kind): its
    /// kernel's name, the product's own with "_gated" and the activation.
    /// </summary>
    internal static string DescribedNarrowGatedName(DescribedPlan p, int align, int shape, int variant, int activation) =>
        DescribedNarrowName(p, align, shape, variant) + string.Create(CultureInfo.InvariantCulture, $"_gated{activation}");

    /// <summary>
    /// Whether tile shape <paramref name="shape"/> has the fused gate/up form (DescribedNarrow's `gated`): a prompt's tile
    /// (staged x, its warps not splitting the spans) whose warps hold an even count of 16-row tiles of W, each warp's first
    /// half the gate's rows and its second half the up's rows of the same outputs.
    /// </summary>
    internal static bool NarrowPairs(int shape) =>
        shape >= 0 && shape < PromptTiles && NarrowTiles[shape] is { SplitWarps: 1, Direct: false, TilesW: var tilesW } && tilesW % 2 == 0;

    /// <summary>
    /// The narrow product's variants a tile shape is compiled in (bits): <see cref="NarrowStreamed"/>, stream-k (a persistent
    /// grid, each block a contiguous run of the (tile, span) steps; a tile split between blocks has each block's sums in a
    /// plane of partials, added in the planes' order by the block that ends last), and <see cref="NarrowThroughput"/>, PTX
    /// 9.3's pragma "mma_throughput" (CudaFeatures.MmaThroughput). Each is a measured lane.
    /// </summary>
    internal const int NarrowVariants = 4, NarrowStreamed = 1, NarrowThroughput = 2;

    // PTX 9.3's pragma at a kernel's head (CudaFeatures.MmaThroughput).
    private const string ThroughputPragma = ".pragma \"mma_throughput\";";

    // The narrow integer product's x stage a row: 64 int8 values and 16 bytes of padding (ldmatrix's eight rows in distinct banks).
    private const int DescribedNarrowXRow = 80;

    // The narrow codes' int8 table in shared memory (NarrowTable's), 16-byte aligned; 0 where the codes map by arithmetic.
    private static int DescribedNarrowTableBytes(DescribedPlan p) => p.NarrowRadix is { } r ? 8 * r.Length : p.NarrowTable is { } t ? (t.Length + 15) / 16 * 16 : 0;

    // One x stage of the narrow integer product (64 values of k): the tile's rows of int8 codes, their two blocks' scales,
    // and (minimums) their chunks' code sums, each [block][row] as floats.
    private static int DescribedNarrowXStage(DescribedPlan p, NarrowTile tile) => tile.Direct ? 0 :
        tile.RowsX * DescribedNarrowXRow * Math.Max(1, p.XDigits) + 4 * 2 * tile.RowsX + (p.Factors.Any(f => f.Min) ? 4 * (64 / p.NarrowChunk) * tile.RowsX : 0);

    /// <summary>Dynamic shared memory of the narrow integer product in tile shape <paramref name="shape"/>: the tables, two x stages and two W stages.</summary>
    internal static int DescribedNarrowShared(DescribedPlan p, int align, int shape) =>
        DescribedTablesBytes(p) + DescribedNarrowTableBytes(p) + NarrowTiles[shape].SplitWarps * DescribedNarrowWarpStages(p, align, NarrowTiles[shape]);

    // A tile's (or, split warps, a warp's) two x stages (none where x is read directly) and its W stages; at least the
    // split warps' sums (each warp's lanes' accumulators) a warp.
    private static int DescribedNarrowWarpStages(DescribedPlan p, int align, NarrowTile tile) => Math.Max(
        2 * DescribedNarrowXStage(p, tile) + tile.Stages * tile.RowsW * DescribedRow(DescribedMmaSpan(p) / p.PatternValues * p.PatternBytes, align).Stride,
        tile.SplitWarps > 1 ? 32 * 4 * 4 * tile.TilesW * tile.TilesX : 0);

    // The integer product over narrow codes (prompts; DescribedPlan.NarrowChunk): y [m, n] = Σ over x's blocks of 32 of the
    // block's scale · Σ over the block's chunks (32 or 16 values) of (the chunk's scale product · 2^-shift · the int8 dot
    // product of x's codes and the codes' int8s ± the chunk's minimum product · x's code sum), each output's terms added in
    // k's order. q, s, sums: x as DescribedQuant rounds it (q rows of kp int8 codes; s and sums [block][ms] floats, ms the
    // rows rounded up to 4); W n rows of p_rb bytes as stored, its spans staged as stored (DescribedMmaSpan values, whole
    // pattern blocks), x's codes, scales and sums 64 values at a time, both in two stages (cp.async where the device has it);
    // k split over the grid's z (each split p_per spans, its sums into y's plane z). A block of the tile's warps computes
    // RowsW weight rows by RowsX rows of x, each warp TilesW tiles of 16 weight rows (the mma's A: each lane's codes of rows
    // g and g + 8 at values 4t .. 4t + 3 and 16 + 4t .. made int8 in registers from the stored bytes, the chunk's factors of
    // those rows decoded by the lane itself) by TilesX tiles of 8 rows of x (the B fragments by ldmatrix), as mma.sync
    // m16n8k32 (two m16n8k16 for chunks of 16) whose int32 sums start at 1.5 · 2^23's bits: each sum read as a float less
    // 1.5 · 2^23 is the dot product exactly (|sum| < 2^22), no conversion. Nothing of a weight is written anywhere as values.
    // `variant` (NarrowVariants): NarrowThroughput, the pragma "mma_throughput" at the kernel's head; NarrowStreamed, stream-k:
    // the grid's blocks (as many as are resident) take the (tile, span) steps, tiles in order and each tile's spans in
    // order, block b the steps [total · b / G, total · (b + 1) / G); a tile one block takes whole is stored into y, a tile
    // split between blocks has each block's sums stored into plane j of p_parts (j its place among the tile's blocks: the
    // cut tiles' planes alone where p_per's top bit is set, a slot of its other bits' planes of the tile's RowsW · RowsX
    // floats each, the slot its first block's, or its own where the grid has more blocks than tiles; else the whole
    // output's planes), and the block that ends last (the tile's count in p_counts, zero before and after) adds the planes
    // in their order into y: each output the same sums in the same order whichever block ends last.
    // `gated` (an activation of GatedActivation's, or -1): the fused gate/up tile (NarrowPairs' shapes, unsplit, no
    // stream-k): y [m, n] = act(x · Gᵀ) · (x · Uᵀ) for G at p_w and U at p_u (n rows each, one type), a block RowsW / 2
    // outputs by RowsX rows of x, x staged once for both. Each warp's first TilesW / 2 tiles of 16 weight rows are the gate's
    // rows of its outputs, its last TilesW / 2 the up's rows of the same outputs, so each lane holds an output's gate and up
    // sums in the same places of the two halves; every sum is the product's own (the same instructions, in k's order),
    // and the epilogue is gated_act_f32's instructions (GatedActivationText: its registers %af, %ap and %s_kind, the kind a
    // constant) on the two sums, so each output is the composition's bit for bit: the two products by this lane, then
    // GatedActivation. Nothing of gate or up is written to memory.
    private static void DescribedNarrow(StringBuilder sb, DescribedPlan p, int align, int tableWords, int shape, int variant = 0, int gated = -1)
    {
        var tile = NarrowTiles[shape];
        bool streamed = (variant & NarrowStreamed) != 0;
        bool gatedPair = gated >= 0;
        if (gatedPair && (streamed || !NarrowPairs(shape) || gated > 3))
        {
            throw new ArgumentException($"No fused gate/up form of the narrow product in tile shape {shape}, variant {variant}, activation {gated}.");
        }

        int halfTiles = tile.TilesW / 2;                                   // (pair: each warp's tiles of the gate, then of the up)
        var e = new DescribedEmit();
        int threads = tile.Threads, rowsW = tile.RowsW, rowsX = tile.RowsX;
        int spanValues = DescribedMmaSpan(p), subs = spanValues / 64, spanBytes = spanValues / p.PatternValues * p.PatternBytes;
        var (chunks, stride) = DescribedRow(spanBytes, align);
        int chunk = p.NarrowChunk, planes = p.Description.Planes.Count, parts = chunk == 32 ? 1 : 2, sumPlanes = 64 / chunk;
        bool mins = p.Factors.Any(f => f.Min);
        int digits = Math.Max(1, p.XDigits), planeStride = rowsX * DescribedNarrowXRow;
        int xStage = DescribedNarrowXStage(p, tile), scaleAt = planeStride * digits, sumAt = scaleAt + 4 * 2 * rowsX;
        int tables = DescribedTablesBytes(p), narrowAt = tables, xBase = tables + DescribedNarrowTableBytes(p), wBase = xBase + 2 * xStage;
        int wStage = rowsW * stride;
        float unit = MathF.ScaleB(1f, -p.NarrowShift);
        // Split warps (tile.SplitWarps > 1: a one-warp tile whose warps take the spans in turn): each warp its own stages
        // (its copies by its own lanes), its own pipeline, a warp barrier for the block's; the warps' sums added in warp
        // order through shared memory after the last span.
        int splitWarps = tile.SplitWarps, warpStages = DescribedNarrowWarpStages(p, align, tile);
        bool splitK = splitWarps > 1;
        // Direct (tile.Direct, one 8-row tile of x): B's fragments, x's scales and sums read from global memory by each lane
        // for its own column (x row m0 + g; the C columns' 2t, 2t + 1), W in tile.Stages stages with one wait a span.
        bool direct = tile.Direct;
        int wStages = direct ? tile.Stages : 2;

        var (pointers, values) = DescribedParameters(e, gatedPair ? ["p_q", "p_s", "p_w", "p_y", "p_sums", "p_parts", "p_counts", "p_u"] : ["p_q", "p_s", "p_w", "p_y", "p_sums", "p_parts", "p_counts"],
            ["p_m", "p_n", "p_k", "p_kp", "p_rb", "p_per"]);
        var (q, s, w, y, xsums, parts0, counts) = (pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], pointers[5], pointers[6]);
        string? upW = gatedPair ? pointers[7] : null;
        var (m, n, kp, rb, per) = (values[0], values[1], values[3], values[4], values[5]);
        string tid = e.B(), lane = e.B(), warp = e.B(), g = e.B(), t = e.B(), wa = e.B(), wb = e.B(), n0 = e.B(), m0 = e.B(), z = e.B(), smem = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"and.b32 {lane}, {tid}, 31;");
        e.L($"shr.u32 {warp}, {tid}, 5;");
        e.L($"shr.u32 {g}, {lane}, 2;");
        e.L($"and.b32 {t}, {lane}, 3;");
        e.L($"rem.u32 {wa}, {warp}, {tile.WarpsW};");
        e.L($"div.u32 {wb}, {warp}, {tile.WarpsW};");
        if (splitK)
        {
            e.L($"mov.u32 {wa}, 0;");
            e.L($"mov.u32 {wb}, 0;");
        }

        // The stages' copies: a block's threads, or (split warps) the warp's lanes.
        string copier = splitK ? lane : tid;
        int copiers = splitK ? 32 : threads;
        string barrier = splitK ? "bar.warp.sync -1;" : "bar.sync 0;";
        if (!streamed)
        {
            e.L($"mov.u32 {n0}, %ctaid.x;");
            e.L($"mul.lo.u32 {n0}, {n0}, {(gatedPair ? rowsW / 2 : rowsW)};");    // (pair: the block's first output, RowsW / 2 a block)
            e.L($"mov.u32 {m0}, %ctaid.y;");
            e.L($"mul.lo.u32 {m0}, {m0}, {rowsX};");
            e.L($"mov.u32 {z}, %ctaid.z;");
        }

        e.L($"mov.u32 {smem}, described_smem;");
        DescribedTables(e, tid, smem, tableWords, threads);
        var (codeTable, factorTables) = DescribedTableBases(e, p, smem);
        string? byteTable = null;
        if (p.NarrowTable is { } narrow)
        {
            // The codes' int8s from constant memory into shared memory, a thread every `threads`-th.
            byteTable = e.B();
            e.L($"add.u32 {byteTable}, {smem}, {narrowAt};");
            string i0 = e.B(), past = e.P(), value = e.B(), from = e.W(), to = e.B(), loop = e.Label("NARROW_TABLE"), done = e.Label("NARROW_TABLE_DONE");
            e.L($"mov.u32 {i0}, {tid};");
            e.Mark(loop);
            e.L($"setp.ge.u32 {past}, {i0}, {narrow.Length};");
            e.L($"@{past} bra {done};");
            e.L($"mov.u64 {from}, described_narrow;");
            string wide = e.W();
            e.L($"cvt.u64.u32 {wide}, {i0};");
            e.L($"add.u64 {from}, {from}, {wide};");
            e.L($"ld.const.u8 {value}, [{from}];");
            e.L($"add.u32 {to}, {byteTable}, {i0};");
            e.L($"st.shared.u8 [{to}], {value};");
            e.L($"add.u32 {i0}, {i0}, {threads};");
            e.L($"bra {loop};");
            e.Mark(done);
            e.L($"bar.sync 0;");
        }

        string? radixTable = null;
        if (p.NarrowRadix is { } radix)
        {
            // A plane of digits' table from global memory into shared memory, 16 bytes a thread at a time (coalesced).
            radixTable = e.B();
            e.L($"add.u32 {radixTable}, {smem}, {narrowAt};");
            string i0 = e.B(), past = e.P(), from = e.W(), to = e.B(), wide = e.W(), loop = e.Label("RADIX_TABLE"), done = e.Label("RADIX_TABLE_DONE");
            string[] v = [e.B(), e.B(), e.B(), e.B()];
            e.L($"mov.u32 {i0}, {tid};");
            e.Mark(loop);
            e.L($"setp.ge.u32 {past}, {i0}, {radix.Length / 2};");
            e.L($"@{past} bra {done};");
            e.L($"mov.u64 {from}, described_radix;");
            e.L($"mul.wide.u32 {wide}, {i0}, 16;");
            e.L($"add.u64 {from}, {from}, {wide};");
            e.L($"ld.global.nc.v4.u32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [{from}];");
            e.L($"shl.b32 {to}, {i0}, 4;");
            e.L($"add.u32 {to}, {to}, {radixTable};");
            e.L($"st.shared.v4.u32 [{to}], {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}};");
            e.L($"add.u32 {i0}, {i0}, {threads};");
            e.L($"bra {loop};");
            e.Mark(done);
            e.L($"bar.sync 0;");
        }

        // This split's W spans [sp0, sp1); x's scale and sum rows' stride (ms floats, the rows rounded up to 4).
        string all = e.B(), sp0 = e.B(), sp1 = e.B(), lastRow = e.B(), lastX = e.B(), msBytes = e.B();
        e.L($"div.u32 {all}, {kp}, {spanValues};");
        string? tileIndex = null, tilesN = null, unitLoop = null, unitsDone = null, it = null, itEnd = null, total = null, blocksG = null, blockB = null;
        if (streamed)
        {
            // Stream-k: the steps total = tiles · all (tiles of RowsW weight rows by RowsX rows of x, the weight rows' tiles
            // first), block b of G its run [total · b / G, total · (b + 1) / G); each unit of the run a tile's spans.
            string tilesM = e.B(), wideAll = e.W(), wideB = e.W(), wideG = e.W();
            (tilesN, total, blocksG, blockB, it, itEnd, tileIndex) = (e.B(), e.W(), e.B(), e.B(), e.W(), e.W(), e.B());
            e.L($"add.u32 {tilesN}, {n}, {rowsW - 1};");
            e.L($"div.u32 {tilesN}, {tilesN}, {rowsW};");
            e.L($"add.u32 {tilesM}, {m}, {rowsX - 1};");
            e.L($"div.u32 {tilesM}, {tilesM}, {rowsX};");
            e.L($"mul.wide.u32 {total}, {tilesN}, {tilesM};");
            e.L($"cvt.u64.u32 {wideAll}, {all};");
            e.L($"mul.lo.u64 {total}, {total}, {wideAll};");
            e.L($"mov.u32 {blockB}, %ctaid.x;");
            e.L($"mov.u32 {blocksG}, %nctaid.x;");
            e.L($"cvt.u64.u32 {wideB}, {blockB};");
            e.L($"cvt.u64.u32 {wideG}, {blocksG};");
            e.L($"mul.lo.u64 {it}, {total}, {wideB};");
            e.L($"div.u64 {it}, {it}, {wideG};");
            e.L($"add.u64 {itEnd}, {wideB}, 1;");
            e.L($"mul.lo.u64 {itEnd}, {itEnd}, {total};");
            e.L($"div.u64 {itEnd}, {itEnd}, {wideG};");
            (unitLoop, unitsDone) = (e.Label("UNIT"), e.Label("UNITS_DONE"));
            e.Mark(unitLoop);
            string over = e.P(), wideTile = e.W(), first = e.W(), left = e.W(), wideSp1 = e.W(), wideSp0 = e.W(), tm = e.B(), tn = e.B();
            e.L($"setp.ge.u64 {over}, {it}, {itEnd};");
            e.L($"@{over} bra {unitsDone};");
            e.L($"div.u64 {wideTile}, {it}, {wideAll};");
            e.L($"mul.lo.u64 {first}, {wideTile}, {wideAll};");
            e.L($"sub.u64 {wideSp0}, {it}, {first};");
            e.L($"sub.u64 {left}, {itEnd}, {it};");
            e.L($"add.u64 {wideSp1}, {wideSp0}, {left};");
            e.L($"min.u64 {wideSp1}, {wideSp1}, {wideAll};");
            e.L($"cvt.u32.u64 {sp0}, {wideSp0};");
            e.L($"cvt.u32.u64 {sp1}, {wideSp1};");
            e.L($"add.u64 {it}, {first}, {wideSp1};");
            e.L($"cvt.u32.u64 {tileIndex}, {wideTile};");
            e.L($"rem.u32 {tn}, {tileIndex}, {tilesN};");
            e.L($"div.u32 {tm}, {tileIndex}, {tilesN};");
            e.L($"mul.lo.u32 {n0}, {tn}, {rowsW};");
            e.L($"mul.lo.u32 {m0}, {tm}, {rowsX};");
            e.L($"mov.u32 {z}, 0;");
        }
        else
        {
            e.L($"mul.lo.u32 {sp0}, {z}, {per};");
            e.L($"add.u32 {sp1}, {sp0}, {per};");
            e.L($"min.u32 {sp1}, {sp1}, {all};");
        }

        e.L($"sub.u32 {lastRow}, {n}, 1;");
        e.L($"sub.u32 {lastX}, {m}, 1;");
        e.L($"add.u32 {msBytes}, {m}, 3;");
        e.L($"and.b32 {msBytes}, {msBytes}, -4;");
        e.L($"shl.b32 {msBytes}, {msBytes}, 2;");
        var wCopies = DescribedCopies(e, copier, copiers, rowsW, chunks, stride, n0, n, lastRow, rb, w, second: upW, pairRows: gatedPair ? 16 * tile.TilesW : 0);

        // x's code copies: rowsX rows of 4 chunks of 16 bytes, (rr, cc) of copy index tid + threads · j, each digit's plane.
        int xCopies = direct ? 0 : rowsX * 4 / copiers;
        var xCopy = new (string Size, string At, string Dst)[xCopies * digits];
        string planeBytes = e.W();
        e.L($"mul.wide.u32 {planeBytes}, {m}, {kp};");
        for (int j = 0; j < xCopies; j++)
        {
            string index = e.B(), rr = e.B(), cc = e.B(), inside = e.P(), r = e.B(), at = e.W(), size = e.B(), dst = e.B(), ccv = e.W();
            e.L($"add.u32 {index}, {copier}, {copiers * j};");
            e.L($"shr.u32 {rr}, {index}, 2;");
            e.L($"and.b32 {cc}, {index}, 3;");
            e.L($"add.u32 {r}, {m0}, {rr};");
            e.L($"setp.lt.u32 {inside}, {r}, {m};");
            e.L($"selp.u32 {size}, 16, 0, {inside};");
            e.L($"min.u32 {r}, {r}, {lastX};");
            e.L($"mul.wide.u32 {at}, {r}, {kp};");
            e.L($"mul.wide.u32 {ccv}, {cc}, 16;");
            e.L($"add.u64 {at}, {at}, {ccv};");
            e.L($"add.u64 {at}, {at}, {q};");
            e.L($"mul.lo.u32 {dst}, {rr}, {DescribedNarrowXRow};");
            e.L($"shl.b32 {cc}, {cc}, 4;");
            e.L($"add.u32 {dst}, {dst}, {cc};");
            xCopy[j] = (size, at, dst);
            for (int d = 1; d < digits; d++)
            {
                string atD = e.W(), dstD = e.B();
                e.L($"add.u64 {atD}, {xCopy[(d - 1) * xCopies + j].At}, {planeBytes};");
                e.L($"add.u32 {dstD}, {dst}, {d * planeStride};");
                xCopy[d * xCopies + j] = (size, atD, dstD);
            }
        }

        // The scales' and sums' copies of a stage: 2 blocks (and sumPlanes chunks) of rowsX floats, 16 bytes each, copy
        // index tid + threads · j: its row group c (4 rows), its plane, whether a sum; its source row (base + plane's
        // offset + rows) without the stage's block, and the k unit its block counts in (32, or the chunk).
        int quads = rowsX / 4, scaleCopies = 2 * quads, allCopies = scaleCopies + (mins ? sumPlanes * quads : 0);
        var factorCopy = new (string Valid, string At, string Dst, string IsSum)[direct ? 0 : (allCopies + copiers - 1) / copiers];
        for (int j = 0; j < factorCopy.Length; j++)
        {
            string index = e.B(), valid = e.P(), isSum = e.P(), local = e.B(), plane = e.B(), c = e.B(), r = e.B(), inside = e.P(), at = e.W(), dst = e.B(), wide = e.W();
            e.L($"add.u32 {index}, {copier}, {copiers * j};");
            e.L($"setp.lt.u32 {valid}, {index}, {allCopies};");
            e.L($"setp.ge.u32 {isSum}, {index}, {scaleCopies};");
            e.L($"selp.u32 {local}, {scaleCopies}, 0, {isSum};");
            e.L($"sub.u32 {local}, {index}, {local};");
            e.L($"div.u32 {plane}, {local}, {quads};");
            e.L($"rem.u32 {c}, {local}, {quads};");
            e.L($"shl.b32 {c}, {c}, 2;");
            e.L($"add.u32 {r}, {m0}, {c};");
            e.L($"setp.lt.u32 {inside}, {r}, {m};");
            e.L($"and.pred {valid}, {valid}, {inside};");
            e.L($"mad.lo.u32 {local}, {plane}, {msBytes}, 0;");
            e.L($"shl.b32 {r}, {r}, 2;");
            e.L($"add.u32 {local}, {local}, {r};");
            e.L($"cvt.u64.u32 {wide}, {local};");
            e.L($"selp.b64 {at}, {xsums}, {s}, {isSum};");
            e.L($"add.u64 {at}, {at}, {wide};");
            // In the stage: scales at scaleAt + plane · rowsX · 4 + 4c, sums at sumAt + ...
            e.L($"mul.lo.u32 {dst}, {plane}, {4 * rowsX};");
            e.L($"shl.b32 {c}, {c}, 2;");
            e.L($"add.u32 {dst}, {dst}, {c};");
            string add = e.B();
            e.L($"selp.u32 {add}, {sumAt}, {scaleAt}, {isSum};");
            e.L($"add.u32 {dst}, {dst}, {add};");
            factorCopy[j] = (valid, at, dst, isSum);
        }

        string xs = e.B(), ws = e.B();
        e.L($"add.u32 {xs}, {smem}, {xBase};");
        if (splitK)
        {
            // This warp's stages: x's two, then W's two.
            e.L($"mad.lo.u32 {xs}, {warp}, {warpStages}, {xs};");
            e.L($"add.u32 {ws}, {xs}, {2 * xStage};");
        }
        else
        {
            e.L($"add.u32 {ws}, {smem}, {wBase};");
        }

        void IssueW(string which, string wso)
        {
            string first = e.W(), stage = e.B();
            e.L($"mul.wide.u32 {first}, {which}, {spanBytes};");
            e.L($"add.u32 {stage}, {ws}, {wso};");
            DescribedIssue(e, wCopies, first, stage);
        }

        void IssueX(string kAt, string xso)
        {
            if (direct)
            {
                return;                                                    // (x read straight from global memory)
            }

            string kb = e.W(), stage = e.B();
            e.L($"cvt.u64.u32 {kb}, {kAt};");
            e.L($"add.u32 {stage}, {xs}, {xso};");
            foreach (var (size, at, dst) in xCopy)
            {
                string src = e.W(), to = e.B();
                e.L($"add.u64 {src}, {at}, {kb};");
                e.L($"add.u32 {to}, {stage}, {dst};");
                e.Copy(null, to, src, 16, size);
            }

            // The blocks' scales from block kAt / 32, the chunks' sums from chunk kAt / chunk.
            string scaleUnit = e.B(), sumUnit = e.B(), scaleOff = e.W(), sumOff = e.W();
            e.L($"shr.u32 {scaleUnit}, {kAt}, 5;");
            e.L($"mul.wide.u32 {scaleOff}, {scaleUnit}, {msBytes};");
            if (mins)
            {
                e.L($"shr.u32 {sumUnit}, {kAt}, {(chunk == 32 ? 5 : 4)};");
                e.L($"mul.wide.u32 {sumOff}, {sumUnit}, {msBytes};");
            }

            foreach (var (valid, at, dst, isSum) in factorCopy)
            {
                string src = e.W(), to = e.B(), off = e.W();
                if (mins)
                {
                    e.L($"selp.b64 {off}, {sumOff}, {scaleOff}, {isSum};");
                    e.L($"add.u64 {src}, {at}, {off};");
                }
                else
                {
                    e.L($"add.u64 {src}, {at}, {scaleOff};");
                }

                e.L($"add.u32 {to}, {stage}, {dst};");
                e.Copy(valid, to, src, 16, "16");
            }
        }

        // The lane's ldmatrix row of B (x row 8 · pair + (lane & 7) + 8 · (lane >> 4) of the warp's, byte 16 · ((lane >> 3) & 1)),
        // its scales' rows (2t of each 8-row tile), and its A rows (16 i + 8 h + g of the warp's weight rows) with their global rows.
        string bOff = e.B(), tmp = e.B(), xRow0 = e.B(), wRow0 = e.B();
        e.L($"mul.lo.u32 {xRow0}, {wb}, {8 * tile.TilesX};");
        e.L($"mul.lo.u32 {wRow0}, {wa}, {16 * tile.TilesW};");
        e.L($"and.b32 {bOff}, {lane}, 7;");
        e.L($"shr.u32 {tmp}, {lane}, 4;");
        e.L($"mad.lo.u32 {bOff}, {tmp}, 8, {bOff};");
        e.L($"add.u32 {bOff}, {bOff}, {xRow0};");
        e.L($"mul.lo.u32 {bOff}, {bOff}, {DescribedNarrowXRow};");
        e.L($"shr.u32 {tmp}, {lane}, 3;");
        e.L($"and.b32 {tmp}, {tmp}, 1;");
        e.L($"mad.lo.u32 {bOff}, {tmp}, 16, {bOff};");
        string colOff = e.B();
        e.L($"shl.b32 {colOff}, {t}, 1;");
        e.L($"add.u32 {colOff}, {colOff}, {xRow0};");
        e.L($"shl.b32 {colOff}, {colOff}, 2;");

        // Direct: the lane's x row m0 + g (B's column g; clamped, and whether inside x) at value 4t, each digit's plane of
        // codes; its scales' and sums' row m0 + 2t (C's columns 2t, 2t + 1, a pair of floats; read where 2t is inside x:
        // 2t + 1 then lies inside the rows rounded up to 4).
        var xDigit = new string[digits];
        string xIn = "", sRowIn = "", sLane = "", sumLane = "";
        if (direct)
        {
            string xRow = e.B(), sRow = e.B(), wide = e.W(), four = e.W();
            xIn = e.P();
            sRowIn = e.P();
            e.L($"add.u32 {xRow}, {m0}, {g};");
            e.L($"setp.lt.u32 {xIn}, {xRow}, {m};");
            e.L($"min.u32 {xRow}, {xRow}, {lastX};");
            e.L($"cvt.u64.u32 {four}, {t};");
            e.L($"shl.b64 {four}, {four}, 2;");
            xDigit[0] = e.W();
            e.L($"mul.wide.u32 {wide}, {xRow}, {kp};");
            e.L($"add.u64 {wide}, {wide}, {four};");
            e.L($"add.u64 {xDigit[0]}, {wide}, {q};");
            for (int d = 1; d < digits; d++)
            {
                xDigit[d] = e.W();
                e.L($"add.u64 {xDigit[d]}, {xDigit[d - 1]}, {planeBytes};");
            }

            sLane = e.W();
            e.L($"mad.lo.u32 {sRow}, {t}, 2, {m0};");
            e.L($"setp.lt.u32 {sRowIn}, {sRow}, {m};");
            e.L($"mul.wide.u32 {wide}, {sRow}, 4;");
            e.L($"add.u64 {sLane}, {wide}, {s};");
            if (mins)
            {
                sumLane = e.W();
                e.L($"add.u64 {sumLane}, {wide}, {xsums};");
            }
        }

        // Pair: the warp's first output (16 · TilesW / 2 outputs a warp: its tile ia of the gate's rows and tile
        // ia + TilesW / 2 of the up's rows are outputs n0 + wOut0 + 16 (ia mod TilesW / 2) ..).
        string wOut0 = "";
        if (gatedPair)
        {
            wOut0 = e.B();
            e.L($"mul.lo.u32 {wOut0}, {wa}, {16 * halfTiles};");
        }

        int aRows = 2 * tile.TilesW;
        var aRow = new string[aRows];
        var aAt = new string[aRows];
        for (int ar = 0; ar < aRows; ar++)
        {
            string r = e.B();
            aRow[ar] = e.B();
            aAt[ar] = e.W();
            e.L($"add.u32 {aRow[ar]}, {wRow0}, {g};");
            e.L($"add.u32 {aRow[ar]}, {aRow[ar]}, {16 * (ar / 2) + 8 * (ar % 2)};");
            if (gatedPair)
            {
                // The A row's weight and global row: the gate's for the warp's first half of tiles, the up's for its second.
                e.L($"add.u32 {r}, {wOut0}, {g};");
                e.L($"add.u32 {r}, {r}, {16 * (ar / 2 % halfTiles) + 8 * (ar % 2)};");
                e.L($"add.u32 {r}, {n0}, {r};");
            }
            else
            {
                e.L($"add.u32 {r}, {n0}, {aRow[ar]};");
            }

            e.L($"min.u32 {r}, {r}, {lastRow};");
            e.L($"mul.wide.u32 {aAt[ar]}, {r}, {rb};");
            e.L($"add.u64 {aAt[ar]}, {aAt[ar]}, {(gatedPair && ar / 2 >= halfTiles ? upW : w)};");
            e.L($"mul.lo.u32 {aRow[ar]}, {aRow[ar]}, {stride};");
        }

        // The thread's offsets of each plane in the int8 fragments (NarrowDeltaBytes), and the planes' alignment there.
        var deltaByte = new string?[planes];
        var deltaShift = new string?[planes];
        var planeAlign = new int[planes];
        var maxShift = new int[planes];
        for (int qp = 0; qp < planes; qp++)
        {
            deltaByte[qp] = e.OfThread(t, p.NarrowDeltaBytes[qp]);
            deltaShift[qp] = e.OfThread(t, p.NarrowDeltaShifts[qp]);
            planeAlign[qp] = Math.Min(Math.Min(align, 16), p.NarrowDeltaAlign(qp));
            maxShift[qp] = p.NarrowDeltaShifts[qp].Max();
        }

        // A codebook's entries (NarrowBook): the module's global array, and the thread's place in an entry (4t's).
        string? bookAt = null, within = null;
        if (p.NarrowBook)
        {
            bookAt = e.W();
            e.L($"mov.u64 {bookAt}, described_book;");
            within = e.OfThread(t, p.NarrowWithinDeltas);
        }

        var acc = new string[tile.TilesW * tile.TilesX * 4];
        for (int c = 0; c < acc.Length; c++)
        {
            acc[c] = e.F();
            e.L($"mov.f32 {acc[c]}, 0f00000000;");
        }

        string magic = e.B();
        e.L($"mov.b32 {magic}, {MagicBits};");

        // The pipeline over sub-spans of 64 values: x's stage toggles each sub-span, W's each span. The first span's weights
        // (which no kernel writes) are on their way before the wait for the kernels before (x is theirs).
        string i = e.B(), xso = e.B(), wso = e.B(), any = e.P(), kAt = e.B();
        string spanLoop = e.Label("SPAN"), spansDone = e.Label("SPANS_DONE"), noFirst = e.Label("NO_FIRST");
        e.L($"mov.u32 {i}, {sp0};");
        if (splitK)
        {
            e.L($"add.u32 {i}, {i}, {warp};");                           // this warp's first span
        }
        e.L($"mov.u32 {xso}, 0;");
        e.L($"mov.u32 {wso}, 0;");
        string wsoAhead = "";
        if (direct)
        {
            // Direct: the first wStages - 1 spans' weights on their way (a group each, empty past the range), then the wait.
            for (int st = 0; st < wStages - 1; st++)
            {
                string j = e.B(), skip = e.Label("NO_AHEAD");
                e.L($"add.u32 {j}, {i}, {st * splitWarps};");
                e.L($"setp.ge.u32 {any}, {j}, {sp1};");
                e.L($"@{any} bra {skip};");
                IssueW(j, (st * wStage).ToString(CultureInfo.InvariantCulture));
                e.Mark(skip);
                e.Commit();
            }

            e.Wait();
            wsoAhead = e.B();
            e.L($"mov.u32 {wsoAhead}, {(wStages - 1) * wStage};");
        }
        else
        {
            e.L($"setp.ge.u32 {any}, {i}, {sp1};");
            e.L($"@{any} bra {noFirst};");
            IssueW(i, wso);
            e.Mark(noFirst);
            e.Wait();
            string noFirstX = e.Label("NO_FIRST_X");
            e.L($"@{any} bra {noFirstX};");
            e.L($"mul.lo.u32 {kAt}, {i}, {spanValues};");
            IssueX(kAt, xso);
            e.Mark(noFirstX);
            e.Commit();
        }

        e.Mark(spanLoop);
        e.L($"setp.ge.u32 {any}, {i}, {sp1};");
        e.L($"@{any} bra {spansDone};");

        var rowBase = new string[aRows];
        var planeBases = new string[aRows][];
        for (int ar = 0; ar < aRows; ar++)
        {
            string first = e.W(), offset = e.B();
            rowBase[ar] = e.B();
            e.L($"mul.wide.u32 {first}, {i}, {spanBytes};");
            e.L($"add.u64 {first}, {first}, {aAt[ar]};");
            e.L($"cvt.u32.u64 {offset}, {first};");
            e.L($"and.b32 {offset}, {offset}, 15;");
            e.L($"add.u32 {rowBase[ar]}, {ws}, {wso};");
            e.L($"add.u32 {rowBase[ar]}, {rowBase[ar]}, {aRow[ar]};");
            e.L($"add.u32 {rowBase[ar]}, {rowBase[ar]}, {offset};");
            planeBases[ar] = DescribedPlaneBases(e, deltaByte, rowBase[ar]);
        }

        string next = e.B(), xsoNext = e.B(), wsoNext = e.B(), last = e.P();
        e.L($"add.u32 {next}, {i}, {splitWarps};");                            // (split warps: this warp's next span)
        if (direct)
        {
            // Direct: span i + (wStages - 1) · splitWarps's weights into the stage after the newest, then the wait for this
            // span's (all but the newest wStages - 1 groups); each stage the next in turn.
            string ahead = e.B(), noAhead = e.Label("NO_AHEAD");
            e.L($"add.u32 {ahead}, {i}, {(wStages - 1) * splitWarps};");
            e.L($"setp.ge.u32 {last}, {ahead}, {sp1};");
            e.L($"@{last} bra {noAhead};");
            IssueW(ahead, wsoAhead);
            e.Mark(noAhead);
            e.Commit();
            e.WaitGroup(wStages - 1);
            e.L($"{barrier}");
            string wrap = e.P();
            e.L($"add.u32 {wsoNext}, {wso}, {wStage};");
            e.L($"setp.ge.u32 {wrap}, {wsoNext}, {wStages * wStage};");
            e.L($"@{wrap} mov.u32 {wsoNext}, 0;");
        }
        else
        {
            e.L($"sub.u32 {wsoNext}, {wStage}, {wso};");
        }

        // Direct: this span's place in each digit's codes and in the scales' and sums' rows (a block of 32 values msBytes,
        // a chunk msBytes).
        var xSpan = new string[digits];
        string sSpan = "", sumSpan = "";
        if (direct)
        {
            string first = e.W(), units = e.B(), wide = e.W();
            e.L($"mul.wide.u32 {first}, {i}, {spanValues};");
            for (int d = 0; d < digits; d++)
            {
                xSpan[d] = e.W();
                e.L($"add.u64 {xSpan[d]}, {xDigit[d]}, {first};");
            }

            sSpan = e.W();
            e.L($"mul.lo.u32 {units}, {i}, {spanValues / 32};");
            e.L($"mul.wide.u32 {wide}, {units}, {msBytes};");
            e.L($"add.u64 {sSpan}, {sLane}, {wide};");
            if (mins)
            {
                sumSpan = e.W();
                e.L($"mul.lo.u32 {units}, {i}, {spanValues / chunk};");
                e.L($"mul.wide.u32 {wide}, {units}, {msBytes};");
                e.L($"add.u64 {sumSpan}, {sumLane}, {wide};");
            }
        }

        // A plane of digits' words of a pattern block (NarrowRadix), made as the loop enters the block, for one A row: each
        // set of four bytes a thread reads (NarrowRadixSets, in the block's byte order) loaded and looked up in the table
        // once, a byte's entry all its digits, at the byte its words' thread 0 starts at; then every word of the block from
        // the entries at its own first byte, in the order the steps take them (two a step: values 4t .. and 16 + 4t ..); the
        // span's W stage stays until the next span's.
        Queue<string> RadixBlockWords(int ar, int pb)
        {
            var entries = new (string[] Lo, string[] Hi)[p.NarrowRadixSets.Length];
            for (int start = 0; start < entries.Length; start++)
            {
                if (p.NarrowRadixSets[start] is not { } first)
                {
                    continue;
                }

                string offset = e.OfThread(t, first) ?? "0", at = e.B();
                e.L($"add.u32 {at}, {rowBase[ar]}, {offset};");
                // The four bytes: as few loads as the bytes' alignment allows (the row's, the pattern block's and each thread's).
                int piece = Math.Min(4, Math.Min(align, 16));
                while (piece > 1 && first.Any(f => (pb * p.PatternBytes + f) % piece != 0))
                {
                    piece /= 2;
                }

                var bytes = new string[4];
                for (int j = 0; j < 4; j += piece)
                {
                    string loaded = e.B();
                    e.L($"ld.shared.{(piece switch { 1 => "u8", 2 => "u16", _ => "u32" })} {loaded}, [{at}+{pb * p.PatternBytes + j}];");
                    for (int b = 0; b < piece; b++)
                    {
                        bytes[j + b] = e.B();
                        e.L($"bfe.u32 {bytes[j + b]}, {loaded}, {8 * b}, 8;");
                    }
                }

                var (lo, hi) = (new string[4], new string[4]);
                for (int b = 0; b < 4; b++)
                {
                    string entry = e.B();
                    (lo[b], hi[b]) = (e.B(), e.B());
                    e.L($"mad.lo.u32 {entry}, {bytes[b]}, 8, {radixTable};");
                    e.L($"ld.shared.v2.u32 {{{lo[b]}, {hi[b]}}}, [{entry}];");
                }

                entries[start] = (lo, hi);
            }

            // Each word: digit d of its set's four entries gathered by prmt (byte d of each, the low word's for d < 4, else the
            // high word's), each thread its own digit where they differ.
            string Gather(string[] from, int[] digit)
            {
                string sel = e.OfThread(t, [.. digit.Select(dg => dg % 4 | (dg % 4 + 4) << 4)]) ?? "64";   // digit 0: 0 | 4 << 4
                string a = e.B(), b = e.B(), word = e.B();
                e.L($"prmt.b32 {a}, {from[0]}, {from[1]}, {sel};");
                e.L($"prmt.b32 {b}, {from[2]}, {from[3]}, {sel};");
                e.L($"prmt.b32 {word}, {a}, {b}, 0x5410;");
                return word;
            }

            var words = new Queue<string>(2 * p.NarrowRadixWords.Length);
            for (int s = 0; s < p.NarrowRadixWords.Length; s++)
            {
                for (int h = 0; h < 2; h++)
                {
                    var (firstBytes, digits2) = p.NarrowRadixWords[s][h];
                    var (lo, hi) = entries[firstBytes[0]];
                    if (digits2.All(dg => dg < 4))
                    {
                        words.Enqueue(Gather(lo, digits2));
                    }
                    else if (digits2.All(dg => dg >= 4))
                    {
                        words.Enqueue(Gather(hi, digits2));
                    }
                    else
                    {
                        string low4 = Gather(lo, digits2), high4 = Gather(hi, digits2), upper = e.P(), result = e.B();
                        string place = e.OfThread(t, [.. digits2.Select(dg => dg >= 4 ? 1 : 0)]) ?? "0";
                        e.L($"setp.ne.u32 {upper}, {place}, 0;");
                        e.L($"selp.b32 {result}, {high4}, {low4}, {upper};");
                        words.Enqueue(result);
                    }
                }
            }

            return words;
        }

        // Each A row's words of the pattern block the loop is in (RadixBlockWords), taken in order.
        var radixWords = new Queue<string>[aRows];
        for (int sub = 0; sub < subs; sub++)
        {
            string bAt = "", colAt = "";
            if (!direct)
            {
                e.L($"sub.u32 {xsoNext}, {xStage}, {xso};");
                if (sub < subs - 1)
                {
                    e.L($"mul.lo.u32 {kAt}, {i}, {spanValues};");
                    e.L($"add.u32 {kAt}, {kAt}, {64 * (sub + 1)};");
                    IssueX(kAt, xsoNext);
                }
                else
                {
                    string noNext = e.Label("NO_NEXT");
                    e.L($"setp.ge.u32 {last}, {next}, {sp1};");
                    e.L($"@{last} bra {noNext};");
                    IssueW(next, wsoNext);
                    e.L($"mul.lo.u32 {kAt}, {next}, {spanValues};");
                    IssueX(kAt, xsoNext);
                    e.Mark(noNext);
                }

                e.Commit();
                e.WaitGroup(1);
                e.L($"{barrier}");
                string stage = e.B();
                (bAt, colAt) = (e.B(), e.B());
                e.L($"add.u32 {stage}, {xs}, {xso};");
                e.L($"add.u32 {bAt}, {stage}, {bOff};");
                e.L($"add.u32 {colAt}, {stage}, {colOff};");
            }

            // Each A row's block of the pattern pb, at [row, pb less the first pattern's] (the two steps' values 0 to 32 past the first: at most 32 / PatternValues + 2 patterns).
            var reads = new DescribedBlock?[aRows, 32 / p.PatternValues + 2];
            int pb0 = 64 * sub / p.PatternValues;
            for (int ks = 0; ks < 2; ks++)
            {
                int u = 64 * sub + 32 * ks, pb = u / p.PatternValues, step = u % p.PatternValues / 32;
                var fields = p.NarrowFields[step];

                // The A tiles: each row's two words of codes (values 4t .. and 16 + 4t ..) made int8, and its chunks' factors.
                var low = new string[aRows];
                var high = new string[aRows];
                var scale = new string[aRows, parts];
                var minimum = new string?[aRows, parts];
                for (int ar = 0; ar < aRows; ar++)
                {
                    if (reads[ar, pb - pb0] is not { } read)
                    {
                        read = new DescribedBlock(e, p, planeBases[ar], rowBase[ar], pb * p.PatternBytes, planeAlign, Math.Min(align, 16), deltaShift, codeTable, factorTables, maxShift);
                        reads[ar, pb - pb0] = read;
                    }

                    if (radixTable is not null)
                    {
                        if (step == 0)
                        {
                            radixWords[ar] = RadixBlockWords(ar, pb);         // the loop enters the row's pattern block
                        }

                        low[ar] = radixWords[ar].Dequeue();
                        high[ar] = radixWords[ar].Dequeue();
                    }
                    else if (p.NarrowBook)
                    {
                        // A codebook's: each four values one word of their entry (its index from the planes' fields), at the
                        // place value 4t (16 + 4t) takes in it.
                        int width = p.Description.Code.Width;
                        for (int half = 0; half < 2; half++)
                        {
                            string index = read.CodeOf(fields[4 * half]), at = e.W(), word = e.B();
                            e.L($"mul.wide.u32 {at}, {index}, {width};");
                            e.L($"add.u64 {at}, {at}, {bookAt};");
                            if (within is not null)
                            {
                                string wide = e.W();
                                e.L($"cvt.u64.u32 {wide}, {within};");
                                e.L($"add.u64 {at}, {at}, {wide};");
                            }

                            e.L($"ld.global.nc.b32 {word}, [{at}+{(32 * step + 16 * half) % width}];");
                            (half == 0 ? low : high)[ar] = word;
                        }
                    }
                    else
                    {
                        low[ar] = NarrowInt8(e, p, read.CodeWord(fields[..4]), byteTable);
                        high[ar] = NarrowInt8(e, p, read.CodeWord(fields[4..]), byteTable);
                    }
                    for (int part = 0; part < parts; part++)
                    {
                        var (sc, mn) = read.ScaleAndMin(p.NarrowGroups[step][part]);
                        scale[ar, part] = e.F();
                        if (sc is null)
                        {
                            e.L($"mov.f32 {scale[ar, part]}, {DescribedEmit.Immediate(unit, false)};");
                        }
                        else
                        {
                            e.L($"mul.rn.f32 {scale[ar, part]}, {sc}, {DescribedEmit.Immediate(unit, false)};");
                        }

                        if (mn is not null)
                        {
                            minimum[ar, part] = mn;
                            if (!p.Description.MinsAdded)
                            {
                                minimum[ar, part] = e.F();
                                e.L($"neg.f32 {minimum[ar, part]}, {mn};");
                            }
                        }
                    }
                }

                // The products of x's 8-row tile jx: B's two fragment words each digit (bHalf[d]: values 4t .. and 16 + 4t ..
                // of x row g of the tile), the scales of the C columns' x rows (2t, 2t + 1) and (minimums) their chunks' sums.
                void Products(int jx, string[][] bHalf, string[] xScale, string[,] xSum)
                {
                    for (int ia = 0; ia < tile.TilesW; ia++)
                    {
                        var dots = new string[digits, parts][];
                        for (int part = 0; part < parts; part++)
                        {
                            string a = chunk == 32 ? $"{{{low[2 * ia]}, {low[2 * ia + 1]}, {high[2 * ia]}, {high[2 * ia + 1]}}}"
                                : part == 0 ? $"{{{low[2 * ia]}, {low[2 * ia + 1]}}}" : $"{{{high[2 * ia]}, {high[2 * ia + 1]}}}";
                            for (int d = 0; d < digits; d++)
                            {
                                var b = bHalf[d];
                                dots[d, part] = [e.B(), e.B(), e.B(), e.B()];
                                string bs = chunk == 32 ? $"{{{b[0]}, {b[1]}}}" : $"{{{b[part]}}}";
                                e.L($"mma.sync.aligned.m16n8k{chunk}.row.col.s32.s8.s8.s32 {{{dots[d, part][0]}, {dots[d, part][1]}, {dots[d, part][2]}, {dots[d, part][3]}}}, {a}, {bs}, {{{magic}, {magic}, {magic}, {magic}}};");
                            }
                        }

                        for (int c = 0; c < 4; c++)
                        {
                            int ar = 2 * ia + c / 2, col = c % 2, index = (ia * tile.TilesX + jx) * 4 + c;
                            for (int part = 0; part < parts; part++)
                            {
                                // The digits' dot products, each exact (|sum| < 2^22) less the magic, joined d₁ + (d₂ + …) / 254.
                                string dot = "", value = e.F();
                                for (int d = digits - 1; d >= 0; d--)
                                {
                                    string bits = e.F(), exact = e.F();
                                    e.L($"mov.b32 {bits}, {dots[d, part][c]};");
                                    e.L($"sub.rn.f32 {exact}, {bits}, {DescribedEmit.Immediate(MagicValue, false)};");
                                    if (d == digits - 1)
                                    {
                                        dot = exact;
                                    }
                                    else
                                    {
                                        string joined = e.F();
                                        e.L($"fma.rn.f32 {joined}, {dot}, {DescribedEmit.Immediate(1.0 / 254, false)}, {exact};");
                                        dot = joined;
                                    }
                                }

                                e.L($"mul.rn.f32 {value}, {dot}, {scale[ar, part]};");
                                if (minimum[ar, part] is { } mnc)
                                {
                                    e.L($"fma.rn.f32 {value}, {mnc}, {xSum[part, col]}, {value};");
                                }

                                e.L($"fma.rn.f32 {acc[index]}, {value}, {xScale[col]}, {acc[index]};");
                            }
                        }
                    }
                }

                if (direct)
                {
                    var bHalf = new string[digits][];
                    string[] xScale = [e.F(), e.F()];
                    var xSum = new string[parts, 2];
                    // The lane's codes of x row m0 + g at values u + 4t and u + 16 + 4t, each digit's (zeros past x's rows).
                    for (int d = 0; d < digits; d++)
                    {
                        bHalf[d] = [e.B(), e.B()];
                        e.L($"mov.b32 {bHalf[d][0]}, 0;");
                        e.L($"mov.b32 {bHalf[d][1]}, 0;");
                        e.L($"@{xIn} ld.global.nc.u32 {bHalf[d][0]}, [{xSpan[d]}+{u}];");
                        e.L($"@{xIn} ld.global.nc.u32 {bHalf[d][1]}, [{xSpan[d]}+{u + 16}];");
                    }

                    // The scales of block u / 32 of rows m0 + 2t, 2t + 1; the sums of its chunks.
                    string off = e.W(), at = e.W();
                    e.L($"mov.f32 {xScale[0]}, 0f00000000;");
                    e.L($"mov.f32 {xScale[1]}, 0f00000000;");
                    e.L($"mul.wide.u32 {off}, {msBytes}, {u / 32};");
                    e.L($"add.u64 {at}, {sSpan}, {off};");
                    e.L($"@{sRowIn} ld.global.nc.v2.f32 {{{xScale[0]}, {xScale[1]}}}, [{at}];");
                    if (mins)
                    {
                        for (int part = 0; part < parts; part++)
                        {
                            (xSum[part, 0], xSum[part, 1]) = (e.F(), e.F());
                            e.L($"mov.f32 {xSum[part, 0]}, 0f00000000;");
                            e.L($"mov.f32 {xSum[part, 1]}, 0f00000000;");
                            e.L($"mul.wide.u32 {off}, {msBytes}, {u / chunk + part};");
                            e.L($"add.u64 {at}, {sumSpan}, {off};");
                            e.L($"@{sRowIn} ld.global.nc.v2.f32 {{{xSum[part, 0]}, {xSum[part, 1]}}}, [{at}];");
                        }
                    }

                    Products(0, bHalf, xScale, xSum);
                }

                for (int pair = 0; pair < (direct ? 0 : tile.TilesX / 2); pair++)
                {
                    var bd = new string[digits][];
                    for (int d = 0; d < digits; d++)
                    {
                        bd[d] = [e.B(), e.B(), e.B(), e.B()];
                        e.L($"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{bd[d][0]}, {bd[d][1]}, {bd[d][2]}, {bd[d][3]}}}, [{bAt}+{d * planeStride + pair * 16 * DescribedNarrowXRow + ks * 32}];");
                    }

                    for (int half = 0; half < 2; half++)
                    {
                        int jx = 2 * pair + half;
                        string[] xScale = [e.F(), e.F()];
                        e.L($"ld.shared.v2.f32 {{{xScale[0]}, {xScale[1]}}}, [{colAt}+{scaleAt + 4 * rowsX * ks + 4 * 8 * jx}];");
                        var xSum = new string[parts, 2];
                        if (mins)
                        {
                            for (int part = 0; part < parts; part++)
                            {
                                (xSum[part, 0], xSum[part, 1]) = (e.F(), e.F());
                                e.L($"ld.shared.v2.f32 {{{xSum[part, 0]}, {xSum[part, 1]}}}, [{colAt}+{sumAt + 4 * rowsX * (ks * parts + part) + 4 * 8 * jx}];");
                            }
                        }

                        Products(jx, [.. Enumerable.Range(0, digits).Select(d => new[] { bd[d][2 * half], bd[d][2 * half + 1] })], xScale, xSum);
                    }
                }
            }

            if (!direct)
            {
                e.L($"{barrier}");
                e.L($"mov.u32 {xso}, {xsoNext};");
            }
        }

        if (direct)
        {
            e.L($"{barrier}");                                             // (this stage is the next one written)
            string wrap = e.P();
            e.L($"add.u32 {wsoAhead}, {wsoAhead}, {wStage};");
            e.L($"setp.ge.u32 {wrap}, {wsoAhead}, {wStages * wStage};");
            e.L($"@{wrap} mov.u32 {wsoAhead}, 0;");
        }

        e.L($"mov.u32 {wso}, {wsoNext};");
        e.L($"mov.u32 {i}, {next};");
        e.L($"bra {spanLoop};");
        e.Mark(spansDone);
        e.WaitGroup(0);

        // The outputs: tile (ia, jx)'s value c at x row m0 + xRow0 + 8 jx + 2t + (c & 1), weight row n0 + wRow0 + 16 ia + 8 (c >> 1) + g;
        // `each(index, inside, offset)` for each (its acc index, whether it is inside y, its byte offset in a plane of y).
        void Outputs(Action<int, string, string> each)
        {
            for (int ia = 0; ia < tile.TilesW; ia++)
            {
                for (int h = 0; h < 2; h++)
                {
                    string colW = e.B(), inW = e.P();
                    e.L($"add.u32 {colW}, {n0}, {wRow0};");
                    e.L($"add.u32 {colW}, {colW}, {g};");
                    e.L($"add.u32 {colW}, {colW}, {16 * ia + 8 * h};");
                    e.L($"setp.lt.u32 {inW}, {colW}, {n};");
                    for (int jx = 0; jx < tile.TilesX; jx++)
                    {
                        for (int cx = 0; cx < 2; cx++)
                        {
                            string rowX = e.B(), inX = e.P(), at = e.W(), colWide = e.W();
                            e.L($"add.u32 {rowX}, {m0}, {xRow0};");
                            e.L($"mad.lo.u32 {rowX}, {t}, 2, {rowX};");
                            e.L($"add.u32 {rowX}, {rowX}, {8 * jx + cx};");
                            e.L($"setp.lt.u32 {inX}, {rowX}, {m};");
                            e.L($"and.pred {inX}, {inX}, {inW};");
                            e.L($"mul.wide.u32 {at}, {rowX}, {n};");
                            e.L($"cvt.u64.u32 {colWide}, {colW};");
                            e.L($"add.u64 {at}, {at}, {colWide};");
                            e.L($"shl.b64 {at}, {at}, 2;");
                            each((ia * tile.TilesX + jx) * 4 + 2 * h + cx, inX, at);
                        }
                    }
                }
            }
        }

        // As Outputs, `at` the output's byte offset from its tile's first, its rows `stride` floats apart (row rowX - m0,
        // column colW - n0): a split tile's plane of partials, the tile alone (stride RowsW) or in the whole output's (n).
        void TileOutputs(string rowFloats, Action<int, string, string> each)
        {
            for (int ia = 0; ia < tile.TilesW; ia++)
            {
                for (int h = 0; h < 2; h++)
                {
                    string colW = e.B(), inW = e.P(), colIn = e.B();
                    e.L($"add.u32 {colIn}, {wRow0}, {g};");
                    e.L($"add.u32 {colIn}, {colIn}, {16 * ia + 8 * h};");
                    e.L($"add.u32 {colW}, {n0}, {colIn};");
                    e.L($"setp.lt.u32 {inW}, {colW}, {n};");
                    for (int jx = 0; jx < tile.TilesX; jx++)
                    {
                        for (int cx = 0; cx < 2; cx++)
                        {
                            string rowIn = e.B(), rowX = e.B(), inX = e.P(), local = e.B(), at = e.W();
                            e.L($"mad.lo.u32 {rowIn}, {t}, 2, {xRow0};");
                            e.L($"add.u32 {rowIn}, {rowIn}, {8 * jx + cx};");
                            e.L($"add.u32 {rowX}, {m0}, {rowIn};");
                            e.L($"setp.lt.u32 {inX}, {rowX}, {m};");
                            e.L($"and.pred {inX}, {inX}, {inW};");
                            e.L($"mad.lo.u32 {local}, {rowIn}, {rowFloats}, {colIn};");
                            e.L($"mul.wide.u32 {at}, {local}, 4;");
                            each((ia * tile.TilesX + jx) * 4 + 2 * h + cx, inX, at);
                        }
                    }
                }
            }
        }

        string? afterStores = null;
        if (splitK)
        {
            // Split warps: every warp's sums into shared memory (the stages' room, every warp past its last span), then warp 0
            // adds them in warp order (its own, then warp 1's, ...) and alone stores the outputs.
            afterStores = e.Label("WARPS_DONE");
            string slot = e.B(), notFirst = e.P();
            e.L($"bar.sync 0;");
            e.L($"mad.lo.u32 {slot}, {warp}, 32, {lane};");
            e.L($"mul.lo.u32 {slot}, {slot}, {4 * acc.Length};");
            e.L($"add.u32 {slot}, {slot}, {smem};");
            e.L($"add.u32 {slot}, {slot}, {xBase};");
            for (int c = 0; c < acc.Length; c++)
            {
                e.L($"st.shared.f32 [{slot}+{4 * c}], {acc[c]};");
            }

            e.L($"bar.sync 0;");
            e.L($"setp.ne.u32 {notFirst}, {warp}, 0;");
            e.L($"@{notFirst} bra {afterStores};");
            for (int other = 1; other < splitWarps; other++)
            {
                for (int c = 0; c < acc.Length; c++)
                {
                    string value = e.F();
                    e.L($"ld.shared.f32 {value}, [{slot}+{4 * (other * 32 * acc.Length + c)}];");
                    e.L($"add.rn.f32 {acc[c]}, {acc[c]}, {value};");
                }
            }
        }

        string yPlane = e.W(), target = e.W();
        e.L($"mul.wide.u32 {yPlane}, {m}, {n};");
        e.L($"shl.b64 {yPlane}, {yPlane}, 2;");
        if (gatedPair)
        {
            // Pair: output n0 + wOut0 + 16 ia + 8 h + g of x row m0 + xRow0 + 8 jx + 2t + cx is act(gate) · up of the gate's
            // sum in tile ia and the up's in tile ia + TilesW / 2 (the same lane, the same place), by gated_act_f32's
            // instructions on them (its registers %af, %ap and %s_kind, the kind this kernel's constant; a label a value).
            e.L($"mov.u32 %s_kind, {gated};");
            int activations = 0;
            for (int ia = 0; ia < halfTiles; ia++)
            {
                for (int h = 0; h < 2; h++)
                {
                    string colW = e.B(), inW = e.P();
                    e.L($"add.u32 {colW}, {n0}, {wOut0};");
                    e.L($"add.u32 {colW}, {colW}, {g};");
                    e.L($"add.u32 {colW}, {colW}, {16 * ia + 8 * h};");
                    e.L($"setp.lt.u32 {inW}, {colW}, {n};");
                    for (int jx = 0; jx < tile.TilesX; jx++)
                    {
                        for (int cx = 0; cx < 2; cx++)
                        {
                            string rowX = e.B(), inX = e.P(), at = e.W(), colWide = e.W(), value = e.F();
                            e.L($"add.u32 {rowX}, {m0}, {xRow0};");
                            e.L($"mad.lo.u32 {rowX}, {t}, 2, {rowX};");
                            e.L($"add.u32 {rowX}, {rowX}, {8 * jx + cx};");
                            e.L($"setp.lt.u32 {inX}, {rowX}, {m};");
                            e.L($"and.pred {inX}, {inX}, {inW};");
                            e.L($"mul.wide.u32 {at}, {rowX}, {n};");
                            e.L($"cvt.u64.u32 {colWide}, {colW};");
                            e.L($"add.u64 {at}, {at}, {colWide};");
                            e.L($"shl.b64 {at}, {at}, 2;");
                            e.L($"add.u64 {at}, {at}, {y};");
                            int gateAt = (ia * tile.TilesX + jx) * 4 + 2 * h + cx, upAt = ((ia + halfTiles) * tile.TilesX + jx) * 4 + 2 * h + cx;
                            e.L($"mov.f32 %af1, {acc[gateAt]};");
                            e.L($"mov.f32 %af2, {acc[upAt]};");
                            e.Block(GatedActivationText("%af", "%ap", string.Create(CultureInfo.InvariantCulture, $"GACT{activations}")));
                            activations++;
                            e.L($"mul.f32 {value}, %af5, %af19;");
                            e.L($"@{inX} st.global.f32 [{at}], {value};");
                        }
                    }
                }
            }
        }
        else if (!streamed)
        {
            string zWide = e.W();
            e.L($"cvt.u64.u32 {zWide}, {z};");
            e.L($"mul.lo.u64 {target}, {yPlane}, {zWide};");
            e.L($"add.u64 {target}, {target}, {y};");
            Outputs((index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {target};");
                e.L($"@{inside} st.global.f32 [{to}], {acc[index]};");
            });
        }
        else
        {
            // A tile's blocks: the first is the block of step tile · all, the last the block of step tile · all + all - 1
            // (step i's block: ((i + 1) · G - 1) / total); this block's place j among them, their count.
            string tileWide = e.W(), firstStep = e.W(), wideAll = e.W(), wideG = e.W(), firstBlock = e.W(), lastBlock = e.W();
            string place = e.B(), blocks = e.B(), whole = e.P(), split = e.Label("SPLIT_TILE"), unitDone = e.Label("UNIT_DONE");
            e.L($"cvt.u64.u32 {tileWide}, {tileIndex};");
            e.L($"cvt.u64.u32 {wideAll}, {all};");
            e.L($"cvt.u64.u32 {wideG}, {blocksG};");
            e.L($"mul.lo.u64 {firstStep}, {tileWide}, {wideAll};");
            e.L($"add.u64 {firstBlock}, {firstStep}, 1;");
            e.L($"mul.lo.u64 {firstBlock}, {firstBlock}, {wideG};");
            e.L($"sub.u64 {firstBlock}, {firstBlock}, 1;");
            e.L($"div.u64 {firstBlock}, {firstBlock}, {total};");
            e.L($"add.u64 {lastBlock}, {firstStep}, {wideAll};");
            e.L($"mul.lo.u64 {lastBlock}, {lastBlock}, {wideG};");
            e.L($"sub.u64 {lastBlock}, {lastBlock}, 1;");
            e.L($"div.u64 {lastBlock}, {lastBlock}, {total};");
            e.L($"sub.u64 {lastBlock}, {lastBlock}, {firstBlock};");
            e.L($"cvt.u32.u64 {blocks}, {lastBlock};");
            e.L($"cvt.u32.u64 {place}, {firstBlock};");
            e.L($"sub.u32 {place}, {blockB}, {place};");
            e.L($"setp.ne.u32 {whole}, {blocks}, 0;");
            e.L($"@{whole} bra {split};");
            Outputs((index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {y};");
                e.L($"@{inside} st.global.f32 [{to}], {acc[index]};");
            });
            e.L($"bra {unitDone};");

            // A split tile: this block's sums into plane `place` of the tile's partials; seen before its count; the last block
            // adds plane 0, 1, ... The layout is p_per's top bit: set, the cut tiles' alone, a slot of p_per's planes (its
            // other bits) a tile, each plane the tile's RowsW x RowsX floats, the slot its first block's where the grid has
            // no more blocks than the product tiles (no two split tiles share a first block, since a tile cut at that
            // block's end leaves the next to begin past it), else its own; clear, the whole output's planes (the tile at its
            // place in each), where those take less.
            e.Mark(split);
            string placeWide = e.W(), slotBase = e.W(), slotPlanes = e.W(), tilePlane = e.W(), tilesCount = e.W(), byBlock = e.P();
            string bit = e.B(), compact = e.P(), rowStride = e.B(), cornerColumn = e.W(), corner = e.W();
            e.L($"and.b32 {bit}, {per}, 0x80000000;");
            e.L($"setp.ne.u32 {compact}, {bit}, 0;");
            e.L($"and.b32 {bit}, {per}, 0x7FFFFFFF;");
            e.L($"div.u64 {tilesCount}, {total}, {wideAll};");
            e.L($"setp.le.u64 {byBlock}, {wideG}, {tilesCount};");
            e.L($"selp.b64 {slotBase}, {firstBlock}, {tileWide}, {byBlock};");
            e.L($"mov.u64 {tilePlane}, {4L * rowsW * rowsX};");
            e.L($"cvt.u64.u32 {slotPlanes}, {bit};");
            e.L($"mul.lo.u64 {slotBase}, {slotBase}, {slotPlanes};");
            e.L($"mul.lo.u64 {slotBase}, {slotBase}, {tilePlane};");
            // The whole output's planes: the tile's corner (row m0, column n0) of plane 0, planes yPlane bytes apart.
            e.L($"mul.wide.u32 {corner}, {m0}, {n};");
            e.L($"cvt.u64.u32 {cornerColumn}, {n0};");
            e.L($"add.u64 {corner}, {corner}, {cornerColumn};");
            e.L($"shl.b64 {corner}, {corner}, 2;");
            e.L($"selp.b64 {slotBase}, {slotBase}, {corner}, {compact};");
            e.L($"add.u64 {slotBase}, {slotBase}, {parts0};");
            e.L($"selp.b64 {tilePlane}, {tilePlane}, {yPlane}, {compact};");
            e.L($"mov.u32 {rowStride}, {rowsW};");
            e.L($"selp.b32 {rowStride}, {rowStride}, {n}, {compact};");
            e.L($"cvt.u64.u32 {placeWide}, {place};");
            e.L($"mul.lo.u64 {target}, {tilePlane}, {placeWide};");
            e.L($"add.u64 {target}, {target}, {slotBase};");
            TileOutputs(rowStride, (index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {target};");
                e.L($"@{inside} st.global.f32 [{to}], {acc[index]};");
            });
            string isFirst = e.P(), lastOne = e.P(), lastAll = e.P(), counter = e.W(), old = e.B(), notCounted = e.Label("NOT_COUNTED"), offset = e.W();
            e.L($"membar.gl;");
            e.L($"bar.sync 0;");
            e.L($"setp.ne.u32 {lastOne}, 0, 0;");
            e.L($"setp.eq.u32 {isFirst}, {tid}, 0;");
            e.L($"mul.wide.u32 {offset}, {tileIndex}, 4;");
            e.L($"add.u64 {counter}, {counts}, {offset};");
            e.L($"@!{isFirst} bra {notCounted};");
            e.L($"atom.global.add.u32 {old}, [{counter}], 1;");
            e.L($"setp.eq.u32 {lastOne}, {old}, {blocks};");
            e.Mark(notCounted);
            e.L($"bar.red.or.pred {lastAll}, 0, {lastOne};");
            e.L($"@!{lastAll} bra {unitDone};");
            e.L($"membar.gl;");
            string j = e.B(), planeLoop = e.Label("PLANE"), planesDone = e.Label("PLANES_DONE"), more = e.P(), from = e.W();
            TileOutputs(rowStride, (index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {slotBase};");
                e.L($"@{inside} ld.global.cg.f32 {acc[index]}, [{to}];");
            });
            e.L($"mov.u32 {j}, 1;");
            e.L($"mov.u64 {from}, {slotBase};");
            e.Mark(planeLoop);
            e.L($"setp.gt.u32 {more}, {j}, {blocks};");
            e.L($"@{more} bra {planesDone};");
            e.L($"add.u64 {from}, {from}, {tilePlane};");
            TileOutputs(rowStride, (index, inside, at) =>
            {
                string to = e.W(), value = e.F();
                e.L($"add.u64 {to}, {at}, {from};");
                e.L($"@{inside} ld.global.cg.f32 {value}, [{to}];");
                e.L($"@{inside} add.rn.f32 {acc[index]}, {acc[index]}, {value};");
            });
            e.L($"add.u32 {j}, {j}, 1;");
            e.L($"bra {planeLoop};");
            e.Mark(planesDone);
            Outputs((index, inside, at) =>
            {
                string to = e.W();
                e.L($"add.u64 {to}, {at}, {y};");
                e.L($"@{inside} st.global.f32 [{to}], {acc[index]};");
            });
            e.L($"@{isFirst} st.global.u32 [{counter}], 0;");                 // the count zero again for the next launch
            e.Mark(unitDone);
            e.L($"bar.sync 0;");                                                  // every warp past the unit's shared memory
            e.L($"bra {unitLoop};");
            e.Mark(unitsDone!);
        }

        if (afterStores is not null)
        {
            e.Mark(afterStores);
        }

        e.L($"ret;");
        string head = (variant & NarrowThroughput) != 0 ? ThroughputPragma : "";
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{(gatedPair ? DescribedNarrowGatedName(p, align, shape, variant, gated) : DescribedNarrowName(p, align, shape, variant))}}(
                .param .u64 p_q, .param .u64 p_s, .param .u64 p_w, .param .u64 p_y, .param .u64 p_sums, .param .u64 p_parts, .param .u64 p_counts,{{(gatedPair ? " .param .u64 p_u," : "")}}
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_kp, .param .u32 p_rb, .param .u32 p_per
            )
            .maxntid {{threads}}, 1, 1
            {{EntryOpen(e.Waits)}}
            {{head}}
            """);
        sb.Append(e.Declarations());
        if (gatedPair)
        {
            sb.AppendLine("    .reg .f32 %af<20>;");                     // (GatedActivationText's registers)
            sb.AppendLine("    .reg .pred %ap<8>;");
            sb.AppendLine("    .reg .b32 %s_kind;");
        }

        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }

    // Four codes (a register's bytes) made the int8s the plan maps them to (DescribedPlan.NarrowShift): (code XOR flip) +
    // offset in each byte with no carry between bytes (codes of 7 bits or fewer: the offset added, or subtracted from each
    // byte with its top bit set where it is negative; 8-bit codes: each byte's low 7 bits added and its top bit XORed), or
    // each byte through the shared table.
    private static string NarrowInt8(DescribedEmit e, DescribedPlan p, string word, string? table)
    {
        if (table is not null)
        {
            string result = e.B();
            e.L($"mov.b32 {result}, 0;");
            for (int i = 0; i < 4; i++)
            {
                string code = e.B(), at = e.B(), value = e.B(), into = e.B();
                e.L($"bfe.u32 {code}, {word}, {8 * i}, 8;");
                e.L($"add.u32 {at}, {table}, {code};");
                e.L($"ld.shared.u8 {value}, [{at}];");
                e.L($"bfi.b32 {into}, {value}, {result}, {8 * i}, 8;");
                result = into;
            }

            return result;
        }

        string current = word;
        if (p.NarrowFlip != 0)
        {
            string flipped = e.B();
            e.L($"xor.b32 {flipped}, {current}, {0x01010101u * (uint)p.NarrowFlip};");
            current = flipped;
        }

        if (p.NarrowOffset != 0 && p.Description.Code.Bits > 7)
        {
            uint offset = (uint)(p.NarrowOffset & 0xFF), low = 0x01010101u * (offset & 0x7F), top = 0x01010101u * (offset & 0x80);
            string lows = e.B(), sum = e.B(), tops = e.B(), joined = e.B();
            e.L($"and.b32 {lows}, {current}, {0x7F7F7F7Fu};");
            e.L($"add.u32 {sum}, {lows}, {low};");
            e.L($"and.b32 {tops}, {current}, {0x80808080u};");
            e.L($"xor.b32 {tops}, {tops}, {top};");
            e.L($"xor.b32 {joined}, {sum}, {tops};");
            return joined;
        }

        if (p.NarrowOffset > 0)
        {
            string up = e.B();
            e.L($"add.u32 {up}, {current}, {0x01010101u * (uint)p.NarrowOffset};");
            current = up;
        }
        else if (p.NarrowOffset < 0)
        {
            string top = e.B(), down = e.B(), back = e.B();
            e.L($"or.b32 {top}, {current}, {0x80808080u};");
            e.L($"sub.u32 {down}, {top}, {0x01010101u * (uint)-p.NarrowOffset};");
            e.L($"xor.b32 {back}, {down}, {0x80808080u};");
            current = back;
        }

        return current;
    }

    // The tensor-core products' stores: y's plane z (p_y holds as many planes of [m, n] as the grid's z), tile (mt, nt)'s
    // value c at row m0 + 32 wm + 16 mt + g (+ 8 for c ≥ 2), column n0 + 32 wn + 8 nt + 2t (+ 1 for odd c), times the
    // column's scale where given; two columns a store where n is even.
    private static void DescribedStores(DescribedEmit e, string[] acc, string y, string m, string n, string z, string wm, string wn,
        string m0, string n0, string g, string t)
    {
        string plane = e.W(), zWide = e.W(), rowOut = e.B(), colOut = e.B(), even = e.P(), tmp = e.B();
        e.L($"mul.wide.u32 {plane}, {m}, {n};");
        e.L($"cvt.u64.u32 {zWide}, {z};");
        e.L($"mul.lo.u64 {plane}, {plane}, {zWide};");
        e.L($"shl.b64 {plane}, {plane}, 2;");
        e.L($"add.u64 {y}, {y}, {plane};");
        e.L($"mad.lo.u32 {rowOut}, {wm}, 32, {m0};");
        e.L($"add.u32 {rowOut}, {rowOut}, {g};");
        e.L($"mad.lo.u32 {colOut}, {wn}, 32, {n0};");
        e.L($"shl.b32 {tmp}, {t}, 1;");
        e.L($"add.u32 {colOut}, {colOut}, {tmp};");
        e.L($"and.b32 {tmp}, {n}, 1;");
        e.L($"setp.eq.u32 {even}, {tmp}, 0;");
        for (int nt = 0; nt < 4; nt++)
        {
            string col = e.B(), col1 = e.B(), in0 = e.P(), in1 = e.P();
            e.L($"add.u32 {col}, {colOut}, {8 * nt};");
            e.L($"add.u32 {col1}, {col}, 1;");
            e.L($"setp.lt.u32 {in0}, {col}, {n};");
            e.L($"setp.lt.u32 {in1}, {col1}, {n};");
            for (int mt = 0; mt < 2; mt++)
            {
                for (int half = 0; half < 2; half++)
                {
                    int c = (mt * 4 + nt) * 4 + 2 * half;
                    string row = e.B(), inRow = e.P(), yAt = e.W(), colWide = e.W(), both = e.P(), single = e.P(), s0p = e.P(), s1p = e.P();
                    e.L($"add.u32 {row}, {rowOut}, {16 * mt + 8 * half};");
                    e.L($"setp.lt.u32 {inRow}, {row}, {m};");
                    e.L($"mul.wide.u32 {yAt}, {row}, {n};");
                    e.L($"cvt.u64.u32 {colWide}, {col};");
                    e.L($"add.u64 {yAt}, {yAt}, {colWide};");
                    e.L($"shl.b64 {yAt}, {yAt}, 2;");
                    e.L($"add.u64 {yAt}, {yAt}, {y};");
                    e.L($"and.pred {both}, {inRow}, {in1};");
                    e.L($"and.pred {both}, {both}, {even};");
                    e.L($"@{both} st.global.v2.f32 [{yAt}], {{{acc[c]}, {acc[c + 1]}}};");
                    e.L($"not.pred {single}, {both};");
                    e.L($"and.pred {single}, {single}, {inRow};");
                    e.L($"and.pred {s0p}, {single}, {in0};");
                    e.L($"and.pred {s1p}, {single}, {in1};");
                    e.L($"@{s0p} st.global.f32 [{yAt}], {acc[c]};");
                    e.L($"@{s1p} st.global.f32 [{yAt}+4], {acc[c + 1]};");
                }
            }
        }
    }

    // x's float32 values widened to float64 (a wide plan's x, once a call): y[i] = x[i] for i below p_count.
    private static void DescribedWiden(StringBuilder sb, DescribedPlan p, int align, bool pairs) => sb.AppendLine(CultureInfo.InvariantCulture, $$"""
        .visible .entry {{DescribedWidenName(p, align, pairs)}}(
            .param .u64 p_x, .param .u64 p_y, .param .u32 p_count
        )
        .maxntid 256, 1, 1
        {{EntryOpen()}}
            .reg .pred %p<2>;
            .reg .b32 %r<4>;
            .reg .f32 %f<2>;
            .reg .f64 %d<2>;
            .reg .b64 %rd<6>;
            ld.param.u64 %rd1, [p_x];
            ld.param.u64 %rd2, [p_y];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            ld.param.u32 %r1, [p_count];
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %tid.x;
            mad.lo.u32 %r2, %r2, 256, %r3;
            setp.ge.u32 %p0, %r2, %r1;
            @%p0 bra DONE;
            mul.wide.u32 %rd3, %r2, 4;
            add.u64 %rd3, %rd3, %rd1;
            ld.global.f32 %f1, [%rd3];
            cvt.f64.f32 %d1, %f1;
            mul.wide.u32 %rd4, %r2, 8;
            add.u64 %rd4, %rd4, %rd2;
            st.global.f64 [%rd4], %d1;
        DONE:
            ret;
        }

        """);

    /// <summary>
    /// The stored lookup's threads a block at most: a group of four lanes a pattern block, the block's threads (a launch's,
    /// measured: CudaBackend.Typed.cs, GatherThreads) a quarter as many pattern blocks.
    /// </summary>
    internal const int DescribedGatherThreads = 256;

    // A group's stage of one pattern block: its bytes, 8 past them (a load wider than a field), 16-byte aligned.
    private static int DescribedGatherStage(DescribedPlan p) => (p.PatternBytes + 8 + 15) / 16 * 16;

    internal static string DescribedGatherName(DescribedPlan p, int align, bool pairs) => DescribedModuleName(p, align, pairs) + "_gather";

    /// <summary>Dynamic shared memory of the stored lookup in blocks of <paramref name="threads"/> threads: the tables and each group's stage.</summary>
    internal static int DescribedGatherShared(DescribedPlan p, int threads = DescribedGatherThreads) =>
        DescribedTablesBytes(p) + (p.NarrowRadix is { } radix ? 8 * radix.Length : 0) + threads / 4 * DescribedGatherStage(p);

    // The stored lookup (Gather of a table stored as the plan's type): y [count, dim] = the rows p_ids names of the table
    // (p_vocab rows of p_rb bytes as stored), each row's values read through the plan from its stored bytes, as the CPU's
    // described read writes them; an id outside the table gives zeros. Block b takes row b / p_chunks and its pattern
    // blocks 16 (b mod p_chunks) .. + 15: group g's four lanes copy block g's bytes as stored into the group's stage, then
    // lane t decodes the values it reads in each step (2t + 0, 1, 8, 9) and stores those within the row; the block's
    // threads (any whole groups up to DescribedGatherThreads) its groups. Nothing of the table is written anywhere but y's
    // values.
    // `gainRows` (GainRowsModule): a gain kept as stored (the table's one row, p_table) scaling rows of y in place, y [count,
    // dim] = y · (gain + p_offset), each gain value read through the plan in registers as the lookup reads it (the same
    // blocks, groups and lanes; block b the y row b / p_chunks), then the float32 add and multiply an RMS norm's gain takes
    // (RegisterNorm: add.f32 then mul.f32).
    private static void DescribedGather(StringBuilder sb, DescribedPlan p, int align, bool pairs, int tableWords, bool gainRows = false)
    {
        var e = new DescribedEmit();
        int stage = DescribedGatherStage(p), radixBytes = p.NarrowRadix is { } radix ? 8 * radix.Length : 0, tables = DescribedTablesBytes(p) + radixBytes;
        var (pointers, values) = gainRows ? DescribedParameters(e, ["p_table", "p_y"], ["p_count", "p_dim", "p_rb", "p_chunks"])
            : DescribedParameters(e, ["p_table", "p_ids", "p_y"], ["p_count", "p_dim", "p_vocab", "p_rb", "p_chunks"]);
        var (table, ids, y) = gainRows ? (pointers[0], "", pointers[1]) : (pointers[0], pointers[1], pointers[2]);
        var (dim, vocab, rb, chunksPerRow) = gainRows ? (values[1], "", values[2], values[3]) : (values[1], values[2], values[3], values[4]);
        string gainOffset = "";
        if (gainRows)
        {
            gainOffset = e.F();
            e.L($"ld.param.f32 {gainOffset}, [p_offset];");
        }

        // A value `f` at its place in y's row (`yAt`, within it where `store`): the lookup's store, or y's value scaled by it.
        void Store(string f, string store, string yAt)
        {
            if (!gainRows)
            {
                e.L($"@{store} st.global.f32 [{yAt}], {f};");
                return;
            }

            string old = e.F(), scaled = e.F();
            e.L($"mov.f32 {old}, 0f00000000;");
            e.L($"@{store} ld.global.f32 {old}, [{yAt}];");
            e.L($"add.f32 {f}, {f}, {gainOffset};");
            e.L($"mul.f32 {scaled}, {old}, {f};");
            e.L($"@{store} st.global.f32 [{yAt}], {scaled};");
        }
        string tid = e.B(), g = e.B(), t = e.B(), smem = e.B(), block = e.B(), row = e.B(), chunk = e.B(), j = e.B(), blocks = e.B(), threads = e.B(), groups = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"mov.u32 {threads}, %ntid.x;");
        e.L($"shr.u32 {groups}, {threads}, 2;");
        e.L($"shr.u32 {g}, {tid}, 2;");
        e.L($"and.b32 {t}, {tid}, 3;");
        e.L($"mov.u32 {smem}, described_smem;");
        DescribedTables(e, tid, smem, tableWords, threads);
        var (codeTable, factorTables) = DescribedTableBases(e, p, smem);
        string? radixTable = null;
        if (radixBytes > 0)
        {
            // A plane of digits' table (NarrowRadix) after the factors' tables, 16 bytes a thread at a time (coalesced).
            radixTable = e.B();
            e.L($"add.u32 {radixTable}, {smem}, {DescribedTablesBytes(p)};");
            string i0 = e.B(), past = e.P(), from0 = e.W(), to = e.B(), wide = e.W(), loop = e.Label("RADIX_TABLE"), loaded = e.Label("RADIX_TABLE_DONE");
            string[] v = [e.B(), e.B(), e.B(), e.B()];
            e.L($"mov.u32 {i0}, {tid};");
            e.Mark(loop);
            e.L($"setp.ge.u32 {past}, {i0}, {radixBytes / 16};");
            e.L($"@{past} bra {loaded};");
            e.L($"mov.u64 {from0}, described_radix;");
            e.L($"mul.wide.u32 {wide}, {i0}, 16;");
            e.L($"add.u64 {from0}, {from0}, {wide};");
            e.L($"ld.global.nc.v4.u32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [{from0}];");
            e.L($"shl.b32 {to}, {i0}, 4;");
            e.L($"add.u32 {to}, {to}, {radixTable};");
            e.L($"st.shared.v4.u32 [{to}], {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}};");
            e.L($"add.u32 {i0}, {i0}, {threads};");
            e.L($"bra {loop};");
            e.Mark(loaded);
        }

        e.L($"mov.u32 {block}, %ctaid.x;");
        e.L($"div.u32 {row}, {block}, {chunksPerRow};");
        e.L($"rem.u32 {chunk}, {block}, {chunksPerRow};");
        e.L($"mad.lo.u32 {j}, {chunk}, {groups}, {g};");
        e.L($"add.u32 {blocks}, {dim}, {p.PatternValues - 1};");
        e.L($"div.u32 {blocks}, {blocks}, {p.PatternValues};");

        // The row's id (an id outside the table reads nothing and stores zeros) and this group's pattern block.
        string id = e.B(), inTable = e.P(), valid = e.P(), idAt = e.W(), rowAt = e.W(), first = e.B(), firstWide = e.W();
        if (gainRows)
        {
            e.L($"mov.u32 {id}, 0;");                                         // (the gain: the table's one row)
            e.L($"setp.eq.u32 {inTable}, {id}, 0;");
        }
        else
        {
            e.L($"mul.wide.u32 {idAt}, {row}, 4;");
            e.L($"add.u64 {idAt}, {idAt}, {ids};");
            e.L($"ld.global.u32 {id}, [{idAt}];");
            e.L($"setp.lt.u32 {inTable}, {id}, {vocab};");
        }
        e.L($"setp.lt.u32 {valid}, {j}, {blocks};");
        e.L($"mul.wide.u32 {rowAt}, {id}, {rb};");
        e.L($"add.u64 {rowAt}, {rowAt}, {table};");
        e.L($"mul.lo.u32 {first}, {j}, {p.PatternBytes};");
        e.L($"cvt.u64.u32 {firstWide}, {first};");
        e.L($"add.u64 {rowAt}, {rowAt}, {firstWide};");

        // The block's bytes as stored into the group's stage, a byte a lane in turn (zeros past the row or outside the table).
        string stageAt = e.B(), b = e.B(), more = e.P(), take = e.P(), inRow = e.P(), byteValue = e.B(), at = e.B(), from = e.W(), bw = e.W();
        string copy = e.Label("COPY"), copied = e.Label("COPIED");
        e.L($"mad.lo.u32 {stageAt}, {g}, {stage}, {smem};");
        e.L($"add.u32 {stageAt}, {stageAt}, {tables};");
        e.L($"mov.u32 {b}, {t};");
        e.Mark(copy);
        e.L($"setp.ge.u32 {more}, {b}, {stage};");
        e.L($"@{more} bra {copied};");
        e.L($"add.u32 {at}, {first}, {b};");
        e.L($"setp.lt.u32 {inRow}, {at}, {rb};");
        e.L($"setp.lt.u32 {take}, {b}, {p.PatternBytes};");
        e.L($"and.pred {take}, {take}, {inRow};");
        e.L($"and.pred {take}, {take}, {inTable};");
        e.L($"and.pred {take}, {take}, {valid};");
        e.L($"mov.u32 {byteValue}, 0;");
        e.L($"cvt.u64.u32 {bw}, {b};");
        e.L($"add.u64 {from}, {rowAt}, {bw};");
        e.L($"@{take} ld.global.nc.u8 {byteValue}, [{from}];");
        e.L($"add.u32 {at}, {stageAt}, {b};");
        e.L($"st.shared.u8 [{at}], {byteValue};");
        e.L($"add.u32 {b}, {b}, 4;");
        e.L($"bra {copy};");
        e.Mark(copied);
        e.L($"bar.sync 0;");

        // Each step's four values of lane t, stored where they fall within the row.
        var (deltaByte, deltaShift, planeAlign) = DescribedDeltas(e, p, t, 16);
        var (within, factorWithin) = DescribedWithin(e, p, t);
        var planeBase = DescribedPlaneBases(e, deltaByte, stageAt);
        var read = new DescribedBlock(e, p, planeBase, stageAt, 0, planeAlign, 16, deltaShift, codeTable, factorTables, within: within, factorWithin: factorWithin);
        string kBase = e.B(), yRow = e.W();
        e.L($"mul.lo.u32 {kBase}, {j}, {p.PatternValues};");
        e.L($"shl.b32 {at}, {t}, 1;");
        e.L($"add.u32 {kBase}, {kBase}, {at};");
        e.L($"mul.wide.u32 {yRow}, {row}, {dim};");
        e.L($"shl.b64 {yRow}, {yRow}, 2;");
        e.L($"add.u64 {yRow}, {yRow}, {y};");
        if (radixTable is not null)
        {
            // A plane of digits: lane t's values 32 s + 16 h + 4t + i of each step s (the integer lane's words: four
            // consecutive bytes' one digit through the table, NarrowRadixWords), each int8 · 2^-shift · the chunk's scale
            // (+ its minimum), as the CPU's described read gives them.
            string kWord = e.B();
            e.L($"mul.lo.u32 {kWord}, {j}, {p.PatternValues};");
            float unit = MathF.ScaleB(1f, -p.NarrowShift);
            for (int s = 0; s < p.NarrowRadixWords.Length; s++)
            {
                for (int h = 0; h < 2; h++)
                {
                    var (firstBytes, digitsOf) = p.NarrowRadixWords[s][h];
                    string offset = e.OfThread(t, firstBytes) ?? "0", wordAt = e.B();
                    e.L($"add.u32 {wordAt}, {stageAt}, {offset};");
                    int piece = 4;
                    while (piece > 1 && firstBytes.Any(f => f % piece != 0))
                    {
                        piece /= 2;
                    }

                    var bytes = new string[4];
                    for (int q = 0; q < 4; q += piece)
                    {
                        string loaded = e.B();
                        e.L($"ld.shared.{(piece switch { 1 => "u8", 2 => "u16", _ => "u32" })} {loaded}, [{wordAt}+{q}];");
                        for (int r = 0; r < piece; r++)
                        {
                            bytes[q + r] = e.B();
                            e.L($"bfe.u32 {bytes[q + r]}, {loaded}, {8 * r}, 8;");
                        }
                    }

                    string digitAt = e.OfThread(t, [.. digitsOf.Select(dg => 8 * dg)]) ?? "0";
                    var (sc, mn) = read.ScaleAndMin(p.NarrowGroups[s][h]);
                    string scale = e.F();
                    if (sc is null)
                    {
                        e.L($"mov.f32 {scale}, {DescribedEmit.Immediate(unit, false)};");
                    }
                    else
                    {
                        e.L($"mul.rn.f32 {scale}, {sc}, {DescribedEmit.Immediate(unit, false)};");
                    }
                    for (int i = 0; i < 4; i++)
                    {
                        // The entry's digit: its 64 bits shifted by 8 · digit, the low byte sign-extended.
                        string entry = e.B(), lo = e.B(), hi = e.B(), both = e.W(), shifted = e.W(), low = e.B(), code = e.B(), f = e.F(), kv = e.B(), store = e.P(), yAt = e.W();
                        e.L($"mad.lo.u32 {entry}, {bytes[i]}, 8, {radixTable};");
                        e.L($"ld.shared.v2.u32 {{{lo}, {hi}}}, [{entry}];");
                        e.L($"mov.b64 {both}, {{{lo}, {hi}}};");
                        e.L($"shr.b64 {shifted}, {both}, {digitAt};");
                        e.L($"cvt.u32.u64 {low}, {shifted};");
                        e.L($"bfe.s32 {code}, {low}, 0, 8;");
                        e.L($"cvt.rn.f32.s32 {f}, {code};");
                        if (mn is null)
                        {
                            e.L($"mul.rn.f32 {f}, {f}, {scale};");
                        }
                        else
                        {
                            string minimum = mn;
                            if (!p.Description.MinsAdded)
                            {
                                minimum = e.F();
                                e.L($"neg.f32 {minimum}, {mn};");
                            }

                            e.L($"fma.rn.f32 {f}, {f}, {scale}, {minimum};");
                        }

                        e.L($"selp.f32 {f}, {f}, 0f00000000, {inTable};");
                        e.L($"shl.b32 {kv}, {t}, 2;");
                        e.L($"add.u32 {kv}, {kv}, {kWord};");
                        e.L($"add.u32 {kv}, {kv}, {32 * s + 16 * h + i};");
                        e.L($"setp.lt.u32 {store}, {kv}, {dim};");
                        e.L($"and.pred {store}, {store}, {valid};");
                        e.L($"mul.wide.u32 {yAt}, {kv}, 4;");
                        e.L($"add.u64 {yAt}, {yAt}, {yRow};");
                        Store(f, store, yAt);
                    }
                }
            }
        }

        for (int s = 0; s < (radixTable is null ? p.Steps : 0); s++)
        {
            for (int i = 0; i < 4; i++)
            {
                string v = read.Value(4 * s + i), f = e.F(), kv = e.B(), store = e.P(), yAt = e.W();
                if (p.Wide)
                {
                    e.L($"cvt.rn.f32.f64 {f}, {v};");
                }
                else
                {
                    e.L($"mov.f32 {f}, {v};");
                }

                e.L($"selp.f32 {f}, {f}, 0f00000000, {inTable};");
                e.L($"add.u32 {kv}, {kBase}, {16 * s + DescribedPlan.Columns[i]};");
                e.L($"setp.lt.u32 {store}, {kv}, {dim};");
                e.L($"and.pred {store}, {store}, {valid};");
                e.L($"mul.wide.u32 {yAt}, {kv}, 4;");
                e.L($"add.u64 {yAt}, {yAt}, {yRow};");
                Store(f, store, yAt);
            }
        }

        e.L($"ret;");
        if (gainRows)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $$"""
                .visible .entry {{GainRowsName(p, align, pairs)}}(
                    .param .u64 p_table, .param .u64 p_y,
                    .param .u32 p_count, .param .u32 p_dim, .param .u32 p_rb, .param .u32 p_chunks, .param .f32 p_offset
                )
                """);
        }
        else
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $$"""
                .visible .entry {{DescribedGatherName(p, align, pairs)}}(
                    .param .u64 p_table, .param .u64 p_ids, .param .u64 p_y,
                    .param .u32 p_count, .param .u32 p_dim, .param .u32 p_vocab, .param .u32 p_rb, .param .u32 p_chunks
                )
                """);
        }

        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .maxntid {{DescribedGatherThreads}}, 1, 1
            {{EntryOpen(e.Waits)}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }
}
