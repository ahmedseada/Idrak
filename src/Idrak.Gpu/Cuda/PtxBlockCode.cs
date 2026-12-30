// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using Idrak.Abstraction;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// How a type's stored rows are cut for the CUDA kernels made from its block program. A row repeats its byte layout every
/// few blocks: a stretch, the fewest whole blocks that hold whole 4-byte words and whole <see cref="Unit"/>s of values
/// (18-byte blocks of 32 values: two blocks, 9 words). Code written out for one stretch knows every byte's place in its
/// word, so whatever the block's size or alignment a kernel loads aligned words, each once, and works out no position.
/// </summary>
internal sealed class StoredFormat
{
    /// <summary>Values the kernels step a row by: the slices of k the few-row float32 product sums (gemv_nn_f32) and a tile's step.</summary>
    public const int Unit = 32;

    /// <summary>
    /// The longest stretch written out, in values: past it (blocks of an odd number of values, say 1021) positions are worked
    /// out as the kernel runs instead, so no type makes a kernel without bound. IDRAK_CUDA_STORED_STRETCH sets it at start
    /// (a kernel's text and the time to compile it grow with it). Results never depend on it.
    /// </summary>
    internal static int LongestStretch { get; } =
        int.TryParse(Environment.GetEnvironmentVariable("IDRAK_CUDA_STORED_STRETCH"), NumberStyles.Integer, CultureInfo.InvariantCulture, out int values) && values > 0 ? values : 4096;

    // A stretch grows past the shortest only for wider loads, so at most to an eighth of the longest; the few-row product's
    // until a thread has a word of its own line for each lane of a warp in flight (32 lanes of 4 bytes: a line).
    private static int WideValues => LongestStretch / 8;

    private const int WideBytes = Unit * sizeof(float);

    private static readonly ConditionalWeakTable<ElementType, StoredFormat> Formats = [];

    private StoredFormat(BlockProgram program)
    {
        Program = program;
        int values = Unit / (int)BigInteger.GreatestCommonDivisor(program.BlockValues, Unit);
        int bytes = 4 / (int)BigInteger.GreatestCommonDivisor(program.BlockBytes, 4);
        long stretch = (long)Math.Max(values, bytes) * program.BlockValues;       // both powers of two
        Stretch = stretch <= LongestStretch ? (int)stretch : 0;
        FixedPlaces = !Follows(program);
        Identity = int.Parse(program.Signature.AsSpan(0, 8), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
    }

    // Whether a load's place depends on bytes loaded before it.
    private static bool Follows(BlockProgram program)
    {
        var read = new bool[program.Instructions.Length];
        for (int i = 0; i < read.Length; i++)
        {
            var x = program.Instructions[i];
            bool given = (x.A >= 0 && read[x.A]) || (x.B >= 0 && read[x.B]) || (x.C >= 0 && read[x.C]);
            if (x.Op == BlockOp.Load && given)
            {
                return true;
            }

            read[i] = given || x.Op is BlockOp.Load or BlockOp.Table;
        }

        return false;
    }

    /// <summary>The decoder, widened as far as one block goes (its blocks are the type's own, never joined, so any row of whole blocks is whole).</summary>
    public BlockProgram Program { get; }

    /// <summary>The values of the shortest stretch, or 0 when it would be too long to write out.</summary>
    public int Stretch { get; }

    /// <summary>Whether every byte a value is read from lies at a place its position alone gives (no block's bytes say where others lie).</summary>
    public bool FixedPlaces { get; }

    /// <summary>The program's signature as one number, for the keys measured choices are kept under.</summary>
    public int Identity { get; }

    /// <summary>The bytes <paramref name="values"/> values (whole blocks) take.</summary>
    public int Bytes(int values) => checked(values / Program.BlockValues * Program.BlockBytes);

    /// <summary>The format of <paramref name="type"/>'s rows, or null for a type without a block program.</summary>
    public static StoredFormat? Of(ElementType type)
    {
        if (Formats.TryGetValue(type, out var known))
        {
            return known;
        }

        if (type.Decoder is not { } plain)
        {
            return null;
        }

        var program = plain;
        for (int lanes = Unit; lanes > 1; lanes /= 2)
        {
            if (type.DecoderFor(lanes) is { } wide && wide.BlockValues == plain.BlockValues && wide.Lanes <= Unit)
            {
                program = wide;
                break;
            }
        }

        return Formats.GetValue(type, _ => new StoredFormat(program));
    }

    /// <summary>
    /// The stretch the few-row product walks a row of <paramref name="k"/> values by: the shortest doubled while the row holds
    /// whole ones, until its words load four at a time and enough bytes are in flight.
    /// </summary>
    public int StretchFor(int k)
    {
        int stretch = Stretch;
        while (stretch > 0 && 2 * stretch <= WideValues && k % (2 * stretch) == 0 && (Bytes(stretch) % 16 != 0 || Bytes(stretch) < WideBytes))
        {
            stretch *= 2;
        }

        return stretch;
    }

    /// <summary>
    /// The stretch a tile's threads find their values in when rows of <paramref name="k"/> values are whole stretches (0
    /// otherwise): the shortest, or a longer one where that lets words load two or four at a time. Each place in it is code of
    /// its own, so it grows only for that.
    /// </summary>
    public int WholeStretchFor(int k)
    {
        if (Stretch == 0 || k % Stretch != 0)
        {
            return 0;
        }

        int best = Stretch;
        for (int stretch = 2 * Stretch; Bytes(best) % 16 != 0 && stretch <= WideValues && k % stretch == 0; stretch *= 2)
        {
            if (Bytes(stretch) % 8 == 0)
            {
                best = stretch;
            }
        }

        return best;
    }
}

/// <summary>What a stored kernel is compiled for besides the program: the scales and zero points kept apart (<see cref="StoredScales"/>) and the values of a row that share one (0: the whole row).</summary>
internal readonly record struct StoredScaleShape(bool Scales, bool Zeros, int BlockColumns)
{
    /// <summary>The shape as one number, for the keys measured choices are kept under.</summary>
    public int Identity => BlockColumns * 4 + (Scales ? 1 : 0) + (Zeros ? 2 : 0);

    /// <summary>The shape of <paramref name="layout"/> over rows of <paramref name="k"/> values.</summary>
    public static StoredScaleShape Of(bool scales, bool zeros, StoredScales layout, int k) =>
        !scales ? default : new(true, zeros, layout.BlockColumns >= k ? 0 : layout.BlockColumns);
}

/// <summary>
/// Writes PTX from a type's <see cref="BlockProgram"/>: registers, constants and tables of one kernel, and straight-line
/// code over a stretch of a stored row (<see cref="Open"/>, <see cref="Value"/>, <see cref="Close"/>) or over a few values
/// at a position known as the kernel runs (<see cref="Unit"/>). Every operation is written once however many values need
/// it, only what a value needs is written, and every float operation carries its rounding, so the driver's compiler never
/// fuses two: the values are the CPU's bit for bit.
/// </summary>
internal sealed class PtxBlockCode(StoredFormat format, StoredScaleShape scales = default) : IBlockEmitter<string>
{
    private readonly StringBuilder _guards = new(), _code = new(), _tables = new();
    private readonly Dictionary<string, string> _seen = new(StringComparer.Ordinal);
    private readonly SortedDictionary<int, (string Register, int First)> _words = [];
    private readonly Dictionary<(int Block, int First), (BlockProgram Program, string?[] Values, long[] Most)> _decoded = [];
    private readonly Dictionary<BlockTable, string> _tableNames = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<int, BlockProgram> _placed = [];
    private int _ints, _floats, _truths, _longs, _halves, _labels;
    private string _address = "", _at = "", _index = "0";
    private string? _left, _loadGuard;
    private int _origin, _multiple, _position;
    private Func<int, string>? _input;

    /// <summary>The address register of the row's scales, when the kernel has them.</summary>
    public string ScaleRow { get; set; } = "";

    /// <summary>The address register of the row's zero points, when the kernel has them.</summary>
    public string ZeroRow { get; set; } = "";

    /// <summary>
    /// The register of the bytes the row starts past a word, when the kernel's rows are not whole words (an odd number of
    /// 18-byte blocks, say): the row's address is then taken down to its word, and every word is put together from two.
    /// </summary>
    public string? Skew { get; set; }

    /// <summary>Whether the open stretches lie in shared memory, each row from a multiple of 16 bytes (<see cref="StoredFormat.FixedPlaces"/> only).</summary>
    public bool Staged { get; set; }

    /// <summary>The words one load may take: 4, 2 or 1, as the rows' address is known to be aligned.</summary>
    public int Widest { get; set; } = 4;

    /// <summary>
    /// Whether words of rows that are only known to start at a word are read in aligned 16-byte loads and picked out by the address
    /// (<see cref="LoadWindow"/>): for kernels whose threads each read a row of their own, where a load costs as many cache lines
    /// as a warp has threads, however few bytes it takes.
    /// </summary>
    public bool Windows { get; set; }

    /// <summary>A new 32-bit register.</summary>
    public string Int32() => string.Create(CultureInfo.InvariantCulture, $"%xi{_ints++}");

    /// <summary>A new float register.</summary>
    public string Float32() => string.Create(CultureInfo.InvariantCulture, $"%xf{_floats++}");

    /// <summary>A new predicate.</summary>
    public string Truth() => string.Create(CultureInfo.InvariantCulture, $"%xp{_truths++}");

    /// <summary>A new 64-bit register.</summary>
    public string Int64() => string.Create(CultureInfo.InvariantCulture, $"%xd{_longs++}");

    /// <summary>A new label.</summary>
    public string Label() => string.Create(CultureInfo.InvariantCulture, $"$B{_labels++}");

    /// <summary>The registers used, for the head of the kernel's body.</summary>
    public string Declarations => string.Create(CultureInfo.InvariantCulture, $"""
            .reg .b32 %xi<{_ints + 1}>;
            .reg .f32 %xf<{_floats + 1}>;
            .reg .pred %xp<{_truths + 1}>;
            .reg .b64 %xd<{_longs + 1}>;
            .reg .b16 %xh<{_halves + 1}>;
        """);

    /// <summary>The program's tables, for the module before the kernel.</summary>
    public string Tables => _tables.ToString();

    /// <summary>A float constant as PTX writes it.</summary>
    public static string Constant(float value) => string.Create(CultureInfo.InvariantCulture, $"0f{BitConverter.SingleToUInt32Bits(value):X8}");

    /// <summary>
    /// Starts straight-line code over the stretch at <paramref name="address"/>, whose first value is number
    /// <paramref name="at"/> of the row (a multiple of <paramref name="multiple"/>). With <paramref name="left"/>, the row's
    /// values from there on, nothing past them is read.
    /// </summary>
    public void Open(string address, string at, int multiple, string? left = null)
    {
        (_address, _at, _multiple, _left) = (address, at, multiple, left);
        _guards.Clear();
        _code.Clear();
        _seen.Clear();
        _words.Clear();
        _decoded.Clear();
    }

    /// <summary>Adds a line to the open code.</summary>
    public void Line(string line) => _code.Append("    ").Append(line).AppendLine(";");

    /// <summary>Appends the open code: the predicates, every word it reads (loaded together), then its operations.</summary>
    public void Close(StringBuilder to)
    {
        to.Append(_guards);
        if (Skew is { } skew)
        {
            LoadSkewed(to, skew);
            to.Append(_code);
            return;
        }

        string space = Staged ? "shared" : "global";
        int wide = Math.Min(Staged ? 4 : Widest, _left is not null || _multiple < format.Program.BlockValues || format.Bytes(_multiple) % 8 != 0 ? 1 : format.Bytes(_multiple) % 16 == 0 ? 4 : 2);
        var done = new HashSet<int>();
        bool windows = Windows && wide == 1 && !Staged && _left is null;
        foreach (var (word, (register, first)) in _words)
        {
            if (!done.Add(word))
            {
                continue;
            }

            if (windows && Enumerable.Range(word, WindowWords).Where(_words.ContainsKey).ToArray() is { Length: > 2 } together)
            {
                done.UnionWith(together);
                LoadWindow(to, word, together);
                continue;
            }

            int at = word / wide * wide;
            int needed = wide == 1 ? 1 : Enumerable.Range(at, wide).Count(_words.ContainsKey);
            if (needed > 1)
            {
                var registers = Enumerable.Range(at, wide).Select(w => _words.TryGetValue(w, out var known) ? known.Register : Int32()).ToArray();
                for (int w = at; w < at + wide; w++)
                {
                    done.Add(w);
                }

                to.AppendLine(CultureInfo.InvariantCulture, $"    ld.{space}.v{wide}.b32 {{{string.Join(", ", registers)}}}, [{_address}+{4 * at}];");
            }
            else if (_left is null)
            {
                to.AppendLine(CultureInfo.InvariantCulture, $"    ld.{space}.b32 {register}, [{_address}+{4 * word}];");
            }
            else
            {
                to.AppendLine(CultureInfo.InvariantCulture, $"    mov.b32 {register}, 0;\n    @{_seen[GuardKey(first)]} ld.global.b32 {register}, [{_address}+{4 * word}];");
            }
        }

        to.Append(_code);
    }

    // The words two aligned 16-byte loads hold wherever the first of them starts: eight, less the three it may start past the first.
    private const int WindowWords = 5;

    // Words of the open stretch, `word` the first and none more than WindowWords - 1 past it, from the aligned 16 bytes the first lies
    // in and those the last does (the same ones when all lie in them, so no byte is read outside 16 that hold a word of the
    // row), each picked by where the first starts: past two words, then past one.
    private void LoadWindow(StringBuilder to, int word, int[] words)
    {
        string start = Int64(), last = Int64(), low = Int32(), two = Truth(), one = Truth();
        string[] read = [.. Enumerable.Range(0, 8).Select(_ => Int32())];
        to.AppendLine(CultureInfo.InvariantCulture, $$"""
                add.u64 {{start}}, {{_address}}, {{4 * word}};
                add.u64 {{last}}, {{_address}}, {{4 * words[^1]}};
                cvt.u32.u64 {{low}}, {{start}};
                and.b64 {{start}}, {{start}}, -16;
                and.b64 {{last}}, {{last}}, -16;
                ld.global.v4.b32 { {{string.Join(", ", read[..4])}} }, [{{start}}];
                ld.global.v4.b32 { {{string.Join(", ", read[4..])}} }, [{{last}}];
            """);
        string eight = Int32(), four = Int32();
        to.AppendLine(CultureInfo.InvariantCulture, $"    and.b32 {eight}, {low}, 8;\n    and.b32 {four}, {low}, 4;\n    setp.ne.u32 {two}, {eight}, 0;\n    setp.ne.u32 {one}, {four}, 0;");
        var past = new Dictionary<int, string>();
        string PastTwo(int at)
        {
            if (!past.TryGetValue(at, out string? register))
            {
                past[at] = register = Int32();
                to.AppendLine(CultureInfo.InvariantCulture, $"    selp.b32 {register}, {read[at + 2]}, {read[at]}, {two};");
            }

            return register;
        }

        foreach (int w in words)
        {
            string next = PastTwo(w - word + 1), same = PastTwo(w - word);
            to.AppendLine(CultureInfo.InvariantCulture, $"    selp.b32 {_words[w].Register}, {next}, {same}, {one};");
        }
    }

    // The words of rows that start within a word: each from the two aligned words it lies across. A word past the row is not
    // read (it may be past the storage): the second of a row's last pair, when the row ends in the first.
    private void LoadSkewed(StringBuilder to, string skew)
    {
        if (_words.Count == 0)
        {
            return;
        }

        string shift = Int32(), end = Int32();
        to.AppendLine(CultureInfo.InvariantCulture, $"    shl.b32 {shift}, {skew}, 3;");
        if (_left is not null)
        {
            to.AppendLine(CultureInfo.InvariantCulture, $"""
                    div.u32 {end}, {_left}, {format.Program.BlockValues};
                    mad.lo.u32 {end}, {end}, {format.Program.BlockBytes}, {skew};
                """);
        }

        var raw = new SortedDictionary<int, string>();
        foreach (int word in _words.Keys)
        {
            raw[word] = "";
            raw[word + 1] = "";
        }

        foreach (int word in raw.Keys.ToArray())
        {
            string register = raw[word] = Int32();
            if (_left is null)
            {
                to.AppendLine(CultureInfo.InvariantCulture, $"    ld.global.b32 {register}, [{_address}+{4 * word}];");
                continue;
            }

            string within = Truth();
            to.AppendLine(CultureInfo.InvariantCulture, $"""
                    mov.b32 {register}, 0;
                    setp.gt.u32 {within}, {end}, {4 * word};
                    @{within} ld.global.b32 {register}, [{_address}+{4 * word}];
                """);
        }

        foreach (var (word, (register, _)) in _words)
        {
            to.AppendLine(CultureInfo.InvariantCulture, $"    shf.r.wrap.b32 {register}, {raw[word]}, {raw[word + 1]}, {shift};");
        }
    }

    /// <summary>The predicate that value <paramref name="position"/> of the open stretch lies within the row; null when all do.</summary>
    public string? Guard(int position)
    {
        if (_left is null)
        {
            return null;
        }

        string key = GuardKey(position);
        if (!_seen.TryGetValue(key, out string? guard))
        {
            guard = Truth();
            _seen[key] = guard;
            _guards.AppendLine(CultureInfo.InvariantCulture, $"    setp.gt.u32 {guard}, {_left}, {position};");
        }

        return guard;
    }

    private static string GuardKey(int position) => string.Create(CultureInfo.InvariantCulture, $"within {position}");

    /// <summary>The register of value <paramref name="position"/> of the open stretch, scaled; anything where it lies past the row.</summary>
    public string Value(int position)
    {
        var program = format.Program;
        int block = position / program.BlockValues, within = position % program.BlockValues, first = within / program.Lanes * program.Lanes;
        if (!_decoded.TryGetValue((block, first), out var decoded))
        {
            if (!_placed.TryGetValue(first, out var placed))
            {
                _placed[first] = placed = program.At(first);
            }

            decoded = (placed, new string?[placed.Instructions.Length], Unknown(placed));
            _decoded[(block, first)] = decoded;
        }

        (_origin, _position) = (block * program.BlockBytes, block * program.BlockValues);
        string value = Evaluate(decoded, decoded.Program.Outputs[within - first]);
        return Scaled(value, position);
    }

    // (value − zero) · scale, each rounded, as the stores compute them.
    private string Scaled(string value, int position)
    {
        if (!scales.Scales)
        {
            return value;
        }

        string index = ScaleIndex(position, out int constant);
        string address = index == "0" ? ScaleRow : Operation('d', "add.u64", ScaleRow, Operation('d', "mul.wide.u32", index, "4"));
        if (scales.Zeros)
        {
            string zeroAddress = index == "0" ? ZeroRow : Operation('d', "add.u64", ZeroRow, Operation('d', "mul.wide.u32", index, "4"));
            value = Operation('f', "sub.rn.f32", value, Read('f', "ld.global.f32", zeroAddress, 4 * constant, position));
        }

        return Operation('f', "mul.rn.f32", value, Read('f', "ld.global.f32", address, 4 * constant, position));
    }

    // Which of the row's scales value `position` takes: a register (or "0") and a constant to add.
    private string ScaleIndex(int position, out int constant)
    {
        int columns = scales.BlockColumns;
        constant = 0;
        if (columns == 0)
        {
            return "0";
        }

        string group = columns.ToString(CultureInfo.InvariantCulture);
        if (_multiple % columns == 0)
        {
            constant = position / columns;
            return Operation('i', "div.u32", _at, group);
        }

        return columns % _multiple == 0
            ? Operation('i', "div.u32", _at, group)
            : Operation('i', "div.u32", Operation('i', "add.u32", _at, position.ToString(CultureInfo.InvariantCulture)), group);
    }

    // A load written once, under the guard of the first value that needs it.
    private string Read(char kind, string instruction, string address, int offset, int position)
    {
        string key = string.Create(CultureInfo.InvariantCulture, $"{instruction} [{address}+{offset}]");
        if (_seen.TryGetValue(key, out string? known))
        {
            return known;
        }

        string register = New(kind);
        _seen[key] = register;
        if ((_loadGuard ?? Guard(position)) is { } guard)
        {
            _code.AppendLine(CultureInfo.InvariantCulture, $"    mov.b32 {register}, 0;\n    @{guard} {instruction} {register}, [{address}+{offset}];");
        }
        else
        {
            _code.AppendLine(CultureInfo.InvariantCulture, $"    {instruction} {register}, [{address}+{offset}];");
        }

        return register;
    }

    /// <summary>
    /// The values <paramref name="at"/> to <paramref name="at"/> + <paramref name="count"/> − 1 of the stored row at address
    /// <paramref name="row"/>, in a register each, zeros from <paramref name="length"/> on. <paramref name="at"/> is a
    /// multiple of <paramref name="count"/> (a divisor of <see cref="StoredFormat.Unit"/>) and one for a whole warp: each
    /// place in the stretch has code of its own, and the warp takes one. With <paramref name="whole"/>, the stretch
    /// (<see cref="StoredFormat.WholeStretchFor"/>) every value asked for lies in a whole one of: no value is checked against
    /// the row's length, and words load up to <see cref="Widest"/> at a time.
    /// </summary>
    public string[] Unit(StringBuilder to, int count, string row, string at, string length, int whole = 0)
    {
        var values = new string[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = Float32();
        }

        if (format.Stretch == 0)
        {
            Anywhere(to, values, row, at, length);
            return values;
        }

        int stretch = whole > 0 ? whole : format.Stretch, copies = stretch / count;
        string number = Int32(), start = Int32(), address = Int64();
        string? left = whole > 0 ? null : Int32();
        to.AppendLine(CultureInfo.InvariantCulture, $"""
                div.u32 {number}, {at}, {stretch};
                mul.lo.u32 {start}, {number}, {stretch};
                mul.wide.u32 {address}, {number}, {format.Bytes(stretch)};
                add.u64 {address}, {address}, {row};
            """);
        if (left is not null)
        {
            to.AppendLine($"    min.u32 {left}, {start}, {length};\n    sub.u32 {left}, {length}, {left};");
        }

        string joined = Label();
        var labels = new string[copies];
        if (copies > 1)
        {
            string which = Int32(), targets = Label();
            for (int i = 0; i < copies; i++)
            {
                labels[i] = Label();
            }

            to.AppendLine(CultureInfo.InvariantCulture, $"""
                    sub.u32 {which}, {at}, {start};
                    div.u32 {which}, {which}, {count};
                {targets}: .branchtargets {string.Join(", ", labels)};
                    brx.idx.uni {which}, {targets};
                """);
        }

        for (int copy = 0; copy < copies; copy++)
        {
            if (copies > 1)
            {
                to.AppendLine($"{labels[copy]}:");
            }

            Open(address, start, stretch, left);
            for (int i = 0; i < count; i++)
            {
                int position = copy * count + i;
                string value = Value(position);
                _code.AppendLine(Guard(position) is { } guard ? $"    selp.f32 {values[i]}, {value}, 0f00000000, {guard};" : $"    mov.f32 {values[i]}, {value};");
            }

            Close(to);
            if (copies > 1)
            {
                to.AppendLine($"    bra.uni {joined};");
            }
        }

        to.AppendLine($"{joined}:");
        return values;
    }

    // Unit for a type whose stretch is too long to write out: each value's block and place in it worked out as the kernel runs.
    private void Anywhere(StringBuilder to, string[] values, string row, string at, string length)
    {
        var program = format.Program;
        int lanes = Math.Min(program.Lanes, values.Length);
        for (int i = 0; i < values.Length; i += lanes)
        {
            string position = Int32(), block = Int32(), within = Int32(), address = Int64(), guard = Truth(), first = Int32();
            to.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {position}, {at}, {i};
                    setp.lt.u32 {guard}, {position}, {length};
                    div.u32 {block}, {position}, {program.BlockValues};
                    mul.lo.u32 {within}, {block}, {program.BlockValues};
                    sub.u32 {within}, {position}, {within};
                    and.b32 {first}, {within}, {-program.Lanes};
                    mul.wide.u32 {address}, {block}, {program.BlockBytes};
                    add.u64 {address}, {address}, {row};
                """);
            Open(address, position, lanes);
            (_index, _loadGuard, _origin, _position) = (first, guard, 0, 0);
            var decoded = (program, new string?[program.Instructions.Length], Unknown(program));
            for (int lane = 0; lane < lanes; lane++)
            {
                string value;
                if (program.Lanes <= values.Length)
                {
                    value = Evaluate(decoded, program.Outputs[lane]);
                }
                else
                {
                    // More lanes than asked for: the one at the value's place.
                    value = "0f00000000";
                    for (int other = lane; other < program.Lanes; other++)
                    {
                        string here = Operation('p', "setp.eq.u32", Operation('i', "sub.u32", within, first), (other - lane).ToString(CultureInfo.InvariantCulture));
                        value = Operation('f', "selp.f32", Evaluate(decoded, program.Outputs[other]), value, here);
                    }
                }

                value = Scaled(value, lane);
                string inside = lane == 0 ? guard : Operation('p', "setp.lt.u32", Operation('i', "add.u32", position, lane.ToString(CultureInfo.InvariantCulture)), length);
                _code.AppendLine(CultureInfo.InvariantCulture, $"    selp.f32 {values[i + lane]}, {value}, 0f00000000, {inside};");
            }

            Close(to);
            (_index, _loadGuard) = ("0", null);
        }
    }

    /// <summary>
    /// Writes an encoder: the words of <paramref name="encoder"/>'s block from its values, each given by
    /// <paramref name="input"/>.
    /// </summary>
    public string[] Encode(StringBuilder to, BlockProgram encoder, Func<int, string> input)
    {
        Open("", "0", 1);
        _input = input;
        var decoded = (encoder, new string?[encoder.Instructions.Length], Unknown(encoder));
        var words = new string[encoder.Outputs.Length];
        for (int w = 0; w < words.Length; w++)
        {
            words[w] = Evaluate(decoded, encoder.Outputs[w]);
        }

        Close(to);
        _input = null;
        return words;
    }

    private static long[] Unknown(BlockProgram program)
    {
        var most = new long[program.Instructions.Length];
        Array.Fill(most, -2);
        return most;
    }

    // Instruction `id`, and before it only those it needs.
    private string Evaluate((BlockProgram Program, string?[] Values, long[] Most) code, int id)
    {
        if (code.Values[id] is { } known)
        {
            return known;
        }

        var program = code.Program;
        var x = program.Instructions[id];
        string Of(int operand) => Evaluate(code, operand);
        string value;
        if (Field(code, id) is { } field)
        {
            value = Extract(field.Word, field.Shift, field.Bits);
        }
        else if (x.Op == BlockOp.ToFloat && Small(code, x.A, out int small, out int added))
        {
            // u + c with 0 <= u < 2^22: u in the low bits of 2^23 is the float 2^23 + u, and taking 2^23 - c away is exact.
            // Three operations every pipeline runs, where a conversion has a slower one of its own.
            string set = Operation('i', "or.b32", Of(small), "0x4B000000");
            value = Operation('f', "add.rn.f32", Operation('f', "mov.b32", set), Constant(added - 8388608f));
        }
        else if (x.Op == BlockOp.Table)
        {
            value = Entry(code, x);
        }
        else
        {
            value = x.Op switch
            {
                BlockOp.Constant => x.Kind == BlockKind.Float ? Float(BitConverter.Int32BitsToSingle(x.Value)) : Int(x.Value),
                BlockOp.Index => Index(),
                BlockOp.Load => Load(Of(x.A), program.Instructions[x.B].Value, x.Value, x.Alignment),
                BlockOp.Select => Select(Of(x.A), Of(x.B), Of(x.C), x.Kind),
                BlockOp.Value => _input!(program.Instructions[x.A].Value),
                BlockOp.ToFloat or BlockOp.AsFloat or BlockOp.HalfToFloat or BlockOp.AsInt or BlockOp.ToInt or BlockOp.ToHalf => Unary(x.Op, Of(x.A)),
                _ => Binary(x.Op, Of(x.A), Of(x.B)),
            };
        }

        code.Values[id] = value;
        return value;
    }

    // The bits of one loaded word instruction `id` is (a byte, a nibble of one, a word's field), so a shift, a mask and the
    // byte's own place in its word are one extraction; null when it is something else.
    private (string Word, int Shift, int Bits)? Field((BlockProgram Program, string?[] Values, long[] Most) code, int id)
    {
        var x = code.Program.Instructions[id];
        int? Known(int operand) => code.Program.Instructions[operand] is { Op: BlockOp.Constant } c ? c.Value : null;
        switch (x.Op)
        {
            case BlockOp.Load when _loadGuard is null && Known(x.A) is { } offset:
                int at = _origin + offset + code.Program.Instructions[x.B].Value;
                return (at & 3) + x.Value <= 4 ? (Word(at >> 2), 8 * (at & 3), 8 * x.Value) : null;
            case BlockOp.And when Known(x.B) is { } mask && mask > 0 && BitOperations.IsPow2((uint)mask + 1) && Field(code, x.A) is { } field:
                return field with { Bits = Math.Min(field.Bits, BitOperations.PopCount((uint)mask)) };
            case BlockOp.ShiftRight when Known(x.B) is { } shift && Field(code, x.A) is { } field && shift < field.Bits:
                return (field.Word, field.Shift + shift, field.Bits - shift);
            default:
                return null;
        }
    }

    private string Extract(string word, int shift, int bits)
    {
        if (bits == 32)
        {
            return word;
        }

        string moved = shift == 0 ? word : Operation('i', "shr.u32", word, shift.ToString(CultureInfo.InvariantCulture));
        return shift + bits == 32 ? moved : Operation('i', "and.b32", moved, ((1 << bits) - 1).ToString(CultureInfo.InvariantCulture));
    }

    // Word `word` of the open stretch, loaded once under the guard of the first block that reads it.
    private string Word(int word)
    {
        Guard(_position);
        if (_words.TryGetValue(word, out var known))
        {
            if (_position < known.First)
            {
                _words[word] = (known.Register, _position);
            }

            return known.Register;
        }

        string register = Int32();
        _words[word] = (register, _position);
        return register;
    }

    // Whether integer `id` is u + c with u's value from 0 to 2^22 and c a constant of at most 2^22.
    private static bool Small((BlockProgram Program, string?[] Values, long[] Most) code, int id, out int small, out int added)
    {
        (small, added) = (id, 0);
        var x = code.Program.Instructions[id];
        if (x.Op == BlockOp.Add && code.Program.Instructions[x.B] is { Op: BlockOp.Constant } c)
        {
            (small, added) = (x.A, c.Value);
        }

        return Most(code, small) is >= 0 and < 1 << 22 && Math.Abs((long)added) <= 1 << 22;
    }

    // The largest value integer `id` takes when it is known never to be negative; −1 otherwise.
    private static long Most((BlockProgram Program, string?[] Values, long[] Most) code, int id)
    {
        if (code.Most[id] != -2)
        {
            return code.Most[id];
        }

        var x = code.Program.Instructions[id];
        long Of(int operand) => Most(code, operand);
        int? Known(int operand) => code.Program.Instructions[operand] is { Op: BlockOp.Constant } c ? c.Value : null;
        long most = -1;
        switch (x.Op)
        {
            case BlockOp.Constant when x.Kind == BlockKind.Int && x.Value >= 0:
                most = x.Value;
                break;
            case BlockOp.Index:
                most = code.Program.BlockValues;
                break;
            case BlockOp.Load when x.Value < 4:
                most = (1L << (8 * x.Value)) - 1;
                break;
            case BlockOp.Table when code.Program.Tables[x.Value] is { Kind: BlockKind.Int } table:
                foreach (int word in table.Words)
                {
                    most = word < 0 ? long.MaxValue : Math.Max(most, word);
                }

                break;
            case BlockOp.And when Known(x.B) is >= 0 and var mask:
                most = Of(x.A) is >= 0 and var masked ? Math.Min(masked, mask) : mask;
                break;
            case BlockOp.Or or BlockOp.Xor when Of(x.A) is >= 0 and var a && Of(x.B) is >= 0 and var b:
                most = (a | b) == 0 ? 0 : (1L << (64 - BitOperations.LeadingZeroCount((ulong)(a | b)))) - 1;
                break;
            case BlockOp.Add when Of(x.A) is >= 0 and var p && Of(x.B) is >= 0 and var q:
                most = p + q;
                break;
            case BlockOp.Multiply when Of(x.A) is >= 0 and < int.MaxValue and var p && Of(x.B) is >= 0 and < int.MaxValue and var q:
                most = p * q;
                break;
            case BlockOp.ShiftLeft when Known(x.B) is >= 0 and < 31 and var left && Of(x.A) is >= 0 and < int.MaxValue and var moved:
                most = moved << left;
                break;
            case BlockOp.ShiftRight when Known(x.B) is > 0 and < 32 and var right:
                most = (Of(x.A) is >= 0 and var whole ? whole : uint.MaxValue) >> right;
                break;
            case BlockOp.Select when x.Kind == BlockKind.Int && Of(x.B) is >= 0 and var one && Of(x.C) is >= 0 and var other:
                most = Math.Max(one, other);
                break;
        }

        return code.Most[id] = most > int.MaxValue ? -1 : most;
    }

    // The low bits of integer `id` known to be zero.
    private static int Zeros(BlockProgram program, int id)
    {
        var x = program.Instructions[id];
        int? Known(int operand) => program.Instructions[operand] is { Op: BlockOp.Constant } c ? c.Value : null;
        return x.Op switch
        {
            BlockOp.Constant => x.Value == 0 ? 32 : BitOperations.TrailingZeroCount(x.Value),
            BlockOp.ShiftLeft when Known(x.B) is { } left => Math.Min(32, left + Zeros(program, x.A)),
            BlockOp.Multiply when Known(x.B) is { } factor and not 0 => Math.Min(32, BitOperations.TrailingZeroCount(factor) + Zeros(program, x.A)),
            BlockOp.And when Known(x.B) is { } mask and not 0 => BitOperations.TrailingZeroCount(mask),
            BlockOp.Add => Math.Min(Zeros(program, x.A), Zeros(program, x.B)),
            _ => 0,
        };
    }

    // A table's entry: the index's constant part goes into the address, and entries that lie together (an index known to be
    // even, or a multiple of four) are read as one, so a grid of eight codes in two words is one load.
    private string Entry((BlockProgram Program, string?[] Values, long[] Most) code, BlockInstruction x)
    {
        var table = code.Program.Tables[x.Value];
        var index = code.Program.Instructions[x.A];
        int variable = x.A, constant = 0;
        if (index.Op == BlockOp.Add && code.Program.Instructions[index.B] is { Op: BlockOp.Constant } c && c.Value >= 0)
        {
            (variable, constant) = (index.A, c.Value);
        }

        int together = Math.Min(4, 1 << Math.Min(2, Zeros(code.Program, variable)));
        while (table.Words.Length % together != 0)
        {
            together /= 2;
        }

        int first = constant / together * together;
        char kind = table.Kind == BlockKind.Float ? 'f' : 'i';
        string address = Place(table, Evaluate(code, variable));
        string key = string.Create(CultureInfo.InvariantCulture, $"entry {address}+{first}");
        if (!_seen.TryGetValue(key, out string? entries))
        {
            var registers = new string[together];
            for (int i = 0; i < together; i++)
            {
                registers[i] = New(kind);
            }

            entries = string.Join(", ", registers);
            _seen[key] = entries;
            _code.AppendLine(together == 1
                ? string.Create(CultureInfo.InvariantCulture, $"    ld.global.b32 {entries}, [{address}+{4 * first}];")
                : string.Create(CultureInfo.InvariantCulture, $"    ld.global.v{together}.b32 {{{entries}}}, [{address}+{4 * first}];"));
        }

        return entries.Split(", ")[constant - first];
    }

    // The address of entry `index` of a table, which is written into the module the first time it is read. In global memory:
    // its threads read a table at 32 places at once, which the first-level cache serves and the constant cache does one place
    // at a time (a type of 2-bit grids multiplied 2.5 times slower from .const).
    private string Place(BlockTable table, string index)
    {
        if (!_tableNames.TryGetValue(table, out string? name))
        {
            name = string.Create(CultureInfo.InvariantCulture, $"block_table_{_tableNames.Count}");
            _tableNames[table] = name;
            _tables.Append(CultureInfo.InvariantCulture, $".global .align 16 .b32 {name}[{table.Words.Length}] = {{");
            for (int i = 0; i < table.Words.Length; i++)
            {
                _tables.Append(i == 0 ? "" : ", ").Append(CultureInfo.InvariantCulture, $"0x{table.Words[i]:X8}");
            }

            _tables.AppendLine("};");
        }

        string start = Operation('d', "mov.u64", name);
        return index == "0" ? start : Operation('d', "add.u64", start, Operation('d', "mul.wide.s32", index, "4"));   // signed: with a constant part taken into the address the rest may be negative
    }

    private string New(char kind) => kind switch
    {
        'i' => Int32(),
        'f' => Float32(),
        'p' => Truth(),
        'h' => string.Create(CultureInfo.InvariantCulture, $"%xh{_halves++}"),
        _ => Int64(),
    };

    // One instruction of the open code, written the first time these operands take it.
    private string Operation(char kind, string instruction, params ReadOnlySpan<string> operands)
    {
        string key = $"{instruction} {string.Join(", ", operands)}";
        if (_seen.TryGetValue(key, out string? known))
        {
            return known;
        }

        string register = New(kind);
        _seen[key] = register;
        _code.Append("    ").Append(instruction).Append(' ').Append(register).Append(", ").AppendJoin(", ", operands).AppendLine(";");
        return register;
    }

    /// <inheritdoc />
    public string Int(int value) => value.ToString(CultureInfo.InvariantCulture);

    /// <inheritdoc />
    public string Float(float value) => Constant(value);

    /// <inheritdoc />
    public string Index() => _index;

    /// <inheritdoc />
    public string Load(string offset, int constant, int bytes, int alignment)
    {
        if (_loadGuard is null && int.TryParse(offset, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int fixedOffset))
        {
            // Bytes that lie across two words (a load within one is a Field).
            int at = _origin + fixedOffset + constant, shift = 8 * (at & 3);
            string low = Word(at >> 2);
            if (shift == 0)
            {
                return Extract(low, 0, 8 * bytes);
            }

            string both = Operation('i', "shf.r.wrap.b32", low, Word((at >> 2) + 1), shift.ToString(CultureInfo.InvariantCulture));
            return bytes == 4 ? both : Operation('i', "and.b32", both, ((1 << (8 * bytes)) - 1).ToString(CultureInfo.InvariantCulture));
        }

        // An offset the block's own bytes give, or a position known only as the kernel runs: loads as wide as the alignment
        // promised allows (a misaligned one is an error on the device).
        string address = offset == "0" ? _address : Operation('d', "add.u64", _address, Operation('d', "cvt.s64.s32", offset));
        if (Skew is { } skew)
        {
            address = Operation('d', "add.u64", address, Operation('d', "cvt.u64.u32", skew));
        }

        int place = _origin + constant, width = Math.Min(bytes, Math.Max(1, alignment));
        string value = "";
        for (int b = 0; b < bytes; b += width)
        {
            string part = Read('i', width switch { 1 => "ld.global.u8", 2 => "ld.global.u16", _ => "ld.global.b32" }, address, place + b, _position);
            string moved = b == 0 ? part : Operation('i', "shl.b32", part, (8 * b).ToString(CultureInfo.InvariantCulture));
            value = b == 0 ? moved : Operation('i', "or.b32", value, moved);
        }

        return value;
    }

    /// <inheritdoc />
    public string Table(int number, BlockTable table, string index) =>
        Operation(table.Kind == BlockKind.Float ? 'f' : 'i', "ld.global.b32", $"[{Place(table, index)}]");

    /// <inheritdoc />
    public string Binary(BlockOp op, string a, string b) => op switch
    {
        BlockOp.Add => Operation('i', "add.s32", a, b),
        BlockOp.Subtract => Operation('i', "sub.s32", a, b),
        BlockOp.Multiply => Operation('i', "mul.lo.s32", a, b),
        BlockOp.And => Operation('i', "and.b32", a, b),
        BlockOp.Or => Operation('i', "or.b32", a, b),
        BlockOp.Xor => Operation('i', "xor.b32", a, b),
        BlockOp.ShiftLeft => Operation('i', "shl.b32", a, b),
        BlockOp.ShiftRight => Operation('i', "shr.u32", a, b),
        BlockOp.ShiftRightSigned => Operation('i', "shr.s32", a, b),
        BlockOp.Equal => Operation('p', "setp.eq.s32", a, b),
        BlockOp.Less => Operation('p', "setp.lt.s32", a, b),
        // The rounding is written on each float operation: without it the compiler may fuse a product into a sum.
        BlockOp.FloatAdd => Operation('f', "add.rn.f32", a, b),
        BlockOp.FloatSubtract => Operation('f', "sub.rn.f32", a, b),
        BlockOp.FloatMultiply => Operation('f', "mul.rn.f32", a, b),
        BlockOp.FloatDivide => Operation('f', "div.rn.f32", a, b),
        BlockOp.FloatLess => Operation('p', "setp.lt.f32", a, b),
        _ => throw new NotSupportedException($"The block operation {op} takes no two values."),
    };

    // An encoder's input (Encode); a decoder has none.
    string IBlockEmitter<string>.Value(int index) => _input!(index);

    /// <inheritdoc />
    public string Unary(BlockOp op, string a) => op switch
    {
        BlockOp.ToFloat => Operation('f', "cvt.rn.f32.s32", a),
        BlockOp.AsFloat => Operation('f', "mov.b32", a),
        BlockOp.HalfToFloat => Operation('f', "cvt.f32.f16", Operation('h', "cvt.u16.u32", a)),
        BlockOp.AsInt => Operation('i', "mov.b32", a),
        BlockOp.ToInt => Operation('i', "cvt.rni.s32.f32", a),
        BlockOp.ToHalf => Operation('i', "cvt.u32.u16", Operation('h', "cvt.rn.f16.f32", a)),
        _ => throw new NotSupportedException($"The block operation {op} takes no single value."),
    };

    /// <inheritdoc />
    public string Select(string condition, string a, string b, BlockKind kind) =>
        !condition.StartsWith('%') ? condition != "0" ? a : b
        : Operation(kind == BlockKind.Float ? 'f' : 'i', kind == BlockKind.Float ? "selp.f32" : "selp.b32", a, b, condition);
}
