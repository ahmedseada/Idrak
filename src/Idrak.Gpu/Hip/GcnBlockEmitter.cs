// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Hip;

/// <summary>Where a program's block lies for each lane of a wave: <see cref="Base"/> (a scalar pair) + <see cref="Offset"/> (a vector register, bytes).</summary>
/// <param name="Base">The address the lanes' offsets count from.</param>
/// <param name="Offset">The lane's bytes from there to its block's first byte.</param>
/// <param name="Index">The position decoded first: a scalar register (one for the wave), a vector one (a lane's own), or empty where the program has none.</param>
/// <param name="Values">An encoder's values: the address of the block's first (a scalar pair).</param>
/// <param name="ValuesOffset">The lane's bytes from there.</param>
/// <param name="MostIndex">The largest <paramref name="Index"/> may be.</param>
internal sealed record GcnBlockPlace(string Base, string Offset, string Index = "", string Values = "", string ValuesOffset = "", uint MostIndex = int.MaxValue);

/// <summary>A value of a program being written: an operation on earlier ones, and its register once written.</summary>
internal sealed class GcnBlockNode
{
    internal required int Id { get; init; }

    internal required BlockOp Op { get; init; }

    internal required BlockKind Kind { get; init; }

    internal GcnBlockNode? A { get; init; }

    internal GcnBlockNode? B { get; init; }

    internal GcnBlockNode? C { get; init; }

    /// <summary>A constant's bits, a load's constant offset, a table's number, a value's position.</summary>
    internal int Value { get; init; }

    internal int Bytes { get; init; }

    internal int Alignment { get; init; }

    internal GcnBlockPlace? Place { get; init; }

    /// <summary>The largest an integer may be, read as unsigned.</summary>
    internal uint Most { get; init; } = uint.MaxValue;

    /// <summary>The operations one on another that it ends.</summary>
    internal int Depth { get; init; }

    /// <summary>The memory reads it waits for, one after another.</summary>
    internal int Level;

    /// <summary>What holds it, once written.</summary>
    internal GcnBlockEmitter.Source? Result;

    /// <summary>A load narrower than the word it was read with: the word's register and the bit it starts at.</summary>
    internal GcnBlockEmitter.Source? Word;

    internal int WordShift, WordBits;

    internal bool Memory => Op is BlockOp.Load or BlockOp.Table or BlockOp.Value;
}

/// <summary>
/// Writes a <see cref="BlockProgram"/> as GCN over a kernel text's virtual registers, for a wave of 64 lanes that each
/// decode a block of their own (or encode one). The program's operations are gathered first (this is the
/// <see cref="IBlockEmitter{T}"/> the program is translated with) and written by <see cref="Write"/>, which knows them all:
/// <list type="bullet">
/// <item>Memory first (rule 80): the reads that wait for nothing are written together, then those that wait for them (a
/// table's entries), so a wave has them all in flight; then each output's own arithmetic, in the outputs' order, so few
/// registers are held at once.</item>
/// <item>Reads joined: the bytes a program takes one by one are read as the words around them, up to four words an
/// instruction, never past the block. A word may start on any byte: every generation this library writes reads global
/// memory unaligned (AMD's drivers set the alignment mode so, and AMD's own compiler counts on it); without
/// <c>unaligned</c> every read keeps the alignment the program states, the rest put together from bytes.</item>
/// <item>One value for the wave on the scalar unit: what follows from a uniform position alone.</item>
/// <item>Shifts and masks of one word as one bit-field instruction, a byte of a word straight to a float.</item>
/// <item>Float operations as the program states them, each rounded alone: v_mul_f32, v_add_f32, never fused; the kernels'
/// descriptors keep subnormals. A halves' conversions take the 64-bit form, whose operands may be any register on every
/// generation (gfx11's short form reads a 16-bit operand's register number as 7 bits and a half).</item>
/// </list>
/// </summary>
internal sealed class GcnBlockEmitter(IGcnText text, string tables, IReadOnlyList<BlockTable> programTables, bool unaligned) : IBlockEmitter<GcnBlockNode>
{
    /// <summary>The largest constant offset a global instruction takes on every family (gfx10: 12 bits, signed).</summary>
    internal const int MostOffset = 2047;

    // Values a program too large to hold them all keeps at hand, in groups of four (an encoder of long blocks).
    private const int KeptGroups = 8;

    // The addresses kept for tables past an instruction's constant, each in a pair of the 100 scalar registers: a program of
    // many tables adds the start of those past the last to its index.
    private const int MostTableBases = 8;

    private readonly Dictionary<string, string> _constants = new(StringComparer.Ordinal);
    private readonly Dictionary<(string, int), string> _bases = [];
    private readonly Dictionary<(string, string), string> _offsets = [];
    private readonly List<(GcnBlockPlace Place, int Group, int First)> _kept = [];
    private readonly List<(string Pair, int From)> _tableBases = [];
    private readonly int[] _tableStarts = Starts(programTables);
    private readonly Dictionary<(GcnBlockPlace Place, int Offset, int Bytes), (Source Word, int Shift, int Bits, Source? Whole)> _block = [];
    private int _ids, _reads;
    private bool _keepAll = true;

    /// <summary>Where the kernel's current block is; captured by the reads made after it is set.</summary>
    public GcnBlockPlace? Place { get; set; }

    /// <summary>How an encoder's value is read when its row may end within a block (null: straight from <see cref="GcnBlockPlace.Values"/>).</summary>
    public Func<int, string>? ReadValue { get; set; }

    /// <summary>How several values, or inputs (<see cref="Input"/>), are read together: their registers, in the order asked.</summary>
    public Func<int[], string[]>? ReadInputs { get; set; }

    /// <summary>The words of <paramref name="tables"/>, one table after another, as the kernels' <c>tables</c> argument points to them.</summary>
    internal static int[] TableWords(IReadOnlyList<BlockTable> tables)
    {
        var words = new int[tables.Sum(t => t.Words.Length)];
        int at = 0;
        foreach (var table in tables)
        {
            table.Words.CopyTo(words.AsSpan(at));
            at += table.Words.Length;
        }

        return words;
    }

    /// <summary>The first word of each table in <see cref="TableWords"/>.</summary>
    internal static int[] Starts(IReadOnlyList<BlockTable> tables)
    {
        var starts = new int[tables.Count];
        for (int i = 1; i < starts.Length; i++)
        {
            starts[i] = starts[i - 1] + tables[i - 1].Words.Length;
        }

        return starts;
    }

    /// <summary>
    /// Once, before the first <see cref="Write"/> and on every path to it: the addresses of the tables a constant offset does
    /// not reach, each for as many of them as start within a constant of it.
    /// </summary>
    public void Begin()
    {
        foreach (int start in _tableStarts)
        {
            int bytes = 4 * start;
            if (bytes > MostOffset && _tableBases.Count < MostTableBases && (_tableBases.Count == 0 || bytes - _tableBases[^1].From > MostOffset))
            {
                _tableBases.Add((Moved(tables, F($"0x{bytes:x}")), bytes));
            }
        }
    }

    // ---- The program's operations, gathered --------------------------------------------------------------------------

    // Equal operations made before one Write are one: the parts of a program that several blocks share (a position's
    // shifts, where a kernel decodes from several rows at the same place) are written once.
    private readonly Dictionary<(BlockOp Op, BlockKind Kind, int A, int B, int C, int Value, int Bytes, object? Where), GcnBlockNode> _made = [];

    private GcnBlockNode Make(BlockOp op, BlockKind kind, uint most, GcnBlockNode? a = null, GcnBlockNode? b = null, GcnBlockNode? c = null, int value = 0, int bytes = 0,
        int alignment = 0, GcnBlockPlace? place = null, string? index = null)
    {
        var key = (op, kind, a?.Id ?? -1, b?.Id ?? -1, c?.Id ?? -1, value, bytes, (object?)place ?? index);
        if (!_made.TryGetValue(key, out var node))
        {
            _made[key] = node = new()
            {
                Id = _ids++, Op = op, Kind = kind, A = a, B = b, C = c, Value = value, Bytes = bytes, Alignment = alignment, Place = place, Most = most,
                Result = index is null ? null : Held(index), Depth = 1 + Math.Max(a?.Depth ?? 0, Math.Max(b?.Depth ?? 0, c?.Depth ?? 0)),
            };
            if (op == BlockOp.Load && a is null && _block.TryGetValue((place!, value, bytes), out var read))
            {
                (node.Word, node.WordShift, node.WordBits, node.Result) = read;
            }
        }

        return node;
    }

    public GcnBlockNode Int(int value) => Make(BlockOp.Constant, BlockKind.Int, (uint)value, value: value);

    public GcnBlockNode Float(float value) => Make(BlockOp.Constant, BlockKind.Float, uint.MaxValue, value: BitConverter.SingleToInt32Bits(value));

    public GcnBlockNode Index() => Place is { Index.Length: > 0 } place
        ? Make(BlockOp.Index, BlockKind.Int, place.MostIndex, index: place.Index)
        : throw new InvalidOperationException("The program reads its position, and the kernel gave none.");

    public GcnBlockNode Load(GcnBlockNode offset, int constant, int bytes, int alignment)
    {
        bool known = offset.Op == BlockOp.Constant;
        return Make(BlockOp.Load, BlockKind.Int, bytes == 4 ? uint.MaxValue : (1u << (8 * bytes)) - 1, known ? null : offset,
            value: known ? offset.Value + constant : constant, bytes: bytes, alignment: alignment, place: Place);
    }

    public GcnBlockNode Table(int number, BlockTable table, GcnBlockNode index)
    {
        number = NumberOf(number, table);
        if (!_mostEntry.TryGetValue(table, out uint most))
        {
            foreach (int word in table.Words)
            {
                most = Math.Max(most, (uint)word);
            }

            _mostEntry[table] = most;
        }

        return Make(BlockOp.Table, table.Kind, most, index, value: number);
    }

    private readonly Dictionary<BlockTable, uint> _mostEntry = [];

    // A program written for one position numbers the tables it still reads there: each is one of those the kernel was given.
    private int NumberOf(int number, BlockTable table)
    {
        static bool Same(BlockTable a, BlockTable b) => ReferenceEquals(a, b) || (a.Kind == b.Kind && a.Words.SequenceEqual(b.Words));
        if (number < programTables.Count && Same(programTables[number], table))
        {
            return number;
        }

        for (int i = 0; i < programTables.Count; i++)
        {
            if (Same(programTables[i], table))
            {
                return i;
            }
        }

        throw new InvalidOperationException("The program reads a table the kernel was not given.");
    }

    /// <summary>The entry at word <paramref name="start"/> + <paramref name="index"/> of the program's tables, one after another: a table that changes from pass to pass of a loop.</summary>
    public GcnBlockNode TableFrom(GcnBlockNode start, GcnBlockNode index, BlockKind kind, uint most) => Make(BlockOp.Table, kind, most, Binary(BlockOp.Add, index, start), value: AnyTable);

    // The number of all the tables together.
    private const int AnyTable = -1;

    /// <summary>What a register holds, a loop's input or an earlier result: a vector or scalar one, a pair for a truth value a lane.</summary>
    public GcnBlockNode Register(string register, BlockKind kind, uint most)
    {
        var node = Make(BlockOp.Index, kind, most, index: register);
        node.Result = kind == BlockKind.Bool ? new(register, GcnHeld.Vector) : node.Result;
        return node;
    }

    /// <summary>Input <paramref name="id"/> of a loop's body, which <see cref="ReadInputs"/> reads.</summary>
    public GcnBlockNode Input(int id, BlockKind kind, uint most) => Make(BlockOp.Value, kind, most, value: id);

    public GcnBlockNode Value(int index) => Make(BlockOp.Value, BlockKind.Float, uint.MaxValue, value: index, place: Place);

    public GcnBlockNode Binary(BlockOp op, GcnBlockNode a, GcnBlockNode b)
    {
        ulong x = a.Most, y = b.Most, bits = Mask(BitsOf(a.Most | b.Most));
        int? shift = b.Op == BlockOp.Constant ? b.Value & 31 : null;
        ulong most = op switch
        {
            BlockOp.Add => x + y,
            BlockOp.Multiply => x * y,
            BlockOp.And => Math.Min(x, y),
            BlockOp.Or or BlockOp.Xor => bits,
            BlockOp.ShiftLeft when shift is { } s => x << s,
            BlockOp.ShiftRight => shift is { } s ? x >> s : x,
            _ => uint.MaxValue,
        };
        var kind = op switch
        {
            BlockOp.Equal or BlockOp.Less or BlockOp.FloatLess => BlockKind.Bool,
            BlockOp.FloatAdd or BlockOp.FloatSubtract or BlockOp.FloatMultiply or BlockOp.FloatDivide => BlockKind.Float,
            _ => BlockKind.Int,
        };
        return Make(op, kind, most > uint.MaxValue ? uint.MaxValue : (uint)most, a, b);
    }

    public GcnBlockNode Unary(BlockOp op, GcnBlockNode a) =>
        Make(op, op is BlockOp.AsInt or BlockOp.ToInt or BlockOp.ToHalf ? BlockKind.Int : BlockKind.Float,
            op switch { BlockOp.ToHalf => 0xFFFF, BlockOp.AsInt or BlockOp.AsFloat => a.Most, _ => uint.MaxValue }, a);

    public GcnBlockNode Select(GcnBlockNode condition, GcnBlockNode a, GcnBlockNode b, BlockKind kind) =>
        Make(BlockOp.Select, kind, Math.Max(a.Most, b.Most), condition, a, b);

    /// <summary>Those of a program's per-block values (<see cref="BlockProgram.EmitBlock"/>) that its per-value ones read: what a kernel writes once a block.</summary>
    internal static GcnBlockNode[] ReadPerBlock(GcnBlockNode[] block, IEnumerable<GcnBlockNode> values)
    {
        var once = new HashSet<GcnBlockNode>(block.Where(n => n is not null));
        var read = new SortedDictionary<int, GcnBlockNode>();
        var seen = new HashSet<GcnBlockNode>();
        var open = new Stack<GcnBlockNode>(values);
        while (open.TryPop(out var n))
        {
            if (!seen.Add(n))
            {
                continue;
            }

            if (once.Contains(n))
            {
                if (n.Op != BlockOp.Constant)
                {
                    read[n.Id] = n;
                }

                continue;
            }

            foreach (var operand in (ReadOnlySpan<GcnBlockNode?>)[n.A, n.B, n.C])
            {
                if (operand is not null)
                {
                    open.Push(operand);
                }
            }
        }

        return [.. read.Values];
    }

    /// <summary>
    /// Those of <paramref name="values"/>' operations that follow from the positions alone (no block is read for them): what a
    /// kernel that decodes from row after row at one place writes before its loop.
    /// </summary>
    internal static GcnBlockNode[] ReadPerIndex(IEnumerable<GcnBlockNode> values)
    {
        var fixedOnes = new Dictionary<GcnBlockNode, bool>();
        bool Fixed(GcnBlockNode? n)
        {
            if (n is null || n.Op is BlockOp.Constant or BlockOp.Index)
            {
                return true;
            }

            if (!fixedOnes.TryGetValue(n, out bool known))
            {
                fixedOnes[n] = known = n.Op is not (BlockOp.Load or BlockOp.Value) && n.Kind != BlockKind.Bool & Fixed(n.A) & Fixed(n.B) & Fixed(n.C);
            }

            return known;
        }

        var read = new SortedDictionary<int, GcnBlockNode>();
        var seen = new HashSet<GcnBlockNode>();
        var open = new Stack<GcnBlockNode>(values);
        while (open.TryPop(out var n))
        {
            if (!seen.Add(n) || n.Op is BlockOp.Constant or BlockOp.Index)
            {
                continue;
            }

            if (Fixed(n))
            {
                read[n.Id] = n;
                continue;
            }

            foreach (var operand in (ReadOnlySpan<GcnBlockNode?>)[n.A, n.B, n.C])
            {
                if (operand is not null)
                {
                    open.Push(operand);
                }
            }
        }

        return [.. read.Values];
    }

    // ---- Writing -----------------------------------------------------------------------------------------------------

    /// <summary>
    /// Reads now, once, the bytes of the block that <paramref name="values"/> take from a constant offset, for every
    /// <see cref="Write"/> of the loads at this place that follows: a kernel that decodes a block in several parts then
    /// touches its bytes once. Every path to such a write comes through this one.
    /// </summary>
    public void ReadBlock(IReadOnlyList<GcnBlockNode> values)
    {
        foreach (var bytes in Unwritten(values).Where(n => n.Op == BlockOp.Load && n.A is null).GroupBy(n => n.Place!))
        {
            GcnBlockNode[] loads = [.. bytes.OrderBy(n => n.Value).ThenByDescending(n => n.Bytes)];
            ReadBytes(bytes.Key, null, [.. loads]);
            foreach (var n in loads)
            {
                _block[(bytes.Key, n.Value, n.Bytes)] = (n.Word!.Value, n.WordShift, n.WordBits, n.Result);
            }
        }

        Forget();
    }

    /// <summary>
    /// Writes <paramref name="values"/> and what they still need: the reads first, then each value in order, given to
    /// <paramref name="use"/> in a vector register it may read (never write; a truth value a lane in its pair) as soon as it is there.
    /// <paramref name="before"/> is called before a value's own arithmetic. With <paramref name="keepAll"/> false few registers
    /// are held instead: nothing is read ahead, an encoder's inputs are read again where they are used again, and what follows from
    /// them in a few steps is made again there (<see cref="WriteInOrder"/>). A loop's inputs are read first either way: a pass
    /// waits for them once.
    /// </summary>
    public void Write(IReadOnlyList<GcnBlockNode> values, Action<int, string>? use = null, Action<int>? before = null, bool keepAll = true)
    {
        _keepAll = keepAll;
        var open = Unwritten(values);
        if (!keepAll)
        {
            if (ReadInputs is not null)
            {
                Read([.. open.Where(n => n.Op == BlockOp.Value)]);
                open.RemoveAll(n => n.Op == BlockOp.Value);
            }

            WriteInOrder(values, open, use, before);
            Forget();
            return;
        }

        int levels = 0;
        foreach (var n in open)
        {
            int waits = 0;
            foreach (var operand in (ReadOnlySpan<GcnBlockNode?>)[n.A, n.B, n.C])
            {
                waits = Math.Max(waits, operand is null or { Result: not null } ? 0 : operand.Level);
            }

            n.Level = waits + (n.Memory && n.Word is null ? 1 : 0);
            levels = Math.Max(levels, n.Level);
        }

        for (int level = 1; level <= levels; level++)
        {
            Read([.. open.Where(n => n.Memory && n.Word is null && n.Level == level && (keepAll || n.Op != BlockOp.Value))]);
        }

        for (int i = 0; i < values.Count; i++)
        {
            before?.Invoke(i);
            var value = Get(values[i]);
            if (use is not null)
            {
                use(i, values[i].Kind == BlockKind.Bool ? value.Text : InVector(value).Text);
            }
        }

        Forget();
    }

    // The most steps an operation may take from the block's own values, or from what is held, to be made again where it is
    // read far away, and how many operations further on that is.
    private const int CheapSteps = 6, FarAway = 64;

    private readonly HashSet<GcnBlockNode> _again = [];
    private readonly List<GcnBlockNode> _madeAgain = [];

    // Few registers for a long program: an output at a time, the operations it still needs in the program's own order (the
    // largest magnitude so far beside the value that has it, rather than every comparison held for a second pass), an operation
    // within an instruction of the one that reads it left to that one. An operation that is cheap and read far from where it
    // was made (a value of the block, a NaN as zero) is not held in between but made again.
    private void WriteInOrder(IReadOnlyList<GcnBlockNode> values, List<GcnBlockNode> open, Action<int, string>? use, Action<int>? before)
    {
        static ReadOnlySpan<GcnBlockNode?> Operands(GcnBlockNode n) => new GcnBlockNode?[] { n.A, n.B, n.C };
        var last = new Dictionary<GcnBlockNode, (int Uses, int Id)>();
        var steps = new Dictionary<GcnBlockNode, int>();                         // the cheap ones'; the others are held
        foreach (var n in open)
        {
            int cost = n.Op is BlockOp.AsInt or BlockOp.AsFloat ? 0 : 1;
            foreach (var operand in Operands(n))
            {
                if (operand is not null)
                {
                    last[operand] = (last.GetValueOrDefault(operand).Uses + 1, n.Id);
                    cost += steps.GetValueOrDefault(operand);
                }
            }

            if (cost <= CheapSteps && n.Op is not (BlockOp.Table or BlockOp.Load or BlockOp.FloatDivide))
            {
                steps[n] = cost;
            }
        }

        for (int i = open.Count - 1; i >= 0; i--)
        {
            var n = open[i];
            if (steps.ContainsKey(n) && n.Op != BlockOp.Value && (_again.Contains(n) || last.GetValueOrDefault(n).Id - n.Id > FarAway))
            {
                _again.Add(n);
                foreach (var operand in Operands(n))
                {
                    if (operand is not null && steps.ContainsKey(operand))
                    {
                        _again.Add(operand);
                    }
                }
            }
        }

        for (int i = 0; i < values.Count; i++)
        {
            before?.Invoke(i);
            foreach (var n in Unwritten([values[i]]))
            {
                bool own = n.Kind == BlockKind.Float || n.Op is BlockOp.Select or BlockOp.Table or BlockOp.ToInt or BlockOp.ToHalf || last.GetValueOrDefault(n).Uses > 1;
                if (own && n.Kind != BlockKind.Bool && n.Op != BlockOp.Value && !_again.Contains(n))
                {
                    Get(n);
                    LetGo();
                }
            }

            var value = Get(values[i]);
            use?.Invoke(i, values[i].Kind == BlockKind.Bool ? value.Text : InVector(value).Text);
            LetGo();
        }

        _again.Clear();

        void LetGo()
        {
            foreach (var n in _madeAgain)
            {
                n.Result = null;
            }

            _madeAgain.Clear();
        }
    }

    // Registers kept for one Write: a later one may be reached without it.
    private void Forget()
    {
        _constants.Clear();
        _bases.Clear();
        _offsets.Clear();
        _kept.Clear();
        _made.Clear();
    }

    private static List<GcnBlockNode> Unwritten(IReadOnlyList<GcnBlockNode> values)
    {
        var seen = new HashSet<GcnBlockNode>();
        var open = new Stack<GcnBlockNode>(values);
        var all = new List<GcnBlockNode>();
        while (open.TryPop(out var n))
        {
            if (n.Result is not null || n.Op == BlockOp.Constant || !seen.Add(n))
            {
                continue;
            }

            all.Add(n);
            foreach (var operand in (ReadOnlySpan<GcnBlockNode?>)[n.A, n.B, n.C])
            {
                if (operand is not null)
                {
                    open.Push(operand);
                }
            }
        }

        all.Sort((a, b) => a.Id.CompareTo(b.Id));                               // an operand before what reads it
        return all;
    }

    // ---- Operands ----------------------------------------------------------------------------------------------------

    internal enum GcnHeld : byte
    {
        /// <summary>A constant the hardware holds in the operand itself.</summary>
        Inline,

        /// <summary>A constant written after the instruction (the 32-bit forms alone, one an instruction, on gfx9).</summary>
        Literal,

        Scalar,
        Vector,
    }

    internal readonly record struct Source(string Text, GcnHeld Where)
    {
        public bool Constant => Where is GcnHeld.Inline or GcnHeld.Literal;

        public bool Vector => Where == GcnHeld.Vector;

        public bool Scalar => Where == GcnHeld.Scalar;
    }

    private static Source Held(string register) => new(register, register.StartsWith("%s", StringComparison.Ordinal) ? GcnHeld.Scalar : GcnHeld.Vector);

    private static string F(FormattableString value) => value.ToString(CultureInfo.InvariantCulture);

    private static Source ConstantOf(int bits) => bits switch
    {
        >= -16 and <= 64 => new(bits.ToString(CultureInfo.InvariantCulture), GcnHeld.Inline),
        0x3f000000 => new("0.5", GcnHeld.Inline),
        unchecked((int)0xbf000000) => new("-0.5", GcnHeld.Inline),
        0x3f800000 => new("1.0", GcnHeld.Inline),
        unchecked((int)0xbf800000) => new("-1.0", GcnHeld.Inline),
        0x40000000 => new("2.0", GcnHeld.Inline),
        unchecked((int)0xc0000000) => new("-2.0", GcnHeld.Inline),
        0x40800000 => new("4.0", GcnHeld.Inline),
        unchecked((int)0xc0800000) => new("-4.0", GcnHeld.Inline),
        _ => new(F($"0x{bits:x}"), GcnHeld.Literal),
    };

    private Source InVector(Source x)
    {
        if (x.Vector)
        {
            return x;
        }

        if (!x.Scalar)
        {
            if (_constants.TryGetValue(x.Text, out string? made))
            {
                return new(made, GcnHeld.Vector);
            }

            string register = text.V();
            text.L($"v_mov_b32_e32 {register}, {x.Text}");
            _constants[x.Text] = register;
            return new(register, GcnHeld.Vector);
        }

        string moved = text.V();
        text.L($"v_mov_b32_e32 {moved}, {x.Text}");
        return new(moved, GcnHeld.Vector);
    }

    // d = op a, b in the 32-bit form: the first operand anything, the second a vector register.
    private Source Vop2(string op, Source a, Source b, bool commutes = false)
    {
        if (commutes && !b.Vector && a.Vector)
        {
            (a, b) = (b, a);
        }

        b = InVector(b);
        string d = text.V();
        text.L($"{op}_e32 {d}, {a.Text}, {b.Text}");
        return new(d, GcnHeld.Vector);
    }

    private Source Vop1(string op, Source a)
    {
        string d = text.V();
        text.L($"{op}_e32 {d}, {a.Text}");
        return new(d, GcnHeld.Vector);
    }

    // The operands of a 64-bit form as gfx9 takes them: no literal, one scalar register at most (none beside a lane mask).
    private string[] Operands(int scalars, params ReadOnlySpan<Source> sources)
    {
        var texts = new string[sources.Length];
        string? taken = null;
        for (int i = 0; i < sources.Length; i++)
        {
            var x = sources[i];
            if (x.Where == GcnHeld.Literal || (x.Scalar && x.Text != taken && scalars-- <= 0))
            {
                x = InVector(x);
            }
            else if (x.Scalar)
            {
                taken = x.Text;
            }

            texts[i] = x.Text;
        }

        return texts;
    }

    private Source Vop3(string op, params ReadOnlySpan<Source> sources)
    {
        string operands = string.Join(", ", Operands(1, sources)), d = text.V();
        text.L($"{op} {d}, {operands}");
        return new(d, GcnHeld.Vector);
    }

    private Source Sop2(string op, Source a, Source b)
    {
        string d = text.S();
        text.L($"{op} {d}, {a.Text}, {b.Text}");
        return new(d, GcnHeld.Scalar);
    }

    // A pair plus a 32-bit value: a scalar register (unsigned) or a constant.
    private string Moved(string pair, string bytes, bool negative = false)
    {
        string moved = text.SPair();
        text.L($"s_add_u32 {Half(moved, 0)}, {Half(pair, 0)}, {bytes}");
        text.L($"s_addc_u32 {Half(moved, 1)}, {Half(pair, 1)}, {(negative ? -1 : 0)}");
        return moved;
    }

    private static string Half(string pair, int half) =>
        F($"%s{int.Parse(pair.AsSpan(3, pair.IndexOf(':', StringComparison.Ordinal) - 3), CultureInfo.InvariantCulture) + half}");

    // ---- Bit fields --------------------------------------------------------------------------------------------------

    private static int BitsOf(uint most) => 32 - BitOperations.LeadingZeroCount(most);

    private static uint Mask(int bits) => bits >= 32 ? uint.MaxValue : (1u << bits) - 1;

    // An integer as bits of a register: (register >> Shift) & (its low Bits bits); the register's own largest is Held bits.
    private readonly record struct Field(Source Register, int Shift, int Bits, int Held);

    private Field FieldOf(GcnBlockNode n)
    {
        if (n.Result is null)
        {
            switch (n.Op)
            {
                case BlockOp.AsInt or BlockOp.AsFloat:
                    return FieldOf(n.A!);
                case BlockOp.Load:
                    if (n.Word is null)
                    {
                        Read([n]);
                    }

                    if (n.Word is { } word)
                    {
                        return new(word, n.WordShift, 8 * n.Bytes, n.WordBits);
                    }

                    break;
                case BlockOp.ShiftRight when n.B!.Op == BlockOp.Constant:
                    var shifted = FieldOf(n.A!);
                    int by = n.B.Value & 31;
                    return shifted with { Shift = shifted.Shift + by, Bits = Math.Max(0, shifted.Bits - by) };
                case BlockOp.And when n.B!.Op == BlockOp.Constant && n.B.Value > 0 && BitOperations.IsPow2((uint)n.B.Value + 1):
                    var whole = FieldOf(n.A!);
                    return whole with { Bits = Math.Min(whole.Bits, BitsOf((uint)n.B.Value)) };
            }
        }

        int bits = BitsOf(n.Most);
        return new(Get(n), 0, bits, bits);
    }

    private Source Extract(Field f)
    {
        if (f.Bits <= 0 || f.Shift >= f.Held)
        {
            return ConstantOf(0);
        }

        bool rest = f.Bits >= f.Held - f.Shift;                                 // every bit the register still has
        if (f.Shift == 0 && rest)
        {
            return f.Register;
        }

        if (f.Register.Scalar)
        {
            var shifted = f.Shift == 0 ? f.Register : Sop2("s_lshr_b32", f.Register, ConstantOf(f.Shift));
            return rest ? shifted : Sop2("s_and_b32", shifted, ConstantOf((int)Mask(f.Bits)));
        }

        return rest ? Vop2("v_lshrrev_b32", ConstantOf(f.Shift), f.Register)
            : f.Shift == 0 ? Vop2("v_and_b32", ConstantOf((int)Mask(f.Bits)), f.Register)
            : Vop3("v_bfe_u32", f.Register, ConstantOf(f.Shift), ConstantOf(f.Bits));
    }

    // Whether n is x's low `bits` bits read as a signed integer: ((x & mask) ^ sign) - sign, as SignExtend writes it.
    private static bool SignExtends(GcnBlockNode n, out GcnBlockNode x, out int bits)
    {
        (x, bits) = (n, 0);
        if (n.Op != BlockOp.Add || n.B!.Op != BlockOp.Constant || n.A is not { Op: BlockOp.Xor, Result: null } flipped || flipped.B!.Op != BlockOp.Constant)
        {
            return false;
        }

        uint sign = (uint)flipped.B.Value;
        if (sign == 0 || !BitOperations.IsPow2(sign) || n.B.Value != unchecked(-(int)sign))
        {
            return false;
        }

        (x, bits) = (flipped.A!, BitOperations.TrailingZeroCount(sign) + 1);
        return x.Most <= Mask(bits);
    }

    private Source SignExtended(GcnBlockNode x, int bits)
    {
        var f = FieldOf(x);
        if (f.Bits < bits || f.Shift + bits > 32)
        {
            // The sign bit is never set: the value itself. (A field cut by its register's end holds zeros above it.)
            return Extract(f);
        }

        if (f.Register.Scalar)
        {
            var high = f.Shift + bits == 32 ? f.Register : Sop2("s_lshl_b32", f.Register, ConstantOf(32 - bits - f.Shift));
            return bits == 32 ? high : Sop2("s_ashr_i32", high, ConstantOf(32 - bits));
        }

        return bits == 32 ? f.Register
            : f.Shift + bits == 32 ? Vop2("v_ashrrev_i32", ConstantOf(32 - bits), f.Register)
            : Vop3("v_bfe_i32", f.Register, ConstantOf(f.Shift), ConstantOf(bits));
    }

    // ---- Operations --------------------------------------------------------------------------------------------------

    private Source Get(GcnBlockNode n)
    {
        if (n.Op == BlockOp.Constant)
        {
            return ConstantOf(n.Value);
        }

        if (n.Result is { } held)
        {
            return held;
        }

        if (n.Op == BlockOp.Value && !_keepAll)
        {
            return ReadAgain(n);
        }

        bool chain = n.Depth > 2 * DeepStep && !_deep;
        if (chain)
        {
            // A value is written through what it reads, a call each: a long chain's links first, so that the stack holds a few.
            _deep = true;
            foreach (var link in Unwritten([n]))
            {
                if (link.Depth % DeepStep == 0)
                {
                    Get(link);
                }
            }
        }

        var result = n.Result ?? Written(n);
        _deep &= !chain;
        n.Result = result;
        if (_again.Contains(n))
        {
            _madeAgain.Add(n);
        }

        return result;
    }

    // The operations one on another written by one call within another (no registered type's program has as many).
    private const int DeepStep = 128;

    private bool _deep;

    private Source Written(GcnBlockNode n)
    {
        switch (n.Op)
        {
            case BlockOp.AsFloat or BlockOp.AsInt:
                return Get(n.A!);
            case BlockOp.Load:
                var field = FieldOf(n);
                return n.Result ?? Extract(field);
            case BlockOp.Table or BlockOp.Value:
                Read([n]);
                return n.Result!.Value;
            case BlockOp.ShiftRight when n.B!.Op == BlockOp.Constant:
            case BlockOp.And when n.B!.Op == BlockOp.Constant && n.B.Value > 0 && BitOperations.IsPow2((uint)n.B.Value + 1):
                return Extract(FieldOf(n));
            case BlockOp.Add when SignExtends(n, out var x, out int bits):
                return SignExtended(x, bits);
            case BlockOp.Add or BlockOp.Or:
                return Sum(n);
            case BlockOp.ShiftLeft when n.B!.Op == BlockOp.Constant:
                return ShiftedLeft(n.A!, n.B.Value & 31);
            case BlockOp.ToFloat:
                return FloatOf(n.A!);
            case BlockOp.HalfToFloat:
                return HalfOf(n.A!);
            case BlockOp.ToInt:
                return Vop1("v_cvt_i32_f32", Vop1("v_rndne_f32", Get(n.A!)));       // saturates; a NaN gives 0
            case BlockOp.ToHalf:
                // A half's high bits are the register's old ones from gfx10 on.
                return Vop2("v_and_b32", ConstantOf(0xFFFF), Vop3("v_cvt_f16_f32_e64", Get(n.A!)));
            case BlockOp.Select:
                return Selected(n);
        }

        Source a = Get(n.A!), b = Get(n.B!);
        if (n.Kind == BlockKind.Bool)
        {
            return Compared(n.Op, a, b);
        }

        if (n.Kind == BlockKind.Float)
        {
            return n.Op switch
            {
                BlockOp.FloatAdd => Vop2("v_add_f32", a, b, commutes: true),
                BlockOp.FloatMultiply => Vop2("v_mul_f32", a, b, commutes: true),
                BlockOp.FloatSubtract => b.Vector || !a.Vector ? Vop2("v_sub_f32", a, b) : Vop2("v_subrev_f32", b, a),
                _ => Divided(InVector(a).Text, InVector(b).Text),
            };
        }

        if (!a.Vector && !b.Vector)
        {
            string op = n.Op switch
            {
                BlockOp.Subtract => "s_sub_u32",
                BlockOp.Multiply => "s_mul_i32",
                BlockOp.And => "s_and_b32",
                BlockOp.Xor => "s_xor_b32",
                BlockOp.ShiftLeft => "s_lshl_b32",
                BlockOp.ShiftRight => "s_lshr_b32",
                _ => "s_ashr_i32",
            };
            return a.Constant && b.Constant ? Folded(n.Op, n) : Sop2(op, a, b);
        }

        return n.Op switch
        {
            BlockOp.Subtract => b.Vector ? Vop2("v_sub_u32", a, b) : Vop2("v_subrev_u32", b, a),
            BlockOp.Multiply when n.A!.Most < 1 << 24 && n.B!.Most < 1 << 24 => Vop2("v_mul_u32_u24", a, b, commutes: true),
            BlockOp.Multiply => Vop3("v_mul_lo_u32", a, b),
            BlockOp.And => Vop2("v_and_b32", a, b, commutes: true),
            BlockOp.Xor => Vop2("v_xor_b32", a, b, commutes: true),
            BlockOp.ShiftLeft => Vop2("v_lshlrev_b32", b, a),
            BlockOp.ShiftRight => Vop2("v_lshrrev_b32", b, a),
            _ => Vop2("v_ashrrev_i32", b, a),
        };
    }

    // The builder folds constants; one that became so here (a field past its register's bits is 0) is folded too.
    private static Source Folded(BlockOp op, GcnBlockNode n)
    {
        static int Of(GcnBlockNode x) => x.Op == BlockOp.Constant ? x.Value : 0;
        int a = Of(n.A!), b = Of(n.B!);
        return ConstantOf(op switch
        {
            BlockOp.Add => a + b,
            BlockOp.Subtract => a - b,
            BlockOp.Multiply => a * b,
            BlockOp.And => a & b,
            BlockOp.Or => a | b,
            BlockOp.Xor => a ^ b,
            BlockOp.ShiftLeft => a << (b & 31),
            BlockOp.ShiftRight => a >>> (b & 31),
            _ => a >> (b & 31),
        });
    }

    // a + b or a | b; with one side a constant shift nothing else has read, one instruction for both.
    private Source Sum(GcnBlockNode n)
    {
        bool add = n.Op == BlockOp.Add;
        for (int side = 0; side < 2; side++)
        {
            var (shifted, other) = side == 0 ? (n.A!, n.B!) : (n.B!, n.A!);
            if (shifted is { Op: BlockOp.ShiftLeft, Result: null, B: { Op: BlockOp.Constant } by })
            {
                Source x = Get(shifted.A!), y = Get(other);
                if (x.Vector || y.Vector)
                {
                    return Vop3(add ? "v_lshl_add_u32" : "v_lshl_or_b32", x, ConstantOf(by.Value & 31), y);
                }
            }
        }

        Source a = Get(n.A!), b = Get(n.B!);
        return a.Vector || b.Vector ? Vop2(add ? "v_add_u32" : "v_or_b32", a, b, commutes: true)
            : a.Constant && b.Constant ? Folded(n.Op, n)
            : Sop2(add ? "s_add_u32" : "s_or_b32", a, b);
    }

    private Source ShiftedLeft(GcnBlockNode x, int by)
    {
        var f = FieldOf(x);
        if (f.Register.Vector && f.Shift == by && by > 0 && f.Bits == 32 - by)
        {
            return Vop2("v_and_b32", ConstantOf((int)~Mask(by)), f.Register);       // the word's high bits where they are
        }

        // The bits a mask took off that the shift takes off too need no mask (a bfloat16 in a word's low half).
        var value = f.Shift == 0 && f.Bits >= 32 - by ? f.Register : Extract(f);
        return value.Constant ? ConstantOf(x.Op == BlockOp.Constant ? x.Value << by : 0) : value.Scalar ? Sop2("s_lshl_b32", value, ConstantOf(by)) : Vop2("v_lshlrev_b32", ConstantOf(by), value);
    }

    private Source FloatOf(GcnBlockNode x)
    {
        if (x.Result is null && !SignExtends(x, out _, out _))
        {
            var f = FieldOf(x);
            if (f.Register.Vector && f.Bits > 0 && f.Shift is 0 or 8 or 16 or 24 && (f.Bits == 8 || (f.Bits < 8 && f.Bits >= f.Held - f.Shift)))
            {
                return Vop1(F($"v_cvt_f32_ubyte{f.Shift / 8}"), f.Register);
            }
        }

        return Vop1("v_cvt_f32_i32", Get(x));
    }

    private Source HalfOf(GcnBlockNode x)
    {
        var f = FieldOf(x);
        var half = f.Shift == 0 && f.Bits >= 16 ? f.Register : Extract(f);
        return Vop3("v_cvt_f32_f16_e64", half);                                  // the operand's low 16 bits
    }

    // A comparison as a lane mask; one for the whole wave as all lanes or none.
    private Source Compared(BlockOp op, Source a, Source b)
    {
        string mask = text.SPair();
        if (op != BlockOp.FloatLess && !a.Vector && !b.Vector)
        {
            text.L($"{(op == BlockOp.Equal ? "s_cmp_eq_u32" : "s_cmp_lt_i32")} {a.Text}, {b.Text}");
            text.L($"s_cselect_b64 {mask}, -1, 0");
            return new(mask, GcnHeld.Scalar);
        }

        var operands = Operands(1, a, b);
        text.L($"{(op == BlockOp.Equal ? "v_cmp_eq_u32" : op == BlockOp.Less ? "v_cmp_lt_i32" : "v_cmp_lt_f32")}_e64 {mask}, {operands[0]}, {operands[1]}");
        return new(mask, GcnHeld.Vector);                                          // a value a lane, though in scalar registers
    }

    private string MaskOf(GcnBlockNode n) => n.Op == BlockOp.Constant ? n.Value != 0 ? "-1" : "0" : Get(n).Text;

    private Source Selected(GcnBlockNode n)
    {
        string condition = MaskOf(n.A!);
        bool uniform = n.A!.Result is { Scalar: true };
        if (n.Kind == BlockKind.Bool)
        {
            string yes = text.SPair(), no = text.SPair(), either = text.SPair();
            text.L($"s_and_b64 {yes}, {MaskOf(n.B!)}, {condition}");
            text.L($"s_andn2_b64 {no}, {MaskOf(n.C!)}, {condition}");
            text.L($"s_or_b64 {either}, {yes}, {no}");
            return new(either, GcnHeld.Vector);
        }

        Source a = Get(n.B!), b = Get(n.C!);
        if (uniform && !a.Vector && !b.Vector && !(a.Where == GcnHeld.Literal && b.Where == GcnHeld.Literal))
        {
            string d = text.S();
            text.L($"s_cmp_lg_u32 {Half(condition, 0)}, 0");
            text.L($"s_cselect_b32 {d}, {a.Text}, {b.Text}");
            return new(d, GcnHeld.Scalar);
        }

        var operands = Operands(0, b, a);
        string target = text.V();
        text.L($"v_cndmask_b32_e64 {target}, {operands[0]}, {operands[1]}, {condition}");
        return new(target, GcnHeld.Vector);
    }

    // n / d correctly rounded (LLVM's expansion of a division, subnormals kept).
    private Source Divided(string n, string d)
    {
        string ds = text.V(), ns = text.V(), r = text.V(), e = text.V(), q = text.V(), e2 = text.V(), left = text.V(), target = text.V(), unused = text.SPair();
        text.L($"v_div_scale_f32 {ds}, {unused}, {d}, {d}, {n}");
        text.L($"v_div_scale_f32 {ns}, vcc, {n}, {d}, {n}");
        text.L($"v_rcp_f32_e32 {r}, {ds}");
        text.L($"v_fma_f32 {e}, -{ds}, {r}, 1.0");
        text.L($"v_fma_f32 {r}, {e}, {r}, {r}");
        text.L($"v_mul_f32_e32 {q}, {ns}, {r}");
        text.L($"v_fma_f32 {e2}, -{ds}, {q}, {ns}");
        text.L($"v_fma_f32 {q}, {e2}, {r}, {q}");
        text.L($"v_fma_f32 {left}, -{ds}, {q}, {ns}");
        text.L($"v_div_fmas_f32 {left}, {left}, {r}, {q}");
        text.L($"v_div_fixup_f32 {target}, {left}, {d}, {n}");
        return new(target, GcnHeld.Vector);
    }

    // ---- Memory ------------------------------------------------------------------------------------------------------

    // Reads that wait for nothing of each other: a block's bytes joined into words, a table's entries, an encoder's values.
    private void Read(List<GcnBlockNode> reads)
    {
        foreach (var bytes in reads.Where(n => n.Op == BlockOp.Load).GroupBy(n => (n.Place, n.A)))
        {
            ReadBytes(bytes.Key.Place!, bytes.Key.A, [.. bytes.OrderBy(n => n.Value).ThenByDescending(n => n.Bytes)]);
        }

        foreach (var values in reads.Where(n => n.Op == BlockOp.Value).GroupBy(n => n.Place))
        {
            ReadValues(values.Key!, [.. values.OrderBy(n => n.Value)]);
        }

        foreach (var entry in reads.Where(n => n.Op == BlockOp.Table))
        {
            ReadEntry(entry);
        }
    }

    // base + offset + `constant`, the constant within what an instruction holds (the rest added to the base).
    private (string Base, int Constant) Reached(string from, int constant)
    {
        int past = constant is >= -MostOffset and <= MostOffset ? 0 : constant & ~1023;
        if (past == 0)
        {
            return (from, constant);
        }

        if (!_bases.TryGetValue((from, past), out string? moved))
        {
            _bases[(from, past)] = moved = Moved(from, F($"0x{past:x}"), past < 0);
        }

        return (moved, constant - past);
    }

    // The block's place + a load's variable part + `constant`, in 32 bits.
    private string OffsetOf(GcnBlockPlace place, GcnBlockNode? variable, int constant)
    {
        if (variable is null)
        {
            return place.Offset;
        }

        var bytes = Get(variable);
        if (constant != 0)
        {
            bytes = bytes.Vector ? Vop2("v_add_u32", ConstantOf(constant), bytes) : Sop2("s_add_u32", bytes, ConstantOf(constant));
        }

        if (!_offsets.TryGetValue((place.Offset, bytes.Text), out string? offset))
        {
            _offsets[(place.Offset, bytes.Text)] = offset = Vop2("v_add_u32", bytes, new(place.Offset, GcnHeld.Vector)).Text;
        }

        return offset;
    }

    private void ReadBytes(GcnBlockPlace place, GcnBlockNode? variable, List<GcnBlockNode> loads)
    {
        // The bytes known to be the block's: from its start when the offset is a constant, else those the loads name.
        int low = variable is null ? 0 : loads[0].Value, high = loads.Max(n => n.Value + n.Bytes);
        var words = new SortedSet<int>();
        foreach (var n in loads)
        {
            if (words.Any(w => n.Value >= w && n.Value + n.Bytes <= w + 4))
            {
                continue;
            }

            int at = Math.Max(low, Math.Min(n.Value, high - 4));
            bool whole = at + 4 <= high && n.Value >= at && n.Value + n.Bytes <= at + 4;
            bool shared = n.Bytes == 4 || loads.Count(o => o.Value >= at && o.Value + o.Bytes <= at + 4) > 1;
            if (whole && shared && (unaligned || (at == n.Value && n.Alignment >= 4)))
            {
                words.Add(at);
            }
        }

        // An address takes its variable part without a sign: one that may be below zero, where the constant past it brings it
        // back into the block, takes the constant with it.
        int within = variable is { Most: > int.MaxValue } ? loads[0].Value : 0;
        string offset = OffsetOf(place, variable, within);
        var registers = new Dictionary<int, string>();
        int[] starts = [.. words];
        for (int i = 0; i < starts.Length;)
        {
            int run = 1;
            while (run < 4 && i + run < starts.Length && starts[i + run] == starts[i] + 4 * run)
            {
                run++;
            }

            int take = run == 4 ? 4 : run >= 2 ? 2 : 1, first = text.Range(take);
            var (from, constant) = Reached(place.Base, starts[i] - within);
            string target = take == 1 ? F($"%v{first}") : F($"%v[{first}:{first + take - 1}]");
            text.L($"global_load_dword{(take == 1 ? "" : F($"x{take}"))} {target}, {offset}, {from}{Constant(constant)}");
            for (int k = 0; k < take; k++)
            {
                registers[starts[i + k]] = F($"%v{first + k}");
            }

            i += take;
        }

        foreach (var n in loads)
        {
            int word = -1;
            foreach (int start in starts)
            {
                word = n.Value >= start && n.Value + n.Bytes <= start + 4 ? start : word;
            }

            if (word >= 0)
            {
                var register = new Source(registers[word], GcnHeld.Vector);
                (n.Word, n.WordShift, n.WordBits) = (register, 8 * (n.Value - word), 32);
                n.Result = n.Bytes == 4 ? register : null;
                continue;
            }

            var read = ReadNarrow(place, offset, n, n.Value - within);
            (n.Word, n.WordShift, n.WordBits, n.Result) = (read, 0, 8 * n.Bytes, read);
        }
    }

    // One load by itself: in the widest pieces its alignment allows, put together.
    private Source ReadNarrow(GcnBlockPlace place, string offset, GcnBlockNode n, int at)
    {
        int piece = unaligned ? n.Bytes : Math.Min(n.Bytes, n.Alignment);
        var parts = new string[n.Bytes / piece];
        for (int i = 0; i < parts.Length; i++)
        {
            parts[i] = text.V();
            var (from, constant) = Reached(place.Base, at + i * piece);
            text.L($"global_load_{(piece == 4 ? "dword" : piece == 2 ? "ushort" : "ubyte")} {parts[i]}, {offset}, {from}{Constant(constant)}");
        }

        string whole = parts[^1];
        for (int i = parts.Length - 2; i >= 0; i--)
        {
            string joined = text.V();
            text.L($"v_lshl_or_b32 {joined}, {whole}, {8 * piece}, {parts[i]}");
            whole = joined;
        }

        return new(whole, GcnHeld.Vector);
    }

    private static string Constant(int bytes) => bytes == 0 ? "" : F($" offset:{bytes}");

    private void ReadEntry(GcnBlockNode n)
    {
        int start = n.Value == AnyTable ? 0 : 4 * _tableStarts[n.Value];
        string from = tables;
        foreach (var (pair, first) in _tableBases)
        {
            (from, start) = start > MostOffset && start - first is >= 0 and <= MostOffset ? (pair, start - first) : (from, start);
        }

        // The index is one 32-bit number, whatever it is the sum of: a part of it may be below zero, so none goes into the address.
        var index = Get(n.A!);
        if (index.Vector)
        {
            string at = Vop2("v_lshlrev_b32", ConstantOf(2), index).Text, entry = text.V();
            if (start > MostOffset)
            {
                at = Vop2("v_add_u32", ConstantOf(start), new(at, GcnHeld.Vector)).Text;
                start = 0;
            }

            text.L($"global_load_dword {entry}, {at}, {from}{Constant(start)}");
            n.Result = new(entry, GcnHeld.Vector);
            if (!_keepAll)
            {
                CountRead();
            }

            return;
        }

        string bytes = text.S(), word = text.S();
        text.L($"s_lshl_b32 {bytes}, {index.Text}, 2");
        text.L($"s_load_dword {word}, {Moved(from, bytes)}, 0x{start:x}");
        n.Result = new(word, GcnHeld.Scalar);
    }

    private void ReadValues(GcnBlockPlace place, List<GcnBlockNode> values)
    {
        if (ReadInputs is { } together)
        {
            string[] registers = together([.. values.Select(n => n.Value)]);
            for (int i = 0; i < registers.Length; i++)
            {
                values[i].Result = new(registers[i], GcnHeld.Vector);
            }

            return;
        }

        if (ReadValue is { } custom)
        {
            foreach (var n in values)
            {
                n.Result = new(custom(n.Value), GcnHeld.Vector);
            }

            return;
        }

        for (int i = 0; i < values.Count;)
        {
            int run = 1;
            while (run < 4 && i + run < values.Count && values[i + run].Value == values[i].Value + run)
            {
                run++;
            }

            int take = run == 4 ? 4 : run >= 2 ? 2 : 1, first = text.Range(take);
            ReadRun(place, values[i].Value, take, first);
            for (int k = 0; k < take; k++)
            {
                values[i + k].Result = new(F($"%v{first + k}"), GcnHeld.Vector);
            }

            i += take;
        }
    }

    private void ReadRun(GcnBlockPlace place, int position, int count, int first)
    {
        var (from, constant) = Reached(place.Values, 4 * position);
        string target = count == 1 ? F($"%v{first}") : F($"%v[{first}:{first + count - 1}]");
        text.L($"global_load_dword{(count == 1 ? "" : F($"x{count}"))} {target}, {place.ValuesOffset}, {from}{Constant(constant)}");
    }

    // An encoder's value read where it is used, the last few kept: a long block's values never all held.
    private Source ReadAgain(GcnBlockNode n)
    {
        if (ReadValue is { } custom)
        {
            int one = _kept.FindIndex(k => ReferenceEquals(k.Place, n.Place) && k.Group == n.Value);
            if (one >= 0)
            {
                return new(F($"%v{_kept[one].First}"), GcnHeld.Vector);
            }

            string value = custom(n.Value);
            Keep(n.Place!, n.Value, int.Parse(value.AsSpan(2), CultureInfo.InvariantCulture));
            return new(value, GcnHeld.Vector);
        }

        int group = n.Value / 4;
        int at = _kept.FindIndex(k => ReferenceEquals(k.Place, n.Place) && k.Group == group);
        if (at < 0)
        {
            int first = text.Range(4), left = Math.Min(4, ValuesEnd - 4 * group);
            for (int done = 0; done < left;)
            {
                int take = left - done >= 4 ? 4 : left - done >= 2 ? 2 : 1;
                ReadRun(n.Place!, 4 * group + done, take, first + done);
                done += take;
            }

            Keep(n.Place!, group, first);
            at = _kept.Count - 1;
        }

        return new(F($"%v{_kept[at].First + n.Value % 4}"), GcnHeld.Vector);
    }

    // The oldest is let go; every so many reads a new basic block, whose loads may take the registers let go.
    private void Keep(GcnBlockPlace place, int group, int first)
    {
        _kept.Add((place, group, first));
        if (_kept.Count > KeptGroups)
        {
            _kept.RemoveAt(0);
        }

        CountRead();
    }

    private void CountRead()
    {
        if (++_reads % (2 * KeptGroups) == 0)
        {
            text.Label(text.NewLabel());
        }
    }

    /// <summary>The values the encoder's block holds (none is read past them).</summary>
    public int ValuesEnd { get; set; } = int.MaxValue;
}
