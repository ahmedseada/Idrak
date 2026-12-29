// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Abstraction;

/// <summary>A value of a <see cref="BlockProgram"/> being written: C# operators on it add instructions to its builder.</summary>
public readonly struct BlockValue
{
    internal BlockValue(BlockBuilder builder, int id) => (Builder, Id) = (builder, id);

    internal BlockBuilder Builder { get; }

    internal int Id { get; }

    /// <summary>What the value is.</summary>
    public BlockKind Kind => Builder.KindOf(Id);

    /// <summary>The signed integer as the nearest float32.</summary>
    public BlockValue ToFloat() => Builder.Unary(BlockOp.ToFloat, this);

    /// <summary>The integer's bits read as a float32.</summary>
    public BlockValue AsFloat() => Builder.Unary(BlockOp.AsFloat, this);

    /// <summary>The low 16 bits read as an IEEE half, widened exactly.</summary>
    public BlockValue HalfToFloat() => Builder.Unary(BlockOp.HalfToFloat, this);

    /// <summary>The float's bits as an integer.</summary>
    public BlockValue AsInt() => Builder.Unary(BlockOp.AsInt, this);

    /// <summary>The float rounded to the nearest integer (ties to even, saturated; a NaN gives 0).</summary>
    public BlockValue Round() => Builder.Unary(BlockOp.ToInt, this);

    /// <summary>The float as the nearest IEEE half's 16 bits.</summary>
    public BlockValue ToHalf() => Builder.Unary(BlockOp.ToHalf, this);

    /// <summary>The float's magnitude.</summary>
    public BlockValue Abs() => (AsInt() & int.MaxValue).AsFloat();

    /// <summary>The low 16 bits read as a bfloat16.</summary>
    public BlockValue BFloat16ToFloat() => (this << 16).AsFloat();

    /// <summary>The low <paramref name="bits"/> bits read as a two's complement integer.</summary>
    public BlockValue SignExtend(int bits)
    {
        int sign = 1 << (bits - 1);
        return ((bits == 32 ? this : this & ((1 << bits) - 1)) ^ sign) - sign;
    }

    /// <summary>The integer shifted right by <paramref name="bits"/>, its sign coming in (<c>&gt;&gt;</c> brings zeros in).</summary>
    public BlockValue ShiftRightSigned(BlockValue bits) => Builder.Binary(BlockOp.ShiftRightSigned, this, bits);

    /// <summary>Whether two integers are equal.</summary>
    public BlockValue Is(BlockValue other) => Builder.Binary(BlockOp.Equal, this, other);

    /// <summary>Whether the integer equals <paramref name="other"/>.</summary>
    public BlockValue Is(int other) => Is(Builder.Int(other));

    /// <summary>The sum (of two integers or two floats).</summary>
    public static BlockValue operator +(BlockValue a, BlockValue b) => a.Builder.Binary(a.Kind == BlockKind.Float ? BlockOp.FloatAdd : BlockOp.Add, a, b);

    /// <summary>The integer plus a constant.</summary>
    public static BlockValue operator +(BlockValue a, int b) => a + a.Builder.Int(b);

    /// <summary>The float plus a constant.</summary>
    public static BlockValue operator +(BlockValue a, float b) => a + a.Builder.Float(b);

    /// <summary>The difference (of two integers or two floats).</summary>
    public static BlockValue operator -(BlockValue a, BlockValue b) => a.Builder.Binary(a.Kind == BlockKind.Float ? BlockOp.FloatSubtract : BlockOp.Subtract, a, b);

    /// <summary>The integer less a constant.</summary>
    public static BlockValue operator -(BlockValue a, int b) => a - a.Builder.Int(b);

    /// <summary>The product (of two integers or two floats).</summary>
    public static BlockValue operator *(BlockValue a, BlockValue b) => a.Builder.Binary(a.Kind == BlockKind.Float ? BlockOp.FloatMultiply : BlockOp.Multiply, a, b);

    /// <summary>The integer times a constant.</summary>
    public static BlockValue operator *(BlockValue a, int b) => a * a.Builder.Int(b);

    /// <summary>The float times a constant.</summary>
    public static BlockValue operator *(BlockValue a, float b) => a * a.Builder.Float(b);

    /// <summary>The floats' quotient, as the device divides (for an encoder).</summary>
    public static BlockValue operator /(BlockValue a, BlockValue b) => a.Builder.Binary(BlockOp.FloatDivide, a, b);

    /// <summary>The float over a constant, as the device divides (for an encoder).</summary>
    public static BlockValue operator /(BlockValue a, float b) => a / a.Builder.Float(b);

    /// <summary>The integers' bits both set.</summary>
    public static BlockValue operator &(BlockValue a, BlockValue b) => a.Builder.Binary(BlockOp.And, a, b);

    /// <summary>The integer's bits in a mask.</summary>
    public static BlockValue operator &(BlockValue a, int b) => a & a.Builder.Int(b);

    /// <summary>The integers' bits either set.</summary>
    public static BlockValue operator |(BlockValue a, BlockValue b) => a.Builder.Binary(BlockOp.Or, a, b);

    /// <summary>The integers' bits that differ.</summary>
    public static BlockValue operator ^(BlockValue a, BlockValue b) => a.Builder.Binary(BlockOp.Xor, a, b);

    /// <summary>The integer with a mask's bits set.</summary>
    public static BlockValue operator |(BlockValue a, int b) => a | a.Builder.Int(b);

    /// <summary>The integer with a mask's bits flipped.</summary>
    public static BlockValue operator ^(BlockValue a, int b) => a ^ a.Builder.Int(b);

    /// <summary>The integer shifted left (by 0 to 31).</summary>
    public static BlockValue operator <<(BlockValue a, BlockValue b) => a.Builder.Binary(BlockOp.ShiftLeft, a, b);

    /// <summary>The integer shifted left by a constant (0 to 31).</summary>
    public static BlockValue operator <<(BlockValue a, int b) => a << a.Builder.Int(b);

    /// <summary>The integer shifted right (by 0 to 31), zeros coming in.</summary>
    public static BlockValue operator >>(BlockValue a, BlockValue b) => a.Builder.Binary(BlockOp.ShiftRight, a, b);

    /// <summary>The integer shifted right by a constant (0 to 31), zeros coming in.</summary>
    public static BlockValue operator >>(BlockValue a, int b) => a >> a.Builder.Int(b);

    /// <summary>Whether a signed integer, or a float, is below another.</summary>
    public static BlockValue operator <(BlockValue a, BlockValue b) => a.Builder.Binary(a.Kind == BlockKind.Float ? BlockOp.FloatLess : BlockOp.Less, a, b);

    /// <summary>Whether a signed integer, or a float, is above another.</summary>
    public static BlockValue operator >(BlockValue a, BlockValue b) => b < a;

    /// <summary>Whether a signed integer is below a constant.</summary>
    public static BlockValue operator <(BlockValue a, int b) => a < a.Builder.Int(b);

    /// <summary>Whether a signed integer is above a constant.</summary>
    public static BlockValue operator >(BlockValue a, int b) => a.Builder.Int(b) < a;
}

/// <summary>
/// Writes a <see cref="BlockProgram"/>: the block's bytes, constants, tables and selections (arithmetic is
/// <see cref="BlockValue"/>'s operators). Every instruction is simplified as it is added: constants are folded, equal
/// instructions are one, and what is known of an integer (its largest value, its low zero bits) takes the position's
/// arithmetic apart, so several lanes share their loads. Float arithmetic is never reordered.
/// </summary>
public sealed class BlockBuilder
{
    private readonly record struct Key(BlockOp Op, BlockKind Kind, int A, int B, int C, int Value);

    private readonly List<BlockInstruction> _code = [];
    private readonly List<(uint Max, int Zeros)> _known = [];              // an integer's largest value (unsigned), its low zero bits
    private readonly Dictionary<Key, int> _ids = [];
    private readonly List<BlockTable> _tables = [];
    private readonly int _blockValues, _blockBytes, _lanes;
    private readonly bool _encoding;
    private int _origin;                                                    // where the current block starts: its byte, an encoder's its value (joined blocks)
    private int _start = -1;                                                // the integer added to it where the block follows from the position, or -1

    internal BlockBuilder(int blockValues, int blockBytes, int lanes = 1, bool encoding = false) =>
        (_blockValues, _blockBytes, _lanes, _encoding) = (blockValues, blockBytes, lanes, encoding);

    internal BlockKind KindOf(int id) => _code[id].Kind;

    // Programs made by a method rather than written by hand may grow past use: from this many instructions on the making stops.
    internal int MostInstructions { get; init; } = int.MaxValue;

    // A constant's bits (a truth value as 1 or 0), or null for what follows from the block.
    internal int? Known(BlockValue value) => Constant(value.Id);

    /// <summary>An integer constant.</summary>
    public BlockValue Int(int value) => new(this, Add(BlockOp.Constant, BlockKind.Int, value: value, known: ((uint)value, value == 0 ? 32 : BitOperations.TrailingZeroCount(value))));

    /// <summary>A float constant.</summary>
    public BlockValue Float(float value) => new(this, Add(BlockOp.Constant, BlockKind.Float, value: BitConverter.SingleToInt32Bits(value)));

    internal BlockValue IndexValue() =>
        _blockValues == _lanes ? Int(0) : new(this, Add(BlockOp.Index, BlockKind.Int, known: ((uint)(_blockValues - _lanes), BitOperations.TrailingZeroCount(_lanes))));

    /// <summary>The float at position <paramref name="index"/> of the block an encoder stores.</summary>
    /// <exception cref="InvalidOperationException">A decoder has no values to read: it gives them.</exception>
    public BlockValue Value(int index)
    {
        if (!_encoding)
        {
            throw new InvalidOperationException("A decoder reads the block's bytes; only an encoder reads its values.");
        }

        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index + _origin, _blockValues, nameof(index));
        return new(this, Add(BlockOp.Value, BlockKind.Float, Int(index + _origin).Id));
    }

    /// <summary>The larger of two integers or two floats (the second where the first is a NaN).</summary>
    public BlockValue Max(BlockValue a, BlockValue b) => Select(b < a, a, b);

    /// <summary>The smaller of two integers or two floats (the second where the first is a NaN).</summary>
    public BlockValue Min(BlockValue a, BlockValue b) => Select(a < b, a, b);

    /// <summary>The byte at <paramref name="offset"/> of the block, 0 to 255.</summary>
    public BlockValue Byte(BlockValue offset) => Load(offset, 1);

    /// <summary>The byte at <paramref name="offset"/> of the block, 0 to 255.</summary>
    public BlockValue Byte(int offset) => Load(Int(offset), 1);

    /// <summary>The signed byte at <paramref name="offset"/> of the block.</summary>
    public BlockValue SByte(BlockValue offset) => Byte(offset).SignExtend(8);

    /// <summary>The 16-bit little-endian integer at byte <paramref name="offset"/>, 0 to 65,535.</summary>
    public BlockValue UInt16(BlockValue offset) => Load(offset, 2);

    /// <summary>The 16-bit little-endian integer at byte <paramref name="offset"/>, 0 to 65,535.</summary>
    public BlockValue UInt16(int offset) => Load(Int(offset), 2);

    /// <summary>The 32 bits from byte <paramref name="offset"/>, little-endian.</summary>
    public BlockValue UInt32(BlockValue offset) => Load(offset, 4);

    /// <summary>The 32 bits from byte <paramref name="offset"/>, little-endian.</summary>
    public BlockValue UInt32(int offset) => Load(Int(offset), 4);

    /// <summary>The IEEE half at byte <paramref name="offset"/>, widened exactly.</summary>
    public BlockValue Half(int offset) => UInt16(offset).HalfToFloat();

    /// <summary>The float32 at byte <paramref name="offset"/>.</summary>
    public BlockValue Single(int offset) => UInt32(offset).AsFloat();

    /// <summary>Entry <paramref name="index"/> of <paramref name="table"/> (an index within it is the program's to give).</summary>
    public BlockValue Table(BlockTable table, BlockValue index)
    {
        ArgumentNullException.ThrowIfNull(table);
        Expect(index, BlockKind.Int);
        if (Constant(index.Id) is { } at)
        {
            if ((uint)at >= (uint)table.Words.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(index), at, $"The table has {table.Words.Length} entries.");
            }

            int word = table.Words[at];
            return table.Kind == BlockKind.Float ? Float(BitConverter.Int32BitsToSingle(word)) : Int(word);
        }

        int number = _tables.IndexOf(table);
        if (number < 0)
        {
            number = _tables.Count;
            _tables.Add(table);
        }

        return new(this, Add(BlockOp.Table, table.Kind, index.Id, value: number, known: (table.Largest, 0)));
    }

    /// <summary><paramref name="a"/> where <paramref name="condition"/> holds, else <paramref name="b"/>.</summary>
    public BlockValue Select(BlockValue condition, BlockValue a, BlockValue b)
    {
        Expect(condition, BlockKind.Bool);
        Expect(b, a.Kind);
        if (Constant(condition.Id) is { } known)
        {
            return known != 0 ? a : b;
        }

        if (a.Id == b.Id)
        {
            return a;
        }

        return new(this, Add(BlockOp.Select, a.Kind, condition.Id, b: a.Id, c: b.Id,
            known: (Math.Max(_known[a.Id].Max, _known[b.Id].Max), Math.Min(_known[a.Id].Zeros, _known[b.Id].Zeros))));
    }

    // The bytes read after this belong to the block that starts at byte `origin` of the current one, until disposed.
    internal Restore Block(int origin)
    {
        var restore = new Restore(this, _origin, _start);
        _origin += origin;
        return restore;
    }

    // The same for a block whose first byte follows from the position.
    internal Restore Block(BlockValue start)
    {
        var restore = new Restore(this, _origin, _start);
        _start = _start < 0 ? start.Id : (new BlockValue(this, _start) + start).Id;
        return restore;
    }

    internal readonly struct Restore(BlockBuilder builder, int origin, int start) : IDisposable
    {
        public void Dispose() => (builder._origin, builder._start) = (origin, start);
    }

    /// <summary>The value where it is a constant.</summary>
    internal int? Constant(BlockValue value) => Constant(value.Id);

    /// <summary>
    /// Where position <paramref name="at"/> (0 to <paramref name="most"/>, no constant) of blocks of <paramref name="values"/> values in
    /// <paramref name="bytes"/> bytes, one after another, lies: its block's first byte, and its place in the block.
    /// </summary>
    internal (BlockValue Start, BlockValue Place) Locate(BlockValue at, int values, int bytes, int most)
    {
        // at / values, rounded down, is at * m >> s for m = 2^s / values rounded down + 1 as long as at * (m * values - 2^s) stays
        // below 2^s: true from 2^s = most * values on, and the first s it is true for keeps the product within 32 bits.
        int shift = 0;
        long multiplier;
        while (true)
        {
            long power = 1L << shift;
            multiplier = power / values + 1;
            if (most * (multiplier * values - power) < power)
            {
                break;
            }

            shift++;
        }

        var block = (at * (int)multiplier) >> shift;
        var place = at - block * values;

        // What a subtraction does not tell: it is below the block's values, with the low zero bits both share.
        int zeros = Math.Min(_known[at.Id].Zeros, BitOperations.TrailingZeroCount(values));
        _known[place.Id] = ((uint)(values - 1) >> zeros << zeros, zeros);
        return (block * bytes, place);
    }

    private BlockValue Load(BlockValue offset, int bytes)
    {
        if (_encoding)
        {
            throw new InvalidOperationException("An encoder reads the block's values; only a decoder reads its bytes.");
        }

        Expect(offset, BlockKind.Int);
        var (variable, constant) = Split(offset.Id);
        constant += _origin;
        if (_start >= 0)
        {
            variable = variable < 0 ? _start : (new BlockValue(this, _start) + new BlockValue(this, variable)).Id;
        }

        if (variable < 0 && (constant < 0 || constant + bytes > _blockBytes))
        {
            throw new ArgumentOutOfRangeException(nameof(offset), constant, $"{bytes} bytes there pass the block's {_blockBytes}.");
        }

        // Rows and blocks start on a multiple of the block's bytes: what the address is a multiple of follows from both.
        int zeros = Math.Min(BitOperations.TrailingZeroCount(_blockBytes), variable < 0 ? 32 : _known[variable].Zeros);
        if (bytes < 4 && zeros >= 2 && (constant & 3) + bytes <= 4)
        {
            // Within a word whose address is known whole: the word is read once for every byte taken from it.
            var word = LoadAt(variable, constant & ~3, 4, 4);
            return (word >> (8 * (constant & 3))) & (bytes == 1 ? 0xFF : 0xFFFF);
        }

        zeros = Math.Min(zeros, constant == 0 ? 32 : BitOperations.TrailingZeroCount(constant));
        return LoadAt(variable, constant, bytes, 1 << Math.Min(2, zeros));
    }

    private BlockValue LoadAt(int variable, int constant, int bytes, int alignment) =>
        new(this, Add(BlockOp.Load, BlockKind.Int, variable < 0 ? Int(0).Id : variable, Int(constant).Id, value: bytes, alignment: alignment,
            known: (bytes switch { 1 => 0xFFu, 2 => 0xFFFFu, _ => uint.MaxValue }, 0)));

    internal BlockValue Unary(BlockOp op, BlockValue a)
    {
        bool fromFloat = op is BlockOp.AsInt or BlockOp.ToInt or BlockOp.ToHalf;
        Expect(a, fromFloat ? BlockKind.Float : BlockKind.Int);
        if (Constant(a.Id) is { } v)
        {
            int bits = BlockEvaluator.Fold(op, v, 0);
            return fromFloat ? Int(bits) : Float(BitConverter.Int32BitsToSingle(bits));
        }

        return new(this, Add(op, fromFloat ? BlockKind.Int : BlockKind.Float, a.Id, known: op == BlockOp.ToHalf ? (0xFFFFu, 0) : null));
    }

    internal BlockValue Binary(BlockOp op, BlockValue a, BlockValue b)
    {
        bool real = op is BlockOp.FloatAdd or BlockOp.FloatSubtract or BlockOp.FloatMultiply or BlockOp.FloatDivide or BlockOp.FloatLess;
        Expect(a, real ? BlockKind.Float : BlockKind.Int);
        Expect(b, real ? BlockKind.Float : BlockKind.Int);
        int? ca = Constant(a.Id), cb = Constant(b.Id);
        if (real)
        {
            if (ca is { } p && cb is { } q)
            {
                int folded = BlockEvaluator.Fold(op, p, q);
                return op == BlockOp.FloatLess ? Bool(folded != 0) : Float(BitConverter.Int32BitsToSingle(folded));
            }

            return new(this, Add(op, op == BlockOp.FloatLess ? BlockKind.Bool : BlockKind.Float, a.Id, b.Id));         // as written: never reordered
        }

        if (ca is { } u && cb is { } v)
        {
            return op is BlockOp.Equal or BlockOp.Less ? Bool(BlockEvaluator.Fold(op, u, v) != 0) : Int(BlockEvaluator.Fold(op, u, v));
        }

        // The constant of a commutative operation on the right.
        if (ca is not null && op is (BlockOp.Add or BlockOp.Multiply or BlockOp.And or BlockOp.Or or BlockOp.Xor or BlockOp.Equal))
        {
            (a, b, ca, cb) = (b, a, cb, ca);
        }

        if (op == BlockOp.Subtract && cb is { } less)
        {
            return a + unchecked(-less);
        }

        if (cb is { } c && Simplify(op, a, c) is { } simpler)
        {
            return simpler;
        }

        var (ka, kb) = (_known[a.Id], _known[b.Id]);
        var kind = op is BlockOp.Equal or BlockOp.Less ? BlockKind.Bool : BlockKind.Int;
        ulong sum = (ulong)ka.Max + kb.Max, product = (ulong)ka.Max * kb.Max;
        uint Capped(ulong value) => value > uint.MaxValue ? uint.MaxValue : (uint)value;
        uint both = ka.Max | kb.Max;
        uint bits = both == 0 ? 0 : uint.MaxValue >> BitOperations.LeadingZeroCount(both);
        (uint Max, int Zeros) known = op switch
        {
            BlockOp.Add => (Capped(sum), Math.Min(ka.Zeros, kb.Zeros)),
            BlockOp.Multiply => (Capped(product), Math.Min(32, ka.Zeros + kb.Zeros)),
            BlockOp.And => (Math.Min(ka.Max, kb.Max), Math.Max(ka.Zeros, kb.Zeros)),
            BlockOp.Or or BlockOp.Xor => (bits, Math.Min(ka.Zeros, kb.Zeros)),
            BlockOp.ShiftLeft when cb is { } s => (Capped((ulong)ka.Max << s), Math.Min(32, ka.Zeros + s)),
            BlockOp.ShiftRight => cb is { } s ? (ka.Max >> s, Math.Max(0, ka.Zeros - s)) : (ka.Max, 0),
            _ => (uint.MaxValue, 0),
        };
        return new(this, Add(op, kind, a.Id, b.Id, known: known));
    }

    // `a` op the constant c, taken apart where what is known of `a` allows it; null to add the instruction as it is.
    private BlockValue? Simplify(BlockOp op, BlockValue a, int c)
    {
        var known = _known[a.Id];
        switch (op)
        {
            case BlockOp.Add or BlockOp.Or or BlockOp.Xor or BlockOp.ShiftLeft or BlockOp.ShiftRight or BlockOp.ShiftRightSigned when c == 0:
            case BlockOp.Multiply when c == 1:
                return a;
            case BlockOp.Multiply or BlockOp.And when c == 0:
                return Int(0);
            case BlockOp.And when known.Zeros < 32 && ((uint)c >> known.Zeros) == 0:
                return Int(0);                                              // only bits known to be zero
            case BlockOp.And when known.Max <= (uint)c && BitOperations.IsPow2((ulong)(uint)c + 1):
                return a;                                                   // a mask of every bit it may have
            case BlockOp.ShiftRight when known.Max >> c == 0:
                return Int(0);
            case BlockOp.Less when known.Max <= int.MaxValue && c <= 0:
                return Bool(false);
            case BlockOp.Less when known.Max <= int.MaxValue && known.Max < (uint)c:
                return Bool(true);
            case BlockOp.Equal when (uint)c > known.Max:
                return Bool(false);
        }

        var (variable, constant) = Split(a.Id);
        if (constant != 0 && variable >= 0)
        {
            var x = new BlockValue(this, variable);
            // x + constant with no bit of the constant where x may have one: the same as x | constant, so shifts and masks
            // go through to each part.
            bool apart = _known[variable].Zeros is var zeros && (zeros >= 32 || constant > 0 && constant >> zeros == 0);
            switch (op)
            {
                case BlockOp.Add:
                    return x + unchecked(constant + c);
                case BlockOp.Multiply:
                    return x * c + unchecked(constant * c);
                case BlockOp.ShiftLeft:
                    return (x << c) + (constant << c);
                case BlockOp.ShiftRight when apart:
                    return (x >> c) + (constant >>> c);
                case BlockOp.And when apart:
                    return (x & c) + (constant & c);
            }
        }

        // A shift of a shift is one shift, a mask of a mask one mask.
        var before = _code[a.Id];
        if (op == before.Op && op is (BlockOp.ShiftRight or BlockOp.And) && Constant(before.B) is { } first)
        {
            var x = new BlockValue(this, before.A);
            return op == BlockOp.And ? x & (first & c) : first + c > 31 ? Int(0) : x >> (first + c);
        }

        return null;
    }

    // An integer as x + constant: x's position (or −1 for none) and the constant.
    private (int Variable, int Constant) Split(int id)
    {
        if (Constant(id) is { } c)
        {
            return (-1, c);
        }

        var x = _code[id];
        return x.Op == BlockOp.Add && Constant(x.B) is { } added ? (x.A, added) : (id, 0);
    }

    private BlockValue Bool(bool value) => new(this, Add(BlockOp.Constant, BlockKind.Bool, value: value ? 1 : 0));

    private int? Constant(int id) => _code[id] is { Op: BlockOp.Constant } x ? x.Value : null;

    private int Add(BlockOp op, BlockKind kind, int a = -1, int b = -1, int c = -1, int value = 0, int alignment = 0, (uint Max, int Zeros)? known = null)
    {
        var key = new Key(op, kind, a, b, c, value);
        if (_ids.TryGetValue(key, out int id))
        {
            return id;
        }

        bool perBlock = op != BlockOp.Index && (a < 0 || _code[a].PerBlock) && (b < 0 || _code[b].PerBlock) && (c < 0 || _code[c].PerBlock);
        id = _code.Count;
        if (id >= MostInstructions)
        {
            throw new ProgramTooLongException();
        }

        _code.Add(new BlockInstruction(op, kind, a, b, c, value, alignment, perBlock));
        _known.Add(known ?? (uint.MaxValue, 0));
        _ids[key] = id;
        return id;
    }

    private void Expect(BlockValue value, BlockKind kind)
    {
        if (!ReferenceEquals(value.Builder, this))
        {
            throw new ArgumentException("A value of another program (or none).", nameof(value));
        }

        if (value.Kind != kind)
        {
            throw new ArgumentException($"A {value.Kind} where the operation takes a {kind}: convert it first.", nameof(value));
        }
    }

    // The instructions the outputs need, in order, renumbered; the tables they read.
    internal (BlockInstruction[] Code, BlockTable[] Tables, int[] Outputs) Finish(BlockValue[] outputs, BlockKind kind = BlockKind.Float)
    {
        var used = new bool[_code.Count];
        foreach (var output in outputs)
        {
            Expect(output, kind);
            used[output.Id] = true;
        }

        for (int i = _code.Count - 1; i >= 0; i--)
        {
            if (used[i])
            {
                var x = _code[i];
                foreach (int operand in (ReadOnlySpan<int>)[x.A, x.B, x.C])
                {
                    if (operand >= 0)
                    {
                        used[operand] = true;
                    }
                }
            }
        }

        var at = new int[_code.Count];
        var code = new List<BlockInstruction>();
        var tables = new List<BlockTable>();
        for (int i = 0; i < _code.Count; i++)
        {
            if (!used[i])
            {
                continue;
            }

            var x = _code[i];
            int Moved(int operand) => operand < 0 ? -1 : at[operand];
            int value = x.Value;
            if (x.Op == BlockOp.Table)
            {
                var table = _tables[x.Value];
                value = tables.IndexOf(table);
                if (value < 0)
                {
                    value = tables.Count;
                    tables.Add(table);
                }
            }

            at[i] = code.Count;
            code.Add(x with { A = Moved(x.A), B = Moved(x.B), C = Moved(x.C), Value = value });
        }

        return ([.. code], [.. tables], Array.ConvertAll(outputs, o => at[o.Id]));
    }
}
