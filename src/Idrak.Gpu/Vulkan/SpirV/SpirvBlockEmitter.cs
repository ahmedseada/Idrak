// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// The lookup tables a kernel's block programs read: a small one inside the kernel (constants), a large one in the
/// kernel's "tables" storage, all of them one after another. Declared at the place in the kernel's bindings where the
/// storage goes; <see cref="Words"/> is what the storage holds (none: no table is large, and the kernel binds none).
/// </summary>
internal sealed class BlockTables
{
    private readonly KernelBuilder _k;
    private readonly int _inline;
    private readonly List<int> _words = [];
    private readonly List<(BlockTable Table, int Offset)> _stored = [];
    private readonly Dictionary<BlockTable, ConstantTable> _constant = new(ReferenceEqualityComparer.Instance);
    private readonly Buf? _buffer;

    /// <summary>The tables of <paramref name="programs"/>: those of at most <paramref name="inline"/> entries as constants, the others stored.</summary>
    public BlockTables(KernelBuilder k, int inline, params ReadOnlySpan<BlockProgram> programs)
    {
        (_k, _inline) = (k, inline);
        Place(inline, programs, _stored, _words);
        _buffer = _stored.Count > 0 ? k.Buffer("tables") : null;
    }

    /// <summary>What the tables storage of a kernel over <paramref name="programs"/> holds, without the kernel (<see cref="Words"/>).</summary>
    public static int[] Stored(int inline, params ReadOnlySpan<BlockProgram> programs)
    {
        var words = new List<int>();
        Place(inline, programs, [], words);
        return [.. words];
    }

    // The tables too large for the kernel, one after another, each once.
    private static void Place(int inline, ReadOnlySpan<BlockProgram> programs, List<(BlockTable Table, int Offset)> stored, List<int> words)
    {
        foreach (var program in programs)
        {
            foreach (var table in program.Tables)
            {
                if (table.Words.Length > inline && Offset(stored, table) < 0)
                {
                    stored.Add((table, words.Count));
                    words.AddRange(table.Words);
                }
            }
        }
    }

    /// <summary>What the kernel's tables storage holds, 32-bit words.</summary>
    public int[] Words => [.. _words];

    /// <summary>Entry <paramref name="index"/> of <paramref name="table"/>, an int or a float as the table holds them.</summary>
    public Val Read(BlockTable table, Val index)
    {
        bool floats = table.Kind == BlockKind.Float;
        if (table.Words.Length > _inline)
        {
            var word = _buffer![index + Offset(_stored, table)];
            return floats ? word : word.AsInt();
        }

        if (!_constant.TryGetValue(table, out var constants))
        {
            _constant[table] = constants = _k.Constants(table.Words, floats);
        }

        return constants[index];
    }

    // Where a table of these entries starts in the storage (two programs of one type hold the same tables), or -1.
    private static int Offset(List<(BlockTable Table, int Offset)> stored, BlockTable table)
    {
        foreach (var (known, offset) in stored)
        {
            if (ReferenceEquals(known, table) || known.Words.SequenceEqual(table.Words))
            {
                return offset;
            }
        }

        return -1;
    }
}

/// <summary>
/// Translates a <see cref="BlockProgram"/> into a kernel's SPIR-V. A block's bytes lie in a storage of 32-bit words, at any
/// byte: each load takes the words that hold the bytes it needs and no other (never one past the block's last), and the
/// loads of one address share their words, so a decoder of many lanes reads each word once. Every float operation rounds
/// alone (NoContraction), and the conversions a driver may do its own way (halves, rounding to an integer) are done in
/// integer arithmetic or guarded, so the values are the CPU's bits on a device that keeps subnormals; for one that flushes
/// them (<paramref name="flushes"/>) the operations that could meet one keep it themselves (KernelBuilder.MulKept and the
/// like). Few could: a value is followed as a multiple of a power of two (an integer of 1, a half of 2^-24, a product of the
/// two), and what is a multiple of 2^-126 is never subnormal. Where the values are such multiples times a scale the block
/// stores as it likes, one test of the scale tells for all of them that no product is subnormal (<see cref="BlockUnits.Scales"/>).
/// </summary>
/// <param name="k">The kernel.</param>
/// <param name="program">The program: a decoder over <paramref name="bytes"/>, or an encoder over <paramref name="values"/>.</param>
/// <param name="bytes">The storage holding the blocks (null for an encoder).</param>
/// <param name="tables">The kernel's lookup tables.</param>
/// <param name="flushes">Whether the device flushes subnormals.</param>
/// <param name="values">An encoder's input: the value at a position of the block.</param>
internal sealed class SpirvBlockEmitter(KernelBuilder k, BlockProgram program, Buf? bytes, BlockTables tables, bool flushes, Func<int, Val>? values = null) : IBlockEmitter<Val>
{
    // The loads of each pass (EmitBlock's, EmitValues'), in the order they come, each with the group of its address.
    private readonly LoadGroup[] _blockLoads = Plan(program, perBlock: true), _valueLoads = Plan(program, perBlock: false);
    private LoadGroup[] _loads = [];
    private int _next;
    private Val _base, _index;

    // The exponent of a power of two each float is a multiple of (BlockUnits), by its id; one not here may be anything.
    private readonly Dictionary<uint, int> _units = [];
    private const int Anything = BlockUnits.Anything, Normal = BlockUnits.Normal;

    // Whether the only operations that could meet a subnormal are products with a scale that are the values themselves, and
    // those of this pass, each the device's own until its end (Settle).
    private readonly bool _scales = flushes && BlockUnits.Scales(program);
    private readonly List<(Val Product, Val Value, Val Scale, int Unit)> _products = [];

    /// <summary>
    /// The block's shared work (<see cref="BlockProgram.EmitBlock"/>) for the block at byte <paramref name="start"/> (unsigned)
    /// of the storage; an encoder's block has no start.
    /// </summary>
    public Val[] Block(Val start)
    {
        _base = start;
        Begin(_blockLoads);
        return Settle(program.EmitBlock(this));
    }

    /// <summary>The values from position <paramref name="index"/> of the block whose shared work is <paramref name="block"/> (<see cref="Block"/>, the last one emitted).</summary>
    public Val[] Values(Val[] block, Val index)
    {
        _index = index;
        Begin(_valueLoads);
        return Settle(program.EmitValues(this, block));
    }

    // The pass's values with its products right: worked out again, subnormals kept, where a scale of theirs is not enough.
    private Val[] Settle(Val[] results)
    {
        if (_products.Count == 0)
        {
            return results;
        }

        var enough = _products.GroupBy(p => p.Scale.Id).Select(g => Enough(g.First().Scale, g.Min(p => p.Unit))).Aggregate((a, b) => a & b);
        var settled = k.Guarded([.. _products.Select(p => p.Product)], enough, v => k.MulExact(v[0], v[1]), [.. _products.Select(p => p.Value)], [.. _products.Select(p => p.Scale)]);
        var right = new Dictionary<uint, Val>();
        for (int i = 0; i < settled.Length; i++)
        {
            right[_products[i].Product.Id] = settled[i];
        }

        _products.Clear();
        return Array.ConvertAll(results, r => right.GetValueOrDefault(r.Id, r));
    }

    // Whether a scale times any multiple of 2^unit (at least 2^-126) is a zero or normal: whether it is 2^(-126 - unit) or more.
    private Val Enough(Val scale, int unit) =>
        (scale.AsUInt() & k.UInt(0x7FFFFFFFu)) >= k.UInt(BitConverter.SingleToUInt32Bits(MathF.ScaleB(1f, Math.Max(Normal, Normal - unit))));

    // The words of another position (or block) are other values: nothing loaded before is kept.
    private void Begin(LoadGroup[] loads)
    {
        (_loads, _next) = (loads, 0);
        _divisors.Clear();
        foreach (var group in loads)
        {
            group.Forget();
        }
    }

    // The loads at one variable offset, their constant offsets relative to the smallest (Min): the address of that one,
    // modulo 4 where the program knows it (Residue, else -1), and otherwise the 4-byte windows from it that hold them.
    private sealed class LoadGroup
    {
        public int Min = int.MaxValue;
        public int Residue = -1;
        public readonly Dictionary<int, (int Loads, int Last)> Windows = [];

        // This emission's: the address of Min, and the words and windows loaded, by number.
        public Val? Start;
        public readonly Dictionary<int, Val> Words = [], Aligned = [];

        public void Forget()
        {
            Start = null;
            Words.Clear();
            Aligned.Clear();
        }

        public void Needs(int window, int last, int loads)
        {
            var (count, most) = Windows.GetValueOrDefault(window, (0, -1));
            Windows[window] = (count + loads, Math.Max(most, last));
        }
    }

    private static LoadGroup[] Plan(BlockProgram program, bool perBlock)
    {
        var instructions = program.Instructions;
        var groups = new Dictionary<int, LoadGroup>();
        var loads = new List<(LoadGroup Group, int At, int Bytes, int Alignment)>();
        foreach (var x in instructions)
        {
            if (x.Op != BlockOp.Load || x.PerBlock != perBlock)
            {
                continue;
            }

            if (!groups.TryGetValue(x.A, out var group))
            {
                groups[x.A] = group = new LoadGroup();
            }

            int at = instructions[x.B].Value;
            group.Min = Math.Min(group.Min, at);
            loads.Add((group, at, x.Value, x.Alignment));
        }

        foreach (var (group, at, _, alignment) in loads)
        {
            if (alignment == 4)
            {
                group.Residue = -(at - group.Min) & 3;
            }
        }

        foreach (var (group, at, count, _) in loads)
        {
            int first = at - group.Min, last = first + count - 1;
            group.Needs(first >> 2, Math.Min(last, first | 3), 1);
            if (last >> 2 != first >> 2)
            {
                group.Needs(last >> 2, last, 1);
            }
        }

        return [.. loads.Select(l => l.Group)];
    }

    public Val Int(int value) => k.Int(value);

    public Val Float(float value) => Of(k.Float(value), BlockUnits.Of(value));

    public Val Index() => _index;

    public Val Value(int index) => values is null ? throw new InvalidOperationException("A decoder has no values to read.") : values(index);

    public Val Table(int number, BlockTable table, Val index)
    {
        var entry = tables.Read(table, index);
        if (!flushes || table.Kind != BlockKind.Float)
        {
            return entry;
        }

        return Of(entry, BlockUnits.Of(table));
    }

    // Records what a float is a multiple of.
    private Val Of(Val value, int unit)
    {
        if (flushes)
        {
            _units[value.Id] = Math.Min(unit, 1024);
        }

        return value;
    }

    private int Unit(Val value) => _units.GetValueOrDefault(value.Id, Anything);

    /// <summary>values[i] · scale, each rounded alone, subnormals kept.</summary>
    public Val[] Scale(Val[] values, Val scale)
    {
        int unit = values.Min(Unit);
        if (!flushes || unit + Unit(scale) >= Normal && unit >= Normal && Unit(scale) >= Normal)
        {
            return [.. values.Select(v => k.MulRounded(v, scale))];
        }

        Val[] scales = [.. values.Select(_ => scale)];
        if (unit < Normal)
        {
            return k.MulKept(values, scales);
        }

        // One test for all: a scale large enough gives no subnormal.
        return k.Guarded([.. values.Select(v => k.MulRounded(v, scale))], Enough(scale, unit), v => k.MulExact(v[0], v[1]), values, scales);
    }

    /// <summary>(values[i] − zero) · scale, each operation rounded alone, subnormals kept.</summary>
    public Val[] Scale(Val[] values, Val zero, Val scale)
    {
        int unit = values.Min(Unit);
        if (!flushes || unit < Normal)
        {
            return Scale(Subtract(values, zero), scale);
        }

        // One test for all: a zero point of 0 or of 2^-40 and more is a multiple of 2^-63, as is what it leaves of a value, so
        // neither is subnormal, nor is a product with a scale large enough for that.
        const int LeastZero = -40;
        var magnitude = zero.AsUInt() & k.UInt(0x7FFFFFFFu);
        var plain = Enough(scale, Math.Min(unit, LeastZero - 23)) & (magnitude.Eq(k.UInt(0)) | (magnitude >= k.UInt(BitConverter.SingleToUInt32Bits(MathF.ScaleB(1f, LeastZero)))));
        return k.Guarded([.. values.Select(v => k.MulRounded(k.SubRounded(v, zero), scale))], plain, v => k.MulExact(k.SubKept(v[0], zero), scale), values);
    }

    /// <summary>values[i] · scales[i], each rounded alone, subnormals kept.</summary>
    public Val[] Scale(Val[] values, Val[] scales) => flushes ? k.MulKept(values, scales) : [.. values.Zip(scales, k.MulRounded)];

    /// <summary>values[i] − b, each rounded alone, subnormals kept.</summary>
    public Val[] Subtract(Val[] values, Val b) => flushes ? k.SubKept(values, b) : [.. values.Select(v => Binary(BlockOp.FloatSubtract, v, b))];

    /// <summary>a − b rounded alone, subnormals kept.</summary>
    public Val Subtract(Val a, Val b) => Binary(BlockOp.FloatSubtract, a, b);

    public Val Load(Val offset, int constant, int count, int alignment)
    {
        var group = _loads[_next++];
        int at = constant - group.Min;
        var start = group.Start ??= _base + offset.AsUInt() + group.Min;
        if (group.Residue >= 0)
        {
            // Where the words begin is known: each is loaded once and shifted by a constant.
            return Cut(at + group.Residue, count, i => Word(group, i));
        }

        if (count <= alignment && group.Windows[at >> 2].Loads == 1)
        {
            // Alone in its window and within one word.
            var address = start + at;
            return Low(bytes!.UInt(address >> 2).ShiftRight((address & 3) << 3), count);
        }

        return Cut(at, count, i => Aligned(group, i));
    }

    // `count` bytes from byte `at` of consecutive 4-byte words.
    private Val Cut(int at, int count, Func<int, Val> word)
    {
        int bit = 8 * (at & 3);
        var low = word(at >> 2);
        if (bit == 0)
        {
            return Low(low, count);
        }

        return (at & 3) + count <= 4 ? (bit + 8 * count == 32 ? (low >> bit).AsInt() : Low(low >> bit, count))
            : Low((low >> bit) | (word((at >> 2) + 1) << (32 - bit)), count);
    }

    // The low `count` bytes of a word, as an int.
    private Val Low(Val word, int count) => (count == 4 ? word : word & k.UInt((1u << (8 * count)) - 1)).AsInt();

    // Word i of the storage from the one holding the group's first byte.
    private Val Word(LoadGroup group, int i)
    {
        if (!group.Words.TryGetValue(i, out var word))
        {
            group.Words[i] = word = bytes!.UInt((group.Start!.Value >> 2) + i);
        }

        return word;
    }

    // The 4 bytes from byte 4 i of the group's first, put together from the two words they may cross: the second is the
    // next window's first, or (the last window) the word of the last byte asked for, never one past it.
    private Val Aligned(LoadGroup group, int i)
    {
        if (!group.Aligned.TryGetValue(i, out var window))
        {
            var start = group.Start!.Value;
            var next = group.Windows.ContainsKey(i + 1) ? Word(group, i + 1) : bytes!.UInt((start + group.Windows[i].Last) >> 2);
            var shift = (start & 3) << 3;
            group.Aligned[i] = window = Word(group, i).ShiftRight(shift) | (next << 8).ShiftLeft(24 - shift);
        }

        return window;
    }

    public Val Binary(BlockOp op, Val a, Val b) => op switch
    {
        BlockOp.Add => a + b,
        BlockOp.Subtract => a - b,
        BlockOp.Multiply => a * b,
        BlockOp.And => a & b,
        BlockOp.Or => a | b,
        BlockOp.Xor => a ^ b,
        BlockOp.ShiftLeft => a.ShiftLeft(b),
        BlockOp.ShiftRight => a.AsUInt().ShiftRight(b).AsInt(),
        BlockOp.ShiftRightSigned => a.ShiftRight(b),
        BlockOp.Equal => a.Eq(b),
        BlockOp.Less => a < b,
        BlockOp.FloatLess or BlockOp.FloatAdd or BlockOp.FloatSubtract or BlockOp.FloatMultiply or BlockOp.FloatDivide => Floats(op, a, b),
        _ => throw new NotSupportedException($"SPIR-V: no operation {op} of two values."),
    };

    // The divisors met since the block or the values were begun: a scale divides every value of its block.
    private readonly Dictionary<uint, KernelBuilder.Divisor> _divisors = [];

    private KernelBuilder.Divisor DivisorOf(Val b)
    {
        if (!_divisors.TryGetValue(b.Id, out var divisor))
        {
            _divisors[b.Id] = divisor = k.DivisorOf(b);
        }

        return divisor;
    }

    // A float operation of two values: the device's own where neither they nor the result can be subnormal, or it keeps them.
    private Val Floats(BlockOp op, Val a, Val b)
    {
        int left = Unit(a), right = Unit(b), unit = BlockUnits.Of(op, left, right);
        bool plain = !flushes || BlockUnits.Plain(op, left, right);
        if (!plain && _scales)
        {
            var product = k.MulRounded(a, b);                             // only such a product comes here (BlockUnits.Scales)
            _products.Add(left >= Normal ? (product, a, b, left) : (product, b, a, right));
            return product;
        }

        var value = op switch
        {
            BlockOp.FloatLess => plain ? a < b : k.LessKept(a, b),
            BlockOp.FloatAdd => plain ? k.AddRounded(a, b) : k.AddKept(a, b),
            BlockOp.FloatSubtract => plain ? k.SubRounded(a, b) : k.SubKept(a, b),
            BlockOp.FloatMultiply => plain ? k.MulRounded(a, b) : k.MulKept(a, b),
            _ => k.DivExact(a, DivisorOf(b)),
        };
        return op is BlockOp.FloatLess or BlockOp.FloatDivide ? value : Of(value, unit);
    }

    public Val Unary(BlockOp op, Val a) => op switch
    {
        BlockOp.ToFloat => Of(a.ToFloat(), BlockUnits.Of(op)),
        BlockOp.AsFloat => a.AsFloat(),
        BlockOp.AsInt => a.AsInt(),
        BlockOp.HalfToFloat => Of(HalfToFloat(a), BlockUnits.Of(op)),
        BlockOp.ToHalf => VulkanKernels.RoundFloat16(k, a).AsInt(),
        BlockOp.ToInt => ToInt(a),
        _ => throw new NotSupportedException($"SPIR-V: no operation {op} of one value."),
    };

    public Val Select(Val condition, Val a, Val b, BlockKind kind)
    {
        var chosen = k.Select(condition, a, b);
        return kind == BlockKind.Float ? Of(chosen, Math.Min(Unit(a), Unit(b))) : chosen;
    }

    // The low 16 bits as an IEEE half, widened exactly: the exponent moved in integers; a subnormal half is its mantissa
    // (a small integer, exact) times 2^-24, a normal float32.
    private Val HalfToFloat(Val a)
    {
        var bits = a.AsUInt();
        var magnitude = bits & k.UInt(0x7FFFu);
        var sign = (bits & k.UInt(0x8000u)) << 16;
        var normal = (magnitude << 13) + k.UInt(112u << 23);
        var special = (magnitude << 13) | k.UInt(0x7F800000u);
        var subnormal = k.MulRounded(magnitude.ToFloat(), k.Float(1f / 16777216f)).AsUInt();
        return (sign | k.Select(magnitude < k.UInt(0x400u), subnormal, k.Select(magnitude >= k.UInt(0x7C00u), special, normal))).AsFloat();
    }

    // To the nearest integer, ties to even, saturated; a NaN, told by its bits, gives 0. Only a value in range reaches the
    // conversion (outside it the device's result is undefined).
    private Val ToInt(Val a)
    {
        const float Limit = 2147483648f;
        var rounded = k.RoundEven(a);
        var magnitude = a.AsUInt() & k.UInt(0x7FFFFFFFu);
        var fits = magnitude < k.UInt(BitConverter.SingleToUInt32Bits(Limit));
        var beyond = k.Select(magnitude > k.UInt(0x7F800000u), k.Int(0), k.Select(a.AsInt() < 0, k.Int(int.MinValue), k.Int(int.MaxValue)));
        return k.Select(fits, k.Select(fits, rounded, k.Float(0f)).ToInt(), beyond);
    }
}
