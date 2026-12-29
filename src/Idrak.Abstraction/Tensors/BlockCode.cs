// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

// What a decoding BlockProgram does with a CPU's vectors, worked out once for whatever writes it down: BlockCompiler as
// running code, BlockSource as C#. A vector holds consecutive values, and a group is the fewest whole blocks that fill whole
// vectors (3 values a block and 8 lanes: 8 blocks), written out: every position in it is known, so what follows from the
// positions alone is worked out here, the bytes a vector needs are one load and one shuffle, and equal work (a block's scale,
// bytes read again for other bits) is done once. A long program is several parts, each giving some of the vectors.
// An encoder is the same with a block a lane: a group is as many blocks as a vector has lanes, its source their values side
// by side (value v of each block, then value v + 1), and its vectors are the blocks' words, side by side too (BlockRunner
// turns both).
internal sealed class BlockCode
{
    private const int NodesAPart = 1500;                                   // the JIT stops keeping locals in registers past about a thousand

    private readonly BlockProgram _program;

    // The program does something the vectors do not (an address read from the data): the evaluator runs it.
    public sealed class UnsupportedException : Exception;

    /// <summary>Some of a group's vectors: vector <paramref name="First"/> + i is node Outputs[i].</summary>
    public sealed record Part(int First, IReadOnlyList<Node> Nodes, int[] Outputs);

    /// <summary>The program's code for vectors of <paramref name="width"/> values, or null where an operation of it has none.</summary>
    public static BlockCode? TryCreate(BlockProgram program, int width)
    {
        if (program.Lanes != 1 && !program.Encodes)                       // an encoder's lanes are its words
        {
            return null;
        }

        try
        {
            return new BlockCode(program, width);
        }
        catch (UnsupportedException)
        {
            return null;
        }
    }

    private BlockCode(BlockProgram program, int width)
    {
        (_program, Width) = (program, width);
        (Values, Bytes) = Group(program, width);
        int steps = Values / width, length = Math.Max(1, program.Instructions.Length);
        int atOnce = program.Encodes ? (steps + (length - 1) / NodesAPart) / (1 + (length - 1) / NodesAPart) : Math.Max(1, NodesAPart / length);
        var parts = new List<Part>();
        for (int first = 0; first < steps; first += atOnce)
        {
            var graph = new Graph(this);
            var outputs = new int[Math.Min(atOnce, steps - first)];
            int[]? words = program.Encodes ? Evaluate(graph, 0) : null;    // an encoder's vectors all come from one pass
            for (int s = 0; s < outputs.Length; s++)
            {
                outputs[s] = words is null ? Evaluate(graph, (first + s) * width)[program.Outputs[0]] : words[program.Outputs[first + s]];
            }

            Count(graph.Nodes, outputs);
            parts.Add(new Part(first, graph.Nodes, outputs));
        }

        Parts = parts;
    }

    /// <summary>Values a vector holds.</summary>
    public int Width { get; }

    /// <summary>Values of a group.</summary>
    public int Values { get; }

    /// <summary>Stored bytes of a group.</summary>
    public int Bytes { get; }

    public IReadOnlyList<Part> Parts { get; }

    /// <summary>The values and stored bytes of a group: whole vectors, and enough bytes that a vector's load never leaves them.</summary>
    public static (int Values, int Bytes) Group(BlockProgram program, int width)
    {
        if (program.Encodes)
        {
            return (checked(program.Outputs.Length * width), checked(program.BlockValues * width * sizeof(float)));
        }

        int blocks = 1;
        while ((long)blocks * program.BlockValues % width != 0 || (long)blocks * program.BlockBytes < 16)
        {
            blocks++;
        }

        return (checked(blocks * program.BlockValues), checked(blocks * program.BlockBytes));
    }

    // How many times each vector is read, from the outputs back.
    private static void Count(List<Node> nodes, int[] outputs)
    {
        var seen = new bool[nodes.Count];
        var pending = new Stack<int>();
        foreach (int output in outputs)
        {
            Use(output);
        }

        while (pending.TryPop(out int at))
        {
            foreach (int operand in (ReadOnlySpan<int>)[nodes[at].A, nodes[at].B, nodes[at].C])
            {
                if (operand >= 0)
                {
                    Use(operand);
                }
            }
        }

        void Use(int at)
        {
            nodes[at].Uses++;
            if (!seen[at])
            {
                seen[at] = true;
                pending.Push(at);
            }
        }
    }

    // ---- The vectors' operations, equal ones once.

    internal enum Kind : byte
    {
        Constant,
        Broadcast,                                                         // one read, in every lane
        Bytes,                                                             // each 128 bits a window of the stored bytes
        Scattered,                                                         // a read a lane
        Shuffle,
        Shift,                                                             // each lane by its own constant
        Table,
        Operation,
    }

    internal sealed class Node
    {
        public Kind Kind;
        public BlockOp Op;
        public int A = -1, B = -1, C = -1, Bytes;
        public int[]? Lanes;                                               // a constant's values, a load's offsets, a shuffle's bytes, a shift's counts
        public uint Most = uint.MaxValue;                                  // the largest value a lane can hold
        public int Zeros;                                                  // the low bits known to be zero in every lane
        public int Uses;
        public int? Limit;                                                 // a table's last entry, where the index could be past it
    }

    private sealed class Graph(BlockCode owner)
    {
        private readonly Dictionary<string, int> _known = [];

        public List<Node> Nodes { get; } = [];

        private int Width => owner.Width;

        public int Add(Node node)
        {
            string key = $"{node.Kind},{node.Op},{node.A},{node.B},{node.C},{node.Bytes}:{(node.Lanes is null ? "" : string.Join(',', node.Lanes))}";
            if (!_known.TryGetValue(key, out int at))
            {
                at = Nodes.Count;
                Nodes.Add(node);
                _known[key] = at;
            }

            return at;
        }

        public int Constant(params int[] lanes)
        {
            if (lanes.Length == 1)
            {
                lanes = [.. Enumerable.Repeat(lanes[0], Width)];
            }

            uint most = 0;
            foreach (int lane in lanes)
            {
                most = Math.Max(most, (uint)lane);
            }

            return Add(new Node { Kind = Kind.Constant, Lanes = lanes, Most = most });
        }

        private int[]? Known(int node) => node >= 0 && Nodes[node].Kind == Kind.Constant ? Nodes[node].Lanes : null;

        public int Operation(BlockOp op, int a, int b = -1, int c = -1)
        {
            var (x, y, z) = (Known(a), Known(b), Known(c));
            if (op == BlockOp.Select)
            {
                if (x is not null && Array.TrueForAll(x, v => v != 0) || b == c)
                {
                    return b;
                }

                if (x is not null && Array.TrueForAll(x, v => v == 0))
                {
                    return c;
                }

                if (x is not null && y is not null && z is not null)
                {
                    return Constant([.. x.Select((v, i) => v != 0 ? y[i] : z[i])]);   // a position kept inside the block (Min, Max)
                }
            }
            else if (x is not null && (b < 0 || y is not null))
            {
                bool truth = op is BlockOp.Equal or BlockOp.Less or BlockOp.FloatLess;
                return Constant([.. x.Select((v, i) => BlockEvaluator.Fold(op, v, y?[i] ?? 0) is var r && truth ? r != 0 ? -1 : 0 : r)]);
            }

            uint mostA = Nodes[a].Most, mostB = b < 0 ? 0 : Nodes[b].Most;
            uint most = uint.MaxValue;
            int zeros = 0;
            switch (op)
            {
                case BlockOp.AsFloat or BlockOp.AsInt:
                    return a;                                              // a vector's bits are its value here
                case BlockOp.HalfToFloat:
                    return Half(a);
                case BlockOp.ToHalf:
                    return ToHalf(a);
                case BlockOp.ToInt:
                    return Rounded(a);
                case BlockOp.Add or BlockOp.Or or BlockOp.Xor when y is not null && Array.TrueForAll(y, v => v == 0):
                case BlockOp.Subtract when y is not null && Array.TrueForAll(y, v => v == 0):
                    return a;
                case BlockOp.Add or BlockOp.Or or BlockOp.Xor when x is not null && Array.TrueForAll(x, v => v == 0):
                    return b;
                case BlockOp.Add:
                    most = (uint)Math.Min(uint.MaxValue, (ulong)mostA + mostB);
                    zeros = Math.Min(Nodes[a].Zeros, Nodes[b].Zeros);
                    break;
                case BlockOp.Or or BlockOp.Xor:
                    most = Filled(mostA | mostB);
                    break;
                case BlockOp.And when y is not null && Low(a) is { } low && y.Max(v => (uint)v) is var mask && mask >> Nodes[Nodes[a].A].Zeros == 0:
                    return Constant([.. low.Select((v, i) => v & y[i])]);  // (x · 2^z + position) & bits below z: from the position alone
                case BlockOp.And:
                    if (y is not null && Array.TrueForAll(y, v => (Filled(mostA) & ~(uint)v) == 0))
                    {
                        return a;                                          // the bits it clears are clear
                    }

                    if (x is not null && Array.TrueForAll(x, v => (Filled(mostB) & ~(uint)v) == 0))
                    {
                        return b;
                    }

                    most = Math.Min(mostA, mostB);
                    break;
                case BlockOp.ShiftLeft or BlockOp.ShiftRight or BlockOp.ShiftRightSigned:
                    if (y is null)
                    {
                        most = op == BlockOp.ShiftRight ? mostA : uint.MaxValue;
                        b = Operation(BlockOp.And, b, Constant(31));       // a count from the data: its low five bits, as C# takes them
                        break;
                    }

                    int[] counts = [.. y.Select(v => v & 31)];
                    if (Array.TrueForAll(counts, v => v == 0))
                    {
                        return a;
                    }

                    most = op == BlockOp.ShiftLeft ? (ulong)mostA << counts.Max() <= uint.MaxValue ? mostA << counts.Max() : uint.MaxValue
                        : op == BlockOp.ShiftRight || mostA <= int.MaxValue ? mostA >> counts.Min() : uint.MaxValue;
                    return Add(new Node { Kind = Kind.Shift, Op = op, A = a, Lanes = counts, Most = most, Zeros = op == BlockOp.ShiftLeft ? counts.Min() : 0 });
                case BlockOp.Select:
                    most = Math.Max(mostB, Nodes[c].Most);
                    break;
                case BlockOp.Subtract or BlockOp.Multiply or BlockOp.Equal or BlockOp.Less or BlockOp.ToFloat or BlockOp.FloatAdd or BlockOp.FloatSubtract
                    or BlockOp.FloatMultiply or BlockOp.FloatDivide or BlockOp.FloatLess:
                    break;
                default:
                    throw new UnsupportedException();
            }

            return Add(new Node { Kind = Kind.Operation, Op = op, A = a, B = b, C = c, Most = most, Zeros = zeros });
        }

        // The constant that is a sum's low bits: x + constant, where x ends in at least as many zeros as the constant has bits.
        private int[]? Low(int node) => Nodes[node] is { Kind: Kind.Operation, Op: BlockOp.Add or BlockOp.Or } sum && Known(sum.B) is { } constant
            && Nodes[sum.B].Most >> Nodes[sum.A].Zeros == 0 ? constant : null;

        // The nearest whole number, an even one where two are as near: the processor's own rounding, then what it leaves to the
        // program (0 for a NaN, the largest integer for what is past it; the lowest is the processor's answer already).
        private int Rounded(int a)
        {
            int whole = Add(new Node { Kind = Kind.Operation, Op = BlockOp.ToInt, A = a });
            int capped = Operation(BlockOp.Select, Operation(BlockOp.FloatLess, a, Constant(BitConverter.SingleToInt32Bits(2147483648f))), whole, Constant(int.MaxValue));
            return Operation(BlockOp.Select, Operation(BlockOp.Less, Constant(0x7F800000), Operation(BlockOp.And, a, Constant(int.MaxValue))), Constant(0), capped);
        }

        // A float's nearest half: a normal one by its exponent rebased and its low 13 bits rounded to even, a subnormal one by a
        // float sum whose last place is a subnormal's, and past the largest an infinity (a NaN keeps its upper bits).
        private int ToHalf(int a)
        {
            int magnitude = Operation(BlockOp.And, a, Constant(int.MaxValue)), upper = Operation(BlockOp.ShiftRight, magnitude, Constant(13));
            int normal = Operation(BlockOp.ShiftRight, Operation(BlockOp.Add, Operation(BlockOp.Add, magnitude, Constant(unchecked((int)0xC8000FFF))), Operation(BlockOp.And, upper, Constant(1))), Constant(13));
            int small = Operation(BlockOp.Subtract, Operation(BlockOp.FloatAdd, magnitude, Constant(0x3F000000)), Constant(0x3F000000));
            int special = Operation(BlockOp.Select, Operation(BlockOp.Less, Constant(0x7F800000), magnitude),
                Operation(BlockOp.Or, Operation(BlockOp.And, upper, Constant(0x3FF)), Constant(0x7E00)), Constant(0x7C00));
            int value = Operation(BlockOp.Select, Operation(BlockOp.Less, magnitude, Constant(0x38800000)), small,
                Operation(BlockOp.Select, Operation(BlockOp.Less, magnitude, Constant(0x47800000)), normal, special));
            return Operation(BlockOp.Or, value, Operation(BlockOp.And, Operation(BlockOp.ShiftRight, a, Constant(16)), Constant(0x8000)));
        }

        // The half's exponent and mantissa moved to a float's places, times 2^112: exact, its subnormals too; an infinity or a
        // NaN takes the float's exponent of all ones.
        private int Half(int half)
        {
            int magnitude = Operation(BlockOp.And, half, Constant(0x7FFF));
            int value = Operation(BlockOp.FloatMultiply, Operation(BlockOp.ShiftLeft, magnitude, Constant(13)), Constant(0x77800000));
            int special = Operation(BlockOp.And, Operation(BlockOp.Less, Constant(0x7BFF), magnitude), Constant(0x7F800000));
            int sign = Operation(BlockOp.ShiftLeft, Operation(BlockOp.And, half, Constant(0x8000)), Constant(16));
            return Operation(BlockOp.Or, Operation(BlockOp.Or, value, special), sign);
        }

        public int Load(int[] offsets, int bytes)
        {
            uint most = bytes == 4 ? uint.MaxValue : (1u << (8 * bytes)) - 1;
            if (Array.TrueForAll(offsets, o => o == offsets[0]))
            {
                return Add(new Node { Kind = Kind.Broadcast, Lanes = [offsets[0]], Bytes = bytes, Most = most });
            }

            // Every four lanes' bytes within 16 of the group's: one window for all of them when they fit in it.
            int quads = Width / 4;
            var windows = new int[quads];
            for (int q = 0; q < quads; q++)
            {
                var four = offsets.AsSpan(4 * q, 4);
                int from = int.MaxValue, to = 0;
                foreach (int o in four)
                {
                    (from, to) = (Math.Min(from, o), Math.Max(to, o + bytes));
                }

                if (to - from > 16)
                {
                    return Add(new Node { Kind = Kind.Scattered, Lanes = offsets, Bytes = bytes, Most = most });
                }

                windows[q] = Math.Min(from, owner.Bytes - 16);
            }

            int least = Math.Min(offsets.Min(), owner.Bytes - 16);
            if (offsets.Max() + bytes - least <= 16)
            {
                Array.Fill(windows, least);
            }

            var picks = new int[4 * Width];                                // a byte of the window, or 255: zero
            for (int lane = 0; lane < Width; lane++)
            {
                for (int b = 0; b < 4; b++)
                {
                    picks[4 * lane + b] = b < bytes ? lane / 4 * 16 + offsets[lane] - windows[lane / 4] + b : 255;
                }
            }

            int loaded = Add(new Node { Kind = Kind.Bytes, Lanes = windows });
            bool asLoaded = true;
            for (int i = 0; i < picks.Length; i++)
            {
                asLoaded &= picks[i] == i;
            }

            return asLoaded ? loaded : Add(new Node { Kind = Kind.Shuffle, A = loaded, Lanes = picks, Most = most });
        }

        public int Table(int table, int index)
        {
            var words = owner._program.Tables[table].Words;
            if (Known(index) is { } at)
            {
                return Constant(Entries(words, at));
            }

            uint most = 0;
            foreach (int word in words)
            {
                most = Math.Max(most, (uint)word);
            }

            return Add(new Node { Kind = Kind.Table, A = index, Bytes = table, Most = most, Limit = Nodes[index].Most >= (uint)words.Length ? words.Length - 1 : null });
        }

        private static int[] Entries(ReadOnlySpan<int> words, int[] at)
        {
            var entries = new int[at.Length];
            for (int i = 0; i < at.Length; i++)
            {
                entries[i] = (uint)at[i] < (uint)words.Length ? words[at[i]] : throw new UnsupportedException();
            }

            return entries;
        }

        // The bits up to the highest one set.
        private static uint Filled(uint value) => value == 0 ? 0 : uint.MaxValue >> System.Numerics.BitOperations.LeadingZeroCount(value);
    }

    // The vector of values at positions first.. of a group.
    private int[] Evaluate(Graph graph, int first)
    {
        int width = Width;
        var index = new int[width];
        var block = new int[width];
        for (int lane = 0; lane < width; lane++)
        {
            (block[lane], index[lane]) = Math.DivRem(first + lane, _program.BlockValues);
        }

        var code = _program.Instructions;
        var node = new int[code.Length];
        for (int i = 0; i < code.Length; i++)
        {
            ref readonly var x = ref code[i];
            switch (x.Op)
            {
                case BlockOp.Constant:
                    node[i] = graph.Constant(x.Kind == BlockKind.Bool && x.Value != 0 ? -1 : x.Value);
                    break;
                case BlockOp.Index:
                    node[i] = graph.Constant(index);
                    break;
                case BlockOp.Value:                                        // that value of each lane's block
                    int from = code[x.A].Value * width * sizeof(float);
                    node[i] = graph.Add(new Node { Kind = Kind.Bytes, Lanes = width == 8 ? [from, from + 16] : [from] });
                    break;
                case BlockOp.Load when _program.Encodes:
                    throw new UnsupportedException();
                case BlockOp.Load:
                    var at = graph.Nodes[node[x.A]];
                    if (at.Kind != Kind.Constant)
                    {
                        throw new UnsupportedException();                  // an address read from the data
                    }

                    var offsets = new int[width];
                    for (int lane = 0; lane < width; lane++)
                    {
                        int offset = at.Lanes![lane] + code[x.B].Value;
                        offsets[lane] = offset >= 0 && offset <= _program.BlockBytes - x.Value ? block[lane] * _program.BlockBytes + offset : throw new UnsupportedException();
                    }

                    node[i] = graph.Load(offsets, x.Value);
                    break;
                case BlockOp.Table:
                    node[i] = graph.Table(x.Value, node[x.A]);
                    break;
                default:
                    node[i] = graph.Operation(x.Op, node[x.A], x.B < 0 ? -1 : node[x.B], x.C < 0 ? -1 : node[x.C]);
                    break;
            }
        }

        return node;
    }
}
