// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction;

// A decoding BlockProgram as the CPU's own vector code, made at run time where the runtime can compile (BlockEvaluator runs
// it otherwise, with the same bits). A vector holds consecutive values, and a group is the fewest whole blocks that fill
// whole vectors (3 values a block and 8 lanes: 8 blocks), written out: every position in it is known, so what follows from
// the positions alone is worked out here, the bytes a vector needs are one load and one shuffle, and equal work (a block's
// scale, bytes read again for other bits) is done once. A long program is several methods, each taking some of the vectors.
internal sealed unsafe class BlockCompiler
{
    private const int NodesAMethod = 1500;                                 // the JIT stops keeping locals in registers past about a thousand
    private const int ValuesAtOnce = 2048;                                 // floats every method writes before the first runs again: well inside L1

    private readonly BlockProgram _program;
    private readonly Isa _isa;
    private readonly List<Kernel> _parts = [];
    private readonly List<int[]> _tables = [];                             // pinned: their addresses are in the code
    private readonly int _values, _bytes;                                  // of a group

    private delegate void Kernel(byte* source, float* destination, nint groups);

    // The program does something the vectors do not (an address read from the data): the evaluator runs it.
    private sealed class UnsupportedException : Exception;

    /// <summary>The program compiled, or null where it cannot be (no code generation, no vectors, an operation without one).</summary>
    public static BlockCompiler? TryCreate(BlockProgram program)
    {
        if (!RuntimeFeature.IsDynamicCodeSupported || !RuntimeFeature.IsDynamicCodeCompiled || !BitConverter.IsLittleEndian || !Vector128.IsHardwareAccelerated
            || program.Encodes || program.Lanes != 1)
        {
            return null;
        }

        try
        {
            return new BlockCompiler(program);
        }
        catch (UnsupportedException)
        {
            return null;
        }
    }

    [RequiresDynamicCode("Generates the program's vector code.")]
    private BlockCompiler(BlockProgram program)
    {
        _program = program;
        _isa = Vector256.IsHardwareAccelerated ? new Isa256() : new Isa128();
        int width = _isa.Width, blocks = 1;
        while ((long)blocks * program.BlockValues % width != 0 || (long)blocks * program.BlockBytes < 16)
        {
            blocks++;                                                      // whole vectors, and a vector's load never past the group
        }

        (_values, _bytes) = (checked(blocks * program.BlockValues), checked(blocks * program.BlockBytes));
        foreach (var table in program.Tables)
        {
            var pinned = GC.AllocateUninitializedArray<int>(table.Words.Length, pinned: true);
            table.Words.CopyTo(pinned);
            _tables.Add(pinned);
        }

        int steps = _values / width, atOnce = Math.Max(1, NodesAMethod / Math.Max(1, program.Instructions.Length));
        for (int first = 0; first < steps; first += atOnce)
        {
            _parts.Add(Compile(first, Math.Min(atOnce, steps - first)));
        }
    }

    public void Run(ReadOnlySpan<byte> source, Span<float> destination)
    {
        int groups = destination.Length / _values;
        fixed (byte* s = source)
        fixed (float* d = destination)
        {
            Run(s, d, groups);
        }

        int done = groups * _values, left = destination.Length - done;
        if (left > 0)
        {
            // Fewer blocks than a group: decoded from a copy, so nothing past them is read or written.
            byte[]? rentedBytes = _bytes <= 512 ? null : ArrayPool<byte>.Shared.Rent(_bytes);
            float[]? rentedValues = _values <= 512 ? null : ArrayPool<float>.Shared.Rent(_values);
            Span<byte> bytes = rentedBytes ?? stackalloc byte[512];
            Span<float> values = rentedValues ?? stackalloc float[512];
            try
            {
                int stored = left / _program.BlockValues * _program.BlockBytes;
                source.Slice(groups * _bytes, stored).CopyTo(bytes);
                bytes[stored.._bytes].Clear();
                fixed (byte* s = bytes)
                fixed (float* d = values)
                {
                    Run(s, d, 1);
                }

                values[..left].CopyTo(destination[done..]);
            }
            finally
            {
                if (rentedBytes is not null)
                {
                    ArrayPool<byte>.Shared.Return(rentedBytes);
                }

                if (rentedValues is not null)
                {
                    ArrayPool<float>.Shared.Return(rentedValues);
                }
            }
        }

        GC.KeepAlive(this);                                                // the tables the code reads
    }

    private void Run(byte* source, float* destination, int groups)
    {
        if (_parts.Count == 1)
        {
            _parts[0](source, destination, groups);
            return;
        }

        int atOnce = Math.Max(1, ValuesAtOnce / _values);
        for (int first = 0; first < groups; first += atOnce)
        {
            foreach (var part in _parts)
            {
                part(source + (nint)first * _bytes, destination + (nint)first * _values, Math.Min(atOnce, groups - first));
            }
        }
    }

    // ---- The vectors' operations, equal ones once.

    private enum Kind : byte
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

    private sealed class Node
    {
        public Kind Kind;
        public BlockOp Op;
        public int A = -1, B = -1, C = -1, Bytes;
        public int[]? Lanes;                                               // a constant's values, a load's offsets, a shuffle's bytes, a shift's counts
        public uint Most = uint.MaxValue;                                  // the largest value a lane can hold
        public int Zeros;                                                  // the low bits known to be zero in every lane
        public int Uses;
        public LocalBuilder? Local;
    }

    private sealed class Graph(BlockCompiler owner)
    {
        private readonly Dictionary<string, int> _known = [];

        public List<Node> Nodes { get; } = [];

        private int Width => owner._isa.Width;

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

                windows[q] = Math.Min(from, owner._bytes - 16);
            }

            int least = Math.Min(offsets.Min(), owner._bytes - 16);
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
            var words = owner._tables[table];
            if (Known(index) is { } at)
            {
                return Constant([.. at.Select(i => (uint)i < (uint)words.Length ? words[i] : throw new UnsupportedException())]);
            }

            uint most = 0;
            foreach (int word in words)
            {
                most = Math.Max(most, (uint)word);
            }

            return Add(new Node { Kind = Kind.Table, A = index, Bytes = table, Most = most });
        }

        // The bits up to the highest one set.
        private static uint Filled(uint value) => value == 0 ? 0 : uint.MaxValue >> System.Numerics.BitOperations.LeadingZeroCount(value);
    }

    // The vector of values at positions first.. of a group.
    private int Values(Graph graph, int first)
    {
        int width = _isa.Width;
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

        return node[_program.Outputs[0]];
    }

    // ---- The code.

    [RequiresDynamicCode("Generates the program's vector code.")]
    private Kernel Compile(int firstStep, int steps)
    {
        var graph = new Graph(this);
        var outputs = new int[steps];
        for (int s = 0; s < steps; s++)
        {
            outputs[s] = Values(graph, (firstStep + s) * _isa.Width);
        }

        var nodes = graph.Nodes;
        var seen = new bool[nodes.Count];
        foreach (int output in outputs)
        {
            nodes[output].Uses++;
            Count(output);
        }

        var method = new DynamicMethod("BlockProgram", null, [typeof(byte*), typeof(float*), typeof(nint)], typeof(BlockCompiler).Module, skipVisibility: true);
        var il = method.GetILGenerator(1 << 14);
        var free = new Stack<LocalBuilder>();
        Label loop = il.DefineLabel(), end = il.DefineLabel();
        il.MarkLabel(loop);
        il.Emit(OpCodes.Ldarg_2);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Ble, end);
        for (int s = 0; s < steps; s++)
        {
            Emit(outputs[s]);
            Address(OpCodes.Ldarg_1, (firstStep + s) * _isa.Width * sizeof(float));
            il.Emit(OpCodes.Call, _isa.Store);
        }

        Step(0, _bytes);
        Step(1, _values * sizeof(float));
        Step(2, -1);
        il.Emit(OpCodes.Br, loop);
        il.MarkLabel(end);
        il.Emit(OpCodes.Ret);
        return method.CreateDelegate<Kernel>();

        void Count(int at)
        {
            if (seen[at])
            {
                return;
            }

            seen[at] = true;
            foreach (int operand in (ReadOnlySpan<int>)[nodes[at].A, nodes[at].B, nodes[at].C])
            {
                if (operand >= 0)
                {
                    nodes[operand].Uses++;
                    Count(operand);
                }
            }
        }

        void Step(short argument, int by)
        {
            il.Emit(OpCodes.Ldarg, argument);
            il.Emit(OpCodes.Ldc_I4, by);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Starg, argument);
        }

        void Address(OpCode from, int offset)
        {
            il.Emit(from);
            il.Emit(OpCodes.Ldc_I4, offset);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Add);
        }

        void Read(int offset, int bytes)
        {
            Address(OpCodes.Ldarg_0, offset);
            if (bytes > 1)
            {
                il.Emit(OpCodes.Unaligned, (byte)1);
            }

            il.Emit(bytes switch { 1 => OpCodes.Ldind_U1, 2 => OpCodes.Ldind_U2, _ => OpCodes.Ldind_I4 });
        }

        // The node's vector on the stack: made where it is first needed, and kept in a local while others need it.
        void Emit(int at)
        {
            var node = nodes[at];
            node.Uses--;
            if (node.Local is { } kept)
            {
                il.Emit(OpCodes.Ldloc, kept);
                if (node.Uses == 0)
                {
                    free.Push(kept);
                }

                return;
            }

            Make(node);
            if (node.Uses > 0 && node.Kind != Kind.Constant)               // a constant is the JIT's to keep
            {
                node.Local = free.Count > 0 ? free.Pop() : il.DeclareLocal(_isa.Vector);
                il.Emit(OpCodes.Dup);
                il.Emit(OpCodes.Stloc, node.Local);
            }
        }

        void Make(Node node)
        {
            switch (node.Kind)
            {
                case Kind.Constant:
                    Constant(node.Lanes!);
                    break;
                case Kind.Broadcast:
                    Read(node.Lanes![0], node.Bytes);
                    il.Emit(OpCodes.Call, _isa.Broadcast);
                    break;
                case Kind.Scattered:
                    foreach (int offset in node.Lanes!)
                    {
                        Read(offset, node.Bytes);
                    }

                    il.Emit(OpCodes.Call, _isa.Create);
                    break;
                case Kind.Bytes:
                    _isa.EmitWindows(il, node.Lanes!, offset => Address(OpCodes.Ldarg_0, offset));
                    break;
                case Kind.Shuffle:
                    Emit(node.A);
                    il.Emit(OpCodes.Call, _isa.ToBytes);
                    _isa.EmitBytes(il, node.Lanes!);
                    il.Emit(OpCodes.Call, _isa.Shuffle);
                    il.Emit(OpCodes.Call, _isa.FromBytes);
                    break;
                case Kind.Shift:
                    Emit(node.A);
                    if (Array.TrueForAll(node.Lanes!, v => v == node.Lanes![0]))
                    {
                        il.Emit(OpCodes.Ldc_I4, node.Lanes![0]);
                        il.Emit(OpCodes.Call, _isa.Shift(node.Op));
                    }
                    else
                    {
                        Constant(node.Lanes!);
                        il.Emit(OpCodes.Call, _isa.ShiftEach(node.Op));
                    }

                    break;
                case Kind.Table:
                    var words = _tables[node.Bytes];
                    il.Emit(OpCodes.Ldc_I8, (long)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(words)));
                    il.Emit(OpCodes.Conv_I);
                    Emit(node.A);
                    if (nodes[node.A].Most >= (uint)words.Length)
                    {
                        Constant([.. Enumerable.Repeat(words.Length - 1, _isa.Width)]);       // never past the table, whatever the bytes
                        il.Emit(OpCodes.Call, _isa.LeastUnsigned);
                    }

                    il.Emit(OpCodes.Call, _isa.Lookup);
                    break;
                default:
                    Emit(node.A);
                    bool real = node.Op is BlockOp.FloatAdd or BlockOp.FloatSubtract or BlockOp.FloatMultiply or BlockOp.FloatDivide or BlockOp.FloatLess;
                    Real();
                    if (node.B >= 0)
                    {
                        Emit(node.B);
                        Real();
                    }

                    if (node.C >= 0)
                    {
                        Emit(node.C);
                    }

                    il.Emit(OpCodes.Call, node.Op is BlockOp.ShiftLeft or BlockOp.ShiftRight or BlockOp.ShiftRightSigned ? _isa.ShiftEach(node.Op) : _isa.Operation(node.Op));
                    if (real || node.Op == BlockOp.ToFloat)
                    {
                        il.Emit(OpCodes.Call, _isa.FromFloats);
                    }

                    void Real()
                    {
                        if (real)
                        {
                            il.Emit(OpCodes.Call, _isa.ToFloats);
                        }
                    }

                    break;
            }
        }

        void Constant(int[] lanes)
        {
            if (Array.TrueForAll(lanes, v => v == lanes[0]))
            {
                il.Emit(OpCodes.Ldc_I4, lanes[0]);
                il.Emit(OpCodes.Call, _isa.Broadcast);
                return;
            }

            foreach (int lane in lanes)
            {
                il.Emit(OpCodes.Ldc_I4, lane);
            }

            il.Emit(OpCodes.Call, _isa.Create);
        }
    }

    // ---- The machine's vectors: each operation the method the JIT makes one instruction of.

    private abstract class Isa
    {
        public abstract int Width { get; }

        public abstract Type Vector { get; }

        public required MethodInfo Store, Broadcast, Create, ToBytes, FromBytes, Shuffle, ToFloats, FromFloats, LeastUnsigned, Lookup;

        public required MethodInfo ShiftLeft, ShiftRight, ShiftRightSigned, ShiftLeftEach, ShiftRightEach, ShiftRightSignedEach;

        public required Dictionary<BlockOp, MethodInfo> Operations;

        public MethodInfo Operation(BlockOp op) => Operations.TryGetValue(op, out var method) ? method : throw new UnsupportedException();

        public MethodInfo Shift(BlockOp op) => op switch { BlockOp.ShiftLeft => ShiftLeft, BlockOp.ShiftRight => ShiftRight, _ => ShiftRightSigned };

        public MethodInfo ShiftEach(BlockOp op) => op switch { BlockOp.ShiftLeft => ShiftLeftEach, BlockOp.ShiftRight => ShiftRightEach, _ => ShiftRightSignedEach };

        // The windows' bytes as a vector of integers; `address` puts a window's address on the stack.
        public abstract void EmitWindows(ILGenerator il, int[] windows, Action<int> address);

        public abstract void EmitBytes(ILGenerator il, int[] bytes);

        protected static void Longs(ILGenerator il, int[] bytes)
        {
            for (int i = 0; i < bytes.Length; i += 8)
            {
                ulong value = 0;
                for (int b = 0; b < 8; b++)
                {
                    value |= (ulong)(byte)bytes[i + b] << (8 * b);
                }

                il.Emit(OpCodes.Ldc_I8, (long)value);
            }
        }
    }

    private delegate Vector256<int> LoadInts256(int* from);

    private delegate Vector128<int> LoadInts128(int* from);

    private delegate void Store256(Vector256<int> value, int* to);

    private delegate void Store128(Vector128<int> value, int* to);

    private delegate Vector256<int> Lookup256(int* table, Vector256<int> index);

    private delegate Vector128<int> Lookup128(int* table, Vector128<int> index);

    private sealed class Isa256 : Isa
    {
        private static readonly MethodInfo Load = ((LoadInts256)Vector256.Load).Method, LoadHalf = ((LoadInts128)Vector128.Load).Method,
            Join = ((Func<Vector128<int>, Vector128<int>, Vector256<int>>)Vector256.Create).Method,
            Both = ((Func<Vector128<int>, Vector256<int>>)Vector256.Create).Method,
            Longs4 = ((Func<ulong, ulong, ulong, ulong, Vector256<ulong>>)Vector256.Create).Method,
            LongsToBytes = ((Func<Vector256<ulong>, Vector256<byte>>)Vector256.AsByte).Method;

        public override int Width => 8;

        public override Type Vector => typeof(Vector256<int>);

        [SetsRequiredMembers]
        public Isa256()
        {
            Store = ((Store256)Vector256.Store).Method;
            Broadcast = ((Func<int, Vector256<int>>)Vector256.Create).Method;
            Create = ((Func<int, int, int, int, int, int, int, int, Vector256<int>>)Vector256.Create).Method;
            ToBytes = ((Func<Vector256<int>, Vector256<byte>>)Vector256.AsByte).Method;
            FromBytes = ((Func<Vector256<byte>, Vector256<int>>)Vector256.AsInt32).Method;
            // Every pick is within its own 128 bits (a window), or past them all: zero.
            Shuffle = Avx2.IsSupported ? ((Func<Vector256<byte>, Vector256<byte>, Vector256<byte>>)Avx2.Shuffle).Method : ((Func<Vector256<byte>, Vector256<byte>, Vector256<byte>>)Vector256.Shuffle).Method;
            ToFloats = ((Func<Vector256<int>, Vector256<float>>)Vector256.AsSingle).Method;
            FromFloats = ((Func<Vector256<float>, Vector256<int>>)Vector256.AsInt32).Method;
            LeastUnsigned = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)Least).Method;
            Lookup = ((Lookup256)Find).Method;
            ShiftLeft = ((Func<Vector256<int>, int, Vector256<int>>)Vector256.ShiftLeft).Method;
            ShiftRight = ((Func<Vector256<int>, int, Vector256<int>>)Vector256.ShiftRightLogical).Method;
            ShiftRightSigned = ((Func<Vector256<int>, int, Vector256<int>>)Vector256.ShiftRightArithmetic).Method;
            ShiftLeftEach = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)Left).Method;
            ShiftRightEach = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)Right).Method;
            ShiftRightSignedEach = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)RightSigned).Method;
            Operations = new()
            {
                [BlockOp.Add] = Ints(Vector256.Add), [BlockOp.Subtract] = Ints(Vector256.Subtract), [BlockOp.Multiply] = Ints(Vector256.Multiply),
                [BlockOp.And] = Ints(Vector256.BitwiseAnd), [BlockOp.Or] = Ints(Vector256.BitwiseOr), [BlockOp.Xor] = Ints(Vector256.Xor),
                [BlockOp.Equal] = Ints(Vector256.Equals), [BlockOp.Less] = Ints(Vector256.LessThan),
                [BlockOp.Select] = ((Func<Vector256<int>, Vector256<int>, Vector256<int>, Vector256<int>>)Vector256.ConditionalSelect).Method,
                [BlockOp.ToFloat] = ((Func<Vector256<int>, Vector256<float>>)Vector256.ConvertToSingle).Method,
                [BlockOp.FloatAdd] = Floats(Vector256.Add), [BlockOp.FloatSubtract] = Floats(Vector256.Subtract), [BlockOp.FloatMultiply] = Floats(Vector256.Multiply),
                [BlockOp.FloatDivide] = Floats(Vector256.Divide), [BlockOp.FloatLess] = Floats(Vector256.LessThan),
            };
        }

        public override void EmitWindows(ILGenerator il, int[] windows, Action<int> address)
        {
            address(windows[0]);
            if (windows[1] == windows[0] + 16)
            {
                il.Emit(OpCodes.Call, Load);
            }
            else if (windows[1] == windows[0])
            {
                il.Emit(OpCodes.Call, LoadHalf);
                il.Emit(OpCodes.Call, Both);
            }
            else
            {
                il.Emit(OpCodes.Call, LoadHalf);
                address(windows[1]);
                il.Emit(OpCodes.Call, LoadHalf);
                il.Emit(OpCodes.Call, Join);
            }
        }

        public override void EmitBytes(ILGenerator il, int[] bytes)
        {
            // Avx2.Shuffle reads each byte's low four bits within its own half, and gives zero for one of 128 or more.
            Longs(il, Avx2.IsSupported ? [.. bytes.Select(b => b == 255 ? 255 : b & 15)] : bytes);
            il.Emit(OpCodes.Call, Longs4);
            il.Emit(OpCodes.Call, LongsToBytes);
        }

        private static MethodInfo Ints(Func<Vector256<int>, Vector256<int>, Vector256<int>> operation) => operation.Method;

        private static MethodInfo Floats(Func<Vector256<float>, Vector256<float>, Vector256<float>> operation) => operation.Method;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Least(Vector256<int> a, Vector256<int> b) => Vector256.Min(a.AsUInt32(), b.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Find(int* table, Vector256<int> index) =>
            Avx2.IsSupported ? Avx2.GatherVector256(table, index, 4)
            : Vector256.Create(Isa128.Find(table, index.GetLower()), Isa128.Find(table, index.GetUpper()));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Left(Vector256<int> a, Vector256<int> by) => Avx2.IsSupported ? Avx2.ShiftLeftLogicalVariable(a, by.AsUInt32())
            : Vector256.Create(Isa128.Left(a.GetLower(), by.GetLower()), Isa128.Left(a.GetUpper(), by.GetUpper()));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Right(Vector256<int> a, Vector256<int> by) => Avx2.IsSupported ? Avx2.ShiftRightLogicalVariable(a, by.AsUInt32())
            : Vector256.Create(Isa128.Right(a.GetLower(), by.GetLower()), Isa128.Right(a.GetUpper(), by.GetUpper()));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> RightSigned(Vector256<int> a, Vector256<int> by) => Avx2.IsSupported ? Avx2.ShiftRightArithmeticVariable(a, by.AsUInt32())
            : Vector256.Create(Isa128.RightSigned(a.GetLower(), by.GetLower()), Isa128.RightSigned(a.GetUpper(), by.GetUpper()));
    }

    private sealed class Isa128 : Isa
    {
        private static readonly MethodInfo Load = ((LoadInts128)Vector128.Load).Method,
            Longs2 = ((Func<ulong, ulong, Vector128<ulong>>)Vector128.Create).Method,
            LongsToBytes = ((Func<Vector128<ulong>, Vector128<byte>>)Vector128.AsByte).Method;

        public override int Width => 4;

        public override Type Vector => typeof(Vector128<int>);

        [SetsRequiredMembers]
        public Isa128()
        {
            Store = ((Store128)Vector128.Store).Method;
            Broadcast = ((Func<int, Vector128<int>>)Vector128.Create).Method;
            Create = ((Func<int, int, int, int, Vector128<int>>)Vector128.Create).Method;
            ToBytes = ((Func<Vector128<int>, Vector128<byte>>)Vector128.AsByte).Method;
            FromBytes = ((Func<Vector128<byte>, Vector128<int>>)Vector128.AsInt32).Method;
            Shuffle = ((Func<Vector128<byte>, Vector128<byte>, Vector128<byte>>)Vector128.Shuffle).Method;
            ToFloats = ((Func<Vector128<int>, Vector128<float>>)Vector128.AsSingle).Method;
            FromFloats = ((Func<Vector128<float>, Vector128<int>>)Vector128.AsInt32).Method;
            LeastUnsigned = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)Least).Method;
            Lookup = ((Lookup128)Find).Method;
            ShiftLeft = ((Func<Vector128<int>, int, Vector128<int>>)Vector128.ShiftLeft).Method;
            ShiftRight = ((Func<Vector128<int>, int, Vector128<int>>)Vector128.ShiftRightLogical).Method;
            ShiftRightSigned = ((Func<Vector128<int>, int, Vector128<int>>)Vector128.ShiftRightArithmetic).Method;
            ShiftLeftEach = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)Left).Method;
            ShiftRightEach = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)Right).Method;
            ShiftRightSignedEach = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)RightSigned).Method;
            Operations = new()
            {
                [BlockOp.Add] = Ints(Vector128.Add), [BlockOp.Subtract] = Ints(Vector128.Subtract), [BlockOp.Multiply] = Ints(Vector128.Multiply),
                [BlockOp.And] = Ints(Vector128.BitwiseAnd), [BlockOp.Or] = Ints(Vector128.BitwiseOr), [BlockOp.Xor] = Ints(Vector128.Xor),
                [BlockOp.Equal] = Ints(Vector128.Equals), [BlockOp.Less] = Ints(Vector128.LessThan),
                [BlockOp.Select] = ((Func<Vector128<int>, Vector128<int>, Vector128<int>, Vector128<int>>)Vector128.ConditionalSelect).Method,
                [BlockOp.ToFloat] = ((Func<Vector128<int>, Vector128<float>>)Vector128.ConvertToSingle).Method,
                [BlockOp.FloatAdd] = Floats(Vector128.Add), [BlockOp.FloatSubtract] = Floats(Vector128.Subtract), [BlockOp.FloatMultiply] = Floats(Vector128.Multiply),
                [BlockOp.FloatDivide] = Floats(Vector128.Divide), [BlockOp.FloatLess] = Floats(Vector128.LessThan),
            };
        }

        public override void EmitWindows(ILGenerator il, int[] windows, Action<int> address)
        {
            address(windows[0]);
            il.Emit(OpCodes.Call, Load);
        }

        public override void EmitBytes(ILGenerator il, int[] bytes)
        {
            Longs(il, bytes);
            il.Emit(OpCodes.Call, Longs2);
            il.Emit(OpCodes.Call, LongsToBytes);
        }

        private static MethodInfo Ints(Func<Vector128<int>, Vector128<int>, Vector128<int>> operation) => operation.Method;

        private static MethodInfo Floats(Func<Vector128<float>, Vector128<float>, Vector128<float>> operation) => operation.Method;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> Least(Vector128<int> a, Vector128<int> b) => Vector128.Min(a.AsUInt32(), b.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> Find(int* table, Vector128<int> index) =>
            Vector128.Create(table[index.GetElement(0)], table[index.GetElement(1)], table[index.GetElement(2)], table[index.GetElement(3)]);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> Left(Vector128<int> a, Vector128<int> by) =>
            Avx2.IsSupported ? Avx2.ShiftLeftLogicalVariable(a, by.AsUInt32())
            : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftLogical(a, by)
            : Vector128.Create(a.GetElement(0) << by.GetElement(0), a.GetElement(1) << by.GetElement(1), a.GetElement(2) << by.GetElement(2), a.GetElement(3) << by.GetElement(3));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> Right(Vector128<int> a, Vector128<int> by) =>
            Avx2.IsSupported ? Avx2.ShiftRightLogicalVariable(a, by.AsUInt32())
            : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftLogical(a, -by)
            : Vector128.Create(a.GetElement(0) >>> by.GetElement(0), a.GetElement(1) >>> by.GetElement(1), a.GetElement(2) >>> by.GetElement(2), a.GetElement(3) >>> by.GetElement(3));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> RightSigned(Vector128<int> a, Vector128<int> by) =>
            Avx2.IsSupported ? Avx2.ShiftRightArithmeticVariable(a, by.AsUInt32())
            : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftArithmetic(a, -by)
            : Vector128.Create(a.GetElement(0) >> by.GetElement(0), a.GetElement(1) >> by.GetElement(1), a.GetElement(2) >> by.GetElement(2), a.GetElement(3) >> by.GetElement(3));
    }
}
