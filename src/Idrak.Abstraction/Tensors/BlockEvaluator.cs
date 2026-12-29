// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction;

// Runs a BlockProgram on the CPU an instruction at a time over a batch of positions (every position of some blocks), so each
// instruction is a loop of whole vectors and the program is read once a batch. No code is generated at run time: it runs the
// same under ahead-of-time compilation. An instruction's results are 32-bit words in a column of the batch; a column is taken
// again once its last reader ran, so the columns stay within a core's cache.
internal sealed class BlockEvaluator
{
    private const int Batch = 256;                                          // positions a batch at least holds (whole blocks)

    private readonly BlockProgram _program;
    private readonly int[] _column;                                         // each instruction's column
    private readonly int _columns, _positions, _blocks;

    public BlockEvaluator(BlockProgram program)
    {
        _program = program;
        _positions = program.Encodes ? 1 : program.BlockValues / program.Lanes;
        _blocks = Math.Max(1, Batch / _positions);
        var code = program.Instructions;
        var last = new int[code.Length];
        for (int i = 0; i < code.Length; i++)
        {
            last[i] = i;
            foreach (int operand in (ReadOnlySpan<int>)[code[i].A, code[i].B, code[i].C])
            {
                if (operand >= 0)
                {
                    last[operand] = i;
                }
            }
        }

        foreach (int output in program.Outputs)
        {
            last[output] = code.Length;
        }

        _column = new int[code.Length];
        var free = new Stack<int>();
        var ending = new List<int>[code.Length + 1];
        for (int i = 0; i < code.Length; i++)
        {
            _column[i] = free.Count > 0 ? free.Pop() : _columns++;          // never an operand's own: freed after it ran
            (ending[last[i]] ??= []).Add(i);
            foreach (int done in ending[i] ?? [])
            {
                free.Push(_column[done]);
            }
        }
    }

    // Encoding: a position is a block, its values read by Value and its outputs the block's words.
    public void Run(ReadOnlySpan<float> source, Span<byte> destination, int blocks)
    {
        int size = Math.Min(_blocks, Math.Max(1, blocks)), bytes = _program.BlockBytes;
        Span<byte> word = stackalloc byte[4];
        int[] words = ArrayPool<int>.Shared.Rent(size * _columns);
        try
        {
            for (int first = 0; first < blocks; first += _blocks)
            {
                int count = Math.Min(_blocks, blocks - first);
                Compute(default, source.Slice(first * _program.BlockValues, count * _program.BlockValues), words, size, count);
                var outputs = _program.Outputs;
                for (int w = 0; w < outputs.Length; w++)
                {
                    var column = words.AsSpan(_column[outputs[w]] * size, count);
                    int kept = Math.Min(4, bytes - 4 * w);
                    for (int b = 0; b < count; b++)
                    {
                        BinaryPrimitives.WriteInt32LittleEndian(word, column[b]);
                        word[..kept].CopyTo(destination[((first + b) * bytes + 4 * w)..]);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(words);
        }
    }

    public void Run(ReadOnlySpan<byte> source, Span<float> destination, int blocks)
    {
        int size = _positions * Math.Min(_blocks, Math.Max(1, blocks));
        int[] words = ArrayPool<int>.Shared.Rent(size * _columns);
        try
        {
            for (int first = 0; first < blocks; first += _blocks)
            {
                int count = Math.Min(_blocks, blocks - first);
                Batched(source.Slice(first * _program.BlockBytes, count * _program.BlockBytes),
                    destination.Slice(first * _program.BlockValues, count * _program.BlockValues), words, size, count);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(words);
        }
    }

    // Every instruction over `blocks` blocks, each into its column.
    private void Compute(ReadOnlySpan<byte> source, ReadOnlySpan<float> values, int[] words, int size, int blocks)
    {
        var code = _program.Instructions;
        int n = blocks * _positions;
        for (int i = 0; i < code.Length; i++)
        {
            ref readonly var x = ref code[i];
            var y = words.AsSpan(_column[i] * size, n);
            var a = x.A < 0 ? default : words.AsSpan(_column[x.A] * size, n);
            var b = x.B < 0 ? default : words.AsSpan(_column[x.B] * size, n);
            switch (x.Op)
            {
                case BlockOp.Constant:
                    y.Fill(x.Value);
                    break;
                case BlockOp.Index:
                    for (int p = 0; p < _positions; p++)
                    {
                        y[p] = p * _program.Lanes;
                    }

                    for (int q = 1; q < blocks; q++)
                    {
                        y[.._positions].CopyTo(y[(q * _positions)..]);
                    }

                    break;
                case BlockOp.Load:
                    Load(source, a, code[x.B].Value, x.Value, x.PerBlock, y, blocks);
                    break;
                case BlockOp.Value:
                    for (int q = 0, at = code[x.A].Value; q < y.Length; q++, at += _program.BlockValues)
                    {
                        y[q] = BitConverter.SingleToInt32Bits(values[at]);
                    }

                    break;
                case BlockOp.Table:
                    var table = _program.Tables[x.Value].Words;
                    for (int p = 0; p < y.Length; p++)
                    {
                        y[p] = table[a[p]];
                    }

                    break;
                case BlockOp.Add: Binary<AddOp>(a, b, y); break;
                case BlockOp.Subtract: Binary<SubtractOp>(a, b, y); break;
                case BlockOp.Multiply: Binary<MultiplyOp>(a, b, y); break;
                case BlockOp.And: Binary<AndOp>(a, b, y); break;
                case BlockOp.Or: Binary<OrOp>(a, b, y); break;
                case BlockOp.Xor: Binary<XorOp>(a, b, y); break;
                case BlockOp.FloatAdd: Binary<FloatAddOp>(a, b, y); break;
                case BlockOp.FloatSubtract: Binary<FloatSubtractOp>(a, b, y); break;
                case BlockOp.FloatMultiply: Binary<FloatMultiplyOp>(a, b, y); break;
                case BlockOp.FloatDivide: Binary<FloatDivideOp>(a, b, y); break;
                case BlockOp.ShiftLeft or BlockOp.ShiftRight or BlockOp.ShiftRightSigned:
                    if (code[x.B].Op == BlockOp.Constant)
                    {
                        ShiftAll(x.Op, a, code[x.B].Value, y);
                    }
                    else
                    {
                        for (int p = 0; p < y.Length; p++)
                        {
                            y[p] = Fold(x.Op, a[p], b[p]);
                        }
                    }

                    break;
                case BlockOp.ToInt or BlockOp.ToHalf:
                    for (int p = 0; p < y.Length; p++)
                    {
                        y[p] = Fold(x.Op, a[p], 0);
                    }

                    break;
                case BlockOp.Equal or BlockOp.Less or BlockOp.FloatLess:
                    for (int p = 0; p < y.Length; p++)
                    {
                        y[p] = Fold(x.Op, a[p], b[p]);
                    }

                    break;
                case BlockOp.Select:
                    var c = words.AsSpan(_column[x.C] * size, n);
                    for (int p = 0; p < y.Length; p++)
                    {
                        y[p] = a[p] != 0 ? b[p] : c[p];
                    }

                    break;
                case BlockOp.ToFloat:
                    ToFloat(a, y);
                    break;
                case BlockOp.AsFloat or BlockOp.AsInt:
                    a.CopyTo(y);
                    break;
                case BlockOp.HalfToFloat:
                    if (x.PerBlock)
                    {
                        for (int q = 0; q < blocks; q++)
                        {
                            y.Slice(q * _positions, _positions).Fill(Half(a[q * _positions]));
                        }
                    }
                    else
                    {
                        for (int p = 0; p < y.Length; p++)
                        {
                            y[p] = Half(a[p]);
                        }
                    }

                    break;
                default:
                    throw new NotSupportedException($"The CPU does not run {x.Op}.");
            }
        }
    }

    private void Batched(ReadOnlySpan<byte> source, Span<float> destination, int[] words, int size, int blocks)
    {
        Compute(source, default, words, size, blocks);
        int n = blocks * _positions;
        var outputs = _program.Outputs;
        var floats = MemoryMarshal.Cast<float, int>(destination);
        if (outputs.Length == 1)
        {
            words.AsSpan(_column[outputs[0]] * size, n).CopyTo(floats);
            return;
        }

        for (int lane = 0; lane < outputs.Length; lane++)
        {
            var values = words.AsSpan(_column[outputs[lane]] * size, n);
            for (int p = 0; p < values.Length; p++)
            {
                floats[p * outputs.Length + lane] = values[p];
            }
        }
    }

    private static int Half(int bits) => BitConverter.SingleToInt32Bits((float)BitConverter.UInt16BitsToHalf((ushort)bits));

    private void Load(ReadOnlySpan<byte> source, ReadOnlySpan<int> at, int constant, int bytes, bool perBlock, Span<int> y, int blocks)
    {
        for (int q = 0; q < blocks; q++)
        {
            var block = source.Slice(q * _program.BlockBytes, _program.BlockBytes);
            var to = y.Slice(q * _positions, _positions);
            var from = at.Slice(q * _positions, _positions);
            if (perBlock)
            {
                to.Fill(Read(block, from[0] + constant, bytes));
            }
            else if (bytes == 1)
            {
                for (int p = 0; p < to.Length; p++)
                {
                    to[p] = block[from[p] + constant];
                }
            }
            else
            {
                for (int p = 0; p < to.Length; p++)
                {
                    to[p] = Read(block, from[p] + constant, bytes);
                }
            }
        }
    }

    private static int Read(ReadOnlySpan<byte> block, int at, int bytes) => bytes switch
    {
        1 => block[at],
        2 => BinaryPrimitives.ReadUInt16LittleEndian(block[at..]),
        _ => BinaryPrimitives.ReadInt32LittleEndian(block[at..]),
    };

    // An operation's result over 32-bit words (a float's bits, a comparison's 0 or 1): what the builder folds constants with.
    public static int Fold(BlockOp op, int a, int b) => unchecked(op switch
    {
        BlockOp.Add => a + b,
        BlockOp.Subtract => a - b,
        BlockOp.Multiply => a * b,
        BlockOp.And => a & b,
        BlockOp.Or => a | b,
        BlockOp.Xor => a ^ b,
        BlockOp.ShiftLeft => a << b,
        BlockOp.ShiftRight => a >>> b,
        BlockOp.ShiftRightSigned => a >> b,
        BlockOp.Equal => a == b ? 1 : 0,
        BlockOp.Less => a < b ? 1 : 0,
        BlockOp.ToFloat => Bits(a),
        BlockOp.AsFloat or BlockOp.AsInt => a,
        BlockOp.HalfToFloat => Half(a),
        BlockOp.FloatAdd => Bits(Real(a) + Real(b)),
        BlockOp.FloatSubtract => Bits(Real(a) - Real(b)),
        BlockOp.FloatMultiply => Bits(Real(a) * Real(b)),
        BlockOp.FloatDivide => Bits(Real(a) / Real(b)),
        BlockOp.FloatLess => Real(a) < Real(b) ? 1 : 0,
        BlockOp.ToInt => Rounded(MathF.Round(Real(a))),
        BlockOp.ToHalf => BitConverter.HalfToUInt16Bits((Half)Real(a)),
        _ => throw new NotSupportedException($"{op} does not fold."),
    });

    private static float Real(int bits) => BitConverter.Int32BitsToSingle(bits);

    private static int Bits(float value) => BitConverter.SingleToInt32Bits(value);

    private static int Rounded(float x) => float.IsNaN(x) ? 0 : x >= 2147483648f ? int.MaxValue : x <= -2147483648f ? int.MinValue : (int)x;

    private interface IVectorOp
    {
        static abstract Vector<int> Of(Vector<int> a, Vector<int> b);
    }

    private static void Binary<TOp>(ReadOnlySpan<int> a, ReadOnlySpan<int> b, Span<int> y)
        where TOp : struct, IVectorOp
    {
        int i = 0;
        ref int ra = ref MemoryMarshal.GetReference(a), rb = ref MemoryMarshal.GetReference(b), ry = ref MemoryMarshal.GetReference(y);
        for (; i <= y.Length - Vector<int>.Count; i += Vector<int>.Count)
        {
            TOp.Of(Vector.LoadUnsafe(ref ra, (nuint)i), Vector.LoadUnsafe(ref rb, (nuint)i)).StoreUnsafe(ref ry, (nuint)i);
        }

        for (; i < y.Length; i++)
        {
            y[i] = TOp.Of(new Vector<int>(a[i]), new Vector<int>(b[i]))[0];
        }
    }

    private static void ShiftAll(BlockOp op, ReadOnlySpan<int> a, int bits, Span<int> y)
    {
        int i = 0;
        for (; i <= y.Length - Vector<int>.Count; i += Vector<int>.Count)
        {
            var v = new Vector<int>(a[i..]);
            (op switch { BlockOp.ShiftLeft => v << bits, BlockOp.ShiftRight => v >>> bits, _ => v >> bits }).CopyTo(y[i..]);
        }

        for (; i < y.Length; i++)
        {
            y[i] = Fold(op, a[i], bits);
        }
    }

    private static void ToFloat(ReadOnlySpan<int> a, Span<int> y)
    {
        int i = 0;
        for (; i <= y.Length - Vector<int>.Count; i += Vector<int>.Count)
        {
            Vector.AsVectorInt32(Vector.ConvertToSingle(new Vector<int>(a[i..]))).CopyTo(y[i..]);
        }

        for (; i < y.Length; i++)
        {
            y[i] = BitConverter.SingleToInt32Bits(a[i]);
        }
    }

    private readonly struct AddOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => a + b;
    }

    private readonly struct SubtractOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => a - b;
    }

    private readonly struct MultiplyOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => a * b;
    }

    private readonly struct AndOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => a & b;
    }

    private readonly struct OrOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => a | b;
    }

    private readonly struct XorOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => a ^ b;
    }

    private readonly struct FloatAddOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => Vector.AsVectorInt32(Vector.AsVectorSingle(a) + Vector.AsVectorSingle(b));
    }

    private readonly struct FloatSubtractOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => Vector.AsVectorInt32(Vector.AsVectorSingle(a) - Vector.AsVectorSingle(b));
    }

    private readonly struct FloatMultiplyOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => Vector.AsVectorInt32(Vector.AsVectorSingle(a) * Vector.AsVectorSingle(b));
    }

    private readonly struct FloatDivideOp : IVectorOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector<int> Of(Vector<int> a, Vector<int> b) => Vector.AsVectorInt32(Vector.AsVectorSingle(a) / Vector.AsVectorSingle(b));
    }
}
