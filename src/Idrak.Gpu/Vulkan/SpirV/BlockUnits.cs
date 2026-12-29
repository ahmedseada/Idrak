// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using Idrak.Abstraction;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// What a <see cref="BlockProgram"/>'s floats are multiples of, without a kernel: each value is followed as a multiple of a
/// power of two (its unit, an exponent), so a device that flushes subnormals can be given its own operations wherever none
/// can appear.
/// </summary>
internal sealed class BlockUnits : IBlockEmitter<BlockUnits.Value>
{
    /// <summary>The unit of a float that may be any (the smallest subnormal), and of one that is never subnormal.</summary>
    public const int Anything = -149, Normal = -126;

    // Any power of two: the unit of a zero, an infinity or a NaN.
    private const int Any = 1024;

    /// <summary>A value: its unit, and whether it is a product with a scale, for its reader to take as it is.</summary>
    internal readonly record struct Value(int Unit, bool Scaled = false);

    private bool _scaled, _other;

    private BlockUnits()
    {
    }

    /// <summary>
    /// Whether the only operations of a program that could meet a subnormal multiply a value of a known unit by a scale that
    /// may be any float, and no operation reads their products: a scale of at least 2^(-126 - unit) in size then tells that
    /// none of its products is subnormal, and the values can be worked out before it is asked.
    /// </summary>
    public static bool Scales(BlockProgram program)
    {
        var units = new BlockUnits();
        program.EmitValues(units, program.EmitBlock(units));
        return units._scaled && !units._other;
    }

    /// <summary>The exponent of the lowest set bit of a float.</summary>
    public static int Of(float value)
    {
        int bits = BitConverter.SingleToInt32Bits(value) & 0x7FFFFFFF, exponent = bits >> 23, fraction = bits & 0x7FFFFF;
        return bits == 0 || exponent == 255 ? Any
            : exponent == 0 ? Anything + BitOperations.TrailingZeroCount(fraction)
            : exponent - 150 + BitOperations.TrailingZeroCount(fraction | 0x800000);
    }

    /// <summary>The unit of a table's entries.</summary>
    public static int Of(BlockTable table)
    {
        int unit = Any;
        foreach (int word in table.Words)
        {
            unit = Math.Min(unit, Of(BitConverter.Int32BitsToSingle(word)));
        }

        return unit;
    }

    /// <summary>The unit of a conversion's result: an integer's, a half's (2^-24, its smallest subnormal), else anything.</summary>
    public static int Of(BlockOp conversion) => conversion switch { BlockOp.ToFloat => 0, BlockOp.HalfToFloat => -24, _ => Anything };

    /// <summary>The unit of an operation's result from its operands'.</summary>
    public static int Of(BlockOp op, int left, int right) => op switch
    {
        BlockOp.FloatMultiply => Math.Clamp(left + right, Anything, Any),
        BlockOp.FloatAdd or BlockOp.FloatSubtract => Math.Min(left, right),
        _ => Anything,
    };

    /// <summary>Whether neither an operation's operands nor its result can be subnormal.</summary>
    public static bool Plain(BlockOp op, int left, int right) => op switch
    {
        BlockOp.FloatDivide => false,
        BlockOp.FloatLess => Math.Min(left, right) >= Normal,
        _ => Math.Min(Of(op, left, right), Math.Min(left, right)) >= Normal,
    };

    Value IBlockEmitter<Value>.Int(int value) => new(Anything);

    Value IBlockEmitter<Value>.Float(float value) => new(Of(value));

    Value IBlockEmitter<Value>.Index() => new(Anything);

    Value IBlockEmitter<Value>.Load(Value offset, int constant, int bytes, int alignment) => new(Anything);

    Value IBlockEmitter<Value>.Table(int number, BlockTable table, Value index) => new(table.Kind == BlockKind.Float ? Of(table) : Anything);

    Value IBlockEmitter<Value>.Value(int index) => new(Anything);

    Value IBlockEmitter<Value>.Unary(BlockOp op, Value a)
    {
        _other |= a.Scaled;
        return new(Of(op));
    }

    Value IBlockEmitter<Value>.Select(Value condition, Value a, Value b, BlockKind kind)
    {
        _other |= a.Scaled || b.Scaled;
        return new(Math.Min(a.Unit, b.Unit));
    }

    Value IBlockEmitter<Value>.Binary(BlockOp op, Value a, Value b)
    {
        _other |= a.Scaled || b.Scaled;
        if (op is not (BlockOp.FloatLess or BlockOp.FloatAdd or BlockOp.FloatSubtract or BlockOp.FloatMultiply or BlockOp.FloatDivide))
        {
            return new(Anything);
        }

        if (!Plain(op, a.Unit, b.Unit))
        {
            if (op == BlockOp.FloatMultiply && Math.Max(a.Unit, b.Unit) >= Normal)
            {
                _scaled = true;
                return new(Anything, Scaled: true);
            }

            _other = true;
        }

        return new(Of(op, a.Unit, b.Unit));
    }
}
