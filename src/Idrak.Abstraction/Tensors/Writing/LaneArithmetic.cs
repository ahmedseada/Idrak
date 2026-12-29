// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction;

// 8 blocks side by side: a lane is a block. The CPU's own instructions where it has them and the settings allow them, else
// the same operations through portable vectors, whatever width the machine's are.
internal readonly struct LaneReal<TPath>(Vector256<float> vector) : IWriterReal<LaneReal<TPath>, LaneWhole<TPath>>
    where TPath : struct, ILanePath
{
    public const int Count = 8;

    public readonly Vector256<float> Vector = vector;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> Of(float value) => new(Vector256.Create(value));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> operator +(LaneReal<TPath> a, LaneReal<TPath> b) => new(a.Vector + b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> operator -(LaneReal<TPath> a, LaneReal<TPath> b) => new(a.Vector - b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> operator *(LaneReal<TPath> a, LaneReal<TPath> b) => new(a.Vector * b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> operator /(LaneReal<TPath> a, LaneReal<TPath> b) => new(a.Vector / b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator <(LaneReal<TPath> a, LaneReal<TPath> b) => new(Vector256.LessThan(a.Vector, b.Vector).AsInt32());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator >(LaneReal<TPath> a, LaneReal<TPath> b) => new(Vector256.GreaterThan(a.Vector, b.Vector).AsInt32());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> Min(LaneReal<TPath> a, LaneReal<TPath> b) => new(TPath.Native && Avx.IsSupported ? Avx.Min(a.Vector, b.Vector)
        : Vector256.ConditionalSelect(Vector256.LessThan(a.Vector, b.Vector), a.Vector, b.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> Max(LaneReal<TPath> a, LaneReal<TPath> b) => new(TPath.Native && Avx.IsSupported ? Avx.Max(a.Vector, b.Vector)
        : Vector256.ConditionalSelect(Vector256.GreaterThan(a.Vector, b.Vector), a.Vector, b.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> Abs(LaneReal<TPath> a) => new(Vector256.Abs(a.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> IsZero(LaneReal<TPath> a) => new(Vector256.Equals(a.Vector, Vector256<float>.Zero).AsInt32());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> Round(LaneReal<TPath> a) => new(Vector256.Round(a.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> ToWhole(LaneReal<TPath> a) => new(TPath.Native && Avx.IsSupported ? Avx.ConvertToVector256Int32(a.Vector)
        : Vector256.ConvertToInt32(Vector256.Round(a.Vector)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> Bits(LaneReal<TPath> a) => new(a.Vector.AsInt32());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> Pick(LaneWhole<TPath> mask, LaneReal<TPath> a, LaneReal<TPath> b) => new(TPath.Native && Avx.IsSupported
        ? Avx.BlendVariable(b.Vector, a.Vector, mask.Vector.AsSingle())
        : Vector256.ConditionalSelect(mask.Vector.AsSingle(), a.Vector, b.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe LaneReal<TPath> At(WriterTable table, LaneWhole<TPath> index, int from = 0) => new(TPath.Native && Avx2.IsSupported
        ? Avx2.GatherVector256(table.Reals + from, index.Vector, sizeof(float))
        : LaneWhole<TPath>.Gathered(table, index.Vector, from).AsSingle());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe LaneReal<TPath> AtEight(WriterTable table, LaneWhole<TPath> index) => TPath.Native && Avx2.IsSupported
        ? new(Avx2.PermuteVar8x32(Vector256.Load(table.Reals), index.Vector))
        : At(table, new(index.Vector & Vector256.Create(7)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe LaneReal<TPath> AtSixteen(WriterTable table, LaneWhole<TPath> index) => TPath.Native && Avx2.IsSupported
        ? new(Avx.BlendVariable(Avx2.PermuteVar8x32(Vector256.Load(table.Reals), index.Vector), Avx2.PermuteVar8x32(Vector256.Load(table.Reals + 8), index.Vector), (index.Vector << 28).AsSingle()))
        : At(table, new(index.Vector & Vector256.Create(15)));
}

internal readonly struct LaneWhole<TPath>(Vector256<int> vector) : IWriterWhole<LaneReal<TPath>, LaneWhole<TPath>>
    where TPath : struct, ILanePath
{
    public readonly Vector256<int> Vector = vector;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> Of(int value) => new(Vector256.Create(value));

    public static LaneWhole<TPath> Always
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => new(Vector256<int>.AllBitsSet);
    }

    public static LaneWhole<TPath> Never
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => new(Vector256<int>.Zero);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator +(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(a.Vector + b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator -(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(a.Vector - b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator *(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(a.Vector * b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator &(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(a.Vector & b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator |(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(a.Vector | b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator ^(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(a.Vector ^ b.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator <<(LaneWhole<TPath> a, int bits) => new(a.Vector << bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator >>(LaneWhole<TPath> a, int bits) => new(a.Vector >>> bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> operator ~(LaneWhole<TPath> mask) => new(~mask.Vector);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> Is(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(Vector256.Equals(a.Vector, b.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> Below(LaneWhole<TPath> a, LaneWhole<TPath> b) => new(Vector256.LessThan(a.Vector, b.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneWhole<TPath> Pick(LaneWhole<TPath> mask, LaneWhole<TPath> a, LaneWhole<TPath> b) => new(TPath.Native && Avx2.IsSupported
        ? Avx2.BlendVariable(b.Vector, a.Vector, mask.Vector)
        : Vector256.ConditionalSelect(mask.Vector, a.Vector, b.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> ToReal(LaneWhole<TPath> a) => new(Vector256.ConvertToSingle(a.Vector));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LaneReal<TPath> AsReal(LaneWhole<TPath> a) => new(a.Vector.AsSingle());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe LaneWhole<TPath> At(WriterTable table, LaneWhole<TPath> index, int from = 0) => new(TPath.Native && Avx2.IsSupported
        ? Avx2.GatherVector256(table.Wholes + from, index.Vector, sizeof(int))
        : Gathered(table, index.Vector, from));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Any(LaneWhole<TPath> mask) => mask.Vector != Vector256<int>.Zero;

    // Eight looks at a table where the machine has no gather.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe Vector256<int> Gathered(WriterTable table, Vector256<int> index, int first)
    {
        int* from = table.Wholes + first;
        return Vector256.Create(from[index[0]], from[index[1]], from[index[2]], from[index[3]], from[index[4]], from[index[5]], from[index[6]], from[index[7]]);
    }
}
