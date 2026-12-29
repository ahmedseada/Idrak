// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction;

// Writes blocks on the CPU, 8 side by side: the values turned so that a lane is a block, the patterns found (BlockSolver), and
// their bits moved to their places. The bytes of a block are the same whichever blocks are beside it.
internal abstract class LaneWriter
{
    /// <summary>Blocks taken at a time.</summary>
    public const int Lanes = 8;

    /// <summary>The writer of a plan with the CPU's own instructions, or with portable vectors alone.</summary>
    public static LaneWriter Of(BlockPlan plan, bool native) => native ? new LaneWriter<NativeLanes>(plan) : new LaneWriter<PortableLanes>(plan);

    /// <summary>Stores whole blocks of the plan's.</summary>
    public abstract void Write(ReadOnlySpan<float> values, ReadOnlySpan<float> weights, in WriterSearch search, Span<byte> destination);
}

internal sealed unsafe class LaneWriter<TPath>(BlockPlan plan) : LaneWriter
    where TPath : struct, ILanePath
{
    private readonly BlockSolver<LaneReal<TPath>, LaneWhole<TPath>> _solver = new(plan);

    // Weights change nothing where every value is stored as the nearest level there is.
    private readonly bool _weighs = plan.IsScaled || plan.Groups.Any(g => g.Codes is not PlainPlan);

    [SkipLocalsInit]
    public override void Write(ReadOnlySpan<float> values, ReadOnlySpan<float> weights, in WriterSearch search, Span<byte> destination)
    {
        int n = plan.Values, bytes = plan.Bytes, blocks = values.Length / n;
        weights = _weighs ? weights : default;
        int reals = BlockWork<LaneReal<TPath>, LaneWhole<TPath>>.Reals(plan, !weights.IsEmpty), facts = BlockWork<LaneReal<TPath>, LaneWhole<TPath>>.FactReals(plan);
        int wholes = BlockWork<LaneReal<TPath>, LaneWhole<TPath>>.Wholes(plan), words = (plan.Words + Lanes - 1) / Lanes * Lanes;
        float[] rented = ArrayPool<float>.Shared.Rent((reals + facts + wholes + words + 1) * Lanes);
        try
        {
            fixed (float* start = rented)
            {
                // A vector starts on a multiple of its size, so none lies across two cache lines.
                byte* at = (byte*)(((nint)start + 31) & ~(nint)31);
                var numbers = new Span<LaneReal<TPath>>(at, reals);
                var groups = new Span<GroupFacts<LaneReal<TPath>>>(at + 32L * reals, plan.Groups.Length);
                var codes = new Span<LaneWhole<TPath>>(at + 32L * (reals + facts), wholes);
                var packed = new Span<LaneWhole<TPath>>(at + 32L * (reals + facts + wholes), words);
                var work = new BlockWork<LaneReal<TPath>, LaneWhole<TPath>>(plan, numbers, groups, codes, !weights.IsEmpty);
                for (int b = 0; b < blocks; b += Lanes)
                {
                    int count = Math.Min(Lanes, blocks - b);
                    Load(values.Slice(b * n, count * n), count, work.X);
                    if (!weights.IsEmpty)
                    {
                        Load(weights.Slice(b * n, count * n), count, work.W);
                    }

                    _solver.Solve(work, search);
                    Pack(work.Codes, packed, count, destination.Slice(b * bytes, count * bytes));
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }

        GC.KeepAlive(plan);                                                    // its tables are read by address
    }

    // Blocks one after another to blocks side by side, the values in the groups' order; lanes with no block are 0.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Load(ReadOnlySpan<float> values, int count, Span<LaneReal<TPath>> x)
    {
        int n = plan.Values, i = 0;
        fixed (float* from = values)
        {
            fixed (LaneReal<TPath>* to = x)
            {
                if (count == Lanes && plan.InOrder && TPath.Native && Avx.IsSupported)
                {
                    for (; i + Lanes <= n; i += Lanes)
                    {
                        Turn(from + i, n, (float*)(to + i));
                    }
                }

                int[] order = plan.Order;
                for (; i < n; i++)
                {
                    float* lanes = (float*)(to + i), value = from + order[i];
                    for (int b = 0; b < Lanes; b++)
                    {
                        lanes[b] = b < count ? value[(nint)b * n] : 0;
                    }
                }
            }
        }
    }

    // The patterns' bits to their places, a word of 8 blocks at a time, then each block's words together.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Pack(ReadOnlySpan<LaneWhole<TPath>> codes, Span<LaneWhole<TPath>> packed, int count, Span<byte> destination)
    {
        var moves = plan.Moves;
        int[] ends = plan.WordMoves;
        for (int word = 0, next = 0; word < plan.Words; word++)
        {
            var bits = Vector256<int>.Zero;
            for (; next < ends[word + 1]; next++)
            {
                ref readonly var move = ref moves[next];
                var code = codes[move.Row].Vector;
                bits |= (move.Mask == -1 ? code : (code >>> move.From) & Vector256.Create(move.Mask)) << move.To;
            }

            packed[word] = new(bits);
        }

        int bytes = plan.Bytes, first = 0;
        fixed (LaneWhole<TPath>* lanes = packed)
        {
            fixed (byte* to = destination)
            {
                int* from = (int*)lanes;
                if (count == Lanes && TPath.Native && Avx.IsSupported)
                {
                    float* turned = stackalloc float[Lanes * Lanes];
                    for (; 4 * first + 32 <= bytes; first += Lanes)
                    {
                        Turn((float*)(from + first * Lanes), Lanes, turned);
                        for (int b = 0; b < Lanes; b++)
                        {
                            Vector256.Load(turned + b * Lanes).Store((float*)(to + (nint)b * bytes + 4 * first));
                        }
                    }
                }

                for (int word = first; word < plan.Words; word++)
                {
                    int left = Math.Min(4, bytes - 4 * word);
                    for (int b = 0; b < count; b++)
                    {
                        byte* at = to + (nint)b * bytes + 4 * word;
                        int bits = from[word * Lanes + b];
                        if (left == 4)
                        {
                            BinaryPrimitives.WriteInt32LittleEndian(new Span<byte>(at, 4), bits);
                            continue;
                        }

                        for (int k = 0; k < left; k++)
                        {
                            at[k] = (byte)(bits >> (8 * k));
                        }
                    }
                }
            }
        }
    }

    // 8 rows of 8 numbers, `apart` from each other, to 8 columns.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Turn(float* from, nint apart, float* to)
    {
        Vector256<float> a0 = Vector256.Load(from), a1 = Vector256.Load(from + apart), a2 = Vector256.Load(from + 2 * apart), a3 = Vector256.Load(from + 3 * apart);
        Vector256<float> a4 = Vector256.Load(from + 4 * apart), a5 = Vector256.Load(from + 5 * apart), a6 = Vector256.Load(from + 6 * apart), a7 = Vector256.Load(from + 7 * apart);
        Vector256<float> b0 = Avx.UnpackLow(a0, a1), b1 = Avx.UnpackHigh(a0, a1), b2 = Avx.UnpackLow(a2, a3), b3 = Avx.UnpackHigh(a2, a3);
        Vector256<float> b4 = Avx.UnpackLow(a4, a5), b5 = Avx.UnpackHigh(a4, a5), b6 = Avx.UnpackLow(a6, a7), b7 = Avx.UnpackHigh(a6, a7);
        Vector256<float> c0 = Avx.Shuffle(b0, b2, 0x44), c1 = Avx.Shuffle(b0, b2, 0xEE), c2 = Avx.Shuffle(b1, b3, 0x44), c3 = Avx.Shuffle(b1, b3, 0xEE);
        Vector256<float> c4 = Avx.Shuffle(b4, b6, 0x44), c5 = Avx.Shuffle(b4, b6, 0xEE), c6 = Avx.Shuffle(b5, b7, 0x44), c7 = Avx.Shuffle(b5, b7, 0xEE);
        Avx.Permute2x128(c0, c4, 0x20).Store(to);
        Avx.Permute2x128(c1, c5, 0x20).Store(to + 8);
        Avx.Permute2x128(c2, c6, 0x20).Store(to + 16);
        Avx.Permute2x128(c3, c7, 0x20).Store(to + 24);
        Avx.Permute2x128(c0, c4, 0x31).Store(to + 32);
        Avx.Permute2x128(c1, c5, 0x31).Store(to + 40);
        Avx.Permute2x128(c2, c6, 0x31).Store(to + 48);
        Avx.Permute2x128(c3, c7, 0x31).Store(to + 56);
    }
}
