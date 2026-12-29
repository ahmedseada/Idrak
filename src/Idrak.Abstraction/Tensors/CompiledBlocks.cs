// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Collections.Concurrent;
using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction;

/// <summary>
/// A <see cref="BlockProgram"/> as a CPU's vector code: <paramref name="groups"/> groups of whole blocks from
/// <paramref name="source"/> widened into <paramref name="destination"/>, or an encoder's values stored as its blocks' words
/// (a block a lane on both sides). Written by <see cref="CompiledBlocks.ToCSharp"/>.
/// </summary>
/// <param name="source">The stored blocks.</param>
/// <param name="destination">The values.</param>
/// <param name="groups">Groups of blocks: as many as fill whole vectors.</param>
/// <param name="tables">The program's tables, in its order.</param>
public unsafe delegate void BlockKernel(byte* source, float* destination, nint groups, int** tables);

/// <summary>
/// Vector code that is part of a program rather than made at run time. Where .NET can generate code, a
/// <see cref="BlockProgram"/> becomes the machine's own vector code by itself; an application compiled ahead of time cannot,
/// so it writes its types' decoders as C# once (<see cref="ToCSharp"/>), compiles them in and calls their
/// <c>Register</c>. The library's own types ship theirs. Code is found by the program's <see cref="BlockProgram.Signature"/>
/// and the vector width of the machine, never by a type's name, so code of another program is never run.
/// </summary>
public static class CompiledBlocks
{
    private static readonly ConcurrentDictionary<(string Signature, int Width), BlockKernel[]> Shipped = new();

    static CompiledBlocks() => ElementDecoders.Register();                 // the built-in types' (ElementDecoders.g.cs)

    /// <summary>The values a vector of this machine holds in decoding: 8 with AVX2, else 4; 0 without vectors.</summary>
    public static int Width => !BitConverter.IsLittleEndian ? 0 : Avx2.IsSupported ? 8 : Vector128.IsHardwareAccelerated ? 4 : 0;

    /// <summary>Registers the decoder of the program signed <paramref name="signature"/> for vectors of <paramref name="width"/> values: its parts, each giving some of a group's vectors.</summary>
    public static void Register(string signature, int width, params BlockKernel[] parts)
    {
        ArgumentException.ThrowIfNullOrEmpty(signature);
        ArgumentNullException.ThrowIfNull(parts);
        if (width is not (4 or 8) || parts.Length == 0)
        {
            throw new ArgumentException($"A decoder is one part or more for vectors of 4 or 8 values, not {parts.Length} for {width}.", nameof(width));
        }

        Shipped[(signature, width)] = parts;
    }

    internal static BlockKernel[]? Find(BlockProgram program, int width) => Shipped.GetValueOrDefault((program.Signature, width));

    /// <summary>
    /// The decoders and encoders in <paramref name="programs"/> (each with a name for its comment) as a C# file: a static class
    /// <paramref name="className"/> in <paramref name="namespaceName"/> whose <c>Register()</c> makes the library use them,
    /// with code for vectors of 8 values and of 4, so the file serves every CPU. A program an application changes gives
    /// another signature: its old code is no longer used, and the file is written again.
    /// </summary>
    /// <exception cref="NotSupportedException">A program that has no vector code: one whose addresses are read from the data.</exception>
    public static string ToCSharp(string namespaceName, string className, IEnumerable<(string Name, BlockProgram Program)> programs) =>
        BlockSource.Write(namespaceName, className, programs);

    /// <summary>Table entries at the lanes of <paramref name="index"/> (generated code calls it).</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe Vector128<int> Find(int* table, Vector128<int> index) =>
        Vector128.Create(table[index.GetElement(0)], table[index.GetElement(1)], table[index.GetElement(2)], table[index.GetElement(3)]);

    /// <summary>Each lane's nearest integer, an even one where two are as near (generated code calls it).</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Nearest(Vector128<float> a) =>
        Sse2.IsSupported ? Sse2.ConvertToVector128Int32(a)
        : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ConvertToInt32RoundToEven(a)
        : Vector128.ConvertToInt32(Vector128.Round(a));

    /// <summary>Each lane shifted left by its own count (generated code calls it).</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> ShiftLeft(Vector128<int> a, Vector128<int> by) =>
        Avx2.IsSupported ? Avx2.ShiftLeftLogicalVariable(a, by.AsUInt32())
        : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftLogical(a, by)
        : Vector128.Create(a.GetElement(0) << by.GetElement(0), a.GetElement(1) << by.GetElement(1), a.GetElement(2) << by.GetElement(2), a.GetElement(3) << by.GetElement(3));

    /// <summary>Each lane shifted right by its own count, zeros coming in (generated code calls it).</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> ShiftRight(Vector128<int> a, Vector128<int> by) =>
        Avx2.IsSupported ? Avx2.ShiftRightLogicalVariable(a, by.AsUInt32())
        : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftLogical(a, -by)
        : Vector128.Create(a.GetElement(0) >>> by.GetElement(0), a.GetElement(1) >>> by.GetElement(1), a.GetElement(2) >>> by.GetElement(2), a.GetElement(3) >>> by.GetElement(3));

    /// <summary>Each lane shifted right by its own count, its sign coming in (generated code calls it).</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> ShiftRightSigned(Vector128<int> a, Vector128<int> by) =>
        Avx2.IsSupported ? Avx2.ShiftRightArithmeticVariable(a, by.AsUInt32())
        : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftArithmetic(a, -by)
        : Vector128.Create(a.GetElement(0) >> by.GetElement(0), a.GetElement(1) >> by.GetElement(1), a.GetElement(2) >> by.GetElement(2), a.GetElement(3) >> by.GetElement(3));
}

// A program's vector code, shipped or made here, run over any number of blocks.
internal sealed unsafe class BlockRunner
{
    private const int ValuesAtOnce = 2048;                                 // floats every part writes before the first runs again: well inside L1

    private readonly BlockKernel[] _parts;
    private readonly int[][] _tables;                                      // pinned
    private readonly nint[] _addresses;                                    // of the tables; pinned
    private readonly int _values, _bytes, _blockValues, _blockBytes, _width;

    /// <summary>The program's vector code: the one shipped for it, else made here where the runtime can; null when there is neither.</summary>
    public static BlockRunner? TryCreate(BlockProgram program) => TryCreate(program, CompiledBlocks.Width, shipped: true, generated: true);

    /// <summary><see cref="TryCreate(BlockProgram)"/> for a vector width and the kinds of code to look for (tests).</summary>
    public static BlockRunner? TryCreate(BlockProgram program, int width, bool shipped, bool generated)
    {
        if (width == 0 || program.Lanes != 1 && !program.Encodes)
        {
            return null;
        }

        var parts = shipped ? CompiledBlocks.Find(program, width) : null;
        if (parts is null && generated && RuntimeFeature.IsDynamicCodeSupported && RuntimeFeature.IsDynamicCodeCompiled && BlockCode.TryCreate(program, width) is { } code)
        {
            parts = BlockCompiler.Compile(code);
        }

        return parts is null ? null : new BlockRunner(program, width, parts);
    }

    private BlockRunner(BlockProgram program, int width, BlockKernel[] parts)
    {
        (_parts, _width) = (parts, width);
        (_values, _bytes) = BlockCode.Group(program, width);
        (_blockValues, _blockBytes) = (program.BlockValues, program.BlockBytes);
        _tables = new int[program.Tables.Count][];
        _addresses = GC.AllocateArray<nint>(Math.Max(1, _tables.Length), pinned: true);
        for (int t = 0; t < _tables.Length; t++)
        {
            var words = program.Tables[t].Words;
            _tables[t] = GC.AllocateUninitializedArray<int>(words.Length, pinned: true);
            words.CopyTo(_tables[t]);
            _addresses[t] = (nint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_tables[t]));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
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
                int stored = left / _blockValues * _blockBytes;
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

    /// <summary>An encoder's whole blocks of <paramref name="source"/> stored into <paramref name="destination"/>, a block a lane.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Encode(ReadOnlySpan<float> source, Span<byte> destination)
    {
        int width = _width, words = _values / width, blocks = source.Length / _blockValues, whole = blocks / width;
        destination = destination[..checked(blocks * _blockBytes)];        // nothing past the blocks is written
        int groups = Math.Clamp(ValuesAtOnce / (_blockValues * width), 1, Math.Max(1, (blocks + width - 1) / width));
        float[] values = ArrayPool<float>.Shared.Rent(groups * _blockValues * width), stored = ArrayPool<float>.Shared.Rent(groups * _values);
        try
        {
            fixed (float* s = source, v = values, d = stored)
            {
                for (int first = 0; first * width < blocks; first += groups)
                {
                    int some = Math.Min(groups, whole - first), last = blocks - (first + groups) * width;
                    bool padded = last < 0 && some < groups && blocks > whole * width;
                    byte* from = (byte*)v;
                    if (_blockValues == 1 && !padded)
                    {
                        from = (byte*)(s + first * width);                 // a value a block: side by side as they are
                    }
                    else
                    {
                        for (int g = 0; g < some; g++)
                        {
                            int at = (first + g) * width * _blockValues;
                            Devices.Cpu.CpuBackend.TransposeRows(source.Slice(at, width * _blockValues), _blockValues, values.AsSpan(g * width * _blockValues, width * _blockValues), width, width, _blockValues);
                        }

                        if (padded)
                        {
                            var rest = source[(whole * width * _blockValues)..];
                            var lanes = values.AsSpan(some * width * _blockValues, width * _blockValues);
                            lanes.Clear();
                            for (int i = 0; i < rest.Length; i++)
                            {
                                lanes[i % _blockValues * width + i / _blockValues] = rest[i];
                            }
                        }
                    }

                    int run = some + (padded ? 1 : 0);
                    Run(from, d, run);
                    for (int g = 0; g < run; g++)
                    {
                        int start = (first + g) * width;
                        Store((int*)(d + g * _values), words, Math.Min(width, blocks - start), destination[(start * _blockBytes)..]);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(values);
            ArrayPool<float>.Shared.Return(stored);
        }

        GC.KeepAlive(this);
    }

    // The words of `count` blocks, given word by word with the blocks side by side, written block after block.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Store(int* lanes, int words, int count, Span<byte> destination)
    {
        int width = _width, bytes = _blockBytes;
        if (count == width && bytes % 4 == 0 && words >= 4)
        {
            StoreWords(lanes, words, width, destination);
            return;
        }

        if (count == width && bytes is 1 or 2 && destination.Length >= 16)
        {
            var low = Vector128.Load(lanes).AsUInt32();
            var halves = Vector128.Narrow(low, width == 8 ? Vector128.Load(lanes + 4).AsUInt32() : low);
            ulong given = (bytes == 2 ? halves.AsUInt64() : Vector128.Narrow(halves, halves).AsUInt64()).ToScalar();
            ref byte to = ref MemoryMarshal.GetReference(destination);
            if (bytes == 2 && width == 8)
            {
                halves.AsByte().StoreUnsafe(ref to);
            }
            else if (bytes == 2 || width == 8)
            {
                Unsafe.WriteUnaligned(ref to, given);
            }
            else
            {
                Unsafe.WriteUnaligned(ref to, (uint)given);
            }

            return;
        }

        // A word past its block's end is written over by the next block's, and never leaves the last one.
        for (int b = 0; b < count; b++)
        {
            for (int w = 0; w < words; w++)
            {
                int at = b * bytes + 4 * w, value = lanes[w * width + b];
                if (at + 4 <= destination.Length)
                {
                    Unsafe.WriteUnaligned(ref destination[at], value);
                }
                else
                {
                    for (int i = 0; i < Math.Min(4, bytes - 4 * w); i++)
                    {
                        destination[at + i] = (byte)(value >> (8 * i));
                    }
                }
            }
        }
    }

    private static void StoreWords(int* lanes, int words, int width, Span<byte> destination) =>
        Devices.Cpu.CpuBackend.TransposeRows(new ReadOnlySpan<float>(lanes, words * width), width, MemoryMarshal.Cast<byte, float>(destination[..(words * width * 4)]), words, words, width);

    private void Run(byte* source, float* destination, int groups)
    {
        var tables = (int**)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(_addresses));
        if (_parts.Length == 1)
        {
            _parts[0](source, destination, groups, tables);
            return;
        }

        int atOnce = Math.Max(1, ValuesAtOnce / _values);
        for (int first = 0; first < groups; first += atOnce)
        {
            foreach (var part in _parts)
            {
                part(source + (nint)first * _bytes, destination + (nint)first * _values, Math.Min(atOnce, groups - first), tables);
            }
        }
    }
}
