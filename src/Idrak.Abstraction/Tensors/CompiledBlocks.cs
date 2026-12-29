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
/// A <see cref="BlockProgram"/>'s decoding as a CPU's vector code: <paramref name="groups"/> groups of whole blocks from
/// <paramref name="source"/> widened into <paramref name="destination"/>. Written by <see cref="CompiledBlocks.ToCSharp"/>.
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
    /// The decoders of <paramref name="programs"/> (each with a name for its comment) as a C# file: a static class
    /// <paramref name="className"/> in <paramref name="namespaceName"/> whose <c>Register()</c> makes the library use them,
    /// with code for vectors of 8 values and of 4, so the file serves every CPU. A program an application changes gives
    /// another signature: its old code is no longer used, and the file is written again.
    /// </summary>
    /// <exception cref="NotSupportedException">A program that has no vector code: an encoder, or one whose addresses are read from the data.</exception>
    public static string ToCSharp(string namespaceName, string className, IEnumerable<(string Name, BlockProgram Program)> programs) =>
        BlockSource.Write(namespaceName, className, programs);

    /// <summary>Table entries at the lanes of <paramref name="index"/> (generated code calls it).</summary>
    [EditorBrowsable(EditorBrowsableState.Never)]
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe Vector128<int> Find(int* table, Vector128<int> index) =>
        Vector128.Create(table[index.GetElement(0)], table[index.GetElement(1)], table[index.GetElement(2)], table[index.GetElement(3)]);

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
    private readonly int _values, _bytes, _blockValues, _blockBytes;

    /// <summary>The program's vector code: the one shipped for it, else made here where the runtime can; null when there is neither.</summary>
    public static BlockRunner? TryCreate(BlockProgram program) => TryCreate(program, CompiledBlocks.Width, shipped: true, generated: true);

    /// <summary><see cref="TryCreate(BlockProgram)"/> for a vector width and the kinds of code to look for (tests).</summary>
    public static BlockRunner? TryCreate(BlockProgram program, int width, bool shipped, bool generated)
    {
        if (width == 0 || program.Encodes || program.Lanes != 1)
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
        _parts = parts;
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
