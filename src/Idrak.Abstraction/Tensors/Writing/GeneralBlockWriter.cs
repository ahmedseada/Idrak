// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;

namespace Idrak.Abstraction;

/// <summary>
/// Stores values in any element type from its decoder alone: it finds once how the type's blocks are made (their scales,
/// offsets, codes and tables, and the bits of each), then for each block searches for the scales, offsets and codes whose values
/// come back nearest to the ones given. The library registers it as <see cref="BlockWriters.Generic"/>, so every type that does
/// not say how it is written is written by it, an app's own types too.
/// </summary>
/// <remarks>
/// <para>
/// A block's bytes are the same with any of the CPU's instructions, on any number of threads and beside any other blocks. Effort
/// 0 makes a first guess, 1 searches, more search finer. A NaN counts as nothing and an infinity as the block's largest value,
/// except in a type with no scale that has patterns of its own for them.
/// </para>
/// <para>
/// A type that needs one step done otherwise gives a writer made with that step as its <see cref="ElementType.Writer"/>:
/// <see cref="IBlockCodes"/> picks the codes for a scale, and this writer keeps doing the rest.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// ElementTypes.Register(new ElementType(ElementTypes.Get("iq2_xs")) { Writer = new GeneralBlockWriter(new MyCodes()) });
/// </code>
/// </example>
public sealed class GeneralBlockWriter : IBlockWriter
{
    // By KeyOf: a type and its copies share what was found and made.
    private static readonly ConditionalWeakTable<object, Lazy<Found>> Structures = [];

    private readonly ConditionalWeakTable<object, Lazy<Made?>> _made = [];
    private readonly IBlockCodes? _codes;

    /// <summary>The general method.</summary>
    /// <param name="name">What <see cref="BlockWriters.Choice"/> calls it once registered.</param>
    /// <param name="summary">One line for listings.</param>
    public GeneralBlockWriter(string name = BlockWriters.Generic, string? summary = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        (Name, Summary) = (name, summary ?? "searches for the scales, offsets and codes that come back nearest, for any type, from its decoder alone");
    }

    /// <summary>The general method with its codes picked otherwise.</summary>
    /// <param name="codes">What picks the codes for values divided by their scale.</param>
    /// <param name="name">Its name; the step's class when null.</param>
    /// <param name="summary">One line for listings.</param>
    public GeneralBlockWriter(IBlockCodes codes, string? name = null, string? summary = null)
        : this(name ?? (codes ?? throw new ArgumentNullException(nameof(codes))).GetType().Name, summary ?? $"the general method with codes picked by {codes.GetType().Name}") => _codes = codes;

    /// <inheritdoc />
    public string Name { get; }

    /// <inheritdoc />
    public string Summary { get; }

    // How a type's blocks are made, or why they cannot be written. A unit is the least whole blocks that take whole bytes.
    private sealed record Found(int Unit, BlockStructure? Structure, string? Refusal);

    // What a writer keeps of a type: tables and levels, and the loops for each kind of instructions.
    private sealed class Made(BlockPlan plan)
    {
        private readonly LaneWriter?[] _lanes = new LaneWriter?[4];
        private readonly ConcurrentDictionary<(WriterSearch Search, int Most), BlockProgram?> _programs = new();

        public BlockPlan Plan => plan;

        // The loops for the plan's blocks, or for one alone of those it takes as one.
        public LaneWriter Lanes(bool native, bool single = false)
        {
            ref var lanes = ref _lanes[(native ? 1 : 0) + (single ? 2 : 0)];
            return Volatile.Read(ref lanes) ?? Interlocked.CompareExchange(ref lanes, LaneWriter.Of(single ? plan.Single! : plan, native), null) ?? lanes;
        }

        public BlockProgram? Program(WriterSearch search, int most) => _programs.GetOrAdd((search, most), static (key, plan) => ProgramWriter.Make(plan, key.Search, key.Most), plan);
    }

    /// <inheritdoc />
    public bool Writes(ElementType type) => Refusal(type) is null;

    /// <inheritdoc />
    public string? Refusal(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        return StructureOf(type).Refusal;
    }

    // What decides how a type is written: the program that reads it, or the type itself where that is code.
    private static object KeyOf(ElementType type) => type.Decoder is { } decoder && decoder.BlockValues == type.BlockSize ? decoder : type;

    private static Found StructureOf(ElementType type)
    {
        object key = KeyOf(type);
        return (Structures.TryGetValue(key, out var found) ? found : Structures.GetValue(key, _ => new Lazy<Found>(() => Find(type)))).Value;
    }

    private static Found Find(ElementType type)
    {
        int unit = type.RowValues(1);
        if (type.ToFloat32 is null)
        {
            return new Found(unit, null, "it has no decoder to work from");
        }

        try
        {
            var structure = BlockStructureFinder.Find(unit, checked((int)type.ByteCount(unit)), type.Decode);
            return BlockPlan.Refusal(structure) is { } why ? new Found(unit, null, why) : new Found(unit, structure, null);
        }
        catch (CannotWriteException refused)
        {
            return new Found(unit, null, refused.Message);
        }
    }

    private Made MadeFor(ElementType type)
    {
        object key = KeyOf(type);
        return (_made.TryGetValue(key, out var made) ? made : Make(key, type)).Value
            ?? throw new NotSupportedException($"The block writer '{Name}' does not write {type.Name}: {StructureOf(type).Refusal}.");
    }

    // Apart from the lookup, so a write makes no closure.
    private Lazy<Made?> Make(object key, ElementType type) =>
        _made.GetValue(key, _ => new Lazy<Made?>(() => StructureOf(type).Structure is { } structure ? new Made(BlockPlan.Of(structure, _codes)) : null));

    /// <inheritdoc />
    /// <remarks>Null for a type it does not write, for one whose program would be longer than <see cref="BlockWriters.ProgramSize"/>, and where a step of its own picks the codes.</remarks>
    public BlockProgram? Program(ElementType type, int effort) => _codes is not null || !Writes(type) ? null : MadeFor(type).Program(WriterSearch.Of(effort), BlockWriters.ProgramSize);

    /// <inheritdoc />
    public void Write(ElementType type, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, int effort, Span<byte> destination)
    {
        ArgumentNullException.ThrowIfNull(type);
        var made = MadeFor(type);
        long bytes = type.ByteCount(values.Length);
        int unit = made.Plan.Single?.Values ?? made.Plan.Values;
        if (values.Length % unit != 0 || destination.Length < bytes || !weights.IsEmpty && weights.Length != values.Length)
        {
            throw new ArgumentException($"{values.Length} values, {weights.Length} weights and {destination.Length} bytes are not whole blocks of {unit} {type.Name} values.", nameof(values));
        }

        Write(made, values, weights, WriterSearch.Of(effort), destination[..(int)bytes]);
    }

    private static unsafe void Write(Made made, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, WriterSearch search, Span<byte> destination)
    {
        var plan = made.Plan;
        bool native = CpuTuning.IntrinsicsAllowed && Avx2.IsSupported;
        var lanes = made.Lanes(native);
        int whole = values.Length / plan.Values * plan.Values, bytes = whole / plan.Values * plan.Bytes;
        if (whole < values.Length)
        {
            // What is left of blocks that are written several as one.
            made.Lanes(native, single: true).Write(values[whole..], weights.IsEmpty ? weights : weights[whole..], search, destination[bytes..]);
        }

        // As many blocks at a time as the lanes take; more cores only for work that is worth it.
        int each = LaneWriter.Lanes * plan.Values, count = (whole + each - 1) / each, grain = Math.Max(1, CpuTuning.ParallelElements / each);
        if (count <= grain || !ComputeResources.AllowParallel)
        {
            lanes.Write(values[..whole], weights.IsEmpty ? weights : weights[..whole], search, destination[..bytes]);
            return;
        }

        fixed (float* from = values, by = weights)
        {
            fixed (byte* to = destination)
            {
                Spread(plan, lanes, (nint)from, (nint)by, search, (nint)to, whole, count, grain);
            }
        }
    }

    // Apart from the rest, so a small write makes no closure.
    private static unsafe void Spread(BlockPlan plan, LaneWriter lanes, nint values, nint weights, WriterSearch search, nint destination, int whole, int count, int grain) =>
        HostParallel.For(count, grain, (first, last) =>
        {
            int each = LaneWriter.Lanes * plan.Values, start = first * each, length = Math.Min(whole, last * each) - start;
            int at = start / plan.Values * plan.Bytes, size = length / plan.Values * plan.Bytes;
            lanes.Write(new((float*)values + start, length), weights == 0 ? default : new((float*)weights + start, length), search, new((byte*)destination + at, size));
        });
}
