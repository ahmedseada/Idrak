// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Models.Abstractions;

/// <summary>The shapes a scale convention lays out (<see cref="SafeTensorScaleConvention.Layout"/>): the weight's, its scale's and its zero point's, as the header gives them.</summary>
/// <param name="Weight">The weight's shape.</param>
/// <param name="Scale">The scale's shape.</param>
/// <param name="ZeroPoint">The zero point's shape, or null when there is none.</param>
/// <param name="ConfiguredBlock">config.json's <c>quantization_config.weight_block_size</c> ([rows, columns]), or null.</param>
public sealed record SafeTensorScaleShapes(IReadOnlyList<int> Weight, IReadOnlyList<int> Scale, IReadOnlyList<int>? ZeroPoint, IReadOnlyList<int>? ConfiguredBlock);

/// <summary>Which scale each value of a weight takes.</summary>
/// <param name="Blocks">Over each [rows, columns] matrix (the weight's last two dimensions; a vector is one row).</param>
/// <param name="ScalesPerMatrix">For a stacked weight ([..., rows, columns]) with scales of its own for each matrix, how many each has, one matrix's after another's; 0 when every matrix takes the same.</param>
public readonly record struct SafeTensorScaleLayout(StoredScales Blocks, int ScalesPerMatrix = 0);

/// <summary>
/// How a checkpoint names and lays out the scales of its quantized weights: the tensors beside a weight that hold its scale
/// and zero point, and which scale each value takes. A weight's values are (stored − zero point) · scale, in float32.
/// </summary>
public sealed class SafeTensorScaleConvention : IKind
{
    /// <inheritdoc />
    public required string Name { get; init; }

    /// <inheritdoc />
    public required string Summary { get; init; }

    /// <summary>The name of the scale of the weight it is given, or null when the convention has none for such a name.</summary>
    public required Func<string, string?> ScaleName { get; init; }

    /// <summary>The name of the zero point of the weight it is given (or null); null for a convention without zero points. A checkpoint that stores none there has none.</summary>
    public Func<string, string?>? ZeroPointName { get; init; }

    /// <summary>
    /// Which scale each value takes, or null from it for shapes the convention does not have (the checkpoint is refused,
    /// naming them). When it is null itself, the library's layout: one scale for the tensor, one per row, or one per block
    /// of rows and columns (per matrix of a stacked weight), the block <c>weight_block_size</c> when it fits, else the
    /// smallest power of two the scale's shape gives, else rows / scale rows when they divide.
    /// </summary>
    public Func<SafeTensorScaleShapes, SafeTensorScaleLayout?>? Layout { get; init; }

    /// <summary>Whether the stored scale divides instead (value = (stored − zero point) / scale). Default: false.</summary>
    public bool Reciprocal { get; init; }

    /// <summary>
    /// The endings of names that hold scales of activations or cached keys and values in such a checkpoint: not weights,
    /// left out of a quantized checkpoint's tensors. Default: none.
    /// </summary>
    public IReadOnlyList<string> ActivationSuffixes { get; init; } = [];

    /// <inheritdoc />
    public override string ToString() => Name;
}

/// <summary>
/// The scale conventions of quantized safetensors checkpoints, asked in order, the most recently registered first, for the
/// scale of each weight whose type may have one (every type but F32, F16, BF16 and the buffers'). Idrak registers
/// "scale_inv" (<c>{name}_scale_inv</c>: fine-grained FP8) and "scale" (<c>{name}_scale</c>: compressed-tensors, FBGEMM),
/// both with <c>{name}_zero_point</c>; add others with <see cref="Register"/>. Integer weights are written with the "scale"
/// convention, one scale per row (<see cref="SafeTensorsWriter"/>).
/// </summary>
public static class SafeTensorScales
{
    /// <summary>The convention integer weights are written with: "scale".</summary>
    public const string Written = "scale";

    private static readonly string[] Activations = [".input_scale", ".input_zero_point", ".output_scale", ".k_scale", ".v_scale"];

    private static readonly KindTable<SafeTensorScaleConvention> Table = new(nameof(SafeTensorScales), "Scale convention", "add it with SafeTensorScales.Register",
        comparer: StringComparer.OrdinalIgnoreCase, newestFirst: true, unguarded: "a convention decides which scale a value takes: another cannot stand in for it");

    static SafeTensorScales()
    {
        // The newest is asked first: scale_inv before scale.
        Table.RegisterDefault(BuiltIn(Written, "{name}_scale and {name}_zero_point beside the weight (compressed-tensors, FBGEMM)", "_scale"));
        Table.RegisterDefault(BuiltIn("scale_inv", "{name}_scale_inv and {name}_zero_point beside the weight (fine-grained FP8)", "_scale_inv"));
    }

    private static SafeTensorScaleConvention BuiltIn(string name, string summary, string suffix) => new()
    {
        Name = name, Summary = summary, ScaleName = weight => weight + suffix, ZeroPointName = static weight => weight + "_zero_point", ActivationSuffixes = Activations,
    };

    /// <summary>Registers <paramref name="convention"/> under its name, asked before those registered already (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(SafeTensorScaleConvention convention)
    {
        ArgumentNullException.ThrowIfNull(convention);
        Table.Register(convention, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's convention <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they are asked.</summary>
    public static IReadOnlyList<string> Names => Table.Names;

    /// <summary>The registered conventions, in the order they are asked.</summary>
    public static IReadOnlyList<SafeTensorScaleConvention> All => Table.Kinds;

    /// <summary>The convention registered as <paramref name="name"/>, or null.</summary>
    public static SafeTensorScaleConvention? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The convention registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names it and the registered ones.</exception>
    public static SafeTensorScaleConvention Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's convention <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static SafeTensorScaleConvention? Default(string name) => Table.Default(name);

    /// <summary>Who registered the convention <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered convention as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();
}
