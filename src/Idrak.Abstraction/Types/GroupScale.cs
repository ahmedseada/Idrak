// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Types;

/// <summary>
/// A row of a per-element type's values (codes of a whole byte or less, int4's two a byte) with a float32 scale for each
/// <see cref="Group"/> values of the row, the row a whole number of groups: one block of the row's values, its scales
/// first (scale i for values [i · Group, (i + 1) · Group)), then each value's code as the element type packs it; a value
/// is its code's number times its group's scale. The form old Idrak weight files' 4-bit layers are read into (signed
/// nibbles with a float32 scale), read and written by the interface's defaults from that description alone. Two of one
/// element type, length and group are equal by their descriptions' value (<see cref="TypeDescription"/>).
/// </summary>
public sealed class GroupScale : IElementType
{
    private static readonly NumberType Float32 = NumberType.Floating(8, 23);

    private GroupScale(IElementType element, int length, int group)
    {
        ArgumentNullException.ThrowIfNull(element);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(group);
        if (length % group != 0)
        {
            throw new ArgumentException($"A row of {length} values is not a whole number of groups of {group}.", nameof(group));
        }

        var e = element.Description;
        if (e is not { Group: 1, CodeOffset: 0, Scales: null or [], Mins: null or [], Sums: null or [], Planes: [{ Offset: 0, Stride: 0, Stream: false, Places: null, Radix: 0 } plane] }
            || plane.Group != e.Values || plane.Bits * e.Values != 8 * e.Bytes)
        {
            throw new ArgumentException($"A group scale is given to a type whose block is its codes packed whole into bytes; {element} is not one.", nameof(element));
        }

        int groups = length / group;
        int codeBytes = checked((int)(((long)length * plane.Bits + 7) / 8));
        Element = element;
        Length = length;
        Group = group;
        Description = e with
        {
            Values = length, Bytes = 4 * groups + codeBytes, Planes = [plane with { Offset = 4 * groups }], Scales = [new BlockScale(Float32, group, 0)],
        };
        Name = $"{element.Name} rows of {length}, a float32 scale per {group}";
    }

    /// <summary>The type whose codes a row holds.</summary>
    public IElementType Element { get; }

    /// <summary>Values a row holds.</summary>
    public int Length { get; }

    /// <summary>Values each scale covers.</summary>
    public int Group { get; }

    /// <inheritdoc />
    public TypeDescription Description { get; }

    /// <inheritdoc />
    public string Name { get; }

    /// <summary>Rows of <paramref name="length"/> values of <paramref name="element"/> with a float32 scale for each <paramref name="group"/>.</summary>
    /// <exception cref="ArgumentException"><paramref name="element"/>'s block is not its codes packed whole into bytes, or the row is not a whole number of groups.</exception>
    public static GroupScale Of(IElementType element, int length, int group) => new(element, length, group);

    /// <summary>Itself for its own rows' length; for another (a whole number of groups), rows of that length with the same groups.</summary>
    /// <param name="length">Values a row holds.</param>
    public IElementType ForRow(int length) => length == Length ? this : new GroupScale(Element, length, Group);

    /// <inheritdoc />
    public override string ToString() => Name;
}
