// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models.Abstractions;

/// <summary>
/// A tensor store that hands out a weight's stored bytes, so the weight is kept in its file's format in
/// memory (<see cref="Abstraction.Generation.StoredWeight"/>) instead of expanded to float32 at load: a GGUF file's block
/// formats (q4_k, iq2_xxs, mxfp4, ...), a safetensors checkpoint's F8 and I8 weights with their scales. A store that is not
/// one is read as float32 values.
/// </summary>
public interface IStoredWeightStore : Abstraction.Formats.ITensorStore
{
    /// <summary>
    /// The registered element type (<see cref="ElementTypes"/>) the 2-D tensor <paramref name="name"/>'s rows are stored in,
    /// whole rows of it one after another (a block format's blocks along the last dimension), when its stored bytes, with
    /// <see cref="ScalingOf"/>, give exactly the values <see cref="Abstraction.Formats.ITensorStore.Read"/> gives; null
    /// otherwise (a float tensor, a tensor whose values the store changes on reading in another way).
    /// </summary>
    ElementType? StoredTypeOf(string name);

    /// <summary>
    /// Copies the stored bytes of the 2-D tensor <paramref name="name"/> [rows, columns] into <paramref name="destination"/>
    /// (<see cref="ElementType.ByteCount"/> of its values, rows in the order <see cref="Abstraction.Formats.ITensorStore.Read"/>
    /// gives them); false, having written nothing, when it cannot.
    /// </summary>
    bool ReadStored(string name, Span<byte> destination);

    /// <summary>
    /// Copies the stored bytes of rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of the
    /// 2-D tensor <paramref name="name"/> into <paramref name="destination"/>, as <see cref="ReadStored"/> orders them, so a
    /// large weight goes to a device, or to another file, a piece at a time. False, having written nothing, when the store
    /// cannot read part of a tensor (the default): the caller reads it whole.
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="first">The first row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">Exactly the rows' bytes.</param>
    bool ReadStoredRows(string name, int first, int count, Span<byte> destination) => false;

    /// <summary>The scales the tensor <paramref name="name"/> is stored with, or null when it has none (the default).</summary>
    Abstraction.Formats.StoredScaling? ScalingOf(string name) => null;

    /// <summary>
    /// What <see cref="StoredTypeOf"/> says of a matrix, for rows taken out of a tensor of any number of dimensions (the rows of its
    /// last one): the type whose whole rows <see cref="ReadStoredValues"/> copies and <see cref="SliceScalingOf"/> scales. Null for
    /// what the store reads as float32 values only; the default answers for a matrix with no scales.
    /// </summary>
    ElementType? SlicedTypeOf(string name) => ShapeOf(name).Length == 2 && StoredTypeOf(name) is { } type && ScalingOf(name) is null ? type : null;

    /// <summary>
    /// The type the tensor <paramref name="name"/>'s values are stored in block after block in row-major order, wherever its rows
    /// end, with no scales: what <see cref="ReadStoredValues"/> copies of a table whose blocks hold values of several rows. Null
    /// for one read as float32 values only; the default knows whole rows (<see cref="SlicedTypeOf"/>).
    /// </summary>
    ElementType? BlockTypeOf(string name) => ScalingOf(name) is null ? SlicedTypeOf(name) : null;

    /// <summary>
    /// Copies the stored bytes of the tensor <paramref name="name"/>'s values from index <paramref name="first"/> (counted
    /// row-major) into <paramref name="destination"/>: whole rows of its last dimension in the type <see cref="SlicedTypeOf"/>
    /// gives, or whole blocks in the type <see cref="BlockTypeOf"/> gives. False, having written nothing, when the store cannot; the default reads a matrix's rows
    /// (<see cref="ReadStoredRows"/>).
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="first">The index of the first value.</param>
    /// <param name="destination">Exactly the rows' bytes.</param>
    bool ReadStoredValues(string name, long first, Span<byte> destination) =>
        SlicedTypeOf(name) is { } type && ShapeOf(name) is [_, > 0 and var columns] && first % columns == 0
        && type.ByteCount(columns) is var rowBytes && destination.Length % rowBytes == 0
        && ReadStoredRows(name, checked((int)(first / columns)), (int)(destination.Length / rowBytes), destination);

    /// <summary>The scales of the rows <paramref name="slice"/> takes from its stored tensor, laid out for them as a matrix; null when the tensor has none (the default).</summary>
    Abstraction.Formats.StoredScaling? SliceScalingOf(TensorSlice slice) => null;
}
