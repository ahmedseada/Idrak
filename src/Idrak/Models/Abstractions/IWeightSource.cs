// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models.Abstractions;

/// <summary>
/// Provides weights by name for <c>DecoderSpec.Build</c>, in Idrak's layout (Linear weights [in, out]). The
/// names are listed in <c>DecoderSpec</c>. Implementations read files (for example a pretrained-model package
/// translating another framework's names and layouts) or anything else.
/// </summary>
public interface IWeightSource
{
    /// <summary>The values of the tensor <paramref name="name"/> with <paramref name="shape"/>, or null when the source does not have it.</summary>
    float[]? Read(string name, IReadOnlyList<int> shape);

    /// <summary>
    /// Reads the tensor <paramref name="name"/> (<paramref name="shape"/>) into <paramref name="destination"/>: the values
    /// <see cref="Read"/> gives, written straight into the memory the weight is kept in, so a large one is never held twice.
    /// False, having written nothing, when the source has not the tensor or reads it through <see cref="Read"/> only (the
    /// default): the caller does that.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape.</param>
    /// <param name="destination">As many values as <paramref name="shape"/> has.</param>
    bool ReadInto(string name, IReadOnlyList<int> shape, Span<float> destination) => false;

    /// <summary>
    /// Reads rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of the matrix
    /// <paramref name="name"/> [rows, columns] (<paramref name="shape"/>, as <see cref="Read"/> takes it) into
    /// <paramref name="destination"/>: the values <see cref="Read"/> gives for those rows. So a large matrix (an embedding
    /// table a tied head is packed from) is read a block at a time. False, having written nothing, when the source cannot
    /// (the default, or a source that has not the matrix): the caller reads it whole.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape, [rows, columns].</param>
    /// <param name="first">The first row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">At least <paramref name="count"/> rows of values.</param>
    bool ReadRows(string name, IReadOnlyList<int> shape, int first, int count, Span<float> destination) => false;

    /// <summary>
    /// What reads rows of the matrix <paramref name="name"/> [rows, columns] (<paramref name="shape"/>) for as long as the model
    /// lives, the build over, from any thread (a table read a few rows a token, <c>IRowTable</c>): the function's arguments are
    /// the first row, how many, and where their values go, as <see cref="ReadRows"/>. Null when the source has not the matrix.
    /// The default asks <see cref="ReadRows"/> each time, for a source that stays readable.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape, [rows, columns].</param>
    Func<int, int, Span<float>, bool>? RowReader(string name, IReadOnlyList<int> shape) => (first, count, destination) => ReadRows(name, shape, first, count, destination);

    /// <summary>
    /// Reads columns [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of the matrix
    /// <paramref name="name"/> [rows, columns] (<paramref name="shape"/>) into <paramref name="destination"/>, each column's
    /// values after another ([<paramref name="count"/>, rows]): the values <see cref="Read"/> gives in those columns. What
    /// <see cref="ReadRows"/> is for a matrix a source keeps the other way round (a projection [inputs, outputs] a checkpoint
    /// stores by its outputs): either way a large one is read, changed and put on a device a piece at a time. False, having
    /// written nothing, when the source cannot (the default): the caller asks for rows, or reads it whole.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape, [rows, columns].</param>
    /// <param name="first">The first column.</param>
    /// <param name="count">The columns.</param>
    /// <param name="destination">At least <paramref name="count"/> columns of values.</param>
    bool ReadColumns(string name, IReadOnlyList<int> shape, int first, int count, Span<float> destination) => false;

    /// <summary>
    /// A text that changes whenever the values <see cref="Read"/> gives for <paramref name="name"/> [<paramref name="shape"/>]
    /// may change (where the stored tensor is, its file's size and time of change), for a cache of what is made from them
    /// (packed weights): the tensor counts as used, as a read would make it. Null when the source cannot say (the default,
    /// or a source that has not the tensor), and nothing made from it is cached.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape.</param>
    string? IdentityOf(string name, IReadOnlyList<int> shape) => null;

    /// <summary>
    /// The matrix <paramref name="name"/> [rows, columns] (<paramref name="shape"/>) kept in its file's format on
    /// <paramref name="device"/> (a <see cref="Abstraction.Generation.StoredWeight"/>, whose products equal the
    /// float32 weights' bit for bit), when the source stores it so, <paramref name="keep"/> allows it and the device
    /// multiplies that format; null otherwise (the default), and the caller reads float32 values. A source that tallies
    /// what it kept and expanded counts the weight either way.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape, [rows, columns] (inputs, outputs).</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="keep">Whether weights may be kept as stored (<c>DecoderBuildOptions.KeepPacked</c>).</param>
    Abstraction.Generation.IPackedWeight? ReadStored(string name, IReadOnlyList<int> shape, Device device, bool keep) => null;

    /// <summary>
    /// The table <paramref name="name"/> [ids, width] (<paramref name="shape"/>, an embedding table) kept in its file's format
    /// on <paramref name="device"/>: a <see cref="Abstraction.Generation.StoredWeight"/> [width, ids] whose stored rows
    /// are the table's, so an embedding looks rows up in it (<see cref="Abstraction.Generation.StoredWeight.Lookup"/>) and a head
    /// tied to the table multiplies by the same bytes. As <see cref="ReadStored"/> decides and counts; null otherwise
    /// (the default), and the caller reads float32 values.
    /// </summary>
    /// <param name="name">The table's name.</param>
    /// <param name="shape">Its shape, [ids, width].</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="keep">Whether weights may be kept as stored (<c>DecoderBuildOptions.KeepPacked</c>).</param>
    Abstraction.Generation.StoredWeight? ReadStoredTable(string name, IReadOnlyList<int> shape, Device device, bool keep) => null;

    /// <summary>
    /// The element type the table <paramref name="name"/> [ids, width] is stored in, block after block over its values wherever its
    /// rows end; null (the default) for one stored with scales, or not known.
    /// </summary>
    ElementType? TableTypeOf(string name, IReadOnlyList<int> shape) => null;

    /// <summary>
    /// The table <paramref name="name"/> [ids, width] kept as stored where a block holds values of several rows
    /// (<see cref="TableTypeOf"/>, not a plain float type): <paramref name="together"/> of its rows, one after another, make one row of the weight. Null
    /// (the default) when its blocks do not come out whole so, or the source cannot.
    /// </summary>
    Abstraction.Generation.StoredWeight? ReadStoredBlocks(string name, IReadOnlyList<int> shape, Device device, out int together)
    {
        together = 1;
        return null;
    }

    /// <summary>
    /// The matrix <paramref name="name"/> [rows, columns] (<paramref name="shape"/>, as <see cref="Read"/> takes it), or its
    /// transpose [columns, rows] when <paramref name="transposed"/>, stored as <paramref name="format"/> on
    /// <paramref name="device"/>, encoded a block of rows at a time (<see cref="ReadRows"/>) so the float32 matrix is never
    /// held where the source can read it so, else from the whole matrix; null when the source does not have it. The weights
    /// <paramref name="format"/> makes of <see cref="Read"/>'s values, either way.
    /// </summary>
    /// <param name="format">The format (<see cref="Abstraction.Generation.PackedWeightFormats.For(ElementType)"/>).</param>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape, [rows, columns].</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="transposed">Make the weights of the transpose, [columns, rows].</param>
    Abstraction.Generation.IPackedWeight? ReadEncoded(Abstraction.Generation.IStreamedFormat format, string name, IReadOnlyList<int> shape, Device device, bool transposed = false)
    {
        ArgumentNullException.ThrowIfNull(format);
        if (format.FromRows(shape[0], shape[1], device, (first, count, destination) => ReadRows(name, shape, first, count, destination), transposed) is { } encoded)
        {
            return encoded;
        }

        return Read(name, shape) is { } values ? format.FromValues(values, shape[0], shape[1], device, transposed) : null;
    }

    /// <summary>
    /// The matrix <paramref name="name"/> [rows, columns] (<paramref name="shape"/>) read in place from the checkpoint's file
    /// mapping on <paramref name="device"/> (a <see cref="Abstraction.Generation.StoredWeight"/> over the
    /// mapped bytes, whose products equal the float32 weights' bit for bit, with no second copy in memory), when the file
    /// holds it as the product reads it (float32, or a format of its own <paramref name="keep"/> allows and the device
    /// multiplies, as <see cref="ReadStored"/>) and the device reads a mapping in place
    /// (<see cref="IMappedStorageBackend"/>); null otherwise (the default), and the caller reads it as before. A source that
    /// counts copies counts the weight's then (<see cref="MappedWeights"/>), with why.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape, [rows, columns] (inputs, outputs).</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="keep">Whether weights stored in a format of their own may be kept in it (<c>DecoderBuildOptions.KeepPacked</c>).</param>
    Abstraction.Generation.IPackedWeight? ReadMapped(string name, IReadOnlyList<int> shape, Device device, bool keep) => null;

    /// <summary>
    /// The matrix <paramref name="name"/> [rows, columns] (<paramref name="shape"/>, as <see cref="Read"/> takes it), or its
    /// transpose [columns, rows] when <paramref name="transposed"/>, as bfloat16 weights on <paramref name="device"/>; null
    /// when the source does not have it. Always the weights <see cref="BFloat16Weight.FromValues(ReadOnlySpan{float}, int, int, Device)"/>
    /// makes from <see cref="Read"/>'s values, bit for bit; the default makes exactly those. A source that holds the values
    /// as bfloat16 (a checkpoint's stored bits) copies them instead (<see cref="BFloat16Weight.FromBits"/>), so the build
    /// never holds a float32 copy of the matrix: <c>DecoderSpec.Build</c> reads its bfloat16 projections, head and
    /// embedding table through this.
    /// </summary>
    /// <param name="name">The tensor's name.</param>
    /// <param name="shape">Its shape, [rows, columns].</param>
    /// <param name="device">Where the weights are created.</param>
    /// <param name="transposed">Make the weights of the transpose, [columns, rows] (a tied head from the embedding table).</param>
    BFloat16Weight? ReadBFloat16(string name, IReadOnlyList<int> shape, Device device, bool transposed = false)
    {
        if (Read(name, shape) is not { } values)
        {
            return null;
        }

        return transposed
            ? BFloat16Weight.FromValues(HostParallel.Transpose(values, shape[0], shape[1]), shape[1], shape[0], device)
            : BFloat16Weight.FromValues(values, shape[0], shape[1], device);
    }
}
