// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Formats;

/// <summary>
/// Tensors by name (Hugging Face names), read as float32 (and bfloat16 ones also as their stored bits, where the store
/// copies them: <see cref="IBFloat16TensorStore"/>): a safetensors checkpoint, a GGUF file, or whatever an
/// <see cref="ICheckpointFormat"/> opens.
/// </summary>
public interface ITensorStore : IDisposable
{
    /// <summary>The names of the stored tensors.</summary>
    IEnumerable<string> Names { get; }

    /// <summary>Whether a tensor named <paramref name="name"/> exists.</summary>
    bool Contains(string name);

    /// <summary>The shape of the tensor <paramref name="name"/>, outermost first ([rows, columns]).</summary>
    int[] ShapeOf(string name);

    /// <summary>The tensor <paramref name="name"/> as float32 values (row-major, as stored).</summary>
    float[] Read(string name);

    /// <summary>
    /// The format the tensor <paramref name="name"/> is stored in (float32, float16, bfloat16), or null when the store
    /// does not say (quantized GGUF types, a store of one's own). <see cref="Read"/> gives float32 values whatever it is;
    /// this tells a reader whether a narrower copy would hold the same values (a bfloat16 tensor kept as bfloat16).
    /// </summary>
    WeightFormat? FormatOf(string name) => null;

    /// <summary>
    /// Whether the tensors <paramref name="first"/> and <paramref name="second"/> have the same shape and the same float32
    /// values as <see cref="Read"/> gives them (each pair compared as <c>float.Equals</c> does: a NaN equals a NaN, 0 equals
    /// -0), for example a tied head checked against the embedding a checkpoint may repeat it as. The default reads both
    /// whole; stores override it to compare piece by piece, so neither tensor is held whole on the host and the reading
    /// stops at the first difference.
    /// </summary>
    bool SameValues(string first, string second) =>
        ShapeOf(first).AsSpan().SequenceEqual(ShapeOf(second)) && Read(first).AsSpan().SequenceEqual(Read(second));

    /// <summary>
    /// The 2-D tensor <paramref name="name"/> [rows, columns] transposed to [columns, rows]. Stores override this to
    /// transpose while reading, so the stored-order values never exist as a second full array.
    /// </summary>
    float[] ReadTransposed(string name)
    {
        var shape = ShapeOf(name);
        return HostParallel.Transpose(Read(name), shape[0], shape[1]);
    }

    /// <summary>
    /// Reads the tensor <paramref name="name"/> into <paramref name="destination"/>: the values <see cref="Read"/> gives, or
    /// <see cref="ReadTransposed"/> when <paramref name="transposed"/>. Stores override it to write them there directly, so a
    /// tensor read into the memory it is kept in is never held twice; the default copies the array.
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="transposed">Whether a matrix is read transposed, [columns, rows].</param>
    /// <param name="destination">As many values as the tensor has.</param>
    void ReadInto(string name, bool transposed, Span<float> destination)
    {
        var values = transposed ? ReadTransposed(name) : Read(name);
        if (values.Length != destination.Length)
        {
            throw new ArgumentException($"'{name}' has {values.Length} values, the destination {destination.Length}.", nameof(destination));
        }

        values.CopyTo(destination);
    }

    /// <summary>
    /// Reads rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of the tensor
    /// <paramref name="name"/> (its outermost dimension) as float32 values into <paramref name="destination"/>, row-major, as
    /// <see cref="Read"/> gives them: so a large tensor (an embedding table) is read a block of rows at a time and never held
    /// whole. Returns false, having written nothing, when the store cannot read part of a tensor (the default): the caller
    /// reads it whole.
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="first">The first row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">At least <paramref name="count"/> rows of values.</param>
    bool ReadRows(string name, int first, int count, Span<float> destination) => false;

    /// <summary>
    /// <see cref="ReadRows(string, int, int, Span{float})"/> of the tensor as <see cref="ReadInto"/> gives it: rows of a matrix's
    /// transpose when <paramref name="transposed"/> (its columns, each one's values after another). A store answers for the
    /// order it reads in one pass (a matrix kept by rows gives its rows, a view kept by columns its columns) and false,
    /// having written nothing, for the other: the caller then takes the columns of what it wants instead of its rows, or the
    /// whole. The default gives rows as stored only.
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="transposed">Whether the rows are those of the matrix transposed.</param>
    /// <param name="first">The first row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">At least <paramref name="count"/> rows of values.</param>
    bool ReadRows(string name, bool transposed, int first, int count, Span<float> destination) => !transposed && ReadRows(name, first, count, destination);

    /// <summary>
    /// Reads the part [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of dimension
    /// <paramref name="axis"/> of the tensor <paramref name="name"/>, every value of its other dimensions with it, row-major as
    /// <see cref="Read"/> gives them ([…, <paramref name="count"/>, …]): what <see cref="ReadRows(string, int, int, Span{float})"/>
    /// does for the first dimension. A store answers for the dimension it reads in one pass (the one whose parts lie one after
    /// another in the file: a permuted view's is not its first) and false, having written nothing, for the others, a part of no
    /// length included, by which a caller asks; the default gives rows alone.
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="axis">The dimension the part is of, 0 for the outermost.</param>
    /// <param name="first">Where the part begins in it.</param>
    /// <param name="count">Its length in it.</param>
    /// <param name="destination">At least the part's values.</param>
    bool ReadPart(string name, int axis, int first, int count, Span<float> destination) => axis == 0 && ReadRows(name, first, count, destination);

    /// <summary>
    /// Reads the values from index <paramref name="first"/> of the tensor <paramref name="name"/> (counted row-major, whatever
    /// its dimensions) as float32 values, as many as <paramref name="destination"/> holds, as <see cref="Read"/> gives them: so
    /// one matrix of a stack of them is read without the others. Returns false, having written nothing, when the store cannot
    /// read these alone: the caller reads the tensor whole. The default reads what is whole rows of the first dimension
    /// (<see cref="ReadRows(string, int, int, Span{float})"/>).
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="first">The index of the first value.</param>
    /// <param name="destination">Exactly the values wanted.</param>
    bool ReadValues(string name, long first, Span<float> destination)
    {
        var shape = ShapeOf(name);
        long row = shape.Length == 0 ? 0 : shape.Skip(1).Aggregate(1L, (n, d) => n * d);
        return row > 0 && first % row == 0 && destination.Length % row == 0 && ReadRows(name, checked((int)(first / row)), (int)(destination.Length / row), destination);
    }

    /// <summary>
    /// A text that changes whenever the stored values of the tensor <paramref name="name"/> may change (the file holding it,
    /// its size and time of change, the tensor's place and type in it), for caches of what is made from it (packed weights);
    /// null when the store cannot say (the default), and nothing made from the tensor is cached.
    /// </summary>
    string? IdentityOf(string name) => null;

    /// <summary>
    /// The time spent reading tensor bytes from storage so far, apart from converting them, or null when the store does
    /// not measure it (the default): <c>PretrainedModel.LoadTimes</c> then counts reading and converting as one.
    /// </summary>
    TimeSpan? ReadTime => null;

    /// <summary>
    /// The bytes of tensor values read from storage so far, or null when the store does not count them (the default): a
    /// rank that loads only its own tensors shows what it read against the whole checkpoint.
    /// </summary>
    long? BytesRead => null;
}

/// <summary>
/// A tensor store that copies bfloat16 tensors as their stored 16-bit values, so a bfloat16 weight is made without a
/// float32 copy of the tensor (a safetensors checkpoint does). A store that is not one is read as float32 values.
/// </summary>
public interface IBFloat16TensorStore : ITensorStore
{
    /// <summary>
    /// Copies the 2-D tensor <paramref name="name"/> [rows, columns], stored as bfloat16, as its 16-bit values (transposed
    /// to [columns, rows] when <paramref name="transposed"/>) into <paramref name="destination"/>, row r of the result at
    /// [r · <paramref name="stride"/>], the values after each row's end left as they are; each value as
    /// <c>BFloat16Weight.FromValues</c> rounds its float32 copy (<c>BFloat16Weight.CopyStoredBits</c>). So a bfloat16
    /// weight is made without a float32 copy of the tensor. Returns false, having written nothing, when the store does not
    /// hold the tensor as bfloat16 or cannot copy its values: the caller reads float32 values then.
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="transposed">Whether the result is the tensor's transpose.</param>
    /// <param name="destination">At least (result rows - 1) · stride + result columns values.</param>
    /// <param name="stride">The distance between the starts of the result's rows, at least its columns.</param>
    bool ReadBFloat16(string name, bool transposed, Span<ushort> destination, int stride);

    /// <summary>
    /// Copies rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of the 2-D tensor
    /// <paramref name="name"/>, stored as bfloat16, one after another as <see cref="ReadBFloat16"/> copies their values, so a
    /// device with memory of its own is given them a piece at a time. False, having written nothing, when the store does not
    /// hold these bits or cannot read part of a tensor (the default).
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="first">The first row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">Exactly the rows' values.</param>
    bool ReadBFloat16Rows(string name, int first, int count, Span<ushort> destination) => false;

    /// <summary>
    /// Copies the values from index <paramref name="first"/> of the tensor <paramref name="name"/> (counted row-major, whatever
    /// its dimensions), stored as bfloat16, as <see cref="ReadBFloat16"/> copies them: what
    /// <see cref="ITensorStore.ReadValues"/> does for float32. False, having written nothing, when the store does not hold these
    /// bits or cannot read them alone; the default reads whole rows of a matrix (<see cref="ReadBFloat16Rows"/>).
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="first">The index of the first value.</param>
    /// <param name="destination">Exactly the values wanted.</param>
    bool ReadBFloat16Values(string name, long first, Span<ushort> destination) =>
        ShapeOf(name) is [_, > 0 and var columns] && first % columns == 0 && destination.Length % columns == 0
        && ReadBFloat16Rows(name, checked((int)(first / columns)), destination.Length / columns, destination);
}
