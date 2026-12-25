// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Formats;

/// <summary>
/// Tensors by name (Hugging Face names), read as float32: a safetensors checkpoint, a GGUF file, or whatever an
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

    /// <summary>The tensor <paramref name="name"/> as float32 values (row-major, as stored; a tensor of another type read through its type).</summary>
    float[] Read(string name);

    /// <summary>
    /// The type the tensor <paramref name="name"/> is stored in, the store's own format saying it (a safetensors dtype, a
    /// GGUF type id): float32 (<see cref="Types.F32"/>) by default, for a store of float32 values.
    /// </summary>
    IElementType TypeOf(string name) => Types.F32.Type;

    /// <summary>
    /// The tensor <paramref name="name"/>'s values as its type (<see cref="TypeOf"/>) stores them: its bytes as they lie,
    /// never widened. The default gives <see cref="Read"/>'s float32 values' bytes, for a store of float32 values.
    /// </summary>
    byte[] ReadStored(string name) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(Read(name).AsSpan()).ToArray();

    /// <summary>
    /// Rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of the tensor
    /// <paramref name="name"/> (its outermost dimension) as its type (<see cref="TypeOf"/>) stores them, into
    /// <paramref name="destination"/> (exactly their bytes, each row whole groups of the type's blocks): so a stored tensor
    /// of any size (past what one array holds) is read a piece at a time, straight into a stored tensor's memory
    /// (<see cref="Tensor.Stored(IElementType, ReadOnlySpan{int}, StoredRowsWriter, Device?)"/>). Returns false, having
    /// written nothing, when the store cannot read part of a tensor's stored bytes (the default): the caller reads them
    /// whole (<see cref="ReadStored"/>).
    /// </summary>
    /// <param name="name">The tensor.</param>
    /// <param name="first">The first row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">The rows' bytes.</param>
    bool ReadStoredRows(string name, int first, int count, Span<byte> destination) => false;

    /// <summary>
    /// The tensor <paramref name="name"/>'s stored bytes, exactly as <see cref="ReadStored"/> gives them, mapped from the
    /// store's file where they lie (read-only, <see cref="FileMapping"/>: the system's page cache holds them once), so a
    /// device whose kernels read system memory in place (the CPU, <see cref="IMappedStorageBackend"/>) holds the weight with
    /// no copy of it in its own memory. Null where the store cannot (the default): its bytes are not one range of a file as
    /// they lie (rows put back in another order, a store not of a file); the caller then reads them. The caller owns the
    /// mapping (a storage over it disposes it when released).
    /// </summary>
    /// <param name="name">The tensor.</param>
    FileMapping? MapStored(string name) => null;

    /// <summary>
    /// Whether <see cref="MapStored"/> would map the tensor <paramref name="name"/>, asked without mapping it: a load's
    /// placement counts what the host keeps as copies of its own apart from what it reads in place. False by default.
    /// </summary>
    /// <param name="name">The tensor.</param>
    bool CanMapStored(string name) => false;

    /// <summary>
    /// What the store's format added to every value of the tensor <paramref name="name"/> as it stores it (a converter that
    /// writes a norm's gain as 1 + gain): <see cref="ReadStored"/>'s and <see cref="ReadStoredRows"/>' bytes hold the values
    /// with it added, never changed on reading, so the layer applies it where it reads them; <see cref="Read"/> gives the
    /// values with it taken off. 0 by default: nothing added.
    /// </summary>
    /// <param name="name">The tensor.</param>
    float AddedOffset(string name) => 0f;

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
    /// A text that changes whenever the stored values of the tensor <paramref name="name"/> may change (the file holding it,
    /// its size and time of change, the tensor's place and type in it), for caches of what is made from it;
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
    /// rank that loads only its own tensors (plan 23, C8b) shows what it read against the whole checkpoint.
    /// </summary>
    long? BytesRead => null;
}
