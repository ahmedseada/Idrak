// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models.Abstractions;

/// <summary>
/// A tensor store that hands out every tensor of its files as the bytes they are, whatever they hold: the weights, the scales
/// and zero points beside them, and the buffers a model never reads. What a conversion copies unchanged
/// (<see cref="CheckpointConversion"/>). A store that is not one is copied by its weights' values and stored rows.
/// </summary>
public interface IRawTensorStore : Abstraction.Formats.ITensorStore
{
    /// <summary>Every tensor's name, in the files' order.</summary>
    IReadOnlyCollection<string> RawNames { get; }

    /// <summary>The dtype the tensor <paramref name="name"/> is stored in and its shape in the file.</summary>
    (SafeTensorDType Type, IReadOnlyList<int> Shape) RawOf(string name);

    /// <summary>The weight whose scale or zero point the tensor <paramref name="name"/> is, or null when it is a tensor of its own.</summary>
    string? RawOwner(string name);

    /// <summary>Copies the bytes of the tensor <paramref name="name"/> from byte <paramref name="offset"/> on into <paramref name="destination"/>.</summary>
    void ReadRaw(string name, long offset, Span<byte> destination);
}
