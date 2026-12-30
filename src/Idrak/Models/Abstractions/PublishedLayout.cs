// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;

namespace Idrak.Models.Abstractions;

/// <summary>
/// A family whose models are also read from files that keep them otherwise than the family's published checkpoints do: rows or
/// columns in another order, the matrices of a stack each on its own, settings no published configuration has. It says how the
/// published checkpoints keep the same weights, so what is saved from such a model (<see cref="PretrainedModel.SaveHuggingFace(string, SafeTensorType)"/>,
/// <see cref="PretrainedModel.SaveAdapter"/>, <see cref="CheckpointConversion"/>) is read rightly by anything that reads those.
/// </summary>
public interface IPublishedLayoutArchitecture : IPretrainedArchitecture
{
    /// <summary>How the published checkpoints keep the model of <paramref name="config"/>; null when the checkpoint it was read from is laid out as they are.</summary>
    /// <param name="config">The configuration the model is read with.</param>
    /// <param name="tensors">The tensors of the checkpoint it is read from, by name, with their shapes.</param>
    PublishedLayout? LayoutOf(JsonObject config, IReadOnlyDictionary<string, IReadOnlyList<int>> tensors);
}

/// <summary>
/// How a family's published checkpoints keep a model that was read from a file laid out otherwise
/// (<see cref="IPublishedLayoutArchitecture"/>). A tensor nothing here names is written as it was read.
/// </summary>
public sealed class PublishedLayout
{
    private Dictionary<string, TensorSlice>? _slices;

    /// <summary>The config.json of the published kind for the model.</summary>
    public required JsonObject Config { get; init; }

    /// <summary>
    /// Where the rows of a tensor read go: <see cref="TensorSlice.Name"/> is the tensor as it was read, and the slice says which
    /// rows of which published tensor its rows are (its own in another order, or a part of a stack).
    /// </summary>
    public IReadOnlyList<TensorSlice> Slices { get; init; } = [];

    /// <summary>For a tensor read whose columns are published in another order (a vector's values are its columns): the published place of each.</summary>
    public IReadOnlyDictionary<string, IReadOnlyList<int>> Columns { get; init; } = new Dictionary<string, IReadOnlyList<int>>();

    /// <summary>Lists of whole numbers the published checkpoints hold beside the weights, by name.</summary>
    public IReadOnlyDictionary<string, IReadOnlyList<long>> Numbers { get; init; } = new Dictionary<string, IReadOnlyList<long>>();

    /// <summary>Why the model cannot be written as the published checkpoints are, for the message a save refuses with; null when it can.</summary>
    public string? Refusal { get; init; }

    // The layout of a checkpoint read by the architecture its configuration names, or null when it is the published one or the
    // family says nothing of it.
    internal static PublishedLayout? For(JsonObject config, IReadOnlyDictionary<string, IReadOnlyList<int>> tensors)
    {
        var architecture = (string?)config["architectures"]?[0] is { } name ? PretrainedArchitectures.Find(name) : null;
        architecture = architecture is ICheckpointFittedArchitecture fitted ? fitted.ForCheckpoint(tensors.Keys.ToHashSet(StringComparer.Ordinal)) : architecture;
        return (architecture as IPublishedLayoutArchitecture)?.LayoutOf(config, tensors);
    }

    // Throws when the model cannot be written as published; called before anything is.
    internal void CheckWritten(string source)
    {
        if (Refusal is { } why)
        {
            throw new NotSupportedException($"'{source}' keeps the model otherwise than its family's published checkpoints do, and it cannot be turned back into one: {why} Nothing was written.");
        }
    }

    // The tensors as they were read, as the published checkpoints have them.
    internal List<SavedTensor> Arranged(IEnumerable<SavedTensor> read)
    {
        _slices ??= Slices.ToDictionary(s => s.Name, StringComparer.Ordinal);
        var arranged = SavedTensor.Together(read.Select(tensor => (Columns.TryGetValue(tensor.Name, out var to) ? SavedTensor.InOrder(tensor, to) : tensor, _slices.GetValueOrDefault(tensor.Name))));
        arranged.AddRange(Numbers.Select(n => SavedTensor.OfNumbers(n.Key, n.Value)));
        return arranged;
    }

    // The published place of each output (row) of the weight read as `name`, or null when they are where they were.
    internal int[]? OutputsOf(string name)
    {
        _slices ??= Slices.ToDictionary(s => s.Name, StringComparer.Ordinal);
        if (!_slices.TryGetValue(name, out var slice) || slice.Stored != name)
        {
            return null;
        }

        int[] places = [.. slice.StoredRows().Select(row => checked((int)row))];
        return places.Index().All(p => p.Index == p.Item) ? null : places;
    }

    // The same of its inputs (columns).
    internal int[]? InputsOf(string name) => Columns.TryGetValue(name, out var places) ? [.. places] : null;

    // values [lines, places.Length, width] with the middle ones where the published checkpoint has them, or back from there.
    internal static float[] Placed(float[] values, int lines, int[]? places, int width, bool back = false)
    {
        if (places is null)
        {
            return values;
        }

        var placed = new float[values.Length];
        for (int line = 0; line < lines; line++)
        {
            int start = line * places.Length;
            for (int i = 0; i < places.Length; i++)
            {
                int here = (start + i) * width, there = (start + places[i]) * width;
                values.AsSpan(back ? there : here, width).CopyTo(placed.AsSpan(back ? here : there));
            }
        }

        return placed;
    }
}
