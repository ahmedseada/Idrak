// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// The types a load will hold a decoder's weights in, known before any is read: the one <paramref name="named"/> names, else
/// the one the checkpoint stores and the load keeps (<see cref="CheckpointWeights.KeptTypeOf(string, IReadOnlyList{int}, Device, bool)"/>),
/// so that a placement counts what the device will really hold.
/// </summary>
/// <param name="named">The types the user named, or null.</param>
/// <param name="weights">The checkpoint's weights by the decoder's names.</param>
/// <param name="reader">The checkpoint.</param>
/// <param name="architecture">The family, for its tensors' names.</param>
/// <param name="slices">The names of the matrices kept inside larger tensors.</param>
internal sealed class LoadedTypes(ITypePolicy? named, CheckpointWeights weights, ITensorStore reader, IPretrainedArchitecture architecture, IReadOnlySet<string> slices) : ITypePolicy
{
    private readonly Dictionary<int, ElementType?> _typical = [];

    /// <inheritdoc />
    public string Name => "as loaded";

    /// <inheritdoc />
    public string Summary => "the types the user named, else the ones the checkpoint stores its weights in";

    /// <inheritdoc />
    public string? TypeFor(StoredUse use) => named?.TypeFor(use);

    /// <summary>
    /// The type <paramref name="use"/> stays in as the checkpoint stores it, or null when a type or the load's format is named
    /// for it, or nothing is kept. A part counted as one weight that no tensor is (what a layer has in the place of attention)
    /// has the type most of its layer's matrices beside the experts have.
    /// </summary>
    public ElementType? KeptFor(StoredUse use)
    {
        bool table = use.Role == TypeRoles.Embedding;
        if (named?.TypeFor(use) is not null || use.Type is not null)
        {
            return null;
        }

        string tensor = use.Name + ".weight";
        return architecture.TensorName(tensor) is { } stored && reader.Contains(stored) ? weights.KeptTypeOf(tensor, use.Shape, use.Device, table)
            : LayerOf(use.Name) is { } layer ? Typical(layer, use.Device) : null;
    }

    /// <summary>Whether most of the values of <paramref name="spec"/>'s weights stay in packed types of the checkpoint's own on <paramref name="device"/>.</summary>
    public bool KeepsMost(DecoderSpec spec, Device device)
    {
        double all = 0, kept = 0;
        foreach (var (use, count) in AutoWeights.Uses(spec, device))
        {
            double values = (double)use.Shape[0] * use.Shape[1] * count;
            all += values;
            kept += KeptFor(use) is null ? 0 : values;
        }

        return kept > all / 2;
    }

    /// <summary>
    /// The policy a placement counts <paramref name="spec"/>'s weights on <paramref name="device"/> by: this one when the checkpoint
    /// keeps any weight in a type of its own, else the user's (null: the load's format for everything, counted from the spec).
    /// </summary>
    public ITypePolicy? Counting(DecoderSpec spec, Device device) => AutoWeights.Uses(spec, device).Any(u => KeptFor(u.Use) is not null) ? this : named;

    private static int? LayerOf(string name) => name.Split('.') is ["layers", var index, ..] && int.TryParse(index, NumberStyles.None, CultureInfo.InvariantCulture, out int layer) ? layer : null;

    // The kept type that holds the most values of a layer's matrices, its experts' apart.
    private ElementType? Typical(int layer, Device device)
    {
        if (_typical.TryGetValue(layer, out var known))
        {
            return known;
        }

        var held = new Dictionary<ElementType, long>();
        string part = $".{layer.ToString(CultureInfo.InvariantCulture)}.";
        if (architecture.TensorName($"layers.{layer.ToString(CultureInfo.InvariantCulture)}.attn.q.weight") is { } like && like.IndexOf(part, StringComparison.Ordinal) is >= 0 and var at)
        {
            string prefix = like[..(at + part.Length)];
            foreach (string name in reader.Names)
            {
                if (name.StartsWith(prefix, StringComparison.Ordinal) && !slices.Contains(name) && TypeRoles.OfStored(name) != TypeRoles.Experts
                    && reader.ShapeOf(name) is [var rows, var columns] && weights.KeptTypeOf(name, columns, device, table: false) is { } type)
                {
                    held[type] = held.GetValueOrDefault(type) + (long)rows * columns;
                }
            }
        }

        return _typical[layer] = held.Count == 0 ? null : held.MaxBy(h => h.Value).Key;
    }
}
