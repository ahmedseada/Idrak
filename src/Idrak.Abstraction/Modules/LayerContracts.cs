// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Modules;

/// <summary>
/// A linear layer that takes an adapter (<see cref="ILinearAdapter"/>): <c>AddLora</c> and <c>AddDora</c> put one on the
/// layers they choose, <c>MergeLora</c> folds it into the weight, <c>DisableAdapters</c> lifts it off for a while, and a
/// pretrained model saves and loads it in peft's layout (<see cref="IPeftAdapter"/>).
/// </summary>
public interface IAdaptableLinear : ILinearLayer
{
    /// <summary>The layer's name in its parent (q, k, v, o, gate, up, down, head): what adapter targets match.</summary>
    string? Name { get; }

    /// <summary>Where the layer's weights are: an adapter added to it makes its tensors there.</summary>
    Device Device { get; }

    /// <summary>The adapter on the layer, or null; its parameters follow the layer's own.</summary>
    ILinearAdapter? Adapter { get; set; }

    /// <summary>Folds the adapter into the weight and removes it (the outputs stay the same); nothing without one.</summary>
    void MergeAdapter();
}

/// <summary>
/// A module whose forward pass is recomputed in the backward pass instead of keeping its activations when a training
/// loop or a pipeline stage checkpoints (a transformer block: many activations, of which only its output is kept).
/// </summary>
public interface ICheckpointable;

/// <summary>The most positions a layer takes (a learned position table's rows, an attention layer's maximum).</summary>
public interface IPositionLimit
{
    /// <summary>The most positions the layer takes.</summary>
    int MaxPositions { get; }
}

/// <summary>
/// An attention layer as generation and packed training see it: what its key/value cache holds (heads, head size, the
/// window it keeps) and which batched attention it runs, prompts of different lengths decoded together (per-row starts)
/// and packed sequences. The generator and the packing read it from every layer that implements it, found once per model.
/// </summary>
public interface IAttentionCacheInfo
{
    /// <summary>The key and value heads the cache holds a row of per position.</summary>
    int KvHeads { get; }

    /// <summary>The size of each head.</summary>
    int HeadDim { get; }

    /// <summary>The positions a query sees back to, its own included; null when it sees the whole sequence.</summary>
    int? SlidingWindow { get; }

    /// <summary>
    /// Whether this layer's keys and values may be cached as 16-bit floats (<see cref="Generation.KeyValueFormat.Float16"/>,
    /// the choice of <see cref="Generation.KeyValueFormat.Auto"/>): one float16 rounding of what its key and value
    /// projections make passes the precision gate of their weights' types (<see cref="Devices.ProductPrecision"/>, from
    /// the types' descriptions), and the device its weights are on holds such a cache for its head size. False unless the
    /// layer says so.
    /// </summary>
    bool CachesHalf => false;

    /// <summary>
    /// Why the device this layer's weights are on would not hold its float16 cache of <paramref name="positions"/> positions
    /// for each of its key/value heads (a context's capacity times its sequences), or null where it would
    /// (<see cref="Devices.Backend.HalfKeyValueRefusal"/>). Default: null.
    /// </summary>
    string? HalfCacheRefusal(long positions) => null;

    /// <summary>
    /// Why the device this layer's weights are on would not hold its cache in <paramref name="layout"/>'s stored rows
    /// (<see cref="Generation.IStoredKeyValueLayout.StoredRow"/> of its head size) for <paramref name="positions"/> positions
    /// of each of its key/value heads (0: not known), or null where it would (<see cref="Devices.Backend.StoredKeyValueRefusal"/>).
    /// Default: null (the cache is then refused when it is made, where the device does not hold it).
    /// </summary>
    string? StoredCacheRefusal(Generation.IStoredKeyValueLayout layout, long positions) => null;

    /// <summary>Whether <paramref name="backend"/> attends for this layer from each row's own start (prompts of different lengths decoded in one batch).</summary>
    bool SupportsRows(Backend backend);

    /// <summary>Whether the device the layer's weights are on runs it over packed sequences (each position attending within its own sequence).</summary>
    bool SupportsPacking();

    /// <summary>
    /// Whether the device the layer's weights are on runs it over packed sequences by key ranges (images attended by a
    /// rule that is not causal, an image's rows seeing their whole image).
    /// </summary>
    bool SupportsSpans();
}
