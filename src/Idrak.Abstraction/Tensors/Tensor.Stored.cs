// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;
using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction;

// Operations over a cache, and lookups from a table, stored in any registered element type (Backend.Stored.cs).
public sealed partial class Tensor
{
    /// <summary>Writes [heads, steps, dim] keys or values into a cache of <paramref name="type"/>'s blocks at the device-side position.</summary>
    internal static void WriteKeyValuesStored(Tensor source, Tensor cache, Tensor position, int dim, ElementType type) =>
        source.Backend.KeyValueWriteStored(source.Storage, cache.Storage, position.Storage, source._shape[0], source._shape[1], cache._shape[1], dim, type);

    /// <summary>The cached rows [heads, slots, words] of <paramref name="type"/>'s blocks as float32, [heads, slots, dim].</summary>
    internal static Tensor ExpandKeyValuesStored(Tensor cache, int dim, ElementType type)
    {
        var y = Empty([cache._shape[0], cache._shape[1], dim], cache.Device);
        cache.Backend.KeyValueExpandStored(cache.Storage, y.Storage, cache._shape[0] * cache._shape[1], dim, type);
        return y;
    }

    /// <summary>
    /// Attention of q [heads, rows, dim] over the filled part of float32 keys and values [heads, slots, dim] that are no cache's
    /// (rows widened for the step), as the float32 cache format's; null for a head size the device's decoding kernels do not take.
    /// </summary>
    internal static Tensor? AttentionFloat(Tensor q, Tensor keys, Tensor values, Tensor position, int steps, float scale, AttentionVariant variant)
    {
        var capabilities = q.Backend.Capabilities;
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        if (steps >= 8 && dim <= capabilities.TiledAttentionHeadDim)
        {
            return AttentionTiled(q, keys, values, position, steps, scale, variant);
        }

        if (dim > capabilities.DecodeAttentionHeadDim)
        {
            return null;
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty([heads, rowsPerHead, dim], q.Device);
        q.Backend.AttentionDecode(q.Storage, keys.Storage, values.Storage, position.Storage, y.Storage, heads, rowsPerHead, steps, keys._shape[1], dim, scale, variant);
        return Traced("attention_decode", y, start);
    }

    /// <summary>Attention of q [heads, rows, dim] over the filled part of a cache of <paramref name="type"/>'s blocks.</summary>
    internal static Tensor AttentionStored(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, bool tiled, ElementType type, AttentionVariant variant = default)
    {
        long start = Telemetry.Start(TelemetryLevel.Operations);
        int heads = q._shape[0], rowsPerHead = q._shape[1], dim = q._shape[2];
        var y = Empty([heads, rowsPerHead, dim], q.Device);
        q.Backend.AttentionStored(q.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, y.Storage, heads, rowsPerHead, steps,
            cache.Keys._shape[1], dim, scale, tiled, type, variant);
        return Traced("attention_stored", y, start);
    }
}
