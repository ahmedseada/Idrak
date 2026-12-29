// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// The key/value cache format of any registered element type, or of two (keys in one, values in another): what
/// <see cref="KeyValueLayouts"/> gives for a type's name no format is registered under. A cached row is whole blocks of the
/// type from a whole word (<see cref="ElementType.RowWords"/>, the head's values then zeros), written with the type's encoder
/// and read by attention with its decoder, both on the device where it makes kernels from them
/// (<see cref="BackendCapabilities.StoresDecodedFormats"/>); elsewhere, and for a type only the CPU writes, the operations run
/// on the host, counted. Only the
/// filled positions are read. It does what the built-in bfloat16 format does: sliding windows and soft-capped scores, rows
/// of different lengths, prefixes, and recorded steps where the device runs it itself. Two differences:
/// <para>
/// - Rows of different lengths, and keys and values of two types, are attended over the filled positions widened to
/// float32, a few sequences at a time (<see cref="KeyValueLayouts.ScratchBytes"/>): no stored operation starts a row past
/// position 0 or reads two types.
/// </para>
/// <para>- The fused projection kernel does not write the type, so keys and values are written after it.</para>
/// </summary>
internal sealed class ElementLayout(ElementType keyType, ElementType valueType) : KeyValueLayout, IRowStartsLayout, IRecordableLayout, ISlidingWindowLayout
{
    private const string Use = "a key/value cache";

    private static readonly Operation[] Operations = [Ops.KeyValueWriteStored, Ops.KeyValueExpandStored, Ops.AttentionStored];

    /// <summary>The layout of <paramref name="keys"/> (and <paramref name="values"/> when they differ), a plain integer type in its scaled form.</summary>
    /// <exception cref="NotSupportedException">A type cannot be read or written; the message names it and the missing part.</exception>
    public static ElementLayout Of(ElementType keys, ElementType? values = null)
    {
        var stored = Stored(keys);
        return new(stored, values is null ? stored : Stored(values));
    }

    /// <summary>The type a cache named <paramref name="type"/> is kept in: the same, or a plain integer type's scaled form.</summary>
    /// <exception cref="NotSupportedException">It cannot be read or written; the message names it and the missing part.</exception>
    public static ElementType Stored(ElementType type) => TypeUses.For(type, Use);

    private bool OneType => ReferenceEquals(keyType, valueType);

    public override string Name => OneType ? keyType.Name : $"{keyType.Name}/{valueType.Name}";

    public override string Summary => OneType ? $"{keyType.Describe()}: {keyType.Summary}" : $"keys as {keyType.Describe()}, values as {valueType.Describe()}";

    public override int RowWidth(int headDim) => keyType.RowWords(headDim);

    public int RowWidth(int headDim, bool keys) => TypeOf(keys).RowWords(headDim);

    private ElementType TypeOf(bool keys) => keys ? keyType : valueType;

    public void EnsureSupported(Device device)
    {
        TypeUses.Check(keyType, device, Use, written: true, Operations);
        TypeUses.Check(valueType, device, Use, written: true, Operations);
    }

    public bool RecordsOn(Device device) => TypeUses.Runs(keyType, device.Backend, written: true, Operations) && TypeUses.Runs(valueType, device.Backend, written: true, Operations);

    public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
    {
        Tensor.WriteKeyValuesStored(keys, cache.Keys, position, cache.HeadDim, keyType);
        Tensor.WriteKeyValuesStored(values, cache.Values, position, cache.HeadDim, valueType);
    }

    public override Tensor Expand(KeyValueCache cache, bool keys) => Tensor.ExpandKeyValuesStored(keys ? cache.Keys : cache.Values, cache.HeadDim, TypeOf(keys));

    // Only the first slots: the stored words of the prefix copied out, then widened.
    public override Tensor ExpandPrefix(KeyValueCache cache, bool keys, int positions) => ExpandRows(cache, keys, 0, cache.Keys.Shape[0], positions);

    private Tensor ExpandRows(KeyValueCache cache, bool keys, int first, int rows, int positions)
    {
        var stored = keys ? cache.Keys : cache.Values;
        positions = Math.Clamp(positions, 1, stored.Shape[1]);
        using var some = rows == stored.Shape[0] ? null : stored.Narrow(0, first, rows);
        using var prefix = positions == stored.Shape[1] ? null : (some ?? stored).Narrow(1, 0, positions);
        return Tensor.ExpandKeyValuesStored(prefix ?? some ?? stored, cache.HeadDim, TypeOf(keys));
    }

    // The multi-head attention layer's mask is the causal one the operation computes, so it reads the filled positions too.
    public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels) =>
        OneType ? Tensor.AttentionStored(q, cache, context.PositionOf(cache), steps, scale, tiled: steps >= 8, keyType)
            : AttendVariant(q, cache, context, steps, scale, default)
                // A head size the device's decoding kernels do not take: every slot, the unwritten ones masked out.
                ?? Widened(q, cache, cache.Capacity, 1, (part, keys, values, _) =>
                {
                    using var scores = part.MatMul(keys, transposeB: true);
                    using var weights = scores.ScaleMaskSoftmax(scale, context.MaskOf(cache));
                    return weights.MatMul(values);
                })!;

    public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
        OneType ? Tensor.AttentionStored(q, cache, context.PositionOf(cache), steps, scale, tiled: steps >= 8, keyType, variant)
            : Widened(q, cache, Filled(cache, context, steps), 1, (part, keys, values, _) =>
                Tensor.AttentionFloat(part, keys, values, context.PositionOf(cache), steps, scale, variant));

    // How many positions are filled is on the device: every slot.
    public Tensor? AttendRows(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, Tensor starts, int headsPerRow, AttentionVariant variant) =>
        AttendRows(q, cache, position, cache.Capacity, steps, scale, starts, headsPerRow, variant);

    public Tensor? AttendRows(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, Tensor starts, int headsPerRow, AttentionVariant variant) =>
        AttendRows(q, cache, context.PositionOf(cache), Filled(cache, context, steps), steps, scale, starts, headsPerRow, variant);

    private Tensor? AttendRows(Tensor q, KeyValueCache cache, Tensor position, int positions, int steps, float scale, Tensor starts, int headsPerRow, AttentionVariant variant) =>
        Widened(q, cache, positions, headsPerRow, (part, keys, values, first) =>
        {
            int sequences = part.Shape[0] / headsPerRow;
            using var own = part.Shape[0] == q.Shape[0] ? null : starts.Reshape(starts.Size).Narrow(0, first / headsPerRow * steps, sequences * steps);
            return Tensor.AttentionRows(part, keys, values, position, steps, scale, own ?? starts, headsPerRow, variant);
        });

    // A step being recorded is replayed at later positions, so it reads every slot of the (grown) cache; any other the filled ones.
    private static int Filled(KeyValueCache cache, DecodingContext context, int steps) => ComputeGraph.IsCapturing ? cache.Capacity : context.LengthOf(cache) + steps;

    // Attention over the first `positions` slots widened to float32, as many cache rows at a time (whole groups of `group`) as
    // the scratch bound allows: `attend` takes those rows' queries, keys and values and the first row. Null when it gives none.
    private Tensor? Widened(Tensor q, KeyValueCache cache, int positions, int group, Func<Tensor, Tensor, Tensor, int, Tensor?> attend)
    {
        int rows = q.Shape[0];
        positions = Math.Clamp(positions, 1, cache.Capacity);
        long each = 2L * group * positions * cache.HeadDim * sizeof(float);
        int chunk = (int)Math.Clamp(KeyValueLayouts.ScratchFor(q.Device) / each, 1, Math.Max(1, rows / group)) * group;
        if (chunk >= rows)
        {
            using var keys = ExpandRows(cache, keys: true, 0, rows, positions);
            using var values = ExpandRows(cache, keys: false, 0, rows, positions);
            return attend(q, keys, values, 0);
        }

        var parts = new List<Tensor>();
        try
        {
            for (int first = 0; first < rows; first += chunk)
            {
                int count = Math.Min(chunk, rows - first);
                using var part = q.Narrow(0, first, count);
                using var keys = ExpandRows(cache, keys: true, first, count, positions);
                using var values = ExpandRows(cache, keys: false, first, count, positions);
                if (attend(part, keys, values, first) is not { } attended)
                {
                    return null;
                }

                parts.Add(attended);
            }

            return Tensor.Concat(parts);
        }
        finally
        {
            parts.ForEach(p => p.Dispose());
        }
    }
}
