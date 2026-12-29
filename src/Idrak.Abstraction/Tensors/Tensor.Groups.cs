// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction;

// The operations over groups of values side by side in the last dimension (Backend.Groups.cs). Where a gradient is recorded
// they are composed from the element-wise operations, which have one: the same values.
public sealed partial class Tensor
{
    /// <summary>
    /// This [.., groups · size] tensor normalized a group at a time (x / sqrt(mean(x²) + <paramref name="epsilon"/>) over its
    /// size values), then scaled by <paramref name="gain"/> + <paramref name="offset"/> (<see cref="Devices.Backend.RmsNormGroupsKernel"/>).
    /// </summary>
    /// <param name="gain">groups · size values, a group's after another's.</param>
    /// <param name="groups">Groups side by side in the last dimension.</param>
    /// <param name="epsilon">Added to the mean square.</param>
    /// <param name="offset">Added to the gain.</param>
    /// <exception cref="ArgumentException">A last dimension that is not <paramref name="groups"/> groups, or a gain of another size.</exception>
    public Tensor RmsNormGroups(Tensor gain, int groups, float epsilon, float offset = 0f)
    {
        ArgumentNullException.ThrowIfNull(gain);
        ThrowIfDisposed();
        CheckSameDevice(this, gain);
        int size = GroupSize(groups), width = _shape[^1];
        if (gain.Size != width)
        {
            throw new ArgumentException($"A gain of {gain.Size} values for {groups} groups of {size}.", nameof(gain));
        }

        if (WillRecord(this, gain))
        {
            return Reshape(-1, size).RmsNormalize(epsilon).Reshape(_shape).GroupAffine(offset == 0f ? gain : gain + offset, null, width, 1);
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        Backend.RmsNormGroups(Storage, gain.Storage, y.Storage, size == 0 ? 0 : Size / size, groups, size, epsilon, offset);
        return Traced("rms_norm_groups", y, start);
    }

    /// <summary>v · sigmoid(v) with v = <paramref name="scale"/> · x, element-wise.</summary>
    public Tensor Silu(float scale)
    {
        ThrowIfDisposed();
        if (WillRecord(this))
        {
            return (this * scale).Silu();
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        Backend.SiluScaled(Storage, y.Storage, Size, scale);
        return Traced("silu_scaled", y, start);
    }

    /// <summary>
    /// The mean over the groups of this [.., groups · size] tensor, each value scaled by the sigmoid of its gate:
    /// Σ_g sigmoid(<paramref name="gates"/>) · x / groups, [.., size] (<see cref="Devices.Backend.GatedGroupSumKernel"/>).
    /// </summary>
    /// <param name="gates">A gate, before the sigmoid, for each value of this tensor.</param>
    /// <param name="groups">Groups side by side in the last dimension.</param>
    /// <exception cref="ArgumentException">A last dimension that is not <paramref name="groups"/> groups, or gates of another shape.</exception>
    public Tensor GatedGroupMean(Tensor gates, int groups)
    {
        ArgumentNullException.ThrowIfNull(gates);
        ThrowIfDisposed();
        CheckSameDevice(this, gates);
        int size = GroupSize(groups);
        if (!gates.Shape.SequenceEqual(_shape))
        {
            throw new ArgumentException($"Gates {FormatShape(gates.Shape)} for values {FormatShape(_shape)}.", nameof(gates));
        }

        int[] mean = [.. _shape[..^1], size];
        if (WillRecord(this, gates))
        {
            return (gates.Sigmoid() * this).Reshape(-1, groups, size).Mean(1).Reshape(mean);
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(mean, Device);
        Backend.GatedGroupSum(Storage, gates.Storage, y.Storage, size == 0 ? 0 : Size / (groups * size), groups, size, 1f / groups);
        return Traced("gated_group_mean", y, start);
    }

    /// <summary>
    /// This [.., groups · size] tensor with <paramref name="added"/> [.., size] added to every group by a share of its own,
    /// <paramref name="gain"/> · sigmoid(<paramref name="scale"/> · gate) (<see cref="Devices.Backend.AddGatedGroupsKernel"/>).
    /// </summary>
    /// <param name="added">The values added, one group's.</param>
    /// <param name="gates">[.., groups]: the gate of each group, before the sigmoid.</param>
    /// <param name="scale">Multiplies the gates before the sigmoid.</param>
    /// <param name="gain">Multiplies the sigmoid.</param>
    /// <exception cref="ArgumentException">Shapes that do not agree.</exception>
    public Tensor AddGatedGroups(Tensor added, Tensor gates, float scale = 1f, float gain = 1f)
    {
        ArgumentNullException.ThrowIfNull(added);
        ArgumentNullException.ThrowIfNull(gates);
        ThrowIfDisposed();
        CheckSameDevice(this, added);
        CheckSameDevice(this, gates);
        int groups = gates.Rank == 0 ? 0 : gates.Shape[^1], size = GroupSize(groups);
        if (added.Rank != Rank || gates.Rank != Rank || added.Shape[^1] != size || !added.Shape[..^1].SequenceEqual(_shape.AsSpan(0, Rank - 1))
            || !gates.Shape[..^1].SequenceEqual(_shape.AsSpan(0, Rank - 1)))
        {
            throw new ArgumentException($"{FormatShape(added.Shape)} added to {FormatShape(_shape)} by gates {FormatShape(gates.Shape)}: not [.., size], [.., groups · size] and [.., groups].");
        }

        int rows = size == 0 ? 0 : Size / (groups * size);
        if (WillRecord(this, added) || WillRecord(gates))
        {
            var shares = (gates * scale).Sigmoid() * gain;
            return this + added.Reshape(rows, 1, size).Expand(rows, groups, size).GroupAffine(shares.Reshape(rows * groups), null, rows * groups, size).Reshape(_shape);
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        Backend.AddGatedGroups(Storage, added.Storage, gates.Storage, y.Storage, rows, groups, size, scale, gain);
        return Traced("add_gated_groups", y, start);
    }

    // The values of one group of the last dimension.
    private int GroupSize(int groups) => Rank > 0 && groups > 0 && _shape[^1] % groups == 0 ? _shape[^1] / groups
        : throw new ArgumentException($"The last dimension of {FormatShape(_shape)} is not {groups} groups of one size.", nameof(groups));
}
