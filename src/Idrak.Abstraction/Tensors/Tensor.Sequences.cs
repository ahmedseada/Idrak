// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Diagnostics;

namespace Idrak.Abstraction;

// The operations over a state carried along a sequence (Backend.Sequences.cs). Where a gradient is recorded they are
// composed step by step from the operations that have one: the same values, a memory of every step kept for the backward
// pass.
public sealed partial class Tensor
{
    /// <summary>
    /// The recurrence of a gated linear attention (<see cref="Devices.Backend.GatedDeltaKernel"/>) over a run of steps, from
    /// the memory in <paramref name="state"/>, which holds the last step's afterwards. Each head's memory S forgets by a decay
    /// and corrects itself towards the value its key should read: S = a · S + k ⊗ (b · (v - a · kᵀS)), and reads out qᵀS.
    /// </summary>
    /// <param name="queries">[batch, steps, key heads, key size].</param>
    /// <param name="keys">As <paramref name="queries"/>.</param>
    /// <param name="values">[batch, steps, heads, value size]; heads is a multiple of the key heads.</param>
    /// <param name="decay">[batch, steps, heads]: what is kept of the memory at each step.</param>
    /// <param name="rate">[batch, steps, heads]: how much of the correction is written.</param>
    /// <param name="state">heads · key size · value size values a row of the batch, updated in place.</param>
    /// <param name="keyRun">
    /// Heads one after another that read the same key head, the next ones the next key head, and round again: 0 for heads / key
    /// heads (each key head's heads together), 1 for heads that take the key heads in turns.
    /// </param>
    /// <returns>[batch, steps, heads, value size].</returns>
    /// <exception cref="ArgumentException">Shapes that do not agree.</exception>
    public static Tensor GatedDelta(Tensor queries, Tensor keys, Tensor values, Tensor decay, Tensor rate, Tensor state, int keyRun = 0)
    {
        CheckSameDevice(queries, keys);
        CheckSameDevice(values, state);
        CheckSameDevice(decay, rate);
        CheckSameDevice(queries, values);
        CheckSameDevice(queries, decay);
        if (queries.Rank != 4 || values.Rank != 4 || !queries.Shape.SequenceEqual(keys.Shape) || !queries.Shape[..2].SequenceEqual(values.Shape[..2])
            || values.Shape[2] % queries.Shape[2] != 0)
        {
            throw new ArgumentException($"Queries {FormatShape(queries.Shape)}, keys {FormatShape(keys.Shape)} and values {FormatShape(values.Shape)} are not "
                + "[batch, steps, key heads, key size] twice and [batch, steps, heads, value size] with heads a multiple of the key heads.");
        }

        int batch = queries.Shape[0], steps = queries.Shape[1], keyHeads = queries.Shape[2], keyDim = queries.Shape[3], heads = values.Shape[2], valueDim = values.Shape[3];
        keyRun = keyRun == 0 ? heads / keyHeads : keyRun;
        if (keyRun < 1 || heads % ((long)keyRun * keyHeads) != 0)
        {
            throw new ArgumentException($"{heads} heads over {keyHeads} key heads, {keyRun} one after another to each, are not whole rounds of them.", nameof(keyRun));
        }

        if (decay.Size != batch * steps * heads || rate.Size != decay.Size || state.Size != (long)batch * heads * keyDim * valueDim)
        {
            throw new ArgumentException($"A decay of {decay.Size} and a rate of {rate.Size} values for {batch * steps * heads} heads' steps, a state of {state.Size} values "
                + $"for {batch} x {heads} memories of {keyDim} x {valueDim}.");
        }

        if (WillRecord(queries, keys) || WillRecord(values, decay) || WillRecord(rate))
        {
            return GatedDeltaComposed(queries, keys, values, decay, rate, state, keyRun);
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        state.BeginWrite(nameof(GatedDelta));
        var y = Empty(values._shape, values.Device);
        y.Backend.GatedDelta(queries.Storage, keys.Storage, values.Storage, decay.Storage, rate.Storage, state.Storage, y.Storage, batch, steps, keyHeads, heads, keyDim, valueDim,
            keyRun);
        return Traced("gated_delta", y, start);
    }

    // The recurrence from products and sums, each step's memory a tensor of its own.
    private static Tensor GatedDeltaComposed(Tensor queries, Tensor keys, Tensor values, Tensor decay, Tensor rate, Tensor state, int keyRun)
    {
        int batch = queries.Shape[0], steps = queries.Shape[1], keyHeads = queries.Shape[2], keyDim = queries.Shape[3], heads = values.Shape[2], valueDim = values.Shape[3];
        int memories = batch * heads;
        var memory = state.Clone().Reshape(memories, keyDim, valueDim);
        var outputs = new Tensor[steps];
        for (int t = 0; t < steps; t++)
        {
            var (q, k) = (Shared(queries, t), Shared(keys, t));
            var v = values.Narrow(1, t, 1).Reshape(memories, 1, valueDim);
            var a = decay.Reshape(batch, steps, heads).Narrow(1, t, 1).Reshape(memories);
            var b = rate.Reshape(batch, steps, heads).Narrow(1, t, 1).Reshape(memories);
            var correction = (v - k.MatMul(memory).GroupAffine(a, null, memories, valueDim)).GroupAffine(b, null, memories, valueDim);
            memory = memory.GroupAffine(a, null, memories, keyDim * valueDim) + k.Transpose().MatMul(correction);
            outputs[t] = q.MatMul(memory).Reshape(batch, 1, heads, valueDim);
        }

        state.CopyFrom(memory);
        return Concat(outputs, 1);

        // Step t's vectors of the key heads, one for each head: [batch · heads, 1, key size].
        Tensor Shared(Tensor vectors, int t) =>
            vectors.Narrow(1, t, 1).Reshape(batch, 1, keyHeads, 1, keyDim).Expand(batch, heads / (keyRun * keyHeads), keyHeads, keyRun, keyDim).Reshape(memories, 1, keyDim);
    }

    /// <summary>
    /// A causal convolution of each channel of this [batch, steps, channels] tensor over time, through SiLU when
    /// <paramref name="silu"/> (<see cref="Devices.Backend.CausalDepthwiseKernel"/>): a position reads itself and earlier
    /// ones, <paramref name="dilation"/> apart, those before the first from <paramref name="history"/>, which holds the last
    /// positions afterwards.
    /// </summary>
    /// <param name="taps">[kernel, channels], the oldest position's first.</param>
    /// <param name="history">(kernel - 1) · dilation positions of the channels for each row of the batch, oldest first, updated in place.</param>
    /// <param name="dilation">Positions between two taps (at least 1).</param>
    /// <param name="silu">Whether the result goes through SiLU.</param>
    /// <exception cref="ArgumentException">Shapes that do not agree.</exception>
    public Tensor CausalDepthwise(Tensor taps, Tensor history, int dilation = 1, bool silu = false)
    {
        ArgumentNullException.ThrowIfNull(taps);
        ArgumentNullException.ThrowIfNull(history);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dilation);
        CheckSameDevice(this, taps);
        CheckSameDevice(this, history);
        if (Rank != 3 || taps.Rank != 2 || taps.Shape[1] != _shape[2])
        {
            throw new ArgumentException($"An input {FormatShape(_shape)} and taps {FormatShape(taps.Shape)} are not [batch, steps, channels] and [kernel, channels].");
        }

        int batch = _shape[0], steps = _shape[1], channels = _shape[2], kernel = taps.Shape[0], before = (kernel - 1) * dilation;
        if (history.Size != (long)batch * before * channels)
        {
            throw new ArgumentException($"A history of {history.Size} values for {batch} rows of {before} positions of {channels} channels.", nameof(history));
        }

        if (WillRecord(this, taps))
        {
            var row = Concat([history.Clone().Reshape(batch, before, channels), this], 1);
            Tensor? sum = null;
            for (int j = 0; j < kernel; j++)
            {
                var part = row.Narrow(1, j * dilation, steps).GroupAffine(taps.Narrow(0, j, 1).Reshape(channels), null, channels, 1);
                sum = sum is null ? part : sum + part;
            }

            using (Autograd.NoGrad())
            {
                history.CopyFrom(row.Narrow(1, steps, before));
            }

            return silu ? sum!.Silu() : sum!;
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        history.BeginWrite(nameof(CausalDepthwise));
        var y = Empty(_shape, Device);
        Backend.CausalDepthwise(Storage, history.Storage, taps.Storage, y.Storage, batch, steps, channels, kernel, dilation, silu);
        return Traced("causal_depthwise", y, start);
    }

    /// <summary>
    /// What each step keeps of a state that forgets at a learned rate: exp(-(exp(logRate) · softplus(this + shift))) over the
    /// last dimension's columns, between 0 and 1 (<see cref="Devices.Backend.SoftplusDecayKernel"/>).
    /// </summary>
    /// <param name="shift">Added to each column, one value a column.</param>
    /// <param name="logRate">The logarithm of each column's rate, one value a column.</param>
    /// <exception cref="ArgumentException">Shapes that do not agree.</exception>
    public Tensor SoftplusDecay(Tensor shift, Tensor logRate)
    {
        ArgumentNullException.ThrowIfNull(shift);
        ArgumentNullException.ThrowIfNull(logRate);
        CheckSameDevice(this, shift);
        CheckSameDevice(this, logRate);
        int columns = Rank == 0 ? 0 : _shape[^1];
        if (columns == 0 || shift.Size != columns || logRate.Size != columns)
        {
            throw new ArgumentException($"A decay of {FormatShape(_shape)} takes a shift and a rate for each of its last dimension's {columns} columns; got {shift.Size} and {logRate.Size}.");
        }

        if (WillRecord(this, shift) || WillRecord(logRate))
        {
            var x = GroupAffine(null, shift, columns, 1);
            var softplus = x.Relu() - x.Abs().Sigmoid().Log();
            return softplus.GroupAffine(-logRate.Exp(), null, columns, 1).Exp();
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty(_shape, Device);
        Backend.SoftplusDecay(Storage, shift.Storage, logRate.Storage, y.Storage, Size / columns, columns);
        return Traced("softplus_decay", y, start);
    }
}
