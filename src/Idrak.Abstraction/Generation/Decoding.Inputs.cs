// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// A layer that reads something on the host in every step, by the step's token ids (rows of a table the device does not
/// hold), and can still be recorded: while a step is recorded (<see cref="DecodingContext.CaptureStep"/>) the layer takes
/// those values from <see cref="DecodingContext.InputFor"/>, and before each replay the context asks for them here and
/// uploads them (<see cref="DecodingContext.ReplayStep(ComputeGraph, Tensor)"/>).
/// </summary>
public interface IStepInput
{
    /// <summary>
    /// Writes what the layer reads on the host for a step of <paramref name="tokens"/> into <paramref name="values"/>, and
    /// keeps what the next steps need of them, as the step run as it is does. The step is open: the layer may ask for its
    /// states (<see cref="DecodingContext.StateFor"/>), and <see cref="DecodingContext.Length"/> is the step's first position.
    /// </summary>
    /// <param name="tokens">The step's token ids, [batch, steps], row by row.</param>
    /// <param name="values">Every value to write: [batch, width], the width the layer asked for (<see cref="DecodingContext.InputFor"/>).</param>
    /// <param name="context">The context the step was recorded on.</param>
    void Fill(ReadOnlySpan<int> tokens, Span<float> values, DecodingContext context);
}

// What a recorded step takes from the host at each replay: a tensor for each layer that reads something there, kept as long as
// the context, written before the replay.
public sealed partial class DecodingContext
{
    private readonly Dictionary<(IStepInput Layer, int Width), Tensor> _inputs = [];
    private List<StepInput>? _recordedInputs;                               // those of the step being recorded, null outside a recording

    // A layer's input in a recorded step.
    private readonly record struct StepInput(IStepInput Layer, Tensor Values);

    // A step recorded on this context: how many times the slots had changed then, and what it takes from the host.
    private sealed record Recording(int Reserved, StepInput[] Inputs);

    /// <summary>
    /// The values <paramref name="layer"/> reads on the host in the step being recorded, [<see cref="Batch"/>,
    /// <paramref name="width"/>] on the context's device: not written yet, and written by
    /// <see cref="IStepInput.Fill"/> before each replay.
    /// </summary>
    /// <param name="layer">The layer.</param>
    /// <param name="width">Values per row of the batch, for all of the step's positions.</param>
    /// <exception cref="InvalidOperationException">No step is being recorded (<see cref="CaptureStep"/>).</exception>
    public Tensor InputFor(IStepInput layer, int width)
    {
        ArgumentNullException.ThrowIfNull(layer);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        if (_recordedInputs is not { } recorded)
        {
            throw new InvalidOperationException($"{layer} asks for its input of a recorded step while none is recorded on this context (DecodingContext.CaptureStep).");
        }

        if (!_inputs.TryGetValue((layer, width), out var values))
        {
            using (Device.Backend.LongLivedAllocations())                  // not a block the recording reuses: a replay would write over it
            {
                values = Tensor.Empty([Batch, width], Device, track: false);
            }

            _inputs.Add((layer, width), values);
        }

        var input = new StepInput(layer, values);
        if (!recorded.Contains(input))
        {
            recorded.Add(input);
        }

        return values;
    }

    /// <summary>
    /// Replays a one-shape step recorded with <see cref="CaptureStep"/>, as <see cref="ReplayStep(ComputeGraph, int)"/>, for a
    /// model with layers that read something on the host by the step's tokens (<see cref="IStepInput"/>): their values are
    /// written first. <paramref name="ids"/> is read back only when the recording holds such a layer, so a model without one
    /// replays without waiting for the device.
    /// </summary>
    /// <param name="graph">The recorded step.</param>
    /// <param name="ids">The token ids the step reads, [batch · steps] of them, on any device.</param>
    /// <exception cref="ArgumentException">Ids that are not whole steps of the batch.</exception>
    public void ReplayStep(ComputeGraph graph, Tensor ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Size == 0 || ids.Size % Batch != 0)
        {
            throw new ArgumentException($"{ids.Size} token ids are not whole steps of {Batch} rows.", nameof(ids));
        }

        int steps = ids.Size / Batch;
        CheckReplay(graph, steps);
        if (InputsOf(graph) is { Length: > 0 } inputs)
        {
            Fill(inputs, ids.ToInt32Array());
        }

        Replay(graph, steps);
    }

    // What a replay of `graph` takes from the host: nothing when it runs the step again, which reads it itself.
    private StepInput[] InputsOf(ComputeGraph graph) => graph.IsRecorded && _recordedAt.TryGetValue(graph, out var recording) ? recording.Inputs : [];

    private void Fill(StepInput[] inputs, int[] tokens)
    {
        CheckStates();
        InStep = true;                                                      // the layers ask for their states as in the step itself
        try
        {
            foreach (var (layer, values) in inputs)
            {
                float[] rented = ArrayPool<float>.Shared.Rent(values.Size);
                try
                {
                    var written = rented.AsSpan(0, values.Size);
                    layer.Fill(tokens, written, this);
                    values.Load(written);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(rented);
                }
            }

            KeepStepStates();
        }
        catch
        {
            WithdrawStepStates();
            throw;
        }
        finally
        {
            InStep = false;
        }
    }

    private void DisposeInputs()
    {
        foreach (var values in _inputs.Values)
        {
            values.Dispose();
        }

        _inputs.Clear();
    }
}
