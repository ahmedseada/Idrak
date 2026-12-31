// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Diagnostics;

namespace Idrak.Layers.Abstractions;

/// <summary>
/// The time loop of <see cref="RecurrentSequence"/> from given states, for passes that record no gradient, on the kernels
/// devices already have: the first step's recurrent product and cell kernel read the states it is given; the steps after it
/// read the row before them, one launch each where the device has the step kernels; a longer LSTM piece takes the sequence
/// kernel, every step in one launch, with the first step's recurrent product added to its projected input (an LSTM reads the
/// hidden state nowhere else). A pass that records composes its steps, so the gradients reach the states.
/// </summary>
internal static class RecurrentContinuation
{
    // From this many steps on an LSTM's extra copy of the projected input costs less than the launches it saves.
    private const int SequenceSteps = 4;

    public static Tensor? Run(Tensor projected, IReadOnlyList<Tensor> state, RecurrentWeights weights, int hiddenSize, bool gru, out Tensor[] after)
    {
        after = [];
        int batch = projected.Shape[0], steps = projected.Shape[1], h = hiddenSize, width = projected.Shape[2];
        var (u, candidateBias) = (weights.HiddenWeight, gru ? weights.HiddenBias : null);
        if (batch == 0 || steps == 0 || width != (gru ? 3 : 4) * h || state.Count != (gru ? 1 : 2)
            || Autograd.IsEnabled && (projected.RequiresGrad || u.RequiresGrad || candidateBias?.RequiresGrad == true || state.Any(s => s.RequiresGrad)))
        {
            return null;
        }

        // With batch 0 the kernels only say whether the device has them.
        var backend = projected.Backend;
        var any = projected.Storage;
        if (!(gru ? backend.GruCell(any, any, null, any, any, null, 0, steps, 0, h) : backend.LstmCell(any, any, any, any, any, null, null, 0, steps, 0, h)))
        {
            return null;
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var device = projected.Device;
        var recurrent = state[0].MatMul(u);                                      // h₀·U
        var cell = gru ? null : state[1].Clone();                                // the kernels carry it in place
        if (!gru && steps >= SequenceSteps && backend.LstmSequence(any, any, any, any, null, null, steps, 0, h, false))
        {
            var first = projected.Narrow(1, 0, 1).Reshape(batch, width) + recurrent;
            var whole = Tensor.Concat([first.Reshape(batch, 1, width), projected.Narrow(1, 1, steps - 1)], 1);
            var made = Tensor.Empty([batch, steps, h], device);
            if (!backend.LstmSequence(whole.Storage, u.Storage, cell!.Storage, made.Storage, null, null, steps, batch, h, false))
            {
                throw new InvalidOperationException($"{backend.Name}: the LSTM sequence kernel did not run after it said it runs.");
            }

            after = [Last(made, batch, steps, h), cell];
            return Tensor.Traced("lstm_sequence", made, start);
        }

        var y = Tensor.Empty([batch, steps, h], device);
        var hidden = state[0].Clone();
        if (!Cell(0))
        {
            y.Dispose();                                                         // the device has the kernel but not for these sizes
            hidden.Dispose();
            cell?.Dispose();
            return null;
        }

        bool stepped = steps > 1 && (gru ? backend.GruStep(any, any, null, any, null, 0, -1, steps, 0, h)
            : backend.LstmStep(any, any, any, any, null, null, 0, -1, steps, 0, h));
        for (int t = 1; t < steps; t++)
        {
            bool ran;
            if (stepped)
            {
                ran = gru ? backend.GruStep(projected.Storage, u.Storage, candidateBias?.Storage, y.Storage, null, t, t - 1, steps, batch, h)
                    : backend.LstmStep(projected.Storage, u.Storage, cell!.Storage, y.Storage, null, null, t, t - 1, steps, batch, h);
            }
            else
            {
                backend.MatMul(hidden.Storage, u.Storage, recurrent.Storage, batch, width, h, false, false, 0f);   // h_{t-1}·U
                ran = Cell(t);
            }

            if (!ran)
            {
                throw new InvalidOperationException($"{backend.Name}: the {(gru ? "GRU" : "LSTM")} kernel stopped running after its first step.");
            }
        }

        if (stepped)
        {
            hidden.Dispose();
            hidden = Last(y, batch, steps, h);
        }

        after = gru ? [hidden] : [hidden, cell!];
        return Tensor.Traced(gru ? "gru_sequence" : "lstm_sequence", y, start);

        bool Cell(int t) => gru
            ? backend.GruCell(projected.Storage, recurrent.Storage, candidateBias?.Storage, hidden.Storage, y.Storage, null, t, steps, batch, h)
            : backend.LstmCell(projected.Storage, recurrent.Storage, cell!.Storage, hidden.Storage, y.Storage, null, null, t, steps, batch, h);
    }

    // The last step's hidden states in a block of their own: the output may be released before the next piece reads them.
    private static Tensor Last(Tensor y, int batch, int steps, int h) => y.Narrow(1, steps - 1, 1).Reshape(batch, h).Contiguous();
}
