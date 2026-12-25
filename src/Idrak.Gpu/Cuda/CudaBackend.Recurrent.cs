// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// One step of an LSTM or GRU cell and its gradient (PtxKernels.Recurrent.cs): one thread per (row, unit), one launch per
// step. A storage the caller leaves out is passed as another valid pointer with its flag clear; the kernels never touch it.
// The step kernels take the recurrent product inside: a block per row and 32 units, its warps the product's slices, as
// many as the device's reported block size allows (up to PtxKernels.MaxStepSlices; at least one a term). Sizes past
// 32-bit indices return false, and callers run the cell kernels after a product. The sequence kernels run every step of
// the step kernels in one cooperative launch, a grid barrier between steps; while a graph is captured they return false
// and callers take the step kernels.
internal sealed unsafe partial class CudaBackend : IRecurrentKernels
{
    bool IRecurrentKernels.TryLstmCell(Storage projected, Storage recurrent, Storage cell, Storage hidden, Storage output, Storage? gates, Storage? cells,
        int step, int steps, int batch, int hiddenSize)
    {
        if (TooLarge(batch, steps, 4 * hiddenSize))
        {
            return false;
        }

        int flags = (gates is null ? 0 : 1) | (cells is null ? 0 : 2);
        Launch1D(_k.LstmCellF32, batch * hiddenSize, P(projected), P(recurrent), P(cell), P(hidden), P(output), P(gates ?? output), P(cells ?? output),
            U(step), U(steps), U(hiddenSize), U(flags), U(batch * hiddenSize));
        return true;
    }

    bool IRecurrentKernels.TryLstmCellBackward(Storage gates, Storage cells, Storage? dOutput, Storage dHidden, Storage dCell, Storage dGates, Storage dStep,
        int step, int previous, int steps, int batch, int hiddenSize)
    {
        if (TooLarge(batch, steps, 4 * hiddenSize))
        {
            return false;
        }

        int flags = (dOutput is null ? 0 : 1) | (previous >= 0 ? 2 : 0);
        Launch1D(_k.LstmCellBwdF32, batch * hiddenSize, P(gates), P(cells), P(dOutput ?? cells), P(dHidden), P(dCell), P(dGates), P(dStep),
            U(step), U(previous), U(steps), U(hiddenSize), U(flags), U(batch * hiddenSize));
        return true;
    }

    bool IRecurrentKernels.TryGruCell(Storage projected, Storage recurrent, Storage? hiddenBias, Storage hidden, Storage output, Storage? gates,
        int step, int steps, int batch, int hiddenSize)
    {
        if (TooLarge(batch, steps, 4 * hiddenSize))
        {
            return false;
        }

        int flags = (hiddenBias is null ? 0 : 1) | (gates is null ? 0 : 2);
        if (hiddenBias is not null && StoredOperands(hiddenBias) is { } stored)
        {
            // A candidate bias kept as stored: its type's cell kernel, which reads it through its type; else the composed steps.
            if (!stored.Loaded)
            {
                return false;
            }

            Launch1D(stored.GruCell, batch * hiddenSize, P(projected), P(recurrent), P(hiddenBias), P(hidden), P(output), P(gates ?? output),
                U(step), U(steps), U(hiddenSize), U(flags), U(batch * hiddenSize));
            return true;
        }

        Launch1D(_k.GruCellF32, batch * hiddenSize, P(projected), P(recurrent), P(hiddenBias ?? recurrent), P(hidden), P(output), P(gates ?? output),
            U(step), U(steps), U(hiddenSize), U(flags), U(batch * hiddenSize));
        return true;
    }

    bool IRecurrentKernels.TryGruCellBackward(Storage gates, Storage output, Storage? dOutput, Storage dHidden, Storage dGates, Storage dRecurrent, Storage dStep,
        int step, int previous, int steps, int batch, int hiddenSize)
    {
        if (TooLarge(batch, steps, 4 * hiddenSize))
        {
            return false;
        }

        int flags = (dOutput is null ? 0 : 1) | (previous >= 0 ? 2 : 0);
        Launch1D(_k.GruCellBwdF32, batch * hiddenSize, P(gates), P(output), P(dOutput ?? output), P(dHidden), P(dGates), P(dRecurrent), P(dStep),
            U(step), U(previous), U(steps), U(hiddenSize), U(flags), U(batch * hiddenSize));
        return true;
    }

    bool IRecurrentKernels.TryLstmStep(Storage projected, Storage weights, Storage cell, Storage output, Storage? gates, Storage? cells, int step,
        int previous, int steps, int batch, int hiddenSize)
    {
        if (!StepRuns(batch, steps, hiddenSize, 4) || StoredOperands(weights) is not null)
        {
            return false;                                                   // weights kept as stored: the cell kernels after the product
        }

        int flags = (gates is null ? 0 : 1) | (cells is null ? 0 : 2) | (previous >= 0 ? 4 : 0);
        LaunchStep(_k.LstmStepF32, batch, hiddenSize, P(projected), P(weights), P(cell), P(output), P(gates ?? output), P(cells ?? output), U(step),
            U(Math.Max(previous, 0)), U(steps), U(hiddenSize), U(flags));
        return true;
    }

    bool IRecurrentKernels.TryLstmStepBackward(Storage gates, Storage cells, Storage? dOutput, Storage weightsT, Storage dCell, Storage dGates, int step,
        int next, int previous, int steps, int batch, int hiddenSize)
    {
        if (!StepRuns(batch, steps, hiddenSize, 4))
        {
            return false;
        }

        int flags = (dOutput is null ? 0 : 1) | (previous >= 0 ? 2 : 0) | (next >= 0 ? 4 : 0);
        LaunchStep(_k.LstmStepBwdF32, batch, hiddenSize, P(gates), P(cells), P(dOutput ?? cells), P(weightsT), P(dCell), P(dGates), U(step),
            U(Math.Max(next, 0)), U(Math.Max(previous, 0)), U(steps), U(hiddenSize), U(flags));
        return true;
    }

    bool IRecurrentKernels.TryGruStep(Storage projected, Storage weights, Storage? hiddenBias, Storage output, Storage? gates, int step, int previous,
        int steps, int batch, int hiddenSize)
    {
        // Weights or a candidate bias kept as stored: the cell kernels after the product (which reads them through their type).
        if (!StepRuns(batch, steps, hiddenSize, 4) || StoredOperands(weights) is not null || hiddenBias is not null && StoredOperands(hiddenBias) is not null)
        {
            return false;
        }

        int flags = (hiddenBias is null ? 0 : 1) | (gates is null ? 0 : 2) | (previous >= 0 ? 4 : 0);
        LaunchStep(_k.GruStepF32, batch, hiddenSize, P(projected), P(weights), P(hiddenBias ?? weights), P(output), P(gates ?? output), U(step),
            U(Math.Max(previous, 0)), U(steps), U(hiddenSize), U(flags));
        return true;
    }

    bool IRecurrentKernels.TryGruStepBackward(Storage gates, Storage output, Storage? dOutput, Storage weightsT, Storage dHidden, Storage dGates,
        Storage dRecurrent, int step, int next, int previous, int steps, int batch, int hiddenSize)
    {
        if (!StepRuns(batch, steps, hiddenSize, 4))
        {
            return false;
        }

        int flags = (dOutput is null ? 0 : 1) | (previous >= 0 ? 2 : 0) | (next >= 0 ? 4 : 0);
        LaunchStep(_k.GruStepBwdF32, batch, hiddenSize, P(gates), P(output), P(dOutput ?? output), P(weightsT), P(dHidden), P(dGates), P(dRecurrent),
            U(step), U(Math.Max(next, 0)), U(Math.Max(previous, 0)), U(steps), U(hiddenSize), U(flags));
        return true;
    }

    bool IRecurrentKernels.TryLstmSequence(Storage projected, Storage weights, Storage cell, Storage output, Storage? gates, Storage? cells, int steps,
        int batch, int hiddenSize, bool reverse)
    {
        if (!SequenceRuns(_lstmSeq, batch, steps, hiddenSize) || StoredOperands(weights) is not null)
        {
            return false;
        }

        int flags = (gates is null ? 0 : 1) | (cells is null ? 0 : 2) | (reverse ? PtxKernels.SequenceReverse : 0);
        LaunchSequence(_lstmSeq, batch, steps, hiddenSize, P(projected), P(weights), P(cell), P(output), P(gates ?? output), P(cells ?? output), _gridBarrier,
            U(steps), U(hiddenSize), U(flags), U(batch));
        return true;
    }

    bool IRecurrentKernels.TryLstmSequenceBackward(Storage gates, Storage cells, Storage? dOutput, Storage weightsT, Storage dCell, Storage dGates, int steps,
        int batch, int hiddenSize, bool reverse)
    {
        if (!SequenceRuns(_lstmSeqBwd, batch, steps, hiddenSize))
        {
            return false;
        }

        int flags = (dOutput is null ? 0 : 1) | (reverse ? PtxKernels.SequenceReverse : 0);
        LaunchSequence(_lstmSeqBwd, batch, steps, hiddenSize, P(gates), P(cells), P(dOutput ?? cells), P(weightsT), P(dCell), P(dGates), _gridBarrier,
            U(steps), U(hiddenSize), U(flags), U(batch));
        return true;
    }

    bool IRecurrentKernels.TryGruSequence(Storage projected, Storage weights, Storage? hiddenBias, Storage output, Storage? gates, int steps, int batch,
        int hiddenSize, bool reverse)
    {
        if (!SequenceRuns(_gruSeq, batch, steps, hiddenSize) || StoredOperands(weights) is not null || hiddenBias is not null && StoredOperands(hiddenBias) is not null)
        {
            return false;
        }

        int flags = (hiddenBias is null ? 0 : 1) | (gates is null ? 0 : 2) | (reverse ? PtxKernels.SequenceReverse : 0);
        LaunchSequence(_gruSeq, batch, steps, hiddenSize, P(projected), P(weights), P(hiddenBias ?? weights), P(output), P(gates ?? output), _gridBarrier,
            U(steps), U(hiddenSize), U(flags), U(batch));
        return true;
    }

    bool IRecurrentKernels.TryGruSequenceBackward(Storage gates, Storage output, Storage? dOutput, Storage weightsT, Storage dHidden, Storage dGates,
        Storage dRecurrent, int steps, int batch, int hiddenSize, bool reverse)
    {
        if (!SequenceRuns(_gruSeqBwd, batch, steps, hiddenSize))
        {
            return false;
        }

        int flags = (dOutput is null ? 0 : 1) | (reverse ? PtxKernels.SequenceReverse : 0);
        LaunchSequence(_gruSeqBwd, batch, steps, hiddenSize, P(gates), P(output), P(dOutput ?? output), P(weightsT), P(dHidden), P(dGates), P(dRecurrent),
            _gridBarrier, U(steps), U(hiddenSize), U(flags), U(batch));
        return true;
    }

    // The kernels index in 32 bits: sequences past that are left to the composed steps (batch 0 only asks, and is never too large).
    private static bool TooLarge(int batch, int steps, int width) => (long)batch * steps * width > int.MaxValue;

    // Whether a step kernel runs these sizes (batch 0 asks without launching): a warp for each of its terms in a block the
    // device allows, and every index in 32 bits (the sequences, and the weights [H, G·H]).
    private bool StepRuns(int batch, int steps, int hiddenSize, int gates) =>
        StepSlices >= 4 && !TooLarge(batch, steps, gates * hiddenSize) && (long)hiddenSize * gates * hiddenSize <= int.MaxValue;

    // The step kernels' slices: the warps of the largest block the device reports, up to PtxKernels.MaxStepSlices.
    private int StepSlices => Math.Min(PtxKernels.MaxStepSlices, _limits.MaxThreadsPerBlock / 32);

    // Whether a sequence kernel runs these sizes: the step kernel's sizes, a device that launches cooperatively (the grid
    // barrier, allocated once), no graph being captured (the steps are left to the step kernels then), and room for at
    // least one block of the step kernel's width on each multiprocessor as the device reports it.
    private bool SequenceRuns(SequenceKernel kernel, int batch, int steps, int hiddenSize) =>
        _gridBarrier != 0 && _captureFree is null && StepRuns(batch, steps, hiddenSize, 4) && kernel.Blocks > 0;

    // A sequence kernel with the blocks of it resident at once (the occupancy the device reports for its block, times the
    // multiprocessors): the most its cooperative launch may take; `Error`: the occupancy query's result.
    private sealed record SequenceKernel(CudaFunction Function, int Blocks, int Error);

    // The sequence kernels, each with its resident blocks asked once as the main module loads (SequenceKernelOf).
    private readonly SequenceKernel _lstmSeq, _lstmSeqBwd, _gruSeq, _gruSeqBwd;

    private SequenceKernel SequenceKernelOf(CudaFunction function)
    {
        int result = cuOccupancyMaxActiveBlocksPerMultiprocessor(out int perMultiprocessor, function, 32 * StepSlices, 0);
        return new SequenceKernel(function, result == 0 ? perMultiprocessor * _limits.Multiprocessors : 0, result);
    }

    /// <summary>Why the sequence kernels do not run on this device (null when they do): for tests and diagnostics.</summary>
    internal string? SequenceUnavailable =>
        !_limits.CooperativeLaunch ? "the device does not report cooperative launches"
        : _gridBarrier == 0 ? "the grid barrier's two words could not be allocated"
        : _lstmSeq.Blocks <= 0
            ? $"the occupancy query gives {_lstmSeq.Blocks} resident blocks of {32 * StepSlices} threads ({(_lstmSeq.Error == 0 ? "no error" : CudaDriver.Describe(_lstmSeq.Error))})"
            : null;

    // The sequence kernels' grid barrier: two words (arrivals, generation) the kernels leave at 0 and the generation
    // they advance; one launch at a time on the backend's stream, so one barrier serves every launch. 0 when the device
    // does not launch cooperatively (or the words could not be had).
    private ulong _gridBarrier;

    // Allocates the grid barrier once, when the device launches cooperatively (called once the kernels are loaded).
    private void SequenceBarrier()
    {
        if (_limits.CooperativeLaunch && TakeFromDriver(out ulong barrier, 8) == 0)
        {
            Check(cuMemsetD32(barrier, 0, 2), nameof(cuMemsetD32));
            _gridBarrier = barrier;
        }
    }

    // A sequence kernel over `batch` rows of H units: every block resident (cooperative), as many as the items of a step
    // (batch · ⌈H / 32⌉) up to what the device holds at once, each the step kernel's block (nothing to launch for no rows,
    // steps or units).
    private void LaunchSequence(SequenceKernel kernel, int batch, int steps, int hiddenSize, params ReadOnlySpan<ulong> args)
    {
        if (batch > 0 && steps > 0 && hiddenSize > 0)
        {
            int items = batch * ((hiddenSize + 31) / 32);
            Launch(new LaunchSettings(Cooperative: true), kernel.Function, (uint)Math.Min(items, kernel.Blocks), 1, (uint)(32 * StepSlices), 1, args);
        }
    }

    // A step kernel over `batch` rows of H units: grid x = batch · ⌈H / 32⌉, a block of StepSlices warps (nothing to launch
    // for batch 0).
    private void LaunchStep(CudaFunction kernel, int batch, int hiddenSize, params ReadOnlySpan<ulong> args)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            Launch(kernel, (uint)(batch * ((hiddenSize + 31) / 32)), 1, (uint)(32 * StepSlices), 1, args);
        }
    }
}
