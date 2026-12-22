// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Devices.Cpu;

// The recurrent layers' kernels (IRecurrentKernels): one time step of an LSTM or GRU cell and its gradient, each written
// once over the float lanes (a row of the batch a row kernel, its units a map), run by the width measured for its shape
// (Rows); the step kernels take the recurrent product first (the float32 product over the previous step's rows read where
// they are, each sum fused in the hidden units' order from zero, or from the gradient it adds to), then the cell; the
// sequence kernels take every step in the step kernels' order, so they give the step kernels' values bit for bit.
internal sealed unsafe partial class CpuBackend : IRecurrentKernels
{
    // Element operations a hidden unit of a step costs (the activations), for the parallel cut-over.
    private const int CellWork = 24;

    // ------------------------------------------------------------------ LSTM

    bool IRecurrentKernels.TryLstmCell(Storage projected, Storage recurrent, Storage cell, Storage hidden, Storage output, Storage? gates, Storage? cells,
        int step, int steps, int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            // Typed projections, recurrent product and cell read through their types a row at a time; a typed cell's new rows
            // written back through its type.
            fixed (float* pp = D(projected), pq = D(recurrent), pc = D(cell), ph = V(hidden), po = V(output), pg = gates is null ? null : V(gates),
                pcs = cells is null ? null : V(cells))
            {
                LstmForward(pp, pq, pc, ph, po, pg, pcs, step, steps, batch, hiddenSize, RecurrentReads.Of(projected, recurrent, cell, hiddenSize, "LstmCell"));
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryLstmStep(Storage projected, Storage weights, Storage cell, Storage output, Storage? gates, Storage? cells, int step, int previous,
        int steps, int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            var buffer = StepBuffer((long)batch * 4 * hiddenSize);
            try
            {
                fixed (float* pp = D(projected), pu = D(weights), pc = D(cell), po = V(output), pg = gates is null ? null : V(gates),
                    pcs = cells is null ? null : V(cells), pr = buffer)
                {
                    LstmStepRun(pp, pu, pc, po, pg, pcs, step, previous, steps, batch, hiddenSize, pr, WeightsType(weights, "LstmStep"),
                        RecurrentReads.Of(projected, null, cell, hiddenSize, "LstmStep"));
                }
            }
            finally
            {
                GiveBack(buffer);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryLstmSequence(Storage projected, Storage weights, Storage cell, Storage output, Storage? gates, Storage? cells, int steps, int batch,
        int hiddenSize, bool reverse)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            var buffer = StepBuffer((long)batch * 4 * hiddenSize);
            try
            {
                fixed (float* pp = D(projected), pu = D(weights), pc = D(cell), po = V(output), pg = gates is null ? null : V(gates),
                    pcs = cells is null ? null : V(cells), pr = buffer)
                {
                    var reads = RecurrentReads.Of(projected, null, cell, hiddenSize, "LstmSequence");
                    for (int i = 0; i < steps; i++)
                    {
                        LstmStepRun(pp, pu, pc, po, pg, pcs, Taken(i, steps, reverse), i == 0 ? -1 : Taken(i - 1, steps, reverse), steps, batch, hiddenSize, pr,
                            WeightsType(weights, "LstmSequence"), reads);
                    }
                }
            }
            finally
            {
                GiveBack(buffer);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryLstmCellBackward(Storage gates, Storage cells, Storage? dOutput, Storage dHidden, Storage dCell, Storage dGates, Storage dStep,
        int step, int previous, int steps, int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            fixed (float* pg = V(gates), pcs = V(cells), pdo = dOutput is null ? null : V(dOutput), pdh = V(dHidden), pdc = V(dCell), pdz = V(dGates),
                pds = V(dStep))
            {
                LstmBackward(pg, pcs, pdo, pdh, hiddenSize, pdc, pdz, pds, step, previous, steps, batch, hiddenSize);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryLstmStepBackward(Storage gates, Storage cells, Storage? dOutput, Storage weightsT, Storage dCell, Storage dGates, int step, int next,
        int previous, int steps, int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            var buffer = StepBuffer((long)batch * hiddenSize);
            try
            {
                fixed (float* pg = V(gates), pcs = V(cells), pdo = dOutput is null ? null : V(dOutput), put = D(weightsT), pdc = V(dCell), pdz = V(dGates),
                    pdh = buffer)
                {
                    LstmStepBackRun(pg, pcs, pdo, put, pdc, pdz, step, next, previous, steps, batch, hiddenSize, pdh, WeightsType(weightsT, "LstmStepBackward"));
                }
            }
            finally
            {
                GiveBack(buffer);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryLstmSequenceBackward(Storage gates, Storage cells, Storage? dOutput, Storage weightsT, Storage dCell, Storage dGates, int steps,
        int batch, int hiddenSize, bool reverse)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            var buffer = StepBuffer((long)batch * hiddenSize);
            try
            {
                fixed (float* pg = V(gates), pcs = V(cells), pdo = dOutput is null ? null : V(dOutput), put = D(weightsT), pdc = V(dCell), pdz = V(dGates),
                    pdh = buffer)
                {
                    for (int i = steps - 1; i >= 0; i--)
                    {
                        LstmStepBackRun(pg, pcs, pdo, put, pdc, pdz, Taken(i, steps, reverse), i == steps - 1 ? -1 : Taken(i + 1, steps, reverse),
                            i == 0 ? -1 : Taken(i - 1, steps, reverse), steps, batch, hiddenSize, pdh, WeightsType(weightsT, "LstmSequenceBackward"));
                    }
                }
            }
            finally
            {
                GiveBack(buffer);
            }
        }

        return true;
    }

    // The step a sequence takes i-th (reverse: from the last).
    private static int Taken(int i, int steps, bool reverse) => reverse ? steps - 1 - i : i;

    // An LSTM step from the recurrent product held in `recurrent` [batch, 4H]; `hidden` [batch, H] or null.
    private static void LstmForward(float* projected, float* recurrent, float* cell, float* hidden, float* output, float* gates, float* cells, int step, int steps,
        int batch, int h, RecurrentReads reads = default) =>
        Rows(CpuLaneSites.LstmCell, new LstmRows(projected, recurrent, cell, hidden, output, gates, cells, step, steps, h, batch, reads), batch, h, CellWork);

    // The step kernel: the previous step's hidden rows (output[n, previous]) through U [H, 4H] into `recurrent` [batch,
    // 4H], then the cell (no product at the first step: the zero initial state). U kept as stored in a type read a value at
    // a time: each value made float32 in registers where the product's step uses it (StoredRowsProduct: the same sums).
    private static void LstmStepRun(float* projected, float* weights, float* cell, float* output, float* gates, float* cells, int step, int previous, int steps,
        int batch, int h, float* recurrent, IElementType? wType = null, RecurrentReads reads = default)
    {
        if (previous < 0)
        {
            new Span<float>(recurrent, batch * 4 * h).Clear();
        }
        else if (wType is null || !StoredRowsProduct(wType, weights, output + (long)previous * h, (long)steps * h, recurrent, batch, 4 * h, h))
        {
            Product(output + (long)previous * h, weights, null, recurrent, 1, batch, 4 * h, h, false, false, 0f, (long)steps * h, bType: wType);
        }

        LstmForward(projected, recurrent, cell, null, output, gates, cells, step, steps, batch, h, reads);
    }

    // The recurrent weights' type where their words hold another type's values (the step's product reads them through it
    // as it packs them), else null.
    private static IElementType? WeightsType(Storage weights, string operation) => NativeFloats(weights) ? null : TypedB(weights, operation);

    // A step's buffer of `count` floats, from the shared pool (given back by the caller).
    private static float[] StepBuffer(long count) => System.Buffers.ArrayPool<float>.Shared.Rent((int)Math.Max(1, count));

    private static void GiveBack(float[] buffer) => System.Buffers.ArrayPool<float>.Shared.Return(buffer);

    // The gradient of an LSTM step with dh read from `dHidden` (`hiddenStride` floats a row); dStep may be null.
    private static void LstmBackward(float* gates, float* cells, float* dOutput, float* dHidden, long hiddenStride, float* dCell, float* dGates, float* dStep, int step,
        int previous, int steps, int batch, int h) =>
        Rows(CpuLaneSites.LstmCellBackward, new LstmBackRows(gates, cells, dOutput, dHidden, hiddenStride, dCell, dGates, dStep, step, previous, steps, h, batch), batch, h, CellWork);

    // The step's gradient: dh = dGates[n, next] · Uᵀ into `dHidden` [batch, H] (0 for the last step taken), then the
    // cell's gradient.
    private static void LstmStepBackRun(float* gates, float* cells, float* dOutput, float* weightsT, float* dCell, float* dGates, int step, int next, int previous,
        int steps, int batch, int h, float* dHidden, IElementType? wType = null)
    {
        if (next >= 0)
        {
            Product(dGates + (long)next * 4 * h, weightsT, null, dHidden, 1, batch, h, 4 * h, false, false, 0f, (long)steps * 4 * h, bType: wType);
        }
        else
        {
            new Span<float>(dHidden, batch * h).Clear();
        }

        LstmBackward(gates, cells, dOutput, dHidden, h, dCell, dGates, null, step, previous, steps, batch, h);
    }

    // Row n: z_k = projected[n, step, k·H + j] + recurrent[n, k·H + j]; i, f, o = σ(z_0, z_1, z_3), g = tanh(z_2);
    // c = f · c_prev + i · g (fused), h = o · tanh(c).
    // A recurrent kernel's typed inputs, each read through its type a row at a time where the row reads it (TypedRanges):
    // the projections, the recurrent product of a cell kernel, the state (an LSTM's cell, a GRU cell's hidden state); a
    // typed state's new row written back through its type (whole groups of its blocks a row).
    private readonly struct RecurrentReads(TypedRanges projected, TypedRanges recurrent, TypedRanges state, IElementType? stateType)
    {
        public readonly TypedRanges Projected = projected, Recurrent = recurrent, State = state;
        public readonly IElementType? StateType = stateType;

        public static RecurrentReads Of(Storage projected, Storage? recurrent, Storage? state, int h, string operation)
        {
            var type = state is null || NativeFloats(state) ? null : state.Type;
            if (type is not null && h % Math.Max(1, type.Description.UnitValues) != 0)
            {
                throw new NotSupportedException($"The CPU's {operation} writes a state of {type.Name} a row of {h} values at a time: rows are not whole groups of its {type.Description.UnitValues}.");
            }

            return new(new TypedRanges(projected, 0, operation), recurrent is null ? default : new TypedRanges(recurrent, 1, operation),
                state is null ? default : new TypedRanges(state, 2, operation), type);
        }

        // Writes a state's new row `values` (h values) as row n of the state's words.
        public void Store(float* words, long n, int h, float* values) =>
            StateType!.Write(new ReadOnlySpan<float>(values, h), new Span<byte>((byte*)words + StateType.ByteCount(n * h), (int)StateType.ByteCount(h)));
    }

    private struct LstmRows(float* projected, float* recurrent, float* cell, float* hidden, float* output, float* gates, float* cells, int step, int steps, int h,
        int batch, RecurrentReads reads = default) : IRowKernel
    {
        private readonly float* _cellIn = cell;
        private float* _cell = cell, _hidden = hidden, _output = output, _gates = gates, _cells = cells;
        private bool _measured;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int n, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            long row = (long)n * steps + step;
            float* p = reads.Projected.At(worker, projected, row * 4 * h, 4 * h) + row * 4 * h, q = reads.Recurrent.At(worker, recurrent, (long)n * 4 * h, 4 * h) + (long)n * 4 * h;
            float* cellIn = reads.State.At(worker, _cellIn, (long)n * h, h) + (long)n * h;
            bool typedState = reads.StateType is not null && !_measured;
            float* cellOut = typedState ? worker.WorkRow(0, h) : _cell + (long)n * h;
            var map = new LstmMap(p, q, cellIn, cellOut, _hidden == null ? null : _hidden + (long)n * h,
                _output + row * h, _gates == null ? null : _gates + row * 4 * h, _cells == null ? null : _cells + row * h, h);
            RowMap<TV, TF, LstmMap>(ref map, h);
            if (typedState)
            {
                reads.Store(_cellIn, n, h, cellOut);
            }
        }

        public void Redirect(ref Scratch scratch)
        {
            _measured = true;
            _cell = scratch.Take((long)batch * h);
            _hidden = _hidden == null ? null : scratch.Take((long)batch * h);
            _output = scratch.Take((long)batch * steps * h);
            _gates = _gates == null ? null : scratch.Take((long)batch * steps * 4 * h);
            _cells = _cells == null ? null : scratch.Take((long)batch * steps * h);
        }
    }

    private struct LstmMap(float* p, float* q, float* cellIn, float* cellOut, float* hidden, float* output, float* gates, float* cells, int h) : IRowMap
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public readonly void Step<TV, TF>(nint j) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            var input = Fn<TV, TF>.Sigmoid(TF.Add(TF.Load(p + j), TF.Load(q + j)));
            var forget = Fn<TV, TF>.Sigmoid(TF.Add(TF.Load(p + h + j), TF.Load(q + h + j)));
            var candidate = Fn<TV, TF>.Tanh(TF.Add(TF.Load(p + 2 * h + j), TF.Load(q + 2 * h + j)));
            var gate = Fn<TV, TF>.Sigmoid(TF.Add(TF.Load(p + 3 * h + j), TF.Load(q + 3 * h + j)));
            var next = TF.Fma(forget, TF.Load(cellIn + j), TF.Mul(input, candidate));
            var state = TF.Mul(gate, Fn<TV, TF>.Tanh(next));
            TF.Store(cellOut + j, next);
            TF.Store(output + j, state);
            if (hidden != null)
            {
                TF.Store(hidden + j, state);
            }

            if (gates != null)
            {
                TF.Store(gates + j, input);
                TF.Store(gates + h + j, forget);
                TF.Store(gates + 2 * h + j, candidate);
                TF.Store(gates + 3 * h + j, gate);
            }

            if (cells != null)
            {
                TF.Store(cells + j, next);
            }
        }
    }

    // Row n of an LSTM step's gradient (Backend.LstmCellBackwardKernel).
    private struct LstmBackRows(float* gates, float* cells, float* dOutput, float* dHidden, long hiddenStride, float* dCell, float* dGates, float* dStep, int step,
        int previous, int steps, int h, int batch) : IRowKernel
    {
        private readonly float* _dCellIn = dCell;
        private float* _dCell = dCell, _dGates = dGates, _dStep = dStep;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int n, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            long row = (long)n * steps + step;
            var map = new LstmBackMap(gates + row * 4 * h, cells + row * h, previous >= 0 ? cells + ((long)n * steps + previous) * h : null,
                dOutput == null ? null : dOutput + row * h, dHidden + n * hiddenStride, _dCellIn + (long)n * h, _dCell + (long)n * h, _dGates + row * 4 * h,
                _dStep == null ? null : _dStep + (long)n * 4 * h, h);
            RowMap<TV, TF, LstmBackMap>(ref map, h);
        }

        public void Redirect(ref Scratch scratch)
        {
            _dCell = scratch.Take((long)batch * h);
            _dGates = scratch.Take((long)batch * steps * 4 * h);
            _dStep = _dStep == null ? null : scratch.Take((long)batch * 4 * h);
        }
    }

    // dh = dHidden + dOutput, t = tanh(c), dc' = dc + dh · o · (1 − t²); dz = (dc'·g·i(1 − i), dc'·c_prev·f(1 − f),
    // dc'·i·(1 − g²), dh·t·o(1 − o)); dCell = dc'·f.
    private struct LstmBackMap(float* g, float* c, float* cPrevious, float* dy, float* dh, float* dcIn, float* dcOut, float* dz, float* ds, int h) : IRowMap
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public readonly void Step<TV, TF>(nint j) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            var one = TF.All(1f);
            TV input = TF.Load(g + j), forget = TF.Load(g + h + j), candidate = TF.Load(g + 2 * h + j), gate = TF.Load(g + 3 * h + j);
            var dState = dy == null ? TF.Load(dh + j) : TF.Add(TF.Load(dh + j), TF.Load(dy + j));
            var t = Fn<TV, TF>.Tanh(TF.Load(c + j));
            var dNext = TF.Fma(TF.Mul(dState, gate), TF.Fma(Fn<TV, TF>.Neg(t), t, one), TF.Load(dcIn + j));
            var before = cPrevious == null ? TF.All(0f) : TF.Load(cPrevious + j);
            var di = TF.Mul(TF.Mul(dNext, candidate), TF.Mul(input, TF.Sub(one, input)));
            var df = TF.Mul(TF.Mul(dNext, before), TF.Mul(forget, TF.Sub(one, forget)));
            var dg = TF.Mul(TF.Mul(dNext, input), TF.Fma(Fn<TV, TF>.Neg(candidate), candidate, one));
            var dO = TF.Mul(TF.Mul(dState, t), TF.Mul(gate, TF.Sub(one, gate)));
            TF.Store(dcOut + j, TF.Mul(dNext, forget));
            TF.Store(dz + j, di);
            TF.Store(dz + h + j, df);
            TF.Store(dz + 2 * h + j, dg);
            TF.Store(dz + 3 * h + j, dO);
            if (ds != null)
            {
                TF.Store(ds + j, di);
                TF.Store(ds + h + j, df);
                TF.Store(ds + 2 * h + j, dg);
                TF.Store(ds + 3 * h + j, dO);
            }
        }
    }

    // ------------------------------------------------------------------ GRU

    bool IRecurrentKernels.TryGruCell(Storage projected, Storage recurrent, Storage? hiddenBias, Storage hidden, Storage output, Storage? gates, int step, int steps,
        int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            // Typed projections, recurrent product and hidden state read through their types a row at a time (the bias once);
            // a typed state's new rows written back through its type.
            fixed (float* pp = D(projected), pq = D(recurrent), wb = hiddenBias is null ? null : D(hiddenBias), ph = D(hidden), po = V(output),
                pg = gates is null ? null : V(gates))
            {
                var run = new GruCellRun(pp, pq, ph, po, pg, step, steps, batch, hiddenSize, RecurrentReads.Of(projected, recurrent, hidden, hiddenSize, "GruCell"));
                WithGruBias(hiddenBias, wb, hiddenSize, "GruCell", ref run);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryGruStep(Storage projected, Storage weights, Storage? hiddenBias, Storage output, Storage? gates, int step, int previous, int steps,
        int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            var buffer = StepBuffer((long)batch * 3 * hiddenSize);
            try
            {
                fixed (float* pp = D(projected), pu = D(weights), wb = hiddenBias is null ? null : D(hiddenBias), po = V(output), pg = gates is null ? null : V(gates),
                    pr = buffer)
                {
                    var run = new GruStepsRun(pp, pu, po, pg, step, previous, 1, false, steps, batch, hiddenSize, pr, WeightsType(weights, "GruStep"),
                        RecurrentReads.Of(projected, null, null, hiddenSize, "GruStep"));
                    WithGruBias(hiddenBias, wb, hiddenSize, "GruStep", ref run);
                }
            }
            finally
            {
                GiveBack(buffer);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryGruSequence(Storage projected, Storage weights, Storage? hiddenBias, Storage output, Storage? gates, int steps, int batch,
        int hiddenSize, bool reverse)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            var buffer = StepBuffer((long)batch * 3 * hiddenSize);
            try
            {
                fixed (float* pp = D(projected), pu = D(weights), wb = hiddenBias is null ? null : D(hiddenBias), po = V(output), pg = gates is null ? null : V(gates),
                    pr = buffer)
                {
                    var run = new GruStepsRun(pp, pu, po, pg, -1, -1, steps, reverse, steps, batch, hiddenSize, pr, WeightsType(weights, "GruSequence"),
                        RecurrentReads.Of(projected, null, null, hiddenSize, "GruSequence"));
                    WithGruBias(hiddenBias, wb, hiddenSize, "GruSequence", ref run);
                }
            }
            finally
            {
                GiveBack(buffer);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryGruCellBackward(Storage gates, Storage output, Storage? dOutput, Storage dHidden, Storage dGates, Storage dRecurrent, Storage dStep,
        int step, int previous, int steps, int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            fixed (float* pg = V(gates), po = V(output), pdo = dOutput is null ? null : V(dOutput), pdh = V(dHidden), pdz = V(dGates), pdr = V(dRecurrent),
                pds = V(dStep))
            {
                GruBackward(pg, po, pdo, pdh, pdz, pdr, pds, step, previous, steps, batch, hiddenSize);
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryGruStepBackward(Storage gates, Storage output, Storage? dOutput, Storage weightsT, Storage dHidden, Storage dGates, Storage dRecurrent,
        int step, int next, int previous, int steps, int batch, int hiddenSize)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            fixed (float* pg = V(gates), po = V(output), pdo = dOutput is null ? null : V(dOutput), put = D(weightsT), pdh = V(dHidden), pdz = V(dGates),
                pdr = V(dRecurrent))
            {
                GruStepBackRun(pg, po, pdo, put, pdh, pdz, pdr, step, next, previous, steps, batch, hiddenSize, WeightsType(weightsT, "GruStepBackward"));
            }
        }

        return true;
    }

    bool IRecurrentKernels.TryGruSequenceBackward(Storage gates, Storage output, Storage? dOutput, Storage weightsT, Storage dHidden, Storage dGates,
        Storage dRecurrent, int steps, int batch, int hiddenSize, bool reverse)
    {
        if (batch > 0 && hiddenSize > 0)
        {
            fixed (float* pg = V(gates), po = V(output), pdo = dOutput is null ? null : V(dOutput), put = D(weightsT), pdh = V(dHidden), pdz = V(dGates),
                pdr = V(dRecurrent))
            {
                for (int i = steps - 1; i >= 0; i--)
                {
                    GruStepBackRun(pg, po, pdo, put, pdh, pdz, pdr, Taken(i, steps, reverse), i == steps - 1 ? -1 : Taken(i + 1, steps, reverse),
                        i == 0 ? -1 : Taken(i - 1, steps, reverse), steps, batch, hiddenSize, WeightsType(weightsT, "GruSequenceBackward"));
                }
            }
        }

        return true;
    }

    // A GRU step from the recurrent product in `recurrent` [batch, 3H]: the previous state read from `hiddenIn` (`stride`
    // floats a row; null: 0), the new one written to `hiddenOut` [batch, H] (or null) and output[n, step].
    private static void GruForward<TB>(float* projected, float* recurrent, TB bias, bool biased, float* hiddenIn, long stride, float* hiddenOut, float* output,
        float* gates, int step, int steps, int batch, int h, RecurrentReads reads = default) where TB : struct, IVectorRead =>
        Rows(CpuLaneSites.GruCell, new GruRows<TB>(projected, recurrent, bias, biased, hiddenIn, stride, hiddenOut, output, gates, step, steps, h, batch, reads), batch, h, CellWork);

    // The step kernel: the previous step's rows (output[n, previous]) through U [H, 3H] into `recurrent` [batch, 3H], then
    // the cell reading them as the previous state (none at the first step). U kept as stored in a type read a value at a
    // time: each value made float32 in registers where the product's step uses it (StoredRowsProduct: the same sums).
    private static void GruStepRun<TB>(float* projected, float* weights, TB bias, bool biased, float* output, float* gates, int step, int previous, int steps,
        int batch, int h, float* recurrent, IElementType? wType = null, RecurrentReads reads = default) where TB : struct, IVectorRead
    {
        float* before = null;
        if (previous >= 0)
        {
            before = output + (long)previous * h;
            if (wType is null || !StoredRowsProduct(wType, weights, before, (long)steps * h, recurrent, batch, 3 * h, h))
            {
                Product(before, weights, null, recurrent, 1, batch, 3 * h, h, false, false, 0f, (long)steps * h, bType: wType);
            }
        }
        else
        {
            new Span<float>(recurrent, batch * 3 * h).Clear();
        }

        GruForward(projected, recurrent, bias, biased, before, (long)steps * h, null, output, gates, step, steps, batch, h, reads);
    }

    // A GRU kernel's run over its candidate bias's read (TB; `biased` false: none).
    private interface IGruRun
    {
        void Run<TB>(TB bias, bool biased) where TB : struct, IVectorRead;
    }

    // The GRU kernels' candidate bias read where the step uses it: none, float32's own words, a bias kept as stored made
    // float32 in registers by its element read (WithVector), never read into a buffer; a type not read so through TypedInput.
    private static void WithGruBias<TU>(Storage? hiddenBias, float* words, int hiddenSize, string operation, ref TU run) where TU : struct, IGruRun
    {
        if (hiddenBias is null)
        {
            run.Run(new FloatVector(null), false);
            return;
        }

        if (StoredOperand(hiddenBias))
        {
            var bridge = new GruBias<TU>(run);
            if (WithVector(hiddenBias, (byte*)words, ref bridge))
            {
                return;
            }
        }

        using var bias = new TypedInput(hiddenBias, words, 3, hiddenSize, operation);
        run.Run(new FloatVector(bias.Range(0, hiddenSize)), true);
    }

    private readonly struct GruBias<TU>(TU run) : IVectorUser where TU : struct, IGruRun
    {
        public bool Run<TG>(TG vector) where TG : struct, IVectorRead
        {
            run.Run(vector, true);
            return true;
        }
    }

    // GruCell's run: the cell from the recurrent product.
    private readonly struct GruCellRun(float* projected, float* recurrent, float* hidden, float* output, float* gates, int step, int steps, int batch, int h,
        RecurrentReads reads) : IGruRun
    {
        public void Run<TB>(TB bias, bool biased) where TB : struct, IVectorRead =>
            GruForward(projected, recurrent, bias, biased, hidden, h, hidden, output, gates, step, steps, batch, h, reads);
    }

    // GruStep's run (one step: `step`, `previous`) or GruSequence's (`count` steps from the first, or the last when `reverse`).
    private readonly struct GruStepsRun(float* projected, float* weights, float* output, float* gates, int step, int previous, int count, bool reverse, int steps,
        int batch, int h, float* recurrent, IElementType? wType, RecurrentReads reads) : IGruRun
    {
        public void Run<TB>(TB bias, bool biased) where TB : struct, IVectorRead
        {
            if (step >= 0)
            {
                GruStepRun(projected, weights, bias, biased, output, gates, step, previous, steps, batch, h, recurrent, wType, reads);
                return;
            }

            for (int i = 0; i < count; i++)
            {
                GruStepRun(projected, weights, bias, biased, output, gates, Taken(i, steps, reverse), i == 0 ? -1 : Taken(i - 1, steps, reverse), steps, batch, h,
                    recurrent, wType, reads);
            }
        }
    }

    private static void GruBackward(float* gates, float* output, float* dOutput, float* dHidden, float* dGates, float* dRecurrent, float* dStep, int step, int previous,
        int steps, int batch, int h) =>
        Rows(CpuLaneSites.GruCellBackward, new GruBackRows(gates, output, dOutput, dHidden, dGates, dRecurrent, dStep, step, previous, steps, h, batch), batch, h, CellWork);

    // The step's gradient: dHidden += dRecurrent[n, next] · Uᵀ (each sum from dHidden, the terms fused in order; none for
    // the last step taken), then the cell's gradient, which overwrites dHidden with the direct part dh · u.
    private static void GruStepBackRun(float* gates, float* output, float* dOutput, float* weightsT, float* dHidden, float* dGates, float* dRecurrent, int step,
        int next, int previous, int steps, int batch, int h, IElementType? wType = null)
    {
        if (next >= 0)
        {
            Product(dRecurrent + (long)next * 3 * h, weightsT, null, dHidden, 1, batch, h, 3 * h, false, false, 1f, (long)steps * 3 * h, bType: wType);
        }

        GruBackward(gates, output, dOutput, dHidden, dGates, dRecurrent, null, step, previous, steps, batch, h);
    }

    // Row n: r = σ(p_0 + q_0), u = σ(p_1 + q_1), a = q_2 + bias, c = tanh(p_2 + r · a) (fused), h = (1 − u) · c + u · h_prev.
    private struct GruRows<TB>(float* projected, float* recurrent, TB bias, bool biased, float* hiddenIn, long stride, float* hiddenOut, float* output, float* gates,
        int step, int steps, int h, int batch, RecurrentReads reads = default) : IRowKernel where TB : struct, IVectorRead
    {
        private float* _hidden = hiddenOut, _output = output, _gates = gates;
        private bool _measured;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int n, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            long row = (long)n * steps + step;
            float* p = reads.Projected.At(worker, projected, row * 3 * h, 3 * h) + row * 3 * h, q = reads.Recurrent.At(worker, recurrent, (long)n * 3 * h, 3 * h) + (long)n * 3 * h;
            float* before = hiddenIn == null ? null : reads.State.At(worker, hiddenIn, n * stride, h) + n * stride;
            bool typedState = reads.StateType is not null && _hidden != null && !_measured;
            float* after = _hidden == null ? null : typedState ? worker.WorkRow(0, h) : _hidden + (long)n * h;
            var map = new GruMap<TB>(p, q, bias, biased, before, after, _output + row * h, _gates == null ? null : _gates + row * 4 * h, h);
            RowMap<TV, TF, GruMap<TB>>(ref map, h);
            if (typedState)
            {
                reads.Store(_hidden, n, h, after);
            }
        }

        public void Redirect(ref Scratch scratch)
        {
            _measured = true;
            _hidden = _hidden == null ? null : scratch.Take((long)batch * h);
            _output = scratch.Take((long)batch * steps * h);
            _gates = _gates == null ? null : scratch.Take((long)batch * steps * 4 * h);
        }
    }

    // The candidate bias read through TB (`biased`; float32's words where they lie, or kept as stored in registers).
    private struct GruMap<TB>(float* p, float* q, TB bias, bool biased, float* hiddenIn, float* hiddenOut, float* output, float* gates, int h) : IRowMap
        where TB : struct, IVectorRead
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public readonly void Step<TV, TF>(nint j) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            var reset = Fn<TV, TF>.Sigmoid(TF.Add(TF.Load(p + j), TF.Load(q + j)));
            var update = Fn<TV, TF>.Sigmoid(TF.Add(TF.Load(p + h + j), TF.Load(q + h + j)));
            var term = !biased ? TF.Load(q + 2 * h + j) : TF.Add(TF.Load(q + 2 * h + j), bias.At<TV, TF>(j));
            var candidate = Fn<TV, TF>.Tanh(TF.Fma(reset, term, TF.Load(p + 2 * h + j)));
            var before = hiddenIn == null ? TF.All(0f) : TF.Load(hiddenIn + j);
            var state = TF.Fma(update, before, TF.Mul(TF.Sub(TF.All(1f), update), candidate));
            TF.Store(output + j, state);
            if (hiddenOut != null)
            {
                TF.Store(hiddenOut + j, state);
            }

            if (gates != null)
            {
                TF.Store(gates + j, reset);
                TF.Store(gates + h + j, update);
                TF.Store(gates + 2 * h + j, candidate);
                TF.Store(gates + 3 * h + j, term);
            }
        }
    }

    // Row n of a GRU step's gradient (Backend.GruCellBackwardKernel).
    private struct GruBackRows(float* gates, float* output, float* dOutput, float* dHidden, float* dGates, float* dRecurrent, float* dStep, int step, int previous,
        int steps, int h, int batch) : IRowKernel
    {
        private readonly float* _dHiddenIn = dHidden;
        private float* _dHidden = dHidden, _dGates = dGates, _dRecurrent = dRecurrent, _dStep = dStep;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public readonly void Row<TV, TF>(int n, CpuWorker worker) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            long row = (long)n * steps + step;
            var map = new GruBackMap(gates + row * 4 * h, previous >= 0 ? output + ((long)n * steps + previous) * h : null, dOutput == null ? null : dOutput + row * h,
                _dHiddenIn + (long)n * h, _dHidden + (long)n * h, _dGates + row * 3 * h, _dRecurrent + row * 3 * h, _dStep == null ? null : _dStep + (long)n * 3 * h, h);
            RowMap<TV, TF, GruBackMap>(ref map, h);
        }

        public void Redirect(ref Scratch scratch)
        {
            _dHidden = scratch.Take((long)batch * h);
            _dGates = scratch.Take((long)batch * steps * 3 * h);
            _dRecurrent = scratch.Take((long)batch * steps * 3 * h);
            _dStep = _dStep == null ? null : scratch.Take((long)batch * 3 * h);
        }
    }

    // dh = dHidden + dOutput, dc = dh · (1 − u) · (1 − c²); dp = (dc·a·r(1 − r), dh·(h_prev − c)·u(1 − u), dc),
    // dq = (dp_0, dp_1, dc·r); dHidden = dh·u.
    private struct GruBackMap(float* g, float* hPrevious, float* dy, float* dhIn, float* dhOut, float* dp, float* dq, float* ds, int h) : IRowMap
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public readonly void Step<TV, TF>(nint j) where TV : unmanaged where TF : struct, IFloats<TV>
        {
            var one = TF.All(1f);
            TV reset = TF.Load(g + j), update = TF.Load(g + h + j), candidate = TF.Load(g + 2 * h + j), term = TF.Load(g + 3 * h + j);
            var dState = dy == null ? TF.Load(dhIn + j) : TF.Add(TF.Load(dhIn + j), TF.Load(dy + j));
            var before = hPrevious == null ? TF.All(0f) : TF.Load(hPrevious + j);
            var dc = TF.Mul(TF.Mul(dState, TF.Sub(one, update)), TF.Fma(Fn<TV, TF>.Neg(candidate), candidate, one));
            var dr = TF.Mul(TF.Mul(dc, term), TF.Mul(reset, TF.Sub(one, reset)));
            var du = TF.Mul(TF.Mul(dState, TF.Sub(before, candidate)), TF.Mul(update, TF.Sub(one, update)));
            var dt = TF.Mul(dc, reset);
            TF.Store(dhOut + j, TF.Mul(dState, update));
            TF.Store(dp + j, dr);
            TF.Store(dp + h + j, du);
            TF.Store(dp + 2 * h + j, dc);
            TF.Store(dq + j, dr);
            TF.Store(dq + h + j, du);
            TF.Store(dq + 2 * h + j, dt);
            if (ds != null)
            {
                TF.Store(ds + j, dr);
                TF.Store(ds + h + j, du);
                TF.Store(ds + 2 * h + j, dt);
            }
        }
    }
}
