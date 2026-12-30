// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Text;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// The operations over a state carried along a sequence (PtxKernels.Sequences.cs): a whole run of steps in one launch, its
// state updated on the device, so a decoding step through them is captured in a CUDA graph. Shapes past the kernels' 32-bit
// indices take the host fallback.
internal sealed unsafe partial class CudaBackend
{
    // The recurrence's kernel for each key size met, written and compiled the first time (one thread compiles, others wait).
    private readonly ConcurrentDictionary<int, Lazy<IntPtr>> _gatedDelta = new();

    public override void GatedDeltaKernel(Storage queries, Storage keys, Storage values, Storage decay, Storage rate, Storage state, Storage output, int batch,
        int steps, int keyHeads, int heads, int keyDim, int valueDim, int keyRun)
    {
        long columns = (long)batch * heads * valueDim;
        if (batch <= 0 || steps <= 0)
        {
            return;
        }

        if (columns > int.MaxValue || (long)batch * heads * keyDim > int.MaxValue || (long)batch * steps * Math.Max(heads, keyHeads) > int.MaxValue)
        {
            base.GatedDeltaKernel(queries, keys, values, decay, rate, state, output, batch, steps, keyHeads, heads, keyDim, valueDim, keyRun);
            return;
        }

        if (keyDim <= PtxKernels.DeltaKeysHeld)
        {
            Launch1D(GatedDeltaFunction(keyDim), (int)columns, P(queries), P(keys), P(values), P(decay), P(rate), P(state), P(output),
                U(steps), U(keyHeads), U(heads), U(valueDim), U(keyRun), U((int)columns));
            return;
        }

        Launch1D(K("gated_delta_f32"), (int)columns, P(queries), P(keys), P(values), P(decay), P(rate), P(state), P(output),
            U(steps), U(keyHeads), U(heads), U(valueDim), U(keyRun), U(keyDim), U((int)columns));
    }

    private IntPtr GatedDeltaFunction(int keyDim) => (_gatedDelta.TryGetValue(keyDim, out var known) ? known : _gatedDelta.GetOrAdd(keyDim, new Lazy<IntPtr>(() =>
    {
        string name = PtxKernels.GatedDeltaName(keyDim), text = PtxKernels.GatedDeltaHeld(keyDim);
        MakeCurrent();
        IntPtr module = LoadModule(text, name), function;
        fixed (byte* entry = Encoding.ASCII.GetBytes(name + "\0"))
        {
            Check(cuModuleGetFunction(out function, module, entry), $"cuModuleGetFunction({name})");
        }

        AddSignatures([new(function, (name, PtxKernels.ParameterCountsOf(text)[name]))]);
        return function;
    }))).Value;

    public override void SoftplusDecayKernel(Storage input, Storage shift, Storage logRate, Storage output, int rows, int columns)
    {
        long n = (long)rows * columns;
        if (n <= 0)
        {
            return;
        }

        if (n > int.MaxValue)
        {
            base.SoftplusDecayKernel(input, shift, logRate, output, rows, columns);
            return;
        }

        Launch1D(K("softplus_decay_f32"), (int)n, P(input), P(shift), P(logRate), P(output), U(columns), U((int)n));
    }

    public override void CausalDepthwiseKernel(Storage input, Storage history, Storage taps, Storage output, int batch, int steps, int channels, int tapCount, int dilation,
        bool silu)
    {
        long n = (long)batch * steps * channels, before = (tapCount - 1L) * dilation;
        if (n <= 0)
        {
            return;
        }

        if (n > int.MaxValue || batch * before > int.MaxValue || steps + before > int.MaxValue)
        {
            base.CausalDepthwiseKernel(input, history, taps, output, batch, steps, channels, tapCount, dilation, silu);
            return;
        }

        Launch1D(K("causal_depthwise_f32"), (int)n, P(input), P(history), P(taps), P(output), U(steps), U(channels), U(tapCount), U(dilation), U(silu ? 1 : 0), U((int)n));
        if (before > 0)
        {
            Launch1D(K("causal_history_f32"), batch * channels, P(input), P(history), U(steps), U(channels), U((int)before), U(batch * channels));
        }
    }
}
