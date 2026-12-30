// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using Idrak.Abstraction.Devices;

namespace Idrak.Gpu.Hip;

// The operations over a state carried along a sequence on HIP's GCN kernels (GcnKernels.Sequences.cs), as CUDA's
// CudaBackend.Sequences.cs: a whole run of steps in one launch, its state updated on the device. The recurrence's kernel is
// written for a key size the first time it is met and loaded as a stored type's is (HipBackend.Plugins.cs: assembled for
// the device's target, its code object kept in the kernel cache). Shapes past the kernels' 32-bit counts, and unavailable
// kernels, take the host fallback.
internal sealed unsafe partial class HipBackend
{
    // The recurrence's kernel for each key size met (one thread loads it, others wait). Every step of a decoding asks for it:
    // what loads it is made only for a size not met yet (rule 77).
    private readonly ConcurrentDictionary<int, Lazy<GcnFunction>> _gatedDelta = new();

    private GcnFunction GatedDeltaFunction(int keyDim) => _gatedDelta.GetOrAdd(keyDim, static (size, backend) => new Lazy<GcnFunction>(() =>
    {
        var source = GcnKernels.GatedDelta(size);
        lock (backend._pluginLock)
        {
            return backend.LoadPlugin(new GcnKernel(Encoding.UTF8.GetString(source.Text), source.Name), HipKernelCache.FromEnvironment());
        }
    }), this).Value;

    public override void GatedDeltaKernel(Storage queries, Storage keys, Storage values, Storage decay, Storage rate, Storage state, Storage output, int batch,
        int steps, int keyHeads, int heads, int keyDim, int valueDim, int keyRun)
    {
        if (batch <= 0 || steps <= 0)
        {
            return;
        }

        // The kernel's addresses are 64-bit; what it counts in 32 bits: the bytes of a step and of a memory, the rows of a run.
        long parts = ((long)valueDim + GcnKernels.DeltaColumns - 1) / GcnKernels.DeltaColumns, units = (long)batch * heads * parts;
        if (!KernelSizes([(long)heads * valueDim, (long)keyHeads * keyDim, (long)keyDim * valueDim], [keyHeads, heads, keyDim, valueDim, keyRun])
            || (long)batch * steps * Math.Max(heads, keyHeads) > int.MaxValue || (long)batch * heads * keyDim > int.MaxValue || units > int.MaxValue || KernelSet is null)
        {
            base.GatedDeltaKernel(queries, keys, values, decay, rate, state, output, batch, steps, keyHeads, heads, keyDim, valueDim, keyRun);
            return;
        }

        var function = GatedDeltaFunction(keyDim);
        const int Waves = GcnKernels.RowThreads / GcnKernels.DeltaColumns;
        long most = (long)Math.Min(DeviceLimits.MaxGridDimX, GcnKernels.PointwiseMostWorkItems / GcnKernels.RowThreads) * Waves;
        for (long first = 0; first < units; first += most)
        {
            long end = Math.Min(units, first + most);
            LaunchLabelled(function, (uint)((end - first + Waves - 1) / Waves), 1, ProfileText($"{batch}x{steps}x{heads}x{valueDim}"),
                8.0 * steps * keyDim * valueDim * batch * heads * (end - first) / units, P(queries), P(keys), P(values), P(decay), P(rate), P(state), P(output),
                U(steps), U(keyHeads), U(heads), U(valueDim), U(keyRun), U((int)first), U((int)end));
        }
    }

    public override void CausalDepthwiseKernel(Storage input, Storage history, Storage taps, Storage output, int batch, int steps, int channels, int tapCount, int dilation,
        bool silu)
    {
        long n = (long)batch * steps * channels, before = (tapCount - 1L) * dilation;
        if (n <= 0)
        {
            return;
        }

        bool fits = KernelSizes([n, batch * before * channels, (long)tapCount * channels, steps + before], [batch, steps, channels, tapCount, dilation]);
        string shape = ProfileText($"{batch}x{steps}x{channels} k{tapCount} d{dilation}");
        double flops = (2.0 * tapCount + (silu ? Cost("silu_f32").Flops : 0)) * n;
        ulong past = before > 0 ? P(history) : P(input);                            // a convolution of one tap keeps nothing: the kernels never touch it
        if (steps == 1 && fits && Gcn("causal_step_f32") is { } step)
        {
            LaunchLabelled(step, PointwiseBlocks(n), 1, shape, flops, P(input), past, P(taps), P(output), U(channels), U(tapCount), U(dilation), U(silu ? 1 : 0), U((int)n));
            return;
        }

        if (!fits || Gcn("causal_depthwise_f32") is not { } convolution || Gcn("causal_history_f32") is not { } keep)
        {
            base.CausalDepthwiseKernel(input, history, taps, output, batch, steps, channels, tapCount, dilation, silu);
            return;
        }

        LaunchLabelled(convolution, PointwiseBlocks(n), 1, shape, flops, P(input), past, P(taps), P(output), U(steps), U(channels), U(tapCount), U(dilation), U(silu ? 1 : 0), U((int)n));
        if (before > 0)
        {
            int columns = batch * channels;
            LaunchLabelled(keep, PointwiseBlocks(columns), 1, shape, 0, P(input), past, U(steps), U(channels), U((int)before), U(columns));
        }
    }
}
