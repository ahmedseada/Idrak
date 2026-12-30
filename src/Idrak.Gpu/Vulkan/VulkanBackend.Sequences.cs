// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;

namespace Idrak.Gpu.Vulkan;

// The operations over a state carried along a sequence (VulkanKernels.Sequences.cs): a whole run of steps in one dispatch,
// its state updated on the device, so a decoding step through them is recorded. A storage past one binding, or indices past
// 32 bits, take the host fallback, as every operation here does.
internal sealed partial class VulkanBackend
{
    // The recurrence's kernel for each key size met whose column an invocation holds, built the first time.
    private readonly ConcurrentDictionary<int, VulkanKernel> _gatedDelta = new();

    public override void GatedDeltaKernel(Storage queries, Storage keys, Storage values, Storage decay, Storage rate, Storage state, Storage output, int batch,
        int steps, int keyHeads, int heads, int keyDim, int valueDim, int keyRun)
    {
        if (batch <= 0 || steps <= 0)
        {
            return;
        }

        if (!Fit(queries, keys, values, decay, rate, state, output))
        {
            base.GatedDeltaKernel(queries, keys, values, decay, rate, state, output, batch, steps, keyHeads, heads, keyDim, valueDim, keyRun);
            return;
        }

        int columns = batch * heads * valueDim;
        Span<byte> push = stackalloc byte[28];
        var constants = new Push(push).I(columns).I(steps).I(keyHeads).I(heads).I(valueDim).I(keyRun);
        if (keyDim > VulkanKernels.DeltaKeysHeld)
        {
            Grid("gated_delta", columns, [queries, keys, values, decay, rate, state, output], constants.I(keyDim).Bytes);
            return;
        }

        if (!_gatedDelta.TryGetValue(keyDim, out var kernel))
        {
            var built = VulkanKernels.GatedDelta(Width, keyDim, held: true);
            kernel = _gatedDelta.GetOrAdd(keyDim, new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes));
        }

        DispatchKernel(kernel, GridGroups(columns), 1, 1, [queries, keys, values, decay, rate, state, output], constants.Bytes);
    }

    public override void SoftplusDecayKernel(Storage input, Storage shift, Storage logRate, Storage output, int rows, int columns)
    {
        if (rows <= 0 || columns <= 0)
        {
            return;
        }

        if (!Fit(input, shift, logRate, output))
        {
            base.SoftplusDecayKernel(input, shift, logRate, output, rows, columns);
            return;
        }

        Span<byte> push = stackalloc byte[8];
        Grid("softplus_decay", rows * columns, [input, shift, logRate, output], new Push(push).I(rows * columns).I(columns).Bytes);
    }

    public override void CausalDepthwiseKernel(Storage input, Storage history, Storage taps, Storage output, int batch, int steps, int channels, int tapCount, int dilation,
        bool silu)
    {
        int n = batch * steps * channels, before = (tapCount - 1) * dilation;
        if (n <= 0)
        {
            return;
        }

        if (!Fit(input, history, taps, output))
        {
            base.CausalDepthwiseKernel(input, history, taps, output, batch, steps, channels, tapCount, dilation, silu);
            return;
        }

        Span<byte> push = stackalloc byte[24];
        Grid("causal_depthwise", n, [input, history, taps, output], new Push(push).I(n).I(steps).I(channels).I(tapCount).I(dilation).B(silu).Bytes);
        if (before > 0)
        {
            Grid("causal_history", batch * channels, [input, history], new Push(push).I(batch * channels).I(steps).I(channels).I(before).Bytes);
        }
    }
}
