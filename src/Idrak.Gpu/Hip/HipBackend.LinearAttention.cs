// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;

namespace Idrak.Gpu.Hip;

// HIP's fused linear attention for the library's form pairs and its short causal convolution with the carry, on its own
// GCN kernels (GcnKernels.Linear.cs), a work-item each state column or channel: a prompt takes the recurrence too (the
// chunk length is not used), one launch walking the call's tokens, until the chunked form is measured against it on a
// device. Other pairs return to the caller (the forms' composed path); sizes past the kernels' byte offsets take the host.
internal sealed unsafe partial class HipBackend
{
    /// <summary>
    /// The cost of a kernel of GcnKernels.Linear.cs: linear attention's per (state column, token, key channel), the causal
    /// convolution's per (channel, token, tap).
    /// </summary>
    internal static (double Flops, double Bytes) LinearCost(string kernel) => kernel switch
    {
        "linear_attention_f32" => (6, 20),
        "causal_conv_f32" => (2, 8),
        _ => (0, 0),
    };

    public override bool LinearAttentionKernel(Storage q, Storage k, Storage v, Storage? gate, Storage? beta, Storage state, Storage y, in LinearAttentionShape shape,
        int sequences, int tokens, int chunk, int[]? starts)
    {
        bool delta = shape.Rule.Equals(LinearAttentionRules.Delta.Name, StringComparison.OrdinalIgnoreCase);
        if (!delta && !shape.Rule.Equals(LinearAttentionRules.Additive.Name, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        int gateFlag = shape.Gate.Equals(LinearAttentionGates.None.Name, StringComparison.OrdinalIgnoreCase) ? 0
            : shape.Gate.Equals(LinearAttentionGates.PerHead.Name, StringComparison.OrdinalIgnoreCase) ? 2
            : shape.Gate.Equals(LinearAttentionGates.PerKeyChannel.Name, StringComparison.OrdinalIgnoreCase) ? 4 : -1;
        if (gateFlag < 0)
        {
            return false;
        }

        shape.Check();
        long items = (long)sequences * shape.Heads * shape.ValueDim;
        if (items == 0 || tokens == 0)
        {
            return true;
        }

        if (gateFlag > 0 && gate is null || Gcn(Kernel.LinearAttentionF32) is not { } f || !KernelSizes([(long)sequences * tokens * shape.KeyHeads * shape.KeyDim,
                (long)sequences * tokens * shape.ValueHeads * shape.ValueDim, (long)sequences * shape.Heads * shape.KeyDim * shape.ValueDim,
                (long)sequences * tokens * shape.Heads * Math.Max(shape.KeyDim, shape.ValueDim), items], [shape.ValueDim, shape.Heads]))
        {
            return base.LinearAttentionKernel(q, k, v, gate, beta, state, y, shape, sequences, tokens, chunk, starts);
        }

        var starting = starts is null ? null : StartsOf(starts);
        try
        {
            int flags = (delta ? 1 : 0) | gateFlag | (beta is null ? 0 : 8) | (shape.QueryKeyNorm == LinearQueryKeyNorm.L2 ? 16 : 0) | (starting is null ? 0 : 32)
                        | (shape.KeySharing == LinearHeadSharing.Tiled ? 64 : 0);
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{f.Name} {sequences}x{tokens}x{shape.Heads} {shape.KeyDim}x{shape.ValueDim}"),
                    LinearCost(f.Name).Flops * items * tokens * shape.KeyDim);
            }

            LaunchKernel(f, ItemBlocks(items), 1, P(q), P(k), P(v), P(gate ?? q), P(beta ?? q), P(state), P(y), P(starting ?? q), U(tokens), U(shape.Heads),
                U(shape.KeyHeads), U(shape.ValueHeads), U(shape.KeyDim), U(shape.ValueDim), U(flags), F(shape.NormEps), F(shape.Scale), U((int)items));
        }
        finally
        {
            starting?.Release();                                                 // reused in stream order
        }

        return true;
    }

    public override void CausalConvKernel(Storage x, Storage weight, Storage? bias, Storage carry, Storage y, int sequences, int tokens, int channels, int width,
        ConvActivation activation, int[]? starts)
    {
        long items = (long)sequences * channels;
        if (items == 0 || tokens == 0)
        {
            return;
        }

        if (Gcn(Kernel.CausalConvF32) is not { } f
            || !KernelSizes([(long)sequences * tokens * channels, (long)sequences * Math.Max(1, width - 1) * channels, (long)channels * width, items], [channels, width]))
        {
            base.CausalConvKernel(x, weight, bias, carry, y, sequences, tokens, channels, width, activation, starts);
            return;
        }

        var starting = starts is null ? null : StartsOf(starts);
        try
        {
            int flags = (bias is null ? 0 : 1) | (starting is null ? 0 : 2);
            if (Profiling)
            {
                LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{f.Name} {sequences}x{tokens}x{channels} width {width}"),
                    LinearCost(f.Name).Flops * items * tokens * width);
            }

            LaunchKernel(f, ItemBlocks(items), 1, P(x), P(weight), P(bias ?? x), P(carry), P(y), P(starting ?? x), U(tokens), U(channels), U(width), U(flags),
                U((int)activation), U((int)items));
        }
        finally
        {
            starting?.Release();
        }
    }

    // The blocks of a launch of one item a work-item: every item its own lane, up to the grid's and the offsets' limits
    // (the kernels stride over the rest).
    private uint ItemBlocks(long items)
    {
        long most = Math.Min(DeviceLimits.MaxGridDimX, GcnKernels.PointwiseMostWorkItems / GcnKernels.PointwiseBlock);
        return (uint)Math.Clamp((items + GcnKernels.PointwiseBlock - 1) / GcnKernels.PointwiseBlock, 1, Math.Max(1, most));
    }

    // Each sequence's first token as the kernels read it (an int32 a sequence), on the device for one call.
    private Storage StartsOf(int[] starts)
    {
        var values = new float[starts.Length];
        for (int s = 0; s < starts.Length; s++)
        {
            values[s] = BitConverter.Int32BitsToSingle(starts[s]);
        }

        var storage = Allocate(Math.Max(1, values.Length), zeroed: false);
        Upload(values, storage);
        return storage;
    }
}
