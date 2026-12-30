// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices.Cpu;

namespace Idrak.Abstraction.Devices;

// The operations of layers that carry a state along a sequence instead of attending over its positions: the
// recurrence of a gated linear attention, a causal convolution over each channel and the share of a state each step keeps.
// The first two take a run of steps and update their state in place, so a prompt's pass and a decoding step are the same
// call and a recorded step replays over its state. Their default bodies are the host fallback. tools/operations/generate.py reads this file after
// Backend.Stored.cs: its operations come after those in the slot order.
public abstract partial class Backend
{
    /// <summary>
    /// A run of <paramref name="steps"/> steps of the gated delta rule, the recurrence of a linear attention whose memory
    /// forgets and corrects itself. Each of the <paramref name="heads"/> heads of each row of the batch holds a memory
    /// S [<paramref name="keyDim"/>, <paramref name="valueDim"/>] in <paramref name="state"/> [batch, heads, keyDim,
    /// valueDim], read at the start and holding the last step's at the end. At step t, with that head's query q, key k,
    /// value v, decay a and rate b: r = v - a · Σ_i k_i S_i (what the memory lacks of the value), S_i = a · S_i + k_i · (b ·
    /// r), and the output o = Σ_i q_i S_i, the sums over i in order. <paramref name="queries"/> and <paramref name="keys"/>
    /// are [batch, steps, keyHeads, keyDim]: head h reads key head (h / <paramref name="keyRun"/>) % keyHeads, so
    /// <paramref name="keyRun"/> heads one after another share one, heads / keyHeads when each key head's are together and 1
    /// when they come in turns;
    /// <paramref name="values"/> and <paramref name="output"/> are [batch, steps, heads, valueDim], <paramref name="decay"/>
    /// and <paramref name="rate"/> [batch, steps, heads].
    /// </summary>
    public virtual void GatedDeltaKernel(Storage queries, Storage keys, Storage values, Storage decay, Storage rate, Storage state, Storage output, int batch,
        int steps, int keyHeads, int heads, int keyDim, int valueDim, int keyRun)
    {
        using var h = new HostCall(this, nameof(GatedDelta));
        CpuBackend.Instance.GatedDelta(h[queries], h[keys], h[values], h[decay], h[rate], h[state], h[output], batch, steps, keyHeads, heads, keyDim, valueDim, keyRun);
    }

    /// <summary>
    /// A causal convolution of each channel over time: output[b, t, c] = Σ_j taps[j, c] · x[b, t - (tapCount - 1 - j) ·
    /// dilation, c], j from 0 (the oldest) in order, through x · sigmoid(x) when <paramref name="silu"/>. The positions
    /// before <paramref name="input"/> [batch, steps, channels] are <paramref name="history"/> [batch, (tapCount - 1) ·
    /// dilation, channels], which holds the last positions of history and input together afterwards;
    /// <paramref name="taps"/> is [tapCount, channels].
    /// </summary>
    public virtual void CausalDepthwiseKernel(Storage input, Storage history, Storage taps, Storage output, int batch, int steps, int channels, int tapCount, int dilation,
        bool silu)
    {
        using var h = new HostCall(this, nameof(CausalDepthwise));
        CpuBackend.Instance.CausalDepthwise(h[input], h[history], h[taps], h[output], batch, steps, channels, tapCount, dilation, silu);
    }

    /// <summary>
    /// The share of a state that a step of each column keeps: output[r, c] = exp(-(exp(<paramref name="logRate"/>[c]) ·
    /// softplus(<paramref name="input"/>[r, c] + <paramref name="shift"/>[c]))), between 0 and 1. softplus(x) = log(1 + e^x) is
    /// max(x, 0) - log(sigmoid(|x|)), which no x overflows. Each step is rounded on its own and is the device's own function
    /// (<see cref="Unary"/>, <see cref="Binary"/>, <see cref="GroupScaleShift"/>), so the result has the bits of those
    /// operations one after another. <paramref name="input"/> and <paramref name="output"/> are [rows, columns].
    /// </summary>
    public virtual void SoftplusDecayKernel(Storage input, Storage shift, Storage logRate, Storage output, int rows, int columns)
    {
        using var h = new HostCall(this, nameof(SoftplusDecay));
        CpuBackend.Instance.SoftplusDecay(h[input], h[shift], h[logRate], h[output], rows, columns);
    }
}
