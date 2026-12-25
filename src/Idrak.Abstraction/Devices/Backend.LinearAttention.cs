// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Devices;

// The operations of recurrent layers that decode token by token over a per-sequence state (SequenceState): the fused
// linear attention of the library's form pairs (Tensor.LinearAttention takes a plug-in's kernel first and composes any
// other pair from tensor operations) and the short causal convolution with its carry. tools/operations/generate.py reads
// this file after Backend.Gradients.cs: these operations come after every other in the slot order.
public abstract partial class Backend
{
    /// <summary>
    /// The linear attention of <paramref name="shape"/> fused, for the library's form pairs (rule additive or delta, gate
    /// none, per-head or per-key-channel; <see cref="LinearAttentionRules"/>, <see cref="LinearAttentionGates"/>): q and k
    /// [<paramref name="sequences"/>, <paramref name="tokens"/>, KeyHeads, KeyDim], v [sequences, tokens, ValueHeads,
    /// ValueDim], the gate's log-decays [sequences, tokens, Heads(, KeyDim)] (none: null), β [sequences, tokens, Heads] (none:
    /// 1), the state [sequences, Heads, KeyDim, ValueDim] read and written, y [sequences, tokens, Heads, ValueDim] written;
    /// sequence s's tokens before <paramref name="starts"/>[s] leave its state as it is and output zeros. Prompts in chunks
    /// of <paramref name="chunk"/> tokens (0: the device's measured length), a token alone by the recurrence. False where
    /// the device has no kernel for the pair (the caller composes it).
    /// </summary>
    public virtual bool LinearAttentionKernel(Storage q, Storage k, Storage v, Storage? gate, Storage? beta, Storage state, Storage y, in LinearAttentionShape shape,
        int sequences, int tokens, int chunk, int[]? starts)
    {
        using var h = new HostCall(this, Ops.LinearAttention);
        return Cpu.CpuBackend.Instance.LinearAttention(h[q], h[k], h[v], gate is null ? null : h[gate], beta is null ? null : h[beta], h[state], h[y], shape, sequences, tokens,
            chunk, starts);
    }

    /// <summary>
    /// The short causal convolution of every channel alone with its carry: for sequence s, token t and channel c,
    /// y[s, t, c] = act(bias[c] + Σ_j weight[c, j] · x̃[s, t + j, c]) over j = 0 … <paramref name="width"/> − 1, x̃ the
    /// sequence's last width − 1 inputs (its carry [sequences, width − 1, channels]) then x [sequences, tokens,
    /// channels]; the carry then holds the last width − 1 inputs of x̃. Sequence s's tokens before
    /// <paramref name="starts"/>[s] leave its carry as it is and output zeros. Weight [channels, width]; no bias: null.
    /// </summary>
    public virtual void CausalConvKernel(Storage x, Storage weight, Storage? bias, Storage carry, Storage y, int sequences, int tokens, int channels, int width,
        ConvActivation activation, int[]? starts)
    {
        using var h = new HostCall(this, Ops.CausalConv);
        Cpu.CpuBackend.Instance.CausalConv(h[x], h[weight], bias is null ? null : h[bias], h[carry], h[y], sequences, tokens, channels, width, activation, starts);
    }
}
