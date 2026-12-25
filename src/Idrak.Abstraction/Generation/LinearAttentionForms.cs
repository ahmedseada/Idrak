// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// An input a linear-attention form reads besides q, k and v (<see cref="ILinearAttentionRule.Inputs"/>,
/// <see cref="ILinearAttentionGate.Input"/>): for each token of each sequence [Heads, ..<see cref="PerHead"/>] (a beta
/// per head: PerHead []), or one for the layer, [Heads, ..PerHead] (<see cref="PerToken"/> false: a learned bonus).
/// </summary>
/// <param name="Name">Its name within the form.</param>
/// <param name="PerHead">Its shape for one head (empty: one value a head).</param>
/// <param name="PerToken">Whether each token has its own (else one for every token and sequence).</param>
/// <param name="Optional">Whether a call may leave it out (only after every input it passes: trailing ones), with the meaning the form gives.</param>
public sealed record LinearInput(string Name, IReadOnlyList<int> PerHead, bool PerToken = true, bool Optional = false)
{
    /// <summary>Values one head's input holds.</summary>
    public int Values
    {
        get
        {
            int values = 1;
            foreach (int d in PerHead)
            {
                values *= d;
            }

            return values;
        }
    }
}

/// <summary>Decays one head's state in place (its gate form, for one token): what a rule form calls where its formula decays.</summary>
/// <param name="state">The head's S, [KeyDim, ValueDim] row-major.</param>
public delegate void LinearDecay(Span<double> state);

/// <summary>
/// A linear-attention write-and-read form (<see cref="LinearAttentionRules"/>): for each token, how a head's state S
/// [KeyDim, ValueDim] is decayed (by calling the gate's decay where its formula does), written from k and v (and its
/// inputs), and read by q into the token's output. It gives its float64 reference (tests compare every device's kernels
/// against it) and a composed form from the library's tensor operations (what runs where no device has a fused kernel for
/// it: correct, slower, and traced as such).
/// </summary>
public interface ILinearAttentionRule
{
    /// <summary>The form's name (<see cref="LinearAttentionShape.Rule"/>).</summary>
    string Name { get; }

    /// <summary>The inputs it reads besides q, k and v, in the order an operation passes them.</summary>
    IReadOnlyList<LinearInput> Inputs(in LinearAttentionShape shape);

    /// <summary>
    /// One token of one head in float64: <paramref name="state"/> [KeyDim, ValueDim] row-major updated in place,
    /// <paramref name="output"/> [ValueDim] written. <paramref name="q"/> and <paramref name="k"/> are already normalized
    /// and q scaled; <paramref name="inputs"/> holds each input's values for this head (and token) in
    /// <see cref="Inputs"/>' order, one after another.
    /// </summary>
    void Reference(Span<double> state, LinearDecay decay, ReadOnlySpan<double> q, ReadOnlySpan<double> k, ReadOnlySpan<double> v, ReadOnlySpan<double> inputs,
        Span<double> output);

    /// <summary>
    /// One token for B = sequences · heads rows at once from the library's tensor operations: <paramref name="state"/>
    /// [B, KeyDim, ValueDim], <paramref name="q"/> and <paramref name="k"/> [B, KeyDim] (normalized, q scaled),
    /// <paramref name="v"/> [B, ValueDim], each input [B, ..its PerHead]; <paramref name="decay"/> decays a state.
    /// Returns the token's output [B, ValueDim] and the new state.
    /// </summary>
    (Tensor Output, Tensor State) Composed(Tensor state, Func<Tensor, Tensor> decay, Tensor q, Tensor k, Tensor v, IReadOnlyList<Tensor> inputs);
}

/// <summary>
/// A linear-attention decay form (<see cref="LinearAttentionGates"/>): how a head's state decays for a token from the
/// gate's log-decays g ≤ 0 (none, one a head, or one a key channel; a plug-in's own shape), with its float64 reference and
/// its composed form.
/// </summary>
public interface ILinearAttentionGate
{
    /// <summary>The form's name (<see cref="LinearAttentionShape.Gate"/>).</summary>
    string Name { get; }

    /// <summary>The gate's input for each token, or null when it reads none.</summary>
    LinearInput? Input(in LinearAttentionShape shape);

    /// <summary>Whether its decay scales each key channel's row of S by one factor (what fused chunked kernels factor on).</summary>
    bool RowScaling { get; }

    /// <summary>Decays one head's state [KeyDim, ValueDim] in place in float64 by <paramref name="gate"/> (this head's and token's values).</summary>
    void Reference(Span<double> state, int keyDim, int valueDim, ReadOnlySpan<double> gate);

    /// <summary>Decays B states [B, KeyDim, ValueDim] by <paramref name="gate"/> ([B, ..its PerHead], or null) from the library's tensor operations.</summary>
    Tensor Composed(Tensor state, Tensor? gate);
}

/// <summary>
/// A fused kernel for one linear-attention form pair on one kind of device, a plug-in's (what its
/// <see cref="Plugins.IIdrakPlugin.Provided"/> lists): asked before the device's own kernels and the composed form.
/// </summary>
public interface ILinearAttentionKernel
{
    /// <summary>The device kind it runs on (<see cref="Device.Kind"/>, e.g. "cpu").</summary>
    string DeviceKind { get; }

    /// <summary>The rule form it runs.</summary>
    string Rule { get; }

    /// <summary>The gate form it runs.</summary>
    string Gate { get; }

    /// <summary>Runs the operation (the arguments of <see cref="Tensor.LinearAttention"/>); false where it does not take this call (the next way is tried).</summary>
    bool Run(LinearAttentionCall call);
}

/// <summary>
/// One linear-attention call's operands (<see cref="Tensor.LinearAttention"/>), for a plug-in's fused kernel:
/// q and k [sequences, tokens, KeyHeads, KeyDim], v [sequences, tokens, ValueHeads, ValueDim], the gate's input, the rule's
/// inputs in its order, the state [sequences, Heads, KeyDim, ValueDim] (read and written), the output [sequences, tokens,
/// Heads, ValueDim] (written), and each sequence's first token (those before it leave the state as it is and output zeros).
/// </summary>
public sealed record LinearAttentionCall(LinearAttentionShape Shape, int Sequences, int Tokens, Tensor Q, Tensor K, Tensor V, Tensor? Gate,
    IReadOnlyList<Tensor> Inputs, Tensor State, Tensor Output, IReadOnlyList<int>? Starts, int Chunk);

/// <summary>The write-and-read forms: the library's (<see cref="BuiltIns"/>) and a plug-in's (an <see cref="ILinearAttentionRule"/> it provides).</summary>
public static class LinearAttentionRules
{
    /// <summary>
    /// S ← decay(S); S ← S + β · k ⊗ v; output Sᵀ q (β, per head and token, optional: 1 when not given). Linear attention,
    /// RetNet, GLA, and Mamba2's scan (B as k, C as q, x as v, Δ as β).
    /// </summary>
    public static ILinearAttentionRule Additive { get; } = new AdditiveRule();

    /// <summary>
    /// S ← decay(S); S ← S + k ⊗ β (v − Sᵀ k); output Sᵀ q (β per head and token). DeltaNet, Gated DeltaNet, KDA.
    /// </summary>
    public static ILinearAttentionRule Delta { get; } = new DeltaRule();

    /// <summary>The library's rules.</summary>
    public static IReadOnlyList<ILinearAttentionRule> BuiltIns { get; } = [Additive, Delta];

    /// <summary>The rule <paramref name="name"/> names: among <paramref name="provided"/> first, else the built-ins (case ignored).</summary>
    /// <exception cref="NotSupportedException">No rule has that name: the message names those there are.</exception>
    public static ILinearAttentionRule Of(string name, IEnumerable<object>? provided = null) =>
        LinearForms.Of(name, provided, BuiltIns, r => r.Name, "linear attention rule");

    private sealed class AdditiveRule : ILinearAttentionRule
    {
        public string Name => "additive";

        public IReadOnlyList<LinearInput> Inputs(in LinearAttentionShape shape) => [new("beta", [], Optional: true)];

        public void Reference(Span<double> state, LinearDecay decay, ReadOnlySpan<double> q, ReadOnlySpan<double> k, ReadOnlySpan<double> v, ReadOnlySpan<double> inputs,
            Span<double> output)
        {
            int dk = k.Length, dv = v.Length;
            decay(state);
            double beta = inputs.Length > 0 ? inputs[0] : 1;
            for (int a = 0; a < dk; a++)
            {
                for (int b = 0; b < dv; b++)
                {
                    state[a * dv + b] += beta * k[a] * v[b];
                }
            }

            LinearForms.Read(state, q, output);
        }

        public (Tensor Output, Tensor State) Composed(Tensor state, Func<Tensor, Tensor> decay, Tensor q, Tensor k, Tensor v, IReadOnlyList<Tensor> inputs)
        {
            int rows = state.Shape[0], dk = state.Shape[1], dv = state.Shape[2];
            var decayed = decay(state);
            var scaled = inputs.Count > 0 ? v * inputs[0].Reshape(rows, 1).Expand(rows, dv) : v;
            var written = decayed + k.Reshape(rows, dk, 1).MatMul(scaled.Reshape(rows, 1, dv));
            var output = q.Reshape(rows, 1, dk).MatMul(written).Reshape(rows, dv);
            return (output, written);
        }
    }

    private sealed class DeltaRule : ILinearAttentionRule
    {
        public string Name => "delta";

        public IReadOnlyList<LinearInput> Inputs(in LinearAttentionShape shape) => [new("beta", [], Optional: true)];

        public void Reference(Span<double> state, LinearDecay decay, ReadOnlySpan<double> q, ReadOnlySpan<double> k, ReadOnlySpan<double> v, ReadOnlySpan<double> inputs,
            Span<double> output)
        {
            int dk = k.Length, dv = v.Length;
            decay(state);
            double beta = inputs.Length > 0 ? inputs[0] : 1;
            Span<double> delta = stackalloc double[dv];
            for (int b = 0; b < dv; b++)
            {
                double read = 0;
                for (int a = 0; a < dk; a++)
                {
                    read += state[a * dv + b] * k[a];
                }

                delta[b] = beta * (v[b] - read);
            }

            for (int a = 0; a < dk; a++)
            {
                for (int b = 0; b < dv; b++)
                {
                    state[a * dv + b] += k[a] * delta[b];
                }
            }

            LinearForms.Read(state, q, output);
        }

        public (Tensor Output, Tensor State) Composed(Tensor state, Func<Tensor, Tensor> decay, Tensor q, Tensor k, Tensor v, IReadOnlyList<Tensor> inputs)
        {
            int rows = state.Shape[0], dk = state.Shape[1], dv = state.Shape[2];
            var decayed = decay(state);
            var read = k.Reshape(rows, 1, dk).MatMul(decayed).Reshape(rows, dv);
            var delta = v - read;
            if (inputs.Count > 0)
            {
                delta = delta * inputs[0].Reshape(rows, 1).Expand(rows, dv);
            }

            var written = decayed + k.Reshape(rows, dk, 1).MatMul(delta.Reshape(rows, 1, dv));
            var output = q.Reshape(rows, 1, dk).MatMul(written).Reshape(rows, dv);
            return (output, written);
        }
    }
}

/// <summary>The decay forms: the library's (<see cref="BuiltIns"/>) and a plug-in's (an <see cref="ILinearAttentionGate"/> it provides).</summary>
public static class LinearAttentionGates
{
    /// <summary>No decay (DeltaNet, plain linear attention).</summary>
    public static ILinearAttentionGate None { get; } = new NoGate();

    /// <summary>S ← exp(g) · S, one g ≤ 0 a head and token (Gated DeltaNet, RetNet's constant γ as log γ, Mamba2's Δ·A).</summary>
    public static ILinearAttentionGate PerHead { get; } = new HeadGate();

    /// <summary>Row a of S ← exp(g_a) · row a, a g ≤ 0 a key channel, head and token (GLA, KDA, RWKV-6's w).</summary>
    public static ILinearAttentionGate PerKeyChannel { get; } = new ChannelGate();

    /// <summary>The library's gates.</summary>
    public static IReadOnlyList<ILinearAttentionGate> BuiltIns { get; } = [None, PerHead, PerKeyChannel];

    /// <summary>The gate <paramref name="name"/> names: among <paramref name="provided"/> first, else the built-ins (case ignored).</summary>
    /// <exception cref="NotSupportedException">No gate has that name: the message names those there are.</exception>
    public static ILinearAttentionGate Of(string name, IEnumerable<object>? provided = null) =>
        LinearForms.Of(name, provided, BuiltIns, g => g.Name, "linear attention gate");

    private sealed class NoGate : ILinearAttentionGate
    {
        public string Name => "none";

        public LinearInput? Input(in LinearAttentionShape shape) => null;

        public bool RowScaling => true;

        public void Reference(Span<double> state, int keyDim, int valueDim, ReadOnlySpan<double> gate)
        {
        }

        public Tensor Composed(Tensor state, Tensor? gate) => state;
    }

    private sealed class HeadGate : ILinearAttentionGate
    {
        public string Name => "per-head";

        public LinearInput? Input(in LinearAttentionShape shape) => new("gate", []);

        public bool RowScaling => true;

        public void Reference(Span<double> state, int keyDim, int valueDim, ReadOnlySpan<double> gate)
        {
            double f = Math.Exp(gate[0]);
            for (int i = 0; i < keyDim * valueDim; i++)
            {
                state[i] *= f;
            }
        }

        public Tensor Composed(Tensor state, Tensor? gate)
        {
            int rows = state.Shape[0], dk = state.Shape[1], dv = state.Shape[2];
            return state * gate!.Exp().Reshape(rows, 1, 1).Expand(rows, dk, dv);
        }
    }

    private sealed class ChannelGate : ILinearAttentionGate
    {
        public string Name => "per-key-channel";

        public LinearInput? Input(in LinearAttentionShape shape) => new("gate", [shape.KeyDim]);

        public bool RowScaling => true;

        public void Reference(Span<double> state, int keyDim, int valueDim, ReadOnlySpan<double> gate)
        {
            for (int a = 0; a < keyDim; a++)
            {
                double f = Math.Exp(gate[a]);
                for (int b = 0; b < valueDim; b++)
                {
                    state[a * valueDim + b] *= f;
                }
            }
        }

        public Tensor Composed(Tensor state, Tensor? gate)
        {
            int rows = state.Shape[0], dk = state.Shape[1], dv = state.Shape[2];
            return state * gate!.Exp().Reshape(rows, dk, 1).Expand(rows, dk, dv);
        }
    }
}

/// <summary>A plug-in's fused linear-attention kernels (<see cref="ILinearAttentionKernel"/>) among what it provides.</summary>
public static class LinearAttentionKernels
{
    /// <summary>The first kernel among <paramref name="provided"/> for this device kind and form pair, or null.</summary>
    public static ILinearAttentionKernel? Of(string deviceKind, string rule, string gate, IEnumerable<object>? provided)
    {
        foreach (var item in provided ?? [])
        {
            if (item is ILinearAttentionKernel kernel && kernel.DeviceKind.Equals(deviceKind, StringComparison.OrdinalIgnoreCase)
                && kernel.Rule.Equals(rule, StringComparison.OrdinalIgnoreCase) && kernel.Gate.Equals(gate, StringComparison.OrdinalIgnoreCase))
            {
                return kernel;
            }
        }

        return null;
    }
}

// What the forms share.
internal static class LinearForms
{
    // output = Sᵀ q over one head's S [dk, dv].
    public static void Read(ReadOnlySpan<double> state, ReadOnlySpan<double> q, Span<double> output)
    {
        int dk = q.Length, dv = output.Length;
        for (int b = 0; b < dv; b++)
        {
            double sum = 0;
            for (int a = 0; a < dk; a++)
            {
                sum += state[a * dv + b] * q[a];
            }

            output[b] = sum;
        }
    }

    public static T Of<T>(string name, IEnumerable<object>? provided, IReadOnlyList<T> builtIns, Func<T, string> nameOf, string what) where T : class
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        string wanted = name.Trim();
        var known = new List<string>();
        foreach (var item in provided ?? [])
        {
            if (item is T form)
            {
                if (nameOf(form).Equals(wanted, StringComparison.OrdinalIgnoreCase))
                {
                    return form;
                }

                known.Add(nameOf(form));
            }
        }

        foreach (var form in builtIns)
        {
            if (nameOf(form).Equals(wanted, StringComparison.OrdinalIgnoreCase))
            {
                return form;
            }

            known.Add(nameOf(form));
        }

        throw new NotSupportedException($"The {what} '{name}' is not registered (known: {string.Join(", ", known)}).");
    }
}
