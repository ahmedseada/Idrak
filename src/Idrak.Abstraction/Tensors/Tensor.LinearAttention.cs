// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;
using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction;

// Linear attention over a per-sequence state and the short causal convolution with its carry (the operations of recurrent
// layers that decode token by token: Backend.LinearAttention.cs).
public sealed partial class Tensor
{
    /// <summary>
    /// Linear attention of <paramref name="shape"/> over a per-sequence state: q and k [sequences, tokens, KeyHeads,
    /// KeyDim], v [sequences, tokens, ValueHeads, ValueDim], the gate form's input (<see cref="ILinearAttentionGate.Input"/>:
    /// [sequences, tokens, Heads, ..its PerHead], or null), the rule form's inputs (<see cref="ILinearAttentionRule.Inputs"/>
    /// in its order: per token [sequences, tokens, Heads, ..PerHead], per layer [Heads, ..PerHead]; trailing optional ones may
    /// be left out), and <paramref name="state"/> [sequences, Heads, KeyDim, ValueDim] (a layer's
    /// <see cref="SequenceState"/> tensor, read and written in place). Returns the output [sequences, tokens, Heads,
    /// ValueDim]. Sequence s's tokens before <paramref name="starts"/>[s] leave its state as it is and output zeros.
    /// Runs a plug-in's fused kernel for the forms and device (<see cref="ILinearAttentionKernel"/> among
    /// <paramref name="provided"/>), else the device's own for the library's forms, else the forms' composed path from
    /// tensor operations (traced "linear_attention_composed"). <paramref name="chunk"/>: a prompt's chunk length (0: the
    /// setting <see cref="ComputeResources.LinearAttentionChunk"/>, then the device's measured length).
    /// </summary>
    /// <exception cref="ArgumentException">An operand's shape does not fit the shape and forms, or the operands are on different devices.</exception>
    /// <exception cref="NotSupportedException">A form is not registered.</exception>
    public static Tensor LinearAttention(Tensor q, Tensor k, Tensor v, Tensor? gate, IReadOnlyList<Tensor> inputs, Tensor state, in LinearAttentionShape shape,
        IReadOnlyList<int>? starts = null, IEnumerable<object>? provided = null, int chunk = 0)
    {
        ArgumentNullException.ThrowIfNull(q);
        ArgumentNullException.ThrowIfNull(k);
        ArgumentNullException.ThrowIfNull(v);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(state);
        shape.Check();
        var rule = LinearAttentionRules.Of(shape.Rule, provided);
        var gateForm = LinearAttentionGates.Of(shape.Gate, provided);
        if (q.Rank != 4)
        {
            throw new ArgumentException($"Linear attention's q is [sequences, tokens, key heads, key dim]; got {FormatShape(q.Shape)}.", nameof(q));
        }

        int sequences = q._shape[0], tokens = q._shape[1], heads = shape.Heads;
        Expect(q, [sequences, tokens, shape.KeyHeads, shape.KeyDim], "q");
        Expect(k, [sequences, tokens, shape.KeyHeads, shape.KeyDim], "k");
        Expect(v, [sequences, tokens, shape.ValueHeads, shape.ValueDim], "v");
        Expect(state, [sequences, heads, shape.KeyDim, shape.ValueDim], "the state");
        if (gateForm.Input(shape) is { } gateInput)
        {
            if (gate is null)
            {
                throw new ArgumentException($"The gate form '{gateForm.Name}' reads a gate input; none was given.", nameof(gate));
            }

            Expect(gate, [sequences, tokens, heads, .. gateInput.PerHead], "the gate");
        }
        else if (gate is not null)
        {
            throw new ArgumentException($"The gate form '{gateForm.Name}' reads no gate input; one was given.", nameof(gate));
        }

        var declared = rule.Inputs(shape);
        if (inputs.Count > declared.Count || declared.Skip(inputs.Count).Any(d => !d.Optional))
        {
            throw new ArgumentException($"The rule form '{rule.Name}' reads {string.Join(", ", declared.Select(d => d.Name + (d.Optional ? " (optional)" : "")))}; {inputs.Count} given.",
                nameof(inputs));
        }

        for (int i = 0; i < inputs.Count; i++)
        {
            int[] expected = declared[i].PerToken ? [sequences, tokens, heads, .. declared[i].PerHead] : [heads, .. declared[i].PerHead];
            Expect(inputs[i], expected, $"the rule's input '{declared[i].Name}'");
        }

        if (starts is not null && starts.Count != sequences)
        {
            throw new ArgumentException($"One start per sequence ({sequences}); got {starts.Count}.", nameof(starts));
        }

        foreach (var t in (Tensor?[])[k, v, gate, state, .. inputs])
        {
            if (t is not null && t.Device != q.Device)
            {
                throw new ArgumentException($"Linear attention's operands are on one device: {q.Device} and {t.Device}.");
            }
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        int length = chunk > 0 ? chunk : ComputeResources.LinearAttentionChunk;
        var y = Empty([sequences, tokens, heads, shape.ValueDim], q.Device);
        if (LinearAttentionKernels.Of(q.Device.Kind, rule.Name, gateForm.Name, provided) is { } kernel
            && kernel.Run(new LinearAttentionCall(shape, sequences, tokens, q, k, v, gate, inputs, state, y, starts, length)))
        {
            return Traced("linear_attention", y, start);
        }

        bool builtIn = (ReferenceEquals(rule, LinearAttentionRules.Additive) || ReferenceEquals(rule, LinearAttentionRules.Delta))
            && LinearAttentionGates.BuiltIns.Contains(gateForm);
        if (builtIn && q.Backend.LinearAttention(q.Storage, k.Storage, v.Storage, gate?.Storage, inputs.Count > 0 ? inputs[0].Storage : null, state.Storage, y.Storage, shape,
                sequences, tokens, length, starts is null ? null : [.. starts]))
        {
            return Traced("linear_attention", y, start);
        }

        y.Dispose();
        var composed = LinearAttentionComposed(rule, gateForm, q, k, v, gate, inputs, declared, state, shape, starts);
        ProductRoutes.Chose(q.Device.Kind, $"linear attention {rule.Name}/{gateForm.Name}", "composed from tensor operations (no fused kernel for the pair on this device)");
        return Traced("linear_attention_composed", composed, start);
    }

    // The forms' composed path: q and k normalized and scaled, the heads spread to the state heads, then token by token
    // the rule's composed step over the gate's composed decay, the sequences before their starts held as they are.
    private static Tensor LinearAttentionComposed(ILinearAttentionRule rule, ILinearAttentionGate gateForm, Tensor q, Tensor k, Tensor v, Tensor? gate, IReadOnlyList<Tensor> inputs,
        IReadOnlyList<LinearInput> declared, Tensor state, LinearAttentionShape shape, IReadOnlyList<int>? starts)
    {
        int sequences = q._shape[0], tokens = q._shape[1], heads = shape.Heads, dk = shape.KeyDim, dv = shape.ValueDim, rows = sequences * heads;
        var device = q.Device;
        Tensor Normalized(Tensor x, float scale)
        {
            if (shape.QueryKeyNorm == LinearQueryKeyNorm.L2)
            {
                int n = x.Size / dk;
                var flat = x.Reshape(n, dk);
                var inverse = (flat.Square().Sum(1, keepDim: true) + shape.NormEps).Pow(-0.5f);
                flat = flat * inverse.Expand(n, dk);
                return scale == 1f ? flat : flat * scale;
            }

            return scale == 1f ? x.Reshape(x.Size / dk, dk) : x.Reshape(x.Size / dk, dk) * scale;
        }

        // Rows (sequence, token, head) of each operand at the state heads, [sequences, tokens, heads, dim].
        Tensor Spread(Tensor rowsOf, int ofHeads, Func<int, int> headOf, int dim)
        {
            if (ofHeads == heads && Enumerable.Range(0, heads).All(h => headOf(h) == h))
            {
                return rowsOf.Reshape(sequences, tokens, heads, dim);
            }

            var index = new int[sequences * tokens * heads];
            for (int st = 0; st < sequences * tokens; st++)
            {
                for (int h = 0; h < heads; h++)
                {
                    index[st * heads + h] = st * ofHeads + headOf(h);
                }
            }

            using var indices = Indices(index, device);
            return rowsOf.Reshape(sequences * tokens * ofHeads, dim).EmbeddingLookup(indices).Reshape(sequences, tokens, heads, dim);
        }

        var qs = Spread(Normalized(q, shape.Scale), shape.KeyHeads, shape.KeyHeadOf, dk);
        var ks = Spread(Normalized(k, 1f), shape.KeyHeads, shape.KeyHeadOf, dk);
        var vs = Spread(v.Reshape(sequences * tokens * shape.ValueHeads, dv), shape.ValueHeads, shape.ValueHeadOf, dv);
        var running = TensorScope.Untrack(state.Reshape(rows, dk, dv).Clone());
        var outputs = new List<Tensor>(tokens);
        try
        {
            for (int t = 0; t < tokens; t++)
            {
                using var scope = new TensorScope();
                Tensor AtToken(Tensor x, IReadOnlyList<int> perHead)
                {
                    int per = perHead.Aggregate(1, (a, d) => a * d);
                    var slice = x.Narrow(1, t, 1).Contiguous();
                    return perHead.Count == 0 ? slice.Reshape(rows) : slice.Reshape(rows, per);
                }

                var qt = AtToken(qs, [dk]);
                var kt = AtToken(ks, [dk]);
                var vt = AtToken(vs, [dv]);
                var gt = gate is null ? null : AtToken(gate, gateForm.Input(shape)!.PerHead);
                var it = new List<Tensor>(inputs.Count);
                for (int i = 0; i < inputs.Count; i++)
                {
                    int per = declared[i].Values;
                    it.Add(declared[i].PerToken ? AtToken(inputs[i], declared[i].PerHead)
                        : declared[i].PerHead.Count == 0 ? inputs[i].Reshape(1, heads * per).Expand(sequences, heads * per).Contiguous().Reshape(rows)
                        : inputs[i].Reshape(1, heads * per).Expand(sequences, heads * per).Contiguous().Reshape(rows, per));
                }

                var (output, next) = rule.Composed(running, s => gateForm.Composed(s, gt), qt, kt, vt, it);
                if (starts is not null && starts.Any(s => s > t))
                {
                    var mask = new float[rows];
                    for (int r = 0; r < rows; r++)
                    {
                        mask[r] = t >= starts[r / heads] ? 1f : 0f;
                    }

                    using var m = From(mask, [rows], device);
                    next = running + (next - running) * m.Reshape(rows, 1, 1).Expand(rows, dk, dv);
                    output = output * m.Reshape(rows, 1).Expand(rows, dv);
                }

                outputs.Add(scope.Keep(output.Reshape(sequences, 1, heads, dv)));
                var kept = TensorScope.Untrack(scope.Keep(next.Contiguous()));
                running.Dispose();
                running = kept;
            }

            state.CopyFrom(running);
            return Concat(outputs, 1);
        }
        finally
        {
            running.Dispose();
        }
    }

    /// <summary>
    /// The short causal convolution of every channel alone with its carry (Backend.CausalConv): x [sequences, tokens,
    /// channels], weight [channels, width], bias [channels] or null, carry [sequences, width − 1, channels] (a layer's
    /// state of the "carry" kind, read and written: the sequence's last width − 1 inputs). Returns y [sequences, tokens,
    /// channels]. Sequence s's tokens before <paramref name="starts"/>[s] leave its carry as it is and output zeros.
    /// </summary>
    /// <exception cref="ArgumentException">The shapes do not fit, or the operands are on different devices.</exception>
    public static Tensor CausalConv(Tensor x, Tensor weight, Tensor? bias, Tensor carry, ConvActivation activation = ConvActivation.None, IReadOnlyList<int>? starts = null)
    {
        ArgumentNullException.ThrowIfNull(x);
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(carry);
        if (x.Rank != 3 || weight.Rank != 2)
        {
            throw new ArgumentException($"A causal convolution's x is [sequences, tokens, channels] and its weight [channels, width]; got {FormatShape(x.Shape)} and {FormatShape(weight.Shape)}.");
        }

        int sequences = x._shape[0], tokens = x._shape[1], channels = x._shape[2], width = weight._shape[1];
        Expect(weight, [channels, width], "the weight");
        if (bias is not null)
        {
            Expect(bias, [channels], "the bias");
        }

        if (width > 1)
        {
            Expect(carry, [sequences, width - 1, channels], "the carry");
        }

        if (starts is not null && starts.Count != sequences)
        {
            throw new ArgumentException($"One start per sequence ({sequences}); got {starts.Count}.", nameof(starts));
        }

        foreach (var t in (Tensor?[])[weight, bias, carry])
        {
            if (t is not null && t.Device != x.Device)
            {
                throw new ArgumentException($"A causal convolution's operands are on one device: {x.Device} and {t.Device}.");
            }
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var y = Empty([sequences, tokens, channels], x.Device);
        x.Backend.CausalConv(x.Storage, weight.Storage, bias?.Storage, carry.Storage, y.Storage, sequences, tokens, channels, width, activation,
            starts is null ? null : [.. starts]);
        return Traced("causal_conv", y, start);
    }

    // Throws unless `t` has `shape`.
    private static void Expect(Tensor t, ReadOnlySpan<int> shape, string what)
    {
        if (!t.Shape.SequenceEqual(shape))
        {
            throw new ArgumentException($"{char.ToUpperInvariant(what[0])}{what[1..]} is {FormatShape(shape)}; got {FormatShape(t.Shape)}.");
        }
    }
}
