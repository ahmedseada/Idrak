// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// A token mixer by linear attention over a per-sequence state (<see cref="LinearMixerSpec"/>): x projected to q, k and v
/// (one fused projection or one each), optionally through a short causal convolution over them together, the gate's input
/// from its projection through the spec's steps (<see cref="LinearGateSteps"/>), β = sigmoid of its projection (or none),
/// then <see cref="Tensor.LinearAttention"/> over the layer's state (<see cref="DecodingContext.StateFor"/>), the skip term
/// D ⊙ v, the output norm (gated by SiLU(z) where the spec says), and the output projection. Every size and form is the
/// spec's; no family is named. Prompts and steps alike run over the state; a plain pass (no context) starts from zeros.
/// </summary>
public sealed class LinearAttentionMixer : Module, ITokenMixer, IStatefulModule
{
    private readonly (string Name, Tensor Value)[] _gateTensors;
    private readonly IReadOnlyList<object> _provided;

    /// <summary>A mixer of <paramref name="spec"/> over inputs of <paramref name="width"/> from its weights.</summary>
    /// <param name="spec">What it computes.</param>
    /// <param name="width">The width it reads and writes.</param>
    /// <param name="projections">q|k|v's one projection (<see cref="LinearMixerSpec.FusedProjection"/>), else q's, k's and v's, in that order.</param>
    /// <param name="output">The output projection, Heads · ValueDim to the width.</param>
    /// <param name="gate">The gate's projection (null where the gate form reads no input, or a step makes it from tensors alone).</param>
    /// <param name="beta">β's projection (null where the spec has none).</param>
    /// <param name="z">The output norm's gate projection (null unless it is gated).</param>
    /// <param name="conv">The convolution's weight [channels, width] (null where it has none).</param>
    /// <param name="convBias">The convolution's bias [channels], or null.</param>
    /// <param name="norm">The output norm's gain (null where it has none).</param>
    /// <param name="skip">D, [Heads] or [Heads, ValueDim] (null where it has none).</param>
    /// <param name="gateTensors">The tensors the gate steps name, by name.</param>
    /// <param name="provided">What plug-ins provide: their forms, steps and kernels.</param>
    /// <exception cref="ArgumentException">A part does not fit the spec.</exception>
    public LinearAttentionMixer(LinearMixerSpec spec, int width, IReadOnlyList<Linear> projections, Linear output, Linear? gate = null, Linear? beta = null, Linear? z = null,
        Tensor? conv = null, Tensor? convBias = null, Tensor? norm = null, Tensor? skip = null, IReadOnlyList<(string Name, Tensor Value)>? gateTensors = null,
        IReadOnlyList<object>? provided = null)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(projections);
        ArgumentNullException.ThrowIfNull(output);
        spec.Shape.Check();
        Spec = spec;
        Width = width;
        var s = spec.Shape;
        int qk = s.KeyHeads * s.KeyDim, values = s.ValueHeads * s.ValueDim;
        Channels = 2 * qk + values;
        if (spec.FusedProjection ? projections.Count != 1 || projections[0].OutFeatures != Channels
            : projections.Count != 3 || projections[0].OutFeatures != qk || projections[1].OutFeatures != qk || projections[2].OutFeatures != values)
        {
            throw new ArgumentException($"The mixer's projections give q, k and v of {qk}, {qk} and {values} ({(spec.FusedProjection ? "one fused" : "one each")}).", nameof(projections));
        }

        if (output.InFeatures != s.Heads * s.ValueDim || output.OutFeatures != width)
        {
            throw new ArgumentException($"The output projection is {s.Heads * s.ValueDim} → {width}; got {output.InFeatures} → {output.OutFeatures}.", nameof(output));
        }

        if (spec.ConvWidth > 0 && conv is null || conv is not null && !conv.Shape.SequenceEqual([Channels, spec.ConvWidth]))
        {
            throw new ArgumentException($"The convolution's weight is [{Channels}, {spec.ConvWidth}].", nameof(conv));
        }

        if (spec.Beta != (beta is not null) || spec.OutputNorm == LinearOutputNorm.GatedRms != (z is not null))
        {
            throw new ArgumentException("β's and z's projections are given exactly where the spec has them.");
        }

        Projections = projections;
        Output = output;
        Gate = gate;
        BetaProjection = beta;
        ZProjection = z;
        Conv = conv;
        ConvBias = convBias;
        Norm = norm;
        Skip = skip;
        _gateTensors = [.. gateTensors ?? []];
        _provided = provided ?? [];
        States = spec.States(Channels);
        for (int i = 0; i < projections.Count; i++)
        {
            projections[i].Name = spec.FusedProjection ? "in_proj" : i switch { 0 => "q_proj", 1 => "k_proj", _ => "v_proj" };
        }

        output.Name = "out_proj";
        gate?.Name = "gate_proj";
        beta?.Name = "beta_proj";
        z?.Name = "z_proj";
    }

    /// <summary>What it computes.</summary>
    public LinearMixerSpec Spec { get; }

    /// <inheritdoc />
    public int Width { get; }

    /// <summary>The channels q, k and v take together (the convolution's).</summary>
    public int Channels { get; }

    /// <summary>The in-projections (one fused, or q's, k's and v's).</summary>
    public IReadOnlyList<Linear> Projections { get; }

    /// <inheritdoc />
    public Linear Output { get; }

    /// <summary>The gate's projection, or null.</summary>
    public Linear? Gate { get; }

    /// <summary>β's projection, or null.</summary>
    public Linear? BetaProjection { get; }

    /// <summary>The output norm's gate projection, or null.</summary>
    public Linear? ZProjection { get; }

    /// <summary>The convolution's weight, or null.</summary>
    public Tensor? Conv { get; private set; }

    /// <summary>The convolution's bias, or null.</summary>
    public Tensor? ConvBias { get; private set; }

    /// <summary>The output norm's gain, or null.</summary>
    public Tensor? Norm { get; private set; }

    /// <summary>The skip term's D, or null.</summary>
    public Tensor? Skip { get; private set; }

    /// <inheritdoc />
    public IReadOnlyList<SequenceStateSpec> States { get; }

    /// <inheritdoc />
    public override IEnumerable<Module> Children()
    {
        foreach (var p in Projections)
        {
            yield return p;
        }

        yield return Output;
        if (Gate is not null)
        {
            yield return Gate;
        }

        if (BetaProjection is not null)
        {
            yield return BetaProjection;
        }

        if (ZProjection is not null)
        {
            yield return ZProjection;
        }
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters()
    {
        foreach (var t in base.Parameters())
        {
            yield return t;
        }

        foreach (var t in (Tensor?[])[Conv, ConvBias, Norm, Skip, .. _gateTensors.Select(g => g.Value)])
        {
            if (t is not null)
            {
                yield return t;
            }
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// The projections move as the children they are, then the mixer's own tensors (the convolution's weight and bias, the
    /// output norm's gain, D, the gate steps' tensors), so a layer moved to another device (a placement that follows the
    /// memory, a split) computes there with every operand.
    /// </remarks>
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        Conv = Conv is null ? null : MoveTensor(Conv, device);
        ConvBias = ConvBias is null ? null : MoveTensor(ConvBias, device);
        Norm = Norm is null ? null : MoveTensor(Norm, device);
        Skip = Skip is null ? null : MoveTensor(Skip, device);
        for (int i = 0; i < _gateTensors.Length; i++)
        {
            _gateTensors[i] = (_gateTensors[i].Name, MoveTensor(_gateTensors[i].Value, device));
        }
    }

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Output.Forward(Mix(input, null));

    /// <inheritdoc />
    public Tensor ForwardCached(Tensor input, DecodingContext context) => Output.Forward(MixedCached(input, context));

    /// <inheritdoc />
    public Tensor MixedCached(Tensor input, DecodingContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        return Mix(input, context);
    }

    /// <inheritdoc />
    public long MoveTo(DecodingContext context, Device device) => context.MoveState(this, device);

    /// <inheritdoc />
    public long CachedBytes(DecodingContext context) => context.FindState(this)?.Bytes ?? 0;

    // [batch, time, width] → the heads' outputs [batch, time, Heads · ValueDim] over the context's state (none: zeros).
    private Tensor Mix(Tensor x, DecodingContext? context)
    {
        var s = Spec.Shape;
        int batch = x.Shape[0], time = x.Shape[1], qk = s.KeyHeads * s.KeyDim, values = s.ValueHeads * s.ValueDim;
        SequenceState? own = null;
        var state = context is not null ? context.StateFor(this, States, _provided) : own = Fresh(batch, x.Device);
        try
        {
            IReadOnlyList<int>? starts = context?.RowStarts is { } rowStarts ? [.. rowStarts.Select(r => Math.Clamp(r - context.Length, 0, time))] : null;
            var qkv = Spec.FusedProjection ? Projections[0].Forward(x) : Tensor.Concat([Projections[0].Forward(x), Projections[1].Forward(x), Projections[2].Forward(x)], 2);
            if (Conv is not null)
            {
                qkv = Tensor.CausalConv(qkv.Contiguous(), Conv, ConvBias, state[1], Spec.ConvActivation, starts);
            }

            var q = qkv.Narrow(2, 0, qk).Contiguous().Reshape(batch, time, s.KeyHeads, s.KeyDim);
            var k = qkv.Narrow(2, qk, qk).Contiguous().Reshape(batch, time, s.KeyHeads, s.KeyDim);
            var v = qkv.Narrow(2, 2 * qk, values).Contiguous().Reshape(batch, time, s.ValueHeads, s.ValueDim);
            var shape = s;
            if (Spec.KeyHeadSharing == LinearHeadSharing.Tiled && s.KeyHeads < s.Heads)
            {
                // State head h reads key head h mod KeyHeads: q and k repeated in turn to the state heads.
                int repeats = s.Heads / s.KeyHeads;
                q = q.Reshape(batch, time, 1, s.KeyHeads, s.KeyDim).Expand(batch, time, repeats, s.KeyHeads, s.KeyDim).Contiguous().Reshape(batch, time, s.Heads, s.KeyDim);
                k = k.Reshape(batch, time, 1, s.KeyHeads, s.KeyDim).Expand(batch, time, repeats, s.KeyHeads, s.KeyDim).Contiguous().Reshape(batch, time, s.Heads, s.KeyDim);
                shape = s with { KeyHeads = s.Heads };
            }

            var gateForm = LinearAttentionGates.Of(s.Gate, _provided);
            Tensor? g = null;
            if (gateForm.Input(shape) is { } gateInput)
            {
                g = Gate?.Forward(x) ?? Tensor.Zeros([batch, time, s.Heads * gateInput.Values], x.Device);
                foreach (var step in Spec.GateSteps)
                {
                    g = LinearGateSteps.Of(step.Step, _provided).Apply(g, step.Tensor is null ? null : GateTensor(step.Tensor), step.Constant);
                }

                g = g.Contiguous().Reshape([batch, time, s.Heads, .. gateInput.PerHead]);
            }

            Tensor[] inputs = BetaProjection is null ? [] : [BetaProjection.Forward(x).Sigmoid().Contiguous().Reshape(batch, time, s.Heads)];
            var y = Tensor.LinearAttention(q, k, v, g, inputs, state[0], shape, starts, _provided);
            if (Skip is not null)
            {
                int group = s.Heads / s.ValueHeads;
                var spread = group == 1 ? v : v.Reshape(batch, time, s.ValueHeads, 1, s.ValueDim).Expand(batch, time, s.ValueHeads, group, s.ValueDim).Contiguous();
                // D a head (each head's values by its one D) or a head and value channel, scaled where the values lie.
                var skipped = Skip.Size == s.Heads
                    ? spread.Reshape(batch * time, s.Heads * s.ValueDim).GroupAffine(Skip.Reshape(s.Heads), null, s.Heads, s.ValueDim)
                    : spread.Reshape(batch * time, s.Heads * s.ValueDim).GroupAffine(Skip.Reshape(s.Heads * s.ValueDim), null, s.Heads * s.ValueDim, 1);
                y = y + skipped.Reshape(batch, time, s.Heads, s.ValueDim);
            }

            var rows = y.Contiguous().Reshape(batch * time * s.Heads, s.ValueDim);
            if (Spec.OutputNorm != LinearOutputNorm.None)
            {
                rows = rows.RmsNormalize(Spec.OutputNormEpsilon);
                if (Norm is not null)
                {
                    var gain = Spec.OutputNormOffset == 0f ? Norm : Norm + Spec.OutputNormOffset;
                    rows = Spec.OutputNormPerHead
                        ? rows.Reshape(batch * time, s.Heads * s.ValueDim).GroupAffine(gain.Reshape(s.Heads * s.ValueDim), null, s.Heads * s.ValueDim, 1).Reshape(batch * time * s.Heads, s.ValueDim)
                        : rows.GroupAffine(gain.Reshape(s.ValueDim), null, s.ValueDim, 1);       // the gain over each row where it lies
                }
            }

            var heads = rows.Reshape(batch, time, s.Heads * s.ValueDim);
            if (Spec.OutputNorm == LinearOutputNorm.GatedRms)
            {
                heads = heads * ZProjection!.Forward(x).Silu();
            }

            return heads;
        }
        finally
        {
            own?.Dispose();
        }
    }

    private Tensor GateTensor(string name)
    {
        foreach (var (n, t) in _gateTensors)
        {
            if (n == name)
            {
                return t;
            }
        }

        throw new InvalidOperationException($"The gate step names the tensor '{name}', which the mixer was not given ({string.Join(", ", _gateTensors.Select(g => g.Name))}).");
    }

    // A plain pass's own state: as its kinds start for `batch` sequences, disposed with the pass.
    private SequenceState Fresh(int batch, Device device) => SequenceState.Create(States, batch, device, _provided);
}
