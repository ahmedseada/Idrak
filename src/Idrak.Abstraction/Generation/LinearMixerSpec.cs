// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

/// <summary>How a linear-attention mixer normalizes its heads' outputs before its output projection.</summary>
public enum LinearOutputNorm
{
    /// <summary>As they are.</summary>
    None,

    /// <summary>An RMS norm over each head's values (a gain of ValueDim, or Heads · ValueDim where per head).</summary>
    Rms,

    /// <summary>The RMS norm, then times SiLU(z), z the mixer's gate projection of its input.</summary>
    GatedRms,
}

/// <summary>Where a linear-attention mixer adds its skip term D ⊙ v to the heads' outputs (Mamba2's D), or none.</summary>
public enum LinearSkip
{
    /// <summary>No skip term.</summary>
    None,

    /// <summary>One D a state head.</summary>
    PerHead,

    /// <summary>One D a state head and value channel.</summary>
    PerHeadChannel,
}

/// <summary>
/// How a linear-attention mixer's state heads share fewer key heads (q and k): which key head state head h reads.
/// </summary>
public enum LinearHeadSharing
{
    /// <summary>Each key head by a run of state heads side by side: h · KeyHeads / Heads (as the operation reads them, <see cref="LinearAttentionShape.KeyHeadOf"/>).</summary>
    Grouped,

    /// <summary>The key heads repeated in turn: h mod KeyHeads (the operation reads them so, <see cref="LinearAttentionShape.KeySharing"/>).</summary>
    Tiled,
}

/// <summary>
/// One step of a linear-attention mixer's gate source (<see cref="LinearGateSteps"/>): applied in order to its gate
/// projection's output to give the gate form's input (log-decays g ≤ 0).
/// </summary>
/// <param name="Step">The step's name (a built-in, or a plug-in's).</param>
/// <param name="Tensor">The name of the mixer weight it reads (a bias, a per-head A), or null.</param>
/// <param name="Constant">The constant it reads (a scale), where it reads one.</param>
/// <param name="Shape">The tensor's shape (null: one value a state head and gate value, [Heads · the gate's values a head]).</param>
public sealed record LinearGateStepSpec(string Step, string? Tensor = null, float Constant = 0f, IReadOnlyList<int>? Shape = null);

/// <summary>
/// A linear-attention token mixer's data (what <c>Idrak.Layers.LinearAttentionMixer</c> is built from): the operation's
/// shape (heads, dims, the rule and gate forms), the in-projection split into q, k and v (one fused projection, or one
/// each), the optional short causal convolution over q, k and v together, the gate's source steps, the write strength β
/// (sigmoid of a projection, or none), the skip term, the output norm and its gate. No family is named: every size and
/// form comes from the model's metadata.
/// </summary>
public sealed record LinearMixerSpec
{
    /// <summary>The operation: heads, key and value dims, the rule and gate forms, the query/key norm and scale.</summary>
    public required LinearAttentionShape Shape { get; init; }

    /// <summary>Whether q, k and v come from one projection (in that order, "in_proj"), else one each ("q_proj", "k_proj", "v_proj").</summary>
    public bool FusedProjection { get; init; } = true;

    /// <summary>The short causal convolution's width over q, k and v together (0: none), each channel alone ("conv").</summary>
    public int ConvWidth { get; init; }

    /// <summary>The convolution's activation.</summary>
    public ConvActivation ConvActivation { get; init; } = ConvActivation.Silu;

    /// <summary>Whether the convolution has a bias.</summary>
    public bool ConvBias { get; init; }

    /// <summary>The steps from the gate projection's output ("gate_proj") to the gate form's input, in order (none: the projection's output as it is).</summary>
    public IReadOnlyList<LinearGateStepSpec> GateSteps { get; init; } = [];

    /// <summary>Whether β is sigmoid of a projection ("beta_proj") a head, else none.</summary>
    public bool Beta { get; init; } = true;

    /// <summary>The skip term D ⊙ v ("D").</summary>
    public LinearSkip Skip { get; init; }

    /// <summary>The heads' output norm ("norm"; its gate projection "z_proj" where gated).</summary>
    public LinearOutputNorm OutputNorm { get; init; } = LinearOutputNorm.GatedRms;

    /// <summary>The output norm's epsilon.</summary>
    public float OutputNormEpsilon { get; init; } = 1e-6f;

    /// <summary>Whether the output norm's gain is a head's own (Heads · ValueDim), else one shared by the heads (ValueDim).</summary>
    public bool OutputNormPerHead { get; init; }

    /// <summary>What a plain gain is offset by (as the decoder's norms: 1 where the stored gain is w − 1).</summary>
    public float OutputNormOffset { get; init; }

    /// <summary>Which key head each state head reads where there are fewer key heads (<see cref="LinearHeadSharing"/>).</summary>
    public LinearHeadSharing KeyHeadSharing { get; init; }

    /// <summary>The per-sequence state a mixer of this spec keeps: the operation's [Heads, KeyDim, ValueDim], and the convolution's carry where it has one.</summary>
    public IReadOnlyList<SequenceStateSpec> States(int channels) => ConvWidth > 1
        ? [Shape.StateSpec(), new SequenceStateSpec("conv", [ConvWidth - 1, channels], SequenceStateKinds.CarryName)]
        : [Shape.StateSpec()];

    /// <summary>The spec as JSON (a decoder spec's "linearMixer").</summary>
    public JsonObject ToJson() => new()
    {
        ["heads"] = Shape.Heads, ["keyHeads"] = Shape.KeyHeads, ["valueHeads"] = Shape.ValueHeads, ["keyDim"] = Shape.KeyDim, ["valueDim"] = Shape.ValueDim,
        ["rule"] = Shape.Rule, ["gate"] = Shape.Gate, ["queryKeyNorm"] = Shape.QueryKeyNorm.ToString(), ["normEps"] = Shape.NormEps, ["scale"] = Shape.Scale,
        ["fusedProjection"] = FusedProjection, ["convWidth"] = ConvWidth, ["convActivation"] = ConvActivation.ToString(), ["convBias"] = ConvBias,
        ["gateSteps"] = new JsonArray([.. GateSteps.Select(s => (JsonNode)new JsonObject
        {
            ["step"] = s.Step, ["tensor"] = s.Tensor, ["constant"] = s.Constant, ["shape"] = s.Shape is null ? null : new JsonArray([.. s.Shape.Select(d => (JsonNode)d)]),
        })]),
        ["beta"] = Beta, ["skip"] = Skip.ToString(), ["outputNorm"] = OutputNorm.ToString(), ["outputNormEpsilon"] = OutputNormEpsilon,
        ["outputNormPerHead"] = OutputNormPerHead, ["outputNormOffset"] = OutputNormOffset, ["keyHeadSharing"] = KeyHeadSharing.ToString(),
    };

    /// <summary>The spec <see cref="ToJson"/> wrote.</summary>
    public static LinearMixerSpec FromJson(JsonObject json)
    {
        ArgumentNullException.ThrowIfNull(json);
        return new LinearMixerSpec
        {
            Shape = new LinearAttentionShape((int)json["heads"]!, (int)json["keyHeads"]!, (int)json["valueHeads"]!, (int)json["keyDim"]!, (int)json["valueDim"]!,
                (string)json["rule"]!, (string)json["gate"]!, Enum.Parse<LinearQueryKeyNorm>((string)json["queryKeyNorm"]!), (float)json["normEps"]!, (float)json["scale"]!),
            FusedProjection = (bool)json["fusedProjection"]!,
            ConvWidth = (int)json["convWidth"]!,
            ConvActivation = Enum.Parse<ConvActivation>((string)json["convActivation"]!),
            ConvBias = (bool)json["convBias"]!,
            GateSteps = json["gateSteps"] is JsonArray steps
                ? [.. steps.Select(s => new LinearGateStepSpec((string)s!["step"]!, (string?)s["tensor"], (float)s["constant"]!,
                    s["shape"] is JsonArray shape ? [.. shape.Select(d => (int)d!)] : null))]
                : [],
            Beta = (bool)json["beta"]!,
            Skip = Enum.Parse<LinearSkip>((string)json["skip"]!),
            OutputNorm = Enum.Parse<LinearOutputNorm>((string)json["outputNorm"]!),
            OutputNormEpsilon = (float)json["outputNormEpsilon"]!,
            OutputNormPerHead = (bool)json["outputNormPerHead"]!,
            OutputNormOffset = (float)json["outputNormOffset"]!,
            KeyHeadSharing = json["keyHeadSharing"] is { } sharing ? Enum.Parse<LinearHeadSharing>((string)sharing!) : LinearHeadSharing.Grouped,
        };
    }

    /// <inheritdoc />
    public override string ToString() => string.Create(CultureInfo.InvariantCulture,
        $"linear attention {Shape.Rule}/{Shape.Gate}, {Shape.Heads} heads ({Shape.KeyHeads} key, {Shape.ValueHeads} value), dims {Shape.KeyDim}x{Shape.ValueDim}, conv {ConvWidth}");
}

/// <summary>
/// A step of a linear-attention mixer's gate source (<see cref="LinearGateStepSpec"/>): x → its next value from the
/// library's tensor operations, with the mixer weight it names (or null) and its constant.
/// </summary>
public interface ILinearGateStep
{
    /// <summary>The step's name.</summary>
    string Name { get; }

    /// <summary>The step applied to <paramref name="x"/> [.., per head values], <paramref name="tensor"/> broadcast over its trailing dims.</summary>
    Tensor Apply(Tensor x, Tensor? tensor, float constant);
}

/// <summary>The gate source's steps: the library's (<see cref="BuiltIns"/>) and a plug-in's (an <see cref="ILinearGateStep"/> it provides).</summary>
public static class LinearGateSteps
{
    /// <summary>x + tensor.</summary>
    public static ILinearGateStep AddBias { get; } = new Step("add-bias", (x, t, _) => AddTrailing(x, t!));

    /// <summary>softplus(x) = log(1 + eˣ), computed as max(x, 0) + log(1 + e^−|x|).</summary>
    public static ILinearGateStep Softplus { get; } = new Step("softplus", (x, _, _) => x.Relu() + ((-x.Abs()).Exp() + 1f).Log());

    /// <summary>sigmoid(x).</summary>
    public static ILinearGateStep Sigmoid { get; } = new Step("sigmoid", (x, _, _) => x.Sigmoid());

    /// <summary>log sigmoid(x) = −softplus(−x).</summary>
    public static ILinearGateStep LogSigmoid { get; } = new Step("log-sigmoid", (x, _, _) => -((-x).Relu() + ((-x.Abs()).Exp() + 1f).Log()));

    /// <summary>x · tensor.</summary>
    public static ILinearGateStep Mul { get; } = new Step("mul", (x, t, _) => MulTrailing(x, t!));

    /// <summary>x · −e^tensor (an A kept as its log: Mamba2's A_log).</summary>
    public static ILinearGateStep MulNegExp { get; } = new Step("mul-neg-exp", (x, t, _) => MulTrailing(x, -t!.Exp()));

    /// <summary>x · constant.</summary>
    public static ILinearGateStep Scale { get; } = new Step("scale", (x, _, c) => x * c);

    /// <summary>The tensor itself, whatever x is (a fixed decay: RetNet's log γ a head).</summary>
    public static ILinearGateStep Constant { get; } = new Step("constant", (x, t, _) => Broadcast(t!, x).Contiguous());

    /// <summary>The library's steps.</summary>
    public static IReadOnlyList<ILinearGateStep> BuiltIns { get; } = [AddBias, Softplus, Sigmoid, LogSigmoid, Mul, MulNegExp, Scale, Constant];

    /// <summary>The step <paramref name="name"/> names: among <paramref name="provided"/> first, else the built-ins (case ignored).</summary>
    /// <exception cref="NotSupportedException">No step has that name: the message names those there are.</exception>
    public static ILinearGateStep Of(string name, IEnumerable<object>? provided = null) => LinearForms.Of(name, provided, BuiltIns, s => s.Name, "linear gate step");

    // x + t, t [d] (or [..]) over x's trailing values: added a row at a time where it lies (no copy of t to x's size).
    private static Tensor AddTrailing(Tensor x, Tensor t) => (x.Reshape(x.Size / t.Size, t.Size) + t.Reshape(t.Size)).Reshape(x.Shape);

    // x · t, t over x's trailing values: each row scaled where it lies (Tensor.GroupAffine, no copy of t to x's size); the
    // same products as x times t broadcast.
    private static Tensor MulTrailing(Tensor x, Tensor t) => x.Reshape(x.Size / t.Size, t.Size).GroupAffine(t.Reshape(t.Size), null, t.Size, 1).Reshape(x.Shape);

    // `t` [d] (or [..]) over x [.., d]: its trailing dims.
    private static Tensor Broadcast(Tensor t, Tensor x)
    {
        int rows = x.Size / t.Size;
        return t.Reshape(1, t.Size).Expand(rows, t.Size).Reshape(x.Shape);
    }

    private sealed class Step(string name, Func<Tensor, Tensor?, float, Tensor> apply) : ILinearGateStep
    {
        public string Name => name;

        public Tensor Apply(Tensor x, Tensor? tensor, float constant)
        {
            if (tensor is null && name is "add-bias" or "mul" or "mul-neg-exp" or "constant")
            {
                throw new ArgumentException($"The gate step '{name}' reads a tensor; none was named.");
            }

            return apply(x, tensor, constant);
        }
    }
}
