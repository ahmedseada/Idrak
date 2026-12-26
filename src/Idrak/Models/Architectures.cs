// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Diagnostics;
using System.Text.Json.Nodes;
using Idrak.Layers;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// The pieces model families are made of, for the families of plug-ins and apps (the library has none;
/// Idrak.Text.Plugins and Idrak.Vision.Plugins do):
/// <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec}, string, IReadOnlyList{string}, IReadOnlyList{IRopeScalingMethod})"/> for those sharing
/// the common configuration keys and checkpoint names, the specs read from the common configuration keys
/// (<see cref="CommonSpec(JsonObject, List{string})"/>, <see cref="ExpertSpec"/>), the configuration of a spec (<see cref="CommonConfig"/>) and the
/// common checkpoint names (<see cref="CommonTensorName"/>).
/// </summary>
public static class PretrainedFamilies
{
    /// <summary>
    /// An architecture with the common configuration keys (<see cref="CommonSpec(JsonObject, List{string})"/>) and weight names
    /// (<see cref="CommonTensorName"/>: model.embed_tokens, model.layers.i.self_attn.q_proj, input_layernorm,
    /// post_attention_layernorm, mlp.gate_proj/up_proj/down_proj, model.norm, lm_head), which many families share.
    /// <paramref name="adjust"/> changes the spec read from the common keys (for example biases or q/k norm);
    /// <paramref name="names"/> are the names its checkpoints call it by (<see cref="IPretrainedArchitecture.Names"/>);
    /// <paramref name="scalings"/> the RoPE scaling methods a configuration's rope_scaling is read by (the library's
    /// <see cref="RopeScalings.All"/> when null; a family that scales its own way adds its method).
    /// </summary>
    public static IPretrainedArchitecture CommonArchitecture(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, IReadOnlyList<string>? names = null,
        IReadOnlyList<IRopeScalingMethod>? scalings = null)
    {
        ArgumentNullException.ThrowIfNull(adjust);
        return new CommonDecoder(adjust, scalings ?? RopeScalings.All) { Names = names ?? [] };
    }

    /// <summary>
    /// <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec}, IReadOnlyList{string}, IReadOnlyList{IRopeScalingMethod})"/> that can also write a
    /// spec as config.json (<see cref="IConfigWritingArchitecture.Config"/>, through <see cref="CommonConfig"/> with
    /// <paramref name="modelType"/>), so models of the family can be made from a spec; <paramref name="names"/> are the
    /// names its checkpoints call it by (<see cref="IPretrainedArchitecture.Names"/>), <paramref name="scalings"/> the RoPE scaling
    /// methods its configurations are read by (<see cref="RopeScalings.All"/> when null).
    /// </summary>
    public static IConfigWritingArchitecture CommonArchitecture(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, string modelType, IReadOnlyList<string>? names = null,
        IReadOnlyList<IRopeScalingMethod>? scalings = null)
    {
        ArgumentNullException.ThrowIfNull(adjust);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelType);
        return new CommonDecoderWithConfig(adjust, modelType, scalings ?? RopeScalings.All) { Names = names ?? [] };
    }

    /// <summary>
    /// An architecture from its spec reader and its checkpoint names, with the usual layout
    /// (<see cref="PretrainedArchitecture.TransposedProjection"/>): for a family that only reads its configuration its own way
    /// or names its tensors its own way. A family with more to say implements <see cref="IPretrainedArchitecture"/> and the
    /// capabilities it has. <paramref name="names"/> are the names its checkpoints call it by (<see cref="IPretrainedArchitecture.Names"/>).
    /// </summary>
    public static IPretrainedArchitecture Architecture(Func<JsonObject, List<string>, DecoderSpec> spec, Func<string, string?> tensorName, IReadOnlyList<string>? names = null)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(tensorName);
        return new ReadDecoder(spec, tensorName) { Names = names ?? [] };
    }

    /// <summary>The former name of <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec}, IReadOnlyList{string}, IReadOnlyList{IRopeScalingMethod})"/>, kept for one release.</summary>
    [Obsolete("Renamed CommonArchitecture: it reads the common decoder keys and checkpoint names, whichever family uses them.")]
    public static IPretrainedArchitecture LlamaStyle(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust) => CommonArchitecture(adjust);

    /// <summary>The former name of <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec}, string, IReadOnlyList{string}, IReadOnlyList{IRopeScalingMethod})"/>, kept for one release.</summary>
    [Obsolete("Renamed CommonArchitecture: it reads the common decoder keys and checkpoint names, whichever family uses them.")]
    public static IConfigWritingArchitecture LlamaStyle(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, string modelType) =>
        CommonArchitecture(adjust, modelType);

    // The common keys and names, the spec adjusted by the family.
    private class CommonDecoder(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, IReadOnlyList<IRopeScalingMethod> scalings) : PretrainedArchitecture
    {
        public override DecoderSpec Spec(JsonObject config, List<string> notes) => adjust(config, CommonSpec(config, notes, scalings), notes);

        public override string? TensorName(string name) => CommonTensorName(name);
    }

    // The common architecture that writes a spec back as the common keys, checked by reading them again.
    private sealed class CommonDecoderWithConfig(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, string modelType, IReadOnlyList<IRopeScalingMethod> scalings)
        : CommonDecoder(adjust, scalings), IConfigWritingArchitecture
    {
        public JsonObject Config(DecoderSpec spec) => CheckedConfig(spec, CommonConfig(spec, modelType), Spec, modelType);
    }

    // A family's own spec reader and names.
    private sealed class ReadDecoder(Func<JsonObject, List<string>, DecoderSpec> spec, Func<string, string?> tensorName) : PretrainedArchitecture
    {
        public override DecoderSpec Spec(JsonObject config, List<string> notes) => spec(config, notes);

        public override string? TensorName(string name) => tensorName(name);
    }

    /// <summary>
    /// A spec as the common configuration keys (the inverse of <see cref="CommonSpec(JsonObject, List{string})"/>): hidden_size,
    /// num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, intermediate_size, vocab_size,
    /// max_position_embeddings, rms_norm_eps, rope_theta (and partial_rotary_factor, rope_scaling), hidden_act,
    /// attention_bias, mlp_bias, tie_word_embeddings and the sliding window (sliding_window, layer_types), with
    /// <paramref name="modelType"/> as "model_type". What the keys cannot say (a norm other than RMS, learned positions,
    /// experts, …) is the caller's to check (a family's <see cref="IConfigWritingArchitecture.Config"/> reads the result back).
    /// </summary>
    public static JsonObject CommonConfig(DecoderSpec spec, string modelType)
    {
        ArgumentNullException.ThrowIfNull(spec);
        var c = new JsonObject
        {
            ["model_type"] = modelType,
            ["vocab_size"] = spec.Vocabulary,
            ["hidden_size"] = spec.Dim,
            ["num_hidden_layers"] = spec.Layers,
            ["num_attention_heads"] = spec.Heads,
            ["num_key_value_heads"] = spec.KvHeads,
            ["head_dim"] = spec.HeadDim,
            ["intermediate_size"] = spec.FfDim,
            ["max_position_embeddings"] = spec.MaxPositions,
            ["rms_norm_eps"] = spec.NormEpsilon,
            ["hidden_act"] = spec.Activation switch
            {
                FeedForwardActivation.Silu => "silu",
                FeedForwardActivation.Gelu => "gelu_pytorch_tanh",
                FeedForwardActivation.Relu => "relu",
                _ => throw new NotSupportedException($"Activation {spec.Activation} has no configuration name."),
            },
            ["attention_bias"] = spec.OutputBias,
            ["mlp_bias"] = spec.FeedForwardBias,
            ["tie_word_embeddings"] = spec.TieEmbeddings,
        };
        if (spec.Rope is { } rope)
        {
            c["rope_theta"] = rope.Theta;
            if (rope.RotaryDim is int rotary)
            {
                c["partial_rotary_factor"] = (double)rotary / spec.HeadDim;
            }

            if (rope.Scaling is { } scaling)
            {
                var parameters = scaling.Parameters;
                if ((int?)parameters["max_position_embeddings"] == spec.MaxPositions)
                {
                    parameters.Remove("max_position_embeddings");     // the reader puts the context length back
                }

                parameters["rope_type"] = scaling.Name;                    // the method's own name
                c["rope_scaling"] = parameters;
            }
        }

        if (spec.SlidingWindow is int window)
        {
            c["sliding_window"] = window;
            if (spec.SlidingWindowLayers is { } layers)
            {
                var types = new JsonArray();
                foreach (bool windowed in layers)
                {
                    types.Add((JsonNode)JsonValue.Create(windowed ? "sliding_attention" : "full_attention"));
                }

                c["layer_types"] = types;
            }
        }

        // As a config.json read from disk is: numbers that read as any numeric type (a float written here reads as a double there).
        return JsonNode.Parse(c.ToJsonString())!.AsObject();
    }

    // A family's configuration of a spec, read back by the family and refused when it does not say the same spec (the
    // dropout, a training setting no configuration key holds, aside).
    private static JsonObject CheckedConfig(DecoderSpec spec, JsonObject config, Func<JsonObject, List<string>, DecoderSpec> read, string family)
    {
        DecoderSpec back;
        try
        {
            back = read(config, []);
        }
        catch (Exception e) when (e is NotSupportedException or InvalidDataException)
        {
            throw new NotSupportedException($"The {family} configuration cannot hold this spec: {e.Message}", e);
        }

        var expected = (spec with { Dropout = 0f }).ToJson();
        var actual = (back with { Dropout = 0f }).ToJson();
        if (expected["rope"]?["scaling"]?["parameters"] is JsonObject parameters)
        {
            parameters["max_position_embeddings"] ??= spec.MaxPositions;   // what the reader adds, and the scalings fall back on
        }

        if (!JsonNode.DeepEquals(expected, actual))
        {
            var differ = expected.Select(p => p.Key).Union(actual.Select(p => p.Key)).Where(k => !JsonNode.DeepEquals(expected[k], actual[k]));
            throw new NotSupportedException($"The {family} configuration cannot hold this spec: "
                + string.Join("; ", differ.Select(k => $"{k} would read back as {actual[k]?.ToJsonString() ?? "nothing"}, not {expected[k]?.ToJsonString() ?? "nothing"}")) + ".");
        }

        return config;
    }

    /// <summary>
    /// The spec from the configuration keys most families share (hidden_size, num_attention_heads, rope_theta, …). A
    /// configuration with experts is refused: families with experts read it with <see cref="ExpertSpec"/>.
    /// </summary>
    public static DecoderSpec CommonSpec(JsonObject c, List<string> notes) => CommonSpec(c, notes, RopeScalings.All);

    /// <summary>
    /// <see cref="CommonSpec(JsonObject, List{string})"/> with the RoPE scaling read by <paramref name="scalings"/>' own names
    /// (the library's <see cref="RopeScalings.All"/> and a family's own, such as Llama 3's).
    /// </summary>
    public static DecoderSpec CommonSpec(JsonObject c, List<string> notes, IReadOnlyList<IRopeScalingMethod> scalings)
    {
        ArgumentNullException.ThrowIfNull(scalings);
        if (c["num_local_experts"] is not null || (int?)c["num_experts"] is > 0)
        {
            throw new NotSupportedException("This configuration has experts, which this family does not read; mixture-of-experts families "
                + "(Idrak.Text.Plugins' MixtralForCausalLM, Qwen2MoeForCausalLM, Qwen3MoeForCausalLM, or a family of one's own that reads it with PretrainedFamilies.ExpertSpec) do.");
        }

        return Common(c, notes, scalings);
    }

    /// <summary>
    /// The spec of a mixture-of-experts model: the common keys (<see cref="CommonSpec(JsonObject, List{string})"/>) and the experts' keys:
    /// num_local_experts (Mixtral) or num_experts (Qwen), num_experts_per_tok, moe_intermediate_size (each expert's
    /// hidden size; intermediate_size when absent), shared_expert_intermediate_size (a gated shared expert), norm_topk_prob
    /// (<paramref name="normalizeTopK"/> when absent), and which layers have experts (decoder_sparse_step, mlp_only_layers).
    /// </summary>
    public static DecoderSpec ExpertSpec(JsonObject c, List<string> notes, bool normalizeTopK, IReadOnlyList<IRopeScalingMethod>? scalings = null)
    {
        var spec = Common(c, notes, scalings);
        int experts = (int?)c["num_local_experts"] ?? (int?)c["num_experts"] ?? throw new InvalidDataException("config.json has no 'num_local_experts' or 'num_experts'.");
        int perToken = (int?)c["num_experts_per_tok"] ?? throw new InvalidDataException("config.json has no 'num_experts_per_tok'.");
        if (experts < 1 || perToken < 1 || perToken > experts)
        {
            throw new InvalidDataException($"config.json routes each token to {perToken} of {experts} experts.");
        }

        // Qwen: layer i has experts unless listed in mlp_only_layers, and when (i + 1) is a multiple of decoder_sparse_step.
        int step = Math.Max(1, (int?)c["decoder_sparse_step"] ?? 1);
        var dense = new bool[spec.Layers];                                 // the file's indices: those past the layers mean none
        if (c["mlp_only_layers"] is JsonArray only)
        {
            foreach (var l in only)
            {
                if ((int)l! is int index && (uint)index < (uint)dense.Length)
                {
                    dense[index] = true;
                }
            }
        }

        bool[] layers = [.. Enumerable.Range(0, spec.Layers).Select(i => !dense[i] && (i + 1) % step == 0)];
        if ((double?)c["router_jitter_noise"] is > 0)
        {
            notes.Add("router_jitter_noise (noise on the router's scores while training) is not applied.");
        }

        return spec with
        {
            Experts = experts,
            ExpertsPerToken = perToken,
            ExpertFfDim = (int?)c["moe_intermediate_size"] ?? 0,
            SharedExpertFfDim = (int?)c["shared_expert_intermediate_size"] ?? 0,
            NormalizeTopK = (bool?)c["norm_topk_prob"] ?? normalizeTopK,
            ExpertLayers = layers.All(l => l) ? null : layers,
        };
    }

    // The common keys, experts or not.
    private static DecoderSpec Common(JsonObject c, List<string> notes, IReadOnlyList<IRopeScalingMethod>? scalings)
    {
        int Int(string key) => (int?)c[key] ?? throw new InvalidDataException($"config.json has no '{key}'.");

        int dim = Int("hidden_size"), heads = Int("num_attention_heads");
        int headDim = (int?)c["head_dim"] ?? dim / heads;
        int maxPositions = (int?)c["max_position_embeddings"] ?? 4096;
        float theta = (float?)c["rope_theta"] ?? 10000f;
        int? rotary = c["partial_rotary_factor"] is { } factor ? (int)(headDim * (float)factor) : null;
        // The configuration's RoPE scaling by its own name, matched against the methods' own names (the library's, and the
        // family's own where it hands them over).
        var scaling = RopeScalings.Read(c["rope_scaling"] as JsonObject, maxPositions, scalings ?? RopeScalings.All);

        // Sliding-window attention, as transformers reads it: the window (none when use_sliding_window is false, as Qwen2
        // and Qwen3 have it), in the layers layer_types marks "sliding_attention", else from max_window_layers on (Qwen2,
        // Qwen3), else in every layer (Mistral).
        int layers = Int("num_hidden_layers");
        int? window = (bool?)c["use_sliding_window"] ?? true ? (int?)c["sliding_window"] : null;
        bool[]? windowed = null;
        if (window is not null && c["layer_types"] is JsonArray types)
        {
            windowed = [.. types.Select(type => (string?)type == "sliding_attention")];
        }
        else if (window is not null && (int?)c["max_window_layers"] is int fullLayers)
        {
            windowed = [.. Enumerable.Range(0, layers).Select(i => i >= fullLayers)];
        }

        if (windowed is not null && !windowed.Contains(true))
        {
            (window, windowed) = (null, null);
        }

        string activation = (string?)c["hidden_act"] ?? (string?)c["hidden_activation"] ?? "silu";
        if (activation == "gelu")
        {
            notes.Add("Exact GELU is computed with the tanh approximation (differences below 0.001).");
        }

        bool attentionBias = (bool?)c["attention_bias"] ?? false;
        return new DecoderSpec
        {
            Vocabulary = Int("vocab_size"), Dim = dim, Layers = layers, Heads = heads,
            KvHeads = (int?)c["num_key_value_heads"] ?? heads, HeadDim = headDim, FfDim = Int("intermediate_size"), MaxPositions = maxPositions,
            NormEpsilon = (float?)c["rms_norm_eps"] ?? 1e-6f,
            Activation = activation switch
            {
                "silu" or "swish" => FeedForwardActivation.Silu,
                "gelu" or "gelu_new" or "gelu_pytorch_tanh" or "gelu_fast" => FeedForwardActivation.Gelu,
                "relu" => FeedForwardActivation.Relu,
                _ => throw new NotSupportedException($"Activation '{activation}' is not supported."),
            },
            Rope = new RopeSettings(theta, rotary, Interleaved: false) { Scaling = scaling },
            QkvBias = attentionBias, OutputBias = attentionBias, FeedForwardBias = (bool?)c["mlp_bias"] ?? false,
            TieEmbeddings = (bool?)c["tie_word_embeddings"] ?? false,
            SlidingWindow = window, SlidingWindowLayers = windowed,
        };
    }

    /// <summary>
    /// Idrak weight names → the common checkpoint names (model.embed_tokens, model.layers.i.self_attn.q_proj, …, model.norm,
    /// lm_head); null for a weight they do not name.
    /// </summary>
    public static string? CommonTensorName(string name)
    {
        if (name == "embed.weight")
        {
            return "model.embed_tokens.weight";
        }

        if (name == "norm.weight")
        {
            return "model.norm.weight";
        }

        if (name.StartsWith("head.", StringComparison.Ordinal))
        {
            return "lm_head." + name[5..];
        }

        // layers.{i}.{part}
        var parts = name.Split('.');
        if (parts.Length < 4 || parts[0] != "layers")
        {
            return null;
        }

        string layer = $"model.layers.{parts[1]}", rest = string.Join('.', parts[2..]);
        return rest switch
        {
            "attn_norm.weight" => $"{layer}.input_layernorm.weight",
            "mlp_norm.weight" => $"{layer}.post_attention_layernorm.weight",
            "attn.q_norm.weight" => $"{layer}.self_attn.q_norm.weight",
            "attn.k_norm.weight" => $"{layer}.self_attn.k_norm.weight",
            _ when rest.StartsWith("attn.", StringComparison.Ordinal) => $"{layer}.self_attn.{parts[3]}_proj.{parts[^1]}",
            _ when rest.StartsWith("mlp.", StringComparison.Ordinal) => $"{layer}.mlp.{parts[3]}_proj.{parts[^1]}",
            _ => null,
        };
    }

    /// <summary>The former name of <see cref="CommonTensorName"/>, kept for one release.</summary>
    [Obsolete("Renamed CommonTensorName: the checkpoint names are the common ones, whichever family uses them.")]
    public static string? LlamaTensorName(string name) => CommonTensorName(name);
}

/// <summary>
/// Reads a model's weights from a safetensors checkpoint through an architecture's name mapping. Keeps the time spent
/// reading and merging, for
/// <see cref="PretrainedModel.LoadTimes"/>.
/// </summary>
internal sealed class CheckpointWeights(ITensorStore reader, IPretrainedArchitecture architecture) : IWeightSource
{
    private long _readTicks, _mergeTicks;

    public HashSet<string> Used { get; } = [];

    /// <summary>A PEFT adapter whose updates are added to the weights as they are read (null for none).</summary>
    public AdapterMerge? Adapter { get; init; }

    /// <summary>What tells the load's progress as each stored tensor is begun (null for none).</summary>
    public LoadProgress? Progress { get; init; }

    /// <summary>The time spent in the store's reads so far: its file reads and the conversion to the layer's layout.</summary>
    public TimeSpan ReadTime => Stopwatch.GetElapsedTime(0, _readTicks);

    /// <summary>The time spent adding the adapter's updates to the weights so far.</summary>
    public TimeSpan MergeTime => Stopwatch.GetElapsedTime(0, _mergeTicks);

    /// <summary>
    /// A deferred build (plan 23, C8b): each weight is checked against the checkpoint's header and answered with a placeholder
    /// (<see cref="DeferredTensors.Placeholder"/>), nothing read; the loader gives each tensor its source afterwards.
    /// </summary>
    public bool Deferred { get; init; }

    /// <summary>The type the stored weights are written as (<see cref="PretrainedOptions.Weights"/>), or null: kept as stored.</summary>
    public IElementType? Writes { get; init; }

    /// <summary>How each weight matrix takes its type from <see cref="Writes"/> (<see cref="PretrainedOptions.WeightMix"/>), or null: the type for every one.</summary>
    public IWeightMix? Mix { get; init; }

    // Where given, each stored tensor written as another type than it is stored in (Writes) is listed as it is made: its
    // stored name and the tensor holding its bytes (ConvertedCopies writes a converted copy of the checkpoint from them).
    internal List<(string Stored, Tensor Kept)>? Converted { get; init; }

    public float[]? Read(string name, IReadOnlyList<int> shape)
    {
        if (Stored(name, shape) is not { } stored)
        {
            return null;
        }

        if (Deferred)
        {
            return DeferredTensors.Placeholder(shape.Aggregate(1, (a, b) => checked(a * b)));
        }

        // Transposed while reading: one full array per tensor instead of the stored order plus its transpose.
        bool transposed = architecture.Transposed(name);
        long start = Stopwatch.GetTimestamp();
        var values = transposed ? reader.ReadTransposed(stored) : reader.Read(stored);
        long read = Stopwatch.GetTimestamp();
        _readTicks += read - start;
        if (transposed && Adapter is not null && stored.EndsWith(".weight", StringComparison.Ordinal))
        {
            Adapter.AddTo(stored[..^".weight".Length], values, shape[0], shape[1]);
            _mergeTicks += Stopwatch.GetTimestamp() - read;
        }

        return values;
    }

    /// <summary>
    /// The float32 values <see cref="Read"/> gives for <paramref name="name"/> [<paramref name="shape"/>], made on
    /// <paramref name="device"/> a bounded piece at a time where its memory is not the host's (a weight a device computes as
    /// float32 values: one written as float32, PretrainedOptions.Weights, where its products read no float32 rows). The
    /// stored rows go in pieces of at most Tensor.PieceValues values, read through the store (ITensorStore.ReadRows) into one
    /// pooled buffer and uploaded at their place (Backend.UploadRange). A transposed weight's pieces go into a scratch of
    /// the stored layout on the device, which a device copy (Backend.Permute: the same values) lays out as the layer reads
    /// them, the scratch given back at once; where the device does not report room for that scratch
    /// (Backend.AvailableMemory), the transposed values are made on the host in one buffer the build keeps for its
    /// transposes (as large as the largest, let go by <see cref="ReleaseScratch"/>) and uploaded. So the
    /// host holds a piece, not the tensor's stored bytes, its values and their transpose, each a whole array left to the
    /// collector. Null where it does not apply (the caller reads the values then): the host's memory (the CPU), a deferred
    /// build, an adapter adding to the weights, a store that reads no rows of it.
    /// </summary>
    public Tensor? ReadOnto(string name, IReadOnlyList<int> shape, Device device)
    {
        if (Deferred || Adapter is not null || device.Type == DeviceType.Cpu || Stored(name, shape) is not { } stored)
        {
            return null;
        }

        var storedShape = reader.ShapeOf(stored);
        bool transposed = architecture.Transposed(name);
        int rows = storedShape.Length > 0 ? storedShape[0] : 1;
        long total = shape.Aggregate(1L, (a, b) => a * b);
        if (rows <= 0 || total <= 0 || total > int.MaxValue || transposed && storedShape.Length != 2)
        {
            return null;
        }

        int rowValues = (int)(total / rows), step = (int)Math.Clamp(Tensor.PieceValues / Math.Max(1, rowValues), 1, rows);
        var backend = device.Backend;
        long start = Stopwatch.GetTimestamp();
        float[] piece = ArrayPool<float>.Shared.Rent((int)Math.Min(total, (long)step * rowValues));
        var made = Tensor.Empty([.. shape], device, track: false);
        Storage? scratch = null;
        float[]? whole = null;
        try
        {
            // A transposed weight: the stored layout on the device where it has room, else the transpose on the host.
            if (transposed && backend.AvailableMemory() is { } room && room >= total * sizeof(float))
            {
                scratch = backend.Allocate((int)total, zeroed: false);
                if (!_scratched.Contains(backend))
                {
                    _scratched.Add(backend);
                }
            }
            else if (transposed)
            {
                // One buffer for the build's transposes, grown to the largest (never the pool's: it would keep it).
                whole = _transposes is { } held && held.Length >= total ? held : _transposes = GC.AllocateUninitializedArray<float>((int)total);
            }

            for (int first = 0; first < rows; first += step)
            {
                int count = Math.Min(step, rows - first), length = count * rowValues;
                var values = piece.AsSpan(0, length);
                if (!reader.ReadRows(stored, first, count, values))
                {
                    made.Dispose();
                    return null;                                            // read whole by the caller
                }

                if (whole is not null)
                {
                    // Stored rows [first, first + count) are the transpose's columns there.
                    for (int r = 0; r < count; r++)
                    {
                        for (int c = 0; c < rowValues; c++)
                        {
                            whole[(long)c * rows + first + r] = values[r * rowValues + c];
                        }
                    }
                }
                else
                {
                    backend.UploadRange(values, scratch ?? made.Storage, first * rowValues);
                }
            }

            if (scratch is not null)
            {
                backend.Permute(scratch, made.Storage, [rowValues, rows], [1, rowValues], accumulate: false);
            }
            else if (whole is not null)
            {
                backend.Upload(whole.AsSpan(0, (int)total), made.Storage);
            }

            made.RequiresGrad = true;
            return made;
        }
        catch
        {
            made.Dispose();
            throw;
        }
        finally
        {
            scratch?.Release();
            ArrayPool<float>.Shared.Return(piece);
            _readTicks += Stopwatch.GetTimestamp() - start;
        }
    }

    // The devices a transposed weight's scratch was made on (ReadOnto), whose pools keep its block until ReleaseScratch, and
    // the host buffer of the transposes made where a device had no room for one (the largest so far).
    private readonly List<Backend> _scratched = [];
    private float[]? _transposes;

    /// <summary>
    /// Once the build has made its weights: the blocks the transposed weights' scratches left in each device's pool
    /// (<see cref="ReadOnto"/>) given back (Backend.ReleaseCachedMemory), so the scratch of the largest weight (an untied
    /// head) is not held for a use that does not come, and the host buffer of the transposes let go. Nothing where neither
    /// was made.
    /// </summary>
    public void ReleaseScratch()
    {
        foreach (var backend in _scratched)
        {
            backend.ReleaseCachedMemory();
        }

        _scratched.Clear();
        _transposes = null;
    }

    public Tensor? ReadStored(string name, IReadOnlyList<int> stored, Device device) => Kept(name, stored, device, Writes, weight: true, device);

    // A weight matrix made on `device` for the device that runs it, `runsOn` (an expert made on the host while a cache on
    // the layer's device runs it): kept in the form runsOn's product takes (float32 as values where its stored product reads
    // no float32 rows), so the copy it runs is the one a load onto runsOn would have made. `inPlace`: a projection's weight,
    // which only products read, so it may be held over the checkpoint file's mapping where `device` reads it there (Kept).
    internal Tensor? ReadStoredFor(string name, IReadOnlyList<int> stored, Device device, Device runsOn, bool inPlace = false) =>
        Kept(name, stored, device, Writes, weight: true, runsOn, inPlace);

    // A vector the layers read as it is (a norm's gain or shift, a bias): its stored type, whatever the weights are written as.
    public Tensor? ReadAsStored(string name, IReadOnlyList<int> shape, Device device) => Kept(name, shape, device, writes: null, weight: false, device);

    // What the checkpoint's format added to the stored values (a GGUF converter's 1 on a norm's gain): a vector read as stored
    // holds it, the layer applies it at use.
    public float AddedOffset(string name) => architecture.TensorName(name) is { } stored && reader.Contains(stored) ? reader.AddedOffset(stored) : 0f;

    // The tensor as kept: of writes (as it gives itself for this tensor's rows) where given and its rows are whole groups
    // of that type's blocks, else of its stored type; null where that is the device's own float32 (read as values then),
    // but a weight matrix where the stored product of the device that runs it (`runsOn`) reads float32 rows itself
    // (Backend.StoredFloat32).
    private Tensor? Kept(string name, IReadOnlyList<int> stored, Device device, IElementType? writes, bool weight, Device runsOn, bool inPlace = false)
    {
        if (weight && writes is not null && Mix is { } mix && stored.Count == 2)
        {
            // The mix's type for this matrix, told the type its checkpoint stores it in.
            var storedType = architecture.TensorName(name) is { } storedAs && reader.Contains(storedAs) ? reader.TypeOf(storedAs) : null;
            writes = mix.TypeOf(WeightMatrix.Of(name, stored, storedType), writes) ?? writes;
        }

        if (Deferred)
        {
            return DeferredKept(name, stored, writes, weight);
        }

        if (architecture.TensorName(name) is not { } storedName || !reader.Contains(storedName) || !reader.ShapeOf(storedName).SequenceEqual(stored)
            || Adapter is not null && storedName.EndsWith(".weight", StringComparison.Ordinal) && Adapter.Updates(storedName[..^".weight".Length]))
        {
            return null;                                                    // read as float32 values (an adapter merges into those)
        }

        // The type it is kept as: the one asked, as the type gives itself for rows of this weight's (ForRow, asked once here
        // for this weight: int8's carry a scale a row), where its rows are whole groups of that type's blocks; else its own.
        // The weight's tensor carries the type it was given.
        var type = reader.TypeOf(storedName);
        int columns = stored[^1];
        long values = stored.Aggregate(1L, (a, b) => a * b);
        // Values stored with an offset added (a GGUF converter's 1 on a norm's gain) are kept as stored, the offset applied
        // where they are read (the norm's); a product's weights take none.
        float added = reader.AddedOffset(storedName);
        if (added != 0 && weight)
        {
            throw new NotSupportedException($"'{storedName}' is stored with {added} added to every value: a product reads its weights as stored and applies no offset.");
        }

        var target = writes?.ForRow(columns) is { } asked && asked.ByteCount(2L * columns) == 2 * asked.ByteCount(columns) ? asked : type;
        if (target.Native == NativeKind.Float32 && !(weight && stored.Count == 2 && runsOn.Backend.StoredFloat32) && added == 0)
        {
            return null;                                                    // the device's own float32: read as values
        }

        if (Used.Add(storedName))
        {
            Progress?.Read(storedName);
        }

        if (target.Native == NativeKind.Float32 && type.Native == NativeKind.Float32 && !weight)
        {
            // Float32 as stored, its offset still in it: the device's own float32 tensor of the stored words, as a value read
            // is (a parameter that takes gradients).
            long began = Stopwatch.GetTimestamp();
            var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(reader.ReadStored(storedName)).ToArray();
            _readTicks += Stopwatch.GetTimestamp() - began;
            return Tensor.Persistent(words, [.. stored], device, requiresGrad: true);
        }

        // Made in place a piece of rows at a time (Tensor.Stored's writer): a tensor's bytes may pass what one array holds
        // (int64's 151,936 x 2,048 token table is 2.49 GB), and no copy of them whole is made on the way.
        long start = Stopwatch.GetTimestamp();
        Tensor kept;
        if (target.Description == type.Description && inPlace && weight && stored.Count == 2 && ComputeResources.MapWeights && device.Backend is IMappedStorageBackend mapper
            && Idrak.Abstraction.Devices.Cpu.CpuBackend.ReadsInPlace(target, columns) && reader.MapStored(storedName) is { } mapping)
        {
            // The same bits where the file holds them, on a device whose products read them in place (the CPU's described
            // lane): the weight is the file's mapped pages, no copy of it made (the system's page cache holds them once,
            // given back under pressure and read again from the file).
            kept = Tensor.OverStored(mapper.MapStorage(mapping, target, values), [.. stored], device);
        }
        else if (target.Description == type.Description)
        {
            // The same bits, by the descriptions' value: as stored, each piece read into the tensor's memory; a store that
            // reads no part of a tensor's bytes gives them whole, once.
            byte[]? whole = null;
            kept = Tensor.Stored(target, [.. stored], (first, count, destination) =>
            {
                if (whole is null && reader.ReadStoredRows(storedName, first, count, destination))
                {
                    return;
                }

                whole ??= reader.ReadStored(storedName);
                whole.AsSpan(checked((int)(first * (destination.Length / Math.Max(1L, count)))), destination.Length).CopyTo(destination);
            }, device);
        }
        else
        {
            // Written as the type asked, by its encoder, a piece of rows at a time from their float32 values (each group's
            // bytes from its own values alone: the same bytes as whole); a store that reads no part of a tensor gives its
            // values whole, once.
            long rowValues = values / Math.Max(1, stored[0]);
            float[]? all = null;
            float[]? piece = null;
            try
            {
                kept = Tensor.Stored(target, [.. stored], (first, count, destination) =>
                {
                    int length = checked((int)(count * rowValues));
                    if (all is null)
                    {
                        if (piece is null || piece.Length < length)
                        {
                            if (piece is not null)
                            {
                                ArrayPool<float>.Shared.Return(piece);
                            }

                            piece = ArrayPool<float>.Shared.Rent(Math.Max(1, length));
                        }

                        if (reader.ReadRows(storedName, first, count, piece.AsSpan(0, length)))
                        {
                            destination.Clear();
                            target.Write(piece.AsSpan(0, length), destination);
                            return;
                        }
                    }

                    all ??= reader.Read(storedName);
                    destination.Clear();
                    target.Write(all.AsSpan(checked((int)(first * rowValues)), length), destination);
                }, device);
            }
            finally
            {
                if (piece is not null)
                {
                    ArrayPool<float>.Shared.Return(piece);
                }
            }

            if (Converted is { } converted)
            {
                lock (converted)
                {
                    converted.Add((storedName, kept));
                }
            }
        }

        _readTicks += Stopwatch.GetTimestamp() - start;
        return kept;
    }

    // Whether the weight matrix `name` [stored] becomes a float32 master only so `runsOn` can compute it: kept as float32
    // (its checkpoint's float32, or float32 asked), which a device whose products read no float32 rows
    // (Backend.StoredFloat32 false) takes as a master [in, out] where the CPU keeps it as stored. A load for inference keeps
    // a checkpoint's type, so such a master takes no gradient until a trainer makes it (TrainStoredWeights, Unfreeze,
    // the pretrainers' trained parts).
    internal bool ComputesAsMaster(string name, IReadOnlyList<int> stored, Device runsOn)
    {
        if (Deferred || stored.Count != 2 || runsOn.Backend.StoredFloat32 || architecture.TensorName(name) is not { } storedName || !reader.Contains(storedName)
            || !reader.ShapeOf(storedName).SequenceEqual(stored) || reader.AddedOffset(storedName) != 0
            || Adapter is not null && storedName.EndsWith(".weight", StringComparison.Ordinal) && Adapter.Updates(storedName[..^".weight".Length]))
        {
            return false;
        }

        var type = reader.TypeOf(storedName);
        int columns = stored[^1];
        var target = Writes?.ForRow(columns) is { } asked && asked.ByteCount(2L * columns) == 2 * asked.ByteCount(columns) ? asked : type;
        return target.Native == NativeKind.Float32;
    }

    // A deferred build's weight matrix its checkpoint stores as float32 (no offset, no adapter adding to it, no other type
    // asked): kept as stored, [out, in] of float32, exactly as a direct load keeps one, a placeholder of no memory its
    // source fills when it moves (PretrainedModel.BindDeferred). The build does not know its device, so the layer gives
    // the weight that device's form when it lands (Linear.MoveTo, Embedding.MoveTo: float32 values where the device's
    // products read no float32 rows, Backend.StoredFloat32). Anything else null: read as float32 values.
    private Tensor? DeferredKept(string name, IReadOnlyList<int> stored, IElementType? writes, bool weight)
    {
        if (!weight || stored.Count != 2 || writes is not null || architecture.TensorName(name) is not { } storedName || !reader.Contains(storedName)
            || !reader.ShapeOf(storedName).SequenceEqual(stored) || reader.TypeOf(storedName).Native != NativeKind.Float32 || reader.AddedOffset(storedName) != 0
            || Adapter is not null && storedName.EndsWith(".weight", StringComparison.Ordinal) && Adapter.Updates(storedName[..^".weight".Length]))
        {
            return null;
        }

        if (Used.Add(storedName))
        {
            Progress?.Read(storedName);
        }

        return Tensor.Empty([.. stored], Idrak.Abstraction.Types.F32.Type, DeferredTensors.Device, track: false);
    }

    // A tensor read as stored (no transposition, no adapter adding to it): its rows are the store's rows.
    private bool AsStored(string name, string stored) =>
        !Deferred && !architecture.Transposed(name) && (Adapter is null || !stored.EndsWith(".weight", StringComparison.Ordinal) || !Adapter.Updates(stored[..^".weight".Length]));

    public bool ReadRows(string name, IReadOnlyList<int> shape, int first, int count, Span<float> destination)
    {
        if (Stored(name, shape) is not { } stored || !AsStored(name, stored))
        {
            return false;
        }

        long start = Stopwatch.GetTimestamp();
        bool read = reader.ReadRows(stored, first, count, destination);
        _readTicks += Stopwatch.GetTimestamp() - start;
        return read;
    }

    public string? IdentityOf(string name, IReadOnlyList<int> shape) =>
        !Deferred && Stored(name, shape) is { } stored
        && (Adapter is null || !stored.EndsWith(".weight", StringComparison.Ordinal) || !Adapter.Updates(stored[..^".weight".Length]))
        && reader.IdentityOf(stored) is { } identity
            ? $"{identity}|{(architecture.Transposed(name) ? "transposed" : "as stored")}"
            : null;

    // The stored name of the weight `name` [shape] (marked used), or null when the checkpoint does not have it.
    private string? Stored(string name, IReadOnlyList<int> shape)
    {
        if (architecture.TensorName(name) is not { } stored || !reader.Contains(stored))
        {
            return null;
        }

        if (Used.Add(stored))
        {
            Progress?.Read(stored);
        }

        var storedShape = reader.ShapeOf(stored);
        int[] expected = architecture.Transposed(name) ? [.. shape.Reverse()] : [.. shape];
        if (!storedShape.SequenceEqual(expected))
        {
            throw new InvalidDataException($"'{stored}' is [{string.Join(", ", storedShape)}]; the model expects [{string.Join(", ", expected)}] for {name}.");
        }

        return stored;
    }
}

/// <summary>
/// A load's progress (<see cref="PretrainedOptions.Progress"/>): the checkpoint's tensors and their values counted once from
/// its header, then each stored tensor as the build begins to read it; the start and the end said too.
/// </summary>
internal sealed class LoadProgress
{
    private readonly IProgress<PretrainedLoadProgress> _progress;
    private readonly ITensorStore _reader;                                // each tensor's size asked of it as it is begun
    private readonly int _count;
    private readonly long _total;
    private int _tensors;
    private long _values;

    private LoadProgress(IProgress<PretrainedLoadProgress> progress, ITensorStore reader, int count, long total)
    {
        (_progress, _reader, _count, _total) = (progress, reader, count, total);
    }

    // The values of a tensor of `shape` (a dimension below 0 counts as none).
    private static long Size(int[] shape)
    {
        long size = 1;
        foreach (int dimension in shape)
        {
            size *= Math.Max(0, dimension);
        }

        return size;
    }

    /// <summary>The progress of a load from <paramref name="reader"/> told to <paramref name="progress"/>, or null when none listens (no work then).</summary>
    public static LoadProgress? Of(ITensorStore reader, IProgress<PretrainedLoadProgress>? progress)
    {
        if (progress is null)
        {
            return null;
        }

        int count = 0;
        long total = 0;
        foreach (var name in reader.Names)
        {
            count++;
            total += Size(reader.ShapeOf(name));
        }

        return new LoadProgress(progress, reader, count, total);
    }

    /// <summary>Nothing read yet.</summary>
    public void Begin() => _progress.Report(new PretrainedLoadProgress(0, _count, 0, _total));

    /// <summary>The stored tensor <paramref name="stored"/> is begun (the ones before it are read).</summary>
    public void Read(string stored)
    {
        _tensors++;
        _values += _reader.Contains(stored) ? Size(_reader.ShapeOf(stored)) : 0;
        _progress.Report(new PretrainedLoadProgress(_tensors, _count, _values, _total));
    }

    /// <summary>Every tensor read (those the model does not use too).</summary>
    public void End() => _progress.Report(new PretrainedLoadProgress(_count, _count, _total, _total));
}
