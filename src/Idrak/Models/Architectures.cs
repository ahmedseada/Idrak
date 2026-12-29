// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Text.Json.Nodes;
using Idrak.Layers;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// The pieces model families are made of, for the families of plug-ins and apps (the library registers none in
/// <see cref="PretrainedArchitectures"/>; Idrak.Text.Plugins and Idrak.Vision.Plugins do):
/// <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec}, string)"/> for those sharing
/// the common configuration keys and checkpoint names, the specs read from the common configuration keys
/// (<see cref="CommonSpec"/>, <see cref="ExpertSpec"/>), the configuration of a spec (<see cref="CommonConfig"/>) and the
/// common checkpoint names (<see cref="CommonTensorName"/>).
/// </summary>
public static class PretrainedFamilies
{
    /// <summary>
    /// An architecture with the common configuration keys (<see cref="CommonSpec"/>) and weight names
    /// (<see cref="CommonTensorName"/>: model.embed_tokens, model.layers.i.self_attn.q_proj, input_layernorm,
    /// post_attention_layernorm, mlp.gate_proj/up_proj/down_proj, model.norm, lm_head), which many families share.
    /// <paramref name="adjust"/> changes the spec read from the common keys (for example biases or q/k norm).
    /// </summary>
    public static IPretrainedArchitecture CommonArchitecture(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust)
    {
        ArgumentNullException.ThrowIfNull(adjust);
        return new CommonDecoder(adjust);
    }

    /// <summary>
    /// <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec})"/> that can also write a
    /// spec as config.json (<see cref="IConfigWritingArchitecture.Config"/>, through <see cref="CommonConfig"/> with
    /// <paramref name="modelType"/>), so models of the family can be made from a spec.
    /// </summary>
    public static IConfigWritingArchitecture CommonArchitecture(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, string modelType)
    {
        ArgumentNullException.ThrowIfNull(adjust);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelType);
        return new CommonDecoderWithConfig(adjust, modelType);
    }

    /// <summary>
    /// An architecture from its spec reader and its checkpoint names, with the usual layout
    /// (<see cref="PretrainedArchitecture.TransposedProjection"/>): for a family that only reads its configuration its own way
    /// or names its tensors its own way. A family with more to say implements <see cref="IPretrainedArchitecture"/> and the
    /// capabilities it has.
    /// </summary>
    public static IPretrainedArchitecture Architecture(Func<JsonObject, List<string>, DecoderSpec> spec, Func<string, string?> tensorName)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(tensorName);
        return new ReadDecoder(spec, tensorName);
    }

    /// <summary>The former name of <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec})"/>, kept for one release.</summary>
    [Obsolete("Renamed CommonArchitecture: it reads the common decoder keys and checkpoint names, whichever family uses them.")]
    public static IPretrainedArchitecture LlamaStyle(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust) => CommonArchitecture(adjust);

    /// <summary>The former name of <see cref="CommonArchitecture(Func{JsonObject, DecoderSpec, List{string}, DecoderSpec}, string)"/>, kept for one release.</summary>
    [Obsolete("Renamed CommonArchitecture: it reads the common decoder keys and checkpoint names, whichever family uses them.")]
    public static IConfigWritingArchitecture LlamaStyle(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, string modelType) =>
        CommonArchitecture(adjust, modelType);

    // The common keys and names, the spec adjusted by the family.
    private class CommonDecoder(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust) : PretrainedArchitecture
    {
        public override DecoderSpec Spec(JsonObject config, List<string> notes) => adjust(config, CommonSpec(config, notes), notes);

        public override string? TensorName(string name) => CommonTensorName(name);
    }

    // The common architecture that writes a spec back as the common keys, checked by reading them again.
    private sealed class CommonDecoderWithConfig(Func<JsonObject, DecoderSpec, List<string>, DecoderSpec> adjust, string modelType)
        : CommonDecoder(adjust), IConfigWritingArchitecture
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
    /// A spec as the common configuration keys (the inverse of <see cref="CommonSpec"/>): hidden_size,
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

                parameters["rope_type"] = scaling.Type;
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
    public static DecoderSpec CommonSpec(JsonObject c, List<string> notes)
    {
        if (c["num_local_experts"] is not null || (int?)c["num_experts"] is > 0)
        {
            throw new NotSupportedException("This configuration has experts, which this family does not read; mixture-of-experts families "
                + "(Idrak.Text.Plugins' MixtralForCausalLM, Qwen2MoeForCausalLM, Qwen3MoeForCausalLM, or one registered with PretrainedFamilies.ExpertSpec) do.");
        }

        return Common(c, notes);
    }

    /// <summary>
    /// The spec of a mixture-of-experts model: the common keys (<see cref="CommonSpec"/>) and the experts' keys:
    /// num_local_experts (Mixtral) or num_experts (Qwen), num_experts_per_tok, moe_intermediate_size (each expert's
    /// hidden size; intermediate_size when absent), shared_expert_intermediate_size (a gated shared expert), norm_topk_prob
    /// (<paramref name="normalizeTopK"/> when absent), and which layers have experts (decoder_sparse_step, mlp_only_layers).
    /// </summary>
    public static DecoderSpec ExpertSpec(JsonObject c, List<string> notes, bool normalizeTopK)
    {
        var spec = Common(c, notes);
        int experts = (int?)c["num_local_experts"] ?? (int?)c["num_experts"] ?? throw new InvalidDataException("config.json has no 'num_local_experts' or 'num_experts'.");
        int perToken = (int?)c["num_experts_per_tok"] ?? throw new InvalidDataException("config.json has no 'num_experts_per_tok'.");
        if (experts < 1 || perToken < 1 || perToken > experts)
        {
            throw new InvalidDataException($"config.json routes each token to {perToken} of {experts} experts.");
        }

        // Qwen: layer i has experts unless listed in mlp_only_layers, and when (i + 1) is a multiple of decoder_sparse_step.
        int step = Math.Max(1, (int?)c["decoder_sparse_step"] ?? 1);
        var dense = c["mlp_only_layers"] is JsonArray only ? only.Select(l => (int)l!).ToHashSet() : [];
        bool[] layers = [.. Enumerable.Range(0, spec.Layers).Select(i => !dense.Contains(i) && (i + 1) % step == 0)];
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
    private static DecoderSpec Common(JsonObject c, List<string> notes)
    {
        int Int(string key) => (int?)c[key] ?? throw new InvalidDataException($"config.json has no '{key}'.");

        int dim = Int("hidden_size"), heads = Int("num_attention_heads");
        int headDim = (int?)c["head_dim"] ?? dim / heads;
        int maxPositions = (int?)c["max_position_embeddings"] ?? 4096;
        float theta = (float?)c["rope_theta"] ?? 10000f;
        int? rotary = c["partial_rotary_factor"] is { } factor ? (int)(headDim * (float)factor) : null;
        RopeScaling? scaling = null;
        if (c["rope_scaling"] is JsonObject s)
        {
            string type = (string?)s["rope_type"] ?? (string?)s["type"] ?? "default";
            if (type != "default")
            {
                if (!RopeScalings.Contains(type))
                {
                    throw new NotRegisteredException(nameof(RopeScalings), type, RopeScalings.Names,
                        $"RoPE scaling '{type}' is not registered ({string.Join(", ", RopeScalings.Names)}); add it with RopeScalings.Register, "
                        + "reference Idrak.Text.Plugins (a family's own scaling) and call TextPlugins.RegisterAll(), or remove rope_scaling to use the model within its original context.");
                }

                // The parameters as the configuration gives them, plus the model's context length, which several methods
                // fall back on (yarn without original_max_position_embeddings; dynamic always).
                var parameters = (JsonObject)s.DeepClone();
                parameters.Remove("type");
                parameters.Remove("rope_type");
                parameters["max_position_embeddings"] ??= maxPositions;
                scaling = new RopeScaling(type, parameters);
            }
        }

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
            Rope = new RopeSettings(theta, rotary, Interleaved: false, scaling),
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
/// Reads a model's weights from a safetensors checkpoint through an architecture's name mapping; bfloat16 weights of
/// bfloat16 tensors as their stored bits (<see cref="ReadBFloat16"/>). Keeps the time spent reading and merging, for
/// <see cref="PretrainedModel.LoadTimes"/>.
/// </summary>
internal sealed class CheckpointWeights(ITensorStore reader, IPretrainedArchitecture architecture) : IWeightSource
{
    private long _readTicks, _mergeTicks, _uploadTicks;

    public HashSet<string> Used { get; } = [];

    /// <summary>A PEFT adapter whose updates are added to the weights as they are read (null for none).</summary>
    public AdapterMerge? Adapter { get; init; }

    /// <summary>What tells the load's progress as each stored tensor is begun (null for none).</summary>
    public LoadProgress? Progress { get; init; }

    /// <summary>The time spent in the store's reads so far: its file reads and the conversion to the layer's layout.</summary>
    public TimeSpan ReadTime => Stopwatch.GetElapsedTime(0, _readTicks);

    /// <summary>The time spent adding the adapter's updates to the weights so far.</summary>
    public TimeSpan MergeTime => Stopwatch.GetElapsedTime(0, _mergeTicks);

    /// <summary>The time spent putting bfloat16 weights read as their bits on the device so far (memory and upload).</summary>
    public TimeSpan UploadTime => Stopwatch.GetElapsedTime(0, _uploadTicks);

    /// <summary>
    /// A deferred build: each weight is checked against the checkpoint's header and answered with a placeholder
    /// (<see cref="DeferredTensors.Placeholder"/>), nothing read; the loader gives each tensor its source afterwards.
    /// </summary>
    public bool Deferred => Later is not null;

    /// <summary>
    /// Makes the build a deferred one: the store the loader keeps open for the model, which it sets once the network is built.
    /// A weight named for an element type is encoded from it a block of rows at a time when its layer moves to a device.
    /// </summary>
    public LaterStore? Later { get; init; }

    // Rows of the stored matrix `stored` [rows, columns], read from the store kept open when they are asked for (a store that
    // reads whole tensors only: read whole once, let go of with its last row).
    private Func<int, int, Span<float>, bool> RowsLater(string stored, int rows, int columns)
    {
        var later = Later!;
        float[]? whole = null;
        return (first, count, destination) =>
        {
            var store = later.Store ?? throw new InvalidOperationException($"'{stored}' is read when its layer moves to a device, after the load.");
            if (whole is null && store.ReadRows(stored, first, count, destination))
            {
                return true;
            }

            whole ??= store.Read(stored);
            whole.AsSpan(first * columns, count * columns).CopyTo(destination);
            if (first + count == rows)
            {
                whole = null;
            }

            return true;
        };
    }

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

        bool transposed = architecture.Transposed(name);
        if (Updated(name, stored) is { } module)
        {
            // The adapter's update is added to the stored rows, a piece at a time, before each is turned into its place.
            var merged = new float[shape[0] * shape[1]];
            if (!MatrixPieces.Fill(merged, shape[0], (columns, first, count, piece) => ReadPiece(name, shape, columns, first, count, piece)))
            {
                var rows = Timed(() =>                                      // a store that reads a tensor whole only
                {
                    var values = new float[merged.Length];
                    reader.ReadInto(stored, transposed: false, values);
                    return values;
                });
                AddTo(module, 0, rows, shape);
                merged = HostParallel.Transpose(rows, shape[1], shape[0]);
            }

            return merged;
        }

        // Transposed while reading: one full array per tensor instead of the stored order plus its transpose.
        return Timed(() => transposed ? reader.ReadTransposed(stored) : reader.Read(stored));
    }

    // The checkpoint module whose stored rows (its outputs) the adapter updates as they are read, or null.
    private string? Updated(string name, string stored) =>
        Adapter is not null && architecture.Transposed(name) && stored.EndsWith(".weight", StringComparison.Ordinal) && stored[..^".weight".Length] is var module && Adapter.Updates(module)
            ? module : null;

    private T Timed<T>(Func<T> read)
    {
        long start = Stopwatch.GetTimestamp();
        var result = read();
        _readTicks += Stopwatch.GetTimestamp() - start;
        return result;
    }

    // The adapter's update of a [inputs, outputs] weight added to its stored rows first.. (each output's inputs).
    private void AddTo(string module, int first, Span<float> rows, IReadOnlyList<int> shape)
    {
        long start = Stopwatch.GetTimestamp();
        Adapter!.AddTo(module, first, rows, shape[0], shape[1]);
        _mergeTicks += Stopwatch.GetTimestamp() - start;
    }

    public bool ReadInto(string name, IReadOnlyList<int> shape, Span<float> destination)
    {
        // An adapter's update is added a piece at a time: read by pieces.
        if (Deferred || Stored(name, shape) is not { } stored || Updated(name, stored) is not null)
        {
            return false;
        }

        long start = Stopwatch.GetTimestamp();
        reader.ReadInto(stored, architecture.Transposed(name), destination);
        _readTicks += Stopwatch.GetTimestamp() - start;
        return true;
    }

    public bool ReadRows(string name, IReadOnlyList<int> shape, int first, int count, Span<float> destination) => ReadPiece(name, shape, columns: false, first, count, destination);

    public bool ReadColumns(string name, IReadOnlyList<int> shape, int first, int count, Span<float> destination) => ReadPiece(name, shape, columns: true, first, count, destination);

    /// <summary>Opens the checkpoint again for what is read after the load (<see cref="RowReader"/>): null when <c>reader</c> itself stays open.</summary>
    public Func<ITensorStore>? Reopen { get; init; }

    /// <summary>The checkpoint opened again for the model's tables, which the model closes with itself; null when nothing is read later.</summary>
    public ITensorStore? KeptOpen { get; private set; }

    public Func<int, int, Span<float>, bool>? RowReader(string name, IReadOnlyList<int> shape)
    {
        if (shape.Count != 2 || Stored(name, shape) is not { } stored || architecture.Transposed(name))
        {
            return null;
        }

        var store = Reopen is null ? reader : KeptOpen ??= Reopen();
        return (first, count, destination) => store.ReadRows(stored, first, count, destination);
    }

    // Rows or columns of the weight [shape], in the order the store reads them in one pass (false for the other one), with the
    // adapter's update: it is made by outputs, which are the rows a transposed weight is stored by.
    private bool ReadPiece(string name, IReadOnlyList<int> shape, bool columns, int first, int count, Span<float> destination)
    {
        if (Deferred || shape.Count == 0 || Stored(name, shape) is not { } stored)
        {
            return false;
        }

        bool transposed = architecture.Transposed(name) != columns;
        var module = Updated(name, stored);
        if (module is not null && transposed)
        {
            return false;
        }

        long start = Stopwatch.GetTimestamp();
        bool read = reader.ReadRows(stored, transposed, first, count, destination);
        _readTicks += Stopwatch.GetTimestamp() - start;
        if (read && module is not null)
        {
            AddTo(module, first, destination[..checked(count * shape[0])], shape);
        }

        return read;
    }

    public string? IdentityOf(string name, IReadOnlyList<int> shape) =>
        !Deferred && Stored(name, shape) is { } stored
        && (Adapter is null || !stored.EndsWith(".weight", StringComparison.Ordinal) || !Adapter.Updates(stored[..^".weight".Length]))
        && reader.IdentityOf(stored) is { } identity
            ? $"{identity}|{(architecture.Transposed(name) ? "transposed" : "as stored")}"
            : null;

    // What the stored matrices became: kept as stored, or expanded to float32 and why.
    private int _kept, _expanded;
    private long _keptBytes, _expandedBytes;
    private readonly SortedSet<string> _storedFormats = new(StringComparer.Ordinal);
    private string? _expandedWhy;

    /// <summary>What the build did with the matrices stored in a format of their own: kept or expanded; null when there were none.</summary>
    public Abstraction.Generation.StoredWeightsSummary? StoredSummary => _kept + _expanded == 0 ? null
        : new(_kept, _keptBytes, _expanded, _expandedBytes, [.. _storedFormats], _expandedWhy);

    public Abstraction.Generation.IPackedWeight? ReadStored(string name, IReadOnlyList<int> shape, Device device, bool keep) => Kept(name, shape, device, keep, table: false);

    public Abstraction.Generation.StoredWeight? ReadStoredTable(string name, IReadOnlyList<int> shape, Device device, bool keep) => Kept(name, shape, device, keep, table: true);

    public ElementType? TableTypeOf(string name, IReadOnlyList<int> shape) => StoredBlocks(name, shape)?.Type
        ?? (architecture.Transposed(name) || architecture.TensorName(name) is not { } stored || !reader.Contains(stored) ? null : reader.FormatOf(stored) switch
        {
            WeightFormat.Float32 => ElementType.Float32,
            WeightFormat.Float16 => ElementType.Float16,
            WeightFormat.BFloat16 => ElementType.BFloat16,
            _ => null,
        });

    public Abstraction.Generation.StoredWeight? ReadStoredBlocks(string name, IReadOnlyList<int> shape, Device device, out int together)
    {
        together = 1;
        if (StoredBlocks(name, shape) is not var (store, stored, type) || !Abstraction.Generation.WeightStorage.Gathers(device.Backend, type))
        {
            return null;
        }

        int rows = shape[0], width = shape[1], unit = WeightEncoding.Unit(type);
        together = unit / (int)System.Numerics.BigInteger.GreatestCommonDivisor(unit, width);
        if (rows % together != 0 || Stored(name, shape) is null)
        {
            together = 1;
            return null;
        }

        long line = (long)width * together, begun = Stopwatch.GetTimestamp();
        var weight = Abstraction.Generation.StoredWeight.FromRows(type, checked((int)line), rows / together, null, device,
            (first, count, destination) => store.ReadStoredValues(stored, first * line, destination));
        _readTicks += Stopwatch.GetTimestamp() - begun;
        if (weight is not null)
        {
            _storedFormats.Add(type.Name);
            _kept++;
            _keptBytes += weight.Bytes;
        }

        return weight;
    }

    // A table's tensor in a type of its own, whose bytes alone say its values.
    private (IStoredWeightStore Store, string Name, ElementType Type)? StoredBlocks(string name, IReadOnlyList<int> shape) =>
        !Deferred && shape.Count == 2 && reader is IStoredWeightStore store && !architecture.Transposed(name) && architecture.TensorName(name) is { } stored
        && reader.Contains(stored) && store.BlockTypeOf(stored) is { } type ? (store, stored, type) : null;

    /// <summary>
    /// The type the weight <paramref name="name"/> [shape] (a table's rows first when <paramref name="table"/>) stays in as the
    /// checkpoint stores it on <paramref name="device"/>, or null when a load reads it in another: what <see cref="ReadStored"/>
    /// and <see cref="ReadStoredTable"/> would keep, asked before anything is read.
    /// </summary>
    internal ElementType? KeptTypeOf(string name, IReadOnlyList<int> shape, Device device, bool table) =>
        shape.Count == 2 && architecture.Transposed(name) != table && architecture.TensorName(name) is { } stored ? KeptTypeOf(stored, table ? shape[1] : shape[0], device, table) : null;

    // The same of a tensor by the checkpoint's own name, its rows of `width` values.
    internal ElementType? KeptTypeOf(string stored, int width, Device device, bool table) =>
        !Deferred && reader is IStoredWeightStore store && reader.Contains(stored) && store.StoredTypeOf(stored) is { } type && width % type.BlockSize == 0
        && Abstraction.Generation.WeightStorage.Multiplies(device.Backend, type) && (!table || Abstraction.Generation.WeightStorage.Gathers(device.Backend, type)) ? type : null;

    // A weight [inputs, outputs], or a table [ids, width], in the file's own format: the file's rows are the outputs', or the ids'.
    private Abstraction.Generation.StoredWeight? Kept(string name, IReadOnlyList<int> shape, Device device, bool keep, bool table)
    {
        // As stored only: [outputs, inputs] in the file (blocks along the inputs), nothing added on reading (an adapter).
        if (Deferred || shape.Count != 2 || reader is not IStoredWeightStore store || architecture.Transposed(name) == table
            || architecture.TensorName(name) is not { } storedName || !reader.Contains(storedName) || store.StoredTypeOf(storedName) is not { } type
            || Adapter is not null && storedName.EndsWith(".weight", StringComparison.Ordinal) && Adapter.Updates(storedName[..^".weight".Length]))
        {
            return null;
        }

        int k = table ? shape[1] : shape[0], n = table ? shape[0] : shape[1];
        string? why = !keep ? $"kept packed off ({Abstraction.Generation.WeightStorage.EnvironmentVariable}, PretrainedOptions.KeepPacked)"
            : !Abstraction.Generation.WeightStorage.Multiplies(device.Backend, type) ? $"{device} has no {type.Name} product of its own, and none is registered for it (Kernels.RegisterFor)"
            : table && !Abstraction.Generation.WeightStorage.Gathers(device.Backend, type) ? $"{device} has no {type.Name} lookup of its own, and none is registered for it (Kernels.RegisterFor)"
            : k % type.BlockSize != 0 ? $"rows of {k} are not whole {type.Name} blocks"
            : null;
        _storedFormats.Add(type.Name);
        if (why is not null)
        {
            _expanded++;
            _expandedBytes += (long)k * n * sizeof(float);
            _expandedWhy ??= why;
            return null;
        }

        if (Stored(name, shape) is not { } stored)
        {
            return null;
        }

        // Read a piece at a time straight into the weight's memory (or through one buffer to the device's): never held twice.
        long begun = Stopwatch.GetTimestamp(), reading = 0;
        var weight = Abstraction.Generation.StoredWeight.FromRows(type, k, n, store.ScalingOf(stored), device, (first, count, destination) =>
        {
            long start = Stopwatch.GetTimestamp();
            bool read = store.ReadStoredRows(stored, first, count, destination) || first == 0 && count == n && store.ReadStored(stored, destination);
            reading += Stopwatch.GetTimestamp() - start;
            return read;
        });
        if (weight is null)
        {
            // A store that hands out whole tensors only, for a device filled a piece at a time.
            var bytes = GC.AllocateUninitializedArray<byte>(checked((int)type.ByteCount((long)k * n)));
            long start = Stopwatch.GetTimestamp();
            bool read = store.ReadStored(stored, bytes);
            reading += Stopwatch.GetTimestamp() - start;
            if (!read)
            {
                _readTicks += reading;
                return null;
            }

            weight = Abstraction.Generation.StoredWeight.FromStored(type, bytes, k, n, store.ScalingOf(stored), device);
        }

        _readTicks += reading;
        _uploadTicks += Stopwatch.GetTimestamp() - begun - reading;
        _kept++;
        _keptBytes += weight.Bytes;
        return weight;
    }

    // What the build read in place from the file's mapping and what it copied instead.
    private int _mapped, _copied;
    private long _mappedBytes, _copiedBytes;
    private string? _copiedWhy;

    /// <summary>"weights mapped: 14 read in place from the file (1.2 MB); 2 copied (0.1 MB): why"; null when the build asked for none.</summary>
    public string? MappedSummary => _mapped + _copied == 0 ? null
        : string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"weights mapped: {_mapped} matrices read in place from the file ({_mappedBytes / 1e6:0.##} MB); {_copied} copied into memory ({_copiedBytes / 1e6:0.##} MB){(_copiedWhy is null ? "" : ": " + _copiedWhy)}");

    public Abstraction.Generation.IPackedWeight? ReadMapped(string name, IReadOnlyList<int> shape, Device device, bool keep)
    {
        if (Deferred || shape.Count != 2 || device.Backend is not IMappedStorageBackend || architecture.TensorName(name) is not { } storedName
            || !reader.Contains(storedName))
        {
            return null;
        }

        // As the product reads it: [outputs, inputs] in the file (rows of inputs), nothing added on reading (an adapter).
        int k = shape[0], n = shape[1];
        var storedType = (reader as IStoredWeightStore)?.StoredTypeOf(storedName);
        StoredLocation? at = null;
        string? why = reader is not IMappedTensorStore ? "the checkpoint's format is not read in place"
            : !architecture.Transposed(name) ? "stored [inputs, outputs], transposed on reading"
            : Adapter is not null && storedName.EndsWith(".weight", StringComparison.Ordinal) && Adapter.Updates(storedName[..^".weight".Length]) ? "an adapter is merged into it"
            : null;
        if (why is null)
        {
            at = ((IMappedTensorStore)reader).Locate(storedName, out why);
        }

        if (at is not null && !ReferenceEquals(at.Type, ElementType.Float32))
        {
            // A format of its own: read in place only where it is kept (as ReadStored keeps it), else expanded at load.
            why = !keep ? $"kept packed off ({Abstraction.Generation.WeightStorage.EnvironmentVariable}, PretrainedOptions.KeepPacked)"
                : !Abstraction.Generation.WeightStorage.Multiplies(device.Backend, at.Type) ? $"{device} has no {at.Type.Name} product of its own, and none is registered for it (Kernels.RegisterFor)"
                : k % at.Type.BlockSize != 0 ? $"rows of {k} are not whole {at.Type.Name} blocks"
                : null;
        }

        if (why is not null || at is null)
        {
            // Copied as before: kept as stored where ReadStored keeps it (its rows put back in order), else float32.
            bool kept = storedType is not null && keep && Abstraction.Generation.WeightStorage.Multiplies(device.Backend, storedType) && k % storedType.BlockSize == 0;
            long bytes = kept ? storedType!.ByteCount((long)k * n) : (long)k * n * sizeof(float);
            Copied(bytes, why ?? "not located in the file");
            return null;
        }

        if (Stored(name, shape) is not { } stored)
        {
            return null;
        }

        FileMapping mapping;
        long start = Stopwatch.GetTimestamp();
        try
        {
            mapping = FileMapping.Map(at.File, at.Offset, at.Length);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or NotSupportedException or ArgumentException)
        {
            Copied(ReferenceEquals(at.Type, ElementType.Float32) ? (long)k * n * sizeof(float) : at.Length, $"the file could not be mapped ({e.Message})");
            return null;
        }

        var scaling = ReferenceEquals(at.Type, ElementType.Float32) ? null : (reader as IStoredWeightStore)?.ScalingOf(stored);
        var weight = Abstraction.Generation.StoredWeight.FromMapped(at.Type, mapping, k, n, scaling, device);
        _readTicks += Stopwatch.GetTimestamp() - start;
        _mapped++;
        _mappedBytes += at.Length;
        if (!ReferenceEquals(at.Type, ElementType.Float32))
        {
            _storedFormats.Add(at.Type.Name);                               // kept as stored, in place
            _kept++;
            _keptBytes += weight.Bytes;
        }

        return weight;
    }

    // A weight the build copied into memory where it asked for the file's mapping, counted with why.
    private void Copied(long bytes, string why)
    {
        _copied++;
        _copiedBytes += bytes;
        _copiedWhy ??= why;
        MappedWeights.CountCopied(bytes, "at load: " + why);
    }

    public Abstraction.Generation.IPackedWeight? ReadEncoded(Abstraction.Generation.IStreamedFormat format, string name, IReadOnlyList<int> shape, Device device, bool transposed = false)
    {
        if (Stored(name, shape) is not { } stored)
        {
            return null;
        }

        // The file's own rows, a block at a time, whichever way the layer's weights lie: a projection stored [outputs, inputs]
        // is encoded output by output as it is read. Not when the adapter adds to the tensor: merged whole, then encoded.
        bool storedTransposed = architecture.Transposed(name);
        bool updated = Adapter is not null && stored.EndsWith(".weight", StringComparison.Ordinal) && Adapter.Updates(stored[..^".weight".Length]);
        if (Deferred && shape.Count == 2)
        {
            // Encoded when the layer moves to a device (StoredWeight.FromRows keeps the reader on the deferred device).
            int rows = storedTransposed ? shape[1] : shape[0], columns = storedTransposed ? shape[0] : shape[1];
            return format.FromRows(rows, columns, device, RowsLater(stored, rows, columns), transposed != storedTransposed);
        }

        if (!updated && shape.Count == 2)
        {
            int rows = storedTransposed ? shape[1] : shape[0], columns = storedTransposed ? shape[0] : shape[1];
            if (format.FromRows(rows, columns, device, (first, count, destination) =>
            {
                long start = Stopwatch.GetTimestamp();
                bool read = reader.ReadRows(stored, first, count, destination);
                _readTicks += Stopwatch.GetTimestamp() - start;
                return read;
            }, transposed != storedTransposed) is { } encoded)
            {
                return encoded;
            }
        }

        return format.FromValues(Read(name, shape)!, shape[0], shape[1], device, transposed);
    }

    public BFloat16Weight? ReadBFloat16(string name, IReadOnlyList<int> shape, Device device, bool transposed = false)
    {
        if (Stored(name, shape) is not { } stored)
        {
            return null;
        }

        // A bfloat16 tensor's bits are the weights' bits (FromValues rounds each float32 copy back to itself), so they are
        // copied as 16-bit values, transposed as such where the layout needs it: in place in host memory, a piece of rows at a
        // time to a device with its own. Not when the adapter updates the tensor: its values change, so they are merged in
        // float32 and rounded, as Read and the interface's default do.
        bool storedTransposed = architecture.Transposed(name);
        bool merged = storedTransposed && Adapter is not null && stored.EndsWith(".weight", StringComparison.Ordinal)
            && Adapter.Updates(stored[..^".weight".Length]);
        if (Deferred && shape.Count == 2)
        {
            // Read when the layer moves to a device: the stored bits where the store holds bfloat16, else rounded from its rows.
            int rows = storedTransposed ? shape[1] : shape[0], columns = storedTransposed ? shape[0] : shape[1];
            bool across = storedTransposed != transposed;
            var later = Later!;
            return reader is IBFloat16TensorStore && reader.FormatOf(stored) == WeightFormat.BFloat16
                ? BFloat16Weight.FromBits(across ? columns : rows, across ? rows : columns, device,
                    (bits, stride) => later.Store is IBFloat16TensorStore store && store.ReadBFloat16(stored, across, bits, stride))
                : BFloat16Weight.FromRows(rows, columns, device, RowsLater(stored, rows, columns), across);
        }

        if (!merged && shape.Count == 2 && reader is IBFloat16TensorStore bits16 && reader.FormatOf(stored) == WeightFormat.BFloat16)
        {
            int rows = transposed ? shape[1] : shape[0], columns = transposed ? shape[0] : shape[1];
            long begun = Stopwatch.GetTimestamp(), reading = 0;
            bool turned = storedTransposed != transposed;
            var weight = device.Type == DeviceType.Cpu ? null : BFloat16Weight.FromStoredRows(turned ? columns : rows, turned ? rows : columns, device, (first, count, bits) =>
            {
                long start = Stopwatch.GetTimestamp();
                bool copied = bits16.ReadBFloat16Rows(stored, first, count, bits);
                reading += Stopwatch.GetTimestamp() - start;
                return copied;
            }, turned);
            weight ??= BFloat16Weight.FromBits(rows, columns, device, (Span<ushort> bits, int stride) =>
            {
                long start = Stopwatch.GetTimestamp();
                bool copied = bits16.ReadBFloat16(stored, turned, bits, stride);
                reading += Stopwatch.GetTimestamp() - start;
                return copied;
            });
            _readTicks += reading;
            _uploadTicks += Stopwatch.GetTimestamp() - begun - reading;     // the weights' device memory and upload
            if (weight is not null)
            {
                return weight;
            }
        }

        // Any other matrix (an embedding table, its transpose for a tied head, a projection stored by its outputs, with the
        // adapter's update when there is one): rounded a block of rows or of columns at a time, never held as float32 whole
        // or transposed.
        if (Rounded(name, shape, device, transposed) is { } rounded)
        {
            return rounded;
        }

        var values = Read(name, shape)!;
        return transposed
            ? BFloat16Weight.FromValues(HostParallel.Transpose(values, shape[0], shape[1]), shape[1], shape[0], device)
            : BFloat16Weight.FromValues(values, shape[0], shape[1], device);
    }

    // The matrix `name` rounded to bfloat16 as it is read, by its rows or by its columns; null when it is read whole only.
    private BFloat16Weight? Rounded(string name, IReadOnlyList<int> shape, Device device, bool transposed)
    {
        if (shape.Count != 2)
        {
            return null;
        }

        long begun = Stopwatch.GetTimestamp(), apart = _readTicks + _mergeTicks;
        var weight = BFloat16Weight.FromRows(shape[0], shape[1], device, (first, count, destination) => ReadPiece(name, shape, columns: false, first, count, destination), transposed)
            ?? BFloat16Weight.FromRows(shape[1], shape[0], device, (first, count, destination) => ReadPiece(name, shape, columns: true, first, count, destination), !transposed);
        _uploadTicks += Stopwatch.GetTimestamp() - begun - (_readTicks + _mergeTicks - apart);    // the weights' memory, the rounding and the upload
        return weight;
    }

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

/// <summary>The store a deferred load keeps open for its model (<see cref="CheckpointWeights.Later"/>), null until the network is built.</summary>
internal sealed class LaterStore
{
    public ITensorStore? Store { get; set; }
}

/// <summary>
/// A load's progress (<see cref="PretrainedOptions.Progress"/>): the checkpoint's tensors and their values counted once from
/// its header, then each stored tensor as the build begins to read it; the start and the end said too.
/// </summary>
internal sealed class LoadProgress
{
    private readonly IProgress<PretrainedLoadProgress> _progress;
    private readonly Dictionary<string, long> _sizes;
    private readonly long _total;
    private int _tensors;
    private long _values;

    private LoadProgress(IProgress<PretrainedLoadProgress> progress, Dictionary<string, long> sizes, long total)
    {
        _progress = progress;
        _sizes = sizes;
        _total = total;
    }

    /// <summary>The progress of a load from <paramref name="reader"/> told to <paramref name="progress"/>, or null when none listens (no work then).</summary>
    public static LoadProgress? Of(ITensorStore reader, IProgress<PretrainedLoadProgress>? progress)
    {
        if (progress is null)
        {
            return null;
        }

        var sizes = new Dictionary<string, long>(StringComparer.Ordinal);
        long total = 0;
        foreach (var name in reader.Names)
        {
            long size = 1;
            foreach (int dimension in reader.ShapeOf(name))
            {
                size *= Math.Max(0, dimension);
            }

            sizes[name] = size;
            total += size;
        }

        return new LoadProgress(progress, sizes, total);
    }

    /// <summary>Nothing read yet.</summary>
    public void Begin() => _progress.Report(new PretrainedLoadProgress(0, _sizes.Count, 0, _total));

    /// <summary>The stored tensor <paramref name="stored"/> is begun (the ones before it are read).</summary>
    public void Read(string stored)
    {
        _tensors++;
        _values += _sizes.GetValueOrDefault(stored);
        _progress.Report(new PretrainedLoadProgress(_tensors, _sizes.Count, _values, _total));
    }

    /// <summary>Every tensor read (those the model does not use too).</summary>
    public void End() => _progress.Report(new PretrainedLoadProgress(_sizes.Count, _sizes.Count, _total, _total));
}
