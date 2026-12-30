// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;

namespace Idrak.Text.Plugins.Qwen;

/// <summary>
/// How the text models of Qwen3.5 and Qwen4 are read, whose layers are gated linear attentions with one attention in every few:
/// their config.json (<c>text_config</c>, or the keys at its top) as a <see cref="DecoderSpec"/>, their checkpoint names, and the
/// weights they keep inside larger tensors (<see cref="ISlicedArchitecture"/>): a layer's experts stacked, an attention's queries
/// and output gate in one projection, head by head. Qwen4 adds hyper connections instead of norms before each branch, an n-gram
/// table read by rows, and an index choosing the keys each query reads. The vision tower and the multi-token prediction layers are
/// left unread (<see cref="IPartlyReadArchitecture"/>). A model read from a GGUF file (<see cref="QwenHybridGguf"/>) is saved as the
/// text model's own checkpoints are (<see cref="IPublishedLayoutArchitecture"/>).
/// </summary>
internal sealed class QwenHybridDecoder(QwenHybridDecoder.Family family, string root) : PretrainedArchitecture, ICheckpointFittedArchitecture, ISlicedArchitecture, IPartlyReadArchitecture,
    IPublishedLayoutArchitecture
{
    /// <summary>The families read this way.</summary>
    internal enum Family
    {
        /// <summary>Qwen3.5: a feed-forward block in every layer.</summary>
        Qwen35,

        /// <summary>Qwen3.5's mixture of experts.</summary>
        Qwen35Moe,

        /// <summary>Qwen4's mixture of experts.</summary>
        Qwen4Moe,
    }

    // Keys of the library's own in config.json, for a file that keeps these otherwise than the published checkpoints (QwenHybridGguf):
    // the order of the linear attentions' value heads ("grouped", each key head's together, or "turns"), and what the n-gram
    // table is read with, where the published configuration gives what those are computed from.
    internal const string HeadOrder = "linear_value_head_order", HeadsInTurns = "turns", HeadsTogether = "grouped";
    internal const string TableRows = "ple_table_rows", TableEnd = "ple_eos_token_id", TableMultipliers = "ple_layer_multipliers", TableSizes = "ple_head_vocab_sizes",
        TableOffsets = "ple_head_offsets";

    // Where the text model's tensors are: beside a vision tower, or alone.
    private const string Nested = "model.language_model.", Alone = "model.";

    // The parts of the two weights q_proj holds, and the convolutions' taps as the matrix they are.
    private const string Query = "q_proj.query.weight", Gate = "q_proj.gate.weight", Taps = "conv1d.taps.weight";

    public QwenHybridDecoder(Family family) : this(family, Nested)
    {
    }

    public IPretrainedArchitecture ForCheckpoint(IReadOnlySet<string> names) => new QwenHybridDecoder(family, names.Contains(Nested + "embed_tokens.weight") ? Nested : Alone);

    public IReadOnlyList<UnreadPart> Unread { get; } =
    [
        new("the vision tower", "model.visual.", Vision: true),
        new("multi-token prediction", "mtp."),
    ];

    // ------------------------------------------------------------------------------------------------ configuration

    public override DecoderSpec Spec(JsonObject config, List<string> notes)
    {
        ArgumentNullException.ThrowIfNull(config);
        var text = Common(config);
        if ((string?)text["hidden_act"] is { } activation && activation != "silu" || (bool?)text["attention_bias"] == true)
        {
            throw new NotSupportedException($"{family} is read with hidden_act \"silu\" and no attention_bias; config.json gives {text["hidden_act"]?.ToJsonString() ?? "none"} and {text["attention_bias"]?.ToJsonString() ?? "none"}.");
        }

        var spec = family == Family.Qwen35 ? PretrainedFamilies.CommonSpec(text, notes) : PretrainedFamilies.ExpertSpec(text, notes, normalizeTopK: true);
        bool[] linear = LinearLayers(text, spec.Layers);
        int Int(string key, int otherwise) => (int?)text[key] ?? otherwise;
        int heads = Int("linear_num_value_heads", 32), keyHeads = Int("linear_num_key_heads", 16);
        string order = (string?)text[HeadOrder] ?? HeadsTogether;
        if (order is not (HeadsTogether or HeadsInTurns) || keyHeads < 1 || heads % keyHeads != 0)
        {
            throw new InvalidDataException($"config.json gives {heads} value heads over {keyHeads} key heads, {HeadOrder} '{order}'; the heads are a multiple of the key heads, {HeadsTogether} or in {HeadsInTurns}.");
        }

        spec = spec with
        {
            QkNorm = true,
            NormOffset = 1f,                                                     // a norm's gain is stored as its distance from 1
            AttentionGate = true,
            SequenceMixer = !linear.Contains(true) ? null : new DecoderPart("gated-delta", new JsonObject
            {
                ["heads"] = heads,
                ["keyHeads"] = keyHeads,
                ["keyRun"] = order == HeadsInTurns ? 1 : heads / keyHeads,
                ["keyDim"] = Int("linear_key_head_dim", 128),
                ["valueDim"] = Int("linear_value_head_dim", 128),
                ["kernel"] = Int("linear_conv_kernel_dim", 4),
                ["gate"] = (family == Family.Qwen4Moe ? (string?)text["output_gate_type"] : null) ?? "silu",
            }),
            SequenceMixerLayers = linear.Contains(true) && linear.Contains(false) ? linear : null,
        };
        return family == Family.Qwen4Moe ? Streams(spec, text, Int) : spec;
    }

    // Qwen4's own parts.
    private static DecoderSpec Streams(DecoderSpec spec, JsonObject text, Func<string, int, int> number)
    {
        spec = spec with
        {
            Residual = new DecoderPart("hyper", new JsonObject { ["streams"] = number("hc_count", 4), ["rank"] = number("hc_lowrank", 320) }),
            KeySelector = new DecoderPart("compressed-top-k", new JsonObject
            {
                ["heads"] = number("indexer_n_heads", 4),
                ["dim"] = number("indexer_head_dim", 256),
                ["budget"] = number("indexer_budget", 2048),
                ["ratio"] = number("indexer_compress_ratio", 4),
            }),
        };
        if (number("indexer_kv_heads", 1) is not 1 and var keyHeads)
        {
            throw new NotSupportedException($"Qwen4's index has one key head; config.json gives {keyHeads} (indexer_kv_heads).");
        }

        // The layers with an n-gram table, counted from 1.
        var layers = text["ple_layer_ids"] is JsonArray ids ? ids.Select(id => (int)id! - 1).ToHashSet() : [];
        if (layers.Count == 0)
        {
            return spec;
        }

        if (layers.Min() < 0 || layers.Max() >= spec.Layers)
        {
            throw new InvalidDataException($"config.json puts n-gram tables in layers {string.Join(", ", layers.Order().Select(i => i + 1))} of 1 to {spec.Layers} (ple_layer_ids).");
        }

        int end = text[TableEnd] is { } given ? (int)given : text["eos_token_id"] switch
        {
            JsonArray { Count: > 0 } several => (int)several[0]!,
            JsonValue one => (int)one,
            _ => throw new InvalidDataException("config.json gives no eos_token_id, which the n-gram table's hashes need."),
        };
        var table = new JsonObject
        {
            ["longest"] = number("ngram_size", 3),
            ["headsPerRun"] = number("heads_per_ngram", 8),
            ["width"] = number("ple_embed_dim", spec.Dim),
            ["parts"] = number("split_ngram_parts", 512),
            ["end"] = end,
            ["kernel"] = number("ple_conv_kernel_size", 4),
        };
        if (text[TableRows] is { } rows)
        {
            // The hashes as the file stores them beside the table.
            table["rows"] = (int)rows;
            foreach (var (name, key) in ((string, string)[])[("multipliers", TableMultipliers), ("sizes", TableSizes), ("offsets", TableOffsets)])
            {
                table[name] = text[key] is JsonArray numbers ? numbers.DeepClone() : throw new InvalidDataException($"config.json gives {TableRows} and no list '{key}'.");
            }
        }
        else
        {
            table["rows"] = number("ngram_vocab_size_base", 20_000_000);
            table["multiple"] = number("make_ngram_vocab_size_divisible_by", 128);
            table["seed"] = number("seed", 1234);
        }

        return spec with
        {
            TokenMemory = new DecoderPart("hashed-ngrams", table),
            TokenMemoryLayers = [.. Enumerable.Range(0, spec.Layers).Select(layers.Contains)],
        };
    }

    // The keys the common readers take: text_config's, with the rotary ones where transformers 4 had them.
    private JsonObject Common(JsonObject config)
    {
        var text = (JsonObject)(config["text_config"] as JsonObject ?? config).DeepClone();
        if (config["tie_word_embeddings"] is { } tied)
        {
            text["tie_word_embeddings"] = tied.DeepClone();                      // the whole model's says, as transformers reads it
        }

        if (text["rope_parameters"] is JsonObject rope)
        {
            foreach (string key in (string[])["rope_theta", "partial_rotary_factor"])
            {
                if (rope[key] is { } value)
                {
                    text[key] = value.DeepClone();
                }
            }

            // Text alone turns by one position, whatever sections the axes of an image share (mrope_section).
            if ((string?)rope["rope_type"] is not (null or "default"))
            {
                text["rope_scaling"] = rope.DeepClone();
            }
        }

        if (family != Family.Qwen4Moe)
        {
            text["partial_rotary_factor"] ??= 0.25f;                             // what transformers takes for Qwen3.5 when none is given
        }

        text["head_dim"] ??= 256;
        text["intermediate_size"] ??= text["moe_intermediate_size"]?.DeepClone();
        return text;
    }

    // Which layers are linear attentions: layer_types, else all but every full_attention_interval-th.
    private static bool[] LinearLayers(JsonObject text, int layers)
    {
        if (text["layer_types"] is not JsonArray types)
        {
            int interval = Math.Max(1, (int?)text["full_attention_interval"] ?? 4);
            return [.. Enumerable.Range(1, layers).Select(i => i % interval != 0)];
        }

        if (types.Count < layers || types.Select(t => (string?)t).FirstOrDefault(t => t is not ("linear_attention" or "full_attention" or "indexed_attention")) is not null)
        {
            throw new NotSupportedException($"config.json gives {types.Count} layer_types for {layers} layers ({string.Join(", ", types.Select(t => (string?)t).Distinct())}); linear_attention, full_attention and indexed_attention are read.");
        }

        return [.. types.Take(layers).Select(t => (string?)t == "linear_attention")];
    }

    // ------------------------------------------------------------------------------------------------ names

    public override string? TensorName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        switch (name)
        {
            case "embed.weight":
                return root + "embed_tokens.weight";
            case "norm.weight":
                return root + "norm.weight";
            case "head.weight":
                return "lm_head.weight";
        }

        var parts = name.Split('.');
        if (parts is ["leave", .. var mixed])
        {
            return Mixed(mixed) is { } stored ? $"{root}hyper_connection_mixer.{stored}" : null;
        }

        return parts is ["layers", var layer, .. var rest] && Layer(rest) is { } inLayer ? $"{root}layers.{layer}.{inLayer}" : null;
    }

    private static string? Layer(string[] parts) => parts switch
    {
        ["attn_norm", "weight"] => "input_layernorm.weight",
        ["mlp_norm", "weight"] => "post_attention_layernorm.weight",
        ["attn_mix", .. var rest] => Mixed(rest) is { } stored ? $"attn_hyper_connection.{stored}" : null,
        ["mlp_mix", .. var rest] => Mixed(rest) is { } stored ? $"mlp_hyper_connection.{stored}" : null,
        ["mixer", "o", "weight"] => "linear_attn.out_proj.weight",
        ["mixer", "qkv" or "z" or "b" or "a", "weight"] => $"linear_attn.in_proj_{parts[1]}.weight",
        ["mixer", "taps"] => $"linear_attn.{Taps}",
        ["mixer", "a_log"] => "linear_attn.A_log",
        ["mixer", "dt"] => "linear_attn.dt_bias",
        ["mixer", "norm"] => "linear_attn.norm.weight",
        ["attn", "q", "weight"] => $"self_attn.{Query}",
        ["attn", "g", "weight"] => $"self_attn.{Gate}",
        ["attn", "k" or "v" or "o", "weight"] => $"self_attn.{parts[1]}_proj.weight",
        ["attn", "q_norm" or "k_norm", "weight"] => $"self_attn.{parts[1]}.weight",
        ["attn", "select", "qk", "weight"] => "self_attn.indexer.index_qk_proj.weight",
        ["attn", "select", "q_norm", "weight"] => "self_attn.indexer.q_layernorm.weight",
        ["attn", "select", "k_norm", "weight"] => "self_attn.indexer.k_layernorm.weight",
        ["memory", "key" or "value", "weight"] => $"ple.{parts[1]}_proj.weight",
        ["memory", "key_norm"] => "ple.norm_key.weight",
        ["memory", "flow_norm"] => "ple.norm_query.weight",
        ["memory", "taps_norm"] => "ple.norm_conv.weight",
        ["memory", "taps"] => $"ple.{Taps}",
        ["memory", "table", var part, "weight"] => $"ple.ple_embedding.ngram_embedding.shard_{part}.weight",
        ["mlp", "router", "weight"] => "mlp.gate.weight",
        ["mlp", "shared_gate", "weight"] => "mlp.shared_expert_gate.weight",
        ["mlp", "shared", var projection, "weight"] => $"mlp.shared_expert.{projection}_proj.weight",
        ["mlp", "experts", var expert, var projection, "weight"] => Expert(expert, projection),
        ["mlp", "gate" or "up" or "down", "weight"] => $"mlp.{parts[1]}_proj.weight",
        _ => null,
    };

    private static string Expert(string expert, string projection) => $"mlp.experts.{expert}.{projection}_proj.weight";

    // A hyper connection's weights.
    private static string? Mixed(ReadOnlySpan<string> parts) => parts switch
    {
        ["norm"] => "hc_norm.weight",
        ["down" or "up", "weight"] => $"input_mix_weight_{parts[0]}.weight",
        ["inject", "weight"] => "block_inject_weight.weight",
        _ => null,
    };

    /// <summary>Every projection is stored by its outputs, and a convolution's taps by their channels.</summary>
    public override bool Transposed(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (TransposedProjection(name) || name.EndsWith(".taps", StringComparison.Ordinal))
        {
            return true;
        }

        return name.EndsWith(".weight", StringComparison.Ordinal) && !name.Contains(".table.", StringComparison.Ordinal)
            && (name.Contains(".mixer.", StringComparison.Ordinal) || name.Contains("_mix.", StringComparison.Ordinal) || name.StartsWith("leave.", StringComparison.Ordinal)
                || name.Contains(".memory.", StringComparison.Ordinal));
    }

    // ------------------------------------------------------------------------------------------------ slices

    public IEnumerable<TensorSlice> Slices(DecoderSpec spec, ITensorStore checkpoint)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(checkpoint);
        for (int i = 0; i < spec.Layers; i++)
        {
            string layer = string.Create(CultureInfo.InvariantCulture, $"{root}layers.{i}.");

            // Each head's query rows, then its gate rows.
            string queries = layer + "self_attn.q_proj.weight";
            if (!spec.IsMixerLayer(i) && checkpoint.Contains(queries))
            {
                int[] shape = Checked(checkpoint, queries, 2 * spec.Heads * spec.HeadDim, spec.Dim);
                yield return TensorSlice.Turns($"{layer}self_attn.{Query}", queries, shape, spec.HeadDim, 0, 2);
                yield return TensorSlice.Turns($"{layer}self_attn.{Gate}", queries, shape, spec.HeadDim, 1, 2);
            }

            // A convolution of its own for each channel, [channels, 1, taps] (or without the 1).
            foreach (string owner in (string[])["linear_attn.", "ple."])
            {
                string taps = layer + owner + "conv1d.weight";
                if (checkpoint.Contains(taps))
                {
                    int[] shape = checkpoint.ShapeOf(taps);
                    if (shape is not ([_, 1, _] or [_, _]))
                    {
                        throw new InvalidDataException($"'{taps}' is [{string.Join(", ", shape)}]; a convolution of one channel each is [channels, 1, taps].");
                    }

                    yield return TensorSlice.Rows(layer + owner + Taps, taps, shape, 0, shape[0]);
                }
            }

            string together = layer + "mlp.experts.gate_up_proj", down = layer + "mlp.experts.down_proj";
            if (spec.IsExpertLayer(i) && checkpoint.Contains(together))
            {
                _ = Checked(checkpoint, together, spec.Experts, 2 * spec.ExpertHidden, spec.Dim);
                _ = Checked(checkpoint, down, spec.Experts, spec.Dim, spec.ExpertHidden);
                foreach (var slice in Stacked(layer, spec))
                {
                    yield return slice;
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ the published layout

    /// <summary>
    /// For a file with the linear attentions' value heads in turns (<see cref="HeadOrder"/>): each key head's together again, the
    /// experts stacked, the convolutions' taps with their one input, the n-gram table's hashes beside it, and the text model's config.json.
    /// </summary>
    public PublishedLayout? LayoutOf(JsonObject config, IReadOnlyDictionary<string, IReadOnlyList<int>> tensors)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);
        var text = Common(config);
        if ((string?)text[HeadOrder] != HeadsInTurns)
        {
            return null;
        }

        var spec = Spec(config, []);
        int Int(string key, int otherwise) => (int?)text[key] ?? otherwise;
        int heads = Int("linear_num_value_heads", 32), keyHeads = Int("linear_num_key_heads", 16), size = Int("linear_value_head_dim", 128);
        int queries = 2 * keyHeads * Int("linear_key_head_dim", 128);
        var slices = new List<TensorSlice>();
        var columns = new Dictionary<string, IReadOnlyList<int>>(StringComparer.Ordinal);
        int[] byHead = Together(heads, keyHeads, 1), byValue = Together(heads, keyHeads, size);

        // Rows `first` on, `run` of them for each value head.
        void Rows(string name, int first, int run, bool oneInput = false)
        {
            if (tensors.TryGetValue(name, out var stored))
            {
                int[] shape = oneInput ? [stored[0], 1, stored[^1]] : [.. stored];
                slices.Add(TensorSlice.Joined(name, [
                    .. first > 0 ? [TensorSlice.Rows(name, name, shape, 0, first)] : (TensorSlice[])[],
                    .. run == 0 ? [] : Enumerable.Range(0, heads / keyHeads).Select(turn => new TensorSlice(name, [keyHeads * run, shape[^1]], name, shape, first + turn * run, run, heads / keyHeads * run))]));
            }
        }

        for (int i = 0; i < spec.Layers; i++)
        {
            string layer = string.Create(CultureInfo.InvariantCulture, $"{root}layers.{i}."), mixer = layer + "linear_attn.";
            if (spec.IsMixerLayer(i))
            {
                Rows(mixer + "in_proj_qkv.weight", queries, size);
                Rows(mixer + "in_proj_z.weight", 0, size);
                Rows(mixer + "in_proj_b.weight", 0, 1);
                Rows(mixer + "in_proj_a.weight", 0, 1);
                Rows(mixer + "conv1d.weight", queries, size, oneInput: true);
                (columns[mixer + "A_log"], columns[mixer + "dt_bias"], columns[mixer + "out_proj.weight"]) = (byHead, byHead, byValue);
            }

            if (tensors.TryGetValue(layer + "ple.conv1d.weight", out var taps))
            {
                Rows(layer + "ple.conv1d.weight", taps[0], 0, oneInput: true);
            }

            if (spec.IsExpertLayer(i) && tensors.ContainsKey(layer + Expert("0", "gate")))
            {
                slices.AddRange(Stacked(layer, spec));
            }
        }

        var published = (JsonObject)config.DeepClone();
        var numbers = new Dictionary<string, IReadOnlyList<long>>(StringComparer.Ordinal);
        string? refusal = Describe(published["text_config"] as JsonObject ?? published, spec, numbers);
        return new PublishedLayout { Config = published, Slices = slices, Columns = columns, Numbers = numbers, Refusal = refusal };
    }

    // Where each of `size` values a head goes from heads in turns (every key head's first, every one's second, ..) to each key head's together.
    private static int[] Together(int heads, int keyHeads, int size) =>
        [.. Enumerable.Range(0, heads * size).Select(at => (at / size % keyHeads * (heads / keyHeads) + at / size / keyHeads) * size + at % size)];

    // A layer's experts as the checkpoints keep them: each one's gate rows then its up rows in one stack, its down projection in another.
    private static IEnumerable<TensorSlice> Stacked(string layer, DecoderSpec spec)
    {
        int hidden = spec.ExpertHidden;
        string together = layer + "mlp.experts.gate_up_proj", down = layer + "mlp.experts.down_proj";
        int[] wide = [spec.Experts, 2 * hidden, spec.Dim], back = [spec.Experts, spec.Dim, hidden];
        for (int e = 0; e < spec.Experts; e++)
        {
            string expert = e.ToString(CultureInfo.InvariantCulture);
            yield return TensorSlice.Rows(layer + Expert(expert, "gate"), together, wide, 2L * e * hidden, hidden);
            yield return TensorSlice.Rows(layer + Expert(expert, "up"), together, wide, (2L * e + 1) * hidden, hidden);
            yield return TensorSlice.Rows(layer + Expert(expert, "down"), down, back, (long)e * spec.Dim, spec.Dim);
        }
    }

    // The text model's configuration in the published keys. Why it cannot be given in them, or null.
    private string? Describe(JsonObject text, DecoderSpec spec, Dictionary<string, IReadOnlyList<long>> numbers)
    {
        text["model_type"] = family switch { Family.Qwen35 => "qwen3_5_text", Family.Qwen35Moe => "qwen3_5_moe_text", _ => "qwen4_moe_text" };
        text.Remove(HeadOrder);
        var rope = text["rope_scaling"]?.DeepClone() as JsonObject ?? new JsonObject { ["rope_type"] = "default" };
        foreach (string key in (string[])["rope_theta", "partial_rotary_factor"])
        {
            if (text[key] is { } value)
            {
                rope[key] = value.DeepClone();
                text.Remove(key);
            }
        }

        text.Remove("rope_scaling");
        text["rope_parameters"] = rope;
        if (text[TableRows] is null)
        {
            return null;
        }

        // The published keys say what the hashes are computed from: the file's own are given only when these give the same.
        long[] List(string key) => [.. text[key]!.AsArray().Select(n => (long)n!)];
        long[] multipliers = List(TableMultipliers), sizes = List(TableSizes), offsets = List(TableOffsets);
        int perRun = (int?)text["heads_per_ngram"] ?? 8, end = (int)text[TableEnd]!, least = checked((int)sizes[0]);
        long rows = (long)text[TableRows]!, seed = (long?)text["seed"] ?? 1234, named = offsets[^1] + sizes[^1], multiple = 1;
        while (multiple < rows && (named + multiple - 1) / multiple * multiple != rows)
        {
            multiple *= 2;
        }

        multiple = (named + multiple - 1) / multiple * multiple == rows ? multiple : rows;
        var stored = new HashedNgrams(perRun, end, multipliers, sizes, offsets, rows);
        if (!stored.NamesSameRows(new HashedNgrams(spec.Vocabulary, multipliers.Length, perRun, least, checked((int)multiple), seed, 0, end)))
        {
            return string.Create(CultureInfo.InvariantCulture, $"its n-gram table is read with multipliers and head sizes of its own ({TableMultipliers} {string.Join(", ", multipliers)}; {TableSizes} from {least}), "
                + $"and the published configuration gives only what they are computed from: seed {seed} for {spec.Vocabulary} tokens and the primes from {least} give others.");
        }

        foreach (string key in (string[])[TableRows, TableEnd, TableMultipliers, TableSizes, TableOffsets])
        {
            text.Remove(key);
        }

        text["ngram_vocab_size_base"] = least;
        text["make_ngram_vocab_size_divisible_by"] = multiple;
        text["seed"] = seed;
        // The hashes take the first end token for the one a text ends with.
        int[] ends = text["eos_token_id"] switch { JsonArray several => [.. several.Select(id => (int)id!)], JsonValue one => [(int)one], _ => [] };
        text["eos_token_id"] = ends.All(id => id == end) ? end : new JsonArray([.. ends.Where(id => id != end).Prepend(end).Select(id => (JsonNode)id)]);
        foreach (string layer in spec.TokenMemoryLayers!.Index().Where(l => l.Item).Select(l => string.Create(CultureInfo.InvariantCulture, $"{root}layers.{l.Index}.ple.ple_embedding.")))
        {
            (numbers[layer + "layer_multipliers"], numbers[layer + "ngram_heads_vocab_sizes"], numbers[layer + "ngram_heads_offsets"]) = (multipliers, sizes, offsets);
        }

        return null;
    }

    private static int[] Checked(ITensorStore checkpoint, string name, params int[] expected)
    {
        int[] shape = checkpoint.Contains(name) ? checkpoint.ShapeOf(name) : throw new InvalidDataException($"The checkpoint has no '{name}'.");
        return shape.AsSpan().SequenceEqual(expected) ? shape
            : throw new InvalidDataException($"'{name}' is [{string.Join(", ", shape)}]; the configuration gives [{string.Join(", ", expected)}].");
    }
}
