// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Models;
using Idrak.Models.Abstractions;

namespace Idrak.Text.Plugins.Qwen;

/// <summary>
/// How llama.cpp's converter writes the models <see cref="QwenHybridDecoder"/> reads: "qwen35", "qwen35moe" and "qwen4exp". Its
/// names and keys are turned back into the checkpoint's; projections of one input, which it may store joined, and the parts of
/// the n-gram table, which it stores as one, are shown as the checkpoint has them. The heads of the linear attentions' values
/// stay in the file's order (each key head's in turns, where the checkpoint keeps them together): the configuration says so, and
/// every weight is read where it is, in its own type. Layers past the decoder's are the multi-token prediction's, left unread.
/// </summary>
internal sealed class QwenHybridGguf : GgufArchitecture
{
    // The n-gram table, all its parts one after another; and one scale for all of it, in files made from an 8-bit checkpoint.
    private const string Table = "per_layer_token_embd.weight", TableScale = "per_layer_token_embd.scale";

    // The largest part the table is read in, in values: a weight held in memory counts its values in 32 bits.
    private const long PartValues = 1L << 30;

    private readonly int _layers;

    [SetsRequiredMembers]
    public QwenHybridGguf(string huggingFace, int layers = int.MaxValue) => (HuggingFace, NormalizeTopK, _layers) = (huggingFace, true, layers);

    public override IGgufArchitecture ForFile(GgufFile file) => new QwenHybridGguf(HuggingFace, Layers(file));

    // The decoder's layers: the file counts the prediction's among them.
    private static int Layers(GgufFile file) => Number(file, "block_count", 0) - Number(file, "nextn_predict_layers", 0);

    private static string Key(GgufFile file, string key) => $"{file.Get("general.architecture", "")}.{key}";

    private static int Number(GgufFile file, string key, int otherwise) => file.Get(Key(file, key), otherwise);

    private static int Required(GgufFile file, string key) => Number(file, key, 0) is > 0 and var value ? value
        : throw new InvalidDataException($"{file.Path} gives no {Key(file, key)}.");

    private static long[] List(GgufFile file, string key) => file.Get<long[]>(Key(file, key), []);

    // ------------------------------------------------------------------------------------------------ configuration

    public override void Configure(GgufFile file, JsonObject config, List<string> notes)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(config);
        int layers = Layers(file);
        config["num_hidden_layers"] = layers;
        if (!file.Metadata.ContainsKey(Key(file, "feed_forward_length")))
        {
            config.Remove("intermediate_size");                                  // experts only: their own size
        }

        if (Number(file, "rope.dimension_count", 0) is > 0 and var turned)
        {
            config["partial_rotary_factor"] = (float)turned / Required(file, "attention.key_length");
        }

        // Which layers are linear attentions, and the heads of those.
        int interval = Math.Max(1, Number(file, "full_attention_interval", 4));
        bool[] linear = file.Get<bool[]>(Key(file, "attention.recurrent_layers"), []);
        config["layer_types"] = new JsonArray([.. Enumerable.Range(0, layers).Select(i =>
            (JsonNode)((linear.Length > 0 ? i < linear.Length && linear[i] : (i + 1) % interval != 0) ? "linear_attention" : "full_attention"))]);
        int heads = Required(file, "ssm.time_step_rank"), keyHeads = Required(file, "ssm.group_count");
        config["linear_num_value_heads"] = heads;
        config["linear_num_key_heads"] = keyHeads;
        config["linear_key_head_dim"] = Required(file, "ssm.state_size");
        config["linear_value_head_dim"] = Required(file, "ssm.inner_size") / heads;
        config["linear_conv_kernel_dim"] = Required(file, "ssm.conv_kernel");
        config[QwenHybridDecoder.HeadOrder] = QwenHybridDecoder.HeadsInTurns;

        if (Number(file, "hyper_connection.count", 0) is not (> 0 and var streams))
        {
            return;                                                              // Qwen3.5: none of Qwen4's own parts
        }

        config["output_gate_type"] = "sigmoid";                                  // what llama.cpp computes for the architecture: the file says nothing
        config["hc_count"] = streams;
        config["hc_lowrank"] = Required(file, "hyper_connection.low_rank");
        config["indexer_n_heads"] = Required(file, "attention.indexer.head_count");
        config["indexer_kv_heads"] = 1;
        config["indexer_head_dim"] = Required(file, "attention.indexer.key_length");
        config["indexer_budget"] = Required(file, "attention.indexer.top_k");
        config["indexer_compress_ratio"] = List(file, "attention.compress_ratios").Take(layers).FirstOrDefault(r => r > 0) is > 0 and var ratio ? (int)ratio
            : Required(file, "attention.compress_ratios");
        ConfigureTable(file, config);
    }

    private static void ConfigureTable(GgufFile file, JsonObject config)
    {
        long[] at = List(file, "ple.layers");
        if (at.Length == 0)
        {
            return;
        }

        if (at.Length > 1 || !file.Tensors.TryGetValue(Table, out var table) || file.Tensors.ContainsKey(TableScale))
        {
            throw new NotSupportedException($"{file.Path}: an n-gram table is read for one layer, from '{Table}' in a type of its own values; the file gives layers {string.Join(", ", at)}"
                + (file.Tensors.ContainsKey(TableScale) ? $" and a scale beside it ('{TableScale}')." : file.Tensors.ContainsKey(Table) ? "." : " and no such tensor."));
        }

        int longest = Required(file, "ple.ngram_size"), perRun = Required(file, "ple.heads_per_ngram");
        config["ple_layer_ids"] = new JsonArray(at[0] + 1);                      // counted from 1 in config.json
        config["ngram_size"] = longest;
        config["heads_per_ngram"] = perRun;
        config["ple_embed_dim"] = checked((longest - 1) * perRun * table.Shape[1]);
        config["ple_conv_kernel_size"] = Required(file, "ple.conv_kernel");
        config["split_ngram_parts"] = Parts(table);
        config[QwenHybridDecoder.TableRows] = table.Shape[0];
        config[QwenHybridDecoder.TableEnd] = Number(file, "ple.eos_token_id", file.Get("tokenizer.ggml.eos_token_id", 0));
        foreach (var (name, key) in ((string, string)[])[
            (QwenHybridDecoder.TableMultipliers, "ple.layer_multipliers"), (QwenHybridDecoder.TableSizes, "ple.head_vocab_sizes"), (QwenHybridDecoder.TableOffsets, "ple.head_offsets")])
        {
            config[name] = new JsonArray([.. List(file, key).Select(value => (JsonNode)value)]);
        }
    }

    // The fewest equal parts of the table's rows that are none too large.
    private static int Parts(GgufTensorInfo table)
    {
        long rows = table.Shape[0], width = table.Shape[1];
        int parts = 1;
        while (rows % parts != 0 || rows / parts * width > PartValues)
        {
            parts++;
        }

        return parts;
    }

    // ------------------------------------------------------------------------------------------------ names

    public override string? TensorName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        switch (name)
        {
            case Table:
                return name;                                                     // read in parts (Slices)
            case "output_hc_norm.weight":
                return "model.hyper_connection_mixer.hc_norm.weight";
            case "output_hc_down.weight":
                return "model.hyper_connection_mixer.input_mix_weight_down.weight";
            case "output_hc_up.weight":
                return "model.hyper_connection_mixer.input_mix_weight_up.weight";
        }

        if (name.Split('.', 3) is not ["blk", var layer, var part])
        {
            return CommonTensorName(name);
        }

        if (int.TryParse(layer, NumberStyles.None, CultureInfo.InvariantCulture, out int at) && at >= _layers)
        {
            return $"mtp.{name}";                                                // the checkpoint's prefix of the part left unread
        }

        string? stored = part switch
        {
            "attn_qkv_gate.weight" or "ssm_beta_alpha.weight" or "hc_attn_down_inject.weight" or "hc_ffn_down_inject.weight"
                or "indexer.q_proj.weight" or "indexer.k_proj.weight" => name,   // read in parts, or joined (Slices)
            _ => null,
        };
        string? module = part switch
        {
            "attn_norm.weight" => "input_layernorm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
            "attn_gate.weight" => "linear_attn.in_proj_z.weight",
            "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
            "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
            "ssm_out.weight" => "linear_attn.out_proj.weight",
            "ssm_norm.weight" => "linear_attn.norm.weight",
            "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
            "ssm_a" => "linear_attn.A_log",
            "ssm_dt.bias" => "linear_attn.dt_bias",
            "indexer.q_norm.weight" => "self_attn.indexer.q_layernorm.weight",
            "indexer.k_norm.weight" => "self_attn.indexer.k_layernorm.weight",
            "ple_key.weight" => "ple.key_proj.weight",
            "ple_value.weight" => "ple.value_proj.weight",
            "ple_norm_key.weight" => "ple.norm_key.weight",
            "ple_norm_query.weight" => "ple.norm_query.weight",
            "ple_norm_conv.weight" => "ple.norm_conv.weight",
            "ple_conv1d.weight" => "ple.conv1d.weight",
            "hc_attn_norm.weight" => "attn_hyper_connection.hc_norm.weight",
            "hc_attn_down.weight" => "attn_hyper_connection.input_mix_weight_down.weight",
            "hc_attn_up.weight" => "attn_hyper_connection.input_mix_weight_up.weight",
            "hc_attn_inject.weight" => "attn_hyper_connection.block_inject_weight.weight",
            "hc_ffn_norm.weight" => "mlp_hyper_connection.hc_norm.weight",
            "hc_ffn_down.weight" => "mlp_hyper_connection.input_mix_weight_down.weight",
            "hc_ffn_up.weight" => "mlp_hyper_connection.input_mix_weight_up.weight",
            "hc_ffn_inject.weight" => "mlp_hyper_connection.block_inject_weight.weight",
            _ => null,
        };
        return stored ?? (module is null ? CommonTensorName(name) : $"model.layers.{layer}.{module}");
    }

    /// <summary>The gains stored as their distance from 1 are written as gains: all but the linear attentions'.</summary>
    public override float StoredOffset(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        bool gain = name.EndsWith("norm.weight", StringComparison.Ordinal) && !name.EndsWith("linear_attn.norm.weight", StringComparison.Ordinal)
            || name.Contains(".ple.norm_", StringComparison.Ordinal);
        return gain && !name.StartsWith("mtp.", StringComparison.Ordinal) ? 1f : 0f;
    }

    /// <summary>The rates of forgetting, logarithms in the checkpoint, are written as what they are used as: minus themselves.</summary>
    public override Func<float, float>? Restored(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return name.EndsWith(".A_log", StringComparison.Ordinal) ? static value => MathF.Log(-value) : null;
    }

    // ------------------------------------------------------------------------------------------------ joined projections

    public override IEnumerable<TensorSlice> Slices(GgufFile file)
    {
        ArgumentNullException.ThrowIfNull(file);
        int heads = Required(file, "ssm.time_step_rank"), values = Required(file, "ssm.inner_size");
        int mixed = 2 * Required(file, "ssm.group_count") * Required(file, "ssm.state_size") + values, rank = Number(file, "hyper_connection.low_rank", 0);
        for (int i = 0; i < _layers; i++)
        {
            string stored = string.Create(CultureInfo.InvariantCulture, $"blk.{i}."), layer = string.Create(CultureInfo.InvariantCulture, $"model.layers.{i}.");
            foreach (var slice in Two(file, stored + "attn_qkv_gate.weight", mixed, layer + "linear_attn.in_proj_qkv.weight", layer + "linear_attn.in_proj_z.weight")
                .Concat(Two(file, stored + "ssm_beta_alpha.weight", heads, layer + "linear_attn.in_proj_b.weight", layer + "linear_attn.in_proj_a.weight"))
                .Concat(Two(file, stored + "hc_attn_down_inject.weight", rank, layer + "attn_hyper_connection.input_mix_weight_down.weight", layer + "attn_hyper_connection.block_inject_weight.weight"))
                .Concat(Two(file, stored + "hc_ffn_down_inject.weight", rank, layer + "mlp_hyper_connection.input_mix_weight_down.weight", layer + "mlp_hyper_connection.block_inject_weight.weight")))
            {
                yield return slice;
            }

            string queries = stored + "indexer.q_proj.weight", keys = stored + "indexer.k_proj.weight";
            if (file.Tensors.TryGetValue(queries, out var q) && file.Tensors.TryGetValue(keys, out var k))
            {
                yield return TensorSlice.Joined(layer + "self_attn.indexer.index_qk_proj.weight",
                    TensorSlice.Rows(queries, queries, q.Shape, 0, q.Shape[0]), TensorSlice.Rows(keys, keys, k.Shape, 0, k.Shape[0]));
            }
        }

        if (List(file, "ple.layers") is [var at] && file.Tensors.TryGetValue(Table, out var table))
        {
            int parts = Parts(table), rows = table.Shape[0] / parts;
            for (int p = 0; p < parts; p++)
            {
                yield return TensorSlice.Rows(string.Create(CultureInfo.InvariantCulture, $"model.layers.{at}.ple.ple_embedding.ngram_embedding.shard_{p}.weight"),
                    Table, table.Shape, (long)p * rows, rows);
            }
        }
    }

    // Two projections of one input stored as one: the first `rows` outputs, then the others. None where the file has them apart.
    private static IEnumerable<TensorSlice> Two(GgufFile file, string stored, int rows, string first, string second)
    {
        if (!file.Tensors.TryGetValue(stored, out var tensor))
        {
            return [];
        }

        int[] shape = tensor.Shape;
        return shape is [var all, _] && rows > 0 && rows < all
            ? [TensorSlice.Rows(first, stored, shape, 0, rows), TensorSlice.Rows(second, stored, shape, rows, all - rows)]
            : throw new InvalidDataException($"{file.Path}: '{stored}' is [{string.Join(", ", shape)}], which is not {rows} rows of one projection and then another's.");
    }
}
