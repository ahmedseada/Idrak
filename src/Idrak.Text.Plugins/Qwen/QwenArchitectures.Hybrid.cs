// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Models;
using Idrak.Models.Abstractions;

namespace Idrak.Text.Plugins.Qwen;

// The hybrid Qwen3.5 decoders: layers of gated delta-rule linear attention (Idrak's linear mixer: q, k and v from one
// projection through a short causal convolution, SiLU, the L2 norm of q and k, decay e^g a head with
// g = softplus(a + dt_bias) · A, β = sigmoid(b), the output RMS-normed a head and gated by SiLU(z)) between attention
// layers whose query projection holds each head's output gate after its query, with q/k norms and a partial rotary
// embedding; every norm of the decoder scales by (1 + gain), the linear layers' output norm by its gain. Every size comes
// from the configuration (or the GGUF file's keys); the library knows none of it.
public static partial class QwenArchitectures
{
    /// <summary>
    /// Qwen3_5ForCausalLM: the common keys (or a vision-language checkpoint's text_config) with the hybrid layers
    /// (<see cref="HybridSpec"/>), the weights by <see cref="HybridTensorName"/>.
    /// </summary>
    public static IPretrainedArchitecture Qwen35() => PretrainedFamilies.Architecture((config, notes) =>
    {
        var c = TextConfig(config);
        return HybridSpec(c, PretrainedFamilies.CommonSpec(c, notes));
    }, HybridTensorName, [QwenPlugin.Qwen3_5ForCausalLM]);

    /// <summary>
    /// Qwen3_5MoeForCausalLM: as <see cref="Qwen35()"/>, with the experts' keys (<see cref="PretrainedFamilies.ExpertSpec"/>,
    /// renormalized unless norm_topk_prob says not), the router, experts and shared expert named as Qwen's mixtures name them.
    /// </summary>
    public static IPretrainedArchitecture Qwen35Moe() => PretrainedFamilies.Architecture((config, notes) =>
    {
        var c = TextConfig(config);
        return HybridSpec(c, PretrainedFamilies.ExpertSpec(c, notes, normalizeTopK: true));
    }, HybridTensorName, [QwenPlugin.Qwen3_5MoeForCausalLM]);

    /// <summary>
    /// A hybrid decoder's spec from its configuration and the spec of its common keys: which layers are linear
    /// ("layer_types": "linear_attention" or "full_attention", else every full_attention_interval-th layer full), the
    /// linear mixer of linear_num_key_heads, linear_num_value_heads (the state heads), linear_key_head_dim,
    /// linear_value_head_dim and linear_conv_kernel_dim, the attention layers' output gate in their query
    /// (attn_output_gate, on unless false), q/k norms, and the norms' (1 + gain). Two keys of Idrak's own say how a GGUF
    /// file stores what the checkpoint does not: linear_decay_tensor ("A_log", the checkpoint's, or "A": −e^A_log as
    /// stored) and linear_key_heads_tiled (state head h reads key head h mod the key heads, as llama.cpp's operation shares
    /// them, else the checkpoint's runs of state heads).
    /// </summary>
    /// <exception cref="InvalidDataException">A key is missing or does not describe the layers.</exception>
    public static DecoderSpec HybridSpec(JsonObject config, DecoderSpec spec)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(spec);
        int Int(string key) => (int?)config[key] ?? throw new InvalidDataException($"config.json has no '{key}'.");

        int layers = spec.Layers;
        bool[] linear;
        if (config["layer_types"] is JsonArray types)
        {
            if (types.Count != layers)
            {
                throw new InvalidDataException($"config.json's layer_types names {types.Count} layers, not the {layers} it has.");
            }

            linear = [.. types.Select(type => (string?)type switch
            {
                "linear_attention" => true,
                "full_attention" => false,
                var other => throw new InvalidDataException($"config.json's layer_types holds '{other}', neither 'linear_attention' nor 'full_attention'."),
            })];
        }
        else
        {
            int interval = Int("full_attention_interval");
            if (interval < 1)
            {
                throw new InvalidDataException($"config.json's full_attention_interval is {interval}.");
            }

            linear = [.. Enumerable.Range(0, layers).Select(i => (i + 1) % interval != 0)];
        }

        int keyHeads = Int("linear_num_key_heads"), stateHeads = Int("linear_num_value_heads"), keyDim = Int("linear_key_head_dim"), valueDim = Int("linear_value_head_dim");
        int conv = Int("linear_conv_kernel_dim");
        if (keyHeads < 1 || stateHeads < 1 || stateHeads % keyHeads != 0 || keyDim < 1 || valueDim < 1 || conv < 1)
        {
            throw new InvalidDataException($"config.json's linear layers are not a whole shape: {keyHeads} key heads, {stateHeads} value heads (a multiple of them), "
                + $"key dim {keyDim}, value dim {valueDim}, convolution width {conv}.");
        }

        string decay = (string?)config["linear_decay_tensor"] ?? "A_log";
        var decayStep = decay switch
        {
            "A_log" => new LinearGateStepSpec(LinearGateSteps.MulNegExp.Name, "A_log"),
            "A" => new LinearGateStepSpec(LinearGateSteps.Mul.Name, "A"),
            _ => throw new InvalidDataException($"config.json's linear_decay_tensor is '{decay}', neither 'A_log' nor 'A'."),
        };
        var mixer = new LinearMixerSpec
        {
            Shape = new LinearAttentionShape(stateHeads, keyHeads, stateHeads, keyDim, valueDim, LinearAttentionRules.Delta.Name, LinearAttentionGates.PerHead.Name,
                LinearQueryKeyNorm.L2, spec.NormEpsilon, 1f / MathF.Sqrt(keyDim)),
            FusedProjection = true,
            ConvWidth = conv,
            ConvActivation = ConvActivation.Silu,
            GateSteps = [new LinearGateStepSpec(LinearGateSteps.AddBias.Name, "dt_bias"), new LinearGateStepSpec(LinearGateSteps.Softplus.Name), decayStep],
            Beta = true,
            OutputNorm = LinearOutputNorm.GatedRms,
            OutputNormEpsilon = spec.NormEpsilon,
            KeyHeadSharing = (bool?)config["linear_key_heads_tiled"] ?? false ? LinearHeadSharing.Tiled : LinearHeadSharing.Grouped,
        };
        bool gated = (bool?)config["attn_output_gate"] ?? true;
        return spec with
        {
            QkNorm = true,
            NormOffset = 1f,
            AttentionOutputGate = gated,
            AttentionGateInQuery = gated,
            LinearMixer = mixer,
            LinearLayers = linear.All(l => l) ? null : linear,
        };
    }

    /// <summary>
    /// Idrak weight names → Qwen3.5 checkpoint names: a linear layer's mixer under model.layers.i.linear_attn (in_proj →
    /// in_proj_qkv, z_proj → in_proj_z, gate_proj → in_proj_a, beta_proj → in_proj_b, out_proj, conv → conv1d, norm, and
    /// the gate's dt_bias and A_log, or A as a GGUF file stores it), the rest as <see cref="MoeTensorName"/> names them.
    /// </summary>
    public static string? HybridTensorName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        var parts = name.Split('.');
        if (parts.Length >= 4 && parts[0] == "layers" && parts[2] == "mixer")
        {
            string at = $"model.layers.{parts[1]}.linear_attn";
            return string.Join('.', parts[3..]) switch
            {
                "in_proj.weight" => $"{at}.in_proj_qkv.weight",
                "z_proj.weight" => $"{at}.in_proj_z.weight",
                "gate_proj.weight" => $"{at}.in_proj_a.weight",
                "beta_proj.weight" => $"{at}.in_proj_b.weight",
                "out_proj.weight" => $"{at}.out_proj.weight",
                "conv.weight" => $"{at}.conv1d.weight",
                "norm.weight" => $"{at}.norm.weight",
                "dt_bias" => $"{at}.dt_bias",
                "A_log" => $"{at}.A_log",
                "A" => $"{at}.A",
                _ => null,
            };
        }

        return MoeTensorName(name);
    }

    // The decoder's keys of a configuration: a vision-language checkpoint's text_config, else the configuration itself,
    // with the rotary keys of its rope_parameters where it keeps them there.
    private static JsonObject TextConfig(JsonObject config)
    {
        if (config["text_config"] is not JsonObject && config["rope_parameters"] is not JsonObject)
        {
            return config;
        }

        var c = (config["text_config"] as JsonObject ?? config).DeepClone().AsObject();
        if (c["rope_parameters"] is JsonObject rope)
        {
            foreach (string key in new[] { "rope_theta", "partial_rotary_factor" })
            {
                if (c[key] is null && rope[key] is { } value)
                {
                    c[key] = value.DeepClone();
                }
            }
        }

        return c;
    }

    /// <summary>
    /// llama.cpp's hybrid Qwen3.5 files ("qwen35", "qwen35moe"): the linear layers' keys from {arch}.ssm.* (group_count
    /// key heads, time_step_rank value heads, state_size the key dim, inner_size / time_step_rank the value dim,
    /// conv_kernel), {arch}.full_attention_interval (4 where the file has none, as llama.cpp reads it), the partial
    /// rotary embedding from {arch}.rope.dimension_count, the linear layers' tensors by their llama.cpp names, every norm
    /// but the linear layers' output norm stored with the 1 added, ssm_a stored as A = −e^A_log, and the key heads shared
    /// in turn by the state heads, as llama.cpp's operation reads them.
    /// </summary>
    public static IGgufArchitecture HybridGguf(string huggingFace, string name, bool? normalizeTopK = null) =>
        new HybridMapping { HuggingFace = huggingFace, Names = [name], InterleavedQueryKeys = false, NormalizeTopK = normalizeTopK };

    private sealed class HybridMapping : GgufArchitecture
    {
        public override void Configure(GgufFile file, JsonObject config, List<string> notes)
        {
            string arch = (string?)config["model_type"] ?? "";
            int Get(string key) => file.Get($"{arch}.{key}", 0);
            int groups = Get("ssm.group_count"), rank = Get("ssm.time_step_rank"), state = Get("ssm.state_size"), inner = Get("ssm.inner_size"), conv = Get("ssm.conv_kernel");
            if (groups <= 0 || rank <= 0 || state <= 0 || inner <= 0 || inner % rank != 0 || conv <= 0)
            {
                throw new InvalidDataException($"{file.Path}: its linear layers' keys ({arch}.ssm.*) do not describe them: group_count {groups}, time_step_rank {rank}, "
                    + $"state_size {state}, inner_size {inner}, conv_kernel {conv}.");
            }

            config["linear_num_key_heads"] = groups;
            config["linear_num_value_heads"] = rank;
            config["linear_key_head_dim"] = state;
            config["linear_value_head_dim"] = inner / rank;
            config["linear_conv_kernel_dim"] = conv;
            config["full_attention_interval"] = file.Get($"{arch}.full_attention_interval", 4);
            int rotary = Get("rope.dimension_count"), headDim = (int?)config["head_dim"] ?? 0;
            if (rotary > 0 && rotary < headDim)
            {
                config["partial_rotary_factor"] = (double)rotary / headDim;
            }

            config["attn_output_gate"] = true;
            config["linear_decay_tensor"] = "A";
            config["linear_key_heads_tiled"] = true;
            if (file.Metadata.ContainsKey($"{arch}.rope.dimension_sections"))
            {
                notes.Add($"{arch}.rope.dimension_sections is read for text: every section takes the token's position, which is the plain rotary embedding over its dims.");
            }
        }

        public override string? TensorName(string name)
        {
            ArgumentNullException.ThrowIfNull(name);
            if (name.Split('.') is ["blk", var layer, var part, .. var rest])
            {
                string at = $"model.layers.{layer}.linear_attn", kind = string.Join('.', rest);
                string? hf = (part, kind) switch
                {
                    ("attn_qkv", "weight") => $"{at}.in_proj_qkv.weight",
                    ("attn_gate", "weight") => $"{at}.in_proj_z.weight",
                    ("ssm_alpha", "weight") => $"{at}.in_proj_a.weight",
                    ("ssm_beta", "weight") => $"{at}.in_proj_b.weight",
                    ("ssm_conv1d", "weight") => $"{at}.conv1d.weight",
                    ("ssm_dt", "bias") => $"{at}.dt_bias",
                    ("ssm_a", "") => $"{at}.A",
                    ("ssm_norm", "weight") => $"{at}.norm.weight",
                    ("ssm_out", "weight") => $"{at}.out_proj.weight",
                    ("post_attention_norm", "weight") => $"model.layers.{layer}.post_attention_layernorm.weight",
                    _ => null,
                };
                if (hf is not null)
                {
                    return hf;
                }
            }

            return CommonTensorName(name);
        }

        // Every norm's gain is stored with the 1 added (the decoder scales by 1 + gain), but the linear layers' output norm's.
        public override float StoredOffset(string name) =>
            name.EndsWith("norm.weight", StringComparison.Ordinal) && !name.Contains(".linear_attn.", StringComparison.Ordinal) ? 1f : 0f;
    }
}
