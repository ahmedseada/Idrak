// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models;
using Idrak.Models.Abstractions;

namespace Idrak.Text.Plugins.Qwen;

/// <summary>
/// How the Qwen family is read: Qwen2 (<see cref="Qwen2()"/>, query, key and value biases) and Qwen3
/// (<see cref="Qwen3()"/>, q/k norm) on the common configuration keys and checkpoint names, their mixtures of experts
/// (<see cref="Qwen2Moe()"/>, <see cref="Qwen3Moe()"/>, <see cref="MoeTensorName"/>), the hybrid Qwen3.5 decoders
/// (<see cref="Qwen35()"/>, <see cref="Qwen35Moe()"/>, <see cref="HybridTensorName"/>), their GGUF mappings
/// (<see cref="Gguf"/>) and the split pattern of their GGUF pre-tokenizers (<see cref="SplitPattern"/>, llama.cpp's
/// llama-vocab.cpp).
/// </summary>
public static partial class QwenArchitectures
{
    /// <summary>llama.cpp's split pattern for the qwen2 family (llama-vocab.cpp: "qwen2", "qwen35", "megrez", "hunyuan").</summary>
    public const string SplitPattern = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    /// <summary>Qwen2ForCausalLM: the common keys with query, key and value biases, written back as config.json with model_type "qwen2".</summary>
    public static IPretrainedArchitecture Qwen2() => PretrainedFamilies.CommonArchitecture((config, spec, _) => spec with { QkvBias = true }, "qwen2", [QwenPlugin.Qwen2ForCausalLM]);

    /// <summary>Qwen3ForCausalLM: the common keys with q/k norm, written back as config.json with model_type "qwen3".</summary>
    public static IPretrainedArchitecture Qwen3() => PretrainedFamilies.CommonArchitecture((config, spec, _) => spec with { QkNorm = true }, "qwen3", [QwenPlugin.Qwen3ForCausalLM]);

    /// <summary>Qwen2MoeForCausalLM: the experts' keys (<see cref="PretrainedFamilies.ExpertSpec"/>, not renormalized unless norm_topk_prob says so) with query, key and value biases.</summary>
    public static IPretrainedArchitecture Qwen2Moe() => PretrainedFamilies.Architecture((config, notes) => PretrainedFamilies.ExpertSpec(config, notes, normalizeTopK: false) with { QkvBias = true }, MoeTensorName, [QwenPlugin.Qwen2MoeForCausalLM]);

    /// <summary>Qwen3MoeForCausalLM: the experts' keys (<see cref="PretrainedFamilies.ExpertSpec"/>, not renormalized unless norm_topk_prob says so) with q/k norm.</summary>
    public static IPretrainedArchitecture Qwen3Moe() => PretrainedFamilies.Architecture((config, notes) => PretrainedFamilies.ExpertSpec(config, notes, normalizeTopK: false) with { QkNorm = true }, MoeTensorName, [QwenPlugin.Qwen3MoeForCausalLM]);

    /// <summary>
    /// The GGUF mappings, each stating llama.cpp's name for it: "qwen2", "qwen3" (no interleaved query and key rows),
    /// "qwen2moe" (experts' weights not renormalized unless the file says so), "qwen3moe" (renormalized unless the file
    /// says not), and the hybrid "qwen35" and "qwen35moe" (<see cref="HybridGguf"/>; the latter's experts renormalized
    /// unless the file says not).
    /// </summary>
    public static IReadOnlyList<IGgufArchitecture> Gguf() =>
    [
        new GgufArchitecture { HuggingFace = QwenPlugin.Qwen2ForCausalLM, Names = ["qwen2"], InterleavedQueryKeys = false },
        new GgufArchitecture { HuggingFace = QwenPlugin.Qwen3ForCausalLM, Names = ["qwen3"], InterleavedQueryKeys = false },
        new GgufArchitecture { HuggingFace = QwenPlugin.Qwen2MoeForCausalLM, Names = ["qwen2moe"], InterleavedQueryKeys = false, NormalizeTopK = false },
        new GgufArchitecture { HuggingFace = QwenPlugin.Qwen3MoeForCausalLM, Names = ["qwen3moe"], InterleavedQueryKeys = false, NormalizeTopK = true },
        HybridGguf(QwenPlugin.Qwen3_5ForCausalLM, "qwen35"),
        HybridGguf(QwenPlugin.Qwen3_5MoeForCausalLM, "qwen35moe", normalizeTopK: true),
    ];

    /// <summary>
    /// Idrak weight names → Qwen2-MoE / Qwen3-MoE checkpoint names: the common names
    /// (<see cref="PretrainedFamilies.CommonTensorName"/>), with the router as mlp.gate, the experts as
    /// mlp.experts.j.gate_proj / up_proj / down_proj, the shared expert as mlp.shared_expert.*_proj and its gate as
    /// mlp.shared_expert_gate.
    /// </summary>
    public static string? MoeTensorName(string name)
    {
        var parts = name.Split('.');
        if (parts.Length >= 5 && parts[0] == "layers" && parts[2] == "mlp")
        {
            string layer = $"model.layers.{parts[1]}.mlp";
            switch (parts)
            {
                case [_, _, _, "router", var kind]:
                    return $"{layer}.gate.{kind}";
                case [_, _, _, "shared_gate", var kind]:
                    return $"{layer}.shared_expert_gate.{kind}";
                case [_, _, _, "shared", var projection, var kind]:
                    return $"{layer}.shared_expert.{projection}_proj.{kind}";
                case [_, _, _, "experts", var expert, var projection, var kind]:
                    return $"{layer}.experts.{expert}.{projection}_proj.{kind}";
            }
        }

        return PretrainedFamilies.CommonTensorName(name);
    }
}
