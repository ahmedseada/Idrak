// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Plugins;
using Idrak.Models.Abstractions;

namespace Idrak.Text.Plugins.Qwen;

/// <summary>
/// The Qwen family: Hugging Face's <c>Qwen2ForCausalLM</c>, <c>Qwen3ForCausalLM</c> and their mixtures of experts
/// <c>Qwen2MoeForCausalLM</c> and <c>Qwen3MoeForCausalLM</c>, the text models of Qwen3.5 (<c>Qwen3_5ForConditionalGeneration</c>,
/// <c>Qwen3_5MoeForConditionalGeneration</c>) and Qwen4 (<c>Qwen4MoeForConditionalGeneration</c>) with their <c>ForCausalLM</c>
/// names (config.json's "architectures") in
/// <see cref="PretrainedArchitectures"/> (<see cref="QwenArchitectures"/>), llama.cpp's "qwen2", "qwen3", "qwen2moe" and
/// "qwen3moe", "qwen35", "qwen35moe" and "qwen4exp" in <see cref="GgufArchitectures"/>, its GGUF pre-tokenizer names in
/// <see cref="GgufPreTokenizers"/> (<see cref="PreTokenizers"/>, <see cref="MarkedPreTokenizers"/>), the XML tool-call format "qwen3-coder" in <see cref="ToolCallFormats"/>, and Qwen's
/// fill-in-the-middle format "qwen" in <see cref="FillInMiddleFormats"/> (<see cref="FillInMiddle"/>). The
/// vision-language Qwen models are Idrak.Vision.Plugins'.
/// </summary>
public static class QwenPlugin
{
    /// <summary>Qwen2: "Qwen2ForCausalLM".</summary>
    public const string Qwen2ForCausalLM = "Qwen2ForCausalLM";

    /// <summary>Qwen3: "Qwen3ForCausalLM".</summary>
    public const string Qwen3ForCausalLM = "Qwen3ForCausalLM";

    /// <summary>Qwen2's mixture of experts: "Qwen2MoeForCausalLM".</summary>
    public const string Qwen2MoeForCausalLM = "Qwen2MoeForCausalLM";

    /// <summary>Qwen3's mixture of experts: "Qwen3MoeForCausalLM".</summary>
    public const string Qwen3MoeForCausalLM = "Qwen3MoeForCausalLM";

    /// <summary>Qwen3.5 as its checkpoints name it (its text model is read): "Qwen3_5ForConditionalGeneration".</summary>
    public const string Qwen35ForConditionalGeneration = "Qwen3_5ForConditionalGeneration";

    /// <summary>Qwen3.5's text model alone: "Qwen3_5ForCausalLM".</summary>
    public const string Qwen35ForCausalLM = "Qwen3_5ForCausalLM";

    /// <summary>Qwen3.5's mixture of experts (its text model is read): "Qwen3_5MoeForConditionalGeneration".</summary>
    public const string Qwen35MoeForConditionalGeneration = "Qwen3_5MoeForConditionalGeneration";

    /// <summary>The text model of Qwen3.5's mixture of experts alone: "Qwen3_5MoeForCausalLM".</summary>
    public const string Qwen35MoeForCausalLM = "Qwen3_5MoeForCausalLM";

    /// <summary>Qwen4's mixture of experts (its text model is read): "Qwen4MoeForConditionalGeneration".</summary>
    public const string Qwen4MoeForConditionalGeneration = "Qwen4MoeForConditionalGeneration";

    /// <summary>The text model of Qwen4's mixture of experts alone: "Qwen4MoeForCausalLM".</summary>
    public const string Qwen4MoeForCausalLM = "Qwen4MoeForCausalLM";

    /// <summary>The XML tool-call format with one element per parameter in <see cref="ToolCallFormats"/>: "qwen3-coder".</summary>
    public const string ToolCallFormat = "qwen3-coder";

    /// <summary>Qwen's fill-in-the-middle format in <see cref="FillInMiddleFormats"/>: "qwen".</summary>
    public const string FillInMiddleFormat = "qwen";

    /// <summary>
    /// Qwen's fill-in-the-middle format (Qwen2.5-Coder, Qwen3-Coder; the tokens are in every Qwen2.5 and Qwen3 tokenizer):
    /// <c>&lt;|fim_prefix|&gt;prefix&lt;|fim_suffix|&gt;suffix&lt;|fim_middle|&gt;</c>, the repository level of the
    /// Qwen2.5-Coder report before it (<c>&lt;|repo_name|&gt;name\n</c>, <c>&lt;|file_sep|&gt;path\ntext\n</c> per file, then
    /// <c>&lt;|file_sep|&gt;path\n</c> of the file completed), ending on the stop ids Qwen2.5-Coder's README gives
    /// (<c>&lt;|fim_prefix|&gt;</c>, <c>&lt;|fim_suffix|&gt;</c>, <c>&lt;|fim_pad|&gt;</c>, <c>&lt;|repo_name|&gt;</c>,
    /// <c>&lt;|file_sep|&gt;</c>, <c>&lt;|endoftext|&gt;</c>, <c>&lt;|im_end|&gt;</c>).
    /// </summary>
    public static FillInMiddleLayout FillInMiddle { get; } = FillInMiddleLayout.PrefixSuffixMiddle(FillInMiddleFormat,
        "Qwen's <|fim_prefix|> prefix <|fim_suffix|> suffix <|fim_middle|>, with <|repo_name|> and <|file_sep|> files before it",
        new FillInMiddleTokens("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
        {
            Repository = "<|repo_name|>",
            FileSeparator = "<|file_sep|>",
            Stop = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<|endoftext|>", "<|im_end|>"],
        });

    /// <summary>The architecture names the plug-in registers in <see cref="PretrainedArchitectures"/>, in order.</summary>
    public static IReadOnlyList<string> Architectures { get; } = 
    [
        Qwen2ForCausalLM, Qwen3ForCausalLM, Qwen2MoeForCausalLM, Qwen3MoeForCausalLM, Qwen35ForConditionalGeneration, Qwen35ForCausalLM,
        Qwen35MoeForConditionalGeneration, Qwen35MoeForCausalLM, Qwen4MoeForConditionalGeneration, Qwen4MoeForCausalLM,
    ];

    /// <summary>llama.cpp's pre-tokenizer names that split as Qwen2 does (<see cref="QwenArchitectures.SplitPattern"/>): "qwen2", "megrez", "hunyuan".</summary>
    public static IReadOnlyList<string> PreTokenizers { get; } = ["qwen2", "megrez", "hunyuan"];

    /// <summary>
    /// llama.cpp's pre-tokenizer names of Qwen3.5 and Qwen4 (<see cref="QwenArchitectures.MarkedSplitPattern"/>): "qwen35", and "qwen4",
    /// which takes a word its vocabulary has as one token before any merge.
    /// </summary>
    public static IReadOnlyList<string> MarkedPreTokenizers { get; } = ["qwen35", "qwen4"];

    /// <summary>The plug-in, as <see cref="IdrakPlugins"/> records it ("qwen"; listed in <see cref="TextPlugins.All"/>).</summary>
    public static IIdrakPlugin Plugin { get; } = new QwenRegistration();

    /// <summary>Whether the family is registered.</summary>
    public static bool IsRegistered => Plugin.IsRegistered;

    /// <summary>Registers the family (through <see cref="IdrakPlugins"/>); once: calling it again changes nothing.</summary>
    public static void Register() => IdrakPlugins.Register(Plugin);

    /// <summary>Unregisters the family, leaving the registries as <see cref="Register"/> found them.</summary>
    public static void Unregister() => IdrakPlugins.Unregister(Plugin);

    // The architectures, the GGUF mappings, each pre-tokenizer name, the tool-call format and the fill-in-the-middle format.
    private sealed class QwenRegistration() : IdrakPlugin("qwen")
    {
        protected override void RegisterParts()
        {
            Part(() => PretrainedArchitectures.Register(Qwen2ForCausalLM, QwenArchitectures.Qwen2()), () => PretrainedArchitectures.Unregister(Qwen2ForCausalLM));
            Part(() => PretrainedArchitectures.Register(Qwen3ForCausalLM, QwenArchitectures.Qwen3()), () => PretrainedArchitectures.Unregister(Qwen3ForCausalLM));
            Part(() => PretrainedArchitectures.Register(Qwen2MoeForCausalLM, QwenArchitectures.Qwen2Moe()), () => PretrainedArchitectures.Unregister(Qwen2MoeForCausalLM));
            Part(() => PretrainedArchitectures.Register(Qwen3MoeForCausalLM, QwenArchitectures.Qwen3Moe()), () => PretrainedArchitectures.Unregister(Qwen3MoeForCausalLM));
            foreach (var (name, architecture) in ((string, Func<IPretrainedArchitecture>)[])[
                (Qwen35ForConditionalGeneration, QwenArchitectures.Qwen35), (Qwen35ForCausalLM, QwenArchitectures.Qwen35),
                (Qwen35MoeForConditionalGeneration, QwenArchitectures.Qwen35Moe), (Qwen35MoeForCausalLM, QwenArchitectures.Qwen35Moe),
                (Qwen4MoeForConditionalGeneration, QwenArchitectures.Qwen4Moe), (Qwen4MoeForCausalLM, QwenArchitectures.Qwen4Moe)])
            {
                Part(() => PretrainedArchitectures.Register(name, architecture()), () => PretrainedArchitectures.Unregister(name));
            }

            foreach (var (name, architecture) in QwenArchitectures.Gguf())
            {
                Part(() => GgufArchitectures.Register(name, architecture), () => GgufArchitectures.Unregister(name));
            }

            foreach (string name in PreTokenizers)
            {
                Part(() => GgufPreTokenizers.Register(name, QwenArchitectures.SplitPattern), () => GgufPreTokenizers.Unregister(name));
            }

            foreach (string name in MarkedPreTokenizers)
            {
                Part(() => GgufPreTokenizers.Register(name, QwenArchitectures.MarkedSplitPattern, wholeWords: name == "qwen4"), () => GgufPreTokenizers.Unregister(name));
            }

            Part(() => ToolCallFormats.Register(new Qwen3CoderToolCallFormat()), () => ToolCallFormats.Unregister(ToolCallFormat));
            Part(() => FillInMiddleFormats.Register(FillInMiddle), () => FillInMiddleFormats.Unregister(FillInMiddleFormat));
        }
    }
}

// The family's tool-call format, registered in ToolCallFormats under its name.
internal sealed class Qwen3CoderToolCallFormat : IToolCallFormat
{
    public string Name => QwenPlugin.ToolCallFormat;

    public string Summary => "Qwen3-Coder's XML calls: <function=name><parameter=key>value</parameter></function>";

    public IReadOnlySet<string> Keys => OptionKeys.None;

    public bool Detect(ToolCallProbe probe) => probe.Call is { } call ? call.Contains("<function=" + ToolCallProbe.FunctionName + ">", StringComparison.Ordinal)
        : probe.Shows("<function=") && probe.Shows("<parameter=");

    public IToolCallParser Create(ToolCallContext context) => new Qwen3CoderToolCallParser(context);
}
