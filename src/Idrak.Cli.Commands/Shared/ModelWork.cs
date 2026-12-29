// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text;
using Idrak.Text.Abstractions;

namespace Idrak.Cli.Shared;

/// <summary>Helpers of the commands that load and write models (quantize, merge, convert): sizes, quality checks, output folders.</summary>
internal static class ModelWork
{
    /// <summary>A short English text for a quick perplexity check when none is given.</summary>
    public const string SampleText =
        "The library reads a model from its folder, builds the network on the chosen device and generates text one token at a time. "
        + "Each step looks at the tokens so far, scores every word in the vocabulary and picks the next one. "
        + "Smaller weight formats save memory and time, and a short check like this one shows how much quality they cost.";

    /// <summary>Bytes the model's parameters and buffers take on its device (packed weights at their packed size; tied tensors once).</summary>
    public static long Bytes(Module network)
    {
        var seen = new HashSet<Tensor>(ReferenceEqualityComparer.Instance);
        long bytes = 0;
        foreach (var tensor in network.Parameters().Concat(network.Buffers()))
        {
            if (seen.Add(tensor))
            {
                bytes += tensor.Size * 4L;
            }
        }

        return bytes;
    }

    /// <summary>The perplexity of <paramref name="tokens"/> under the model (exp of the mean loss per predicted token).</summary>
    public static double Perplexity(PretrainedModel model, int[] tokens) =>
        Math.Exp(FineTuner.Evaluate(model, [new TrainingSequence(tokens, [.. tokens.Select(_ => true)])]));

    /// <summary>The tokens of the check text (<c>--text FILE</c> or <see cref="SampleText"/>), at most <paramref name="limit"/>.</summary>
    public static int[] CheckTokens(CommandContext context, PretrainedModel model, int limit)
    {
        string text = context.Option("--text") is { } file
            ? File.Exists(file) ? File.ReadAllText(file) : throw new UsageException($"--text: {file} does not exist.")
            : SampleText;
        var tokenizer = model.Tokenizer ?? throw new InvalidOperationException($"{model.Folder} has no tokenizer.json, so no text can be scored.");
        int[] tokens = [.. tokenizer.Encode(text).Take(Math.Min(limit, model.MaxPositions))];
        return tokens.Length >= 2 ? tokens : throw new UsageException("The check text has fewer than two tokens; give a longer --text FILE.");
    }

    /// <summary>Makes sure <paramref name="folder"/> may be written: absent or empty, or <c>--force</c>.</summary>
    public static void CheckOutput(CommandContext context, string folder)
    {
        if (File.Exists(folder))
        {
            throw new UsageException($"{folder} is a file; the output is a folder.");
        }

        if (Directory.Exists(folder) && Directory.EnumerateFileSystemEntries(folder).Any() && !context.Flag("--force"))
        {
            throw new UsageException($"{folder} is not empty; choose another folder or pass --force to write into it.");
        }
    }

    /// <summary>The element type named by <c>--type</c> (default bf16), which weights are written in.</summary>
    public static ElementType Type(CommandContext context) => ParseType("--type", context.Option("--type") ?? "bf16");

    /// <summary>
    /// The element type <paramref name="value"/> names, by its name (bf16, f16, f32, int8, or a plug-in's) or its safetensors
    /// dtype's (F8_E4M3), when safetensors weights can be written in it; else a usage error of <paramref name="option"/>.
    /// </summary>
    public static ElementType ParseType(string option, string value)
    {
        value = value.Trim();
        var type = ElementTypes.Find(value) ?? SafeTensorTypes.All.FirstOrDefault(d => d.Name.Equals(value, StringComparison.OrdinalIgnoreCase))?.Type;
        if (type is null)
        {
            throw new UsageException($"{option} takes a type weights are saved in ({string.Join(", ", SavedTypes())}; bf16, f16 and f32 for short), not '{value}'.");
        }

        try
        {
            SafeTensorsWriter.DTypeOf(type);
            return type;
        }
        catch (NotSupportedException e)                                       // no encoder, no dtype of it (NotRegisteredException), or a buffer's type
        {
            throw new UsageException($"{option} '{value}': {e.Message} Weights are saved in {string.Join(", ", SavedTypes())}.");
        }
    }

    /// <summary>The dtype <paramref name="type"/> is written under in a safetensors file ("BF16").</summary>
    public static string NameOf(ElementType type) => SafeTensorsWriter.DTypeOf(type).Name;

    // Every type weights can be written in: those with a dtype of their own, then any other registered one that has a dtype.
    private static IEnumerable<string> SavedTypes() => SafeTensorTypes.All.Select(d => d.Type).Concat(ElementTypes.All)
        .AsParallel().AsOrdered()                                              // asking whether a type can be written may take a while (BlockWriters.Generic)
        .Where(t => t.FromFloat32 is not null && SafeTensorTypes.For(t) is { Use: not SafeTensorUse.Buffer }).Select(t => t.Name).Distinct();

    /// <summary>
    /// Writes a float32 model as a Hugging Face folder; a model read from GGUF loses the marker of its prepared folder, so
    /// the copy reads as an ordinary safetensors model.
    /// </summary>
    public static void SaveHuggingFace(PretrainedModel model, string folder, ElementType type)
    {
        model.SaveHuggingFace(folder, type);
        string marker = Path.Combine(folder, "gguf.json");
        if (File.Exists(marker))
        {
            File.Delete(marker);
        }
    }
}
