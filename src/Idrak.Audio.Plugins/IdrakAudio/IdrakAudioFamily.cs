// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Models;

namespace Idrak.Audio.Plugins.IdrakAudio;

/// <summary>
/// The IdrakAudio speech family (its architecture name: <see cref="Architecture"/>): it makes a model from a spec
/// (<see cref="Create"/>, through <c>SpeechModels.Create</c>) and reads one back from its folder (<see cref="Read"/>, through
/// <c>SpeechModels.Load</c>). The task is the config's "task": "ctc" (<see cref="IdrakAudioCtcModel"/>) and "seq2seq"
/// (<see cref="IdrakAudioSeq2SeqModel"/>) are built; another is refused naming them.
/// </summary>
public sealed class IdrakAudioFamily : ICreatableSpeechFamily
{
    /// <summary>The family's architecture name, the one its config.json gives.</summary>
    public const string Architecture = "IdrakAudio";

    /// <summary>The CTC recognizer task.</summary>
    public const string CtcTask = "ctc";

    /// <summary>The encoder-decoder recognizer task.</summary>
    public const string Seq2SeqTask = "seq2seq";

    /// <summary>The audio encoder of an audio-language model (<see cref="IdrakAudioLanguageFamily"/>, made with <c>PretrainedModel.Create</c>).</summary>
    public const string AudioLanguageTask = "audio-language";

    /// <summary>The text-to-speech task (a synthesizer, <see cref="IdrakAudioSynthesisFamily"/>).</summary>
    public const string TtsTask = "tts";

    /// <inheritdoc />
    public string Name => Architecture;

    /// <inheritdoc />
    public ISpeechRecognizer Read(SpeechCheckpoint checkpoint)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        var config = IdrakAudioConfig.FromJson(checkpoint.Config);
        Task(config);
        string tokenizerFile = Path.Combine(checkpoint.Folder ?? Path.GetDirectoryName(Path.GetFullPath(checkpoint.Path))!, "tokenizer.json");
        if (!File.Exists(tokenizerFile))
        {
            throw new InvalidDataException($"An IdrakAudio model folder holds its tokenizer.json; {tokenizerFile} was not found.");
        }

        var tokenizer = PretrainedTokenizers.Load(tokenizerFile);
        var device = checkpoint.Options.Device ?? Device.Default;
        var weights = IdrakAudioWeights.Read(checkpoint.Tensors, device);
        ISpeechRecognizer? model = null;
        try
        {
            string source = Path.GetDirectoryName(tokenizerFile)!;              // the folder read from: its checkpoint names the types a save writes back
            model = config.Sequence ? new IdrakAudioSeq2SeqModel(config, weights, tokenizer, device) { SourceFolder = source }
                : new IdrakAudioCtcModel(config, weights, tokenizer, device) { SourceFolder = source };
            if (weights.Unread() is { Count: > 0 } unread)
            {
                throw new InvalidDataException($"The IdrakAudio checkpoint holds tensors its config does not use ({string.Join(", ", unread.Take(5))}"
                    + $"{(unread.Count > 5 ? ", …" : "")}): its config.json and weights do not match.");
            }

            return model;
        }
        catch
        {
            if (model is not null)
            {
                model.Dispose();
            }
            else
            {
                foreach (var entry in weights.Entries)
                {
                    entry.Tensor.Dispose();
                }
            }

            throw;
        }
    }

    /// <inheritdoc />
    public bool Creates(JsonObject spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return (string?)spec["task"] is not (TtsTask or AudioLanguageTask);   // those tasks are a synthesizer's and a chat model's
    }

    /// <inheritdoc />
    /// <remarks>
    /// The spec holds config.json's keys (<see cref="IdrakAudioConfig"/>; a missing key takes its default); the classes are
    /// the tokenizer's tokens and the blank ("ctc"), or the tokens and the start and end token, one class past them
    /// ("seq2seq"). The weights are drawn on the CPU from <paramref name="seed"/>.
    /// </remarks>
    public CreatedSpeechModel Create(JsonObject spec, ITokenizer tokenizer, int seed)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(tokenizer);
        if (tokenizer is not IPretrainedTokenizer)
        {
            throw new NotSupportedException($"An IdrakAudio model keeps its tokenizer as tokenizer.json; give a pretrained tokenizer (one PretrainedTokenizers.Load reads or a TokenizerTrainers trainer learns), not a {tokenizer.GetType().Name}.");
        }

        var config = IdrakAudioConfig.FromJson(spec, tokenizer.VocabularySize);
        Task(config);
        if (config.Classes != tokenizer.VocabularySize + 1)
        {
            throw new ArgumentException($"The spec gives {config.Classes} classes; the tokenizer's {tokenizer.VocabularySize} tokens and the {(config.Sequence ? "start and end token" : "blank")} make {tokenizer.VocabularySize + 1}.", nameof(spec));
        }

        var weights = IdrakAudioWeights.Draw(seed, config.InitScale, Device.Cpu);
        using var encoder = new IdrakAudioEncoder(config, weights);
        using var decoder = config.Sequence ? IdrakAudioDecoder.Build(config, weights).Decoder : null;
        var tensors = new List<(string, int[], float[])>(weights.Entries.Count);
        foreach (var (name, tensor, stored, transposed) in weights.Entries)
        {
            tensors.Add((name, stored, IdrakAudioWeights.Stored(tensor, transposed)));
        }

        return new CreatedSpeechModel(config.ToJson(), tensors, global::Idrak.Abstraction.OrderedNames<string>.Empty);
    }

    private static void Task(IdrakAudioConfig config)
    {
        if (config.Task == AudioLanguageTask)
        {
            throw new NotSupportedException($"IdrakAudio task '{AudioLanguageTask}' is a chat model's audio part, not a recognizer: make it with PretrainedModel.Create "
                + $"(architecture {IdrakAudioLanguageFamily.Architecture}, CreateOptions.Parts[\"audio\"]) and read it with PretrainedModel.Load.");
        }

        if (config.Task == TtsTask)
        {
            throw new NotSupportedException($"IdrakAudio task '{TtsTask}' is a speech synthesizer, not a recognizer: make it with SpeechSynthesisModels.Create and read it with SpeechSynthesisModels.Load.");
        }

        if (config.Task is not (CtcTask or Seq2SeqTask))
        {
            throw new NotSupportedException($"IdrakAudio task '{config.Task}' is not built yet: this plug-in makes and reads \"{CtcTask}\" and \"{Seq2SeqTask}\" models (plan 21, S6).");
        }
    }
}
