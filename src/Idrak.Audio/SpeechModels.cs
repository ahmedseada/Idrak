// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Models;

namespace Idrak.Audio;

/// <summary>Settings for <see cref="SpeechModels.Create"/>.</summary>
public sealed record SpeechCreateOptions
{
    /// <summary>Where the created model is loaded (the default device when null); its weights are drawn and written first.</summary>
    public Device? Device { get; init; }

    /// <summary>The seed the weights are drawn from.</summary>
    public int Seed { get; init; }

    /// <summary>The architecture (a <see cref="SpeechFamilies"/> name); null: the spec's "architecture" (or its "architectures"[0]).</summary>
    public string? Architecture { get; init; }

    /// <summary>
    /// A registered element type the matrices are stored in (<see cref="Models.Abstractions.SafeTensorTypes"/>; it needs an encoder), the tensors it
    /// does not hold staying float32 (<see cref="SafeTensorsWriter"/> says which); null, the default, stores every tensor in
    /// float32, for a model that will train.
    /// </summary>
    public ElementType? WeightType { get; init; }

    /// <summary>Write into a folder that already holds files (they are replaced); otherwise such a folder is refused.</summary>
    public bool Overwrite { get; init; }
}

/// <summary>
/// Loads speech recognition models through their registered family (<see cref="SpeechFamilies"/>), as
/// <c>ImageModels.Load</c> loads image models: a model folder (config.json and safetensors weights, or any folder a
/// registered checkpoint format reads), its architecture from config.json's "architectures", the tensors opened one at a
/// time as the family makes its layers.
/// </summary>
/// <remarks>
/// <code>
/// AudioPlugins.RegisterAll();                                         // Idrak.Audio.Plugins (or the app) brings the family
/// using var recognizer = SpeechModels.Load("models/whisper-tiny");    // config.json, model.safetensors, tokenizer.json, preprocessor_config.json
/// var text = recognizer.Transcribe(AudioCodecs.Decode("talk.wav")).Text;
/// </code>
/// </remarks>
public static class SpeechModels
{
    /// <summary>
    /// Reads the speech model at <paramref name="path"/>: a model folder, or its config.json or a .safetensors file in it.
    /// </summary>
    /// <exception cref="NotSupportedException">No family is registered under the architecture; the message names <see cref="SpeechFamilies"/>.</exception>
    /// <exception cref="InvalidDataException">The checkpoint names no architecture, or its family cannot read it.</exception>
    public static ISpeechRecognizer Load(string path, SpeechModelOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new SpeechModelOptions();
        string target = File.Exists(path) && (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || Path.GetFileName(path) == "config.json")
            ? Path.GetDirectoryName(Path.GetFullPath(path))! : path;
        var format = CheckpointFormats.For(target);
        string folder = format.Prepare(target);
        string configFile = Path.Combine(folder, "config.json");
        var config = File.Exists(configFile)
            ? JsonNode.Parse(File.ReadAllText(configFile)) as JsonObject ?? throw new InvalidDataException($"{configFile} is not a JSON object.")
            : throw new InvalidDataException($"{folder} has no config.json (it names the speech model's architecture).");
        string architecture = options.Architecture
            ?? (config["architectures"] is JsonArray { Count: > 0 } names ? (string?)names[0] : (string?)config["architecture"])
            ?? throw new InvalidDataException($"{configFile} names no architecture (\"architectures\"); pass SpeechModelOptions.Architecture.");
        var family = SpeechFamilies.Get(architecture);                        // refused before any weight is opened
        var notes = new List<string>(format.Notes(folder));
        using var tensors = format.Open(folder);
        var checkpoint = new SpeechCheckpoint(architecture, config, path, folder, tensors, options, notes);
        ISpeechRecognizer Read() => family.Read(checkpoint) ?? throw new InvalidOperationException($"Speech family '{architecture}' read {path} as nothing.");
        if (ModelShare.Join(ModelShare.NameOf(path), options.Device ?? Device.Default, options.Share) is not { } share)
        {
            return Read();
        }

        bool shared = false;
        try
        {
            // Room for the values as the checkpoint stores them, or widened: the model is a part of the device beside the others from then on.
            int each = options.Weights == EncoderWeights.Float32 ? sizeof(float) : sizeof(ushort);
            return share.Load(tensors.Names.Sum(n => tensors.ShapeOf(n).Aggregate((long)(tensors.FormatOf(n) is WeightFormat.Float16 or WeightFormat.BFloat16 ? each : sizeof(float)),
                (bytes, size) => bytes * size)), () =>
            {
                var recognizer = Read();
                foreach (var network in NetworksOf(recognizer))
                {
                    share.Add(network);
                    shared = true;
                }

                if (shared && Trained(recognizer) is { } whole)
                {
                    share.Adopt(whole);
                }

                return recognizer;
            });
        }
        finally
        {
            if (!shared)
            {
                share.Dispose();                                              // not read, or its layers are its own business
            }
        }
    }

    /// <summary>The part of its device a loaded speech model has beside the other models there (<see cref="SpeechModelOptions.Share"/>), or null.</summary>
    public static ModelShare? ShareOf(ISpeechRecognizer recognizer)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        return NetworksOf(recognizer) is [{ } first, ..] ? ModelShare.Of(first) : null;
    }

    // The networks a recognizer names, else the parts of the one it trains: each by itself, since a recognizer disposes those,
    // not always what lists them.
    private static IReadOnlyList<Module> NetworksOf(ISpeechRecognizer recognizer) =>
        recognizer is ISharedSpeechModel model ? model.Networks : Trained(recognizer) is { } network ? [.. network.Children().DefaultIfEmpty(network)] : [];

    // The network a recognizer trains, or null: one that does not train, or whose weights are kept in a type that does not.
    private static Module? Trained(ISpeechRecognizer recognizer)
    {
        try
        {
            return (recognizer as ITrainableSpeechModel)?.Network;
        }
        catch (InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>
    /// A speech model that did not exist: the family registered under the spec's architecture makes it from
    /// <paramref name="spec"/> (<see cref="ICreatableSpeechFamily.Create"/>: its tensors drawn from the seed, its config.json and
    /// other files), which is written into <paramref name="folder"/> (config.json with "architectures", model.safetensors
    /// in <see cref="SpeechCreateOptions.WeightType"/>, the tokenizer as tokenizer.json when it is an <see cref="IPretrainedTokenizer"/> and the family wrote none, the
    /// family's files) and loaded from there, so it is a model like any other: it transcribes, trains and saves.
    /// </summary>
    /// <exception cref="NotSupportedException">No family is registered under the architecture, or it makes no models from a description.</exception>
    /// <exception cref="InvalidDataException">The spec names no architecture.</exception>
    /// <exception cref="IOException">The folder holds files and <see cref="SpeechCreateOptions.Overwrite"/> is off.</exception>
    public static ISpeechRecognizer Create(string folder, JsonObject spec, ITokenizer tokenizer, SpeechCreateOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(tokenizer);
        options ??= new SpeechCreateOptions();
        string architecture = Architecture(spec, options);
        var family = SpeechFamilies.Get(architecture) as ICreatableSpeechFamily
            ?? throw new NotSupportedException($"Speech family '{architecture}' cannot make a model from a description (it reads checkpoints only).");
        CheckFolder(folder, options);
        Write(folder, architecture, family.Create(spec, tokenizer, options.Seed), tokenizer, options.WeightType);
        return Load(folder, new SpeechModelOptions { Device = options.Device });
    }

    // The architecture a create spec names (the options' first).
    internal static string Architecture(JsonObject spec, SpeechCreateOptions options) =>
        options.Architecture ?? (string?)spec["architecture"] ?? (spec["architectures"] is JsonArray { Count: > 0 } names ? (string?)names[0] : null)
            ?? throw new InvalidDataException("The speech model's spec names no architecture (\"architecture\"); pass SpeechCreateOptions.Architecture.");

    // Refused before anything is written: a folder that already holds files unless the options overwrite it, and a type
    // that cannot be saved.
    internal static void CheckFolder(string folder, SpeechCreateOptions options)
    {
        if (options.WeightType is { } type)
        {
            SafeTensorsWriter.DTypeOf(type);
        }

        if (Directory.Exists(folder) && Directory.EnumerateFileSystemEntries(folder).Any() && !options.Overwrite)
        {
            throw new IOException($"{folder} already holds files; choose an empty folder or overwrite.");
        }
    }

    // A created model written as a model folder: config.json with "architectures", model.safetensors in `type` (float32 when
    // null), the family's files, and the tokenizer as tokenizer.json when it is a pretrained one and the family wrote none.
    internal static void Write(string folder, string architecture, CreatedSpeechModel created, ITokenizer tokenizer, ElementType? type = null)
    {
        var config = (JsonObject)created.Config.DeepClone();
        config["architectures"] = new JsonArray((JsonNode)architecture);
        Directory.CreateDirectory(folder);
        SafeTensorsWriter.Write(Path.Combine(folder, "model.safetensors"), created.Tensors, type ?? ElementType.Float32);
        foreach (var (name, text) in created.Files)
        {
            File.WriteAllText(Path.Combine(folder, name), text);
        }

        if (!created.Files.ContainsKey("tokenizer.json") && tokenizer is IPretrainedTokenizer pretrained)
        {
            pretrained.Save(Path.Combine(folder, "tokenizer.json"));
        }

        File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
    }
}
