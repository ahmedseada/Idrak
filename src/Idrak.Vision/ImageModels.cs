// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Models.Abstractions;
using Idrak.Onnx;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// Loads image models (classifiers, detectors, segmenters, backbones, line recognizers) through their family (the one of
/// <see cref="ImageModelOptions.Families"/> that states its architecture name). Idrak.Vision turns the result into a predictor ready for images
/// (<c>model.Classifier()</c>, <c>model.Detector()</c>, <c>model.Segmenter()</c>, <c>model.LineReader()</c>).
/// </summary>
/// <remarks>
/// <code>
/// using var model = ImageModels.Load("models/line-reader", new ImageModelOptions { Families = [new CrnnFamily()] });   // config.json + model.safetensors
/// var reader = model.LineReader();                                 // Idrak.Vision: line images in, text out
/// </code>
/// </remarks>
public static class ImageModels
{
    // The family of the options that states the architecture, each asked in turn where the checkpoint comes in.
    private static IImageModelFamily FamilyNamed(string architecture, ImageModelOptions options)
    {
        foreach (var family in options.Families)
        {
            if (string.Equals(family.Name, architecture, StringComparison.Ordinal))
            {
                return family;
            }
        }

        throw new NotSupportedException(options.Families.Count == 0
            ? $"The image model family '{architecture}' is not registered: no family was handed over (give ImageModelOptions.Families, such as Idrak.Vision.Plugins' CrnnFamily)."
            : $"The image model family '{architecture}' is not registered: none of the families handed over states it ({string.Join(", ", options.Families.Select(f => f.Name))}).");
    }

    // Idrak.Vision's own checkpoint format: a model folder of safetensors (an .onnx file is read before this, by the ONNX
    // importer). A .gguf file holds a text model, read through text families this package does not hold, so it is not one.
    private static ICheckpointFormat FormatFor(string path) => Idrak.Models.SafeTensorsCheckpointFormat.Format.CanOpen(path)
        ? Idrak.Models.SafeTensorsCheckpointFormat.Format
        : throw new FileNotFoundException($"{path} is not an image model: give a model folder (config.json and safetensors), a .safetensors file in one, or an .onnx file.", path);

    /// <summary>
    /// Reads the image model at <paramref name="path"/>: a model folder (config.json and safetensors weights), a .safetensors file in such a folder, an .onnx
    /// file, or a folder holding one .onnx file and no safetensors. The architecture is config.json's ("architectures") or,
    /// for an ONNX file without one, its "architecture" metadata; the family of that name reads the rest.
    /// Tensors are read one at a time as the family makes its layers, so the checkpoint is never held whole in memory.
    /// </summary>
    /// <exception cref="NotSupportedException">None of <see cref="ImageModelOptions.Families"/> states the architecture (not registered).</exception>
    /// <exception cref="FileNotFoundException">The path is neither a model folder, a .safetensors file in one, nor an .onnx file.</exception>
    /// <exception cref="InvalidDataException">The checkpoint names no architecture, or its family cannot read it.</exception>
    public static ImageModel Load(string path, ImageModelOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new ImageModelOptions();
        if (OnnxFile(path) is { } onnx)
        {
            return LoadOnnx(path, onnx, options);
        }

        string target = File.Exists(path) && (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || Path.GetFileName(path) == "config.json")
            ? Path.GetDirectoryName(Path.GetFullPath(path))! : path;
        var format = FormatFor(target);
        string folder = format.Prepare(target);
        var config = ReadConfig(folder) ?? throw new InvalidDataException($"{folder} has no config.json (it names the image model's architecture).");
        string architecture = options.Architecture ?? ArchitectureOf(config)
            ?? throw new InvalidDataException($"{Path.Combine(folder, "config.json")} names no architecture (\"architectures\"); pass ImageModelOptions.Architecture.");
        var family = FamilyNamed(architecture, options);           // refused before any weight is opened
        var notes = new List<string>(format.Notes(folder));
        using var opened = format.Open(folder);
        var tensors = options.Trainable ? Idrak.Models.StoredWeights.ForTraining(opened) : opened;   // read to train: float32 master copies
        var checkpoint = new ImageCheckpoint(architecture, config, path, folder, tensors, null, options, notes);
        return Finish(family.Read(checkpoint), checkpoint);
    }

    private static ImageModel LoadOnnx(string path, string file, ImageModelOptions options)
    {
        string folder = Path.GetDirectoryName(Path.GetFullPath(file))!;
        var config = ReadConfig(folder);
        ImportedNetwork? imported = null;
        bool taken = false;
        try
        {
            string? architecture = options.Architecture ?? (config is null ? null : ArchitectureOf(config));
            if (architecture is null || config is null)
            {
                // The file's own metadata: "architecture", and "config" (a config.json's text) when no config.json came with it.
                imported = OnnxImport.Load(file, options.Device);
                if (config is null && imported.Metadata.TryGetValue("config", out var text))
                {
                    config = JsonNode.Parse(text) as JsonObject ?? throw new InvalidDataException($"{file}'s \"config\" metadata is not a JSON object.");
                }

                architecture ??= (imported.Metadata.TryGetValue("architecture", out var name) && name.Length > 0 ? name
                    : config is not null ? ArchitectureOf(config) : null)
                    ?? throw new InvalidDataException(
                        $"{file} names no architecture: give a config.json beside it, an \"architecture\" metadata entry, or ImageModelOptions.Architecture.");
            }

            var family = FamilyNamed(architecture, options);
            var notes = new List<string>();
            ImportedNetwork Import()
            {
                if (imported is null)
                {
                    imported = OnnxImport.Load(file, options.Device);
                }

                if (!taken)
                {
                    notes.AddRange(imported.Notes);
                    taken = true;                                               // the family's network now: the model disposes it
                }

                return imported;
            }

            var checkpoint = new ImageCheckpoint(architecture, config ?? [], path, folder, null, Import, options, notes);
            return Finish(family.Read(checkpoint), checkpoint);
        }
        finally
        {
            if (!taken)
            {
                imported?.Dispose();
            }
        }
    }

    // Checks what the family described and adds the checkpoint's notes.
    private static ImageModel Finish(ImageModel model, ImageCheckpoint checkpoint)
    {
        if (model is null)
        {
            throw new InvalidOperationException($"Image model family '{checkpoint.Architecture}' read {checkpoint.Path} as nothing.");
        }

        string? problem = model.Network is null ? "no network"
            : model.Preprocessor is null ? "no preprocessing"
            : model.Channels <= 0 ? $"{model.Channels} input channels"
            : model.Task == ImageTask.Detection && string.IsNullOrEmpty(model.Decoder) ? "a detector without a decoder name"
            : model.Task == ImageTask.LineRecognition && model.Lines is null ? "a line recognizer without line settings"
            : model.Task == ImageTask.LineRecognition && model.Labels is not { Count: > 1 } ? "a line recognizer without its labels (one per class, the blank's empty)"
            : model.Task == ImageTask.LineRecognition && model.Lines!.Problem(model.Labels!.Count) is { } lines ? lines
            : model.Labels is { Count: 0 } ? "an empty list of labels"
            : !Enum.IsDefined(model.Task) ? $"task {model.Task}"
            : null;
        if (problem is not null)
        {
            model.Network?.Dispose();
            throw new InvalidOperationException($"Image model family '{checkpoint.Architecture}' described {checkpoint.Path} with {problem}.");
        }

        model.Network!.Eval();
        return model with { Notes = [.. checkpoint.Notes, .. model.Notes.Where(n => !checkpoint.Notes.Contains(n))] };
    }

    // The .onnx file a path names: the file itself, or a folder's only .onnx file (model.onnx first) when it has no safetensors.
    private static string? OnnxFile(string path)
    {
        if (File.Exists(path))
        {
            return path.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) ? path : null;
        }

        if (!Directory.Exists(path) || Directory.EnumerateFiles(path, "*.safetensors").Any() || File.Exists(Path.Combine(path, "model.safetensors.index.json")))
        {
            return null;
        }

        string preferred = Path.Combine(path, "model.onnx");
        return File.Exists(preferred) ? preferred : Directory.GetFiles(path, "*.onnx") is [var only] ? only : null;
    }

    private static JsonObject? ReadConfig(string folder)
    {
        string file = Path.Combine(folder, "config.json");
        return File.Exists(file)
            ? JsonNode.Parse(File.ReadAllText(file)) as JsonObject ?? throw new InvalidDataException($"{file} is not a JSON object.")
            : null;
    }

    private static string? ArchitectureOf(JsonObject config) =>
        config["architectures"] is JsonArray { Count: > 0 } names ? (string?)names[0] : (string?)config["architecture"];
}
