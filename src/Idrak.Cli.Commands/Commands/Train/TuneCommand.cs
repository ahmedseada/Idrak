// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Cli.Commands.Cluster;
using Idrak.Cli.Shared;
using Idrak.Text.Abstractions;

namespace Idrak.Cli.Commands.Train;

/// <summary>
/// <c>idrak tune</c>: the fine-tuning tool (<see cref="TuneTool"/>) as a command, with idrak's model arguments (aliases,
/// <c>-w</c>/<c>--weights</c>, <c>-k</c>/<c>--kv</c>), <c>-b</c>/<c>--base</c> for the model, and settings from a
/// tune.json given with <c>--config</c> (written by <c>idrak tune init</c>; the command line wins).
/// </summary>
internal sealed class TuneCommand : Command
{
    // Keys of a tune.json that are not tune options: the config file's own, the format, and the command, model and data.
    private static readonly string[] OwnKeys = ["device", "cache", "plugins", "aliases", "token", "hf_token", "profiles", "format", "command", "model", "data", "base", "weights"];

    /// <summary>
    /// The "format" of a tune.json (written by <c>idrak tune init</c> and <c>idrak suggest --base</c>, optional when
    /// read). It names the kind of file, as idrak-train/1, idrak-prep/1 and idrak-network/1 do, not a tool, so it stayed
    /// when the separate fine-tuning tool was folded into idrak.
    /// </summary>
    public const string Format = "idrak-tune/1";

    public override string Name => "tune";

    public override string Summary => "Fine-tune language models (LoRA, QLoRA, DoRA, DPO/ORPO/SimPO); evaluate, chat, export, download, info";

    public override string Usage => "COMMAND MODEL [DATA...] [options]\n\n"
        + TuneTool.Usage + "\n" + """

        Options:
          -b, --base MODEL     the model as an option (then every argument after the command is data)
              --data FILE      data as an option (repeatable); with no command given, train
          -w, --weights F      base weights, kept frozen: int8, int4 or bf16 (as --int8, --int4, --bf16); int4/int8
                               is QLoRA-style (the library's int4 or int8, not NF4 with double quantization)
          -k, --kv F           the KV cache format (chat, evaluate)
          -o, --out DIR        where train writes the adapter, export the merged model, evaluate the answers
          -s, --system TEXT    a system message for conversations without one
          -C, --config FILE    a tune.json (idrak tune init writes one): its keys are these options without the dashes,
                               plus "command", "model" and "data" (image_transform, feature_cache and the like may be
                               written with underscores; "format" may name the data's format; "vision" may be an object
                               of the family's options); options on the command line win
          and the options of each command above (Data, Training, Evaluate, Chat, Model). MODEL may be an alias from the
          config (its weights and KV format apply unless given); --json prints one JSON document at the end with the
          command's output lines.
              --cluster FILE   train as one rank of a real cluster of the topology file (idrak cluster init writes one): its
                               device count is the world size, and this host's node (--node) gives the rank; on a node of
                               several workers IDRAK_RANK names this process's (--rank stays the adapter's rank)
              --node NAME      this machine's node of the file (the node named after this host; IDRAK_CLUSTER_NODE)
              --coordinator H:P  where rank 0 listens (the file's first node's address; IDRAK_COORDINATOR)
              --world-size N   the ranks of a cluster without a file, with --coordinator and IDRAK_RANK (IDRAK_WORLD_SIZE)

        Examples:
          idrak tune init -b Qwen/Qwen3-0.6B --data chats.jsonl && idrak tune --config tune.json
          idrak tune train Qwen/Qwen3-0.6B chats.jsonl -o adapters/chat -w int4 --epochs 2
          idrak tune train -b qwen prefs.jsonl --loss dpo -o adapters/dpo -d cuda:0
          idrak tune evaluate adapters/chat held-out.jsonl --adapter adapters/chat
          idrak tune export adapters/chat -o merged
          idrak tune -P plugins/MyVision.dll -b owner/vlm --data train.json --eval val.json --images images.zip
              --train-projector --metric cer --metric-every 100 -w int4 -o adapters/ocr
          idrak tune evaluate owner/vlm val.json --images images.zip --adapter adapters/ocr --metric cer -P plugins/MyVision.dll
          idrak tune train -b qwen chats.jsonl -o adapters/chat --rank 16 --cluster lan.json
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } =
        [.. TuneTool.ValueOptions.Where(o => o is not ("--device" or "--seed")), "--weights", "--base", "--data", .. ClusterJoin.Options];      // --device and --seed are common options

    public override IReadOnlyCollection<string> Flags => TuneTool.Flags;

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string>
    {
        ["-o"] = "--out", ["-b"] = "--base", ["-w"] = "--weights", ["-k"] = "--kv", ["-s"] = "--system",
    };

    public override int Run(CommandContext context)
    {
        using var cluster = ClusterJoin.Join(context, ownsRank: true);    // --cluster FILE: one rank of a real cluster; --rank is the adapter's
        var settings = ReadSettings(context);
        var positional = context.Positional.ToList();
        string? command = positional.Count > 0 && TuneTool.Commands.Contains(positional[0]) ? positional[0] : null;
        if (command is not null)
        {
            positional.RemoveAt(0);
        }

        command ??= Text(settings, "command")
            ?? (context.Options("--data").Count > 0 ? "train" : null)                // idrak tune -b MODEL --data FILE ... trains
            ?? throw new UsageException($"Give a command: {string.Join(", ", TuneTool.Commands)} (or --config tune.json from idrak tune init).");
        if (!TuneTool.Commands.Contains(command))
        {
            throw new UsageException($"Unknown tune command '{command}': use {string.Join(", ", TuneTool.Commands)}.");
        }

        // The model: --base, else the first argument, else the tune.json's; the data: the other arguments, else the tune.json's.
        string? model = context.Option("--base") ?? Text(settings, "base");
        if (context.Option("--base") is null && positional.Count > 0)
        {
            model = positional[0];
            positional.RemoveAt(0);
        }

        model ??= Text(settings, "model");
        var data = positional.Count > 0 || context.Options("--data").Count > 0 ? [.. positional, .. context.Options("--data")] : List(settings, "data");
        if (model is null)
        {
            throw new UsageException(command == "download" ? "download needs one or more model ids." : $"{command} needs a model (MODEL or -b, --base MODEL).");
        }

        var choice = ModelChoices.Choose(context, model);
        var args = new List<string> { command, choice.Model };
        args.AddRange(command == "download" ? data.Select(id => ModelChoices.Choose(context, id).Model) : data);

        // Options: the command line's, else the tune.json's.
        string? weights = context.Option("--weights") ?? choice.Weights ?? Text(settings, "weights");
        if (weights is not null)
        {
            args.AddRange(TuneArguments.Weights(weights));
        }

        if ((context.Option("--device") ?? context.Config.Get("device")) is { } device)
        {
            args.AddRange(["--device", device]);
        }

        foreach (string option in ValueOptions.Where(o => o is not ("--weights" or "--base" or "--data") && !ClusterJoin.Options.Contains(o)).Append("--seed"))
        {
            var values = option == "--kv" && choice.Kv is { } kv ? [kv] : context.Options(option);
            if (values.Count == 0 && Text(settings, option[2..]) is { } fromFile)
            {
                values = [fromFile];
            }

            foreach (string value in values)
            {
                args.AddRange([option, value]);
            }
        }

        foreach (string flag in Flags)
        {
            if (context.Flag(flag) || settings?[flag[2..]] is JsonValue v && v.TryGetValue(out bool on) && on)
            {
                args.Add(flag);
            }
        }

        // The tool itself: its output to idrak's writers (captured for --json, dropped with --quiet).
        var captured = context.Json ? new StringWriter() : null;
        var output = captured ?? (context.Quiet ? TextWriter.Null : context.Output);
        var console = ToolHost.Console(context, output);
        var tool = new TuneTool(console) { Verbose = context.Verbose, FeatureFolder = Path.Combine(context.CacheFolder, "features") };
        try
        {
            if (!tool.Parse(args))
            {
                context.Output.Write(Help.For(this));                       // help among the arguments
                return ExitCodes.Ok;
            }
        }
        catch (Exception e) when (e is ArgumentException or FormatException)
        {
            throw new UsageException(e.Message);
        }

        if (tool.Problem() is { } problem)
        {
            throw new UsageException(problem);
        }

        context.Detail($"tune {string.Join(' ', args)}");
        int code = tool.Execute();
        if (captured is not null)
        {
            context.WriteJson(new JsonObject
            {
                ["command"] = command,
                ["model"] = choice.Model,
                ["data"] = new JsonArray([.. data.Select(d => (JsonNode)d)]),
                ["out"] = tool.Output,
                ["device"] = tool.Device.ToString(),
                ["exitCode"] = code,
                ["output"] = new JsonArray([.. captured.ToString().Split('\n').Select(l => l.TrimEnd('\r')).Where(l => l.Length > 0).Select(l => (JsonNode)l)]),
            });
        }

        return code;
    }

    // The tune.json given with --config (only when given: the default config file holds no tune settings).
    private JsonObject? ReadSettings(CommandContext context)
    {
        if (context.Option("--config") is not { } path)
        {
            return null;
        }

        var json = JsonNode.Parse(File.ReadAllText(path), documentOptions: CliConfig.ReadOptions) as JsonObject
            ?? throw new UsageException($"{path} is not a JSON object.");
        // "format": the file's own (idrak-tune/1), or the data's (auto, messages, sharegpt: as --data-format).
        if (json["format"] is { } format && (format.GetValueKind() != JsonValueKind.String || (string?)format != Format))
        {
            string? name = format.GetValueKind() == JsonValueKind.String ? (string?)format : null;
            if (name is null || !name.Equals("auto", StringComparison.OrdinalIgnoreCase) && TuningDataFormats.Find(name) is null
                || json.ContainsKey("data-format") || json.ContainsKey("data_format"))
            {
                throw new UsageException($"{path}: format {format.ToJsonString()} is not a tune.json ({Format}) nor a data format (auto, {string.Join(", ", TuningDataFormats.Names)}).");
            }

            json.Remove("format");
            json["data-format"] = name;
        }

        // Keys written with underscores (image_transform, feature_cache) are the options' names; "vision" may be an object
        // of the family's options.
        var known = ValueOptions.Append("--seed").Concat(Flags).Select(o => o[2..]).ToHashSet(StringComparer.Ordinal);
        foreach (string key in json.Select(p => p.Key).ToList())
        {
            if (!known.Contains(key) && !OwnKeys.Contains(key) && known.Contains(key.Replace('_', '-')) && !json.ContainsKey(key.Replace('_', '-')))
            {
                var value = json[key];
                json.Remove(key);
                json[key.Replace('_', '-')] = value;
            }
        }

        if (json["vision"] is JsonObject options)
        {
            json["vision"] = string.Join(",", options.Select(p => $"{p.Key}={(p.Value is JsonValue v && v.TryGetValue(out string? s) ? s : p.Value?.ToJsonString())}"));
        }

        foreach (var (key, _) in json)
        {
            if (!known.Contains(key) && !OwnKeys.Contains(key))
            {
                throw new UsageException($"{path}: unknown key '{key}'. The keys are idrak tune's options without the dashes (idrak help tune), and command, model and data.");
            }
        }

        return json;
    }

    private static string? Text(JsonObject? settings, string key) => settings?[key] switch
    {
        null => null,
        JsonValue v when v.TryGetValue(out string? s) => s,
        JsonValue v when v.GetValueKind() == JsonValueKind.Number => v.ToJsonString(),
        JsonArray a => string.Join(',', a.Select(n => n?.ToString())),
        var other => throw new UsageException($"tune.json: \"{key}\" should be a text or a number, not {other.ToJsonString()}."),
    };

    private static List<string> List(JsonObject? settings, string key) => settings?[key] switch
    {
        null => [],
        JsonArray a => [.. a.Select(n => n?.ToString()).OfType<string>()],
        var other => [Text(settings, key)!],
    };
}

/// <summary><c>idrak tune init</c>: writes a commented tune.json for a model and data, with the library's defaults.</summary>
internal sealed class TuneInitCommand : Command
{
    public override string Name => "tune init";

    public override string Summary => "Write a commented tune.json (model, data, adapter and training settings) for idrak tune --config";

    public override string Usage => """
        [-b MODEL] [--data FILE]... [-o tune.json] [--loss sft|dpo|orpo|simpo] [-w int8|int4|bf16] [-f]

        Options:
          -b, --base MODEL       the model to tune (a Hugging Face id, a folder, a .gguf file or an alias)
              --data FILE        the data (repeatable): files, folders, hf:... specs or a recipe .json
          -o, --out FILE         where to write the settings (default tune.json)
              --adapter-out DIR  where idrak tune writes the adapter (default adapters/<model name>)
              --loss NAME        sft (default), or dpo, orpo, simpo for preference rows
          -w, --weights F        base weights, kept frozen: int8, int4 (QLoRA-style, not NF4) or bf16
          -f, --force           overwrite an existing file

        The values are the library's defaults (rank, alpha, learning rate, lengths); the device given with -d is written
        too. Sizing them to the data and the device's memory is what idrak suggest does, when it is available. With a
        plug-in that registers a vision family (-P), the example tunes on images: train.json and val.json as LlamaFactory
        writes them, the image settings (images, image-transform, vision, train-projector, feature-cache) and a score of
        generated answers (metric cer), with the plug-in kept in "plugins".

        Examples:
          idrak tune init -b Qwen/Qwen3-0.6B --data chats.jsonl
          idrak tune init -b qwen --data prefs.jsonl --loss dpo -w int4 -o dpo.json && idrak tune --config dpo.json
          idrak tune init -P plugins/MyVision.dll -b owner/vlm -w int4 -o ocr.json && idrak tune --config ocr.json
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } = ["--base", "--data", "--out", "--adapter-out", "--loss", "--weights"];

    public override IReadOnlyCollection<string> Flags { get; } = ["--force"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string>
    {
        ["-b"] = "--base", ["-o"] = "--out", ["-w"] = "--weights", ["-f"] = "--force",
    };

    protected override OutputKind Out => OutputKind.File;

    public override int Run(CommandContext context)
    {
        if (context.Positional.Count > 0)
        {
            throw new UsageException($"tune init takes no arguments ('{context.Positional[0]}'); give the model with -b and the data with --data.");
        }

        string path = context.Option("--out") ?? "tune.json";
        if (File.Exists(path) && !context.Flag("--force"))
        {
            context.Error($"{path} exists; give -f, --force to overwrite it, or -o FILE for another name.");
            return ExitCodes.Failed;
        }

        string loss = (context.Option("--loss") ?? "sft").ToLowerInvariant();
        if (loss is not ("sft" or "dpo" or "orpo" or "simpo"))
        {
            throw new UsageException($"--loss {loss}: use sft, dpo, orpo or simpo.");
        }

        string? weights = ModelChoices.CheckWeights(context.Option("--weights"), "--weights");

        string model = context.Option("--base") ?? "owner/model";

        // A plug-in given with -P that registers a vision family: the example tunes on images (LlamaFactory's ShareGPT
        // train.json and val.json), and the plug-in is kept so idrak tune --config loads it again.
        var plugins = context.Options("--plugin").Select(Path.GetFullPath).ToList();
        var families = plugins.Count > 0 ? Idrak.Models.Abstractions.VisionFamilies.Names.Order(StringComparer.Ordinal).ToList() : [];
        bool images = families.Count > 0 && loss == "sft";
        var data = context.Options("--data").Count > 0 ? context.Options("--data") : [images ? "train.json" : loss == "sft" ? "chats.jsonl" : "preferences.jsonl"];
        string name = Path.GetFileName(Path.TrimEndingDirectorySeparator(model.Replace(':', '-'))).ToLowerInvariant();
        string adapters = context.Option("--adapter-out") ?? $"adapters/{(name.Length > 0 ? name : "model")}";
        string? device = context.Option("--device") ?? context.Config.Get("device");
        var defaults = new Idrak.Text.FineTuningOptions();
        string Json(string text) => JsonValue.Create(text).ToJsonString(CommandContext.JsonOutput);
        string Number(double value) => value.ToString("R", CultureInfo.InvariantCulture);
        string evaluation = images
            ? $$"""
              // The evaluation data: its loss while training, and answers generated on it and scored.
              "eval": "val.json",
              // Images (the vision family {{string.Join(", ", families)}}, from the plug-in below): conversations as messages or
              // ShareGPT (an "images" list and <image> placeholders); the format told from the first record, or named.
              "plugins": [{{string.Join(", ", plugins.Select(Json))}}],
              "data-format": "auto",
              // Where relative image paths are found: a folder or a .zip read in place (left out: the data file's folder).
              // "images": "images.zip",
              // Image transforms run on every image first, as run's --image-transform (for example max_width=1024,contrast=1.5).
              // "image-transform": "max_width=1024",
              // The vision family's own options, KEY=VALUE separated by commas (as run's --vision-option).
              // "vision": "KEY=VALUE",
              // Train the projector beside the adapters (saved with them); the vision tower stays frozen.
              "train-projector": false,
              // Where the frozen tower's output is kept between steps and epochs: memory, or disk (under the cache folder).
              "feature-cache": "memory",
              // Answers generated on the evaluation data and scored: cer or wer, every N steps (0: each epoch), on the first K (0: all).
              "metric": "cer",
              "metric-every": 0,
              "metric-samples": 16,
            """
            : """
              // A fraction of the data held out to report the evaluation loss while training.
              "eval-fraction": 0.02,
            """;
        string text = $$"""
            // idrak tune settings, written by idrak tune init. Run them with: idrak tune --config {{path}}
            // Options on the command line win over these. The keys are idrak tune's options without the dashes
            // (idrak help tune lists every one), plus "command", "model" and "data".
            {
              "format": "{{TuneCommand.Format}}",
              // What to do: train, evaluate, chat, export, download or info.
              "command": "train",
              // The base model: a Hugging Face id, a model folder, a .gguf file or an alias.
              "model": {{Json(model)}},
              // The data: files, folders, hf:, github:, kaggle:, zenodo: specs or URLs, or a recipe .json with "sources".
              "data": [{{string.Join(", ", data.Select(Json))}}],
              // Where the adapter (PEFT format) and idrak-tuning.json are written.
              "out": {{Json(adapters)}},
              // The device: cpu, cuda:0, vulkan:0, hip:0 (left out: the best GPU found, else the CPU).
              {{(device is null ? "// \"device\": \"cuda:0\"," : $"\"device\": {Json(device)},")}}
              // Base weights, kept frozen: int8, int4 (QLoRA-style, not NF4) or bf16 (left out: float32).
              {{(weights is null ? "// \"weights\": \"int4\"," : $"\"weights\": {Json(weights)},")}}
              // The loss: sft (conversations and texts), or dpo, orpo, simpo (rows with prompt, chosen and rejected).
              "loss": {{Json(loss)}},
              // The adapters: lora or dora, their rank and alpha (the update is scaled by alpha / rank), and the layers they go on.
              "adapter-type": "lora",
              "rank": {{defaults.Rank}},
              "alpha": {{Number(defaults.Alpha)}},
              "targets": {{Json(string.Join(',', defaults.Targets ?? Idrak.Abstraction.Formats.NetworkParts.Decoder.AdapterTargets))}},
              // Optimization: learning rate, epochs, optimizer (adamw, adam, adamw8bit, sgd), schedule (cosine, linear,
              // constant, wsd) and the warm-up as a fraction of the steps.
              "lr": {{Number(defaults.LearningRate)}},
              "epochs": {{defaults.Epochs}},
              "optimizer": "adamw",
              "schedule": "cosine",
              "warmup": {{Number(defaults.WarmupFraction)}},
              // Sequences: the longest kept (tokens) and the tokens in a batch.
              "max-length": {{defaults.MaxLength}},
              "batch-tokens": {{defaults.BatchTokens}},
            {{evaluation}}
              "seed": 0
            }

            """;
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        File.WriteAllText(path, text);
        context.Write($"Wrote {path} ({(loss == "sft" ? "supervised fine-tuning" : loss)} of {model} on {string.Join(", ", data)}{(images ? ", with images" : "")})");
        if (model == "owner/model")
        {
            context.Write("Set \"model\" in it (or give -b MODEL next time).");
        }

        context.Write($"Next      idrak tune --config {path}");
        context.WriteJson(new JsonObject
        {
            ["path"] = Path.GetFullPath(path),
            ["model"] = model,
            ["data"] = new JsonArray([.. data.Select(d => (JsonNode)d)]),
            ["out"] = adapters,
            ["loss"] = loss,
            ["images"] = images,
        });
        return ExitCodes.Ok;
    }
}

/// <summary>
/// The arguments of idrak tune's train that the commands running a fine-tuning session of their own (idrak distill,
/// idrak reinforce) build from their options and hand to <see cref="TuneTool"/>, which parses them as tune does: the
/// model, the data, the output, the base weights, the device, the seed and the session's options.
/// </summary>
internal static class TuneArguments
{
    /// <summary>
    /// The tool's arguments for the base weights <paramref name="weights"/> names: a packed format, any element type or
    /// rules by role (<see cref="ModelChoices.CheckWeights"/>), kept frozen under the adapters; none for float32. The library's own
    /// three have flags of their own; a plug-in's version of one is a format of its name like any other.
    /// </summary>
    public static IEnumerable<string> Weights(string weights, string who = "") => weights.ToLowerInvariant() switch
    {
        "int8" when BuiltIn(weights) == PackedFormat.Int8 => ["--int8"],
        "int4" when BuiltIn(weights) == PackedFormat.Int4 => ["--int4"],
        "bf16" or "bfloat16" when BuiltIn(weights) == PackedFormat.BFloat16 => ["--bf16"],
        _ => ["--weights", ModelChoices.CheckWeights(weights, "--weights" + who)!],
    };

    private static PackedFormat? BuiltIn(string weights) => PackedWeightFormats.Find(weights) is { } format ? PackedWeightFormats.BuiltInOf(format) : null;

    /// <summary>"train", the model, the data and --out, then the base weights (-w, or the alias's), the device and the seed when given.</summary>
    /// <param name="context">The command's options.</param>
    /// <param name="choice">The model as chosen (an alias's weights apply unless -w is given).</param>
    /// <param name="data">The data after the model.</param>
    /// <param name="output">The adapter's folder.</param>
    /// <param name="who">What loads the weights, for the message of a format that is not one ("the student").</param>
    public static List<string> Train(CommandContext context, ModelChoices.ModelChoice choice, IEnumerable<string> data, string output, string who)
    {
        List<string> args = ["train", choice.Model, .. data, "--out", output];
        if ((context.Option("--weights") ?? choice.Weights) is { } weights)
        {
            args.AddRange(Weights(weights, $" ({who})"));
        }

        if ((context.Option("--device") ?? context.Config.Get("device")) is { } device)
        {
            args.AddRange(["--device", device]);
        }

        if (context.Option("--seed") is { } seed)
        {
            args.AddRange(["--seed", seed]);
        }

        return args;
    }

    /// <summary>Adds every value given of <paramref name="values"/> (under tune's name: <paramref name="renamed"/>'s, else its own) and every flag given of <paramref name="flags"/>.</summary>
    public static void Pass(CommandContext context, List<string> args, IEnumerable<string> values, IEnumerable<string> flags, IReadOnlyDictionary<string, string>? renamed = null)
    {
        foreach (string option in values)
        {
            foreach (string value in context.Options(option))
            {
                args.AddRange([renamed?.GetValueOrDefault(option, option) ?? option, value]);
            }
        }

        args.AddRange(flags.Where(context.Flag));
    }
}
