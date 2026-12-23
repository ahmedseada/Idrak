// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Datasets;
using Idrak.Models;

// Plan 19, phase A4: models made from scratch on the command line (data tokenizer, data tokens, create, pretrain, resume).
internal abstract partial class DesktopTests : Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CliPretrainGroup =
    [
        ("cli pretrain: create makes a model from a spec file (and create init's), pretrain trains it, Ctrl+C-like stops checkpoint, resume finishes, runs show reads the steps, run answers", CliPretrainRun),
        ("cli pretrain vision: create init --vision, create and pretrain an IdrakVision model, resume, run with an image", CliPretrainVision),
        ("cli pretrain: data tokens writes the reference's token file in the smallest id type that holds the vocabulary (uint16, recorded beside it); --type u8 for 512 ids is refused naming uint16; --type u32 stores 4 bytes an id; an unknown separator is refused", CliPretrainDataTokens),
    ];

    private static void CliPretrainDataTokens(Device device)
    {
        if (!FirstRun(nameof(CliPretrainDataTokens)))
        {
            return;
        }

        string folder = TempFolder("cli-pretrain-data");
        try
        {
            string tokenizer = PretrainData("tokenizer/tokenizer.json");
            string tokens = Path.Combine(folder, "tokens.bin");
            var encoded = TrainCliJson("data", "tokens", PretrainData("corpus.txt"), "--tokenizer", tokenizer, "-o", tokens);
            Check(File.ReadAllBytes(tokens).AsSpan().SequenceEqual(File.ReadAllBytes(PretrainData("tokens.bin"))), $"data tokens writes the reference's token file: {encoded}");
            Check((long)encoded["documents"]! == 96 && File.Exists(tokens + ".json"), "96 documents, and the description beside it");
            // No --type: the smallest id type that holds the vocabulary of 512 (uint16), recorded beside the file for its readers.
            var record = JsonNode.Parse(File.ReadAllText(tokens + ".json"))!;
            Check((string?)encoded["type"] == "uint16" && (string?)record["type"] == "uint16" && (string?)record["format"] == "idrak-tokens/1" && (long)record["tokens"]! == 25422
                  && record["tokenizer"] is not null, $"auto picks uint16 for 512 ids and records it with the tokenizer: {record}");
            var (narrow, _, narrowError) = TrainCli("data", "tokens", PretrainData("corpus.txt"), "--tokenizer", tokenizer, "--type", "u8", "-o", Path.Combine(folder, "u8.bin"));
            Check(narrow == 2 && narrowError.Contains("do not fit uint8", StringComparison.Ordinal) && narrowError.Contains("ask uint16", StringComparison.Ordinal),
                $"--type u8 for 512 ids is refused naming the smallest that holds them: {narrowError}");
            string wide = Path.Combine(folder, "u32.bin");
            TrainCliJson("data", "tokens", PretrainData("corpus.txt"), "--tokenizer", tokenizer, "--type", "u32", "-o", wide);
            Check(new FileInfo(wide).Length == 25422L * 4 && (string?)JsonNode.Parse(File.ReadAllText(wide + ".json"))!["type"] == "uint32", "--type u32 stores the ids in uint32");
            using (var narrowRead = new TokenFileSource(tokens, 16))
            using (var wideRead = new TokenFileSource(wide, 16))
            {
                Check(narrowRead.TokenCount == 25422 && wideRead.TokenCount == 25422
                      && narrowRead.ToDataset().Features.ToArray().AsSpan().SequenceEqual(wideRead.ToDataset().Features.ToArray()), "the uint16 and uint32 files read back the same ids");
            }

            var (code, _, error) = TrainCli("data", "tokens", PretrainData("corpus.txt"), "--tokenizer", tokenizer, "--separator", "<nope>", "-o", tokens);
            Check(code == 2 && error.Contains("no token '<nope>'", StringComparison.Ordinal), $"an unknown separator: {error}");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliPretrainVision(Device device)
    {
        string folder = TempFolder("cli-pretrain-vision");
        try
        {
            string spec = Path.Combine(folder, "spec.json");
            TrainCliJson("create", "init", "--vision", "-o", spec);
            string text = File.ReadAllText(spec);
            Check(text.Contains("IdrakVisionForConditionalGeneration", StringComparison.Ordinal) && text.Contains("\"vision\"", StringComparison.Ordinal), "create init --vision writes a vision part");
            text = text.Replace("\"dim\": 256", "\"dim\": 32").Replace("\"layers\": 4", "\"layers\": 2").Replace("\"ffDim\": 768", "\"ffDim\": 64")
                .Replace("\"maxPositions\": 1024", "\"maxPositions\": 128")
                .Replace("\"tokenizer\": \"tokenizer.json\"", $"\"tokenizer\": {JsonValue.Create(PretrainData("tokenizer/tokenizer.json")).ToJsonString()}")
                .Replace("\"hidden_size\": 192", "\"hidden_size\": 16").Replace("\"intermediate_size\": 768", "\"intermediate_size\": 32")
                .Replace("\"num_hidden_layers\": 4", "\"num_hidden_layers\": 1").Replace("\"num_attention_heads\": 3", "\"num_attention_heads\": 2")
                .Replace("\"image_size\": 224", "\"image_size\": 28").Replace("\"patch_size\": 14", "\"patch_size\": 7");
            File.WriteAllText(spec, text);
            string model = Path.Combine(folder, "model");
            var created = TrainCliJson("create", spec, "-o", model, "--seed", "2");
            Check(File.Exists(Path.Combine(model, "preprocessor_config.json")) && JsonNode.Parse(File.ReadAllText(Path.Combine(model, "config.json")))!["vision_config"] is JsonObject,
                $"a vision-language model made: {created["files"]}");
            string run = Path.Combine(folder, "run");
            var trained = TrainCliJson("pretrain", model, "--data", ScratchData("records.jsonl"), "--trained", "tower,projector", "--sequences", "3",
                "--max-length", "128", "--batch-tokens", "384", "--steps", "2", "--lr", "1e-3", "-o", run, "-d", device.ToString());
            Check((int)trained["steps"]! == 2, $"{trained}");
            var resumed = TrainCliJson("resume", run, "--steps", "1", "-d", device.ToString());
            Check((int)resumed["steps"]! == 3, $"resume: {resumed}");
            var (runCode, answer, runError) = RunIdrakOn(device, null, "run", (string)resumed["checkpoint"]!, "--image", ScratchData("images/image.png"),
                "read the scan", "--max-tokens", "3", "--temperature", "0");
            Check(runCode == 0, $"run with an image: {answer} {runError}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void CliPretrainRun(Device device)
    {
        string folder = TempFolder("cli-pretrain-run");
        try
        {
            // create init's file, made small, then create.
            string spec = Path.Combine(folder, "spec.json");
            TrainCliJson("create", "init", "-o", spec);
            string text = File.ReadAllText(spec).Replace("\"dim\": 256", "\"dim\": 32").Replace("\"layers\": 4", "\"layers\": 2").Replace("\"ffDim\": 768", "\"ffDim\": 64")
                .Replace("\"maxPositions\": 1024", "\"maxPositions\": 64").Replace("\"tokenizer\": \"tokenizer.json\"", $"\"tokenizer\": {JsonValue.Create(PretrainData("tokenizer/tokenizer.json")).ToJsonString()}");
            File.WriteAllText(spec, text);
            string model = Path.Combine(folder, "model");
            var created = TrainCliJson("create", spec, "-o", model, "--seed", "3", "-d", device.ToString());
            Check((long)created["parameters"]! > 0 && (string?)created["architecture"] == "LlamaForCausalLM", $"{created}");
            Check(created["spec"]!["vocabulary"]!.GetValue<int>() == 512 && created["spec"]!["kvHeads"]!.GetValue<int>() == 2 && created["spec"]!["headDim"]!.GetValue<int>() == 8,
                "the vocabulary from the tokenizer, kvHeads from the file, headDim from dim / heads");
            // The made model generates before any training: a failure here is the device's inference on this shape
            // (dim 32, heads 4 of 8, 2 key/value heads, vocabulary 512), not the training.
            var (madeCode, madeAnswer, madeError) = RunIdrakOn(device, null, "run", model, "read the scan", "--max-tokens", "3", "--temperature", "0");
            Check(madeCode == 0, $"run on the made model, before training (inference on {device}): {madeAnswer} {madeError}");

            // A --weight naming a source the run does not have fails before any training, naming it and the run's sources.
            string unused = Path.Combine(folder, "unused");
            var (typoCode, _, typoError) = TrainCli("pretrain", model, "--tokens", PretrainData("tokens.bin"), "--weight", "tokns=3", "--steps", "1", "-o", unused, "-d", device.ToString());
            Check(typoCode == 2 && typoError.Contains("'tokns'", StringComparison.Ordinal) && typoError.Contains("(here: tokens)", StringComparison.Ordinal) && !Directory.Exists(unused),
                $"a misspelt --weight source fails, naming it and the run's sources: {typoCode} {typoError}");
            var (missingCode, _, missingError) = TrainCli("pretrain", model, "--tokens", PretrainData("tokens.bin"), "--weight", "data=2", "--weight", "TOKENS=3", "--steps", "1", "-o", unused, "-d", device.ToString());
            Check(missingCode == 2 && missingError.Contains("'data'", StringComparison.Ordinal) && missingError.Contains("(here: tokens)", StringComparison.Ordinal),
                $"a --weight for a source the run was not given (no --data) fails: {missingCode} {missingError}");

            // pretrain 6 steps, stopped by --timeout's interrupt? A run is stopped after 2 steps with --steps 2 and resumed with --steps 4.
            string run = Path.Combine(folder, "run");
            var first = TrainCliJson("pretrain", model, "--tokens", PretrainData("tokens.bin"), "--steps", "2", "--max-length", "32", "--batch-tokens", "64",
                "--lr", "3e-3", "--warmup", "0", "--schedule", "constant", "-o", run, "-d", device.ToString(), "--log-every", "1");
            Check((int)first["steps"]! == 2 && File.Exists(Path.Combine(run, "run.json")) && File.Exists(Path.Combine(run, "log.jsonl")), $"{first}");
            Check(first["final_loss"] is not null, $"the first run's losses are finite (training on {device}, {first["settings"]}): {File.ReadAllText(Path.Combine(run, "log.jsonl"))}");
            var resumed = TrainCliJson("resume", run, "--steps", "2", "-d", device.ToString());
            Check((int)resumed["steps"]! == 4 && ((string)resumed["checkpoint"]!).EndsWith("checkpoint-4", StringComparison.Ordinal), $"resume: {resumed}");
            Check(resumed["final_loss"] is not null, $"the resumed run's losses are finite (training on {device} from the saved moments, {resumed["settings"]}): {File.ReadAllText(Path.Combine(run, "log.jsonl"))}");
            var (firstCode, firstAnswer, firstError) = RunIdrakOn(device, null, "run", (string)first["checkpoint"]!, "read the scan", "--max-tokens", "3", "--temperature", "0");
            Check(firstCode == 0, $"run on the first run's checkpoint (2 steps, losses finite: the update or the save on {device} made the weights not finite): {firstAnswer} {firstError}");
            var again = TrainCliJson("resume", run, "-d", device.ToString());
            Check((int)again["steps"]! == 4 && ((string?)again["checkpoint"])?.EndsWith("checkpoint-4", StringComparison.Ordinal) == true,
                $"resuming a finished run trains nothing and names its last checkpoint: {again}");
            var shown = TrainCliJson("runs", "show", run);
            Check((int)shown["epochs"]! == 4, $"runs show reads the 4 steps: {shown["epochs"]}");
            var (code, output, _) = TrainCli("runs", "show", run);
            Check(code == 0 && output.Contains("Steps", StringComparison.Ordinal), output);
            Check(output.Contains("step 1", StringComparison.Ordinal) && !output.Contains("epoch 1", StringComparison.Ordinal), $"the chart counts steps, not epochs: {output}");
            var (runCode, answer, runError) = RunIdrakOn(device, null, "run", (string)resumed["checkpoint"]!, "read the scan", "--max-tokens", "3", "--temperature", "0");
            Check(runCode == 0, $"run on the resumed run's checkpoint (4 steps; the first run's ran: the resumed steps on {device} made the weights not finite): {answer} {runError}");

            // A config with two stages.
            string config = Path.Combine(folder, "pretrain.json");
            TrainCliJson("pretrain", "init", "-o", config);
            var json = JsonNode.Parse(File.ReadAllText(config), documentOptions: new System.Text.Json.JsonDocumentOptions { CommentHandling = System.Text.Json.JsonCommentHandling.Skip })!.AsObject();
            foreach (var stage in json["stages"]!.AsArray())
            {
                stage!["steps"] = 1;
                foreach (var source in stage["sources"]!.AsArray())
                {
                    source!["paths"] = new JsonArray(PretrainData("tokens.bin"));
                    source["kind"] = "tokens";
                }
            }

            json["max_length"] = 32;
            json["batch_tokens"] = 64;
            File.WriteAllText(config, json.ToJsonString());
            var staged = TrainCliJson("pretrain", model, "-C", config, "-o", Path.Combine(folder, "staged"), "-d", device.ToString());
            Check((int)staged["steps"]! == 2, $"two stages of one step: {staged}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
