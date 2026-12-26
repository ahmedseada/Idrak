// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Generation;

namespace Idrak.Cli.Commands.Run;

/// <summary><c>idrak run MODEL "prompt"</c> (<c>r</c>): one answer, streamed to the output, then exit.</summary>
internal sealed class RunCommand : Command
{
    public override string Name => "run";

    public override IReadOnlyCollection<string> Aliases => ["r"];

    public override string Summary => "One answer to a prompt (argument, --input file or piped), then exit";

    public override string Usage => """
        MODEL ["prompt"] [options]

        The prompt is the arguments after MODEL, followed by the text of the --input files in their order. Piped standard
        input is the prompt when neither is given; with them it is read only where -i - stands, so
        `cat notes.txt | idrak run MODEL "Summarize" -i -` asks about the notes. The answer streams to the output; --json
        prints one document with the text, the token counts and the speed instead; -v adds the figures on the error output, with where the
        device's memory went (weights by part, image encoder, KV cache, activations at the peak; with --json, a "memory" object)
        and what crossed the bus a token (offloaded weights staged or read in place, activations between the GPU's layers
        and the CPU's when the model is split; with --json, a "bus" object).
        --image gives a vision-language model (Gemma 3 4B and larger) images, before the prompt's text; --audio gives an
        audio-language model sounds, after the images.
        An encoder-decoder (a folder whose architecture is an encoder-decoder family) answers its source text
        directly, without a chat template: the generation settings sample its answer (--temperature 0: greedy), or
        --beams N searches N beams; images, sounds, --system, --tools, --mcp and --schema are for chat models.

        Options:
          -i, --input FILE       read (more of) the prompt from FILE (repeatable); - reads piped standard input there
                                 (once, at the first -; a file named - is ./-)
          -o, --out FILE         also write the answer (with --json, the JSON document) to FILE as UTF-8 without a BOM,
                                 whatever the console's code page (Arabic stays readable when a shell would garble it)
              --image FILE       an image for the model to read (PNG, JPEG, BMP, PPM/PGM; repeatable), turned upright
                                 by its EXIF orientation
              --grayscale        turn the images grey first (some OCR fine-tunes ask for it; an alias can keep it);
                                 the same as the grayscale image transform first
              --audio FILE       a sound for an audio-language model to hear (WAV, FLAC, MP3, ...: its family decodes
                                 it; repeatable)
        """ + "\n" + ModelChoices.ImageTransformHelp + "\n" + ModelChoices.VisionOptionHelp + "\n" + """
          -k, --kv FORMAT        KV cache format
              --context N        context window in tokens (default 4096, at most the model's)
              --adapter DIR      merge a LoRA adapter into the weights as they are read; one tuned on images
                                 (idrak tune) brings its trained projector and image preparation too
        """ + "\n" + ModelChoices.WeightsHelp + "\n" + ModelChoices.DeviceLayersHelp + "\n" + """
              --schema FILE     ask for JSON matching this JSON schema and check the answer (exit 1 when it is not)
              --mcp SERVER       let the model call an MCP server's tools (an http(s) URL or a command; repeatable)
              --mcp-token TOKEN  the bearer token sent to http(s) MCP servers (idrak mcp serve --transport http prints it)
        """ + "\n" + GenerationSettings.Help + Seq2SeqRun.Help + """

        Examples:
          idrak run Qwen/Qwen3-0.6B "Why is the sky blue?"
          cat notes.txt | idrak r qwen "Summarize in three bullets" -i -
          idrak run ./model.gguf -i question.txt --temperature 0 --json
          idrak run qwen "Extract the name and age: Sara is 31." --schema person.json
          idrak run google/gemma-3-4b-it --image scan.jpg --grayscale "Extract the text of this page." -j -o page.json
          idrak run ocr --image scan.jpg --image-transform grayscale,max_width=1024,contrast=1.5 -j
          idrak run ./encoder-decoder "translate English to German: The house is wonderful." --beams 4

        Gap: the library has no JSON-schema constrained sampling yet (a logits processor; plans/done/plug-in.md gap 13), so
        --schema gives the schema to the model as an instruction and checks the answer afterwards (it is JSON, has the
        required properties and their types) instead of guaranteeing it while generating.
        """;

    public override IReadOnlyCollection<string> ValueOptions => [.. ModelChoices.ValueOptions, ModelChoices.WeightsOption, ModelChoices.DeviceLayersOption, ModelChoices.MoeExpertsOption, .. GenerationSettings.ValueOptions, "--input", "--schema", "--mcp", "--mcp-token", "--image", "--audio", ModelChoices.ImageTransformOption, "--out", ModelChoices.VisionOption,
        Seq2SeqRun.BeamsOption, Seq2SeqRun.LengthPenaltyOption];

    public override IReadOnlyCollection<string> Flags => [.. GenerationSettings.Flags, "--grayscale"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = ShortFormTable.From(ModelChoices.ShortForms.Concat(GenerationSettings.ShortForms).Append(KeyValuePair.Create("-w", ModelChoices.WeightsOption)).Append(KeyValuePair.Create("-i", "--input")).Append(KeyValuePair.Create("-o", "--out")));

    public override int Run(CommandContext context)
    {
        string name = context.Argument(0, "MODEL (a Hugging Face id, a folder, a .gguf file or an alias)");
        string prompt = PromptInput.Read(context, 1);
        string? outFile = context.Option("--out");
        var images = ImageInputs.Read(context.Options("--image"));
        var sounds = AudioInputs.Read(context.Options("--audio"));
        var settings = GenerationSettings.From(context);

        // An encoder-decoder answers its source text (its family the one stating its name); anything else is a chat model.
        var choice = ModelChoices.Choose(context, name);
        string folder = ModelChoices.Resolve(context, choice.Model);
        if (Seq2SeqRun.Architecture(context, folder) is { } architecture)
        {
            return Seq2SeqRun.Run(context, choice, folder, architecture, prompt, settings, outFile);
        }

        if (Seq2SeqRun.Beams(context).Beams > 1)
        {
            throw new UsageException($"{Seq2SeqRun.BeamsOption}: {choice.Model} is a decoder; beam search is for encoder-decoder models; a decoder samples its answer.");
        }

        JsonObject? schema = null;
        if (context.Option("--schema") is { } schemaPath)
        {
            schema = StructuredOutput.Read(schemaPath);
            settings.System = StructuredOutput.Instruction(settings.System, schema);
            context.Detail("--schema: the schema is an instruction and the answer is checked afterwards (no constrained sampling in the library yet)");
        }

        using var loaded = LoadedChat.Load(context, name, settings, choice);
        if (images.Count > 0)
        {
            loaded.RequireImages("--image");
        }

        if (sounds.Count > 0)
        {
            loaded.RequireAudio("--audio");
        }

        var messages = new List<ChatMessage>();
        if (settings.System is { Length: > 0 } system)
        {
            messages.Add(new ChatMessage("system", system));
        }

        messages.Add(images.Count + sounds.Count == 0 ? new ChatMessage("user", prompt) : new ChatMessage("user", [.. images, .. sounds, new ChatText(prompt)]));
        var responder = new ChatResponder(loaded.Chat, loaded.Registry)
        {
            Stream = context.Json ? null : context.Output,
            ThinkingStream = context.Verbose && !context.Json ? context.ErrorOutput : null,
        };
        using var interrupt = new Interrupt(context);           // the first Ctrl+C (or --timeout) stops after the current token
        if (context.Verbose)
        {
            ComputeResources.ResetPeakMemoryUsage(loaded.Model.Device);  // -v: the peak of answering (the breakdown's activations), not of loading
        }

        var trafficBefore = Idrak.Abstraction.Devices.OffloadTraffic.Read();   // what crosses the bus while answering (plan 37, W0)
        var expertsBefore = Idrak.Layers.ExpertTraffic.Read();                  // what the experts placed apart did (plan 37, R1)
        var mappedBefore = Idrak.Abstraction.Devices.MappedWeights.Read();       // weights read in place: their copies out, the host tier
        ChatAnswer answer;
        try
        {
            answer = responder.Answer(messages, settings, loaded.Context, interrupt.Token);
        }
        catch (OperationCanceledException)
        {
            context.Error(interrupt.TimedOut ? $"stopped: --timeout {Units.Duration(context.Timeout!.Value)} ran out" : "stopped");
            return ExitCodes.Failed;
        }

        var traffic = Idrak.Abstraction.Devices.OffloadTraffic.Read().Since(trafficBefore);
        var expertTraffic = Idrak.Layers.ExpertTraffic.Read().Since(expertsBefore);
        var memory = context.Verbose ? loaded.Memory() : default;
        if (context.Verbose && !context.Json)
        {
            context.ErrorOutput.WriteLine(answer.Summary(loaded.Context));
            if (!traffic.IsEmpty)
            {
                context.ErrorOutput.WriteLine(traffic.Describe(answer.GeneratedTokens));
            }

            if (!expertTraffic.IsEmpty)
            {
                context.ErrorOutput.WriteLine(expertTraffic.Describe(answer.GeneratedTokens));
                context.ErrorOutput.WriteLine(Idrak.Abstraction.Devices.MappedWeights.Read().Since(mappedBefore).ToString());
            }

            foreach (string line in LoadedChat.MemoryLines(memory.Parts, memory.Usage))
            {
                context.ErrorOutput.WriteLine(line);
            }
        }

        // All of the answer went to thinking: a plain run would print nothing, so it says why (--json has done_reason and thinking).
        if (!context.Json && answer.CutOffWhileThinking() is { } cutOff)
        {
            context.Error(cutOff);
        }

        var json = new JsonObject
        {
            ["model"] = loaded.Choice.Model,
            ["device"] = context.Device.ToString(),
            ["text"] = answer.Message.Content,
        };
        if (images.Count > 0)
        {
            json["images"] = new JsonArray([.. context.Options("--image").Select(p => (JsonNode)p)]);
            json["grayscale"] = loaded.Choice.Grayscale;
            json["image_transforms"] = loaded.Choice.Transforms.ToString();
            if (loaded.Choice.VisionOptions is { Count: > 0 } visionOptions)
            {
                json["vision_options"] = visionOptions.ToJson();
            }
        }

        if (sounds.Count > 0)
        {
            json["audios"] = new JsonArray([.. context.Options("--audio").Select(p => (JsonNode)p)]);
        }

        if (answer.Message.Thinking is { } thinking)
        {
            json["thinking"] = thinking;
        }

        if (answer.Message.ToolCalls is { Count: > 0 } calls)
        {
            json["requested_tool_calls"] = new JsonArray([.. calls.Select(c => (JsonNode)new JsonObject { ["name"] = c.Name, ["arguments"] = c.Arguments.DeepClone() })]);
        }

        foreach (var (key, value) in answer.Figures())
        {
            json[key] = value?.DeepClone();
        }

        if (context.Verbose)
        {
            json["memory"] = LoadedChat.MemoryJson(memory.Parts, memory.Usage);
        }

        if (context.Verbose || !traffic.IsEmpty)
        {
            json["bus"] = traffic.ToJson(answer.GeneratedTokens);                  // weights staged, read in place, activations crossing
        }

        if (schema is not null)
        {
            var (value, problem) = StructuredOutput.Check(answer.Message.Content, schema);
            json["json"] = value?.DeepClone();
            json["schema_valid"] = problem is null;
            if (problem is not null)
            {
                json["schema_error"] = problem;
                context.Error($"The answer does not match the schema: {problem}");
            }

            context.WriteJson(json);
            WriteOut(context, outFile, answer.Message.Content, json);
            return problem is null ? ExitCodes.Ok : ExitCodes.Failed;
        }

        context.WriteJson(json);
        WriteOut(context, outFile, answer.Message.Content, json);
        return ExitCodes.Ok;
    }

    // --out FILE: the answer's text (or, with --json, the document printed) as UTF-8 without a BOM, so a shell that
    // decodes the console's output in a legacy code page (PowerShell's [Console]::OutputEncoding) cannot garble it.
    internal static void WriteOut(CommandContext context, string? path, string text, JsonObject json)
    {
        if (path is null)
        {
            return;
        }

        if (Path.GetDirectoryName(Path.GetFullPath(path)) is { } folder)
        {
            Directory.CreateDirectory(folder);
        }

        string content = context.Json ? json.ToJsonString(CommandContext.JsonOutput) : text.Trim();
        // Ends as the printed document does (WriteLine: the platform's line ending), so the file and the console agree.
        File.WriteAllText(path, content + Environment.NewLine, new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        if (context.Verbose)
        {
            context.ErrorOutput.WriteLine($"wrote {path}");
        }
    }
}
