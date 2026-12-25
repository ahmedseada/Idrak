// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Text;
using Idrak.Text.Abstractions;

// Fine-tuning on tool-call rows end to end, over a GGUF Q4_K_M base: rows in the OpenAI / Hugging Face chat format
// ("tools", the assistant's "tool_calls", the "tool" replies), LoRA trained through the frozen Q4_K and Q6_K weights, the
// loss falling, and the model then answering a held-out request of the same shape with the trained call, as the library's
// chat path (ChatGenerator, its tool-call parser) reads it.
internal abstract partial class Tests
{
    // The model: a Qwen3 of 0.6B or 1.7B parameters as a Q4_K_M GGUF file in Idrak's cache (idrak pull), or null.
    internal static string? CachedToolTuningGguf()
    {
        string models = Path.Combine(ComputeResources.CacheFolder, "downloads", "huggingface", "models");
        if (!Directory.Exists(models))
        {
            return null;
        }

        foreach (string name in new[] { "Qwen3-0.6B-Q4_K_M.gguf", "Qwen3-1.7B-Q4_K_M.gguf" })
        {
            if (Directory.EnumerateFiles(models, name, SearchOption.AllDirectories).FirstOrDefault() is { } file)
            {
                return file;
            }
        }

        return null;
    }

    // A meeting room's booking: the room's code made from its floor and number (floor 2, room 3: "R-203"), a convention
    // only the rows teach; the length in minutes.
    private static readonly JsonArray BookRoomTools = (JsonArray)JsonNode.Parse("""
        [{"type": "function", "function": {"name": "book_room", "description": "Books a meeting room.",
          "parameters": {"type": "object", "properties": {
            "room": {"type": "string", "description": "The room's code."},
            "minutes": {"type": "integer", "description": "How long, in minutes."}},
          "required": ["room", "minutes"]}}}]
        """)!;

    private static readonly (int Floor, int Room, string Length, int Minutes)[] BookRoomRequests =
    [
        (2, 3, "half an hour", 30), (1, 5, "an hour", 60), (3, 1, "fifteen minutes", 15), (5, 8, "two hours", 120),
        (6, 2, "half an hour", 30), (2, 9, "fifteen minutes", 15), (8, 4, "an hour", 60), (9, 6, "two hours", 120),
    ];

    private static string BookRoomQuestion(int floor, int room, string length) => $"Please book room {room} on floor {floor} for {length}.";

    // One training row: the request, the assistant's call, the tool's reply and the assistant's answer.
    private static JsonObject BookRoomRow(int floor, int room, string length, int minutes)
    {
        string code = $"R-{floor}{room:00}";
        return new JsonObject
        {
            ["tools"] = BookRoomTools.DeepClone(),
            ["enable_thinking"] = false,
            ["messages"] = new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = BookRoomQuestion(floor, room, length) },
                new JsonObject
                {
                    ["role"] = "assistant", ["content"] = "",
                    ["tool_calls"] = new JsonArray
                    {
                        new JsonObject
                        {
                            ["type"] = "function",
                            ["function"] = new JsonObject { ["name"] = "book_room", ["arguments"] = new JsonObject { ["room"] = code, ["minutes"] = minutes } },
                        },
                    },
                },
                new JsonObject { ["role"] = "tool", ["name"] = "book_room", ["content"] = $"{{\"booked\": true, \"room\": \"{code}\"}}" },
                new JsonObject { ["role"] = "assistant", ["content"] = $"Room {code} is booked for {minutes} minutes." },
            },
        };
    }

    internal static void ToolCallFineTuning(Device device)
    {
        if (CachedToolTuningGguf() is not { } gguf)
        {
            Skip("no Qwen3 0.6B or 1.7B Q4_K_M GGUF in Idrak's cache (idrak pull unsloth/Qwen3-0.6B-GGUF --file Qwen3-0.6B-Q4_K_M.gguf)");
            return;
        }

        using var model = PretrainedModel.Load(gguf, new PretrainedOptions
        {
            Device = device, Families = Idrak.Text.Plugins.BuiltInFamilies.All, ChatTemplateReader = JinjaChatTemplate.Reader,
        });
        var stored = model.Network.Descendants().OfType<Linear>().Where(l => l.Stored is not null).ToList();
        var types = stored.Select(l => l.Stored!.Type.Name).Distinct().ToList();
        Check(types.Contains("q4_k") && types.Contains("q6_k"), $"{Path.GetFileName(gguf)}: the projections kept as stored, Q4_K and Q6_K among them ({string.Join(", ", types)})");
        var sample = stored.First(l => l.Stored!.Type.Name == "q4_k");
        byte[] before = sample.Stored!.ToBytes();

        // The rows as the fine-tuning reader takes them (ChatTranscript.FromJson), encoded by the model's own template.
        var encoder = new ChatTranscriptEncoder(model.JinjaTemplate!, model.Tokenizer!);
        var sequences = new List<TrainingSequence>();
        foreach (var (floor, room, length, minutes) in BookRoomRequests)
        {
            var transcript = ChatTranscript.FromJson(BookRoomRow(floor, room, length, minutes));
            Check(transcript.Messages.Any(m => m.ToolCalls is [{ Name: "book_room" }]) && transcript.Messages.Any(m => m.Role == "tool") && transcript.Tools.Count == 1,
                "a row's call, its tool's reply and the tools read from the chat format");
            sequences.Add(encoder.Encode(transcript, 1024) ?? throw new InvalidOperationException("a row longer than its window"));
        }

        var losses = new List<float>();
        var watch = System.Diagnostics.Stopwatch.StartNew();
        // A step a few rows, each step reported (TestRunner.Progressed), so the run's timeout counts from the last one rather
        // than the test's start.
        FineTuner.Train(model, sequences, null, new FineTuningOptions { Rank = 16, Alpha = 32, LearningRate = 2e-3f, Epochs = 6, BatchTokens = 1200, Seed = 3 },
            progress: new SynchronousProgress<FineTuningProgress>(p =>
            {
                losses.Add(p.Loss);
                Idrak.Tests.Runner.TestRunner.Progressed();
            }));
        double seconds = watch.Elapsed.TotalSeconds;
        Check(losses.Count >= 8 && losses.Take(2).Average() > 2 * losses.TakeLast(2).Average(),
            $"the loss falls over {losses.Count} steps ({seconds:F0} s): {string.Join(", ", losses.Select(l => l.ToString("F3", System.Globalization.CultureInfo.InvariantCulture)))}");
        Check(sample.Stored!.ToBytes().AsSpan().SequenceEqual(before), "the Q4_K weights frozen: their bytes as loaded");
        Check(model.Network.TrainableParameters().Any() && model.Network.TrainableParameters().All(p => !ReferenceEquals(p, sample.Stored)),
            "the adapters train, the stored weights do not");

        // A request of the same shape the rows never held: the trained call, read by the library's chat path. Asked with
        // the template's own thinking default, the turn opening as the rows' calls were trained (a call turn before the
        // conversation's last answer renders with no think block, where a request without thinking would open with an
        // empty one, as only the rows' final answers did).
        var chat = model.CreateChat(contextLength: 1024);
        var tools = BookRoomTools.Select(t => new ToolDefinition(t!["function"]!["name"]!.GetValue<string>(), t["function"]!["description"]?.GetValue<string>(),
            t["function"]!["parameters"]!.DeepClone())).ToList();
        var request = new ChatRequest([new ChatMessage("user", BookRoomQuestion(4, 7, "an hour"))], tools, Think: null,
            new GenerationOptions { Temperature = 0f, NumPredict = 96, Seed = 1 });
        var reply = chat.ChatAsync(request).GetAwaiter().GetResult().Message;
        var calls = reply?.ToolCalls ?? [];
        Check(calls is [{ Name: "book_room" } call] && call.Arguments["room"]?.GetValue<string>() == "R-407" && call.Arguments["minutes"]?.ToString() == "60",
            $"the held-out request (room 7, floor 4, an hour) answered with the trained call book_room {{room: R-407, minutes: 60}}: {(calls.Count == 0 ? $"no call, '{reply?.Content}'" : string.Join("; ", calls.Select(c => $"{c.Name} {c.Arguments.ToJsonString()}")))}");
        Console.WriteLine($"  {Path.GetFileName(gguf)} on {device}: {sequences.Count} rows, {losses.Count} steps in {seconds:F0} s, the loss {losses[0]:F3} to {losses[^1]:F3}; the held-out call {(calls.Count > 0 ? calls[0].Arguments.ToJsonString() : "none")}");
    }
}
