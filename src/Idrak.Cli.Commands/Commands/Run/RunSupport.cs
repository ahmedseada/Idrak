// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Generation;
using Idrak.Models;
using Idrak.Text;
using Idrak.Text.Generation;

namespace Idrak.Cli.Commands.Run;

/// <summary>A model loaded for chat: the model, the choice it came from, its chat generator, context window and tools.</summary>
internal sealed class LoadedChat(PretrainedModel model, ModelChoices.ModelChoice choice, ChatGenerator chat, int context, IReadOnlyList<ITool> tools) : IDisposable
{
    private readonly List<Idrak.Mcp.McpToolSource> _servers = [];

    /// <summary>How the chat reads images (a vision-language model), or null.</summary>
    public ModelImages? Images { get; private init; }

    /// <summary>Why the model reads no images, when it is a vision-language model that cannot (else null).</summary>
    public string? NoImagesReason { get; private init; }

    /// <summary>How the chat reads sounds (an audio-language model: its audio family's part), or null.</summary>
    public Idrak.Abstraction.Generation.ISoftPartSource? Audio { get; private init; }

    /// <summary>Why the model reads no sounds, when it has an audio part its family cannot read here (else null).</summary>
    public string? NoAudioReason { get; private init; }

    /// <summary>
    /// A usage error unless the chat reads sounds (the model's chat generator takes "audio" parts and its template writes
    /// them): <paramref name="what"/> names the option that gave them.
    /// </summary>
    public void RequireAudio(string what)
    {
        if (!Chat.PartKinds.Contains(ChatParts.Audio))
        {
            throw new UsageException($"{what}: {Choice.Model} reads no sound (its chat model takes {string.Join(", ", Chat.PartKinds.Order(StringComparer.Ordinal))} parts"
                                     + (NoAudioReason is null ? "; its config.json has no audio_config" : $"; {NoAudioReason}") + "). Give sounds to an audio-language model.");
        }

        if (!Chat.Template.PartKinds.Contains(ChatParts.Audio))
        {
            throw new UsageException($"{what}: the chat template of {Choice.Model} writes nothing for an audio part, so the model would not hear it.");
        }
    }

    /// <summary>
    /// A usage error unless the chat reads images (the model's <see cref="IChatModel.PartKinds"/> and its template's both
    /// take "image"): <paramref name="what"/> names the option that gave them.
    /// </summary>
    public void RequireImages(string what)
    {
        if (!Chat.PartKinds.Contains(ChatParts.Image))
        {
            throw new UsageException($"{what}: {Choice.Model} reads text only (its chat model takes {string.Join(", ", Chat.PartKinds.Order(StringComparer.Ordinal))} parts"
                                     + (NoImagesReason is null ? "" : $"; {NoImagesReason}") + "). Give images to a vision-language model, such as Gemma 3 4B and larger.");
        }

        if (!Chat.Template.PartKinds.Contains(ChatParts.Image))
        {
            throw new UsageException($"{what}: the chat template of {Choice.Model} writes nothing for an image part, so the model would not see it.");
        }
    }

    public PretrainedModel Model { get; } = model;

    public ModelChoices.ModelChoice Choice { get; } = choice;

    public ChatGenerator Chat { get; } = chat;

    public int Context { get; } = context;

    public IReadOnlyList<ITool> Tools { get; } = tools;

    /// <summary>The tools as a registry, or null.</summary>
    public ToolRegistry? Registry { get; } = ToolAssemblies.Registry(tools);

    /// <summary>Loads the model named <paramref name="name"/> (alias, id, folder or file) with the command's options.</summary>
    public static LoadedChat Load(CommandContext context, string name, GenerationSettings settings, ModelChoices.ModelChoice? choice = null)
    {
        var tools = ToolAssemblies.Load(settings.ToolAssemblies).ToList();
        var servers = new List<Idrak.Mcp.McpToolSource>();
        try
        {
            // MCP servers (--mcp, on the commands that take it): their tools join the assemblies' ones.
            var addresses = context.Options("--mcp");
            foreach (string server in addresses)
            {
                var source = Connect(server, context.Option("--mcp-token"));
                servers.Add(source);
                tools.AddRange(source.ListToolsAsync(addresses.Count > 1 ? $"{source.ServerName ?? "mcp" + servers.Count}_" : null).GetAwaiter().GetResult());
                context.Detail($"MCP server {source.ServerName ?? server}: {tools.Count} tools in all");
            }

            choice ??= ModelChoices.Choose(context, name);
            var model = ModelChoices.Load(context, choice);
            try
            {
                settings.TakeRecommended(context, model.RecommendedSampling, choice.Model);     // the values not given: the model's own
                var chat = ModelChoices.CreateChat(model, choice);
                var images = ImageInputs.For(model, choice.Transforms, choice.VisionOptions, out string? reason);
                var audio = AudioInputs.For(model, context.Plugins, out string? noAudio);             // null for a model without audio_config
                if (images is not null || audio is not null)
                {
                    chat = new ChatGenerator(chat.Generator, chat.Template) { Images = images?.Images, Parts = audio is null ? [] : [audio] };
                }

                var loaded = new LoadedChat(model, choice, chat, ModelChoices.ContextLength(choice, model), tools)
                {
                    Images = images, NoImagesReason = reason, Audio = audio, NoAudioReason = noAudio,
                };
                loaded._servers.AddRange(servers);
                return loaded;
            }
            catch
            {
                model.Dispose();
                throw;
            }
        }
        catch
        {
            foreach (var server in servers)
            {
                server.DisposeAsync().AsTask().GetAwaiter().GetResult();
            }

            throw;
        }
    }

    // An http(s) URL is a server to call over HTTP (with --mcp-token's bearer token when given); anything else is a
    // command line that starts a server (over stdio).
    private static Idrak.Mcp.McpToolSource Connect(string server, string? token)
    {
        try
        {
            if (Uri.TryCreate(server, UriKind.Absolute, out var url) && url.Scheme is "http" or "https")
            {
                return Idrak.Mcp.McpTools.ConnectHttpAsync(url, token).GetAwaiter().GetResult();
            }

            // Text that starts like a URL but does not parse as one (a placeholder port, a typo) is a bad URL, not a
            // command line: running it as one would only fail with the shell's "not recognized".
            if (server.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || server.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                throw new UsageException($"--mcp '{server}' starts like a URL but is not a valid one (is the port a number?): give the server's full address, such as http://127.0.0.1:5000/mcp.");
            }

            var words = server.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            return words.Length == 0 ? throw new UsageException("--mcp needs a URL or a command that starts the server.")
                : Idrak.Mcp.McpTools.ConnectStdioAsync(words[0], words.Skip(1)).GetAwaiter().GetResult();
        }
        catch (Exception e) when (e is not UsageException)
        {
            throw new InvalidOperationException($"Cannot reach the MCP server '{server}': {e.Message}", e);
        }
    }

    /// <summary>"name (LlamaForCausalLM, 1.2M parameters) on cpu".</summary>
    public string Describe(CommandContext context) =>
        $"{Choice.Model} ({Model.Config["architectures"]?[0]}, {Parameters(Model.Spec.ParameterCount)} parameters) on {context.Device}";

    /// <summary>
    /// Where the device's memory went (<see cref="Idrak.Diagnostics.ModelMemory"/>): the model's weights by part, the image
    /// encoder once built, the key/value cache of the context window, and the peak beyond them since the peak was last
    /// reset (activations and workspaces), with the device's own figures.
    /// </summary>
    public (IReadOnlyList<Idrak.Diagnostics.MemoryPart> Parts, MemoryUsage Usage) Memory()
    {
        var generator = Chat.Generator;
        var parts = Idrak.Diagnostics.ModelMemory.Generation(Model.Network, Model.Spec, Context,
            generator.ChosenCacheLayout, Images?.Encoder).ToList();
        var usage = ComputeResources.GetMemoryUsage(Model.Device);
        parts.Add(Idrak.Diagnostics.ModelMemory.Activations(parts, usage));
        return (parts, usage);
    }

    /// <summary>The breakdown of <see cref="Memory"/> as lines for people: "memory: embedding 0 B (...)".</summary>
    public static IEnumerable<string> MemoryLines(IReadOnlyList<Idrak.Diagnostics.MemoryPart> parts, MemoryUsage usage) =>
        parts.Select(p => $"memory: {p.Name} {Units.Bytes(p.Bytes)}{(p.Note is null ? "" : $" ({p.Note})")}")
            .Append($"memory: device in use {Units.Bytes(usage.InUse)}, peak {Units.Bytes(usage.Peak)}, cached {Units.Bytes(usage.Cached)}"
                    + (usage.Limit is { } limit ? $", limit {Units.Bytes(limit)}" : ""));

    /// <summary>The breakdown of <see cref="Memory"/> as JSON: bytes by part, and the device's in use and peak.</summary>
    public static JsonObject MemoryJson(IReadOnlyList<Idrak.Diagnostics.MemoryPart> parts, MemoryUsage usage)
    {
        var json = new JsonObject();
        foreach (var part in parts)
        {
            json[part.Name.Replace(' ', '_') + "_bytes"] = part.Bytes;
        }

        json["device_in_use_bytes"] = usage.InUse;
        json["device_peak_bytes"] = usage.Peak;
        return json;
    }

    /// <summary>A parameter count for people (1.2M, 7.6B).</summary>
    public static string Parameters(long count) => count >= 1e9 ? $"{count / 1e9:F1}B" : count >= 1e6 ? $"{count / 1e6:F1}M" : $"{count / 1e3:F0}k";

    public void Dispose()
    {
        foreach (var server in _servers)
        {
            server.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }

        Images?.Dispose();
        (Audio as IDisposable)?.Dispose();
        Model.Dispose();
    }
}

/// <summary>Conversations saved and loaded by chat (<c>--history</c>, <c>/save</c>, <c>/load</c>) in the chat JSON layout fine-tuning reads.</summary>
internal static class ChatHistory
{
    /// <summary>The part kinds beside the library's (text, image) the CLI's chat JSON holds: Idrak.Audio's audio.</summary>
    internal static readonly IReadOnlyList<IChatPartKind> PartKinds = [new Idrak.Audio.Abstractions.AudioPartKind()];

    /// <summary>Writes <paramref name="messages"/> to <paramref name="path"/> (<c>{"messages": [...], "tools": [...]}</c>).</summary>
    public static void Save(string path, IReadOnlyList<ChatMessage> messages, IReadOnlyList<ToolDefinition>? tools, bool? think)
    {
        if (Path.GetDirectoryName(Path.GetFullPath(path)) is { } folder)
        {
            Directory.CreateDirectory(folder);
        }

        File.WriteAllText(path, ChatJson.Transcript(messages, tools, think, PartKinds).ToJsonString(CommandContext.JsonOutput) + "\n");
    }

    /// <summary>Reads a conversation saved by <see cref="Save"/> (or any file with a "messages" list in the chat layout).</summary>
    public static List<ChatMessage> Load(string path)
    {
        JsonNode? root;
        try
        {
            root = JsonNode.Parse(File.ReadAllText(path));
        }
        catch (JsonException e)
        {
            throw new InvalidOperationException($"{path} is not JSON: {e.Message}");
        }

        var list = root as JsonArray ?? root?["messages"] as JsonArray
            ?? throw new InvalidOperationException($"{path} has no \"messages\" list.");
        return [.. list.Select(Message)];
    }

    /// <summary>One message of the chat layout.</summary>
    public static ChatMessage Message(JsonNode? json)
    {
        if (json is not JsonObject m || (string?)m["role"] is not { } role)
        {
            throw new InvalidOperationException($"A message needs a \"role\": {json?.ToJsonString()}");
        }

        List<ToolCall>? calls = null;
        if (m["tool_calls"] is JsonArray array)
        {
            calls = [];
            foreach (var call in array)
            {
                var function = call?["function"] ?? call;
                var arguments = function?["arguments"] switch
                {
                    JsonObject o => (JsonObject)o.DeepClone(),
                    JsonValue v when v.TryGetValue(out string? text) => JsonNode.Parse(text) as JsonObject ?? [],
                    _ => [],
                };
                calls.Add(new ToolCall((string?)function?["name"] ?? "", arguments));
            }
        }

        IReadOnlyList<ChatPart> content;
        try
        {
            content = m["content"] switch                                   // null: no content
            {
                null => [],
                JsonValue v when v.TryGetValue(out string? text) => text.Length == 0 ? [] : [new ChatText(text)],
                JsonValue => [],
                var parts => ChatParts.ContentFromJson(parts, PartKinds),     // each part by the kind its "type" names
            };
        }
        catch (Exception e) when (e is FormatException or NotSupportedException)
        {
            throw new InvalidOperationException($"A {role} message's content cannot be read: {e.Message}");
        }

        return new ChatMessage(role, content,
            (string?)m["reasoning_content"] ?? (string?)m["thinking"], calls is { Count: > 0 } ? calls : null, (string?)m["name"]);
    }
}

/// <summary>Prompt text from arguments, <c>--input</c> files and piped standard input (run, complete, tokenize, compare).</summary>
internal static class PromptInput
{
    /// <summary>The <c>--input</c> value that stands for piped standard input among the files.</summary>
    public const string Piped = "-";

    /// <summary>
    /// The prompt: the arguments from <paramref name="first"/> on, joined by spaces, followed by the <c>--input</c> parts in
    /// their order (a file's text, or piped standard input for <c>-</c>), each after a blank line. Piped input is read
    /// only when asked for, so a launcher that leaves a pipe open never holds a prompt given otherwise: with no arguments
    /// and no <c>--input</c>, when standard input is redirected; else only at the first <c>-</c> (a later one adds
    /// nothing), a usage error when nothing is piped. <paramref name="pipeAlways"/> keeps the earlier reading for a command
    /// not moved to it yet: piped input read after the rest whenever standard input is redirected. A usage error when all
    /// are empty.
    /// </summary>
    public static string Read(CommandContext context, int first, string what = "a prompt", bool pipeAlways = false)
    {
        var parts = new List<string>();
        bool given = context.Positional.Count > first;
        if (given)
        {
            parts.Add(string.Join(' ', context.Positional.Skip(first)));
        }

        var inputs = context.Options("--input");
        bool piped = false;
        foreach (string file in inputs)
        {
            if (file != Piped)
            {
                parts.Add(File.Exists(file) ? File.ReadAllText(file).TrimEnd() : throw new UsageException($"Input file not found: {file}"));
            }
            else if (!piped)
            {
                parts.Add(ReadPiped() ?? throw new UsageException("-i - reads piped input, and nothing is piped."));
                piped = true;
            }
        }

        if (!piped && (pipeAlways || !given && inputs.Count == 0) && ReadPiped() is { } rest)
        {
            parts.Add(rest);
        }

        parts.RemoveAll(p => p.Length == 0);
        return parts.Count > 0 ? string.Join("\n\n", parts)
            : throw new UsageException($"Missing {what}: give it as an argument, with --input FILE, or pipe it in (cat notes.txt | idrak run MODEL \"Summarize\" -i -).");
    }

    // Piped standard input to its end, trimmed; null when standard input is not redirected (a person at the console).
    private static string? ReadPiped() => StandardInput.IsRedirected ? StandardInput.Reader.ReadToEnd().TrimEnd() : null;
}
