// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;

namespace Idrak.Audio;

/// <summary>What every kind of sound model reads first of its folder: config.json, and the architecture it names.</summary>
internal static class ModelFolder
{
    /// <summary>config.json of <paramref name="folder"/>.</summary>
    /// <exception cref="FileNotFoundException">There is none.</exception>
    /// <exception cref="InvalidDataException">It is not a JSON object.</exception>
    public static JsonObject Config(string folder)
    {
        string path = Path.Combine(folder, "config.json");
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"{folder} has no config.json.", path);
        }

        return JsonNode.Parse(File.ReadAllText(path), documentOptions: new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip })?.AsObject()
            ?? throw new InvalidDataException($"{path} is not a JSON object.");
    }

    /// <summary>The architecture <paramref name="config"/> names ("architectures", else "model_type"), or null.</summary>
    public static string? Architecture(JsonObject config) =>
        config["architectures"] is JsonArray { Count: > 0 } a && a[0] is JsonValue v && v.TryGetValue(out string? name) && name.Length > 0 ? name
            : config["model_type"] is JsonValue m && m.TryGetValue(out string? type) && type.Length > 0 ? type : null;
}
