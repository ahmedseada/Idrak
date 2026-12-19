// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;

namespace Idrak.Vision.Abstractions;

/// <summary>What a detection decoder (and its training head) is made for (<see cref="IDetectionDecoderKind"/>).</summary>
/// <param name="InputHeight">The network's input height in pixels (the boxes' coordinate space), or 0 when it follows each image.</param>
/// <param name="InputWidth">The network's input width in pixels, or 0 when it follows each image.</param>
/// <param name="Labels">The class names in output order, or null when unknown.</param>
/// <param name="Settings">
/// The decoder's settings (strides, box layout, ...), each one of the kind's <see cref="IDetectionDecoderKind.Keys"/>:
/// from the model family's config, or the app's; empty when none.
/// </param>
public sealed record DetectionDecoderRequest(int InputHeight, int InputWidth, IReadOnlyList<string>? Labels, JsonObject Settings)
{
    /// <summary>The number of classes, or 0 when the labels are unknown.</summary>
    public int Classes => Labels?.Count ?? 0;

    /// <summary>The setting <paramref name="name"/> as text, or <paramref name="otherwise"/>.</summary>
    public string Text(string name, string otherwise) => Settings[name] is JsonValue v && v.TryGetValue(out string? s) ? s : otherwise;

    /// <summary>The setting <paramref name="name"/> as a number, or <paramref name="otherwise"/>.</summary>
    public float Number(string name, float otherwise) => Settings[name] is JsonValue v && v.TryGetValue(out double d) ? (float)d : otherwise;

    /// <summary>The setting <paramref name="name"/> as a flag, or <paramref name="otherwise"/>.</summary>
    public bool Flag(string name, bool otherwise) => Settings[name] is JsonValue v && v.TryGetValue(out bool b) ? b : otherwise;

    /// <summary>The setting <paramref name="name"/> as a list of whole numbers (strides), or null when it is not given.</summary>
    public int[]? Integers(string name) => Settings[name] is JsonArray a ? [.. a.Select(v => (int)v!)] : null;
}

/// <summary>
/// A kind of detection decoder: its name, the settings it reads (<see cref="Keys"/>) and the
/// <see cref="DetectionDecoder"/> it makes for one detector (its input size, classes and settings). A decoder whose
/// detector can be trained implements <see cref="IDetectionHeadKind"/> too.
/// </summary>
public interface IDetectionDecoderKind
{
    /// <summary>Its name, which a caller's list is asked by (the library's <see cref="DetectionDecoders.BoxesScores"/>, or a family's own).</summary>
    string Name { get; }

    /// <summary>The settings it reads; a request with another is refused before the decoder is made.</summary>
    IReadOnlyCollection<string> Keys { get; }

    /// <summary>The decoder for one detector.</summary>
    DetectionDecoder Create(DetectionDecoderRequest request);
}

/// <summary>
/// A detection decoder kind with its training side (<see cref="DetectionHead"/>): the network's outputs read as the
/// candidates its decoder turns into detections, but as tensors that carry gradients. Decoder and head are one kind, so
/// the two read the outputs the same way.
/// </summary>
public interface IDetectionHeadKind : IDetectionDecoderKind
{
    /// <summary>The head for one detector (its input size, classes and settings, as its decoder gets them).</summary>
    DetectionHead CreateHead(DetectionDecoderRequest request);
}

/// <summary>
/// The detection decoders by name: how a detection network's outputs become boxes (an image model family names its own),
/// and, for a kind that has one (<see cref="IDetectionHeadKind"/>), how its detector trains. A decoder is part of a model
/// family (its anchors or grid, its box encoding, how its scores are stored), so it comes with the plug-in or app that
/// brings the family, handed over in a list and asked by its <see cref="IDetectionDecoderKind.Name"/> before the
/// library's; the library has only <see cref="BoxesScores"/>, for networks whose outputs are already boxes and scores.
/// Another name is not registered. Names compare exactly (a family's decoder is named as its config writes it).
/// </summary>
public static class DetectionDecoders
{
    /// <summary>
    /// "boxes-scores": the network outputs one row per candidate, 4 box coordinates then one score per class ([N, 4 + C];
    /// settings: "layout" "rows" (the default) or "columns" for [4 + C, N]; "box" "xyxy" (the default), "xywh" or
    /// "cxcywh"; "normalized" true when coordinates are fractions of the input's width and height; "scores"
    /// "probabilities" (the default) or "logits", which a sigmoid turns into probabilities). Each row gives one detection:
    /// its best class and that class's score.
    /// </summary>
    public const string BoxesScores = "boxes-scores";

    private static readonly IDetectionDecoderKind Library = new BoxesScoresDecoder();

    /// <summary>The library's decoders' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [BoxesScores];

    /// <summary>The decoder kind <paramref name="name"/>: the first of <paramref name="own"/> of that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IDetectionDecoderKind Of(string name, IReadOnlyList<IDetectionDecoderKind>? own = null) => Find(name, own)
        ?? throw new NotSupportedException($"The detection decoder '{name}' is not registered (the library's: {BoxesScores}; handed over: {HandedOver.Names(own, k => k.Name)}).");

    /// <summary>The decoder kind <paramref name="name"/> (see <see cref="Of"/>), or null when neither list has it.</summary>
    public static IDetectionDecoderKind? Find(string name, IReadOnlyList<IDetectionDecoderKind>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (own is not null)
        {
            foreach (var kind in own)
            {
                if (string.Equals(kind.Name, name, StringComparison.Ordinal))
                {
                    return kind;
                }
            }
        }

        return name == BoxesScores ? Library : null;
    }

    /// <summary>The decoder <paramref name="name"/> (see <see cref="Of"/>) for one detector, its settings checked against the kind's keys.</summary>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    /// <exception cref="ArgumentException">A setting the kind does not read.</exception>
    public static DetectionDecoder Create(string name, DetectionDecoderRequest request, IReadOnlyList<IDetectionDecoderKind>? own = null) =>
        Checked(name, request, own).Create(request) ?? throw new InvalidOperationException($"The detection decoder '{name}' made no decoder.");

    /// <summary>The training head of the decoder <paramref name="name"/> (see <see cref="Of"/>) for one detector.</summary>
    /// <exception cref="NotSupportedException">The name is not registered, or its kind has no head (it is not an <see cref="IDetectionHeadKind"/>).</exception>
    /// <exception cref="ArgumentException">A setting the kind does not read.</exception>
    public static DetectionHead CreateHead(string name, DetectionDecoderRequest request, IReadOnlyList<IDetectionDecoderKind>? own = null)
    {
        var kind = Checked(name, request, own) as IDetectionHeadKind
            ?? throw new NotSupportedException($"The detection decoder '{name}' has no training head (it is not an IDetectionHeadKind): its detector cannot be trained here; "
                + "hand over a kind with its head under that name (the plug-in or app that brings the model family).");
        return kind.CreateHead(request) ?? throw new InvalidOperationException($"The detection decoder '{name}' made no head.");
    }

    /// <summary>Whether the decoder <paramref name="name"/> (see <see cref="Of"/>) has a training head.</summary>
    public static bool Trainable(string name, IReadOnlyList<IDetectionDecoderKind>? own = null) => Find(name, own) is IDetectionHeadKind;

    // The kind, with the request's settings checked against its keys.
    private static IDetectionDecoderKind Checked(string name, DetectionDecoderRequest request, IReadOnlyList<IDetectionDecoderKind>? own)
    {
        ArgumentNullException.ThrowIfNull(request);
        var kind = Of(name, own);
        foreach (var (key, _) in request.Settings)
        {
            if (!kind.Keys.Contains(key))
            {
                throw new ArgumentException($"The detection decoder '{name}' does not take the setting '{key}'; it takes: {(kind.Keys.Count == 0 ? "none" : string.Join(", ", kind.Keys))}.",
                    nameof(request));
            }
        }

        return kind;
    }
}

// "boxes-scores": rows of 4 box coordinates and C class scores, read as they are.
internal sealed class BoxesScoresDecoder : IDetectionDecoderKind
{
    public string Name => DetectionDecoders.BoxesScores;

    public IReadOnlyCollection<string> Keys { get; } = ["layout", "box", "normalized", "scores"];

    public DetectionDecoder Create(DetectionDecoderRequest context)
    {
        bool columns = context.Text("layout", "rows") switch
        {
            "rows" => false,
            "columns" => true,
            var other => throw new NotSupportedException($"boxes-scores layout '{other}': \"rows\" ([N, 4 + C]) or \"columns\" ([4 + C, N])."),
        };
        string box = context.Text("box", "xyxy");
        if (box is not ("xyxy" or "xywh" or "cxcywh"))
        {
            throw new NotSupportedException($"boxes-scores box '{box}': \"xyxy\", \"xywh\" or \"cxcywh\".");
        }

        bool logits = context.Text("scores", "probabilities") switch
        {
            "probabilities" => false,
            "logits" => true,
            var other => throw new NotSupportedException($"boxes-scores scores '{other}': \"probabilities\" or \"logits\"."),
        };
        int kind = box switch { "xyxy" => 0, "xywh" => 1, _ => 2 };      // decided once, not per candidate
        bool normalized = context.Flag("normalized", false);
        float sx = normalized ? context.InputWidth : 1, sy = normalized ? context.InputHeight : 1;
        if (normalized && (sx <= 0 || sy <= 0))
        {
            throw new NotSupportedException("boxes-scores with normalized coordinates needs the network's input size.");
        }

        return (outputs, shape) =>
        {
            if (shape.Count != 2)
            {
                throw new ArgumentException($"boxes-scores reads [N, 4 + C] (or [4 + C, N]) outputs per image, not [{string.Join(", ", shape)}].");
            }

            int rows = columns ? shape[1] : shape[0], width = columns ? shape[0] : shape[1], classes = width - 4;
            if (classes < 1 || (context.Classes > 0 && classes != context.Classes))
            {
                throw new ArgumentException($"boxes-scores: {width} values per candidate for {(context.Classes > 0 ? context.Classes : "at least one")} classes (4 + classes).");
            }

            // [4 + C, N]: each class's scores are a row, so the best class of every candidate is found row by row (in
            // memory order, the same strict comparison in class order), not by striding down a column per candidate.
            float[]? bestScores = null;
            int[]? bestClasses = null;
            if (columns && rows > 0)
            {
                bestScores = outputs.Slice(4 * rows, rows).ToArray();
                bestClasses = new int[rows];
                for (int c = 1; c < classes; c++)
                {
                    var scores = outputs.Slice((4 + c) * rows, rows);
                    for (int r = 0; r < rows; r++)
                    {
                        if (scores[r] > bestScores[r])
                        {
                            (bestClasses[r], bestScores[r]) = (c, scores[r]);
                        }
                    }
                }
            }

            var found = new List<Detection>(rows);
            for (int r = 0; r < rows; r++)
            {
                int step = columns ? rows : 1, first = columns ? r : r * width;     // value j of row r is outputs[first + j * step]
                int best = 0;
                float score;
                if (bestScores is not null)
                {
                    (best, score) = (bestClasses![r], bestScores[r]);
                }
                else
                {
                    score = outputs[first + 4];
                    for (int c = 1; c < classes; c++)
                    {
                        float s = outputs[first + 4 + c];
                        if (s > score)
                        {
                            (best, score) = (c, s);
                        }
                    }
                }

                if (logits)
                {
                    score = 1f / (1f + PortableMathF.Exp(-score));
                }

                float a = outputs[first] * sx, b = outputs[first + step] * sy, c2 = outputs[first + 2 * step] * sx, d = outputs[first + 3 * step] * sy;
                var rectangle = kind switch
                {
                    0 => BoundingBox.FromCorners(a, b, c2, d),
                    1 => new BoundingBox(a, b, c2, d),
                    _ => BoundingBox.FromCenter(a, b, c2, d),
                };
                found.Add(new Detection(rectangle, best, score));
            }

            return found;
        };
    }
}
