// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Idrak.Abstraction.Data;

/// <summary>
/// One step done to a decoded image before a model's own preprocessing (turn it grey, shrink it, raise its contrast,
/// re-encode it): decoded pixels in, decoded pixels out. The library's are Pillow's operations, byte for byte (in
/// core): <c>grayscale</c>, <c>max_width</c>, <c>max_height</c>, <c>scale</c>, <c>pad</c>, <c>contrast</c>,
/// <c>brightness</c>, <c>sharpness</c>, <c>autocontrast</c>, <c>equalize</c>, <c>gamma</c>, <c>blur</c>,
/// <c>unsharp</c>, <c>median</c>, <c>min_filter</c>, <c>max_filter</c>, <c>binarize</c>, <c>invert</c>, <c>jpeg</c>;
/// and scan degradations for pages made to look scanned (Idrak.Imaging): <c>rotate</c>, <c>perspective</c>,
/// <c>noise</c>, <c>speckle</c>, <c>dropout</c>, <c>fade</c>, <c>tint</c>, <c>stain</c>, <c>lowres</c>, <c>bleed</c>,
/// and what happens to a paper: <c>wrinkle</c>, <c>fold</c>, <c>smudge</c>, <c>blot</c>, <c>strike</c>,
/// <c>underline</c>, <c>cross</c>, <c>scribble</c>, <c>highlight</c>, <c>tear</c>, <c>holes</c>, <c>scratch</c>,
/// <c>shadow</c>, <c>streak</c>, <c>light</c>, <c>curl</c> (mixed by <see cref="ScanProfiles"/>). Each describes its
/// inputs (<see cref="Parameters"/>), so a program can offer them without knowing the transform. A transform knows
/// nothing of models: a fine-tune that wants its scans prepared a certain way is given a pipeline by the application.
/// </summary>
/// <remarks>
/// Its <c>Name</c> is what a pipeline uses (<c>contrast</c>; names compare ignoring case), its <c>Summary</c> one line on what it does and what its value is, and its <c>Keys</c>
/// the option keys it takes besides its value (<c>resample</c> for a resize; none for most).
/// </remarks>
public interface IImageTransform
{
    /// <summary>The name a pipeline uses (<c>contrast</c>; names compare ignoring case; no ',' or '=').</summary>
    string Name { get; }

    /// <summary>One line on what it does and what its value is.</summary>
    string Summary => "";

    /// <summary>The option keys it takes besides its value (<c>resample</c> for a resize); none unless it says.</summary>
    IReadOnlyCollection<string> Keys => [];

    /// <summary>A short name for people ("Thicken dark strokes"); <see cref="Name"/> unless the transform gives one.</summary>
    string Label => Name;

    /// <summary>Throws <see cref="ArgumentException"/> when <paramref name="step"/>'s value or options are not ones it takes (checked when a pipeline is parsed).</summary>
    void Check(ImageTransformStep step);

    /// <summary>The image after this step (a new image, or <paramref name="image"/> itself when nothing changes).</summary>
    ImageData Apply(ImageData image, ImageTransformStep step);

    /// <summary>
    /// Its inputs, for a program that offers them as controls: the value (key "") and each option, with its kind and
    /// range (the values to start from are the program's); none unless the transform describes them.
    /// </summary>
    IReadOnlyList<ImageTransformParameter> Parameters => [];
}

/// <summary>What kind of input an image transform's value or option is.</summary>
public enum ImageTransformInput
{
    /// <summary>A number (a factor, a radius).</summary>
    Number,

    /// <summary>A whole number (pixels, a size, a percentage).</summary>
    Integer,

    /// <summary>One of <see cref="ImageTransformParameter.Choices"/>.</summary>
    Choice,
}

/// <summary>
/// One input of an image transform (<see cref="IImageTransform.Parameters"/>): its value (<see cref="Key"/> "") or an
/// option, how it is entered and its range. What value to start from is the program's choice, not the transform's.
/// </summary>
/// <param name="Key">"" for the step's value (<c>contrast=1.5</c>), else the option's key (<c>resample</c>).</param>
/// <param name="Label">A short name for people.</param>
/// <param name="Input">How it is entered.</param>
public sealed record ImageTransformParameter(string Key, string Label, ImageTransformInput Input)
{
    /// <summary>The smallest value taken, for numbers.</summary>
    public double? Min { get; init; }

    /// <summary>The largest value taken, for numbers.</summary>
    public double? Max { get; init; }

    /// <summary>A sensible increment for a number control.</summary>
    public double? Step { get; init; }

    /// <summary>The values taken, for <see cref="ImageTransformInput.Choice"/>.</summary>
    public IReadOnlyList<string> Choices { get; init; } = [];

    /// <summary>Whether it may be left out (the transform then does what its summary says, Otsu's threshold for binarize).</summary>
    public bool Optional { get; init; }

    /// <summary>One line on what it changes.</summary>
    public string? Help { get; init; }
}

/// <summary>
/// One step of a pipeline: a transform's name, its value (<c>1024</c> in <c>max_width=1024</c>; null when none is given)
/// and its options (<c>resample=bicubic</c>). Immutable.
/// </summary>
public sealed class ImageTransformStep
{
    private readonly OrderedNames<string> _options;                             // sorted by key, a key given again taking the new value

    /// <summary>The step <paramref name="name"/> with <paramref name="value"/> and <paramref name="options"/> (keys ignore case).</summary>
    public ImageTransformStep(string name, string? value = null, IEnumerable<KeyValuePair<string, string>>? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        Name = name.Trim().ToLowerInvariant();
        Value = value?.Trim();
        var given = new List<KeyValuePair<string, string>>(options is not null && options.TryGetNonEnumeratedCount(out int known) ? known : 0);
        foreach (var (key, text) in options ?? [])
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(key);
            given.Add(KeyValuePair.Create(key.Trim().ToLowerInvariant(), text?.Trim() ?? throw new ArgumentException($"The option '{key}' of {Name} has no value.", nameof(options))));
        }

        _options = OrderedNames<string>.SortedIgnoringCase(given);
    }

    /// <summary>The transform's name (lower case).</summary>
    public string Name { get; }

    /// <summary>The value, as written; null when the step has none.</summary>
    public string? Value { get; }

    /// <summary>The options, by key (lower case).</summary>
    public IReadOnlyDictionary<string, string> Options => _options;

    /// <summary>This step with the option <paramref name="key"/> set to <paramref name="value"/>.</summary>
    public ImageTransformStep With(string key, string value) => new(Name, Value, _options.Append(KeyValuePair.Create(key, value)));

    /// <summary>The value as a finite number; <paramref name="otherwise"/> when there is none (null: a value is required).</summary>
    /// <exception cref="ArgumentException">No value where one is required, or a value that is not a finite number.</exception>
    public double Number(double? otherwise = null) => Value is null or ""
        ? otherwise ?? throw new ArgumentException($"{Name} needs a value ({Name}=NUMBER).")
        : double.TryParse(Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v) ? v
        : throw new ArgumentException($"{Name} takes a number, not '{Value}'.");

    /// <summary>The value as a whole number; <paramref name="otherwise"/> when there is none (null: a value is required).</summary>
    /// <exception cref="ArgumentException">No value where one is required, or a value that is not a whole number.</exception>
    public int Integer(int? otherwise = null) => Value is null or ""
        ? otherwise ?? throw new ArgumentException($"{Name} needs a value ({Name}=N).")
        : int.TryParse(Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v
        : throw new ArgumentException($"{Name} takes a whole number, not '{Value}'.");

    /// <summary>The option <paramref name="key"/>, or <paramref name="otherwise"/> when not given.</summary>
    public string? Option(string key, string? otherwise = null) => _options.TryGetValue(key, out var v) ? v : otherwise;

    /// <summary>Throws unless the step has no value.</summary>
    /// <exception cref="ArgumentException">The step has a value.</exception>
    public void ThrowIfValue()
    {
        if (!string.IsNullOrEmpty(Value))
        {
            throw new ArgumentException($"{Name} takes no value (given '{Value}').");
        }
    }

    /// <summary>Throws unless every option is one of <paramref name="keys"/>, naming them.</summary>
    /// <exception cref="ArgumentException">An option is not in <paramref name="keys"/>.</exception>
    public void ThrowIfUnknownOptions(IReadOnlyCollection<string> keys)
    {
        ArgumentNullException.ThrowIfNull(keys);
        foreach (string key in _options.Keys)
        {
            if (!keys.Contains(key, StringComparer.OrdinalIgnoreCase))
            {
                throw new ArgumentException(keys.Count == 0
                    ? $"The image transform {Name} takes no options (given '{key}')."
                    : $"The image transform {Name} does not take '{key}'; it takes: {string.Join(", ", keys)}.");
            }
        }
    }

    /// <summary>As a pipeline writes it: <c>name</c>, <c>name=value</c>, then <c>,key=value</c> per option.</summary>
    public override string ToString()
    {
        var text = new StringBuilder(Name);
        if (!string.IsNullOrEmpty(Value))
        {
            text.Append('=').Append(Value);
        }

        foreach (var (key, value) in _options)
        {
            text.Append(',').Append(key).Append('=').Append(value);
        }

        return text.ToString();
    }

    /// <inheritdoc />
    public override bool Equals(object? obj) => obj is ImageTransformStep other && other.ToString() == ToString();

    /// <inheritdoc />
    public override int GetHashCode() => StringComparer.Ordinal.GetHashCode(ToString());
}

/// <summary>
/// Image transforms in the order they run, each step with the transform that runs it. Written as text,
/// comma-separated: <c>grayscale,max_width=1024,contrast=1.5</c>; an item whose name is an option of the step before it
/// (<c>max_width=1024,resample=bicubic</c>) belongs to that step. As JSON: that text, or an array whose items are such
/// texts or objects <c>{"name": "max_width", "value": 1024, "resample": "lanczos"}</c>. The names are resolved by the
/// caller (Idrak.Imaging's <c>LibraryImageTransforms</c>: the transforms handed over first, then the library's); an
/// unknown name or option is an <see cref="ArgumentException"/> naming what there is. Immutable; equal when their text is.
/// </summary>
public sealed class ImageTransformPipeline : IEquatable<ImageTransformPipeline>
{
    private readonly IImageTransform[] _transforms;

    /// <summary>The steps <paramref name="steps"/>, each run by its transform, checked: its options, then its value.</summary>
    /// <exception cref="ArgumentException">A transform not of its step's name, or one that refuses its step's value or options.</exception>
    public ImageTransformPipeline(IEnumerable<(ImageTransformStep Step, IImageTransform Transform)> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);
        var pairs = steps.ToArray();
        Steps = Array.AsReadOnly(pairs.Select(p => p.Step).ToArray());
        _transforms = pairs.Select(p => p.Transform).ToArray();
        for (int i = 0; i < pairs.Length; i++)
        {
            var (step, transform) = pairs[i];
            ArgumentNullException.ThrowIfNull(step);
            ArgumentNullException.ThrowIfNull(transform);
            if (!step.Name.Equals(transform.Name, StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"The step {step.Name} is given the image transform {transform.Name}.", nameof(steps));
            }

            step.ThrowIfUnknownOptions(transform.Keys);
            transform.Check(step);
        }
    }

    /// <summary>No steps: images as decoded.</summary>
    public static ImageTransformPipeline Empty { get; } = new([]);

    /// <summary>The steps, in order.</summary>
    public IReadOnlyList<ImageTransformStep> Steps { get; }

    /// <summary>The transform of each step, in order.</summary>
    public IReadOnlyList<IImageTransform> Transforms => _transforms;

    /// <summary>Whether there are no steps.</summary>
    public bool IsEmpty => Steps.Count == 0;

    /// <summary>
    /// The pipeline written as text (see the class), each name resolved by <paramref name="transformOf"/> (null when
    /// there is none of that name); null, empty or "none" give <see cref="Empty"/>.
    /// </summary>
    /// <exception cref="ArgumentException">An unknown transform or option, a bad value, or an item that is not NAME or NAME=VALUE.</exception>
    public static ImageTransformPipeline Parse(string? text, Func<string, IImageTransform?> transformOf, Func<string>? known = null)
    {
        ArgumentNullException.ThrowIfNull(transformOf);
        if (string.IsNullOrWhiteSpace(text) || text.Trim().Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            return Empty;
        }

        var steps = new List<(string Name, string? Value, List<KeyValuePair<string, string>> Options, IImageTransform Transform)>();
        foreach (string raw in text.Split(','))
        {
            string item = raw.Trim();
            if (item.Length == 0)
            {
                continue;
            }

            int at = item.IndexOf('=', StringComparison.Ordinal);
            string name = (at < 0 ? item : item[..at]).Trim().ToLowerInvariant();
            string? value = at < 0 ? null : item[(at + 1)..].Trim();
            if (name.Length == 0)
            {
                throw new ArgumentException($"An image transform is NAME or NAME=VALUE (such as contrast=1.5), not '{item}'.");
            }

            if (transformOf(name) is { } transform)
            {
                steps.Add((name, value, [], transform));
                continue;
            }

            if (steps.Count > 0 && value is not null && steps[^1].Transform.Keys.Contains(name, StringComparer.OrdinalIgnoreCase))
            {
                steps[^1].Options.Add(KeyValuePair.Create(name, value));
                continue;
            }

            string after = steps.Count > 0 && steps[^1].Transform.Keys is { Count: > 0 } keys
                ? $"; after {steps[^1].Name} it can also be one of its options: {string.Join(", ", keys)}" : "";
            throw new ArgumentException($"Unknown image transform '{name}': not registered{(known is null ? "" : $" ({known()})")}{after}.");
        }

        return new ImageTransformPipeline(steps.Select(s => (new ImageTransformStep(s.Name, s.Value, s.Options), s.Transform)));
    }

    /// <summary>
    /// The pipeline in JSON: null, a string (as <see cref="Parse"/>), or an array of strings and objects
    /// (<c>{"name", "value", ...options}</c>), each name resolved by <paramref name="transformOf"/>.
    /// </summary>
    /// <exception cref="ArgumentException">An unknown transform or option, a bad value, or JSON of another shape.</exception>
    public static ImageTransformPipeline FromJson(JsonNode? json, Func<string, IImageTransform?> transformOf, Func<string>? known = null)
    {
        ArgumentNullException.ThrowIfNull(transformOf);
        switch (json)
        {
            case null:
                return Empty;
            case JsonValue value when value.GetValueKind() == JsonValueKind.String:
                return Parse(value.GetValue<string>(), transformOf, known);
            case JsonArray array:
            {
                var steps = new List<(ImageTransformStep, IImageTransform)>();
                foreach (var item in array)
                {
                    if (item is JsonValue text && text.GetValueKind() == JsonValueKind.String)
                    {
                        var parsed = Parse(text.GetValue<string>(), transformOf, known);
                        for (int i = 0; i < parsed.Steps.Count; i++)
                        {
                            steps.Add((parsed.Steps[i], parsed._transforms[i]));
                        }
                    }
                    else if (item is JsonObject step)
                    {
                        string name = step["name"] is JsonValue n && n.GetValueKind() == JsonValueKind.String ? n.GetValue<string>()
                            : throw new ArgumentException($"An image transform object needs a \"name\": {step.ToJsonString()}.");
                        var options = step.Where(p => p.Key is not "name" and not "value" && p.Value is not null)
                            .Select(p => KeyValuePair.Create(p.Key, Text(p.Value!, p.Key))).ToList();
                        var transform = transformOf(name.Trim().ToLowerInvariant())
                                        ?? throw new ArgumentException($"Unknown image transform '{name}': not registered{(known is null ? "" : $" ({known()})")}.");
                        steps.Add((new ImageTransformStep(name, step["value"] is { } v ? Text(v, "value") : null, options), transform));
                    }
                    else
                    {
                        throw new ArgumentException($"An image transform is a string or an object, not {item?.ToJsonString() ?? "null"}.");
                    }
                }

                return new ImageTransformPipeline(steps);
            }

            default:
                throw new ArgumentException($"Image transforms are a string or an array, not {json.ToJsonString()}.");
        }

        static string Text(JsonNode node, string key) => node.GetValueKind() switch
        {
            JsonValueKind.String => node.GetValue<string>(),
            JsonValueKind.Number => node.ToJsonString(),
            JsonValueKind.True => "true",
            JsonValueKind.False => "false",
            var kind => throw new ArgumentException($"The image transform's '{key}' is {kind.ToString().ToLowerInvariant()}: give a string, a number or true/false."),
        };
    }

    /// <summary>This pipeline's steps, then <paramref name="next"/>'s.</summary>
    public ImageTransformPipeline Then(ImageTransformPipeline? next) =>
        next is null || next.IsEmpty ? this : IsEmpty ? next
            : new ImageTransformPipeline(Steps.Select((s, i) => (s, _transforms[i])).Concat(next.Steps.Select((s, i) => (s, next._transforms[i]))));

    /// <summary>Whether a step is the transform <paramref name="name"/>.</summary>
    public bool Contains(string name) => Steps.Any(s => s.Name.Equals(name, StringComparison.OrdinalIgnoreCase));

    /// <summary>The image after every step, in order.</summary>
    public ImageData Apply(ImageData image)
    {
        ArgumentNullException.ThrowIfNull(image);
        for (int i = 0; i < _transforms.Length; i++)
        {
            image = _transforms[i].Apply(image, Steps[i]);
        }

        return image;
    }

    /// <summary>The pipeline as JSON text (a string; null when empty).</summary>
    public JsonNode? ToJson() => IsEmpty ? null : JsonValue.Create(ToString());

    /// <summary>The steps written as text, comma-separated; "" when empty.</summary>
    public override string ToString() => string.Join(",", Steps);

    /// <inheritdoc />
    public bool Equals(ImageTransformPipeline? other) => other is not null && other.ToString() == ToString();

    /// <inheritdoc />
    public override bool Equals(object? obj) => Equals(obj as ImageTransformPipeline);

    /// <inheritdoc />
    public override int GetHashCode() => StringComparer.Ordinal.GetHashCode(ToString());
}

/// <summary>
/// The image transforms. The library's (Idrak.Imaging's <c>LibraryImageTransforms</c>, Pillow's operations byte for
/// byte): <c>grayscale</c>, <c>max_width</c>, <c>max_height</c>, <c>scale</c>, <c>pad</c>, <c>contrast</c>,
/// <c>brightness</c>, <c>sharpness</c>, <c>autocontrast</c>, <c>equalize</c>, <c>gamma</c>, <c>blur</c>,
/// <c>unsharp</c>, <c>median</c>, <c>min_filter</c>, <c>max_filter</c>, <c>binarize</c>, <c>invert</c>, <c>jpeg</c>.
/// A pipeline names them as text (<see cref="ImageTransformPipeline"/>), the caller's own asked before them.
/// </summary>
public static class ImageTransforms
{
    /// <summary>The transform that turns an image grey: "grayscale".</summary>
    public const string Grayscale = "grayscale";
}
