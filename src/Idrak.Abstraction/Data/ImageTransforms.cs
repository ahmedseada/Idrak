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
/// re-encode it): decoded pixels in, decoded pixels out. Register one with <see cref="ImageTransforms.Register"/>; a
/// pipeline (<see cref="ImageTransformPipeline"/>) names transforms in the order they run. The library's are Pillow's
/// operations, byte for byte (core registers them): <c>grayscale</c>, <c>max_width</c>, <c>max_height</c>, <c>scale</c>,
/// <c>pad</c>, <c>contrast</c>, <c>brightness</c>, <c>sharpness</c>, <c>autocontrast</c>, <c>equalize</c>, <c>gamma</c>,
/// <c>blur</c>, <c>unsharp</c>, <c>median</c>, <c>min_filter</c>, <c>max_filter</c>, <c>binarize</c>, <c>invert</c>,
/// <c>jpeg</c>; and scan degradations for pages made to look scanned (Idrak.Imaging): <c>rotate</c>, <c>perspective</c>,
/// <c>noise</c>, <c>speckle</c>, <c>dropout</c>, <c>fade</c>, <c>tint</c>, <c>stain</c>, <c>lowres</c>, <c>bleed</c>, and what
/// happens to a paper: <c>wrinkle</c>, <c>fold</c>, <c>smudge</c>, <c>blot</c>, <c>strike</c>, <c>underline</c>, <c>cross</c>, <c>scribble</c>,
/// <c>highlight</c>, <c>tear</c>, <c>holes</c>, <c>scratch</c>, <c>shadow</c>, <c>streak</c>, <c>light</c>, <c>curl</c>, and to its
/// letters: <c>ink-weight</c>, <c>stretch</c>, <c>glyph-ink</c>, <c>glyph-jitter</c>, <c>dot-loss</c>, <c>char-loss</c> (mixed by
/// <see cref="ScanProfiles"/>). Each describes its inputs (<see cref="Parameters"/>), so a program can offer them without knowing the
/// transform. A transform knows nothing of
/// models: a fine-tune that wants its scans prepared a certain way is given a pipeline by the application.
/// </summary>
/// <remarks>
/// Its <see cref="IKind.Name"/> is what a pipeline uses (<c>contrast</c>; names compare ignoring case), its
/// <see cref="IKind.Summary"/> one line on what it does and what its value is, and its <see cref="IConfigurableKind.Keys"/>
/// the option keys it takes besides its value (<c>resample</c> for a resize; none for most).
/// </remarks>
public interface IImageTransform : IConfigurableKind
{

    /// <summary>Throws <see cref="ArgumentException"/> when <paramref name="step"/>'s value or options are not ones it takes (checked when a pipeline is parsed).</summary>
    void Check(ImageTransformStep step);

    /// <summary>The image after this step (a new image, or <paramref name="image"/> itself when nothing changes).</summary>
    ImageData Apply(ImageData image, ImageTransformStep step);

    /// <summary>
    /// Where what <paramref name="before"/> shows at a point (pixels, from its top-left corner) stands on
    /// <paramref name="after"/>, the image <see cref="Apply"/> made of it: at the same share of its width and height, unless
    /// the transform moves what the image shows (a turn). For the places of what is drawn on a page to follow its look.
    /// </summary>
    (float X, float Y) Moved((float X, float Y) point, ImageData before, ImageData after, ImageTransformStep step)
    {
        ArgumentNullException.ThrowIfNull(before);
        ArgumentNullException.ThrowIfNull(after);
        return (point.X * after.Width / before.Width, point.Y * after.Height / before.Height);
    }

    /// <summary>
    /// <see cref="Moved"/> for many points at once, each put where it
    /// went: for a transform that has something to work out before the first (where a crease runs, which letter a point is on).
    /// </summary>
    void MovedAll(Span<(float X, float Y)> points, ImageData before, ImageData after, ImageTransformStep step)
    {
        foreach (ref var point in points)
        {
            point = Moved(point, before, after, step);
        }
    }

    /// <summary>
    /// Whether <see cref="Moved"/> says where things stand after
    /// <paramref name="step"/>. A transform that moves what an image shows and cannot say where to answers false: places on the
    /// image are then unknown (<see cref="ImageTransformPipeline.Unfollowed"/>), and never told wrong.
    /// </summary>
    bool Follows(ImageTransformStep step) => true;

    /// <summary>A short name for people ("Thicken dark strokes"); <see cref="IKind.Name"/> unless the transform gives one.</summary>
    string Label => Name;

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
    private readonly SortedDictionary<string, string> _options;

    /// <summary>The step <paramref name="name"/> with <paramref name="value"/> and <paramref name="options"/> (keys ignore case).</summary>
    public ImageTransformStep(string name, string? value = null, IEnumerable<KeyValuePair<string, string>>? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        Name = name.Trim().ToLowerInvariant();
        Value = value?.Trim();
        _options = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (key, text) in options ?? [])
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(key);
            _options[key.Trim().ToLowerInvariant()] = text?.Trim() ?? throw new ArgumentException($"The option '{key}' of {Name} has no value.", nameof(options));
        }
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
/// Image transforms in the order they run, each a registered <see cref="IImageTransform"/>. Written as text,
/// comma-separated: <c>grayscale,max_width=1024,contrast=1.5</c>; an item whose name is an option of the step before it
/// (<c>max_width=1024,resample=bicubic</c>) belongs to that step. As JSON: that text, or an array whose items are such
/// texts or objects <c>{"name": "max_width", "value": 1024, "resample": "lanczos"}</c>. An unknown name or option is an
/// <see cref="ArgumentException"/> naming what is registered. Immutable; equal when their text is.
/// </summary>
public sealed class ImageTransformPipeline : IEquatable<ImageTransformPipeline>
{
    /// <summary>The steps <paramref name="steps"/>, checked against the registry.</summary>
    /// <exception cref="ArgumentException">A step names no registered transform, or one that refuses its value or options.</exception>
    public ImageTransformPipeline(IEnumerable<ImageTransformStep> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);
        Steps = [.. steps];
        foreach (var step in Steps)
        {
            var transform = ImageTransforms.Get(step.Name);
            step.ThrowIfUnknownOptions(transform.Keys);
            transform.Check(step);
        }
    }

    /// <summary>No steps: images as decoded.</summary>
    public static ImageTransformPipeline Empty { get; } = new([]);

    /// <summary>The steps, in order.</summary>
    public IReadOnlyList<ImageTransformStep> Steps { get; }

    /// <summary>Whether there are no steps.</summary>
    public bool IsEmpty => Steps.Count == 0;

    /// <summary>The pipeline written as text (see the class); null, empty or "none" give <see cref="Empty"/>.</summary>
    /// <exception cref="ArgumentException">An unknown transform or option, a bad value, or an item that is not NAME or NAME=VALUE.</exception>
    public static ImageTransformPipeline Parse(string? text)
    {
        if (string.IsNullOrWhiteSpace(text) || text.Trim().Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            return Empty;
        }

        var steps = new List<(string Name, string? Value, List<KeyValuePair<string, string>> Options)>();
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

            if (ImageTransforms.Find(name) is not null)
            {
                steps.Add((name, value, []));
                continue;
            }

            if (steps.Count > 0 && value is not null && ImageTransforms.Get(steps[^1].Name).Keys.Contains(name, StringComparer.OrdinalIgnoreCase))
            {
                steps[^1].Options.Add(KeyValuePair.Create(name, value));
                continue;
            }

            string after = steps.Count > 0 && ImageTransforms.Get(steps[^1].Name).Keys is { Count: > 0 } keys
                ? $"; after {steps[^1].Name} it can also be one of its options: {string.Join(", ", keys)}" : "";
            throw new ArgumentException($"Unknown image transform '{name}' (registered: {string.Join(", ", ImageTransforms.Names)}{after}).");
        }

        return new ImageTransformPipeline(steps.Select(s => new ImageTransformStep(s.Name, s.Value, s.Options)));
    }

    /// <summary>
    /// The pipeline in JSON: null, a string (as <see cref="Parse"/>), or an array of strings and objects
    /// (<c>{"name", "value", ...options}</c>).
    /// </summary>
    /// <exception cref="ArgumentException">An unknown transform or option, a bad value, or JSON of another shape.</exception>
    public static ImageTransformPipeline FromJson(JsonNode? json)
    {
        switch (json)
        {
            case null:
                return Empty;
            case JsonValue value when value.GetValueKind() == JsonValueKind.String:
                return Parse(value.GetValue<string>());
            case JsonArray array:
            {
                var steps = new List<ImageTransformStep>();
                foreach (var item in array)
                {
                    if (item is JsonValue text && text.GetValueKind() == JsonValueKind.String)
                    {
                        steps.AddRange(Parse(text.GetValue<string>()).Steps);
                    }
                    else if (item is JsonObject step)
                    {
                        string name = step["name"] is JsonValue n && n.GetValueKind() == JsonValueKind.String ? n.GetValue<string>()
                            : throw new ArgumentException($"An image transform object needs a \"name\": {step.ToJsonString()}.");
                        var options = step.Where(p => p.Key is not "name" and not "value" && p.Value is not null)
                            .Select(p => KeyValuePair.Create(p.Key, Text(p.Value!, p.Key))).ToList();
                        if (ImageTransforms.Find(name) is null)
                        {
                            throw new ArgumentException($"Unknown image transform '{name}' (registered: {string.Join(", ", ImageTransforms.Names)}).");
                        }

                        steps.Add(new ImageTransformStep(name, step["value"] is { } v ? Text(v, "value") : null, options));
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
        next is null || next.IsEmpty ? this : IsEmpty ? next : new ImageTransformPipeline(Steps.Concat(next.Steps));

    /// <summary>Whether a step is the transform <paramref name="name"/>.</summary>
    public bool Contains(string name) => Steps.Any(s => s.Name.Equals(name, StringComparison.OrdinalIgnoreCase));

    /// <summary>The image after every step, in order (the registered transforms at the time of the call).</summary>
    public ImageData Apply(ImageData image)
    {
        ArgumentNullException.ThrowIfNull(image);
        foreach (var step in Steps)
        {
            image = ImageTransforms.Get(step.Name).Apply(image, step);
        }

        return image;
    }

    /// <summary>
    /// <see cref="Apply(ImageData)"/>, with <paramref name="points"/> of the image (pixels) moved to where what they show stands
    /// after every step (<see cref="IImageTransform.Moved"/>).
    /// </summary>
    public ImageData Apply(ImageData image, Span<(float X, float Y)> points)
    {
        ArgumentNullException.ThrowIfNull(image);
        foreach (var step in Steps)
        {
            var transform = ImageTransforms.Get(step.Name);
            var after = transform.Apply(image, step);
            transform.MovedAll(points, image, after, step);
            image = after;
        }

        return image;
    }

    /// <summary>The names of the steps that move what an image shows and cannot say where to (<see cref="IImageTransform.Follows"/>), once each: places are not known after them.</summary>
    public IReadOnlyList<string> Unfollowed => [.. Steps.Where(s => !ImageTransforms.Get(s.Name).Follows(s)).Select(s => s.Name).Distinct(StringComparer.OrdinalIgnoreCase)];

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
/// The image transforms a pipeline can name, by name (ignoring case). The library's (core registers them as library
/// defaults, Pillow's operations byte for byte): <c>grayscale</c>, <c>max_width</c>, <c>max_height</c>,
/// <c>contrast</c>, <c>brightness</c>, <c>sharpness</c>, <c>autocontrast</c>, <c>invert</c>, <c>jpeg</c>. Register another with
/// <see cref="Register"/>; one of a library name shadows the library's, which <see cref="Unregister"/> brings back.
/// </summary>
public static class ImageTransforms
{
    private static readonly SlotTable<string, IImageTransform> Table =
        new(nameof(ImageTransforms), (slot, app, library) => new GuardedTransform(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static ImageTransforms() => LibraryDefaults.Ensure(typeof(ImageTransforms));

    /// <summary>Registers <paramref name="transform"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IImageTransform transform)
    {
        ArgumentNullException.ThrowIfNull(transform);
        ArgumentException.ThrowIfNullOrWhiteSpace(transform.Name);
        if (transform.Name.Contains(',') || transform.Name.Contains('='))
        {
            throw new ArgumentException($"An image transform's name has no ',' or '=' ('{transform.Name}').", nameof(transform));
        }

        Table.Register(transform.Name, transform, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's transform <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The transform registered as <paramref name="name"/>, or null.</summary>
    public static IImageTransform? Find(string name) => Table.Find(name);

    /// <summary>The transform registered as <paramref name="name"/>.</summary>
    /// <exception cref="ArgumentException">None is: the message names the registered ones.</exception>
    public static IImageTransform Get(string name) => Table.Find(name)
        ?? throw new ArgumentException($"Unknown image transform '{name}' (registered: {string.Join(", ", Names)}); add one with ImageTransforms.Register.");

    /// <summary>The library's transform <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IImageTransform? Default(string name) => Table.Default(name);

    /// <summary>Who registered the transform <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>What happens when the app's transform <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set; <see cref="SlotPolicy.FallBack"/> retries on the library's).</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered transform as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Values.Select(t => $"{t.Name}: {t.Summary}"));

    private sealed class GuardedTransform(Slot slot, IImageTransform app, IImageTransform library) : IImageTransform
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public IReadOnlySet<string> Keys => app.Keys;

        public string Label => app.Label;

        public IReadOnlyList<ImageTransformParameter> Parameters => app.Parameters;

        public void Check(ImageTransformStep step) => app.Check(step);

        public (float X, float Y) Moved((float X, float Y) point, ImageData before, ImageData after, ImageTransformStep step) =>
            slot.Call(() => app.Moved(point, before, after, step), () => library.Moved(point, before, after, step), (a, b) => Comparisons.Close(a.X, b.X, 1e-3f) && Comparisons.Close(a.Y, b.Y, 1e-3f) ? null : $"{a}, the override's {b}");

        public void MovedAll(Span<(float X, float Y)> points, ImageData before, ImageData after, ImageTransformStep step)
        {
            var from = points.ToArray();
            (float X, float Y)[] By(IImageTransform transform)
            {
                var moved = ((float X, float Y)[])from.Clone();
                transform.MovedAll(moved, before, after, step);
                return moved;
            }

            slot.Call(() => By(app), () => By(library), (a, b) => a.Zip(b).All(p => Comparisons.Close(p.First.X, p.Second.X, 1e-3f) && Comparisons.Close(p.First.Y, p.Second.Y, 1e-3f)) ? null : "the points stand elsewhere").CopyTo(points);
        }

        public bool Follows(ImageTransformStep step) => app.Follows(step);

        public ImageData Apply(ImageData image, ImageTransformStep step) => slot.Call(() => app.Apply(image, step), () => library.Apply(image, step),
            (a, b) => Comparisons.Exact((a.Channels, a.Height, a.Width), (b.Channels, b.Height, b.Width)) ?? Comparisons.Difference(a.Pixels, b.Pixels, 1e-6f));
    }
}
