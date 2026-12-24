// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Idrak.Abstraction.Data;

/// <summary>
/// One drawing step of a page's shapes (a line, a box, a grid, a circle, ...): pure geometry, it never touches pixels.
/// Given its step (<see cref="ShapeStep"/>: its value and options) and the box it is placed in (<see cref="ShapeContext"/>), it plans what to draw as data (<see cref="ShapePlan"/>): ideal paths a pen strokes, filled
/// areas, and the regions it makes for text.
/// </summary>
/// <remarks>
/// Its <see cref="Name"/> is what a pipeline uses (<c>grid</c>; names compare ignoring case), its <see cref="Keys"/> the
/// option keys it takes besides the ones every shape takes (<see cref="Shapes.CommonKeys"/>), and its
/// <see cref="WholeKeys"/> the ones a profile's range is drawn whole for. The same step and context give the same plan.
/// </remarks>
public interface IShape
{
    /// <summary>The shape's name, as a pipeline or a profile names it (<c>grid</c>; names compare ignoring case).</summary>
    string Name { get; }

    /// <summary>
    /// The option keys it takes besides the ones every shape takes (<see cref="Shapes.CommonKeys"/>): an option of
    /// another key is refused naming them, when a pipeline or a profile is parsed. Null (the default): any option, the
    /// shape's own <see cref="Check"/> refusing a bad value.
    /// </summary>
    IReadOnlyCollection<string>? Keys => null;

    /// <summary>
    /// The keys ("" for the value) whose ranges a shape profile draws as whole numbers (a count of sides or points); the
    /// others are drawn with fractions. None by default.
    /// </summary>
    IReadOnlyCollection<string> WholeKeys => [];

    /// <summary>Throws <see cref="ArgumentException"/> when <paramref name="step"/>'s value or own options are not ones it takes (checked when a pipeline is parsed).</summary>
    void Check(ShapeStep step);

    /// <summary>What to draw for <paramref name="step"/> in <paramref name="context"/>'s box (already placed by the step's <c>at</c>, <c>size</c> and <c>margin</c>).</summary>
    ShapePlan Plan(ShapeStep step, ShapeContext context);
}

/// <summary>
/// Where a shape is planned: its box (pixels), the reading direction ("start" is the right side of a right-to-left
/// page), the text it is drawn for (its size and line height, its lines and the most units, whitespace-separated
/// tokens, on one line, for sizes set to <c>auto</c>), the stroke width and a seed.
/// </summary>
public sealed record ShapeContext
{
    /// <summary>The box's left edge.</summary>
    public float X { get; init; }

    /// <summary>The box's top edge.</summary>
    public float Y { get; init; }

    /// <summary>The box's width.</summary>
    public float Width { get; init; }

    /// <summary>The box's height.</summary>
    public float Height { get; init; }

    /// <summary>Whether the page reads right to left (its start side is the right).</summary>
    public bool RightToLeft { get; init; }

    /// <summary>
    /// Whether a shape may grow below the box when the text needs more height than it has (rows of text on a page that
    /// grows); otherwise every region stays inside the box.
    /// </summary>
    public bool GrowsDown { get; init; }

    /// <summary>The text's size, in pixels per em.</summary>
    public float TextSize { get; init; } = 24;

    /// <summary>The distance between the text's baselines, in pixels.</summary>
    public float LineHeight { get; init; } = 30;

    /// <summary>The text's lines.</summary>
    public int Lines { get; init; } = 1;

    /// <summary>The most units (whitespace-separated tokens) on one line of the text.</summary>
    public int MostUnits { get; init; } = 1;

    /// <summary>The stroke's width, in pixels (a path's own <see cref="ShapePath.Width"/> is a factor of it).</summary>
    public float StrokeWidth { get; init; } = 2;

    /// <summary>The seed of the shape's own choices (a range drawn per shape).</summary>
    public int Seed { get; init; }

    /// <summary>The most a curve flattened to a polyline may stray from the true curve, in pixels.</summary>
    public float Flatness { get; init; } = 0.25f;

    /// <summary>The box's right edge.</summary>
    public float Right => X + Width;

    /// <summary>The box's bottom edge.</summary>
    public float Bottom => Y + Height;

    /// <summary>The x of a share of the box's width counted from its start side (the right of a right-to-left page).</summary>
    public float XAt(float share) => RightToLeft ? X + Width - share * Width : X + share * Width;

    /// <summary>The y of a share of the box's height counted from its top.</summary>
    public float YAt(float share) => Y + share * Height;

    /// <summary>
    /// This context with the box <paramref name="step"/>'s common options ask for inside this one: <c>at=X:Y</c> and
    /// <c>size=W:H</c> (shares of this box, X from its start side), then <c>margin</c> (a share of the smaller side) kept
    /// inside on every side.
    /// </summary>
    /// <exception cref="ArgumentException">A bad <c>at</c>, <c>size</c> or <c>margin</c>.</exception>
    public ShapeContext Place(ShapeStep step)
    {
        ArgumentNullException.ThrowIfNull(step);
        var (ax, ay) = step.At();
        var (sw, sh) = step.Size();
        float w = Width * sw, h = Height * sh;
        float x = RightToLeft ? X + Width - (ax + sw) * Width : X + ax * Width;
        float y = Y + ay * Height;
        float m = step.Margin() * Math.Min(w, h);
        return this with { X = x + m, Y = y + m, Width = Math.Max(0, w - 2 * m), Height = Math.Max(0, h - 2 * m) };
    }
}

/// <summary>A region a shape makes for text: its group (a row: one line of text fills a group), its place in the group in reading order, and its box (pixels).</summary>
/// <param name="Group">The group: regions one line of text fills (a grid's row; a box's or a circle's own).</param>
/// <param name="Index">Its place in the group, in reading order, from 0 (a grid's column from the start side).</param>
/// <param name="X">Its left edge.</param>
/// <param name="Y">Its top edge.</param>
/// <param name="Width">Its width.</param>
/// <param name="Height">Its height.</param>
public readonly record struct ShapeRegion(int Group, int Index, float X, float Y, float Width, float Height)
{
    /// <summary>
    /// Whether it holds wrapped paragraphs (a step's <c>holds=paragraphs</c>, a <c>text</c> step) rather than one line of
    /// units: its text is a step's lines, each a paragraph, wrapped to its width; each drawn paragraph is one line of the
    /// page's text.
    /// </summary>
    public bool Paragraphs { get; init; }

    /// <summary>Whether it is the ellipse inscribed in its box (a circle's or an ellipse's): paragraph lines are shortened to fit it at each line's height.</summary>
    public bool Round { get; init; }
}

/// <summary>
/// An ideal path a pen strokes: a polyline of points (pixels), open or closed, its width (a factor of the stroke
/// width), its dash pattern and its tone.
/// </summary>
public sealed class ShapePath
{
    /// <summary>The path through <paramref name="points"/> (x, y pairs in pixels; used directly, not copied).</summary>
    /// <param name="points">The points, x then y, at least one point.</param>
    /// <param name="closed">Whether the last point joins the first.</param>
    /// <param name="width">Its width, a factor of the stroke width (above 0).</param>
    /// <param name="dash">Its dash pattern in stroke widths: on, off, on, off, ...; an "on" of 0 is a dot; empty or null for a solid line.</param>
    /// <param name="tone">How dark it is drawn, a share of the ink (0 to 1).</param>
    /// <exception cref="ArgumentException">No point, an odd count, a width not above 0, a tone outside 0 to 1, or a dash pattern of an odd count or with a negative length.</exception>
    public ShapePath(float[] points, bool closed = false, float width = 1, float[]? dash = null, float tone = 1)
    {
        ArgumentNullException.ThrowIfNull(points);
        if (points.Length < 2 || points.Length % 2 != 0)
        {
            throw new ArgumentException($"A path is x, y pairs, at least one point; {points.Length} values are given.", nameof(points));
        }

        if (!(width > 0) || !(tone is >= 0 and <= 1))
        {
            throw new ArgumentException($"A path's width is above 0 ({width}) and its tone from 0 to 1 ({tone}).", nameof(width));
        }

        dash ??= [];
        if (dash.Length % 2 != 0 || dash.Any(d => !(d >= 0)) || (dash.Length > 0 && dash.Sum() <= 0))
        {
            throw new ArgumentException("A dash pattern is pairs of lengths (on, off), none negative, not all zero.", nameof(dash));
        }

        Points = points;
        Closed = closed;
        Width = width;
        Dash = dash;
        Tone = tone;
    }

    /// <summary>The points, x then y, in pixels.</summary>
    public ReadOnlyMemory<float> Points { get; }

    /// <summary>How many points there are.</summary>
    public int Count => Points.Length / 2;

    /// <summary>Whether the last point joins the first.</summary>
    public bool Closed { get; }

    /// <summary>Its width, a factor of the stroke width.</summary>
    public float Width { get; }

    /// <summary>Its dash pattern in stroke widths (on, off, ...; an "on" of 0 is a dot); empty for a solid line.</summary>
    public ReadOnlyMemory<float> Dash { get; }

    /// <summary>How dark it is drawn, a share of the ink.</summary>
    public float Tone { get; }

    /// <summary>The smallest box around its points.</summary>
    public (float MinX, float MinY, float MaxX, float MaxY) Bounds() => ShapePlan.Bounds(Points.Span);
}

/// <summary>A filled area: a closed polygon (pixels) and its tone (a tint over a box, the head of an arrow).</summary>
public sealed class ShapeArea
{
    /// <summary>The area inside <paramref name="points"/> (x, y pairs in pixels, at least three points; used directly, not copied), drawn at <paramref name="tone"/> (0 to 1).</summary>
    /// <exception cref="ArgumentException">Fewer than three points, an odd count, or a tone outside 0 to 1.</exception>
    public ShapeArea(float[] points, float tone)
    {
        ArgumentNullException.ThrowIfNull(points);
        if (points.Length < 6 || points.Length % 2 != 0 || !(tone is >= 0 and <= 1))
        {
            throw new ArgumentException($"An area is at least three x, y pairs ({points.Length} values) with a tone from 0 to 1 ({tone}).", nameof(points));
        }

        Points = points;
        Tone = tone;
    }

    /// <summary>The polygon's points, x then y, in pixels.</summary>
    public ReadOnlyMemory<float> Points { get; }

    /// <summary>How dark it is filled, a share of the ink.</summary>
    public float Tone { get; }

    /// <summary>The smallest box around its points.</summary>
    public (float MinX, float MinY, float MaxX, float MaxY) Bounds() => ShapePlan.Bounds(Points.Span);
}

/// <summary>
/// A text a shape sets along a path (a ring's arc, a line across its box): the glyphs stand on the path, upright to its
/// left (above a path drawn left to right), in the order they are drawn from its first point, centred along it, at
/// <see cref="Size"/> or smaller so that the text fits the path's length and its ink stays within <see cref="Size"/> of
/// the path on either side. What it says: one of its <see cref="Words"/> (those the page's fonts can draw, read in the
/// page's direction when some are; <see cref="Pick"/> chooses), or the text the page gives its shapes (a letter's
/// name line) when it has none; whole or as its <see cref="Initials"/>. A shape's text is ornament (an emblem's, a
/// stamp's): it is not part of the page's text.
/// </summary>
public sealed class ShapeText
{
    /// <summary>The text along <paramref name="path"/> (x, y pairs in pixels, at least one point; used directly, not copied).</summary>
    /// <param name="path">The points the text stands on, x then y.</param>
    /// <param name="size">The most it is set at, in pixels per em (above 0).</param>
    /// <param name="words">The words it may say (one is drawn); none or null for the page's own text.</param>
    /// <param name="pick">Which of the words it says (of those the page can draw, counted round), from 0.</param>
    /// <param name="initials">Whether it says the first letters of the text's first three words instead of the text.</param>
    /// <param name="tone">How dark it is drawn, a share of the ink (0 to 1).</param>
    /// <exception cref="ArgumentException">No point, an odd count, a size not above 0 and finite, a negative pick, a tone outside 0 to 1, or an empty word.</exception>
    public ShapeText(float[] path, float size, IReadOnlyList<string>? words = null, int pick = 0, bool initials = false, float tone = 1)
    {
        ArgumentNullException.ThrowIfNull(path);
        if (path.Length < 2 || path.Length % 2 != 0)
        {
            throw new ArgumentException($"A text's path is x, y pairs, at least one point; {path.Length} values are given.", nameof(path));
        }

        if (!(size > 0) || !float.IsFinite(size) || pick < 0 || !(tone is >= 0 and <= 1))
        {
            throw new ArgumentException($"A text's size is above 0 ({size}), its pick not below 0 ({pick}) and its tone from 0 to 1 ({tone}).", nameof(size));
        }

        words ??= [];
        if (words.Any(string.IsNullOrWhiteSpace))
        {
            throw new ArgumentException("A text's words are not empty.", nameof(words));
        }

        Path = path;
        Size = size;
        Words = words;
        Pick = pick;
        Initials = initials;
        Tone = tone;
    }

    /// <summary>The points the text stands on, x then y, in pixels.</summary>
    public ReadOnlyMemory<float> Path { get; }

    /// <summary>How many points there are.</summary>
    public int Count => Path.Length / 2;

    /// <summary>The most it is set at, in pixels per em; its ink stays within this of the path on either side.</summary>
    public float Size { get; }

    /// <summary>The words it may say; empty for the page's own text.</summary>
    public IReadOnlyList<string> Words { get; }

    /// <summary>Which of the words it says (of those the page can draw, counted round).</summary>
    public int Pick { get; }

    /// <summary>Whether it says the first letters of the text's first three words.</summary>
    public bool Initials { get; }

    /// <summary>How dark it is drawn, a share of the ink.</summary>
    public float Tone { get; }

    /// <summary>The smallest box around where its ink may be: every point of its path and the points <see cref="Size"/> away across the path from it.</summary>
    public (float MinX, float MinY, float MaxX, float MaxY) Bounds()
    {
        var p = Path.Span;
        int n = p.Length / 2;
        float minX = float.MaxValue, minY = float.MaxValue, maxX = float.MinValue, maxY = float.MinValue;
        for (int i = 0; i < n; i++)
        {
            // Across the path at a point: the normal of the chord between its neighbours (all round for a lone point).
            int a = Math.Max(0, i - 1), b = Math.Min(n - 1, i + 1);
            float tx = p[2 * b] - p[2 * a], ty = p[2 * b + 1] - p[2 * a + 1], length = MathF.Sqrt(tx * tx + ty * ty);
            float x = p[2 * i], y = p[2 * i + 1];
            if (!(length > 0))
            {
                (minX, minY, maxX, maxY) = (MathF.Min(minX, x - Size), MathF.Min(minY, y - Size), MathF.Max(maxX, x + Size), MathF.Max(maxY, y + Size));
                continue;
            }

            float nx = -ty / length * Size, ny = tx / length * Size;
            minX = MathF.Min(minX, MathF.Min(x - nx, x + nx));
            maxX = MathF.Max(maxX, MathF.Max(x - nx, x + nx));
            minY = MathF.Min(minY, MathF.Min(y - ny, y + ny));
            maxY = MathF.Max(maxY, MathF.Max(y - ny, y + ny));
        }

        return (minX, minY, maxX, maxY);
    }
}

/// <summary>What a shape draws, as data: the ideal paths a pen strokes, the filled areas, the texts it sets along paths and the regions it makes for text.</summary>
public sealed class ShapePlan
{
    /// <summary>A plan of <paramref name="paths"/>, <paramref name="areas"/> and <paramref name="regions"/> (each list kept as given).</summary>
    public ShapePlan(IReadOnlyList<ShapePath> paths, IReadOnlyList<ShapeArea>? areas = null, IReadOnlyList<ShapeRegion>? regions = null)
    {
        ArgumentNullException.ThrowIfNull(paths);
        Paths = paths;
        Areas = areas ?? [];
        Regions = regions ?? [];
    }

    /// <summary>Nothing to draw.</summary>
    public static ShapePlan Empty { get; } = new([]);

    /// <summary>The paths, in the order they are drawn.</summary>
    public IReadOnlyList<ShapePath> Paths { get; }

    /// <summary>The filled areas, drawn before the paths.</summary>
    public IReadOnlyList<ShapeArea> Areas { get; }

    /// <summary>The regions for text, in reading order.</summary>
    public IReadOnlyList<ShapeRegion> Regions { get; }

    /// <summary>The texts it sets along paths (an emblem's name round its ring, a stamp's word), drawn after the paths; ornament, not the page's text. None unless given.</summary>
    public IReadOnlyList<ShapeText> Texts { get; init; } = [];

    /// <summary>Whether it draws nothing and makes no region.</summary>
    public bool IsEmpty => Paths.Count == 0 && Areas.Count == 0 && Regions.Count == 0 && Texts.Count == 0;

    /// <summary>A line on what it holds (counts and the box around it), for comparisons and descriptions.</summary>
    public override string ToString()
    {
        var text = new StringBuilder();
        text.Append(System.Globalization.CultureInfo.InvariantCulture, $"{Paths.Count} paths, {Areas.Count} areas, {Regions.Count} regions");
        if (Texts.Count > 0)
        {
            text.Append(System.Globalization.CultureInfo.InvariantCulture, $", {Texts.Count} texts");
        }

        foreach (var path in Paths)
        {
            var (x0, y0, x1, y1) = path.Bounds();
            text.Append(System.Globalization.CultureInfo.InvariantCulture, $"; path {path.Count}{(path.Closed ? " closed" : "")} {x0:F2},{y0:F2},{x1:F2},{y1:F2}");
        }

        foreach (var region in Regions)
        {
            text.Append(System.Globalization.CultureInfo.InvariantCulture, $"; region {region.Group}.{region.Index} {region.X:F2},{region.Y:F2} {region.Width:F2}x{region.Height:F2}");
        }

        foreach (var said in Texts)
        {
            var (x0, y0, x1, y1) = said.Bounds();
            text.Append(System.Globalization.CultureInfo.InvariantCulture,
                $"; text {said.Count} {said.Size:F2}px {x0:F2},{y0:F2},{x1:F2},{y1:F2} {(said.Words.Count == 0 ? "page" : string.Join(":", said.Words))}#{said.Pick}{(said.Initials ? " initials" : "")}");
        }

        return text.ToString();
    }

    // The smallest box around x, y pairs.
    internal static (float MinX, float MinY, float MaxX, float MaxY) Bounds(ReadOnlySpan<float> p)
    {
        if (p.Length < 2)
        {
            return default;
        }

        float minX = p[0], maxX = p[0], minY = p[1], maxY = p[1];
        for (int i = 2; i < p.Length; i += 2)
        {
            minX = MathF.Min(minX, p[i]);
            maxX = MathF.Max(maxX, p[i]);
            minY = MathF.Min(minY, p[i + 1]);
            maxY = MathF.Max(maxY, p[i + 1]);
        }

        return (minX, minY, maxX, maxY);
    }
}

/// <summary>
/// One step of a shape pipeline: a shape's name, its value (<c>3x4</c> in <c>grid=3x4</c>; null when none is given) and
/// its options (<c>widths=1:2:1</c>), with typed readers for both (key "" reads the value) and for the options every
/// shape takes (<c>CommonKeys</c>). Immutable.
/// </summary>
public sealed class ShapeStep : IEquatable<ShapeStep>
{
    private readonly OrderedNames<string> _options;                             // sorted by key, a key given again taking the new value

    /// <summary>The step <paramref name="name"/> with <paramref name="value"/> and <paramref name="options"/> (keys ignore case).</summary>
    public ShapeStep(string name, string? value = null, IEnumerable<KeyValuePair<string, string>>? options = null)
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

    /// <summary>The shape's name (lower case).</summary>
    public string Name { get; }

    /// <summary>The value, as written; null when the step has none.</summary>
    public string? Value { get; }

    /// <summary>The options, by key (lower case).</summary>
    public IReadOnlyDictionary<string, string> Options => _options;

    /// <summary>This step with the option <paramref name="key"/> set to <paramref name="value"/>.</summary>
    public ShapeStep With(string key, string value) => new(Name, Value, _options.Where(o => !o.Key.Equals(key, StringComparison.OrdinalIgnoreCase)).Append(KeyValuePair.Create(key, value)));

    /// <summary>The option <paramref name="key"/> ("" for the value), or <paramref name="otherwise"/> when not given.</summary>
    public string? Option(string key, string? otherwise = null) =>
        key.Length == 0 ? (string.IsNullOrEmpty(Value) ? otherwise : Value) : _options.TryGetValue(key, out var v) ? v : otherwise;

    /// <summary>Whether the option <paramref name="key"/> ("" for the value) is given.</summary>
    public bool Has(string key) => Option(key) is not null;

    /// <summary>The option <paramref name="key"/> ("" for the value) as a number from <paramref name="least"/> to <paramref name="most"/>; <paramref name="otherwise"/> when not given.</summary>
    /// <exception cref="ArgumentException">Not such a number.</exception>
    public float Number(string key, float otherwise, float least, float most) =>
        Option(key) is { } text ? PageOptions.Number(What(key), text, least, most) : otherwise;

    /// <summary>The option <paramref name="key"/> ("" for the value) as a whole number from <paramref name="least"/> to <paramref name="most"/>; <paramref name="otherwise"/> when not given.</summary>
    /// <exception cref="ArgumentException">Not such a number.</exception>
    public int Integer(string key, int otherwise, int least, int most) =>
        Option(key) is { } text ? PageOptions.Integer(What(key), text, least, most) : otherwise;

    /// <summary>The option <paramref name="key"/> ("" for the value) as a value or a range <c>MIN..MAX</c> within <paramref name="least"/> to <paramref name="most"/>; <paramref name="otherwise"/> when not given.</summary>
    /// <exception cref="ArgumentException">Not such a range.</exception>
    public (float Min, float Max) Range(string key, (float Min, float Max) otherwise, float least, float most) =>
        Option(key) is { } text ? PageOptions.Range(What(key), text, least, most) : otherwise;

    /// <summary>The option <paramref name="key"/> ("" for the value) as a list of numbers (<c>1:4:1*16</c>, see <see cref="PageOptions.List"/>); null when not given.</summary>
    /// <exception cref="ArgumentException">A bad list or number.</exception>
    public float[]? Numbers(string key, float least, float most) =>
        Option(key) is { } text ? PageOptions.Numbers(What(key), text, least, most) : null;

    /// <summary>The option <paramref name="key"/> ("" for the value) as a list of words (see <see cref="PageOptions.List"/>); null when not given.</summary>
    /// <exception cref="ArgumentException">A bad list.</exception>
    public IReadOnlyList<string>? List(string key) => Option(key) is { } text ? PageOptions.List(What(key), text) : null;

    /// <summary>The option <paramref name="key"/> ("" for the value) as on or off; <paramref name="otherwise"/> when not given.</summary>
    /// <exception cref="ArgumentException">Neither.</exception>
    public bool Switch(string key, bool otherwise) => Option(key) is { } text ? PageOptions.Switch(What(key), text) : otherwise;

    /// <summary>The option <paramref name="key"/> ("" for the value) as one of <paramref name="choices"/>; <paramref name="otherwise"/> when not given.</summary>
    /// <exception cref="ArgumentException">None of them.</exception>
    public string Choice(string key, string otherwise, params ReadOnlySpan<string> choices) =>
        Option(key) is { } text ? PageOptions.Choice(What(key), text, choices) : otherwise;

    /// <summary>The option <paramref name="key"/> ("" for the value) as a pair <c>A:B</c>, each from <paramref name="least"/> to <paramref name="most"/>; <paramref name="otherwise"/> when not given.</summary>
    /// <exception cref="ArgumentException">Not two numbers in range.</exception>
    public (float A, float B) Pair(string key, (float A, float B) otherwise, float least, float most)
    {
        if (Option(key) is not { } text)
        {
            return otherwise;
        }

        var numbers = PageOptions.Numbers(What(key), text, least, most);
        return numbers.Length == 2 ? (numbers[0], numbers[1]) : throw new ArgumentException($"{What(key)} is two numbers A:B, not '{text}'.");
    }

    /// <summary>The option <paramref name="key"/> ("" for the value) as points <c>X:Y:X:Y:...</c> (at least <paramref name="least"/>), each number from 0 to 1; null when not given.</summary>
    /// <exception cref="ArgumentException">An odd count, too few points, or a number out of range.</exception>
    public float[]? Points(string key, int least)
    {
        if (Option(key) is not { } text)
        {
            return null;
        }

        var numbers = PageOptions.Numbers(What(key), text, 0, 1);
        return numbers.Length % 2 == 0 && numbers.Length / 2 >= least ? numbers
            : throw new ArgumentException($"{What(key)} is at least {least} points X:Y:X:Y:... (shares of the box), not '{text}'.");
    }

    /// <summary>Where the shape's box starts in the box it is placed in, <c>at=X:Y</c> (shares, X from the start side; 0:0).</summary>
    public (float X, float Y) At() => Pair("at", (0, 0), 0, 1);

    /// <summary>The share of the box it is placed in that the shape's box takes, <c>size=W:H</c> (1:1).</summary>
    public (float Width, float Height) Size() => Pair("size", (1, 1), 0, 1);

    /// <summary>Whether the shape is drawn once inside each region the step before it made (<c>in=last</c>) rather than in the page (<c>in=page</c>, the default).</summary>
    public bool InLast() => Choice("in", "page", "page", "last") == "last";

    /// <summary>The space kept inside the shape's box on every side, a share of its smaller side (<c>margin</c>; 0).</summary>
    public float Margin() => Number("margin", 0, 0, 0.45f);

    /// <summary>The stroke's width, a factor of the page's stroke width (<c>width</c>; 1).</summary>
    public float WidthFactor() => Number("width", 1, 0.05f, 50);

    /// <summary>The dash pattern in stroke widths (<c>dash</c>: <c>solid</c>, the default, empty; <c>dashed</c>; <c>dotted</c>).</summary>
    public float[] Dash() => Choice("dash", "solid", "solid", "dashed", "dotted") switch
    {
        "dashed" => [5f, 3.5f],
        "dotted" => [0f, 2.5f],
        _ => [],
    };

    /// <summary>How dark the shape is drawn, a share of the ink (<c>tone</c>); <paramref name="otherwise"/> when not given.</summary>
    public float Tone(float otherwise = 1) => Number("tone", otherwise, 0, 1);

    /// <summary>
    /// Whether the step is stacked below the parts before it down the page (<c>flow=down</c>), its height from what it
    /// holds, rather than placed in the page by <c>at</c> and <c>size</c> (<c>flow=page</c>, the default).
    /// </summary>
    public bool FlowsDown() => Choice("flow", "page", "page", "down") == "down";

    /// <summary>The space left below a stacked step, in text line heights (<c>gap</c>; 0.6).</summary>
    public float Gap() => Number("gap", 0.6f, 0, 50);

    /// <summary>A stacked step's height, in text line heights (<c>height</c>); null: from what it holds.</summary>
    public float? FlowHeight() => Has("height") ? Number("height", 1, 0.1f, 1000) : null;

    /// <summary>
    /// How many of the page's lines, in order, the step takes (<c>lines=N</c>, or <c>lines=rest</c>: what the other steps
    /// leave); null when not given (a step making a fixed number of groups takes one line a group, one whose groups follow
    /// the text, or that holds paragraphs, the rest).
    /// </summary>
    public (int Count, bool Remainder)? Lines() => Option("lines") switch
    {
        null => null,
        var text when text.Equals("rest", StringComparison.OrdinalIgnoreCase) => (0, true),
        var text => (PageOptions.Integer(What("lines"), text, 0, 1_000_000), false),
    };

    /// <summary>Whether the step's regions hold wrapped paragraphs (<c>holds=paragraphs</c>) rather than one line of units each (<c>holds=lines</c>, the default).</summary>
    public bool HoldsParagraphs() => Choice("holds", "lines", "lines", "paragraphs") == "paragraphs";

    /// <summary>
    /// Where wrapped paragraphs sit down their region (<c>valign</c>), a share of the room left: <c>center</c> (0.5, the
    /// default), <c>top</c> (0), <c>bottom</c> (1) or a share from 0 to 1. In a ring or an ellipse, 0 is as high as the
    /// lines still fit it and 1 as low.
    /// </summary>
    /// <exception cref="ArgumentException">Neither a named place nor a share from 0 to 1.</exception>
    public float Vertical() => Option("valign") switch
    {
        null => 0.5f,
        var text when text.Trim().Equals("center", StringComparison.OrdinalIgnoreCase) => 0.5f,
        var text when text.Trim().Equals("top", StringComparison.OrdinalIgnoreCase) => 0,
        var text when text.Trim().Equals("bottom", StringComparison.OrdinalIgnoreCase) => 1,
        var text => PageOptions.Number(What("valign") + " (center, top, bottom or a share from 0 to 1)", text, 0, 1),
    };

    /// <summary>Reads every common option (<see cref="Shapes.CommonKeys"/>), throwing on a bad one, and that the
    /// shape's box stays inside the box it is placed in.</summary>
    /// <exception cref="ArgumentException">A bad common option.</exception>
    public void CheckCommon()
    {
        var (ax, ay) = At();
        var (w, h) = Size();
        if (ax + w > 1.0001f || ay + h > 1.0001f)
        {
            throw new ArgumentException($"{Name}'s at and size leave the box it is placed in (at {ax}:{ay}, size {w}:{h}).");
        }

        _ = InLast();
        _ = Margin();
        _ = WidthFactor();
        _ = Dash();
        _ = Tone();
        _ = FlowsDown();
        _ = Gap();
        _ = FlowHeight();
        _ = Lines();
        _ = HoldsParagraphs();
        _ = Vertical();
    }

    /// <summary>
    /// Throws unless every option is one the shape takes: one of <paramref name="keys"/> or a common one
    /// (<see cref="Shapes.CommonKeys"/>), naming them; null keys take any option.
    /// </summary>
    /// <exception cref="ArgumentException">An option it does not take.</exception>
    public void ThrowIfUnknownOptions(IReadOnlyCollection<string>? keys)
    {
        if (keys is null)
        {
            return;
        }

        foreach (string key in _options.Keys)
        {
            if (!keys.Contains(key, StringComparer.OrdinalIgnoreCase) && !Shapes.IsCommon(key))
            {
                throw new ArgumentException($"The shape {Name} does not take '{key}'; it takes: {(keys.Count == 0 ? "" : string.Join(", ", keys) + ", and ")}every shape's {string.Join(", ", Shapes.CommonKeys)}.");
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
    public bool Equals(ShapeStep? other) => other is not null && other.ToString() == ToString();

    /// <inheritdoc />
    public override bool Equals(object? obj) => Equals(obj as ShapeStep);

    /// <inheritdoc />
    public override int GetHashCode() => StringComparer.Ordinal.GetHashCode(ToString());

    private string What(string key) => key.Length == 0 ? $"{Name}'s value" : $"{Name}'s {key}";
}

/// <summary>
/// The shapes. The library's (Idrak.Imaging): <c>line</c>, <c>polyline</c>,
/// <c>polygon</c>, <c>box</c>, <c>grid</c>, <c>circle</c>, <c>ellipse</c>, <c>arc</c>, <c>arrow</c>, <c>fill</c> and
/// <c>hatch</c>. Every shape also takes the common options (<c>CommonKeys</c>): <c>at=X:Y</c> and <c>size=W:H</c>
/// (shares of the box it is placed in, X from the start side), <c>in=page|last</c> (<c>last</c>: drawn once inside each
/// region the step before made), <c>margin</c>, <c>width</c> (a factor of the stroke width), <c>dash</c>
/// (solid|dashed|dotted), <c>tone</c>, <c>flow</c> (page|down: stacked below the parts before it, its height from what
/// it holds), <c>gap</c> (below a stacked step, line heights), <c>height</c> (a stacked step's own, line heights),
/// <c>lines</c> (N|rest: how many of the page's lines it takes), <c>holds</c> (lines|paragraphs) and <c>valign</c>
/// (center|top|bottom|a share: where wrapped paragraphs sit down their region). Built in also: <c>text</c> (no lines
/// drawn, one region of wrapped paragraphs), and the emblems', stamps' and signatures' pieces: <c>ring-text</c> (a text
/// round a ring), <c>lettering</c> (a line of text across its box), <c>star</c>, <c>shield</c> and <c>scribble</c> (a
/// hand's signature-like scribble, never text). A pipeline or a profile written as text names its shapes through a lookup
/// the caller gives (Idrak.Imaging's <c>LibraryShapes</c>: the shapes handed over first, then the library's).
/// </summary>
public static class Shapes
{
    /// <summary>The options every shape takes besides its own: at, size, in, margin, width, dash, tone, flow, gap, height, lines, holds, valign.</summary>
    public static IReadOnlyList<string> CommonKeys { get; } = Array.AsReadOnly(["at", "size", "in", "margin", "width", "dash", "tone", "flow", "gap", "height", "lines", "holds", "valign"]);

    /// <summary>Whether <paramref name="key"/> is one of <see cref="CommonKeys"/> (case ignored).</summary>
    public static bool IsCommon(string key)
    {
        foreach (string common in CommonKeys)
        {
            if (common.Equals(key, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Whether <paramref name="shape"/> takes the option <paramref name="key"/>: one of its keys (any, when it declares none) or a common one.</summary>
    public static bool Takes(IShape shape, string key)
    {
        ArgumentNullException.ThrowIfNull(shape);
        return shape.Keys is not { } keys || keys.Contains(key, StringComparer.OrdinalIgnoreCase) || IsCommon(key);
    }

    /// <summary>Checks <paramref name="step"/> as <paramref name="shape"/> takes it: its options known, the common ones good, its value and own options as the shape checks them.</summary>
    /// <exception cref="ArgumentException">A shape not of the step's name, an option it does not take, or a bad value.</exception>
    public static void Check(IShape shape, ShapeStep step)
    {
        ArgumentNullException.ThrowIfNull(shape);
        ArgumentNullException.ThrowIfNull(step);
        if (!step.Name.Equals(shape.Name, StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException($"The step {step.Name} is given the shape {shape.Name}.", nameof(step));
        }

        step.ThrowIfUnknownOptions(shape.Keys);
        step.CheckCommon();
        shape.Check(step);
    }
}

/// <summary>
/// Shapes in the order they are drawn, each step with the shape that plans it. Written as text, comma-separated:
/// <c>box,grid=3x4,in=last,widths=1:2:1:1</c>; an item whose name is an option of the step before it (its own or a
/// common one, <see cref="Shapes.CommonKeys"/>) belongs to that step. As JSON: that text, or an array whose items are such
/// texts or objects <c>{"name": "grid", "value": "3x4", "widths": "1:2:1:1"}</c>. The names are resolved by the caller
/// (Idrak.Imaging's <c>LibraryShapes</c>: the shapes handed over first, then the library's); an unknown name or option
/// is an <see cref="ArgumentException"/> naming what there is. Immutable; equal when their text is.
/// </summary>
public sealed class ShapePipeline : IEquatable<ShapePipeline>
{
    private readonly IShape[] _shapes;

    /// <summary>The steps <paramref name="steps"/>, each planned by its shape, checked (<see cref="Shapes.Check"/>).</summary>
    /// <exception cref="ArgumentException">A shape not of its step's name, or one that refuses its step's value or options.</exception>
    public ShapePipeline(IEnumerable<(ShapeStep Step, IShape Shape)> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);
        var pairs = steps.ToArray();
        Steps = Array.AsReadOnly(pairs.Select(p => p.Step).ToArray());
        _shapes = [.. pairs.Select(p => p.Shape)];
        foreach (var (step, shape) in pairs)
        {
            Shapes.Check(shape, step);
        }
    }

    /// <summary>No steps: nothing drawn.</summary>
    public static ShapePipeline Empty { get; } = new([]);

    /// <summary>The steps, in order.</summary>
    public IReadOnlyList<ShapeStep> Steps { get; }

    /// <summary>The shape of each step, in order.</summary>
    public IReadOnlyList<IShape> StepShapes => _shapes;

    /// <summary>Whether there are no steps.</summary>
    public bool IsEmpty => Steps.Count == 0;

    /// <summary>
    /// The pipeline written as text (see the class), each name resolved by <paramref name="shapeOf"/> (null when there is
    /// none of that name; <paramref name="known"/> names the ones there are, for the message); null, empty or "none" give
    /// <see cref="Empty"/>.
    /// </summary>
    /// <exception cref="ArgumentException">An unknown shape or option, a bad value, or an item that is not NAME or NAME=VALUE.</exception>
    public static ShapePipeline Parse(string? text, Func<string, IShape?> shapeOf, Func<string>? known = null)
    {
        ArgumentNullException.ThrowIfNull(shapeOf);
        if (string.IsNullOrWhiteSpace(text) || text.Trim().Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            return Empty;
        }

        var steps = new List<(string Name, string? Value, List<KeyValuePair<string, string>> Options, IShape Shape)>();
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
                throw new ArgumentException($"A shape is NAME or NAME=VALUE (such as grid=3x4), not '{item}'.");
            }

            if (shapeOf(name) is { } shape)
            {
                steps.Add((name, value, [], shape));
                continue;
            }

            if (steps.Count > 0 && value is not null && Shapes.Takes(steps[^1].Shape, name))
            {
                steps[^1].Options.Add(KeyValuePair.Create(name, value));
                continue;
            }

            throw Unknown(name, steps.Count > 0 ? steps[^1].Shape : null, known);
        }

        return new ShapePipeline(steps.Select(s => (new ShapeStep(s.Name, s.Value, s.Options), s.Shape)));
    }

    /// <summary>
    /// The pipeline in JSON: null, a string (as <see cref="Parse"/>), or an array of strings and objects
    /// (<c>{"name", "value", ...options}</c>), each name resolved by <paramref name="shapeOf"/>.
    /// </summary>
    /// <exception cref="ArgumentException">An unknown shape or option, a bad value, or JSON of another shape.</exception>
    public static ShapePipeline FromJson(JsonNode? json, Func<string, IShape?> shapeOf, Func<string>? known = null)
    {
        ArgumentNullException.ThrowIfNull(shapeOf);
        switch (json)
        {
            case null:
                return Empty;
            case JsonValue value when value.GetValueKind() == JsonValueKind.String:
                return Parse(value.GetValue<string>(), shapeOf, known);
            case JsonArray array:
            {
                var steps = new List<(ShapeStep, IShape)>();
                foreach (var item in array)
                {
                    if (item is JsonValue text && text.GetValueKind() == JsonValueKind.String)
                    {
                        var parsed = Parse(text.GetValue<string>(), shapeOf, known);
                        for (int i = 0; i < parsed.Steps.Count; i++)
                        {
                            steps.Add((parsed.Steps[i], parsed._shapes[i]));
                        }
                    }
                    else if (item is JsonObject step)
                    {
                        string name = step["name"] is JsonValue n && n.GetValueKind() == JsonValueKind.String ? n.GetValue<string>()
                            : throw new ArgumentException($"A shape object needs a \"name\": {step.ToJsonString()}.");
                        var shape = shapeOf(name.Trim().ToLowerInvariant()) ?? throw Unknown(name, null, known);
                        var options = step.Where(p => p.Key is not "name" and not "value" && p.Value is not null)
                            .Select(p => KeyValuePair.Create(p.Key, Text(p.Value!, p.Key))).ToList();
                        steps.Add((new ShapeStep(name, step["value"] is { } v ? Text(v, "value") : null, options), shape));
                    }
                    else
                    {
                        throw new ArgumentException($"A shape is a string or an object, not {item?.ToJsonString() ?? "null"}.");
                    }
                }

                return new ShapePipeline(steps);
            }

            default:
                throw new ArgumentException($"Shapes are a string or an array, not {json.ToJsonString()}.");
        }

        static string Text(JsonNode node, string key) => node.GetValueKind() switch
        {
            JsonValueKind.String => node.GetValue<string>(),
            JsonValueKind.Number => node.ToJsonString(),
            JsonValueKind.True => "true",
            JsonValueKind.False => "false",
            var kind => throw new ArgumentException($"The shape's '{key}' is {kind.ToString().ToLowerInvariant()}: give a string, a number or true/false."),
        };
    }

    /// <summary>This pipeline's steps, then <paramref name="next"/>'s.</summary>
    public ShapePipeline Then(ShapePipeline? next) =>
        next is null || next.IsEmpty ? this : IsEmpty ? next : new ShapePipeline(Steps.Zip(_shapes).Concat(next.Steps.Zip(next._shapes)));

    /// <summary>The pipeline as JSON text (a string; null when empty).</summary>
    public JsonNode? ToJson() => IsEmpty ? null : JsonValue.Create(ToString());

    /// <summary>The steps written as text, comma-separated; "" when empty.</summary>
    public override string ToString() => string.Join(",", Steps);

    /// <inheritdoc />
    public bool Equals(ShapePipeline? other) => other is not null && other.ToString() == ToString();

    /// <inheritdoc />
    public override bool Equals(object? obj) => Equals(obj as ShapePipeline);

    /// <inheritdoc />
    public override int GetHashCode() => StringComparer.Ordinal.GetHashCode(ToString());

    // An unknown name: not registered, the names there are, and after a step the options it could have been.
    internal static ArgumentException Unknown(string name, IShape? after, Func<string>? known)
    {
        string also = after is null ? "" : after.Keys is { } keys
            ? $"; after {after.Name} it can also be one of its options: {(keys.Count > 0 ? string.Join(", ", keys) + ", " : "")}{string.Join(", ", Shapes.CommonKeys)}" : "";
        return new ArgumentException($"Unknown shape '{name}': not registered{(known is null ? "" : $" ({known()})")}{also}.");
    }
}
