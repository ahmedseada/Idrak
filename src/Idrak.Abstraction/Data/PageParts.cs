// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Data;

/// <summary>What the parts of a page's text are called, in words any page has (<see cref="PagePart.Kind"/>).</summary>
public static class PageParts
{
    /// <summary>A line that names what comes after it, or the page: a title, a subject.</summary>
    public const string Heading = "heading";

    /// <summary>A paragraph of the running text.</summary>
    public const string Paragraph = "paragraph";

    /// <summary>One of a list's items: a paragraph that begins with a number or a bullet.</summary>
    public const string ListItem = "list-item";

    /// <summary>Text in a table's cell.</summary>
    public const string Cell = "cell";

    /// <summary>Text in a shape that is no table, or beside one: a word in a ring, a name in a box.</summary>
    public const string Label = "label";

    /// <summary>A line at the page's head, apart from its text.</summary>
    public const string HeadLine = "head-line";

    /// <summary>A line at the page's foot, apart from its text.</summary>
    public const string FootLine = "foot-line";

    /// <summary>The page's number.</summary>
    public const string PageNumber = "page-number";

    /// <summary>Text set much smaller than the page's.</summary>
    public const string SmallPrint = "small-print";

    /// <summary>The lines that close a letter, a name among them.</summary>
    public const string SignOff = "sign-off";

    // What a list's item begins with besides a number or a letter and its mark.
    private const string Bullets = "\u2022\u25E6\u25AA\u25AB\u25CF\u25CB\u25A0\u25A1\u2023\u2043\u2219\u00B7\u2013\u2014-*";

    /// <summary>
    /// Whether a paragraph is a list's item by how it begins, in any script: a bullet or a dash and a space; a number of up to
    /// three digits with a full stop, a bracket or a dash after it, or in brackets; one letter with a bracket or a dash after it,
    /// or in brackets.
    /// </summary>
    public static bool IsListItem(ReadOnlySpan<char> text)
    {
        text = text.TrimStart();
        if (text.Length < 3)
        {
            return false;
        }

        if (Bullets.Contains(text[0]))
        {
            return char.IsWhiteSpace(text[1]);
        }

        bool open = text[0] is '(' or '[';
        text = open ? text[1..] : text;
        int length = 0;
        while (length < text.Length && char.IsDigit(text[length]))
        {
            length++;
        }

        bool letter = length == 0 && char.IsLetter(text[0]);
        length = letter ? 1 : length;
        if (length is 0 or > 3 || length + 1 >= text.Length || !char.IsWhiteSpace(text[length + 1]))
        {
            return false;
        }

        return text[length] switch { ')' or ']' => true, '-' => !open, '.' => !open && !letter, _ => false };
    }

    /// <summary>The kind of a paragraph of running text: <see cref="ListItem"/> or <see cref="Paragraph"/>, by how it begins.</summary>
    public static string OfParagraph(ReadOnlySpan<char> text) => IsListItem(text) ? ListItem : Paragraph;
}

/// <summary>
/// The ink of a line of text, or of a drawing, as points round it, in pixels: enough of them that a look which turns or bends
/// the page moves them where it moves the ink (<see cref="IImageTransform.MovedAll"/>).
/// </summary>
public sealed class PartInk : IEquatable<PartInk>
{
    /// <summary>The ink inside <paramref name="points"/> (x, y pairs in pixels, at least one; used directly, not copied).</summary>
    /// <exception cref="ArgumentException">No point, or an odd count.</exception>
    public PartInk(float[] points)
    {
        ArgumentNullException.ThrowIfNull(points);
        if (points.Length < 2 || points.Length % 2 != 0)
        {
            throw new ArgumentException($"The points round an ink are x, y pairs, at least one; {points.Length} values are given.", nameof(points));
        }

        Points = points;
        var (x0, y0, x1, y1) = ShapePlan.Bounds(points);
        Box = new DocumentBox(x0, y0, x1 - x0, y1 - y0);
    }

    /// <summary>The ink that fills a box.</summary>
    public PartInk(DocumentBox box)
        : this([box.X, box.Y, box.Right, box.Y, box.Right, box.Bottom, box.X, box.Bottom])
    {
    }

    /// <summary>The points round the ink, x then y.</summary>
    public ReadOnlyMemory<float> Points { get; }

    /// <summary>The smallest box around them.</summary>
    public DocumentBox Box { get; }

    /// <summary>The box around what of the shape some points stand round (<see cref="Corners"/>) is inside an image <paramref name="width"/> by <paramref name="height"/>; null when none of it is.</summary>
    public static DocumentBox? Inside(ReadOnlySpan<(float X, float Y)> points, int width, int height)
    {
        float x0 = float.MaxValue, y0 = float.MaxValue, x1 = float.MinValue, y1 = float.MinValue;
        foreach (var (x, y) in points)
        {
            (x0, y0, x1, y1) = (Math.Min(x0, x), Math.Min(y0, y), Math.Max(x1, x), Math.Max(y1, y));
        }

        if (!(x1 > 0 && y1 > 0 && x0 < width && y0 < height))
        {
            return null;
        }

        if (x0 >= 0 && y0 >= 0 && x1 <= width && y1 <= height)
        {
            return new DocumentBox(x0, y0, x1 - x0, y1 - y0);
        }

        // A part of it was moved off the image: the shape cut at each side it goes past.
        var shape = Corners(points);
        shape = Cut(shape, p => p.X);
        shape = Cut(shape, p => p.Y);
        shape = Cut(shape, p => width - p.X);
        shape = Cut(shape, p => height - p.Y);
        if (shape.Count == 0)
        {
            return null;
        }

        (x0, y0, x1, y1) = (Math.Max(0, shape.Min(p => p.X)), Math.Max(0, shape.Min(p => p.Y)), Math.Min(width, shape.Max(p => p.X)), Math.Min(height, shape.Max(p => p.Y)));
        return x1 > x0 && y1 > y0 ? new DocumentBox(x0, y0, x1 - x0, y1 - y0) : null;

        // What of a shape is on the side of a line where `far` is 0 or more.
        static List<(float X, float Y)> Cut(List<(float X, float Y)> shape, Func<(float X, float Y), float> far)
        {
            var kept = new List<(float X, float Y)>(shape.Count + 2);
            for (int k = 0; k < shape.Count; k++)
            {
                var (from, to) = (shape[k], shape[(k + 1) % shape.Count]);
                float a = far(from), b = far(to);
                if (a >= 0)
                {
                    kept.Add(from);
                }

                if (a >= 0 != b >= 0)
                {
                    float t = a / (a - b);
                    kept.Add((from.X + (to.X - from.X) * t, from.Y + (to.Y - from.Y) * t));
                }
            }

            return kept;
        }
    }

    /// <summary>The corners of the smallest shape without a hollow around <paramref name="points"/>, one after another.</summary>
    public static List<(float X, float Y)> Corners(ReadOnlySpan<(float X, float Y)> points)
    {
        var sorted = points.ToArray().Distinct().Order().ToList();
        if (sorted.Count < 3)
        {
            return sorted;
        }

        static double Cross((float X, float Y) o, (float X, float Y) a, (float X, float Y) b) => ((double)a.X - o.X) * ((double)b.Y - o.Y) - ((double)a.Y - o.Y) * ((double)b.X - o.X);
        var hull = new List<(float X, float Y)>();
        foreach (bool back in (ReadOnlySpan<bool>)[false, true])
        {
            int from = hull.Count;
            for (int k = 0; k < sorted.Count; k++)
            {
                var point = sorted[back ? sorted.Count - 1 - k : k];
                while (hull.Count >= from + 2 && Cross(hull[^2], hull[^1], point) <= 0)
                {
                    hull.RemoveAt(hull.Count - 1);
                }

                hull.Add(point);
            }

            hull.RemoveAt(hull.Count - 1);
        }

        return hull;
    }

    /// <inheritdoc />
    public bool Equals(PartInk? other) => other is not null && Points.Span.SequenceEqual(other.Points.Span);

    /// <inheritdoc />
    public override bool Equals(object? obj) => Equals(obj as PartInk);

    /// <inheritdoc />
    public override int GetHashCode() => HashCode.Combine(Points.Length, Box);
}

/// <summary>One part of a page: what it is, and its ink, line by line where it is text.</summary>
public sealed class PagePart : IEquatable<PagePart>
{
    /// <summary>A part of a kind with its ink.</summary>
    /// <param name="kind">What it is: one of <see cref="PageParts"/>' words for text; for a drawing the name its steps give it, or its shape's.</param>
    /// <param name="ink">Its ink: a text's lines from the top down, a drawing whole; at least one.</param>
    /// <exception cref="ArgumentException">No kind, or no ink.</exception>
    public PagePart(string kind, IReadOnlyList<PartInk> ink)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(kind);
        ArgumentNullException.ThrowIfNull(ink);
        if (ink.Count == 0)
        {
            throw new ArgumentException($"A part has ink; the {kind} given has none.", nameof(ink));
        }

        (Kind, Ink) = (kind, ink);
        Box = Around(ink);
    }

    /// <summary>What it is.</summary>
    public string Kind { get; }

    /// <summary>Its ink: a text's lines from the top down, a drawing whole.</summary>
    public IReadOnlyList<PartInk> Ink { get; }

    /// <summary>The smallest box around its ink.</summary>
    public DocumentBox Box { get; }

    /// <summary>Whether it is text.</summary>
    public bool IsText { get; init; }

    /// <summary>The name the page's maker gave the place it stands in (<see cref="ShapeStep.As"/>); null without one.</summary>
    public string? Name { get; init; }

    /// <summary>The smallest box around several inks.</summary>
    public static DocumentBox Around(IReadOnlyList<PartInk> ink)
    {
        ArgumentNullException.ThrowIfNull(ink);
        float x0 = float.MaxValue, y0 = float.MaxValue, x1 = float.MinValue, y1 = float.MinValue;
        foreach (var one in ink)
        {
            (x0, y0, x1, y1) = (Math.Min(x0, one.Box.X), Math.Min(y0, one.Box.Y), Math.Max(x1, one.Box.Right), Math.Max(y1, one.Box.Bottom));
        }

        return ink.Count == 0 ? default : new DocumentBox(x0, y0, x1 - x0, y1 - y0);
    }

    /// <inheritdoc />
    public bool Equals(PagePart? other) => other is not null && Kind == other.Kind && Name == other.Name && IsText == other.IsText && Ink.SequenceEqual(other.Ink);

    /// <inheritdoc />
    public override bool Equals(object? obj) => Equals(obj as PagePart);

    /// <inheritdoc />
    public override int GetHashCode() => HashCode.Combine(Kind, Name, IsText, Ink.Count, Box);
}
