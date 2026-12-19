// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Abstraction.Data;

/// <summary>
/// A mix of shapes for pages: from a seed, the shape pipeline one page gets, each step taken at its chance with its
/// values drawn from its ranges (the same seed, the same steps). <see cref="ShapeProfile"/> is one written as text.
/// </summary>
public interface IShapeProfile
{
    /// <summary>The profile's name ("grid"; "custom" for one written as text).</summary>
    string Name { get; }

    /// <summary>The shapes for the page of <paramref name="seed"/> (empty when none was taken).</summary>
    ShapePipeline Sample(int seed);
}

/// <summary>
/// A shape profile written as text: steps separated by commas, each <c>NAME[=VALUE][@CHANCE]</c> where NAME is a shape's
/// (resolved by the caller's lookup: Idrak.Imaging's <c>LibraryShapes</c>, the shapes handed over first), VALUE a number,
/// a range <c>MIN..MAX</c> or a word in which every range is drawn (<c>grid=auto x 3..6</c>), and CHANCE how often the
/// step is taken (0 to 1; 1 when not given). An item <c>KEY=VALUE</c> after a step is one of its options (its own or a
/// common one), its value written the same way. A range is drawn as a whole number for the keys the shape declares whole
/// (<see cref="IShape.WholeKeys"/>), with fractions otherwise. For example
/// <c>box@0.5,grid=auto x auto,in=last,row-height=1.4..2,heavy-width=2..3</c>.
/// </summary>
public sealed class ShapeProfile : IShapeProfile
{
    private readonly Step[] _steps;

    /// <summary>The profile <paramref name="name"/> written as <paramref name="text"/> (see the class), its shapes by <paramref name="shapeOf"/>.</summary>
    /// <param name="name">The profile's name.</param>
    /// <param name="text">The steps (empty: no shapes).</param>
    /// <param name="shapeOf">The shape of a name, or null when there is none of it.</param>
    /// <param name="summary">One line on what it draws; the text when null.</param>
    /// <param name="known">The names there are, for the message of an unknown one.</param>
    /// <exception cref="ArgumentException">An unknown shape or option, a bad range or chance, or values the shape refuses.</exception>
    public ShapeProfile(string name, string text, Func<string, IShape?> shapeOf, string? summary = null, Func<string>? known = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(shapeOf);
        Name = name;
        _steps = Parse(text, shapeOf, known);
        Text = string.Join(",", _steps.Select(s => s.ToString()));
        Summary = summary ?? (Text.Length == 0 ? "no shapes" : Text);
        foreach (var step in _steps)
        {
            // Both ends of every range must be values the shape takes.
            Shapes.Check(step.Shape, step.Make(0.0, null));
            Shapes.Check(step.Shape, step.Make(1.0, null));
        }
    }

    /// <inheritdoc/>
    public string Name { get; }

    /// <summary>One line on what it draws.</summary>
    public string Summary { get; }

    /// <summary>The profile as text, as it parses back.</summary>
    public string Text { get; }

    /// <summary>The steps' shape names, in order.</summary>
    public IReadOnlyList<string> ShapeNames => [.. _steps.Select(s => s.Shape.Name)];

    /// <inheritdoc/>
    public ShapePipeline Sample(int seed)
    {
        var random = new Random(seed);
        var steps = new List<(ShapeStep, IShape)>(_steps.Length);
        foreach (var step in _steps)
        {
            // Every step draws the same numbers whether taken or not, so one step's chance does not move the others.
            double take = random.NextDouble();
            int stepSeed = random.Next();
            if (take < step.Chance)
            {
                steps.Add((step.Make(0, new Random(stepSeed)), step.Shape));
            }
        }

        return steps.Count == 0 ? ShapePipeline.Empty : new ShapePipeline(steps);
    }

    /// <inheritdoc/>
    public override string ToString() => Text;

    /// <summary>
    /// Whether <paramref name="text"/> reads as a profile written as text rather than a name: it has a step in it (an
    /// '=', a ',' or an '@') or is a shape's name alone (<paramref name="shapeOf"/>).
    /// </summary>
    public static bool IsWritten(string text, Func<string, IShape?> shapeOf)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(shapeOf);
        string t = text.Trim();
        return t.Contains('=') || t.Contains(',') || t.Contains('@') || shapeOf(t.ToLowerInvariant()) is not null;
    }

    private static Step[] Parse(string text, Func<string, IShape?> shapeOf, Func<string>? known)
    {
        var steps = new List<Step>();
        foreach (string raw in text.Split(','))
        {
            string item = raw.Trim();
            if (item.Length == 0)
            {
                continue;
            }

            double chance = 1;
            int atChance = item.LastIndexOf('@');
            if (atChance >= 0)
            {
                string c = item[(atChance + 1)..].Trim();
                if (!double.TryParse(c, NumberStyles.Float, CultureInfo.InvariantCulture, out chance) || chance is < 0 or > 1)
                {
                    throw new ArgumentException($"A shape step's chance is from 0 to 1, not '{c}' (in '{item}').");
                }

                item = item[..atChance].Trim();
            }

            int eq = item.IndexOf('=', StringComparison.Ordinal);
            string name = (eq < 0 ? item : item[..eq]).Trim().ToLowerInvariant();
            Value? value = eq < 0 ? null : Value.Parse(item[(eq + 1)..].Trim(), item);
            if (name.Length == 0)
            {
                throw new ArgumentException($"A shape step is NAME[=VALUE][@CHANCE] (such as grid=auto x 3..6@0.8), not '{raw.Trim()}'.");
            }

            if (shapeOf(name) is { } shape)
            {
                steps.Add(new Step(name, shape, value, [], chance));
                continue;
            }

            if (steps.Count > 0 && value is not null && atChance < 0 && Shapes.Takes(steps[^1].Shape, name))
            {
                steps[^1].Options.Add((name, value.Value));
                continue;
            }

            throw ShapePipeline.Unknown(name, steps.Count > 0 ? steps[^1].Shape : null, known);
        }

        return [.. steps];
    }

    // A value as written: words and numbers kept, every range MIN..MAX in it drawn ("auto x 3..6", "2..3", "1:4:1*16").
    private readonly record struct Value(string[] Parts, (double Min, double Max)?[] Ranges)
    {
        // A range's ends are numbers; the characters around them split a value into parts.
        private static readonly System.Buffers.SearchValues<char> Separators = System.Buffers.SearchValues.Create(": x*X×/");

        public static Value Parse(string text, string item)
        {
            var parts = new List<string>();
            var ranges = new List<(double, double)?>();
            int start = 0;
            while (start <= text.Length)
            {
                int length = text.AsSpan(start).IndexOfAny(Separators);
                int end = length < 0 ? text.Length : start + length;
                string part = text[start..end];
                int dots = part.IndexOf("..", StringComparison.Ordinal);
                if (dots >= 0)
                {
                    if (!double.TryParse(part.AsSpan(0, dots), NumberStyles.Float, CultureInfo.InvariantCulture, out double min)
                        || !double.TryParse(part.AsSpan(dots + 2), NumberStyles.Float, CultureInfo.InvariantCulture, out double max) || !(min <= max)
                        || !double.IsFinite(min) || !double.IsFinite(max))
                    {
                        throw new ArgumentException($"A range in a shape profile is MIN..MAX with MIN not above MAX, not '{part}' (in '{item}').");
                    }

                    parts.Add(part);
                    ranges.Add((min, max));
                }
                else
                {
                    parts.Add(part);
                    ranges.Add(null);
                }

                if (end >= text.Length)
                {
                    break;
                }

                parts.Add(text[end].ToString());
                ranges.Add(null);
                start = end + 1;
            }

            return new Value([.. parts], [.. ranges]);
        }

        // The value with each range at `u` along it (the same `u` for every range), or each drawn from `random`.
        public string Draw(double u, Random? random, bool whole)
        {
            if (Ranges.All(r => r is null))
            {
                return string.Concat(Parts);
            }

            var text = new StringBuilder();
            for (int i = 0; i < Parts.Length; i++)
            {
                if (Ranges[i] is not { } range)
                {
                    text.Append(Parts[i]);
                    continue;
                }

                double v = range.Min + (random?.NextDouble() ?? u) * (range.Max - range.Min);
                text.Append(whole ? ((long)Math.Round(v)).ToString(CultureInfo.InvariantCulture) : Math.Round(v, 3).ToString("0.###", CultureInfo.InvariantCulture));
            }

            return text.ToString();
        }

        public override string ToString() => string.Concat(Parts);
    }

    private sealed record Step(string Name, IShape Shape, Value? Value, List<(string Key, Value Value)> Options, double Chance)
    {
        // The step with every range at `u` along it, or drawn from `random` when one is given.
        public ShapeStep Make(double u, Random? random)
        {
            var whole = Shape.WholeKeys;
            string? value = Value?.Draw(u, random, whole.Contains(""));
            var options = new List<KeyValuePair<string, string>>(Options.Count);
            foreach (var (key, option) in Options)
            {
                options.Add(KeyValuePair.Create(key, option.Draw(u, random, whole.Contains(key, StringComparer.OrdinalIgnoreCase))));
            }

            return new ShapeStep(Name, value, options);
        }

        public override string ToString() => Name + (Value is { } v ? "=" + v : "")
            + (Chance < 1 ? "@" + Chance.ToString("0.###", CultureInfo.InvariantCulture) : "")
            + string.Concat(Options.Select(o => $",{o.Key}={o.Value}"));
    }
}

/// <summary>
/// The shape profiles. The library's (Idrak.Imaging's <c>LibraryShapes</c>, by name): "none" (no shapes), "grid" (a grid
/// fitted to the text: a row a line, a column a unit), "ruled" (a line under every text line: a region a line), "boxed"
/// (a box around the text: a region a line), "text-grid-text", "framed" and "circled", and the letter's ornaments: the
/// emblems "emblem-rings", "emblem-seal", "emblem-star", "emblem-shield", "emblem-badge", "emblem-monogram" and
/// "emblem-box", the stamps "stamp-ring", "stamp-seal", "stamp-rectangle", "stamp-oval" and "stamp-double", and the
/// signature "scribble". One written as text is a <see cref="ShapeProfile"/>.
/// </summary>
public static class ShapeProfiles
{
}
