// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Abstraction.Data;

/// <summary>
/// A mix of scan degradations (rotation, blur, noise, faded ink, JPEG, ...): from a seed, the image transforms one page
/// gets, each step taken at its chance with its values drawn from its ranges (the same seed, the same steps).
/// <see cref="ScanProfile"/> is one written as text.
/// </summary>
public interface IScanProfile
{
    /// <summary>The profile's name ("office").</summary>
    string Name { get; }

    /// <summary>One line on the scans it makes.</summary>
    string Summary { get; }

    /// <summary>The steps for the page of <paramref name="seed"/> (empty when none was taken).</summary>
    ImageTransformPipeline Sample(int seed);
}

/// <summary>
/// A scan profile written as text: steps separated by commas, each <c>NAME[=VALUE][@CHANCE]</c> where NAME is an image
/// transform's (resolved by the caller's lookup: Idrak.Imaging's <c>LibraryScans</c>, the transforms handed over first,
/// then the library's), VALUE a number, a range <c>MIN..MAX</c> or a word (a
/// range gives whole numbers when the transform declares that input whole, <see cref="ImageTransformInput.Integer"/>,
/// fractions when it declares a number, and otherwise whole numbers only when both ends are written whole), and CHANCE how often the step is taken (0 to 1; 1 when not given). An
/// item <c>KEY=VALUE</c> after a step is one of its options (a value or a range). A step whose transform takes a
/// <c>seed</c> option and is given none gets one drawn from the page's seed. For example
/// <c>rotate=-1.5..1.5@0.8,blur=0.3..1@0.4,noise=2..8@0.6,jpeg=40..90@0.7</c>.
/// </summary>
public sealed class ScanProfile : IScanProfile
{
    private readonly Step[] _steps;

    /// <summary>The profile <paramref name="name"/> written as <paramref name="text"/> (see the class), its transforms by <paramref name="transformOf"/>.</summary>
    /// <param name="name">The profile's name.</param>
    /// <param name="text">The steps.</param>
    /// <param name="transformOf">The image transform of a name, or null when there is none of it.</param>
    /// <param name="summary">One line on the scans it makes; the text when null.</param>
    /// <param name="known">The names there are, for the message of an unknown one.</param>
    /// <exception cref="ArgumentException">An unknown transform or option, a bad range or chance, or values the transform refuses.</exception>
    public ScanProfile(string name, string text, Func<string, IImageTransform?> transformOf, string? summary = null, Func<string>? known = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(transformOf);
        Name = name;
        _steps = Parse(text, transformOf, known);
        Text = string.Join(",", _steps.Select(s => s.ToString()));
        Summary = summary ?? Text;
        foreach (var step in _steps)
        {
            // Both ends of every range must be values the transform takes.
            foreach (bool high in new[] { false, true })
            {
                var made = step.Make(high ? 1.0 : 0.0, 0);
                made.ThrowIfUnknownOptions(step.Effect.Keys);
                step.Effect.Check(made);
            }
        }
    }

    /// <inheritdoc/>
    public string Name { get; }

    /// <inheritdoc/>
    public string Summary { get; }

    /// <summary>The profile as text, as it parses back.</summary>
    public string Text { get; }

    /// <summary>The steps' transform names, in order.</summary>
    public IReadOnlyList<string> Transforms => [.. _steps.Select(s => s.Transform)];

    /// <inheritdoc/>
    public ImageTransformPipeline Sample(int seed)
    {
        var random = new Random(seed);
        var steps = new List<(ImageTransformStep, IImageTransform)>(_steps.Length);
        foreach (var step in _steps)
        {
            // Every step draws the same numbers whether taken or not, so one step's chance does not move the others.
            double take = random.NextDouble(), draw = random.NextDouble();
            int stepSeed = random.Next();
            if (take < step.Chance)
            {
                steps.Add((step.Make(draw, stepSeed, new Random(stepSeed)), step.Effect));
            }
        }

        return new ImageTransformPipeline(steps);
    }

    /// <inheritdoc/>
    public override string ToString() => Text;

    private static Step[] Parse(string text, Func<string, IImageTransform?> transformOf, Func<string>? known)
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
                    throw new ArgumentException($"A scan step's chance is from 0 to 1, not '{c}' (in '{item}').");
                }

                item = item[..atChance].Trim();
            }

            int eq = item.IndexOf('=', StringComparison.Ordinal);
            string name = (eq < 0 ? item : item[..eq]).Trim().ToLowerInvariant();
            Value? value = eq < 0 ? null : Value.Parse(item[(eq + 1)..].Trim(), item);
            if (name.Length == 0)
            {
                throw new ArgumentException($"A scan step is NAME[=VALUE][@CHANCE] (such as rotate=-1..1@0.8), not '{raw.Trim()}'.");
            }

            if (transformOf(name) is { } transform)
            {
                steps.Add(new Step(name, transform, value is { } v ? Kind(v, transform, "") : null, [], chance));
                continue;
            }

            if (steps.Count > 0 && value is not null && atChance < 0)
            {
                var owner = steps[^1].Effect;
                if (owner.Keys.Contains(name, StringComparer.OrdinalIgnoreCase))
                {
                    steps[^1].Options.Add((name, Kind(value.Value, owner, name)));
                    continue;
                }
            }

            string after = steps.Count > 0 && steps[^1].Effect.Keys is { Count: > 0 } k
                ? $"; after {steps[^1].Transform} it can also be one of its options ({string.Join(", ", k)}), with no chance of its own" : "";
            throw new ArgumentException($"Unknown image transform '{name}' in a scan profile: not registered{(known is null ? "" : $" ({known()})")}{after}.");
        }

        return [.. steps];
    }

    // Whole or fractional as the transform declares the input (key "" for its value), else as written.
    private static Value Kind(Value value, IImageTransform transform, string key) =>
        value.Word is null && transform.Parameters.FirstOrDefault(p => p.Key.Equals(key, StringComparison.OrdinalIgnoreCase)) is { Input: ImageTransformInput.Integer or ImageTransformInput.Number } p
            ? value with { Whole = p.Input == ImageTransformInput.Integer }
            : value;

    // A value: a word, a number, or a range drawn from (whole numbers when both ends are written whole).
    private readonly record struct Value(string? Word, double Min, double Max, bool Whole)
    {
        public static Value Parse(string text, string item)
        {
            int dots = text.IndexOf("..", StringComparison.Ordinal);
            if (dots > 0)
            {
                string a = text[..dots].Trim(), b = text[(dots + 2)..].Trim();
                if (!double.TryParse(a, NumberStyles.Float, CultureInfo.InvariantCulture, out double min)
                    || !double.TryParse(b, NumberStyles.Float, CultureInfo.InvariantCulture, out double max) || !(min <= max))
                {
                    throw new ArgumentException($"A scan range is MIN..MAX with MIN not above MAX, not '{text}' (in '{item}').");
                }

                return new Value(null, min, max, IsWhole(a) && IsWhole(b));
            }

            return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double v)
                ? new Value(null, v, v, IsWhole(text))
                : new Value(text, 0, 0, false);
        }

        private static bool IsWhole(string s) => !s.Contains('.') && !s.Contains('e', StringComparison.OrdinalIgnoreCase);

        public string Draw(double u)
        {
            if (Word is not null)
            {
                return Word;
            }

            double v = Min + u * (Max - Min);
            return Whole ? ((long)Math.Round(v)).ToString(CultureInfo.InvariantCulture) : Math.Round(v, 3).ToString("0.###", CultureInfo.InvariantCulture);
        }

        public override string ToString() => Word
            ?? (Min == Max ? Format(Min) : $"{Format(Min)}..{Format(Max)}");

        private string Format(double v) => Whole ? ((long)v).ToString(CultureInfo.InvariantCulture) : v.ToString("0.0##", CultureInfo.InvariantCulture);
    }

    private sealed record Step(string Transform, IImageTransform Effect, Value? Value, List<(string Key, Value Value)> Options, double Chance)
    {
        // The step with its value at `u` along its range, its options drawn from `random` (their low ends when none),
        // and a seed when the transform takes one and none is given.
        public ImageTransformStep Make(double u, int seed, Random? random = null)
        {
            var options = Options.Select(o => KeyValuePair.Create(o.Key, o.Value.Draw(random?.NextDouble() ?? u))).ToList();
            if (Effect.Keys.Contains("seed", StringComparer.OrdinalIgnoreCase) && !options.Any(o => o.Key.Equals("seed", StringComparison.OrdinalIgnoreCase)))
            {
                options.Add(KeyValuePair.Create("seed", seed.ToString(CultureInfo.InvariantCulture)));
            }

            return new ImageTransformStep(Transform, Value?.Draw(u), options);
        }

        public override string ToString() => Transform + (Value is { } v ? "=" + v : "")
            + (Chance < 1 ? "@" + Chance.ToString("0.###", CultureInfo.InvariantCulture) : "")
            + string.Concat(Options.Select(o => $",{o.Key}={o.Value}"));
    }
}

/// <summary>
/// The scan profiles. The library's (Idrak.Imaging's <c>LibraryScans</c>, by name): "clean" (a careful scan: rarely a
/// slight turn, light JPEG), "office" (an office scanner or a phone: sometimes a turn, blur, noise, JPEG, some lower
/// resolution), "old" (an old letter: faded, uneven and worn ink, tinted and stained paper, specks, bleed-through, low
/// resolution), "pale" (faint ink over the whole page), "worn" (broken strokes and thinned letters), "fax" (black and
/// white at low resolution, specks), "handled" (wrinkles, folds, a dog-ear, staples, clips, smudges, ink blots,
/// fingerprints, correction fluid, a sticky note), "marked" (struck through, underlined, crossed out, highlighted, notes
/// in the margins), "damaged" (torn edges and pieces, punch, worm and burn holes, scorched edges, scratches, ripped and
/// taped back, water), "scanner" (an edge shadow, streaks, uneven light, a curled edge, the page cut off), "aged"
/// (yellowed, sun-faded, foxed, tape glue), "copied" (photocopied, carbon, low toner, banding, a ghost image), "photo" (a
/// phone photo on a desk: glare, a hand's shadow, darker corners), "wrecked" (many kinds of damage at once) and "mixed"
/// (every effect at a small chance of its own); several are taken together on one page when joined with '+'
/// ("damaged+marked"). One written as text is a <see cref="ScanProfile"/>.
/// </summary>
public static class ScanProfiles
{
}
