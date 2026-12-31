// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging.Shaping;

namespace Idrak.Imaging.Completion;

/// <summary>A font's pen for a group of characters, in font units: how wide its upright and level strokes are, how far it leans (units across a unit of height), whether its strokes end round, and whether any of it was read from the font.</summary>
internal sealed record FontPen(double Stem, double Bar, double Slope, bool Round, bool Measured)
{
    /// <summary>How many times the usual pen it is, where only the weight the font says it has tells (1 for one read from the font).</summary>
    public double Times { get; init; } = 1;
}

/// <summary>A font's dot: its shape around (0, 0), and whether it is the font's own.</summary>
internal sealed record FontDot(GlyphShape Shape, double Width, double Height, bool Measured);

/// <summary>
/// The page a glyph is drawn on, in one font: where the data's numbers lie, with the pen and dot of the font.
/// </summary>
internal sealed class FontPage
{
    private readonly (double At, double Y)[] _knots;
    private readonly double _above, _below;                                          // the first heights over and under the line glyphs stand on
    private readonly bool _inset, _widthsMeasured;

    public FontPage(GridRule rule, FontStyle style)
    {
        Rule = rule;
        Pen = style.Pen(rule.Pen);
        Dot = style.Dot(rule.Dot);
        Unit = style[rule.Unit] / rule.UnitOf;
        Bearing = style[rule.Bearing];
        _inset = rule.Inset;
        _knots = [.. rule.Heights.OrderBy(h => h.At).Select(h => (h.At, style[h.Measure]))];
        _above = _knots.Where(k => k.At > 0).Select(k => k.At).DefaultIfEmpty(1e9).First();
        _below = _knots.Where(k => k.At < 0).Select(k => k.At).DefaultIfEmpty(-1e9).Last();
        var wide = new List<double>();
        foreach (var (character, width) in rule.Widths)
        {
            if (style.Font.Has(character) && !style.Font.Foreign.ContainsKey(character))
            {
                var shape = style.Font.Shape(style.Font.Glyph(character));
                wide.Add((Pen.Slope == 0 ? shape : shape.Leaned(-Pen.Slope)).Bounds.Width / (width * Unit));
            }
        }

        _widthsMeasured = wide.Count > 0;
        Wide = _widthsMeasured ? Math.Clamp(InkMeasure.Median(wide), 0.55, 1.7) : 1;
    }

    // The same pen and dot on a page as high as it is wide: what is written small on a letter keeps its shape, whatever
    // the letter's own heights are.
    private FontPage(FontPage of)
    {
        Rule = of.Rule;
        Pen = of.Pen;
        Dot = of.Dot;
        Unit = of.Unit;
        Bearing = of.Bearing;
        Wide = 1;
        _knots = [(0, 0)];
        _above = 1e9;
        _below = -1e9;
    }

    /// <summary>This page with every height in the data's own proportion.</summary>
    public FontPage Even => _even ??= new FontPage(this);

    private FontPage? _even;

    public GridRule Rule { get; }

    public FontPen Pen { get; }

    public FontDot Dot { get; }

    /// <summary>A unit of the data, in font units.</summary>
    public double Unit { get; }

    /// <summary>How much wider than the data the font's own characters are.</summary>
    public double Wide { get; }

    /// <summary>The space a straight stroke leaves beside it.</summary>
    public double Bearing { get; }

    /// <summary>Whether the data's numbers say where the ink ends.</summary>
    public bool Inset => _inset;

    /// <summary>Where the height <paramref name="v"/> of the data lies in the font.</summary>
    public double Y(double v)
    {
        var k = _knots;
        if (v <= k[0].At || k.Length == 1)
        {
            return k[0].Y + (v - k[0].At) * Unit;
        }

        for (int i = 1; i < k.Length; i++)
        {
            if (v <= k[i].At)
            {
                return k[i - 1].Y + (v - k[i - 1].At) * (k[i].Y - k[i - 1].Y) / (k[i].At - k[i - 1].At);
            }
        }

        return k[^1].Y + (v - k[^1].At) * Unit;
    }

    /// <summary>How wide the ink of a glyph <paramref name="width"/> wide in the data is.</summary>
    public double Width(double width)
    {
        double w = width * Unit * Wide;
        if (!_inset)
        {
            return w;
        }

        // A heavier pen than the data's own (its 85 units) needs room for its counters, unless the font's own widths said so.
        w += _widthsMeasured || width == 0 ? 0 : 0.55 * (Pen.Stem - 85 * Unit);
        return Math.Max(w, Pen.Stem);
    }

    /// <summary>A point of a glyph <paramref name="width"/> wide, for strokes of <paramref name="pen"/> of the pen's width.</summary>
    public Vec Point(Vec v, double width, double pen)
    {
        double stem = Pen.Stem * pen, bar = Pen.Bar * pen, w = Width(width);
        double x = !_inset ? v.X * Unit * Wide : width > 0 ? stem / 2 + v.X / width * (w - stem) : w / 2 + v.X * Unit;

        // Each height but the one strokes run along is where the ink ends: the pen's middle runs half a stroke inside it.
        double inside;
        if (_knots.Length == 1)
        {
            inside = 0;
        }
        else if (_inset)
        {
            inside = v.Y <= 0 ? 1 : v.Y >= _above ? -1 : 1 - 2 * v.Y / _above;
        }
        else
        {
            inside = v.Y >= 0 ? -Math.Min(1, v.Y / _above) : Math.Min(1, v.Y / _below);
        }

        return new Vec(x, Y(v.Y) + inside * bar / 2);
    }
}

/// <summary>
/// What a font looks like, read from its own ink as the data asks: heights, widths and bearings (the median over the
/// characters it has), its pens (the runs of ink across its upright strokes and up its level ones), its lean, its dots
/// and how its strokes end. What it has nothing to read from is worked out from what it has.
/// </summary>
internal sealed class FontStyle
{
    private readonly CompletionData _data;
    private readonly StyleChoice _choice;
    private readonly double _heavy;                                            // how many times the usual pen the font's is, by the weight it says it has
    private readonly Dictionary<string, (double Value, bool Measured)> _measures = new(StringComparer.Ordinal);
    private readonly Dictionary<string, FontPen> _pens = new(StringComparer.Ordinal);
    private readonly Dictionary<string, FontDot> _dots = new(StringComparer.Ordinal);
    private readonly Dictionary<string, FontPage> _pages = new(StringComparer.Ordinal);

    public FontStyle(SourceFont font, CompletionData data, StyleChoice choice)
    {
        Font = font;
        _data = data;
        _choice = choice;
        _heavy = Heavy(font.Given, data.Weights);
        _measures["baseline"] = (0, true);
        _measures["em"] = (font.Units, true);

        // Everything the data names is read here, once, so nothing changes while glyphs are made on many threads.
        foreach (string name in data.Measures.Keys)
        {
            Measured(name, 0);
        }

        foreach (string name in data.Pens.Keys)
        {
            Pen(name);
        }

        foreach (string name in data.Dots.Keys)
        {
            Dot(name, 0);
        }

        foreach (var grid in data.Grids.Values)
        {
            _pages[grid.Name] = new FontPage(grid, this);
        }
    }

    public SourceFont Font { get; }

    /// <summary>The measure <paramref name="name"/>, in font units.</summary>
    public double this[string name] => _measures[name].Value;

    /// <summary>Whether the measure <paramref name="name"/> was read from the font itself.</summary>
    public bool IsMeasured(string name) => _measures[name].Measured;

    public FontPen Pen(string name) => _pens.TryGetValue(name, out var pen) ? pen : _pens[name] = ReadPen(_data.Pens[name], 0);

    public FontDot Dot(string name) => _dots[name];

    public FontPage Page(string grid) => _pages[grid];

    /// <summary>The space the font leaves between a letter of <paramref name="group"/> and a mark on it, in font units.</summary>
    public double Gap(LayoutGroup? group) => group is null ? 0.05 * Font.Units
        : group.Space is { } space && IsMeasured(space) ? Math.Clamp(this[space], 0.015 * Font.Units, 0.2 * Font.Units) : group.Gap * Font.Units;

    // What the font draws for a character it is measured by (a digit it writes as another script's is none of those).
    private DrawnText? Drawn(int character, string? form) => Font.Foreign.ContainsKey(character) ? null : Font.Draw(character, form);

    private (double Value, bool Measured) Measured(string name, int depth)
    {
        if (_measures.TryGetValue(name, out var known))
        {
            return known;
        }

        var rule = _data.Measures[name];
        var values = new List<double>();
        foreach (int c in rule.Characters)
        {
            if (Drawn(c, rule.Form) is { } drawn && Read(rule, drawn) is { } value)
            {
                values.Add(value);
            }
        }

        (double, bool) result = (rule.Em * Font.Units, false);
        if (values.Count > 0)
        {
            result = (InkMeasure.Median(values), true);
        }
        else if (depth < 8)
        {
            // The first of the others that was read from the font.
            foreach (var (other, factor) in rule.Else)
            {
                if (Measured(other, depth + 1) is { Measured: true } m)
                {
                    double value = m.Value * factor;
                    result = (rule.Range is var (least, most) ? Math.Clamp(value, least * Font.Units, most * Font.Units) : value, false);
                    break;
                }
            }
        }

        if (!result.Item2 && result.Item1 == rule.Em * Font.Units && rule.Grows is var (pen, share) && Pen(pen) is { Times: > 1 } heavy)
        {
            result.Item1 += Math.Max(0, heavy.Bar - (_data.Pens[pen].BarEm * Font.Units)) * share;
        }

        if (depth == 0)
        {
            _measures[name] = result;
        }

        return result;
    }

    private double? Read(MeasureRule rule, DrawnText drawn)
    {
        var box = (rule.Pen is { } pen && Pen(pen).Slope is not 0 and var slope ? drawn.Shape.Leaned(-slope) : drawn.Shape).Bounds;
        switch (rule.Kind)
        {
            case MeasureKind.Top: return box.MaxY;
            case MeasureKind.Bottom: return box.MinY;
            case MeasureKind.Center: return box.CenterY;
            case MeasureKind.Width: return box.Width;
            case MeasureKind.Height: return box.Height;
            case MeasureKind.Advance: return drawn.Advance;
            case MeasureKind.Bearing: return (box.MinX + drawn.Advance - box.MaxX) / 2;
            case MeasureKind.Gap:
            {
                // From the top of a letter's body to the lowest of what is written over it.
                var pieces = drawn.Shape.Pieces();
                if (pieces.Count < 2)
                {
                    return null;
                }

                var body = pieces.MaxBy(p => Math.Abs(p.Area))!;
                double over = double.MaxValue;
                foreach (var piece in pieces)
                {
                    over = ReferenceEquals(piece, body) ? over : Math.Min(over, piece.Bounds.MinY);
                }

                return over > body.Bounds.MaxY ? over - body.Bounds.MaxY : null;
            }

            default:
            {
                // Where a joined letter's stroke leaves it: the middle of the lowest run just inside its left edge (or, of a
                // stroke that only joins, at its middle).
                double x = rule.Form is null ? box.CenterX : Math.Max(box.MinX, 0) + 0.012 * Font.Units;
                var runs = drawn.Shape.Runs(x, down: true);
                return runs.Count > 0 ? (runs[0].From + runs[0].To) / 2 : null;
            }
        }
    }

    private FontPen ReadPen(PenRule rule, int depth)
    {
        double stem = Stroke(rule.Stem, rule.StemElse, null, down: false), bar = Stroke(rule.Bar, rule.BarElse, rule.Form, down: true), slope = 0;
        bool? round = null;
        double? lean = Leaning(rule.Slant);
        if (lean is { } read)
        {
            slope = Math.Abs(read) < 0.035 || Math.Abs(read) > 0.7 ? 0 : read;            // an upright hand wavers a little
        }

        int flat = 0, rounded = 0;
        foreach (int c in rule.Ends)
        {
            if (Drawn(c, null) is { } drawn)
            {
                // What a stroke's box holds past its ink: nothing of a flat bar, a fifth of the pen squared of a round-ended one.
                var straight = drawn.Shape.Leaned(-slope);
                var box = straight.Bounds;
                double pen = Math.Min(box.Width, box.Height), corners = (box.Width * box.Height - Math.Abs(straight.Area)) / Math.Max(1, pen * pen);
                _ = corners < 0.1 ? flat++ : rounded++;
            }
        }

        if (flat + rounded > 0)
        {
            round = rounded > flat;
        }

        // Another pen counts only when the font's own ink says it, so its own others are not asked.
        bool measured = stem > 0 || bar > 0;
        if (!measured && depth == 0)
        {
            foreach (var (other, factor) in rule.Else)
            {
                var pen = ReadPen(_data.Pens[other], depth + 1);
                if (pen.Measured)
                {
                    (stem, bar, slope) = (pen.Stem * factor, pen.Bar * factor, rule.Slant.Length > 0 ? pen.Slope : slope);
                    if (Array.Find(rule.Broad, b => b.Pen == other) is { Pen: not null } broad)
                    {
                        // Another script may write its level strokes the broad ones: as broad here where strokes stand.
                        stem = Math.Max(stem, bar);
                        bar = stem * broad.Level;
                    }
                    else if (Array.IndexOf(rule.Even, other) >= 0)
                    {
                        // Another script's contrast is not this one's: a pen as wide both ways.
                        stem = bar = (stem + bar) / 2;
                    }

                    round ??= pen.Round;
                    break;
                }
            }
        }

        // Nothing of its own to lean by: it leans with a hand that leans clearly, as far as such letters are written.
        if (lean is null && slope == 0 && rule.Follow is var (characters, least, most) && Leaning(characters) is { } with && with >= least)
        {
            slope = Math.Min(with, most);
        }

        bool said = stem <= 0 && bar <= 0;                                     // nothing read, of any script: the weight the font says it has

        // One of the two alone: strokes as wide both ways, as a pen without contrast draws them.
        stem = stem > 0 ? stem : bar > 0 ? bar : Math.Min(rule.StemEm * _heavy, rule.Most.Stem) * Font.Units;
        bar = bar > 0 ? bar : stem > 0 && measured ? stem : Math.Min(rule.BarEm * _heavy, rule.Most.Bar) * Font.Units;
        double scale = depth == 0 ? _choice.Pen : 1;
        return new FontPen(stem * scale, bar * scale, _choice.Slant ?? slope, _choice.Round ?? round ?? false, measured) { Times = said ? stem / (rule.StemEm * Font.Units) : 1 };
    }

    // How many times the usual pen a font's is, by the weight its OS/2 table says, no less than bold for a bold name.
    private static double Heavy(IFontFace face, (double Weight, double Times)[] weights)
    {
        if (weights.Length == 0)
        {
            return 1;
        }

        var os2 = face.Table("OS/2").Span;
        double weight = os2.Length >= 6 && Bytes.U16(os2, 4) is >= 100 and <= 1000 and var said ? said : 400;
        weight = weight < 600 && FontNameParts.Of($"{face.Family} {face.Style}").Bold ? 700 : weight;
        int above = Array.FindIndex(weights, w => w.Weight >= weight);
        if (above <= 0)
        {
            return above == 0 ? weights[0].Times : weights[^1].Times;
        }

        var (from, to) = (weights[above - 1], weights[above]);
        return from.Times + ((to.Times - from.Times) * (weight - from.Weight) / (to.Weight - from.Weight));
    }

    // How thick the strokes of the characters of these the font has are (the median); where it has none, those of the first
    // others it has any of, each read as the data says. 0 when it has none of all.
    private double Stroke(int[] characters, PenCharacters[] others, string? form, bool down)
    {
        var values = new List<double>();
        void Read(in PenCharacters of)
        {
            foreach (int c in of.Characters)
            {
                if (Drawn(c, form) is { } drawn && Thickness(drawn.Shape, down, of.Share) is { } t)
                {
                    values.Add(t / of.Factor);
                }
            }
        }

        Read(new PenCharacters(characters, 1, 0.5));
        for (int i = 0; i < others.Length && values.Count == 0; i++)
        {
            Read(others[i]);
        }

        return InkMeasure.Median(values);
    }

    // The lean of the characters of these the font draws with one plain stem (the median), or null.
    private double? Leaning(int[] characters)
    {
        var values = new List<double>();
        foreach (int c in characters)
        {
            if (Drawn(c, null) is { } drawn && Lean(drawn.Shape) is { } s)
            {
                values.Add(s);
            }
        }

        return values.Count > 0 ? InkMeasure.Median(values) : null;
    }

    /// <summary>
    /// The width of a glyph's strokes: the middle one of its runs of ink across (or, <paramref name="down"/>, up) it, away from
    /// its ends, or the one at another share of them; null for no ink.
    /// </summary>
    internal static double? Thickness(GlyphShape shape, bool down, double share = 0.5)
    {
        var box = shape.Bounds;
        double from = down ? box.MinX : box.MinY, size = down ? box.Width : box.Height;
        if (size <= 0)
        {
            return null;
        }

        var lengths = new List<double>();
        const int Lines = 21;
        for (int i = 0; i < Lines; i++)
        {
            foreach (var (a, b) in shape.Runs(from + size * (0.14 + 0.72 * i / (Lines - 1)), down))
            {
                lengths.Add(b - a);
            }
        }

        if (lengths.Count == 0 || share == 0.5)
        {
            return lengths.Count > 0 ? InkMeasure.Median(lengths) : null;
        }

        lengths.Sort();
        return lengths[(int)(share * lengths.Count)];
    }

    // How far a stem leans: its middle's step across between a quarter and three quarters of its height.
    private static double? Lean(GlyphShape shape)
    {
        var box = shape.Bounds;
        double low = box.MinY + box.Height * 0.25, high = box.MinY + box.Height * 0.75;
        if (high - low < 1)
        {
            return null;
        }

        var a = shape.Runs(low);
        var b = shape.Runs(high);
        return a.Count == 0 || a.Count != b.Count ? null : ((b[0].From + b[0].To) - (a[0].From + a[0].To)) / 2 / (high - low);
    }

    private FontDot Dot(string name, int depth)
    {
        if (_dots.TryGetValue(name, out var known))
        {
            return known;
        }

        var rule = _data.Dots[name];
        foreach (int c in rule.Characters)
        {
            if (Drawn(c, rule.Form) is not { } drawn)
            {
                continue;
            }

            var dot = drawn.Shape.Pieces().MinBy(p => Math.Abs(p.Area))!;
            var box = dot.Bounds;
            if (box.Width < 0.26 * Font.Units && box.Height < 0.26 * Font.Units && box.Height > 0)
            {
                return _dots[name] = new FontDot(dot.Moved(-box.CenterX, -box.CenterY), box.Width, box.Height, true);
            }
        }

        if (depth < 8)
        {
            foreach (string other in rule.Else)
            {
                if (Dot(other, depth + 1) is { Measured: true } dot)
                {
                    return _dots[name] = dot with { Measured = false };
                }
            }
        }

        var pen = Pen(rule.Pen);
        double size = Math.Max(pen.Stem, pen.Bar) * rule.Size;
        var shape = pen.Round ? GlyphShape.Ellipse(default, size / 2, size / 2)
            : GlyphShape.Polygon(new Vec(-size / 2, -size / 2), new Vec(-size / 2, size / 2), new Vec(size / 2, size / 2), new Vec(size / 2, -size / 2));
        var made = new FontDot(shape, size, size, false);
        if (depth == 0)
        {
            _dots[name] = made;
        }

        return made;
    }
}

/// <summary>What the caller sets of a font's look over what is read: a share of the pen, whether strokes end round, and the lean (null: as read).</summary>
internal readonly record struct StyleChoice(double Pen, bool? Round, double? Slant);
