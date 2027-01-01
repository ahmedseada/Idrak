// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// "paragraphs": where the paragraphs of a page stand, a row each: the box of its lines, how many they are and how far the
/// last one runs, how it lies, how large it is set, and in what weight and colour, as far as the document says. Numbers alone,
/// nothing of what they say. From a document's own runs, or from an image's ink. A page drawn like a measured one has its
/// text in these places: its headings, its full paragraphs and its short lines, its columns and its tables' cells.
/// </summary>
internal sealed class ParagraphsMeasure : IPageMeasure
{
    /// <summary>The columns' names.</summary>
    public const string X = "x", Base = "base", Width = "width", End = "end", Lines = "lines", Last = "last", Lies = "lies", Scale = "scale", Weight = "weight", Ink = "ink", Colour = "colour",
        Saturation = "saturation", Part = "part";

    // How far from an edge a line still lies on it, in heights of the letters: as the measure "layout" takes it.
    private const float Edge = 0.8f;

    // A run's colour spreads this much at least to have a hue: as the measure "fonts" takes it.
    private const float Grey = 0.12f;

    public string Name => PageMeasures.Paragraphs;

    public string Summary => "where the paragraphs of a page stand: each its place, its lines, how it lies, its size, weight and colour";

    public string Of => "paragraphs";

    public PageMeasureReads Reads => PageMeasureReads.Content | PageMeasureReads.Images;

    public IReadOnlySet<string> Keys => OptionKeys.None;

    public IReadOnlyList<string> Sets { get; } = ["--flow joined: where the text stands, line by line"];

    public IReadOnlyList<MeasuredColumn> Columns { get; } =
    [
        MeasuredColumn.Number(X, "share", 0.005, "its left edge, a share of the page's width") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Base, "share", 0.005, "where its first line stands (its letters' foot), a share of the page's height") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Width, "share", 0.005, "how wide its longest line is, a share of the page's width") with { Tolerance = 0.03 },
        MeasuredColumn.Number(End, "share", 0.005, "where its last line stands, a share of the page's height") with { Tolerance = 0.02 },
        MeasuredColumn.Number(Lines, "", 1, "its lines") with { Tolerance = 0 },
        MeasuredColumn.Number(Last, "share", 0.05, "how far its last line runs, a share of its longest (1 for a line alone)") with { Tolerance = 0.15 },
        MeasuredColumn.Word(Lies, "how it lies: justified, left, right or centred, a line alone by the edge it keeps"),
        MeasuredColumn.Number(Scale, "", 0.05, "how large it is set, over the size most of the page is; on an image, how tall its letters are over most of them") with { Tolerance = 0.1 },
        MeasuredColumn.Number(Weight, "", 100, "how heavy its letters are (400 regular, 700 bold), as the document's font says; on an image, bold where its strokes are clearly thicker than the page's") with { Tolerance = 0 },
        MeasuredColumn.Number(Ink, "", 0.02, "how dark it is (0 white, 1 black), as the document says; on an image, where its letters are of a colour") with { Tolerance = 0.05 },
        MeasuredColumn.Word(Colour, "its colour's hue by name, none for black, grey and white, as the document says; on an image, the colour its strokes have"),
        MeasuredColumn.Number(Saturation, "", 0.05, "how strong that colour is (0 grey, 1 pure)") with { Tolerance = 0.1 },
        MeasuredColumn.Word(Part, "where the part of the page it stands in lies among the others, by the cuts that part them, the widest first: a above, l left, r right, u under; nothing on a page of one part"),
    ];

    public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.Count == 0 ? new PageMeasureSettings(options) : throw new ArgumentException($"The page measure {Name} takes no settings ({string.Join(", ", options.Keys)}).", nameof(options));
    }

    public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(rows);
        var found = PageLines.Of(page);
        if (found.Size <= 0)
        {
            return;                                                            // a page with no line of text
        }

        float near = Edge * found.LetterHeight;
        var seen = found.Runs.Count == 0 && page.HasPixels ? Strokes(page, found) : null;
        for (int p = 0; p < found.Paragraphs.Count; p++)
        {
            var (first, count) = found.Paragraphs[p];
            float left = float.MaxValue, right = float.MinValue, longest = 0;
            for (int k = first; k < first + count; k++)
            {
                var line = found.Lines[k];
                (left, right, longest) = (Math.Min(left, line.Left), Math.Max(right, line.Right), Math.Max(longest, line.Width));
            }

            var (one, last) = (found.Lines[first], found.Lines[first + count - 1]);
            MeasuredValue weight = MeasuredValue.None, ink = weight, hue = weight, strong = weight;
            if (one.Run >= 0)
            {
                var run = found.Runs[one.Run];
                var colour = run.Mode == DocumentTextMode.Stroke ? run.StrokeColour : run.Colour;
                var (named, saturation) = FontsMeasure.ColourOf(colour, Grey);
                (weight, ink, hue, strong) = (FontsMeasure.WeightOf(run), Math.Round(1 - colour.Luma, 2), named, saturation);
            }
            else if (seen is not null)
            {
                weight = seen[p].Bold ? Bold : Regular;
                if (FontsMeasure.ColourOf(seen[p].Colour, Coloured) is { Hue: not "none" } shown)
                {
                    (ink, hue, strong) = (Math.Round(1 - seen[p].Colour.Luma, 2), shown.Hue, shown.Saturation);
                }
            }

            string cut = found.Cuts[one.Column];
            rows.Add(1, Share(left / found.Width), Share(one.Base / found.Height), Share((right - left) / found.Width), Share(last.Base / found.Height), count, count == 1 || longest <= 0 ? 1 : Math.Round(last.Width / longest, 2),
                found.Lies(p, near) is { } lies ? lies : MeasuredValue.Unknown("its lines keep no edge"), Math.Round(one.Size / found.Size, 2), weight, ink, hue, strong, cut.Length > 0 ? cut : MeasuredValue.None);
        }
    }

    // The weights an image tells apart, and how much thicker than the page's the strokes of bold letters are at least.
    private const int Regular = 400, Bold = 700;
    private const double Thicker = 1.2;

    // Ink paler than this share of black is a mark printed behind the text, not a letter's stroke.
    private const float Pale = 0.35f;

    // Strokes of an image are of a colour where its strongest and weakest parts are this far apart: a compressed black is a
    // little blue or brown.
    private const float Coloured = 0.2f;

    // What the strokes of each of an image's paragraphs are like. Bold is by how thick they are, twice the ink over the length
    // of its edges, over the thickness most of the page's text has; the colour is that of their darkest parts, for a stroke's
    // edge is half paper.
    private static (bool Bold, DocumentColour Colour)[] Strokes(MeasuredPage page, PageLines found)
    {
        var (ink, read) = PageInk.Reading(page);
        var grey = read.Span;
        byte[][] planes = LookColour.Planes(page.Pixels);
        var thick = new double[found.Paragraphs.Count];
        var colours = new DocumentColour[thick.Length];
        var usual = new List<(double Thick, double Width)>();
        for (int p = 0; p < thick.Length; p++)
        {
            var (first, count) = found.Paragraphs[p];
            double area = 0, edges = 0, width = 0, red = 0, green = 0, blue = 0, core = 0;
            for (int k = first; k < first + count; k++)
            {
                var line = found.Lines[k];
                int x0 = Math.Clamp((int)line.Left, 0, ink.Width - 1), x1 = Math.Clamp((int)line.Right + 1, x0 + 1, ink.Width);
                int y0 = Math.Clamp((int)(line.Base - 1.2f * line.Size), 0, ink.Height - 1), y1 = Math.Clamp((int)(line.Base + 0.5f * line.Size), y0 + 1, ink.Height);
                width += line.Width;
                for (int y = y0; y < y1; y++)
                {
                    float before = 0;
                    for (int x = x0; x < x1; x++)
                    {
                        float here = Dark(grey[y * ink.Width + x]);
                        area += here;
                        edges += Math.Abs(here - before) + (y > y0 ? Math.Abs(here - Dark(grey[(y - 1) * ink.Width + x])) : here);
                        before = here;
                        if (here > 0 && planes.Length >= 3)
                        {
                            int at = y * ink.Width + x;
                            double much = here * here * here * here;
                            (red, green, blue, core) = (red + much * planes[0][at], green + much * planes[1][at], blue + much * planes[2][at], core + much);
                        }
                    }
                }
            }

            thick[p] = edges > 0 ? 2 * area / edges : 0;
            colours[p] = core > 0 ? DocumentColour.Rgb((float)(red / core / 255), (float)(green / core / 255), (float)(blue / core / 255)) : DocumentColour.Black;
            usual.Add((thick[p], width));
        }

        // (Letters of another size have strokes as much thicker or thinner.)
        usual.Sort((a, b) => a.Thick.CompareTo(b.Thick));
        double half = usual.Sum(u => u.Width) / 2, most = 0;
        foreach (var (one, width) in usual)
        {
            most = one;
            if ((half -= width) <= 0)
            {
                break;
            }
        }

        return [.. thick.Select((t, p) => (most > 0 && t / most >= Thicker * Math.Max(1, found.Lines[found.Paragraphs[p].First].Size / found.Size is var scale && scale is > 1.25f ? scale : 1), colours[p]))];

        float Dark(byte level)
        {
            float dark = 1 - level / (float)Math.Max((byte)1, ink.Paper);
            return dark < Pale ? 0 : dark;
        }
    }

    // A paragraph of an image is a stamp's, a signature's or a drawing's ink, and no text, where this much of it lies on one.
    private const double OnMark = 0.6;

    // A line of an image across this much of the page whose letters are this much taller than the text's is a frame's rule; one
    // narrower than this is a speck, and letters this much taller than the text's are a hand's strokes or an ornament's.
    private const double Rule = 0.8, RuleTall = 1.4, Speck = 0.012, Broad = 2.5;

    // Letters of an image are as tall as the text's where they are less than this much taller or lower: a line of digits, one
    // without a tall letter, is set in the same size.
    private const double Taller = 1.5, Lower = 0.65;

    // The room kept between a cell's text and its lines, a share of the page's width; and the least a line reaches into a cell
    // to stand in it too.
    private const double CellSide = 0.004, CellReach = 0.012;

    // A cell of a table takes less of the page than this: a larger one is a frame round the page's own text.
    private const double FrameCell = 0.3;

    // How tall a line is where no measure says it, a share of the page's height.
    private const double UsualLetter = 0.012;

    /// <summary>
    /// The places of the page's text in the order it is read: the parts of the page from the top down, those side by side from
    /// the side the text starts at, a table row by row. What an image's ink shows of its marks and frames is left out.
    /// </summary>
    public void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Why is not null)
        {
            return;
        }

        bool rtl = page.RightToLeft, image = page.Sample.Of(PageMeasures.Page) is { Count: > 0 } what && what.Value(0, PageSizeMeasure.Source).Or("drawn") != "drawn";
        var shapes = page.Sample.Of(PageMeasures.Shapes) is { Why: null } found ? found : null;
        double tall = page.Sample.Of(PageMeasures.Letters) is { Count: > 0, Why: null } letters ? letters.Value(0, LettersMeasure.HeightShare).Or(UsualLetter) : UsualLetter;
        var places = new List<Place>(rows.Count);
        for (int r = 0; r < rows.Count; r++)
        {
            double x = rows.Value(r, X).Or(0), width = rows.Value(r, Width).Or(0), at = rows.Value(r, Base).Or(0), end = rows.Value(r, End).Or(at), scale = rows.Value(r, Scale).Or(1);
            if (image && (width < Speck || (width >= Rule && scale >= RuleTall) || scale >= Broad) || IsMarks(shapes, x, at - tall, width, end - at + tall, image))
            {
                continue;
            }

            if (image && scale > Lower && scale < Taller)
            {
                scale = 1;
            }

            // Lines nearer to each other than letters are tall stand side by side, not one under the other.
            int count = Math.Max(1, (int)rows.Value(r, Lines).Or(1));
            if (count > 1 && (end - at) / (count - 1) < Under * tall * scale)
            {
                (count, end) = (1, at);
            }

            string part = rows.Value(r, Part).Or("");
            places.Add(new Place(rtl ? part.Replace('l', '.').Replace('r', 'l').Replace('.', 'r') : part, new PageLikenessParagraph(x, at, width, end, count, Math.Clamp(rows.Value(r, Last).Or(1), 0.05, 1))
            {
                Alignment = rows.Value(r, Lies).Or("justified") switch { "centred" => PageAlignment.Center, "left" => rtl ? PageAlignment.End : PageAlignment.Start, "right" => rtl ? PageAlignment.Start : PageAlignment.End, _ => PageAlignment.Justify },
                Scale = Math.Clamp(scale, 0.3, 6), Weight = rows.Value(r, Weight) is { IsNumber: true } heavy ? (int)heavy.Number : null,
                Colour = rows.Value(r, Ink) is { IsNumber: true } ink ? FontsMeasure.Painted(rows.Value(r, Colour).Or("none"), rows.Value(r, Saturation).Or(0), ink.Number) : null,
            }));
        }

        if (image)
        {
            places = WithoutPattern(places);
        }

        Named(places, shapes);

        places.Sort((a, b) => string.CompareOrdinal(a.Part, b.Part) is var part && part != 0 ? part : a.Text.Base != b.Text.Base ? a.Text.Base.CompareTo(b.Text.Base) : rtl ? b.Text.X.CompareTo(a.Text.X) : a.Text.X.CompareTo(b.Text.X));
        for (int r = 0; shapes is not null && r < shapes.Count; r++)
        {
            Coded(places, shapes, r, tall, image, rtl);
            Parted(places, shapes, r, tall, image, rtl);
            if (Table.Of(shapes, r) is { } table)
            {
                InRows(places, table, rtl);
            }
        }

        // One place holds one text: a line found on one of a larger paragraph is that one's.
        var kept = new PageLikenessParagraph?[places.Count];
        foreach (int k in Enumerable.Range(0, places.Count).OrderByDescending(i => places[i].Text.Width * places[i].Text.Lines).ThenBy(i => i))
        {
            var one = places[k].Text;
            bool[] free = [.. Enumerable.Range(0, one.Lines).Select(i => !Array.Exists(kept, other => other is not null && IsOn(one, i, other, tall)))];
            kept[k] = Longest(one, free);
        }

        foreach (var paragraph in kept)
        {
            if (paragraph is not null)
            {
                page.Paragraph(paragraph);
            }
        }
    }

    // The strips at a page's head and foot, shares of its height, where a line apart from its text stands; and the widest a number
    // alone is, a share of its width.
    private const double HeadStrip = 0.06, FootStrip = 0.94, NumberWide = 0.05;

    // What stands at the page's head and foot: what repeats on its document's pages where that is known, else the lines in the
    // strips there, a short one alone the page's number.
    private static void Named(List<Place> places, MeasuredRows? shapes)
    {
        bool told = false;
        for (int r = 0; shapes is not null && r < shapes.Count; r++)
        {
            string? kind = shapes.Value(r, ShapesMeasure.Kind).Or("") switch
            {
                ShapeKinds.PageNumber => PageParts.PageNumber, ShapeKinds.Header => PageParts.HeadLine, ShapeKinds.Footer => PageParts.FootLine, _ => null,
            };
            if (kind is null)
            {
                continue;
            }

            told = true;
            const double Near = 0.006;
            double left = shapes.Value(r, ShapesMeasure.X).Or(0) - Near, top = shapes.Value(r, ShapesMeasure.Y).Or(0) - Near;
            double right = left + shapes.Value(r, ShapesMeasure.Width).Or(0) + 2 * Near, bottom = top + shapes.Value(r, ShapesMeasure.Height).Or(0) + 2 * Near;
            for (int k = 0; k < places.Count; k++)
            {
                // (The number is a part of the line at the foot, or beside it: it keeps its name.)
                var text = places[k].Text;
                if (text.Lines == 1 && text.Base >= top && text.Base <= bottom && text.X + text.Width / 2 >= left && text.X + text.Width / 2 <= right && (text.Kind is null || kind == PageParts.PageNumber)
                    && (kind != PageParts.PageNumber || text.Width <= 3 * (right - left)))
                {
                    places[k] = places[k] with { Text = text with { Kind = kind } };
                }
            }
        }

        for (int k = 0; k < places.Count; k++)
        {
            var text = places[k].Text;
            bool head = text.Base <= HeadStrip, foot = text.Base >= FootStrip;
            if (text.Kind is null && text.Lines == 1 && (head || foot))
            {
                bool alone = !places.Exists(p => !ReferenceEquals(p.Text, text) && Math.Abs(p.Text.Base - text.Base) < 0.01);
                places[k] = places[k] with { Text = text with { Kind = !told && alone && text.Width <= NumberWide && !places.Exists(p => p.Text.Kind == PageParts.PageNumber) ? PageParts.PageNumber : head ? PageParts.HeadLine : PageParts.FootLine } };
            }
        }
    }

    // Lines that start one even step further along than the one over them, down the page, are a pattern printed on it and no text.
    private static List<Place> WithoutPattern(List<Place> places)
    {
        const int Fewest = 8;                                                    // steps
        const double Step = 0.02, Even = 0.004;                                  // shares of the page's width: the least step, and how alike they are
        var down = places.Where(p => p.Text.Lines == 1).OrderBy(p => p.Text.Base).ToList();
        double[] steps = [.. down.Zip(down.Skip(1), (a, b) => Math.Abs(b.Text.X - a.Text.X)).Where(s => s >= Step).Order()];
        if (steps.Length < Fewest)
        {
            return places;
        }

        double usual = steps[steps.Length / 2];
        return steps.Count(s => Math.Abs(s - usual) <= Even) is var even && even >= Fewest && even >= 0.8 * (down.Count - 1) ? [.. places.Where(p => p.Text.Lines > 1)] : places;
    }

    // How far apart two baselines are at least where one line stands under the other, in the height of their letters.
    private const double Under = 1.0;

    // From one baseline of a paragraph to the next.
    private static double Pitch(PageLikenessParagraph text) => text.Lines > 1 ? (text.End - text.Base) / (text.Lines - 1) : 0;

    // Whether a line of a paragraph is printed over one of another.
    private static bool IsOn(PageLikenessParagraph one, int line, PageLikenessParagraph other, double tall)
    {
        double at = one.Base + line * Pitch(one), near = Under * tall * (one.Scale + other.Scale) / 2;
        if (Math.Min(one.X + one.Width, other.X + other.Width) - Math.Max(one.X, other.X) <= CellSide || at < other.Base - near || at > other.End + near)
        {
            return false;
        }

        return Enumerable.Range(0, other.Lines).Any(k => Math.Abs(other.Base + k * Pitch(other) - at) < near);
    }

    // The most lines of a paragraph that stand one under another and are all in `of`; null when none is.
    private static PageLikenessParagraph? Longest(PageLikenessParagraph text, bool[] of)
    {
        int first = 0, most = 0;
        for (int k = 0; k < of.Length;)
        {
            int count = 0;
            while (k + count < of.Length && of[k + count])
            {
                count++;
            }

            (first, most) = count > most ? (k, count) : (first, most);
            k += count + 1;
        }

        return most == 0 ? null : Some(text, first, most);
    }

    private static PageLikenessParagraph Some(PageLikenessParagraph text, int first, int count) => count == text.Lines ? text
        : text with { Base = text.Base + first * Pitch(text), End = text.Base + (first + count - 1) * Pitch(text), Lines = count, Last = first + count == text.Lines ? text.Last : 1 };

    // An image's lines at a machine-read code, whose bars are read as letters: a paragraph is parted into the lines above the code,
    // at it and under it, and one under it, read as tall as both, stands in the room left there.
    private static void Coded(List<Place> places, MeasuredRows shapes, int r, double tall, bool image, bool rtl)
    {
        string kind = shapes.Value(r, ShapesMeasure.Kind).Or("");
        if (!image || kind != ShapeKinds.Bars && !(kind == ShapeKinds.Picture && shapes.Value(r, ShapesMeasure.Shows).Or("") == "code"))
        {
            return;
        }

        const double Most = 0.25, Least = 0.6;                                   // how far a line may reach into the code, and how small what is under it may get
        double left = shapes.Value(r, ShapesMeasure.X).Or(0), top = shapes.Value(r, ShapesMeasure.Y).Or(0), right = left + shapes.Value(r, ShapesMeasure.Width).Or(0), bottom = top + shapes.Value(r, ShapesMeasure.Height).Or(0);
        for (int k = 0; k < places.Count; k++)
        {
            var text = places[k].Text;
            if (text.X >= right || text.X + text.Width <= left)
            {
                continue;
            }

            double high = tall * text.Scale;
            bool Meets(int line)
            {
                double at = text.Base + line * Pitch(text);
                return Math.Min(at, bottom) - Math.Max(at - high, top) > Most * tall;
            }

            int first = 0;
            while (first < text.Lines && !Meets(first))
            {
                first++;
            }

            int past = first;
            while (past < text.Lines && Meets(past))
            {
                past++;
            }

            if (first == text.Lines)
            {
                continue;
            }

            // The lines that meet it: beside the code, or, their baseline under it, in what room there is.
            var pieces = new List<Place>(4);
            if (first > 0)
            {
                pieces.Add(places[k] with { Text = Some(text, 0, first) });
            }

            for (int line = first; line < past; line++)
            {
                var own = Some(text, line, 1);
                double room = (own.Base - bottom) / tall;
                if (room >= Least)
                {
                    pieces.Add(places[k] with { Text = own with { Scale = Math.Min(own.Scale, room) } });
                    continue;
                }

                (double From, double To) before = (own.X, Math.Min(own.X + own.Width, left - CellSide)), after = (Math.Max(own.X, right + CellSide), own.X + own.Width);
                foreach (var (from, to) in rtl ? [after, before] : new[] { before, after })
                {
                    if (to - from >= 2 * CellReach)
                    {
                        pieces.Add(places[k] with { Text = own with { X = from, Width = to - from, Scale = Math.Min(own.Scale, 1) } });
                    }
                }
            }

            int added = pieces.Count;
            if (past < text.Lines)
            {
                pieces.Add(places[k] with { Text = Some(text, past, text.Lines - past) });     // (looked at again: the code may reach a line of it too)
            }

            places.RemoveAt(k);
            places.InsertRange(k, pieces);
            k += added - 1;
        }
    }

    // A paragraph, and where its part of the page stands in the order it is read.
    private readonly record struct Place(string Part, PageLikenessParagraph Text);

    // A grid's edges, as shares of the page.
    private sealed record Table(double[] Across, double[] Down)
    {
        public static Table? Of(MeasuredRows shapes, int r)
        {
            if (shapes.Value(r, ShapesMeasure.Kind).Or("") != ShapeKinds.Grid || Edges(shapes, r, ShapesMeasure.Widths, ShapesMeasure.ColumnCount, ShapesMeasure.X, ShapesMeasure.Width) is not { } across
                || Edges(shapes, r, ShapesMeasure.Heights, ShapesMeasure.RowCount, ShapesMeasure.Y, ShapesMeasure.Height) is not { } down)
            {
                return null;
            }

            static double Widest(double[] edges) => Enumerable.Range(1, edges.Length - 1).Max(k => edges[k] - edges[k - 1]);
            return Widest(across) * Widest(down) > FrameCell ? null : new Table(across, down);
        }

        private static double[]? Edges(MeasuredRows shapes, int r, string sizes, string count, string from, string length)
        {
            string said = shapes.Value(r, sizes).Or("");
            double[] parts = said == "even" ? [.. Enumerable.Repeat(1.0, (int)Math.Max(1, shapes.Value(r, count).Or(1)))]
                : [.. said.Split(':').Select(s => double.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double part) ? part : 0)];
            double all = parts.Sum(), start = shapes.Value(r, from).Or(0), whole = shapes.Value(r, length).Or(0), at = 0;
            return !(all > 0) || !(whole > 0) ? null : [start, .. parts.Select(p => start + whole * (at += p) / all)];
        }
    }

    // The paragraphs that stand in a table, where the first of them is read: cell by cell in the order of its rows, a line that
    // runs through several cells parted where they are, and lines one under another in several rows each in its own.
    private static void InRows(List<Place> places, Table table, bool rtl)
    {
        var inside = new List<(int Row, int Column, Place Place)>();
        int first = -1;
        var (across, down) = table;
        for (int k = 0; k < places.Count;)
        {
            var text = places[k].Text;
            double middle = text.X + text.Width / 2;
            if (middle < across[0] || middle > across[^1] || text.Base < down[0] || text.Base > down[^1] + 0.002)
            {
                k++;
                continue;
            }

            first = first < 0 ? k : first;
            places.RemoveAt(k);
            double pitch = text.Lines > 1 ? (text.End - text.Base) / (text.Lines - 1) : 0;
            for (int line = 0; line < text.Lines;)
            {
                // The lines that stand in one row.
                double at = text.Base + line * pitch;
                int row = Of(down, at), count = 1;
                while (line + count < text.Lines && Of(down, at + count * pitch) == row)
                {
                    count++;
                }

                double last = line + count == text.Lines ? text.Last : 1;
                for (int c = 0; c + 1 < across.Length; c++)
                {
                    double from = Math.Max(text.X, across[c] + CellSide), to = Math.Min(text.X + text.Width, across[c + 1] - CellSide);
                    if (to - from >= CellReach)
                    {
                        inside.Add((row, c, new Place("", text with { Kind = PageParts.Cell, X = from, Width = to - from, Base = at, End = at + (count - 1) * pitch, Lines = count, Last = last })));
                    }
                }

                line += count;
            }
        }

        if (first >= 0)
        {
            places.InsertRange(first, inside.OrderBy(i => i.Row).ThenBy(i => rtl ? -i.Column : i.Column).ThenBy(i => i.Place.Text.Base).Select(i => i.Place));
        }

        static int Of(double[] edges, double at)
        {
            int k = 0;
            while (k + 2 < edges.Length && at > edges[k + 1] + 0.001)
            {
                k++;
            }

            return k;
        }
    }

    // A line that was found to run on through an emblem or a code, or over the side of a box, is parted there: words stand
    // beside those, and inside or outside of a box.
    private static void Parted(List<Place> places, MeasuredRows shapes, int r, double tall, bool image, bool rtl)
    {
        string kind = shapes.Value(r, ShapesMeasure.Kind).Or("");
        bool box = kind == ShapeKinds.Box && shapes.Value(r, ShapesMeasure.Line).Or("none") != "none";
        if (!box && kind is not (ShapeKinds.Emblem or ShapeKinds.Bars) && !(image && kind == ShapeKinds.Picture))
        {
            return;
        }

        double left = shapes.Value(r, ShapesMeasure.X).Or(0), top = shapes.Value(r, ShapesMeasure.Y).Or(0), right = left + shapes.Value(r, ShapesMeasure.Width).Or(0), bottom = top + shapes.Value(r, ShapesMeasure.Height).Or(0);
        for (int k = 0; k < places.Count; k++)
        {
            var text = places[k].Text;
            double from = text.X, to = text.X + text.Width, high = text.End - text.Base + tall;
            if (Math.Min(bottom, text.End) - Math.Max(top, text.Base - tall) < 0.5 * high || from >= right || to <= left)
            {
                continue;
            }

            // Beside it on both sides; and what is inside a box.
            var pieces = new List<(double From, double To)>(3) { (from, Math.Min(to, left - CellSide)), (Math.Max(from, right + CellSide), to) };
            if (box)
            {
                pieces.Insert(1, (Math.Max(from, left + CellSide), Math.Min(to, right - CellSide)));
                if (from >= left - CellSide && to <= right + CellSide)
                {
                    continue;                                                  // all of it stands in the box
                }
            }

            var place = places[k];
            places.RemoveAt(k);
            var kept = pieces.Where(p => p.To - p.From >= 2 * CellReach).Select(p => place with { Text = text with { X = p.From, Width = p.To - p.From } });
            var own = (rtl ? kept.Reverse() : kept).ToList();
            places.InsertRange(k, own);
            k += own.Count - 1;
        }
    }

    // Whether a place lies on a mark, whose name is a part of it; of an image, on a picture, a code or a hand's writing too: its
    // ink is that one's.
    private static bool IsMarks(MeasuredRows? shapes, double x, double y, double width, double height, bool image)
    {
        for (int r = 0; shapes is not null && r < shapes.Count; r++)
        {
            string kind = shapes.Value(r, ShapesMeasure.Kind).Or("");
            if (kind is not (ShapeKinds.Emblem or ShapeKinds.Stamp or ShapeKinds.Bars) && !(image && kind is ShapeKinds.Signature or ShapeKinds.Picture))
            {
                continue;
            }

            double left = shapes.Value(r, ShapesMeasure.X).Or(0), top = shapes.Value(r, ShapesMeasure.Y).Or(0);
            double shared = Math.Min(x + width, left + shapes.Value(r, ShapesMeasure.Width).Or(0)) - Math.Max(x, left), high = Math.Min(y + height, top + shapes.Value(r, ShapesMeasure.Height).Or(0)) - Math.Max(y, top);
            if (shared > 0 && high > 0 && shared * high >= OnMark * width * height)
            {
                return true;
            }
        }

        return false;
    }

    private static double Share(float share) => Math.Round(Math.Clamp(share, 0, 1), 4) + 0.0;
}
