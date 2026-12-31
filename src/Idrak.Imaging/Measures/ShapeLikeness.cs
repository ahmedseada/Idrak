// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using static Idrak.Imaging.Measures.ShapesMeasure;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The settings that draw a measured page's shapes again: each a step of the layout "shapes" at its place, with its line,
/// tone or colour, sides, rows and columns; a stamp- or signature-like mark one of the library's own designs in its box; a
/// picture, an emblem and a watermark the user's, else a neutral one in its main colours, a watermark's words as pale as they
/// were; a machine-read code one of made-up digits. Watermarks, large pictures and fills come first, since the rest lies on
/// them. Each step says what it draws (<see cref="ShapeStep.As"/>). A shape that holds text says how many lines of the page's text it takes.
/// A page with nothing to draw is drawn without the ornaments a layout would draw by itself.
/// </summary>
internal static class ShapeLikeness
{
    // The size text is set at and the page's width when no other measure says (the middle of what a page's style draws).
    private const double UsualSize = 31, UsualWidth = 1240;

    // A box taller than this share of the page is a frame round the page's text, not one with text of its own.
    private const double Frame = 0.3;

    // A picture of this much of the page or more is what the page's other shapes stand on.
    private const double Large = 0.05;

    // What stands at the page's edge and covers less than this of its box is a decoration that runs out from there.
    private const double AtEdge = ShapeMarks.AtEdge, Decoration = 0.85;

    // A picture that covers less than this of its box lets the page's text show between what is on it: with text in it, it is
    // drawn no darker than this, so that no word is lost on it.
    private const double Opaque = 0.5, Readable = 0.3;

    // Pixels kept clear at the page's edges besides three strokes, as the layout keeps them.
    private const double Clear = 2;

    public static IReadOnlyList<string> Sets { get; } = ["--layout shapes", "--shapes", "--page stroke", "--page rule, emblem, stamp and signature (0 where the page has none)"];

    public static void Set(MeasuredRows rows, PageLikeness page)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(page);
        if (rows.Why is not null)
        {
            return;                                                              // nothing is known of its shapes
        }

        // The page's own stroke: the one most of its lines are drawn with; each step's width is a factor of it.
        double pixels = Set(page, "width") ?? (page.Sample.Of(PageMeasures.Page) is { Count: > 0 } size ? size.Value(0, PageSizeMeasure.Width).Or(0) * page.PixelsPerPoint : 0);
        pixels = pixels > 0 ? pixels : UsualWidth;
        double body = Set(page, "size") ?? UsualSize, stroke = Math.Max(1, Middle(rows) * pixels / 1000), high = Set(page, "height") ?? pixels * Math.Sqrt(2);
        List<string> marks = [], pictures = [], under = [], steps = [];
        var left = Undrawn(rows);
        var place = new Placing(page, (3 * stroke + Clear) / pixels, (3 * stroke + Clear) / high);
        for (int r = 0; r < rows.Count; r++)
        {
            Step(rows, r, stroke * 1000 / pixels, place, marks, pictures, under, steps);
        }

        if (marks.Count + pictures.Count + under.Count + steps.Count == 0)
        {
            foreach (string what in left)
            {
                page.Leave(what);
            }

            foreach (string ornament in (ReadOnlySpan<string>)["rule", "emblem", "stamp", "signature"])
            {
                page.Page(ornament, 0);
            }

            return;
        }

        foreach (string what in left)
        {
            page.Leave(what);
        }

        page.Layout = "shapes";
        page.Page("stroke", Math.Clamp(stroke / body, 0.005, 1));
        foreach (string step in marks.Concat(pictures).Concat(under).Concat(steps))
        {
            page.Shape(step);
        }
    }

    // What the page has that no step draws: the kinds with none, and what a step does not take of the others.
    private static SortedSet<string> Undrawn(MeasuredRows rows)
    {
        var left = new SortedSet<string>(StringComparer.Ordinal);
        for (int r = 0; r < rows.Count; r++)
        {
            if (rows.Value(r, Kind).Or("") == ShapeKinds.Curve)
            {
                left.Add("curves");
            }
        }

        return left;
    }

    // A page setting that is one number, or the middle of a range of them; null when it is not set.
    private static double? Set(PageLikeness page, string key)
    {
        foreach (var (name, value) in page.PageSettings)
        {
            if (name.Equals(key, StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    var (least, most) = PageOptions.Range(key, value, 0, 1e6f);
                    return (least + most) / 2;
                }
                catch (ArgumentException)
                {
                    return null;
                }
            }
        }

        return null;
    }

    // The middle one of the lines' widths, in thousandths of the page's width (1.6 without any: two pixels of 1240).
    private static double Middle(MeasuredRows rows)
    {
        var widths = new List<double>();
        for (int r = 0; r < rows.Count; r++)
        {
            if (rows.Value(r, Stroke) is { IsNumber: true } width && !rows.Value(r, Line).Or("none").Equals("none", StringComparison.Ordinal))
            {
                widths.Add(width.Number);
            }
        }

        widths.Sort();
        return widths.Count == 0 ? 1.6 : widths[widths.Count / 2];
    }

    // Where a step is placed: shares of the page, counted from what the layout keeps clear at its edges.
    private sealed class Placing(PageLikeness page, double sides, double ends)
    {
        public PageLikeness Page { get; } = page;

        /// <summary>What is at the page's edge, as a share of its height.</summary>
        public double AtEnd { get; } = AtEdge * ends / sides;

        public string At(double x, double y, double width, double height)
        {
            double Share(double at, double edge) => Math.Clamp((at - edge) / (1 - 2 * edge), 0, 1);
            double left = Share(x, sides), top = Share(y, ends);
            return Page.Place(left, top, Share(x + width, sides) - left, Share(y + height, ends) - top);
        }
    }

    private static void Step(MeasuredRows rows, int r, double stroke, Placing place, List<string> marks, List<string> pictures, List<string> under, List<string> steps)
    {
        string kind = rows.Value(r, Kind).Or("");
        double x = rows.Value(r, X).Or(0), y = rows.Value(r, Y).Or(0), width = rows.Value(r, Width).Or(0), height = rows.Value(r, Height).Or(0), wide = rows.Value(r, Stroke).Or(0);
        string line = rows.Value(r, Line).Or("none"), at = place.At(x, y, width, height);
        double ink = rows.Value(r, Ink).Or(1);
        bool rtl = place.Page.RightToLeft;

        // What the step draws, by its kind and its place among the page's shapes; a line's own colour, as strong as it was, or
        // the ink's tone; its width (a factor of the page's stroke) and its dashes.
        string name = $",as={kind}-{r + 1}", hue = rows.Value(r, Colour).Or("none"), filling = rows.Value(r, FillColour).Or("none");
        string? own = hue == "none" ? null : PageOptions.Hex(FontsMeasure.Painted(hue, Strength(Saturation), ink));
        string Pen() => $",width={Number(Math.Clamp(wide / stroke, 0.05, 50))}" + (line is "dashed" or "dotted" ? $",dash={line}" : "") + (own is not null ? $",color={own}" : ink < 0.97 ? $",tone={Number(Math.Max(0.05, ink))}" : "");
        double? Strength(string column) => rows.Value(r, column) is { IsNumber: true } strong ? strong.Number : null;
        string filled = rows.Value(r, Filled).Or("no");
        double? dark = filled != "no" && rows.Value(r, Fill) is { IsNumber: true, Number: > 0.01 } fill ? fill.Number : null;
        string? tint = dark is null || filling == "none" ? null : PageOptions.Hex(FontsMeasure.Painted(filling, Strength(FillSaturation), dark.Value)), tone = filled == "yes" && dark is not null ? Number(dark.Value) : null;
        string Under(string tone) => $"fill,{at},{(tint is null ? $"tone={tone}" : $"color={tint}")}{Bleed()}{name}";
        switch (kind)
        {
            // (An underline belongs to its words: what sets the text draws it.)
            case ShapeKinds.Line or ShapeKinds.Rule:
                double turn = rows.Value(r, Turn).Or(0);
                steps.Add((turn == 0 ? $"line,{place.At(x, y + height / 2, width, 0)}{Pen()}"
                    : Math.Abs(turn) == 90 ? $"line,{place.At(x + width / 2, y, 0, height)},from=0.5:0,to=0.5:1{Pen()}"
                    // Rising to the right, or falling; X counts from the side the text starts at.
                    : $"line,{at},{(turn > 0 != rtl ? "from=0:1,to=1:0" : "from=0:0,to=1:1")}{Pen()}") + name);
                break;
            case ShapeKinds.Box:
                double lines = rows.Value(r, TextLines).Or(0), corner = rows.Value(r, Corner).Or(0);
                if (tone is not null)
                {
                    under.Add(corner >= 0.005 ? $"box,{at},radius={Number(Math.Min(0.5, corner))}{Inside(tone)},outline=off,lines=0{name}" : Under(tone));
                }

                if (rows.Value(r, Sides).Or("all") is var sides && sides != "none")
                {
                    steps.Add($"box,{at}{Pen()}" + (corner >= 0.005 ? $",radius={Number(Math.Min(0.5, corner))}" : "") + (sides != "all" ? $",sides={Reading(sides, rtl)}" : "") + (lines > 0 && height <= Frame ? $",lines={Number(lines)}" : "") + name);
                }

                break;
            case ShapeKinds.Grid:
                double down = rows.Value(r, RowCount).Or(1), across = rows.Value(r, ColumnCount).Or(1);
                string border = rows.Value(r, Sides).Or("all");
                if (tone is not null)
                {
                    under.Add(Under(tone));
                }

                steps.Add($"grid={Number(down)}x{Number(across)},{at}{(wide > 0 ? Pen() : "")},heights={Sizes(rows.Value(r, Heights), false)},widths={Sizes(rows.Value(r, Widths), rtl)}"
                          + (border == "all" ? "" : border == "none" ? ",border=off" : $",border={Reading(border, rtl)}") + (rows.Value(r, Inner).Or("on") is var inner && inner != "on" ? $",inner={inner}" : "")
                          + (rows.Value(r, TextLines).Or(0) > 0 ? $",lines={Number(down)}" : "")
                          + (filled == "part" && dark is not null ? $",filled={Filling(rows.Value(r, Cells), (int)across, rtl)},{(tint is null ? $"fill-tone={Number(dark.Value)}" : $"fill-color={tint}")}" : "") + name);
                break;
            case ShapeKinds.Circle or ShapeKinds.Ellipse when wide > 0 || tone is not null:
                steps.Add($"{kind},{at}{(wide > 0 ? Pen() : ",outline=off")}{(tone is null ? "" : Inside(tone))}{name}");
                break;
            case ShapeKinds.Polygon when (wide > 0 || tone is not null) && rows.Value(r, Corners).Or(0) is >= 3 and var corners:
                // A step's polygon is drawn in an ellipse with a corner at the top: the ellipse whose polygon is as large as this one.
                double side = 0, foot = 0;
                for (int k = 0; k < corners; k++)
                {
                    side = Math.Max(side, Math.Abs(PortableMath.Sin(2 * Math.PI * k / corners)));
                    foot = Math.Max(foot, -PortableMath.Cos(2 * Math.PI * k / corners));
                }

                double half = width / 2 / side, tall = height / (1 + foot);
                steps.Add($"polygon={Number(corners)},{place.At(x + width / 2 - half, y, 2 * half, 2 * tall)}{(wide > 0 ? Pen() : ",outline=off")}{(tone is null ? "" : Inside(tone))}{name}");
                break;
            case ShapeKinds.Fill when tone is not null:
                under.Add(Under(tone));
                break;
            case ShapeKinds.Emblem:
                steps.Add(Picture("picture=emblem"));
                break;
            case ShapeKinds.Bars:
                steps.Add($"code=bars,{at}{(ink < 0.97 && rows.Value(r, Ink).IsNumber ? $",tone={Number(Math.Max(0.3, ink))}" : "")}{name}");
                break;
            case ShapeKinds.Picture when rows.Value(r, Shows).Or("") == "code":
                steps.Add($"code=qr,{at}{name}");
                break;
            case ShapeKinds.Picture:
                (width * height >= Large ? pictures : steps).Add(Picture("picture"));
                break;
            case ShapeKinds.Stamp:
                Design(Ornaments.Stamps);
                break;
            case ShapeKinds.Signature:
                steps.Add($"scribble,{at}{Pen()}{name}");
                break;
            case ShapeKinds.Watermark:
                marks.Add(Mark());
                break;
        }

        string Inside(string tone) => tint is null ? $",fill-tone={tone}" : $",fill-color={tint}";

        // A picture in its two main colours, covering as much of its box; one at the page's edge runs out from there.
        string Picture(string step)
        {
            double? cover = rows.Value(r, Cover) is { IsNumber: true } covered ? covered.Number : null;
            string? main = rows.Value(r, Ink) is { IsNumber: true } ? PageOptions.Hex(FontsMeasure.Painted(hue, Strength(Saturation), ink)) : null;
            string? other = main is not null && rows.Value(r, Fill) is { IsNumber: true } second ? PageOptions.Hex(FontsMeasure.Painted(filling, Strength(FillSaturation), second.Number)) : null;
            string down = y <= place.AtEnd ? "top" : y + height >= 1 - place.AtEnd ? "bottom" : "", across = x <= AtEdge ? "left" : x + width >= 1 - AtEdge ? "right" : "";
            // From side to side it runs out from the side it stands at, not from a corner.
            across = width >= 0.9 && down.Length > 0 ? "" : across;
            down = height >= 0.9 && across.Length > 0 ? "" : down;
            string edge = cover < Decoration && down.Length + across.Length > 0 ? $",edge={down}{(down.Length > 0 && across.Length > 0 ? "-" : "")}{across}" : "";
            double turned = rows.Value(r, Turn).Or(0);
            return $"{step},{at}{(main is null ? "" : $",colors={main}{(other is null ? "" : $":{other}")}")}{(cover is { } part ? $",cover={Number(part)}" : "")}{edge}{(turned == 0 ? "" : $",turn={Number(turned)}")}{(cover < Opaque && ink > Readable && Written() ? $",tone={Number(Readable)}" : "")}{Bleed()}{name}";
        }

        // Whether lines of the page's text run through the box, and not only up to it.
        bool Written()
        {
            const double Side = 0.1, Through = 0.1;
            if (place.Page.Sample.Of(PageMeasures.Paragraphs) is not { Why: null } text)
            {
                return false;
            }

            double left = x + Side * width, right = x + (1 - Side) * width, top = y + Side * height, bottom = y + (1 - Side) * height;
            for (int k = 0; k < text.Count; k++)
            {
                double from = text.Value(k, ParagraphsMeasure.X).Or(0), first = text.Value(k, ParagraphsMeasure.Base).Or(0), last = text.Value(k, ParagraphsMeasure.End).Or(first);
                if (first < bottom && last > top && Math.Min(right, from + text.Value(k, ParagraphsMeasure.Width).Or(0)) - Math.Max(left, from) > Through * width)
                {
                    return true;
                }
            }

            return false;
        }

        // What reaches the page's edge is drawn on to it.
        string Bleed() => x <= AtEdge || x + width >= 1 - AtEdge || y <= place.AtEnd || y + height >= 1 - place.AtEnd ? ",bleed=on" : "";

        // A pale mark: words where it says so, or is turned as only words are; its colour at its full strength, showing as much as
        // makes it as pale as it was. How pale is not told by every file: then as such marks are.
        string Mark()
        {
            double turned = rows.Value(r, Turn).Or(0), down = rows.Value(r, RowCount).Or(1), across = rows.Value(r, ColumnCount).Or(1);
            bool words = rows.Value(r, Shows) is { IsWord: true } shows ? shows.Word == "words" : down * across > 1 || Math.Abs(turned) % 90 is > 5 and < 85;
            double pale = rows.Value(r, Ink) is { IsNumber: true } told ? told.Number : Palest + (Pale - Palest) * place.Page.Random.NextDouble();
            var (red, green, blue) = FontsMeasure.Painted(hue, Strength(Saturation) is { } strong ? Math.Max(strong, 0.01) : null, pale);
            double most = Math.Clamp(1 - Math.Min(red, Math.Min(green, blue)), 0.01, 1);
            // A mark of several hues has those of the picture itself, a grey one is printed in the ink.
            string colour = hue == Several || rows.Value(r, Ink) is not { IsNumber: true } ? "" : hue == "none" ? ",color=000000" : $",color={PageOptions.Hex(((float)(1 - (1 - red) / most), (float)(1 - (1 - green) / most), (float)(1 - (1 - blue) / most)))}";
            return $"watermark={(words ? "words" : "picture")},{at},tone={Number(hue is "none" or Several ? pale : most)}{colour}" + (turned == 0 ? "" : $",turn={Number(turned)}")
                + (down * across > 1 ? $",tiles={Number(down)}x{Number(across)}" : "") + (rows.Value(r, Over).Or("no") == "yes" ? ",over=on" : "") + name;
        }

        // One of the library's designs, its steps moved into the mark's box.
        void Design(string designs)
        {
            var choices = ShapeProfiles.Choices(designs);
            foreach (var step in choices[place.Page.Random.Next(choices.Count)].Sample(place.Page.Random.Next()).Steps)
            {
                var (ax, ay) = step.At();
                var (sw, sh) = step.Size();
                var there = place.At(x + (rtl ? 1 - ax - sw : ax) * width, y + ay * height, sw * width, sh * height).Split(',');
                var placed = step.With("at", there[0][3..]).With("size", there[1][5..]).With("as", name[4..]);
                steps.Add((own is null ? placed : placed.With("color", own)).ToString());
            }
        }
    }

    // How dark a watermark looks where a file does not say: between these.
    private const double Palest = 0.05, Pale = 0.14;

    // The filled cells as a grid's step names them, its columns from the side the text starts at; its first row where a file
    // says only that some are.
    private static string Filling(MeasuredValue cells, int across, bool rtl) => cells is not { IsWord: true } ? "head" : !rtl ? cells.Word : string.Join(':', cells.Word.Split(':').Select(cell =>
    {
        int at = cell[0] == 'C' ? 0 : cell.IndexOf('.');
        return at < 0 ? cell : string.Create(CultureInfo.InvariantCulture, $"{cell[..(at + 1)]}{across + 1 - int.Parse(cell.AsSpan(at + 1), CultureInfo.InvariantCulture)}");
    }));

    // Sides named by where they are, as a step names them: the side the text starts at and the one it ends at.
    private static string Reading(string sides, bool rtl) => string.Join(':', sides.Split(':').Select(s => s switch { "left" => rtl ? "end" : "start", "right" => rtl ? "start" : "end", _ => s }));

    // Rows' heights or columns' widths as a step takes them: one after another in reading order, or one for all.
    private static string Sizes(MeasuredValue sizes, bool reversed)
    {
        string text = sizes.Or("even");
        return text == "even" ? "1" : reversed ? string.Join(':', text.Split(':').Reverse()) : text;
    }

    private static string Number(double value) => value.ToString("0.###", CultureInfo.InvariantCulture);
}
