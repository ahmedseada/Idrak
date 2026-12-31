// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using static Idrak.Imaging.Measures.ShapesMeasure;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The settings that draw a measured page's shapes again: each a step of the layout "shapes" at its place, with its line,
/// tone, sides, rows and columns; an emblem-, stamp- or signature-like mark one of the library's own designs in its box.
/// Fills come first, since the rest lies on them. A shape that holds text says how many lines of the page's text it takes.
/// A page with nothing to draw is drawn without the ornaments a layout would draw by itself.
/// </summary>
internal static class ShapeLikeness
{
    // The size text is set at and the page's width when no other measure says (the middle of what a page's style draws).
    private const double UsualSize = 31, UsualWidth = 1240;

    // A box taller than this share of the page is a frame round the page's text, not one with text of its own.
    private const double Frame = 0.3;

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
        var under = new List<string>();
        var steps = new List<string>();
        var left = Undrawn(rows);
        var place = new Placing(page, (3 * stroke + Clear) / pixels, (3 * stroke + Clear) / high);
        for (int r = 0; r < rows.Count; r++)
        {
            Step(rows, r, stroke * 1000 / pixels, place, under, steps);
        }

        if (under.Count + steps.Count == 0)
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
        foreach (string step in under.Concat(steps))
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
            string kind = rows.Value(r, Kind).Or("");
            bool filled = rows.Value(r, Filled).Or("no") != "no";
            string? what = kind switch
            {
                ShapeKinds.Picture => "pictures",
                ShapeKinds.Watermark => "watermarks",
                ShapeKinds.Bars => "bars (barcodes, charts)",
                ShapeKinds.Curve => "curves",
                ShapeKinds.Circle or ShapeKinds.Ellipse or ShapeKinds.Polygon when filled => "filled circles and polygons",
                ShapeKinds.Grid when rows.Value(r, Filled) == "part" => "grids with some cells filled",
                _ => null,
            };
            if (what is not null)
            {
                left.Add(what);
            }

            if (what is null && kind is not (ShapeKinds.Header or ShapeKinds.Footer or ShapeKinds.PageNumber) && (rows.Value(r, Colour).Or("none") != "none" || (filled && rows.Value(r, FillColour).Or("none") != "none")))
            {
                left.Add("the shapes' colours (they are drawn in the page's ink)");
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

        public string At(double x, double y, double width, double height)
        {
            double Share(double at, double edge) => Math.Clamp((at - edge) / (1 - 2 * edge), 0, 1);
            double left = Share(x, sides), top = Share(y, ends);
            return Page.Place(left, top, Share(x + width, sides) - left, Share(y + height, ends) - top);
        }
    }

    private static void Step(MeasuredRows rows, int r, double stroke, Placing place, List<string> under, List<string> steps)
    {
        string kind = rows.Value(r, Kind).Or("");
        double x = rows.Value(r, X).Or(0), y = rows.Value(r, Y).Or(0), width = rows.Value(r, Width).Or(0), height = rows.Value(r, Height).Or(0), wide = rows.Value(r, Stroke).Or(0);
        string line = rows.Value(r, Line).Or("none"), at = place.At(x, y, width, height);
        double ink = rows.Value(r, Ink).Or(1);
        bool rtl = place.Page.RightToLeft;

        // The line of a step: its width (a factor of the page's stroke), its dashes and its tone.
        string Pen() => $",width={Number(Math.Clamp(wide / stroke, 0.05, 50))}" + (line is "dashed" or "dotted" ? $",dash={line}" : "") + (ink < 0.97 ? $",tone={Number(Math.Max(0.05, ink))}" : "");
        string Under(string tone) => $"fill,{at},tone={tone}";
        string? tone = rows.Value(r, Filled).Or("no") == "yes" && rows.Value(r, Fill) is { IsNumber: true, Number: > 0.01 } dark ? Number(dark.Number) : null;
        switch (kind)
        {
            // (An underline belongs to its words: what sets the text draws it.)
            case ShapeKinds.Line or ShapeKinds.Rule:
                double turn = rows.Value(r, Turn).Or(0);
                steps.Add(turn == 0 ? $"line,{place.At(x, y + height / 2, width, 0)}{Pen()}"
                    : Math.Abs(turn) == 90 ? $"line,{place.At(x + width / 2, y, 0, height)},from=0.5:0,to=0.5:1{Pen()}"
                    // Rising to the right, or falling; X counts from the side the text starts at.
                    : $"line,{at},{(turn > 0 != rtl ? "from=0:1,to=1:0" : "from=0:0,to=1:1")}{Pen()}");
                break;
            case ShapeKinds.Box:
                double lines = rows.Value(r, TextLines).Or(0), corner = rows.Value(r, Corner).Or(0);
                if (tone is not null)
                {
                    under.Add(Under(tone));
                }

                if (rows.Value(r, Sides).Or("all") is var sides && sides != "none")
                {
                    steps.Add($"box,{at}{Pen()}" + (corner >= 0.005 ? $",radius={Number(Math.Min(0.5, corner))}" : "") + (sides != "all" ? $",sides={Reading(sides, rtl)}" : "") + (lines > 0 && height <= Frame ? $",lines={Number(lines)}" : ""));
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
                          + (rows.Value(r, TextLines).Or(0) > 0 ? $",lines={Number(down)}" : ""));
                break;
            case ShapeKinds.Circle or ShapeKinds.Ellipse when wide > 0:
                steps.Add($"{kind},{at}{Pen()}");
                break;
            case ShapeKinds.Polygon when wide > 0 && rows.Value(r, Corners).Or(0) is >= 3 and var corners:
                // A step's polygon is drawn in an ellipse with a corner at the top: the ellipse whose polygon is as large as this one.
                double side = 0, foot = 0;
                for (int k = 0; k < corners; k++)
                {
                    side = Math.Max(side, Math.Abs(PortableMath.Sin(2 * Math.PI * k / corners)));
                    foot = Math.Max(foot, -PortableMath.Cos(2 * Math.PI * k / corners));
                }

                double half = width / 2 / side, tall = height / (1 + foot);
                steps.Add($"polygon={Number(corners)},{place.At(x + width / 2 - half, y, 2 * half, 2 * tall)}{Pen()}");
                break;
            case ShapeKinds.Fill when tone is not null:
                under.Add(Under(tone));
                break;
            case ShapeKinds.Emblem:
                Design(Ornaments.Emblems);
                break;
            case ShapeKinds.Stamp:
                Design(Ornaments.Stamps);
                break;
            case ShapeKinds.Signature:
                steps.Add($"scribble,{at}{Pen()}");
                break;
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
                steps.Add(step.With("at", there[0][3..]).With("size", there[1][5..]).ToString());
            }
        }
    }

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
