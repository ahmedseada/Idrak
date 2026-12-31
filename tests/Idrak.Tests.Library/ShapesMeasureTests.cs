// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Measures;

// The shapes on pages (the measures "shapes" and "shape-counts"), on pages drawn here with shapes whose kinds, places, sizes
// and lines are known: as a document, as an image of the same page, and with the looks of a scan over it.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ShapesMeasureGroup =
    [
        ("shapes measured: lines, boxes, grids, circles, ellipses, polygons and fills of pages drawn at random, read off the document: each found, none invented, in place to half a point, their lines' widths, dashes, rows and columns right", ShapesMeasuredDrawn),
        ("shapes measured: the same pages as images, light and dark, in two scripts: each found, none invented, in place to two pixels; the document and its image give the same shapes", ShapesMeasuredSeen),
        ("shapes measured: under a scan's looks, light and strong: nearly all lines, boxes and grids of the light ones, most of the strong ones", ShapesMeasuredLooks),
        ("shapes measured: emblems, stamps and signatures of letters, over text and over one another: told by look and place, said to be likely; a page of text has none", ShapesMeasuredMarks),
        ("shapes measured: small initials in a colour of their own, a stamp with a drawing in it, a decoration at the page's corner and a frame of a thin pale line with round corners, as drawn and as pixels: each what it is, once; blocks of coloured words, and a date put on as a stamp, are none", ShapesMeasuredSmallMarks),
        ("shapes measured: what a document draws in other ways: tables of thin fills, frames of two outlines, frames of lines with round corners, dashes drawn one by one, a watermark in a pale group, words tiled across the page, areas of the paper's colour, letters as outlines", ShapesMeasuredWays),
        ("shapes measured: headers, footers and page numbers by what repeats on a document's pages; a page alone says unknown, not none; a long document costs a few pages more", ShapesMeasuredRepeats),
        ("shapes measured: a page's count of a kind is the number of its rows of it, on every page here, and a kind an image cannot tell is unknown", ShapesMeasuredCounts),
        ("shapes measured: the settings written back draw the page again with every shape where it was, left to right and right to left; a page without shapes draws no ornament", ShapesMeasuredBack),
        ("shapes measured: every setting is read, refused outside its range and named; the suite passes on both measures, and the same page gives the same rows on any number of threads", ShapesMeasuredSettings),
    ];

    // ---- pages drawn at random, with what is on them -----------------------------------------------------------------------

    private const int ShapePageWidth = 1240, ShapePageHeight = 1754;

    private static readonly string[] ShapeLatin = ["The quarterly report on the new office network", "measured the time each request took to answer", "and how many of them were answered at once", "over the first nine weeks of the year"];

    private static readonly string[] ShapeArabic = ["تقرير الربع الأول عن شبكة المكتب الجديدة", "قيس فيه زمن الرد على كل طلب", "وعدد الطلبات التي أجيب عنها في الحال", "خلال الأسابيع التسعة الأولى من السنة"];

    private static readonly Lazy<IFontFace> ShapeArabicFace = new(() => FontFormats.Read(FontData("arabic/amiri.ttf")).Single());

    // A shape a page was drawn with, in pixels.
    private sealed record DrawnShape(string Kind, float X, float Y, float Width, float Height, float Stroke, string Line = "solid", int Rows = 0, int Columns = 0);

    private static PageStyle ShapeStyle(bool arabic) => new()
    {
        Fonts = [arabic ? ShapeArabicFace.Value : SubsetFace()], Fallbacks = [SubsetFace()], Width = ShapePageWidth, Height = ShapePageHeight, Vectors = true, Color = true,
    };

    // A page of bands of cells, each a shape of a kind drawn at random or a text, and what stands in each.
    private static (RenderedPage Page, List<DrawnShape> Shapes) ShapePage(int seed)
    {
        bool arabic = seed % 2 == 1;
        var random = new Random(seed);
        var steps = new List<string>();
        var shapes = new List<DrawnShape>();
        const float Size = 26;
        float stroke = 1.5f + seed % 3, edge = 3 * stroke + 2, across = ShapePageWidth - 2 * edge, down = ShapePageHeight - 2 * edge;
        string F(double value) => value.ToString("0.####", CultureInfo.InvariantCulture);
        bool ruled = false;                                                      // ruled lines right under others are one
        for (float y = 0.02f; y < 0.9f;)
        {
            float high = Math.Min(0.06f + 0.14f * (float)random.NextDouble(), 0.97f - y);
            int cells = 1 + random.Next(3);
            for (int c = 0; c < cells; c++)
            {
                float x = 0.055f + c * 0.92f / cells, w = 0.92f / cells - 0.03f, h = high - 0.02f, top = y + 0.01f;
                float px = edge + x * across, py = edge + top * down, pw = w * across, ph = h * down, wide = (float)Math.Round(0.6 + 1.6 * random.NextDouble(), 2), pen = wide * stroke;
                string at = $"at={F(arabic ? 1 - x - w : x)}:{F(top)},size={F(w)}:{F(h)}", line = $"{at},width={F(wide)}";
                switch (random.Next(14))
                {
                    case 0 or 1 or 2:
                        steps.Add($"text,{at},lines=2");
                        break;
                    case 3 or 4:
                        int rows = Math.Clamp(2 + random.Next(5), 1, (int)(ph / 30)), columns = 2 + random.Next(4);
                        steps.Add($"grid={rows}x{columns},{line},heights={string.Join(':', Enumerable.Range(0, rows).Select(_ => 1 + random.Next(2)))},widths={string.Join(':', Enumerable.Range(0, columns).Select(_ => 1 + random.Next(3)))}");
                        shapes.Add(new DrawnShape("grid", px, py, pw, ph, pen, Rows: rows, Columns: columns));
                        break;
                    case 5:
                        steps.Add($"box,{line}");
                        shapes.Add(new DrawnShape("box", px, py, pw, ph, pen));
                        break;
                    case 6:
                        steps.Add($"box,{line},radius={F(0.1 + 0.3 * random.NextDouble())}");
                        shapes.Add(new DrawnShape("box", px, py, pw, ph, pen));
                        break;
                    case 7:
                        float side = Math.Min(pw, ph);
                        steps.Add($"circle,{line}");
                        shapes.Add(new DrawnShape("circle", px + (pw - side) / 2, py + (ph - side) / 2, side, side, pen));
                        break;
                    case 8:
                        steps.Add($"ellipse,{line}");
                        shapes.Add(new DrawnShape(Math.Abs(pw - ph) < 0.05f * pw ? "circle" : "ellipse", px, py, pw, ph, pen));
                        break;
                    case 9:
                        steps.Add($"fill,{at},tone={F(0.1 + 0.6 * random.NextDouble())}");
                        shapes.Add(new DrawnShape("fill", px, py, pw, ph, 0, "none"));
                        break;
                    case 10:
                        string dash = random.Next(3) switch { 0 => "solid", 1 => "dashed", _ => pen > 1.2f ? "dotted" : "solid" };   // dots of a pixel cannot be seen
                        steps.Add($"line,{line},dash={dash}");
                        shapes.Add(new DrawnShape(pw >= 0.4f * ShapePageWidth ? "rule" : "line", px, py + ph / 2, pw, 0, pen, dash));
                        break;
                    case 11:
                        steps.Add($"line,{line},from=0.5:0,to=0.5:1");
                        shapes.Add(new DrawnShape("line", px + pw / 2, py, 0, ph, pen));
                        break;
                    case 12:
                        steps.Add($"polygon=6,{line}");
                        shapes.Add(new DrawnShape("polygon", px + pw / 2 * 0.134f, py, pw * 0.866f, ph, pen));
                        break;
                    case 13 when !ruled && cells == 1:
                        int lines = Math.Clamp((int)(ph / 34), 3, 6);
                        steps.Add($"grid={lines}x1,{line},inner=rows,border=top:bottom,heights=1");
                        shapes.Add(new DrawnShape("grid", px, py, pw, ph, pen, Rows: lines, Columns: 1));
                        ruled = true;
                        break;
                }
            }

            y += high;
        }

        var options = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["shapes"] = string.Join(',', steps), ["stroke"] = F(stroke / Size), ["blue-pen"] = random.Next(3) == 0 ? "1" : "0" };
        return (ShapesDrawn(options, arabic, seed), shapes);
    }

    private static RenderedPage ShapesDrawn(Dictionary<string, string> options, bool arabic, int seed)
    {
        var words = arabic ? ShapeArabic : ShapeLatin;
        var style = ShapeStyle(arabic) with { BodySize = (26, 26), LineSpacing = (1.2f, 1.2f), Margin = (0, 0), Ink = (1, 1), Options = options };
        return PageLayouts.Get("shapes").Render(new PageContent { Body = [.. Enumerable.Range(0, 24).Select(i => words[i % words.Length])] }, style, seed);
    }

    // Pages written as a document, at 150 pixels an inch.
    private const float ShapeScale = 0.48f;

    private static byte[] ShapeDocument(params RenderedPage[] pages) => ShapeDocument(builder =>
    {
        foreach (var page in pages)
        {
            page.Vectors!.Write(builder.AddPage(page.Vectors.Width * ShapeScale, page.Vectors.Height * ShapeScale), ShapeScale, 0, 0);
        }
    });

    private static byte[] ShapeDocument(Action<IDocumentBuilder> write)
    {
        using var stream = new MemoryStream();
        using (var builder = DocumentWriters.Create(stream, "pdf", new DocumentWriteOptions()))
        {
            write(builder);
            builder.Finish();
        }

        return stream.ToArray();
    }

    // Shapes alone: what stands by its look for an emblem or a stamp is told in a test of its own.
    private static ShapeSettings ShapesAlone { get; } = ShapeSettings.Read("shapes", new Dictionary<string, string> { ["likely"] = "off" });

    private static PageShapes ShapesOf(MeasuredPage page, ShapeSettings? settings = null) => PageShapes.Of(page, settings ?? ShapesAlone) ?? throw new InvalidOperationException("the page has no size");

    // What was found of what was drawn, by kind.
    private sealed class ShapeScore
    {
        public int Drawn, Found, Invented, Wrong;
        public double Place, Stroke;
        public string Furthest = "";
        public List<string> Problems { get; } = [];

        public void Add(string where, List<DrawnShape> drawn, IReadOnlyList<FoundShape> found, float scale)
        {
            var left = found.ToList();
            foreach (var shape in drawn)
            {
                Drawn++;
                float x = shape.X * scale, y = shape.Y * scale, w = shape.Width * scale, h = shape.Height * scale, near = 12 * scale;
                var own = left.Where(f => f.Kind == shape.Kind && Math.Abs(f.X - x) < near && Math.Abs(f.Y - y) < near && Math.Abs(f.Right - x - w) < near && Math.Abs(f.Bottom - y - h) < near)
                    .MinBy(f => Math.Abs(f.MiddleX - x - w / 2) + Math.Abs(f.MiddleY - y - h / 2));
                if (own is null)
                {
                    Problems.Add($"{where}: no {shape.Kind} at {shape.X:0},{shape.Y:0} {shape.Width:0} x {shape.Height:0}");
                    continue;
                }

                left.Remove(own);
                Found++;
                double off = Math.Max(Math.Abs(own.MiddleX - x - w / 2), Math.Abs(own.MiddleY - y - h / 2)) / scale;
                // A broken line shows up to its last dash or dot: its ends are only held to the 12 pixels above.
                if (off > Place && (shape.Line == "solid" || scale != 1))
                {
                    (Place, Furthest) = (off, $"{where}: the {shape.Kind} ({shape.Line}, {shape.Stroke:0.0} wide) at {shape.X:0},{shape.Y:0} {shape.Width:0} x {shape.Height:0}");
                }

                Stroke = Math.Max(Stroke, Math.Abs(own.Stroke / scale - shape.Stroke));
                if (own.Line != shape.Line || shape.Rows > 0 && (own.Rows!.Length - 1 != shape.Rows || own.Columns!.Length - 1 != shape.Columns))
                {
                    Wrong++;
                    Problems.Add($"{where}: the {shape.Kind} at {shape.X:0},{shape.Y:0} is {own.Line}, {own.Rows?.Length - 1} x {own.Columns?.Length - 1}, not {shape.Line}, {shape.Rows} x {shape.Columns}");
                }
            }

            Invented += left.Count;
            Problems.AddRange(left.Select(f => $"{where}: a {f.Kind} at {f.X / scale:0},{f.Y / scale:0} {f.Width / scale:0} x {f.Height / scale:0} that was not drawn"));
        }

        public override string ToString() => string.Create(CultureInfo.InvariantCulture,
            $"{Found} of {Drawn} found, {Invented} invented, {Wrong} otherwise than drawn; off by {Place:0.00} at most ({Furthest}), the line's width by {Stroke:0.00}") + string.Concat(Problems.Take(12).Select(p => "\n  " + p));
    }

    private static void ShapesMeasuredDrawn(Device device)
    {
        CpuOnly(device);
        var score = new ShapeScore();
        var gate = new Lock();
        Parallel.For(0, 24, seed =>
        {
            var (page, shapes) = ShapePage(seed);
            using var document = DocumentFormats.Open(ShapeDocument(page), "made");
            var found = ShapesOf(PageMeasurer.Page(document, 0));
            Check(found.Shapes.All(s => s.Certainty == ShapeCertainty.Drawn), "a document says its shapes");
            lock (gate)
            {
                score.Add($"page {seed}", shapes, found.Shapes, ShapeScale);
            }
        });
        Console.WriteLine($"  drawn: {score}");
        Check(score is { Invented: 0, Wrong: 0 } && score.Found == score.Drawn && score.Drawn > 150 && score.Place < 1 && score.Stroke < 0.2, score.ToString());
    }

    private static void ShapesMeasuredSeen(Device device)
    {
        CpuOnly(device);
        var score = new ShapeScore();
        var gate = new Lock();
        int same = 0, pages = 24;
        Parallel.For(0, pages, seed =>
        {
            var (page, shapes) = ShapePage(seed);
            using var document = DocumentFormats.Open(ShapeDocument(page), "made");
            var drawn = ShapesOf(PageMeasurer.Page(document, 0)).Shapes;
            var seen = ShapesOf(PageMeasurer.Page(page.Image));
            Check(seen.Unknown.ContainsKey("polygon") && seen.Unknown.ContainsKey("header"), "what an image does not tell is unknown");
            // An image tells no polygon; what it finds of one is not counted.
            var polygons = shapes.Where(s => s.Kind == "polygon").ToList();
            var found = seen.Shapes.Where(f => !polygons.Exists(p => f.X >= p.X - 6 && f.Right <= p.X + p.Width + 6 && f.Y >= p.Y - 6 && f.Bottom <= p.Y + p.Height + 6)).ToList();
            string Kinds(IEnumerable<string> kinds) => string.Join(' ', kinds.Where(k => k != "polygon").Order(StringComparer.Ordinal));
            lock (gate)
            {
                score.Add($"page {seed}", [.. shapes.Except(polygons)], found, 1);
                same += Kinds(drawn.Select(s => s.Kind)) == Kinds(found.Select(s => s.Kind)) ? 1 : 0;
            }
        });
        Console.WriteLine($"  seen: {score}; {same} of {pages} pages give the document's shapes");
        Check(score.Found >= score.Drawn - 1 && score.Invented <= 1 && score.Wrong <= 2 && score.Place < 4 && score.Stroke < 2.2 && same >= pages - 2, $"{score}; {same} of {pages} pages the same");
    }

    private static void ShapesMeasuredLooks(Device device)
    {
        CpuOnly(device);
        foreach (var (look, least, strong) in new[] { ("rotate=-1..1,blur=0.3..0.6,noise=2..4,jpeg=75..95", 0.9, false), ("office", 0.85, true), ("scanner", 0.75, true), ("copied", 0.65, true) })
        {
            int found = 0, drawn = 0, others = 0;
            var what = new System.Collections.Concurrent.ConcurrentBag<string>();
            Parallel.For(0, 12, seed =>
            {
                var (page, shapes) = ShapePage(seed);
                var image = ScanProfiles.Resolve(look).Sample(seed).Apply(page.Image);
                var seen = ShapesOf(PageMeasurer.Page(image)).Shapes;
                var kinds = shapes.Where(s => s.Kind is "rule" or "box" or "grid" or "line" or "fill").ToList();
                float x = image.Width / (float)ShapePageWidth, y = image.Height / (float)ShapePageHeight, near = 30 * x;
                int own = kinds.Count(s => seen.Any(f => f.Kind == s.Kind && Math.Abs(f.X - s.X * x) < near && Math.Abs(f.Y - s.Y * y) < near && Math.Abs(f.Right - (s.X + s.Width) * x) < near && Math.Abs(f.Bottom - (s.Y + s.Height) * y) < near));
                Interlocked.Add(ref found, own);
                Interlocked.Add(ref drawn, kinds.Count);
                Interlocked.Add(ref others, seen.Count(f => f.Kind is "watermark" or "picture"));
                seen.Where(f => f.Kind is "watermark" or "picture").ToList().ForEach(f => what.Add($"page {seed}: {f.Kind} at {f.X:0},{f.Y:0} {f.Width:0} x {f.Height:0}"));
            });
            Console.WriteLine($"  {look}: {found} of {drawn} lines, boxes, grids and fills found; {others} watermarks and pictures that are not there");
            Check(found >= least * drawn && (strong || others <= 6), $"{look}: {found} of {drawn}, {others} others: {string.Join(", ", what.Order(StringComparer.Ordinal))}");
        }
    }

    // ---- emblems, stamps and signatures ------------------------------------------------------------------------------------

    private static (RenderedPage Page, List<PageBlock> Marks) ShapeLetter(int seed, bool plain = false)
    {
        bool arabic = seed % 2 == 1;
        var words = arabic ? ShapeArabic : ShapeLatin;
        var content = new PageContent
        {
            HeaderStart = [words[0], words[1]], HeaderEnd = [words[2]], Title = words[3], Body = [.. Enumerable.Range(0, 9).Select(i => string.Join(' ', words[(i % 2)..]))],
            Signature = [words[2][..12], words[3][..14]], Footer = [words[1]],
        };
        var style = ShapeStyle(arabic) with { BodySize = (24, 32), Emblem = seed % 3 == 0 ? 0 : 1, Stamp = seed % 4 == 0 ? 0 : 1, Rule = 1, Options = new Dictionary<string, string> { ["signature"] = seed % 3 == 1 ? "0" : "1" } };
        var page = PageLayouts.Get(plain ? "plain" : "letter").Render(content, style, seed);
        return (page, [.. page.Blocks.Where(b => b.Kind is "emblem" or "stamp" or "scribble")]);
    }

    private static void ShapesMeasuredMarks(Device device)
    {
        CpuOnly(device);
        var settings = ShapeSettings.Read("shapes", PageOptions.None);
        var tally = new Dictionary<string, int[]>(StringComparer.Ordinal);
        var gate = new Lock();
        void Count(string form, List<PageBlock> marks, IReadOnlyList<FoundShape> found, float scale)
        {
            var own = found.Where(f => f.Kind is "emblem" or "stamp" or "signature").ToList();
            Check(own.TrueForAll(f => f.Certainty == ShapeCertainty.Likely), "a mark's kind is likely");
            foreach (var mark in marks)
            {
                string kind = mark.Kind == "scribble" ? "signature" : mark.Kind;
                var hit = own.Find(f => f.Kind == kind && f.MiddleX > mark.X * scale && f.MiddleX < (mark.X + mark.Width) * scale && f.MiddleY > mark.Y * scale && f.MiddleY < (mark.Y + mark.Height) * scale);
                var counts = Of($"{form} {kind}");
                counts[0]++;
                counts[1] += hit is null ? 0 : 1;
                own.Remove(hit!);
            }

            Of($"{form} other")[2] += own.Count;
            int[] Of(string key) => tally.TryGetValue(key, out var counts) ? counts : tally[key] = new int[3];
        }

        Parallel.For(0, 48, seed =>
        {
            var (page, marks) = ShapeLetter(seed);
            using var document = DocumentFormats.Open(ShapeDocument(page), "made");
            var drawn = ShapesOf(PageMeasurer.Page(document, 0), settings).Shapes;
            var seen = ShapesOf(PageMeasurer.Page(page.Image), settings).Shapes;
            var (text, _) = ShapeLetter(seed, plain: true);
            using var plain = DocumentFormats.Open(ShapeDocument(text), "made");
            var none = ShapesOf(PageMeasurer.Page(plain, 0), settings).Shapes.Concat(ShapesOf(PageMeasurer.Page(text.Image), settings).Shapes).ToList();
            lock (gate)
            {
                Count("drawn", marks, drawn, ShapeScale);
                Count("seen", marks, seen, 1);
                Check(none.Count == 0, $"page {seed} of text alone has {string.Join(", ", none.Select(n => $"{n.Kind} at {n.X:0},{n.Y:0} {n.Width:0} x {n.Height:0}"))}");
                Check(drawn.Count(s => s.Kind == "rule") == 2 && seen.Count(s => s.Kind == "rule") == 2, $"page {seed}: the rule under the header and the one over the footer");
            }
        });
        Console.WriteLine("  " + string.Join("; ", tally.OrderBy(t => t.Key, StringComparer.Ordinal).Select(t => t.Key.EndsWith("other", StringComparison.Ordinal) ? $"{t.Key}s {t.Value[2]}" : $"{t.Key} {t.Value[1]} of {t.Value[0]}")));
        foreach (var (key, least) in new[] { ("drawn emblem", 0.9), ("drawn stamp", 0.9), ("drawn signature", 0.9), ("seen emblem", 0.9), ("seen stamp", 0.7), ("seen signature", 0.65) })
        {
            Check(tally[key][1] >= least * tally[key][0], $"{key}: {tally[key][1]} of {tally[key][0]}");
        }

        Check(tally["drawn other"][2] <= 2 && tally["seen other"][2] <= 10, $"marks that are not there: {tally["drawn other"][2]} drawn, {tally["seen other"][2]} seen");
    }

    // ---- the other ways a document draws a shape ---------------------------------------------------------------------------

    // A closed or open line through the points a function gives.
    private static DocumentPath ShapeCurve(float width, DocumentColour colour, bool closed, int steps, Func<float, (float X, float Y)> at)
    {
        var points = Enumerable.Range(0, steps + 1).Select(i => at(i / (float)steps)).SelectMany(p => new[] { p.X, p.Y }).ToArray();
        return new DocumentPath([OutlineVerb.Move, .. Enumerable.Repeat(OutlineVerb.Line, steps), .. closed ? [OutlineVerb.Close] : Array.Empty<OutlineVerb>()], points) { Fill = DocumentFill.None, Stroke = width, StrokeColour = colour };
    }

    private static void ShapesMeasuredSmallMarks(Device device)
    {
        CpuOnly(device);
        var face = SubsetFace();
        var blue = DocumentColour.Rgb(0.1f, 0.2f, 0.75f);
        void Words(IDocumentPageBuilder page, string text, float x, float y, float size, DocumentColour colour) =>
            DocumentShapes.Write(page, TextLayout.Layout(text, new TextStyle(face, size), float.PositiveInfinity, TextAlignment.Start, false), text, x, y - size, new DocumentShapeStyle { Scale = 1, Ink = colour });

        void Print(IDocumentPageBuilder page)
        {
            for (int k = 0; k < 24; k++)
            {
                Words(page, ShapeLatin[k % 4], 90, 200 + k * 16, 11, DocumentColour.Black);
            }
        }

        // To and fro as a pen goes, a little up, over 34 points.
        static (float, float) Initials(float t) => (440 + 34 * t + 5 * MathF.Sin(18 * t), 612 - 5 * t + 7 * MathF.Sin(11 * t + 1));
        byte[] made = ShapeDocument(b =>
        {
            var page = b.AddPage(595, 842);
            Print(page);
            page.Path(ShapeCurve(1.1f, blue, false, 90, Initials));

            // A stamp: a rim, words in it, a small drawing among them.
            page.Path(ShapeCurve(1.5f, blue, true, 90, t => (160 + 48 * MathF.Cos(MathF.Tau * t), 690 + 48 * MathF.Sin(MathF.Tau * t))));
            Words(page, "Received", 138, 680, 10, blue);
            page.Path(ShapeCurve(1, blue, false, 60, t => (147 + 26 * t + 4 * MathF.Sin(16 * t), 698 + 7 * MathF.Sin(10 * t))));

            // Stripes that run to the page's corner.
            for (int k = 0; k < 4; k++)
            {
                page.Path(new DocumentPath([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [0, k * 20, 0, k * 20 + 12, 96 - k * 24, 0, 80 - k * 24, 0]) { FillColour = blue });
            }

            // A thin pale frame round the text, its corners round.
            page.Path(ShapeCurve(0.8f, DocumentColour.Rgb(0.55f, 0.8f, 0.8f), true, 200, t =>
            {
                float x = MathF.Cos(MathF.Tau * t), y = MathF.Sin(MathF.Tau * t);
                (float dx, float dy) = (MathF.Sign(x) * 215, MathF.Sign(y) * 310);     // the straight sides lie between the four quarter turns
                return (297 + dx + 20 * x, 470 + dy + 20 * y);
            }));
        });
        using var document = DocumentFormats.Open(made, "marks");
        var drawn = PageMeasurer.Page(document, 0);
        var settings = ShapeSettings.Read("shapes", PageOptions.None);
        foreach (var (how, page) in new[] { ("drawn", drawn), ("pixels", PageMeasurer.Page(drawn.Pixels)) })
        {
            var found = PageShapes.Of(page, settings)!;
            string all = $"{how}: {string.Join(", ", found.Shapes.Select(s => $"{s.Kind} {s.X / found.Width * 595:0},{s.Y / found.Height * 842:0} {s.Width / found.Width * 595:0} x {s.Height / found.Height * 842:0}"))}";
            FoundShape? At(string kind, float x, float y) => found.Shapes.SingleOrDefault(s => s.Kind == kind && Math.Abs(s.MiddleX / found.Width * 595 - x) < 6 && Math.Abs(s.MiddleY / found.Height * 842 - y) < 6);
            Check(found.Shapes.Count(s => s.Kind == "signature") == 1 && At("signature", 457, 610) is { Certainty: ShapeCertainty.Likely }, $"one signature, the initials; {all}");
            Check(found.Shapes.Count(s => s.Kind == "stamp") == 1 && At("stamp", 160, 690) is { Certainty: ShapeCertainty.Likely }, $"one stamp, the drawing in it a part of it; {all}");
            Check(!found.Shapes.Any(s => s.Kind == "emblem"), $"what runs to the page's corner is no emblem; {all}");
            Check(At("box", 297, 470) is { Corner: > 0.01f, Sides: "all" }, $"the frame; {all}");
        }

        // Coloured words are print, however few they are.
        using var worded = DocumentFormats.Open(ShapeDocument(b =>
        {
            var page = b.AddPage(595, 842);
            Print(page);
            for (int k = 0; k < 4; k++)
            {
                Words(page, "Office network", 100, 640 + k * 14, 11, blue);
            }
        }), "words");
        var print = PageMeasurer.Page(worded, 0);
        foreach (var page in new[] { print, PageMeasurer.Page(print.Pixels) })
        {
            Check(!PageShapes.Of(page, settings)!.Shapes.Any(s => s.Kind is "stamp" or "signature" or "emblem"), $"coloured words: {string.Join(", ", PageShapes.Of(page, settings)!.Shapes.Select(s => s.Kind))}");
        }

        // What a document calls a stamp is what it shows: a line of text put on the page later is none.
        using var line = DocumentFormats.Open(ShapeDocument(b => Words(b.AddPage(595, 842), "24/05/2026", 100, 70, 11, DocumentColour.Black)), "date");
        var date = new DocumentPage(0, 595, 842) { Annotations = [new DocumentAnnotation(DocumentAnnotationKinds.Stamp, 0, new DocumentBox(100, 60, 90, 14)) { Appearance = line.ReadPage(0, DocumentParts.All) }] };
        Check(PageShapes.Of(new MeasuredPage(MeasuredPageSource.Drawn, date, () => throw new InvalidOperationException("drawn")), settings)!.Shapes.Count == 0, "a stamp annotation that shows a line of text");
    }

    private static DocumentPath ShapeFill(float x, float y, float width, float height, DocumentColour? colour = null) =>
        new([.. DocumentPath.Rectangle(default).Verbs.Span], [x, y, x + width, y, x + width, y + height, x, y + height]) { FillColour = colour ?? DocumentColour.Black };

    private static DocumentPath ShapeStroke(float width, params float[] points) =>
        new([OutlineVerb.Move, .. Enumerable.Repeat(OutlineVerb.Line, points.Length / 2 - 1)], points) { Fill = DocumentFill.None, Stroke = width };

    private static void ShapesMeasuredWays(Device device)
    {
        CpuOnly(device);
        var face = SubsetFace();
        List<FoundShape> Of(Action<IDocumentPageBuilder> draw)
        {
            using var document = DocumentFormats.Open(ShapeDocument(b => draw(b.AddPage(595, 842))), "made");
            return [.. ShapesOf(PageMeasurer.Page(document, 0)).Shapes];
        }

        void One(string what, List<FoundShape> found, string kind, Func<FoundShape, bool> right) =>
            Check(found.Count == 1 && found[0].Kind == kind && right(found[0]), $"{what}: {string.Join("; ", found)}");

        // A table as word processors write it: each cell's sides as thin fills, the corners as squares.
        One("a table of thin fills", Of(p =>
        {
            for (int r = 0; r <= 4; r++)
            {
                for (int c = 0; c <= 3; c++)
                {
                    p.Path(ShapeFill(100 + c * 120, 200 + r * 30, 0.5f, 0.5f));
                    if (c < 3)
                    {
                        p.Path(ShapeFill(100.5f + c * 120, 200 + r * 30, 119.5f, 0.5f));
                    }

                    if (r < 4)
                    {
                        p.Path(ShapeFill(100 + c * 120, 200.5f + r * 30, 0.5f, 29.5f));
                    }
                }
            }
        }), "grid", g => g is { Rows.Length: 5, Columns.Length: 4, Sides: "all", Inner: "on" } && Math.Abs(g.Stroke - 0.5f) < 0.1f && Math.Abs(g.Width - 360) < 1);

        // The same grid with its first row filled.
        One("a table with a filled head", Of(p =>
        {
            p.Path(ShapeFill(100, 200, 360, 30, DocumentColour.Rgb(0.1f, 0.2f, 0.5f)));
            for (int r = 0; r <= 3; r++)
            {
                p.Path(ShapeStroke(1, 100, 200 + r * 30, 460, 200 + r * 30));
            }

            for (int c = 0; c <= 2; c++)
            {
                p.Path(ShapeStroke(1, 100 + c * 180, 200, 100 + c * 180, 290));
            }
        }), "grid", g => g is { Filled: "part", Fill: not null } && g.Fill!.Value.Named(0.12f).Hue == "blue");

        One("a frame of two outlines", Of(p => p.Path(new DocumentPath(
            [.. ShapeFill(0, 0, 1, 1).Verbs.Span, .. ShapeFill(0, 0, 1, 1).Verbs.Span],
            [100, 100, 400, 100, 400, 300, 100, 300, 103, 103, 397, 103, 397, 297, 103, 297]) { Fill = DocumentFill.EvenOdd })), "box", b => Math.Abs(b.Stroke - 3) < 0.1f && Math.Abs(b.X - 101.5f) < 0.2f && b.Sides == "all");

        One("a frame of four lines that end before their corners", Of(p =>
        {
            p.Path(ShapeStroke(1.5f, 120, 100, 480, 100));
            p.Path(ShapeStroke(1.5f, 120, 700, 480, 700));
            p.Path(ShapeStroke(1.5f, 100, 120, 100, 680));
            p.Path(ShapeStroke(1.5f, 500, 120, 500, 680));
        }), "box", b => Math.Abs(b.Corner - 0.05f) < 0.01f && Math.Abs(b.Width - 400) < 1);

        One("a box open at its foot", Of(p => p.Path(ShapeStroke(1, 100, 300, 100, 200, 300, 200, 300, 300))), "box", b => b.Sides == "top:right:left");

        One("dashes drawn one by one", Of(p =>
        {
            for (int k = 0; k < 30; k++)
            {
                p.Path(ShapeStroke(1, 100 + k * 12, 400, 107 + k * 12, 400));
            }
        }), "rule", l => l.Line == "dashed" && Math.Abs(l.Width - 355) < 1);

        One("a watermark in a pale group's tone", Of(p => p.Image(new ImageData([.. Enumerable.Range(0, 64 * 64).Select(i => i / 64 % 16 < 8 ? 1f : 0.85f)], 1, 64, 64), new DocumentBox(100, 200, 400, 400), DocumentImageEncoding.Flate)),
            "watermark", w => Math.Abs(w.Width - 400) < 1);

        // One word turned and set again and again, in rows and columns.
        const string Tiled = "Draft";
        One("words tiled across the page", Of(p =>
        {
            float cos = MathF.Cos(-0.6f), sin = MathF.Sin(-0.6f);
            for (int k = 0; k < 20; k++)
            {
                float x = 60 + k % 4 * 130, y = 120 + k / 4 * 150, at = 0;
                foreach (char c in Tiled)
                {
                    int glyph = face.Glyph(c);
                    float advance = face.Advance(glyph) * 24f / face.Metrics.UnitsPerEm;
                    p.Glyphs(face, [new DocumentGlyph(glyph, x + at * cos, y + at * sin, advance)], [new DocumentMatrix(24 * cos, 24 * sin, 24 * sin, -24 * cos, 0, 0)], c.ToString(), DocumentTextMode.Fill, DocumentColour.Grey(0.8f));
                    at += advance;
                }
            }
        }), "watermark", w => w.Turn is > 25 and < 45);

        Check(Of(p =>
        {
            p.Path(ShapeFill(0, 0, 595, 842, DocumentColour.White));
            p.Path(ShapeFill(100, 100, 200, 100, DocumentColour.White));
            p.Path(ShapeStroke(1, 100, 300, 400, 300) is var line ? new DocumentPath([.. line.Verbs.Span], [.. line.Points.Span]) { Fill = DocumentFill.None, Stroke = 1, StrokeColour = DocumentColour.White } : line);
        }).Count == 0, "what has the paper's colour is not there");

        // A line of text drawn as outlines beside a line set as text.
        Check(Of(p =>
        {
            float x = 80;
            foreach (char c in "The quarterly report on the new office network")
            {
                int glyph = face.Glyph(c);
                float scale = 12f / face.Metrics.UnitsPerEm;
                if (face.Outline(glyph) is { IsEmpty: false } outline)
                {
                    p.Path(new DocumentPath([.. outline.Verbs.Span], [.. outline.Points.ToArray().Select((v, i) => i % 2 == 0 ? x + v * scale : 200 - v * scale)]));
                }

                x += face.Advance(glyph) * scale;
            }
        }).Count == 0, "letters drawn as outlines are no pictures");

        // An image over the page with lines drawn on it: what is drawn is exact and stands once, what the image shows inside
        // a drawn frame, and beside it, stays.
        var (scan, _) = ShapePage(4);
        var alone = ShapesOf(PageMeasurer.Page(scan.Image)).Shapes;
        var again = alone.First(f => f.Kind == "box");
        var frame = new DocumentBox(6, 6, scan.Image.Width * ShapeScale - 12, scan.Image.Height * ShapeScale - 12);
        using var mixed = DocumentFormats.Open(ShapeDocument(b =>
        {
            float x = again.X * ShapeScale, y = again.Y * ShapeScale, right = again.Right * ShapeScale, bottom = again.Bottom * ShapeScale;
            var page = b.AddPage(scan.Image.Width * ShapeScale, scan.Image.Height * ShapeScale);
            page.Image(scan.Image, new DocumentBox(0, 0, scan.Image.Width * ShapeScale, scan.Image.Height * ShapeScale), DocumentImageEncoding.Flate);
            page.Path(ShapeStroke(1, frame.X, frame.Y, frame.Right, frame.Y, frame.Right, frame.Bottom, frame.X, frame.Bottom, frame.X, frame.Y));
            page.Path(ShapeStroke(1, x, y, right, y, right, bottom, x, bottom, x, y));
        }), "mixed");
        var over = PageMeasurer.Page(mixed, 0);
        var both = ShapesOf(over).Shapes;
        string Kinds(IEnumerable<FoundShape> of) => string.Join(' ', of.Select(f => f.Kind).Order(StringComparer.Ordinal));
        Check(over.Source == MeasuredPageSource.Mixed && both.Count(f => f.Certainty == ShapeCertainty.Drawn) == 2 && Kinds(both.Where(f => f.Width < 0.9f * scan.Image.Width || f.Kind != "box")) == Kinds(alone.Where(f => f.Width < 0.9f * scan.Image.Width || f.Kind != "box")),
            $"{over.Source}: the image's {Kinds(alone)}; with a frame and a box drawn over it {string.Join(", ", both.Select(f => $"{f.Kind} {f.Certainty} {f.X:0},{f.Y:0} {f.Width:0} x {f.Height:0}"))}");
    }

    // ---- what repeats ------------------------------------------------------------------------------------------------------

    // A document that counts how often its pages are read.
    private sealed class CountedDocument(IDocument document) : IDocument
    {
        public int Reads;

        public string Format => document.Format;

        public int PageCount => document.PageCount;

        public DocumentInfo Info => document.Info;

        public DocumentPage ReadPage(int index, DocumentParts parts)
        {
            Interlocked.Increment(ref Reads);
            return document.ReadPage(index, parts);
        }

        public IReadOnlyList<DocumentAttachment> Attachments => document.Attachments;

        public DocumentDrawing DrawPage(int index, DocumentDrawOptions options) => document.DrawPage(index, options);

        public string? PageLabel(int index) => document.PageLabel(index);

        public IReadOnlyList<DocumentField> Fields => document.Fields;

        public IReadOnlyList<DocumentOutline> Outline => document.Outline;

        public IReadOnlyList<DocumentSignature> Signatures => document.Signatures;

        public void Dispose() => document.Dispose();
    }

    private static byte[] ShapeRunning(int pages)
    {
        var face = SubsetFace();
        var plain = new DocumentShapeStyle { Scale = 1 };
        void Line(IDocumentPageBuilder page, string text, float x, float y, float size) =>
            DocumentShapes.Write(page, TextLayout.Layout(text, new TextStyle(face, size), float.PositiveInfinity, TextAlignment.Start, false), text, x, y - size, plain);

        return ShapeDocument(b =>
        {
            for (int i = 0; i < pages; i++)
            {
                var page = b.AddPage(595, 842);
                Line(page, "Office network report", 60, 40, 9);
                page.Path(ShapeStroke(1, 60, 50, 535, 50));
                // The text begins at another height and with other words on each page.
                var random = new Random(i);
                for (int k = 0; k < 20; k++)
                {
                    Line(page, string.Join(' ', Enumerable.Range(0, 8).Select(_ => ShapeLatin[random.Next(4)].Split(' ')[random.Next(7)])), 60, 90 + i % 5 * 6 + k * 16, 11);
                }

                Line(page, $"Page {i + 1} of {pages}", 270, 810, 9);
            }
        });
    }

    private static void ShapesMeasuredRepeats(Device device)
    {
        CpuOnly(device);
        using (var document = DocumentFormats.Open(ShapeRunning(6), "running"))
        {
            for (int i = 0; i < document.PageCount; i++)
            {
                var found = ShapesOf(PageMeasurer.Page(document, i));
                FoundShape One(string kind) => found.Shapes.SingleOrDefault(s => s.Kind == kind) ?? throw new InvalidOperationException($"page {i} has no {kind}: {string.Join(", ", found.Shapes.Select(s => $"{s.Kind} {s.X:0},{s.Y:0} {s.Width:0} x {s.Height:0} repeats {s.Repeats}"))}");
                Check(One("header") is { Y: < 40, Bottom: > 45 and < 55, X: > 55 and < 65 }, $"page {i}: the header {One("header")}");
                Check(One("footer") is { Y: > 795, Height: < 20 } && One("page-number") is { X: >= 265, Width: < 100 }, $"page {i}: the footer {One("footer")}, the number {One("page-number")}");
                Check(One("rule").Repeats == true && !found.Unknown.Keys.Any(k => k is "header" or "footer" or "page-number"), $"page {i}: the rule under the header repeats ({One("rule").Repeats}); unknown {string.Join(", ", found.Unknown.Keys)}");
            }
        }

        using (var alone = DocumentFormats.Open(ShapeRunning(1), "alone"))
        {
            var found = ShapesOf(PageMeasurer.Page(alone, 0));
            Check(found.Unknown.ContainsKey("header") && found.Unknown.ContainsKey("footer") && found.Unknown.ContainsKey("page-number") && found.Shapes.All(s => s.Kind is "rule" && s.Repeats is null),
                $"a page alone: unknown {string.Join(", ", found.Unknown.Keys)}; {string.Join(", ", found.Shapes.Select(s => s.Kind))}");
        }

        // A long document: its pages are compared with a few, read once.
        using var counted = new CountedDocument(DocumentFormats.Open(ShapeRunning(300), "long"));
        for (int i = 0; i < 40; i++)
        {
            Check(ShapesOf(PageMeasurer.Page(counted, i * 7)).Shapes.Count(s => s.Kind is "header" or "footer" or "page-number") == 3, $"page {i * 7} of the long document");
        }

        Check(counted.Reads <= 40 + 8, $"{counted.Reads} pages read to measure 40");
    }

    // ---- counts, settings, back again --------------------------------------------------------------------------------------

    private static MeasuredRows ShapeRows(MeasuredPage page, string measure, IReadOnlyDictionary<string, string>? settings = null) => PageMeasurer.Measure(page, measure, settings);

    private static void ShapesMeasuredCounts(Device device)
    {
        CpuOnly(device);
        var made = new List<RenderedPage>();
        for (int seed = 0; seed < 6; seed++)
        {
            made.Add(ShapePage(seed).Page);
            made.Add(ShapeLetter(seed).Page);
        }

        using var document = DocumentFormats.Open(ShapeDocument([.. made]), "made");
        var pages = Enumerable.Range(0, document.PageCount).Select(i => PageMeasurer.Page(document, i)).Concat(made.Select(m => PageMeasurer.Page(m.Image))).ToList();
        int unknown = 0;
        foreach (var page in pages)
        {
            var rows = ShapeRows(page, "shapes");
            var counts = ShapeRows(page, "shape-counts");
            Check(counts.Count == 1 && counts.Weight(0) == 1, "one row a page");
            foreach (var (kind, plural, _) in ShapeKinds.All)
            {
                int own = Enumerable.Range(0, rows.Count).Count(r => rows.Value(r, "kind").Word == kind);
                var count = counts.Value(0, plural);
                Check(count.IsUnknown ? own == 0 : count.Number == own, $"{plural}: {count}, and {own} rows");
                unknown += count.IsUnknown ? 1 : 0;
            }
        }

        Check(unknown > 0 && ShapeRows(pages[^1], "shape-counts").Value(0, "headers").IsUnknown, "an image does not say what repeats");
        var row = ShapeRows(pages[0], "shapes");
        Check(Enumerable.Range(0, row.Count).All(r => row.Value(r, "found").Word == "drawn" && row.Value(r, "x").Number is >= 0 and <= 1 && row.Value(r, "width").Number is >= 0 and <= 1.001), row.ToString());
    }

    private static void ShapesMeasuredBack(Device device)
    {
        CpuOnly(device);
        var measure = PageMeasures.Get("shapes");
        var score = new ShapeScore();
        var gate = new Lock();
        Parallel.For(0, 16, seed =>
        {
            var (page, _) = ShapePage(seed);
            using var document = DocumentFormats.Open(ShapeDocument(page), "made");
            var measured = PageMeasurer.Page(document, 0);
            var rows = ShapeRows(measured, "shapes", ShapesAlone.Options);
            var like = new PageLikeness(new PageSample(1, [KeyValuePair.Create("shapes", rows)]), new Random(seed), 150f / 72f) { RightToLeft = seed % 2 == 1 };
            foreach (var (key, value) in new[] { ("width", ShapePageWidth), ("height", ShapePageHeight), ("size", 26) })
            {
                like.Page(key, value);
            }

            measure.Set(rows, like);
            Check(like.Layout == "shapes" && like.PageSettings.All(p => p.Key is "width" or "height" or "size" or "stroke"), $"the layout {like.Layout}, {string.Join(", ", like.PageSettings.Select(p => p.Key))}");
            // Grids that held text take a line a row; the rest say nothing of text.
            _ = ShapePipeline.Parse(string.Join(',', like.ShapeSteps));
            var options = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["shapes"] = string.Join(',', like.ShapeSteps), ["stroke"] = like.PageSettings.Single(p => p.Key == "stroke").Value };
            using var again = DocumentFormats.Open(ShapeDocument(ShapesDrawn(options, seed % 2 == 1, seed)), "again");
            var first = ShapesOf(measured).Shapes;
            var second = ShapesOf(PageMeasurer.Page(again, 0)).Shapes;
            lock (gate)
            {
                score.Add($"page {seed}", [.. first.Select(s => new DrawnShape(s.Kind, s.X, s.Y, s.Width, s.Height, s.Stroke, s.Line, s.Rows?.Length - 1 ?? 0, s.Columns?.Length - 1 ?? 0))], second, 1);
            }
        });
        Console.WriteLine($"  drawn again: {score}");
        Check(score is { Invented: 0, Wrong: 0 } && score.Found == score.Drawn && score.Place < 0.5 && score.Stroke < 0.1, score.ToString());

        // Marks come back as designs of the library's own, in their boxes.
        var (letter, marks) = ShapeLetter(5);
        using var file = DocumentFormats.Open(ShapeDocument(letter), "letter");
        var seen = ShapeRows(PageMeasurer.Page(file, 0), "shapes");
        var back = new PageLikeness(new PageSample(1, [KeyValuePair.Create("shapes", seen)]), new Random(1), 150f / 72f) { RightToLeft = true };
        measure.Set(seen, back);
        Check(marks.Count == 3 && back.ShapeSteps.Any(s => s.StartsWith("scribble,", StringComparison.Ordinal)) && back.ShapeSteps.Count > 6, string.Join("\n", back.ShapeSteps));
        _ = ShapePipeline.Parse(string.Join(',', back.ShapeSteps));

        // Nothing on the page: no ornament is drawn on one like it.
        var none = ShapeRows(PageMeasurer.Page(new ImageData([.. Enumerable.Repeat(1f, 620 * 877)], 1, 877, 620)), "shapes");
        var bare = new PageLikeness(new PageSample(1, [KeyValuePair.Create("shapes", none)]), new Random(1), 150f / 72f);
        measure.Set(none, bare);
        Check(none.Count == 0 && bare.Layout is null && bare.ShapeSteps.Count == 0 && string.Join(' ', bare.PageSettings.Select(p => $"{p.Key}={p.Value}")) == "rule=0 emblem=0 stamp=0 signature=0", $"{none}; {string.Join(' ', bare.PageSettings)}");
    }

    private static void ShapesMeasuredSettings(Device device)
    {
        CpuOnly(device);
        var shapes = PageMeasures.Get("shapes");
        ThrowsNaming<ArgumentException>(() => shapes.Read(new Dictionary<string, string> { ["roundness"] = "1" }), "a setting it does not take", "roundness", "line-least");
        ThrowsNaming<ArgumentException>(() => PageMeasures.Get("shape-counts").Read(new Dictionary<string, string> { ["rule"] = "2" }), "a setting out of its range", "shape-counts", "rule");
        foreach (var (name, _, least, most, summary) in ShapeSettings.Numbers)
        {
            _ = shapes.Read(new Dictionary<string, string> { [name] = least.ToString(CultureInfo.InvariantCulture) });
            _ = shapes.Read(new Dictionary<string, string> { [name.ToUpperInvariant()] = most.ToString(CultureInfo.InvariantCulture) });
            ThrowsNaming<ArgumentException>(() => shapes.Read(new Dictionary<string, string> { [name] = "-1" }), $"{name} below its range", name);
            Check(shapes.Keys.Contains(name) && summary.Length > 10, $"{name} is a key");
        }

        // Settings change what is found, and two measures asked with the same ones find it once.
        var (page, _) = ShapePage(4);
        using var document = DocumentFormats.Open(ShapeDocument(page), "made");
        var measured = PageMeasurer.Page(document, 0);
        var all = ShapeRows(measured, "shapes");
        var large = ShapeRows(measured, "shapes", new Dictionary<string, string> { ["least"] = "0.5", ["line-least"] = "0.5" });
        bool Half(MeasuredRows rows, int r) => Math.Max(rows.Value(r, "width").Number, rows.Value(r, "height").Number * ShapePageHeight / ShapePageWidth) >= 0.5;
        Check(Enumerable.Range(0, large.Count).All(r => Half(large, r)) && !Enumerable.Range(0, all.Count).All(r => Half(all, r)) && ReferenceEquals(ShapesOf(measured, ShapeSettings.Read("shapes", PageOptions.None)), ShapesOf(measured, ShapeSettings.Read("shape-counts", PageOptions.None))), $"of half the page's width and more: {large}");
        Check(ShapeRows(PageMeasurer.Page(ShapeLetter(5).Page.Image), "shapes", new Dictionary<string, string> { ["likely"] = "off" }) is var sure && Enumerable.Range(0, sure.Count).All(r => sure.Value(r, "found").Word != "likely" || sure.Value(r, "kind").Word == "watermark"),
            "likely=off: no kind told by its look");

        // A line of text cut out of a page: its letters' strokes are no lines, and nothing is said of its shapes.
        var cut = new ImageData([.. Enumerable.Range(0, 300 * 60).Select(i => i % 300 % 20 == 5 && i / 300 is > 10 and < 50 ? 0f : 1f)], 1, 60, 300);
        var little = ShapeRows(PageMeasurer.Page(cut), "shapes");
        Check(little.Why?.Contains("too small", StringComparison.Ordinal) == true && ShapeRows(PageMeasurer.Page(cut), "shapes", new Dictionary<string, string> { ["pixels-least"] = "50" }).Why is null, $"a small image: {little}");

        var letter = ShapeLetter(5).Page;
        byte[] file = ShapeDocument(page, letter);
        var pages = new (string, Func<MeasuredPage>)[]
        {
            ("shapes", () => PageMeasurer.Page(DocumentFormats.Open(file, "made"), 0)), ("a letter", () => PageMeasurer.Page(DocumentFormats.Open(file, "made"), 1)),
            ("an image of shapes", () => PageMeasurer.Page(page.Image)), ("an image of a letter", () => PageMeasurer.Page(letter.Image)),
        };
        Conformance.CheckPageMeasure(shapes, pages).ThrowIfFailed();
        Conformance.CheckPageMeasure(PageMeasures.Get("shape-counts"), pages).ThrowIfFailed();
    }
}
