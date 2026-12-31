// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Text;

// What a page maker says is on its pages, and where: every box against the ink that is really there, through every look; what each
// part is called; and a long text that goes on from page to page.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] PageBoxGroup =
    [
        ("page boxes: every box of every layout, in both directions, ends where its ink does, on the page as drawn and after every look that moves it: turned, bent, creased, torn and taped, on a desk, stretched, its letters off their line", PageBoxesOnInk),
        ("page boxes: what each part is: a letter's and a plain page's parts, a table's cells, labels, list items, the name given to its place, every paragraph line by line; the place a text was set in kept beside its ink", PageBoxesNamed),
        ("page boxes: a look that cannot say where it moved things is named, and no box is told", PageBoxesUnknown),
        ("page boxes: a plain text longer than a page goes on to next pages on the letter and plain layouts, every word once and in order, each page as high as one; whole on one page when asked; a record too long for a page is left out, and the run goes on", PageTextRunsOn),
        ("page boxes: pages like measured ones say their head and foot lines and cells, and their number is their place in their document, in the digits of its text", PageBoxesLike),
    ];

    // The looks that move what is on a page, and one that only shades it.
    private static readonly string[] MovingLooks =
    [
        "none", "rotate=4", "rotate=-7", "perspective=0.06,seed=3", "curl=1,seed=1", "curl=1,seed=2", "curl=0.8,seed=5", "curl=1,seed=9", "wrinkle=1,seed=4", "taped=2,gap=12,shift=12,fill=200,seed=6",
        "desk=0.2,seed=8", "stretch=0.8", "pad=40", "max_width=900", "glyph-jitter=6,seed=2", "fold=3,seed=3", "curl=1,seed=3,wrinkle=1,seed=7,rotate=2",
    ];

    private static SyntheticPageParts LetterParts => new()
    {
        HeaderStart = [[ShapeLatin[0], "Planning group"]], HeaderEnd = [["No. 2048"]], Titles = ["A short report"], Subjects = ["Subject: the new network"], Signatures = [["The team lead"]], Footers = [["A line at the foot"]],
    };

    private static SyntheticPageOptions BoxOptions(string layout, string look, bool arabic, string shapes = "none", SyntheticPageParts? parts = null) => new()
    {
        Style = ShapeStyle(arabic) with { BodySize = (26, 30), Emblem = 1, Rule = 1, Stamp = 0, Ink = (1, 1), Options = PageOptionsOf(("signature", "0"), ("paper", "ffffff")) },
        Layouts = [layout], Scans = [look], Shapes = [shapes], Parts = parts ?? SyntheticPageParts.Empty, Seed = 4,
    };

    private static readonly string[] BoxShapes =
    [
        "grid=4x3,at=0:0.05,size=1:0.3,as=table,box,at=0:0.42,size=0.45:0.2,radius=0.1,holds=paragraphs,as=note,circle,at=0.55:0.42,size=0.3:0.2,text,as=address,at=0:0.7,size=0.8:0.2,lines=3",
        "star=5,at=0.1:0.05,size=0.2:0.15,scribble,at=0.5:0.05,size=0.3:0.1,arrow,at=0.1:0.3,size=0.3:0.05,polygon=6,at=0.6:0.25,size=0.2:0.15,fill-color=c0392b,line,at=0:0.45,size=1:0,picture=emblem,at=0.4:0.48,size=0.2:0.12,colors=1f4e79,cover=0.5,text,at=0:0.65,size=1:0.3,lines=rest,valign=top",
    ];

    private static void PageBoxesOnInk(Device device)
    {
        CpuOnly(device);
        var pages = new List<(string Layout, string Shapes, SyntheticPageParts? Parts)> { ("letter", "none", LetterParts), ("plain", "none", LetterParts), ("shapes", BoxShapes[0], null), ("shapes", BoxShapes[1], null) };
        int boxes = 0;
        Parallel.For(0, MovingLooks.Length * pages.Count * 2, i =>
        {
            string look = MovingLooks[i % MovingLooks.Length];
            var (layout, shapes, parts) = pages[i / MovingLooks.Length % pages.Count];
            bool arabic = i >= MovingLooks.Length * pages.Count;
            string text = string.Join("\n", (arabic ? ShapeArabic : ShapeLatin).Concat(arabic ? ShapeArabic : ShapeLatin));
            var page = SyntheticPages.Make(text, BoxOptions(layout, look, arabic, shapes, parts), i % 3);
            string where = $"{layout}{(arabic ? ", Arabic" : "")}, {look}";
            Check(page.Unfollowed.Count == 0 && page.Drawings.Count(d => d.Lines.Count > 0) >= 5 && page.Drawings.Any(d => d.Lines.Count == 0) == (layout != "plain"), $"{where}: {page.Drawings.Count} boxes");
            float[] grey = Grey(page.Image);
            var drawings = page.Drawings.Where(d => d.Lines.Count == 0).Select(d => new DocumentBox(d.X, d.Y, d.Width, d.Height)).ToList();
            var all = page.Drawings.SelectMany(d => d.Lines.Count > 0 ? d.Lines : [new DocumentBox(d.X, d.Y, d.Width, d.Height)]).ToList();
            // (A tear takes a few pixels of a letter it runs through.)
            float slack = look.Contains("taped", StringComparison.Ordinal) ? 6 : look.Contains("jitter", StringComparison.Ordinal) || look.Contains(',') && look.Contains("rotate", StringComparison.Ordinal) ? 3 : 2.5f;
            foreach (var drawing in page.Drawings)
            {
                foreach (var box in drawing.Lines.Count > 0 ? drawing.Lines : [new DocumentBox(drawing.X, drawing.Y, drawing.Width, drawing.Height)])
                {
                    // (What stands in or over a drawing has that one's ink beside it.)
                    bool inside = drawings.Exists(o => o != box && o.X < box.Right + 8 && o.Right > box.X - 8 && o.Y < box.Bottom + 8 && o.Bottom > box.Y - 8);
                    // (A word the page's edge cuts in two is told by its whole outline: less near.)
                    bool cut = box.X <= 0 || box.Y <= 0 || box.Right >= page.Image.Width || box.Bottom >= page.Image.Height;
                    string? wrong = OffInk(grey, page.Image.Width, page.Image.Height, box, cut ? 12 : slack, inside || cut ? null : all);
                    Check(wrong is null, $"{where}: the {drawing.Kind} at {box.X:0.0},{box.Y:0.0} {box.Width:0.0} x {box.Height:0.0}: {wrong}");
                    Interlocked.Increment(ref boxes);
                }
            }
        });
        Console.WriteLine($"  {boxes} boxes against the ink");
    }

    // What is wrong with a box: a side the ink inside does not come up to, or ink of its own that goes on past one (`others`: the
    // page's boxes, whose ink is theirs; null: not looked for). Null for a box that ends where its ink does.
    private static string? OffInk(float[] grey, int width, int height, DocumentBox box, float slack, List<DocumentBox>? others)
    {
        const float Dark = 0.66f, Beyond = 5;
        int x0 = Math.Max(0, (int)(box.X - slack - Beyond)), y0 = Math.Max(0, (int)(box.Y - slack - Beyond)), x1 = Math.Min(width, (int)MathF.Ceiling(box.Right + slack + Beyond)), y1 = Math.Min(height, (int)MathF.Ceiling(box.Bottom + slack + Beyond));
        float left = float.MaxValue, top = float.MaxValue, right = float.MinValue, bottom = float.MinValue;
        int past = 0;
        for (int y = y0; y < y1; y++)
        {
            for (int x = x0; x < x1; x++)
            {
                // The paper beside it, however it is shaded there: the lightest a few pixels around.
                float paper = 0;
                foreach (var (dx, dy) in new[] { (-9, 0), (9, 0), (0, -9), (0, 9), (-7, -7), (7, 7), (-7, 7), (7, -7), (0, 0) })
                {
                    paper = Math.Max(paper, grey[Math.Clamp(y + dy, 0, height - 1) * width + Math.Clamp(x + dx, 0, width - 1)]);
                }

                if (grey[y * width + x] >= Dark * paper)
                {
                    continue;
                }

                if (x + 1 > box.X - 1 && x < box.Right + 1 && y + 1 > box.Y - 1 && y < box.Bottom + 1)
                {
                    (left, top, right, bottom) = (Math.Min(left, x), Math.Min(top, y), Math.Max(right, x + 1), Math.Max(bottom, y + 1));
                }
                else if (others is not null && (x + 1 < box.X - slack || x > box.Right + slack || y + 1 < box.Y - slack || y > box.Bottom + slack)
                         && !others.Exists(o => o != box && x + 1 > o.X - slack && x < o.Right + slack && y + 1 > o.Y - slack && y < o.Bottom + slack))
                {
                    past++;
                }
            }
        }

        return right < left ? "no ink in it"
            : Math.Abs(left - box.X) > slack || Math.Abs(top - box.Y) > slack || Math.Abs(right - box.Right) > slack || Math.Abs(bottom - box.Bottom) > slack ? $"its ink runs from {left:0},{top:0} to {right:0},{bottom:0}, the box to {box.Right:0.0},{box.Bottom:0.0}"
            : past > 2 ? $"{past} pixels of ink just outside" : null;
    }

    private static void PageBoxesNamed(Device device)
    {
        CpuOnly(device);
        foreach (var (text, item) in new[] { ("1. first", true), ("12) twelfth", true), ("(3) third", true), ("\u0661- \u0623\u0648\u0644\u0627", true), ("\u2022 a point", true), ("- a dash", true), ("a) a letter", true), ("[b] another", true), ("\u0623) \u0628\u0646\u062F", true), ("A. Smith wrote it", false), ("1438 is a year", false), ("2.5 of them", false), ("12", false), ("The plan (1) is new", false), ("", false) })
        {
            Check(PageParts.IsListItem(text) == item && PageParts.OfParagraph(text) == (item ? "list-item" : "paragraph"), text);
        }

        string body = string.Join("\n", $"{ShapeLatin[0]}, {ShapeLatin[1]}, {ShapeLatin[2]} {ShapeLatin[3]}", "1. The first point of the plan", "2. The second one");
        foreach (string layout in new[] { "letter", "plain" })
        {
            var options = BoxOptions(layout, "none", false, parts: LetterParts);
            var page = SyntheticPages.Make(body, options with { Style = options.Style with { Stamp = 1, Options = PageOptionsOf(("signature", "1"), ("paper", "ffffff")) } });
            string told = string.Join(" ", page.Drawings.Where(d => d.Lines.Count > 0).Select(d => d.Kind));
            Check(told == "head-line head-line head-line heading heading paragraph list-item list-item sign-off foot-line", $"{layout}: {told}");
            string drawn = string.Join(" ", page.Drawings.Where(d => d.Lines.Count == 0).Select(d => d.Kind).Order(StringComparer.Ordinal));
            Check(drawn == (layout == "letter" ? "emblem rule rule signature stamp" : ""), $"{layout}: {drawn}");
            Check(page.Drawings.Single(d => d.Kind == "paragraph") is { Lines.Count: >= 2 } long1 && page.Drawings.Where(d => d.Kind == "list-item").All(d => d.Lines.Count == 1) && long1.Lines.Zip(long1.Lines.Skip(1)).All(p => p.Second.Y > p.First.Bottom - 6), $"{layout}: a paragraph line by line");

            // The place it was set in is kept, and its ink is in it: a heading's is a small part of its column.
            var rendered = PageLayouts.Get(layout).Render(new PageContent { Title = "A short report", Body = body.Split('\n') }, options.Style, 5);
            var title = rendered.Blocks.Single(b => b.Kind == "title");
            Check(title.Place is { } place && place.Width > 0.75f * rendered.Image.Width && title.Width < 0.4f * place.Width && title.X >= place.X && title.X + title.Width <= place.Right && title.Parts is [{ Kind: "heading", IsText: true, Ink.Count: 1 }], $"{layout}: {title.Place}, {title.Width}");
        }

        var shaped = SyntheticPages.Make(string.Join("\n", ShapeLatin.Concat(ShapeLatin)), BoxOptions("shapes", "none", false, BoxShapes[0]));
        var parts = shaped.Drawings.Where(d => d.Lines.Count > 0).ToList();
        Check(parts.Exists(d => d is { Kind: "cell", Name: "table" }) && parts.Exists(d => d is { Kind: "paragraph", Name: "address" }) && shaped.Drawings.Any(d => d is { Kind: "table", Name: null }) && shaped.Drawings.Any(d => d.Kind == "circle"),
            string.Join(", ", shaped.Drawings.Select(d => $"{d.Kind} {d.Name}")));
        var ring = SyntheticPages.Make("A label", BoxOptions("shapes", "none", false, "circle,at=0.2:0.2,size=0.4:0.3,as=mark"));
        Check(ring.Drawings.Single(d => d.Lines.Count > 0) is { Kind: "label", Name: "mark" }, string.Join(", ", ring.Drawings));

        // A mark's box is the same however pale it is; the part of it that shows is all of it.
        foreach (string mark in new[] { "watermark=mark", "watermark=words,turn=35", "picture=emblem,cover=0.4" })
        {
            SyntheticDrawing Of(string tone) => SyntheticPages.Make("A line of text", BoxOptions("shapes", "none", false, $"{mark},at=0.2:0.2,size=0.6:0.4{tone},text,at=0:0.9,size=1:0.1")).Drawings.First(d => d.Lines.Count == 0);
            var (dark, pale) = (Of(",tone=0.6"), Of(",tone=0.05"));
            Check(Math.Abs(dark.X - pale.X) < 3 && Math.Abs(dark.Y - pale.Y) < 3 && Math.Abs(dark.Width - pale.Width) < 6 && Math.Abs(dark.Height - pale.Height) < 6 && pale.Width > 100, $"{mark}: {dark}, pale {pale}");
        }

        // What is drawn in the paper's own colour is not seen, and no part of the box; on a dark ground it is.
        SyntheticDrawing Lone(string under) => SyntheticPages.Make("A line of text", BoxOptions("shapes", "none", false, $"{under}picture=emblem,at=0.2:0.3,size=0.6:0.1,colors=1f4e79:ffffff,cover=0.3,as=logo,text,at=0:0.9,size=1:0.1")).Drawings.Single(d => d.Kind == "logo");
        var (onPaper, onDark) = (Lone(""), Lone("fill,at=0:0.2,size=1:0.4,color=103050,"));
        Check(onPaper.Width < onDark.Width + 1 && onDark.Width > 100, $"white on white: {onPaper}, on a dark ground {onDark}");

        // The contract checks itself.
        var one = new PartInk([1, 2, 5, 2, 5, 9]);
        Check(one.Box == new DocumentBox(1, 2, 4, 7) && one.Equals(new PartInk([1, 2, 5, 2, 5, 9])) && PageBlock.Of("body", "a", [new PagePart("paragraph", [one]) { IsText = true }]).Equals(PageBlock.Of("body", "a", [new PagePart("paragraph", [new PartInk([1, 2, 5, 2, 5, 9])]) { IsText = true }])), "a block is what it says");
        Throws<ArgumentException>(() => new PartInk([1]), "half a point");
        Throws<ArgumentException>(() => new PagePart("heading", []), "no ink");
        Throws<ArgumentException>(() => PageBlock.Of("body", "a", []), "no part");
    }

    // A look that mixes a page's rows and does not know where to.
    private sealed class Shuffled : IImageTransform
    {
        public string Name => "test-shuffle";

        public string Summary => "rows in another order";

        public IReadOnlySet<string> Keys { get; } = new HashSet<string>();

        public void Check(ImageTransformStep step)
        {
        }

        public ImageData Apply(ImageData image, ImageTransformStep step) => image;

        public bool Follows(ImageTransformStep step) => false;
    }

    private static void PageBoxesUnknown(Device device)
    {
        CpuOnly(device);
        ImageTransforms.Register(new Shuffled());
        try
        {
            string folder = TempFolder("page-boxes-unknown");
            File.WriteAllText(Path.Combine(folder, "in.txt"), string.Join("\n", ShapeLatin));
            foreach (string look in new[] { "rotate=2,test-shuffle=1", "rotate=2" })
            {
                var result = SyntheticPages.Write(Path.Combine(folder, "in.txt"), Path.Combine(folder, "out.jsonl"), BoxOptions("letter", look, false, parts: LetterParts) with { Variants = 1 });
                var said = JsonNode.Parse(File.ReadLines(result.Manifest).Single())!;
                Check(look.Contains("shuffle", StringComparison.Ordinal) ? said["drawn"] is null && said["drawn_unknown"]!.ToJsonString() == "[\"test-shuffle\"]" : said["drawn"]!.AsArray().Count > 8 && said["drawn_unknown"] is null, $"{look}: {said.ToJsonString()[..Math.Min(400, said.ToJsonString().Length)]}");
            }

            Check(ImageTransformPipeline.Parse("rotate=2,test-shuffle=1,blur=1,test-shuffle=2").Unfollowed.SequenceEqual(["test-shuffle"]), "named once");
        }
        finally
        {
            ImageTransforms.Unregister("test-shuffle");
        }
    }

    private static void PageTextRunsOn(Device device)
    {
        CpuOnly(device);
        string folder = TempFolder("page-text-runs-on");
        string input = Path.Combine(folder, "in.txt"), one = string.Join("\n", Enumerable.Range(1, 130).Select(i => $"Line {i} tells what the team did in week {i % 9 + 1} of the year, and how long {i % 7 + 2} of them took it to the end of the plan they made for it"));
        File.WriteAllText(input, one + "\n---\nA short text of its own");
        foreach (string layout in new[] { "letter", "plain" })
        {
            foreach (var output in new[] { SyntheticPageOutput.Images, SyntheticPageOutput.VectorDocuments })
            {
                var options = BoxOptions(layout, "none", false, parts: LetterParts) with { Output = output, PagesPerDocument = output == SyntheticPageOutput.Images ? 1 : 50, Variants = 2 };
                var result = SyntheticPages.Write(input, Path.Combine(folder, $"{layout}-{output}.jsonl"), options);
                var said = File.ReadLines(result.Manifest).Select(l => JsonNode.Parse(l)!).ToList();
                var texts = File.ReadLines(result.Data).Select(l => JsonNode.Parse(l)!["conversations"]![1]!["value"]!.GetValue<string>()).ToList();
                Check(said.Count == texts.Count && result.Pages == said.Count && result.Skips.Count == 0, $"{layout}: {said.Count} pages");
                foreach (int variant in new[] { 0, 1 })
                {
                    var own = said.Select((m, k) => (Said: m, Text: texts[k])).Where(p => (int)p.Said["variant"]! == variant && (int)p.Said["record"]! == 0).ToList();
                    Check(own.Count >= 3 && own.Select(p => (int)p.Said["text_page"]!).SequenceEqual(Enumerable.Range(1, own.Count)) && own.SkipLast(1).All(p => (int)p.Said["height"]! == ShapePageHeight), $"{layout} {variant}: {own.Count} pages, {string.Join(" ", own.Select(p => p.Said["height"]))}");

                    // Every word of the body once and in order; the title on the first page alone, the signature on the last.
                    var parts = LetterParts.HeaderStart[0].Concat(LetterParts.HeaderEnd[0]).Concat(LetterParts.Titles).Concat(LetterParts.Subjects).Concat(LetterParts.Signatures[0]).Concat(LetterParts.Footers[0]).ToHashSet();
                    Check(WordsOf(own.Select(p => string.Join("\n", p.Text.Split('\n').Where(l => !parts.Contains(l))))).SequenceEqual(WordsOf([one])), $"{layout} {variant}: every word once, in order");
                    Check(own.Select(p => p.Text.Contains("A short report", StringComparison.Ordinal)).SequenceEqual(own.Select((_, k) => k == 0)) && own.Select(p => p.Text.Contains("The team lead", StringComparison.Ordinal)).SequenceEqual(own.Select((_, k) => k == own.Count - 1))
                          && own.All(p => p.Text.Contains("A line at the foot", StringComparison.Ordinal)), $"{layout} {variant}: the title first, the signature last, the foot on each");
                }

                Check(said.Where(m => (int)m["record"]! == 1).All(m => m["text_page"] is null && (int)m["height"]! == ShapePageHeight), $"{layout}: a short text is one page");
                if (output == SyntheticPageOutput.Images)
                {
                    Check(File.Exists(Path.Combine(result.Images, "000000-01-2.jpg")) && said.Select(m => (string)m["image"]!).Distinct().Count() == said.Count, "a file a page");
                }
                else
                {
                    Check(said.Select(m => (int)m["page_index"]!).SequenceEqual(Enumerable.Range(0, said.Count)), "one document, its pages in order");
                }

                // The same with one worker; all of it on one page when asked; pages as high as asked.
                var alone = SyntheticPages.Write(input, Path.Combine(folder, $"{layout}-{output}-1.jsonl"), options with { Workers = 1 });
                Check(File.ReadAllText(alone.Data) == File.ReadAllText(result.Data).Replace($"{layout}-{output}/", $"{layout}-{output}-1/", StringComparison.Ordinal), $"{layout}: the same with one worker");
            }

            var whole = SyntheticPages.Write(input, Path.Combine(folder, $"{layout}-off.jsonl"), BoxOptions(layout, "none", false) with { Flow = SyntheticFlow.Off, Variants = 1 });
            Check(whole.Pages == 2 && (int)JsonNode.Parse(File.ReadLines(whole.Manifest).First())!["height"]! > 3 * ShapePageHeight, $"{layout}: one page when asked");
            var tall = SyntheticPages.Write(input, Path.Combine(folder, $"{layout}-tall.jsonl"), BoxOptions(layout, "none", false) with { Style = BoxOptions(layout, "none", false).Style with { MostHeight = 60_000 }, Variants = 1 });
            Check(tall.Pages == 2, $"{layout}: a page as high as it may get");
        }

        // A record that is no plain text stays whole; one no page holds is left out, and says so, and the others are made.
        string records = Path.Combine(folder, "in.jsonl");
        string Record(string answer) => new JsonObject { ["conversations"] = new JsonArray(new JsonObject { ["from"] = "human", ["value"] = "Read it." }, new JsonObject { ["from"] = "gpt", ["value"] = answer }) }.ToJsonString();
        File.WriteAllLines(records, [Record("A short one"), Record(string.Join("\n", Enumerable.Repeat(one, 16))), Record("Another short one")]);
        var kept = SyntheticPages.Write(records, Path.Combine(folder, "records.jsonl"), BoxOptions("letter", "none", false) with { Variants = 1 });
        Check(kept.Pages == 2 && kept.Skips.Count == 1 && kept.Skips[0].Contains("pixels high", StringComparison.Ordinal), $"{kept.Pages} pages, {kept.Skips.Count} left out: {string.Join("; ", kept.Skips)}");
    }

    private static void PageBoxesLike(Device device)
    {
        CpuOnly(device);
        var letter = LetterPage();
        var numbered = new DocumentPage(0, 600, 800) { Runs = [.. letter.Runs, .. SetLines(60, 30, 300, 1, 15, 10), .. SetLines(296, 782, 8, 1, 15, 10, text: "7")] };
        var like = StatisticsWith(ParagraphMeasures, new MeasuredPage(MeasuredPageSource.Drawn, numbered));
        string folder = TempFolder("page-boxes-like");
        File.WriteAllText(Path.Combine(folder, "in.txt"), string.Join("\n", Enumerable.Range(1, 90).Select(i => $"Line {i} tells what the team did in week {i % 9 + 1} of the year and how long it took them")));
        var result = SyntheticPages.Write(Path.Combine(folder, "in.txt"), Path.Combine(folder, "out.jsonl"), new SyntheticPageOptions
        {
            Style = new PageStyle { Fonts = [MeasuredBodyFont(), SubsetFace()] }, Scans = ["none"], Output = SyntheticPageOutput.VectorDocuments, PagesPerDocument = 3, Variants = 2, Like = new SyntheticLikeness(like), Seed = 3,
        });
        var said = File.ReadLines(result.Manifest).Select(l => JsonNode.Parse(l)!).ToList();
        var texts = File.ReadLines(result.Data).Select(l => JsonNode.Parse(l)!["conversations"]![1]!["value"]!.GetValue<string>()).ToList();
        Check(said.Count > 7, $"{said.Count} pages");
        for (int k = 0; k < said.Count; k++)
        {
            var kinds = said[k]["drawn"]!.AsArray().Select(d => (string)d!["kind"]!).ToList();
            string number = ((int)said[k]["page_index"]! + 1).ToString(System.Globalization.CultureInfo.InvariantCulture);
            Check(kinds.Count(d => d == "page-number") == 1 && texts[k].Split('\n').Contains(number) && kinds.Contains("head-line"), $"page {k}: its number is {number}: {string.Join(" ", kinds)}");
            var box = said[k]["drawn"]!.AsArray().Single(d => (string)d!["kind"]! == "page-number")!["box"]!.AsArray();
            Check(Math.Abs((float)box[0]! + (float)box[2]! / 2 - 0.5f * (int)said[k]["width"]!) < 0.02f * (int)said[k]["width"]! && (float)box[1]! > 0.95f * (int)said[k]["height"]!, $"where the measured page has it: {box.ToJsonString()}");
        }
    }
}
