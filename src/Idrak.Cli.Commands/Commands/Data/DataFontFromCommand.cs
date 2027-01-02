// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Cli.Shared;
using Idrak.Imaging;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// <c>idrak data font-from PAGES... --name FAMILY -o FONT.ttf</c>: a font made of handwriting. Each page (a scan, a photo, a
/// document's page) goes to a glyph source (<see cref="GlyphSources"/>), what it finds to a font maker
/// (<see cref="FontMakers"/>), and the font to the writer of its extension (<see cref="FontWriters"/>); a report says what
/// became of every character, and a proof shows each glyph beside the ink it was made from.
/// </summary>
internal sealed class DataFontFromCommand : Command
{
    public override string Name => "data font-from";

    public override string Summary => "Make a font of handwriting or print: a filled sheet (data font-sheet), or scans with their text";

    public override string Usage => $$"""
        PAGES... --name FAMILY -o FONT.ttf|.woff [options]

        Reads written pages (images, PDFs, folders of them; in any order), finds each character's ink, traces it and makes
        a font of the glyphs: the characters' joining forms, ligatures and marks, and a character's further copies as
        alternates that drawn text picks from. The font is then one like any other: idrak data synth --fonts and
        idrak data fonts read it.

        Pages of print or typing (--source words) give a font of their type: all copies of a letter are laid together, what
        the scan did to them (its spread, its black) is measured and taken out, and letters stand as far apart as on the page.

        Options:
          -o, --out FILE        the font: its extension picks the writer ({{string.Join(", ", FontExtensions())}})
              --name FAMILY     the font's family name
              --style NAME      its style name (Regular)
              --source NAME     how the glyphs are found (sheet): {{Sources()}}
              --source-options S  that source's settings, KEY=VALUE,... (a list inside a value between ':')
          -c, --chars SET,...   sheet: the characters the sheet was made from, as its --chars listed them, when it does
                                not name its sets itself
              --chars-file F    sheet: the file of characters the sheet was made from, again for more
              --times N         sheet: the --times it was made with (1)
              --text FILE       the pages' text (UTF-8), for sources that need it: a page's text up to a line of ---, again
                                for more files; one text for each page, in the pages' order, line by line as written
              --reference FONT  cells, words: a font of the script written (again for a font of more characters): what the
                                letters, their dots and marks should look like, to tell which ink is which letter; words
                                need it, and are read best with each letter written once by itself too (a letter never
                                written alone is shown by one of its joined forms); letters the page sets as one piece
                                are named with --source-options together=AB:CD
              --confidence N    keep only glyphs the source is at least this sure of, 0 to 1 (0: all it gives; cells and
                                words themselves leave out those under their own setting confidence, 0.5 and 0.6)
              --leave-out CHARS characters not to make, though found (their glyphs came out badly)
              --again WHAT      sheet: a page given again: replace (the boxes written in it take the place of the same boxes
                                in the files before it, the empty ones change nothing: to rewrite a few letters, fill in
                                only those) or alternates (its copies are kept beside the first) (replace)
              --maker NAME      how the font is made (traced)
              --maker-options S  the maker's settings, KEY=VALUE,... (units-per-em, side-bearing, join-length,
                                join-overlap, line-gap, space, alternates, complete, ...); of pages with text:
                                copies=auto|together|typical|first (a letter's copies laid together, the most typical one,
                                or the first found; auto: together where they are print) and most-alternates=N (how many
                                further copies are kept)
              --tracer NAME     how ink becomes outlines (contour), and --tracer-options S its settings
              --dpi N           the resolution document pages without a scan are drawn at (300)
              --password PW     the password of encrypted documents
              --report FILE     what became of every page and character, as JSON
              --proof FILE      an image: each glyph's ink from the page beside the font's glyph, and a text in the font
              --proof-text T    the text the proof sets (the font's own characters unless given)
              --pages DIR       each page as it was read (straightened), as images to look at

        Shows its progress page by page (glyphs found, left out), then says for each reason how many characters were left
        out and names them; the report lists every one with its cell.

        Examples:
          idrak data font-from scan-1.jpg scan-2.jpg --name "My Hand" -o my-hand.ttf --proof proof.png
          idrak data font-from filled.pdf --name "My Hand" -o my-hand.woff --report report.json
          idrak data font-from photos/ --name "My Hand" -o my-hand.ttf --source-options ink=coloured
          idrak data font-from page-1.jpg page-2.jpg page-2-again.jpg --name "My Hand" -o my-hand.ttf
          idrak data font-from table.png --source cells --text table.txt --name "My Digits" -o my-digits.ttf
          idrak data font-from letter.png --source words --text letter.txt --reference amiri.ttf --name "My Hand" -o my-hand.ttf
        """;

    // The font writers' extensions, the tool's plug-in packages' among them.
    private static IEnumerable<string> FontExtensions()
    {
        _ = FontMapSettings.FontFiles();                                       // registers the plug-in packages first
        return FontWriters.Extensions;
    }

    private static string Sources() => string.Join("; ", GlyphSources.Names.Select(n => $"{n} ({GlyphSources.Get(n).Summary})"));

    public override IReadOnlyCollection<string> ValueOptions { get; } =
    [
        "--out", "--name", "--style", "--source", "--source-options", "--chars", "--chars-file", "--times", "--text", "--reference", "--confidence", "--leave-out", "--again", "--maker", "--maker-options", "--tracer",
        "--tracer-options", "--dpi", "--password", "--report", "--proof", "--proof-text", "--pages",
    ];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out", ["-c"] = "--chars" };

    // A page as it was read.
    private sealed record PageRead(string Name, FoundGlyphs Found, double Seconds);

    // A box written again: the character, the file whose writing went and the one it was replaced from.
    private readonly record struct Replacement(string Text, string? Form, string Of, string By);

    protected override OutputKind Out => OutputKind.File;

    public override IEnumerable<CommandOutput> Outputs(CommandContext context)
    {
        foreach (var font in base.Outputs(context))
        {
            yield return font;
        }

        if (context.Option("--proof") is { } proof)
        {
            yield return CommandOutput.Picture("--proof", proof);
        }

        if (context.Option("--report") is { } report)
        {
            yield return new CommandOutput("--report", report);
        }

        if (context.Option("--pages") is { } pages)
        {
            yield return new CommandOutput("--pages", pages, OutputKind.Folder);
        }
    }

    public override int Run(CommandContext context)
    {
        if (context.Positional.Count == 0)
        {
            throw new UsageException("Give the written pages: images, PDFs or a folder of them.");
        }

        string output = context.Option("--out") ?? throw new UsageException("Give -o, --out FILE for the font (.ttf).");
        string family = context.Option("--name") is { } given && given.Trim().Length > 0 ? given.Trim() : throw new UsageException("Give -n, --name FAMILY, the font's name.");
        IFontMaker maker;
        FontMakerSettings making;
        IGlyphSource source;
        GlyphSourceSettings finding;
        IReadOnlyDictionary<string, string> tracing;
        float least;
        List<string>? texts;
        try
        {
            _ = FontExtensions();
            _ = FontWriters.For(output);
            source = GlyphSources.Get(context.Option("--source") ?? GlyphSources.Sheet);
            finding = source.Read(SourceOptions(context, source));
            maker = FontMakers.Get(context.Option("--maker") ?? FontMakers.Traced);
            making = maker.Read(new Dictionary<string, string>(PageOptions.Split(context.Option("--maker-options"))));
            tracing = new Dictionary<string, string>(PageOptions.Split(context.Option("--tracer-options")));
            var tracer = OutlineTracers.Get(context.Option("--tracer") ?? OutlineTracers.Contour);
            _ = tracer.Read(tracing);
            least = context.Option("--confidence") is { } text ? PageOptions.Number("--confidence", text, 0, 1) : 0;
            texts = Texts(context.Options("--text"));
        }
        catch (Exception e) when (e is ArgumentException or InvalidDataException or IOException or UnauthorizedAccessException or NotSupportedException or NotRegisteredException)
        {
            throw new UsageException(e.Message);
        }

        bool replace;
        try
        {
            replace = PageOptions.Choice("--again", context.Option("--again") ?? "replace", "replace", "alternates") == "replace";
        }
        catch (ArgumentException e)
        {
            throw new UsageException(e.Message);
        }

        var leaveOut = (context.Option("--leave-out") ?? "").EnumerateRunes().Where(r => !Rune.IsWhiteSpace(r)).Select(r => r.ToString()).ToHashSet(StringComparer.Ordinal);
        using var pages = FontPages.Open(context.Positional, context.IntOption("--dpi", 300), context.Option("--password"));
        if (texts is not null && texts.Count != pages.Count)
        {
            throw new UsageException($"--text holds {texts.Count} pages' text and {pages.Count} pages were given: one text for each page, a line of --- between them.");
        }

        var read = new List<PageRead>();
        List<Replacement> replaced = [];
        MadeFont font;
        double makeSeconds;
        using (var line = new ProgressLine(context, $"reading {source.Name} pages", pages.Count))
        {
            line.Detail = () => string.Create(CultureInfo.InvariantCulture, $"{read.Sum(p => p.Found.Glyphs.Count):N0} glyphs found, {read.Sum(p => p.Found.LeftOut.Count):N0} left out");
            for (int i = 0; i < pages.Count; i++)
            {
                context.Cancellation.ThrowIfCancellationRequested();
                long start = Stopwatch.GetTimestamp();
                read.Add(new PageRead(pages.Name(i), Kept(Find(source, finding, pages, i, texts?[i]), least, leaveOut), Stopwatch.GetElapsedTime(start).TotalSeconds));
                line.Advance();
            }

            // A sheet's pages in their own order, whichever way they were given; pages without a number stay as given.
            read = [.. read.OrderBy(p => p.Found.Page ?? int.MaxValue)];
            Save(context, read);
            if (replace)
            {
                (read, replaced) = Again(read);
            }

            var found = new FoundGlyphs([.. read.SelectMany(p => p.Found.Glyphs)], [.. read.SelectMany(p => p.Found.LeftOut)]);
            if (found.Glyphs.Count == 0)
            {
                line.Clear();
                Report(context, read, replaced, null, 0, output);
                throw new UsageException($"No glyph was found. {string.Join(" ", read.Select(p => $"{p.Name}: {Said(p.Found)}."))}{(texts is null && source.Name != GlyphSources.Sheet ? " A page's text is given with --text FILE." : "")}");
            }

            making = Joined(found, maker, making);
            line.NextStage(string.Create(CultureInfo.InvariantCulture, $"making {family} of {found.Glyphs.Count:N0} glyphs"), null, ProgressUnit.Items);
            long making0 = Stopwatch.GetTimestamp();
            try
            {
                font = maker.Make(new FontMakerRequest(found, family, making) { Style = context.Option("--style"), Tracer = context.Option("--tracer") ?? OutlineTracers.Contour, TracerOptions = tracing });
                makeSeconds = Stopwatch.GetElapsedTime(making0).TotalSeconds;
                FontWriters.Save(font.Face, output);
                if (context.Option("--proof") is { } proof)
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(proof))!);
                    ImageEncoders.Save(proof, FontProof.Draw(font, found.Glyphs, new FontProofOptions
                    {
                        Text = context.Option("--proof-text") is { } shown && !string.IsNullOrWhiteSpace(shown) ? [shown.Replace("\\n", "\n", StringComparison.Ordinal)] : null,
                        TextSizes = [28, 48, 84], Most = 600,
                    }));
                }
            }
            catch (Exception e) when (e is ArgumentException or InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException)
            {
                throw new UsageException(e.Message);
            }

            line.Finish();
        }

        Tell(context, read, replaced, font, output);
        Report(context, read, replaced, font, makeSeconds, output);
        return ExitCodes.Ok;
    }

    // A ligature written in a joining form (two joined letters that always make one shape) is no ornament a text may turn
    // off: such ligatures go under the feature every shaper applies, unless --maker-options says otherwise.
    private static FontMakerSettings Joined(FoundGlyphs found, IFontMaker maker, FontMakerSettings making)
    {
        const string Feature = "ligature-feature";
        return !maker.Keys.Contains(Feature) || making.Options.ContainsKey(Feature) || !found.Glyphs.Any(g => g.Form is not null && g.Text.EnumerateRunes().Skip(1).Any()) ? making
            : maker.Read(new Dictionary<string, string>(making.Options, StringComparer.OrdinalIgnoreCase) { [Feature] = "rlig" });
    }

    // The source's settings: its own list, with the characters given by their own options and the straightened page when it is wanted.
    private static Dictionary<string, string> SourceOptions(CommandContext context, IGlyphSource source)
    {
        var options = new Dictionary<string, string>(PageOptions.Split(context.Option("--source-options")), StringComparer.OrdinalIgnoreCase);
        foreach (string key in (ReadOnlySpan<string>)["chars", "chars-file", "times", "reference"])
        {
            var values = context.Options("--" + key);
            if (values.Count > 0)
            {
                options[key] = source.Keys.Contains(key) ? key == "times" ? values[^1] : string.Join(key == "chars" ? ':' : '|', values) : throw new UsageException($"--{key} is {(key == "reference" ? "for a source that compares the ink with a font" : "for a source with a list of characters")}; the source {source.Name} takes none (its settings: {string.Join(", ", source.Keys)}).");
            }
        }

        if (context.Option("--pages") is not null && source.Keys.Contains("straightened"))
        {
            options["straightened"] = "on";
        }

        return options;
    }

    // The pages' texts: the files' parts between lines of ---.
    private static List<string>? Texts(IReadOnlyList<string> files)
    {
        if (files.Count == 0)
        {
            return null;
        }

        var texts = new List<string>();
        foreach (string file in files)
        {
            var part = new StringBuilder();
            foreach (string line in PackedFiles.ReadLines(file))
            {
                if (line.Trim() == "---")
                {
                    texts.Add(part.ToString());
                    part.Clear();
                    continue;
                }

                part.Append(line).Append('\n');
            }

            if (!string.IsNullOrWhiteSpace(part.ToString()))
            {
                texts.Add(part.ToString());
            }
        }

        return texts;
    }

    private static FoundGlyphs Find(IGlyphSource source, GlyphSourceSettings settings, FontPages pages, int index, string? text)
    {
        try
        {
            return source.Find(new GlyphSourceRequest(pages.Read(index), text, settings));
        }
        catch (Exception e) when (e is ArgumentException or InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException)
        {
            throw new UsageException($"{pages.Name(index)}: {e.Message}");
        }
    }

    // The glyphs sure enough and wanted, the others among the left out.
    private static FoundGlyphs Kept(FoundGlyphs found, float least, HashSet<string> leaveOut)
    {
        string? Why(LabelledGlyph g) => leaveOut.Contains(g.Text) ? "--leave-out names it"
            : g.Confidence < least ? string.Create(CultureInfo.InvariantCulture, $"sure to {g.Confidence:0.00}, under --confidence {least:0.##}{(g.Doubt is null ? "" : ": " + g.Doubt)}") : null;
        var dropped = found.Glyphs.Where(g => Why(g) is not null).ToHashSet();
        return dropped.Count == 0 ? found
            : found with { Glyphs = [.. found.Glyphs.Where(g => !dropped.Contains(g))], LeftOut = [.. found.LeftOut, .. dropped.Select(g => new GlyphLeftOut(g.Text, g.Form, Why(g)!) { Cell = g.Cell })] };
    }

    // A page given again: each box written in a later file takes the place of the same box in the files before it, and a box
    // that any of them holds writing in is not missing for being empty in another.
    private static (List<PageRead> Read, List<Replacement> Replaced) Again(List<PageRead> read)
    {
        var pages = read.ToArray();
        var replaced = new List<Replacement>();
        foreach (var same in Enumerable.Range(0, pages.Length).Where(i => pages[i].Found is { Page: not null, Set: not null }).GroupBy(i => (pages[i].Found.Set, pages[i].Found.Page)).Where(g => g.Count() > 1))
        {
            var from = new Dictionary<int, int>();                              // each box's last file with writing in it
            foreach (int i in same)
            {
                foreach (var glyph in pages[i].Found.Glyphs)
                {
                    if (glyph.Cell is { } cell)
                    {
                        if (from.TryGetValue(cell, out int before))
                        {
                            replaced.Add(new Replacement(glyph.Text, glyph.Form, pages[before].Name, pages[i].Name));
                        }

                        from[cell] = i;
                    }
                }
            }

            // Empty in every file: said once, by the first.
            var said = new HashSet<int>();
            foreach (int i in same)
            {
                var found = pages[i].Found;
                pages[i] = pages[i] with
                {
                    Found = found with
                    {
                        Glyphs = [.. found.Glyphs.Where(g => g.Cell is not { } cell || from[cell] == i)],
                        LeftOut = [.. found.LeftOut.Where(l => l.Cell is not { } cell || !from.ContainsKey(cell) && said.Add(cell))],
                    },
                };
            }
        }

        return ([.. pages], replaced);
    }

    // --pages: each page as the source straightened it.
    private static void Save(CommandContext context, List<PageRead> read)
    {
        if (context.Option("--pages") is not { } folder)
        {
            return;
        }

        Directory.CreateDirectory(folder);
        for (int i = 0; i < read.Count; i++)
        {
            if (read[i].Found.Straightened is { } page)
            {
                ImageEncoders.Save(Path.Combine(folder, string.Create(CultureInfo.InvariantCulture, $"page-{i + 1}.png")), page);
            }
        }
    }

    private static string Said(FoundGlyphs found) => found.Notes.Count > 0 ? string.Join("; ", found.Notes) : string.Create(CultureInfo.InvariantCulture, $"{found.Glyphs.Count} glyphs, {found.LeftOut.Count} left out");

    // What the user reads: each page, what was left out by its reason, the doubts, and the font.
    private static void Tell(CommandContext context, List<PageRead> read, List<Replacement> replaced, MadeFont font, string output)
    {
        foreach (var page in read)
        {
            string number = page.Found.Page is { } n ? string.Create(CultureInfo.InvariantCulture, $" (page {n}{(page.Found.Pages is { } of ? $" of {of}" : "")})") : "";
            string notes = page.Found.Notes.Count > 0 ? "; " + string.Join("; ", page.Found.Notes) : "";
            context.Write(string.Create(CultureInfo.InvariantCulture, $"{page.Name}{number}: {page.Found.Glyphs.Count:N0} glyphs, {page.Found.LeftOut.Count:N0} left out in {page.Seconds:0.00} s{notes}"));
        }

        foreach (string note in Missing(read, replaced.Count == 0))
        {
            context.Write(note);
        }

        foreach (var by in replaced.GroupBy(r => (r.By, r.Of)))
        {
            context.Write(string.Create(CultureInfo.InvariantCulture, $"replaced, written again in {by.Key.By}: {by.Count():N0} of {by.Key.Of}: {string.Join(", ", by.Select(r => r.Text + (r.Form is null ? "" : $" {r.Form}")).Take(48))}{(by.Count() > 48 ? ", ..." : "")}"));
        }

        var have = read.SelectMany(p => p.Found.Glyphs).Select(g => (g.Text, g.Form)).ToHashSet();
        foreach (var reason in font.LeftOut.GroupBy(l => Reason(l.Reason)))
        {
            var names = reason.Select(l => l.Text + (l.Form is null ? "" : $" {l.Form}")).Distinct(StringComparer.Ordinal).ToList();
            context.Write(string.Create(CultureInfo.InvariantCulture, $"left out, {reason.Key}: {reason.Count():N0}: {string.Join(", ", names.Take(24))}{(names.Count > 24 ? ", ..." : "")}"));
        }

        foreach (var doubt in read.SelectMany(p => p.Found.Glyphs).Where(g => g.Doubt is not null).GroupBy(g => Reason(g.Doubt!)))
        {
            context.Write(string.Create(CultureInfo.InvariantCulture, $"doubtful, {doubt.Key}: {string.Join(", ", doubt.Select(g => g.Text + (g.Form is null ? "" : $" {g.Form}")).Take(24))}"));
        }

        if (font.StandIns.Count > 0)
        {
            context.Write(string.Create(CultureInfo.InvariantCulture,
                $"not written, shown by another form of the letter: {font.StandIns.Count:N0}: {string.Join(", ", font.StandIns.Take(24).Select(s => $"{s.Text} {s.Form} by {s.By}"))}{(font.StandIns.Count > 24 ? ", ..." : "")}"));
        }

        int none = font.LeftOut.Where(l => !have.Contains((l.Text, l.Form))).Select(l => (l.Text, l.Form)).Distinct().Count();
        context.Write(string.Create(CultureInfo.InvariantCulture,
            $"{font.Face.Family}: {font.Glyphs.Count:N0} glyphs of {font.Glyphs.Select(g => (g.Text, g.Form)).Distinct().Count():N0} characters and forms, {none:N0} without a glyph; {font.Metrics}; written to {output}"));
    }

    // A reason without the place in brackets a source adds to it, so equal reasons count together.
    private static string Reason(string reason) => reason.EndsWith(')') && reason.LastIndexOf(" (", StringComparison.Ordinal) is > 0 and var at ? reason[..at] : reason;

    // The numbered pages that are not there, and those given more than once.
    private static IEnumerable<string> Missing(List<PageRead> read, bool alternates)
    {
        var numbered = read.Where(p => p.Found.Page is not null).GroupBy(p => p.Found.Page!.Value).ToDictionary(g => g.Key, g => g.Count());
        int pages = read.Max(p => p.Found.Pages ?? 0);
        var missing = Enumerable.Range(1, pages).Where(p => !numbered.ContainsKey(p)).ToList();
        if (missing.Count > 0)
        {
            yield return string.Create(CultureInfo.InvariantCulture, $"page{(missing.Count == 1 ? "" : "s")} {string.Join(", ", missing)} of {pages} not among the pages given: the characters asked for there are not in the font");
        }

        foreach (var (page, count) in numbered.Where(p => p.Value > 1 && alternates).OrderBy(p => p.Key))
        {
            yield return string.Create(CultureInfo.InvariantCulture, $"page {page} was read {count} times: its further copies became alternates");
        }
    }

    private static JsonObject Item(string text, string? form)
    {
        var item = new JsonObject { ["text"] = text, ["codes"] = string.Join(' ', text.EnumerateRunes().Select(r => $"U+{r.Value:X4}")) };
        if (form is not null)
        {
            item["form"] = form;
        }

        return item;
    }

    // The report: the pages, each glyph and each character left out, and the font's metrics (null when none was made).
    private static void Report(CommandContext context, List<PageRead> read, List<Replacement> replaced, MadeFont? font, double makeSeconds, string output)
    {
        static JsonArray Left(IEnumerable<GlyphLeftOut> left) => new([.. left.Select(l =>
        {
            var item = Item(l.Text, l.Form);
            item["reason"] = l.Reason;
            return (JsonNode)item;
        })]);
        static JsonArray Box(PixelBox b) => new(b.X, b.Y, b.Width, b.Height);
        var report = new JsonObject
        {
            ["pages"] = new JsonArray([.. read.Select(p => (JsonNode)new JsonObject
            {
                ["file"] = p.Name, ["page"] = p.Found.Page, ["pages"] = p.Found.Pages, ["seconds"] = Math.Round(p.Seconds, 3), ["notes"] = new JsonArray([.. p.Found.Notes.Select(n => (JsonNode)n)]),
                ["glyphs"] = new JsonArray([.. p.Found.Glyphs.Select(g =>
                {
                    var item = Item(g.Text, g.Form);
                    (item["box"], item["baseline"], item["size"], item["confidence"]) = (Box(g.Box), Math.Round(g.Baseline, 2), Math.Round(g.Size, 2), Math.Round(g.Confidence, 3));
                    if (g.Doubt is { } doubt)
                    {
                        item["doubt"] = doubt;
                    }

                    return (JsonNode)item;
                })]),
                ["leftOut"] = Left(p.Found.LeftOut),
            })]),
            ["missing"] = new JsonArray([.. Missing(read, replaced.Count == 0).Select(m => (JsonNode)m)]),
            ["replaced"] = new JsonArray([.. replaced.Select(r =>
            {
                var item = Item(r.Text, r.Form);
                (item["of"], item["by"]) = (r.Of, r.By);
                return (JsonNode)item;
            })]),
        };
        if (font is not null)
        {
            var m = font.Metrics;
            report["font"] = new JsonObject
            {
                ["file"] = output, ["family"] = font.Face.Family, ["glyphs"] = font.Glyphs.Count, ["seconds"] = Math.Round(makeSeconds, 3), ["measured"] = m.Measured,
                ["metrics"] = new JsonObject
                {
                    ["unitsPerEm"] = m.UnitsPerEm, ["ascender"] = m.Ascender, ["descender"] = m.Descender, ["lineGap"] = m.LineGap, ["xHeight"] = m.XHeight, ["capHeight"] = m.CapHeight, ["pen"] = m.Pen,
                    ["sideBearing"] = m.SideBearing, ["space"] = m.Space,
                },
                ["leftOut"] = Left(font.LeftOut),
                ["standIns"] = new JsonArray([.. font.StandIns.Select(s =>
                {
                    var item = Item(s.Text, s.Form);
                    item["by"] = s.By;
                    return (JsonNode)item;
                })]),
            };
        }

        if (context.Option("--report") is { } file)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(file))!);
            File.WriteAllText(file, report.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }) + "\n");
        }

        context.WriteJson(report);
    }
}
