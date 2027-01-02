// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Cli.Shared;
using Idrak.Imaging;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// <c>idrak data font-complete FONTS... --chars SETS -o OUT</c>: fonts given the characters they lack
/// (<see cref="FontCompleters"/>), each to its font's own look, with a report of how every character came to be there and,
/// with --proof, a picture to judge them by.
/// </summary>
internal sealed class DataFontCompleteCommand : Command
{
    public override string Name => "data font-complete";

    public override string Summary => "Give fonts the characters they lack, in their own look, and report how each was made";

    public override string Usage => $$"""
        FONTS... [--chars SET,...] [--text FILE] [--from DONOR] [-o OUT.ttf|.woff|FOLDER]

        Reads each font ({{FontMapSettings.FontFiles()}}: the registered font formats'; folders searched through)
        and gives it a glyph for every character asked for that it lacks: found in the font under another name or
        character, composed from the font's own glyphs (a letter and its mark, a joining form, a turned sign), taken
        from a donor font and restyled, or drawn from strokes with the font's measured pen, heights and slant. New
        glyphs join the font's layout: joining forms, ligatures, a place for every mark on every letter. What the font
        has is not changed. Every character is reported: there already, how it was made, or left out and why.

        Options:
          -c, --chars SET,...     the characters wanted: sets, U+XXXX and ranges U+XXXX..U+YYYY between commas, one
                                  after - taken away ("latin,arabic,-currency,U+2022"; all, unless one of the next two
                                  is given); again for more
              --chars-file FILE   a set of your own, again for more: JSON (as idrak data font-sheet reads it) or a plain
                                  text whose characters are wanted
              --text FILE         every character a text file is written with, its spaces among them
              --list              the character sets there are, and end
              --from DONOR        a font (or a folder of them) glyphs may be taken from, again for more: the first that
                                  has a character gives it
          -o, --out OUT           where the completed font goes: a file ({{Extensions()}}) for one font, or a
                                  folder, each font under its own name; without it nothing is written, only reported
              --writer NAME       the font writer for a folder ({{string.Join(", ", FontWriters.Names)}}; truetype)
              --styles LIST       the completed font in these styles too, made from its own letters where it is not of
                                  that style itself: bold, italic, bold-italic, between commas; each written beside it
                                  (OUT-bold.ttf)
              --bolder N          how thick a made bold's strokes are over the font's own (1.45)
              --lean N            how far a made italic leans, across per unit up (0.21, about 12 degrees)
              --family NAME       the family name the completed font is given (a font's licence may ask for another
                                  name once it is changed); its own unless set
              --completer NAME    the font completer ({{string.Join(", ", FontCompleters.Names)}}; {{FontCompleters.Matched}})
              --set SETTINGS      its settings, KEY=VALUE,..., again for more, over IDRAK_FONT_COMPLETION's: found,
                                  composed, taken, drawn (on: which ways are used), symbol (on: a symbol font's codes
                                  answer for their characters), anchors (on: marks are given places the font lacks),
                                  rights (off: a font whose licence bits forbid changes is refused; on: you have the
                                  right), notdef (auto: the missing-character glyph is drawn when it is blank and
                                  U+FFFD is wanted; draw, keep), ends (auto, round, flat: how drawn strokes end), slant
                                  (auto, or degrees), pen (1: a share of the font's pen), gap (1: a share of the font's
                                  space between a letter and its mark), tolerance (auto, or font units a curve may
                                  stray), data (a file of glyph data over the library's), threads (auto)
              --detail            a line for every character added or left out, with how it was made
              --report FILE       the whole report as JSON: every character, its glyphs and how each was made
              --proof FILE        a picture of the characters (.png; a folder for several fonts): the font's own on
                                  white, those found on grey, composed on green, taken on blue, drawn on orange, then
                                  lines of text large and small, the new glyphs in blue
              --proof-size N      the picture's glyphs, pixels an em (72)
              --proof-columns N   its cells a row (16)
              --proof-text FILE   its lines of text (a sample of the letters wanted)
              --proof-text-sizes  the sizes they are set in, pixels an em between commas (64,24)
              --font-map FILE     a font map (JSON), again for more: tried before the library's maps
              --font-maps SET     legacy font settings (idrak data fonts --help)

        The exit code is 1 when a font was not completed, or a character was left out.

        Examples:
          idrak data font-complete MyHand.ttf --chars latin-digits,arabic-marks -o MyHand-complete.ttf
          idrak data font-complete fonts --chars latin,arabic -o complete --report test-output\fonts.json
          idrak data font-complete Title.ttf --text letters.txt --from DejaVuSans.ttf -o Title.woff --proof title.png
          idrak data font-complete MyHand.ttf -o MyHand-full.ttf --styles bold,italic,bold-italic
          idrak data font-complete Old.ttf --detail
          idrak data font-complete --list
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } =
        ["--chars", "--chars-file", "--text", "--from", "--out", "--writer", "--family", "--completer", "--set", "--report", "--proof", "--proof-size", "--proof-columns", "--proof-text",
         "--proof-text-sizes", "--styles", "--bolder", "--lean", .. FontMapSettings.Options];

    public override IReadOnlyCollection<string> Flags { get; } = ["--list", "--detail"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out", ["-c"] = "--chars" };

    // The ways in the order the report lists them.
    private static readonly FontCompletionWay[] Ways = Enum.GetValues<FontCompletionWay>();

    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static string Extensions() => string.Join(", ", FontWriters.Extensions);

    public override IEnumerable<CommandOutput> Outputs(CommandContext context)
    {
        foreach (var font in base.Outputs(context))
        {
            yield return font;
        }

        if (context.Option("--proof") is { } proof)
        {
            yield return Path.HasExtension(proof) && !Directory.Exists(proof) ? CommandOutput.Picture("--proof", proof) : new CommandOutput("--proof", proof, OutputKind.Folder);
        }

        if (context.Option("--report") is { } report)
        {
            yield return new CommandOutput("--report", report);
        }
    }

    public override int Run(CommandContext context)
    {
        if (context.Flag("--list"))
        {
            CharacterOptions.List(context);
            return ExitCodes.Ok;
        }

        if (context.Positional.Count == 0)
        {
            throw new UsageException(Messages.T("Give the fonts to complete: font files or a folder."));
        }

        using var fontMaps = FontMapSettings.Apply(context);
        try
        {
            return Complete(context);
        }
        catch (Exception e) when (e is ArgumentException or NotRegisteredException or InvalidDataException)
        {
            throw new UsageException(e.Message);
        }
    }

    private static int Complete(CommandContext context)
    {
        var characters = Wanted(context);
        var completer = FontCompleters.Get(context.Option("--completer") ?? FontCompleters.Matched);
        var settings = completer.Read(FontCompletionSettings.Settings(context.Options("--set")));
        var donors = FontCompletionSettings.Donors(context.Options("--from"));
        var sets = CharacterSets.Names.Select(n => CharacterSets.Get(n)).Where(s => s.CodePoints.All(characters.Contains)).ToList();
        var proof = ProofOptions(context);

        var extensions = FontFormats.Extensions;
        var files = context.Positional.SelectMany(t => DataFontsCommand.Files(t, extensions)).ToList();
        if (files.Count == 0)
        {
            throw new UsageException(Messages.T("No font ({0}) in {1}.", FontMapSettings.FontFiles(), string.Join(", ", context.Positional)));
        }

        var fonts = new List<(string Relative, string Path, int Index, int Faces, IFontFace Face)>();
        var reports = new JsonArray();
        int problems = 0;
        foreach (var (root, path) in files)
        {
            string relative = Path.GetRelativePath(root, path).Replace('\\', '/');
            try
            {
                var faces = FontFormats.Read(path);
                fonts.AddRange(faces.Select((f, i) => (relative, path, i, faces.Count, f)));
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException)
            {
                problems++;
                context.Write(Messages.T("{0}: not read: {1}", relative, e.Message));
                reports.Add(item: new JsonObject { ["font"] = relative, ["error"] = e.Message });
            }
        }

        var output = Output(context, fonts.Count);
        var (styles, style) = Styles(context, output is not null);
        string? proofs = context.Option("--proof");
        if (proofs is not null && fonts.Count > 1 && Path.HasExtension(proofs))
        {
            throw new UsageException(Messages.T("--proof {0} is one picture and there are {1} fonts: give a folder.", proofs, fonts.Count));
        }

        foreach (var (relative, path, index, faces, face) in fonts)
        {
            string name = relative + (faces > 1 ? $" #{index}" : "");
            FontCompletion made;
            var watch = System.Diagnostics.Stopwatch.StartNew();
            try
            {
                using var line = new ProgressLine(context, Messages.T("completing {0}", name), characters.Count);
                made = completer.Complete(new FontCompletionRequest(face, [.. characters], settings) { Donors = donors, Progress = new Counted(line) });
                line.Finish();
            }
            catch (NotSupportedException e)
            {
                problems++;
                context.Write(Messages.T("{0}: not completed: {1}", name, e.Message));
                reports.Add(item: new JsonObject { ["font"] = relative, ["face"] = index, ["error"] = e.Message });
                continue;
            }

            double seconds = watch.Elapsed.TotalSeconds;
            string stem = Path.GetFileNameWithoutExtension(path) + (faces > 1 ? $"-{index}" : "");
            string? written = output is { } to ? Written(context, made.Face, to.File ? to.Path : Path.Combine(to.Path, stem + to.Extension), files) : null;
            string? picture = proofs is null ? null : fonts.Count > 1 || !Path.HasExtension(proofs) ? Path.Combine(proofs, stem + ".png") : proofs;
            if (picture is not null)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(picture))!);
                ImageEncoders.Save(picture, FontProof.Draw(made, proof));
            }

            List<string> styled = [];
            foreach (var (called, variant) in styles)
            {
                string beside = written!;
                styled.Add(Written(context, FontVariants.Make(made.Face, variant, style), Path.Combine(Path.GetDirectoryName(beside)!, $"{Path.GetFileNameWithoutExtension(beside)}-{called}{Path.GetExtension(beside)}"), files));
            }

            problems += made.Count(FontCompletionWay.LeftOut) + made.Ligatures.Count(l => l.Way == FontCompletionWay.LeftOut) > 0 ? 1 : 0;
            Say(context, name, face, made, sets, written, picture, seconds);
            foreach (string one in styled)
            {
                context.Write(Messages.T("  written: {0} ({1} bytes)", one, new FileInfo(one).Length.ToString("N0", CultureInfo.InvariantCulture)));
            }

            reports.Add(item: Report(relative, index, face, made, sets, written, picture, seconds));
        }

        var report = new JsonObject { ["characters"] = characters.Count, ["completer"] = completer.Name, ["fonts"] = reports };
        if (context.Option("--report") is { } file)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(file))!);
            File.WriteAllText(file, report.ToJsonString(Indented) + "\n", new UTF8Encoding(false));
            context.Write(Messages.T("report: {0}", file));
        }

        context.WriteJson(report);
        return problems == 0 ? ExitCodes.Ok : ExitCodes.Failed;
    }

    // The characters of --chars, --chars-file and --text together; every set's when none is given.
    private static SortedSet<int> Wanted(CommandContext context)
    {
        var characters = new SortedSet<int>();
        if (context.Options("--chars").Count > 0 || context.Options("--chars-file").Count > 0)
        {
            characters.UnionWith(CharacterOptions.Read(context).CodePoints);
        }

        try
        {
            foreach (string file in context.Options("--text"))
            {
                characters.UnionWith(CharacterSet.CodePointsOf(PackedFiles.ReadAllText(file)));
            }
        }
        catch (IOException e)
        {
            throw new UsageException(e.Message);
        }

        if (characters.Count > 0)
        {
            return characters;
        }

        return context.Option("--text") is { } empty ? throw new UsageException(Messages.T("{0} holds no character.", empty)) : [.. CharacterSets.Get("all").CodePoints];
    }

    // The styles of --styles, by the names their files end with, and how they are made.
    private static (List<(string Name, FontVariant Variant)> Styles, FontVariantSettings Settings) Styles(CommandContext context, bool written)
    {
        var settings = new FontVariantSettings();
        try
        {
            settings = settings with { Bolder = Factor("--bolder", settings.Bolder), Slant = Factor("--lean", settings.Slant) };
        }
        catch (ArgumentOutOfRangeException e)
        {
            throw new UsageException(e.Message);
        }

        if (context.Option("--styles") is not { } list)
        {
            return ([], settings);
        }

        if (!written)
        {
            throw new UsageException(Messages.T("--styles writes fonts: say where with --out."));
        }

        return ([.. list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(s => s.ToLowerInvariant()).Distinct().Select(s => (s, s switch
        {
            "bold" => FontVariant.Bold, "italic" => FontVariant.Italic, "bold-italic" => FontVariant.Bold | FontVariant.Italic,
            _ => throw new UsageException(Messages.T("--styles takes bold, italic and bold-italic, not '{0}'.", s)),
        }))], settings);

        double Factor(string option, double usual) => context.Option(option) is not { } said ? usual
            : double.TryParse(said, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) ? value : throw new UsageException(Messages.T("{0} takes a number, not '{1}'.", option, said));
    }

    // Where completed fonts go: one file, or a folder and the extension each gets; null for a report alone.
    private static (bool File, string Path, string Extension)? Output(CommandContext context, int fonts)
    {
        string? extension = null;
        if (context.Option("--writer") is { } writer)
        {
            extension = FontWriters.Get(writer).Extensions.First();
        }

        if (context.Option("--out") is not { } output)
        {
            return null;
        }

        bool file = FontWriters.Extensions.Contains(Path.GetExtension(output).ToLowerInvariant()) && !Directory.Exists(output);
        if (file && fonts > 1)
        {
            throw new UsageException(Messages.T("--out {0} is one file and there are {1} fonts: give a folder.", output, fonts));
        }

        if (!file && Path.HasExtension(output) && !Directory.Exists(output))
        {
            throw new UsageException(Messages.T("--out {0}: no font writer writes {1} (written: {2}); a folder has no extension.", output, Path.GetExtension(output), Extensions()));
        }

        return (file, output, extension ?? ".ttf");
    }

    private static string Written(CommandContext context, IFontFace face, string path, List<(string Root, string Path)> sources)
    {
        string whole = Path.GetFullPath(path);
        if (sources.Any(s => string.Equals(Path.GetFullPath(s.Path), whole, StringComparison.OrdinalIgnoreCase)))
        {
            throw new UsageException(Messages.T("{0} is the font being completed: write the completed one elsewhere.", path));
        }

        Directory.CreateDirectory(Path.GetDirectoryName(whole)!);
        var options = context.Option("--family") is { } family
            ? new FontWriteOptions { Names = new Dictionary<FontNameKind, string> { [FontNameKind.Family] = family } } : new FontWriteOptions();
        FontWriters.Save(face, path, options);
        return path;
    }

    private static FontProofOptions ProofOptions(CommandContext context)
    {
        var options = new FontProofOptions();
        options = options with { GlyphSize = context.IntOption("--proof-size", (int)options.GlyphSize), Columns = context.IntOption("--proof-columns", options.Columns) };
        if (context.Option("--proof-text") is { } file)
        {
            try
            {
                options = options with { Text = [.. PackedFiles.ReadLines(file).Select(l => l.Trim()).Where(l => l.Length > 0)] };
            }
            catch (IOException e)
            {
                throw new UsageException(e.Message);
            }
        }

        if (context.Option("--proof-text-sizes") is { } sizes)
        {
            options = options with
            {
                TextSizes = [.. sizes.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                    .Select(s => float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out float size) ? size : throw new UsageException(Messages.T("--proof-text-sizes takes numbers between commas, not '{0}'.", s)))],
            };
        }

        return options;
    }

    private static string Number(int value) => value.ToString("N0", CultureInfo.InvariantCulture);

    private static void Say(CommandContext context, string name, IFontFace face, FontCompletion made, List<CharacterSet> sets, string? written, string? picture, double seconds)
    {
        context.Write(Messages.T("{0}: {1} {2}, {3} glyphs and {4} added in {5} s", name, face.Family, face.Style, Number(face.GlyphCount), Number(made.Face.GlyphCount - face.GlyphCount),
            seconds.ToString("F2", CultureInfo.InvariantCulture)));
        var ways = made.Characters.ToDictionary(c => c.CodePoint, c => c.Way);
        IReadOnlyList<string> Row(string label, IReadOnlyList<int> characters)
        {
            var counts = new int[Ways.Length];
            foreach (int c in characters)
            {
                counts[(int)ways[c]]++;
            }

            return [label, Number(characters.Count), .. counts.Select(n => n == 0 ? "" : Number(n))];
        }

        var rows = sets.Select(s => Row(s.Name, s.CodePoints)).ToList();
        rows.Add(Row(Messages.T("everything wanted"), [.. ways.Keys]));
        context.Table([Messages.T("Set"), Messages.T("Characters"), Messages.T("There"), Messages.T("Found"), Messages.T("Blank"), Messages.T("Composed"), Messages.T("Taken"), Messages.T("Drawn"),
            Messages.T("Left out")], rows);
        if (context.Flag("--detail"))
        {
            context.Table([Messages.T("Character"), "", Messages.T("Way"), Messages.T("How")],
                made.Characters.Concat(made.Ligatures).Where(c => c.Way != FontCompletionWay.Present).Select(c => (IReadOnlyList<string>)[Codes(c.Text), Shown(c), WayName(c.Way), c.How]));
        }
        else
        {
            foreach (var left in made.Characters.Concat(made.Ligatures).Where(c => c.Way == FontCompletionWay.LeftOut).Take(12))
            {
                context.Write(Messages.T("  left out: {0} {1}: {2}", Codes(left.Text), Shown(left), left.How));
            }

            if (made.Count(FontCompletionWay.LeftOut) > 12)
            {
                context.Write(Messages.T("  and more left out: --detail lists them all"));
            }
        }

        if (!made.Layout.IsEmpty)
        {
            context.Write(Messages.T("  layout: {0} joining forms, {1} ligatures, {2} places for marks on letters, {3} for marks on marks", Number(made.Layout.Forms), Number(made.Layout.Ligatures),
                Number(made.Layout.BaseAnchors), Number(made.Layout.MarkAnchors)));
        }

        foreach (string note in made.Notes)
        {
            context.Write("  " + note);
        }

        if (written is not null)
        {
            context.Write(Messages.T("  written: {0} ({1} bytes)", written, new FileInfo(written).Length.ToString("N0", CultureInfo.InvariantCulture)));
        }

        if (picture is not null)
        {
            context.Write(Messages.T("  picture: {0}", picture));
        }
    }

    private static string WayName(FontCompletionWay way) => way switch
    {
        FontCompletionWay.Present => Messages.T("There"),
        FontCompletionWay.Found => Messages.T("Found"),
        FontCompletionWay.Blank => Messages.T("Blank"),
        FontCompletionWay.Composed => Messages.T("Composed"),
        FontCompletionWay.Taken => Messages.T("Taken"),
        FontCompletionWay.Drawn => Messages.T("Drawn"),
        _ => Messages.T("Left out"),
    };

    private static string Codes(string text) => string.Join(' ', text.EnumerateRunes().Select(r => string.Create(CultureInfo.InvariantCulture, $"U+{r.Value:X4}")));

    // The character itself where a console can show it alone (no mark, no control or format character).
    private static string Shown(CompletedCharacter character) =>
        Rune.GetUnicodeCategory(new Rune(character.CodePoint)) is UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark or UnicodeCategory.Format or UnicodeCategory.Control
            or UnicodeCategory.LineSeparator or UnicodeCategory.ParagraphSeparator ? "" : character.Text;

    private static JsonObject Report(string relative, int index, IFontFace face, FontCompletion made, List<CharacterSet> sets, string? written, string? picture, double seconds)
    {
        static string Key(FontCompletionWay way) => JsonNamingPolicy.CamelCase.ConvertName(way.ToString());
        static JsonObject Entry(CompletedCharacter c)
        {
            var entry = new JsonObject { ["code"] = Codes(c.Text), ["text"] = c.Text, ["way"] = Key(c.Way), ["glyph"] = c.Glyph };
            if (c.How.Length > 0)
            {
                entry["how"] = c.How;
            }

            if (c.Glyphs.Any(g => g.Form is not null))
            {
                entry["forms"] = new JsonArray([.. c.Glyphs.Select(g => (JsonNode)new JsonObject { ["form"] = g.Form, ["glyph"] = g.Glyph, ["way"] = Key(g.Way) })]);
            }

            return entry;
        }

        JsonObject Counts(IEnumerable<FontCompletionWay> ways)
        {
            var counts = new JsonObject();
            foreach (var group in ways.GroupBy(w => w).OrderBy(g => g.Key))
            {
                counts[Key(group.Key)] = group.Count();
            }

            return counts;
        }

        var way = made.Characters.ToDictionary(c => c.CodePoint, c => c.Way);
        return new JsonObject
        {
            ["font"] = relative,
            ["face"] = index,
            ["family"] = face.Family,
            ["style"] = face.Style,
            ["glyphs"] = face.GlyphCount,
            ["added"] = made.Face.GlyphCount - face.GlyphCount,
            ["ways"] = Counts(made.Characters.Select(c => c.Way)),
            ["sets"] = new JsonArray([.. sets.Select(s => (JsonNode)new JsonObject { ["name"] = s.Name, ["characters"] = s.CodePoints.Count, ["ways"] = Counts(s.CodePoints.Select(c => way[c])) })]),
            ["layout"] = new JsonObject
            {
                ["forms"] = made.Layout.Forms, ["ligatures"] = made.Layout.Ligatures, ["baseAnchors"] = made.Layout.BaseAnchors, ["markAnchors"] = made.Layout.MarkAnchors,
            },
            ["notes"] = new JsonArray([.. made.Notes.Select(n => (JsonNode)n)]),
            ["seconds"] = Math.Round(seconds, 3),
            ["written"] = written,
            ["proof"] = picture,
            ["characters"] = new JsonArray([.. made.Characters.Select(c => (JsonNode)Entry(c))]),
            ["ligatures"] = new JsonArray([.. made.Ligatures.Select(c => (JsonNode)Entry(c))]),
        };
    }

    // The completer's count, told from any thread, on the progress line.
    private sealed class Counted(ProgressLine line) : IProgress<int>
    {
        private int _most;

        public void Report(int value)
        {
            lock (line)
            {
                if (value > _most)
                {
                    _most = value;
                    line.Report(value);
                }
            }
        }
    }
}
