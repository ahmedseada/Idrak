// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Imaging;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// <c>idrak data font-sheet -o SHEET.pdf|.png --chars SET,...</c>: the blank glyph sheet a person fills in by hand
/// (<see cref="GlyphSheet"/>), as a vector PDF or as page images; <c>idrak data font-from</c> makes a font of the filled one.
/// </summary>
internal sealed class DataFontSheetCommand : Command
{
    public override string Name => "data font-sheet";

    public override string Summary => "The blank sheet to write a font on by hand: a cell for each character, as a PDF or page images";

    public override string Usage => $$"""
        -o SHEET.pdf|.png --chars SET[*TIMES],... --fonts FONTS [options]

        Draws a sheet to fill in by hand: a grid of cells, each with a small label of what to write, faint guides (the
        darker line is the baseline; above it the small letters' height and the tall letters', below it the tails') and,
        for marks, the faint letter shape they are written on. The squares in the corners and the pattern between them say
        which page it is and what it asks for, so the filled pages are read in any order and any way up:
        idrak data font-from makes the font. The default page prints at full size on A4 and on Letter.

        Options:
          -o, --out FILE        the sheet: .pdf (one file, vectors and searchable labels) or an image (.png, ...; NAME-1,
                                NAME-2, ... when it has several pages)
          -c, --chars SET,...   the characters, between commas: sets (--list names them), U+XXXX and ranges
                                U+XXXX..U+YYYY, each written once or, with *TIMES after it, TIMES times (the copies become
                                the font's alternates); one after - is taken away ("latin-letters*2,latin-1,-currency")
              --chars-file F    a set of your own, again for more: JSON (name, groups of characters with their forms,
                                labels and carriers) or a plain text whose characters are asked for once each
              --times N         how many times each character is written, where --chars does not say (1)
              --fonts FONTS     the fonts the labels are printed in: a folder or a font file, again for more (the first
                                that has a label's characters draws it)
              --sheet SET       the sheet's settings, KEY=VALUE,...: page (a4, letter, a5 or WIDTHxHEIGHT in millimetres),
                                margin (12 mm), cell (18.6x21.1 mm), size (the size written at, mm; auto), label (the
                                label strip's height, mm; auto), x-height (0.5 of the size), ascender (0.75), descender
                                (0.3), guides (how dark, 0 to 0.6; 0.32), guide-width (0.18 mm), label-tone (0.6)
              --title TEXT      what the page's foot is headed with (Glyph sheet)
              --note TEXT       what the page's foot tells the writer
              --dpi N           page images' resolution (300)
              --font-map FILE   a font map (JSON) for a legacy font among FONTS, again for more
              --font-maps SET   legacy font settings, KEY=VALUE,... (as idrak data fonts --help lists them)
              --list            the character sets there are, and end

        Print it at 100 % (a page scaled to fit is still read), write with a dark pen, and scan at 300 dots per inch or
        photograph each page flat with its four corner squares in view.

        Examples:
          idrak data font-sheet -o sheet.pdf --chars latin-digits*3,latin-letters,punctuation --fonts fonts
          idrak data font-sheet -o arabic.pdf -c arabic-letters,arabic-marks,arabic-indic-digits --fonts fonts\Amiri
          idrak data font-sheet -o needed.png --chars-file letter.txt --fonts fonts --sheet cell=30x32,guides=0.2
          idrak data font-from scan-1.jpg scan-2.jpg --name "My Hand" -o my-hand.ttf
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } =
        ["--out", "--chars", "--chars-file", "--times", "--fonts", "--sheet", "--title", "--note", "--dpi", .. FontMapSettings.Options];

    public override IReadOnlyCollection<string> Flags { get; } = ["--list"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out", ["-c"] = "--chars" };

    protected override OutputKind Out => OutputKind.File;

    public override int Run(CommandContext context)
    {
        if (context.Flag("--list"))
        {
            CharacterOptions.List(context);
            return ExitCodes.Ok;
        }

        string output = context.Option("--out") ?? throw new UsageException("Give -o, --out FILE for the sheet (.pdf, or an image such as .png).");
        bool pdf = Path.GetExtension(output).Equals(".pdf", StringComparison.OrdinalIgnoreCase);
        if (!pdf && !ImageEncoders.Extensions.Contains(Path.GetExtension(output).ToLowerInvariant()))
        {
            throw new UsageException($"{output}: a sheet is written as .pdf or as an image ({string.Join(", ", ImageEncoders.Extensions)}).");
        }

        GlyphSheet sheet;
        var characters = CharacterOptions.Read(context, context.IntOption("--times", 1));
        try
        {
            var options = GlyphSheetOptions.Read(new Dictionary<string, string>(PageOptions.Split(context.Option("--sheet"))));
            options = context.Option("--title") is { } title ? options with { Title = title } : options;
            options = context.Option("--note") is { } note ? options with { Note = note } : options;
            sheet = new GlyphSheet(characters, options);
        }
        catch (Exception e) when (e is ArgumentException or InvalidDataException or IOException or UnauthorizedAccessException or NotRegisteredException)
        {
            throw new UsageException(e.Message);
        }

        using var fontMaps = FontMapSettings.Apply(context);
        var fonts = FontPages.Fonts(context.Options("--fonts"), "Give --fonts FONTS, a folder of fonts or a font file: the sheet's labels are printed in them");
        int dpi = context.IntOption("--dpi", 300);
        var unlabelled = sheet.Unlabelled(fonts);
        var labels = sheet.MadeLabels(fonts);
        var files = new List<string>();
        try
        {
            string folder = Path.GetDirectoryName(Path.GetFullPath(output))!;
            Directory.CreateDirectory(folder);
            using var line = new ProgressLine(context, $"drawing {Path.GetFileName(output)}", sheet.PageCount);
            if (pdf)
            {
                using var document = DocumentWriters.Create(output);
                document.Info = new DocumentInfo { Title = sheet.Options.Title };
                var (width, height) = sheet.PageSize;
                for (int page = 0; page < sheet.PageCount; page++)
                {
                    sheet.Write(document.AddPage(width, height), page, fonts);
                    line.Advance();
                }

                document.Finish();
                files.Add(output);
            }
            else
            {
                for (int page = 0; page < sheet.PageCount; page++)
                {
                    string file = sheet.PageCount == 1 ? output
                        : Path.Combine(folder, string.Create(CultureInfo.InvariantCulture, $"{Path.GetFileNameWithoutExtension(output)}-{page + 1}{Path.GetExtension(output)}"));
                    ImageEncoders.Save(file, sheet.Draw(page, fonts, dpi));
                    files.Add(file);
                    line.Advance();
                }
            }

            line.Finish();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            throw new UsageException($"{output}: {e.Message}");
        }

        var layout = sheet.Layout;
        context.Write(string.Create(CultureInfo.InvariantCulture,
            $"{sheet.Characters.Count:N0} cells ({sheet.Characters}) on {sheet.PageCount} page{(sheet.PageCount == 1 ? "" : "s")} of {layout.Columns} x {layout.Rows}: {string.Join(", ", files)}"));
        if (labels.Made.Count > 0)
        {
            context.Write(Messages.T("{0} characters no font has were made to look like the fonts: {1}", labels.Made.Count.ToString("N0", CultureInfo.InvariantCulture),
                string.Join(", ", labels.Made.Take(12).Select(c => $"U+{c:X4}")) + (labels.Made.Count > 12 ? ", …" : "")));
        }

        if (labels is { Unmatched: true, Made.Count: > 0 })
        {
            context.Write(Messages.T("{0} of them were made without a font to match, since the fonts may not be changed: {1}", labels.Made.Count.ToString("N0", CultureInfo.InvariantCulture), string.Join(", ", labels.Made.Select(c => $"U+{c:X4}"))));
        }

        foreach (string reason in labels.Refused)
        {
            context.Write(reason);
        }

        if (unlabelled.Count > 0)
        {
            context.Write(string.Create(CultureInfo.InvariantCulture,
                $"{unlabelled.Count} characters are labelled with their code points: none of the fonts has {string.Join(", ", unlabelled.Take(8).Select(i => i.Codes))}{(unlabelled.Count > 8 ? ", ..." : "")}"));
        }

        var blank = characters.Entries.Where(e => e.Copy == 0 && !GlyphSheet.IsWritten(e.Item)).Select(e => e.Item.Codes).Distinct(StringComparer.Ordinal).ToList();
        if (blank.Count > 0)
        {
            context.Write(string.Create(CultureInfo.InvariantCulture,
                $"{blank.Count} characters that leave no ink have no cell ({string.Join(", ", blank.Take(8))}{(blank.Count > 8 ? ", ..." : "")}): idrak data font-complete gives them to the font"));
        }

        if (sheet.Mark(0).Sets is null)
        {
            context.Write("The sheet asks for characters of your own: give idrak data font-from the same --chars and --chars-file to read it.");
        }

        context.WriteJson(new JsonObject
        {
            ["files"] = new JsonArray([.. files.Select(f => (JsonNode)f)]), ["pages"] = sheet.PageCount, ["cells"] = sheet.Characters.Count, ["characters"] = sheet.Characters.ToString(),
            ["columns"] = layout.Columns, ["rows"] = layout.Rows, ["unlabelled"] = new JsonArray([.. unlabelled.Select(i => (JsonNode)i.Codes)]), ["made"] = new JsonArray([.. labels.Made.Select(c => (JsonNode)$"U+{c:X4}")]), ["named"] = sheet.Mark(0).Sets is not null,
        });
        return ExitCodes.Ok;
    }
}
