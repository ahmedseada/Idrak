// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Cli.Shared;
using Idrak.Imaging;
using Idrak.Text;
using Idrak.Text.Abstractions;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// <c>idrak data fonts DIR [--harfbuzz REFS.json]</c>: whether fonts can draw a language's pages: each font
/// read, the sample's characters it lacks, what it lacks of each named character set, its layout features for the script, and, given HarfBuzz's shaping of the same
/// lines (tools/fonts/harfbuzz_reference.py), whether idrak shapes every line as HarfBuzz does.
/// </summary>
internal sealed class DataFontsCommand : Command
{
    public override string Name => "data fonts";

    public override string Summary => "Check fonts for drawing pages: characters, layout features, and shaping against HarfBuzz";

    public override string Usage => $$"""
        FONTS... [--language CODE] [--script NAME] [--lines FILE] [--write-lines OUT] [--harfbuzz JSON]

        Reads every font file ({{FontMapSettings.FontFiles()}}: the registered font formats'; folders searched through)
        and says for each: whether it reads, which characters of the sample it has no glyph for (a page with one of them
        is left out), its layout features for the script, and for a joining script (Arabic) whether it has the joining
        forms (init, medi, fina), the lam-alef ligatures (rlig) and mark positioning (mark). A legacy font a font map
        makes usable is checked as mapped, and the map and its file are named. Then what each font lacks of each
        character set (idrak data font-complete gives a font what it lacks). With --harfbuzz, every line of the
        references is shaped here too and compared glyph for glyph (glyphs, clusters, advances, offsets).

        Options:
          -l, --language CODE   the sample's language: random text of it unless --lines (ar)
              --script SCRIPT   the script to check, ISO 15924 (Arab)
              --lines FILE      the sample: a text file, a line a shaping (blank lines and --- passed over)
              --write-lines F   write the sample's lines, for tools/fonts/harfbuzz_reference.py
              --harfbuzz FILE   HarfBuzz's shaping of the lines in the fonts (that tool's JSON)
              --sets SET,...    the characters reported, between commas (every set; none: no report of them): sets, U+XXXX
                                and ranges, as idrak data font-complete --chars takes them (--list there names the sets)
              --font-map FILE   a font map (JSON), again for more: tried before the library's maps
              --font-maps SET   legacy font settings, KEY=VALUE,...: builtin (on: the library's maps), sidecars (on:
                                FONT.map.json beside FONT.ttf), digits, marks (on: drawn into mapped fonts lacking them), letters (on: composed),
                                blank-marks (on: a mark without ink is drawn), slant (0.15), wobble (0.012), seed (7),
                                digit-pen, digit-height, digit-width, mark-size, mark-pen (font units; measured unless set),
                                mark-share (0.3), mark-pen-share (0.6), pairs, style2, words (the chances a page
                                joins letter pairs, writes their second style, writes whole-word ligatures; 0.5 each),
                                alternates (the chance a page picks a hand's alternates per glyph; 1),
                                cache (on: a legacy font converted to TrueType once and kept, IDRAK_FONT_CACHE; off;
                                or a folder)

        Comparing with HarfBuzz takes three steps (Python with pip install uharfbuzz for the second):
          idrak data fonts DIR --write-lines lines.txt
          python tools/fonts/harfbuzz_reference.py DIR lines.txt -o hb.json
          idrak data fonts DIR --harfbuzz hb.json

        Examples:
          idrak data fonts fonts
          idrak data fonts fonts\Amiri\Amiri-Regular.ttf --lines my-lines.txt
          idrak data fonts fonts -l en --script Latn
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } = ["--language", "--script", "--lines", "--write-lines", "--harfbuzz", "--sets", .. FontMapSettings.Options];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-l"] = "--language" };

    public override int Run(CommandContext context)
    {
        if (context.Positional.Count == 0)
        {
            throw new UsageException("Give the fonts: a folder or font files.");
        }

        string language = context.Option("--language") ?? "ar";
        string script = context.Option("--script") ?? "Arab";
        List<string> lines;
        try
        {
            lines = context.Option("--lines") is { } file
                ? [.. PackedFiles.ReadLines(file).Select(l => l.Trim()).Where(l => l.Length > 0 && l != "---")]
                : [.. RandomText.Documents(RandomTextSources.Get(language), new RandomTextOptions { Unit = RandomTextUnit.Lines, Count = 200, Diacritics = 0.3, LineWords = (3, 10) })];
        }
        catch (Exception e) when (e is IOException or NotSupportedException or ArgumentException)
        {
            throw new UsageException(e.Message);
        }

        if (lines.Count == 0)
        {
            throw new UsageException("The sample has no lines.");
        }

        if (context.Option("--write-lines") is { } written)
        {
            File.WriteAllText(written, string.Join("\n", lines) + "\n", new UTF8Encoding(false));
            context.Write(string.Create(CultureInfo.InvariantCulture, $"{lines.Count:N0} lines written to {written}"));
        }

        using var fontMaps = FontMapSettings.Apply(context);
        var sets = Sets(context);
        var references = context.Option("--harfbuzz") is { } hb ? Read(hb) : null;
        var needed = new SortedSet<int>(lines.SelectMany(l => l.EnumerateRunes()).Where(r => !Rune.IsWhiteSpace(r) && !Rune.IsControl(r)
            && Rune.GetUnicodeCategory(r) != UnicodeCategory.Format).Select(r => r.Value));
        bool joining = TextShapers.Get(script).Name == "arabic";

        var reports = new JsonArray();
        int problems = 0;
        var extensions = FontFormats.Extensions;                       // the registered formats' (a plug-in's .woff too)
        foreach (var (root, path) in context.Positional.SelectMany(target => Files(target, extensions)))
        {
            string relative = Path.GetRelativePath(root, path).Replace('\\', '/');
            IReadOnlyList<IFontFace> faces;
            try
            {
                faces = FontFormats.Read(path);
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException)
            {
                problems++;
                context.Write($"{relative}: not read: {e.Message}");
                reports.Add(item: new JsonObject { ["font"] = relative, ["error"] = e.Message });
                continue;
            }

            for (int index = 0; index < faces.Count; index++)
            {
                var face = faces[index];
                var missing = needed.Where(cp => face.Glyph(cp) == 0).ToList();
                var (substitution, positioning) = OpenTypeFeatures.Of(face, script, language);
                string[] forms = ["init", "medi", "fina"];   // isolated letters are the plain glyphs: isol is often absent
                var lacking = !joining ? [] : forms.Where(f => !substitution.Contains(f)).Concat(substitution.Contains("rlig") ? [] : ["rlig"])
                    .Concat(positioning.Contains("mark") ? [] : ["mark"]).ToList();
                var report = new JsonObject
                {
                    ["font"] = relative, ["face"] = index, ["family"] = face.Family, ["style"] = face.Style, ["glyphs"] = face.GlyphCount,
                    ["missing"] = new JsonArray([.. missing.Select(cp => (JsonNode)$"U+{cp:X4} {char.ConvertFromUtf32(cp)}")]),
                    ["substitution"] = new JsonArray([.. substitution.Select(t => (JsonNode)t)]),
                    ["positioning"] = new JsonArray([.. positioning.Select(t => (JsonNode)t)]),
                    ["lacking"] = new JsonArray([.. lacking.Select(t => (JsonNode)t)]),
                };
                var map = FontMaps.MappedBy(face);
                if (map is not null)
                {
                    report["mapped"] = new JsonObject { ["map"] = map.Name, ["file"] = map.Source };
                }

                string line = $"{relative}{(faces.Count > 1 ? $" #{index}" : "")}: {face.Family} {face.Style}, {face.GlyphCount:N0} glyphs";
                line += map is null ? "" : $"; mapped by {map.Name} ({map.Source})";
                line += missing.Count == 0 ? $"; has every character of the sample ({needed.Count})"
                    : $"; lacks {missing.Count} of {needed.Count} characters: {string.Join(" ", missing.Take(12).Select(cp => $"U+{cp:X4} {char.ConvertFromUtf32(cp)}"))}{(missing.Count > 12 ? " ..." : "")}";
                if (joining)
                {
                    line += lacking.Count == 0 ? "; joining forms, rlig and mark: all there" : $"; no {string.Join(", ", lacking)} for {script}";
                }

                if (references is not null)
                {
                    var (same, total, first) = Compare(face, relative, index, references);
                    report["harfbuzz"] = new JsonObject { ["identical"] = same, ["lines"] = total, ["first"] = first };
                    line += total == 0 ? "; no HarfBuzz references for it" : $"; HarfBuzz: {same} of {total} lines identical";
                    if (same < total)
                    {
                        problems++;
                        line += $"\n    first: {first}";
                    }
                }

                problems += missing.Count > 0 || lacking.Count > 0 ? 1 : 0;
                context.Write(line);
                Coverage(context, face, sets, report);
                reports.Add(item: report);
            }
        }

        if (reports.Count == 0)
        {
            throw new UsageException($"No font ({FontMapSettings.FontFiles()}) in {string.Join(", ", context.Positional)}.");
        }

        if (references is null && !context.Json)
        {
            context.Write("to compare with HarfBuzz: --write-lines lines.txt, python tools/fonts/harfbuzz_reference.py DIR lines.txt -o hb.json, then --harfbuzz hb.json");
        }

        context.WriteJson(new JsonObject { ["script"] = script, ["language"] = language, ["lines"] = lines.Count, ["characters"] = needed.Count, ["fonts"] = reports });
        return problems == 0 ? ExitCodes.Ok : ExitCodes.Failed;
    }

    // The character sets reported: those --sets names, or every one.
    private static List<CharacterSet> Sets(CommandContext context)
    {
        try
        {
            return context.Option("--sets") is not { } names ? [.. CharacterSets.Names.Select(n => CharacterSets.Get(n))]
                : names.Trim().Equals("none", StringComparison.OrdinalIgnoreCase) ? []
                : [.. CharacterList.Parse(names).Sets.Select(s => s.Set)];
        }
        catch (Exception e) when (e is NotRegisteredException or ArgumentException)
        {
            throw new UsageException(e.Message);
        }
    }

    // What a face lacks of each set: the sets it has whole, those it has none of, and how many characters of the others.
    private static void Coverage(CommandContext context, IFontFace face, List<CharacterSet> sets, JsonObject report)
    {
        if (sets.Count == 0)
        {
            return;
        }

        List<string> whole = [], none = [], partly = [];
        var described = new JsonArray();
        foreach (var set in sets)
        {
            var lacked = set.LackedBy(face);
            if (lacked.Count == 0)
            {
                whole.Add(set.Name);
            }
            else if (lacked.Count == set.CodePoints.Count)
            {
                none.Add(set.Name);
            }
            else
            {
                partly.Add(string.Create(CultureInfo.InvariantCulture, $"{set.Name} {lacked.Count} of {set.CodePoints.Count}"));
            }

            described.Add(item: new JsonObject
            {
                ["name"] = set.Name, ["characters"] = set.CodePoints.Count, ["lacks"] = new JsonArray([.. lacked.Select(cp => (JsonNode)$"U+{cp:X4}")]),
            });
        }

        report["sets"] = described;
        if (whole.Count > 0)
        {
            context.Write(Messages.T("    has whole: {0}", string.Join(", ", whole)));
        }

        if (partly.Count > 0)
        {
            context.Write(Messages.T("    lacks some: {0}", string.Join(", ", partly)));
        }

        if (none.Count > 0)
        {
            context.Write(Messages.T("    lacks all of: {0}", string.Join(", ", none)));
        }
    }

    // The font files a target names: the file itself, or every file under the folder whose extension a registered format lists.
    internal static IEnumerable<(string Root, string Path)> Files(string target, IReadOnlyCollection<string> extensions)
    {
        if (File.Exists(target))
        {
            return [(Path.GetDirectoryName(Path.GetFullPath(target))!, Path.GetFullPath(target))];
        }

        if (!Directory.Exists(target))
        {
            throw new UsageException($"{target} is neither a font file nor a folder.");
        }

        string root = Path.GetFullPath(target);
        return Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
            .Where(f => extensions.Contains(Path.GetExtension(f).ToLowerInvariant()))
            .Order(StringComparer.Ordinal).Select(f => (root, f));
    }

    private static JsonArray Read(string path)
    {
        try
        {
            return JsonNode.Parse(File.ReadAllBytes(path)) as JsonArray ?? throw new UsageException($"{path} is not a list of HarfBuzz references.");
        }
        catch (Exception e) when (e is IOException or System.Text.Json.JsonException)
        {
            throw new UsageException($"{path}: {e.Message}");
        }
    }

    // The references for this font (by its path under the folder, or its file name), each shaped here and compared.
    private static (int Same, int Total, string? First) Compare(IFontFace face, string relative, int index, JsonArray references)
    {
        int same = 0, total = 0;
        string? first = null;
        foreach (var reference in references)
        {
            string font = (string?)reference?["font"] ?? "";
            if ((font != relative && Path.GetFileName(font) != Path.GetFileName(relative)) || ((int?)reference!["face"] ?? 0) != index)
            {
                continue;
            }

            string text = (string)reference["text"]!;
            var run = new TextRun(0, text.Length, (string?)reference["script"] ?? "Arab", (string?)reference["direction"] != "ltr", (string?)reference["language"])
            {
                Clusters = (string?)reference["clusters"] == "characters" ? TextClusters.Characters : TextClusters.Graphemes,
            };
            var ours = TextShapers.Shape(face, text, run);
            var theirs = reference["glyphs"]!.AsArray().Select(g => new ShapedGlyph((int)g![0]!, (int)g[1]!, (int)g[2]!, (int)g[3]!, (int)g[4]!, (int)g[5]!)).ToArray();
            total++;
            if (ours.SequenceEqual(theirs))
            {
                same++;
                continue;
            }

            if (first is null)
            {
                int at = 0;
                while (at < Math.Min(ours.Length, theirs.Length) && ours[at] == theirs[at])
                {
                    at++;
                }

                static string Show(ShapedGlyph[] g, int at) => at < g.Length ? $"{g[at].Glyph}@{g[at].Cluster}+{g[at].XAdvance}({g[at].XOffset},{g[at].YOffset})" : "nothing";
                first = $"\"{text}\" at glyph {at}: idrak {Show(ours, at)}, HarfBuzz {Show(theirs, at)} ({ours.Length} and {theirs.Length} glyphs)";
            }
        }

        return (same, total, first);
    }
}
