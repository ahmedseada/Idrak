// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using System.Text.Json.Nodes;
using Idrak.Imaging;
using Idrak.Text;

// The completer behind its commands: data font-complete, what data fonts says a font lacks of each character set, and
// synthetic pages drawn with completed fonts.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] FontCompleteCliGroup =
    [
        ("font completer: idrak data font-complete completes a font and a folder of them: the file, the report, the proof picture, the table and the JSON; sets, a list, a text and donors; what it refuses and what its exit code says", FontCompleteCommand),
        ("font completer: idrak data fonts says what a font has and lacks of each character set (--sets), as text and as JSON; none is reported when off", FontSetsCommand),
        ("font completer: synthetic pages: with no completion the pages are byte for byte those they were; with one a font without digits sets the text's digits (the library's option and data synth --complete), its fonts completed once", SyntheticPagesCompleted),
    ];

    private static void FontCompleteCommand(Device device)
    {
        string folder = SyntheticFolder("font-complete");
        try
        {
            string font = Path.Combine(folder, "in", "source.ttf"), output = Path.Combine(folder, "out", "whole.ttf"), report = Path.Combine(folder, "report.json"), proof = Path.Combine(folder, "proof.png");
            Directory.CreateDirectory(Path.Combine(folder, "in"));
            File.Copy(FontData("extension/source-sans-3.ttf"), font);
            var (code, text, error) = SynthCli(["data", "font-complete", font, "--chars", "arabic,latin-digits,-U+0030", "-o", output, "--report", report, "--proof", proof, "--proof-size", "32", "--proof-text-sizes", "30"]);
            Check(code == 0 && text.Contains("arabic-letters", StringComparison.Ordinal) && text.Contains("written: ", StringComparison.Ordinal),
                $"exit {code}: {text} {error}");
            var whole = FontFormats.Read(output).Single();
            Check(CharacterSets.Get("arabic").LackedBy(whole).Count == 0 && whole.Family == FontFormats.Read(font).Single().Family, "the completed font has the set");
            var said = JsonNode.Parse(File.ReadAllText(report))!["fonts"]![0]!;
            Check((int)said["added"]! > 200 && said["characters"]!.AsArray().Any(c => (string)c!["code"]! == "U+0628" && c["forms"]!.AsArray().Count == 4 && ((string)c["how"]!).Length > 0)
                  && (int)said["layout"]!["forms"]! > 50 && said["ligatures"]!.AsArray().Count >= 4 && (int)said["ways"]!["drawn"]! > 0, $"the report: {said.ToJsonString()[..Math.Min(600, said.ToJsonString().Length)]}");
            var picture = ImageCodecs.Decode(proof);
            Check(picture.Width > 300 && picture.Height > 300, $"the proof is {picture.Width} by {picture.Height}");

            // A folder of fonts to a folder, characters from a list and a text, a donor, another family name; as JSON.
            File.Copy(FontData("dejavu-sans-subset.ttf"), Path.Combine(folder, "in", "dejavu.ttf"));
            string list = Path.Combine(folder, "list.txt"), letter = Path.Combine(folder, "letter.txt");
            File.WriteAllText(list, "\u2192 \u2713\n", new UTF8Encoding(false));
            File.WriteAllText(letter, "The report is ready \u2014 12\u00A0pages.\n\u0627\u0644\u062A\u0642\u0631\u064A\u0631 \u062C\u0627\u0647\u0632\n", new UTF8Encoding(false));
            var many = SynthCli(["data", "font-complete", Path.Combine(folder, "in"), "--chars-file", list, "--text", letter, "--from", FontData("dejavu-sans-cff.otf"), "-o", Path.Combine(folder, "both"),
                "--family", "Completed Test", "--proof", Path.Combine(folder, "proofs"), "-j"]);
            var fonts = JsonNode.Parse(many.Out)!["fonts"]!.AsArray();
            Check(many.Code == 0 && fonts.Count == 2 && File.Exists(Path.Combine(folder, "proofs", "dejavu.png")) && FontFormats.Read(Path.Combine(folder, "both", "source.ttf")).Single() is { Family: "Completed Test" } named
                  && named.Glyph(0x2713) > 0 && named.Glyph(0x642) > 0, $"exit {many.Code}: {many.Out} {many.Err}");
            var detail = SynthCli(["data", "font-complete", font, "--chars", "U+0628", "--detail"]);
            Check(detail.Code == 0 && detail.Out.Contains("U+0628", StringComparison.Ordinal), $"--detail: {detail.Out} {detail.Err}");
            var sets = SynthCli(["data", "font-complete", "--list"]);
            Check(sets.Code == 0 && CharacterSets.Names.All(n => sets.Out.Contains(n, StringComparison.Ordinal)), $"--list: {sets.Out}");
            Check(SynthCli(["data", "font-sheet", "--list"]).Out == sets.Out, "the sheet's command names the same sets");

            // A character no way makes: said, and the exit is 1.
            var left = SynthCli(["data", "font-complete", font, "--chars", "U+4E00"]);
            Check(left.Code == 1 && left.Out.Contains("U+4E00", StringComparison.Ordinal) && left.Out.Contains("no way to make it", StringComparison.Ordinal), $"left out: exit {left.Code}: {left.Out}");
            foreach (var (args, why) in new (string[], string)[]
            {
                ([], "Give the fonts"), ([Path.Combine(folder, "gone.ttf")], "gone.ttf"), ([font, "--chars", "no-such-set"], "no-such-set"), ([font, "--set", "weight=3"], "weight"),
                ([font, "--completer", "nobody"], "nobody"), ([font, "--from", Path.Combine(folder, "gone.ttf")], "gone.ttf"), ([font, "-o", font], "elsewhere"), ([font, "--chars-file", Path.Combine(folder, "gone.txt")], "gone.txt"),
                ([font, "-o", Path.Combine(folder, "x.zip")], ".zip"), ([Path.Combine(folder, "in"), "-o", output], "folder"), ([font, "--proof-text-sizes", "big"], "big"),
            })
            {
                var bad = SynthCli(["data", "font-complete", .. args]);
                Check(bad.Code == 2 && bad.Err.Contains(why, StringComparison.Ordinal), $"{string.Join(' ', args)}: exit {bad.Code}: {bad.Err}");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void FontSetsCommand(Device device)
    {
        string font = FontData("extension/source-sans-3.ttf");
        var text = SynthCli(["data", "fonts", font, "--language", "en"]);
        Check(text.Out.Contains("has whole: ", StringComparison.Ordinal) && text.Out.Contains("lacks all of: ", StringComparison.Ordinal) && text.Out.Contains("arabic-letters", StringComparison.Ordinal), text.Out + text.Err);
        var json = SynthCli(["data", "fonts", font, "--language", "en", "--sets", "latin-digits,arabic-marks", "-j"]);
        var sets = JsonNode.Parse(json.Out)!["fonts"]![0]!["sets"]!.AsArray();
        Check(sets.Count == 2 && sets[0]!["lacks"]!.AsArray().Count == 0 && sets[1]!["lacks"]!.AsArray().Count == 12 && (int)sets[1]!["characters"]! == 12, json.Out);
        var none = SynthCli(["data", "fonts", font, "--language", "en", "--sets", "none"]);
        Check(!none.Out.Contains("has whole", StringComparison.Ordinal) && SynthCli(["data", "fonts", font, "--sets", "no-such-set"]).Code == 2, none.Out);
    }

    // A font whose digits are hidden, as many old fonts lack them.
    private sealed class NoDigits(IFontFace face) : IFontFace
    {
        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => codePoint is >= '0' and <= '9' ? 0 : face.Glyph(codePoint);

        public int Advance(int glyph) => face.Advance(glyph);

        public GlyphOutline Outline(int glyph) => face.Outline(glyph);

        public ReadOnlyMemory<byte> Table(string tag) => tag is "cmap" or "post" ? default : face.Table(tag);
    }

    private static void SyntheticPagesCompleted(Device device)
    {
        var bare = new NoDigits(SubsetFace());
        var options = new SyntheticPageOptions { Style = new PageStyle { Fonts = [bare] }, Seed = 5 };
        const string Answer = """{"full_text_extract": "The weekly report has 12 pages and 34 tables."}""";
        var completing = options with { Completion = new FontCompletionOptions("latin-digits") };
        Check(completing == (options with { Completion = completing.Completion }) && completing.Completed().Style.Fonts[0] is var once && ReferenceEquals(completing.Completed().Style.Fonts[0], once)
              && once.Glyph('7') > bare.GlyphCount - 1 && ReferenceEquals(options.Completed(), options), "fonts are completed once for the options asked, and options without a completion are themselves");

        // A font that lacks nothing of what is asked draws the page it drew.
        var full = new SyntheticPageOptions { Style = new PageStyle { Fonts = [SubsetFace()] }, Seed = 5 };
        var before = SyntheticPages.Make(Answer, full);
        var after = SyntheticPages.Make(Answer, full with { Completion = new FontCompletionOptions("latin-digits") });
        Check(before.Image.Pixels.AsSpan().SequenceEqual(after.Image.Pixels) && before.Text == after.Text, "completing what a font has changes no page");
        Throws<Exception>(() => SyntheticPages.Make(Answer, options), "a font without digits draws no page with them");
        var page = SyntheticPages.Make(Answer, completing);
        Check(page.Text.Contains("34", StringComparison.Ordinal), $"a font without digits sets them completed: {page.Text}");

        string folder = SyntheticFolder("complete");
        try
        {
            string input = Path.Combine(folder, "input.jsonl"), fonts = Path.Combine(folder, "fonts");
            Directory.CreateDirectory(fonts);
            File.Copy(FontData("arabic/FS_Hand_Style.ttf"), Path.Combine(fonts, "hand.ttf"));
            string answer = SyntheticPages.Json(new JsonObject { ["full_text_extract"] = "\u0627\u0644\u062A\u0642\u0631\u064A\u0631 12 \u2713" });
            File.WriteAllText(input, SyntheticPages.Json(new JsonObject
            {
                ["conversations"] = new JsonArray(new JsonObject { ["from"] = "human", ["value"] = "<image>Read the page." }, new JsonObject { ["from"] = "gpt", ["value"] = answer }), ["id"] = "a",
            }) + "\n", new UTF8Encoding(false));
            string[] common = ["--fonts", fonts, "--page", "width=620,height=877,size=14..18", "--seed", "3", "--scan", "none", "-n", "1", "-j"];
            var without = SynthCli(["data", "synth", input, "-o", Path.Combine(folder, "a", "pages.jsonl"), .. common]);
            var with = SynthCli(["data", "synth", input, "-o", Path.Combine(folder, "b", "pages.jsonl"), "--complete", "check-marks", .. common]);
            Check(without.Code != 0 && with.Code == 0 && (int)JsonNode.Parse(with.Out)!["pages"]! == 1, $"a tick the font lacks: {without.Out} {without.Err}; {with.Out} {with.Err}");
            var alone = SynthCli(["data", "synth", input, "-o", Path.Combine(folder, "c", "pages.jsonl"), "--complete-set", "pen=1.2", .. common]);
            Check(alone.Code == 2 && alone.Err.Contains("--complete", StringComparison.Ordinal), $"settings with nothing to complete: exit {alone.Code}: {alone.Err}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }
}
