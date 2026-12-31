// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Imaging;

// Text set with fonts that lack some of its characters (FontCompleters.ForText and all that set text through it): laid out,
// written to a PDF and filled in its form fields. A letter a given font has comes first, one none has is made and said, and
// text that lacks nothing is what it was, with no completer asked.
internal abstract partial class Tests
{
    private const string Tick = "\u2713";                                      // SubsetFace has none, Source Sans has

    // A face without the characters of `hidden`.
    private static Faced Without(IFontFace face, string hidden) => new(face) { Hidden = hidden.EnumerateRunes().Select(r => r.Value).ToHashSet() };

    // What `run` does with the library's completer counted under the name it is given, and how often it was asked.
    private static int Counted(Action<string> run)
    {
        var counted = new CountedCompleter();
        FontCompleters.Register(counted);
        try
        {
            run(counted.Name);
            return counted.Times;
        }
        finally
        {
            FontCompleters.Unregister(counted.Name);
        }
    }

    internal static void FontsForText(Device device)
    {
        CpuOnly(device);
        var ticked = SubsetFace();
        var sans = HandFace("extension/source-sans-3.ttf");
        IFontFace plain = Without(sans, Tick + "ab");
        Check(ticked.Glyph(Tick[0]) == 0 && ticked.Glyph('a') > 0 && sans.Glyph(Tick[0]) > 0 && sans.Glyph(0x301) > 0, "what the fonts have");

        int asked = Counted(name =>
        {
            IFontFace[] fonts = [plain, sans];
            foreach (string text in (string[])["The parcel is on its way", "Done " + Tick + " and dusted\n\u200Fabc\u200D", "", "\uE000\uFFFD\uFE0F"])
            {
                var set = FontCompleters.ForText(fonts, text, name, "");
                Check(ReferenceEquals(set.Fonts, fonts) && set.Completed is null && set.Made.Count + set.Left.Count + set.Refused.Count == 0, $"'{text}' lacks nothing");
            }
        });
        Check(asked == 0, $"a completer was asked {asked} times for texts that lack nothing");

        TextFonts first = null!;
        asked = Counted(name =>
        {
            IFontFace[] fonts = [plain, ticked];
            first = FontCompleters.ForText(fonts, "cab " + Tick, name, "");
            Check(first.Fonts.Count == 3 && ReferenceEquals(first.Fonts[2], first.Completed) && first.Made.SequenceEqual([Tick[0]]) && first.Left.Count == 0, $"the tick alone is made: {string.Join(", ", first.Made.Select(Code))}");
            Check(first.Completed!.Glyph(Tick[0]) > 0 && first.Completed.Family == ticked.Family, $"in the font with the most of the text: {first.Completed.Family}");
            Check(ReferenceEquals(FontCompleters.ForText(fonts, Tick + " cab", name, "").Completed, first.Completed), "the same characters give the face made before");
            Check(FontCompleters.ForText(fonts, "red " + Tick, name, "").Completed!.Family == plain.Family, "of equals the first font is matched");
        });
        Check(asked == 2, $"a face is completed once for the same characters: {asked} times");

        // A page's text: what any of its lines lacks is made at once, and a line says what is its own.
        IFontFace bare = Without(sans, "0123456789" + Tick);
        const string Page = "Item 12\nItem 345 " + Tick;
        TextFonts one = FontCompleters.ForText([bare], "Item 12", whole: Page), two = FontCompleters.ForText([bare], "Item 345 " + Tick, whole: Page);
        Check(ReferenceEquals(one.Completed, two.Completed) && one.Made.SequenceEqual([(int)'1', '2']) && two.Made.SequenceEqual([(int)'3', '4', '5', Tick[0]]), $"the lines of a page share a face: {string.Join(", ", one.Made.Select(Code))}; {string.Join(", ", two.Made.Select(Code))}");

        // A mark is had by a font that has its letter too.
        IFontFace letters = Without(sans, "\u0301"), marks = Without(sans, "e");
        var accented = FontCompleters.ForText([letters, marks], "e\u0301");
        Check(accented.Made.SequenceEqual([0x301]) && accented.Completed!.Glyph('e') > 0 && accented.Completed.Glyph(0x301) > 0, $"a mark another font has without its letter: {string.Join(", ", accented.Made.Select(Code))}");

        // Off, a completer nobody registered, a character no way makes, and a font that may not be changed.
        IFontFace[] lone = [ticked];
        var off = FontCompleters.ForText(lone, Tick, settings: FontCompletionOptions.Off);
        Check(ReferenceEquals(off.Fonts, lone) && off.Left.SequenceEqual([Tick[0]]) && off.Refused.Count == 0, "off");
        var unknown = FontCompleters.ForText(lone, Tick, "nobody");
        Check(ReferenceEquals(unknown.Fonts, lone) && unknown.Left.Count == 1 && unknown.Refused.Single().Contains("nobody", StringComparison.Ordinal), "a completer nobody registered");
        var none = FontCompleters.ForText(lone, "\u4E00");
        Check(ReferenceEquals(none.Fonts, lone) && none.Left.SequenceEqual([0x4E00]) && none.Made.Count == 0, "a character no way makes");
        var closed = Restricted(ticked);
        var refused = FontCompleters.ForText([closed], "a" + Tick);
        Check(refused is { Unmatched: true, Left.Count: 0 } && refused.Made.SequenceEqual([Tick[0]]) && refused.Completed!.Family == "Idrak Plain" && ReferenceEquals(refused.Fonts[0], closed) && refused.Refused.Single().Contains("may not be changed", StringComparison.Ordinal),
            $"a restricted font keeps its letters, the lacking one is plain: {refused.Completed?.Family}; {string.Join("; ", refused.Refused)}");
        var heavy = FontCompleters.ForText([Restricted(FontFormats.Read(FontData("dejavu-sans-pair.ttc"))[1])], Tick);
        Check(heavy.Unmatched && heavy.Completed!.Style.Contains("Bold", StringComparison.Ordinal), $"as heavy as the font: {heavy.Completed?.Style}");
        var over = FontCompleters.ForText([Restricted(Without(sans, "\u0301"))], "cafe\u0301");
        Check(over.Unmatched && over.Made.SequenceEqual([0x301]) && over.Completed!.Glyph('e') > 0 && over.Completed.Glyph(0x301) > 0 && over.Completed.Glyph('c') == 0, "a mark comes with its letter, and no other");
        var next = FontCompleters.ForText([closed, plain], "a" + Tick);
        Check(next.Completed?.Family == plain.Family && !next.Unmatched && next.Left.Count == 0 && next.Refused.Count == 1, "the next font is completed before a plain letter, and why is said");
        ThrowsNaming<ArgumentException>(() => FontCompleters.ForText(lone, "a" + Tick, settings: "weight=3"), "a setting it does not take", "weight");

        // The same whoever asks first.
        var together = new TextFonts[24];
        IFontFace fresh = Without(sans, Tick + "0123456789");
        Parallel.For(0, together.Length, i => together[i] = FontCompleters.ForText([fresh], i % 2 == 0 ? "7" + Tick : "42"));
        Check(together.Select(t => t.Completed).Distinct(ReferenceEqualityComparer.Instance).Count() == 2, "asked by many at once, a face is made once");
    }

    internal static void TextLaidOutWhole(Device device)
    {
        CpuOnly(device);
        var whole = SubsetFace();
        var sans = HandFace("extension/source-sans-3.ttf");
        const string Lacking = "The parcel " + Tick + " is on its way to the new office, and the note with it.";
        static string Placed(TextBlock block) => string.Join('\n', block.Lines.Select(l => string.Join(' ', l.Glyphs.Select(g => string.Create(CultureInfo.InvariantCulture, $"{g.Font.Family}:{g.Glyph}@{g.X:R},{g.Y:R}*{g.Scale:R}")))));

        // Nothing lacking: glyph for glyph as with completion off, and no completer asked.
        string[] texts = ["The quick brown fox\tjumps over 12 lazy dogs; the team reviews the plan.", string.Join("\n", ArabicLetter.Body), "Notes \u0641\u064A 2026 \u03A9 caf\u00E9 e\u0301", ""];
        int asked = Counted(name =>
        {
            foreach (string text in texts)
            {
                var style = new TextStyle(whole, 21) { Fallbacks = [sans], FontCompleter = name };
                TextBlock made = TextLayout.Layout(text, style, 260), off = TextLayout.Layout(text, style with { FontCompletion = FontCompletionOptions.Off }, 260);
                Check(Placed(made) == Placed(off) && made.Made.Count == 0 && made.Refused.Count == 0, $"'{text}' is laid out as with completion off");
            }
        });
        Check(asked == 0, $"a completer was asked {asked} times for texts that lack nothing");

        // A letter of a font behind the first, in a run no font has whole: cut there, nothing made.
        IFontFace noTick = whole, noLetters = Without(sans, "w");
        asked = Counted(name =>
        {
            var line = TextLayout.Layout("we agree " + Tick + " now", new TextStyle(noTick, 20) { Fallbacks = [noLetters], FontCompleter = name }).Lines.Single();
            Check(line.Glyphs.All(g => g.Glyph != 0) && string.Concat(line.Glyphs.Select(g => ReferenceEquals(g.Font, noLetters) ? 'b' : ReferenceEquals(g.Font, noTick) ? 'a' : '?')) == "aaaaaaaaabbaaa",
                $"the tick, and the space after it, in the font that has it, every word whole: {string.Join(' ', line.Glyphs.Select(g => $"{g.Font.Family}:{g.Glyph}"))}");
        });
        Check(asked == 0, $"a letter a font has was made {asked} times");

        // One no font has: made like the run's font, the run whole in it, said once over its lines.
        IFontFace bare = whole;
        foreach (float width in (float[])[float.PositiveInfinity, 180])
        {
            var block = TextLayout.Layout(Lacking, new TextStyle(bare, 20), width);
            Check(block.Lines.SelectMany(l => l.Glyphs).All(g => g.Glyph != 0 && g.Font.Family == whole.Family) && block.Made.SequenceEqual([Tick[0]]), $"no box in {block.Lines.Count} lines; made {string.Join(", ", block.Made.Select(Code))}");
            var ink = block.Lines.SelectMany(l => l.Glyphs).Single(g => g.Glyph == g.Font.Glyph(Tick[0]) && g.Font.Glyph(Tick[0]) > 0);
            Check(ink.Font.Outline(ink.Glyph).Verbs.Length > 0, "the tick has a shape");
        }

        var boxed = TextLayout.Layout(Lacking, new TextStyle(bare, 20) { FontCompletion = FontCompletionOptions.Off });
        Check(boxed.Lines.SelectMany(l => l.Glyphs).Count(g => g.Glyph == 0) == 1 && boxed.Made.Count == 0, "off: the font's missing glyph");
        var closed = Restricted(whole);
        var kept = TextLayout.Layout(Lacking, new TextStyle(closed, 20));
        Check(kept.Refused.Count == 1 && kept.Made.SequenceEqual([Tick[0]]) && kept.Unmatched.SequenceEqual([Tick[0]]) && kept.Lines.SelectMany(l => l.Glyphs).All(g => g.Glyph != 0)
              && kept.Lines.SelectMany(l => l.Glyphs).Single(g => !ReferenceEquals(g.Font, closed) && g.Font.Glyph(' ') != g.Glyph).Font.Family == "Idrak Plain", $"a font that may not be changed keeps its letters, the tick is plain: {string.Join("; ", kept.Refused)}");
        Check(TextLayout.Layout(Lacking, new TextStyle(bare, 20)).Unmatched.Count == 0, "one that may be is matched");

        // Letters that join beside a made character keep joining.
        const string Word = "\u062A\u0642\u0631\u064A\u0631";
        var joined = TextLayout.Layout(Word + " " + Tick, new TextStyle(whole, 20)).Lines.Single();
        var alone = TextLayout.Layout(Word, new TextStyle(whole, 20)).Lines.Single();
        Check(joined.Glyphs.Select(g => g.Glyph).TakeLast(alone.Glyphs.Count).SequenceEqual(alone.Glyphs.Select(g => g.Glyph)) && joined.Glyphs.All(g => g.Glyph != 0), "a word beside it is joined as before");
    }

    internal static void TextWrittenWhole(Device device)
    {
        CpuOnly(device);
        var bare = SubsetFace();
        var closed = Restricted(bare);
        const string Said = "The order is packed " + Tick;

        // A page's text.
        byte[] Page(string text, string? completion) => PdfWrite(b =>
        {
            var page = b.AddPage(300, 60);
            foreach (var line in DocumentTextSetters.Get(DocumentTextSetters.Shaped).Set(text, new DocumentTextSetting([bare], 18) { FontCompletion = completion }))
            {
                foreach (var run in line.Runs)
                {
                    page.Glyphs(run.Face, run.Size, [.. run.Glyphs.ToArray().Select(g => g with { X = g.X + 20, Y = g.Y + 40 })], run.Text, DocumentTextMode.Fill, DocumentColour.Black);
                }
            }
        });
        byte[] bytes = Page(Said, null);
        using (var back = PdfEditOpen(bytes, "a made character"))
        {
            var read = back.ReadPage(0, DocumentParts.Text | DocumentParts.Glyphs);
            Check(read.Text.Trim() == Said, $"a page with a made character reads '{read.Text}'");
            var drawn = PdfFormsDraw(back, 0, 100);
            Check(drawn.Pixels.Any(p => p < 0.5f), "and is drawn");
            PdfFormsSaveDrawing("made-character-page", drawn);
        }

        Check(Page("The order is packed", null).AsSpan().SequenceEqual(Page("The order is packed", FontCompletionOptions.Off)), "a page that lacks nothing is the same file with completion off");

        // Fields filled: one plain and one of several lines, one rich, one added.
        byte[] source = File.ReadAllBytes(PdfEditSample("forms-empty").Path);
        DocumentWriteOptions With(IFontFace face, string? completion, string? completer = null) =>
            PdfWriteDefaults with { Forms = new DocumentFormOptions { Faces = [face], Fonts = null, FontCompleter = completer, FontCompletion = completion } };
        using var form = PdfEditOpen(source, "forms-empty");
        IReadOnlyList<DocumentIssue> issues = [];
        byte[] filled = PdfEditSave(form, e =>
        {
            Check(e.Issues.Count == 0, "nothing said before anything is made");
            e.SetField("name", Said);
            e.SetField("comments", "First line\nSecond line " + Tick);
            e.AddField(new DocumentField("extra", DocumentFieldKind.Text) { Value = "Checked " + Tick, Widgets = [new DocumentWidget(0, new DocumentBox(20, 20, 200, 24))] });
            issues = [.. e.Issues];
        }, DocumentSaveMode.Rewrite, With(bare, null));
        Check(issues.Count == 3 && issues.All(i => i.Kind == DocumentIssue.MadeCharacters && i.Count == 1 && i.Detail.Contains("U+2713", StringComparison.Ordinal)) && issues[0].Detail.Contains("'name'", StringComparison.Ordinal),
            $"the fields' issues: {string.Join(" | ", issues.Select(i => i.Detail))}");
        using (var back = PdfEditOpen(filled, "fields with a made character"))
        {
            var shown = back.ReadPage(0, DocumentParts.Annotations | DocumentParts.Glyphs).Annotations.Select(a => a.Appearance?.Text ?? "").ToList();
            Check(back.Fields.Single(f => f.Name == "name").Value == Said && shown.Contains(Said) && shown.Contains("First line\nSecond line " + Tick) && shown.Contains("Checked " + Tick), $"the fields show: {string.Join(" | ", shown)}");
            PdfFormsSaveDrawing("made-character-form", PdfFormsDraw(back, 0, 100));
        }

        using (var rich = PdfEditOpen(File.ReadAllBytes(PdfEditSample("forms-rich").Path), "forms-rich"))
        {
            byte[] styled = PdfEditSave(rich, e =>
            {
                e.SetRichText("note", [new DocumentFieldRun("Packed ") { Bold = true }, new DocumentFieldRun("and sent " + Tick) { Italic = true }]);
                Check(e.Issues.Count == 1, $"a rich text's issue: {string.Join(" | ", e.Issues.Select(i => i.Detail))}");
            }, DocumentSaveMode.Rewrite, With(bare, null));
            using var back = PdfEditOpen(styled, "a rich text with a made character");
            Check(back.ReadPage(0, DocumentParts.Annotations | DocumentParts.Glyphs).Annotations.Any(a => a.Appearance?.Text.Contains("and sent " + Tick, StringComparison.Ordinal) == true), "the rich text shows it");
        }

        // The builder says so too.
        IReadOnlyList<DocumentIssue> built = [];
        _ = PdfWrite(b =>
        {
            b.AddPage(300, 100);
            b.AddField(new DocumentField("status", DocumentFieldKind.Text) { Value = "Sent " + Tick, Widgets = [new DocumentWidget(0, new DocumentBox(20, 20, 200, 24))] });
            built = [.. b.Issues];
        }, With(bare, null));
        Check(built.Count == 1 && built[0].Detail.Contains("'status'", StringComparison.Ordinal), $"the builder's issues: {string.Join(" | ", built.Select(i => i.Detail))}");

        // Nothing lacking: the same bytes with completion off, and no completer asked.
        void Plain(IDocumentEditor e)
        {
            e.SetField("name", "\u062A\u0642\u0631\u064A\u0631 \u0627\u0644\u0641\u0631\u064A\u0642");
            e.SetField("comments", "\u041F\u0440\u0438\u0432\u0435\u0442\nQuarterly report");
            Check(e.Issues.Count == 0, "nothing made, nothing said");
        }

        int asked = Counted(name => Check(PdfEditSave(form, Plain, DocumentSaveMode.Rewrite, With(bare, null, name)).AsSpan().SequenceEqual(PdfEditSave(form, Plain, DocumentSaveMode.Rewrite, With(bare, FontCompletionOptions.Off))),
            "fields that lack nothing give the same file with completion off"));
        Check(asked == 0, $"a completer was asked {asked} times for fields that lack nothing");

        // Off: refused as before.
        using (var editor = DocumentWriters.Get("pdf").Edit(form, new MemoryStream(), With(bare, FontCompletionOptions.Off)))
        {
            ExpectRefusal<InvalidOperationException>(() => editor.SetField("name", Said), "U+2713", "completion off");
        }

        // A font that may not be changed keeps its letters, the lacking one is plain, and the reason is said.
        byte[] kept = PdfEditSave(form, e =>
        {
            e.SetField("name", Said);
            Check(e.Issues.Count == 1 && e.Issues[0].Detail.Contains("made without a font to match: U+2713", StringComparison.Ordinal) && e.Issues[0].Detail.Contains("may not be changed", StringComparison.Ordinal), $"a restricted font: {string.Join(" | ", e.Issues.Select(i => i.Detail))}");
        }, DocumentSaveMode.Rewrite, With(closed, null));
        using (var back = PdfEditOpen(kept, "a field in a restricted font and a plain letter"))
        {
            var shown = back.ReadPage(0, DocumentParts.Annotations | DocumentParts.Glyphs).Annotations;
            var runs = shown.FirstOrDefault(a => a.Appearance?.Text == Said)?.Appearance?.Runs ?? [];
            PdfFormsSaveDrawing("restricted-and-plain-form", PdfFormsDraw(back, 0, 100));
            Check(runs.Count > 0, $"it shows: {string.Join(" | ", shown.Select(a => a.Appearance?.Text))}");
            Check(runs.Select(r => r.Font?.Split('+')[^1]).Distinct().Count() == 2, $"two fonts: {string.Join(", ", runs.Select(r => $"{r.Text}: {r.Font}"))}");
        }

        // No font at all: filled in plain letters, joined where letters join, bold and leaning where a run asks.
        const string Arabic = "\u062A\u0642\u0631\u064A\u0631 \u0627\u0644\u0641\u0631\u064A\u0642";
        var none = PdfWriteDefaults with { Forms = new DocumentFormOptions { Fonts = null } };
        byte[] alone = PdfEditSave(form, e =>
        {
            e.SetField("name", Arabic);
            e.SetField("comments", "First line\nSecond line " + Tick);
            e.SetField("country", "Japan");
            Check(e.Issues.Count == 2 && e.Issues.All(i => i.Detail.Contains("made without a font to match", StringComparison.Ordinal)) && e.Issues[0].Count == Arabic.EnumerateRunes().Distinct().Count() - 1, $"fields with no font: {string.Join(" | ", e.Issues.Select(i => i.Detail))}");
        }, DocumentSaveMode.Rewrite, none);
        using (var back = PdfEditOpen(alone, "fields with no font"))
        {
            var shown = back.ReadPage(0, DocumentParts.Annotations | DocumentParts.Glyphs).Annotations.Select(a => a.Appearance?.Text ?? "").ToList();
            Check(back.Fields.Single(f => f.Name == "name").Value == Arabic && shown.Contains(Arabic) && shown.Contains("First line\nSecond line " + Tick), $"they show: {string.Join(" | ", shown)}");
            PdfFormsSaveDrawing("plain-letters-form", PdfFormsDraw(back, 0, 150));
        }

        using (var rich = PdfEditOpen(File.ReadAllBytes(PdfEditSample("forms-rich").Path), "forms-rich"))
        {
            byte[] styled = PdfEditSave(rich, e => e.SetRichText("note", [new DocumentFieldRun("bold " + Tick + " ") { Bold = true }, new DocumentFieldRun("leaning " + Tick + " ") { Italic = true }, new DocumentFieldRun(Arabic)]), DocumentSaveMode.Rewrite, none);
            using var back = PdfEditOpen(styled, "a rich text with no font");
            var note = back.ReadPage(0, DocumentParts.Annotations | DocumentParts.Glyphs).Annotations.FirstOrDefault(a => a.Appearance?.Text.Contains("leaning", StringComparison.Ordinal) == true)?.Appearance;
            var runs = note?.Runs ?? [];
            Check(note?.Text.Contains("bold " + Tick + " leaning " + Tick, StringComparison.Ordinal) == true, $"a space at a run's end stands before the next run: '{note?.Text}'");
            Check(runs.Select(r => r.Font?.Split('+')[^1]).Distinct().Count() == 3, $"three plain fonts: {string.Join(", ", runs.Select(r => $"{r.Text}: {r.Font}"))}");
            PdfFormsSaveDrawing("plain-letters-rich", PdfFormsDraw(back, 0, 150));
        }
    }
}
