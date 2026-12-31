// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Generation;
using Idrak.Text.Generation;

// Documents as a model's input (DocumentInput, DocumentInputModes, ChatDocuments): which pages and what of each is given,
// the limits and what is said of what they leave out, the order, the memory over many pages, and the pages measured against
// a model's context window. PDFs made here (a letter, a scan-like page, a report), and a document format of the test's own
// that counts what is read and drawn, so any registered format works and no work is done past a limit.
internal abstract partial class DesktopTests
{
    internal static readonly (string Name, Action<Device> Run)[] DocumentInputGroup =
    [
        ("document input: page ranges: 1-3,7, 5-, -3, last, in the order given; what is not pages, runs backwards or past the end refused saying so; formatted back", DocumentInputRanges),
        ("document input: a PDF's pages in reading order: auto gives the text of a text page, the picture of a scan and of a page whose characters stand for nothing, leaves a blank one out; text, images and both; each choice said, headings and parts, the report's lines and JSON", DocumentInputChoices),
        ("document input: a registered format of one's own is read like any other; a page that fails is left out alone; the text of pages ahead read in parallel comes in order; a mode registered by an app, and one over the library's that falls back", DocumentInputAnyFormat),
        ("document input: limits: pages, characters and pixels refused saying how many fit, or the rest left out and said; a page too large drawn smaller; nothing past a limit read or drawn", DocumentInputLimits),
        ("document input: encrypted (no, wrong and right password), damaged, no document at all, no pages, a page the document does not have: refused before a page is read", DocumentInputRefusals),
        ("document input: 200 pages drawn one after another hold no more than a page's picture at a time; the text of 200 pages in order", DocumentInputMemory),
        ("document input: ChatDocuments: pages measured against the context window (how many fit said, or the rest left out), documents of one message share the limits, a text model gets no pictures, a request's own window grown only when asked, max_seconds, cancelled", DocumentInputChat),
        ("document input: settings by name (every key set and read back, a request's lowers a limit and never raises it, no folder from outside), document parts as JSON without the password, base64 and data URLs", DocumentInputSettingsAndParts),
    ];

    // A document written to memory.
    private static byte[] DocumentBytes(Action<IDocumentBuilder> pages, DocumentEncryption? encryption = null)
    {
        var stream = new MemoryStream();
        using (var builder = DocumentWriters.Create(stream, "pdf"))
        {
            if (encryption is not null)
            {
                builder.Encrypt(encryption);
            }

            pages(builder);
            builder.Finish();
        }

        return stream.ToArray();
    }

    // A line of text on a page, at 12 points unless said; `standsFor` is what the text layer says of it.
    private static void DocumentText(IDocumentPageBuilder page, string line, float x, float y, float size = 12f, string? standsFor = null)
    {
        var face = SubsetFace();
        var glyphs = new List<DocumentGlyph>();
        float scale = size / face.Metrics.UnitsPerEm, at = x;
        foreach (char c in line)
        {
            int glyph = face.Glyph(c);
            Check(glyph != 0, $"the test font has '{c}'");
            glyphs.Add(new DocumentGlyph(glyph, at, y, face.Advance(glyph) * scale));
            at += face.Advance(glyph) * scale;
        }

        page.Glyphs(face, size, [.. glyphs], standsFor ?? line, DocumentTextMode.Fill, DocumentColour.Black);
    }

    // A page that is one picture, as a scanner leaves it: grey bars on paper.
    private static void DocumentScan(IDocumentPageBuilder page)
    {
        const int width = 120, height = 170;
        var pixels = new float[width * height];
        for (int i = 0; i < pixels.Length; i++)
        {
            pixels[i] = i / width % 10 < 4 && i % width is > 15 and < 105 ? 0.2f : 0.95f;
        }

        page.Image(new ImageData(pixels, 1, height, width), new DocumentBox(0, 0, page.Width, page.Height), DocumentImageEncoding.Auto);
    }

    // A letter, a scan, a page whose text stands for nothing, a blank page, and a page with a picture beside its text.
    private static byte[] MixedDocument() => DocumentBytes(builder =>
    {
        var letter = builder.AddPage(300, 400);
        DocumentText(letter, "The second line of the letter is here.", 30, 90);        // written first, read second
        DocumentText(letter, "The first line of the letter is here.", 30, 60);
        DocumentScan(builder.AddPage(300, 400));
        var broken = builder.AddPage(300, 400);
        for (int i = 0; i < 6; i++)
        {
            DocumentText(broken, "report page", 30, 60 + 20 * i, standsFor: new string((char)(0xE000 + i), 11));
        }

        builder.AddPage(300, 400);
        var both = builder.AddPage(300, 400);
        DocumentText(both, "The quarterly figures follow below, with a picture.", 20, 60, 9);
        both.Image(new ImageData([.. Enumerable.Repeat(0.5f, 100)], 1, 10, 10), new DocumentBox(50, 150, 60, 60), DocumentImageEncoding.Auto);
    });

    private static void DocumentInputRanges(Device device)
    {
        CpuOnly(device);
        static string Ranges(string? text, int pages) => string.Join(" ", DocumentPageRanges.Parse(text, pages).Select(r => $"{r.First}-{r.Last}"));

        foreach (var (text, expected) in new[] { ("1-3,7", "1-3 7-7"), (" 7 , 1 - 3 ,", "7-7 1-3"), ("5-", "5-9"), ("-3", "1-3"), ("last", "9-9"), ("8-last", "8-9"), ("4,4", "4-4 4-4"), ((string?)null, "1-9"), ("  ", "1-9") })
        {
            Check(Ranges(text, 9) == expected, $"'{text}' of 9 pages: {Ranges(text, 9)}, expected {expected}");
        }

        Check(Ranges(null, 0) == "" && DocumentPageRanges.Checked(" 2-4 ") == "2-4" && DocumentPageRanges.Checked("") is null, "no pages, and a text checked without a document");
        foreach (var (text, says) in new[]
        {
            ("two", "'two' does not name pages"), ("0", "does not name pages"), ("-", "does not name pages"), (",", "does not name pages"), ("1--3", "does not name pages"), ("+2", "does not name pages"), ("99999999999", "does not name pages"),
            ("3-1", "run backwards"), ("10", "The document has 9 pages: there is no page 10"), ("2-12", "there is no page 12"), ("12-", "there is no page 12"),
        })
        {
            ExpectRefusal<ArgumentException>(() => DocumentPageRanges.Parse(text, 9), says, $"pages '{text}'");
        }

        ExpectRefusal<ArgumentException>(() => DocumentPageRanges.Parse(string.Join(",", Enumerable.Repeat("1", 10_001)), 9), "more than 10,000 ranges", "a list of ranges without end");
        Check(DocumentPageRanges.Format([1, 2, 3, 7, 9, 10]) == "1-3, 7, 9-10" && DocumentPageRanges.Format([3, 1, 2]) == "3, 1-2" && DocumentPageRanges.Format([]) == "", "page numbers written as ranges");
    }

    private static void DocumentInputChoices(Device device)
    {
        CpuOnly(device);
        byte[] file = MixedDocument();
        using var input = DocumentInput.Open(file, "mixed.pdf", new DocumentInputOptions { Draw = new DocumentDrawOptions { Dpi = 72 } });
        Check(DocumentInput.IsDocument(file) && input.PageCount == 5 && input.SelectedCount == 5 && input.Document.Format == "pdf", "a document known by its bytes");

        var pages = input.Read().ToList();
        Check(pages.Select(p => (p.Text is not null, p.Picture is not null)).SequenceEqual([(true, false), (false, true), (false, true), (false, false), (true, false)]),
            $"auto: text, a scan's picture, a picture for text that stands for nothing, a blank page left out, text: {string.Join("; ", pages.Select(p => $"{p.Number}: text {p.Text?.Length}, picture {p.Picture?.Width}, {string.Join(", ", p.Notes)}"))}");
        string letter = pages[0].Text!;
        Check(letter.IndexOf("first line", StringComparison.Ordinal) is >= 0 and var first && first < letter.IndexOf("second line", StringComparison.Ordinal), $"the lines in reading order: {letter}");
        Check(pages[1].Notes.Any(n => n.Kind == DocumentInputPage.ChoiceNote && n.Detail.Contains("no text layer", StringComparison.Ordinal))
              && pages[2].Notes.Any(n => n.Kind == DocumentInputPage.ChoiceNote && n.Detail.Contains("cannot be trusted", StringComparison.Ordinal))
              && pages[3] is { LeftOut: true } && pages[3].Notes[0] is { Kind: DocumentInputPage.LeftOutNote, Detail: "a blank page" }
              && pages[4].Notes.Any(n => n.Detail.Contains("images are not in the text", StringComparison.Ordinal)), "each choice says why");
        Check(pages[1].Picture is { Width: 300, Height: 400 } && pages[1].Dpi == 72f && ImageCodecs.Decode(pages[1].Image!.Data.Span.ToArray()) is { Width: 300, Height: 400 } && ReferenceEquals(pages[1].Image, pages[1].Image),
            $"the picture at the resolution asked, encoded once: {pages[1].Picture?.Width} x {pages[1].Picture?.Height}");

        // The other modes, page by page.
        string Given(string mode, bool reads = true) => string.Join(" ", input.With(input.Options with { Mode = mode, ReadsPictures = reads }).Read()
            .Select(p => p.LeftOut ? "-" : (p.Text is null ? "" : "t") + (p.Picture is null ? "" : "p")));
        Check(Given("text") == "t - - - t" && Given("images") == "p p p p p" && Given("both") == "tp p p p tp" && Given("auto") == "t p p - t", $"text: {Given("text")}; images: {Given("images")}; both: {Given("both")}");
        Check(Given("auto", false) == "t - - - t" && Given("images", false) == "- - - - -" && Given("both", false) == "t - - - t", $"for a model that reads no pictures: {Given("auto", false)}; {Given("images", false)}; {Given("both", false)}");
        var unread = input.With(input.Options with { ReadsPictures = false }).Read().ElementAt(1);
        Check(unread.Notes[0].Detail.Contains("no text layer", StringComparison.Ordinal) && unread.Notes[0].Detail.EndsWith("the model reads no pictures", StringComparison.Ordinal), $"why a scan is left out: {unread.Notes[0].Detail}");

        // A message's parts: headings, the texts that follow each other joined, the pictures where they belong.
        var content = input.ReadAll();
        string Shape(DocumentInputContent c) => string.Join(" ", c.Parts.Select(p => p is ChatText ? "text" : p.Kind));
        Check(Shape(content) == "text image text image text", $"the parts: {Shape(content)}");
        Check(((ChatText)content.Parts[0]).Text.StartsWith("[mixed.pdf, page 1 of 5]\nThe first line", StringComparison.Ordinal) && ((ChatText)content.Parts[0]).Text.EndsWith("\n\n[mixed.pdf, page 2 of 5]\n", StringComparison.Ordinal)
              && ((ChatText)content.Parts[^1]).Text.StartsWith("[mixed.pdf, page 5 of 5]\n", StringComparison.Ordinal), $"the headings: {string.Join(" | ", content.Parts.OfType<ChatText>().Select(t => t.Text))}");
        var report = content.Report;
        Check(report.TextPages.SequenceEqual([1, 5]) && report.ImagePages.SequenceEqual([2, 3]) && report.LeftOut.SequenceEqual([4]) && report.Given == 4 && report.Pixels == 2 * 300 * 400
              && report.Characters == pages[0].Characters + pages[4].Characters, $"the report: {report}");
        Check(report.Summary() == $"mixed.pdf (5 pages): pages 1, 5 as text ({report.Characters} characters), pages 2-3 as pictures (0.2 million pixels), page 4 left out", report.Summary());
        Check(report.Lines().Any(l => l == "mixed.pdf: page 4: left out: a blank page"), string.Join("\n", report.Lines()));
        var json = report.ToJson();
        Check((string?)json["text_pages"] == "1, 5" && (string?)json["image_pages"] == "2-3" && (string?)json["left_out"] == "4" && (int)json["pages"]! == 5 && json["tokens"] is null
              && json["notes"]!.AsArray().Any(n => (string?)n!["pages"] == "4" && (string?)n["kind"] == "left-out"), $"the report as JSON: {json}");

        // The pages in the order given, one twice; one page's picture alone takes no heading, its text does; a heading of one's own, and none.
        var chosen = input.With(input.Options with { Pages = "5,1-2,5" }).Read().Select(p => p.Number).ToList();
        Check(chosen.SequenceEqual([5, 1, 2, 5]), $"5,1-2,5: {string.Join(" ", chosen)}");
        Check(Shape(input.With(input.Options with { Pages = "2" }).ReadAll()) == "image" && Shape(input.With(input.Options with { Pages = "2", Heading = "Page {page}" }).ReadAll()) == "text image", "one picture alone is the picture");
        string Text(DocumentInputOptions options) => ((ChatText)input.With(options with { Pages = "1" }).ReadAll().Parts[0]).Text;
        Check(Text(input.Options).StartsWith("[mixed.pdf, page 1 of 5]\n", StringComparison.Ordinal) && Text(input.Options with { Heading = "{label}/{pages} {name}" }).StartsWith("1/5 mixed.pdf\nThe first", StringComparison.Ordinal)
              && Text(input.Options with { Heading = "none" }).StartsWith("The first", StringComparison.Ordinal) && Text(input.Options with { Heading = "" }).StartsWith("The first", StringComparison.Ordinal), "headings");
        ExpectRefusal<DocumentInputException>(() => input.With(input.Options with { Pages = "4" }).ReadAll(), "nothing of page 4 can be given to the model: a blank page", "a blank page alone");

        // Few letters over a scan (a page number a scanner stamps): the picture, unless the text asked for is that short.
        byte[] stamped = DocumentBytes(builder =>
        {
            var page = builder.AddPage(300, 400);
            DocumentScan(page);
            DocumentText(page, "page 7", 250, 380, 8);
        });
        using var scan = DocumentInput.Open(stamped, "scan.pdf", new DocumentInputOptions { Draw = new DocumentDrawOptions { Dpi = 36 } });
        Check(scan.Read().Single() is { Text: null, Picture: not null } && scan.With(scan.Options with { MinCharacters = 3 }).Read().Single() is { Text: "page 7", Picture: null }
              && scan.With(scan.Options with { ReadsPictures = false }).Read().Single() is { Text: "page 7" }, "a stamped number over a scan is not the page's text");
    }

    // A format of the test's own: a header, then a line a page; it counts what is read and drawn and what is open.
    private sealed class CountedDocumentFormat : IDocumentFormat
    {
        public const string Header = "COUNTED-DOCUMENT\n";

        public int Read, Drawn, Opened, Closed, Together, Widest;
        public float Dpi;
        public Func<int, DocumentParts, DocumentPage>? Page;

        public string Name => "counted";

        public IReadOnlyCollection<string> Extensions => [".counted"];

        public IReadOnlyCollection<string> MediaTypes => ["application/x-counted"];

        public bool Accepts(ReadOnlySpan<byte> header) => header.StartsWith("COUNTED-DOCUMENT\n"u8);

        public IDocument Open(Stream stream, string name, DocumentOptions options)
        {
            using var reader = new StreamReader(stream, leaveOpen: true);
            string[] lines = reader.ReadToEnd().Split('\n')[1..];
            Interlocked.Increment(ref Opened);
            return new Document(this, lines is [""] ? [] : lines);
        }

        public static byte[] Bytes(params string[] pages) => Encoding.UTF8.GetBytes(Header + string.Join("\n", pages));

        private sealed class Document(CountedDocumentFormat format, string[] pages) : IDocument
        {
            public string Format => "counted";

            public DocumentInfo Info => DocumentInfo.Empty;

            public int PageCount => pages.Length;

            public IReadOnlyList<DocumentAttachment> Attachments => [];

            public IReadOnlyList<DocumentField> Fields => [];

            public IReadOnlyList<DocumentOutline> Outline => [];

            public IReadOnlyList<DocumentSignature> Signatures => [];

            public string? PageLabel(int index) => index == 0 ? "i" : null;

            public DocumentPage ReadPage(int index, DocumentParts parts)
            {
                Interlocked.Increment(ref format.Read);
                int together = Interlocked.Increment(ref format.Together);
                try
                {
                    int widest;
                    while (together > (widest = Volatile.Read(ref format.Widest)) && Interlocked.CompareExchange(ref format.Widest, together, widest) != widest)
                    {
                    }

                    return format.Page?.Invoke(index, parts) ?? new DocumentPage(index, 100, 200) { Text = pages[index] };
                }
                finally
                {
                    Interlocked.Decrement(ref format.Together);
                }
            }

            public DocumentDrawing DrawPage(int index, DocumentDrawOptions options)
            {
                Interlocked.Increment(ref format.Drawn);
                format.Dpi = options.Dpi;
                return new DocumentDrawing(new ImageData([0.5f, 0.5f], 1, 2, 1), []);
            }

            public void Dispose() => Interlocked.Increment(ref format.Closed);
        }
    }

    private static void WithCountedDocuments(Action<CountedDocumentFormat> run)
    {
        var format = new CountedDocumentFormat();
        DocumentFormats.Register(format);
        try
        {
            run(format);
        }
        finally
        {
            DocumentFormats.Unregister(format.Name);
        }

        Check(format.Opened == format.Closed, $"{format.Opened} documents opened, {format.Closed} closed");
    }

    private sealed class SecondWordMode(string name, bool fails = false) : IDocumentInputMode
    {
        public string Name => name;

        public string Summary => "a test's mode: the picture of every page of more than a word";

        public DocumentParts Parts => DocumentParts.Text;

        public DocumentInputChoice Choose(DocumentPageContent content, DocumentInputOptions options) =>
            fails ? throw new InvalidOperationException("This mode fails, on purpose.") : new DocumentInputChoice(Text: content.Letters <= 5, Picture: content.Letters > 5, content.Letters > 5 ? "a long page" : null);
    }

    private static void DocumentInputAnyFormat(Device device)
    {
        CpuOnly(device);
        WithCountedDocuments(format =>
        {
            string[] lines = [.. Enumerable.Range(1, 64).Select(i => $"The words of page {i}.")];
            format.Page = (index, _) =>
            {
                Thread.Sleep((index * 7 + 3) % 5);                             // the pages read at once end in no order
                return index == 40 ? throw new InvalidDataException("page 41: its stream is cut") : new DocumentPage(index, 100, 200) { Text = lines[index] };
            };
            using var input = DocumentInput.Open(CountedDocumentFormat.Bytes(lines), "notes.counted");
            var pages = input.Read().ToList();
            Check(pages.Count == 64 && pages.Select((p, i) => (p, i)).All(p => p.p.Index == p.i && (p.i == 40 ? p.p.LeftOut : p.p.Text == lines[p.i])), "64 pages in order, the damaged one alone left out");
            Check(pages[40].Notes.Single() is { Kind: DocumentInputPage.LeftOutNote, Detail: "it cannot be read: its stream is cut" }, $"why page 41 is left out: {string.Join("; ", pages[40].Notes)}");
            Check(format.Read == 64 && format.Drawn == 0 && (format.Widest > 1 || ComputeResources.ParallelOptions.MaxDegreeOfParallelism == 1 || Environment.ProcessorCount == 1), $"each page read once ({format.Read}), several at a time ({format.Widest}), none drawn");

            // The first page is there before the others are read: what a caller that stops early pays.
            format.Read = 0;
            Check(input.Read().First().Number == 1 && format.Read == 1, $"the first page alone read for the first page: {format.Read}");

            DocumentInputModes.Register(new SecondWordMode("test-long"));
            DocumentInputModes.Register(new SecondWordMode(DocumentInputModes.Text, fails: true));
            try
            {
                Check(DocumentInputModes.Names.Contains("test-long") && DocumentInputModes.Origin("test-long") != Overrides.Library && DocumentInputModes.Describe().Contains("test-long: a test's mode", StringComparison.Ordinal), "an app's mode is listed");
                using var words = DocumentInput.Open(CountedDocumentFormat.Bytes("short", "a longer page"), "words.counted", new DocumentInputOptions { Mode = "TEST-LONG" });
                format.Page = null;
                var chosen = words.Read().ToList();
                Check(chosen[0].Text == "short" && chosen[1] is { Text: null, Picture: not null, Label: null } && chosen[0].Label == "i" && chosen[1].Notes[0].Detail == "a long page: its picture is given", "an app's mode decides");
                using var failing = DocumentInput.Open(CountedDocumentFormat.Bytes("short"), "words.counted", new DocumentInputOptions { Mode = "text" });
                ExpectRefusal<Exception>(() => failing.ReadAll(), "on purpose", "an app's mode over the library's throws unless told otherwise");
                DocumentInputModes.SetPolicy("text", SlotPolicy.FallBack);
                Check(failing.ReadAll().Report.TextPages.SequenceEqual([1]), "under FallBack the library's mode decides");
            }
            finally
            {
                DocumentInputModes.Unregister("test-long");
                DocumentInputModes.Unregister(DocumentInputModes.Text);
            }

            ExpectRefusal<NotRegisteredException>(() => DocumentInput.Open(CountedDocumentFormat.Bytes("x"), "x.counted", new DocumentInputOptions { Mode = "test-long" }).Dispose(), "DocumentInputModes.Register", "a mode no one registered");
        });
    }

    private static void DocumentInputLimits(Device device)
    {
        CpuOnly(device);
        WithCountedDocuments(format =>
        {
            string[] lines = [.. Enumerable.Range(1, 20).Select(i => $"Page {i:D2}: ten more.")];       // 18 characters each
            byte[] file = CountedDocumentFormat.Bytes(lines);
            var leave = new DocumentInputOptions { OverLimit = DocumentOverLimit.LeaveOut };
            DocumentInputException Refused(DocumentInputOptions options, out int given)
            {
                using var input = DocumentInput.Open(file, "long.counted", options);
                int count = 0;
                try
                {
                    foreach (var page in input.Read())
                    {
                        count++;
                    }
                }
                catch (DocumentInputException e)
                {
                    given = count;
                    return e;
                }

                throw new Exception($"no limit was passed: {options}");
            }

            // Pages: refused before one is read.
            var tooMany = Refused(new DocumentInputOptions { MaxPages = 5 }, out int read);
            Check(tooMany is { Reason: DocumentInputException.OverLimit, Fitting: 5 } && read == 0 && format.Read == 0 && tooMany.Message.Contains("20 pages were asked for and at most 5 are given (max_pages): choose fewer, such as pages 1-5.", StringComparison.Ordinal), tooMany.Message);
            using (var input = DocumentInput.Open(file, "long.counted", leave with { MaxPages = 5, Pages = "11-20" }))
            {
                var pages = input.Read().ToList();
                Check(pages.Count == 10 && pages.Take(5).All(p => p.Text is not null) && pages.Skip(5).All(p => p.LeftOut && p.Notes[0].Detail == "past the limit of 5 pages (max_pages)") && format.Read == 5, $"five given, five left out unread ({format.Read} read)");
                Check(input.ReadAll().Report.Lines().Last() == "long.counted: pages 16-20: left out: past the limit of 5 pages (max_pages)", string.Join("\n", input.ReadAll().Report.Lines()));
            }

            // Characters: the last page that fits whole is the last given.
            var tooLong = Refused(new DocumentInputOptions { MaxCharacters = 60 }, out read);
            Check(tooLong is { Reason: DocumentInputException.OverLimit, Fitting: 3 } && read == 3 && tooLong.Message.Contains("page 4 passes the limit of 60 characters (max_characters); 3 of the pages before it fit", StringComparison.Ordinal), tooLong.Message);
            using (var input = DocumentInput.Open(file, "long.counted", leave with { MaxCharacters = 60 }))
            {
                var report = input.ReadAll().Report;
                Check(report.TextPages.SequenceEqual([1, 2, 3]) && report.LeftOut.Count == 17 && report.Characters == 54 && report.Notes.Count == 1, $"{report}");
            }

            // Pixels: known from the page's size, so nothing past the limit is drawn (100 x 200 points at 72 a point: 20,000 pixels).
            format.Drawn = 0;
            var pictures = new DocumentInputOptions { Mode = DocumentInputModes.Images, Draw = new DocumentDrawOptions { Dpi = 72 } };
            var tooWide = Refused(pictures with { MaxTotalPixels = 50_000 }, out read);
            Check(tooWide.Fitting == 2 && read == 2 && format.Drawn == 2 && tooWide.Message.Contains("max_total_pixels", StringComparison.Ordinal), $"{tooWide.Message} ({format.Drawn} drawn)");

            // One page too large: a lower resolution, said; its longest side in place of a resolution.
            using (var input = DocumentInput.Open(file, "long.counted", pictures with { Pages = "1", MaxPagePixels = 5000 }))
            {
                var page = input.Read().Single();
                Check(page.Dpi is > 35f and <= 36.1f && format.Dpi == page.Dpi && page.Notes.Single() is { Kind: DocumentInputPage.LimitedNote } note && note.Detail.Contains("instead of 72, to stay within 5,000 pixels a page (max_page_pixels)", StringComparison.Ordinal),
                    $"{page.Dpi} dots per inch: {string.Join("; ", page.Notes)}");
                Check(input.With(input.Options with { LongestSide = 50 }).Read().Single() is { Dpi: 18f, Notes.Count: 0 }, "a longest side of 50 pixels on 200 points");
            }

            // A page as large as the format allows, at the library's own limit: a size within it, before any pixel is made.
            format.Page = (index, _) => new DocumentPage(index, 14_400, 14_400);
            using (var input = DocumentInput.Open(file, "huge.counted", pictures with { Pages = "1", Draw = new DocumentDrawOptions { Dpi = 600 } }))
            {
                var page = input.Read().Single();
                var (width, height) = DocumentPageDrawers.PixelSize(new DocumentPage(0, page.Width, page.Height), input.Options.Draw with { Dpi = page.Dpi });
                Check((long)width * height is <= DocumentInputOptions.DefaultMaxPagePixels and > DocumentInputOptions.DefaultMaxPagePixels * 9 / 10, $"a page of 200 inches drawn {width} x {height}");
            }

            format.Page = (index, _) => new DocumentPage(index, 0, 0);
            using (var input = DocumentInput.Open(file, "flat.counted", pictures with { Pages = "1" }))
            {
                Check(input.Read().Single().Notes[0].Detail == "a page without a size", "a page without a size is left out");
            }
        });

        // The same limits on a real page drawn: the picture is no larger than allowed.
        using var large = DocumentInput.Open(DocumentBytes(b => DocumentScan(b.AddPage(5000, 7000))), "poster.pdf", new DocumentInputOptions { MaxPagePixels = 200_000 });
        var poster = large.Read().Single();
        Check(poster.Picture is { } drawn && drawn.Width * drawn.Height is > 180_000 and <= 200_000 && poster.Notes.Any(n => n.Kind == DocumentInputPage.LimitedNote), $"a poster drawn {poster.Picture?.Width} x {poster.Picture?.Height}");
    }

    private static void DocumentInputRefusals(Device device)
    {
        CpuOnly(device);
        byte[] file = DocumentBytes(b => DocumentText(b.AddPage(300, 400), "The report closed.", 30, 60), new DocumentEncryption { UserPassword = "open sesame", OwnerPassword = "owner" });
        ExpectRefusal<InvalidDataException>(() => DocumentInput.Open(file, "locked.pdf").Dispose(), "DocumentOptions.Password", "an encrypted document without its password");
        ExpectRefusal<InvalidDataException>(() => DocumentInput.Open(file, "locked.pdf", new DocumentInputOptions { Document = new DocumentOptions { Password = "wrong" } }).Dispose(), "locked.pdf", "a wrong password");
        using (var open = DocumentInput.Open(file, "locked.pdf", new DocumentInputOptions { Document = new DocumentOptions { Password = "open sesame" } }))
        {
            Check(open.Read().Single().Text!.Contains("The report closed", StringComparison.Ordinal), "the right password opens it");
        }

        byte[] whole = MixedDocument();
        ExpectRefusal<InvalidDataException>(() => DocumentInput.Open(whole.AsMemory(0, 40), "cut.pdf").Dispose(), "cut.pdf", "a document cut at its start");
        ExpectRefusal<InvalidDataException>(() => DocumentInput.Open("just some words"u8.ToArray(), "notes.pdf").Dispose(), "notes.pdf", "a file that is no document");
        ExpectRefusal<FileNotFoundException>(() => DocumentInput.Open(Path.Combine(Path.GetTempPath(), "idrak-no-such-document.pdf")).Dispose(), "Document file not found", "a missing file");
        ExpectRefusal<ArgumentException>(() => DocumentInput.Open(whole, "mixed.pdf", new DocumentInputOptions { Pages = "4-6" }).Dispose(), "mixed.pdf: The document has 5 pages: there is no page 6", "pages it does not have");
        Check(!DocumentInput.IsDocumentFile(Path.Combine(Path.GetTempPath(), "idrak-no-such-document.pdf")) && !DocumentInput.IsDocument([]), "what is not there is no document");
        WithCountedDocuments(_ =>
        {
            using var empty = DocumentInput.Open(CountedDocumentFormat.Bytes(), "empty.counted");
            Check(empty.PageCount == 0 && !empty.Read().Any(), "a document without pages");
            ExpectRefusal<DocumentInputException>(() => empty.ReadAll(), "empty.counted: the document has no pages", "nothing to give");
        });
    }

    private static void DocumentInputMemory(Device device)
    {
        CpuOnly(device);
        byte[] file = DocumentBytes(builder =>
        {
            for (int i = 0; i < 200; i++)
            {
                DocumentText(builder.AddPage(595, 842), $"The report has page {i + 1} here.", 60, 80);
            }
        });
        using var input = DocumentInput.Open(file, "report.pdf", new DocumentInputOptions { Mode = DocumentInputModes.Images, Draw = new DocumentDrawOptions { Dpi = 72 } });
        input.With(input.Options with { Pages = "1-3" }).Read().Count();                                  // what is made once: tables, the font
        long before = GC.GetTotalMemory(forceFullCollection: true), most = 0, picture = 0;
        var drawn = new List<WeakReference>();
        int alive = 0;
        int pages = DrawnPages(input, page =>
        {
            picture = (long)page.Channels * page.Width * page.Height * sizeof(float);
            drawn.Add(new WeakReference(page));
        }, () =>
        {
            most = Math.Max(most, GC.GetTotalMemory(forceFullCollection: true) - before);
            alive = Math.Max(alive, drawn.Count(d => d.IsAlive));
        });
        // Every tenth page is weighed while it is held: the pictures of the pages before it are gone, and what is held (one
        // picture, and the drawer's pooled buffers, a few a worker) is far from the 200 pictures.
        Check(pages == 200 && picture > 1_000_000 && alive == 1 && most < 20 * picture, $"200 pages of {picture:N0} bytes a picture: at most {most:N0} bytes held, {alive} pictures alive");
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    200 pages drawn: {most:N0} bytes held at most, a page's picture {picture:N0}"));

        var content = input.With(input.Options with { Mode = DocumentInputModes.Text }).ReadAll();
        string text = ((ChatText)content.Parts.Single()).Text;
        int at = -1;
        for (int i = 1; i <= 200; i++)
        {
            int next = text.IndexOf($"The report has page {i} here.", StringComparison.Ordinal);
            Check(next > at, $"page {i}'s text follows page {i - 1}'s");
            at = next;
        }

        Check(content.Report.TextPages.Count == 200 && content.Report.Summary().StartsWith("report.pdf (200 pages): pages 1-200 as text", StringComparison.Ordinal), content.Report.Summary());
    }

    [MethodImpl(MethodImplOptions.NoInlining)]                                                             // nothing of a page stays on the caller's stack
    private static int DrawnPages(DocumentInput input, Action<ImageData> picture, Action weigh)
    {
        int pages = 0;
        foreach (var page in input.Read())
        {
            picture(page.Picture!);
            if (++pages % 10 == 0)
            {
                weigh();
            }

            GC.KeepAlive(page);
        }

        return pages;
    }

    // A chat model that measures: a token a word, `picture` tokens a picture, five a message; it answers "ok" and keeps the requests.
    private sealed class MeasuredChat(int context, bool pictures = true, int picture = 40) : IChatModel
    {
        public List<ChatRequest> Requests { get; } = [];

        public IReadOnlySet<string> PartKinds { get; } = pictures ? new HashSet<string> { ChatParts.Text, ChatParts.Image } : ChatParts.TextOnly;

        public int Tokens(ChatRequest request) => request.Messages.Sum(m => 5 + m.Parts.Sum(p => p is ChatText text ? text.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length : picture));

        public int Context(ChatRequest request) => Math.Min((request.Options ?? new GenerationOptions()).NumCtx, context);

        public ValueTask<ChatPromptSize?> PromptSizeAsync(ChatRequest request, CancellationToken cancellationToken = default) => new(new ChatPromptSize(Tokens(request), Context(request)));

        public async IAsyncEnumerable<ChatChunk> StreamAsync(ChatRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            ChatParts.ThrowIfUnsupported(this, request);
            lock (Requests)
            {
                Requests.Add(request);
            }

            await Task.Yield();
            yield return new ChatChunk(new ChatDelta("o", "", []));
            yield return new ChatChunk(new ChatDelta("k", "", []));
            yield return new ChatChunk(new ChatDelta("", "", []), true, "stop", new ChatMessage("assistant", "ok"),
                new GenerationStats(Tokens(request), TimeSpan.FromMilliseconds(1), 2, TimeSpan.FromMilliseconds(1), TimeSpan.FromMilliseconds(2), 0));
        }
    }

    private static void DocumentInputChat(Device device)
    {
        CpuOnly(device);
        static T Wait<T>(Task<T> task) => task.GetAwaiter().GetResult();
        static (ChatRequest Request, IReadOnlyList<DocumentInputReport> Reports) Expand(IChatModel model, ChatRequest request, DocumentInputOptions? options = null, CancellationToken token = default) =>
            Wait(ChatDocuments.ExpandAsync(model, request, options, cancellationToken: token));

        WithCountedDocuments(format =>
        {
            // Pages of ten words each; with the heading "[long.counted, page 3 of 20]" sixteen or so.
            byte[] file = CountedDocumentFormat.Bytes([.. Enumerable.Range(1, 20).Select(i => $"This is page {i} of a report that has twenty.")]);
            var document = ChatDocument.FromBytes(file, "long.counted");
            ChatRequest Asked(int context, params ChatPart[] documents) => new([new ChatMessage("system", "Be brief."), new ChatMessage("user", [.. documents, new ChatText("What does it say?")])], Options: new GenerationOptions { NumCtx = context, NumPredict = 20 });
            var chat = new MeasuredChat(4096);

            // Everything fits: the pages in the document's place, the question after them, and the tokens counted are the prompt's own.
            var (whole, reports) = Expand(chat, Asked(1000, document));
            var user = whole.Messages[1];
            Check(user.Parts.Count == 2 && ((ChatText)user.Parts[0]).Text.Contains("[long.counted, page 20 of 20]", StringComparison.Ordinal) && user.Parts[1] is ChatText { Text: "What does it say?" } && !ChatDocuments.Any(whole.Messages), "the pages are in the document's place");
            int around = chat.Tokens(ChatDocuments.Without(Asked(1000, document)));
            Check(reports.Single() is { Given: 20 } report && report.Tokens == chat.Tokens(whole) - around, $"{reports.Single().Tokens} tokens counted, the prompt grew by {chat.Tokens(whole) - around}");
            long page = reports[0].Tokens / 20;

            // A window for fewer: refused saying which fit, and those then do fit.
            DocumentInputException? refused = null;
            try
            {
                Expand(chat, Asked(120, document));
            }
            catch (DocumentInputException e)
            {
                refused = e;
            }

            Check(refused is { Reason: DocumentInputException.OverContext, Fitting: > 0 and < 20 }
                  && refused.Message.Contains($"of the 20 pages asked for, page{(refused.Fitting == 1 ? "" : "s")} 1", StringComparison.Ordinal) && refused.Message.Contains("the context window of 120 tokens", StringComparison.Ordinal), $"past the window: {refused?.Message}");
            var fitting = Expand(chat, Asked(120, document with { Settings = [KeyValuePair.Create("pages", $"1-{refused!.Fitting}")] }));
            Check(chat.Tokens(fitting.Request) < 120 && fitting.Reports[0].Given == refused.Fitting, $"the pages said to fit do: {chat.Tokens(fitting.Request)} tokens of 120");
            var left = Expand(chat, Asked(120, document), new DocumentInputOptions { OverLimit = DocumentOverLimit.LeaveOut });
            Check(left.Reports[0].Given == refused.Fitting && left.Reports[0].LeftOut.Count == 20 - refused.Fitting && left.Reports[0].Notes.Single().Detail.Contains("context window of 120 tokens", StringComparison.Ordinal), $"left out: {string.Join("; ", left.Reports[0].Lines())}");
            ExpectRefusal<DocumentInputException>(() => Expand(chat, Asked(28, document)), "alone takes", "a window no page fits");
            ExpectRefusal<DocumentInputException>(() => Expand(chat, Asked(1000, document), new DocumentInputOptions { AnswerTokens = 900 }), "900 kept for the answer", "the answer's room is kept");

            // The window grown for the pages, only when told to and only as wide as needed.
            var grown = Expand(chat, Asked(120, document), new DocumentInputOptions { MaxContext = int.MaxValue }).Request;
            Check(grown.Options!.NumCtx == chat.Tokens(grown) + 20 && Expand(chat, Asked(1000, document), new DocumentInputOptions { MaxContext = int.MaxValue }).Request.Options!.NumCtx == 1000, $"a window of {grown.Options.NumCtx} for {chat.Tokens(grown)} tokens and an answer of 20");
            ExpectRefusal<DocumentInputException>(() => Expand(chat, Asked(120, document), new DocumentInputOptions { MaxContext = 200 }), "context window of 200 tokens", "a window grown no further than allowed");

            // Two documents of one message share the window and the limits; each has its own settings.
            var second = ChatDocument.FromBytes(CountedDocumentFormat.Bytes("One more page."), "short.counted");
            var two = Expand(chat, Asked(1000, document with { Settings = [KeyValuePair.Create("pages", "2-3")] }, second), new DocumentInputOptions { MaxPages = 3 });
            Check(two.Reports.Select(r => r.Given).SequenceEqual([2, 1]) && two.Request.Messages[1].Parts.Count == 3, "two documents in one message");
            ExpectRefusal<DocumentInputException>(() => Expand(chat, Asked(1000, document with { Settings = [KeyValuePair.Create("pages", "2-3")] }, second), new DocumentInputOptions { MaxPages = 2 }), "the documents before it took all of the 2 pages given (max_pages)", "the second document past the pages");

            // A model that does not say its size takes the pages unmeasured; one without pictures gets none.
            var unmeasured = FakeChatModel.Script(FakeChatModel.Answer("fine"));
            Check(Expand(unmeasured, Asked(120, document)).Reports[0] is { Given: 20, Tokens: 0 }, "a model that does not measure");
            var pictures = new DocumentInputOptions { Mode = DocumentInputModes.Images, Draw = new DocumentDrawOptions { Dpi = 36 } };
            ExpectRefusal<DocumentInputException>(() => Expand(new MeasuredChat(4096, pictures: false), Asked(1000, second), pictures), "the model reads no pictures", "pictures for a text model");
            Check(Expand(chat, Asked(1000, second), pictures).Request.Messages[1].Parts[0] is ChatImage, "the picture for a model that reads them");

            // Time: a page that takes too long is waited for no longer; a client that goes ends it.
            using var release = new ManualResetEventSlim();
            format.Page = (index, _) =>
            {
                if (index == 3)
                {
                    release.Wait(TimeSpan.FromSeconds(30));
                }

                return new DocumentPage(index, 100, 200) { Text = "A page." };
            };
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            try
            {
                ExpectRefusal<DocumentInputException>(() => Expand(chat, Asked(1000, document), new DocumentInputOptions { MaxSeconds = 1 }), "took longer than 1 seconds (max_seconds): 3 of its pages were read", "a slow page");
                Check(System.Diagnostics.Stopwatch.GetElapsedTime(start) < TimeSpan.FromSeconds(20), "the slow page is not waited for");
                using var gone = new CancellationTokenSource(TimeSpan.FromMilliseconds(200));
                try
                {
                    Expand(chat, Asked(1000, document), new DocumentInputOptions { MaxSeconds = 600 }, gone.Token);
                    Check(false, "a cancelled reading ends");
                }
                catch (OperationCanceledException)
                {
                }
            }
            finally
            {
                release.Set();
            }

            Check(SpinWait.SpinUntil(() => Volatile.Read(ref format.Closed) == Volatile.Read(ref format.Opened), TimeSpan.FromSeconds(20)), $"the documents of the ended readings are closed when their page ends: {format.Opened} opened, {format.Closed} closed");
        });

        // A model of the library measures the prompt it then reads: the count and the generation's own agree.
        var (model, tokenizer) = TinyLanguageModel(device, 256);
        var generator = new ChatGenerator(new TextGenerator(model, tokenizer, 256));
        var ask = new ChatRequest([new ChatMessage("user", "what is in the report")], Options: new GenerationOptions { NumCtx = 128, NumPredict = 1 });
        var size = generator.PromptSize(ask);
        var done = Wait(generator.ChatAsync(ask));
        Check(size.Context == 128 && size.Tokens == done.Stats!.PromptTokens && Wait(generator.PromptSizeAsync(ask).AsTask()) == size, $"measured {size.Tokens} tokens, read {done.Stats!.PromptTokens}");
    }

    private static void DocumentInputSettingsAndParts(Device device)
    {
        CpuOnly(device);
        var options = new DocumentInputOptions();
        foreach (var (key, value) in new[]
        {
            ("as", "both"), ("pages", "1-3,7"), ("dpi", "200"), ("colour", "grey"), ("format", "png"), ("fonts", "some/folder"), ("heading", "Page {page}"), ("max_pages", "12"), ("max_characters", "5000"),
            ("max_page_pixels", "1000000"), ("max_total_pixels", "9000000"), ("max_seconds", "30"), ("over_limit", "leave-out"), ("min_characters", "5"), ("max_unmapped", "0.25"), ("picture_share", "0.75"),
            ("answer_tokens", "128"), ("max_context", "8192"), ("hidden_text", "off"), ("colour_profile", "none"), ("longest_side", "896"),
        })
        {
            options = DocumentInputSettings.With(options, key.Replace('_', '-').ToUpperInvariant(), value);
            Check(DocumentInputSettings.Find(key)!.Get(options) == value, $"{key} = {value} reads back as '{DocumentInputSettings.Find(key)!.Get(options)}'");
        }

        Check(options is { Mode: "both", Pages: "1-3,7", LongestSide: 896, MaxPages: 12, OverLimit: DocumentOverLimit.LeaveOut, AnswerTokens: 128 } && options.Draw is { Colour: DocumentDrawColour.Grey, Fonts: "some/folder" } && !options.Document.IncludeHidden, $"{options}");
        Check(DocumentInputSettings.Find("password")!.Get(DocumentInputSettings.With(options, "password", "secret")) == "(given)", "the password is never shown");
        Check(DocumentInputSettings.All.All(s => DocumentInputSettings.Describe().Contains(s.Name + ": ", StringComparison.Ordinal)), "every setting has its line of help");
        ExpectRefusal<ArgumentException>(() => DocumentInputSettings.With(options, "colours", "x"), "No document setting 'colours'; they are as, pages, dpi", "an unknown setting");
        foreach (var (key, value) in new[] { ("dpi", "high"), ("pages", "x"), ("as", "ocr"), ("format", "nosuch"), ("max_pages", "-1"), ("max_characters", "1.5"), ("over_limit", "maybe"), ("max_unmapped", "2"), ("layout", "nosuch") })
        {
            ExpectRefusal<ArgumentException>(() => DocumentInputSettings.With(options, key, value), key is "pages" ? "does not name pages" : key, $"{key} = {value}");
        }

        // A request from outside: a limit lowered and never raised or lifted, nothing that names a place on this machine.
        Check(DocumentInputSettings.WithRequest(options, "max_pages", "3").MaxPages == 3 && DocumentInputSettings.WithRequest(new DocumentInputOptions(), "max_pages", "500").MaxPages == 500, "a limit lowered, or set where there is none");
        foreach (var (key, value, says) in new[] { ("max_pages", "13", "is at most 12 here"), ("max_pages", "0", "is at most 12 here"), ("max_seconds", "31", "is at most 30 here"), ("fonts", "C:/x", "A request sets no document setting 'fonts'"), ("max_context", "9", "sets no document setting"), ("nosuch", "1", "sets no document setting") })
        {
            ExpectRefusal<ArgumentException>(() => DocumentInputSettings.WithRequest(options, key, value), says, $"a request's {key} = {value}");
        }

        // A document in a message: its bytes, name and settings through the chat JSON, never its password.
        byte[] file = MixedDocument();
        var document = ChatDocument.FromBytes(file, "mixed.pdf", "application/PDF") with { Settings = [KeyValuePair.Create("pages", "1-2"), KeyValuePair.Create("password", "secret")] };
        Check(document.OptionsOver(options) is { Pages: "1-2", MaxPages: 12, Document.Password: "secret" }, "a document's own settings over the app's");
        var json = ChatParts.ToJson(document);
        Check((string?)json["type"] == "document" && (string?)json["name"] == "mixed.pdf" && !json.ToJsonString().Contains("secret", StringComparison.Ordinal), $"written without the password: {json["settings"]}");
        var read = (ChatDocument)ChatParts.FromJson(json);
        Check(read.Hash == document.Hash && read.Name == document.Name && read.MediaType == "application/pdf" && read.Settings.SequenceEqual([KeyValuePair.Create("pages", "1-2")]) && !read.Equals(document), "read back, the password not");
        string url = document.ToDataUrl();
        Check(url.StartsWith("data:application/pdf;base64,", StringComparison.Ordinal) && ChatDocument.FromBase64(url).Data.Span.SequenceEqual(file) && ChatDocument.FromBase64(Convert.ToBase64String(file), "x.pdf") is { Name: "x.pdf", MediaType: null }
              && ChatDocument.MediaTypeOf(url) == "application/pdf" && ChatDocument.DecodedBytes(url) is var most && most >= file.Length && most <= file.Length + 6, "a data URL and base64 alone");
        using var stream = new MemoryStream(file);
        Check(ChatDocument.FromStream(stream, file.Length, "s.pdf").Hash == document.Hash && ChatDocument.FromImage(ChatImage.FromBytes(file)).Hash == document.Hash, "from a stream and from an image part's bytes");
        ExpectRefusal<FormatException>(() => ChatDocument.FromBase64("data:application/pdf,plain"), "must be base64", "a data URL that is not base64");
        ExpectRefusal<FormatException>(() => ChatDocument.FromBase64("@@@@"), "does not decode", "no base64");
        ExpectRefusal<FormatException>(() => ChatDocument.FromBase64("data:application/pdf;base64,"), "no bytes", "nothing");
        ExpectRefusal<EndOfStreamException>(() => ChatDocument.FromStream(new MemoryStream(file[..10]), 20), "", "a stream shorter than said");
        ExpectRefusal<FormatException>(() => ChatDocuments.Settings(JsonNode.Parse("[1]")), "an object of names and values", "settings that are no object");
        ExpectRefusal<FormatException>(() => ChatDocuments.Settings(JsonNode.Parse("""{"pages": [1]}""")), "'pages' is a plain value", "a setting that is a list");
        Check(ChatDocuments.Settings(JsonNode.Parse("""{"pages": "1-3", "dpi": 96.5, "hidden_text": true}""")).Select(s => s.Value).SequenceEqual(["1-3", "96.5", "on"]), "numbers and switches as text");
    }
}
