// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using Idrak.Maui.Abstractions;
using Idrak.Maui.ViewModels;
using Idrak.Maui.Views;
using Idrak.Models.Abstractions;
using Microsoft.Maui.Storage;

namespace Idrak.Maui.Tests;

// Documents in the app: attached in Chat (pages chosen, shown, sent before the message, kept with the conversation), read
// page by page in Read text, picked, their password asked for; over PDFs made here with the library's writer.
internal static partial class MauiTests
{
    // A letter's page a line; a page of "" is a scan (one picture, no text).
    private static byte[] Pdf(string[] pages, string? password = null)
    {
        var face = FontFormats.Read(Path.Combine(RepositoryRoot(), "tests", "Idrak.Tests", "data", "fonts", "dejavu-sans-subset.ttf")).Single();
        var stream = new MemoryStream();
        using (var builder = DocumentWriters.Create(stream, "pdf"))
        {
            if (password is not null)
            {
                builder.Encrypt(new DocumentEncryption { UserPassword = password, OwnerPassword = "owner" });
            }

            foreach (string line in pages)
            {
                var page = builder.AddPage(300, 400);
                if (line.Length == 0)
                {
                    float[] pixels = [.. Enumerable.Range(0, 60 * 80).Select(i => i / 60 % 10 < 4 ? 0.2f : 0.95f)];
                    page.Image(new ImageData(pixels, 1, 80, 60), new DocumentBox(0, 0, 300, 400), DocumentImageEncoding.Auto);
                    continue;
                }

                var glyphs = new List<DocumentGlyph>();
                float x = 30, scale = 12f / face.Metrics.UnitsPerEm;
                foreach (char c in line)
                {
                    int glyph = face.Glyph(c);
                    glyphs.Add(new DocumentGlyph(glyph, x, 60, face.Advance(glyph) * scale));
                    x += face.Advance(glyph) * scale;
                }

                page.Glyphs(face, 12, [.. glyphs], line, DocumentTextMode.Fill, DocumentColour.Black);
            }

            builder.Finish();
        }

        return stream.ToArray();
    }

    private static DocumentFile PdfFile(string name, string[] pages, string? password = null, bool copy = false)
    {
        string path = Path.Combine(Temp("documents-" + Guid.NewGuid().ToString("N")), name);
        File.WriteAllBytes(path, Pdf(pages, password));
        return new DocumentFile(path, name, copy);
    }

    private static readonly string[] Report = ["This is page 1 of the report.", "", "This is page 3 of the report.", "This is page 4 of the report."];

    // A chat model that reads pictures and measures: a token a word, 40 a picture.
    private sealed class PictureChat(int context = 100_000, bool pictures = true) : IChatModel
    {
        public List<ChatRequest> Requests { get; } = [];

        public IReadOnlySet<string> PartKinds { get; } = pictures ? new HashSet<string> { ChatParts.Text, ChatParts.Image } : ChatParts.TextOnly;

        public ValueTask<ChatPromptSize?> PromptSizeAsync(ChatRequest request, CancellationToken cancellationToken = default) =>
            new(new ChatPromptSize(request.Messages.Sum(m => m.Parts.Sum(p => p is ChatText t ? t.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length : 40)), context));

        public async IAsyncEnumerable<ChatChunk> StreamAsync(ChatRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            ChatParts.ThrowIfUnsupported(this, request);
            Requests.Add(request);
            await Task.Yield();
            yield return new ChatChunk(new ChatDelta("It says this.", "", [])) { Generated = 4 };
            yield return new ChatChunk(new ChatDelta("", "", []), true, "stop", new ChatMessage("assistant", "It says this."), Stats(4, 1)) { Generated = 4 };
        }
    }

    // MAUI's file picker, giving one file.
    private sealed class FakeFilePicker(FileResult? result) : IFilePicker
    {
        public PickOptions? Asked { get; private set; }

        public Task<FileResult?> PickAsync(PickOptions? options = null)
        {
            Asked = options;
            return Task.FromResult(result);
        }

        public Task<IEnumerable<FileResult>?> PickMultipleAsync(PickOptions? options = null) => throw new NotSupportedException();
    }

    private static T Done<T>(Task<T> task)
    {
        Check(task.Wait(TimeSpan.FromSeconds(60)), "not done in a minute");
        return task.Result;
    }

    private static void Until(Func<bool> done, string what) => Check(SpinWait.SpinUntil(done, TimeSpan.FromSeconds(30)), what);

    private static void DocumentPages()
    {
        var file = PdfFile("report.pdf", Report, copy: true);
        var document = new DocumentViewModel(file, new DocumentInputOptions { Pages = "3-4" }, new InlineDispatcher(), previewPixels: 200);
        Check(!document.IsOpen && document.Problem.Contains("not open yet", StringComparison.Ordinal), "nothing is read before it is opened");
        bool opened = false;
        document.Opened = () =>
        {
            opened = true;
            return Task.CompletedTask;
        };
        Check(Done(document.OpenAsync()) && opened && document is { IsOpen: true, PageCount: 4, ChosenCount: 2, PageRange: "3-4", ShowsPages: true, HasError: false, NeedsPassword: false } && document.Summary == "4 pages, 2 chosen", $"{document.Summary} {document.Error}");

        // The pages by ranges, and one by one: each writes the other.
        document.PageRange = "1-2,4";
        Check(document.Pages.Select(p => p.IsChosen).SequenceEqual([true, true, false, true]) && document.Problem == "", "chosen by ranges");
        document.Pages[1].ToggleCommand.Execute(null);
        document.Pages[2].IsChosen = true;
        Check(document.PageRange == "1, 3-4" && document.ChosenCount == 3 && document.Pages[1].Description == "Page 2, not chosen" && document.Input().SelectedCount == 3, document.PageRange);
        document.PageRange = "2-9";
        Check(document.HasRangeError && document.Problem.Contains("there is no page 9", StringComparison.Ordinal) && document.ChosenCount == 3, document.RangeError);
        document.ChooseNoneCommand.Execute(null);
        Check(!document.HasRangeError && document.ChosenCount == 0 && document.Problem.Contains("no page is chosen", StringComparison.Ordinal), document.Problem);
        document.ChooseAllCommand.Execute(null);
        Check(document.ChosenCount == 4 && document.PageRange == "" && document.Problem == "" && document.Summary == "4 pages", document.Summary);

        // A page as the model will get it: its text, its picture, both; nothing for a model that reads no pictures.
        Check(Done(document.SelectAsync(document.Pages[0])) && document.Pages[0].IsSelected && document.ShowsPreview && document.PreviewText.Contains("page 1 of the report", StringComparison.Ordinal) && !document.HasPreviewPicture
              && document.PreviewNote.StartsWith("Page 1: its text", StringComparison.Ordinal), $"{document.PreviewNote} {document.Error}");
        Check(Done(document.SelectAsync(document.Pages[1])) && !document.Pages[0].IsSelected && document.HasPreviewPicture && !document.HasPreviewText && document.PreviewNote.Contains("no text layer", StringComparison.Ordinal), document.PreviewNote);
        document.Mode = "both";
        Check(Done(document.SelectAsync(document.Pages[2])) && document.HasPreviewPicture && document.HasPreviewText, document.PreviewNote);
        document.Mode = "images";
        Until(() => !document.HasPreviewText && document.HasPreviewPicture && !document.IsBusy, $"the page shown follows the mode: {document.PreviewNote}");
        Check(document.Modes.SequenceEqual(DocumentInputModes.Names) && document.Reading() is { Mode: "images", Pages: null }, "the modes are the library's registered ones");

        // The small pictures are drawn when the strip asks for them, and only then.
        int shown = 0;
        document.Pages[3].PropertyChanged += (_, e) => shown += e.PropertyName == nameof(DocumentPageEntry.Thumbnail) ? 1 : 0;
        Check(document.Pages[3].Thumbnail is null, "a small picture is drawn when it is asked for");
        Until(() => shown > 0, "the small picture came");
        Check(document.Pages[3].Thumbnail is not null && document.Pages[3].Problem == "", document.Pages[3].Problem);

        // Closed when the last one reading it lets go; the app's copy of the file goes with it.
        var hold = document.Hold();
        document.Dispose();
        Check(File.Exists(file.Path) && document.Hold() is null, "held open while it is read");
        hold!.Dispose();
        Until(() => !File.Exists(file.Path), "the app's copy is removed");
    }

    private static void DocumentRefused()
    {
        var locked = new DocumentViewModel(PdfFile("locked.pdf", Report, "open"), dispatcher: new InlineDispatcher());
        Check(!Done(locked.OpenAsync()) && locked is { IsOpen: false, NeedsPassword: true, HasError: true, ShowsPages: false } && locked.Problem == locked.Error, $"a password is asked for: {locked.Error}");
        locked.Password = "wrong";
        Check(!Done(locked.OpenAsync()) && locked.NeedsPassword, "a wrong password");
        locked.Password = "open";
        Check(Done(locked.OpenAsync()) && locked is { NeedsPassword: false, HasError: false, PageCount: 4 }, $"the right one opens it: {locked.Error}");
        locked.Dispose();

        string cut = Path.Combine(Temp("documents-cut"), "cut.pdf");
        File.WriteAllBytes(cut, Pdf(Report)[..60]);
        var damaged = new DocumentViewModel(new DocumentFile(cut, "cut.pdf"), dispatcher: new InlineDispatcher());
        Check(!Done(damaged.OpenAsync()) && damaged.HasError && damaged.Problem.Length > 0 && damaged.Hold() is null, "a damaged document says why");
        damaged.Dispose();

        // The setting: how documents are read, refused when it is wrong; never a password.
        Check(DocumentFiles.Options("dpi=200; max_pages=20 ;as=text") is { MaxPages: 20, Mode: "text", Draw.Dpi: 200f } && DocumentFiles.Options(null, "images").Mode == "images" && DocumentFiles.Options("as=text", "images").Mode == "text", "the setting's text");
        var definition = IdrakMauiSettings.Definitions.Single(d => d.Key == "document_input");
        var options = new IdrakMauiOptions();
        definition.Set(options, " max_pages=3 ");
        Check(options.DocumentInput == "max_pages=3" && definition.Group == "Documents", $"{options.DocumentInput}, {definition.Group}");
        foreach (var (text, says) in new[] { ("nosuch=1", "No document setting 'nosuch'"), ("dpi", "is not key=value"), ("max_pages=many", "max_pages"), ("password=x", "not kept here") })
        {
            try
            {
                definition.Set(options, text);
                Check(false, $"'{text}' was taken");
            }
            catch (FormatException e)
            {
                Check(e.Message.Contains(says, StringComparison.Ordinal), $"'{text}': {e.Message}");
            }
        }

        definition.Set(options, "");
        Check(options.DocumentInput is null, "cleared");
    }

    private static ChatViewModel DocumentChat(IChatModel model, IConversationStore? kept = null, IdrakMauiOptions? options = null)
    {
        var page = new ChatViewModel(new ListedStore(Stored(ChatFolder("chat-documents"))), new OneChat(model), options ?? new IdrakMauiOptions(), new InlineDispatcher(), new ManualTime(), conversations: kept);
        page.RefreshAsync().GetAwaiter().GetResult();
        page.SelectedModel = page.Models[0];
        page.Loading!.GetAwaiter().GetResult();
        return page;
    }

    private static void DocumentInChat()
    {
        var model = new PictureChat();
        string folder = Temp("documents-kept");
        var page = DocumentChat(model, new FileConversationStore(folder));
        var file = PdfFile("report.pdf", Report);
        var picker = new FakeFilePicker(new FileResult(file.Path));
        page.DocumentPicker = picker;
        Check(Done(page.PickDocumentAsync()) && page.HasDocuments && page.Documents.Single() is { IsOpen: true, Name: "report.pdf", PageCount: 4 } && picker.Asked!.FileTypes is not null, page.Error);
        page.Documents[0].PageRange = "1-2";
        page.Draft = "What does it say?";
        Check(Done(page.SendAsync()), page.Error);
        var sent = model.Requests.Single().Messages[^1];
        Check(sent.Parts.Select(p => p.Kind).SequenceEqual(["text", "image", "text"]) && ((ChatText)sent.Parts[0]).Text.StartsWith("[report.pdf, page 1 of 4]\nThis is page 1 of the report.", StringComparison.Ordinal) && ((ChatText)sent.Parts[2]).Text == "What does it say?",
            $"the pages before the message: {string.Join(" | ", sent.Parts)}");
        var bubble = page.Messages[0];
        Check(bubble.Text == "What does it say?" && bubble.HasAttachments && bubble.Attachments.Contains("report.pdf (4 pages): page 1 as text", StringComparison.Ordinal) && bubble.Attachments.Contains("page 2 as a picture", StringComparison.Ordinal), $"the bubble: '{bubble.Text}', '{bubble.Attachments}'");
        Check(!page.HasDocuments && page.History[0].Parts.Count == 3, "sent, and no longer attached");

        // The next message has the pages before it in the conversation; asking again sends the same pages.
        page.Draft = "And then?";
        Check(Done(page.SendAsync()) && model.Requests[1].Messages.Count == 3 && model.Requests[1].Messages[0].Parts.Count == 3, page.Error);
        page.NewChat();
        Check(Done(page.AttachDocumentAsync(file)), page.Error);
        page.Documents[0].PageRange = "3";
        page.Draft = "Read it.";
        Check(Done(page.SendAsync()) && Done(page.RegenerateAsync()), page.Error);
        Check(model.Requests[^1].Messages.Single().Parts.SequenceEqual(model.Requests[^2].Messages.Single().Parts) && page.Messages.Count == 2 && page.Messages[0].HasAttachments && page.Draft == "", "asked again with the same pages");

        // Kept and opened again: what was said, the pages' text with it.
        var store = new FileConversationStore(folder);
        var kept = store.List().Single(c => c.Title.StartsWith("Read it", StringComparison.Ordinal));
        var again = store.Load(kept.Id)!;
        Check(ConversationText.Said(again.Messages[0]) == "Read it." && again.Messages[0].Content.Contains("This is page 3 of the report.", StringComparison.Ordinal) && again.Messages.Count == 2, $"kept: {again.Messages[0].Content}");
        page.NewChat();

        // A text model: the scan is left out and said; pictures alone are refused, everything back as it was.
        var words = DocumentChat(new PictureChat(pictures: false));
        Check(Done(words.AttachDocumentAsync(file)) && !words.Documents[0].ReadsPictures, "the model reads no pictures");
        words.Draft = "What does it say?";
        Check(Done(words.SendAsync()) && words.Messages[0].Attachments.Contains("page 2: left out", StringComparison.Ordinal), words.Messages.Count > 0 ? words.Messages[0].Attachments : words.Error);
        Check(Done(words.AttachDocumentAsync(file)), words.Error);
        words.Documents[0].Mode = "images";
        words.Draft = "And its pictures?";
        Check(!Done(words.SendAsync()) && words.Error.Contains("the model reads no pictures", StringComparison.Ordinal) && words.Draft == "And its pictures?" && words.Documents.Count == 1 && words.Messages.Count == 2 && words.History.Count == 2 && words.Status == "",
            $"refused, and back in the composer: '{words.Error}', '{words.Draft}', {words.Documents.Count}, {words.Messages.Count}");

        // More pages than the window holds, a range that is none, a document that did not open: said, not sent.
        var narrow = DocumentChat(new PictureChat(context: 40));
        Check(Done(narrow.AttachDocumentAsync(file)), narrow.Error);
        narrow.Draft = "What does it say?";
        narrow.Documents[0].PageRange = "1,3-4";
        Check(!Done(narrow.SendAsync()) && narrow.Error.Contains("the context window of 40 tokens", StringComparison.Ordinal), narrow.Error);
        narrow.Documents[0].PageRange = "1,x";
        Check(!Done(narrow.SendAsync()) && narrow.Error.Contains("does not name pages", StringComparison.Ordinal), narrow.Error);
        narrow.Documents[0].RemoveCommand.Execute(null);
        Check(!narrow.HasDocuments && !Done(narrow.AttachDocumentAsync(PdfFile("locked.pdf", Report, "open"))) && narrow.Documents[0].NeedsPassword && !Done(narrow.SendAsync()) && narrow.Error.Length > 0, "a locked document waits for its password");

        // The setting's limits hold; a setting that no longer reads is said.
        var limited = DocumentChat(new PictureChat(), options: new IdrakMauiOptions { DocumentInput = "max_pages=2" });
        Check(Done(limited.AttachDocumentAsync(file)), limited.Error);
        limited.Draft = "What does it say?";
        Check(!Done(limited.SendAsync()) && limited.Error.Contains("at most 2 are given", StringComparison.Ordinal), limited.Error);
        Check(!Done(DocumentChat(new PictureChat(), options: new IdrakMauiOptions { DocumentInput = "nosuch=1" }).AttachDocumentAsync(file)), "a wrong setting");
    }

    private static void DocumentRead()
    {
        VisionFamilies.Register(new FakeVisionFamily());
        try
        {
            var reader = new ScriptedReader(2, "word ", Stats(2, 1));
            var lab = OcrLab(new OneReader(reader), new ListedStore(Stored(ModelFolder("ocr-documents", FakeVisionArchitecture), "lab/vision")), new OcrLabOptions { PreviewPixels = 100 }, dispatcher: new InlineDispatcher(), time: new ManualTime());
            lab.RefreshAsync().GetAwaiter().GetResult();

            // Opened: its first page is the page to read, as a photo is.
            Check(Done(lab.OpenDocumentAsync(PdfFile("report.pdf", Report))) && lab.HasDocument && lab.Document is { IsOpen: true, ShowsPreview: false, Mode: "images" } && lab.HasPage && lab.Photo!.Name == "report.pdf, page 1", $"{lab.Error} {lab.Photo?.Name}");
            Check(Done(lab.ReadAsync()) && lab.Text == "word word" && reader.Kept.Single().Prepared is { Width: 625 or 624 or 626 }, $"one page read: '{lab.Text}', {reader.Kept.Single().Prepared.Width} pixels wide");

            // The chosen pages, one after another, each under its heading.
            lab.Document!.PageRange = "2-3";
            Check(Done(lab.ReadDocumentAsync()) && reader.Reads.Count == 3 && lab.Status == "Read: 2 pages of report.pdf.", $"{lab.Error} {lab.Status}");
            Check(lab.Text == "[report.pdf, page 2 of 4]\nword word\n\n[report.pdf, page 3 of 4]\nword word", $"'{lab.Text}'");

            // Pages given as their own text need no model; a scan among them is named as left out.
            lab.Document.Mode = "text";
            Until(() => !lab.Document.IsBusy, "the page shown is read again");
            lab.Document.PageRange = "1-2";
            Check(Done(lab.ReadDocumentAsync()) && reader.Reads.Count == 3 && lab.Text.Contains("This is page 1 of the report.", StringComparison.Ordinal) && lab.Text.Contains("(no text layer)", StringComparison.Ordinal) && lab.Status.EndsWith("left out: 2.", StringComparison.Ordinal), $"'{lab.Text}' {lab.Status}");

            // Another document takes its place; one that does not open stays with why; taken off.
            var first = lab.Document;
            Check(!Done(lab.OpenDocumentAsync(PdfFile("locked.pdf", Report, "open"))) && lab.Document != first && lab.Document is { NeedsPassword: true } && first.Hold() is null, "a locked document in its place");
            Check(!Done(lab.ReadDocumentAsync()) && lab.Error.Length > 0, "nothing is read before it opens");
            lab.Document.Password = "open";
            Check(Done(lab.Document.OpenAsync()) && lab.HasPage, lab.Document.Error);
            lab.Document.RemoveCommand.Execute(null);
            Check(!lab.HasDocument && !Done(lab.ReadDocumentAsync()) && lab.Error == "Open a document first.", lab.Error);
            lab.DocumentPicker = new FakeFilePicker(null);
            Check(!Done(lab.PickDocumentAsync()) && lab.Error == "", "nothing picked says nothing");
            Check(lab.Formats.Contains("pdf (.pdf)", StringComparison.Ordinal), lab.Formats);
        }
        finally
        {
            VisionFamilies.Unregister(FakeVisionArchitecture);
        }
    }

    private static void DocumentPanelTheme()
    {
        ThemeKeysOnly(Path.Combine("src", "Idrak.Maui", "Views", "DocumentPanel.xaml"));
        foreach (string view in new[] { "ChatView.xaml", "OcrView.xaml" })
        {
            Check(File.ReadAllText(Path.Combine(RepositoryRoot(), "src", "Idrak.Maui", "Views", view)).Contains("<views:DocumentPanel", StringComparison.Ordinal), $"{view} shows the documents");
        }

        // The panel made over a document that is open, in both themes: its name, its pages as the strip makes them, the page shown.
        using var services = AppServices();
        var document = new DocumentViewModel(PdfFile("report.pdf", Report), dispatcher: new InlineDispatcher());
        Check(Done(document.OpenAsync()) && Done(document.SelectAsync(document.Pages[0])), document.Error);
        foreach (var theme in new[] { AppTheme.Light, AppTheme.Dark })
        {
            var panel = new DocumentPanel { BindingContext = document };
            var page = Themed(panel, theme);
            Check(CheckLabels(page, theme, "the document panel") > 4, "the panel's labels");
            var tree = Tree(panel).ToList();
            Check(tree.OfType<Label>().Any(l => l.Text == "report.pdf") && tree.OfType<Label>().Any(l => l.Text == document.PreviewText && l.Text.Length > 0) && tree.OfType<Picker>().Single().Items.Count == DocumentInputModes.Names.Count, "the document's name, its page's text, the modes");
            var strip = tree.OfType<CollectionView>().Single();
            Check(ReferenceEquals(strip.ItemsSource, document.Pages), "the strip shows the pages");
            var item = (View)strip.ItemTemplate.CreateContent();
            item.BindingContext = document.Pages[1];
            var box = Tree(item).OfType<CheckBox>().Single();
            Check(box.IsChecked && Tree(item).OfType<Label>().Any(l => l.Text == document.Pages[1].Title), "a page of the strip: its number, chosen");
            box.IsChecked = false;
            Check(!document.Pages[1].IsChosen && document.PageRange == "1, 3-4", $"its box leaves it out: {document.PageRange}");
            document.ChooseAllCommand.Execute(null);
        }

        document.Dispose();
    }
}
