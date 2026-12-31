// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Data;
using Idrak.Imaging;

namespace Idrak.Cli.Shared;

/// <summary>
/// Documents given to a model on the command line (<c>--document</c>, <c>/document</c>, and a document where an image or a
/// text file is expected): opened and checked before a model is loaded, their pages read by the library's
/// <see cref="DocumentInput"/> with a progress line, and what was given and what was not said on the error output. Any
/// format <see cref="DocumentFormats"/> has registered is one, recognised by its bytes.
/// </summary>
internal static class DocumentInputs
{
    /// <summary>A document for the model to read: <c>--document FILE</c> (repeatable).</summary>
    public const string DocumentOption = "--document";

    /// <summary>The pages of the documents: <c>--pages 1-3,7</c>.</summary>
    public const string PagesOption = "--pages";

    /// <summary>What is given of each page: <c>--document-as auto|text|images|both</c>.</summary>
    public const string AsOption = "--document-as";

    /// <summary>The documents' password: <c>--password PW</c>.</summary>
    public const string PasswordOption = "--password";

    /// <summary>Any other document setting: <c>--document-option KEY=VALUE</c> (repeatable).</summary>
    public const string SettingOption = "--document-option";

    /// <summary>The options that say how documents are read.</summary>
    public static readonly string[] SettingOptions = [PagesOption, AsOption, PasswordOption, SettingOption];

    /// <summary>The options' lines for a command that reads documents for a chat model.</summary>
    public const string Help =
        "      --document FILE    a document for the model to read (PDF, or any registered format; repeatable): each page's\n" +
        "                         text layer, or its picture where the page has none that can be trusted (a scan)\n" +
        PagesHelp +
        "      --document-as MODE what is given of each page: auto (default), text, images or both\n" +
        SettingHelp;

    /// <summary>The lines of <see cref="PagesOption"/> and <see cref="PasswordOption"/>.</summary>
    public const string PagesHelp =
        "      --pages RANGE      the pages of the documents: 1-3,7 or 5- (default: all)\n" +
        "      --password PW      the password of an encrypted document\n";

    /// <summary>The lines of <see cref="SettingOption"/>.</summary>
    public const string SettingHelp =
        "      --document-option K=V  another document setting (repeatable): dpi, longest_side, colour, fonts, heading,\n" +
        "                         max_pages, max_characters, max_total_pixels, over_limit=leave-out (give what fits and\n" +
        "                         say what does not, instead of refusing), ...; a wrong name lists them all\n";

    /// <summary>Whether the file <paramref name="path"/> is a document (by its first bytes), not an image or plain text.</summary>
    public static bool IsDocument(string path) => DocumentInput.IsDocumentFile(path);

    /// <summary>How the command reads documents: its options over the library's defaults, <paramref name="mode"/> unless <c>--document-as</c> says otherwise.</summary>
    public static DocumentInputOptions Options(CommandContext context, string? mode = null)
    {
        var options = mode is null ? new DocumentInputOptions() : new DocumentInputOptions { Mode = mode };
        try
        {
            options = Over(options, context.Options(SettingOption));
            options = context.Option(PagesOption) is { } pages ? DocumentInputSettings.With(options, "pages", pages) : options;
            options = context.Option(AsOption) is { } way ? DocumentInputSettings.With(options, "as", way) : options;
            return context.Option(PasswordOption) is { } password ? DocumentInputSettings.With(options, "password", password) : options;
        }
        catch (ArgumentException e)
        {
            throw new UsageException(e.Message);
        }
    }

    /// <summary><paramref name="options"/> with <paramref name="settings"/> (KEY=VALUE, as <c>--document-option</c> gives them) over them; a usage error for a wrong one.</summary>
    public static DocumentInputOptions Over(DocumentInputOptions options, IEnumerable<string> settings)
    {
        foreach (string setting in settings)
        {
            int equals = setting.IndexOf('=', StringComparison.Ordinal);
            if (equals <= 0)
            {
                throw new UsageException($"{SettingOption} needs KEY=VALUE, not '{setting}'; the keys:\n{Listed()}");
            }

            try
            {
                options = DocumentInputSettings.With(options, setting[..equals], setting[(equals + 1)..]);
            }
            catch (ArgumentException e)
            {
                throw new UsageException(e.Message);
            }
        }

        return options;
    }

    private static string Listed() => string.Join("\n", DocumentInputSettings.All.Select(s => $"  {s.Name}: {s.Summary}"));

    /// <summary>Opens the documents <paramref name="paths"/>; a usage error names one that is missing, damaged, encrypted with another password, or without the pages asked for.</summary>
    public static OpenDocuments Open(IEnumerable<string> paths, DocumentInputOptions options)
    {
        var opened = new OpenDocuments();
        try
        {
            foreach (string path in paths)
            {
                opened.Add(Open(path, options));
            }

            return opened;
        }
        catch
        {
            opened.Dispose();
            throw;
        }
    }

    /// <summary>Opens the document <paramref name="path"/>; a usage error says why it cannot be.</summary>
    public static DocumentInput Open(string path, DocumentInputOptions options)
    {
        if (!File.Exists(path))
        {
            throw new UsageException($"Document file not found: {path}");
        }

        try
        {
            return DocumentInput.Open(path, options);
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException or ArgumentException or UnauthorizedAccessException)
        {
            throw new UsageException(Worded(e.Message.StartsWith(path, StringComparison.Ordinal) ? e.Message : $"{path}: {e.Message}"));
        }
    }

    /// <summary>
    /// The pages of <paramref name="documents"/> for <paramref name="around"/> (the request they go into, without them),
    /// measured against the model's context window, with a progress line; what was given and left out goes to the error
    /// output. A usage error says what does not fit and which options change that.
    /// </summary>
    public static IReadOnlyList<DocumentInputContent> Read(CommandContext context, IReadOnlyList<DocumentInput> documents, IChatModel model, ChatRequest around, CancellationToken cancellationToken = default)
    {
        if (documents.Count == 0)
        {
            return [];
        }

        IReadOnlyList<DocumentInputContent> contents;
        using (var progress = new Progress(context, documents[0].Name))
        {
            try
            {
                contents = ChatDocuments.ReadAsync(documents, model, around, progress, cancellationToken).GetAwaiter().GetResult();
            }
            catch (DocumentInputException e)
            {
                throw new UsageException(Remedied(e));
            }
        }

        foreach (var content in contents)
        {
            Say(context, content.Report);
        }

        return contents;
    }

    /// <summary>The text of the document <paramref name="path"/> alone, its pages after each other without headings (a prompt's <c>--input</c>, an encoder-decoder's source).</summary>
    public static string Text(CommandContext context, string path)
    {
        using var document = Open(path, Options(context, DocumentInputModes.Text) with { ReadsPictures = false, Heading = "" });
        return Text(context, document);
    }

    /// <summary>The text of <paramref name="document"/> alone, without headings.</summary>
    public static string Text(CommandContext context, DocumentInput document)
    {
        DocumentInputContent content;
        using (var progress = new Progress(context, document.Name))
        {
            try
            {
                content = document.With(document.Options with { ReadsPictures = false, Heading = "" }).ReadAll(progress, context.Cancellation);
            }
            catch (DocumentInputException e)
            {
                throw new UsageException(Remedied(e));
            }
        }

        Say(context, content.Report);
        return string.Concat(content.Parts.OfType<ChatText>().Select(t => t.Text)).TrimEnd();
    }

    /// <summary>What was given of a document, what was left out and why, and the document's own issues: on the error output, so it never mixes with an answer (with <c>--json</c> it is in the document printed instead).</summary>
    public static void Say(CommandContext context, DocumentInputReport report)
    {
        foreach (string line in report.Lines())
        {
            if (context.Quiet || context.Json)
            {
                context.Log(Worded(line));
            }
            else
            {
                context.Error(Worded(line));
            }
        }
    }

    /// <summary>A refusal with the options that change it.</summary>
    public static string Remedied(DocumentInputException refusal) => Worded(refusal.Message) + refusal.Reason switch
    {
        DocumentInputException.OverContext => $" ({PagesOption}, --context N, or {SettingOption} over_limit=leave-out)",
        DocumentInputException.OverLimit => $" ({PagesOption}, or {SettingOption} with the limit named)",
        _ => "",
    };

    // The library names its option for the password; here it is the command's.
    private static string Worded(string message) => message.Replace("in DocumentOptions.Password", $"with {PasswordOption}", StringComparison.Ordinal);

    /// <summary>The pages of the documents among <paramref name="inputs"/> drawn to image files, for a command that reads image files: the other inputs stay as they are, in order.</summary>
    /// <returns>The inputs with each document's pages in its place (<c>report.pdf.page-3.png</c>, the number as wide as the last page's), what results call each, and the folder they were drawn to (deleted when disposed).</returns>
    public static DrawnPages DrawPages(CommandContext context, IReadOnlyList<string> inputs)
    {
        inputs = Matched(inputs);
        if (!inputs.Any(IsDocument))
        {
            return new DrawnPages(inputs, [], null);
        }

        var options = Options(context, DocumentInputModes.Images);
        var encoder = ImageEncoders.Get(options.ImageFormat);
        string extension = encoder.Extensions.FirstOrDefault() ?? ".png";
        string folder = Directory.CreateTempSubdirectory("idrak-pages-").FullName;
        var files = new List<string>();
        var pages = new List<(string File, string Name)>();
        var result = new DrawnPages(files, pages, folder);
        try
        {
            foreach (string input in inputs)
            {
                if (!IsDocument(input))
                {
                    files.Add(input);
                    continue;
                }

                using var document = Open(input, options);
                string place = Directory.CreateDirectory(Path.Combine(folder, files.Count.ToString(CultureInfo.InvariantCulture))).FullName;   // two documents of one name do not meet
                using var progress = new Progress(context, document.Name);
                string digits = "D" + document.PageCount.ToString(CultureInfo.InvariantCulture).Length.ToString(CultureInfo.InvariantCulture);   // so the names sort as the pages do
                int done = 0, drawn = 0;
                try
                {
                    foreach (var page in document.Read(context.Cancellation))
                    {
                        if (page.Picture is { } picture)
                        {
                            string file = Path.Combine(place, $"{document.Name}.page-{page.Number.ToString(digits, CultureInfo.InvariantCulture)}{extension}");
                            File.WriteAllBytes(file, encoder.Encode(picture));
                            files.Add(file);
                            pages.Add((file, $"{input}, page {page.Number.ToString(CultureInfo.InvariantCulture)}"));
                            drawn++;
                        }

                        progress.Report(new DocumentInputProgress(document.Name, ++done, document.SelectedCount));
                        foreach (var note in page.Notes)
                        {
                            context.Error(Worded($"{document.Name}: page {page.Number.ToString(CultureInfo.InvariantCulture)}: {note.Detail}"));
                        }
                    }
                }
                catch (DocumentInputException e)
                {
                    throw new UsageException(Remedied(e));
                }

                if (drawn == 0)
                {
                    throw new UsageException($"{input}: none of its pages could be drawn.");
                }
            }

            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    // A pattern that matches documents (scans/*.pdf) as the files it matches; any other stays as it is, for the command's own matching.
    private static IReadOnlyList<string> Matched(IReadOnlyList<string> inputs)
    {
        var all = new List<string>();
        foreach (string input in inputs)
        {
            string folder = Path.GetDirectoryName(input) is { Length: > 0 } named ? named : ".";
            List<string> found = input.AsSpan().ContainsAny('*', '?') && Directory.Exists(folder) ? [.. Directory.EnumerateFiles(folder, Path.GetFileName(input)).Order(StringComparer.Ordinal)] : [];
            all.AddRange(found.Any(IsDocument) ? found : [input]);
        }

        return all;
    }

    // The progress line of reading documents: one stage a document.
    private sealed class Progress : IProgress<DocumentInputProgress>, IDisposable
    {
        private readonly ProgressLine _line;
        private string _name;

        public Progress(CommandContext context, string name)
        {
            _name = name;
            _line = new ProgressLine(context, $"reading {name}", null);
        }

        public void Report(DocumentInputProgress value)
        {
            if (value.Name != _name)
            {
                _name = value.Name;
                _line.NextStage($"reading {value.Name}", value.Total, ProgressUnit.Items);
            }

            _line.Total = value.Total;
            _line.Report(value.Done);
        }

        public void Dispose()
        {
            _line.Clear();
            _line.Dispose();
        }
    }
}

/// <summary>
/// The inputs of a command that reads image files, each document's pages drawn to files in its place
/// (<see cref="DocumentInputs.DrawPages"/>). The files are temporary, deleted when this is disposed, so nothing printed or
/// written names them: a result calls a page by its document and its number (<see cref="NamesOf"/>).
/// </summary>
internal sealed class DrawnPages(IReadOnlyList<string> inputs, IReadOnlyList<(string File, string Name)> pages, string? folder) : IDisposable
{
    /// <summary>The files, folders and patterns to read, the drawn pages among them, in the order given.</summary>
    public IReadOnlyList<string> Inputs => inputs;

    /// <summary>
    /// What the results call each of <paramref name="files"/> (<see cref="Inputs"/> expanded, in its order): a drawn page is
    /// its document as it was given and its number (<c>scans/report.pdf, page 3</c>), any other file is its own path.
    /// </summary>
    public string[] NamesOf(IReadOnlyList<string> files)
    {
        var names = new string[files.Count];
        for (int i = 0, next = 0; i < names.Length; i++)
        {
            names[i] = next < pages.Count && files[i] == pages[next].File ? pages[next++].Name : files[i];
        }

        return names;
    }

    public void Dispose()
    {
        if (folder is null)
        {
            return;
        }

        try
        {
            Directory.Delete(folder, recursive: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Still open somewhere: the system's own cleaning of its temporary folder takes it.
        }
    }
}

/// <summary>Open documents, closed together.</summary>
internal sealed class OpenDocuments : List<DocumentInput>, IDisposable
{
    public void Dispose()
    {
        ForEach(static d => d.Dispose());
        Clear();
    }
}

/// <summary>
/// What <c>--image</c> gives, in the order given: images as they are, and documents (recognised by their bytes) as the
/// pictures of their pages, read with the other documents once the model is there to measure them against.
/// </summary>
internal sealed class PictureInputs : IDisposable
{
    private readonly List<(ChatImage? Image, DocumentInput? Document)> _given = [];

    /// <summary>The files <paramref name="paths"/> name; a usage error names one that is missing or cannot be opened.</summary>
    public PictureInputs(CommandContext context, IReadOnlyList<string> paths)
    {
        try
        {
            foreach (string path in paths)
            {
                _given.Add(DocumentInputs.IsDocument(path) ? (null, DocumentInputs.Open(path, DocumentInputs.Options(context, DocumentInputModes.Images))) : (ImageInputs.Read([path])[0], null));
            }
        }
        catch
        {
            Dispose();
            throw;
        }

        Images = [.. _given.Select(g => g.Image).OfType<ChatImage>()];
        Documents = [.. _given.Select(g => g.Document).OfType<DocumentInput>()];
    }

    /// <summary>Whether anything was given.</summary>
    public bool Any => _given.Count > 0;

    /// <summary>The images alone.</summary>
    public IReadOnlyList<ChatImage> Images { get; } = [];

    /// <summary>The documents alone.</summary>
    public IReadOnlyList<DocumentInput> Documents { get; } = [];

    /// <summary>The message parts in the order given, each document's from <paramref name="contents"/> (the first of which are <see cref="Documents"/>', in order).</summary>
    public IEnumerable<ChatPart> Parts(IReadOnlyList<DocumentInputContent> contents)
    {
        int next = 0;
        return [.. _given.SelectMany(g => g.Image is { } image ? [image] : contents[next++].Parts)];
    }

    public void Dispose()
    {
        foreach (var (_, document) in _given)
        {
            document?.Dispose();
        }
    }
}
