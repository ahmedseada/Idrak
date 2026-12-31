// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Windows.Input;
using Idrak.Imaging;
using Microsoft.Maui.Dispatching;

namespace Idrak.Maui.ViewModels;

/// <summary>One page of a document as its strip shows it: its number, its small picture (drawn when it is first shown) and whether it is chosen.</summary>
public sealed class DocumentPageEntry : ViewModel
{
    private readonly DocumentViewModel _document;
    private ImageSource? _thumbnail;
    private string _problem = "";
    private bool _chosen = true, _selected;

    internal DocumentPageEntry(DocumentViewModel document, int number)
    {
        _document = document;
        Number = number;
        ToggleCommand = new Command(() => IsChosen = !IsChosen);
        SelectCommand = new Command(async () => await _document.SelectAsync(this));
    }

    /// <summary>The page, from 1.</summary>
    public int Number { get; }

    /// <summary>"3".</summary>
    public string Title => Number.ToString(CultureInfo.InvariantCulture);

    /// <summary>What a screen reader says of it: "Page 3, chosen".</summary>
    public string Description => $"Page {Title}, {(IsChosen ? "chosen" : "not chosen")}";

    /// <summary>Whether the page is one of those given to the model.</summary>
    public bool IsChosen
    {
        get => _chosen;
        set
        {
            if (Mark(value))
            {
                _document.OnToggled();
            }
        }
    }

    /// <summary>Whether it is the page shown.</summary>
    public bool IsSelected
    {
        get => _selected;
        internal set => SetProperty(ref _selected, value);
    }

    /// <summary>The page's small picture; null until it is drawn: reading it asks for that, so only the pages the strip shows are drawn.</summary>
    public ImageSource? Thumbnail
    {
        get
        {
            if (_thumbnail is null && _problem.Length == 0)
            {
                _document.Want(this);
            }

            return _thumbnail;
        }
    }

    /// <summary>Why the page's picture could not be drawn, or "".</summary>
    public string Problem => _problem;

    /// <summary>Chooses the page, or takes it out.</summary>
    public ICommand ToggleCommand { get; }

    /// <summary>Shows the page as the model will be given it.</summary>
    public ICommand SelectCommand { get; }

    // Whether the strip has asked for its picture and it has not come (the document's lock guards it).
    internal bool IsWanted { get; set; }

    // The choice from the ranges' text, which the document writes itself.
    internal bool Mark(bool chosen)
    {
        if (!SetProperty(ref _chosen, chosen, nameof(IsChosen)))
        {
            return false;
        }

        OnPropertyChanged(nameof(Description));
        return true;
    }

    internal void Show(ImageSource? thumbnail, string problem)
    {
        _thumbnail = thumbnail;
        _problem = problem;
        OnPropertyChanged(nameof(Thumbnail));
        OnPropertyChanged(nameof(Problem));
    }

    // The picture let go of without a word: a control showing it keeps its own, and a strip showing the page again asks for it again.
    internal void Forget() => _thumbnail = null;
}

/// <summary>
/// A document attached in a lab (Chat's composer, Read text): opened by the library on a worker thread
/// (<see cref="DocumentInput"/>: any format <see cref="DocumentFormats"/> has registered), its pages chosen by ranges
/// ("1-3,7") or one by one on their small pictures, what each page will be given as (its text layer, its picture, or both:
/// <see cref="Mode"/>), and one page shown as the model will get it. The small pictures are drawn one at a time as the strip
/// shows them and a bounded number is kept, so a document of thousands of pages takes little memory. Dispose it when it is
/// no longer attached: the file is closed when the last work on it ends.
/// </summary>
public sealed class DocumentViewModel : ViewModel, IDisposable
{
    // The small pictures: their longest side in pixels, how many are kept, and how many asked for at once (a strip passed
    // over quickly asks for more than anyone sees: the oldest are let go and asked for again when shown).
    private const int ThumbnailPixels = 192, KeptThumbnails = 256, MostWanted = 48;

    private readonly DocumentInputOptions _options;
    private readonly IDispatcher? _dispatcher;
    private readonly int? _previewPixels;
    private readonly Lock _gate = new();
    private readonly CancellationTokenSource _closing = new();
    private readonly List<DocumentPageEntry> _wanted = [];
    private readonly Queue<DocumentPageEntry> _drawn = new();
    private IDocument? _document;
    private DocumentInput? _input;
    private int _holds, _turn;
    private bool _closed, _drawing;
    private IReadOnlyList<DocumentPageEntry> _pages = [];
    private DocumentPageEntry? _selected;
    private ImageSource? _previewSource;
    private string _mode, _range = "", _password = "";
    private string _error = "", _rangeError = "", _previewText = "", _previewNote = "", _summary = "";
    private bool _busy, _expanded = true, _none, _readsPictures = true;

    /// <summary>The document <paramref name="file"/>, not opened yet (<see cref="OpenAsync"/>).</summary>
    /// <param name="file">The file.</param>
    /// <param name="options">How it is read (its pages, the mode and the password are chosen here); null: the library's defaults.</param>
    /// <param name="dispatcher">The UI thread's dispatcher; null: the app's when there is one, else the working thread itself.</param>
    /// <param name="previewPixels">The longest side of the page shown, in pixels; null: the screen's.</param>
    public DocumentViewModel(DocumentFile file, DocumentInputOptions? options = null, IDispatcher? dispatcher = null, int? previewPixels = null)
    {
        File = file ?? throw new ArgumentNullException(nameof(file));
        _options = options ?? new DocumentInputOptions();
        _dispatcher = dispatcher;
        _previewPixels = previewPixels;
        _mode = _options.Mode;
        OpenCommand = new Command(async () => await OpenAsync());
        RemoveCommand = new Command(() => Removed?.Invoke(this));
        ToggleCommand = new Command(() => IsExpanded = !IsExpanded);
        ChooseAllCommand = new Command(() => PageRange = "");
        ChooseNoneCommand = new Command(ChooseNone);
    }

    /// <summary>The file.</summary>
    public DocumentFile File { get; }

    /// <summary>What it is called ("report.pdf").</summary>
    public string Name => File.Name;

    /// <summary>Whether it is open.</summary>
    public bool IsOpen => _input is not null;

    /// <summary>Its pages (0 until it is open).</summary>
    public int PageCount => _input?.PageCount ?? 0;

    /// <summary>The pages, for the strip.</summary>
    public IReadOnlyList<DocumentPageEntry> Pages
    {
        get => _pages;
        private set => SetProperty(ref _pages, value);
    }

    /// <summary>How many pages are chosen.</summary>
    public int ChosenCount { get; private set; }

    /// <summary>"12 pages, 3 chosen", or what is happening.</summary>
    public string Summary
    {
        get => _summary;
        private set => SetProperty(ref _summary, value);
    }

    /// <summary>
    /// The pages given to the model, as ranges ("1-3,7", "5-"); empty for all. A text that is no page range, or names a page
    /// the document does not have, is refused (<see cref="RangeError"/>) and the choice stays.
    /// </summary>
    public string PageRange
    {
        get => _range;
        set
        {
            string text = value?.Trim() ?? "";
            if (text == _range && !_none && RangeError.Length == 0)
            {
                return;
            }

            try
            {
                var ranges = DocumentPageRanges.Parse(text, PageCount);
                _none = false;
                RangeError = "";
                Choose(ranges);
            }
            catch (ArgumentException e)
            {
                RangeError = e.Message;                                          // the text stays as it is being written
            }

            _range = text;
            OnPropertyChanged();
            Changed();
        }
    }

    /// <summary>Why <see cref="PageRange"/> was refused, or "".</summary>
    public string RangeError
    {
        get => _rangeError;
        private set
        {
            if (SetProperty(ref _rangeError, value))
            {
                OnPropertyChanged(nameof(HasRangeError));
            }
        }
    }

    /// <summary>Whether <see cref="RangeError"/> has something to show.</summary>
    public bool HasRangeError => RangeError.Length > 0;

    /// <summary>What a page can be given as (<see cref="DocumentInputModes.Names"/>).</summary>
    public IReadOnlyList<string> Modes { get; } = [.. DocumentInputModes.Names];

    /// <summary>What is given of each page: "auto" (its text layer, or its picture where that cannot be used), "text", "images" or "both".</summary>
    public string Mode
    {
        get => _mode;
        set
        {
            if (value is not null && SetProperty(ref _mode, value))
            {
                Changed();
                _ = Again();
            }
        }
    }

    /// <summary>Whether the model that will read it takes pictures (a page that has only its picture is then left out, and said so).</summary>
    public bool ReadsPictures
    {
        get => _readsPictures;
        internal set
        {
            if (SetProperty(ref _readsPictures, value))
            {
                Changed();
                _ = Again();
            }
        }
    }

    /// <summary>The password of an encrypted document.</summary>
    public string Password
    {
        get => _password;
        set => SetProperty(ref _password, value ?? "");
    }

    /// <summary>Whether the document did not open and a password may be what it lacks.</summary>
    public bool NeedsPassword { get; private set; }

    /// <summary>Why the document or the page shown could not be read, or "".</summary>
    public string Error
    {
        get => _error;
        private set
        {
            if (SetProperty(ref _error, value))
            {
                OnPropertyChanged(nameof(HasError));
            }
        }
    }

    /// <summary>Whether <see cref="Error"/> has something to show.</summary>
    public bool HasError => Error.Length > 0;

    /// <summary>Whether it is being opened, or the page shown read.</summary>
    public bool IsBusy
    {
        get => _busy;
        private set => SetProperty(ref _busy, value);
    }

    /// <summary>Whether the pages show (folded: the document's line only).</summary>
    public bool IsExpanded
    {
        get => _expanded;
        set
        {
            if (SetProperty(ref _expanded, value))
            {
                OnPropertyChanged(nameof(ShowsPages));
                OnPropertyChanged(nameof(ShowsPreview));
            }
        }
    }

    /// <summary>Whether the strip of pages shows.</summary>
    public bool ShowsPages => IsOpen && IsExpanded;

    /// <summary>Whether the page shown shows here (a lab with a place of its own for it turns this off).</summary>
    public bool ShowsPreview => ShowsPages && HasPreview && SelectedPage is not null;

    /// <summary>Whether the page chosen is shown in the document's own panel.</summary>
    public bool HasPreview { get; init; } = true;

    /// <summary>The page shown, or null.</summary>
    public DocumentPageEntry? SelectedPage
    {
        get => _selected;
        private set
        {
            var before = _selected;
            if (SetProperty(ref _selected, value))
            {
                before?.IsSelected = false;
                value?.IsSelected = true;
                OnPropertyChanged(nameof(ShowsPreview));
            }
        }
    }

    /// <summary>The text the model will be given of the page shown, or "".</summary>
    public string PreviewText
    {
        get => _previewText;
        private set
        {
            if (SetProperty(ref _previewText, value))
            {
                OnPropertyChanged(nameof(HasPreviewText));
            }
        }
    }

    /// <summary>Whether the page shown is given as text.</summary>
    public bool HasPreviewText => PreviewText.Length > 0;

    /// <summary>The picture the model will be given of the page shown, or null.</summary>
    public ImageSource? PreviewSource
    {
        get => _previewSource;
        private set
        {
            if (SetProperty(ref _previewSource, value))
            {
                OnPropertyChanged(nameof(HasPreviewPicture));
            }
        }
    }

    /// <summary>Whether the page shown is given as a picture.</summary>
    public bool HasPreviewPicture => PreviewSource is not null;

    /// <summary>What the page shown will be given as, and why ("Page 3: its picture, 1,240 x 1,754 · no text layer…").</summary>
    public string PreviewNote
    {
        get => _previewNote;
        private set => SetProperty(ref _previewNote, value);
    }

    /// <summary>Why it cannot be given to the model as it stands (not open, no page chosen, a range that is none), or "".</summary>
    public string Problem => !IsOpen ? HasError ? Error : $"{Name} is not open yet."
        : HasRangeError ? $"{Name}: {RangeError}"
        : ChosenCount == 0 ? $"{Name}: no page is chosen."
        : "";

    /// <summary>Opens the document (again, with <see cref="Password"/>, when it did not open).</summary>
    public ICommand OpenCommand { get; }

    /// <summary>Takes the document off (<see cref="Removed"/>).</summary>
    public ICommand RemoveCommand { get; }

    /// <summary>Folds or unfolds the pages.</summary>
    public ICommand ToggleCommand { get; }

    /// <summary>Chooses every page.</summary>
    public ICommand ChooseAllCommand { get; }

    /// <summary>Chooses none.</summary>
    public ICommand ChooseNoneCommand { get; }

    /// <summary>Called when it is taken off (the lab that holds it disposes it).</summary>
    public Action<DocumentViewModel>? Removed { get; set; }

    /// <summary>Called on the UI thread when it has opened.</summary>
    public Func<Task>? Opened { get; set; }

    /// <summary>Called on the UI thread with the page shown, as it was read.</summary>
    public Func<DocumentInputPage, TimeSpan, Task>? PageRead { get; set; }

    /// <summary>
    /// Opens the document on a worker thread, with <see cref="Password"/> when one is given; false, and why
    /// (<see cref="Error"/>), when it cannot be: no registered format, damaged, or another password.
    /// </summary>
    public async Task<bool> OpenAsync()
    {
        if (IsOpen || IsBusy)
        {
            return IsOpen;
        }

        IsBusy = true;
        Error = "";
        Summary = "Opening…";
        IDocument? document = null;
        try
        {
            var reading = Password.Length == 0 ? _options.Document : _options.Document with { Password = Password };
            document = await Task.Run(() => DocumentFormats.Open(File.Path, reading)).ConfigureAwait(true);
            var input = DocumentInput.From(document, Name, _options with { Pages = null });
            lock (_gate)
            {
                if (_closed)
                {
                    return false;                                                // taken off meanwhile
                }

                (_document, _input) = (document, input);
                document = null;
            }

            var pages = new DocumentPageEntry[input.PageCount];
            for (int i = 0; i < pages.Length; i++)
            {
                pages[i] = new DocumentPageEntry(this, i + 1);
            }

            Pages = pages;
            ChosenCount = pages.Length;
            PageRange = _options.Pages ?? "";                              // and what was said of another range is gone
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException or ArgumentException)
        {
            Error = e.Message;
            Summary = "";
            NeedsPassword = e is InvalidDataException && DocumentInput.IsDocumentFile(File.Path);
            OnPropertyChanged(nameof(NeedsPassword));
            return false;
        }
        finally
        {
            document?.Dispose();
            IsBusy = false;
        }

        NeedsPassword = false;
        OnPropertyChanged(nameof(NeedsPassword));
        OnPropertyChanged(nameof(IsOpen));
        OnPropertyChanged(nameof(PageCount));
        OnPropertyChanged(nameof(ShowsPages));
        Changed();
        await (Opened?.Invoke() ?? Task.CompletedTask).ConfigureAwait(true);
        return true;
    }

    /// <summary>How the document is given to the model now: the pages chosen, the mode, and whether pictures are read.</summary>
    public DocumentInputOptions Reading() => _options with { Mode = Mode, Pages = _range.Length == 0 ? null : _range, ReadsPictures = ReadsPictures };

    /// <summary>The document as it is given now (<see cref="Reading"/>); it stays this one's to close, so read it while a <see cref="Hold"/> lasts.</summary>
    /// <exception cref="InvalidOperationException">It is not open.</exception>
    public DocumentInput Input() => (_input ?? throw new InvalidOperationException($"{Name} is not open.")).With(Reading());

    /// <summary>Keeps the document open until what is returned is disposed, whatever becomes of it meanwhile; null when it is closed.</summary>
    public IDisposable? Hold()
    {
        lock (_gate)
        {
            if (_closed || _input is null)
            {
                return null;
            }

            _holds++;
            return new Holding(this);
        }
    }

    /// <summary>
    /// Shows <paramref name="page"/> as the model will be given it: its text, its picture (shrunk for the screen) or why it is
    /// left out, read on a worker thread; another page asked for meanwhile takes its place. True when it is shown.
    /// </summary>
    public async Task<bool> SelectAsync(DocumentPageEntry page)
    {
        ArgumentNullException.ThrowIfNull(page);
        using var hold = Hold();
        if (hold is null)
        {
            return false;
        }

        int turn = ++_turn;
        SelectedPage = page;
        IsBusy = true;
        Error = "";
        try
        {
            var options = Reading() with { MaxPages = 0 };
            bool shows = HasPreview;
            var (read, preview, took) = await Task.Run(() =>
            {
                long start = Stopwatch.GetTimestamp();
                var one = One(page.Number, options);
                var time = Stopwatch.GetElapsedTime(start);
                return (one, shows && one.Picture is { } picture ? Photos.Preview(picture, _previewPixels) : null, time);
            }).ConfigureAwait(true);
            if (turn != _turn)
            {
                return false;
            }

            PreviewText = read.Text ?? "";
            PreviewSource = preview?.Source();
            PreviewNote = Describe(read);
            await (PageRead?.Invoke(read, took) ?? Task.CompletedTask).ConfigureAwait(true);
            return true;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            if (turn == _turn && e is not OperationCanceledException)
            {
                (PreviewText, PreviewSource, PreviewNote) = ("", null, "");
                Error = $"Page {page.Title} could not be read: {e.Message}";
            }

            return false;
        }
        finally
        {
            if (turn == _turn)
            {
                IsBusy = false;
            }
        }
    }

    /// <summary>Closes the document (and removes the app's copy of its file) when the last work on it ends.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_closed)
            {
                return;
            }

            _closed = true;
            _wanted.Clear();
            _closing.Cancel();
            if (_holds > 0)
            {
                return;                                                          // the last one holding it closes it
            }
        }

        Close();
    }

    // A page's picture wanted by the strip: drawn by one worker, the one asked for last first (it is what is looked at).
    internal void Want(DocumentPageEntry page)
    {
        lock (_gate)
        {
            if (_closed || _input is null || page.IsWanted)
            {
                return;
            }

            page.IsWanted = true;
            _wanted.Add(page);
            if (_wanted.Count > MostWanted)
            {
                _wanted[0].IsWanted = false;
                _wanted.RemoveAt(0);
            }

            if (_drawing)
            {
                return;
            }

            _drawing = true;
            _holds++;
        }

        _ = Task.Run(Draw);
    }

    // A page chosen or taken out on the strip: the ranges written again.
    internal void OnToggled()
    {
        ChosenCount = _pages.Count(static p => p.IsChosen);
        _none = ChosenCount == 0;
        RangeError = "";
        _range = _none || ChosenCount == _pages.Count ? "" : DocumentPageRanges.Format(_pages.Where(static p => p.IsChosen).Select(static p => p.Number));
        OnPropertyChanged(nameof(PageRange));
        Changed();
    }

    private void ChooseNone()
    {
        foreach (var page in _pages)
        {
            page.Mark(false);
        }

        OnToggled();
    }

    private void Choose(IReadOnlyList<(int First, int Last)> ranges)
    {
        var chosen = new bool[_pages.Count];
        foreach (var (first, last) in ranges)
        {
            chosen.AsSpan(first - 1, last - first + 1).Fill(true);
        }

        int count = 0;
        for (int i = 0; i < chosen.Length; i++)
        {
            _pages[i].Mark(chosen[i]);
            count += chosen[i] ? 1 : 0;
        }

        ChosenCount = count;
    }

    private void Changed()
    {
        Summary = !IsOpen ? "" : string.Create(CultureInfo.InvariantCulture, $"{PageCount:N0} page{(PageCount == 1 ? "" : "s")}")
            + (ChosenCount == PageCount ? "" : string.Create(CultureInfo.InvariantCulture, $", {ChosenCount:N0} chosen"));
        OnPropertyChanged(nameof(ChosenCount));
        OnPropertyChanged(nameof(Problem));
    }

    // The page shown read again: what it is given as has changed.
    private Task Again() => SelectedPage is { } page && IsOpen ? SelectAsync(page) : Task.CompletedTask;

    // One page read with `options`, on the calling thread.
    private DocumentInputPage One(int number, DocumentInputOptions options) =>
        _input!.With(options with { Pages = number.ToString(CultureInfo.InvariantCulture) }).Read(_closing.Token).First();

    private static string Describe(DocumentInputPage page)
    {
        string given = (page.Text, page.Picture) switch
        {
            ({ } text, null) => string.Create(CultureInfo.InvariantCulture, $"its text, {text.Length:N0} characters"),
            (null, { } picture) => string.Create(CultureInfo.InvariantCulture, $"its picture, {picture.Width:N0} x {picture.Height:N0}"),
            ({ } text, { } picture) => string.Create(CultureInfo.InvariantCulture, $"its text, {text.Length:N0} characters, and its picture, {picture.Width:N0} x {picture.Height:N0}"),
            _ => "nothing",
        };
        return $"Page {page.Number.ToString(CultureInfo.InvariantCulture)}: {given}" + string.Concat(page.Notes.Select(static n => $" · {n.Detail}"));
    }

    // On a worker thread: the pictures the strip asked for, one after another until none is wanted.
    private void Draw()
    {
        var options = _options with
        {
            Mode = DocumentInputModes.Images, ReadsPictures = true, LongestSide = ThumbnailPixels, ImageFormat = ImageSettings.Png, MaxPages = 0, MaxTotalPixels = 0,
        };
        while (true)
        {
            DocumentPageEntry page;
            lock (_gate)
            {
                if (_closed || _wanted.Count == 0)
                {
                    _drawing = false;
                    break;
                }

                page = _wanted[^1];
                _wanted.RemoveAt(_wanted.Count - 1);
            }

            ImageSource? picture = null;
            string problem = "";
            try
            {
                var drawn = One(page.Number, options);
                if (drawn.Image is { } image)
                {
                    byte[] png = image.Data.ToArray();
                    picture = ImageSource.FromStream(() => new MemoryStream(png, writable: false));
                }
                else
                {
                    problem = drawn.Notes is [{ } why, ..] ? why.Detail : "not drawn";
                }
            }
            catch (OperationCanceledException)
            {
                continue;                                                        // closed: the loop ends
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                problem = e.Message;
            }

            lock (_gate)
            {
                page.IsWanted = false;
                if (picture is not null)
                {
                    _drawn.Enqueue(page);
                    if (_drawn.Count > KeptThumbnails)
                    {
                        _drawn.Dequeue().Forget();
                    }
                }
            }

            Post(() => page.Show(picture, problem));
        }

        Release();
    }

    private void Release()
    {
        lock (_gate)
        {
            if (--_holds > 0 || !_closed)
            {
                return;
            }
        }

        Close();
    }

    private void Close()
    {
        _document?.Dispose();
        _closing.Dispose();
        if (File.IsCopy)
        {
            DocumentFiles.Remove(File.Path);
        }
    }

    private void Post(Action action)
    {
        var dispatcher = _dispatcher ?? Application.Current?.Dispatcher;
        if (dispatcher is null || !dispatcher.IsDispatchRequired)
        {
            action();
        }
        else
        {
            dispatcher.Dispatch(action);
        }
    }

    private sealed class Holding(DocumentViewModel document) : IDisposable
    {
        private DocumentViewModel? _document = document;

        public void Dispose() => Interlocked.Exchange(ref _document, null)?.Release();
    }
}
