// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Runtime.ExceptionServices;
using Idrak.Imaging.Measures;

namespace Idrak.Imaging;

/// <summary>How pages are measured (<see cref="PageMeasurer"/>).</summary>
public sealed record PageMeasurerOptions
{
    private readonly double _imageShare = 0.5, _imageCover = 0.5, _imageWriting = 1;
    private readonly float _dpi = new DocumentDrawOptions().Dpi, _mostDpi = 600;
    private readonly long _memory;
    private readonly int _workers, _pages;

    /// <summary>The measures run (<see cref="PageMeasures"/> names), in order; none given: every registered one that has what it needs (<see cref="IPageMeasure.Runs"/>) or is given settings.</summary>
    public IReadOnlyList<string> Measures { get; init; } = [];

    /// <summary>Each measure's own settings, by its name (<see cref="PageMeasures.ParseSettings"/>; the variable <see cref="PageMeasures.SettingsVariable"/>'s unless set).</summary>
    public IReadOnlyDictionary<string, IReadOnlyDictionary<string, string>> Settings { get; init; } =
        PageMeasures.ParseSettings(Environment.GetEnvironmentVariable(PageMeasures.SettingsVariable));

    /// <summary>What the statistics keep: the pages kept whole, the seed.</summary>
    public PageStatisticsOptions Statistics { get; init; } = new();

    /// <summary>How many pages are measured, chosen over all of the inputs by the seed; 0, the default: every page.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative.</exception>
    public int Pages
    {
        get => _pages;
        init => _pages = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(Pages), value, "The pages measured are 0 (all of them) or more.");
    }

    /// <summary>Pages measured at once; 0, the default: one per processor (<see cref="ComputeResources.MaxCpuThreads"/>).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative.</exception>
    public int Workers
    {
        get => _workers;
        init => _workers = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(Workers), value, "The pages measured at once are 0 (one per processor) or more.");
    }

    /// <summary>The password of encrypted documents; null for none.</summary>
    public string? Password { get; init; }

    /// <summary>The resolution pages drawn by software are drawn at for the measures that read pixels, in dots per inch (<see cref="DocumentDrawOptions.DpiVariable"/>'s, else 150).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not from 1 to 9600.</exception>
    public float Dpi
    {
        get => _dpi;
        init => _dpi = value is >= 1f and <= 9600f ? value : throw new ArgumentOutOfRangeException(nameof(Dpi), value, "A resolution is 1 to 9600 dots per inch.");
    }

    /// <summary>The highest resolution a page of several images, or of an image that is turned, is drawn at (600 dots per inch); a page of one image is read as stored.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not from 1 to 9600.</exception>
    public float MostDpi
    {
        get => _mostDpi;
        init => _mostDpi = value is >= 1f and <= 9600f ? value : throw new ArgumentOutOfRangeException(nameof(MostDpi), value, "A resolution is 1 to 9600 dots per inch.");
    }

    /// <summary>The share of a page its images cover from which on the page is an image (a scan) and not a page with a picture (0.5).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not above 0 and at most 1.</exception>
    public double ImageShare
    {
        get => _imageShare;
        init => _imageShare = value is > 0 and <= 1 ? value : throw new ArgumentOutOfRangeException(nameof(ImageShare), value, "The share of a page is above 0 and at most 1.");
    }

    /// <summary>
    /// How much of an image shows, on the mean, from which on it hides what is painted under it (0.5): its own opacity, that of
    /// the groups it is drawn in and its mask together. A paler one over a page (a watermark) hides nothing of it, and is no scan.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Not above 0 and at most 1.</exception>
    public double ImageCover
    {
        get => _imageCover;
        init => _imageCover = value is > 0 and <= 1 ? value : throw new ArgumentOutOfRangeException(nameof(ImageCover), value, "How much of an image shows is above 0 and at most 1.");
    }

    /// <summary>
    /// How much writing the images over a page hold, over that painted on them, from which on the page is an image with
    /// something painted over it (1: as many letters): with less, the page is drawn, on a letterhead or a picture. An image
    /// that has writing where text is painted over it (a scan under a layer of its own text) holds the page's writing too.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative or not finite.</exception>
    public double ImageWriting
    {
        get => _imageWriting;
        init => _imageWriting = value >= 0 && double.IsFinite(value) ? value : throw new ArgumentOutOfRangeException(nameof(ImageWriting), value, "How much writing is 0 or more.");
    }

    /// <summary>
    /// The bytes the pixels of the pages being measured may take together, with those of the pages before them not yet
    /// collected; 0, the default: 256 MB for each worker (a large colour scan while it is worked on), at most half of the
    /// memory free when the run starts. A page alone is always measured. The image decoders keep pooled buffers of their own
    /// beside it, more on more cores.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative.</exception>
    public long MemoryBytes
    {
        get => _memory;
        init => _memory = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(MemoryBytes), value, "A number of bytes is 0 (by the workers and the free memory) or more.");
    }

    /// <summary>Whether the statistics name the files measured (<see cref="PageStatistics.Sources"/>); false, the default: they hold no name.</summary>
    public bool NameFiles { get; init; }
}

/// <summary>How far measuring has come.</summary>
/// <param name="Counting">Whether the files' pages are still being counted (<paramref name="Done"/> files of <paramref name="Total"/>); else pages are measured.</param>
/// <param name="Done">The files counted, or the pages measured.</param>
/// <param name="Total">All of them.</param>
/// <param name="Skipped">The files and pages left out so far.</param>
/// <param name="Elapsed">The time so far.</param>
public readonly record struct PageMeasurerProgress(bool Counting, long Done, long Total, int Skipped, TimeSpan Elapsed);

/// <summary>What measuring gave.</summary>
/// <param name="Statistics">The statistics.</param>
/// <param name="Skips">The files and pages left out, each with why, for the person who runs it (the first 100): these name files and are no part of the statistics.</param>
/// <param name="Elapsed">The time it took.</param>
public sealed record PageMeasurerResult(PageStatistics Statistics, IReadOnlyList<string> Skips, TimeSpan Elapsed);

/// <summary>
/// Measures the pages of images and documents (<see cref="PageMeasures"/>) into <see cref="PageStatistics"/>: files, and folders with
/// all their folders. Pages are measured on every core and gathered in the files' order, so the same inputs give the same
/// statistics on any machine; what is held at a time is a few pages for each core, however many there are. A file or page
/// that cannot be read is left out, counted with why, and named in the result alone.
/// </summary>
public static class PageMeasurer
{
    // The reasons named in the result, at most.
    private const int MostSkips = 100;

    /// <summary>The files of <paramref name="inputs"/> that hold pages, in order: each file given, and a folder's images and documents, its folders' too, by their path in it.</summary>
    /// <exception cref="FileNotFoundException">An input that is not there.</exception>
    public static IReadOnlyList<string> Files(IReadOnlyList<string> inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        var files = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (string input in inputs)
        {
            if (Directory.Exists(input))
            {
                var all = Directory.EnumerateFiles(input, "*", new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true })
                    .Where(f => ImageCodecs.CanDecode(f) || DocumentFormats.CanOpen(f)).Select(f => (Path: f, Name: Path.GetRelativePath(input, f).Replace('\\', '/'))).ToList();
                all.Sort((a, b) => string.CompareOrdinal(a.Name, b.Name));
                files.AddRange(all.Select(f => f.Path).Where(f => seen.Add(Path.GetFullPath(f))));
            }
            else if (File.Exists(input))
            {
                if (seen.Add(Path.GetFullPath(input)))
                {
                    files.Add(input);
                }
            }
            else
            {
                throw new FileNotFoundException($"{input} is not there.", input);
            }
        }

        return files;
    }

    /// <summary>Measures the pages of <paramref name="inputs"/> (files and folders).</summary>
    /// <exception cref="FileNotFoundException">An input that is not there.</exception>
    /// <exception cref="InvalidDataException">No page could be measured; the message says why the first was not.</exception>
    /// <exception cref="ArgumentException">A setting a measure does not take, or settings of a measure that is not run.</exception>
    /// <exception cref="NotRegisteredException">A measure that is not registered.</exception>
    public static PageMeasurerResult Measure(IReadOnlyList<string> inputs, PageMeasurerOptions? options = null, IProgress<PageMeasurerProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new PageMeasurerOptions();
        var run = new Run(Files(inputs), Measures(options), options, progress, cancellationToken);
        return run.All();
    }

    /// <summary>What the measure <paramref name="measure"/> says of <paramref name="page"/>.</summary>
    /// <exception cref="NotRegisteredException">It is not registered.</exception>
    /// <exception cref="ArgumentException">A setting it does not take.</exception>
    public static MeasuredRows Measure(MeasuredPage page, string measure, IReadOnlyDictionary<string, string>? settings = null)
    {
        ArgumentNullException.ThrowIfNull(page);
        var kind = PageMeasures.Get(measure);
        var rows = new MeasuredRows(kind.Columns);
        kind.Measure(page, kind.Read(settings ?? PageOptions.None), rows);
        return rows;
    }

    /// <summary>Page <paramref name="index"/> of <paramref name="document"/> as the measures see it.</summary>
    /// <exception cref="InvalidDataException">The page cannot be read.</exception>
    public static MeasuredPage Page(IDocument document, int index, PageMeasurerOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(document);
        return DocumentPagePixels.Page(document.ReadPage(index, DocumentParts.All), options ?? new PageMeasurerOptions(), null, document);
    }

    /// <summary>An image as the measures see it.</summary>
    /// <param name="image">The page's pixels.</param>
    /// <param name="stored">The image as its file stores it, or null when there is no file.</param>
    public static MeasuredPage Page(ImageData image, StoredPageImage? stored = null)
    {
        ArgumentNullException.ThrowIfNull(image);
        return new MeasuredPage(MeasuredPageSource.Image, null, () => image) { Stored = stored ?? new StoredPageImage(DocumentImage.Raw, image.Width, image.Height, () => default) };
    }

    // The measures a run asks, each with its settings.
    private static (IPageMeasure Measure, PageMeasureSettings Settings)[] Measures(PageMeasurerOptions options)
    {
        var names = options.Measures.Count > 0 ? options.Measures : [.. PageMeasures.Names];
        var measures = names.Distinct(StringComparer.OrdinalIgnoreCase).Select(n => PageMeasures.Get(n)).ToArray();
        if (options.Settings.Keys.FirstOrDefault(k => !Array.Exists(measures, m => m.Name.Equals(k, StringComparison.OrdinalIgnoreCase))) is { } unused)
        {
            _ = PageMeasures.Get(unused);
            throw new ArgumentException($"Settings are given for the page measure {unused}, which is not run (run: {string.Join(", ", measures.Select(m => m.Name))}).");
        }

        var run = new List<(IPageMeasure, PageMeasureSettings)>(measures.Length);
        foreach (var measure in measures)
        {
            var given = options.Settings.FirstOrDefault(s => measure.Name.Equals(s.Key, StringComparison.OrdinalIgnoreCase)).Value;
            var settings = measure.Read(given ?? PageOptions.None);
            if (options.Measures.Count > 0 || given is { Count: > 0 } || measure.Runs(settings))
            {
                run.Add((measure, settings));
            }
        }

        return [.. run];
    }

    // One run: the files and their pages, the workers that measure them, and the statistics they are added to in order.
    private sealed class Run
    {
        // The memory for each worker's pixels when none is asked: a large colour scan while it is worked on, and as much again.
        private const long AWorker = 256L << 20;

        private readonly IReadOnlyList<string> _files;
        private readonly (IPageMeasure Measure, PageMeasureSettings Settings)[] _measures;
        private readonly PageMeasurerOptions _options;
        private readonly IProgress<PageMeasurerProgress>? _progress;
        private readonly CancellationToken _cancellation;
        private readonly DocumentOptions _documents;
        private readonly bool _pixels;
        private readonly int _workers;
        private readonly Stopwatch _watch = Stopwatch.StartNew();
        private readonly PageStatisticsBuilder _statistics;
        private readonly List<string> _skips = [];
        private readonly object _gate = new();
        private readonly PixelMemory _memory;

        private long[] _first = [];                                              // each file's first page among all
        private long[]? _chosen;                                                 // the pages to measure when not all are, in order
        private Opened?[] _open = [];
        private int[] _left = [];                                                // each file's pages still to measure
        private int _skipped, _file;
        private long _total, _found, _taken, _added;
        private MeasuredRows[]?[] _done = [];                                    // the pages measured and not yet added, by their place in the window
        private bool[] _ready = [];
        private ExceptionDispatchInfo? _failed;

        public Run(IReadOnlyList<string> files, (IPageMeasure, PageMeasureSettings)[] measures, PageMeasurerOptions options, IProgress<PageMeasurerProgress>? progress, CancellationToken cancellation)
        {
            (_files, _measures, _options, _progress, _cancellation) = (files, measures, options, progress, cancellation);
            _documents = new DocumentOptions { Password = options.Password };
            _pixels = Array.Exists(_measures, m => (m.Measure.Reads & PageMeasureReads.Images) != 0);
            _workers = options.Workers > 0 ? options.Workers : ComputeResources.MaxCpuThreads;
            _statistics = new PageStatisticsBuilder([.. _measures.Select(m => m.Measure)], options.Statistics);
            long memory = options.MemoryBytes > 0 ? options.MemoryBytes : Math.Min(_workers * AWorker, (Device.Cpu.Backend.AvailableMemory() ?? GC.GetGCMemoryInfo().TotalAvailableMemoryBytes) / 2);
            _memory = new PixelMemory(options.MemoryBytes == 0 && ComputeResources.CpuMemoryLimit is { } limit ? Math.Min(memory, limit) : memory);
        }

        public PageMeasurerResult All()
        {
            if (_files.Count == 0)
            {
                throw new InvalidDataException($"No image and no document to measure ({string.Join(", ", ImageCodecs.Extensions.Concat(DocumentFormats.Extensions))}).");
            }

            Count();
            _done = new MeasuredRows[]?[_workers * 4];
            _ready = new bool[_done.Length];
            try
            {
                Parallel.For(0, _workers, new ParallelOptions { MaxDegreeOfParallelism = _workers }, _ => Work());
            }
            finally
            {
                Array.ForEach(_open, o => o?.Dispose());
            }

            _failed?.Throw();
            _cancellation.ThrowIfCancellationRequested();
            if (_statistics.Pages == 0)
            {
                throw new InvalidDataException($"No page could be measured: {(_skips.Count > 0 ? _skips[0] : "the documents have no pages")}{(_skipped > 1 ? $" (and {_skipped - 1} more left out)" : "")}");
            }

            return new PageMeasurerResult(_statistics.Build(_files.Count, _found, _options.NameFiles ? _files : null), _skips, _watch.Elapsed);
        }

        // The pages each file holds: what says how far the run is, and what a number of pages is chosen from.
        private void Count()
        {
            var pages = new int[_files.Count];
            var problems = new Exception?[_files.Count];
            int counted = 0;
            Parallel.For(0, _files.Count, new ParallelOptions { MaxDegreeOfParallelism = _workers, CancellationToken = _cancellation }, f =>
            {
                try
                {
                    pages[f] = 1;
                    if (IsDocument(_files[f]))
                    {
                        using var document = DocumentFormats.Open(_files[f], _documents);
                        pages[f] = document.PageCount;
                    }
                }
                catch (Exception e) when (IsUnreadable(e))
                {
                    (pages[f], problems[f]) = (0, e);
                }

                _progress?.Report(new PageMeasurerProgress(true, Interlocked.Increment(ref counted), _files.Count, 0, _watch.Elapsed));
            });

            _first = new long[_files.Count + 1];
            for (int f = 0; f < _files.Count; f++)
            {
                _first[f + 1] = _first[f] + pages[f];
                if (problems[f] is { } problem)
                {
                    Skip(problem, _files[f], "file");
                }
            }

            _found = _total = _first[^1];
            _left = pages;
            _open = new Opened?[_files.Count];
            if (_options.Pages > 0 && _options.Pages < _total)
            {
                Choose();
            }
        }

        // As many pages as asked, the first in the order the seed gives them; read in the files' order.
        private void Choose()
        {
            var queue = new PriorityQueue<long, ulong>(_options.Pages + 1);
            for (long page = 0; page < _found; page++)
            {
                ulong order = PageStatisticsBuilder.Order(_options.Statistics.Seed ^ 0x5EED, page);
                if (queue.Count < _options.Pages)
                {
                    queue.Enqueue(page, ulong.MaxValue - order);
                }
                else
                {
                    queue.EnqueueDequeue(page, ulong.MaxValue - order);
                }
            }

            _chosen = [.. queue.UnorderedItems.Select(p => p.Element).Order()];
            _total = _chosen.Length;
            Array.Clear(_left);
            int file = 0;
            foreach (long page in _chosen)
            {
                for (; page >= _first[file + 1]; file++)
                {
                }

                _left[file]++;
            }
        }

        // One worker: takes the next page, measures it, and adds every page that is next in order.
        private void Work()
        {
            while (true)
            {
                long at, page;
                int file;
                Opened? document;
                lock (_gate)
                {
                    while (_failed is null && !_cancellation.IsCancellationRequested && _taken < _total && _taken >= _added + _done.Length)
                    {
                        Monitor.Wait(_gate);
                    }

                    if (_failed is not null || _cancellation.IsCancellationRequested || _taken >= _total)
                    {
                        Monitor.PulseAll(_gate);
                        return;
                    }

                    at = _taken++;
                    page = _chosen is null ? at : _chosen[at];
                    for (; page >= _first[_file + 1]; _file++)
                    {
                    }

                    file = _file;
                    document = IsDocument(_files[file]) ? _open[file] ??= new Opened(_files[file], _documents) : null;
                }

                MeasuredRows[]? rows = null;
                Exception? problem = null;
                try
                {
                    rows = document is null ? Image(_files[file]) : Document(document.Document, (int)(page - _first[file]));
                }
                catch (Exception e) when (IsUnreadable(e))
                {
                    problem = e;
                }
                catch (Exception e)
                {
                    lock (_gate)
                    {
                        _failed ??= ExceptionDispatchInfo.Capture(e);
                        Monitor.PulseAll(_gate);
                    }

                    return;
                }

                Opened? finished = null;
                lock (_gate)
                {
                    if (problem is not null)
                    {
                        Skip(problem, document is null ? _files[file] : $"{_files[file]} page {page - _first[file] + 1}", document is null ? "file" : "page");
                    }

                    if (--_left[file] == 0)
                    {
                        (finished, _open[file]) = (_open[file], null);
                    }

                    (_done[at % _done.Length], _ready[at % _done.Length]) = (rows, true);
                    for (; _added < _taken && _ready[_added % _done.Length]; _added++)
                    {
                        long place = _added % _done.Length;
                        if (_done[place] is { } next)
                        {
                            _statistics.Add(_chosen is null ? _added : _chosen[_added], next);
                        }

                        (_done[place], _ready[place]) = (null, false);
                    }

                    _progress?.Report(new PageMeasurerProgress(false, _added, _total, _skipped, _watch.Elapsed));
                    Monitor.PulseAll(_gate);
                }

                finished?.Dispose();
            }
        }

        private MeasuredRows[] Image(string file)
        {
            var info = ImageCodecs.ReadInfo(file) ?? throw new InvalidDataException($"{file}: no image of the registered formats.");
            using var pixels = _memory.For((long)info.Width * info.Height, info.Channels);
            var page = new MeasuredPage(MeasuredPageSource.Image, null, () => pixels.Take(() => ImageCodecs.Decode(file)))
            {
                Stored = new StoredPageImage(info.Format, info.Width, info.Height, () => File.ReadAllBytes(file)),
            };
            if (_pixels)
            {
                _ = page.Pixels;                                               // an image that cannot be decoded is a page left out
            }

            return All(page);
        }

        private MeasuredRows[] Document(IDocument document, int index)
        {
            var content = document.ReadPage(index, DocumentParts.All);
            using var pixels = _memory.For(0, 3);
            return All(DocumentPagePixels.Page(content, _options, pixels, document));
        }

        private MeasuredRows[] All(MeasuredPage page)
        {
            var all = new MeasuredRows[_measures.Length];
            for (int m = 0; m < all.Length; m++)
            {
                var (measure, settings) = _measures[m];
                all[m] = new MeasuredRows(measure.Columns);
                try
                {
                    measure.Measure(page, settings, all[m]);
                }
                catch (Exception e) when (e is InvalidDataException or NotSupportedException && page.Source != MeasuredPageSource.Image)
                {
                    all[m].Unknown("the page's image cannot be read");
                }
            }

            return all;
        }

        private void Skip(Exception problem, string where, string what)
        {
            _skipped++;
            _statistics.Skip(Why(problem, what));
            if (_skips.Count < MostSkips)
            {
                string message = problem.Message;
                _skips.Add(message.StartsWith(where, StringComparison.Ordinal) || message.StartsWith(Path.GetFileName(where), StringComparison.Ordinal) ? message : $"{where}: {message}");
            }
        }

        // Why something was left out, in words that name nothing of it.
        private static string Why(Exception problem, string what) => problem switch
        {
            InvalidDataException when problem.Message.Contains("password", StringComparison.OrdinalIgnoreCase) => $"a {what} that needs a password",
            NotSupportedException => $"a {what} in a form that is not read",
            IOException or UnauthorizedAccessException => $"a {what} that cannot be opened",
            _ => $"a damaged {what}",
        };

        private static bool IsUnreadable(Exception e) => e is InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException;

        // Documents by their extension; a file of neither extension by its first bytes.
        private static bool IsDocument(string file) => DocumentFormats.CanOpen(file) || (!ImageCodecs.CanDecode(file) && ImageCodecs.ReadInfo(file) is null);
    }

    // A document open for the workers that measure its pages.
    private sealed class Opened(string file, DocumentOptions options) : IDisposable
    {
        private readonly Lazy<IDocument> _document = new(() => DocumentFormats.Open(file, options), LazyThreadSafetyMode.ExecutionAndPublication);

        public IDocument Document => _document.Value;

        public void Dispose()
        {
            if (_document.IsValueCreated)
            {
                _document.Value.Dispose();
            }
        }
    }
}
