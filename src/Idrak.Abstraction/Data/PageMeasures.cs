// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;

namespace Idrak.Abstraction.Data;

/// <summary>What a measure's column holds.</summary>
public enum MeasuredValueKind : byte
{
    /// <summary>A number (a size, a share, an angle).</summary>
    Number,

    /// <summary>A word: one of a set of kinds (a font's family, "scan" or "drawn", "portrait"). Never text read off the page.</summary>
    Word,
}

/// <summary>
/// A column of a measure's table (<see cref="IPageMeasure.Columns"/>): one thing it says of each row, a number or a word.
/// Kept in the statistics file with the values, so that a file is read and compared where the measure is not registered.
/// </summary>
public sealed record MeasuredColumn
{
    private readonly double _step = 0.01, _tolerance = double.NaN;

    /// <summary>The column <paramref name="name"/> of <paramref name="kind"/>.</summary>
    /// <param name="name">Its name: small letters, digits and '-'.</param>
    /// <param name="kind">What it holds.</param>
    /// <param name="summary">One line on what it says, for a person.</param>
    /// <exception cref="ArgumentException">The name holds something else, or there is no summary.</exception>
    public MeasuredColumn(string name, MeasuredValueKind kind, string summary)
    {
        PageMeasures.CheckName(name, "A column");
        ArgumentException.ThrowIfNullOrWhiteSpace(summary);
        (Name, Kind, Summary) = (name, kind, summary);
    }

    /// <summary>A column of numbers, in <paramref name="unit"/> ("pt", "share", "degrees"; "" for a plain number), told apart to <paramref name="step"/>.</summary>
    public static MeasuredColumn Number(string name, string unit, double step, string summary) => new(name, MeasuredValueKind.Number, summary) { Unit = unit, Step = step };

    /// <summary>A column of words; <paramref name="splits"/>: pages that differ in it are pages of different groups (<see cref="Splits"/>).</summary>
    public static MeasuredColumn Word(string name, string summary, bool splits = false) => new(name, MeasuredValueKind.Word, summary) { Splits = splits };

    /// <summary>Its name ("size").</summary>
    public string Name { get; }

    /// <summary>What it holds.</summary>
    public MeasuredValueKind Kind { get; }

    /// <summary>One line on what it says, for a person.</summary>
    public string Summary { get; }

    /// <summary>The unit of its numbers ("pt", "share", "degrees"), or "".</summary>
    public string Unit { get; init; } = "";

    /// <summary>The finest difference its distribution keeps apart (numbers; 0.01 unless set). A distribution with more steps than a file keeps is told in twos of them, then in fours.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not positive and finite.</exception>
    public double Step
    {
        get => _step;
        init => _step = value > 0 && double.IsFinite(value) ? value : throw new ArgumentOutOfRangeException(nameof(Step), value, "A column's step is more than 0.");
    }

    /// <summary>How far two numbers may lie apart and still count as the same when two statistics are compared (<see cref="Step"/> unless set).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative or not finite.</exception>
    public double Tolerance
    {
        get => double.IsNaN(_tolerance) ? _step : _tolerance;
        init => _tolerance = value >= 0 && double.IsFinite(value) ? value : throw new ArgumentOutOfRangeException(nameof(Tolerance), value, "A column's tolerance is 0 or more.");
    }

    /// <summary>
    /// Whether its words tell kinds of pages apart (words only): the pages kept whole (<see cref="PageStatistics.Samples"/>)
    /// are kept from every group of pages with the same words in such columns, so that a rare kind stays, with its share.
    /// For a column of few words ("scan", "drawn"), never one of names.
    /// </summary>
    public bool Splits { get; init; }
}

/// <summary>
/// One value of a row: a number, a word, <see cref="Unknown"/> (there is one, and it could not be measured, with why), or
/// <see cref="None"/> (the column says nothing of such a row: a drawn page has no scan resolution).
/// </summary>
public readonly struct MeasuredValue : IEquatable<MeasuredValue>
{
    private enum State : byte
    {
        None,
        Number,
        Word,
        Unknown,
    }

    private readonly State _state;
    private readonly double _number;
    private readonly string? _word;

    private MeasuredValue(State state, double number, string? word) => (_state, _number, _word) = (state, number, word);

    /// <summary>Nothing: the column does not apply to the row.</summary>
    public static MeasuredValue None => default;

    /// <summary>A value that could not be measured, and why ("an image names no fonts"): counted as unknown, never filled in.</summary>
    /// <param name="why">Why, in a few words that are the same for every such page (no name, number or text of the page).</param>
    public static MeasuredValue Unknown(string why)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(why);
        return new MeasuredValue(State.Unknown, 0, why);
    }

    /// <summary>A number.</summary>
    /// <exception cref="ArgumentException">Not finite.</exception>
    public static implicit operator MeasuredValue(double number) =>
        double.IsFinite(number) ? new MeasuredValue(State.Number, number, null) : throw new ArgumentException($"A measured number is finite, not {number.ToString(CultureInfo.InvariantCulture)}.", nameof(number));

    /// <summary>A word.</summary>
    public static implicit operator MeasuredValue(string word)
    {
        ArgumentException.ThrowIfNullOrEmpty(word);
        return new MeasuredValue(State.Word, 0, word);
    }

    /// <summary>Whether the column does not apply.</summary>
    public bool IsNone => _state == State.None;

    /// <summary>Whether it is a number.</summary>
    public bool IsNumber => _state == State.Number;

    /// <summary>Whether it is a word.</summary>
    public bool IsWord => _state == State.Word;

    /// <summary>Whether it could not be measured.</summary>
    public bool IsUnknown => _state == State.Unknown;

    /// <summary>The number.</summary>
    /// <exception cref="InvalidOperationException">It is none.</exception>
    public double Number => IsNumber ? _number : throw new InvalidOperationException($"{this} is no number.");

    /// <summary>The word.</summary>
    /// <exception cref="InvalidOperationException">It is none.</exception>
    public string Word => IsWord ? _word! : throw new InvalidOperationException($"{this} is no word.");

    /// <summary>Why it is unknown, or null.</summary>
    public string? Why => IsUnknown ? _word : null;

    /// <summary>The number, or <paramref name="fallback"/> when it is none.</summary>
    public double Or(double fallback) => IsNumber ? _number : fallback;

    /// <summary>The word, or <paramref name="fallback"/> when it is none.</summary>
    public string Or(string fallback) => IsWord ? _word! : fallback;

    /// <inheritdoc/>
    public bool Equals(MeasuredValue other) => _state == other._state && _number.Equals(other._number) && string.Equals(_word, other._word, StringComparison.Ordinal);

    /// <inheritdoc/>
    public override bool Equals(object? obj) => obj is MeasuredValue other && Equals(other);

    /// <inheritdoc/>
    public override int GetHashCode() => HashCode.Combine(_state, _number, _word);

    /// <summary>Whether two values are the same.</summary>
    public static bool operator ==(MeasuredValue left, MeasuredValue right) => left.Equals(right);

    /// <summary>Whether they differ.</summary>
    public static bool operator !=(MeasuredValue left, MeasuredValue right) => !left.Equals(right);

    /// <summary>The value for a person: "11.5", "scan", "unknown (why)", "-".</summary>
    public override string ToString() => _state switch
    {
        State.Number => _number.ToString("0.######", CultureInfo.InvariantCulture),
        State.Word => _word!,
        State.Unknown => $"unknown ({_word})",
        _ => "-",
    };
}

/// <summary>
/// What one measure says of one page: rows of its columns, each with a weight (how many characters are set in this font at
/// this size, one for a shape, one for the page). No row: the page has none of what is measured. A page the measure cannot
/// read at all says so (<see cref="Unknown"/>).
/// </summary>
public sealed class MeasuredRows
{
    private readonly List<double> _weights = [];
    private readonly List<MeasuredValue> _values = [];

    /// <summary>An empty table of <paramref name="columns"/>.</summary>
    public MeasuredRows(IReadOnlyList<MeasuredColumn> columns)
    {
        ArgumentNullException.ThrowIfNull(columns);
        Columns = columns.Count > 0 ? columns : throw new ArgumentException("A measure has at least one column.", nameof(columns));
    }

    /// <summary>The columns.</summary>
    public IReadOnlyList<MeasuredColumn> Columns { get; }

    /// <summary>How many rows there are.</summary>
    public int Count => _weights.Count;

    /// <summary>Why the page could not be measured (<see cref="Unknown"/>), or null when it was.</summary>
    public string? Why { get; private set; }

    /// <summary>Row <paramref name="row"/>'s weight.</summary>
    public double Weight(int row) => _weights[row];

    /// <summary>The weights of all rows together.</summary>
    public double TotalWeight
    {
        get
        {
            double sum = 0;
            foreach (double weight in _weights)
            {
                sum += weight;
            }

            return sum;
        }
    }

    /// <summary>Row <paramref name="row"/>'s value in column <paramref name="column"/> (an index into <see cref="Columns"/>).</summary>
    public MeasuredValue this[int row, int column]
    {
        get
        {
            ArgumentOutOfRangeException.ThrowIfNegative(column);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(column, Columns.Count);
            ArgumentOutOfRangeException.ThrowIfNegative(row);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, Count);
            return _values[row * Columns.Count + column];
        }
    }

    /// <summary>Row <paramref name="row"/>'s value in the column named <paramref name="column"/>; none when there is no such column (a file made by an older measure).</summary>
    public MeasuredValue Value(int row, string column) => IndexOf(column) is >= 0 and var index ? this[row, index] : MeasuredValue.None;

    /// <summary>The index of the column named <paramref name="column"/>, or -1.</summary>
    public int IndexOf(string column)
    {
        for (int c = 0; c < Columns.Count; c++)
        {
            if (string.Equals(Columns[c].Name, column, StringComparison.Ordinal))
            {
                return c;
            }
        }

        return -1;
    }

    /// <summary>Adds a row of <paramref name="weight"/>, one value a column in the columns' order.</summary>
    /// <exception cref="ArgumentException">A weight that is not above 0, another number of values than columns, or a value of the other kind than its column's.</exception>
    public void Add(double weight, params ReadOnlySpan<MeasuredValue> values)
    {
        if (!(weight > 0) || !double.IsFinite(weight))
        {
            throw new ArgumentException($"A row's weight is more than 0, not {weight.ToString(CultureInfo.InvariantCulture)}.", nameof(weight));
        }

        if (values.Length != Columns.Count)
        {
            throw new ArgumentException($"A row has one value for each of the {Columns.Count} columns ({string.Join(", ", Columns.Select(c => c.Name))}), not {values.Length}.", nameof(values));
        }

        for (int c = 0; c < values.Length; c++)
        {
            if (values[c].IsNumber && Columns[c].Kind != MeasuredValueKind.Number || values[c].IsWord && Columns[c].Kind != MeasuredValueKind.Word)
            {
                throw new ArgumentException($"The column {Columns[c].Name} holds {(Columns[c].Kind == MeasuredValueKind.Number ? "numbers" : "words")}, not {values[c]}.", nameof(values));
            }
        }

        if (Why is not null)
        {
            throw new InvalidOperationException($"The page was said to be unknown ({Why}): it has no rows.");
        }

        _weights.Add(weight);
        foreach (var value in values)
        {
            _values.Add(value);
        }
    }

    /// <summary>Says that the measure cannot read this page, and why: the page counts as unknown for it, and any row added is dropped.</summary>
    /// <param name="why">Why, in a few words that are the same for every such page.</param>
    public void Unknown(string why)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(why);
        Why = why;
        _weights.Clear();
        _values.Clear();
    }

    /// <summary>The rows as text, one a line: the weight, then the values.</summary>
    public override string ToString()
    {
        if (Why is not null)
        {
            return $"unknown ({Why})";
        }

        var text = new StringBuilder();
        for (int r = 0; r < Count; r++)
        {
            text.Append(r > 0 ? "\n" : "").Append(CultureInfo.InvariantCulture, $"{_weights[r]:0.######}:");
            for (int c = 0; c < Columns.Count; c++)
            {
                text.Append(c > 0 ? ", " : " ").Append(Columns[c].Name).Append(' ').Append(this[r, c]);
            }
        }

        return text.ToString();
    }
}

/// <summary>What a page's marks are made of, which says what can be measured on it.</summary>
public enum MeasuredPageSource : byte
{
    /// <summary>An image file: pixels alone.</summary>
    Image,

    /// <summary>A document's page that is an image (a scan), its text, if any, a hidden layer under it.</summary>
    Scan,

    /// <summary>A document's page drawn by software: text in its fonts, paths, pictures.</summary>
    Drawn,

    /// <summary>A document's page that is an image with text or drawings painted over it.</summary>
    Mixed,

    /// <summary>A document's page with nothing on it.</summary>
    Blank,
}

/// <summary>The image a page is, as its file stores it (an image file's bytes, or a scan's image inside a document): what its encoding alone tells (a JPEG's quality).</summary>
/// <param name="Encoding">The encoding's name (<see cref="ImageCodecs"/>' or <see cref="DocumentImage"/>'s: "jpeg", "png", "ccitt", "raw").</param>
/// <param name="Width">Its width in pixels.</param>
/// <param name="Height">Its height in pixels.</param>
/// <param name="Bytes">Reads the stored bytes (each call reads them again).</param>
public sealed record StoredPageImage(string Encoding, int Width, int Height, Func<ReadOnlyMemory<byte>> Bytes);

/// <summary>
/// A page as the measures see it: what a document says of it (<see cref="Content"/>), its pixels, and what one measure works
/// out that another needs too (<see cref="Shared{T}"/>), each worked out once and only when asked. Measures of one page run
/// one after another; what they read here is safe from several threads.
/// </summary>
public sealed class MeasuredPage
{
    private readonly Lazy<ImageData>? _pixels;
    private readonly Lazy<byte[]> _grey;
    private readonly ConcurrentDictionary<Type, Lazy<object>> _shared = new();

    /// <summary>A page of <paramref name="source"/>.</summary>
    /// <param name="source">What its marks are made of.</param>
    /// <param name="content">The page as its document gives it, read with every part; null for an image.</param>
    /// <param name="pixels">Decodes or draws its pixels, called at most once; null for a page of no pixels.</param>
    public MeasuredPage(MeasuredPageSource source, DocumentPage? content, Func<ImageData>? pixels = null)
    {
        if (content is null && source != MeasuredPageSource.Image)
        {
            throw new ArgumentNullException(nameof(content), $"A page of the source {source} comes with what its document says of it.");
        }

        (Source, Content) = (source, content);
        _pixels = pixels is null ? null : new Lazy<ImageData>(pixels, LazyThreadSafetyMode.ExecutionAndPublication);
        _grey = new Lazy<byte[]>(() => ToGrey(Pixels), LazyThreadSafetyMode.ExecutionAndPublication);
    }

    /// <summary>What its marks are made of.</summary>
    public MeasuredPageSource Source { get; }

    /// <summary>
    /// The document the page is of, to compare it with its other pages (what repeats from page to page: a header, a page
    /// number); null for an image. A measure may read any of its pages while it measures this one, from several threads
    /// at once; it keeps nothing that holds the document after that (what it works out for a whole document it holds weakly,
    /// by the document), as the document is closed when its last page is measured.
    /// </summary>
    public IDocument? Document { get; init; }

    /// <summary>The page as its document gives it (text runs with their fonts, paths, images, annotations); null for an image file.</summary>
    public DocumentPage? Content { get; }

    /// <summary>Pixels a point (1/72 inch) of <see cref="Pixels"/>, or 0 when nothing says how large the paper is (an image file).</summary>
    public float PixelsPerPoint { get; init; }

    /// <summary>
    /// The place in the document's content (<see cref="DocumentTextRun.Order"/>, <see cref="DocumentPath.Order"/>) from which on
    /// parts show: what comes before lies under images over the page. 0 where none hides any. A part after it may still lie
    /// under a later image: <see cref="Shows"/> asks for one part.
    /// </summary>
    public int PaintedFrom { get; init; }

    /// <summary>The images that hide what is painted under them, on a page they cover: where each lies and its place in the content. Empty on any other page.</summary>
    public IReadOnlyList<(DocumentBox Box, int Order)> Covers { get; init; } = [];

    /// <summary>
    /// Whether a part of the page's content shows: a run or a path at <paramref name="box"/> whose place in the content is
    /// <paramref name="order"/>. Not when images painted after it (<see cref="Covers"/>) lie over half of it or more.
    /// </summary>
    public bool Shows(DocumentBox box, int order)
    {
        // A line has no area of its own: as wide as the thinnest one drawn.
        const float Thin = 0.5f;
        var (left, top, right, bottom) = (box.X, box.Y, Math.Max(box.Right, box.X + Thin), Math.Max(box.Bottom, box.Y + Thin));
        double area = (double)(right - left) * (bottom - top), hidden = 0;
        foreach (var (cover, at) in Covers)
        {
            if (at > order)
            {
                hidden += Math.Max(0, Math.Min(right, cover.Right) - Math.Max(left, cover.X)) * (double)Math.Max(0, Math.Min(bottom, cover.Bottom) - Math.Max(top, cover.Y));
            }
        }

        return hidden < 0.5 * area;
    }

    /// <summary>The image the page is, as stored, for an image file and a scan of one image; null for any other page.</summary>
    public StoredPageImage? Stored { get; init; }

    /// <summary>Whether the page has pixels to read.</summary>
    public bool HasPixels => _pixels is not null;

    /// <summary>
    /// The page's pixels: an image file's, a scan's as stored, any other page drawn at the resolution the run asks. Decoded
    /// or drawn when first asked.
    /// </summary>
    /// <exception cref="InvalidOperationException">The page has none (<see cref="HasPixels"/>).</exception>
    /// <exception cref="InvalidDataException">The image is damaged.</exception>
    public ImageData Pixels => (_pixels ?? throw new InvalidOperationException("The page has no pixels.")).Value;

    /// <summary>The page's pixels as one byte of grey each (0 black to 255 white), row by row: worked out once for every measure.</summary>
    public ReadOnlyMemory<byte> Grey => _grey.Value;

    /// <summary>
    /// Something worked out from the page that several measures need (its ink's parts, its lines), made by
    /// <paramref name="make"/> on the first call of a <typeparamref name="T"/> and given to every later one. Keep what it
    /// holds small beside the pixels: it lives as long as the page.
    /// </summary>
    public T Shared<T>(Func<MeasuredPage, T> make) where T : class
    {
        ArgumentNullException.ThrowIfNull(make);
        return (T)_shared.GetOrAdd(typeof(T), static (_, state) => new Lazy<object>(() => state.make(state.page), LazyThreadSafetyMode.ExecutionAndPublication), (make, page: this)).Value;
    }

    // Grey as the image codecs' own conversion weighs it (ITU-R 601, in 16-bit fixed point).
    private static byte[] ToGrey(ImageData image)
    {
        int size = image.Width * image.Height, channels = image.Channels;
        var grey = new byte[size];
        if (image.TryGetPlanes(out var planes, out var levels) && IsBytes(levels.Span))
        {
            if (channels < 3)
            {
                planes[0].Span[..size].CopyTo(grey);
                return grey;
            }

            ReadOnlySpan<byte> red = planes[0].Span[..size], green = planes[1].Span[..size], blue = planes[2].Span[..size];
            for (int i = 0; i < grey.Length; i++)
            {
                grey[i] = (byte)((red[i] * 19595 + green[i] * 38470 + blue[i] * 7471 + 0x8000) >> 16);
            }

            return grey;
        }

        var pixels = image.Pixels.AsSpan();
        var first = pixels[..size];
        if (channels < 3)
        {
            for (int i = 0; i < grey.Length; i++)
            {
                grey[i] = (byte)Math.Clamp((int)(first[i] * 255f + 0.5f), 0, 255);
            }

            return grey;
        }

        ReadOnlySpan<float> second = pixels.Slice(size, size), third = pixels.Slice(2 * size, size);
        for (int i = 0; i < grey.Length; i++)
        {
            grey[i] = (byte)Math.Clamp((int)((0.299f * first[i] + 0.587f * second[i] + 0.114f * third[i]) * 255f + 0.5f), 0, 255);
        }

        return grey;
    }

    // Whether a plane's byte k stands for the level k / 255.
    private static bool IsBytes(ReadOnlySpan<float> levels)
    {
        if (levels.Length != 256)
        {
            return false;
        }

        for (int k = 0; k < levels.Length; k++)
        {
            if (MathF.Abs(levels[k] * 255f - k) > 0.01f)
            {
                return false;
            }
        }

        return true;
    }
}

/// <summary>What a measure reads of a page, so that a run decodes and draws no more than its measures need.</summary>
[Flags]
public enum PageMeasureReads
{
    /// <summary>What the document says of the page (<see cref="MeasuredPage.Content"/>): nothing for an image file.</summary>
    Content = 1,

    /// <summary>The page's pixels, where it is an image (an image file, a scan, an image with something over it).</summary>
    Images = 2,

    /// <summary>The page's pixels, also of a page drawn by software (drawn at the run's resolution).</summary>
    Pixels = 4 | Images,
}

/// <summary>A measure's settings, read once from its options (<see cref="IPageMeasure.Read"/>) and used for every page: a measure's own derive from this class.</summary>
public class PageMeasureSettings
{
    /// <summary>Settings of <paramref name="options"/> (none when null).</summary>
    public PageMeasureSettings(IReadOnlyDictionary<string, string>? options = null) => Options = options ?? PageOptions.None;

    /// <summary>The options as given, by key.</summary>
    public IReadOnlyDictionary<string, string> Options { get; }
}

/// <summary>
/// The settings a page drawn like a measured one gets: each measure of the measured page writes those its rows say
/// (<see cref="IPageMeasure.Set"/>), and the page is drawn with them (<c>idrak data synth --like</c>).
/// </summary>
public sealed class PageLikeness
{
    private readonly List<KeyValuePair<string, string>> _page = [];
    private readonly List<string> _scan = [], _shapes = [];
    private readonly List<PageLikenessFont> _fonts = [];
    private readonly List<PageLikenessParagraph> _paragraphs = [];
    private readonly SortedSet<string> _left = new(StringComparer.Ordinal);

    /// <summary>Settings for a page like <paramref name="sample"/>.</summary>
    /// <param name="sample">The measured page.</param>
    /// <param name="random">What a measure draws with where its rows leave a choice (the page's own seed).</param>
    /// <param name="pixelsPerPoint">The pixels a point of the page to draw, to turn sizes in points into pixels.</param>
    public PageLikeness(PageSample sample, Random random, float pixelsPerPoint)
    {
        ArgumentNullException.ThrowIfNull(sample);
        ArgumentNullException.ThrowIfNull(random);
        (Sample, Random, PixelsPerPoint) = (sample, random,
            pixelsPerPoint > 0 && float.IsFinite(pixelsPerPoint) ? pixelsPerPoint : throw new ArgumentOutOfRangeException(nameof(pixelsPerPoint), pixelsPerPoint, "Pixels a point are more than 0."));
    }

    /// <summary>The measured page: every measure's rows, so that one can read another's.</summary>
    public PageSample Sample { get; }

    /// <summary>What a measure draws with where its rows leave a choice.</summary>
    public Random Random { get; }

    /// <summary>The pixels a point of the page to draw.</summary>
    public float PixelsPerPoint { get; }

    /// <summary>The page settings (<c>--page KEY=VALUE,...</c>), in the order written; a key written again replaces the first.</summary>
    public IReadOnlyList<KeyValuePair<string, string>> PageSettings => _page;

    /// <summary>The scan steps (<see cref="ScanProfile"/>), in the order they are done.</summary>
    public IReadOnlyList<string> ScanSteps => _scan;

    /// <summary>The shape steps (<see cref="ShapeProfile"/>), in the order they are drawn.</summary>
    public IReadOnlyList<string> ShapeSteps => _shapes;

    /// <summary>The kinds of text the page has (its fonts, each at its sizes and colours), the most used first.</summary>
    public IReadOnlyList<PageLikenessFont> Fonts => _fonts;

    /// <summary>The page layout, by name; null: one of those the run names.</summary>
    public string? Layout { get; set; }

    /// <summary>Whether the page is grey; null: as the run says.</summary>
    public bool? Grey { get; set; }

    /// <summary>Whether the text the page will show runs right to left: shapes are then placed from the page's right side.</summary>
    public bool RightToLeft { get; init; }

    /// <summary>
    /// A shape step's place, <c>at=X:Y,size=W:H</c>, for a box where it lay on the measured page: shares of the page's width
    /// and height from its top-left corner. A step's X counts from the side the text starts at, which this takes into account.
    /// </summary>
    public string Place(double left, double top, double width, double height)
    {
        static double Share(double value) => double.IsFinite(value) ? Math.Clamp(value, 0, 1) : throw new ArgumentException("A shape's place is told in shares of the page.");
        (left, top) = (Share(left), Share(top));
        (width, height) = (Math.Min(Share(width), 1 - left), Math.Min(Share(height), 1 - top));
        static double Down(double value) => Math.Floor(value * 10_000 + 1e-6) / 10_000;        // place and size together stay on the page
        (left, top, width, height) = (Down(left), Down(top), Down(width), Down(height));
        double start = RightToLeft ? 1 - left - width : left;
        return string.Create(CultureInfo.InvariantCulture, $"at={Math.Max(0, start):0.####}:{top:0.####},size={width:0.####}:{height:0.####}");
    }

    /// <summary>The text the page will show (its first lines), for a setting that depends on it; "" when it is not known.</summary>
    public string Text { get; init; } = "";

    /// <summary>What finds, among the fonts a run has, the one the page's most used font (<see cref="Fonts"/>) is drawn in; null when a run has none.</summary>
    public Func<PageLikenessFont?, IFontFace?>? Faces { get; init; }

    /// <summary>
    /// The font the page is set in: the run's own of the name of the first of <see cref="Fonts"/>, or the one most like it;
    /// null when it is left to chance. For a measure whose setting depends on the font (a spacing in its line heights): one
    /// that comes after those that name fonts.
    /// </summary>
    public IFontFace? Face => Faces?.Invoke(_fonts.Count > 0 ? _fonts[0] : null);

    /// <summary>The number the page setting <paramref name="key"/> has so far, or null.</summary>
    public double? Setting(string key)
    {
        int at = _page.FindIndex(p => p.Key.Equals(key, StringComparison.OrdinalIgnoreCase));
        return at >= 0 && double.TryParse(_page[at].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) ? value : null;
    }

    /// <summary>A page setting, as <c>--page KEY=VALUE</c> gives it.</summary>
    public void Page(string key, string value)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(key);
        ArgumentNullException.ThrowIfNull(value);
        int at = _page.FindIndex(p => p.Key.Equals(key, StringComparison.OrdinalIgnoreCase));
        if (at >= 0)
        {
            _page[at] = KeyValuePair.Create(key, value);
        }
        else
        {
            _page.Add(KeyValuePair.Create(key, value));
        }
    }

    /// <summary>A page setting that is a number.</summary>
    public void Page(string key, double value) => Page(key, value.ToString("0.####", CultureInfo.InvariantCulture));

    /// <summary>A scan step after those before it, written as a scan profile writes it (<c>rotate=0.4</c>, <c>jpeg=72</c>).</summary>
    public void Scan(string step)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(step);
        _scan.Add(step);
    }

    /// <summary>A shape step after those before it, written as a shape profile writes it (<c>box,line=2</c>).</summary>
    public void Shape(string step)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(step);
        _shapes.Add(step);
    }

    /// <summary>What the page has that <see cref="Leave"/> said is not drawn, each once.</summary>
    public IReadOnlyCollection<string> Left => _left;

    /// <summary>
    /// Says that the page has something no setting draws (<paramref name="what"/>, a few words: "pictures"), so that the person
    /// who draws pages like it is told what they do not have, and on how many pages.
    /// </summary>
    public void Leave(string what)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(what);
        _left.Add(what);
    }

    /// <summary>
    /// Where the page's paragraphs stand, in the order they are read; empty where no measure says it. A page whose text runs on
    /// has its text in these places, as many lines in each.
    /// </summary>
    public IReadOnlyList<PageLikenessParagraph> Paragraphs => _paragraphs;

    /// <summary>A paragraph's place, read after those before it.</summary>
    public void Paragraph(PageLikenessParagraph paragraph)
    {
        ArgumentNullException.ThrowIfNull(paragraph);
        _paragraphs.Add(paragraph);
    }

    /// <summary>A font the page is set in: the run's font most like it is taken.</summary>
    public void Font(PageLikenessFont font)
    {
        ArgumentNullException.ThrowIfNull(font);
        _fonts.Add(font);
        _fonts.Sort((a, b) => b.Share.CompareTo(a.Share));
    }
}

/// <summary>Where a paragraph stands on a measured page (<see cref="PageLikeness.Paragraphs"/>), in shares of the page's width and height.</summary>
/// <param name="X">Its left edge.</param>
/// <param name="Base">Where its first line stands: its letters' foot.</param>
/// <param name="Width">How wide its longest line is.</param>
/// <param name="End">Where its last line stands.</param>
/// <param name="Lines">How many lines it has.</param>
/// <param name="Last">How far its last line runs, a share of its longest.</param>
public sealed record PageLikenessParagraph(double X, double Base, double Width, double End, int Lines, double Last)
{
    /// <summary>How it lies.</summary>
    public PageAlignment Alignment { get; init; }

    /// <summary>How large it is set, over the page's body.</summary>
    public double Scale { get; init; } = 1;

    /// <summary>Its weight (400 regular, 700 bold), or null when it is not known.</summary>
    public int? Weight { get; init; }

    /// <summary>Its colour, red, green and blue in [0, 1], or null when it is not known.</summary>
    public (float Red, float Green, float Blue)? Colour { get; init; }

    /// <summary>What stands in this place, where the page tells (one of <see cref="PageParts"/>' words: its page number, a line at its head or foot, a table's cell); null: running text.</summary>
    public string? Kind { get; init; }
}

/// <summary>A kind of text a measured page has: its font, with the size and the colour it is set in there.</summary>
/// <param name="Family">Its family as measured (letters and digits), or null when it is not known.</param>
/// <param name="Weight">Its weight (400 regular, 700 bold), or null when it is not known.</param>
/// <param name="Slanted">Whether its letters lean, or null when it is not known.</param>
/// <param name="Share">The share of the page's characters set in it.</param>
public sealed record PageLikenessFont(string? Family, int? Weight, bool? Slanted, double Share)
{
    /// <summary>What it looks like, as measured ("serif", "sans", "fixed", "script"), or null.</summary>
    public string? Look { get; init; }

    /// <summary>How wide its characters are set on the mean, a share of its size, or null.</summary>
    public double? Wide { get; init; }

    /// <summary>The size it is set at, in pixels per em of the page to draw, or null.</summary>
    public double? Size { get; init; }

    /// <summary>Its colour, red, green and blue in [0, 1], as near as the measure tells it, or null.</summary>
    public (float Red, float Green, float Blue)? Colour { get; init; }
}

/// <summary>
/// Measures one thing about pages (their fonts, their size, their shapes, their scan look): register one with
/// <see cref="PageMeasures.Register"/>. A measure is a table: its <see cref="Columns"/>, and for each page the rows it
/// adds. It says which settings of drawn pages its rows set, so that pages can be drawn like those measured. It holds no
/// state of its own and is called from several threads at once, each with a page.
/// <para>What a measure writes are numbers and words of its own; never text, names or pictures of the page (a font's family is the
/// one name the library's measures give).</para>
/// </summary>
public interface IPageMeasure : IConfigurableKind
{
    /// <summary>The table's columns, always the same ones.</summary>
    IReadOnlyList<MeasuredColumn> Columns { get; }

    /// <summary>What a row's weight counts, in the plural: "pages", "characters", "shapes".</summary>
    string Of { get; }

    /// <summary>What it reads of a page.</summary>
    PageMeasureReads Reads { get; }

    /// <summary>The settings of drawn pages its rows set, by name, for listings ("--fonts", "--page size", "--scan rotate"); none unless given.</summary>
    IReadOnlyList<string> Sets => [];

    /// <summary>Its settings from <paramref name="options"/> (keys ignore case), used for every page of a run.</summary>
    /// <exception cref="ArgumentException">A key it does not take, or a bad value; the message names it.</exception>
    PageMeasureSettings Read(IReadOnlyDictionary<string, string> options);

    /// <summary>
    /// Whether it has what it needs to say anything with <paramref name="settings"/>; yes unless given. One that has not (a
    /// measure of a model nobody gave) is left out of a run that names no measures; asked for by name, or given settings, it
    /// runs all the same and says what is unknown.
    /// </summary>
    bool Runs(PageMeasureSettings settings) => true;

    /// <summary>
    /// Adds to <paramref name="rows"/> what <paramref name="page"/> has: no row when it has none of it, and
    /// <see cref="MeasuredRows.Unknown"/> (or <see cref="MeasuredValue.Unknown"/> for one value) for what cannot be
    /// measured on it, never a guess or a default. The same page gives the same rows.
    /// </summary>
    void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows);

    /// <summary>Writes to <paramref name="page"/> the settings that draw a page like the one <paramref name="rows"/> were measured on; nothing unless given.</summary>
    void Set(MeasuredRows rows, PageLikeness page)
    {
    }
}

/// <summary>
/// The page measures, by name (ignoring case). Built in (Idrak.Imaging): "page" (<see cref="Page"/>: what pages are, their
/// size and turn), "fonts" (<see cref="Fonts"/>: the fonts, sizes and colours a document's text is set in), "characters"
/// (<see cref="Characters"/>: its scripts, digits and marks), "letters" (<see cref="Letters"/>: what an image's letters look
/// like), "layout" (<see cref="Layout"/>: margins, columns, lines and spacing) and "paragraphs" (<see cref="Paragraphs"/>:
/// where each paragraph stands, so that a page drawn like a measured one has its text in the same places). A package or
/// an app adds its own with <see cref="Register"/>, and every run measures it (<c>idrak data measure</c>); one registered
/// under a library name shadows the library's, which <see cref="Unregister"/> brings back, guarded by its
/// <see cref="SetPolicy">policy</see>.
/// <para>Also built in: "shapes" (<see cref="Shapes"/>: the shapes on a page, a row each) and "shape-counts"
/// (<see cref="ShapeCounts"/>: how many of each kind), and in Idrak.Vision "areas" (<see cref="Areas"/>: what a detector
/// the user gives names).</para>
/// <para>"look" (<see cref="Look"/>: how a scanned page looks, each effect as the scan step that draws it).</para>
/// </summary>
public static class PageMeasures
{
    /// <summary>"page": what a page is made of, its size, shape and turn.</summary>
    public const string Page = "page";

    /// <summary>"fonts": the fonts, sizes and colours a document's text is set in.</summary>
    public const string Fonts = "fonts";

    /// <summary>"layout": how a page's text lies on it: margins, columns, lines, spacing, alignment.</summary>
    public const string Layout = "layout";

    /// <summary>"paragraphs": where each paragraph of a page stands, a row each: its box, its lines, how it lies, its size and, as a document says them, its weight and colour.</summary>
    public const string Paragraphs = "paragraphs";

    /// <summary>"characters": what a document's text is written with: scripts, digits, marks.</summary>
    public const string Characters = "characters";

    /// <summary>"letters": what an image's letters look like: height, stroke, contrast, slant, joins, and the font most like them.</summary>
    public const string Letters = "letters";

    /// <summary>"shapes": the shapes on a page, a row each: what they are, their place, size, line and colours.</summary>
    public const string Shapes = "shapes";

    /// <summary>"shape-counts": how many shapes of each kind a page has, a column a kind.</summary>
    public const string ShapeCounts = "shape-counts";

    /// <summary>"areas" (Idrak.Vision): the areas a trained detector the user gives names on a page, a row each.</summary>
    public const string Areas = "areas";

    /// <summary>"look": how a scanned page looks, each effect as the scan step that draws it.</summary>
    public const string Look = "look";

    /// <summary>The variable holding the measures' settings where none are given (<c>MEASURE.KEY=VALUE,...</c>): "IDRAK_PAGE_MEASURES".</summary>
    public const string SettingsVariable = "IDRAK_PAGE_MEASURES";

    private static readonly KindTable<IPageMeasure> Table = new(nameof(PageMeasures), "Page measure",
        "add it with PageMeasures.Register, or reference a package that registers it",
        (slot, app, library) => new GuardedMeasure(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static PageMeasures() => LibraryDefaults.Ensure(typeof(PageMeasures));

    /// <summary>Registers <paramref name="measure"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    /// <exception cref="ArgumentException">Its name or a column's holds more than small letters, digits and '-', it has no column, or two of one name.</exception>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IPageMeasure measure)
    {
        ArgumentNullException.ThrowIfNull(measure);
        CheckName(measure.Name, "A page measure");
        ArgumentException.ThrowIfNullOrWhiteSpace(measure.Of);
        var twice = measure.Columns.GroupBy(c => c.Name, StringComparer.Ordinal).FirstOrDefault(g => g.Count() > 1);
        if (measure.Columns.Count == 0 || twice is not null)
        {
            throw new ArgumentException(twice is null ? $"The page measure {measure.Name} has no column." : $"The page measure {measure.Name} has two columns named {twice.Key}.", nameof(measure));
        }

        Table.Register(measure, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's measure <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The measure registered as <paramref name="name"/>, or null.</summary>
    public static IPageMeasure? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The measure registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IPageMeasure Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's measure <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IPageMeasure? Default(string name) => Table.Default(name);

    /// <summary>Who registered the measure <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>
    /// What happens when the app's measure <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set;
    /// <see cref="SlotPolicy.FallBack"/>: the library's measures the page, what it does not say unknown;
    /// <see cref="SlotPolicy.Shadow"/>: the library's rows are used, the app's compared with them on a sample of pages).
    /// </summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered measure as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    /// <summary>
    /// The measures' settings written <c>MEASURE.KEY=VALUE,...</c>, by measure: each measure's own options (the last of a
    /// key given twice wins).
    /// </summary>
    /// <exception cref="ArgumentException">An item with no measure before a '.'.</exception>
    public static IReadOnlyDictionary<string, IReadOnlyDictionary<string, string>> ParseSettings(string? settings)
    {
        var all = new Dictionary<string, IReadOnlyDictionary<string, string>>(StringComparer.OrdinalIgnoreCase);
        foreach (var (key, value) in PageOptions.Split(settings))
        {
            int dot = key.IndexOf('.', StringComparison.Ordinal);
            if (dot <= 0 || dot == key.Length - 1)
            {
                throw new ArgumentException($"A page measure's setting is written MEASURE.KEY=VALUE (measures: {string.Join(", ", Names)}), not '{key}'.");
            }

            string measure = key[..dot];
            if (!all.TryGetValue(measure, out var own))
            {
                all[measure] = own = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            }

            ((Dictionary<string, string>)own)[key[(dot + 1)..]] = value;
        }

        return all;
    }

    // A measure's and a column's name, as files and settings write it.
    internal static void CheckName(string name, string what)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        foreach (char c in name)
        {
            if (c is not (>= 'a' and <= 'z' or >= '0' and <= '9' or '-'))
            {
                throw new ArgumentException($"{what}'s name holds small letters, digits and '-', not '{name}'.", nameof(name));
            }
        }
    }

    // An app's measure over the library's of the same name: its columns are the app's, and a library's row stands under
    // those of the same name and kind.
    private sealed class GuardedMeasure(Slot slot, IPageMeasure app, IPageMeasure library) : IPageMeasure
    {
        private sealed class Settings(PageMeasureSettings app, PageMeasureSettings? library, IReadOnlyDictionary<string, string> options) : PageMeasureSettings(options)
        {
            public PageMeasureSettings App => app;

            public PageMeasureSettings? Library => library;
        }

        public string Name => app.Name;

        public string Summary => app.Summary;

        public IReadOnlySet<string> Keys => app.Keys;

        public IReadOnlyList<MeasuredColumn> Columns => app.Columns;

        public string Of => app.Of;

        public PageMeasureReads Reads => app.Reads | library.Reads;

        public IReadOnlyList<string> Sets => app.Sets;

        public PageMeasureSettings Read(IReadOnlyDictionary<string, string> options)
        {
            var own = app.Read(options);
            PageMeasureSettings? theirs;
            try
            {
                theirs = library.Read(PageOptions.Only(options, library.Keys));
            }
            catch (ArgumentException)
            {
                theirs = null;
            }

            return new Settings(own, theirs, options);
        }

        public bool Runs(PageMeasureSettings settings) => app.Runs(settings is Settings own ? own.App : settings);

        public void Measure(MeasuredPage page, PageMeasureSettings settings, MeasuredRows rows)
        {
            ArgumentNullException.ThrowIfNull(rows);
            var (own, theirs) = settings is Settings g ? (g.App, g.Library) : (settings, settings);
            if (theirs is null)
            {
                app.Measure(page, own, rows);
                return;
            }

            var made = slot.Call(
                () =>
                {
                    var mine = new MeasuredRows(app.Columns);
                    app.Measure(page, own, mine);
                    return mine;
                },
                () =>
                {
                    var others = new MeasuredRows(library.Columns);
                    library.Measure(page, theirs, others);
                    return Under(app.Columns, others);
                },
                (a, b) => Comparisons.Exact(a.ToString(), b.ToString()));
            Copy(made, rows);
        }

        public void Set(MeasuredRows rows, PageLikeness page) => app.Set(rows, page);

        private static MeasuredRows Under(IReadOnlyList<MeasuredColumn> columns, MeasuredRows rows)
        {
            var under = new MeasuredRows(columns);
            var values = new MeasuredValue[columns.Count];
            for (int r = 0; r < rows.Count; r++)
            {
                for (int c = 0; c < values.Length; c++)
                {
                    int from = rows.IndexOf(columns[c].Name);
                    values[c] = from >= 0 && rows.Columns[from].Kind == columns[c].Kind ? rows[r, from] : MeasuredValue.Unknown("the library's measure does not say");
                }

                under.Add(rows.Weight(r), values);
            }

            if (rows.Why is { } why)
            {
                under.Unknown(why);
            }

            return under;
        }

        private static void Copy(MeasuredRows from, MeasuredRows to)
        {
            var values = new MeasuredValue[from.Columns.Count];
            for (int r = 0; r < from.Count; r++)
            {
                for (int c = 0; c < values.Length; c++)
                {
                    values[c] = from[r, c];
                }

                to.Add(from.Weight(r), values);
            }

            if (from.Why is { } why)
            {
                to.Unknown(why);
            }
        }
    }
}
