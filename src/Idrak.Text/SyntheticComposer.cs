// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Imaging;

namespace Idrak.Text;

/// <summary>A kind of text a composed page has: the measured one, the font it is drawn in, and whether that is the font it names.</summary>
internal sealed record ComposedKind(PageLikenessFont? Measured, IFontFace Face, bool Named, PageParagraph Style)
{
    /// <summary>The characters set in it.</summary>
    public long Characters { get; set; }
}

/// <summary>What a composed page says and how: its paragraphs with their styles, the shape profile that places them, and the page's height in pixels.</summary>
internal sealed record ComposedPage(IReadOnlyList<string> Body, IReadOnlyList<PageParagraph> Styles, string Shapes, double Height, IReadOnlyList<ComposedKind> Kinds, FlowRecord? From)
{
    // Which of the paragraphs is the page's number, and the zero of its digits; -1 on a page without one.
    public int NumberAt { get; init; } = -1;

    public int Zero { get; init; } = '0';

    /// <summary>A number in the digits whose zero is given.</summary>
    public static string Digits(int number, int zero) => string.Concat(number.ToString(CultureInfo.InvariantCulture).Select(d => char.ConvertFromUtf32(zero + d - '0')));

    /// <summary>The page with another number, where it has one.</summary>
    public ComposedPage Numbered(int number) => NumberAt < 0 ? this : this with { Body = [.. Body.Select((text, k) => k == NumberAt ? Digits(number, Zero) : text)] };
}

/// <summary>
/// Lays text on a page as a measured page's lies on it: its margins and columns, the line that stands apart at its head and
/// foot, paragraphs as long and as far apart, its share of headings and small text, each in its font, size and colour, as many
/// lines on as much of the page. The words are the text's, in its order: a heading is a piece of it that is short enough, and
/// what there is no room for stays for the next page.
/// </summary>
internal sealed class SyntheticComposer
{
    // A kind of text this much larger than the body's, or this much smaller, is a heading or small text; a colour this far
    // from the body's (the most any of red, green and blue differ by) is another colour.
    private const double Larger = 1.08, Smaller = 0.92, OtherColour = 0.2;

    // A kind like the body in size that has this share of the text is set in whole paragraphs, and not in headings alone.
    private const double Paragraphs = 0.25;

    // The most of the page's paragraphs that are headings, and the most of a line a heading takes.
    private const double MostHeadings = 0.5, HeadingLine = 1.05;

    // Columns of this share of the text are the page's own; less is a table's in it, which the shapes bring. More columns than
    // so many are a table's too.
    private const double RunningColumns = 0.6;
    private const int MostColumns = 3;

    // The least of the page's height that text is put in, and the characters a font's width is told by.
    private const double LeastBand = 0.02;
    private const int Compared = 200;

    private readonly PageLikeness _like;
    private readonly TextFlow _text;
    private readonly TextStyle _style;
    private readonly double _width, _height, _line;
    private readonly ComposedKind _body;
    private readonly IReadOnlyList<ComposedKind> _all;
    private readonly List<ComposedKind> _headings = [], _alike = [];
    private readonly ComposedKind? _small;
    private readonly Dictionary<IFontFace, double> _advances = [];
    private readonly string _some;
    private readonly MeasuredRows? _layout;
    private readonly PageAlignment _alignment;

    private readonly List<string> _said = [];
    private readonly List<PageParagraph> _styles = [];
    private readonly List<(double Left, double Top, double Width, double Height, int Lines)> _places = [];
    private FlowRecord? _from;

    // Whether the measured page has light words, which stand on its dark fillings.
    private readonly bool _bright;

    // The lines that stand alone, where they were set: an underline's.
    private readonly List<(double X, double Base, double Width, double Size)> _alones = [];

    // The headings still to come: after how many of the page's lines, in which kind.
    private readonly Queue<(double At, ComposedKind Kind)> _due = new();
    private int _headingLines;

    /// <param name="like">The measured page and what its measures set.</param>
    /// <param name="text">The text to take.</param>
    /// <param name="style">The body's text style, in the page's pixels.</param>
    /// <param name="width">The page's width in pixels.</param>
    /// <param name="height">Its height.</param>
    /// <param name="kinds">The page's kinds of text, the body's first.</param>
    /// <param name="characters">The characters the measured page shows, or 0 when it does not say.</param>
    public SyntheticComposer(PageLikeness like, TextFlow text, TextStyle style, double width, double height, IReadOnlyList<ComposedKind> kinds, double characters)
    {
        (_like, _text, _style, _width, _height, _body, _all) = (like, text, style, width, height, kinds[0], kinds);
        _line = TextColumn.LineDistance(style);
        _some = text.Ahead(Compared);
        _some = _some.Length > Compared ? _some[..Compared] : _some;
        _layout = like.Sample.Of(PageMeasures.Layout) is { Count: > 0 } rows ? rows : null;

        // A page's start is the side its own text starts at, whichever way the text to be set runs.
        string runs = Word("runs");
        bool rightward = runs.Length > 0 ? runs == "right-to-left" : like.RightToLeft;
        PageAlignment Of(string word) => word switch
        {
            "justified" => PageAlignment.Justify, "centred" => PageAlignment.Center, "left" when rightward => PageAlignment.End, "right" when !rightward => PageAlignment.End, _ => PageAlignment.Start,
        };
        _alignment = Of(Word("align"));
        _bright = like.Fonts.Any(f => f.Colour is { } colour && 0.299 * colour.Red + 0.587 * colour.Green + 0.114 * colour.Blue > 0.85);

        foreach (var kind in kinds.Skip(1))
        {
            double share = kind.Measured?.Share ?? 0, size = (kind.Style.Size ?? style.Size) / style.Size;
            if (size <= Smaller)
            {
                _small = _small is null || share > _small.Measured!.Share ? kind : _small;
            }
            else if (size < Larger && share >= Paragraphs)
            {
                _alike.Add(kind);
            }
            else if (size >= Larger || IsOther(kind))
            {
                _headings.Add(kind);
            }
        }

        Plan(characters);
    }

    /// <summary>The side margins, a share of the width, where they are not the measured page's; null: its own.</summary>
    public double? Margin { get; init; }

    /// <summary>How light the page's ground is, 0 black to 1 white.</summary>
    public double Ground { get; init; } = 1;

    /// <summary>The pixels the layout keeps clear at the page's edges, whatever its margins.</summary>
    public double Edge { get; init; }

    /// <summary>How paragraphs lie, where that is not as the measured page's; null: as those.</summary>
    public PageAlignment? Alignment { get; init; }

    /// <summary>Whether the text stands where the measured page's paragraphs do, where they are told and the text runs on.</summary>
    public bool InPlaces { get; init; }

    /// <summary>Whether a paragraph has the measured one's colour, and not the page's ink.</summary>
    public bool OwnColours { get; init; } = true;

    /// <summary>The smallest a cell's text is set, a share of the body's: a lower cell holds none.</summary>
    public double LeastSize { get; init; } = Readable;

    /// <summary>That share unless a setting says: what is read as well as the text around it.</summary>
    public const double Readable = 0.7;

    // Whether a kind of the body's size looks unlike it: another weight, another colour.
    private bool IsOther(ComposedKind kind)
    {
        bool Bold(ComposedKind k) => (k.Measured?.Weight ?? 400) >= 600;
        var (a, b) = (kind.Style.Colour ?? (0, 0, 0), _body.Style.Colour ?? (0, 0, 0));
        return Bold(kind) != Bold(_body) || Math.Max(Math.Abs(a.Red - b.Red), Math.Max(Math.Abs(a.Green - b.Green), Math.Abs(a.Blue - b.Blue))) >= OtherColour;
    }

    private double Number(string column, double otherwise) => _layout?.Value(0, column).Or(otherwise) ?? otherwise;

    private string Word(string column) => _layout?.Value(0, column) is { IsWord: true } word ? word.Word : "";

    // The share of a line's width a heading takes on the mean, where the text can be cut to it.
    private const double HeadingLength = 0.3;

    // How the headings lie over the page's lines: each kind as many as its share of the characters makes of lines as long as
    // headings are (of the text's own short pieces where it stays as it is), the largest first, spread evenly.
    private void Plan(double characters)
    {
        double lines = Math.Max(1, Number("lines", 30)), a = Math.Max(1, Number("paragraph-lines", 2)), wide = _width * (1 - Number("left", 0.1) - Number("right", 0.1));
        if (characters <= 0)
        {
            return;
        }

        if (_small is not null)
        {
            _lengths[_small] = Math.Min(Math.Max((_small.Measured?.Share ?? 0) * characters * 1.2, 8), 0.9 * PerLine(_small, wide));
        }

        if (_headings.Count == 0)
        {
            return;
        }

        double length = 0;
        int counted = 0;
        bool cuts = false;
        for (int k = 0; k < 40 && _text.Peek(k) is { } piece; k++)
        {
            cuts |= !piece.Closed;
            if (IsShort(piece.Text, _headings[0], 0.8 * wide))
            {
                (length, counted) = (length + piece.Text.Length, counted + 1);
            }
        }

        if (counted == 0 && !cuts)
        {
            return;                                                            // a text of long paragraphs alone has no headings
        }

        var all = new List<ComposedKind>();
        foreach (var kind in _headings.OrderByDescending(k => k.Style.Size ?? 0).ThenByDescending(k => k.Measured?.Share ?? 0))
        {
            double set = (kind.Measured?.Share ?? 0) * characters, per = PerLine(kind, wide), times = set / (cuts ? HeadingLength * per : length / counted);
            int count = (int)times + (_like.Random.NextDouble() < times - (int)times ? 1 : 0);
            all.AddRange(Enumerable.Repeat(kind, count));
            if (cuts && count > 0)
            {
                _lengths[kind] = Math.Min(Math.Max(set / count, 6), 0.9 * per);          // a narrow column may have room for fewer
            }
        }

        int most = Math.Max(1, (int)(MostHeadings * lines / a));
        _headingLines = Math.Min(all.Count, most);
        for (int k = 0; k < _headingLines; k++)
        {
            // The largest at the top, the others mixed over the rest.
            _due.Enqueue((k * lines / _headingLines, all[all.Count <= most ? k : k * all.Count / most]));
        }
    }

    // How many characters a line of its own has in a kind of text that comes in such lines.
    private readonly Dictionary<ComposedKind, double> _lengths = new(ReferenceEqualityComparer.Instance);

    // The characters of a line `width` pixels wide in a kind of text.
    private double PerLine(ComposedKind kind, double width)
    {
        if (!_advances.TryGetValue(kind.Face, out double advance))
        {
            string one = _some.Replace('\n', ' ');
            advance = one.Length == 0 ? 0.5 : TextLayout.Measure(one, _style with { Font = kind.Face, Size = 1, Features = null }) / one.Length;
            _advances[kind.Face] = advance;
        }

        return Math.Max(1, width / Math.Max(1e-3, advance * (kind.Style.Size ?? _style.Size)));
    }

    private bool IsShort(string text, ComposedKind kind, double width) => text.Length <= HeadingLine * PerLine(kind, width);

    /// <summary>The page: the text taken from the flow, and where it stands.</summary>
    public ComposedPage Compose()
    {
        // Text of whole paragraphs that stay as they are fits no other page's lines: it flows down the page.
        if (InPlaces && !_text.IsWhole && Enumerable.Range(0, 3).All(k => _text.Peek(k) is not { Closed: true }))
        {
            foreach (var paragraph in _like.Paragraphs)
            {
                FillPlace(paragraph);
            }
        }

        double page = _speaks ? _height : Flow();

        // The layout keeps an edge clear, and places its steps inside it. The measured shapes hold no text by themselves: what
        // stands in them has places of its own.
        var shapes = new StringBuilder();
        void Add(string step) => shapes.Append(shapes.Length > 0 ? "," : "").Append(step);
        foreach (string step in _like.ShapeSteps)
        {
            Add(ShapeProfiles.Resolve(step).Sample(0).Steps is [var one, ..] ? one.With("lines", "0").ToString() : step);
        }

        double Across(double at) => Math.Clamp((at - Edge) / (_width - 2 * Edge), 0, 1);
        double Down(double at) => Math.Clamp((at - Edge) / (page - 2 * Edge), 0, 1);
        int underlined = 0;
        foreach (var (x, y, w, tone) in Underlines("strike", -0.27))
        {
            Add(string.Create(CultureInfo.InvariantCulture, $"line,{_like.Place(Across(x), Down(y), Across(x + w) - Across(x), 0)},width=1{(tone < 0.97 ? $",tone={tone:0.##}" : "")},lines=0,as=strike-{++underlined}"));
        }

        underlined = 0;
        foreach (var (x, y, w, tone) in Underlines("underline", 0.16))
        {
            Add(string.Create(CultureInfo.InvariantCulture, $"line,{_like.Place(Across(x), Down(y), Across(x + w) - Across(x), 0)},width=1{(tone < 0.97 ? $",tone={tone:0.##}" : "")},lines=0,as=underline-{++underlined}"));
        }

        foreach (var (x, y, w, h, lines) in _places)
        {
            double over = Down(y), aside = Across(x);
            Add(string.Create(CultureInfo.InvariantCulture, $"text,{_like.Place(aside, over, Across(x + w) - aside, Math.Max(Down(y + Math.Max(h, 2 * _style.Size)) - over, 0.001))},lines={lines},valign=top"));
        }

        return new ComposedPage(_said, _styles, shapes.ToString(), page, [_body, .. _headings, .. _alike, .. _small is null ? [] : new[] { _small }], _from) { NumberAt = _numberAt, Zero = _zero };
    }

    // A paragraph where the measured page has one: as many lines as wide, the last one running as far, in the kind of text most
    // like it. What the flow has more of stays for the next place.
    private void FillPlace(PageLikenessParagraph place)
    {
        // (The layout keeps the page's edges clear: what stands on one starts beside it, with the room that leaves.)
        double size = _style.Size * place.Scale, x = Math.Max(Edge, place.X * _width), width = Math.Min(_width - Edge, (place.X + place.Width) * _width) - x, on = place.Base * _height;
        if (width <= 0)
        {
            return;
        }

        if (place.Kind == PageParts.PageNumber && _numberAt < 0)
        {
            Count(x + width / 2, on, size, place);
            return;
        }

        // (A page has one number: another place that looks like one is a line apart.)
        place = place.Kind == PageParts.PageNumber ? place with { Kind = on > _height / 2 ? PageParts.FootLine : PageParts.HeadLine } : place;

        if (width < 1.5 * size || _text.Take() is not { } piece)
        {
            return;
        }

        var kind = KindOf(place);
        var style = kind.Style with { Size = (float)size, Alignment = place.Lines == 1 && place.Alignment == PageAlignment.Justify ? PageAlignment.Start : place.Alignment };
        if (place.Lines > 1)
        {
            // As far apart as they stood: what is under them starts where it did.
            style = style with { Spacing = (float)(Math.Max((place.End - place.Base) * _height / (place.Lines - 1), LeastPitch * size) / _line) };
        }

        double light = LightAt(x + width / 2, on - 0.3 * size), own = Light(style.Colour);
        if (OwnColours && place.Colour is { } colour && (Math.Abs(Light(colour) - light) >= LeastContrast || OnPicture(x + width / 2, on - 0.3 * size)))
        {
            // (The ink's own black is the page's, however dark that is.)
            style = Math.Abs(Light(colour) - own) < SameInk && Spread(colour) < SameInk && Spread(style.Colour) < SameInk ? style : style with { Colour = colour };
        }
        else if (Math.Abs(light - own) < 0.35 || (light < Math.Min(Ground, 0.75) && _bright))
        {
            style = style with { Colour = light < 0.5 || (_bright && light < 0.75) ? (1, 1, 1) : (0, 0, 0) };
        }

        // As much of the text as its lines hold and a little more; then where its last line starts, and how far that runs.
        double per = PerLine(kind, width) * (kind.Style.Size ?? _style.Size) / size;
        var words = new StringBuilder(piece.Text);
        while (words.Length < (place.Lines + 1) * 1.15 * per && _text.Peek() is { Closed: false })
        {
            piece = _text.Take()!.Value;
            words.Append(' ').Append(piece.Text);
        }

        string text = words.ToString();
        TextColumn Set(string of, int lines) => TextColumn.Set([of], [style], _style, (float)width, rightToLeft: _like.RightToLeft, lines: lines);
        // (A word wider than the place is not parted: the text goes on with it in the next one. A little smaller, it may fit.)
        for (float least = style.Size!.Value * LeastShrunk; Set(text, place.Lines).Broken is not null && style.Size > least;)
        {
            style = style with { Size = style.Size * 0.95f };
        }

        int Held(int lines) => lines == 0 ? 0 : Set(text, lines) switch { { Broken: { } wide } => wide.Characters, { Paragraphs: 0 } column => column.Characters, _ => text.Length };
        int from = Held(place.Lines - 1), to = Held(place.Lines), end = from + (int)Math.Round((to - from) * (place.Lines == 1 ? 1 : place.Last));
        if (end < text.Length)
        {
            int cut = Parted(text, end <= from ? from : text.LastIndexOf(' ', Math.Min(end, text.Length - 1)) is > 0 and var space && space > from ? space : to);
            if (cut <= 0)
            {
                _text.Return(piece with { Text = text });                      // not one word has room here
                return;
            }

            _text.Return(piece with { Text = text[cut..].Trim() });
            text = text[..cut].Trim();
        }

        // The place is a little wider than its lines, at the side they end at, so that none breaks into one more there.
        var set = Set(text, int.MaxValue);
        double top = on - 0.7 * size, more = Math.Max(2, Wider * _width);
        if (Sound(set, x, top, place.Lines) is var sound && sound < place.Lines)
        {
            // Something stands there already: as many lines as have room, or none.
            _text.Return(piece with { Text = text });
            if (sound > 0)
            {
                FillPlace(place with { Lines = sound, Last = 1, End = place.Base + (place.End - place.Base) * (sound - 1) / (place.Lines - 1) });
            }

            return;
        }

        x -= style.Alignment == PageAlignment.Center ? more / 2 : _like.RightToLeft != (style.Alignment == PageAlignment.End) ? more : 0;
        width += more;
        Say(text, kind, style with { Kind = place.Kind ?? KindOf(kind, place, text) }, piece.From);
        foreach (var block in set.Blocks)
        {
            if (block.Block.Lines is [var alone])
            {
                _alones.Add((x + block.X + alone.Left, top + block.Y + alone.Baseline, alone.Width, block.Block.Style.Size));
            }
        }

        _lines.AddRange(LinesOf(set, x, top));
        _places.Add((x, top, width, Math.Max(set.Height, size), 1));
    }

    // The lines set so far where the measured page's paragraphs stand, as boxes of their letters.
    private readonly List<(double Left, double Top, double Right, double Bottom)> _lines = [];

    // How far a line's letters reach over its baseline and under it, in sizes.
    private const double Over = 0.8, Below = 0.3;

    private static IEnumerable<(double Left, double Top, double Right, double Bottom)> LinesOf(TextColumn set, double x, double top) =>
        set.Blocks.SelectMany(b => b.Block.Lines.Select(l => (x + b.X + l.Left, top + b.Y + l.Baseline - Over * b.Block.Style.Size, x + b.X + l.Left + l.Width, top + b.Y + l.Baseline + Below * b.Block.Style.Size)));

    // How many of a place's lines, from the first, stand on the page and on no line set before.
    private int Sound(TextColumn set, double x, double top, int lines)
    {
        int count = 0;
        foreach (var (left, over, right, under) in LinesOf(set, x, top))
        {
            if (under > _height || over < 0 || _lines.Exists(l => l.Left < right && l.Right > left && l.Top < under && l.Bottom > over))
            {
                return count;
            }

            count++;
        }

        return lines;
    }

    // Where a text is parted near `at`, never in the middle of a date or a number written with strokes and spaces.
    private static int Parted(string text, int at)
    {
        while (at > 0 && at < text.Length && TextLayout.IsInNumber(text, at))
        {
            at = text.LastIndexOf(' ', at - 1);
        }

        return Math.Max(0, at);
    }

    // What a paragraph in a place of running text is: a heading by its kind of text, where it is larger than the page's or stands
    // short on a line of its own; small print by its size; else as it begins.
    private string KindOf(ComposedKind kind, PageLikenessParagraph place, string text) =>
        _headings.Contains(kind) && (place.Scale >= Larger ? place.Lines <= 2 : place.Lines == 1 && place.Width <= ShortLine * _like.Paragraphs.Max(p => p.Width)) ? PageParts.Heading
            : place.Scale <= SmallPrint ? PageParts.SmallPrint : PageParts.OfParagraph(text);

    // A line that takes no more than this share of the page's widest is short.
    private const double ShortLine = 0.75;

    // Text of this size or less, over the body's, is small print.
    private const double SmallPrint = 0.8;

    /// <summary>The page's number, drawn where the measured page has its own.</summary>
    public int PageNumber { get; init; } = 1;

    // Whether anything of the text stands on the page; which of what it says is its number (-1: none), and the zero of that one's digits.
    private bool _speaks;
    private int _numberAt = -1, _zero = '0';

    // The page's number, its middle at `middle`, in the digits the measured page's text has most of.
    private void Count(double middle, double on, double size, PageLikenessParagraph? place = null)
    {
        if (_like.Sample.Of(PageMeasures.Characters) is { Why: null } rows)
        {
            double most = 0;
            for (int r = 0; r < rows.Count; r++)
            {
                if (rows.Value(r, "digits") is { IsWord: true } digits && digits.Word.Length > 0 && rows.Weight(r) > most && Rune.GetRuneAt(digits.Word, 0) is var first && Rune.GetNumericValue(first) == 0)
                {
                    (_zero, most) = (first.Value, rows.Weight(r));
                }
            }
        }

        string number = ComposedPage.Digits(PageNumber, _zero);
        var kind = place is null ? _small ?? _body : KindOf(place);
        var style = kind.Style with { Size = (float)size, Alignment = PageAlignment.Center, Kind = PageParts.PageNumber };
        double light = LightAt(middle, on - 0.3 * size);
        style = Math.Abs(light - Light(style.Colour)) < 0.35 ? style with { Colour = light < 0.5 ? (1, 1, 1) : (0, 0, 0) } : style;
        double width = (number.Length + 2) * size;
        _numberAt = _said.Count;
        Say(number, kind, style, null);
        _places.Add((middle - width / 2, on - 0.7 * size, width, size, 1));
    }

    // Whether a place stands on a picture that covers its box: what is written there is read in the colour it had.
    private bool OnPicture(double x, double y)
    {
        for (int k = 0; ShapeRows is { } rows && k < rows.Count; k++)
        {
            double Of(string column) => rows.Value(k, column).Or(0);
            if (rows.Value(k, "kind").Or("") == "picture" && rows.Value(k, "cover").Or(1) >= 0.5 && x >= Of("x") * _width && x <= (Of("x") + Of("width")) * _width && y >= Of("y") * _height && y <= (Of("y") + Of("height")) * _height)
            {
                return true;
            }
        }

        return false;
    }

    // Text this near its ground in lightness is not read; and a colour this near the ink's is the ink.
    private const double LeastContrast = 0.22, SameInk = 0.15;

    // Lines are set no closer than this many of their size, however close they were measured.
    private const double LeastPitch = 0.8;

    // How much wider than its lines a paragraph's place is made, a share of the page's width.
    private const double Wider = 0.003;

    private static double Light((float Red, float Green, float Blue)? colour) => colour is { } c ? 0.299 * c.Red + 0.587 * c.Green + 0.114 * c.Blue : 0;

    private static double Spread((float Red, float Green, float Blue)? colour) => colour is { } c ? Math.Max(c.Red, Math.Max(c.Green, c.Blue)) - Math.Min(c.Red, Math.Min(c.Green, c.Blue)) : 0;

    // The page's kind of text most like a paragraph's: as large, as heavy and of its colour, as far as that is known.
    private ComposedKind KindOf(PageLikenessParagraph place)
    {
        double Apart(ComposedKind kind)
        {
            double apart = 4 * Math.Abs(Math.Log((kind.Style.Size ?? _style.Size) / _style.Size / place.Scale)) - 0.2 * (kind.Measured?.Share ?? 0);
            apart += place.Weight is { } weight ? Math.Abs(weight - (kind.Measured?.Weight ?? 400)) / 600.0 : 0;
            return apart + (place.Colour is { } colour && kind.Style.Colour is { } own ? Math.Max(Math.Abs(colour.Red - own.Red), Math.Max(Math.Abs(colour.Green - own.Green), Math.Abs(colour.Blue - own.Blue))) : 0);
        }

        return _all.MinBy(Apart)!;
    }

    // The page's text flowing down it: laid as the measured page's lies on the mean. How high the page then is.
    private double Flow()
    {
        double left = Margin ?? Clamped("left", 0.1), right = Margin ?? Clamped("right", 0.1), top = Math.Clamp(Number("top", 0.08), 0, 0.9), bottom = Math.Clamp(Number("bottom", 0.08), 0, 0.95 - top);
        if (left + right > 0.9)
        {
            (left, right) = (left * 0.9 / (left + right), right * 0.9 / (left + right));
        }

        double from = left * _width, wide = (1 - left - right) * _width, start = top * _height, last = (1 - bottom) * _height;
        bool flows = !_text.IsWhole;
        double head = Number("head", 0) * _height, foot = Number("foot", 0) * _height;
        var apart = _small ?? _body;
        double apartSize = apart.Style.Size ?? _style.Size;
        bool pieces = Enumerable.Range(0, 30).Any(k => _text.Peek(k) is { } p && (!p.Closed || IsShort(p.Text, apart, wide)));

        // The line at the head, and the room the one at the foot will take.
        var (titleAt, titleWide) = Free(from, wide, start, start + apartSize);
        if (head > 0 && _text.Peek(2) is not null && titleWide > 0 && TakeShort(apart, titleWide) is { } title)
        {
            Put(titleAt, start, titleWide, apartSize, title, apart, PageParts.HeadLine);
            start += 0.7 * apartSize + head - 0.7 * _style.Size;
        }

        // The shapes with text in them, and the bands of the height they and the rules leave free.
        double lowest = foot > 0 && pieces ? last - foot : last;
        var held = flows ? InShapes(start, lowest) : [];
        var bands = Bands([.. held.Select(h => (h.Top - 0.5 * _style.Size, h.Bottom + 0.4 * _line)), .. Rules()], start, lowest);
        if (bands.Count == 0 && !flows)
        {
            bands.Add((start, Math.Max(lowest, start + 1)));
        }

        double target = flows ? Math.Max(0, Number("lines", double.PositiveInfinity) - _places.Count - (lowest < last ? 1 : 0) - held.Sum(h => h.Cells.Sum(c => c.Lines))) : double.PositiveInfinity, bodyLines = 0;

        // The text's own columns, on a page with no text in its shapes.
        int columns = held.All(h => h.Cells.All(c => c.Lines == 0)) && Number("in-columns", 0) >= RunningColumns && Number("columns", 1) is >= 2 and <= MostColumns and var count ? (int)count : 1;
        double gutter = columns > 1 ? Math.Max(0.03 * _width, 1.5 * _style.Size) : 0, each = (wide - gutter * (columns - 1)) / columns;
        double all = bands.Sum(b => b.Bottom - b.Top) * columns, grown = 0;
        for (int c = 0; c < columns; c++)
        {
            double x = _like.RightToLeft ? from + (columns - 1 - c) * (each + gutter) : from + c * (each + gutter);
            foreach (var (over, under, shape) in bands.Select(b => (b.Top, b.Bottom, Shape: (HeldShape?)null)).Concat(held.Select(h => (h.Top, h.Bottom, Shape: (HeldShape?)h))).OrderBy(p => p.Top).ToList())
            {
                if (shape is not null)
                {
                    foreach (var cell in shape.Cells)
                    {
                        FillCell(cell);
                    }

                    continue;
                }

                // As much of the text as the band is of the free height; the last one takes what is left of a whole text.
                bool final = c == columns - 1 && under >= bands[^1].Bottom;
                double share = double.IsFinite(target) ? Math.Round(target * (under - over) / all) : double.PositiveInfinity;
                if (share >= 1 || _said.Count == 0)
                {
                    grown = Math.Max(grown, Fill(x, over, each, under - over, Math.Max(1, share), final, ref bodyLines) - (under - over));
                }
            }
        }

        // Where the shapes leave the text no place of its own, it stands where the measured page's does: a page always says some.
        if (!_speaks)
        {
            grown = Math.Max(grown, Fill(from, start, wide, Math.Max(lowest - start, _style.Size), Math.Max(1, target), true, ref bodyLines) - (lowest - start));
        }

        // A text that stays whole and needs more makes the page taller.
        double page = _height + (flows ? 0 : Math.Max(0, grown));
        double footTop = last + page - _height - 0.7 * apartSize;
        var (lineAt, lineWide) = Free(from, wide, footTop, footTop + apartSize);
        if (lowest < last && lineWide > 0 && TakeShort(apart, lineWide) is { } line)
        {
            Put(lineAt, footTop, lineWide, apartSize, line, apart, PageParts.FootLine);
        }

        // The page's number where the measured page has one, if nothing stands there.
        for (int k = 0; _numberAt < 0 && ShapeRows is { } marks && k < marks.Count; k++)
        {
            if (marks.Value(k, "kind").Or("") == "page-number")
            {
                double Of(string column) => marks.Value(k, column).Or(0);
                double on = (Of("y") + Of("height")) * _height, middle = (Of("x") + Of("width") / 2) * _width;
                if (!_places.Exists(p => on > p.Top - 0.3 * apartSize && on - apartSize < p.Top + p.Height && middle > p.Left && middle < p.Left + p.Width))
                {
                    Count(middle, on, apartSize);
                }
            }
        }

        return page;
    }

    // A place in a shape for text: a table's cell, a box, a dark bar; how many lines it takes, and how light what is under them is.
    private readonly record struct Cell(double Left, double Top, double Width, double Height, int Lines, double Light)
    {
        // Whether it is a table's.
        public bool Table { get; init; }
    }

    private sealed record HeldShape(double Top, double Bottom, List<Cell> Cells);

    private MeasuredRows? ShapeRows => _like.ShapeSteps.Count > 0 && _like.Sample.Of(PageMeasures.Shapes) is { Why: null } rows ? rows : null;

    // The measured page's shapes that text stands in, from the top: each grid's cells in reading order, a box, a dark bar with a
    // line of text on it.
    private List<HeldShape> InShapes(double start, double lowest)
    {
        // A box taller than this, or a cell that takes this much of the page, is a frame round the page's own text.
        const double Frame = 0.3, FrameCell = 0.3, DarkBar = 0.35;
        var held = new List<HeldShape>();
        if (ShapeRows is not { } rows)
        {
            return held;
        }

        double Of(int row, string column) => rows.Value(row, column).Or(0);
        foreach (int row in Enumerable.Range(0, rows.Count).OrderBy(k => rows.Value(k, "line").Or("none") == "none" ? 1 : 0))
        {
            string kind = rows.Value(row, "kind").Or("");
            double x = Of(row, "x") * _width, y = Of(row, "y") * _height, w = Of(row, "width") * _width, h = Of(row, "height") * _height, lines = Of(row, "text-lines");
            var cells = new List<Cell>();
            if (kind == "grid" && lines > 0)
            {
                double[] heights = Sizes(rows.Value(row, "heights").Or("even"), (int)Of(row, "rows")), widths = Sizes(rows.Value(row, "widths").Or("even"), (int)Of(row, "columns"));
                if (heights.Length * widths.Length == 0 || heights.Max() * h / _height * widths.Max() * w / _width > FrameCell)
                {
                    continue;
                }

                // A row's lines are counted over all its columns: its fullest cell has as many, the others fewer.
                double a = Math.Max(1, lines / heights.Length), down = y;
                bool some = rows.Value(row, "filled").Or("no") == "part";
                string[] filled = some ? rows.Value(row, "filled-cells").Or("R1").Split(':') : [];
                for (int r = 0; r < heights.Length; r++)
                {
                    double across = x, high = heights[r];
                    var line = new List<Cell>();
                    for (int c = 0; c < widths.Length; c++)
                    {
                        double part = widths[c];
                        bool own = some && IsFilled(filled, r, c);
                        line.Add(new Cell(across, down, part * w, high * h, (int)Math.Max(1, Math.Round(a * (0.4 + 0.7 * _like.Random.NextDouble()))), own ? Ground * (1 - Of(row, "fill")) : LightAt(across + part * w / 2, down + high * h / 2)) { Table = true });
                        across += part * w;
                    }

                    cells.AddRange(_like.RightToLeft ? line.AsEnumerable().Reverse() : line);
                    down += high * h;
                }
            }
            else if (kind == "box" && lines > 0 && h <= Frame * _height)
            {
                cells.Add(new Cell(x, y, w, h, (int)lines, LightAt(x + w / 2, y + h / 2)));
            }
            else if (kind == "fill" && Ground * (1 - Of(row, "fill")) is var light && Math.Abs(light - TextLight) < DarkBar && h >= 1.1 * _style.Size && w >= 0.15 * _width && h <= Frame * _height)
            {
                cells.Add(new Cell(x, y, w, h, h <= 4 * _line ? 1 : 0, light));
            }
            else if ((kind == "emblem" || (kind == "box" && lines == 0)) && h <= 0.2 * _height && w >= 2 * _style.Size && y < lowest && y + h > start)
            {
                cells.Add(new Cell(x, y, w, h, 0, Ground));                    // no text of its own, and none over it
            }

            // One place is one shape's: a table's fill and its lines are measured apart. What lies over the text's head or under its foot is not the text's.
            if (cells.Count == 0 || y + h <= start || y >= lowest || held.Any(o => o.Cells.Any(c => c.Left < x + 0.9 * w && c.Left + c.Width > x + 0.1 * w && c.Top < y + 0.9 * h && c.Top + c.Height > y + 0.1 * h)))
            {
                continue;
            }

            for (int k = 0; k < cells.Count; k++)
            {
                double size = CellSize(cells[k]);
                cells[k] = cells[k] with { Lines = size < LeastSize * _style.Size ? 0 : Math.Min(cells[k].Lines, (int)Math.Max(1, (cells[k].Height - 0.5 * size) / (_line * size / _style.Size))) };
            }

            held.Add(new HeldShape(y, y + h, cells));
        }

        return [.. held.OrderBy(h => h.Top)];
    }

    // How light a place is as it is drawn: the page's ground, or that darkened by the last filling over it (the drawer has no
    // filling lighter than the paper), a table's filled cells too.
    private double LightAt(double x, double y)
    {
        double light = Ground;
        if (ShapeRows is not { } rows)
        {
            return light;
        }

        for (int k = 0; k < rows.Count; k++)
        {
            double Of(string column) => rows.Value(k, column).Or(0);
            double left = Of("x") * _width, top = Of("y") * _height, wide = Of("width") * _width, high = Of("height") * _height;
            string filled = rows.Value(k, "filled").Or("no");
            if (filled == "no" || rows.Value(k, "fill") is not { IsNumber: true } fill || x < left || x > left + wide || y < top || y > top + high)
            {
                continue;
            }

            if (filled == "part")
            {
                int row = At(Sizes(rows.Value(k, "heights").Or("even"), (int)Of("rows")), (y - top) / Math.Max(1e-6, high)), column = At(Sizes(rows.Value(k, "widths").Or("even"), (int)Of("columns")), (x - left) / Math.Max(1e-6, wide));
                if (!IsFilled(rows.Value(k, "filled-cells").Or("R1").Split(':'), row, column))
                {
                    continue;
                }
            }

            light = Ground * (1 - fill.Number);
        }

        return light;

        static int At(double[] sizes, double share)
        {
            int k = 0;
            for (double end = sizes[0]; k + 1 < sizes.Length && share > end; end += sizes[++k])
            {
            }

            return k;
        }
    }

    // Whether a table's cell (counted from 0) is among those said to be filled.
    private static bool IsFilled(string[] cells, int row, int column) => cells.Contains($"R{row + 1}") || cells.Contains($"C{column + 1}") || cells.Contains($"{row + 1}.{column + 1}");

    // The paper kept at the sides of a cell's text, in sizes.
    private const double CellSide = 0.35;

    // How light the body's text is.
    private double TextLight => _body.Style.Colour is { } colour ? 0.299 * colour.Red + 0.587 * colour.Green + 0.114 * colour.Blue : 0;

    // The size of a cell's text: the body's, or what a row lower than that has room for.
    private double CellSize(Cell cell) => Math.Min(_style.Size, cell.Height / 1.35);

    private static double[] Sizes(string sizes, int count)
    {
        double[] parts = sizes == "even" ? [.. Enumerable.Repeat(1.0, Math.Max(1, count))] : [.. sizes.Split(':').Select(p => double.TryParse(p, NumberStyles.Float, CultureInfo.InvariantCulture, out double part) ? part : 1)];
        double all = Math.Max(1e-6, parts.Sum());
        return [.. parts.Select(p => p / all)];
    }

    // A cell's text: as many words of the text as make its lines, in the middle of its height, readable on what fills it.
    private void FillCell(Cell cell)
    {
        double size = CellSize(cell), scale = size / _style.Size, side = CellSide * size, width = cell.Width - 2 * side;
        if (cell.Lines == 0 || width < 2 * size)
        {
            return;
        }

        double per = PerLine(_body, width) / scale, want = (cell.Lines - 1 + 0.35 + 0.55 * _like.Random.NextDouble()) * per;
        if (_text.Take() is not { } piece)
        {
            return;
        }

        var words = new StringBuilder(piece.Text);
        while (!piece.Closed && words.Length < want && _text.Peek() is { Closed: false } more)
        {
            _text.Take();
            words.Append(' ').Append(more.Text);
        }

        string text = words.ToString();
        if (!piece.Closed && text.Length > want && Cut(text, want) is > 0 and var at)
        {
            _text.Return(piece with { Text = text[at..].Trim() });
            text = text[..at].Trim();
        }

        // Dark text on a dark filling, or light on light, turns to the other; and where the page has light words, they stand on
        // its fillings, as long as those are dark enough for them.
        var style = _body.Style with { Size = (float)size, Alignment = width < 8 * size ? PageAlignment.Center : Alignment ?? _alignment };
        if (cell.Light < Math.Min(Ground, 0.75) && _bright)
        {
            style = style with { Colour = (1, 1, 1) };
        }
        else if (Math.Abs(cell.Light - TextLight) < 0.35)
        {
            style = style with { Colour = cell.Light < 0.5 ? (1, 1, 1) : (0, 0, 0) };
        }

        TextColumn Set(double height) => TextColumn.Set([text], [style], _style, (float)width, rightToLeft: _like.RightToLeft, height: (float)height);
        double room = cell.Height - 0.25 * size;
        var column = Set(room);
        for (float least = (float)size * LeastShrunk; column.Broken is not null && style.Size > least; column = Set(room))
        {
            style = style with { Size = style.Size * 0.95f };
        }

        if (column.Paragraphs == 0 || column.Broken is not null)
        {
            // More than its room: what stands on its lines, the rest for the next place, and no word in two.
            int held = Parted(text, column.Broken?.Characters ?? column.Characters);
            if (piece.Closed || held == 0)
            {
                _text.Return(piece with { Text = text });
                return;
            }

            _text.Return(piece with { Text = text[held..].Trim() });
            text = text[..held].Trim();
            column = Set(double.PositiveInfinity);
        }

        Say(text, _body, style with { Kind = cell.Table ? PageParts.Cell : PageParts.OfParagraph(text) }, piece.From);
        _places.Add((cell.Left + side, cell.Top + Math.Max(0, (cell.Height - column.Height) / 2), width, column.Height, 1));
    }

    // The rules across the page, which no line of text crosses: from a little over each to a little under it.
    private IEnumerable<(double Top, double Bottom)> Rules()
    {
        const double Long = 0.3;
        if (ShapeRows is { } rows)
        {
            for (int row = 0; row < rows.Count; row++)
            {
                if (rows.Value(row, "kind") == "rule" && rows.Value(row, "width").Or(0) >= Long && (rows.Value(row, "y").Or(0) + rows.Value(row, "height").Or(0) / 2) * _height is var y)
                {
                    yield return (y - 0.3 * _line, y + 0.3 * _line);
                }
            }
        }
    }

    // As many underlines (or lines through words) as the measured page has, each under one of the lines that stand alone, the
    // nearest to where it was: so far under its baseline, in sizes.
    private IEnumerable<(double X, double Y, double Width, double Tone)> Underlines(string kind, double under)
    {
        if (ShapeRows is not { } rows)
        {
            yield break;
        }

        var free = _alones.ToList();
        double before = double.NegativeInfinity;
        foreach (int row in Enumerable.Range(0, rows.Count).Where(k => rows.Value(k, "kind") == kind).OrderBy(k => rows.Value(k, "y").Or(0)))
        {
            // Pieces of one line's underline are one.
            double y = rows.Value(row, "y").Or(0) * _height;
            if (free.Count == 0 || y - before < 0.5 * _line)
            {
                continue;
            }

            before = y;
            var line = free.MinBy(l => Math.Abs(l.Base - y));
            free.Remove(line);
            yield return (line.X, line.Base + under * line.Size, line.Width, rows.Value(row, "ink").Or(1));
        }
    }

    private static List<(double Top, double Bottom)> Bands(IReadOnlyList<(double Top, double Bottom)> taken, double start, double lowest)
    {
        var bands = new List<(double Top, double Bottom)>();
        double from = start;
        foreach (var (over, under) in taken.OrderBy(h => h.Top).Append((Top: lowest, Bottom: double.PositiveInfinity)))
        {
            double to = Math.Min(over, lowest);
            if (to - from >= LeastBand * lowest)
            {
                bands.Add((from, to));
            }

            from = Math.Max(from, under);
        }

        return bands;
    }

    // The widest part of a line's place that no emblem, picture or code stands in; of no width where what is left holds no words.
    private (double X, double Width) Free(double x, double width, double top, double bottom)
    {
        var free = new List<(double From, double To)> { (x, x + width) };
        double side = 0.5 * _style.Size;
        for (int k = 0; ShapeRows is { } rows && k < rows.Count; k++)
        {
            double Of(string column) => rows.Value(k, column).Or(0);
            if (rows.Value(k, "kind").Or("") is not ("emblem" or "picture" or "bars") || Of("y") * _height > bottom || (Of("y") + Of("height")) * _height < top)
            {
                continue;
            }

            double left = Of("x") * _width - side, right = (Of("x") + Of("width")) * _width + side;
            free = [.. free.SelectMany(f => new[] { (f.From, To: Math.Min(f.To, left)), (From: Math.Max(f.From, right), f.To) }).Where(f => f.To > f.From)];
        }

        var most = free.Count == 0 ? (From: x, To: x) : free.MaxBy(f => f.To - f.From);
        return most.To - most.From >= LeastLine * _style.Size ? (most.From, most.To - most.From) : (x, 0);
    }

    // A line of words is this many sizes wide at least.
    private const double LeastLine = 5;

    // One line in a place of its own.
    private void Put(double x, double y, double width, double size, TextFlow.Piece piece, ComposedKind kind, string name)
    {
        Say(piece.Text, kind, kind.Style with { Alignment = Alone(), Kind = name }, piece.From);
        _places.Add((x, y, width, size, 1));
    }

    private void Say(string text, ComposedKind kind, PageParagraph style, FlowRecord? from)
    {
        _speaks |= style.Kind != PageParts.PageNumber;
        _said.Add(text);
        _styles.Add(style);
        _from ??= from;
        kind.Characters += text.Count(c => !char.IsWhiteSpace(c));
    }

    // A paragraph taken for a place: the pieces it is of, joined, and its kind.
    private sealed record Paragraph(string Text, ComposedKind Kind, bool Heading, List<TextFlow.Piece> Pieces)
    {
        // How a heading lies.
        public PageAlignment Alone { get; init; }
    }

    // How a line that is a paragraph of its own lies: in the middle as often as the measured page's.
    private PageAlignment Alone() => _like.Random.NextDouble() < Number("centred", 0) ? PageAlignment.Center : _alignment is PageAlignment.Justify or PageAlignment.Center ? PageAlignment.Start : _alignment;

    // The text's next piece where it is short enough for a line of its own, or can be made so.
    private TextFlow.Piece? TakeShort(ComposedKind kind, double width)
    {
        if (_text.Take() is not { } piece)
        {
            return null;
        }

        if (Shortened(ref piece, kind, width))
        {
            return piece;
        }

        _text.Return(piece);
        return null;
    }

    private double Clamped(string column, double otherwise) => Math.Clamp(Number(column, otherwise), 0, 0.85);

    // Fills one place with the text's next paragraphs, up to its lines and its height, and returns how high they came. A text
    // that stays whole all goes into the last place.
    private double Fill(double x, double y, double width, double height, double most, bool final, ref double done)
    {
        bool flows = !_text.IsWhole;
        double limit = !flows && final ? double.PositiveInfinity : height, lines = 0;
        var taken = new List<Paragraph>();
        while (lines < most + 2 && lines * _line < limit + 2 * _line && Next(width, done + lines) is { } next)
        {
            lines += Math.Ceiling(next.Text.Length / PerLine(next.Kind, width));
            taken.Add(next);
        }

        if (taken.Count == 0)
        {
            return 0;
        }

        // As many lines as the place has, one under the other; how far apart the paragraphs stand follows from the room left.
        double Scale(Paragraph p) => Math.Max(1, (p.Kind.Style.Size ?? _style.Size) / _style.Size);
        PageAlignment Lies(Paragraph p) => p.Heading ? p.Alone : Alignment ?? _alignment;
        TextColumn Set(double high, double count) => TextColumn.Set([.. taken.Select(p => p.Text)], [.. taken.Select(p => p.Kind.Style with { Alignment = Lies(p), Before = (float)Scale(p) })],
            _style, (float)width, PageAlignment.Start, _like.RightToLeft, (float)Math.Min(high, 1e9), (int)Math.Min(count, 1e9));
        var column = Set(limit, most);
        var (kept, held) = column.Broken ?? (column.Paragraphs, column.Characters);
        held = kept < taken.Count ? Parted(taken[kept].Text, held) : 0;
        if (kept < taken.Count)
        {
            // What does not fit goes back, a paragraph of the body cut at the end of a line; a heading does not stand last.
            for (int k = taken.Count - 1; k > kept; k--)
            {
                GiveBack(taken[k]);
            }

            var cut = taken[kept];
            if (flows && !cut.Heading && held > 0)
            {
                _text.Return(cut.Pieces[^1] with { Text = cut.Text[held..].Trim() });
                taken[kept] = cut with { Text = cut.Text[..held].Trim() };
                kept++;
            }
            else if (kept == 0 && _said.Count == 0)
            {
                kept = 1;                                                      // a page always says something
            }
            else
            {
                GiveBack(cut);
                while (kept > 1 && taken[kept - 1].Heading)
                {
                    GiveBack(taken[--kept]);
                }
            }

            taken.RemoveRange(kept, taken.Count - kept);
            if (kept == 0)
            {
                return 0;
            }

            column = Set(double.PositiveInfinity, double.PositiveInfinity);
        }

        double[] before = Apart(taken, height - column.Height, flows && _text.Peek() is not null);
        for (int k = 0; k < taken.Count; k++)
        {
            Say(taken[k].Text, taken[k].Kind, taken[k].Kind.Style with { Alignment = Lies(taken[k]), Before = (float)(Scale(taken[k]) + before[k]),
                Kind = taken[k].Heading ? PageParts.Heading : ReferenceEquals(taken[k].Kind, _small) ? PageParts.SmallPrint : PageParts.OfParagraph(taken[k].Text) }, taken[k].Pieces[0].From);
        }

        done += column.Lines;
        double high = column.Height + before.Sum() * _line, moved = 0;
        for (int k = 0; k < column.Blocks.Count; k++)
        {
            moved += before[k] * _line;
            if (column.Blocks[k] is { Block.Lines: [var alone] } block)
            {
                _alones.Add((x + block.X + alone.Left, y + block.Y + alone.Baseline + moved, alone.Width, block.Block.Style.Size));
            }
        }

        _places.Add((x, y, width, Math.Max(height, high), taken.Count));
        return high;
    }

    // The least a break between two sections is wider than one between lines, in line distances.
    private const double SectionBreak = 2.8;

    // How much further than lines the paragraphs stand from those before them, in line distances: the measured page's distance
    // before as many as the room left has, headings first; what is left then parts sections.
    private double[] Apart(List<Paragraph> taken, double room, bool full)
    {
        var before = new double[taken.Count];
        double more = Number("paragraph", 1) is > 1 and var ratio ? ratio - 1 : 0, left = room / _line;
        if (taken.Count < 2 || left <= 0)
        {
            return before;
        }

        var order = Enumerable.Range(1, taken.Count - 1).OrderBy(k => taken[k].Heading && !taken[k - 1].Heading ? 0 : 1).ThenBy(_ => _like.Random.NextDouble()).ToList();
        int apart = more > 0 ? Math.Min(order.Count, (int)Math.Round(left / more)) : 0;
        if (apart > 0)
        {
            double each = Math.Min(more, left / apart);
            order.Take(apart).ToList().ForEach(k => before[k] = each);
            left -= apart * each;
        }

        if (full && left > 0.05)
        {
            // As breaks between sections: few, each far wider than between paragraphs.
            int sections = Math.Clamp((int)(left / SectionBreak), 1, order.Count);
            order.Take(sections).ToList().ForEach(k => before[k] += left / sections);
        }

        return before;
    }

    private void GiveBack(Paragraph paragraph)
    {
        for (int k = paragraph.Pieces.Count - 1; k >= 0; k--)
        {
            _text.Return(paragraph.Pieces[k]);
        }

        if (paragraph.Heading)
        {
            // The heading comes again where it stands next.
            var later = _due.ToList();
            _due.Clear();
            _due.Enqueue((0, paragraph.Kind));
            later.ForEach(_due.Enqueue);
        }
    }

    // The next paragraph: a heading where one is due and the text has a piece short enough, else pieces joined to one as long
    // as the measured page's.
    private Paragraph? Next(double width, double line)
    {
        if (_text.Take() is not { } piece)
        {
            return null;
        }

        if (_due.TryPeek(out var due) && line >= due.At && _text.Peek() is not null && Shortened(ref piece, due.Kind, width))
        {
            _due.Dequeue();
            return new Paragraph(piece.Text, due.Kind, true, [piece]) { Alone = Alone() };
        }

        // Small text ends the page; of the kinds like the body, each as often as its share.
        double lines = Number("lines", 30), draw = _like.Random.NextDouble(), length = _like.Random.NextDouble();
        var kind = _body;
        if (_small is { Measured.Share: >= 0.1 and var share } && line >= (1 - share) * lines)
        {
            kind = _small;
        }
        else
        {
            foreach (var other in _alike)
            {
                draw -= other.Measured!.Share;
                if (draw < 0)
                {
                    kind = other;
                    break;
                }
            }
        }

        // Paragraphs of the length that, with the headings of one line, makes the measured mean: many short ones, few long.
        double mean = Math.Max(1, Number("paragraph-lines", 2)), paragraphs = Math.Max(1, lines / mean), headings = Math.Min(_headingLines, paragraphs - 1);
        double own = Math.Max(1, (lines - headings) / Math.Max(1, paragraphs - headings)), per = PerLine(kind, width);
        double count = own <= 1.01 ? 1 : Math.Min(1 + Math.Floor(Math.Log(1 - length) / Math.Log(1 - 1 / own)), Math.Ceiling(4 * own));
        double want = (count - 1 + LastLine()) * per;
        var pieces = new List<TextFlow.Piece> { piece };
        var text = new StringBuilder(piece.Text);
        while (!pieces[^1].Closed && text.Length < want && _text.Peek() is { Closed: false } more)
        {
            _text.Take();
            pieces.Add(more);
            text.Append(' ').Append(more.Text);
        }

        // Text that runs on ends its paragraph where the measured ones do, at a word.
        if (!pieces[^1].Closed && text.Length > want + LeastLeft && text.ToString() is var said && Cut(said, want) is > 0 and var at)
        {
            _text.Return(pieces[^1] with { Text = said[at..].Trim() });
            return new Paragraph(said[..at].Trim(), kind, false, [new TextFlow.Piece(said[..at].Trim(), false, pieces[0].From)]);
        }

        return new Paragraph(text.ToString(), kind, false, pieces);
    }

    // How much of the width a paragraph's last line takes: what makes the measured page as full as it is with its lines and
    // paragraphs, each a little its own.
    private double LastLine()
    {
        double lines = Number("lines", 0), mean = Math.Max(1, Number("paragraph-lines", 2)), pitch = Number("pitch-share", 0), wide = 1 - Number("left", 0.1) - Number("right", 0.1), columns = Math.Max(1, Number("in-columns", 0) >= RunningColumns ? Number("columns", 1) : 1);
        double line = lines > 0 && pitch > 0 && wide > 0 ? Number("full", 0) / (lines * pitch) / (wide / columns) : 0;
        double last = line > 0 ? Math.Clamp(line * mean - (mean - 1), 0.15, 0.9) : 0.6;
        return Math.Clamp(last * (0.5 + _like.Random.NextDouble()), 0.14, 0.95);
    }

    // How small a text may be set, over the size its place had, for its longest word to fit.
    private const float LeastShrunk = 0.75f;

    // The characters a piece of running text has at least, for one to be cut from it.
    private const int LeastLeft = 12;

    // Where a text is cut that is to be about as long as `want`: after the last word before that; 0 where there is none.
    private static int Cut(string text, double want) => want >= text.Length ? 0 : Parted(text, text.LastIndexOf(' ', (int)Math.Max(0, want)) is > 0 and var at ? at : text.IndexOf(' ') is > 0 and var first ? first : 0);

    // A piece short enough for a line of its own: as it is, or, where the text runs on, the first of its words, as many as such
    // a line of the measured page has (small text is all in its lines at the head and the foot).
    private bool Shortened(ref TextFlow.Piece piece, ComposedKind kind, double width)
    {
        double per = PerLine(kind, width), want = Math.Min(0.9 * per, _lengths.TryGetValue(kind, out double length) ? length * (0.7 + 0.6 * _like.Random.NextDouble()) : LastLine() * per);
        if (piece.Closed || piece.Text.Length <= 1.25 * want)
        {
            return IsShort(piece.Text, kind, width);
        }

        if (Cut(piece.Text, want) is not (> 0 and var at))
        {
            return false;
        }

        _text.Return(piece with { Text = piece.Text[at..].Trim() });
        piece = piece with { Text = piece.Text[..at].Trim() };
        return true;
    }
}
