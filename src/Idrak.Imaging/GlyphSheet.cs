// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Abstraction.Text;

namespace Idrak.Imaging;

/// <summary>
/// How a glyph sheet is laid out and printed, read from <c>KEY=VALUE</c> settings (<see cref="Read"/>): lengths in
/// millimetres on the paper, tones as shares of black.
/// </summary>
public sealed record GlyphSheetOptions
{
    /// <summary>The settings' keys.</summary>
    public static IReadOnlySet<string> Keys { get; } = new OptionKeys("page", "margin", "cell", "size", "label", "x-height", "ascender", "descender", "guides", "guide-width", "label-tone", "title", "note");

    // The frame that fits both A4 and Letter with margins of 12 mm: 186 x 253.
    private const float MostFrameWidth = 186f, MostFrameHeight = 253f;

    /// <summary>The page's width, in millimetres (210: A4).</summary>
    public float PageWidth { get; init; } = 210f;

    /// <summary>The page's height, in millimetres (297: A4).</summary>
    public float PageHeight { get; init; } = 297f;

    /// <summary>The least space between the frame and the paper's edge, in millimetres (12: inside what printers reach). The frame is at most 186 x 253, so a sheet made for A4 prints on Letter at its own size too.</summary>
    public float Margin { get; init; } = 12f;

    /// <summary>A cell's width, in millimetres.</summary>
    public float CellWidth { get; init; } = 18.6f;

    /// <summary>A cell's height, in millimetres, its label's strip included.</summary>
    public float CellHeight { get; init; } = 21.1f;

    /// <summary>The size characters are written at (the em), in millimetres; 0: 0.65 of the cell's height below its label.</summary>
    public float Size { get; init; }

    /// <summary>The height of the strip at a cell's top that holds its label, in millimetres; 0: a fifth of the cell.</summary>
    public float LabelHeight { get; init; }

    /// <summary>The x-height guide above the baseline, a share of the em.</summary>
    public float XHeight { get; init; } = 0.5f;

    /// <summary>The ascender guide above the baseline, a share of the em.</summary>
    public float Ascender { get; init; } = 0.75f;

    /// <summary>The descender guide below the baseline, a share of the em.</summary>
    public float Descender { get; init; } = 0.3f;

    /// <summary>How dark the baseline is printed, a share of black (0.32); the other guides, the cells' borders and the carriers are lighter by fixed shares of it. 0 prints none.</summary>
    public float Guides { get; init; } = 0.32f;

    /// <summary>How thick the guides are, in millimetres.</summary>
    public float GuideWidth { get; init; } = 0.18f;

    /// <summary>How dark the labels are printed, a share of black.</summary>
    public float LabelTone { get; init; } = 0.6f;

    /// <summary>What the page's foot says before the page number.</summary>
    public string Title { get; init; } = "Glyph sheet";

    /// <summary>What the page's foot tells the writer.</summary>
    public string Note { get; init; } = "Write each character once in its cell, on the darker line, with a dark pen. Leave a cell empty to skip it. Scan or photograph the whole page, all four corner squares in view.";

    /// <summary>What makes a label's character none of the fonts has: a <see cref="FontCompleters"/> name (null: <see cref="FontCompleters.Matched"/>).</summary>
    public string? FontCompleter { get; init; }

    /// <summary>That completer's settings, or <see cref="FontCompletionOptions.Off"/> for its code points instead (null: the variable <see cref="FontCompletionOptions.SettingsVariable"/>'s).</summary>
    public string? FontCompletion { get; init; }

    /// <summary>The options <paramref name="settings"/> give over the defaults (keys: <see cref="Keys"/>).</summary>
    /// <exception cref="ArgumentException">A key it does not take (the message names them), or a bad value.</exception>
    public static GlyphSheetOptions Read(IReadOnlyDictionary<string, string> settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        var o = new GlyphSheetOptions();
        foreach (var (raw, value) in settings)
        {
            string key = raw.ToLowerInvariant(), what = $"The sheet setting {key}";
            switch (key)
            {
                case "page":
                    var (w, h) = value.Trim().ToLowerInvariant() switch { "a4" => (210f, 297f), "letter" => (215.9f, 279.4f), "a5" => (148f, 210f), var size => Pair(what + " (a4, letter, a5 or WIDTHxHEIGHT in millimetres)", size, 60, 2000) };
                    o = o with { PageWidth = w, PageHeight = h };
                    break;
                case "margin": o = o with { Margin = PageOptions.Number(what, value, 0, 200) }; break;
                case "cell":
                    var (cw, ch) = Pair(what + " (WIDTHxHEIGHT in millimetres)", value, 6, 200);
                    o = o with { CellWidth = cw, CellHeight = ch };
                    break;
                case "size": o = o with { Size = IsAuto(value) ? 0 : PageOptions.Number(what, value, 2, 200) }; break;
                case "label": o = o with { LabelHeight = IsAuto(value) ? 0 : PageOptions.Number(what, value, 1, 100) }; break;
                case "x-height": o = o with { XHeight = PageOptions.Number(what, value, 0.1f, 1.25f) }; break;
                case "ascender": o = o with { Ascender = PageOptions.Number(what, value, 0.1f, 1.25f) }; break;
                case "descender": o = o with { Descender = PageOptions.Number(what, value, 0, 1.25f) }; break;
                case "guides": o = o with { Guides = PageOptions.Number(what, value, 0, 0.6f) }; break;
                case "guide-width": o = o with { GuideWidth = PageOptions.Number(what, value, 0.05f, 1) }; break;
                case "label-tone": o = o with { LabelTone = PageOptions.Number(what, value, 0.1f, 1) }; break;
                case "title": o = o with { Title = value }; break;
                case "note": o = o with { Note = value }; break;
                default: throw new ArgumentException($"A glyph sheet has no setting '{raw}' (its settings: {Keys}).", nameof(settings));
            }
        }

        return o;
    }

    private static bool IsAuto(string value) => value.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase);

    // "18.6x21.1".
    private static (float, float) Pair(string what, string value, float least, float most)
    {
        int x = value.IndexOf('x', StringComparison.OrdinalIgnoreCase);
        return x > 0 ? (PageOptions.Number(what, value[..x].Trim(), least, most), PageOptions.Number(what, value[(x + 1)..].Trim(), least, most))
            : throw new ArgumentException($"{what} is not '{value}'.");
    }

    // The frame on the paper: centred, at most 186 x 253 millimetres.
    internal (float X, float Y, float Width, float Height) Frame()
    {
        float width = Math.Min(MostFrameWidth, PageWidth - 2 * Margin), height = Math.Min(MostFrameHeight, PageHeight - 2 * Margin);
        return width >= 40 && height >= 40 ? ((PageWidth - width) / 2, (PageHeight - height) / 2, width, height)
            : throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"A page of {PageWidth} x {PageHeight} mm with margins of {Margin} mm leaves {width} x {height} mm: a sheet needs at least 40 x 40."));
    }

    // Where everything sits, in sheet units, as a page mark keeps it.
    internal GlyphSheetLayout Plan()
    {
        var (_, _, width, height) = Frame();
        float unit = width / GlyphSheetLayout.FrameWidth;
        float cellWidth = CellWidth / unit, cellHeight = CellHeight / unit, frameHeight = height / unit;
        int columns = (int)MathF.Floor(GlyphSheetLayout.FrameWidth / cellWidth + 0.001f), rows = (int)MathF.Floor((frameHeight - 2 * GlyphSheetLayout.Band) / cellHeight + 0.001f);
        if (columns < 1 || rows < 1)
        {
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"Cells of {CellWidth} x {CellHeight} mm do not fit a frame of {width} x {height} mm."));
        }

        float label = LabelHeight > 0 ? LabelHeight / unit : cellHeight * 0.2f, below = cellHeight - label;
        float size = Size > 0 ? Size / unit : below * 0.65f;

        // The baseline leaves room below for what hangs under it, and above for the tallest letters with a mark over them.
        float baseline = label + below - (Descender + 0.13f) * size;
        if (!(baseline - Ascender * size > label * 0.5f) || label >= cellHeight * 0.7f)
        {
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"Characters of {size * unit:0.#} mm do not fit cells of {CellWidth} x {CellHeight} mm: give larger cells or a smaller size."));
        }

        return GlyphSheetMark.Kept(new GlyphSheetLayout
        {
            FrameHeight = frameHeight, Columns = Math.Min(columns, 255), Rows = Math.Min(rows, 255), CellWidth = cellWidth, CellHeight = cellHeight, LabelHeight = label, Size = size,
            Baseline = baseline, XHeight = XHeight, Ascender = Ascender, Descender = Descender, GuideWidth = GuideWidth / unit,
        });
    }
}

/// <summary>
/// A glyph sheet: the pages a person fills in by hand so that a font can be made of the writing. A list of characters
/// (<see cref="CharacterList"/>) laid in a grid of cells, each with a small printed label of what to write, faint guides
/// (the baseline, the x-height, the ascender and descender lines) and, for marks, the faint shape they are written on;
/// around the grid four corner marks and a machine-readable page mark (<see cref="GlyphSheetMark"/>), and a small dot at
/// every cell's corner that the reader straightens the page by. A page is drawn as shapes and text, to an image
/// (<see cref="Draw"/>) or as vectors with searchable labels (<see cref="Write"/>); the glyph source "sheet" reads the
/// filled pages back. What the sheet asks for is data; nothing here names a script.
/// </summary>
public sealed class GlyphSheet
{
    private const float MillimetresPerInch = 25.4f;

    private readonly (int Page, int Column, int Row)[] _places;
    private readonly (float X, float Y, float Width, float Height) _frame;

    /// <summary>The sheet of <paramref name="characters"/> laid out as <paramref name="options"/> ask (the defaults when null).</summary>
    /// <exception cref="ArgumentException">Cells, sizes or margins that do not fit the page, more pages than a sheet has, or no character that leaves ink.</exception>
    public GlyphSheet(CharacterList characters, GlyphSheetOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(characters);
        Characters = ToWrite(characters);
        Options = options ?? new GlyphSheetOptions();
        Layout = Options.Plan();
        _frame = Options.Frame();
        _places = Places(Characters, Layout);
        PageCount = _places.Length == 0 ? 1 : _places[^1].Page + 1;
        if (PageCount > GlyphSheetMark.MostPages)
        {
            throw new ArgumentException($"{Characters.Count} cells need {PageCount} pages; a sheet has at most {GlyphSheetMark.MostPages}.", nameof(characters));
        }
    }

    /// <summary>What a sheet asks for of <paramref name="characters"/>: all but what leaves no ink (<see cref="IsWritten"/>), which a font has and no hand writes.</summary>
    /// <exception cref="ArgumentException">None of them leaves ink.</exception>
    public static CharacterList ToWrite(CharacterList characters)
    {
        ArgumentNullException.ThrowIfNull(characters);
        return characters.Where(IsWritten);
    }

    /// <summary>Whether a hand can write <paramref name="item"/>: false for spaces, joiners, direction marks and other characters that show nothing.</summary>
    public static bool IsWritten(CharacterSetItem item)
    {
        ArgumentNullException.ThrowIfNull(item);
        return item.Text.EnumerateRunes().Any(r => !Rune.IsWhiteSpace(r) && !Rune.IsControl(r) && !UnicodeText.IsDefaultIgnorable(r.Value));
    }

    /// <summary>What the sheet asks for, a cell each.</summary>
    public CharacterList Characters { get; }

    /// <summary>How it is laid out and printed.</summary>
    public GlyphSheetOptions Options { get; }

    /// <summary>Where everything sits, in sheet units.</summary>
    public GlyphSheetLayout Layout { get; }

    /// <summary>How many pages it has.</summary>
    public int PageCount { get; }

    /// <summary>
    /// The cell of each entry of <paramref name="characters"/> on pages laid out as <paramref name="layout"/>: its page
    /// (from 0), column and row (from the top left). Cells fill a row in their set's direction, row after row; a set that
    /// runs the other way starts a new row.
    /// </summary>
    public static (int Page, int Column, int Row)[] Places(CharacterList characters, GlyphSheetLayout layout)
    {
        ArgumentNullException.ThrowIfNull(characters);
        ArgumentNullException.ThrowIfNull(layout);
        var places = new (int, int, int)[characters.Count];
        int at = 0;                                                            // cells passed over all pages, in rows
        bool? direction = null;
        for (int i = 0; i < places.Length; i++)
        {
            bool rightToLeft = characters.Entries[i].Set.RightToLeft;
            if (direction is { } before && before != rightToLeft)
            {
                at = (at + layout.Columns - 1) / layout.Columns * layout.Columns;
            }

            direction = rightToLeft;
            int inPage = at % layout.CellsPerPage, column = inPage % layout.Columns;
            places[i] = (at / layout.CellsPerPage, rightToLeft ? layout.Columns - 1 - column : column, inPage / layout.Columns);
            at++;
        }

        return places;
    }

    /// <summary>The cell of entry <paramref name="index"/> of <see cref="Characters"/>: its page (from 0), column and row.</summary>
    public (int Page, int Column, int Row) Place(int index) => _places[index];

    /// <summary>The mark of page <paramref name="page"/> (from 0).</summary>
    public GlyphSheetMark Mark(int page)
    {
        CheckPage(page);
        var sets = Characters.Sets;
        return new GlyphSheetMark
        {
            Layout = Layout, Page = page + 1, Pages = PageCount, Hash = Characters.Hash,
            Sets = sets.Count <= GlyphSheetMark.MostSets && sets.All(s => s.Set.Code > 0) ? [.. sets.Select(s => (s.Set.Code, s.Times))] : null,
        };
    }

    /// <summary>The place (<paramref name="x"/>, <paramref name="y"/>) of the sheet, in units from the frame's top-left corner, on a page drawn at <paramref name="dpi"/> pixels an inch.</summary>
    public (float X, float Y) ToPixels(float x, float y, float dpi)
    {
        float unit = _frame.Width / GlyphSheetLayout.FrameWidth, scale = dpi / MillimetresPerInch;
        return ((_frame.X + x * unit) * scale, (_frame.Y + y * unit) * scale);
    }

    /// <summary>The pixels of one sheet unit on a page drawn at <paramref name="dpi"/> pixels an inch.</summary>
    public float PixelsPerUnit(float dpi) => _frame.Width / GlyphSheetLayout.FrameWidth * dpi / MillimetresPerInch;

    /// <summary>
    /// The characters whose cells are labelled with their code points, once each: none of <paramref name="fonts"/> draws their
    /// label. A character or mark none of them has is made to look like them (<see cref="MadeLabels"/>); a mark that cannot be
    /// is shown on a letter written with it (Unicode's decomposition) that one of them has.
    /// </summary>
    public IReadOnlyList<CharacterSetItem> Unlabelled(IReadOnlyList<IFontFace> fonts)
    {
        ArgumentNullException.ThrowIfNull(fonts);
        var made = Labels(fonts);
        return [.. Characters.Entries.Select(e => e.Item).Distinct().Where(item => LabelOf(item, fonts, made) is null)];
    }

    /// <summary>The characters of the cells' labels none of <paramref name="fonts"/> has, whose shapes are made to look like one of them (<see cref="FontCompleters.ForText"/>), and why a font was used as it is.</summary>
    public TextFonts MadeLabels(IReadOnlyList<IFontFace> fonts)
    {
        ArgumentNullException.ThrowIfNull(fonts);
        return Labels(fonts);
    }

    /// <summary>
    /// Page <paramref name="page"/> (from 0) drawn at <paramref name="dpi"/> pixels an inch, in grey on white, its labels
    /// and instructions set in <paramref name="fonts"/> (each in the first that has its characters).
    /// </summary>
    /// <exception cref="ArgumentException">No font, or a resolution not from 50 to 2400.</exception>
    public ImageData Draw(int page, IReadOnlyList<IFontFace> fonts, float dpi = 300f)
    {
        if (!(dpi is >= 50 and <= 2400))
        {
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"A sheet is drawn at 50 to 2400 pixels an inch, not {dpi}."), nameof(dpi));
        }

        var (shapes, texts) = Content(page, fonts, dpi);
        int width = (int)MathF.Round(Options.PageWidth / MillimetresPerInch * dpi), height = (int)MathF.Round(Options.PageHeight / MillimetresPerInch * dpi);
        using var canvas = new PageCanvas(width, height);
        var pen = Pens.Get(Pens.Ideal);
        ShapeDrawing.Draw(canvas, canvas.Ink, [(new ShapeStep("sheet"), shapes)], pen, pen.Read(PageOptions.None), 0, 1f, null, null);
        foreach (var (block, x, y) in texts)
        {
            TextRenderer.Draw(block, x, y, canvas.Blue, width, height);
        }

        float grey = 1f - Options.LabelTone;
        return canvas.Compose((1f, 1f, 1f), 1f, (grey, grey, grey), color: false);
    }

    /// <summary>
    /// Writes page <paramref name="page"/> (from 0) as vectors and text to <paramref name="to"/>, a page of the sheet's
    /// size (<see cref="PageSize"/>): the guides and marks as paths, the labels and instructions as text in
    /// <paramref name="fonts"/>, which a reader searches and copies.
    /// </summary>
    /// <exception cref="ArgumentException">No font.</exception>
    public void Write(IDocumentPageBuilder to, int page, IReadOnlyList<IFontFace> fonts)
    {
        ArgumentNullException.ThrowIfNull(to);
        const float Dpi = 300f;
        var (shapes, texts) = Content(page, fonts, Dpi);
        var style = new DocumentShapeStyle { Scale = 72f / Dpi, StrokeWidth = 1f, Cap = DocumentLineCap.Butt, Join = DocumentLineJoin.Miter };
        DocumentShapes.Write(to, shapes, style);
        style = style with { Ink = DocumentColour.Grey(1f - Options.LabelTone) };
        foreach (var (block, x, y) in texts)
        {
            DocumentShapes.Write(to, block, block.Text, x, y, style);
        }
    }

    /// <summary>A page's size in points.</summary>
    public (float Width, float Height) PageSize => (Options.PageWidth / MillimetresPerInch * 72f, Options.PageHeight / MillimetresPerInch * 72f);

    private void CheckPage(int page)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(page);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(page, PageCount);
    }

    // What a page is drawn from, in pixels at `dpi`: its marks, guides and carriers as shapes, and its texts, each with the
    // top-left corner it is set at.
    private (ShapePlan Shapes, List<(TextBlock Block, float X, float Y)> Texts) Content(int page, IReadOnlyList<IFontFace> fonts, float dpi)
    {
        CheckPage(page);
        ArgumentNullException.ThrowIfNull(fonts);
        if (fonts.Count == 0)
        {
            throw new ArgumentException("A sheet's labels are set in fonts: give at least one.", nameof(fonts));
        }

        var layout = Layout;
        float unit = PixelsPerUnit(dpi);
        var (left, top) = ToPixels(0, 0, dpi);
        float X(float x) => left + x * unit;
        float Y(float y) => top + y * unit;
        var areas = new List<ShapeArea>();
        var paths = new List<ShapePath>();
        void Box(float x, float y, float w, float h) => areas.Add(new ShapeArea([X(x), Y(y), X(x + w), Y(y), X(x + w), Y(y + h), X(x), Y(y + h)], 1f));

        // The corner marks: a ring one unit thick around a square of three.
        const float Square = GlyphSheetLayout.MarkSize;
        for (int corner = 0; corner < 4; corner++)
        {
            var (cx, cy) = layout.MarkCentre(corner);
            float x = cx - Square / 2, y = cy - Square / 2;
            Box(x, y, Square, 1);
            Box(x, y + Square - 1, Square, 1);
            Box(x, y + 1, 1, Square - 2);
            Box(x + Square - 1, y + 1, 1, Square - 2);
            Box(cx - 1.5f, cy - 1.5f, 3, 3);
        }

        // The page mark, each column's runs of black modules as one box.
        var modules = Mark(page).Encode();
        const float Module = GlyphSheetMark.ModuleSize;
        for (int column = 0; column < GlyphSheetMark.Columns; column++)
        {
            for (int row = 0; row < GlyphSheetMark.Rows; row++)
            {
                int last = row;
                while (last < GlyphSheetMark.Rows && modules[column * GlyphSheetMark.Rows + last])
                {
                    last++;
                }

                if (last > row)
                {
                    var (mx, my) = GlyphSheetMark.ModuleCentre(column, row);
                    Box(mx - Module / 2, my - Module / 2, Module, (last - row) * Module);
                    row = last;
                }
            }
        }

        // The cells written on this page.
        var made = Labels(fonts);
        var texts = new List<(TextBlock, float, float)>();
        int rows = 0;
        float line = Math.Max(0.5f, layout.GuideWidth * unit), tone = Options.Guides;
        void Line(float x0, float y0, float x1, float y1, float share, float thickness = 1f)
        {
            if (tone * share > 0)
            {
                paths.Add(new ShapePath([X(x0), Y(y0), X(x1), Y(y1)], width: line * thickness, tone: tone * share));
            }
        }

        for (int i = 0; i < _places.Length; i++)
        {
            var (at, column, row) = _places[i];
            if (at != page)
            {
                continue;
            }

            rows = Math.Max(rows, row + 1);
            var item = Characters.Entries[i].Item;
            var (x, y) = layout.CellCorner(column, row);
            float right = x + layout.CellWidth, baseline = y + layout.Baseline, em = layout.Size;
            const float Inset = GlyphSheetLayout.Inset;
            foreach (var (from, to) in layout.BaselineRuns(item))
            {
                Line(x + from, baseline, x + to, baseline, 1f);
            }

            Line(x + Inset, baseline - layout.XHeight * em, right - Inset, baseline - layout.XHeight * em, 0.6f);
            Line(x + Inset, baseline - layout.Ascender * em, right - Inset, baseline - layout.Ascender * em, 0.6f);
            if (layout.Descender > 0)
            {
                Line(x + Inset, baseline + layout.Descender * em, right - Inset, baseline + layout.Descender * em, 0.6f);
            }

            // Where a joined form's stroke runs on: a thicker piece of the baseline on that side.
            foreach (var (from, to) in layout.JoinRuns(item))
            {
                Line(x + from, baseline, x + to, baseline, 1f, GlyphSheetLayout.JoinThickness);
            }

            float middle = (x + right) / 2;
            foreach (var stroke in item.Carrier)
            {
                var source = stroke.Points.Span;
                var points = new float[source.Length];
                for (int p = 0; p < points.Length; p += 2)
                {
                    points[p] = X(middle + source[p] * em);
                    points[p + 1] = Y(baseline - source[p + 1] * em);
                }

                if (tone > 0)
                {
                    paths.Add(new ShapePath(points, width: stroke.Width * em * unit, tone: tone * 0.8f));
                }
            }

            Label(texts, item, Characters.Entries[i].Set.RightToLeft, fonts, made, X(x), Y(y), layout.CellWidth * unit, layout.LabelHeight * unit);
        }

        // The borders of the rows in use, and a dot at every corner of the grid.
        var (gridLeft, gridTop) = layout.CellCorner(0, 0);
        var (gridRight, _) = layout.CellCorner(layout.Columns, 0);
        float gridBottom = layout.CellCorner(0, rows).Y;
        for (int row = 0; row <= rows && rows > 0; row++)
        {
            Line(gridLeft, layout.CellCorner(0, row).Y, gridRight, layout.CellCorner(0, row).Y, 0.8f);
        }

        for (int column = 0; column <= layout.Columns && rows > 0; column++)
        {
            Line(layout.CellCorner(column, 0).X, gridTop, layout.CellCorner(column, 0).X, gridBottom, 0.8f);
        }

        for (int row = 0; row <= layout.Rows; row++)
        {
            for (int column = 0; column <= layout.Columns; column++)
            {
                var (x, y) = layout.CellCorner(column, row);
                areas.Add(Disc(X(x), Y(y), GlyphSheetLayout.DotSize / 2 * unit));
            }
        }

        Foot(texts, page, fonts, X, Y, unit);
        return (new ShapePlan(paths, areas), texts);
    }

    private static ShapeArea Disc(float x, float y, float radius)
    {
        const int Sides = 16;
        var points = new float[2 * Sides];
        for (int i = 0; i < Sides; i++)
        {
            double angle = 2 * Math.PI * i / Sides;
            points[2 * i] = x + radius * (float)PortableMath.Cos(angle);
            points[2 * i + 1] = y + radius * (float)PortableMath.Sin(angle);
        }

        return new ShapeArea(points, 1f);
    }

    private static bool IsMarks(CharacterSetItem item) => item.Text.EnumerateRunes().All(r => UnicodeText.IsMark(r.Value));

    // The fonts, with what the labels no font has need made in one of them.
    private TextFonts Labels(IReadOnlyList<IFontFace> fonts) =>
        FontCompleters.ForText(fonts, string.Join('\n', Characters.Entries.Where(e => e.Copy == 0).Select(e => e.Item).Where(i => FontOf(i.Label, fonts) is null).Select(i => i.Label)),
            Options.FontCompleter, Options.FontCompletion);

    // A label's text and the font it is drawn in; null when it is the code points that say it.
    private static (string Text, IFontFace Font)? LabelOf(CharacterSetItem item, IReadOnlyList<IFontFace> fonts, TextFonts made)
    {
        if (FontOf(item.Label, fonts) is { } font)
        {
            return (item.Label, font);
        }

        // A mark in a letter of the fonts' own, before one drawn with no font to match.
        (string, IFontFace)? drawn = made.Completed is { } face && FontOf(item.Label, [face]) is not null ? (item.Label, face) : null;
        return drawn is not null && !made.Unmatched ? drawn : (IsMarks(item) ? Carrying(item.Text, fonts) : null) ?? drawn;
    }

    // The first letter Unicode writes as a letter and these marks that one of the fonts has.
    private static (string Text, IFontFace Font)? Carrying(string marks, IReadOnlyList<IFontFace> fonts)
    {
        const int Last = 0xFFFF;                                               // the composed letters are all in the first plane
        int[] wanted = [.. marks.EnumerateRunes().Select(r => r.Value)];
        Span<int> parts = stackalloc int[UnicodeNormalization.MaxDecompositionLength(false)];
        for (int c = 0xC0; c <= Last; c++)
        {
            if (Rune.IsValid(c) && UnicodeNormalization.Decompose(c, parts, compatibility: false) == wanted.Length + 1 && parts.Slice(1, wanted.Length).SequenceEqual(wanted)
                && !UnicodeText.IsMark(parts[0]) && FontOf(char.ConvertFromUtf32(c), fonts) is { } font)
            {
                return (char.ConvertFromUtf32(c), font);
            }
        }

        return null;
    }

    // A cell's label at the start of its strip, on a line common to every label, smaller where it would not fit, and its
    // note beside it at the other end where there is room.
    private static void Label(List<(TextBlock, float, float)> texts, CharacterSetItem item, bool rightToLeft, IReadOnlyList<IFontFace> fonts, TextFonts made, float x, float y, float width, float height)
    {
        float inset = 0.06f * width, line = y + 0.72f * height;
        var (text, font) = LabelOf(item, fonts, made) is { } label ? (label.Text, (IFontFace?)label.Font) : (item.Label, null);
        float size = 0.86f * height;
        if (font is null)
        {
            (text, size) = (item.Codes, 0.42f * height);                        // no font draws it: its code points and form
            font = FontOf(text, fonts);
            if (font is null)
            {
                return;
            }
        }

        var (block, box) = Fit(text, font, fonts, size, 0.62f * width, 0.62f * height, 0.24f * height);
        if (block.Style.Size < 0.9f * size && box.Right - box.Left < 0.6f * width)
        {
            // Too tall or too deep for the common line (a mark over a letter, a tail): as large as the strip holds, in its middle.
            (block, box) = Fit(text, font, fonts, size, 0.62f * width, float.MaxValue, float.MaxValue, 0.84f * height);
            line = y + 0.03f * height + (height - (box.Bottom - box.Top)) / 2 + block.Lines[0].Baseline - box.Top;
        }

        float at = rightToLeft ? x + width - inset - box.Right : x + inset - box.Left;
        texts.Add((block, at, line - block.Lines[0].Baseline));
        if (item.Note is { } note && FontOf(note, fonts) is { } noteFont)
        {
            var (small, noteBox) = Fit(note, noteFont, fonts, 0.42f * height, 0.55f * width, height, height);
            if (noteBox.Right - noteBox.Left + (box.Right - box.Left) + 3 * inset <= width)
            {
                texts.Add((small, rightToLeft ? x + inset - noteBox.Left : x + width - inset - noteBox.Right, y + 0.72f * height - small.Lines[0].Baseline));
            }
        }
    }

    // The instructions and the page number between the bottom corner marks, each line shrunk to fit.
    private void Foot(List<(TextBlock, float, float)> texts, int page, IReadOnlyList<IFontFace> fonts, Func<float, float> toX, Func<float, float> toY, float unit)
    {
        float x = toX(GlyphSheetLayout.MarkSize + 2), width = (GlyphSheetLayout.FrameWidth - 2 * GlyphSheetLayout.MarkSize - 4) * unit;
        string title = string.Create(CultureInfo.InvariantCulture, $"{Options.Title}  {page + 1} / {PageCount}   {Characters}");
        float at = Layout.FrameHeight - GlyphSheetLayout.MarkSize + 2.6f;
        foreach (string text in (ReadOnlySpan<string>)[Options.Note, title])
        {
            if (!string.IsNullOrWhiteSpace(text) && FontOf(text, fonts) is { } font)
            {
                var (block, box) = Fit(text, font, fonts, 2.9f * unit, width, 4 * unit, 4 * unit);
                texts.Add((block, x + (width - (box.Right - box.Left)) / 2 - box.Left, toY(at) - block.Lines[0].Baseline));
            }

            at += 3.4f;
        }
    }

    // A line of text at `size`, made smaller until its ink is no wider than `width`, and reaches no more than `above` over
    // its line and `below` under it, and `tall` in all; with its ink's box around the line's start.
    private static (TextBlock Block, (float Left, float Top, float Right, float Bottom) Ink) Fit(string text, IFontFace font, IReadOnlyList<IFontFace> fonts, float size, float width, float above, float below,
        float tall = float.MaxValue)
    {
        for (int pass = 0; ; pass++)
        {
            var block = TextLayout.Layout(text.Replace('\n', ' '), new TextStyle(font, size) { Fallbacks = [.. fonts.Where(f => !ReferenceEquals(f, font))] });
            float left = float.MaxValue, top = float.MaxValue, right = float.MinValue, bottom = float.MinValue, baseline = block.Lines[0].Baseline;
            foreach (var glyph in block.Lines[0].Glyphs)
            {
                var outline = glyph.Font.Outline(glyph.Glyph);
                if (!outline.IsEmpty)
                {
                    var (x0, y0, x1, y1) = outline.Bounds();
                    (left, right) = (Math.Min(left, glyph.X + x0 * glyph.Scale), Math.Max(right, glyph.X + x1 * glyph.Scale));
                    (top, bottom) = (Math.Min(top, glyph.Y - y1 * glyph.Scale), Math.Max(bottom, glyph.Y - y0 * glyph.Scale));
                }
            }

            if (right <= left)
            {
                return (block, (0, 0, 0, 0));
            }

            float shrink = Math.Min(Math.Min(1f, tall / Math.Max(1e-3f, bottom - top)), Math.Min(width / (right - left), Math.Min(above / Math.Max(1e-3f, baseline - top), below / Math.Max(1e-3f, bottom - baseline))));
            if (shrink >= 0.995f || pass == 3)
            {
                return (block, (left, top, right, bottom));
            }

            size *= shrink;
        }
    }

    // The first font that has every character of a text; null when none has.
    private static IFontFace? FontOf(string text, IReadOnlyList<IFontFace> fonts)
    {
        foreach (var font in fonts)
        {
            bool all = true;
            foreach (var rune in text.EnumerateRunes())
            {
                all &= rune.Value is '\n' or '\r' || font.Glyph(rune.Value) != 0;
            }

            if (all)
            {
                return font;
            }
        }

        return null;
    }
}
