// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using Idrak.Abstraction.Devices;
using Idrak.Imaging;

namespace Idrak.Vision;

/// <summary>
/// "sheet": a filled glyph sheet (<see cref="GlyphSheet"/>) read back. The page is found however it lies in the image (its
/// corner marks, its page mark, the dots at its cells' corners: <see cref="SheetFinder"/>), its ink straightened at the
/// image's own scale, and what was printed taken off it: each printed line is followed along the page and its place, width
/// and tone measured where it runs (<see cref="SheetGuide"/>), so it is taken out of the ink over it whether it came out
/// pale, uneven, broken or as dark as the pen, and a stroke across it stays whole. The ink's pieces then go to the cell
/// that holds most of them, writing that touches the next cell's is cut from it and said to be, specks (smaller than the
/// pen makes) are dropped, and each cell's ink is a glyph with the sheet's own baseline and size. Cells without ink or
/// filled over are reported by what they were asked for. Which characters the sheet asks for
/// comes from its page mark (<see cref="CharacterSets"/>) or the settings; nothing here names a script.
/// </summary>
internal sealed class SheetGlyphSource : IGlyphSource
{
    /// <summary>The character sets the sheet asks for (SET or SET*TIMES between ':' or ','), when its page mark does not name them or others are meant.</summary>
    internal const string CharactersKey = "chars";

    /// <summary>A file of characters the sheet was made from (<see cref="CharacterSet.Read"/>), or several between '|'.</summary>
    internal const string FileKey = "chars-file";

    /// <summary>How many times each character of <see cref="CharactersKey"/> and <see cref="FileKey"/> is written, where the set does not say (1).</summary>
    internal const string TimesKey = "times";

    /// <summary>The page's number (from 1), for a page whose page mark cannot be read: a sheet of the settings' characters in the default layout; 0, the default: read it.</summary>
    internal const string PageKey = "page";

    /// <summary>Which ink is the writing: any (the default), coloured (a coloured pen; black print, stamps and copies left out) or dark.</summary>
    internal const string InkKey = "ink";

    /// <summary>The least darkness that belongs to a stroke, a share of the pen's own (0.2).</summary>
    internal const string LevelKey = "level";

    /// <summary>The least darkness a piece of ink reaches somewhere to count, a share of the pen's own (0.5).</summary>
    internal const string StrongKey = "strong";

    /// <summary>
    /// The smallest piece kept: its ink (a pixel as dark as the pen counts 1, a paler one less) as a share of the square of
    /// the pen's width (0.35). Measured on real pages, a pen's smallest dots hold 0.43 and more, specks of the paper 0.3 at most.
    /// </summary>
    internal const string SpeckKey = "speck";

    /// <summary>The share of a piece's ink that may lie in a neighbouring cell before it is looked at as the writing of both, and cut between them (0.15).</summary>
    internal const string OverlapKey = "overlap";

    /// <summary>The share of a cell's writing space covered with ink that counts as filled over (0.5).</summary>
    internal const string OverfullKey = "overfull";

    /// <summary>How alike a character's copies must be before one is doubted, 0 to 1 (0.35; read when it was written three times or more).</summary>
    internal const string LikenessKey = "likeness";

    /// <summary>Whether the straightened page is kept with the glyphs (off).</summary>
    internal const string StraightenedKey = "straightened";

    private static readonly OptionKeys Own = new(CharactersKey, FileKey, TimesKey, PageKey, InkKey, LevelKey, StrongKey, SpeckKey, OverlapKey, OverfullKey, LikenessKey, StraightenedKey);

    private static readonly Settings Defaults = new(PageOptions.None);

    /// <inheritdoc/>
    public string Name => GlyphSources.Sheet;

    /// <inheritdoc/>
    public string Summary => "a filled glyph sheet: the page straightened by its corner marks and dots, its guides and labels taken off, each cell's ink a glyph";

    /// <inheritdoc/>
    public IReadOnlySet<string> Keys => Own;

    /// <inheritdoc/>
    public GlyphSourceSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.Count == 0 ? Defaults : new Settings(options);
    }

    /// <inheritdoc/>
    public FoundGlyphs Find(GlyphSourceRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var own = request.Settings as Settings ?? (Settings)Read(request.Settings.Options);
        using var ink = InkPage.Of(request.Image);
        if (SheetFinder.Locate(ink, own.Known, out string? why) is not { } map)
        {
            return new FoundGlyphs([], []) { Notes = [why!] };
        }

        var mark = map.Mark;
        if (Characters(own, mark) is not { } characters)
        {
            return new FoundGlyphs([], []) { Notes = [Unnamed(own, mark)], Page = mark.Page, Pages = mark.Pages };
        }

        using var tint = own.Ink == InkKind.Any ? null : InkPage.Of(request.Image, InkKind.Coloured);
        return new Page(request.Image, ink, tint, map, characters, own).Read();
    }

    // The sheet's characters: the settings', or the sets its page mark names; null when they are not the ones it was made from.
    private static CharacterList? Characters(Settings own, GlyphSheetMark mark)
    {
        var list = own.Characters;
        if (list is null && mark.Sets is { Count: > 0 } sets)
        {
            var named = sets.Select(s => (Set: CharacterSets.WithCode(s.Code), s.Times)).ToList();
            list = named.Any(s => s.Set is null) ? null : new CharacterList([.. named.Select(s => (s.Set!, s.Times))]);
        }

        return list?.Hash == mark.Hash ? list : null;
    }

    private static string Unnamed(Settings own, GlyphSheetMark mark) =>
        own.Characters is { } given ? $"the sheet was made from other characters than the ones given ({given})"
        : mark.Sets is null ? $"the sheet was made from characters of its own: give them with {CharactersKey} or {FileKey}"
        : mark.Sets.FirstOrDefault(s => CharacterSets.WithCode(s.Code) is null) is { Code: > 0 } unknown
            ? $"the sheet asks for the character set number {unknown.Code}, which is not registered (registered: {string.Join(", ", CharacterSets.Names)})"
        : "the sheet's character sets have changed since it was made: give the characters it was made from";

    private sealed class Settings : GlyphSourceSettings
    {
        public Settings(IReadOnlyDictionary<string, string> options) : base(options)
        {
            string? sets = null;
            var files = new List<string>();
            int times = 1, page = 0;
            foreach (var (raw, value) in options)
            {
                string key = raw.ToLowerInvariant(), what = $"The sheet source's {key}";
                switch (key)
                {
                    case CharactersKey: sets = value; break;
                    case FileKey: files.AddRange(value.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)); break;
                    case TimesKey: times = PageOptions.Integer(what, value, 1, 255); break;
                    case PageKey: page = PageOptions.Integer(what, value, 0, GlyphSheetMark.MostPages); break;
                    case InkKey:
                        Ink = PageOptions.Choice(what, value, "any", "coloured", "dark") switch { "coloured" => InkKind.Coloured, "dark" => InkKind.Dark, _ => InkKind.Any };
                        break;
                    case LevelKey: Level = PageOptions.Number(what, value, 0.02f, 0.9f); break;
                    case StrongKey: Strong = PageOptions.Number(what, value, 0.02f, 1f); break;
                    case SpeckKey: Speck = PageOptions.Number(what, value, 0, 20); break;
                    case OverlapKey: Overlap = PageOptions.Number(what, value, 0, 0.5f); break;
                    case OverfullKey: Overfull = PageOptions.Number(what, value, 0.05f, 1f); break;
                    case LikenessKey: Likeness = PageOptions.Number(what, value, 0, 1f); break;
                    case StraightenedKey: Straightened = PageOptions.Switch(what, value); break;
                    default: throw new ArgumentException($"The glyph source sheet has no option '{raw}' (its options: {Own}).", nameof(options));
                }
            }

            if (sets is not null || files.Count > 0)
            {
                Characters = GlyphSheet.ToWrite(CharacterList.Parse(sets, times, [.. files]));
            }

            if (page > 0)
            {
                var sheet = Characters is { } list ? new GlyphSheet(list) : throw new ArgumentException($"The sheet source's {PageKey} says which page of a sheet it is: give the sheet's characters too ({CharactersKey} or {FileKey}).", nameof(options));
                Known = page <= sheet.PageCount ? sheet.Mark(page - 1) : throw new ArgumentException($"The sheet of {list} has {sheet.PageCount} pages, not {page}.", nameof(options));
            }
        }

        public CharacterList? Characters { get; }

        public GlyphSheetMark? Known { get; }

        public InkKind Ink { get; }

        public float Level { get; } = 0.2f;

        public float Strong { get; } = 0.5f;

        public float Speck { get; } = 0.35f;

        public float Overlap { get; } = 0.15f;

        public float Overfull { get; } = 0.5f;

        public float Likeness { get; } = 0.35f;

        public bool Straightened { get; }
    }

    // One page being read: the canvas is the straightened page, `_unit` pixels a sheet unit, the frame's corner at
    // (_left, _top); its window holds the grid, the part that is worked on.
    private sealed class Page
    {
        private readonly ImageData _image;
        private readonly InkPage _ink;
        private readonly InkPage? _tint;                                       // the coloured ink alone, when the pen is told by its colour
        private readonly SheetMap _map;
        private readonly Settings _own;
        private readonly CharacterList _characters;
        private readonly GlyphSheetLayout _layout;
        private readonly double _left, _top, _unit;
        private readonly int _canvasWidth, _canvasHeight, _rows;
        private readonly PixelBox _window;
        private readonly int[] _columnAt, _rowAt;                              // where each column and row of cells starts, in window pixels
        private readonly int[] _entry;                                         // each cell's entry of the characters, or -1
        private bool _labelsLikePen;                                           // the labels came out as dark as the pen: told by their place alone
        private byte _labelLimit;                                              // else the tone between theirs and the pen's (0: no label)
        private readonly List<SheetGuide>[] _across, _down;                    // the printed lines, by row and by column of cells
        private SheetGuide[] _guides = [];
        private InkTones _tones;

        public Page(ImageData image, InkPage ink, InkPage? tint, SheetMap map, CharacterList characters, Settings own)
        {
            (_image, _ink, _tint, _map, _own, _characters, _layout) = (image, ink, tint, map, own, characters, map.Mark.Layout);
            _unit = map.Unit;

            // A page that lies upright in its image keeps its place, so its boxes are the image's own; any other goes on a
            // canvas of its own.
            var (cx, cy) = map.At(GlyphSheetLayout.FrameWidth / 2, _layout.FrameHeight / 2);
            double left = cx - GlyphSheetLayout.FrameWidth / 2 * _unit, top = cy - _layout.FrameHeight / 2 * _unit, off = 0;
            for (int corner = 0; corner < 4; corner++)
            {
                var (mx, my) = _layout.MarkCentre(corner);
                var (px, py) = map.At(mx, my);
                off = Math.Max(off, Math.Max(Math.Abs(px - left - mx * _unit), Math.Abs(py - top - my * _unit)));
            }

            bool inPlace = off < 4 * _unit && left >= 0 && top >= 0 && left + GlyphSheetLayout.FrameWidth * _unit <= image.Width && top + _layout.FrameHeight * _unit <= image.Height;
            Upright = inPlace;
            const double Edge = 2;
            (_left, _top) = inPlace ? (left, top) : (Edge * _unit, Edge * _unit);
            (_canvasWidth, _canvasHeight) = inPlace ? (image.Width, image.Height)
                : ((int)Math.Ceiling((GlyphSheetLayout.FrameWidth + 2 * Edge) * _unit), (int)Math.Ceiling((_layout.FrameHeight + 2 * Edge) * _unit));

            // The cells of this page.
            _entry = new int[_layout.CellsPerPage];
            Array.Fill(_entry, -1);
            var places = GlyphSheet.Places(characters, _layout);
            for (int i = 0; i < places.Length; i++)
            {
                if (places[i].Page == map.Mark.Page - 1)
                {
                    _entry[places[i].Row * _layout.Columns + places[i].Column] = i;
                    _rows = Math.Max(_rows, places[i].Row + 1);
                }
            }

            const double Around = 1.5;
            var (x0, y0) = _layout.CellCorner(0, 0);
            var (x1, y1) = _layout.CellCorner(_layout.Columns, _rows);
            int wx = Math.Max(0, (int)Math.Floor(_left + (x0 - Around) * _unit)), wy = Math.Max(0, (int)Math.Floor(_top + (y0 - Around) * _unit));
            _window = new PixelBox(wx, wy, Math.Min(_canvasWidth, (int)Math.Ceiling(_left + (x1 + Around) * _unit)) - wx, Math.Min(_canvasHeight, (int)Math.Ceiling(_top + (y1 + Around) * _unit)) - wy);

            // Every pixel of the window belongs to one cell; those outside the grid to the cell beside them.
            _columnAt = new int[_layout.Columns + 1];
            _rowAt = new int[_rows + 1];
            for (int c = 1; c < _layout.Columns; c++)
            {
                _columnAt[c] = (int)Math.Round(Column(_layout.CellCorner(c, 0).X));
            }

            for (int r = 1; r < _rows; r++)
            {
                _rowAt[r] = (int)Math.Round(RowOf(_layout.CellCorner(0, r).Y));
            }

            _columnAt[^1] = _window.Width;
            _rowAt[^1] = _window.Height;
            (_across, _down) = Guides();
        }

        /// <summary>Whether the canvas is the image itself.</summary>
        private bool Upright { get; }

        // A sheet place in window pixels (the left edge of pixel 0 at 0).
        private double Column(double x) => _left + x * _unit - _window.X;

        private double RowOf(double y) => _top + y * _unit - _window.Y;

        public FoundGlyphs Read()
        {
            var notes = new List<string>();
            if (_map.CornerMissing)
            {
                notes.Add("one corner mark was not found: the page was placed by the other three and the cells' dots");
            }

            int all = (_layout.Columns + 1) * (_layout.Rows + 1);
            if (_map.Dots < all / 4)
            {
                notes.Add($"only {_map.Dots} of the page's {all} registration dots were found: the page is placed by its corner marks alone");
            }

            int width = _window.Width, height = _window.Height, size = width * height;
            byte[] raw = ArrayPool<byte>.Shared.Rent(size), clean = ArrayPool<byte>.Shared.Rent(size);
            byte[]? tint = _tint is null ? null : ArrayPool<byte>.Shared.Rent(size);
            try
            {
                if (tint is null)
                {
                    Straighten([_ink.Array], _ink.Width, _ink.Height, [raw], _window, [0]);
                }
                else
                {
                    Straighten([_ink.Array, _tint!.Array], _ink.Width, _ink.Height, [raw, tint], _window, [0, 0]);
                }

                Lift(raw, clean);
                var (glyphs, left) = Cells(clean, tint);
                return new FoundGlyphs(glyphs, left)
                {
                    Notes = notes, Page = _map.Mark.Page, Pages = _map.Mark.Pages, Set = _map.Mark.Hash.ToString("X8", CultureInfo.InvariantCulture),
                    Straightened = _own.Straightened ? Upright && IsFlat() ? _image : Straight() : null,
                };
            }
            finally
            {
                foreach (var guide in _guides)
                {
                    guide.Dispose();
                }

                ArrayPool<byte>.Shared.Return(raw);
                ArrayPool<byte>.Shared.Return(clean);
                if (tint is not null)
                {
                    ArrayPool<byte>.Shared.Return(tint);
                }
            }
        }

        // A part of the canvas filled from planes of the image's size.
        private void Straighten(IReadOnlyList<byte[]> planes, int w, int h, IReadOnlyList<byte[]> output, PixelBox part, byte[] fills) =>
            PerspectiveWarp.WarpPlanes(planes, w, h, output, part.Width, part.Height, (row, xs, ys) =>
                _map.Row((part.X + 0.5 - _left) / _unit, 1 / _unit, (part.Y + row + 0.5 - _top) / _unit, xs, ys), fills);

        // Whether the page lies in its image to within half a pixel everywhere (so the image is the straightened page).
        private bool IsFlat()
        {
            for (int r = 0; r <= _layout.Rows; r++)
            {
                for (int c = 0; c <= _layout.Columns; c++)
                {
                    var (x, y) = _layout.CellCorner(c, r);
                    var (px, py) = _map.At(x, y);
                    if (Math.Abs(px - _left - x * _unit) > 0.5 || Math.Abs(py - _top - y * _unit) > 0.5)
                    {
                        return false;
                    }
                }
            }

            return true;
        }

        // The whole page straightened, in the image's own channels.
        private ImageData Straight()
        {
            int channels = _image.Channels >= 3 ? 3 : 1, size = _canvasWidth * _canvasHeight;
            var planes = InkPage.Planes(_image, channels, out var rented);
            var arrays = new byte[channels][];
            var output = new byte[channels][];
            var levels = new float[256];
            for (int k = 0; k < 256; k++)
            {
                levels[k] = k / 255f;
            }

            for (int c = 0; c < channels; c++)
            {
                arrays[c] = rented.Count > 0 ? rented[c] : planes[c].ToArray();
                output[c] = new byte[size];
            }

            Straighten(arrays, _image.Width, _image.Height, output, new PixelBox(0, 0, _canvasWidth, _canvasHeight), [.. Enumerable.Repeat((byte)255, channels)]);
            rented.ForEach(plane => ArrayPool<byte>.Shared.Return(plane));
            return new ImageData(output, _canvasHeight, _canvasWidth, levels);
        }

        // Takes what was printed out of the ink: `raw` is read, `clean` written. Each printed line is followed and measured
        // along the whole page; then lines that nothing is written on go, and of the others what is print. Lines across the
        // page are done before lines down it, each row or column of cells by itself, so any thread count gives one result.
        private void Lift(byte[] raw, byte[] clean)
        {
            int width = _window.Width, height = _window.Height, size = width * height, cells = _layout.Columns * _rows;
            var labels = new byte[cells];
            HostParallel.For(cells, 1, (first, last) =>
            {
                for (int cell = first; cell < last; cell++)
                {
                    labels[cell] = Label(raw, cell);
                }
            });

            // As dark as nearly all labels are: some fonts' and letters' labels come out paler than others.
            byte[] printed = [.. labels.Where(l => l > 0).Order()];
            byte pen = Pen(raw), label = printed.Length > 0 ? printed[(int)(0.9 * (printed.Length - 1))] : (byte)0;
            var tones = _tones = new InkTones(pen, (byte)Math.Clamp((int)(_own.Level * pen), 1, 255));

            // Labels lighter than the pen are told from it by that; labels as dark are dropped piece by piece later.
            _labelsLikePen = label >= 0.82f * pen;
            byte labelLimit = _labelLimit = label > 0 && label < 0.82f * pen ? (byte)Math.Min(255, label + 0.35f * (pen - label)) : (byte)0;

            var guides = _guides = [.. _across.Concat(_down).SelectMany(g => g)];
            HostParallel.For(guides.Length, 1, (first, last) =>
            {
                for (int g = first; g < last; g++)
                {
                    guides[g].Measure(raw, tones);
                }
            });

            // A line written over from end to end takes the tones of the page's others of its kind.
            foreach (var kind in guides.GroupBy(g => g.Kind))
            {
                var known = kind.Where(g => g.Known > 0).Select(g => g.Whole()).ToList();
                if (known.Count > 0)
                {
                    var usual = (Half([.. known.Select(k => k.Tone)]), Half([.. known.Select(k => k.High)]), Half([.. known.Select(k => k.Left)]));
                    foreach (var guide in kind)
                    {
                        guide.Assume(usual);
                    }
                }
            }

            raw.AsSpan(0, size).CopyTo(clean);
            byte[] seen = ArrayPool<byte>.Shared.Rent(size);
            try
            {
                foreach (var set in (List<SheetGuide>[][])[_across, _down])
                {
                    HostParallel.For(set.Length, 1, (first, last) =>
                    {
                        for (int g = first; g < last; g++)
                        {
                            set[g].ForEach(guide => guide.LiftBare(clean, tones));
                        }
                    });
                }

                // What is left is the writing, the labels, the dots and scraps of the lines beside them: how wide the pen is
                // is told by the pieces larger than a dot that do not lie along a line. None: nothing on a line is writing.
                var pieces = InkPieces.Find(clean.AsSpan(0, size), width, new PixelBox(0, 0, width, height), tones.Edge);
                bool Writing(int p) => pieces.Areas[p] >= 1.3 * _unit * _unit && !Printed(pieces, p, CellOf(pieces.Boxes[p]), clean) && !OnLine(pieces.Boxes[p], line => line.Holds(pieces.Boxes[p]));
                bool any = Enumerable.Range(0, pieces.Count).Any(Writing);
                tones = _tones = tones with { Width = any ? InkShapes.PenWidth(pieces, Writing) : 0 };

                // The dots go before it is asked what lies beside a line: they stand on the borders' ends.
                Dots(clean, tones);
                clean.AsSpan(0, size).CopyTo(seen);
                foreach (var set in (List<SheetGuide>[][])[_across, _down])
                {
                    HostParallel.For(set.Length, 1, (first, last) =>
                    {
                        for (int g = first; g < last; g++)
                        {
                            set[g].ForEach(guide => guide.LiftCovered(seen, clean, tones));
                        }
                    });
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(seen);
            }

            if (labelLimit > 0)
            {
                for (int cell = 0; cell < cells; cell++)
                {
                    DropLabel(raw, clean, cell, labelLimit);
                }
            }
        }

        private static byte Half(byte[] tones)
        {
            Array.Sort(tones);
            return tones.Length == 0 ? (byte)0 : tones[tones.Length / 2];
        }

        // A cell's own pixels in the window.
        private PixelBox CellBox(int cell)
        {
            int c = cell % _layout.Columns, r = cell / _layout.Columns;
            return new PixelBox(_columnAt[c], _rowAt[r], _columnAt[c + 1] - _columnAt[c], _rowAt[r + 1] - _rowAt[r]);
        }

        // Every line printed on the page, in window pixels: those across it by row of cells, those down it by column.
        private (List<SheetGuide>[] Across, List<SheetGuide>[] Down) Guides()
        {
            // The dots place the page's map to about a fifth of a unit; the paper bends by as much between them.
            double half = _layout.GuideWidth / 2 * _unit, near = 0.7 * _unit, loose = 0.22 * _unit + 0.75;

            // A line's ends are round, and a scan's blur carries them a little further.
            double tip = half + 1.5;
            var across = Enumerable.Range(0, _rows + 1).Select(_ => new List<SheetGuide>()).ToArray();
            var down = Enumerable.Range(0, _layout.Columns + 1).Select(_ => new List<SheetGuide>()).ToArray();
            SheetGuide Guide(List<SheetGuide> to, GuideKind kind, bool runsDown, double thick)
            {
                int texture = thick > 1.5 * half ? Math.Clamp((int)Math.Round(0.2 * _unit), 1, 4) : 0;
                to.Add(new SheetGuide(kind, runsDown, thick, loose, Math.Max(6, (int)Math.Round(_unit)), texture, _window.Width, _window.Height));
                return to[^1];
            }

            for (int r = 0; r <= _rows; r++)
            {
                var line = Guide(across[r], GuideKind.Across, false, half);
                for (int c = 0; c < _layout.Columns; c++)
                {
                    var (x, y) = _layout.CellCorner(c, r);
                    line.Add(Column(x) + near, RowOf(y), Column(x + _layout.CellWidth) - near, RowOf(y));
                }
            }

            for (int c = 0; c <= _layout.Columns; c++)
            {
                var line = Guide(down[c], GuideKind.Down, true, half);
                for (int r = 0; r < _rows; r++)
                {
                    var (x, y) = _layout.CellCorner(c, r);
                    line.Add(RowOf(y) + near, Column(x), RowOf(y + _layout.CellHeight) - near, Column(x));
                }
            }

            // In the cells: the baseline and its thicker ends, the heights, and the shapes marks are written on, each stroke
            // of a shape a line of its own along its row or column of cells.
            var columnShapes = new List<SheetGuide>[_layout.Columns];
            double em = _layout.Size;
            for (int r = 0; r < _rows; r++)
            {
                var row = across[r];
                var baseline = Guide(row, GuideKind.Baseline, false, half);
                var join = Guide(row, GuideKind.Join, false, GlyphSheetLayout.JoinThickness * half);
                double[] heights = _layout.Descender > 0 ? [-_layout.XHeight, -_layout.Ascender, _layout.Descender] : [-_layout.XHeight, -_layout.Ascender];
                var levels = heights.Select(_ => Guide(row, GuideKind.Height, false, half)).ToArray();
                var rowShapes = new List<SheetGuide>();
                for (int c = 0; c < _layout.Columns; c++)
                {
                    if (_entry[r * _layout.Columns + c] is not (>= 0 and var entry))
                    {
                        continue;
                    }

                    var item = _characters.Entries[entry].Item;
                    var (x, y) = _layout.CellCorner(c, r);
                    double line = RowOf(y + _layout.Baseline), middle = x + _layout.CellWidth / 2;
                    foreach (var (from, to) in _layout.BaselineRuns(item))
                    {
                        baseline.Add(Column(x + from) - tip, line, Column(x + to) + tip, line);
                    }

                    foreach (var (from, to) in _layout.JoinRuns(item))
                    {
                        double end = GlyphSheetLayout.JoinThickness * half + 1.5;
                        join.Add(Column(x + from) - end, line, Column(x + to) + end, line);
                    }

                    for (int h = 0; h < levels.Length; h++)
                    {
                        double level = RowOf(y + _layout.Baseline + heights[h] * em);
                        levels[h].Add(Column(x + GlyphSheetLayout.Inset) - tip, level, Column(x + _layout.CellWidth - GlyphSheetLayout.Inset) + tip, level);
                    }

                    int flat = 0, steep = 0;
                    foreach (var stroke in item.Carrier)
                    {
                        var points = stroke.Points.Span;
                        double thick = stroke.Width / 2 * em * _unit;
                        for (int i = 2; i < points.Length; i += 2)
                        {
                            var (ax, ay) = (Column(middle + points[i - 2] * em), RowOf(y + _layout.Baseline - points[i - 1] * em));
                            var (bx, by) = (Column(middle + points[i] * em), RowOf(y + _layout.Baseline - points[i + 1] * em));
                            if (Math.Abs(bx - ax) >= Math.Abs(by - ay))
                            {
                                ((ax, ay), (bx, by)) = ax <= bx ? ((ax, ay), (bx, by)) : ((bx, by), (ax, ay));
                                while (rowShapes.Count <= flat)
                                {
                                    rowShapes.Add(Guide(row, GuideKind.Carrier, false, thick));
                                }

                                rowShapes[flat++].Add(ax - thick - 1.5, ay, bx + thick + 1.5, by);
                            }
                            else
                            {
                                ((ax, ay), (bx, by)) = ay <= by ? ((ax, ay), (bx, by)) : ((bx, by), (ax, ay));
                                var shapes = columnShapes[c] ??= [];
                                while (shapes.Count <= steep)
                                {
                                    shapes.Add(Guide(down[c], GuideKind.Carrier, true, thick));
                                }

                                shapes[steep++].Add(ay - thick - 1.5, ax, by + thick + 1.5, bx);
                            }
                        }
                    }
                }
            }

            return (across, down);
        }

        // The strip of a cell that holds its label, inside its borders.
        private PixelBox Strip(int cell)
        {
            var (x, y) = _layout.CellCorner(cell % _layout.Columns, cell / _layout.Columns);
            double near = 0.6;
            int x0 = (int)Math.Ceiling(Column(x + near)), x1 = (int)Math.Floor(Column(x + _layout.CellWidth - near)), y0 = (int)Math.Ceiling(RowOf(y + near)), y1 = (int)Math.Floor(RowOf(y + _layout.LabelHeight));
            return new PixelBox(x0, y0, Math.Max(1, x1 - x0), Math.Max(1, y1 - y0));
        }

        // How dark a cell's label is: the level a tenth of the ink in its strip is over (0 for a strip without ink).
        private byte Label(byte[] raw, int cell)
        {
            Span<int> histogram = stackalloc int[256];
            histogram.Clear();
            var strip = Strip(cell);
            Count(raw, strip, histogram);
            return Over(histogram, 60, 0.1);
        }

        private void Count(byte[] ink, PixelBox box, Span<int> histogram)
        {
            for (int y = Math.Max(0, box.Y); y < Math.Min(_window.Height, box.Bottom); y++)
            {
                foreach (byte v in ink.AsSpan(y * _window.Width + box.X, box.Width))
                {
                    histogram[v]++;
                }
            }
        }

        // The level `share` of the values from `least` up lie over; 0 when there are fewer than eight.
        private static byte Over(ReadOnlySpan<int> histogram, int least, double share)
        {
            long total = 0;
            for (int v = least; v < 256; v++)
            {
                total += histogram[v];
            }

            if (total < 8)
            {
                return 0;
            }

            long above = (long)(share * total);
            int level = 255;
            while (level > least && (above -= histogram[level]) >= 0)
            {
                level--;
            }

            return (byte)level;
        }

        // How dark the pen is: the level a tenth of the ink in the cells' writing space is over.
        private byte Pen(byte[] ink)
        {
            Span<int> histogram = stackalloc int[256];
            histogram.Clear();
            for (int cell = 0; cell < _entry.Length && cell < _layout.Columns * _rows; cell++)
            {
                if (_entry[cell] >= 0)
                {
                    var (x, y) = _layout.CellCorner(cell % _layout.Columns, cell / _layout.Columns);
                    int x0 = (int)Math.Ceiling(Column(x + 1)), x1 = (int)Math.Floor(Column(x + _layout.CellWidth - 1)), y0 = (int)Math.Ceiling(RowOf(y + _layout.LabelHeight + 0.5));
                    Count(ink, new PixelBox(x0, y0, Math.Max(1, x1 - x0), (int)Math.Floor(RowOf(y + _layout.CellHeight - 1)) - y0), histogram);
                }
            }

            return Math.Max((byte)64, Over(histogram, 110, 0.1));
        }

        // In a cell's strip only ink darker than its label stays, with the edges of that ink.
        private void DropLabel(byte[] raw, byte[] clean, int cell, byte limit)
        {
            var strip = Strip(cell);
            int width = _window.Width;
            for (int y = Math.Max(1, strip.Y); y < Math.Min(_window.Height - 1, strip.Bottom); y++)
            {
                for (int x = Math.Max(1, strip.X); x < Math.Min(width - 1, strip.Right); x++)
                {
                    int i = y * width + x;
                    if (raw[i] == 0 || raw[i] > limit)
                    {
                        continue;
                    }

                    bool beside = raw[i - 1] > limit || raw[i + 1] > limit || raw[i - width] > limit || raw[i + width] > limit
                                  || raw[i - width - 1] > limit || raw[i - width + 1] > limit || raw[i + width - 1] > limit || raw[i + width + 1] > limit;
                    clean[i] = beside ? clean[i] : (byte)0;
                }
            }
        }

        // The dots at the cells' corners. Where strokes pass over one (ink on the circle around it, the borders being gone),
        // what lies between the places they cross the circle at stays.
        private void Dots(byte[] clean, InkTones tones)
        {
            int width = _window.Width, height = _window.Height;
            double radius = (GlyphSheetLayout.DotSize / 2 + 0.25) * _unit + 0.75, around = radius + 0.2 * _unit + 0.75;
            int places = Math.Max(24, (int)Math.Ceiling(2 * Math.PI * around));
            var inked = new bool[places];
            var strokes = new List<(double X, double Y, double Half)>();
            for (int r = 0; r <= _rows; r++)
            {
                for (int c = 0; c <= _layout.Columns; c++)
                {
                    var (sx, sy) = _layout.CellCorner(c, r);
                    double x = Column(sx), y = RowOf(sy), step = 2 * Math.PI / places;
                    int free = -1;
                    for (int k = 0; k < places; k++)
                    {
                        int px = (int)Math.Floor(x + around * PortableMath.Cos(k * step)), py = (int)Math.Floor(y + around * PortableMath.Sin(k * step));
                        inked[k] = (uint)px < (uint)width && (uint)py < (uint)height && clean[py * width + px] >= tones.Edge;
                        free = inked[k] ? free : k;
                    }

                    // The strokes crossing the circle: runs of ink along it about half as long as the pen is wide, or as wide
                    // as the pen where a border runs, which may not be gone so near the dot.
                    strokes.Clear();
                    for (int k = 1, run = 0; free >= 0 && k <= places; k++)
                    {
                        if (inked[(free + k) % places])
                        {
                            run++;
                            continue;
                        }

                        double wide = run * step * around, angle = (free + k - (run + 1) / 2.0) * step;
                        bool border = around * Math.Min(Math.Abs(PortableMath.Cos(angle)), Math.Abs(PortableMath.Sin(angle))) < 0.35 * _unit;
                        if (wide >= (border ? 0.8 : 0.45) * tones.Width && run > 0 && tones.Width > 0)
                        {
                            strokes.Add((x + around * PortableMath.Cos(angle), y + around * PortableMath.Sin(angle), wide / 2 + 0.5));
                        }

                        run = 0;
                    }

                    for (int py = Math.Max(0, (int)Math.Floor(y - radius)); py <= Math.Min(height - 1, (int)Math.Ceiling(y + radius)); py++)
                    {
                        for (int px = Math.Max(0, (int)Math.Floor(x - radius)); px <= Math.Min(width - 1, (int)Math.Ceiling(x + radius)); px++)
                        {
                            double dx = px + 0.5 - x, dy = py + 0.5 - y;
                            if (dx * dx + dy * dy <= radius * radius && free >= 0 && !Passes(px + 0.5, py + 0.5, x, y))
                            {
                                clean[py * width + px] = 0;
                            }
                        }
                    }
                }
            }

            // Whether a place lies on a stroke between two crossings, or on its way to the dot's middle from the only one.
            bool Passes(double px, double py, double x, double y)
            {
                for (int k = 0; k < strokes.Count; k++)
                {
                    var from = strokes[k];
                    var to = strokes.Count == 2 ? strokes[1 - k] : (X: x, Y: y, from.Half);
                    double dx = to.X - from.X, dy = to.Y - from.Y, length = Math.Max(1e-9, dx * dx + dy * dy);
                    double t = Math.Clamp(((px - from.X) * dx + (py - from.Y) * dy) / length, 0, 1), ex = px - from.X - t * dx, ey = py - from.Y - t * dy;
                    double half = from.Half + (to.Half - from.Half) * t;
                    if (ex * ex + ey * ey <= half * half)
                    {
                        return true;
                    }
                }

                return false;
            }
        }

        // The pieces of ink given to their cells, and each cell's glyph or why it has none.
        private (List<LabelledGlyph> Glyphs, List<GlyphLeftOut> LeftOut) Cells(byte[] clean, byte[]? tint)
        {
            int width = _window.Width, height = _window.Height, cells = _layout.Columns * _rows;
            byte pen = Pen(clean), level = (byte)Math.Clamp((int)(_own.Level * pen), 1, 255), strong = (byte)Math.Clamp((int)(_own.Strong * pen), 1, 255);
            var pieces = InkPieces.Find(clean.AsSpan(0, width * height), width, new PixelBox(0, 0, width, height), level);

            // The pen's width from the writing alone: the labels are printed thinner than a pen writes. A page nothing is
            // written on has scraps of its lines at most.
            bool Scrap(PixelBox box) => _tones.Width == 0 && OnLine(box, line => line.Holds(box));
            double stroke = InkShapes.PenWidth(pieces, p => Reaches(clean, pieces.Runs(p), strong) && !Scrap(pieces.Boxes[p]) && !Printed(pieces, p, CellOf(pieces.Boxes[p]), clean));

            // With no pen to go by, as wide as most write.
            stroke = Math.Max(stroke, _tones.Width > 0 ? _tones.Width : 0.6 * _unit);

            // A speck is told against the pen its own cell was written with, as several may have been used on a page.
            var writing = new List<int>?[cells];
            for (int p = 0; p < pieces.Count; p++)
            {
                int cell = CellOf(pieces.Boxes[p]);
                if (pieces.Areas[p] >= 8 && Reaches(clean, pieces.Runs(p), strong) && !Printed(pieces, p, cell, clean) && !Hugs(pieces.Boxes[p], 0.6 * stroke) && !Scrap(pieces.Boxes[p]))
                {
                    (writing[cell] ??= []).Add(p);
                }
            }

            var pens = new double[cells];
            HostParallel.For(cells, 1, (first, last) =>
            {
                for (int cell = first; cell < last; cell++)
                {
                    pens[cell] = writing[cell] is { } own ? InkShapes.Thickness(pieces, own) : 0;
                }
            });
            double[] known = [.. pens.Where(p => p > 0).Order()];
            double usual = known.Length > 0 && _tones.Width > 0 ? known[known.Length / 2] : stroke;
            double Least(int cell)
            {
                double wide = pens[cell] > 0 ? Math.Min(pens[cell], usual) : usual;
                return Math.Max(2, _own.Speck * wide * wide);
            }

            // Each piece's cell, by most of its ink. A piece with much of it in another cell as well waits until the others
            // are given out.
            var mine = new List<Part>?[cells];
            var alone = new long[cells];                                       // the ink a cell has of pieces that are its own
            var across = new List<(int Piece, int[] Cells, int[] Shares)>();
            Span<int> share = cells <= 1024 ? stackalloc int[cells] : new int[cells];
            share.Clear();
            var touched = new List<int>();
            for (int p = 0; p < pieces.Count; p++)
            {
                double least = Least(CellOf(pieces.Boxes[p]));
                if (pieces.Areas[p] < least || Held(clean, pieces.Runs(p)) < least * pen || Hugs(pieces.Boxes[p], 0.6 * stroke) || Scrap(pieces.Boxes[p]) || !Reaches(clean, pieces.Runs(p), strong) || tint is not null && !Wanted(clean, tint, pieces.Runs(p), strong))
                {
                    continue;
                }

                touched.Clear();
                foreach (var run in pieces.Runs(p))
                {
                    int row = CellAt(_rowAt, run.Y) * _layout.Columns;
                    for (int c = CellAt(_columnAt, run.X0); c < _layout.Columns && _columnAt[c] < run.X1; c++)
                    {
                        int part = Math.Min(run.X1, _columnAt[c + 1]) - Math.Max(run.X0, _columnAt[c]);
                        if (share[row + c] == 0)
                        {
                            touched.Add(row + c);
                        }

                        share[row + c] += part;
                    }
                }

                int most = touched[0];
                foreach (int cell in touched)
                {
                    most = share[cell] > share[most] ? cell : most;
                }

                int[] others = [.. touched.Where(c => c != most)];
                bool wide = false;
                foreach (int cell in others)
                {
                    wide |= share[cell] > _own.Overlap * pieces.Areas[p] && share[cell] >= least;
                }

                if (wide)
                {
                    int[] owners = [most, .. others], shares = new int[owners.Length];
                    for (int i = 0; i < owners.Length; i++)
                    {
                        shares[i] = share[owners[i]];
                    }

                    across.Add((p, owners, shares));
                }
                else if (!Printed(pieces, p, most, clean) && !Tick(pieces.Boxes[p], most))
                {
                    (mine[most] ??= []).Add(new Part(p, pieces.Boxes[p], pieces.Areas[p], null));
                    alone[most] += pieces.Areas[p];
                }

                foreach (int cell in touched)
                {
                    share[cell] = 0;
                }
            }

            var beside = new int[cells];                                       // a cell whose writing runs into another's: that cell and
            var parted = new bool[cells];                                      // whether the two were written together and cut apart
            Array.Fill(beside, -1);
            foreach (var (p, owners, shares) in across)
            {
                double least = Least(owners[0]);

                // Ink in a cell nothing was asked in, or in one whose own writing is more than it, only runs over from its
                // own cell; else it is the writing of both, joined where they touch.
                var both = new List<int> { owners[0] };
                for (int i = 1; i < owners.Length; i++)
                {
                    if (_entry[owners[i]] >= 0 && shares[i] > _own.Overlap * pieces.Areas[p] && shares[i] >= least && alone[owners[i]] < shares[i])
                    {
                        both.Add(owners[i]);
                    }
                }

                if (both.Count == 1)
                {
                    (mine[owners[0]] ??= []).Add(new Part(p, pieces.Boxes[p], pieces.Areas[p], null));
                    beside[owners[0]] = beside[owners[0]] < 0 ? owners[1] : beside[owners[0]];
                    continue;
                }

                foreach (var (cell, part) in Parted(pieces, p, both))
                {
                    (mine[cell] ??= []).Add(part);
                    parted[cell] = true;
                    beside[cell] = both[0] == cell ? both[1] : both[0];
                }
            }

            // The writing alone, to see whether print is left in it.
            byte[] written = ArrayPool<byte>.Shared.Rent(width * height);
            var glyphs = new LabelledGlyph?[cells];
            var reasons = new string?[cells];
            try
            {
                Array.Clear(written, 0, width * height);
                foreach (var part in mine.Where(m => m is not null).SelectMany(m => m!))
                {
                    foreach (var run in part.Of(pieces))
                    {
                        clean.AsSpan(run.Y * width + run.X0, run.Length).CopyTo(written.AsSpan(run.Y * width + run.X0));
                    }
                }

                HostParallel.For(cells, 1, (first, last) =>
                {
                    for (int cell = first; cell < last; cell++)
                    {
                        if (_entry[cell] >= 0)
                        {
                            (glyphs[cell], reasons[cell]) = Glyph(cell, mine[cell], pieces, clean, written, pen, stroke, beside[cell], parted[cell]);
                        }
                    }
                });
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(written);
            }

            // In the list's order, whichever way the cells run.
            var order = Enumerable.Range(0, cells).Where(c => _entry[c] >= 0).OrderBy(c => _entry[c]).ToList();
            var found = new List<LabelledGlyph>();
            var left = new List<GlyphLeftOut>();
            foreach (int cell in order)
            {
                var item = _characters.Entries[_entry[cell]].Item;
                if (glyphs[cell] is { } glyph)
                {
                    found.Add(glyph);
                }
                else
                {
                    left.Add(new GlyphLeftOut(item.Text, item.Form, $"{reasons[cell]} ({Where(cell)})") { Cell = _entry[cell] });
                }
            }

            return (InkShapes.Doubted(found, _own.Likeness), left);
        }

        // A piece of ink that is a cell's, or the part of it that is.
        private readonly record struct Part(int Piece, PixelBox Box, long Area, InkRun[]? Runs)
        {
            public ReadOnlySpan<InkRun> Of(InkPieces pieces) => Runs is { } own ? own : pieces.Runs(Piece);
        }

        // A piece written in several cells at once, cut apart between them: at each border, where the least ink crosses near
        // it. What lies in a cell that is none of them goes to the nearest that is.
        private List<(int Cell, Part Part)> Parted(InkPieces pieces, int piece, List<int> owners)
        {
            int columns = _layout.Columns, near = Math.Max(2, (int)(1.5 * _unit));
            int[] columnAt = [.. _columnAt], rowAt = [.. _rowAt];
            foreach (int cell in owners)
            {
                if (cell % columns < columns - 1 && owners.Contains(cell + 1))
                {
                    int c = cell % columns + 1, r = cell / columns;
                    var crossing = new int[2 * near + 1];
                    foreach (var run in pieces.Runs(piece))
                    {
                        for (int k = 0; k < crossing.Length && run.Y >= _rowAt[r] && run.Y < _rowAt[r + 1]; k++)
                        {
                            int x = _columnAt[c] - near + k;
                            crossing[k] += run.X0 < x && x < run.X1 ? 1 : 0;
                        }
                    }

                    columnAt[c] = _columnAt[c] - near + Least(crossing);
                }

                if (owners.Contains(cell + columns))
                {
                    int r = cell / columns + 1, c = cell % columns;
                    var crossing = new int[2 * near + 1];
                    var rows = pieces.Runs(piece);
                    for (int i = 0; i < rows.Length; i++)
                    {
                        int k = rows[i].Y - _rowAt[r] + near;
                        if (k >= 0 && k < crossing.Length)
                        {
                            crossing[k] += Math.Max(0, Math.Min(rows[i].X1, _columnAt[c + 1]) - Math.Max(rows[i].X0, _columnAt[c]));
                        }
                    }

                    rowAt[r] = _rowAt[r] - near + Least(crossing);
                }
            }

            var runs = new List<InkRun>[owners.Count];
            foreach (var run in pieces.Runs(piece))
            {
                int row = CellAt(rowAt, run.Y);
                for (int c = CellAt(columnAt, run.X0); c < columns && columnAt[c] < run.X1; c++)
                {
                    var part = new InkRun(run.Y, Math.Max(run.X0, columnAt[c]), Math.Min(run.X1, columnAt[c + 1]));
                    if (part.Length <= 0)
                    {
                        continue;
                    }

                    int owner = owners.IndexOf(row * columns + c), away = int.MaxValue;
                    for (int i = 0; owner < 0 && i < owners.Count; i++)
                    {
                        away = Math.Min(away, Math.Abs(owners[i] / columns - row) + Math.Abs(owners[i] % columns - c));
                    }

                    owner = owner >= 0 ? owner : owners.FindIndex(o => Math.Abs(o / columns - row) + Math.Abs(o % columns - c) == away);
                    (runs[owner] ??= []).Add(part);
                }
            }

            var parts = new List<(int, Part)>();
            for (int i = 0; i < owners.Count; i++)
            {
                if (runs[i] is { } own)
                {
                    var box = new PixelBox(own[0].X0, own[0].Y, own[0].Length, 1);
                    long area = 0;
                    foreach (var run in own)
                    {
                        box = box.Union(new PixelBox(run.X0, run.Y, run.Length, 1));
                        area += run.Length;
                    }

                    parts.Add((owners[i], new Part(piece, box, area, [.. own])));
                }
            }

            return parts;

            // The place with the least ink, the nearest to the middle of those alike.
            static int Least(int[] ink)
            {
                int middle = ink.Length / 2, best = middle;
                for (int k = 1; k <= middle; k++)
                {
                    best = ink[middle - k] < ink[best] ? middle - k : best;
                    best = ink[middle + k] < ink[best] ? middle + k : best;
                }

                return best;
            }
        }

        private string Where(int cell) => string.Create(CultureInfo.InvariantCulture, $"page {_map.Mark.Page}, row {cell / _layout.Columns + 1}, column {cell % _layout.Columns + 1}");

        // The cell a box's middle lies in.
        private int CellOf(PixelBox box) => CellAt(_rowAt, box.Y + box.Height / 2) * _layout.Columns + CellAt(_columnAt, box.X + box.Width / 2);

        private static int CellAt(int[] starts, int place)
        {
            int cell = 0;
            while (cell < starts.Length - 2 && place >= starts[cell + 1])
            {
                cell++;
            }

            return cell;
        }

        // Whether a piece is a sliver of a printed line of its cell.
        private bool Hugs(PixelBox box, double thin) => OnLine(box, line => line.Hugs(box, thin, _tones));

        // Whether one of the lines printed in and around a box's cell is as asked.
        private bool OnLine(PixelBox box, Func<SheetGuide, bool> asked)
        {
            int row = CellAt(_rowAt, box.Y + box.Height / 2), column = CellAt(_columnAt, box.X + box.Width / 2);
            foreach (var lines in (ReadOnlySpan<List<SheetGuide>>)[_across[row], _across[row + 1], _down[column], _down[column + 1]])
            {
                foreach (var line in lines)
                {
                    if (asked(line))
                    {
                        return true;
                    }
                }
            }

            return false;
        }

        // The ink of a piece's pixels together.
        private long Held(byte[] ink, ReadOnlySpan<InkRun> runs)
        {
            long sum = 0;
            foreach (var run in runs)
            {
                foreach (byte v in ink.AsSpan(run.Y * _window.Width + run.X0, run.Length))
                {
                    sum += v;
                }
            }

            return sum;
        }

        private bool Reaches(byte[] ink, ReadOnlySpan<InkRun> runs, byte strong)
        {
            foreach (var run in runs)
            {
                foreach (byte v in ink.AsSpan(run.Y * _window.Width + run.X0, run.Length))
                {
                    if (v >= strong)
                    {
                        return true;
                    }
                }
            }

            return false;
        }

        // Whether a piece is of the ink asked for, by most of its dark pixels: judged piece by piece, so a stroke's pale
        // edges, where colour washes out, stay with it.
        private bool Wanted(byte[] ink, byte[] tint, ReadOnlySpan<InkRun> runs, byte strong)
        {
            int dark = 0, coloured = 0;
            foreach (var run in runs)
            {
                for (int i = run.Y * _window.Width + run.X0, end = i + run.Length; i < end; i++)
                {
                    if (ink[i] >= strong)
                    {
                        dark++;
                        coloured += 2 * tint[i] >= ink[i] ? 1 : 0;
                    }
                }
            }

            return 2 * coloured > dark == (_own.Ink == InkKind.Coloured);
        }

        // Whether a piece is the cell's printed label: it lies in the label's strip and is no darker than print.
        private bool Printed(InkPieces pieces, int piece, int cell, byte[] clean)
        {
            var box = pieces.Boxes[piece];
            var (_, y) = _layout.CellCorner(0, cell / _layout.Columns);
            if (box.Bottom > RowOf(y + _layout.LabelHeight) + 0.25 * _unit)
            {
                return false;
            }

            // In the strip: writing only where much of it is darker than the label (a speck over it brings its pale neighbours).
            long dark = 0;
            foreach (var run in pieces.Runs(piece))
            {
                foreach (byte v in clean.AsSpan(run.Y * _window.Width + run.X0, run.Length))
                {
                    dark += v > _labelLimit ? 1 : 0;
                }
            }

            return _labelsLikePen || dark < 0.3 * pieces.Areas[piece];
        }

        // Whether a piece is no more than the thicker end of a baseline, where a joined form's stroke runs on.
        private bool Tick(PixelBox box, int cell)
        {
            if (_entry[cell] < 0)
            {
                return false;
            }

            var (x, y) = _layout.CellCorner(cell % _layout.Columns, cell / _layout.Columns);
            double near = 0.25 * _unit + 0.75, half = GlyphSheetLayout.JoinThickness * _layout.GuideWidth / 2 * _unit + near, line = RowOf(y + _layout.Baseline);
            return box.Y >= line - half && box.Bottom <= line + half
                   && _layout.JoinRuns(_characters.Entries[_entry[cell]].Item).Any(run => box.X >= Column(x + run.From) - half && box.Right <= Column(x + run.To) + half);
        }

        // A cell's glyph from its pieces, or why there is none.
        private (LabelledGlyph? Glyph, string? Why) Glyph(int cell, List<Part>? mine, InkPieces pieces, byte[] clean, byte[] written, byte pen, double stroke, int beside, bool parted)
        {
            if (mine is null)
            {
                return (null, "no ink in its cell");
            }

            var box = mine[0].Box;
            long area = 0;
            foreach (var part in mine)
            {
                box = box.Union(part.Box);
                area += part.Area;
            }

            var (x, y) = _layout.CellCorner(cell % _layout.Columns, cell / _layout.Columns);
            double writing = _layout.CellWidth * (_layout.CellHeight - _layout.LabelHeight) * _unit * _unit;
            if (area > _own.Overfull * writing)
            {
                return (null, "its cell is filled over");
            }

            var ink = new float[box.Width * box.Height];
            float scale = 1f / pen;
            foreach (var part in mine)
            {
                foreach (var run in part.Of(pieces))
                {
                    var from = clean.AsSpan(run.Y * _window.Width + run.X0, run.Length);
                    var to = ink.AsSpan((run.Y - box.Y) * box.Width + run.X0 - box.X, run.Length);
                    for (int i = 0; i < from.Length; i++)
                    {
                        to[i] = Math.Min(1f, from[i] * scale);
                    }
                }
            }

            var item = _characters.Entries[_entry[cell]].Item;
            var own = CellBox(cell);
            var place = box with { X = box.X + _window.X, Y = box.Y + _window.Y };
            var region = (own with { X = own.X + _window.X, Y = own.Y + _window.Y }).Union(place);
            double edge = 0.35 * _unit;
            bool cut = box.X < Column(x) + edge || box.Right > Column(x + _layout.CellWidth) - edge || box.Y < RowOf(y) + edge || box.Bottom > RowOf(y + _layout.CellHeight) - edge;
            int left = 0;
            foreach (var guide in _across[cell / _layout.Columns].Concat(_across[cell / _layout.Columns + 1]).Concat(_down[cell % _layout.Columns]).Concat(_down[cell % _layout.Columns + 1]))
            {
                left = Math.Max(left, guide.Remains(written, own, _tones));
            }

            // Print left in the writing is the worst of it, then a cut that had to be guessed.
            string other = beside < 0 ? "" : _entry[beside] >= 0 ? _characters.Entries[_entry[beside]].Item.ToString() : "an unused cell";
            var (doubt, sure) = left > Math.Max(3, stroke) ? ("a piece of a printed line may be left in it", 0.5f)
                : beside >= 0 && parted ? ($"its ink touched the writing in the cell beside it, {other}, and was cut from it", 0.6f)
                : beside >= 0 ? ($"its ink runs into the cell beside it, {other}", 0.7f)
                : cut ? ("its ink reaches the edge of its cell", 0.7f) : ((string?)null, 1f);
            return (new LabelledGlyph(item.Text, item.Form, new GlyphCoverage(ink, box.Width, box.Height), place, region, (float)(_top + (y + _layout.Baseline) * _unit), (float)(_layout.Size * _unit))
            {
                Doubt = doubt, Confidence = sure, Cell = _entry[cell],
            }, null);
        }
    }
}
