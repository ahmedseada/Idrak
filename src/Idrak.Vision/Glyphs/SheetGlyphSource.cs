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
/// image's own scale, and what was printed taken off it: each guide's tone is measured where it runs and taken out of the
/// ink over it, so a pen stroke across a guide stays whole; a guide printed or scanned as dark as ink is taken out except
/// where a stroke passes through it. The ink's pieces then go to the cell that holds most of them, specks (smaller than
/// the pen makes) are dropped, and each cell's ink is a glyph with the sheet's own baseline and size. Cells without ink,
/// filled over, or running into a neighbour are reported by what they were asked for. Which characters the sheet asks for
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

    /// <summary>The smallest piece kept, a share of the square of the pen's width (0.3: a dot the pen makes is about 0.8).</summary>
    internal const string SpeckKey = "speck";

    /// <summary>The share of a piece's ink that may lie in a neighbouring cell before both cells are left out (0.15).</summary>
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

        public float Speck { get; } = 0.3f;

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
                    Notes = notes, Page = _map.Mark.Page, Pages = _map.Mark.Pages,
                    Straightened = _own.Straightened ? Upright && IsFlat() ? _image : Straight() : null,
                };
            }
            finally
            {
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

        // Takes what was printed out of the ink: `raw` is read, `clean` written, each cell its own pixels, so the cells are
        // done in any order with the same result.
        private void Lift(byte[] raw, byte[] clean)
        {
            int width = _window.Width, cells = _layout.Columns * _rows;
            var lines = new List<SheetGuides.Line>[cells];
            var carriers = new SheetGuides.Carrier?[cells];
            var labels = new byte[cells];
            HostParallel.For(cells, 1, (first, last) =>
            {
                for (int cell = first; cell < last; cell++)
                {
                    lines[cell] = Lines(cell);
                    foreach (var line in lines[cell])
                    {
                        line.Measure(raw, width, _window.Height);
                    }

                    if (_entry[cell] is >= 0 and var entry && _characters.Entries[entry].Item.Carrier is { Count: > 0 } strokes)
                    {
                        carriers[cell] = Carried(cell, strokes);
                        carriers[cell]!.Measure(raw, width, _window.Height);
                    }

                    labels[cell] = Label(raw, cell);
                }
            });

            // How dark each kind of guide is on this page: the lightest quarter of its measures (the others have ink on them).
            var tones = new byte[SheetGuides.Kinds];
            for (int kind = 0; kind < tones.Length; kind++)
            {
                tones[kind] = Quarter([.. lines.SelectMany(l => l).Where(l => (int)l.Kind == kind && l.Tone >= 0).Select(l => l.Tone)]);
            }

            // A hard copy prints a guide as dark as ink, often broken: told by its thin runs on most lines of the kind.
            var dark = new bool[SheetGuides.Kinds];
            for (int kind = 0; kind < dark.Length; kind++)
            {
                double[] shares = [.. lines.SelectMany(l => l).Where(l => (int)l.Kind == kind && l.Tone >= 0).Select(l => l.Thin).Order()];
                dark[kind] = shares.Length > 0 && shares[shares.Length / 4] >= 0.1;
            }

            byte carrierTone = Quarter([.. carriers.Where(c => c is not null).Select(c => c!.Tone)]);
            byte tick = Math.Max((byte)Math.Min(255, tones[(int)GuideKind.Baseline] * 1.4), carrierTone), pen = Pen(raw), label = Half([.. labels.Where(l => l > 0)]);

            // Labels lighter than the pen are told from it by that; labels as dark are dropped piece by piece later.
            _labelsLikePen = label >= 0.82f * pen;
            byte labelLimit = _labelLimit = label > 0 && label < 0.82f * pen ? (byte)Math.Min(255, label + 0.35f * (pen - label)) : (byte)0;
            HostParallel.For(cells, 1, (first, last) =>
            {
                for (int cell = first; cell < last; cell++)
                {
                    var box = CellBox(cell);
                    for (int y = box.Y; y < box.Bottom; y++)
                    {
                        raw.AsSpan(y * width + box.X, box.Width).CopyTo(clean.AsSpan(y * width + box.X, box.Width));
                    }

                    foreach (var line in lines[cell])
                    {
                        line.Lift(raw, clean, width, _window.Height, box, line.Kind == GuideKind.Join ? tick : tones[(int)line.Kind], dark[(int)line.Kind]);
                    }

                    carriers[cell]?.Lift(raw, clean, width, _window.Height, box, carrierTone);
                    if (labelLimit > 0)
                    {
                        DropLabel(raw, clean, cell, labelLimit);
                    }
                }
            });

            Dots(raw, clean, dark[(int)GuideKind.Across] || dark[(int)GuideKind.Down]);
        }

        private static byte Quarter(int[] tones)
        {
            Array.Sort(tones);
            return tones.Length == 0 ? (byte)0 : (byte)tones[tones.Length / 4];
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

        // The lines printed in a cell and along its borders, in window pixels.
        private List<SheetGuides.Line> Lines(int cell)
        {
            var (x, y) = _layout.CellCorner(cell % _layout.Columns, cell / _layout.Columns);
            double half = _layout.GuideWidth / 2 * _unit, x0 = Column(x), x1 = Column(x + _layout.CellWidth), y0 = RowOf(y), y1 = RowOf(y + _layout.CellHeight);
            double loose = 0.22 * _unit + 0.75, near = 0.7 * _unit;
            var lines = new List<SheetGuides.Line>
            {
                new(GuideKind.Across, y0, x0 + near, x1 - near, half, loose),
                new(GuideKind.Across, y1, x0 + near, x1 - near, half, loose),
                new(GuideKind.Down, x0, y0 + near, y1 - near, half, loose),
                new(GuideKind.Down, x1, y0 + near, y1 - near, half, loose),
            };
            if (_entry[cell] is >= 0 and var entry)
            {
                var item = _characters.Entries[entry].Item;
                double left = Column(x + GlyphSheetLayout.Inset), right = Column(x + _layout.CellWidth - GlyphSheetLayout.Inset), baseline = y + _layout.Baseline, em = _layout.Size;
                foreach (var (from, to) in _layout.BaselineRuns(item))
                {
                    lines.Add(new(GuideKind.Baseline, RowOf(baseline), Column(x + from), Column(x + to), half, loose));
                }

                lines.Add(new(GuideKind.Height, RowOf(baseline - _layout.XHeight * em), left, right, half, loose));
                lines.Add(new(GuideKind.Height, RowOf(baseline - _layout.Ascender * em), left, right, half, loose));
                if (_layout.Descender > 0)
                {
                    lines.Add(new(GuideKind.Height, RowOf(baseline + _layout.Descender * em), left, right, half, loose));
                }

                foreach (var (from, to) in _layout.JoinRuns(item))
                {
                    lines.Add(new(GuideKind.Join, RowOf(baseline), Column(x + from), Column(x + to), GlyphSheetLayout.JoinThickness * half, loose));
                }
            }

            return lines;
        }

        private SheetGuides.Carrier Carried(int cell, IReadOnlyList<ShapePath> strokes)
        {
            var (x, y) = _layout.CellCorner(cell % _layout.Columns, cell / _layout.Columns);
            double middle = x + _layout.CellWidth / 2, baseline = y + _layout.Baseline, em = _layout.Size;
            var segments = new List<(double, double, double, double)>();
            foreach (var stroke in strokes)
            {
                var points = stroke.Points.Span;
                for (int i = 2; i < points.Length; i += 2)
                {
                    segments.Add((Column(middle + points[i - 2] * em), RowOf(baseline - points[i - 1] * em), Column(middle + points[i] * em), RowOf(baseline - points[i + 1] * em)));
                }
            }

            return new SheetGuides.Carrier(segments, strokes.Max(s => s.Width) / 2 * em * _unit, 0.22 * _unit + 0.75);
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

        // The dots at the cells' corners, except where a stroke passes over one (ink on the circle around it; borders as
        // dark as ink cross it too, straight up and across, and do not count).
        private void Dots(byte[] raw, byte[] clean, bool darkBorders)
        {
            int width = _window.Width, height = _window.Height;
            double radius = (GlyphSheetLayout.DotSize / 2 + 0.25) * _unit + 0.75, around = radius + 0.2 * _unit + 0.75, border = darkBorders ? (_layout.GuideWidth / 2 + 0.22) * _unit + 0.75 : -1;
            for (int r = 0; r <= _rows; r++)
            {
                for (int c = 0; c <= _layout.Columns; c++)
                {
                    var (sx, sy) = _layout.CellCorner(c, r);
                    double x = Column(sx), y = RowOf(sy);
                    int dark = 0;
                    const int Places = 24;
                    for (int k = 0; k < Places; k++)
                    {
                        double angle = 2 * Math.PI * k / Places;
                        double ox = around * PortableMath.Cos(angle), oy = around * PortableMath.Sin(angle);
                        int px = (int)Math.Floor(x + ox), py = (int)Math.Floor(y + oy);
                        dark += Math.Min(Math.Abs(ox), Math.Abs(oy)) > border && (uint)px < (uint)width && (uint)py < (uint)height && raw[py * width + px] >= 150 ? 1 : 0;
                    }

                    if (dark >= 3)
                    {
                        continue;                                              // a stroke's width is about this much of the circle
                    }

                    for (int py = Math.Max(0, (int)Math.Floor(y - radius)); py <= Math.Min(height - 1, (int)Math.Ceiling(y + radius)); py++)
                    {
                        for (int px = Math.Max(0, (int)Math.Floor(x - radius)); px <= Math.Min(width - 1, (int)Math.Ceiling(x + radius)); px++)
                        {
                            double dx = px + 0.5 - x, dy = py + 0.5 - y;
                            if (dx * dx + dy * dy <= radius * radius)
                            {
                                clean[py * width + px] = 0;
                            }
                        }
                    }
                }
            }
        }

        // The pieces of ink given to their cells, and each cell's glyph or why it has none.
        private (List<LabelledGlyph> Glyphs, List<GlyphLeftOut> LeftOut) Cells(byte[] clean, byte[]? tint)
        {
            int width = _window.Width, height = _window.Height, cells = _layout.Columns * _rows;
            byte pen = Pen(clean), level = (byte)Math.Clamp((int)(_own.Level * pen), 1, 255), strong = (byte)Math.Clamp((int)(_own.Strong * pen), 1, 255);
            var pieces = InkPieces.Find(clean.AsSpan(0, width * height), width, new PixelBox(0, 0, width, height), level);
            double stroke = InkShapes.PenWidth(pieces);
            double least = Math.Max(2, _own.Speck * stroke * stroke);

            // Each piece's cell, by most of its ink; a piece that has much of it in another as well spoils both.
            var owner = new int[pieces.Count];
            var beside = new Dictionary<int, int>();                           // a cell its ink ran out of or into, and the other
            Span<int> share = cells <= 1024 ? stackalloc int[cells] : new int[cells];
            share.Clear();
            var touched = new List<int>();
            for (int p = 0; p < pieces.Count; p++)
            {
                owner[p] = -1;
                if (pieces.Areas[p] < least || !Reaches(clean, pieces.Runs(p), strong) || tint is not null && !Wanted(clean, tint, pieces.Runs(p), strong))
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

                owner[p] = most;
                foreach (int cell in touched)
                {
                    if (cell != most && share[cell] > _own.Overlap * pieces.Areas[p] && share[cell] >= least)
                    {
                        beside[most] = cell;
                        beside[cell] = most;
                    }

                    share[cell] = 0;
                }
            }

            var mine = new List<int>?[cells];
            for (int p = 0; p < owner.Length; p++)
            {
                if (owner[p] >= 0 && !Printed(pieces, p, owner[p], clean) && !Tick(pieces.Boxes[p], owner[p]))
                {
                    (mine[owner[p]] ??= []).Add(p);
                }
            }

            var glyphs = new LabelledGlyph?[cells];
            var reasons = new string?[cells];
            HostParallel.For(cells, 1, (first, last) =>
            {
                for (int cell = first; cell < last; cell++)
                {
                    if (_entry[cell] >= 0)
                    {
                        (glyphs[cell], reasons[cell]) = Glyph(cell, mine[cell], pieces, clean, pen, beside.TryGetValue(cell, out int other) ? other : -1);
                    }
                }
            });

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
                    left.Add(new GlyphLeftOut(item.Text, item.Form, $"{reasons[cell]} ({Where(cell)})"));
                }
            }

            return (InkShapes.Doubted(found, _own.Likeness), left);
        }

        private string Where(int cell) => string.Create(CultureInfo.InvariantCulture, $"page {_map.Mark.Page}, row {cell / _layout.Columns + 1}, column {cell % _layout.Columns + 1}");

        private static int CellAt(int[] starts, int place)
        {
            int cell = 0;
            while (cell < starts.Length - 2 && place >= starts[cell + 1])
            {
                cell++;
            }

            return cell;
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
        private (LabelledGlyph? Glyph, string? Why) Glyph(int cell, List<int>? mine, InkPieces pieces, byte[] clean, byte pen, int beside)
        {
            if (beside >= 0)
            {
                string other = _entry[beside] >= 0 ? _characters.Entries[_entry[beside]].Item.ToString() : "an unused cell";
                return (null, $"its ink runs into the cell beside it, {other}");
            }

            if (mine is null)
            {
                return (null, "no ink in its cell");
            }

            var box = pieces.Boxes[mine[0]];
            long area = 0;
            foreach (int p in mine)
            {
                box = box.Union(pieces.Boxes[p]);
                area += pieces.Areas[p];
            }

            var (x, y) = _layout.CellCorner(cell % _layout.Columns, cell / _layout.Columns);
            double writing = _layout.CellWidth * (_layout.CellHeight - _layout.LabelHeight) * _unit * _unit;
            if (area > _own.Overfull * writing)
            {
                return (null, "its cell is filled over");
            }

            var ink = new float[box.Width * box.Height];
            float scale = 1f / pen;
            foreach (int p in mine)
            {
                foreach (var run in pieces.Runs(p))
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
            string? doubt = cut ? "its ink reaches the edge of its cell" : null;
            return (new LabelledGlyph(item.Text, item.Form, new GlyphCoverage(ink, box.Width, box.Height), place, region, (float)(_top + (y + _layout.Baseline) * _unit), (float)(_layout.Size * _unit))
            {
                Doubt = doubt, Confidence = doubt is null ? 1f : 0.7f,
            }, null);
        }
    }
}
