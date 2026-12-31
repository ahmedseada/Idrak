// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// The shapes on a page that is an image (a scan, a photograph, an image file), from its pixels: its straight lines
/// (<see cref="ShapeRidges"/>), put together as a document's are (<see cref="ShapeLines"/>); rings and frames with round
/// corners by the outer edge of their ink; areas of a tint, pictures and pale marks by the page's blocks; and the ink that
/// is no text and none of these as marks, whose kind is told by their look and place (<see cref="ShapeMarks"/>). A page laid
/// askew is measured along its own lines: how it lies is the scan's look, not its shapes'.
/// </summary>
internal sealed class ShapePixels
{
    // A letter's stroke is no longer than this many letters are tall, and ink of which lines are this share is lines.
    private const float LetterStroke = 6.5f, MostlyLines = 0.85f;

    // Ink taller than this many letters is no word; lines are strokes of it when they are less than this share of it.
    private const float TallestLetter = 4, FewLines = 0.5f;

    // The letters of a page's title are no taller than this many of its text's.
    private const float LargestLetter = 5;

    // Dots and dashes stand at least this share of their length apart: letters stand closer.
    private const float DashApart = 0.36f, DotApart = 0.75f, WidestDashGap = 1.6f;

    // A dashed line has at least this many dashes, a dotted one this many dots; a dash is no longer than this share of the
    // page's width.
    private const int FewestDashes = 5, FewestDots = 8;
    private const float LongestDash = 0.045f;

    // The page is askew by what its lines say when they are this long together, a share of its width.
    private const float FewestLines = 0.15f;

    // Paper grainier than this many grey levels from pixel to pixel hides a pale mark.
    private const int MostGrain = 4;

    // Solid ink lower than this share of the page's width, in a row of others like it, is words run full of ink.
    private const float LowFill = 0.022f;

    // Coloured ink is rare when it is less than this share of a page's ink: then what is as tall as this many letters may be
    // a hand's, which on a page of coloured text would be a word.
    private const float RareInk = 0.2f, RareTaller = 1.25f;

    // A line at least this long, a share of the page's width, is the page's own: a mark's strokes are shorter.
    private const float PagesLine = 0.18f;

    // A part is taller than the text's letters, and so no letter, from this many letters on.
    private const float Taller = 2.4f;

    private readonly ShapeView _view;
    private readonly ShapeSettings _settings;
    private readonly int _width, _height;
    private ShapeInk _ink;
    private InkParts _parts;
    private bool[] _used;
    private int _grain;
    private readonly List<FoundShape> _found = [];
    private List<WordSpan> _words = [];

    private ShapePixels(ShapeView view)
    {
        (_view, _settings, _width, _height) = (view, view.Settings, view.Width, view.Height);
        _ink = ShapeInk.All(view);
        (_parts, _used) = (_ink.Parts, _ink.Used);
    }

    /// <summary>The shapes and the words of <paramref name="page"/>, in its image's pixels, and in <paramref name="unknown"/> the kinds an image does not tell.</summary>
    public static (List<FoundShape> Shapes, IReadOnlyList<WordSpan> Words) Find(MeasuredPage page, ShapeSettings settings, Dictionary<string, string> unknown)
    {
        using var ground = ShapeGround.Of(page);
        var seen = new ShapePixels(new ShapeView(ground, settings));
        var (shapes, words) = (seen.All(), seen._words);
        if (seen._grain > MostGrain && !shapes.Exists(s => s.Kind == ShapeKinds.Watermark))
        {
            unknown[ShapeKinds.Watermark] = "the paper's grain hides pale marks";
        }

        foreach (string kind in (ReadOnlySpan<string>)[ShapeKinds.Polygon, ShapeKinds.Curve])
        {
            unknown[kind] = "not told apart on an image";
        }

        if (!shapes.Exists(s => s.Kind == ShapeKinds.Signature))
        {
            unknown[ShapeKinds.Signature] = "handwriting is not told from other ink for sure on an image";
        }

        int by = ground.Factor;
        if (by > 1)
        {
            shapes = shapes.ConvertAll(s => s with { X = s.X * by, Y = s.Y * by, Width = s.Width * by, Height = s.Height * by, Stroke = s.Stroke * by });
            words = words.ConvertAll(w => new WordSpan(w.X0 * by, w.X1 * by, w.Baseline * by, w.Size * by));
        }

        return (shapes, words);
    }

    private List<FoundShape> All()
    {
        var ridges = ShapeRidges.Find(_view.Ground, _settings);
        _view.Lean = LeanOf(ridges);
        var lines = new ShapeLines(_width, _height, _settings, ShapeCertainty.Seen);
        var dotted = Small(lines);
        ShapeTints.FindBars(_view, _found);
        if (Codes() || _used.Count(u => u) > 0.2f * _used.Length)
        {
            // Rows of dots all over the page (leaders), the bars and the squares of a code: the letters' height is told without them.
            _ink = _ink.Rest();
            (_parts, _used) = (_ink.Parts, _ink.Used);
        }

        _letter = LetterOf(_ink);
        var rings = _ink.Rings();
        var (on, lined) = LinesOf(ridges);
        var own = new List<ShapeRidges.Ridge>();
        for (int k = 0; k < ridges.Count; k++)
        {
            var ridge = ridges[k];
            if (!OnRing(ridge, rings) && !InCode((ridge.X0 + ridge.X1) / 2, (ridge.Y0 + ridge.Y1) / 2) && !IsStroke(ridge, on[k], on[k] < 0 ? 0 : lined[on[k]]))
            {
                var (x0, y0) = _view.Upright(ridge.X0, ridge.Y0);
                var (x1, y1) = _view.Upright(ridge.X1, ridge.Y1);
                lines.Add(new LinePiece(x0, y0, x1, y1, ridge.Width, ridge.Ink, "solid"));
                own.Add(ridge);
            }
        }

        var fills = Solid();
        _grain = ShapeTints.Find(_view, fills, _found);
        _words = Words(lined);
        fills.RemoveAll(IsWord);
        foreach (var piece in dotted)
        {
            // Dots that run from a word, or up to one, on its own line are the text's.
            if (!_words.Exists(w => Math.Abs(piece.Y0 - w.Baseline) < 0.6f * w.Size && (Math.Abs(piece.X0 - w.X1) < 1.8f * w.Size || Math.Abs(w.X0 - piece.X1) < 1.8f * w.Size)))
            {
                lines.Add(piece);
            }
        }

        lines.Build(fills, _words, _found);
        _found.RemoveAll(ThroughWords);
        Strokes();

        ShapeTints.Clear(_found, _settings.Pale, _width);

        // Coloured ink and black ink are looked at apart, and without the lines: a blue stamp over black text, or over a
        // frame, is one thing, the text and the frame another.
        var marks = new List<FoundShape>();
        own.RemoveAll(r => !IsPagesOwn(r));
        var kinds = ShapeInk.ByColour(_view, own);

        long inked = kinds.Sum(k => k.Boxes.Sum(b => (long)b.Ink));
        float letter = Math.Max(4, _letter);
        bool black = kinds.Length > 1 && ShapeHands.IsPrinted(kinds[^1], letter, _height);
        foreach (var kind in kinds)
        {
            bool ownInk = black && kind == kinds[0];
            bool rare = kinds.Length > 1 && kind == kinds[0] && kind.Boxes.Sum(b => (long)b.Ink) < RareInk * inked;
            if (_settings.Likely)
            {
                // A hand's writing first, of a few strokes that are each no more than text by their size.
                foreach (var (box, parts, look) in ShapeHands.Find(kind, _ink, kinds[^1], kinds.Length > 1 && kind == kinds[0], _view, p => Told(p)))
                {
                    var hand = new FoundShape(ShapeKinds.Signature, ShapeCertainty.Likely, look.X, look.Y, box.Width, box.Height) { Stroke = look.Stroke, Ink = look.Ink, Line = "solid" };
                    if (!marks.Exists(m => m.Kind == ShapeKinds.Signature && m.Shared(hand) > 0.5f))
                    {
                        marks.Add(hand);
                        parts.ForEach(i => kind.Used[i] = true);
                    }
                }
            }

            if (ownInk && _settings.Likely)
            {
                Stamps(kind, letter, marks);
            }

            Marks(kind, kind.Rings(), marks, rare, ownInk);
        }

        // A ring or a frame whose thin pale line falls apart in the coloured and the black ink is whole in all of it.
        int told = _found.Count;
        foreach (var (index, ring) in rings.OrderBy(r => r.Key))
        {
            var part = _ink.Boxes[index];
            bool letters = part.Height < LargestLetter * letter && _ink.InRow(index);
            if (!letters && !_found.Take(told).Concat(marks).Any(f => f.Shared(ring) > 0.8f && f.Width * f.Height > 0.5f * ring.Width * ring.Height && f.Width * f.Height < 2 * ring.Width * ring.Height && f.Kind != ShapeKinds.Watermark))
            {
                _found.Add(ring);
            }
        }

        _found.AddRange(OneEach(marks));
        ShapeMarks.Clear(_found);
        OneCode();
        Coded();
        Frames();
        Painted();
        Mosaics();
        return _found;
    }

    // Upright strokes of different lengths close beside one another are a drawing made of them, and no lines of the page.
    private void Strokes()
    {
        const int Fewest = 5;
        const float Gap = 0.015f, Tallest = 0.08f, Unlike = 0.12f;               // between two, a share of the page's width; how tall one is, a share of its height; and how unlike the shortest and the tallest
        var strokes = _found.FindAll(f => f.Kind == ShapeKinds.Line && f.Height > 4 * f.Width && f.Height <= Tallest * _height);
        strokes.Sort((a, b) => a.X.CompareTo(b.X));
        for (int k = 0; k < strokes.Count;)
        {
            int count = 1;
            while (k + count < strokes.Count && strokes[k + count] is var next && strokes[k + count - 1] is var last && next.X - last.Right <= Gap * _width
                && Math.Min(next.Bottom, last.Bottom) - Math.Max(next.Y, last.Y) >= 0.5f * Math.Min(next.Height, last.Height))
            {
                count++;
            }

            var group = strokes.GetRange(k, count);
            k += count;
            if (count < Fewest || group.Max(s => s.Height) - group.Min(s => s.Height) < Unlike * group.Max(s => s.Height))
            {
                continue;
            }

            float x = group.Min(s => s.X), y = group.Min(s => s.Y), wide = group.Max(s => s.Right) - x, high = group.Max(s => s.Bottom) - y;
            var place = new FoundShape(ShapeKinds.Picture, ShapeCertainty.Likely, x, y, wide, high);
            var (_, over, inLine) = WordsAt(place);
            var look = new MarkLook(x, y, wide, high)
            {
                Density = group.Sum(s => s.Height * Math.Max(1, s.Stroke)) / (wide * high), Stroke = group[0].Stroke, Ink = group[0].Ink ?? new ShapeColour(0, 0, 0), OneHue = 1, Pieces = count, Tallest = 1, OverText = over, InText = inLine,
            };
            _found.RemoveAll(f => f.Kind is ShapeKinds.Line or ShapeKinds.Box or ShapeKinds.Underline && f.Width * f.Height <= wide * high && f.X >= x - 2 && f.Right <= x + wide + 2 && f.Y >= y - 2 && f.Bottom <= y + high + 2);
            _found.Add(place with { Kind = ShapeMarks.Kind(look, _width, _height, _settings, hand: false), Stroke = look.Stroke, Ink = look.Ink, Line = "solid", Tones = Tones((int)x, (int)y, Math.Max(2, (int)wide), Math.Max(2, (int)high)) });
        }
    }

    // Whether the dots or dashes of an upright line stand in words, one letter at the same place row after row: a word runs over
    // it there, or, its letter taken for the line's, stands close on both of its sides.
    private bool ThroughWords(FoundShape line)
    {
        const int Fewest = 2;
        const float Close = 0.6f;                                                // of a letter's height
        if (line is not { Kind: ShapeKinds.Line, Line: "dotted" or "dashed" } || line.Height <= line.Width)
        {
            return false;
        }

        var rows = _words.FindAll(w => w.Baseline > line.Y && w.Baseline - w.Size < line.Bottom && w.X0 < line.Right + Close * w.Size && w.X1 > line.X - Close * w.Size);
        return rows.Count(w => line.MiddleX > w.X0 && line.MiddleX < w.X1
            || w.X1 <= line.MiddleX && rows.Exists(o => o.X0 >= line.MiddleX && Math.Abs(o.Baseline - w.Baseline) < 0.4f * w.Size)) >= Fewest;
    }

    // How tall the page's letters are: the middle height of its parts by their height, those no letter is as tall as left out
    // (pictures on a page of few words) where enough are left.
    private int _letter;

    private int LetterOf(ShapeInk ink)
    {
        const float Tallest = 0.05f;                                             // a share of the page's height
        const int Fewest = 20;
        var heights = Array.FindAll(ink.Boxes, b => b.Height <= Tallest * _height);
        if (heights.Length < Fewest)
        {
            return ink.Parts.LetterHeight;
        }

        Array.Sort(heights, (a, b) => a.Height.CompareTo(b.Height));
        long all = heights.Sum(b => (long)b.Height), seen = 0;
        int at = 0;
        while (2 * (seen += heights[at].Height) < all)
        {
            at++;
        }

        return heights[at].Height;
    }

    // Finds the square codes and takes what the codes are made of out of the page's ink; whether there was any.
    private bool Codes()
    {
        foreach (var (left, top, wide, high) in SquareCodes.Find(_view.Ground))
        {
            var (x, y) = _view.Upright(left + wide / 2f, top + high / 2f);
            _codes.Add(new FoundShape(ShapeKinds.Picture, ShapeCertainty.Seen, x - wide / 2f, y - high / 2f, wide, high) { Shows = "code", Ink = new ShapeColour(0, 0, 0), Tones = Tones(left, top, wide, high) });
        }

        bool any = false;
        for (int i = 0; i < _ink.Boxes.Length && (_codes.Count > 0 || _found.Count > 0); i++)
        {
            var box = _ink.Boxes[i];
            if (InCode(box.Left + box.Width / 2f, box.Top + box.Height / 2f) && _codes.Concat(_found).Any(c => box.Width <= 1.1f * c.Width && box.Height <= 1.1f * c.Height))
            {
                _used[i] = any = true;
            }
        }

        return any;
    }

    private readonly List<FoundShape> _codes = [];

    // Whether a place of the image lies in a code of bars or of squares.
    private bool InCode(float x, float y)
    {
        var (at, down) = _view.Upright(x, y);
        bool Holds(FoundShape code) => at >= code.X && at <= code.Right && down >= code.Y && down <= code.Bottom;
        return _codes.Exists(Holds) || _found.Exists(f => f.Kind == ShapeKinds.Bars && Holds(f));
    }

    // The square codes, each one shape: what else was seen of one (its finders, its rows) is it; and so with the pieces of a
    // code of bars.
    private void Coded()
    {
        const float Beside = 9, OnRing = 0.15f;                                  // from a corner's arc to its frame's edge, in pixels; and from a ring's piece to the ring, a share of its radius
        foreach (var code in _codes)
        {
            _found.RemoveAll(f => f.Kind != ShapeKinds.Watermark && f.Width * f.Height <= 1.4f * code.Width * code.Height && f.Shared(code) > 0.7f);
            _found.Add(code);
        }

        // A frame's round corner, left over where its sides were taken for its lines, is the frame's, and a piece of a ring's thin
        // line the ring's.
        var frames = _found.FindAll(f => f.Kind is ShapeKinds.Box or ShapeKinds.Circle or ShapeKinds.Ellipse && f.Line != "none");
        _found.RemoveAll(f => f is { Kind: ShapeKinds.Picture, Shows: null, Tones.Cover: < 0.4f } && frames.Exists(b => f.Width < 0.45f * b.Width && f.Height < 0.45f * b.Height
            && (b.Kind == ShapeKinds.Box ? Math.Min(Math.Abs(f.X - b.X), Math.Abs(f.Right - b.Right)) <= Beside && Math.Min(Math.Abs(f.Y - b.Y), Math.Abs(f.Bottom - b.Bottom)) <= Beside
                : Math.Abs(MathF.Sqrt(MathF.Pow((f.MiddleX - b.MiddleX) * 2 / b.Width, 2) + MathF.Pow((f.MiddleY - b.MiddleY) * 2 / b.Height, 2)) - 1) <= OnRing)));

        var bars = _found.FindAll(f => f.Kind == ShapeKinds.Bars);
        _found.RemoveAll(f => f.Kind is not (ShapeKinds.Bars or ShapeKinds.Watermark) && bars.Exists(b => f.Width * f.Height < 0.8f * b.Width * b.Height && Larger(f).Shared(b) > 0.75f));

        // (A line has an area too.)
        static FoundShape Larger(FoundShape shape) => shape with { X = shape.X - 0.5f, Y = shape.Y - 0.5f, Width = shape.Width + 1, Height = shape.Height + 1 };
    }

    // A filled area of many colours is a picture, and what was seen of them in it a part of it.
    private void Painted()
    {
        const float Least = 0.004f, OneColour = 0.4f;                            // the least area looked at, a share of the page's; how much of a filling has its colour
        for (int k = 0; k < _found.Count; k++)
        {
            var area = _found[k];
            if (area.Kind is not (ShapeKinds.Fill or ShapeKinds.Box) || area.Filled == "no" || area.Fill is not { } fill)
            {
                continue;
            }

            int left = Math.Clamp((int)area.X, 0, _width - 2), top = Math.Clamp((int)area.Y, 0, _height - 2), wide = Math.Clamp((int)area.Width, 1, _width - left), high = Math.Clamp((int)area.Height, 1, _height - top);
            var place = Decoration(left, top, wide, high, fill);
            if (place is null && (area.Width * area.Height < Least * _width * _height || ShapeTones.ShareOf((x, y) => _view.Ground[left + x, top + y], wide, high, fill) >= OneColour))
            {
                continue;
            }

            (left, top, wide, high) = place ?? (left, top, wide, high);
            if (Tones(left, top, wide, high) is not { } tones || place is null && tones.Cover < 0.7f)
            {
                continue;
            }

            var picture = new FoundShape(ShapeKinds.Picture, ShapeCertainty.Seen, left, top, wide, high) { Tones = tones, Ink = tones.Main };
            _found[k] = picture;
            k -= _found.Take(k).Count(Within);
            _found.RemoveAll(Within);
            bool Within(FoundShape f) => !ReferenceEquals(f, picture) && f.Kind is ShapeKinds.Fill or ShapeKinds.Picture && f.Shows is null && f.Width * f.Height < picture.Width * picture.Height && f.Shared(picture) > 0.85f;
        }
    }

    // Areas of several colours that touch one another, fill their place and hold no words are one picture of plain areas.
    private void Mosaics()
    {
        const int Fewest = 3;
        const float Touching = 2.5f, Unlike = 0.12f, Full = 0.92f, GoesOn = 0.6f;
        static ShapeColour? Colour(FoundShape f) => f.Shows is not null ? null : f.Kind switch
        {
            ShapeKinds.Fill => f.Fill,
            ShapeKinds.Box when f.Line == "none" => f.Fill,
            ShapeKinds.Picture or ShapeKinds.Emblem => f.Tones?.Main,
            _ => null,
        };

        var areas = _found.FindAll(f => Colour(f) is not null);
        while (areas.Count >= Fewest)
        {
            // Those that touch the first one, and those that touch them.
            List<FoundShape> group = [areas[0]];
            areas.RemoveAt(0);
            for (int k = 0; k < group.Count; k++)
            {
                var one = group[k];
                bool Meets(FoundShape f) => f.X <= one.Right + Touching && f.Right >= one.X - Touching && f.Y <= one.Bottom + Touching && f.Bottom >= one.Y - Touching;
                group.AddRange(areas.FindAll(Meets));
                areas.RemoveAll(Meets);
            }

            var colours = new List<ShapeColour>();
            foreach (var area in group)
            {
                if (Colour(area) is { } own && !colours.Exists(c => c.Apart(own) < Unlike))
                {
                    colours.Add(own);
                }
            }

            int left = Math.Max(0, (int)group.Min(f => f.X)), top = Math.Max(0, (int)group.Min(f => f.Y)), right = Math.Min(_width, (int)group.Max(f => f.Right)), bottom = Math.Min(_height, (int)group.Max(f => f.Bottom));
            if (colours.Count < Fewest || right - left < 2 || bottom - top < 2 || Inked(left, top, right, bottom) < Full)
            {
                continue;
            }

            // On to where its pale areas end too.
            while (left > 0 && Inked(left - 1, top, left, bottom) >= GoesOn)
            {
                left--;
            }

            while (right < _width && Inked(right, top, right + 1, bottom) >= GoesOn)
            {
                right++;
            }

            while (top > 0 && Inked(left, top - 1, right, top) >= GoesOn)
            {
                top--;
            }

            while (bottom < _height && Inked(left, bottom, right, bottom + 1) >= GoesOn)
            {
                bottom++;
            }

            var picture = new FoundShape(ShapeKinds.Picture, ShapeCertainty.Seen, left, top, right - left, bottom - top) { Tones = Tones(left, top, right - left, bottom - top) };
            if (_words.Exists(w => w.X0 >= picture.X && w.X1 <= picture.Right && w.Baseline > picture.Y && w.Baseline <= picture.Bottom))
            {
                continue;
            }

            _found.RemoveAll(f => Colour(f) is not null && f.Shared(picture) > 0.85f);
            _found.Add(picture with { Ink = picture.Tones?.Main });
        }
    }

    // How much of a place is not bare paper.
    private float Inked(int left, int top, int right, int bottom)
    {
        const float OnPaper = 0.05f;
        int inked = 0;
        for (int y = top; y < bottom; y++)
        {
            for (int x = left; x < right; x++)
            {
                inked += _view.Ground[x, y].Apart(ShapeColour.White) >= OnPaper ? 1 : 0;
            }
        }

        return inked / (float)Math.Max(1, (right - left) * (bottom - top));
    }

    // The box of a decoration that runs out from a corner of the page, when an area there is the dark part of one: the far
    // corner of the area is not filled, and what goes on past it does so all along its side.
    private (int Left, int Top, int Wide, int High)? Decoration(int left, int top, int wide, int high, ShapeColour fill)
    {
        const float FarCorner = 0.15f, Filled = 0.3f, GoesOn = 0.06f, Most = 0.5f;
        var ground = _view.Ground;
        float near = ShapeMarks.AtEdge * _width;
        bool atLeft = left <= near, atRight = left + wide >= _width - near, atTop = top <= near, atBottom = top + high >= _height - near;
        if (atLeft == atRight || atTop == atBottom)
        {
            return null;
        }

        int cw = Math.Max(1, (int)(FarCorner * wide)), ch = Math.Max(1, (int)(FarCorner * high)), cx = atLeft ? left + wide - cw : left, cy = atTop ? top + high - ch : top, filled = 0;
        for (int y = cy; y < cy + ch; y++)
        {
            for (int x = cx; x < cx + cw; x++)
            {
                filled += ground[x, y].Apart(fill) < 0.2f ? 1 : 0;
            }
        }

        if (filled > Filled * cw * ch)
        {
            return null;
        }

        bool grown = true;
        while (grown && wide < Most * _width && high < Most * _height)
        {
            grown = false;
            int x = atLeft ? left + wide : left - 1, y = atTop ? top + high : top - 1, on = 0;
            for (int k = top; x >= 0 && x < _width && k < top + high; k++)
            {
                on += ground[x, k].Apart(ShapeColour.White) >= 0.1f ? 1 : 0;
            }

            if (on > GoesOn * high)
            {
                (left, wide, grown) = (atLeft ? left : left - 1, wide + 1, true);
            }

            on = 0;
            for (int k = left; y >= 0 && y < _height && k < left + wide; k++)
            {
                on += ground[k, y].Apart(ShapeColour.White) >= 0.1f ? 1 : 0;
            }

            if (on > GoesOn * wide)
            {
                (top, high, grown) = (atTop ? top : top - 1, high + 1, true);
            }
        }

        return (left, top, wide, high);
    }

    private ShapeTones? Tones(int left, int top, int wide, int high)
    {
        var ground = _view.Ground;
        return ShapeTones.Of((x, y) => ground[Math.Min(left + x, ground.Width - 1), Math.Min(top + y, ground.Height - 1)], wide, high);
    }

    // A round frame at the page's head with a code in it is no emblem: what is written and coded stands in it.
    private void Frames()
    {
        const float Round = 0.08f;                                               // its corners, a share of its smaller side: they are round, and how much is not told
        for (int k = 0; k < _found.Count; k++)
        {
            var frame = _found[k];
            if (frame.Kind is ShapeKinds.Emblem or ShapeKinds.Stamp && _found.Exists(c => (c.Kind == ShapeKinds.Bars || c.Shows == "code") && c.Width * c.Height < 0.5f * frame.Width * frame.Height && c.Shared(frame) > 0.9f))
            {
                _found[k] = frame with { Kind = ShapeKinds.Box, Certainty = ShapeCertainty.Seen, Sides = "all", Corner = Round, Tones = null, Turn = 0, Stroke = Math.Min(frame.Stroke, _settings.LineMost * _width), Line = "solid" };
            }
        }
    }

    // Rows of bars beside one another, and the dark blocks beside them that are as high (bars run together on a poor scan), are
    // one code.
    private void OneCode()
    {
        const float Dark = 0.5f, Beside = 0.03f;                                 // how dark a block of bars is, and how far apart two pieces stand, a share of the page's width
        for (int a = 0; a < _found.Count; a++)
        {
            while (_found[a] is { Kind: ShapeKinds.Bars } code)
            {
                int piece = _found.FindIndex(s => !ReferenceEquals(s, code) && (s.Kind == ShapeKinds.Bars || s is { Kind: ShapeKinds.Fill or ShapeKinds.Box, Line: "none" } && s.Fill is { } fill && fill.Darkness >= Dark)
                    && Math.Abs(s.Y - code.Y) <= 0.25f * code.Height && Math.Abs(s.Bottom - code.Bottom) <= 0.25f * code.Height && s.X - code.Right <= Beside * _width && code.X - s.Right <= Beside * _width);
                if (piece < 0)
                {
                    break;
                }

                var other = _found[piece];
                float x = Math.Min(code.X, other.X), y = Math.Min(code.Y, other.Y);
                _found[a] = code with { X = x, Y = y, Width = Math.Max(code.Right, other.Right) - x, Height = Math.Max(code.Bottom, other.Bottom) - y };
                _found.RemoveAt(piece);
                a -= piece < a ? 1 : 0;
            }
        }
    }

    // Whether a line is one of the page's (a long one, or one of a large box or grid), and not a stroke of a mark.
    private bool IsPagesOwn(ShapeRidges.Ridge line)
    {
        if (line.Length >= PagesLine * _width)
        {
            return true;
        }

        var (x, y) = _view.Upright((line.X0 + line.X1) / 2, (line.Y0 + line.Y1) / 2);
        return _found.Exists(f => f.Kind is ShapeKinds.Box or ShapeKinds.Grid && f.Width >= PagesLine * _width && x >= f.X - 4 && x <= f.Right + 4 && y >= f.Y - 4 && y <= f.Bottom + 4);
    }

    // How far the page is turned (the tangent, clockwise): the middle of its lines' leans, by their length.
    private float LeanOf(List<ShapeRidges.Ridge> ridges)
    {
        var lines = ridges.Where(r => r.Length >= 0.06f * _width).Select(r => (r.Lean, r.Length)).Order().ToList();
        float total = lines.Sum(l => l.Length), seen = 0;
        if (total < FewestLines * _width)
        {
            return 0;
        }

        foreach (var (lean, length) in lines)
        {
            seen += length;
            if (2 * seen >= total)
            {
                return Math.Abs(lean) < 0.5f / _width ? 0 : lean;
            }
        }

        return 0;
    }

    // Whether a line is a part of a ring or a frame found as one.
    private bool OnRing(in ShapeRidges.Ridge ridge, Dictionary<int, FoundShape> rings)
    {
        if (rings.Count == 0)
        {
            return false;
        }

        int hits = 0;
        const int Steps = 9;
        for (int k = 0; k < Steps; k++)
        {
            float t = (k + 0.5f) / Steps, x = ridge.X0 + (ridge.X1 - ridge.X0) * t, y = ridge.Y0 + (ridge.Y1 - ridge.Y0) * t;
            for (int d = -1; d <= 1; d++)
            {
                int part = ridge.Level ? _ink.PartAt((int)x, (int)y + d) : _ink.PartAt((int)x + d, (int)y);
                if (part >= 0 && rings.TryGetValue(part, out var ring) && IsAtEdge(ring, _view.Upright(x, y), 0.06f))
                {
                    hits++;
                    break;
                }
            }
        }

        return hits >= Steps * 2 / 3;
    }

    // The part each line lies on most (-1: none), and how much of each part's ink its lines are.
    private (int[] On, float[] Lined) LinesOf(List<ShapeRidges.Ridge> ridges)
    {
        const int Steps = 9;
        var on = new int[ridges.Count];
        var lined = new float[_ink.Boxes.Length];
        var met = new Dictionary<int, int>();
        for (int k = 0; k < on.Length; k++)
        {
            var ridge = ridges[k];
            met.Clear();
            for (int s = 0; s < Steps; s++)
            {
                float t = (s + 0.5f) / Steps;
                int x = (int)(ridge.X0 + (ridge.X1 - ridge.X0) * t), y = (int)(ridge.Y0 + (ridge.Y1 - ridge.Y0) * t), part = -1;
                for (int d = 0; d <= 4 && part < 0; d++)
                {
                    int off = (d + 1) / 2 * (d % 2 == 0 ? 1 : -1);
                    part = ridge.Level ? _ink.PartAt(x, y + off) : _ink.PartAt(x + off, y);
                }

                if (part >= 0)
                {
                    met[part] = met.GetValueOrDefault(part) + 1;
                }
            }

            on[k] = met.Count == 0 ? -1 : met.OrderByDescending(m => m.Value).ThenBy(m => m.Key).First().Key;
            foreach (int part in met.Keys)
            {
                // The part of the line within the ink's own box: a line may run over several letters.
                var box = _ink.Boxes[part];
                float shared = ridge.Level ? Math.Min(ridge.X1, box.End) - Math.Max(ridge.X0, box.Left) : Math.Min(ridge.Y1, box.Bottom) - Math.Max(ridge.Y0, box.Top);
                lined[part] += Math.Max(0, shared) * ridge.Width;
            }
        }

        return (on, lined);
    }

    // Whether a line on a part is a stroke of it: of a letter or a joined word (ink no taller than letters that is not mostly
    // lines, as a small table is, and that goes on past the line, or the line is short), or of a drawing or a hand's writing
    // (ink of which lines are a small part); or one of the dashes of a line found dash by dash.
    private bool IsStroke(in ShapeRidges.Ridge ridge, int part, float lined)
    {
        if (part < 0)
        {
            return false;
        }

        var box = _ink.Boxes[part];
        if (_used[part])
        {
            return true;
        }

        if (box.Height > TallestLetter * _letter)
        {
            return ridge.Length < PagesLine * _width && lined < FewLines * box.Ink;
        }

        float tall = Math.Clamp(box.Height, _letter, Taller * _letter);
        bool past = ridge.Level ? box.Width > 1.1f * ridge.Length + 4 : box.Height > 1.1f * ridge.Length + 4;
        return lined < MostlyLines * box.Ink && (past || ridge.Length < Math.Min(LetterStroke * tall, PagesLine * _width));
    }

    // Whether a place is near a ring's or a frame's own edge, to within a share of its smaller side.
    private static bool IsAtEdge(FoundShape ring, (float X, float Y) at, float share)
    {
        float near = share * Math.Min(ring.Width, ring.Height) + 2;
        if (ring.Kind == ShapeKinds.Box)
        {
            float inward = Math.Min(Math.Min(at.X - ring.X, ring.Right - at.X), Math.Min(at.Y - ring.Y, ring.Bottom - at.Y));
            return Math.Abs(inward) <= near;
        }

        float x = (at.X - ring.MiddleX) / (ring.Width / 2), y = (at.Y - ring.MiddleY) / (ring.Height / 2);
        return Math.Abs(MathF.Sqrt(x * x + y * y) - 1) * Math.Min(ring.Width, ring.Height) / 2 <= 2 * near;
    }

    // Whether a filled area is a word run full of ink: as long as it, and no taller.
    private bool IsWord(FilledArea fill) => fill.Height < LowFill * _width
        && _words.Exists(w => fill.Height <= 1.3f * w.Size && fill.X >= w.X0 - 0.4f * w.Size && fill.Right <= w.X1 + 0.4f * w.Size && fill.Y < w.Baseline && fill.Bottom > w.Baseline - w.Size);

    // The words of the page: each with the line its letters stand on; ink that is a line, by how much of it lines are, is none.
    private List<WordSpan> Words(float[] lined)
    {
        var (words, of) = _parts.Words();
        var feet = new List<int>[words.Length];
        for (int i = 0; i < of.Length; i++)
        {
            if (of[i] >= 0 && !_used[i] && lined[i] < MostlyLines * _ink.Boxes[i].Ink && 2 * _ink.Boxes[i].Height >= words[of[i]].Height)
            {
                (feet[of[i]] ??= []).Add(_ink.Boxes[i].Bottom);
            }
        }

        var spans = new List<WordSpan>(words.Length);
        for (int w = 0; w < words.Length; w++)
        {
            if (feet[w] is { } own)
            {
                own.Sort();
                var (x0, y) = _view.Upright(words[w].Left, own[own.Count / 2]);
                spans.Add(new WordSpan(x0, x0 + words[w].End - words[w].Left, y, words[w].Height));
            }
        }

        return spans;
    }

    // Lines of small marks: dots or dashes of one size at even gaps, level or upright, and rows of upright bars. Gives the
    // level dotted ones, which may be the text's own.
    private List<LinePiece> Small(ShapeLines lines)
    {
        var dotted = new List<LinePiece>();
        float most = LongestDash * _width, bar = _settings.LineMost * _width;
        var small = new List<int>();
        var bars = new List<int>();
        for (int i = 0; i < _ink.Boxes.Length; i++)
        {
            var p = _ink.Boxes[i];
            if (Math.Max(p.Width, p.Height) <= most && Math.Min(p.Width, p.Height) <= bar)
            {
                small.Add(i);
            }
            else if (p.Width <= bar && p.Height >= 3.5f * p.Width && p.Height <= 0.1f * _height)
            {
                bars.Add(i);
            }
        }

        foreach (bool level in (ReadOnlySpan<bool>)[true, false])
        {
            Rows(small, level, FewestDashes, 0.35f, (own, first, last) =>
            {
                if (own.Count(i => _ink.Boxes[i].Ink < 0.55f * _ink.Boxes[i].Width * _ink.Boxes[i].Height) > own.Count / 8 || Between(own, level) > own.Count / 8)
                {
                    return;                                                      // letters, or some of the letters of a line
                }

                var a = _ink.Boxes[first];
                float length = (float)own.Average(i => level ? _ink.Boxes[i].Width : _ink.Boxes[i].Height), width = (float)own.Average(i => level ? _ink.Boxes[i].Height : _ink.Boxes[i].Width);
                float gap = ((level ? _ink.Boxes[last].Left - a.End : _ink.Boxes[last].Top - a.Bottom) - (own.Count - 2) * length) / (own.Count - 1);
                if (length <= 1.7f * width && own.Count < FewestDots || gap > (length <= 1.7f * width ? 6 : WidestDashGap) * Math.Max(length, width) || gap < (length <= 1.7f * width ? DotApart : DashApart) * length || (level ? _ink.Boxes[last].End - a.Left : _ink.Boxes[last].Bottom - a.Top) < _settings.LineLeast * _width)
                {
                    return;
                }

                var b = _ink.Boxes[last];
                var (x0, y0) = level ? _view.Upright(a.Left, (a.Top + a.Bottom) / 2f) : _view.Upright((a.Left + a.End) / 2f, a.Top);
                var (x1, y1) = level ? _view.Upright(b.End, (b.Top + b.Bottom) / 2f) : _view.Upright((b.Left + b.End) / 2f, b.Bottom);
                var piece = new LinePiece(x0, y0, x1, y1, width, _ink.ColourOf(own), length <= 1.7f * width ? "dotted" : "dashed");
                if (level && piece.Line == "dotted")
                {
                    dotted.Add(piece);
                }
                else
                {
                    lines.Add(piece);
                }

                own.ForEach(i => _used[i] = true);
            });
        }

        Rows(bars, true, 12, 1.2f, (own, _, _) =>
        {
            foreach (int i in own)
            {
                var p = _ink.Boxes[i];
                var (x0, y0) = _view.Upright((p.Left + p.End) / 2f, p.Top);
                var (x1, y1) = _view.Upright((p.Left + p.End) / 2f, p.Bottom);
                lines.Add(new LinePiece(x0, y0, x1, y1, p.Width, new ShapeColour(0, 0, 0), "solid"));
                _used[i] = true;
            }
        });
        return dotted;
    }

    // How many of a row's gaps have ink in them.
    private int Between(List<int> own, bool level)
    {
        int filled = 0;
        for (int k = 1; k < own.Count; k++)
        {
            var (a, b) = (_ink.Boxes[own[k - 1]], _ink.Boxes[own[k]]);
            bool ink = false;
            int from = level ? a.End : a.Bottom, to = level ? b.Left : b.Top, middle = level ? (a.Top + a.Bottom) / 2 : (a.Left + a.End) / 2;
            for (int at = from + 1; at < to - 1 && !ink; at++)
            {
                ink = (level ? _ink.PartAt(at, middle) : _ink.PartAt(middle, at)) >= 0;
            }

            filled += ink ? 1 : 0;
        }

        return filled;
    }

    // Runs of at least `fewest` parts that follow one another in a row (or down a column), of one size to within a share, at
    // even gaps (or, for a share over 1, at gaps of any kind no wider than a few of them).
    private void Rows(List<int> parts, bool level, int fewest, float share, Action<List<int>, int, int> found)
    {
        if (parts.Count < fewest)
        {
            return;
        }

        var all = _parts;
        float Along(int i) => level ? all.Parts[i].Left : all.Parts[i].Top;
        float End(int i) => level ? all.Parts[i].End : all.Parts[i].Bottom;
        float Middle(int i) => level ? (all.Parts[i].Top + all.Parts[i].Bottom) / 2f : (all.Parts[i].Left + all.Parts[i].End) / 2f;
        float Thick(int i) => level ? all.Parts[i].Height : all.Parts[i].Width;
        var order = parts.Where(i => !_used[i]).ToArray();
        Array.Sort(order, (a, b) => Along(a) != Along(b) ? Along(a).CompareTo(Along(b)) : a.CompareTo(b));
        bool even = share < 1;
        float widest = 0.03f * _width;
        var open = new List<(List<int> Own, float Gap)>();
        void Close(int k)
        {
            if (open[k].Own.Count >= fewest)
            {
                found(open[k].Own, open[k].Own[0], open[k].Own[^1]);
            }

            open.RemoveAt(k);
        }

        foreach (int i in order)
        {
            int best = -1;
            for (int k = open.Count - 1; k >= 0; k--)
            {
                int last = open[k].Own[^1];
                float gap = Along(i) - End(last);
                if (gap > widest)
                {
                    Close(k);
                    best -= best > k ? 1 : 0;
                    continue;
                }

                float thick = Math.Max(Thick(i), Thick(last)), length = Math.Max(End(i) - Along(i), End(last) - Along(last));
                // A line's first dash and its last may be cut short.
                float present = End(i) - Along(i), before = End(last) - Along(last);
                bool alike = Math.Abs(Middle(i) - Middle(last)) <= (even ? 0.35f * thick + 0.6f : 0.2f * thick) && Math.Abs(Thick(i) - Thick(last)) <= 0.35f * thick + 1
                    && (!even || Math.Abs(present - before) <= share * length + 1 || before < present && open[k].Own.Count == 1 || present < before && open[k].Own.Count >= fewest - 1);
                bool spaced = !even || open[k].Gap < 0 ? gap <= (even ? widest : 0.012f * _width) : Math.Abs(gap - open[k].Gap) <= share * Math.Max(gap, open[k].Gap) + 1;
                if (alike && spaced && (best < 0 || Along(i) - End(open[best].Own[^1]) > gap))
                {
                    best = k;
                }
            }

            if (best < 0)
            {
                open.Add(([i], -1));
                continue;
            }

            float own = Along(i) - End(open[best].Own[^1]);
            open[best] = (open[best].Own, open[best].Gap < 0 ? own : 0.7f * open[best].Gap + 0.3f * own);
            open[best].Own.Add(i);
        }

        while (open.Count > 0)
        {
            Close(open.Count - 1);
        }
    }

    // Parts that are solid rectangles: fills with edges as exact as the pixels.
    private List<FilledArea> Solid()
    {
        var fills = new List<FilledArea>();
        for (int i = 0; i < _ink.Boxes.Length; i++)
        {
            var p = _ink.Boxes[i];
            int small = Math.Min(p.Width, p.Height), large = Math.Max(p.Width, p.Height);
            if (small > _settings.LineMost * _width && large >= _settings.Least * _width && (small > 1.3f * _letter || large > 9 * _letter) && p.Ink >= 0.93f * p.Width * p.Height
                && !(p.Width >= 0.95f * _width && p.Height >= 0.95f * _height) && !(p.Height < LowFill * _width && _ink.InRow(i)))
            {
                var (x0, y0) = _view.Upright(p.Left, p.Top);
                fills.Add(new FilledArea(x0, y0, x0 + p.Width, y0 + p.Height, _ink.ColourOf([i])));
                _used[i] = true;
            }
        }

        return fills;
    }

    // Marks that lie on one another are one mark (a drawing in two inks), but a signature is its own.
    private static List<FoundShape> OneEach(List<FoundShape> marks)
    {
        for (int a = 0; a < marks.Count; a++)
        {
            for (int b = marks.Count - 1; b > a; b--)
            {
                bool hand = marks[a].Kind == ShapeKinds.Signature, other = marks[b].Kind == ShapeKinds.Signature;
                if (hand != other || marks[a].Shared(marks[b]) < 0.3f)
                {
                    continue;
                }

                var (large, small) = marks[a].Width * marks[a].Height >= marks[b].Width * marks[b].Height ? (marks[a], marks[b]) : (marks[b], marks[a]);
                float x = Math.Min(large.X, small.X), y = Math.Min(large.Y, small.Y);
                marks[a] = large with { X = x, Y = y, Width = Math.Max(large.Right, small.Right) - x, Height = Math.Max(large.Bottom, small.Bottom) - y };
                marks.RemoveAt(b);
            }
        }

        return marks;
    }

    // The pieces of one stamp stand no further apart than this, in letters' heights; it has at least so many of them, one of
    // them this share of its size (a drawing among its words).
    private const float StampGap = 1.6f, StampDrawing = 0.3f, TallerThanWords = 2.4f;
    private const int StampPieces = 8;

    // Stamps in an ink the page is not printed in, whose pieces stand apart: words round a drawing, or under it, with no rim.
    private void Stamps(ShapeInk ink, float letter, List<FoundShape> marks)
    {
        foreach (var own in ShapeHands.Groups(ink, letter, StampGap, StampGap, p => Told(p)))
        {
            var box = own.Select(i => ink.Boxes[i]).Aggregate((a, b) => Union(a, b));
            float side = Math.Max(box.Width, box.Height);
            if (own.Count < StampPieces || side < _settings.MarkLeast * _width || side > _settings.MarkMost * _width || !own.Exists(i => Math.Max(ink.Boxes[i].Width, ink.Boxes[i].Height) >= StampDrawing * side && ink.Boxes[i].Height >= TallerThanWords * letter))
            {
                continue;
            }

            var mix = ink.MixOf(own);
            var (x, y) = _view.Upright(box.Left, box.Top);
            var look = ShapeMarks.Of(ink.Parts, [.. own], box) with { X = x, Y = y, Ink = mix.Colour, OneHue = mix.OneHue };
            if (ShapeMarks.Kind(look, _width, _height, _settings, hand: false) == ShapeKinds.Stamp)
            {
                Mark(ink, box, look.Rim, marks);
            }
        }
    }

    // Ink of one kind that is no text, no line and no area: rings with something in them, and parts much taller than the
    // text, each with what stands right at it.
    private void Marks(ShapeInk ink, Dictionary<int, FoundShape> rings, List<FoundShape> marks, bool rare, bool ownInk)
    {
        float most = _settings.MarkMost * _width, least = _settings.MarkLeast * _width;
        int letter = Math.Max(4, _letter);
        var parts = ink.Boxes;
        // Rings first: one with more than text in it is a mark, any other is the shape it is, unless its place and its
        // words make it a mark.
        foreach (var (index, ring) in rings.OrderByDescending(r => (long)parts[r.Key].Width * parts[r.Key].Height).ThenBy(r => r.Key))
        {
            if (ink.Used[index] || Told(parts[index]) || parts[index].Height < LargestLetter * letter && ink.InRow(index))
            {
                continue;
            }

            ink.Used[index] = true;
            var box = parts[index];
            // More ink than its own line's: what is in it is joined to it.
            float around = ring.Kind == ShapeKinds.Box ? 2 * (ring.Width + ring.Height) : MathF.PI * (ring.Width + ring.Height) / 2;
            bool small = Math.Max(box.Width, box.Height) <= most && ring.Filled == "no", holds = small && box.Ink > 1.5f * around * (ring.Stroke + 0.8f);
            if (small)
            {
                for (int i = 0; i < parts.Length && !holds; i++)
                {
                    holds = i != index && Inside(parts[i], box, 0) && parts[i].Height >= 0.45f * box.Height && parts[i].Width >= 0.3f * box.Width;
                }
            }

            if (holds)
            {
                Mark(ink, box, true, marks);
                continue;
            }

            var (words, over, _) = WordsAt(ring);
            string? likely = ring.Filled == "no" ? ShapeMarks.Alone(ring, words, 0, over, ownInk, _width, _height, _settings) : null;
            if (likely is not null)
            {
                marks.Add(ring with { Kind = likely, Certainty = ShapeCertainty.Likely, Corner = 0, Sides = null });
            }
            else if (!_found.Exists(f => f.Kind == ring.Kind && f.Shared(ring) > 0.9f))
            {
                _found.Add(ring);
            }
        }

        var seeds = new List<InkParts.Part>();
        for (int i = 0; i < parts.Length; i++)
        {
            var p = parts[i];
            bool border = p.Left == 0 || p.Top == 0 || p.End == _width || p.Bottom == _height;
            if (!ink.Used[i] && !border && Math.Max(p.Width, p.Height) <= most && p.Height >= (rare ? RareTaller : Taller) * letter && p.Width >= 0.8f * letter && !Told(p) && (p.Height >= LargestLetter * letter || !ink.InRow(i)))
            {
                seeds.Add(p);
            }
        }

        // Seeds near one another are one mark, with the small parts between them.
        float gap = 0.8f * letter;
        for (bool joined = true; joined;)
        {
            joined = false;
            for (int a = 0; a < seeds.Count; a++)
            {
                for (int b = seeds.Count - 1; b > a; b--)
                {
                    if (seeds[a].Left <= seeds[b].End + gap && seeds[b].Left <= seeds[a].End + gap && seeds[a].Top <= seeds[b].Bottom + gap && seeds[b].Top <= seeds[a].Bottom + gap)
                    {
                        seeds[a] = Union(seeds[a], seeds[b]);
                        seeds.RemoveAt(b);
                        joined = true;
                    }
                }
            }
        }

        foreach (var box in seeds)
        {
            if (Math.Max(box.Width, box.Height) >= least && Math.Max(box.Width, box.Height) <= most)
            {
                Mark(ink, box, false, marks);
            }
        }
    }

    private static InkParts.Part Union(in InkParts.Part a, in InkParts.Part b) =>
        new(Math.Min(a.Left, b.Left), Math.Min(a.Top, b.Top), Math.Max(a.End, b.End), Math.Max(a.Bottom, b.Bottom), a.Ink + b.Ink);

    private static bool Inside(in InkParts.Part part, in InkParts.Part box, int slack) =>
        part.Left >= box.Left - slack && part.End <= box.End + slack && part.Top >= box.Top - slack && part.Bottom <= box.Bottom + slack;

    // Whether a part is told already: the lines of a box or a grid, a line, or something on a fill or a picture.
    private bool Told(in InkParts.Part part)
    {
        var (x0, y0) = _view.Upright(part.Left, part.Top);
        foreach (var shape in _found)
        {
            float slack = 6 + shape.Stroke;
            if (shape.Kind is ShapeKinds.Box or ShapeKinds.Grid or ShapeKinds.Line or ShapeKinds.Rule or ShapeKinds.Underline or ShapeKinds.Fill or ShapeKinds.Bars or ShapeKinds.Picture
                && x0 >= shape.X - slack && x0 + part.Width <= shape.Right + slack && y0 >= shape.Y - slack && y0 + part.Height <= shape.Bottom + slack
                && (part.Width >= 0.8f * shape.Width && part.Height >= 0.8f * shape.Height || shape.Kind is ShapeKinds.Fill or ShapeKinds.Picture))
            {
                return true;
            }
        }

        return false;
    }

    // Whether words stand in a place, whether they run on past it (it lies over them), and whether it is no taller than the
    // line it stands in.
    private (bool Inside, bool Over, bool InLine) WordsAt(FoundShape at)
    {
        bool inside = false, over = false, inLine = false;
        foreach (var word in _words)
        {
            float middle = word.Baseline - 0.3f * word.Size;
            if (middle < at.Y || middle > at.Bottom || word.Size > LargestLetter * Math.Max(4, _letter))
            {
                continue;                                                        // (one far taller than the page's letters is pieces of drawings side by side)
            }

            float shared = Math.Min(word.X1, at.Right) - Math.Max(word.X0, at.X), past = Math.Max(word.Size, 0.3f * at.Width);
            inside |= word.X0 >= at.X && word.X1 <= at.Right;
            over |= shared > 0.15f * at.Width && (word.X0 < at.X - past || word.X1 > at.Right + past);
            inLine |= at.Height < 2.2f * word.Size && (word.X1 < at.X + 0.3f * word.Size && at.X - word.X1 < 2 * word.Size || word.X0 > at.Right - 0.3f * word.Size && word.X0 - at.Right < 2 * word.Size);
        }

        return (inside, over, inLine);
    }

    private void Mark(ShapeInk ink, InkParts.Part box, bool rim, List<FoundShape> marks)
    {
        var own = new HashSet<int>();
        for (int i = 0; i < ink.Boxes.Length; i++)
        {
            if (Inside(ink.Boxes[i], box, 1))
            {
                own.Add(i);
                ink.Used[i] = true;
            }
        }

        var look = ShapeMarks.Of(ink.Parts, own, box);
        var (x, y) = _view.Upright(box.Left, box.Top);
        var place = new FoundShape(ShapeKinds.Picture, ShapeCertainty.Seen, x, y, box.Width, box.Height);
        var (_, over, inLine) = WordsAt(place);
        var mix = ink.MixOf(own);
        look = look with { X = x, Y = y, Rim = look.Rim || rim, Ink = mix.Colour, OneHue = mix.OneHue, OverText = over, InText = inLine };
        string kind = ShapeMarks.Kind(look, _width, _height, _settings, hand: false);
        if (kind == ShapeKinds.Stamp && ShapeHands.LightShare(_view.Ground, box) < 0.35f)
        {
            kind = ShapeKinds.Picture;                                           // a part of a photograph
        }

        if (_settings.Likely && !rim && !look.Rim && kind is ShapeKinds.Signature or ShapeKinds.Stamp or ShapeKinds.Picture && y >= _settings.Foot * _height && ShapeRims.Find(ink.Parts, own, box) is { } round)
        {
            // A stamp with a hand's strokes over it, in one ink: the rim is the stamp's, what goes on past it the hand's.
            var (rx, ry) = _view.Upright(round.Left, round.Top);
            var stamp = place with { Kind = ShapeKinds.Stamp, Certainty = ShapeCertainty.Likely, X = rx, Y = ry, Width = round.Width, Height = round.Height, Turn = round.Turn, Stroke = look.Stroke, Ink = look.Ink, Line = "solid" };
            float size = Math.Max(stamp.Width, stamp.Height) / _width;
            if (size >= _settings.MarkLeast && size <= _settings.MarkMost)
            {
                marks.Add(stamp);
                float past = Math.Max(rx - x, x + box.Width - stamp.Right);
                if (past > 0.2f * stamp.Width)
                {
                    // As tall as its ink beside the stamp.
                    float left = rx - x > 0.1f * stamp.Width ? x : stamp.MiddleX, right = x + box.Width - stamp.Right > 0.1f * stamp.Width ? x + box.Width : stamp.MiddleX;
                    int top = box.Bottom, foot = box.Top;
                    foreach (ref readonly var run in ink.Parts.Runs)
                    {
                        if (own.Contains(run.Part) && (run.First < round.Left - 3 || run.End > round.Left + round.Width + 3))
                        {
                            (top, foot) = (Math.Min(top, run.Row), Math.Max(foot, run.Row + 1));
                        }
                    }

                    marks.Add(place with { Kind = ShapeKinds.Signature, Certainty = ShapeCertainty.Likely, X = left, Y = y + top - box.Top, Width = right - left, Height = Math.Max(1, foot - top), Stroke = look.Stroke, Ink = look.Ink, Line = "solid" });
                }

                return;
            }
        }

        if (kind != ShapeKinds.Signature && !rim && box.Height < Taller * _letter)
        {
            return;                                                              // a word in colour
        }

        if (kind == ShapeKinds.Picture && (look.InText || box.Width > 5 * box.Height))
        {
            return;                                                              // large letters
        }

        place = place with { Kind = kind, Certainty = kind == ShapeKinds.Picture ? ShapeCertainty.Seen : ShapeCertainty.Likely, Stroke = look.Stroke, Ink = look.Ink, Line = "solid" };
        var ground = _view.Ground;
        if (kind is ShapeKinds.Picture or ShapeKinds.Emblem or ShapeKinds.Stamp && Tones(box.Left, box.Top, box.Width, box.Height) is { } tones)
        {
            if (tones is { Other: null, IsCode: false, Cover: > 0.65f and < 0.9f }
                && ShapeTones.IsDisc((dx, dy) => ground[Math.Min(box.Left + dx, ground.Width - 1), Math.Min(box.Top + dy, ground.Height - 1)], box.Width, box.Height, tones.Main))
            {
                bool circle = Math.Abs(box.Width - box.Height) <= 0.06f * Math.Max(box.Width, box.Height);
                marks.Add(new FoundShape(circle ? ShapeKinds.Circle : ShapeKinds.Ellipse, ShapeCertainty.Seen, x, y, box.Width, box.Height) { Line = "none", Filled = "yes", Fill = tones.Main });
                return;
            }

            place = tones.IsCode ? place with { Kind = ShapeKinds.Picture, Certainty = ShapeCertainty.Seen, Shows = "code", Tones = tones } : kind == ShapeKinds.Stamp ? place : place with { Tones = tones };
        }

        marks.Add(place);
    }
}
