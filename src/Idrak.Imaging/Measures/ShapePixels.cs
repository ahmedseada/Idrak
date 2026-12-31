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
        if (_used.Count(u => u) > 0.2f * _used.Length)
        {
            // Rows of dots all over the page (leaders): the letters' height is told without them.
            _ink = _ink.Rest();
            (_parts, _used) = (_ink.Parts, _ink.Used);
        }

        var rings = _ink.Rings();
        var (on, lined) = LinesOf(ridges);
        var own = new List<ShapeRidges.Ridge>();
        for (int k = 0; k < ridges.Count; k++)
        {
            var ridge = ridges[k];
            if (!OnRing(ridge, rings) && !IsStroke(ridge, on[k], on[k] < 0 ? 0 : lined[on[k]]))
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

        ShapeTints.Clear(_found, _settings.Pale, _width);

        // Coloured ink and black ink are looked at apart, and without the lines: a blue stamp over black text, or over a
        // frame, is one thing, the text and the frame another.
        var marks = new List<FoundShape>();
        own.RemoveAll(r => !IsPagesOwn(r));
        var kinds = ShapeInk.ByColour(_view, own);

        long inked = kinds.Sum(k => k.Boxes.Sum(b => (long)b.Ink));
        float letter = Math.Max(4, _parts.LetterHeight);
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
        return _found;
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

        if (box.Height > TallestLetter * _parts.LetterHeight)
        {
            return ridge.Length < PagesLine * _width && lined < FewLines * box.Ink;
        }

        float tall = Math.Clamp(box.Height, _parts.LetterHeight, Taller * _parts.LetterHeight);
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
            if (small > _settings.LineMost * _width && large >= _settings.Least * _width && (small > 1.3f * _parts.LetterHeight || large > 9 * _parts.LetterHeight) && p.Ink >= 0.93f * p.Width * p.Height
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
        int letter = Math.Max(4, _parts.LetterHeight);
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
            if (middle < at.Y || middle > at.Bottom)
            {
                continue;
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

        if (kind != ShapeKinds.Signature && !rim && box.Height < Taller * _parts.LetterHeight)
        {
            return;                                                              // a word in colour
        }

        if (kind == ShapeKinds.Picture && (look.InText || box.Width > 5 * box.Height))
        {
            return;                                                              // large letters
        }

        marks.Add(place with { Kind = kind, Certainty = kind == ShapeKinds.Picture ? ShapeCertainty.Seen : ShapeCertainty.Likely, Stroke = look.Stroke, Ink = look.Ink, Line = "solid" });
    }
}
