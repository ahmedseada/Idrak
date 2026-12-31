// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// The shapes a document draws on a page, from its drawing alone: its paths, pictures and text runs with their places,
/// colours and widths. Rectangles so thin that they are lines, lines in pieces, circles of curves or of short sides and
/// frames of two outlines are what they look like; what has the colour of what is under it is not there; what is painted
/// through a clip is as large as the clip lets it be.
/// </summary>
internal sealed class ShapeDrawn
{
    // Part of a drawing: an outline or a picture that is no line, box or fill of its own.
    private readonly record struct Part(float X, float Y, float Right, float Bottom, float Ink, float Length, float Stroke, ShapeColour Colour, FoundShape? Shape, DocumentImage? Image)
    {
        /// <summary>Whether it goes round what stands in it: a closed line, not filled.</summary>
        public bool Rim { get; init; }

        /// <summary>Whether it is one long thin stroke that runs to and fro, as a hand's: a drawing of its own, whatever it lies on.</summary>
        public bool Hand { get; init; }

        public float Width => Right - X;

        public float Height => Bottom - Y;
    }

    // A colour closer to what is under it than this cannot be seen.
    private const float Unseen = 0.03f;

    // An area at least this share of the page is the ground of what is painted after it; one of this share of both sides is
    // the page's own.
    private const float Ground = 0.01f, Whole = 0.95f;

    // Parts of a drawing no further apart than this share of the page's width are one drawing.
    private const float Beside = 0.006f;

    // A stroke is a hand's when it is this many times as long as the box round it is wide, and no wider than this share of
    // the box's smaller side.
    private const float ToAndFro = 1.8f, Thin = 0.1f;

    // A page is printed in an ink from this many letters of it on.
    private const int PrintedLetters = 40;

    // How tall a page's letters are is told from this many words, or small drawings, on.
    private const int FewestWords = 8;

    // Filled outlines no taller than this many letters are letters.
    private const float OutlineLetters = 2.4f;

    // A picture of more pixels than this is a page's own: what is on it is not looked at.
    private const int MostLooked = 1 << 22;

    // A picture of no more pixels than this is a colour stretched over an area.
    private const int FewestPixels = 64;

    private readonly DocumentPage _page;
    private ShapePictures? _pictures;
    private readonly ShapeSettings _settings;
    private readonly float _width, _height, _least;
    private readonly DocumentBox?[] _clips;
    private readonly List<FilledArea> _fills = [], _grounds = [];
    private readonly List<Part> _parts = [];
    private readonly List<FoundShape> _found = [], _pale = [];
    private readonly ShapeLines _lines;
    private readonly List<WordSpan> _words;
    private readonly List<(DocumentBox Box, int Turn)> _texts = [];
    private MeasuredPage? _measured;
    private bool _black;                                                         // whether the page is printed in black, or grey
    private float _letters;                                                      // how tall the letters are on the page an annotation lies on

    private ShapeDrawn(DocumentPage page, float width, float height, ShapeSettings settings)
    {
        (_page, _settings, _width, _height, _least) = (page, settings, width, height, settings.Least * width);
        _clips = new DocumentBox?[page.Clips.Count];
        _lines = new ShapeLines(width, height, settings, ShapeCertainty.Drawn);
        _words = Words(page);
        _black = page.Runs.Sum(r => ShapeMarks.IsInked(Of(r.Colour)) ? 0 : r.Text.Length) > PrintedLetters;
        foreach (var run in page.Runs)
        {
            if (!run.Box.IsEmpty && DocumentPagePixels.IsPainted(run, page))
            {
                _texts.Add((run.Box, TurnOf(run)));
                if (run.Text.Length >= 4 && run.Text.AsSpan().Trim().IndexOfAnyExcept('_') < 0 && !string.IsNullOrWhiteSpace(run.Text))
                {
                    // A row of low lines is set as text, and is a line.
                    float size = SizeOf(run), y = (run.Baseline ?? run.Box.Bottom) + 0.12f * size;
                    _lines.Add(new LinePiece(run.Box.X, y, run.Box.Right, y, 0.05f * size, Of(run.Colour), "solid"));
                }
            }
        }
    }

    /// <summary>The shapes a document draws on <paramref name="measured"/>, those its images hide left out, and the page's words.</summary>
    public static (List<FoundShape> Shapes, IReadOnlyList<WordSpan> Words) Find(MeasuredPage measured, ShapeSettings settings)
    {
        var page = measured.Content!;
        var drawn = new ShapeDrawn(page, page.Width, page.Height, settings) { _measured = measured };
        drawn.Read();
        foreach (var annotation in page.Annotations)
        {
            if (CoverageDocumentDrawer.Shown(annotation, printed: false) && (annotation.Appearance ?? DocumentAnnotationLooks.Look(annotation, page.Width, page.Height)) is { } look)
            {
                drawn.Annotation(annotation, look);
            }
        }

        return (drawn.Shapes(), drawn._words);
    }

    /// <summary>The words of a page: each run of text that shows, where it stands and how large it is.</summary>
    public static List<WordSpan> Words(DocumentPage page)
    {
        var words = new List<WordSpan>(page.Runs.Count);
        foreach (var run in page.Runs)
        {
            if (!run.Box.IsEmpty && DocumentPagePixels.IsPainted(run, page) && TurnOf(run) == 0)
            {
                words.Add(new WordSpan(run.Box.X, run.Box.Right, run.Baseline ?? run.Box.Bottom, SizeOf(run)));
            }
        }

        return words;
    }

    // Whether a part shows: no image painted after it hides it, and it is not the image the page is.
    private bool Shows(DocumentBox box, int order) => _measured is null || _measured.Shows(box, order);

    private void Read()
    {
        // In the order they are painted: what is under a part is what came before it.
        int p = 0, i = 0;
        while (p < _page.Paths.Count || i < _page.Images.Count)
        {
            bool path = i >= _page.Images.Count || p < _page.Paths.Count && _page.Paths[p].Order < _page.Images[i].Order;
            if (path)
            {
                if (Shows(_page.Paths[p].Bounds(), _page.Paths[p].Order))
                {
                    Path(_page.Paths[p]);
                }

                p++;
            }
            else
            {
                var image = _page.Images[i];
                if (Shows(image.Box, image.Order) && _measured?.Covers.Any(c => c.Order == image.Order) != true)
                {
                    Image(image);
                }

                i++;
            }
        }

        foreach (var shading in _page.Shadings)
        {
            if (shading.Clip >= 0 && IsOpen(shading.Clip) && Clip(shading.Clip) is { } box && Shows(box, shading.Order) && shading.Alpha * Shown(shading.Group) >= Unseen)
            {
                Area(box, Middle(shading).Over(ShapeColour.White, shading.Alpha * Shown(shading.Group)));
            }
        }

        Marked();
    }

    internal static ShapeColour Of(DocumentColour colour)
    {
        var (red, green, blue) = colour.Light;
        return new ShapeColour(red, green, blue);
    }

    // The colour of a shading halfway along it.
    private static ShapeColour Middle(DocumentShading shading) =>
        shading.Colour is { } colour ? Of(shading.Kind == DocumentShadingKind.Function && shading.Coords.Span is { Length: >= 4 } box ? colour((box[0] + box[1]) / 2, (box[2] + box[3]) / 2) : colour((shading.DomainStart + shading.DomainEnd) / 2, 0))
        : shading.Triangles.Span is { Length: >= 5 } corner ? new ShapeColour(corner[2], corner[3], corner[4]) : new ShapeColour(0.5f, 0.5f, 0.5f);

    // How much of a part shows through the groups it is drawn in.
    private float Shown(int group)
    {
        float alpha = 1;
        for (int depth = 0; group >= 0 && group < _page.Groups.Count && depth < 64; group = _page.Groups[group].Parent, depth++)
        {
            alpha *= _page.Groups[group].Alpha;
        }

        return alpha;
    }

    // The box a clip and those it was made under leave open; null for one made of text (what it paints is that text).
    private DocumentBox? Clip(int clip)
    {
        var open = new DocumentBox(0, 0, _width, _height);
        for (int depth = 0; clip >= 0 && clip < _page.Clips.Count && depth < 64; clip = _page.Clips[clip].Clip, depth++)
        {
            var path = _page.Clips[clip];
            if (path.ClipRun >= 0)
            {
                return null;
            }

            _clips[clip] ??= path.Bounds();
            open = Cut(open, _clips[clip]!.Value);
        }

        return open;
    }

    // Whether a clip and those it was made under open rectangles only: one that opens letters or a drawing paints those, and
    // not an area.
    private bool IsOpen(int clip)
    {
        for (int depth = 0; clip >= 0 && clip < _page.Clips.Count && depth < 64; clip = _page.Clips[clip].Clip, depth++)
        {
            var path = _page.Clips[clip];
            if (path.ClipRun >= 0 || path.Verbs.Length > 64 || ShapeContour.Of(path, true) is not [{ Form: ContourForm.Box or ContourForm.Straight }])
            {
                return false;
            }
        }

        return true;
    }

    private static DocumentBox Cut(DocumentBox a, DocumentBox b)
    {
        float x = Math.Max(a.X, b.X), y = Math.Max(a.Y, b.Y);
        return new DocumentBox(x, y, Math.Max(0, Math.Min(a.Right, b.Right) - x), Math.Max(0, Math.Min(a.Bottom, b.Bottom) - y));
    }

    // The colour of what is under a place: the last ground painted there, else the paper.
    private ShapeColour Under(float x, float y)
    {
        for (int k = _grounds.Count - 1; k >= 0; k--)
        {
            var ground = _grounds[k];
            if (x >= ground.X && x <= ground.Right && y >= ground.Y && y <= ground.Bottom)
            {
                return ground.Colour;
            }
        }

        return ShapeColour.White;
    }

    // The colour a part shows over what is under it, or null when it cannot be seen.
    private ShapeColour? Seen(DocumentColour colour, float shown, float x, float y)
    {
        var under = Under(x, y);
        var over = Of(colour).Over(under, Math.Clamp(colour.Alpha * shown, 0, 1));
        return over.Apart(under) < Unseen ? null : over;
    }

    private void Path(DocumentPath path)
    {
        if (path.IsEmpty || Clip(path.Clip) is not { Width: > 0, Height: > 0 } open)
        {
            return;
        }

        float shown = Shown(path.Group), stroke = path.Stroke is { } wide ? wide > 0 ? wide : 0.0005f * _width : 0;
        bool fills = path.Fill != DocumentFill.None, strokes = path.Stroke is not null;
        var fill = path.FillPattern is { } pattern ? pattern.Shading is { } shading ? ToColour(Middle(shading)) : DocumentColour.Grey(0.7f) : path.FillColour;
        var contours = ShapeContour.Of(path, fills);
        if (fills && !strokes && contours.Count == 2 && Frame(contours[0], contours[1], fill, shown, open))
        {
            return;
        }

        string line = path.Dash.Length == 0 ? "solid" : path.Dash.Span[0] <= 1.7f * stroke ? "dotted" : "dashed";
        foreach (var contour in contours)
        {
            var box = Cut(open, new DocumentBox(contour.Left - stroke / 2, contour.Top - stroke / 2, contour.Width + stroke, contour.Height + stroke));
            if (!(box.Width > 0) && !(box.Height > 0) || !Meets(open, contour, stroke))
            {
                continue;
            }

            float x = box.X + box.Width / 2, y = box.Y + box.Height / 2;
            var filled = fills ? Seen(fill, shown, x, y) : null;
            var stroked = strokes ? Seen(path.StrokeColour, shown, x, y) ?? SeenBeside(path.StrokeColour, shown, contour, stroke) : null;
            if (filled is not null || stroked is not null)
            {
                Contour(contour, box, open, filled, stroked, stroke, line);
            }

            if (fills && fill.Alpha * shown >= 0.5f && contour.Form == ContourForm.Box)
            {
                Paint(box, filled ?? Of(fill).Over(Under(x, y), Math.Clamp(fill.Alpha * shown, 0, 1)));     // a tint too faint to see is still the ground's
            }
        }
    }

    // The colour a line shows that cannot be seen where the middle of its shape stands: a table's line runs along the edge of cells
    // filled in its own colour, and through them; null where it is seen on neither side of any part of it, or is the paper's own.
    private ShapeColour? SeenBeside(DocumentColour colour, float shown, ShapeContour contour, float stroke)
    {
        var p = contour.Points;
        if (Of(colour).Over(Paper, Math.Clamp(colour.Alpha * shown, 0, 1)).Apart(Paper) < Unseen)
        {
            return null;
        }

        for (int i = 0; i + 3 < p.Length && i < 16; i += 2)
        {
            float dx = p[i + 2] - p[i], dy = p[i + 3] - p[i + 1], length = MathF.Sqrt(dx * dx + dy * dy), aside = stroke / 2 + 0.002f * _width;
            if (!(length > 0))
            {
                continue;
            }

            foreach (float along in (ReadOnlySpan<float>)[0.1f, 0.3f, 0.5f, 0.7f, 0.9f])
            {
                float x = p[i] + along * dx, y = p[i + 1] + along * dy, nx = -dy / length * aside, ny = dx / length * aside;
                if ((Seen(colour, shown, x + nx, y + ny) ?? Seen(colour, shown, x - nx, y - ny)) is { } seen)
                {
                    return seen;
                }
            }
        }

        return null;
    }

    // The colour of the page's own ground, as its corner shows it.
    private ShapeColour Paper => Under(0.002f * _width, 0.002f * _height);

    private static DocumentColour ToColour(ShapeColour colour) => DocumentColour.Rgb(Math.Clamp(colour.Red, 0, 1), Math.Clamp(colour.Green, 0, 1), Math.Clamp(colour.Blue, 0, 1));

    // Whether an outline has something inside the clip: a line on the clip's edge has.
    private static bool Meets(DocumentBox open, ShapeContour contour, float stroke) =>
        contour.Left - stroke / 2 <= open.Right && contour.Right + stroke / 2 >= open.X && contour.Top - stroke / 2 <= open.Bottom && contour.Bottom + stroke / 2 >= open.Y;

    private void Contour(ShapeContour contour, DocumentBox box, DocumentBox open, ShapeColour? filled, ShapeColour? stroked, float stroke, string line)
    {
        float most = _settings.LineMost * _width;
        if (contour is { Form: ContourForm.Box, Radius: 0 } && filled is { Darkness: >= 0.5f } dark && stroked is null && Math.Max(box.Width, box.Height) <= Module * _width)
        {
            _modules.Add((box, contour, open, dark));                            // a square code's, or a small area of its own: told when all are known
            return;
        }

        switch (contour.Form)
        {
            case ContourForm.Straight or ContourForm.Box or ContourForm.Polygon when filled is { } thin && stroked is null && contour.Corners <= 4 && contour.Radius == 0 && contour.Straight.Width <= most:
                var (x0, y0, x1, y1, wide) = contour.Straight;
                if (wide > 0)
                {
                    Line(x0, y0, x1, y1, wide, thin, "solid", open);
                }

                break;
            case ContourForm.Straight:
                if (stroked is { } pen)
                {
                    Line(contour.Straight.X0, contour.Straight.Y0, contour.Straight.X1, contour.Straight.Y1, stroke, pen, line, open);
                }

                break;
            case ContourForm.Box when contour.Radius == 0:
                if (filled is { } inside)
                {
                    Area(stroked is null ? box : Cut(open, new DocumentBox(contour.Left, contour.Top, contour.Width, contour.Height)), inside);
                }

                if (stroked is { } edge)
                {
                    Sides(contour, stroke, edge, line, open);
                }

                break;
            case ContourForm.Box or ContourForm.Ellipse or ContourForm.Polygon:
                Closed(contour, filled, stroked, stroke, line);
                break;
            default:
                // An open way of straight sides that run level and upright (three sides of a frame, a corner) is lines.
                if (stroked is { } drawn && !contour.Closed && IsSquare(contour))
                {
                    Sides(contour, stroke, drawn, line, open);
                    break;
                }

                float length = contour.Length;
                _parts.Add(new Part(box.X, box.Y, box.Right, box.Bottom, filled is null ? length * stroke : contour.Area, length, stroke, (stroked ?? filled)!.Value, null, null)
                {
                    Rim = filled is null && contour.Closed && contour.Area >= 0.5f * contour.Width * contour.Height,
                    Hand = filled is null && !contour.Closed && length >= ToAndFro * Math.Max(contour.Width, contour.Height) && stroke <= Thin * Math.Min(contour.Width, contour.Height),
                });
                break;
        }
    }

    // A module of a code, or a run of them, is no longer than this share of the page's width; a code of them is square, of at
    // least so many pieces, about half dark, and this large (shares of the page's width).
    private const float Module = 0.06f, SmallestCode = 0.02f, LargestCode = 0.3f;
    private const int FewestModules = 40;

    private readonly List<(DocumentBox Box, ShapeContour Contour, DocumentBox Open, ShapeColour Colour)> _modules = [];

    // The small dark areas: those that make a square code are it, the others are what they are alone.
    private void Codes()
    {
        var set = new int[_modules.Count];
        for (int i = 0; i < set.Length; i++)
        {
            set[i] = i;
        }

        // From the top down, those that touch or nearly do together.
        int[] order = [.. Enumerable.Range(0, set.Length).OrderBy(i => _modules[i].Box.Y).ThenBy(i => _modules[i].Box.X)];
        float near = _modules.Count >= FewestModules ? 0.006f * _width : 0;
        for (int a = 0; a < order.Length && _modules.Count >= FewestModules; a++)
        {
            var one = _modules[order[a]].Box;
            for (int b = a + 1; b < order.Length && _modules[order[b]].Box.Y <= one.Bottom + near; b++)
            {
                var other = _modules[order[b]].Box;
                if (other.X <= one.Right + near && other.Right >= one.X - near)
                {
                    int x = Root(set, order[a]), y = Root(set, order[b]);
                    set[Math.Max(x, y)] = Math.Min(x, y);
                }
            }
        }

        foreach (var group in Enumerable.Range(0, set.Length).GroupBy(i => Root(set, i)))
        {
            var boxes = group.Select(i => _modules[i].Box).ToList();
            float x0 = boxes.Min(b => b.X), y0 = boxes.Min(b => b.Y), wide = boxes.Max(b => b.Right) - x0, high = boxes.Max(b => b.Bottom) - y0, inked = boxes.Sum(b => b.Width * b.Height) / Math.Max(1e-3f, wide * high);
            if (boxes.Count >= FewestModules && wide >= SmallestCode * _width && wide <= LargestCode * _width && Math.Abs(wide - high) <= 0.08f * wide && inked is >= 0.3f and <= 0.7f)
            {
                var colour = _modules[group.Key].Colour;
                _found.Add(new FoundShape(ShapeKinds.Picture, ShapeCertainty.Drawn, x0, y0, wide, high) { Shows = "code", Ink = colour, Tones = new ShapeTones(colour, null, inked, true) });
                continue;
            }

            foreach (int i in group)
            {
                var (box, contour, open, colour) = _modules[i];
                var (lx0, ly0, lx1, ly1, thick) = contour.Straight;
                if (thick <= _settings.LineMost * _width)
                {
                    if (thick > 0)
                    {
                        Line(lx0, ly0, lx1, ly1, thick, colour, "solid", open);
                    }
                }
                else
                {
                    Area(box, colour);
                }
            }
        }

        _modules.Clear();
    }

    // A frame painted as the area between two outlines: a line as wide as they are apart.
    private bool Frame(ShapeContour a, ShapeContour b, DocumentColour colour, float shown, DocumentBox open)
    {
        var (outer, inner) = a.Width >= b.Width ? (a, b) : (b, a);
        float wide = (outer.Width - inner.Width) / 2, near = 0.1f * wide + 0.02f;
        if (outer.Form != inner.Form || outer.Form is not (ContourForm.Box or ContourForm.Ellipse) || !(wide > 0) || wide > 2 * _settings.LineMost * _width || inner.Width < 2 * wide
            || Math.Abs(inner.Left - outer.Left - wide) > near || Math.Abs(inner.Top - outer.Top - wide) > near || Math.Abs(outer.Bottom - inner.Bottom - wide) > near)
        {
            return false;
        }

        if (Seen(colour, shown, outer.Left + wide / 2, outer.Top + wide / 2) is { } ink)
        {
            float half = wide / 2;
            if (outer.Form == ContourForm.Box && outer.Radius < wide * 1.5f)
            {
                var piece = new DocumentBox(outer.Left + half, outer.Top + half, outer.Width - wide, outer.Height - wide);
                Side(piece.X, piece.Y, piece.Right, piece.Y, wide, ink, "solid", open);
                Side(piece.Right, piece.Y, piece.Right, piece.Bottom, wide, ink, "solid", open);
                Side(piece.X, piece.Bottom, piece.Right, piece.Bottom, wide, ink, "solid", open);
                Side(piece.X, piece.Y, piece.X, piece.Bottom, wide, ink, "solid", open);
            }
            else
            {
                Shape(outer.Form, outer.Left + half, outer.Top + half, outer.Width - wide, outer.Height - wide, Math.Max(0, outer.Radius - half), 0, null, ink, wide, "solid");
            }
        }

        return true;
    }

    private static bool IsSquare(ShapeContour contour)
    {
        var p = contour.Points;
        for (int i = 2; i < p.Length; i += 2)
        {
            float dx = Math.Abs(p[i] - p[i - 2]), dy = Math.Abs(p[i + 1] - p[i - 1]);
            if (Math.Min(dx, dy) > 0.02f * Math.Max(dx, dy))
            {
                return false;
            }
        }

        return true;
    }

    private void Sides(ShapeContour contour, float stroke, ShapeColour ink, string line, DocumentBox open)
    {
        var p = contour.Points;
        for (int i = 0; i + 3 < p.Length; i += 2)
        {
            Side(p[i], p[i + 1], p[i + 2], p[i + 3], stroke, ink, line, open);
        }

        if (contour.Closed)
        {
            Side(p[^2], p[^1], p[0], p[1], stroke, ink, line, open);
        }
    }

    private void Side(float x0, float y0, float x1, float y1, float stroke, ShapeColour ink, string line, DocumentBox open) => Line(x0, y0, x1, y1, stroke, ink, line, open);

    // A line, cut to the clip where it runs level or upright.
    private void Line(float x0, float y0, float x1, float y1, float wide, ShapeColour ink, string line, DocumentBox open)
    {
        if (Math.Abs(y1 - y0) < 0.01f * _width || Math.Abs(x1 - x0) < 0.01f * _width)
        {
            float half = wide / 2;
            if (Math.Max(y0, y1) + half < open.Y || Math.Min(y0, y1) - half > open.Bottom || Math.Max(x0, x1) + half < open.X || Math.Min(x0, x1) - half > open.Right)
            {
                return;
            }

            (x0, x1) = (Math.Clamp(x0, open.X, open.Right), Math.Clamp(x1, open.X, open.Right));
            (y0, y1) = (Math.Clamp(y0, open.Y, open.Bottom), Math.Clamp(y1, open.Y, open.Bottom));
        }

        _lines.Add(new LinePiece(x0, y0, x1, y1, wide, ink, line));
    }

    private void Closed(ShapeContour contour, ShapeColour? filled, ShapeColour? stroked, float stroke, string line)
    {
        // The turned rectangle's own way: a polygon of four corners leans as its longer side does.
        float turn = 0;
        if (contour is { Form: ContourForm.Polygon, Corners: 4 } && contour.Straight.Width > 0)
        {
            var (x0, y0, x1, y1, _) = contour.Straight;
            turn = MathF.Atan2(-(y1 - y0), x1 - x0) * 180 / MathF.PI;
            turn = turn > 90 ? turn - 180 : turn <= -90 ? turn + 180 : turn;
        }

        Shape(contour.Form, contour.Left, contour.Top, contour.Width, contour.Height, contour.Radius, turn, filled, stroked, stroke, line, contour.Area, contour.Form == ContourForm.Polygon ? contour.Corners : 0);
    }

    // A closed shape: a shape of its own, or a part of a drawing when others are at it.
    private void Shape(ContourForm form, float x, float y, float width, float height, float radius, float turn, ShapeColour? filled, ShapeColour? stroked, float stroke, string line, float area = 0, int corners = 0)
    {
        if (Math.Max(width, height) < 0.25f * _least || filled is not null && width >= Whole * _width && height >= Whole * _height)
        {
            return;
        }

        string kind = form == ContourForm.Box ? ShapeKinds.Box : form == ContourForm.Polygon ? ShapeKinds.Polygon
            : Math.Abs(width - height) <= 0.06f * Math.Max(width, height) ? ShapeKinds.Circle : ShapeKinds.Ellipse;
        var shape = new FoundShape(kind, ShapeCertainty.Drawn, x, y, width, height)
        {
            Stroke = stroked is null ? 0 : stroke, Line = stroked is null ? "none" : line, Ink = stroked, Filled = filled is null ? "no" : "yes", Fill = filled, Turn = turn, Corners = corners,
            Corner = form == ContourForm.Box ? radius / Math.Min(width, height) : 0, Sides = form == ContourForm.Box ? stroked is null ? "none" : "all" : null,
        };
        // A line drawn round what was filled just before it: the two are one shape.
        if (filled is null && _parts.Count > 0 && _parts[^1].Shape is { Filled: "yes", Stroke: 0 } inside && inside.Kind == kind && IsAt(inside, shape, 0.002f * _width))
        {
            shape = shape with { Filled = "yes", Fill = inside.Fill };
            area = _parts[^1].Ink;
            _parts.RemoveAt(_parts.Count - 1);
        }

        float round = 2 * (width + height) * (form == ContourForm.Ellipse ? 0.785f : 1), half = shape.Stroke / 2;
        _parts.Add(new Part(x - half, y - half, x + width + half, y + height + half, shape.Fill is null ? round * stroke : Math.Max(area, 0.5f * width * height), round, shape.Stroke, (stroked ?? filled)!.Value, shape, null) { Rim = shape.Fill is null });
        if (filled is { } ground)
        {
            Paint(new DocumentBox(x, y, width, height), ground);
        }
    }

    private static bool IsAt(FoundShape a, FoundShape b, float near) =>
        Math.Abs(a.X - b.X) <= near && Math.Abs(a.Y - b.Y) <= near && Math.Abs(a.Right - b.Right) <= near && Math.Abs(a.Bottom - b.Bottom) <= near;

    private void Paint(DocumentBox box, ShapeColour colour)
    {
        if (box.Width * box.Height >= Ground * _width * _height)
        {
            _grounds.Add(new FilledArea(box.X, box.Y, box.Right, box.Bottom, colour));
        }
    }

    // A rectangle of one colour: the page's own ground when it covers it.
    private void Area(DocumentBox box, ShapeColour colour)
    {
        if (box.Width >= Whole * _width && box.Height >= Whole * _height || !(box.Width > 0) || !(box.Height > 0))
        {
            return;
        }

        _fills.Add(new FilledArea(box.X, box.Y, box.Right, box.Bottom, colour));
    }

    private void Image(DocumentImage image)
    {
        float shown = image.Alpha * Shown(image.Group);
        if (shown < Unseen || Clip(image.Clip) is not { } open)
        {
            return;
        }

        var box = Cut(open, image.Box);
        if (Math.Max(box.Width, box.Height) < 0.25f * _least || !(box.Width > 0) || !(box.Height > 0))
        {
            return;
        }

        // A thin picture is a line, one of a few pixels a colour.
        bool thin = Math.Min(box.Width, box.Height) <= _settings.LineMost * _width && Math.Max(box.Width, box.Height) >= 4 * Math.Min(box.Width, box.Height);
        if (thin || image.PixelWidth * (long)image.PixelHeight <= FewestPixels)
        {
            if (!IsOpen(image.Clip) || image.Stencil is null && !Pictures.IsWhole(image))
            {
                return;                                                          // letters painted through their own outlines, or through a mask of them
            }

            if ((image.Stencil is { } paint ? Of(paint) : ShapePictures.Small(image)) is { } colour && colour.Apart(Under(box.X + box.Width / 2, box.Y + box.Height / 2)) >= Unseen)
            {
                if (thin && box.Width >= box.Height)
                {
                    Line(box.X, box.Y + box.Height / 2, box.Right, box.Y + box.Height / 2, box.Height, colour, "solid", open);
                }
                else if (thin)
                {
                    Line(box.X + box.Width / 2, box.Y, box.X + box.Width / 2, box.Bottom, box.Width, colour, "solid", open);
                }
                else
                {
                    Area(box, colour);
                    Paint(box, colour);
                }
            }

            return;
        }

        float size = box.Width * box.Height / (_width * _height);
        var place = image.Placement;
        float turn = place.B == 0 && place.C == 0 ? 0 : MathF.Atan2(-place.B, place.A) * 180 / MathF.PI;
        if (size >= _settings.Watermark && (shown <= _settings.Pale || Pictures.IsPale(image, _settings.Pale)))
        {
            _pale.Add(Mark(image, box, shown) with { Turn = turn, Shows = "picture", Over = IsOver(image.Order) });
            return;
        }

        if (box.Width >= Whole * _width && box.Height >= Whole * _height)
        {
            return;                                                              // the page's own ground
        }

        _parts.Add(new Part(box.X, box.Y, box.Right, box.Bottom, 0, 0, 0, ShapeColour.White, new FoundShape(ShapeKinds.Picture, ShapeCertainty.Drawn, box.X, box.Y, box.Width, box.Height) { Turn = turn }, image) { Hand = box.Y >= _settings.Foot * _height && ShapeMarks.IsHand(Pictured(image, new MarkLook(box.X, box.Y, box.Width, box.Height) { Turn = turn })) });
    }

    // A picture that is a pale mark: as large as what shows of it, in the colour that has on white paper.
    private FoundShape Mark(DocumentImage image, DocumentBox box, float shown)
    {
        var mark = new FoundShape(ShapeKinds.Watermark, ShapeCertainty.Drawn, box.X, box.Y, box.Width, box.Height);
        if (Pictures.Shown(image) is not { } on)
        {
            return mark;
        }

        mark = mark with { Ink = on.Ink.Over(ShapeColour.White, Math.Clamp(shown, 0, 1)), Several = on.Several };
        if (image.Placement is not { A: > 0, B: 0, C: 0, D: > 0 } || !(on.Right > on.Left && on.Bottom > on.Top))
        {
            return mark;
        }

        var whole = image.Box;
        float x0 = Math.Max(box.X, whole.X + on.Left * whole.Width), y0 = Math.Max(box.Y, whole.Y + on.Top * whole.Height);
        float x1 = Math.Min(box.Right, whole.X + on.Right * whole.Width), y1 = Math.Min(box.Bottom, whole.Y + on.Bottom * whole.Height);
        return x1 > x0 && y1 > y0 ? mark with { X = x0, Y = y0, Width = x1 - x0, Height = y1 - y0 } : mark;
    }

    // Whether what is drawn at a place of the page's order lies over its text: after most of its runs.
    private bool IsOver(int order)
    {
        int before = 0, all = 0;
        foreach (var run in _page.Runs)
        {
            (before, all) = (before + (run.Order < order ? 1 : 0), all + 1);
        }

        return 2 * before > all;
    }

    // How large a run of text is set: its glyphs' height as they are drawn.
    internal static float SizeOf(DocumentTextRun run) => run.GlyphMatrix is { } map && MathF.Sqrt(map.C * map.C + map.D * map.D) is > 0 and var size ? size : run.FontSize;

    // How a run of text leans, in whole degrees counterclockwise.
    internal static int TurnOf(DocumentTextRun run) => run.GlyphMatrix is { } map ? (int)MathF.Round(MathF.Atan2(-map.B, map.A) * 180 / MathF.PI) : 0;

    // Words set across the page behind or over its text: turned, and large or said again and again, or large and pale.
    private void Marked()
    {
        var turned = new Dictionary<int, List<DocumentTextRun>>();
        float body = Body();
        foreach (var run in _page.Runs)
        {
            if (run.Box.IsEmpty || !DocumentPagePixels.IsPainted(run, _page) || !Shows(run.Box, run.Order))
            {
                continue;
            }

            int turn = TurnOf(run);
            float shown = Math.Clamp(run.Colour.Alpha * Shown(run.Group), 0, 1);
            var colour = Of(run.Colour).Over(ShapeColour.White, shown);
            float size = SizeOf(run);
            bool pale = shown <= _settings.Pale || colour.Darkness <= _settings.Pale;
            if (Math.Abs(turn) is > 10 and < 80 or > 100 and < 170 ? pale || size >= 2 * body : pale && size >= 3 * body && run.Box.Width >= 0.25f * _width)
            {
                (turned.TryGetValue(turn, out var runs) ? runs : turned[turn] = []).Add(run);
            }
        }

        foreach (var (turn, runs) in turned.OrderBy(t => t.Key))
        {
            float x0 = runs.Min(r => r.Box.X), y0 = runs.Min(r => r.Box.Y), x1 = runs.Max(r => r.Box.Right), y1 = runs.Max(r => r.Box.Bottom);
            if ((x1 - x0) * (y1 - y0) < _settings.Watermark * _width * _height)
            {
                continue;
            }

            // The same words in rows and columns: a tiling.
            var most = Words(runs, turn).GroupBy(w => w.Text, StringComparer.Ordinal).OrderByDescending(g => g.Count()).ThenBy(g => g.Key, StringComparer.Ordinal).First().ToList();
            bool tiles = most.Count >= 4;
            var ink = runs[0].Colour;
            var shown = Of(ink).Over(ShapeColour.White, Math.Clamp(ink.Alpha * Shown(runs[0].Group), 0, 1));
            if (Paper is { Darkness: < 0.5f } paper && ink.Alpha * Shown(runs[0].Group) > 0.99f)
            {
                // An opaque pale colour is the paper's with some ink on it: that ink on white paper.
                shown = new ShapeColour(Math.Min(1, shown.Red / paper.Red), Math.Min(1, shown.Green / paper.Green), Math.Min(1, shown.Blue / paper.Blue));
            }

            _pale.Add(new FoundShape(ShapeKinds.Watermark, ShapeCertainty.Drawn, x0, y0, x1 - x0, y1 - y0)
            {
                Turn = turn, Shows = "words", Over = IsOver(runs[runs.Count / 2].Order), Ink = shown,
                Columns = tiles ? Places(most.ConvertAll(w => (w.X - x0) / (x1 - x0))) : null, Rows = tiles ? Places(most.ConvertAll(w => (w.Y - y0) / (y1 - y0))) : null,
            });
        }
    }

    // The words of runs that lean one way, each with its middle: runs that follow one another closely on one line are one (turned
    // text is often written a letter at a time).
    private static List<(string Text, float X, float Y)> Words(List<DocumentTextRun> runs, int turn)
    {
        double angle = turn * Math.PI / 180;
        float cos = (float)PortableMath.Cos(angle), sin = (float)PortableMath.Sin(angle);
        // Along the line, and across it (counterclockwise as seen, y down); how far a run reaches along it follows from its box.
        var placed = runs.ConvertAll(r =>
        {
            float x = r.Box.X + r.Box.Width / 2, y = r.Box.Y + r.Box.Height / 2, size = SizeOf(r);
            float reach = Math.Max(0.1f * size, Math.Abs(cos) >= Math.Abs(sin) ? (r.Box.Width - size * Math.Abs(sin)) / (2 * Math.Abs(cos)) : (r.Box.Height - size * Math.Abs(cos)) / (2 * Math.Abs(sin)));
            return (Run: r, Along: x * cos - y * sin, Across: x * sin + y * cos, X: x, Y: y, Size: size, Reach: reach);
        });
        var words = new List<(string, float, float)>();
        var used = new bool[placed.Count];
        int[] order = [.. Enumerable.Range(0, placed.Count).OrderBy(i => placed[i].Along).ThenBy(i => i)];
        for (int s = 0; s < order.Length; s++)
        {
            if (used[order[s]])
            {
                continue;
            }

            var first = placed[order[s]];
            var last = first;
            var text = new System.Text.StringBuilder(first.Run.Text);
            used[order[s]] = true;
            for (int k = s + 1; k < order.Length && placed[order[k]].Along - last.Along <= last.Reach + 2 * last.Size + 0.1f * last.Size; k++)
            {
                var next = placed[order[k]];
                if (!used[order[k]] && Math.Abs(next.Across - last.Across) <= 0.35f * last.Size && next.Along - next.Reach - last.Along - last.Reach <= 0.6f * last.Size)
                {
                    used[order[k]] = true;
                    text.Append(next.Run.Text);
                    last = next;
                }
            }

            words.Add((text.ToString(), (first.X + last.X) / 2, (first.Y + last.Y) / 2));
        }

        return words;
    }

    // The different places of a tiling, with an end after the last: as many spaces as tiles.
    private static float[] Places(List<float> places)
    {
        places.Sort();
        var apart = new List<float>();
        foreach (float place in places)
        {
            if (apart.Count == 0 || place - apart[^1] > 0.02f)
            {
                apart.Add(place);
            }
        }

        apart.Add(1);
        return [.. apart];
    }

    // The size most of the page's characters are set at.
    private float Body()
    {
        var sizes = new Dictionary<float, int>();
        foreach (var run in _page.Runs)
        {
            float size = MathF.Round(SizeOf(run));
            sizes[size] = sizes.GetValueOrDefault(size) + (run.Hidden ? 0 : run.Text.Length);
        }

        return sizes.Count == 0 ? 10 : sizes.OrderByDescending(s => s.Value).ThenBy(s => s.Key).First().Key;
    }

    // What an annotation shows is read as the page's own drawing is, a stamp's too: under that name documents hold whatever was
    // put on the page later, a picture, a line of text, a letterhead.
    private void Annotation(DocumentAnnotation annotation, DocumentPage look)
    {
        var drawn = new ShapeDrawn(look, _width, _height, _settings) { _letters = _words.Count >= FewestWords ? Body() : 0, _black = _black };
        drawn.Read();
        _found.AddRange(drawn.Shapes());
    }

    private List<FoundShape> Shapes()
    {
        Codes();
        Drawings();
        _lines.Build(_fills, _words, _found);
        _found.AddRange(Watermarks());
        ShapeMarks.Clear(_found);
        return _found;
    }

    // Watermarks laid on one another at one place are one.
    private List<FoundShape> Watermarks()
    {
        var marks = new List<FoundShape>();
        foreach (var mark in _pale)
        {
            int at = marks.FindIndex(m => m.Shared(mark) > 0.8f);
            if (at < 0)
            {
                marks.Add(mark);
            }
            else if (mark.Width * mark.Height > marks[at].Width * marks[at].Height)
            {
                marks[at] = mark;
            }
        }

        return marks;
    }

    // The parts that lie at one another, put together: one alone is the shape it is, several are a drawing whose kind is told
    // by its look and place.
    private void Drawings()
    {
        if (_parts.Count == 0)
        {
            return;
        }

        // From the top down: a part meets only those that reach down to it.
        float beside = Beside * _width;
        _parts.Sort((a, b) => (a.Y, a.X, a.Bottom, a.Right).CompareTo((b.Y, b.X, b.Bottom, b.Right)));
        var set = new int[_parts.Count];
        var open = new List<int>();
        for (int i = 0; i < set.Length; i++)
        {
            set[i] = i;
            var part = _parts[i];
            open.RemoveAll(k => _parts[k].Bottom < part.Y - beside);
            foreach (int k in open)
            {
                var other = _parts[k];
                if (other.X <= part.Right + beside && other.Right >= part.X - beside && Together(other, part))
                {
                    int a = Root(set, i), b = Root(set, k);
                    set[Math.Max(a, b)] = Math.Min(a, b);
                }
            }

            open.Add(i);
        }

        var drawings = Enumerable.Range(0, set.Length).GroupBy(i => Root(set, i)).Select(g => g.Select(i => _parts[i]).ToList()).ToList();
        float letters = Letters(drawings);
        foreach (var drawing in drawings)
        {
            // Letters drawn as outlines, or each as a small picture.
            if (!drawing.TrueForAll(p => p.Stroke == 0 && (p.Image is null || drawing.Count > 1)) || drawing.Max(p => p.Bottom) - drawing.Min(p => p.Y) > OutlineLetters * letters)
            {
                Drawing(drawing);
            }
        }
    }

    // How tall the page's letters are: as its text says, or, on a page whose words are drawn as outlines, the middle height
    // of its small drawings.
    private float Letters(List<List<Part>> drawings)
    {
        if (_words.Count >= FewestWords)
        {
            return Body();
        }

        if (_letters > 0)
        {
            return _letters;
        }

        var heights = drawings.ConvertAll(d => d.Max(p => p.Bottom) - d.Min(p => p.Y));
        heights.RemoveAll(h => h > 0.05f * _width);
        heights.Sort();
        return heights.Count >= FewestWords ? heights[heights.Count / 2] : 0;
    }

    // Whether two parts that lie at one another are of one drawing: not a large frame and what stands in it.
    private bool Together(in Part a, in Part b)
    {
        float most = _settings.MarkMost * _width;
        // A picture of a hand's writing is one, whatever lies beside it.
        return !(a.Hand && a.Image is not null || b.Hand && b.Image is not null) && !(IsFrame(a) || IsFrame(b)) && (a.Hand == b.Hand || Math.Min(a.Y, b.Y) < _settings.Foot * _height);

        bool IsFrame(in Part part) => part.Shape is { Kind: not ShapeKinds.Picture } && (part.Width > most || part.Height > most);
    }

    private void Drawing(List<Part> parts)
    {
        float x0 = parts.Min(p => p.X), y0 = parts.Min(p => p.Y), x1 = parts.Max(p => p.Right), y1 = parts.Max(p => p.Bottom), width = x1 - x0, height = y1 - y0;
        if (Math.Max(width, height) < _least)
        {
            return;
        }

        bool words = Within(x0, y0, x1, y1, out bool overText, out bool inText, out int leans);
        if (parts.Count == 1 && parts[0].Shape is { Kind: not ShapeKinds.Picture } own)
        {
            string? likely = own.Filled == "no" ? ShapeMarks.Alone(own, words, leans, overText, _black && own.Ink is { } line && ShapeMarks.IsInked(line), _width, _height, _settings) : null;
            _found.Add(likely is null ? own : own with { Kind = likely, Certainty = ShapeCertainty.Likely, Corner = 0, Sides = null, Turn = own.Turn != 0 ? own.Turn : leans });
            return;
        }

        // Letters drawn as outlines: small parts in a row, none taller than a line of text.
        if (parts.Count > 2 && height < 0.03f * _width && width > 4 * height && parts.TrueForAll(p => p.Image is null))
        {
            return;
        }

        float ink = Math.Min(parts.Sum(p => p.Ink), width * height);
        var mix = new ShapeInkMix();
        foreach (var part in parts)
        {
            mix.Add(part.Colour, Math.Max(1e-3f, part.Ink));
        }

        var longest = parts.MaxBy(p => p.Length);
        var rim = parts.MaxBy(p => p.Width * p.Height);
        // A filled outline's strokes: its area over half the way round it.
        float stroke = longest.Stroke > 0 ? longest.Stroke : 2 * longest.Ink / Math.Max(1e-3f, longest.Length), way = longest.Stroke > 0 ? longest.Length : longest.Length / 2;
        var look = new MarkLook(x0, y0, width, height)
        {
            Density = ink / (width * height), Stroke = stroke, Reach = way / Math.Max(width, height), Ink = mix.Colour, OneHue = mix.OneHue, Pieces = parts.Count, Tallest = parts.Max(p => p.Height) / Math.Max(1e-3f, height),
            Rim = rim.Rim && rim.Width >= 0.85f * width && rim.Height >= 0.85f * height && (parts.Count > 1 || words),
            Turn = rim.Shape is { Turn: not 0 } leaning ? leaning.Turn : leans, OverText = overText, InText = inText,
        };
        // A picture with something laid on it (a frame, a line) is that picture.
        var whole = parts.Find(p => p.Image is not null && p.Width >= 0.85f * width && p.Height >= 0.85f * height);
        if (whole.Image is { } image)
        {
            look = Pictured(image, look);
            if (Math.Max(look.Width, look.Height) < _least)
            {
                return;                                                          // a clear picture, or a speck on one
            }

            (x0, y0, width, height) = (look.X, look.Y, look.Width, look.Height);
        }

        string kind = ShapeMarks.Kind(look, _width, _height, _settings);
        bool lineOnly = parts.Count == 1 && parts[0].Image is null && kind == ShapeKinds.Picture;
        var shape = new FoundShape(lineOnly && longest.Stroke > 0 ? ShapeKinds.Curve : kind, kind == ShapeKinds.Picture ? ShapeCertainty.Drawn : ShapeCertainty.Likely, x0, y0, width, height)
        {
            Turn = look.Turn, Stroke = parts[0].Image is null || kind == ShapeKinds.Signature ? stroke : 0, Ink = look.Ink.Apart(ShapeColour.White) < Unseen ? null : look.Ink,
            Line = parts[0].Image is null && longest.Stroke > 0 ? "solid" : "none",
        };
        if (kind is ShapeKinds.Picture or ShapeKinds.Emblem && !lineOnly)
        {
            shape = shape with { Tones = whole.Image is { } shown ? Pictures.Tones(shown) : Tones(parts, look.Density) };
            shape = shape.Tones is { IsCode: true } ? shape with { Kind = ShapeKinds.Picture, Certainty = ShapeCertainty.Drawn, Shows = "code" } : shape;
        }

        _found.Add(shape);
    }

    // The two main colours of a drawing of several parts: that of most of its ink, and the next one apart from it.
    private static ShapeTones Tones(List<Part> parts, float cover)
    {
        var kinds = new List<(ShapeColour Colour, float Ink)>();
        foreach (var part in parts.Where(p => p.Image is null))
        {
            int at = kinds.FindIndex(k => k.Colour.Apart(part.Colour) < 0.2f);
            if (at < 0)
            {
                kinds.Add((part.Colour, part.Ink));
            }
            else
            {
                kinds[at] = (kinds[at].Colour, kinds[at].Ink + part.Ink);
            }
        }

        kinds.RemoveAll(k => k.Colour.Apart(ShapeColour.White) < Unseen);
        kinds.Sort((a, b) => b.Ink.CompareTo(a.Ink));
        return kinds.Count == 0 ? new ShapeTones(new ShapeColour(0, 0, 0), null, cover, false) : new ShapeTones(kinds[0].Colour, kinds.Count > 1 && kinds[1].Ink >= 0.1f * kinds[0].Ink ? kinds[1].Colour : null, cover, false);
    }

    // What is known of the document's pictures; each is looked at once, however many pages show it.
    private ShapePictures Pictures => _pictures ??= ShapePictures.Of(_measured?.Document);

    // The look of a picture, its place and size those of what is on it: a mark is often stored with a clear margin. As it is
    // for one too large to be a mark, or that cannot be read.
    private MarkLook Pictured(DocumentImage image, in MarkLook look)
    {
        if (image.PixelWidth * (long)image.PixelHeight > MostLooked || look.Turn != 0 || Pictures.Look(image) is not { } seen)
        {
            return look with { Density = 1 };
        }

        // Seen in a box whose longer side is 1, whole; the page may show a part of it, cut off by a clip.
        float longer = Math.Max(image.PixelWidth, image.PixelHeight), wide = image.PixelWidth / longer, high = image.PixelHeight / longer;
        var box = image.Box;
        float x0 = Math.Max(look.X, box.X + seen.X / wide * box.Width), x1 = Math.Min(look.X + look.Width, box.X + (seen.X + seen.Width) / wide * box.Width);
        float y0 = Math.Max(look.Y, box.Y + seen.Y / high * box.Height), y1 = Math.Min(look.Y + look.Height, box.Y + (seen.Y + seen.Height) / high * box.Height);
        return seen with { X = x0, Y = y0, Width = Math.Max(0, x1 - x0), Height = Math.Max(0, y1 - y0), Stroke = seen.Stroke * Math.Max(box.Width, box.Height), OverText = look.OverText, InText = look.InText };
    }

    // Whether words stand in a box; whether they run on past it on its left and its right (it lies over them), and whether it
    // is no taller than the line it stands in.
    private bool Within(float x0, float y0, float x1, float y1, out bool over, out bool inLine, out int turn)
    {
        bool inside = false;
        (over, inLine, turn) = (false, false, 0);
        foreach (var (box, leans) in _texts)
        {
            float x = box.X + box.Width / 2, y = box.Y + box.Height / 2;
            if (x > x0 && x < x1 && y > y0 && y < y1 && box.Width < 1.2f * (x1 - x0))
            {
                inside = true;
                turn = Math.Abs(leans) is > 1 and < 45 ? leans : turn;
            }
        }

        foreach (var word in _words)
        {
            float middle = word.Baseline - 0.3f * word.Size;
            if (middle < y0 || middle > y1)
            {
                continue;
            }

            float shared = Math.Min(word.X1, x1) - Math.Max(word.X0, x0);
            float past = Math.Max(word.Size, 0.3f * (x1 - x0));
            over |= shared > 0.15f * (x1 - x0) && (word.X0 < x0 - past || word.X1 > x1 + past);
            inLine |= y1 - y0 < 1.6f * word.Size && (word.X1 < x0 + 0.3f * word.Size && x0 - word.X1 < 2 * word.Size || word.X0 > x1 - 0.3f * word.Size && word.X0 - x1 < 2 * word.Size);
        }

        return inside;
    }

    private static int Root(int[] set, int k)
    {
        while (set[k] != k)
        {
            set[k] = set[set[k]];
            k = set[k];
        }

        return k;
    }
}
