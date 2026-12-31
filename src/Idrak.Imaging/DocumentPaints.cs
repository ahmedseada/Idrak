// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// A shading's colours on the surface (ISO 32000-2, 8.7.4.5): an axial or radial one through a table of its colour along t
/// (<see cref="DocumentDrawOptions.ShadingSteps"/> steps, 1,024 unless set, read between them), extended past its ends when
/// asked; a function-based one asked at each pixel's centre within its rectangle; a mesh's triangles filled at each pixel
/// centre they hold, their corners' colours blended. Outside its extent: nothing, or its background when it is a path's paint.
/// </summary>
internal sealed class ShadingPaint
{
    private readonly int _steps;                 // the table's steps (at least 2)
    private readonly double _last;               // the last step, steps - 1, by which t finds its place in the table
    private readonly DocumentShading _shading;
    private readonly Affine _toShading;          // surface pixels to the shading's space
    private readonly float _alpha;
    private readonly (float R, float G, float B)? _background;
    private readonly float[]? _table;            // axial and radial: red, green, blue at each step of t
    private readonly float[]? _triangles;        // a mesh: x, y (pixels), r, g, b a corner
    private readonly float _x0, _y0, _x1, _y1, _r0, _r1;

    private ShadingPaint(DocumentShading shading, Affine toPixels, float alpha, bool background, int steps)
    {
        (_steps, _last) = (steps, steps - 1);
        _shading = shading;
        _alpha = alpha;
        _toShading = toPixels.Invertible ? toPixels.Inverse() : new Affine(0, 0, 0, 0, float.NaN, float.NaN);
        _background = background ? shading.Background?.Light : null;
        var c = shading.Coords.Span;
        switch (shading.Kind)
        {
            case DocumentShadingKind.Axial when c.Length >= 4:
                (_x0, _y0, _x1, _y1) = (c[0], c[1], c[2], c[3]);
                _table = Table(shading, steps);
                break;
            case DocumentShadingKind.Radial when c.Length >= 6:
                (_x0, _y0, _r0, _x1, _y1, _r1) = (c[0], c[1], c[2], c[3], c[4], c[5]);
                _table = Table(shading, steps);
                break;
            case DocumentShadingKind.Function when c.Length >= 4:
                (_x0, _x1, _y0, _y1) = (c[0], c[1], c[2], c[3]);
                break;
            case DocumentShadingKind.Mesh:
                _triangles = shading.Triangles.ToArray();
                break;
        }
    }

    /// <summary>
    /// <paramref name="shading"/> on a surface placed by <paramref name="map"/> (page points to pixels), at
    /// <paramref name="alpha"/>; its background used when <paramref name="background"/>; an axial or radial one through a
    /// table of <paramref name="steps"/> steps (at least 2).
    /// </summary>
    public static ShadingPaint Of(DocumentShading shading, Affine map, float alpha, bool background, int steps)
    {
        var paint = new ShadingPaint(shading, Affine.Of(shading.Matrix).Then(map), alpha, background, steps);
        if (paint._triangles is { } t)
        {
            // A mesh's corners are on the page: into the surface's pixels.
            for (int i = 0; i + 4 < t.Length; i += 5)
            {
                var (x, y) = map.Apply(t[i], t[i + 1]);
                (t[i], t[i + 1]) = ((float)x, (float)y);
            }
        }

        return paint;
    }

    /// <summary>The pixels it can paint: a mesh's triangles' box, else the whole surface.</summary>
    public (int Left, int Top, int Right, int Bottom) Bounds(int width, int height)
    {
        if (_triangles is not { } t)
        {
            return (0, 0, width, height);
        }

        float minX = float.PositiveInfinity, minY = float.PositiveInfinity, maxX = float.NegativeInfinity, maxY = float.NegativeInfinity;
        for (int i = 0; i + 4 < t.Length; i += 5)
        {
            (minX, maxX, minY, maxY) = (MathF.Min(minX, t[i]), MathF.Max(maxX, t[i]), MathF.Min(minY, t[i + 1]), MathF.Max(maxY, t[i + 1]));
        }

        return float.IsFinite(minX) ? ((int)MathF.Floor(minX), (int)MathF.Floor(minY), (int)MathF.Ceiling(maxX) + 1, (int)MathF.Ceiling(maxY) + 1) : (0, 0, 0, 0);
    }

    public void Colours(SceneWork work, int x0, int x1, int y0, int y1)
    {
        int w = work.Width;
        var colour = work.Colour;
        if (_triangles is { } triangles)
        {
            for (int y = y0; y < y1; y++)
            {
                int row = (y - work.Top) * w;
                for (int x = x0; x < x1; x++)
                {
                    Outside(colour, 4 * (row + x));
                }
            }

            Mesh(work, triangles, x0, x1, y0, y1);
            return;
        }

        for (int y = y0; y < y1; y++)
        {
            int row = (y - work.Top) * w;
            double py = y + 0.5;
            for (int x = x0; x < x1; x++)
            {
                int k = 4 * (row + x);
                if (work.Coverage[row + x] <= 0f)
                {
                    continue;
                }

                var (sx, sy) = _toShading.Apply(x + 0.5, py);
                if (!Colour(sx, sy, colour, k))
                {
                    Outside(colour, k);
                }
            }
        }
    }

    // The colour at (sx, sy) of the shading's space into colour[k..]; false outside its extent.
    private bool Colour(double sx, double sy, float[] colour, int k)
    {
        switch (_shading.Kind)
        {
            case DocumentShadingKind.Axial when _table is not null:
            {
                double dx = _x1 - _x0, dy = _y1 - _y0, length = dx * dx + dy * dy;
                double s = length > 0 ? ((sx - _x0) * dx + (sy - _y0) * dy) / length : 0;
                if (!Extended(ref s))
                {
                    return false;
                }

                Lookup(s, colour, k);
                return true;
            }

            case DocumentShadingKind.Radial when _table is not null:
            {
                if (!Radial(sx, sy, out double s))
                {
                    return false;
                }

                Lookup(s, colour, k);
                return true;
            }

            case DocumentShadingKind.Function when _shading.Colour is { } f:
            {
                if (!(sx >= Math.Min(_x0, _x1) && sx <= Math.Max(_x0, _x1) && sy >= Math.Min(_y0, _y1) && sy <= Math.Max(_y0, _y1)))
                {
                    return false;
                }

                var c = f((float)sx, (float)sy);
                var light = c.Light;
                (colour[k], colour[k + 1], colour[k + 2], colour[k + 3]) = (light.Red, light.Green, light.Blue, _alpha * c.Alpha);
                return true;
            }

            default:
                return false;
        }
    }

    // s within [0, 1], or past an end that is extended (then held at that end); false otherwise.
    private bool Extended(ref double s)
    {
        if (s < 0)
        {
            if (!_shading.ExtendStart)
            {
                return false;
            }

            s = 0;
        }
        else if (s > 1)
        {
            if (!_shading.ExtendEnd)
            {
                return false;
            }

            s = 1;
        }

        return double.IsFinite(s);
    }

    // The largest s whose circle passes through the point with a radius not below 0, within [0, 1] or an extended end
    // (8.7.4.5.4).
    private bool Radial(double px, double py, out double s)
    {
        double cdx = _x1 - _x0, cdy = _y1 - _y0, dr = _r1 - _r0, pdx = px - _x0, pdy = py - _y0;
        double a = cdx * cdx + cdy * cdy - dr * dr, b = pdx * cdx + pdy * cdy + _r0 * dr, c = pdx * pdx + pdy * pdy - _r0 * _r0;
        Span<double> candidates = stackalloc double[2];
        int n = 0;
        if (Math.Abs(a) < 1e-9)
        {
            if (Math.Abs(b) > 1e-12)
            {
                candidates[n++] = c / (2 * b);
            }
        }
        else
        {
            double disc = b * b - a * c;
            if (disc >= 0)
            {
                double root = Math.Sqrt(disc);
                double s1 = (b + root) / a, s2 = (b - root) / a;
                candidates[n++] = Math.Max(s1, s2);
                candidates[n++] = Math.Min(s1, s2);
            }
        }

        for (int i = 0; i < n; i++)
        {
            double t = candidates[i];
            if (_r0 + t * dr < 0)
            {
                continue;
            }

            if ((t >= 0 && t <= 1) || (t < 0 && _shading.ExtendStart) || (t > 1 && _shading.ExtendEnd))
            {
                s = Math.Clamp(t, 0, 1);
                return true;
            }
        }

        s = 0;
        return false;
    }

    private void Lookup(double s, float[] colour, int k)
    {
        var table = _table!;
        double at = s * _last;
        int i = Math.Clamp((int)at, 0, _steps - 2);
        float f = (float)(at - i);
        int a = 3 * i, b = a + 3;
        colour[k] = table[a] + (table[b] - table[a]) * f;
        colour[k + 1] = table[a + 1] + (table[b + 1] - table[a + 1]) * f;
        colour[k + 2] = table[a + 2] + (table[b + 2] - table[a + 2]) * f;
        colour[k + 3] = _alpha;
    }

    private void Outside(float[] colour, int k)
    {
        if (_background is { } b)
        {
            (colour[k], colour[k + 1], colour[k + 2], colour[k + 3]) = (b.R, b.G, b.B, _alpha);
        }
        else
        {
            colour[k + 3] = 0f;
        }
    }

    // An axial or radial shading's colour at each of the table's steps of t, from its domain's start to its end.
    private static float[] Table(DocumentShading shading, int steps)
    {
        var table = new float[3 * steps];
        var f = shading.Colour!;
        for (int i = 0; i < steps; i++)
        {
            float t = shading.DomainStart + (shading.DomainEnd - shading.DomainStart) * i / (steps - 1);
            var c = f(t, 0f).Light;
            (table[3 * i], table[3 * i + 1], table[3 * i + 2]) = (c.Red, c.Green, c.Blue);
        }

        return table;
    }

    // Each triangle's pixels (their centres inside it, edges included), coloured by their corners blended.
    private void Mesh(SceneWork work, float[] t, int x0, int x1, int y0, int y1)
    {
        int w = work.Width;
        var colour = work.Colour;
        for (int i = 0; i + 14 < t.Length; i += 15)
        {
            float ax = t[i], ay = t[i + 1], bx = t[i + 5], by = t[i + 6], cx = t[i + 10], cy = t[i + 11];
            float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            if (!(MathF.Abs(area) > 1e-9f))
            {
                continue;
            }

            int left = Math.Max(x0, (int)MathF.Floor(MathF.Min(ax, MathF.Min(bx, cx)))), right = Math.Min(x1, (int)MathF.Ceiling(MathF.Max(ax, MathF.Max(bx, cx))) + 1);
            int top = Math.Max(y0, (int)MathF.Floor(MathF.Min(ay, MathF.Min(by, cy)))), bottom = Math.Min(y1, (int)MathF.Ceiling(MathF.Max(ay, MathF.Max(by, cy))) + 1);
            float inv = 1f / area;
            for (int y = top; y < bottom; y++)
            {
                float py = y + 0.5f;
                int row = (y - work.Top) * w;
                for (int x = left; x < right; x++)
                {
                    float px = x + 0.5f;
                    float wa = ((bx - px) * (cy - py) - (by - py) * (cx - px)) * inv;
                    float wb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) * inv;
                    float wc = 1f - wa - wb;
                    if (wa < -1e-5f || wb < -1e-5f || wc < -1e-5f)
                    {
                        continue;
                    }

                    int k = 4 * (row + x);
                    colour[k] = wa * t[i + 2] + wb * t[i + 7] + wc * t[i + 12];
                    colour[k + 1] = wa * t[i + 3] + wb * t[i + 8] + wc * t[i + 13];
                    colour[k + 2] = wa * t[i + 4] + wb * t[i + 9] + wc * t[i + 14];
                    colour[k + 3] = _alpha;
                }
            }
        }
    }
}

/// <summary>
/// A tiling's colours. An upright tiling (its matrix neither turned nor slanted) whose cell is its steps from the pattern's
/// origin (its box from 0, 0 one step by the other: cells that meet) and covers no more than the largest tile's pixels
/// (<see cref="DocumentDrawOptions.MaxTilePixels"/>) is snapped to whole pixels as readers draw such tilings, so its cells
/// meet with no seam: its cell drawn once into a tile of the cell's size on the surface rounded up, the tiles repeated
/// every that many pixels from where the pattern's origin falls, rounded. A cell whose box is not its steps (cells with
/// room between them, or reaching past their steps by up to one) is drawn once in the surface's own frame, clipped to its
/// box (<see cref="DocumentPattern.Bounds"/>, a cell's /BBox: ISO 32000-2, 8.7.3.1), the rectangle around its box
/// stretched to whole pixels, and placed at each cell's place on the surface rounded to whole pixels (as readers draw such
/// tilings: crisp, and no cell drifts), cells that overlap composed in turn, across then up. Any other tiling is drawn into a tile at the surface's resolution, made smaller to
/// hold no more than the largest tile's pixels (the cells around it too when the cell reaches past its steps, each
/// clipped to its box), each surface pixel's centre taken back into the pattern's space, wrapped by the steps and read
/// from the tile.
/// </summary>
internal sealed class TilePaint
{
    private readonly DocumentPattern _pattern;
    private readonly Affine _toPattern;
    private readonly float _alpha;
    private readonly bool _upright;
    private readonly int _startX, _startY;      // an upright tiling: where one tile starts on the surface
    private readonly bool _placed;              // a cell drawn once on the surface's frame, placed at each cell, rounded
    private readonly Affine _linear, _back;     // placed: the pattern space to the surface (its linear part), and back
    private readonly double _left, _top;        // placed: cell 0, 0's box on the surface, its left and top
    private readonly Lazy<(float[] Pixels, int Width, int Height, float Scale)?> _tile;

    /// <summary><paramref name="pattern"/> on a surface placed by <paramref name="map"/>, at <paramref name="alpha"/>; its tile holds at most <paramref name="maxTilePixels"/> pixels.</summary>
    public TilePaint(DocumentPattern pattern, Affine map, float alpha, DrawContext context, int maxTilePixels)
    {
        _pattern = pattern;
        _alpha = alpha;
        var toPixels = Affine.Of(pattern.Matrix).Then(map);
        _toPattern = toPixels.Invertible ? toPixels.Inverse() : new Affine(0, 0, 0, 0, double.NaN, double.NaN);
        double xs = Math.Abs(pattern.XStep), ys = Math.Abs(pattern.YStep);
        var box = pattern.Bounds;
        bool steps = Math.Abs(box.X) < 1e-3 && Math.Abs(box.Y) < 1e-3 && Math.Abs(box.Width - xs) < 1e-3 && Math.Abs(box.Height - ys) < 1e-3;
        _upright = steps && Math.Abs(toPixels.B) < 1e-9 && Math.Abs(toPixels.C) < 1e-9 && toPixels.Invertible && Math.Abs(toPixels.A * xs) * Math.Abs(toPixels.D * ys) <= maxTilePixels;
        if (_upright)
        {
            // The cell (one step by the other from the bounds' corner) on the surface, its size rounded up.
            var (ax, ay) = toPixels.Apply(pattern.Bounds.X, pattern.Bounds.Y);
            var (bx, by) = toPixels.Apply(pattern.Bounds.X + xs, pattern.Bounds.Y + ys);
            double left = Math.Min(ax, bx), top = Math.Min(ay, by);
            int width = Math.Max(1, (int)Math.Ceiling(Math.Abs(bx - ax) - 1e-9)), height = Math.Max(1, (int)Math.Ceiling(Math.Abs(by - ay) - 1e-9));
            _startX = (int)Math.Floor(Math.Round(toPixels.E) + (left - toPixels.E));
            _startY = (int)Math.Floor(Math.Round(toPixels.F) + (top - toPixels.F));
            var cellMap = toPixels.Then(new Affine(1, 0, 0, 1, -left, -top));
            _tile = new Lazy<(float[], int, int, float)?>(() => DrawUpright(pattern, cellMap, width, height, context), LazyThreadSafetyMode.ExecutionAndPublication);
            return;
        }

        if (!steps && toPixels.Invertible && box.Width <= 2 * xs + 1e-3 && box.Height <= 2 * ys + 1e-3)
        {
            // The box on the surface (cell 0, 0): the rectangle around it, the cell drawn once into it when it fits.
            double left = double.PositiveInfinity, top = double.PositiveInfinity, right = double.NegativeInfinity, bottom = double.NegativeInfinity;
            foreach (var (u, v) in (ReadOnlySpan<(double, double)>)[(box.X, box.Y), (box.X + box.Width, box.Y), (box.X + box.Width, box.Y + box.Height), (box.X, box.Y + box.Height)])
            {
                var (x, y) = toPixels.Apply(u, v);
                (left, top, right, bottom) = (Math.Min(left, x), Math.Min(top, y), Math.Max(right, x), Math.Max(bottom, y));
            }

            double cells = Math.Ceiling(right - left) * Math.Ceiling(bottom - top);
            if (double.IsFinite(cells) && cells <= maxTilePixels)
            {
                int width = Math.Max(1, (int)Math.Ceiling(right - left)), height = Math.Max(1, (int)Math.Ceiling(bottom - top));
                (_placed, _left, _top) = (true, left, top);
                _linear = new Affine(toPixels.A, toPixels.B, toPixels.C, toPixels.D, 0, 0);
                _back = _linear.Inverse();
                // The rectangle around the box stretched onto the whole pixels that hold it, so the box's edges fall on
                // pixels' edges (by less than a pixel).
                double stretchX = right - left > 0 ? width / (right - left) : 1, stretchY = bottom - top > 0 ? height / (bottom - top) : 1;
                var cellMap = toPixels.Then(new Affine(1, 0, 0, 1, -left, -top)).Then(new Affine(stretchX, 0, 0, stretchY, 0, 0));
                _tile = new Lazy<(float[], int, int, float)?>(() => DrawPlaced(pattern, cellMap, width, height, context), LazyThreadSafetyMode.ExecutionAndPublication);
                return;
            }
        }

        double scale = toPixels.Scale;
        _tile = new Lazy<(float[], int, int, float)?>(() => Draw(pattern, scale, context, maxTilePixels), LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public void Colours(SceneWork work, int x0, int x1, int y0, int y1)
    {
        int w = work.Width;
        var colour = work.Colour;
        var tile = _tile.Value;
        float xs = MathF.Abs(_pattern.XStep), ys = MathF.Abs(_pattern.YStep), bx = _pattern.Bounds.X, by = _pattern.Bounds.Y;
        for (int y = y0; y < y1; y++)
        {
            int row = (y - work.Top) * w;
            for (int x = x0; x < x1; x++)
            {
                int k = 4 * (row + x);
                if (tile is not { } t || work.Coverage[row + x] <= 0f)
                {
                    colour[k + 3] = 0f;
                    continue;
                }

                if (_placed)
                {
                    Placed(t, x, y, colour, k);
                    continue;
                }

                int tx, ty;
                if (_upright)
                {
                    tx = ((x - _startX) % t.Width + t.Width) % t.Width;
                    ty = ((y - _startY) % t.Height + t.Height) % t.Height;
                }
                else
                {
                    var (u, v) = _toPattern.Apply(x + 0.5, y + 0.5);
                    if (!double.IsFinite(u) || !double.IsFinite(v))
                    {
                        colour[k + 3] = 0f;
                        continue;
                    }

                    double a = (u - bx) % xs, b = (v - by) % ys;
                    a = a < 0 ? a + xs : a;
                    b = b < 0 ? b + ys : b;
                    tx = Math.Clamp((int)(a * t.Scale), 0, t.Width - 1);
                    ty = Math.Clamp((int)((ys - b) * t.Scale), 0, t.Height - 1);
                }

                int p = 4 * (ty * t.Width + tx);
                float alpha = t.Pixels[p + 3];
                if (alpha <= 0f)
                {
                    colour[k + 3] = 0f;
                    continue;
                }

                (colour[k], colour[k + 1], colour[k + 2], colour[k + 3]) = (t.Pixels[p] / alpha, t.Pixels[p + 1] / alpha, t.Pixels[p + 2] / alpha, alpha * _alpha);
            }
        }
    }

    // A surface pixel's colour from every cell whose drawing, placed at the cell's place on the surface rounded to whole
    // pixels (cell 0, 0's box at its left and top, the others moved by the steps), holds it: the cells in turn, across
    // then up, each over those before (straight colours and opacity into colour[k..]).
    private void Placed((float[] Pixels, int Width, int Height, float Scale) t, int x, int y, float[] colour, int k)
    {
        double xs = Math.Abs(_pattern.XStep), ys = Math.Abs(_pattern.YStep);
        // The cells whose drawing can hold the pixel: their move on the surface within a drawing's size of it (a pixel
        // more each way for the rounding), taken back into the pattern's space and counted in steps.
        double qx = x - _left, qy = y - _top, i0 = double.PositiveInfinity, i1 = double.NegativeInfinity, j0 = double.PositiveInfinity, j1 = double.NegativeInfinity;
        foreach (var (cx, cy) in (ReadOnlySpan<(double, double)>)[(qx - t.Width - 1, qy - t.Height - 1), (qx + 1, qy - t.Height - 1), (qx + 1, qy + 1), (qx - t.Width - 1, qy + 1)])
        {
            var (u, v) = _back.Apply(cx, cy);
            (i0, i1, j0, j1) = (Math.Min(i0, u / xs), Math.Max(i1, u / xs), Math.Min(j0, v / ys), Math.Max(j1, v / ys));
        }

        float r = 0f, g = 0f, b = 0f, a = 0f;
        if (double.IsFinite(i0 + i1 + j0 + j1))
        {
            for (int i = (int)Math.Floor(i0); i <= (int)Math.Ceiling(i1); i++)
            {
                for (int j = (int)Math.Floor(j0); j <= (int)Math.Ceiling(j1); j++)
                {
                    var (dx, dy) = _linear.Apply(i * xs, j * ys);
                    int px = x - (int)Math.Round(_left + dx, MidpointRounding.AwayFromZero), py = y - (int)Math.Round(_top + dy, MidpointRounding.AwayFromZero);
                    if ((uint)px >= (uint)t.Width || (uint)py >= (uint)t.Height)
                    {
                        continue;
                    }

                    int p = 4 * (py * t.Width + px);
                    float pa = t.Pixels[p + 3];
                    if (pa > 0f)
                    {
                        (r, g, b, a) = (t.Pixels[p] + r * (1 - pa), t.Pixels[p + 1] + g * (1 - pa), t.Pixels[p + 2] + b * (1 - pa), pa + a * (1 - pa));
                    }
                }
            }
        }

        if (a <= 0f)
        {
            colour[k + 3] = 0f;
            return;
        }

        (colour[k], colour[k + 1], colour[k + 2], colour[k + 3]) = (r / a, g / a, b / a, a * _alpha);
    }

    // A cell whose box is not its steps drawn once on the surface's frame into `width` x `height` pixels (the rectangle
    // around its box, stretched onto them), clipped to its box.
    private static (float[] Pixels, int Width, int Height, float Scale)? DrawPlaced(DocumentPattern pattern, Affine cellMap, int width, int height, DrawContext context)
    {
        var box = pattern.Bounds;
        var outline = new PixelOutline();
        Span<float> quad = stackalloc float[8];
        int at = 0;
        foreach (var (u, v) in (ReadOnlySpan<(double, double)>)[(box.X, box.Y), (box.X + box.Width, box.Y), (box.X + box.Width, box.Y + box.Height), (box.X, box.Y + box.Height)])
        {
            var (x, y) = cellMap.Apply(u, v);
            (quad[at], quad[at + 1]) = ((float)x, (float)y);
            at += 2;
        }

        outline.Polygon(quad);
        var surface = new float[4 * width * height];
        var scene = DocumentScene.Build(pattern.Cell!, cellMap, width, height, context, DocumentParts.All, hidden: false, within: outline.Build());
        scene.Render(surface, 0, height);
        return (surface, width, height, 1f);
    }

    // An upright cell (its box its steps) drawn at its place's scale into a tile of `width` x `height` pixels.
    private static (float[] Pixels, int Width, int Height, float Scale)? DrawUpright(DocumentPattern pattern, Affine cellMap, int width, int height, DrawContext context)
    {
        var surface = new float[4 * width * height];
        var scene = DocumentScene.Build(pattern.Cell!, cellMap, width, height, context, DocumentParts.All, hidden: false);
        scene.Render(surface, 0, height);
        return (surface, width, height, 1f);
    }

    // The cell's box through `map` as a clip of a tile `width` x `height` pixels, or null when it covers the tile: nothing
    // of the tile lies outside it.
    private static GlyphOutline? BoxClip(DocumentPattern pattern, Affine map, int width, int height)
    {
        var box = pattern.Bounds;
        var (ax, ay) = map.Apply(box.X, box.Y);
        var (cx, cy) = map.Apply(box.X + box.Width, box.Y + box.Height);
        double x0 = Math.Min(ax, cx), x1 = Math.Max(ax, cx), y0 = Math.Min(ay, cy), y1 = Math.Max(ay, cy);
        if (!double.IsFinite(x0 + x1 + y0 + y1) || (x0 <= 0 && y0 <= 0 && x1 >= width && y1 >= height))
        {
            return null;
        }

        var outline = new PixelOutline();
        outline.Polygon([(float)x0, (float)y0, (float)x1, (float)y0, (float)x1, (float)y1, (float)x0, (float)y1]);
        return outline.Build();
    }

    // The cell drawn into a tile of one step by the other at the surface's resolution (smaller for a tile past
    // `maxTilePixels`).
    private static (float[] Pixels, int Width, int Height, float Scale)? Draw(DocumentPattern pattern, double scale, DrawContext context, int maxTilePixels)
    {
        float xs = MathF.Abs(pattern.XStep), ys = MathF.Abs(pattern.YStep);
        double s = scale;
        if (!(s > 0) || !double.IsFinite(s))
        {
            return null;
        }

        double pixels = xs * s * ys * s;
        if (pixels > maxTilePixels)
        {
            s *= Math.Sqrt(maxTilePixels / pixels);
        }

        int width = Math.Max(1, (int)Math.Ceiling(xs * s)), height = Math.Max(1, (int)Math.Ceiling(ys * s));
        var surface = new float[4 * width * height];
        float bx = pattern.Bounds.X, by = pattern.Bounds.Y;
        bool spills = pattern.Bounds.Width > xs + 1e-3f || pattern.Bounds.Height > ys + 1e-3f || pattern.Bounds.Width < 0 || pattern.Bounds.Height < 0;
        bool smaller = pattern.Bounds.Width < xs - 1e-3f || pattern.Bounds.Height < ys - 1e-3f;
        int reach = spills ? 1 : 0;
        for (int j = -reach; j <= reach; j++)
        {
            for (int i = -reach; i <= reach; i++)
            {
                // Pattern space to the tile: x from the cell's left, y down from its top, a copy shifted by whole steps; each
                // copy clipped to its own box when the box is not the steps' (exactly: the tile is resampled anyway).
                var map = new Affine(s, 0, 0, -s, -(bx - i * xs) * s, (by - j * ys + ys) * s);
                var within = spills || smaller ? BoxClip(pattern, map, width, height) : null;
                var scene = DocumentScene.Build(pattern.Cell!, map, width, height, context, DocumentParts.All, hidden: false, within: within);
                scene.Render(surface, 0, height);
            }
        }

        return (surface, width, height, (float)s);
    }
}
