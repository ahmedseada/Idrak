// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Vision;

/// <summary>What a line printed on a glyph sheet is.</summary>
internal enum GuideKind
{
    /// <summary>A cell's top or bottom border.</summary>
    Across,

    /// <summary>A cell's left or right border.</summary>
    Down,

    /// <summary>The baseline.</summary>
    Baseline,

    /// <summary>The x-height, ascender or descender line.</summary>
    Height,

    /// <summary>The thicker end of the baseline where a joined form's stroke runs on.</summary>
    Join,
}

/// <summary>
/// The faint lines and shapes printed in a glyph sheet's cells, taken out of the ink written over them. Where a guide runs
/// is known; how dark it came out is measured across it, a low share of the values along it, so ink over part of it does
/// not count. Ink over print darkens it as 1 - (1 - ink)(1 - print), so the ink is had back exactly by undoing that: a
/// stroke across a guide is neither cut nor thickened. A guide as dark as ink (a hard black and white copy) says nothing
/// of what lies on it: there it is followed along its thin runs, whole or broken, and a pixel of it stays only where ink
/// stands on both sides, straight across or leaning.
/// </summary>
internal static class SheetGuides
{
    /// <summary>How many kinds of line there are.</summary>
    public const int Kinds = 5;

    // From this tone a guide is as good as ink.
    private const int Dark = 140;

    // Ink beside a dark guide.
    private const int Ink = 128;

    // What is left of a guide after its tone is taken out may be this much of its noise.
    private const int Slack = 8;

    /// <summary>A straight guide in window pixels: across at row <paramref name="at"/>, or down at column <paramref name="at"/> (<see cref="GuideKind.Down"/>), from <paramref name="from"/> to <paramref name="to"/>, <paramref name="half"/> thick to either side, looked for <paramref name="loose"/> pixels further.</summary>
    public sealed class Line(GuideKind kind, double at, double from, double to, double half, double loose)
    {
        private readonly int _first = (int)Math.Floor(at - half - loose), _start = (int)Math.Floor(from) - 1, _end = (int)Math.Ceiling(to) + 1;
        private readonly byte[] _tones = new byte[(int)Math.Ceiling(at + half + loose) - (int)Math.Floor(at - half - loose)];

        // Where the guide shows as a thin run of ink with nothing on it, by place along it: the run's first row and its
        // length (0: no such run there).
        private readonly (short First, short Length)[] _thin = new (short, short)[Math.Max(0, (int)Math.Ceiling(to) - (int)Math.Floor(from) + 2)];

        public GuideKind Kind => kind;

        /// <summary>The share of the guide that shows as a thin line as dark as ink.</summary>
        public double Thin { get; private set; }

        /// <summary>The darkest the guide is across its thickness, 0 to 255; -1 where it lies outside the window.</summary>
        public int Tone { get; private set; } = -1;

        // The step from one pixel to the next along the guide and across it, and the pixel at (along, across).
        private int Pixel(int along, int across, int width) => kind == GuideKind.Down ? along * width + across : across * width + along;

        /// <summary>Measures the guide's tone in each row (or column) across it.</summary>
        public void Measure(byte[] ink, int width, int height)
        {
            var (along, across) = kind == GuideKind.Down ? (height, width) : (width, height);
            int start = Math.Max(0, _start + 1), end = Math.Min(along, _end - 1);
            if (end - start < 4)
            {
                return;
            }

            Span<int> histogram = stackalloc int[256];
            for (int k = 0; k < _tones.Length; k++)
            {
                int row = _first + k;
                if ((uint)row >= (uint)across)
                {
                    continue;
                }

                histogram.Clear();
                for (int i = start; i < end; i++)
                {
                    histogram[ink[Pixel(i, row, width)]]++;
                }

                _tones[k] = Lower(histogram, end - start, 0.3);
                Tone = Math.Max(Tone, _tones[k]);
            }

            // Its thin dark runs: ink no thicker than the guide with paper on both sides, inside the rows looked at.
            int most = (int)Math.Ceiling(2 * half) + 2, from0 = Math.Max(1, _first), to0 = Math.Min(across - 1, _first + _tones.Length), thin = 0;
            for (int row = from0; row < to0; row++)
            {
                for (int i = start; i < end; i++)
                {
                    if (ink[Pixel(i, row, width)] < Ink || ink[Pixel(i, row - 1, width)] >= Ink)
                    {
                        continue;
                    }

                    int length = 1;
                    while (length <= most && row + length < across && ink[Pixel(i, row + length, width)] >= Ink)
                    {
                        length++;
                    }

                    ref var place = ref _thin[i - _start];
                    if (length <= most && row + length <= to0 && (place.Length == 0 || Off(row, length) < Off(place.First, place.Length)))
                    {
                        thin += place.Length == 0 ? 1 : 0;
                        place = ((short)row, (short)length);
                    }
                }
            }

            Thin = (double)thin / (end - start);
        }

        // How far a run's middle is from where the guide should be.
        private double Off(int first, int length) => Math.Abs(first + length / 2.0 - at);

        /// <summary>Takes the guide out of <paramref name="clean"/> inside <paramref name="box"/>, no darker than <paramref name="tone"/> (what the page's guides of its kind are), or as a line of ink when <paramref name="dark"/>.</summary>
        public void Lift(byte[] raw, byte[] clean, int width, int height, PixelBox box, byte tone, bool dark)
        {
            var (boxAlong, boxAlongEnd, boxAcross, boxAcrossEnd) = kind == GuideKind.Down ? (box.Y, box.Bottom, box.X, box.Right) : (box.X, box.Right, box.Y, box.Bottom);
            int start = Math.Max(boxAlong, _start), end = Math.Min(boxAlongEnd, _end), limit = Math.Min(255, tone + tone / 6 + Slack);
            if (dark || tone >= Dark)
            {
                Through(raw, clean, width, height, start, end, boxAcross, boxAcrossEnd);
                return;
            }

            for (int k = 0; k < _tones.Length; k++)
            {
                int row = _first + k;
                if (row < boxAcross || row >= boxAcrossEnd)
                {
                    continue;
                }

                // The joins' ends are short and nearly always written on: they are taken out by the page's tone.
                int print = kind == GuideKind.Join ? tone : Math.Min(limit, _tones[k]);
                for (int i = start; i < end; i++)
                {
                    int at = Pixel(i, row, width);
                    if (clean[at] > 0)
                    {
                        clean[at] = Alone(raw, at, width, height, limit) ? (byte)0 : Without(clean[at], print);
                    }
                }
            }
        }

        // A guide as dark as ink, followed along its thin runs (between them on the straight line from one to the next): its
        // pixels stay where ink stands on both sides of it, straight across or leaning.
        private void Through(byte[] raw, byte[] clean, int width, int height, int start, int end, int boxAcross, int boxAcrossEnd)
        {
            var (along, across) = kind == GuideKind.Down ? (height, width) : (width, height);
            Span<int> lengths = stackalloc int[_tones.Length + 1];
            lengths.Clear();
            int next = 0, count = 0;
            foreach (var place in _thin)
            {
                lengths[place.Length] += place.Length > 0 ? 1 : 0;
                count += place.Length > 0 ? 1 : 0;
            }

            // The guide's usual thickness; its own where no run of it shows.
            int thick = 1;
            for (int seen = lengths[1]; thick < _tones.Length && 2 * seen < count; seen += lengths[thick])
            {
                thick++;
            }

            thick = count == 0 ? (int)Math.Ceiling(2 * half) : thick;
            bool Inked(int i, int row) => (uint)i < (uint)along && (uint)row < (uint)across && raw[Pixel(i, row, width)] >= Ink;
            int before = -1;
            for (int i = start; i < end; i++)
            {
                int place = i - _start;
                if ((uint)place < (uint)_thin.Length && _thin[place] is { Length: > 0 } run)
                {
                    before = place;
                    for (int row = Math.Max(run.First - 1, boxAcross); row <= Math.Min(run.First + run.Length, boxAcrossEnd - 1); row++)
                    {
                        clean[Pixel(i, row, width)] = 0;
                    }

                    continue;
                }

                for (next = Math.Max(next, place + 1); next < _thin.Length && _thin[next].Length == 0; next++)
                {
                }

                double Middle(int k) => _thin[k].First + _thin[k].Length / 2.0;
                double middle = before >= 0 && next < _thin.Length ? Middle(before) + (Middle(next) - Middle(before)) * (place - before) / (next - before)
                    : before >= 0 ? Middle(before) : next < _thin.Length ? Middle(next) : at;
                int first = (int)Math.Round(middle - thick / 2.0), last = first + thick - 1, lean = thick + 1;
                bool passes = false;
                for (int k = 0; k <= lean && !passes; k++)
                {
                    passes = Inked(i - k, first - 1) && Inked(i + k, last + 1) || Inked(i + k, first - 1) && Inked(i - k, last + 1);
                }

                for (int row = Math.Max(first, boxAcross); !passes && row <= Math.Min(last, boxAcrossEnd - 1); row++)
                {
                    clean[Pixel(i, row, width)] = 0;
                }
            }
        }
    }

    /// <summary>A shape printed for marks to be written on: strokes as <paramref name="segments"/> in window pixels, <paramref name="half"/> thick to either side, looked for <paramref name="loose"/> pixels further.</summary>
    public sealed class Carrier(IReadOnlyList<(double X0, double Y0, double X1, double Y1)> segments, double half, double loose)
    {
        // Its tone by distance from the middle of its strokes, in half pixels.
        private readonly byte[] _tones = new byte[(int)Math.Ceiling(2 * (half + loose))];

        // How far it reaches when it is as dark as ink, in half pixels.
        private int _reach;

        /// <summary>The darkest it is, 0 to 255.</summary>
        public int Tone { get; private set; }

        private PixelBox Box(int width, int height)
        {
            double reach = half + loose + 1;
            int x0 = Math.Max(0, (int)Math.Floor(segments.Min(s => Math.Min(s.X0, s.X1)) - reach)), x1 = Math.Min(width, (int)Math.Ceiling(segments.Max(s => Math.Max(s.X0, s.X1)) + reach));
            int y0 = Math.Max(0, (int)Math.Floor(segments.Min(s => Math.Min(s.Y0, s.Y1)) - reach)), y1 = Math.Min(height, (int)Math.Ceiling(segments.Max(s => Math.Max(s.Y0, s.Y1)) + reach));
            return new PixelBox(x0, y0, Math.Max(0, x1 - x0), Math.Max(0, y1 - y0));
        }

        // The half pixels from the strokes' middle to the middle of a pixel.
        private int Bin(int x, int y)
        {
            double least = double.MaxValue, px = x + 0.5, py = y + 0.5;
            foreach (var (x0, y0, x1, y1) in segments)
            {
                double dx = x1 - x0, dy = y1 - y0, length = dx * dx + dy * dy;
                double t = length > 0 ? Math.Clamp(((px - x0) * dx + (py - y0) * dy) / length, 0, 1) : 0, ex = px - x0 - t * dx, ey = py - y0 - t * dy;
                least = Math.Min(least, ex * ex + ey * ey);
            }

            return (int)(2 * Math.Sqrt(least));
        }

        public void Measure(byte[] ink, int width, int height)
        {
            var box = Box(width, height);
            var histograms = new int[_tones.Length * 256];
            for (int y = box.Y; y < box.Bottom; y++)
            {
                for (int x = box.X; x < box.Right; x++)
                {
                    int bin = Bin(x, y);
                    if (bin < _tones.Length)
                    {
                        histograms[bin * 256 + ink[y * width + x]]++;
                    }
                }
            }

            for (int bin = 0; bin < _tones.Length; bin++)
            {
                var histogram = histograms.AsSpan(bin * 256, 256);
                int count = 0;
                foreach (int n in histogram)
                {
                    count += n;
                }

                _tones[bin] = Lower(histogram, count, 0.5);
                Tone = Math.Max(Tone, _tones[bin]);

                // A dark shape's rim reaches a pixel past where half of it is dark, a little more or less from place to place.
                _reach = _tones[bin] >= Dark / 2 ? Math.Min(_tones.Length, bin + 4) : _reach;
            }
        }

        public void Lift(byte[] raw, byte[] clean, int width, int height, PixelBox own, byte tone)
        {
            var box = Box(width, height);
            int limit = Math.Min(255, tone + tone / 6 + Slack);
            bool dark = tone >= Dark;
            for (int y = Math.Max(own.Y, box.Y); y < Math.Min(own.Bottom, box.Bottom); y++)
            {
                for (int x = Math.Max(own.X, box.X); x < Math.Min(own.Right, box.Right); x++)
                {
                    int bin = Bin(x, y);
                    if (bin >= _tones.Length)
                    {
                        continue;
                    }

                    ref byte v = ref clean[y * width + x];
                    v = v == 0 ? v
                        : dark && bin < _reach ? Passes(raw, width, height, x, y) ? v : (byte)0
                        : !dark && Alone(raw, y * width + x, width, height, limit) ? (byte)0 : Without(v, Math.Min(limit, _tones[bin]));
                }
            }
        }

        // Whether ink stands past the shape on both sides of a pixel, along one of four directions.
        private bool Passes(byte[] raw, int width, int height, int x, int y)
        {
            int reach = (int)Math.Ceiling(4 * (half + loose));
            foreach (var (dx, dy) in (ReadOnlySpan<(int, int)>)[(0, 1), (1, 0), (1, 1), (1, -1)])
            {
                bool both = true;
                for (int side = -1; side <= 1 && both; side += 2)
                {
                    int px = x, py = y, step = 0;
                    do
                    {
                        (px, py, step) = (px + side * dx, py + side * dy, step + 1);
                    }
                    while (step <= reach && Bin(px, py) < _reach);

                    both = step <= reach && (uint)px < (uint)width && (uint)py < (uint)height && raw[py * width + px] >= Ink;
                }

                if (both)
                {
                    return true;
                }
            }

            return false;
        }
    }

    // Whether a pixel is no darker than print of a tone can be, and so is every pixel around it: print alone, however far a
    // guide came out from where it was measured.
    private static bool Alone(byte[] raw, int at, int width, int height, int limit)
    {
        int x = at % width, y = at / width;
        for (int b = Math.Max(0, y - 1); b <= Math.Min(height - 1, y + 1); b++)
        {
            foreach (byte v in raw.AsSpan(b * width + Math.Max(0, x - 1), Math.Min(width - 1, x + 1) - Math.Max(0, x - 1) + 1))
            {
                if (v > limit)
                {
                    return false;
                }
            }
        }

        return true;
    }

    // The ink that, over print of a tone, looks like v.
    private static byte Without(byte v, int print) => v <= print ? (byte)0 : (byte)(255 - (255 - v) * 255 / Math.Max(1, 255 - print));

    // The value a share of the values lie at or under.
    private static byte Lower(ReadOnlySpan<int> histogram, int count, double share)
    {
        int below = (int)(share * count), value = 0;
        while (value < 255 && (below -= histogram[value]) >= 0)
        {
            value++;
        }

        return (byte)value;
    }
}
