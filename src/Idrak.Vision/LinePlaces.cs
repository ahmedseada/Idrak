// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>A page as the segmenter takes it: its grey, and its colour by itself (1 where it has none), when it has any.</summary>
internal sealed record Sheet(ImageData Grey, ImageData? Colour)
{
    // A page with less colour than this anywhere has none.
    private const float LeastColour = 0.1f;

    public int Width => Grey.Width;

    public int Height => Grey.Height;

    public static Sheet Of(ImageData page, bool colour)
    {
        int pixels = page.Width * page.Height;
        var grey = new ImageData(Foreground.Grey(page), 1, page.Height, page.Width);
        if (!colour || page.Channels < 3)
        {
            return new Sheet(grey, null);
        }

        var source = page.Pixels;
        var plain = new float[pixels];
        float most = 0;
        for (int i = 0; i < pixels; i++)
        {
            float r = source[i], g = source[pixels + i], b = source[2 * pixels + i], tone = Math.Max(r, Math.Max(g, b)) - Math.Min(r, Math.Min(g, b));
            plain[i] = 1 - tone;
            most = Math.Max(most, tone);
        }

        return new Sheet(grey, most < LeastColour ? null : new ImageData(plain, 1, page.Height, page.Width));
    }

    public Sheet Apply(Func<ImageData, ImageData> change) => new(change(Grey), Colour is null ? null : change(Colour));
}

/// <summary>
/// The places a caller names (<see cref="LineSegmentationOptions.Regions"/>) when there is a reader to ask: each is looked at in several
/// ways, and of all the lines found so those are taken that the reader is surest of, none on another. What the page's first look
/// found there and nothing better covers stays, with how sure the reader is of it.
/// </summary>
internal static class LinePlaces
{
    // A line counts from this sureness on, by its length: a long line surely read is worth more than a short one.
    private const double Least = 0.8;

    // A line read as surely as this is right as it stands; one is as sure as another within Nearly; and a line holds another when this
    // share of it lies on it.
    private const double Certain = 0.9, Nearly = 0.04, Holds = 0.65;

    // Drawn words run out of the box given for them by this share of its height, to either side.
    private const double DrawnRoom = 0.5;

    // What a second look adds is at least this many times as long as high: of less than two letters there is nothing to be sure of.
    private const double Shortest = 1.6;

    // Letters lower than this many pixels are not to be read: what a second look finds of that size is specks.
    private const double LeastHeight = 6;

    // Two lines are the same words when this share of one lies on the other.
    private const double Same = 0.35;

    // The colour by itself is stretched to this share of its strongest pixels, unless they are as pale as that.
    private const double Strongest = 0.995;
    private const float Palest = 0.12f;

    private sealed record Candidate(PageLine Line, Func<double, double, bool> Covers, (double X, double Y)[] Points)
    {
        public double Sureness { get; set; }

        public double Length => Line.Image.Width / (double)Line.Image.Height;

        public double Value => Math.Max(0, Sureness - Least) * Length;

        // The box around its points, and so far over it on every side it covers at most.
        private readonly (double Left, double Top, double Right, double Bottom) _box = (Points.Min(p => p.X), Points.Min(p => p.Y), Points.Max(p => p.X), Points.Max(p => p.Y));

        public (double X, double Y) Reach { get; init; }

        /// <summary>The share of it that lies on another.</summary>
        public double On(Candidate other) => IsNear(other) ? Points.Count(p => other.Covers(p.X, p.Y)) / (double)Points.Length : 0;

        /// <summary>Whether a point of it may lie on another: nearly all of a place of many are apart, and their boxes tell it at once.</summary>
        public bool IsNear(Candidate other)
        {
            var (at, (x, y)) = (other._box, other.Reach);
            return _box.Left <= at.Right + x && _box.Right >= at.Left - x && _box.Top <= at.Bottom + y && _box.Bottom >= at.Top - y;
        }
    }

    // Pictures of one size with the same pixels.
    private sealed class SamePicture : IEqualityComparer<ImageData>
    {
        public static readonly SamePicture Instance = new();

        public bool Equals(ImageData? a, ImageData? b) => ReferenceEquals(a, b) || (a is not null && b is not null && a.Width == b.Width && a.Height == b.Height && a.Pixels.AsSpan().SequenceEqual(b.Pixels));

        public int GetHashCode(ImageData picture)
        {
            var hash = new HashCode();
            hash.Add(picture.Width);
            hash.AddBytes(MemoryMarshal.AsBytes(picture.Pixels.AsSpan()));
            return hash.ToHashCode();
        }
    }

    /// <summary>The page's lines with those of its named places; find gives the lines of a cut-out picture.</summary>
    public static PageLines Look(Sheet sheet, PageLines page, LineSegmentationOptions options, Func<ImageData, LineSegmentationOptions, PageLines> find)
    {
        var sureness = options.Sureness!;
        double slope = Math.Tan(page.Skew * Math.PI / 180);
        var lines = page.Lines.ToList();
        var heard = new Dictionary<ImageData, double>(SamePicture.Instance);               // what the reader said of each picture
        var known = new Dictionary<PageLine, Candidate>();                                 // the lines taken in a place, as they lie on the page
        foreach (var (k, region, x, y, w, h) in LineRegions.OnPage(options.Regions, sheet.Width, sheet.Height, DrawnRoom))
        {
            var place = sheet.Apply(i => Cut(i, x, y, w, h));
            var first = lines.Where(l => IsInside(l, x, y, w, h)).ToList();
            var all = first.ConvertAll(l => known.GetValueOrDefault(l) ?? Box(l, l.X, Row(l), l.Width, l.Height));
            double ink = Math.Min(region.InkContrast, options.InkContrast);
            var own = options with { Regions = [], Turns = false, Sureness = null, InkContrast = ink, StrokeContrast = Math.Min(options.StrokeContrast, 0.8 * ink) };
            var views = new List<ImageData> { place.Grey };
            if (place.Colour is { } colour && Stretched(colour) is { } tone)
            {
                views.Add(tone);
            }

            foreach (var view in views)
            {
                Add(view, own);
                if (region.Kind == LineRegionKind.Drawn && Whole(view, own, x, y) is { } one)
                {
                    all.Add(one);
                }

                if (region.Kind == LineRegionKind.Stamp && RingWords.Unroll(view, own) is { } strip)
                {
                    AddRing(strip, own);
                }
            }

            if (region.Kind == LineRegionKind.Rows)
            {
                Add(place.Grey, own with { InkContrast = options.InkContrast, StrokeContrast = options.StrokeContrast });
            }

            if (all.Count == 0)
            {
                continue;
            }

            // What the page's first look reads surely stays, unless a longer line holds all of it as surely: the reader is asked about the
            // first look's lines, unless it was for a place before this one, and then only about what can still count.
            Ask([.. all.Take(first.Count).Where((c, i) => first[i].Sureness is null)]);
            for (int i = 0; i < first.Count; i++)
            {
                all[i].Sureness = first[i].Sureness ?? all[i].Sureness;
            }

            var sureFirst = all.Take(first.Count).Where(c => c.Sureness >= Certain && c.Length >= 1.5).ToList();
            var others = all.Skip(first.Count).Select(c => (One: c, Over: sureFirst.FindAll(f => c.On(f) > Same || f.On(c) > Same)))
                .Where(o => o.Over.TrueForAll(f => f.On(o.One) >= Holds && o.One.Length >= 1.15 * f.Length)).ToList();
            Ask([.. others.Select(o => o.One)]);

            // The best first, each that lies on none taken before and is worth more than the shorter ones on it together; then what the
            // first look had beside them.
            var taken = new List<Candidate>();
            var good = all.Take(first.Count).Concat(others.Where(o => o.Over.TrueForAll(f => o.One.Sureness >= f.Sureness - Nearly)).Select(o => o.One)).Where(c => c.Value > 0).OrderBy(c => c.Length).ToList();
            var best = new Dictionary<Candidate, double>();
            foreach (var c in good)
            {
                double parts = Choose(best.Where(b => b.Key.On(c) > 0.6 && c.Length > 1.2 * b.Key.Length).Select(b => (b.Key, b.Value))).Sum(p => p.Worth);
                if (c.Value >= parts)
                {
                    best[c] = c.Value;
                }
            }

            taken.AddRange(Choose(best.Select(b => (b.Key, b.Value))).Select(p => p.One));
            var chosen = new HashSet<Candidate>(taken, ReferenceEqualityComparer.Instance);
            foreach (var c in all.Take(first.Count).Where(c => !chosen.Contains(c)))
            {
                var near = taken.FindAll(c.IsNear);
                if (c.Points.Count(p => near.Exists(t => t.Covers(p.X, p.Y))) <= Same * c.Points.Length)
                {
                    double part = Same * c.Length;
                    taken.RemoveAll(t => t.Length < part && t.On(c) > Same && chosen.Remove(t));     // a point or a letter of it, read by itself
                    taken.Add(c);
                    chosen.Add(c);
                }
            }

            // Where a line of the page that runs out of the place, or one of a place before it, holds the same words, the surer one stays.
            lines.RemoveAll(new HashSet<PageLine>(first, ReferenceEqualityComparer.Instance).Contains);
            foreach (var line in lines.Where(l => Row(l) < y + h && Row(l) + l.Height > y && l.X < x + w && l.X + l.Width > x).ToList())
            {
                var beside = known.GetValueOrDefault(line) ?? Box(line, line.X, Row(line), line.Width, line.Height);
                var same = taken.FindAll(c => c.On(beside) > Same || beside.On(c) > Same);
                if (same.Count == 0)
                {
                    continue;
                }

                if (line.Sureness is null)
                {
                    Ask([beside]);
                }

                beside.Sureness = line.Sureness ?? beside.Sureness;
                double covered = beside.Points.Count(p => same.Exists(c => c.Covers(p.X, p.Y))) / (double)beside.Points.Length;
                double surer = same.Average(c => c.Sureness);
                if (beside.Sureness < Certain && ((covered >= Holds && surer > beside.Sureness + Nearly) || (beside.Sureness < Least && surer >= Certain)))
                {
                    lines.Remove(line);
                }
                else
                {
                    taken.RemoveAll(c => same.Exists(t => ReferenceEquals(t, c)));
                }
            }

            var number = new Dictionary<Candidate, int>(ReferenceEqualityComparer.Instance);
            for (int i = 0; i < first.Count; i++)
            {
                number[all[i]] = i;
            }

            foreach (var c in taken)
            {
                int at = number.GetValueOrDefault(c, first.Count);
                var l = at < first.Count ? first[at] : OnPage(c.Line);
                l = at < first.Count ? l : l with { Y = (int)Math.Round(l.Y - slope * (l.X + l.Width / 2.0 - sheet.Width / 2.0)) };
                l = l with { Region = k, Sureness = c.Sureness };
                lines.Add(l);
                known[l] = c;
            }

            // Two looks at a place, or at two that lie on each other, often cut the same picture: it is asked about once.
            void Ask(List<Candidate> some)
            {
                var fresh = some.Select(c => c.Line.Image).Where(i => !heard.ContainsKey(i)).Distinct(SamePicture.Instance).ToList();
                var sure = fresh.Count == 0 ? [] : sureness(fresh);
                for (int i = 0; i < fresh.Count; i++)
                {
                    heard[fresh[i]] = sure[i];
                }

                foreach (var c in some)
                {
                    c.Sureness = heard[c.Line.Image];
                }
            }

            // The lines of a picture of the place.
            void Add(ImageData view, LineSegmentationOptions how)
            {
                var seen = find(view, how);
                double tilt = Math.Tan(seen.Skew * Math.PI / 180);
                foreach (var l in seen.Lines.Where(l => !l.Turned && l.Image.Width >= Shortest * l.Image.Height && l.Height >= LeastHeight * (1 + 2 * options.Padding)))
                {
                    all.Add(Box(l, l.X + x, l.Y + y + tilt * (l.X + l.Width / 2.0 - w / 2.0), l.Width, l.Height));
                }
            }

            // The words of a stamp's ring, either way up: its pieces between the gaps, and what the segmenter finds on the strip.
            void AddRing(RingWords.Strip strip, LineSegmentationOptions how)
            {
                foreach (var (left, top, end, bottom) in strip.Pieces.Where(p => p.End - p.Left >= 2 * (p.Bottom - p.Top)))
                {
                    int pad = Math.Max(options.MinPadding, (int)(options.Padding * (bottom - top))), l = Math.Max(0, left - pad), t = Math.Max(0, top - pad), r = Math.Min(strip.Image.Width, end + pad), b = Math.Min(strip.Image.Height, bottom + pad);
                    AddArc(new PageLine(0, l, t, r - l, b - t, Cut(strip.Image, l, t, r - l, b - t)));
                }

                foreach (var l in find(strip.Image, how with { MaxSkew = 0 }).Lines.Where(l => !l.Turned && l.Image.Width >= 2 * l.Image.Height))
                {
                    AddArc(l);
                }

                void AddArc(PageLine l)
                {
                    double pad = l.Height * options.Padding / (1 + 2 * options.Padding), high = (l.Height - 2 * pad) * strip.Scale;
                    if (high < LeastHeight)
                    {
                        return;
                    }

                    var (left, top, right, bottom) = strip.Box(l.X + pad, l.Y + pad, l.X + l.Width - pad, l.Y + l.Height - pad);
                    var box = l with { X = (int)left + x, Y = (int)top + y, Width = (int)Math.Ceiling(right - left), Height = (int)Math.Ceiling(bottom - top), Curved = true };
                    var points = Enumerable.Range(0, 24).Select(i => strip.Point(l.X + pad + (l.Width - 2 * pad) * (i + 0.5) / 24, l.Y + l.Height / 2.0)).Select(p => (X: p.X + x, Y: p.Y + y)).ToArray();
                    double reach = Math.Max(0.6 * high, 0.55 * (l.Width - 2 * pad) * strip.Scale / 24);
                    bool Covers(double px, double py) => points.Any(p => (p.X - px) * (p.X - px) + (p.Y - py) * (p.Y - py) < reach * reach);
                    all.Add(new Candidate(box, Covers, points) { Reach = (reach, reach) });
                    all.Add(new Candidate(box with { Image = ImageOrientation.Apply(l.Image, 3) }, Covers, points) { Reach = (reach, reach) });
                }
            }
        }

        return page with { Lines = [.. LinkedLineSegmenter.InOrder(lines, l => (l.X, l.Y, l.X + l.Width, l.Y + l.Height), options.RightToLeft).Select((l, i) => l with { Index = i + 1 })] };

        // Of some candidates with what each is worth those that lie on none better.
        static List<(Candidate One, double Worth)> Choose(IEnumerable<(Candidate One, double Worth)> some)
        {
            var chosen = new List<(Candidate One, double Worth)>();
            foreach (var c in some.OrderByDescending(c => c.Worth))
            {
                if (!chosen.Exists(t => c.One.On(t.One) > Same || t.One.On(c.One) > Same))
                {
                    chosen.Add(c);
                }
            }

            return chosen;
        }

        // A line with what of its box lies on the page: that of a tilted line, or of words along a frame that runs out of the page, can stand over its edge.
        PageLine OnPage(PageLine l)
        {
            int x = Math.Clamp(l.X, 0, sheet.Width - 1), y = Math.Clamp(l.Y, 0, sheet.Height - 1);
            return l with { X = x, Y = y, Width = Math.Max(1, Math.Min(sheet.Width, l.X + l.Width) - x), Height = Math.Max(1, Math.Min(sheet.Height, l.Y + l.Height) - y) };
        }

        // A line's top on the page given: lines are where they stand once the page's tilt is undone.
        double Row(PageLine l) => l.Y + slope * (l.X + l.Width / 2.0 - sheet.Width / 2.0);

        bool IsInside(PageLine l, int x, int y, int w, int h)
        {
            double top = Row(l), across = Math.Min(l.X + l.Width, x + w) - Math.Max(l.X, x), down = Math.Min(top + l.Height, y + h) - Math.Max(top, y);
            return across > 0 && down > 0 && across * down >= 0.6 * l.Width * l.Height;
        }
    }

    // A line with its box on the page as it is given.
    private static Candidate Box(PageLine line, double x, double y, double w, double h)
    {
        double pad = Math.Min(w, h) / 7;
        double left = x + pad, top = y + pad, right = x + w - pad, bottom = y + h - pad;
        var points = new (double, double)[24];
        for (int i = 0; i < points.Length; i++)
        {
            points[i] = (left + (right - left) * (i % 12 + 0.5) / 12, top + (bottom - top) * (i < 12 ? 0.33 : 0.67));
        }

        return new Candidate(line with { X = (int)Math.Round(x), Y = (int)Math.Round(y) }, (px, py) => px >= left && px <= right && py >= top && py <= bottom, points) { Reach = ((right - left) / 12, (bottom - top) / 2) };
    }

    // All the ink of a place as one line of drawn words.
    private static Candidate? Whole(ImageData view, LineSegmentationOptions options, int x, int y)
    {
        int width = view.Width, height = view.Height;
        byte[] levels = new byte[width * height], dark = new byte[width * height], light = new byte[width * height];
        for (int i = 0; i < levels.Length; i++)
        {
            levels[i] = (byte)(Math.Clamp(view.Pixels[i], 0f, 1f) * 255f + 0.5f);
        }

        LineInk.Fill(levels, width, height, options, dark, light, out _);
        var parts = LineInk.Parts(dark, width, height, 6).FindAll(p => p.Height >= 0.12 * height || p.Width >= 0.12 * height);
        if (parts.Count == 0)
        {
            return null;
        }

        // What hangs in from above or below the place (a line of the page beside it) is none of it.
        var whole = parts.FindAll(p => p.Top > 1 && p.Bottom < height - 1);
        parts = whole.Count > 0 ? whole : parts;
        int left = parts.Min(p => p.Left), top = parts.Min(p => p.Top), right = parts.Max(p => p.End), bottom = parts.Max(p => p.Bottom);
        if (right - left < 1.5 * (bottom - top))
        {
            return null;
        }

        int pad = Math.Max(options.MinPadding, (int)(options.Padding * (bottom - top)));
        (left, top, right, bottom) = (Math.Max(0, left - pad), Math.Max(0, top - pad), Math.Min(width, right + pad), Math.Min(height, bottom + pad));
        return Box(new PageLine(0, left, top, right - left, bottom - top, Cut(view, left, top, right - left, bottom - top)), left + x, top + y, right - left, bottom - top);
    }

    // The colour of a place by itself, its strongest as dark as ink; null when it has hardly any.
    private static ImageData? Stretched(ImageData colour)
    {
        float[] tones = [.. colour.Pixels.Select(v => 1 - v)];
        float[] sorted = [.. tones];
        Array.Sort(sorted);
        float strongest = sorted[(int)(Strongest * (sorted.Length - 1))], ground = sorted[sorted.Length / 2];
        if (strongest - ground < Palest)
        {
            return null;
        }

        for (int i = 0; i < tones.Length; i++)
        {
            tones[i] = 1 - 0.9f * Math.Clamp((tones[i] - ground) / (strongest - ground), 0, 1);
        }

        return new ImageData(tones, 1, colour.Height, colour.Width);
    }

    internal static ImageData Cut(ImageData page, int x, int y, int width, int height)
    {
        var cut = new float[width * height];
        for (int row = 0; row < height; row++)
        {
            Array.Copy(page.Pixels, (y + row) * page.Width + x, cut, row * width, width);
        }

        return new ImageData(cut, 1, height, width);
    }
}
