// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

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

    /// <summary>A stroke of the faint shape a mark is written on.</summary>
    Carrier,
}

/// <summary>What a page's writing is like, for telling print from it.</summary>
/// <param name="Pen">How dark the pen is, 0 to 255.</param>
/// <param name="Level">The least tone that belongs to a stroke.</param>
/// <param name="Width">How wide the pen's strokes are, in pixels; 0 while it is not known.</param>
internal readonly record struct InkTones(byte Pen, byte Level, double Width = 0)
{
    /// <summary>The tone half a pixel of the pen makes: where a stroke's edge lies.</summary>
    public byte Edge => (byte)Math.Max(Level + 1, Pen / 2);
}

/// <summary>
/// One line printed across or down a glyph sheet's page, in as many stretches as it is printed in, taken out of the ink
/// written over it. Nothing is assumed of how it came out: where it runs, how wide and how dark it is are measured along
/// it, piece by piece, where no ink lies on it, so a line that bends with the paper, fades, breaks into dashes or was turned
/// as dark as ink by a filter is followed as it is. Two cases are told apart place by place, by what would be left of the
/// line if its tone were taken out:
/// <list type="bullet">
/// <item>nothing that counts as ink: ink over print darkens it as 1 - (1 - ink)(1 - print), so undoing that gives the ink
/// exactly, and a stroke over the line is neither cut nor thickened;</item>
/// <item>dark remains: the line goes, and of the ink on it stays what strokes beside it account for. A stroke is thicker than
/// the line, so it always shows on one side of it or on both: between the two sides it is carried straight through; where
/// it only enters, it goes on as far as it is darker than the line can be, or half way when nothing can tell.</item>
/// </list>
/// </summary>
internal sealed class SheetGuide : IDisposable
{
    // A place along the line that has nothing printed.
    private const float None = float.NaN;

    // Along the line, places are measured in pieces of about this many units, and the pieces around them until there are
    // enough places to say how dark the line is.
    private const int Enough = 24;

    private readonly bool _down;
    private readonly int _length, _width, _height;
    private readonly double _half, _loose;
    private readonly float[] _at;                                              // the line's middle by place, across it, in pixels; None where it is not printed
    private readonly int _piece;                                               // places a piece
    private readonly int _texture;                                             // how far to each side thick print is smoothed (0: it is thin)
    private int[] _base = [];                                                  // the strip's first pixel across, by place
    private int _deep;                                                         // the strip's pixels across
    private byte[] _strip = [];                                                // the page's ink along the line: place by place, `_deep` pixels each
    private byte[] _smooth = [];                                               // the same, its texture smoothed (thick print), or the strip itself
    private double _reach;                                                     // how far from its middle the line's ink goes
    private double _usualThick;                                                // how thick it is along most of the page, soft edges counted by their tone
    private int _usualTone, _spread;                                           // how dark, and how much darker a quarter of it is than that
    private float[] _profile = [];                                             // its tone by distance from its middle, in half pixels, as a share of its darkest
    private byte[] _tone = [], _high = [], _left = [];                         // by piece: its usual tone, the darkest it comes, and what taking its tone out leaves
    private bool[] _bare = [];                                                 // by place: nothing is written on or beside it
    private float[] _along = [];                                               // by place: how thick a stroke along it is, the paper on both sides clean (0: none)
    private float[] _thick = [];                                               // by place: how thick the ink across it is, whatever it is
    private int _known;                                                        // the bare places measured

    /// <param name="kind">What the line is.</param>
    /// <param name="down">Whether it runs down the page.</param>
    /// <param name="half">Half its thickness as printed, in pixels.</param>
    /// <param name="loose">How far from where it should be its middle may lie, in pixels.</param>
    /// <param name="piece">The places along it that are measured together.</param>
    /// <param name="texture">How far to each side a pixel's mean is taken of print thick enough to show its printer's dots, in pixels; 0 for a thin line.</param>
    /// <param name="width">The page's (window's) width, in pixels.</param>
    /// <param name="height">Its height.</param>
    public SheetGuide(GuideKind kind, bool down, double half, double loose, int piece, int texture, int width, int height)
    {
        (Kind, _down, _half, _loose, _piece, _texture, _width, _height) = (kind, down, half, loose, piece, texture, width, height);
        _length = down ? height : width;
        _at = new float[_length];
        Array.Fill(_at, None);
    }

    public GuideKind Kind { get; }

    // Thick print comes out of a printer as a texture of dots: it is judged by its mean around a pixel.
    private bool Thick => _texture > 0;

    /// <summary>A stretch of the line, from one place along it to another, where its middle lies across at each.</summary>
    public void Add(double from, double at, double to, double atEnd)
    {
        for (int i = Math.Max(0, (int)Math.Floor(from)); i < Math.Min(_length, (int)Math.Ceiling(to)); i++)
        {
            double t = to > from ? Math.Clamp((i + 0.5 - from) / (to - from), 0, 1) : 0;
            _at[i] = (float)(at + (atEnd - at) * t);
        }
    }

    private int Pixel(int place, int across) => _down ? place * _width + across : across * _width + place;

    private int Wide => _down ? _width : _height;

    /// <summary>Follows the line and measures it in <paramref name="ink"/>; nothing is written.</summary>
    public void Measure(byte[] ink, InkTones tones)
    {
        double around = _half + _loose + 4;
        _deep = (int)Math.Ceiling(2 * around) + 1;
        _base = new int[_length];
        int size = _length * _deep;
        _strip = ArrayPool<byte>.Shared.Rent(size);
        for (int i = 0; i < _length; i++)
        {
            _base[i] = float.IsNaN(_at[i]) ? 0 : Math.Clamp((int)Math.Floor(_at[i] - around), 0, Math.Max(0, Wide - _deep));
        }

        Gather(ink, _strip);
        _smooth = Thick ? Smoothed() : _strip;
        Follow(tones);
        Weigh(tones);
    }

    // The page's pixels along the line, read in the page's own order.
    private void Gather(byte[] ink, byte[] strip)
    {
        if (_down)
        {
            for (int i = 0; i < _length; i++)
            {
                int count = Math.Min(_deep, _width);
                ink.AsSpan(i * _width + _base[i], count).CopyTo(strip.AsSpan(i * _deep, count));
            }

            return;
        }

        for (int k = 0; k < Math.Min(_deep, _height); k++)
        {
            for (int i = 0; i < _length; i++)
            {
                strip[i * _deep + k] = ink[(_base[i] + k) * _width + i];
            }
        }
    }

    // The strip's mean over a square about as wide as a printer's dots are apart.
    private byte[] Smoothed()
    {
        int size = _length * _deep, side = _texture;
        byte[] smooth = ArrayPool<byte>.Shared.Rent(size);
        for (int i = 0; i < _length; i++)
        {
            for (int k = 0; k < _deep; k++)
            {
                int sum = 0, count = 0;
                for (int a = Math.Max(0, i - side); a <= Math.Min(_length - 1, i + side); a++)
                {
                    if (float.IsNaN(_at[a]))
                    {
                        continue;
                    }

                    foreach (byte v in _strip.AsSpan(a * _deep + Math.Max(0, k - side), Math.Min(_deep - 1, k + side) - Math.Max(0, k - side) + 1))
                    {
                        sum += v;
                        count++;
                    }
                }

                smooth[i * _deep + k] = (byte)(count > 0 ? sum / count : 0);
            }
        }

        return smooth;
    }

    // Moves the line's middle to where its ink lies, from the places where it shows as a thin line with paper on both sides:
    // the median of each piece, then straight from piece to piece. A stroke that runs along the line may look like one too:
    // it is told by what the line is like along the rest of the page, as it is both darker and thicker.
    private void Follow(InkTones tones)
    {
        int pieces = (_length + _piece - 1) / _piece, seen = 0, places = 0;
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        var middles = new double[pieces];
        var reaches = new List<double>();
        Array.Fill(middles, double.NaN);
        double within = _half + _loose + 0.5;
        float[] off = ArrayPool<float>.Shared.Rent(_length), thick = ArrayPool<float>.Shared.Rent(_length), order = ArrayPool<float>.Shared.Rent(_length);
        byte[] dark = ArrayPool<byte>.Shared.Rent(_length);
        try
        {
            for (int i = 0; i < _length; i++)
            {
                off[i] = None;
                if (float.IsNaN(_at[i]))
                {
                    continue;
                }

                var row = _smooth.AsSpan(i * _deep, _deep);
                double middle = _at[i] - _base[i];
                int most = 0, beside = 0;
                for (int k = 0; k < _deep; k++)
                {
                    double d = Math.Abs(k + 0.5 - middle);
                    most = d <= within ? Math.Max(most, row[k]) : most;
                    beside = d > within && d <= within + 2 ? Math.Max(beside, row[k]) : beside;
                }

                if (beside >= Math.Max(tones.Level, most / 2))
                {
                    continue;
                }

                // Where the line does not show says as much of how dark it is as where it does.
                histogram[most]++;
                places++;
                if (most < 12)
                {
                    continue;
                }

                double sum = 0, at = 0;
                for (int k = 0; k < _deep; k++)
                {
                    double d = k + 0.5 - middle;
                    if (Math.Abs(d) <= within && 4 * row[k] > most)
                    {
                        sum += row[k];
                        at += row[k] * d;
                    }
                }

                (off[i], thick[i], dark[i]) = ((float)(at / sum), (float)(sum / most), (byte)most);
                order[seen++] = thick[i];
            }

            // What it is like: as thick as half of the places, and as dark as half of them (of thick print, as the lighter third).
            order.AsSpan(0, seen).Sort();
            _usualThick = seen > 0 ? Math.Clamp(order[seen / 2], _half, 2 * _half + 1.6) : 2 * _half + 1;
            _usualTone = Share(histogram, (int)(places * (Thick ? 0.3 : 0.5)));
            _spread = Share(histogram, (int)(places * (Thick ? 0.5 : 0.75))) - _usualTone;
            for (int p = 0; p < pieces; p++)
            {
                int count = 0;
                for (int i = p * _piece; i < Math.Min(_length, (p + 1) * _piece); i++)
                {
                    if (float.IsNaN(off[i]) || IsStroke(dark[i], thick[i], tones))
                    {
                        continue;
                    }

                    order[count++] = off[i];
                    var row = _strip.AsSpan(i * _deep, _deep);
                    double far = 0;
                    for (int k = 0; k < _deep; k++)
                    {
                        double d = Math.Abs(k + 0.5 - _at[i] + _base[i] - off[i]);
                        far = row[k] >= tones.Level && d <= within ? Math.Max(far, d) : far;
                    }

                    if (far > 0)
                    {
                        reaches.Add(far);
                    }
                }

                if (count >= 4)
                {
                    order.AsSpan(0, count).Sort();
                    middles[p] = order[count / 2];
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(off);
            ArrayPool<float>.Shared.Return(thick);
            ArrayPool<float>.Shared.Return(order);
            ArrayPool<byte>.Shared.Return(dark);
        }

        // As wide as it is printed and a pixel's blur, or as most of its places are.
        reaches.Sort();
        _reach = Math.Clamp(reaches.Count >= 8 ? reaches[(int)(0.85 * reaches.Count)] + 0.35 : 0, _half + 0.8, _half + _loose);
        var steady = new double[pieces];
        Span<double> three = stackalloc double[3];
        for (int p = 0; p < pieces; p++)
        {
            int count = 0;
            for (int q = Math.Max(0, p - 1); q <= Math.Min(pieces - 1, p + 1); q++)
            {
                if (!double.IsNaN(middles[q]))
                {
                    three[count++] = middles[q];
                }
            }

            three[..count].Sort();
            steady[p] = double.IsNaN(middles[p]) ? double.NaN : count == 2 ? (three[0] + three[1]) / 2 : three[count / 2];
        }

        int before = -1, next = 0;
        for (int i = 0; i < _length; i++)
        {
            int p = i / _piece;
            double place = (double)(i + 0.5) / _piece - 0.5;
            while (next < pieces && (next <= place || double.IsNaN(steady[next])))
            {
                before = double.IsNaN(steady[next]) ? before : next;
                next++;
            }

            if (!float.IsNaN(_at[i]) && (before >= 0 || next < pieces))
            {
                double value = before < 0 ? steady[next] : next >= pieces ? steady[before]
                    : steady[before] + (steady[next] - steady[before]) * (place - before) / (next - before);
                _at[i] += (float)value;
            }
        }
    }

    // Whether ink on the line, with clean paper on both sides, is a stroke along it: far darker than the line comes anywhere
    // on the page (a line of an even tone), or clearly darker than it usually is and thicker (one whose tone goes up and
    // down as far as the pen's; of thick print, whose texture has no even thickness, darker alone). Nobody writes along the
    // shape a mark is written on: between clean paper it is the shape, however dark.
    private bool IsStroke(int tone, double thick, InkTones tones) => Kind != GuideKind.Carrier && IsWritten(tone, thick, tones);

    private bool IsWritten(int tone, double thick, InkTones tones) =>
        tone > _usualTone + Math.Max(0.25 * tones.Pen, 4 * _spread)
        || tone > _usualTone + 0.5 * (tones.Pen - _usualTone) && _usualTone < 0.8 * tones.Pen && (Thick || thick > _usualThick + 0.6)
        || !Thick && thick > 2 * _half + 2.6;

    // The distance of a strip's pixel from the line's middle, and its place in the profile.
    private double Off(int place, int k) => _base[place] + k + 0.5 - _at[place];

    private int Bin(double off) => Math.Clamp((int)Math.Round(2 * off) + _profile.Length / 2, 0, _profile.Length - 1);

    // How dark the line is, piece by piece, where nothing is written on it or beside it.
    private void Weigh(InkTones tones)
    {
        int pieces = (_length + _piece - 1) / _piece;
        _bare = new bool[_length];
        _along = new float[_length];
        _thick = new float[_length];
        _profile = new float[2 * (int)Math.Ceiling(2 * (_reach + 1)) + 1];
        var counts = new int[_profile.Length];
        double tone = 0;
        _known = 0;
        byte[] dark = ArrayPool<byte>.Shared.Rent(_length);
        int[] histograms = ArrayPool<int>.Shared.Rent(pieces * 256);
        try
        {
            Array.Clear(histograms, 0, pieces * 256);
            for (int i = 0; i < _length; i++)
            {
                if (float.IsNaN(_at[i]))
                {
                    continue;
                }

                var row = _strip.AsSpan(i * _deep, _deep);
                int beside = 0, most = 0, darkest = 0;
                for (int k = 0; k < _deep; k++)
                {
                    double d = Math.Abs(Off(i, k));
                    beside = d > _reach && d <= _reach + 2.5 ? Math.Max(beside, row[k]) : beside;
                    most = d <= _half + 0.5 ? Math.Max(most, _smooth[i * _deep + k]) : most;
                    darkest = d <= _reach + 2.5 ? Math.Max(darkest, row[k]) : darkest;
                }

                // Ink thicker than the line is a stroke along it, though it leaves the paper beside it clean.
                double thick = 0;
                for (int k = 0; k < _deep && darkest >= tones.Level; k++)
                {
                    thick += Math.Abs(Off(i, k)) <= _reach + 2.5 ? Math.Min(1, (double)row[k] / darkest) : 0;
                }

                dark[i] = (byte)most;
                _thick[i] = (float)thick;
                _along[i] = beside < tones.Level && IsStroke(most, thick, tones) ? (float)thick : 0;
                if (_bare[i] = beside < tones.Level && _along[i] == 0)
                {
                    histograms[i / _piece * 256 + most]++;
                    _known++;
                }
            }

            _tone = new byte[pieces];
            _high = new byte[pieces];
            _left = new byte[pieces];
            for (int p = 0; p < pieces; p++)
            {
                (_tone[p], _high[p]) = Around(histograms, p, pieces, tones, Thick);
            }

            // Its shape across: how dark it is at each distance, against its darkest.
            for (int i = 0; i < _length; i++)
            {
                if (_bare[i] && (!Thick || dark[i] <= _high[i / _piece]))
                {
                    tone += dark[i];
                    for (int k = 0; k < _deep; k++)
                    {
                        double d = Off(i, k);
                        if (Math.Abs(d) <= _reach + 0.5)
                        {
                            _profile[Bin(d)] += _strip[i * _deep + k];
                            counts[Bin(d)]++;
                        }
                    }
                }
            }

            tone /= Math.Max(1, _known);
            for (int b = 0; b < _profile.Length; b++)
            {
                _profile[b] = counts[b] > 0 && tone > 0 ? Math.Min(1f, (float)(_profile[b] / counts[b] / tone)) : 0;
            }

            // What is left of it where its usual tone is taken out.
            Array.Clear(histograms, 0, pieces * 256);
            for (int i = 0; i < _length; i++)
            {
                if (_bare[i] && (!Thick || dark[i] <= _high[i / _piece]))
                {
                    int most = 0;
                    for (int k = 0; k < _deep; k++)
                    {
                        double d = Off(i, k);
                        most = Math.Abs(d) <= _reach ? Math.Max(most, Without(_strip[i * _deep + k], _tone[i / _piece] * _profile[Bin(d)])) : most;
                    }

                    histograms[i / _piece * 256 + most]++;
                }
            }

            for (int p = 0; p < pieces; p++)
            {
                _left[p] = Around(histograms, p, pieces, tones, false).High;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(dark);
            ArrayPool<int>.Shared.Return(histograms);
        }
    }

    // The middle value and a high one of the places around a piece: as many pieces as it takes to have enough. Of thick
    // print, which is short and nearly always written on, only the lighter of what is there, up to half way to the pen.
    private static (byte Usual, byte High) Around(int[] histograms, int piece, int pieces, InkTones tones, bool lighter)
    {
        Span<int> sum = stackalloc int[256];
        sum.Clear();
        int count = 0;
        for (int far = 0; far < pieces && (far < 3 || count < Enough); far++)
        {
            for (int side = -1; side <= 1; side += 2)
            {
                int p = piece + side * far;
                if (p < 0 || p >= pieces || far == 0 && side > 0)
                {
                    continue;
                }

                for (int v = 0; v < 256; v++)
                {
                    sum[v] += histograms[p * 256 + v];
                    count += histograms[p * 256 + v];
                }
            }
        }

        if (count == 0)
        {
            return (0, 0);
        }

        int usual = Share(sum, (int)(count * (lighter ? 0.3 : 0.5)));
        if (lighter)
        {
            int half = (usual + tones.Pen) / 2;
            for (int v = half + 1; v < 256; v++)
            {
                count -= sum[v];
                sum[v] = 0;
            }

            usual = Share(sum, count / 2);
        }

        return ((byte)usual, (byte)Share(sum, (int)(count * 0.93)));
    }

    // The value that `below` of a histogram's values lie under.
    private static int Share(ReadOnlySpan<int> histogram, int below)
    {
        int value = 0;
        while (value < 255 && (below -= histogram[value]) >= 0)
        {
            value++;
        }

        return value;
    }

    /// <summary>How many places say how dark the line is.</summary>
    public int Known => _known;

    /// <summary>How dark it is, the darkest it comes and what taking its tone out leaves, over its whole length.</summary>
    public (byte Tone, byte High, byte Left) Whole()
    {
        static byte Middle(byte[] values)
        {
            var sorted = values.ToArray();
            Array.Sort(sorted);
            return sorted.Length == 0 ? (byte)0 : sorted[sorted.Length / 2];
        }

        return (Middle(_tone), Middle(_high), Middle(_left));
    }

    /// <summary>Takes the tones of the page's other lines of its kind, for a line written over from end to end.</summary>
    public void Assume((byte Tone, byte High, byte Left) others)
    {
        if (_known >= Enough / 2)
        {
            return;
        }

        Array.Fill(_tone, others.Tone);
        Array.Fill(_high, others.High);
        Array.Fill(_left, others.Left);
        for (int b = 0; b < _profile.Length; b++)
        {
            double d = Math.Abs(b - _profile.Length / 2) / 2.0;
            _profile[b] = (float)Math.Clamp(_half + 0.5 - d, 0, 1);
        }
    }

    // Whether taking the line's tone out leaves nothing that counts as ink.
    private bool Pale(int piece, InkTones tones) => _left[piece] < 0.8 * tones.Level;

    // The tone from which a pixel on the line is ink whatever is beside it; 256: the line is as dark as ink.
    private int Proof(int piece, InkTones tones)
    {
        double proof = Math.Max(_tone[piece] + 0.6 * (tones.Pen - _tone[piece]), _high[piece] + 0.1 * tones.Pen);
        return proof <= 0.97 * tones.Pen ? (int)Math.Ceiling(proof) : 256;
    }

    // Whether a place holds ink over the line, or may.
    private bool IsCovered(int place, InkTones tones)
    {
        if (!_bare[place] || Kind == GuideKind.Carrier)
        {
            return !_bare[place];
        }

        int proof = Proof(place / _piece, tones);
        for (int k = 0; k < _deep; k++)
        {
            if (_smooth[place * _deep + k] >= proof && Math.Abs(Off(place, k)) <= _reach)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Takes the line out of <paramref name="clean"/> where nothing is written on it.</summary>
    public void LiftBare(byte[] clean, InkTones tones)
    {
        for (int i = 0; i < _length; i++)
        {
            if (float.IsNaN(_at[i]) || IsCovered(i, tones))
            {
                continue;
            }

            int piece = i / _piece;
            bool pale = Pale(piece, tones);
            for (int k = 0; k < _deep; k++)
            {
                double d = Off(i, k);
                if (Math.Abs(d) <= _reach + 0.5)
                {
                    byte v = pale ? Without(_strip[i * _deep + k], _tone[piece] * _profile[Bin(d)]) : (byte)0;
                    ref byte pixel = ref clean[Pixel(i, _base[i] + k)];
                    pixel = Math.Min(pixel, v <= _left[piece] + 4 ? (byte)0 : v);
                }
            }
        }
    }

    // A stretch of ink along one side of the line, its ends to a part of a pixel.
    private readonly record struct Side(double From, double To);

    /// <summary>
    /// Takes the line out of <paramref name="clean"/> where ink lies on it. <paramref name="seen"/> is the page after every
    /// line was taken out where nothing is written on it, so ink beside this line is writing, not another line.
    /// </summary>
    public void LiftCovered(byte[] seen, byte[] clean, InkTones tones)
    {
        byte[] kept = ArrayPool<byte>.Shared.Rent(_length * _deep);
        try
        {
            for (int start = 0; start < _length; start++)
            {
                if (float.IsNaN(_at[start]) || !IsCovered(start, tones))
                {
                    continue;
                }

                if (Pale(start / _piece, tones))
                {
                    int piece = start / _piece;
                    for (int k = 0; k < _deep; k++)
                    {
                        double d = Off(start, k);
                        if (Math.Abs(d) <= _reach + 0.5)
                        {
                            byte v = Without(_strip[start * _deep + k], _tone[piece] * _profile[Bin(d)]);
                            ref byte pixel = ref clean[Pixel(start, _base[start] + k)];
                            pixel = Math.Min(pixel, v <= _left[piece] ? (byte)0 : v);
                        }
                    }

                    continue;
                }

                int end = start + 1;
                while (end < _length && !float.IsNaN(_at[end]) && IsCovered(end, tones) && !Pale(end / _piece, tones))
                {
                    end++;
                }

                Array.Clear(kept, start * _deep, (end - start) * _deep);
                Keep(seen, kept, start, end, tones);
                for (int i = start; i < end; i++)
                {
                    var (first, last) = Rows(i);
                    for (int k = first; k <= last; k++)
                    {
                        ref byte pixel = ref clean[Pixel(i, _base[i] + k)];
                        pixel = Math.Min(pixel, kept[i * _deep + k]);
                    }
                }

                start = end - 1;
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(kept);
        }
    }

    // The strip's pixels that are the line's at a place.
    private (int First, int Last) Rows(int place)
    {
        double middle = _at[place] - _base[place];
        return (Math.Max(2, (int)Math.Ceiling(middle - _reach - 0.5)), Math.Min(_deep - 3, (int)Math.Floor(middle + _reach - 0.5)));
    }

    // What of the ink on the line, from one place to another, is writing: into `kept`.
    private void Keep(byte[] seen, byte[] kept, int start, int end, InkTones tones)
    {
        byte edge = tones.Edge;

        // Ink beside the line: two pixels of it, as a blot of the line itself may stand out by one; or one, where all that
        // lies across the line is as thick as the pen.
        bool Solid(int i) => tones.Width > 0 && _thick[i] >= 0.85 * tones.Width;
        byte Beside(int i, int k) => (uint)(_base[i] + k) < (uint)Wide ? seen[Pixel(i, _base[i] + k)] : (byte)0;
        bool Above(int i)
        {
            int k = Rows(i).First - 1;
            return Beside(i, k) >= edge && (5 * Beside(i, k - 1) >= 3 * edge || Solid(i));
        }

        bool Below(int i)
        {
            int k = Rows(i).Last + 1;
            return Beside(i, k) >= edge && (5 * Beside(i, k + 1) >= 3 * edge || Solid(i));
        }

        var above = Sides(start, end, Above, (i) => Beside(i, Rows(i).First - 1), edge);
        var below = Sides(start, end, Below, (i) => Beside(i, Rows(i).Last + 1), edge);

        // Strokes that go through: ink on both sides, straight across or leaning, and dark between.
        double lean = 2 * _reach + 1;
        foreach (var a in above)
        {
            foreach (var b in below)
            {
                if (b.From > a.To + lean || a.From > b.To + lean)
                {
                    continue;
                }

                // A stroke's two sides move the same way; where one side is much longer than the other, it is another
                // stroke's that lies along the line, and only the part across from the shorter one goes through.
                var (upper, lower) = (a, b);
                if (Math.Abs(b.From - a.From - (b.To - a.To)) > lean)
                {
                    upper = new Side(Math.Max(a.From, b.From - lean), Math.Min(a.To, b.To + lean));
                    lower = new Side(Math.Max(b.From, a.From - lean), Math.Min(b.To, a.To + lean));
                }

                if (IsDark(upper, lower, start, end, edge))
                {
                    Through(kept, upper, lower, start, end, tones.Pen);
                }
            }
        }

        // Strokes that only enter: as far as they are darker than the line, or half way where nothing tells.
        foreach (var (sides, up) in ((List<Side>, bool)[])[(above, true), (below, false)])
        {
            foreach (var side in sides)
            {
                Enter(kept, side, up, start, end, tones);
            }
        }

        // A stroke that lies wholly on the line shows on neither side: it is told by being about as thick as the pen for
        // longer than the pen is wide (a line is thick for a few pixels where a dot stands on its end, or by its texture),
        // a dot by being as thick as the pen.
        for (int i = start; i < end && !Thick && tones.Width > 0; i++)
        {
            int until = i;
            float most = 0;
            double thick = Math.Max(0.66 * tones.Width, _usualThick + 0.9);
            while (until < end && _along[until] >= thick)
            {
                most = Math.Max(most, _along[until++]);
            }

            bool written = until - i >= 1.5 * tones.Width || until - i >= 0.6 * tones.Width && most >= 0.88 * tones.Width;
            for (int a = i; a < until && written; a++)
            {
                var (first, last) = Rows(a);
                for (int k = first; k <= last; k++)
                {
                    byte v = _strip[a * _deep + k];
                    kept[a * _deep + k] = v >= tones.Level ? v : kept[a * _deep + k];
                }
            }

            i = Math.Max(i, until);
        }

        Spread(kept, start, end, tones);
    }

    // The stretches of ink along one side of the line.
    private static List<Side> Sides(int start, int end, Func<int, bool> inked, Func<int, byte> tone, byte edge)
    {
        var sides = new List<Side>();
        for (int i = start; i < end; i++)
        {
            if (!inked(i))
            {
                continue;
            }

            int last = i + 1;
            while (last < end && inked(last))
            {
                last++;
            }

            // Where the tone passes the edge's between one pixel's middle and the next.
            double from = i, to = last;
            if (i > start && tone(i) is var here && tone(i - 1) is var before && before < edge)
            {
                from = i + 0.5 - (double)(here - edge) / Math.Max(1, here - before);
            }

            if (last < end && tone(last - 1) is var inside && tone(last) is var after && after < edge)
            {
                to = last - 0.5 + (double)(inside - edge) / Math.Max(1, inside - after);
            }

            sides.Add(new Side(from, to));
            i = last;
        }

        return sides;
    }

    // Whether the ink between two sides of the line is dark all through.
    private bool IsDark(Side upper, Side lower, int start, int end, byte edge)
    {
        long sum = 0;
        int count = 0;
        for (int i = Math.Max(start, (int)Math.Min(upper.From, lower.From)); i < Math.Min(end, (int)Math.Ceiling(Math.Max(upper.To, lower.To))); i++)
        {
            var (first, last) = Rows(i);
            for (int k = first; k <= last; k++)
            {
                double t = (k + 0.5 - first) / (last - first + 1);
                if (i + 0.5 >= upper.From + (lower.From - upper.From) * t && i + 0.5 <= upper.To + (lower.To - upper.To) * t)
                {
                    sum += _strip[i * _deep + k];
                    count++;
                }
            }
        }

        return count > 0 && sum >= 1.1 * edge * count;
    }

    private void Through(byte[] kept, Side upper, Side lower, int start, int end, byte pen)
    {
        for (int i = Math.Max(start, (int)Math.Min(upper.From, lower.From) - 1); i < Math.Min(end, (int)Math.Ceiling(Math.Max(upper.To, lower.To)) + 1); i++)
        {
            var (first, last) = Rows(i);
            for (int k = first; k <= last; k++)
            {
                double t = (k + 0.5 - first) / (last - first + 1);
                double from = upper.From + (lower.From - upper.From) * t, to = upper.To + (lower.To - upper.To) * t;
                double cover = Math.Clamp(Math.Min(i + 1, to) - Math.Max(i, from), 0, 1);
                if (cover > 0)
                {
                    ref byte value = ref kept[i * _deep + k];
                    value = Math.Max(value, cover >= 1 ? _strip[i * _deep + k] : Math.Min(_strip[i * _deep + k], (byte)(cover * pen)));
                }
            }
        }
    }

    private void Enter(byte[] kept, Side side, bool up, int start, int end, InkTones tones)
    {
        for (int i = Math.Max(start, (int)Math.Round(side.From)); i < Math.Min(end, (int)Math.Round(side.To)); i++)
        {
            var (first, last) = Rows(i);
            int proof = Proof(i / _piece, tones), deep = last - first + 1;
            for (int j = 0; j < deep; j++)
            {
                int k = up ? first + j : last - j, at = i * _deep + k;

                // Half way in, a pen's end narrows.
                bool on = proof <= 255 ? _smooth[at] >= proof : 2 * (j + 0.5) <= deep && i >= side.From + j && i + 1 <= side.To - j;
                if (!on || _strip[at] < tones.Edge)
                {
                    break;
                }

                kept[at] = Math.Max(kept[at], _strip[at]);
            }
        }
    }

    // From what is kept on, along the line, over ink darker than the line can be (a stroke that thins out along it); of
    // thick print also ink that dark by itself, as a stroke may lie wholly on it; then the ink's own soft edge.
    private void Spread(byte[] kept, int start, int end, InkTones tones)
    {
        if (Thick && Kind != GuideKind.Carrier)
        {
            for (int i = start; i < end; i++)
            {
                int proof = Proof(i / _piece, tones);
                var (first, last) = Rows(i);
                int solid = 0;
                for (int k = first; k <= last; k++)
                {
                    solid += _smooth[i * _deep + k] >= proof ? 1 : 0;
                }

                for (int k = first; k <= last && solid >= 2; k++)
                {
                    int at = i * _deep + k;
                    kept[at] = _smooth[at] >= proof ? Math.Max(kept[at], _strip[at]) : kept[at];
                }
            }
        }

        for (int way = 1; way >= -1; way -= 2)
        {
            for (int i = way > 0 ? start + 1 : end - 2; i >= start && i < end; i += way)
            {
                int proof = Proof(i / _piece, tones);
                var (first, last) = Rows(i);
                for (int k = first; proof <= 255 && k <= last; k++)
                {
                    int at = i * _deep + k, beside = (i - way) * _deep + k + _base[i] - _base[i - way];
                    if (kept[at] < tones.Edge && _smooth[at] >= proof && _strip[at] >= tones.Edge
                        && (kept[beside] >= tones.Edge || kept[beside - 1] >= tones.Edge || kept[beside + 1] >= tones.Edge))
                    {
                        kept[at] = _strip[at];
                    }
                }
            }
        }

        for (int i = start; i < end; i++)
        {
            int piece = i / _piece;
            var (first, last) = Rows(i);
            for (int k = first; k <= last; k++)
            {
                int at = i * _deep + k;
                if (kept[at] == 0 && (k > first && kept[at - 1] >= tones.Edge || k < last && kept[at + 1] >= tones.Edge
                                      || i > start && kept[at - _deep] >= tones.Edge || i < end - 1 && kept[at + _deep] >= tones.Edge))
                {
                    byte v = Math.Min(Without(_strip[at], _high[piece] * _profile[Bin(Off(i, k))]), (byte)(tones.Edge - 1));
                    kept[at] = v;
                }
            }
        }
    }

    /// <summary>
    /// How many places of the line inside <paramref name="box"/> still show it in <paramref name="clean"/>: a run no thicker
    /// than the line with paper on both sides, where the line was as dark as ink. A pen's stroke is thicker.
    /// </summary>
    public int Remains(byte[] clean, PixelBox box, InkTones tones)
    {
        var (from, to, low, high) = _down ? (box.Y, box.Bottom, box.X, box.Right) : (box.X, box.Right, box.Y, box.Bottom);
        int left = 0;
        for (int i = Math.Max(0, from); i < Math.Min(_length, to); i++)
        {
            if (float.IsNaN(_at[i]) || _at[i] < low || _at[i] >= high || Pale(i / _piece, tones))
            {
                continue;
            }

            int on = 0, beside = 0, sum = 0;
            for (int k = 0; k < _deep; k++)
            {
                double d = Math.Abs(Off(i, k));
                byte v = clean[Pixel(i, _base[i] + k)];
                (on, sum) = d <= _reach + 0.5 ? (Math.Max(on, v), sum + v) : (on, sum);
                beside = d > _reach + 0.5 && d <= _reach + 2.5 ? Math.Max(beside, v) : beside;
            }

            left += on >= tones.Level && beside < tones.Level && !IsStroke(on, (double)sum / on, tones) ? 1 : 0;
        }

        return left;
    }

    /// <summary>
    /// Whether ink in <paramref name="box"/> is no more than what stood out of the line where it came out thicker than along
    /// the rest of the page: thinner across it than <paramref name="thin"/>, which no stroke is, and close along it.
    /// </summary>
    public bool Hugs(PixelBox box, double thin, InkTones tones) => IsOn(box, thin, out int place) && !Pale(place / _piece, tones);

    // Whether a box no thicker than `thin` lies along the line, at the place of its middle.
    private bool IsOn(PixelBox box, double thin, out int place)
    {
        var (from, to, low, high) = _down ? (box.Y, box.Bottom, box.X, box.Right) : (box.X, box.Right, box.Y, box.Bottom);
        place = Math.Clamp((from + to) / 2, 0, _length - 1);
        return high - low <= thin && !float.IsNaN(_at[place]) && Math.Abs((low + high) / 2.0 - _at[place]) <= _reach + 2;
    }

    /// <summary>Whether ink in <paramref name="box"/> lies all along the line, as a piece of the line itself does; what is written leaves it somewhere.</summary>
    public bool Holds(PixelBox box) => IsOn(box, 2 * _reach + 4, out _);

    // The ink that, over print of a tone, looks like v.
    private static byte Without(byte v, float print) => v <= print ? (byte)0 : (byte)(255 - (255 - v) * 255 / Math.Max(1f, 255 - print));

    public void Dispose()
    {
        if (_smooth.Length > 0 && !ReferenceEquals(_smooth, _strip))
        {
            ArrayPool<byte>.Shared.Return(_smooth);
        }

        if (_strip.Length > 0)
        {
            ArrayPool<byte>.Shared.Return(_strip);
        }

        (_strip, _smooth) = ([], []);
    }
}
