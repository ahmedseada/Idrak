// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Imaging;

/// <summary>
/// A document image's pixels as the surface's, through the map from the surface's pixels to the image's unit square. Each
/// surface pixel is the mean of the image under it, every image pixel weighed by how much of it is there: a shrunk image
/// loses no thin line and thickens none, and one at its own size is drawn as it is. An image magnified up to
/// <see cref="DocumentDrawOptions.MaxSmoothMagnification"/> times (or any number of times, when the document asks for it:
/// <see cref="DocumentImage.Interpolate"/>) is read between its pixels (the mean over one image pixel's width); past that
/// its pixels are blocks, their edges where they fall. An image with a mask has its colours weighed
/// by the mask too, so what the mask hides does not bleed into what it shows. An upright image, and one at a quarter turn,
/// is worked a row at a time, each row of the image read once for the surface's row it falls in; a turned one is worked
/// pixel by pixel. The same values whatever the bands and the processor. Safe from several threads.
/// </summary>
internal sealed class DocumentImageSampler
{
    // What an image pixel its mask hides still weighs: so a place that is hidden all over has a colour.
    private const float Hidden = 1f / 1024;

    private readonly ImagePlanes? _pixels;
    private readonly ImagePlanes? _mask;
    private readonly Affine _toUnit;   // the surface's pixels to the image's unit square
    private readonly bool _smooth;
    private readonly bool _quarter;    // the surface's columns run along the image's rows
    private readonly bool _turned;
    private readonly int _left, _top;
    private readonly Reach? _pixelRows, _pixelColumns, _maskRows, _maskColumns;   // upright: which image rows and columns each surface line takes

    /// <summary>
    /// The image <paramref name="pixels"/> (null for a stencil) with its <paramref name="mask"/>, drawn within
    /// [<paramref name="left"/>, <paramref name="right"/>) x [<paramref name="top"/>, <paramref name="bottom"/>) of the surface.
    /// </summary>
    public DocumentImageSampler(ImageData? pixels, ImageData? mask, Affine toUnit, float maxSmoothMagnification, int left, int top, int right, int bottom)
    {
        _pixels = pixels is null ? null : new ImagePlanes(pixels);
        _mask = mask is null ? null : new ImagePlanes(mask);
        (_toUnit, _left, _top) = (toUnit, left, top);
        var main = (_pixels ?? _mask)!;
        double across = (double)main.Width * main.Height * Math.Abs(toUnit.Determinant);   // image pixels under one of the surface's
        _smooth = across * maxSmoothMagnification * maxSmoothMagnification >= 1;
        // Upright (or at a quarter turn) when the other axis moves it by less than a part of an image pixel over all of it.
        const double Still = 1.0 / 64;
        double w = right - left, h = bottom - top;
        int widest = Math.Max(main.Width, _mask?.Width ?? 0), tallest = Math.Max(main.Height, _mask?.Height ?? 0);
        bool upright = Math.Abs(toUnit.C) * h * widest < Still && Math.Abs(toUnit.B) * w * tallest < Still;
        _quarter = !upright && Math.Abs(toUnit.A) * w * widest < Still && Math.Abs(toUnit.D) * h * tallest < Still;
        _turned = !upright && !_quarter;
        if (_turned || right <= left || bottom <= top)
        {
            return;
        }

        (_pixelRows, _pixelColumns) = _pixels is { } p ? Reaches(p) : (null, null);
        (_maskRows, _maskColumns) = _mask is { } m ? _pixels is { } same && same.Width == m.Width && same.Height == m.Height ? (_pixelRows, _pixelColumns) : Reaches(m) : (null, null);

        (Reach Rows, Reach Columns) Reaches(ImagePlanes of)
        {
            // The rows by the surface's rows (its columns at a quarter turn), at the middle of the other axis.
            double mx = (left + right) / 2.0, my = (top + bottom) / 2.0;
            return _quarter
                ? (Reach.Of(toUnit.B * of.Height, (toUnit.D * my + toUnit.F) * of.Height, left, right, of.Height, _smooth), Reach.Of(toUnit.C * of.Width, (toUnit.A * mx + toUnit.E) * of.Width, top, bottom, of.Width, _smooth))
                : (Reach.Of(toUnit.D * of.Height, (toUnit.B * mx + toUnit.F) * of.Height, top, bottom, of.Height, _smooth), Reach.Of(toUnit.A * of.Width, (toUnit.C * my + toUnit.E) * of.Width, left, right, of.Width, _smooth));
        }
    }

    /// <summary>
    /// The colours of the band's pixels [x0, x1) x [y0, y1) (within the box it was made for) into the work's colours, each
    /// with the mask's opacity there times <paramref name="alpha"/>; a stencil's in <paramref name="stencil"/>. Of a turned
    /// image, only the pixels the work's coverage has.
    /// </summary>
    public void Colours(SceneWork work, int x0, int x1, int y0, int y1, float alpha, DocumentColour? stencil)
    {
        if (x0 >= x1 || y0 >= y1)
        {
            return;
        }

        if (_turned)
        {
            Turned(work, x0, x1, y0, y1, alpha, stencil);
            return;
        }

        // Along `line`: the surface's lines the image's rows fall in; along `at`: the pixels of one.
        int w = work.Width, first = 4 * ((y0 - work.Top) * w + x0);
        var (line0, line1, at0, at1, lineStep, atStep) = _quarter ? (x0 - _left, x1 - _left, y0 - _top, y1 - _top, 4, 4 * w) : (y0 - _top, y1 - _top, x0 - _left, x1 - _left, 4 * w, 4);
        var colours = work.Colour.AsSpan();
        var paint = stencil?.Light ?? default;
        float paintAlpha = stencil?.Alpha ?? 1f;
        var (pixelFirst, pixelCount) = _pixelColumns?.Span(at0, at1) ?? default;
        var (maskFirst, maskCount) = _maskColumns?.Span(at0, at1) ?? default;
        int channels = _pixels is null ? 0 : _pixels.Channels == 3 ? 3 : 1, length = (channels + 2) * pixelCount + maskCount;
        float[] rented = ArrayPool<float>.Shared.Rent(length);
        try
        {
            var sums = rented.AsSpan(0, channels * pixelCount);
            var weights = rented.AsSpan(channels * pixelCount, pixelCount);
            var hides = rented.AsSpan((channels + 1) * pixelCount, pixelCount);
            var opacity = rented.AsSpan((channels + 2) * pixelCount, maskCount);
            for (int line = line0; line < line1; line++)
            {
                int o = first + (line - line0) * lineStep;
                if (_maskRows is { } maskRows)
                {
                    if (line == line0 || !maskRows.Alike(line, line - 1))
                    {
                        opacity.Clear();
                        for (int k = 0; k < maskRows.Count(line); k++)
                        {
                            _mask!.AddRow(opacity, 0, maskRows.From(line) + k, maskFirst, maskRows.Weights(line)[k]);
                        }
                    }

                    for (int i = at0, q = o + 3; i < at1; i++, q += atStep)
                    {
                        colours[q] = alpha * _maskColumns!.Mean(opacity, i, maskFirst);
                    }
                }
                else
                {
                    for (int i = at0, q = o + 3; i < at1; i++, q += atStep)
                    {
                        colours[q] = alpha;
                    }
                }

                if (_pixels is not { } pixels)
                {
                    for (int i = at0, q = o; i < at1; i++, q += atStep)
                    {
                        (colours[q], colours[q + 1], colours[q + 2], colours[q + 3]) = (paint.Red, paint.Green, paint.Blue, colours[q + 3] * paintAlpha);
                    }

                    continue;
                }

                var rows = _pixelRows!;
                if (line == line0 || !rows.Alike(line, line - 1))
                {
                    sums.Clear();
                    weights.Clear();
                    for (int k = 0; k < rows.Count(line); k++)
                    {
                        int row = rows.From(line) + k;
                        float weight = rows.Weights(line)[k];
                        if (_mask is { } mask)
                        {
                            mask.Weights(hides, row, pixelFirst, pixels.Width, pixels.Height, Hidden);
                            Add(weights, hides, weight);
                            for (int c = 0; c < channels; c++)
                            {
                                pixels.AddRow(sums.Slice(c * pixelCount, pixelCount), c, row, pixelFirst, weight, hides);
                            }
                        }
                        else
                        {
                            for (int c = 0; c < channels; c++)
                            {
                                pixels.AddRow(sums.Slice(c * pixelCount, pixelCount), c, row, pixelFirst, weight);
                            }
                        }
                    }
                }

                var columns = _pixelColumns!;
                for (int c = 0; c < 3; c++)
                {
                    if (c >= channels)
                    {
                        for (int i = at0, q = o + c; i < at1; i++, q += atStep)
                        {
                            colours[q] = colours[q - 1];                       // grey: the first one's value
                        }

                        continue;
                    }

                    var sum = sums.Slice(c * pixelCount, pixelCount);
                    for (int i = at0, q = o + c; i < at1; i++, q += atStep)
                    {
                        colours[q] = columns.Mean(sum, i, pixelFirst);
                    }
                }

                if (_mask is not null)
                {
                    for (int i = at0, q = o; i < at1; i++, q += atStep)
                    {
                        float over = 1f / columns.Mean(weights, i, pixelFirst);
                        (colours[q], colours[q + 1], colours[q + 2]) = (colours[q] * over, colours[q + 1] * over, colours[q + 2] * over);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    // A turned (or slanted) image, pixel by pixel: the mean over an upright box of the footprint's size around the point.
    private void Turned(SceneWork work, int x0, int x1, int y0, int y1, float alpha, DocumentColour? stencil)
    {
        double across = Math.Sqrt(_toUnit.A * _toUnit.A + _toUnit.C * _toUnit.C), down = Math.Sqrt(_toUnit.B * _toUnit.B + _toUnit.D * _toUnit.D);
        int w = work.Width, channels = _pixels is null ? 0 : _pixels.Channels == 3 ? 3 : 1;
        var paint = stencil?.Light ?? default;
        float paintAlpha = stencil?.Alpha ?? 1f;
        Span<float> mean = stackalloc float[3];
        for (int y = y0; y < y1; y++)
        {
            int row = (y - work.Top) * w;
            for (int x = x0; x < x1; x++)
            {
                if (work.Coverage[row + x] <= 0f)
                {
                    continue;
                }

                var (u, v) = _toUnit.Apply(x + 0.5, y + 0.5);
                int k = 4 * (row + x);
                float a = alpha;
                if (_mask is { } mask)
                {
                    Mean(mask, u, v, across, down, null, mean[..1]);
                    a *= mean[0];
                }

                if (_pixels is not { } pixels)
                {
                    (work.Colour[k], work.Colour[k + 1], work.Colour[k + 2], work.Colour[k + 3]) = (paint.Red, paint.Green, paint.Blue, a * paintAlpha);
                    continue;
                }

                Mean(pixels, u, v, across, down, _mask, mean[..channels]);
                (work.Colour[k], work.Colour[k + 1], work.Colour[k + 2], work.Colour[k + 3]) = channels == 3 ? (mean[0], mean[1], mean[2], a) : (mean[0], mean[0], mean[0], a);
            }
        }
    }

    private void Mean(ImagePlanes of, double u, double v, double across, double down, ImagePlanes? mask, Span<float> mean)
    {
        var (fromX, toX, x0, x1) = Reach.Range(u * of.Width, across * of.Width, of.Width, _smooth);
        var (fromY, toY, y0, y1) = Reach.Range(v * of.Height, down * of.Height, of.Height, _smooth);
        mean.Clear();
        double total = 0;
        for (int y = y0; y < y1; y++)
        {
            double tall = y1 - y0 == 1 ? 1 : Math.Min(toY, y + 1) - Math.Max(fromY, y);
            for (int x = x0; x < x1; x++)
            {
                double weight = tall * (x1 - x0 == 1 ? 1 : Math.Min(toX, x + 1) - Math.Max(fromX, x));
                if (mask is not null)
                {
                    weight *= mask.Weight(x, y, of.Width, of.Height) + Hidden;
                }

                total += weight;
                for (int c = 0; c < mean.Length; c++)
                {
                    mean[c] += (float)weight * of.At(c, x, y);
                }
            }
        }

        foreach (ref float value in mean)
        {
            value = total > 0 ? (float)(value / total) : 0f;
        }
    }

    private static void Add(Span<float> sums, ReadOnlySpan<float> values, float weight)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var by = new Vector<float>(weight);
            for (; i <= sums.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                (new Vector<float>(sums[i..]) + new Vector<float>(values[i..]) * by).CopyTo(sums[i..]);
            }
        }

        for (; i < sums.Length; i++)
        {
            sums[i] += values[i] * weight;
        }
    }

    /// <summary>
    /// Which of an image's lines (rows or columns) each of the surface's takes, and how much of each: the part of the line
    /// within the surface's, over all of them; at least a line's width when the image is read between its pixels.
    /// </summary>
    private sealed class Reach
    {
        private readonly int[] _from, _start;
        private readonly float[] _weights;

        private Reach(int[] from, int[] start, float[] weights) => (_from, _start, _weights) = (from, start, weights);

        /// <summary>The lines of surface positions [<paramref name="first"/>, <paramref name="end"/>), where position p's middle is at slope × (p + 0.5) + offset of an image of <paramref name="size"/> lines.</summary>
        public static Reach Of(double slope, double offset, int first, int end, int size, bool smooth)
        {
            int count = end - first;
            var from = new int[count];
            var start = new int[count + 1];
            var weights = new float[(int)Math.Min(count * (Math.Max(Math.Abs(slope), 1) + 2), (long)count * size + count)];
            int used = 0;
            for (int i = 0; i < count; i++)
            {
                var (lo, hi, a, b) = Range(slope * (first + i + 0.5) + offset, Math.Abs(slope), size, smooth);
                (from[i], start[i]) = (a, used);
                if (used + b - a > weights.Length)
                {
                    Array.Resize(ref weights, Math.Max(2 * weights.Length, used + b - a));
                }

                double total = b - a == 1 ? 1 : hi - lo;
                for (int k = a; k < b; k++)
                {
                    weights[used++] = b - a == 1 ? 1f : (float)((Math.Min(hi, k + 1) - Math.Max(lo, k)) / total);
                }
            }

            start[count] = used;
            return new Reach(from, start, weights);
        }

        /// <summary>The lines [First, End) under a span <paramref name="reach"/> lines long around <paramref name="middle"/>, and where it begins and ends within the image: always one line at least.</summary>
        public static (double Lo, double Hi, int First, int End) Range(double middle, double reach, int size, bool smooth)
        {
            double half = (smooth ? Math.Max(reach, 1) : reach) / 2;
            double lo = Whole(Math.Clamp(middle - half, 0, size)), hi = Whole(Math.Clamp(middle + half, 0, size));
            if (hi - lo < 1e-6)
            {
                int at = Math.Clamp((int)Math.Floor(middle), 0, size - 1);     // outside the image, or a point in a block
                return (at, at + 1, at, at + 1);
            }

            return (lo, hi, (int)Math.Floor(lo), (int)Math.Ceiling(hi));
        }

        // A line taken by less than a thousandth is not read for it.
        private static double Whole(double v) => Math.Abs(v - Math.Round(v)) < 1e-3 ? Math.Round(v) : v;

        public int From(int i) => _from[i];

        public int Count(int i) => _start[i + 1] - _start[i];

        public ReadOnlySpan<float> Weights(int i) => _weights.AsSpan(_start[i], Count(i));

        /// <summary>Whether two positions take the same lines alike.</summary>
        public bool Alike(int i, int j) => _from[i] == _from[j] && Weights(i).SequenceEqual(Weights(j));

        /// <summary>The first line, and how many, that positions [<paramref name="i0"/>, <paramref name="i1"/>) take.</summary>
        public (int First, int Count) Span(int i0, int i1)
        {
            int first = Math.Min(_from[i0], _from[i1 - 1]), end = Math.Max(_from[i0] + Count(i0), _from[i1 - 1] + Count(i1 - 1));
            return (first, end - first);
        }

        /// <summary>The mean of the values position <paramref name="i"/> takes; values[0] is line <paramref name="first"/>. Four lanes on every processor, so the sums are the same.</summary>
        public float Mean(ReadOnlySpan<float> values, int i, int first)
        {
            var weights = Weights(i);
            var taken = values.Slice(_from[i] - first, weights.Length);
            if (weights.Length == 1)
            {
                return taken[0];
            }

            float sum = 0f;
            int k = 0;
            if (weights.Length >= 8)
            {
                var lanes = Vector128<float>.Zero;
                ref float v = ref MemoryMarshal.GetReference(taken), w = ref MemoryMarshal.GetReference(weights);
                for (; k <= weights.Length - 4; k += 4)
                {
                    lanes += Vector128.LoadUnsafe(ref v, (nuint)k) * Vector128.LoadUnsafe(ref w, (nuint)k);
                }

                sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            }

            for (; k < weights.Length; k++)
            {
                sum += taken[k] * weights[k];
            }

            return sum;
        }
    }

    // An image's channels read where they are: its 8-bit planes through its levels, or its float values.
    private sealed class ImagePlanes
    {
        private readonly ReadOnlyMemory<byte>[]? _planes;
        private readonly float[]? _levels;
        private readonly float _step;      // the levels' even step from 0, or 0 when they are not even
        private readonly float[]? _values;
        private readonly int _size;

        public ImagePlanes(ImageData image)
        {
            (Width, Height, Channels, _size) = (image.Width, image.Height, image.Channels, image.Width * image.Height);
            if (image.TryGetPlanes(out var planes, out var levels))
            {
                (_planes, _levels) = (planes, levels.ToArray());
                float step = _levels.Length == 256 ? _levels[255] / 255f : 0f;
                for (int k = 0; k < _levels.Length; k++)
                {
                    if (Math.Abs(_levels[k] - k * step) > 1e-6f)
                    {
                        step = 0f;
                        break;
                    }
                }

                _step = step;
            }
            else
            {
                _values = image.Pixels;
            }
        }

        public int Width { get; }

        public int Height { get; }

        public int Channels { get; }

        public float At(int channel, int x, int y) => _planes is { } planes ? _levels![planes[channel].Span[y * Width + x]] : _values![channel * _size + y * Width + x];

        /// <summary>As a mask: its value at pixel (x, y) of an image of another size.</summary>
        public float Weight(int x, int y, int width, int height) =>
            At(0, width == Width ? x : (int)((2L * x + 1) * Width / (2L * width)), height == Height ? y : (int)((2L * y + 1) * Height / (2L * height)));

        /// <summary>As a mask: its values, plus <paramref name="least"/>, at pixels [first, first + count) of row <paramref name="row"/> of an image of another size.</summary>
        public void Weights(Span<float> into, int row, int first, int width, int height, float least)
        {
            if (width == Width && height == Height)
            {
                into.Fill(least);
                AddRow(into, 0, row, first, 1f);
                return;
            }

            for (int i = 0; i < into.Length; i++)
            {
                into[i] = Weight(first + i, row, width, height) + least;
            }
        }

        /// <summary>A row's values from column <paramref name="first"/>, times <paramref name="weight"/> (and each its <paramref name="by"/>, when given), added to <paramref name="sums"/>.</summary>
        public void AddRow(Span<float> sums, int channel, int row, int first, float weight, ReadOnlySpan<float> by = default)
        {
            int i = 0;
            if (_planes is not { } planes)
            {
                var values = _values.AsSpan(channel * _size + row * Width + first, sums.Length);
                if (by.IsEmpty)
                {
                    DocumentImageSampler.Add(sums, values, weight);
                    return;
                }

                for (; i < sums.Length; i++)
                {
                    sums[i] += values[i] * by[i] * weight;
                }

                return;
            }

            var bytes = planes[channel].Span.Slice(row * Width + first, sums.Length);
            if (_step == 0f)
            {
                var levels = _levels.AsSpan();
                for (; i < bytes.Length; i++)
                {
                    sums[i] += levels[bytes[i]] * (by.IsEmpty ? 1f : by[i]) * weight;
                }

                return;
            }

            // Lane by lane the same sums as one at a time: a byte is a float exactly, times the row's weight a level.
            float each = _step * weight;
            if (Vector.IsHardwareAccelerated)
            {
                var steps = new Vector<float>(each);
                int lanes = Vector<float>.Count;
                for (; i <= bytes.Length - Vector<byte>.Count; i += Vector<byte>.Count)
                {
                    Vector.Widen(new Vector<byte>(bytes[i..]), out var low, out var high);
                    Vector.Widen(low, out var a, out var b);
                    Vector.Widen(high, out var c, out var d);
                    Add(sums[i..], a, steps, by, i);
                    Add(sums[(i + lanes)..], b, steps, by, i + lanes);
                    Add(sums[(i + 2 * lanes)..], c, steps, by, i + 2 * lanes);
                    Add(sums[(i + 3 * lanes)..], d, steps, by, i + 3 * lanes);
                }
            }

            for (; i < bytes.Length; i++)
            {
                float added = bytes[i] * each;
                sums[i] += by.IsEmpty ? added : added * by[i];
            }
        }

        private static void Add(Span<float> sums, Vector<uint> bytes, Vector<float> steps, ReadOnlySpan<float> by, int from)
        {
            var added = Vector.ConvertToSingle(Vector.AsVectorInt32(bytes)) * steps;
            (new Vector<float>(sums) + (by.IsEmpty ? added : added * new Vector<float>(by[from..]))).CopyTo(sums);
        }
    }
}
