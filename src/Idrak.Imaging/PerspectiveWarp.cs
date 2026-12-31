// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Perspective and resampling, shared: the homography that takes four points to four others (<see cref="Homography"/>) or
/// many points as nearly as it can to theirs (<see cref="Fit"/>), and images warped through a map from each output pixel
/// back into the input (bilinear, rows walked in order and spread over the cores). The scan transforms bend and turn pages
/// with them, the document drawer places images by their matrix with the same map, and a filled glyph sheet is
/// straightened by them.
/// </summary>
public static class PerspectiveWarp
{
    /// <summary>
    /// The homography taking the four points <paramref name="from"/> to <paramref name="to"/> (x, y pairs), as 9 numbers
    /// row by row, the last 1; not finite when three of the points lie on a line.
    /// </summary>
    /// <exception cref="ArgumentException">Not four points each.</exception>
    public static double[] Homography(double[] from, double[] to)
    {
        ArgumentNullException.ThrowIfNull(from);
        ArgumentNullException.ThrowIfNull(to);
        if (from.Length != 8 || to.Length != 8)
        {
            throw new ArgumentException($"A homography takes four points to four others: 8 numbers each, not {from.Length} and {to.Length}.", nameof(from));
        }

        var m = new double[8, 9];
        for (int k = 0; k < 4; k++)
        {
            double x = from[2 * k], y = from[2 * k + 1], u = to[2 * k], v = to[2 * k + 1];
            double[] r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y, u];
            double[] r2 = [0, 0, 0, x, y, 1, -v * x, -v * y, v];
            for (int j = 0; j < 9; j++)
            {
                m[2 * k, j] = r1[j];
                m[2 * k + 1, j] = r2[j];
            }
        }

        // Gaussian elimination with partial pivoting.
        for (int col = 0; col < 8; col++)
        {
            int pivot = col;
            for (int r = col + 1; r < 8; r++)
            {
                if (Math.Abs(m[r, col]) > Math.Abs(m[pivot, col]))
                {
                    pivot = r;
                }
            }

            for (int j = 0; j < 9; j++)
            {
                (m[col, j], m[pivot, j]) = (m[pivot, j], m[col, j]);
            }

            for (int r = 0; r < 8; r++)
            {
                if (r == col)
                {
                    continue;
                }

                double f = m[r, col] / m[col, col];
                for (int j = col; j < 9; j++)
                {
                    m[r, j] -= f * m[col, j];
                }
            }
        }

        var h = new double[9];
        for (int i = 0; i < 8; i++)
        {
            h[i] = m[i, 8] / m[i, i];
        }

        h[8] = 1;
        return h;
    }

    /// <summary>
    /// The homography that takes the points <paramref name="from"/> as nearly as it can to <paramref name="to"/> (x, y
    /// pairs, four or more; the least squares of the distances), found from the homography <paramref name="start"/> nearby
    /// in a few steps (Gauss-Newton), as 9 numbers row by row, the last 1. <paramref name="start"/> itself when the points
    /// do not fix one.
    /// </summary>
    /// <exception cref="ArgumentException">Fewer than four points, or not as many on both sides.</exception>
    public static double[] Fit(ReadOnlySpan<double> from, ReadOnlySpan<double> to, double[] start)
    {
        ArgumentNullException.ThrowIfNull(start);
        if (from.Length < 8 || from.Length % 2 != 0 || from.Length != to.Length || start.Length != 9)
        {
            throw new ArgumentException($"A homography is fitted to four points or more, x and y each, from a homography of 9 numbers; not to {from.Length} and {to.Length} numbers from {start.Length}.", nameof(from));
        }

        // Scaled to about one around the middle, so the normal equations are well conditioned.
        var (fx, fy, fs) = Scale(from);
        var (tx, ty, ts) = Scale(to);
        double[] h = Times(Times([ts, 0, -ts * tx, 0, ts, -ts * ty, 0, 0, 1], start), [1 / fs, 0, fx, 0, 1 / fs, fy, 0, 0, 1]);
        if (!Normalise(h))
        {
            return start;
        }

        var normal = new double[8, 9];
        Span<double> ru = stackalloc double[8], rv = stackalloc double[8];
        for (int step = 0; step < 6; step++)
        {
            Array.Clear(normal);
            for (int i = 0; i < from.Length; i += 2)
            {
                double x = (from[i] - fx) * fs, y = (from[i + 1] - fy) * fs, u = (to[i] - tx) * ts, v = (to[i + 1] - ty) * ts;
                double d = h[6] * x + h[7] * y + 1, px = (h[0] * x + h[1] * y + h[2]) / d, py = (h[3] * x + h[4] * y + h[5]) / d;
                (ru[0], ru[1], ru[2], ru[3], ru[4], ru[5], ru[6], ru[7]) = (x / d, y / d, 1 / d, 0, 0, 0, -px * x / d, -px * y / d);
                (rv[0], rv[1], rv[2], rv[3], rv[4], rv[5], rv[6], rv[7]) = (0, 0, 0, x / d, y / d, 1 / d, -py * x / d, -py * y / d);
                double eu = u - px, ev = v - py;
                for (int a = 0; a < 8; a++)
                {
                    for (int b = 0; b < 8; b++)
                    {
                        normal[a, b] += ru[a] * ru[b] + rv[a] * rv[b];
                    }

                    normal[a, 8] += ru[a] * eu + rv[a] * ev;
                }
            }

            if (!Solve(normal))
            {
                return start;
            }

            double change = 0;
            for (int a = 0; a < 8; a++)
            {
                h[a] += normal[a, 8];
                change = Math.Max(change, Math.Abs(normal[a, 8]));
            }

            if (change < 1e-10)
            {
                break;
            }
        }

        h = Times(Times([1 / ts, 0, tx, 0, 1 / ts, ty, 0, 0, 1], h), [fs, 0, -fs * fx, 0, fs, -fs * fy, 0, 0, 1]);
        return Normalise(h) ? h : start;
    }

    /// <summary>Where <paramref name="homography"/> (9 numbers, row by row) takes the point (<paramref name="x"/>, <paramref name="y"/>).</summary>
    public static (double X, double Y) Apply(double[] homography, double x, double y)
    {
        ArgumentNullException.ThrowIfNull(homography);
        double d = homography[6] * x + homography[7] * y + homography[8];
        return ((homography[0] * x + homography[1] * y + homography[2]) / d, (homography[3] * x + homography[4] * y + homography[5]) / d);
    }

    // The points' middle, and the scale that brings them to about one from it.
    private static (double X, double Y, double Scale) Scale(ReadOnlySpan<double> points)
    {
        double x = 0, y = 0;
        for (int i = 0; i < points.Length; i += 2)
        {
            x += points[i];
            y += points[i + 1];
        }

        (x, y) = (x * 2 / points.Length, y * 2 / points.Length);
        double most = 0;
        for (int i = 0; i < points.Length; i += 2)
        {
            most = Math.Max(most, Math.Max(Math.Abs(points[i] - x), Math.Abs(points[i + 1] - y)));
        }

        return (x, y, most > 0 ? 1 / most : 1);
    }

    // Two 3 x 3 matrices multiplied.
    private static double[] Times(double[] a, double[] b)
    {
        var c = new double[9];
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
            }
        }

        return c;
    }

    // Divided so its last number is 1; false when it cannot be, or holds a number that is not finite.
    private static bool Normalise(double[] h)
    {
        double last = h[8];
        for (int i = 0; i < 9; i++)
        {
            h[i] /= last;
            if (!double.IsFinite(h[i]))
            {
                return false;
            }
        }

        return true;
    }

    // Gauss-Jordan with partial pivoting on 8 equations, their right side in the last column, which becomes the solution.
    private static bool Solve(double[,] m)
    {
        for (int col = 0; col < 8; col++)
        {
            int pivot = col;
            for (int r = col + 1; r < 8; r++)
            {
                pivot = Math.Abs(m[r, col]) > Math.Abs(m[pivot, col]) ? r : pivot;
            }

            if (Math.Abs(m[pivot, col]) < 1e-14)
            {
                return false;
            }

            for (int j = 0; j < 9; j++)
            {
                (m[col, j], m[pivot, j]) = (m[pivot, j], m[col, j]);
            }

            double lead = m[col, col];
            for (int j = col; j < 9; j++)
            {
                m[col, j] /= lead;
            }

            for (int r = 0; r < 8; r++)
            {
                double f = m[r, col];
                if (r == col || f == 0)
                {
                    continue;
                }

                for (int j = col; j < 9; j++)
                {
                    m[r, j] -= f * m[col, j];
                }
            }
        }

        return true;
    }

    /// <summary>Each output pixel sampled (bilinear) where <paramref name="map"/> takes it in the input; outside the input, the fill.</summary>
    internal static ImageData Warp(ImageData image, double[] map, int? fill) => WarpRows(image, (y, sxs, sys) =>
    {
        for (int x = 0; x < sxs.Length; x++)
        {
            double d = map[6] * x + map[7] * y + map[8];
            sxs[x] = (map[0] * x + map[1] * y + map[2]) / d;
            sys[x] = (map[3] * x + map[4] * y + map[5]) / d;
        }
    }, fill);

    /// <summary>
    /// Each output pixel sampled (bilinear) where <paramref name="map"/> says, row by row (it fills a row's source x and
    /// y); outside the image, the fill (the paper's level unless given).
    /// </summary>
    internal static ImageData WarpRows(ImageData image, Action<int, double[], double[]> map, int? fill)
    {
        var planes = PillowImageOps.Bytes(image);
        int w = image.Width, h = image.Height, channels = planes.Length;
        var fills = ScanImageOps.Fills(planes, w * h, fill);
        var output = new byte[channels][];
        for (int c = 0; c < channels; c++)
        {
            output[c] = GC.AllocateUninitializedArray<byte>(w * h);
        }

        WarpPlanes(planes, w, h, output, w, h, map, fills);
        return PillowImageOps.FromBytes(output, h, w);
    }

    /// <summary>
    /// Planes of <paramref name="w"/> x <paramref name="h"/> 8-bit levels sampled (bilinear) into planes of
    /// <paramref name="width"/> x <paramref name="height"/>, where <paramref name="map"/> says, row by row: it is given the
    /// output row and fills in each of its pixels' source x and y (the middle of a pixel is a whole number). Outside the
    /// input a plane has its level in <paramref name="fills"/>. The arrays may be longer than the planes (pooled ones).
    /// </summary>
    /// <exception cref="ArgumentException">An array shorter than its plane, or not as many planes, outputs and fills.</exception>
    public static void WarpPlanes(IReadOnlyList<byte[]> planes, int w, int h, IReadOnlyList<byte[]> output, int width, int height, Action<int, double[], double[]> map, byte[] fills)
    {
        ArgumentNullException.ThrowIfNull(planes);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(map);
        ArgumentNullException.ThrowIfNull(fills);
        int channels = planes.Count;
        if (output.Count != channels || fills.Length != channels || planes.Any(p => p.Length < (long)w * h) || output.Any(p => p.Length < (long)width * height))
        {
            throw new ArgumentException($"{channels} planes of {w} x {h} are warped into as many planes of {width} x {height}, each with its fill.", nameof(planes));
        }

        HostParallel.For(height, ScanImageOps.Grain(width), (first, last) =>
        {
            // Each row's source places once (the corner index, or -1 where a neighbour is off the image), then each
            // plane along the row.
            var index = new int[width];
            var fxs = new float[width];
            var fys = new float[width];
            var xs = new int[width];
            var ys = new int[width];
            var sxs = new double[width];
            var sys = new double[width];
            for (int y = first; y < last; y++)
            {
                map(y, sxs, sys);
                for (int x = 0; x < width; x++)
                {
                    double sx = sxs[x], sy = sys[x];
                    int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
                    fxs[x] = (float)(sx - x0);
                    fys[x] = (float)(sy - y0);
                    xs[x] = x0;
                    ys[x] = y0;
                    index[x] = x0 >= 0 && y0 >= 0 && x0 < w - 1 && y0 < h - 1 ? y0 * w + x0 : -1;
                }

                for (int c = 0; c < channels; c++)
                {
                    var p = planes[c];
                    var row = output[c].AsSpan(y * width, width);
                    byte f = fills[c];
                    for (int x = 0; x < width; x++)
                    {
                        int i = index[x];
                        float v00, v10, v01, v11;
                        if (i >= 0)
                        {
                            (v00, v10, v01, v11) = (p[i], p[i + 1], p[i + w], p[i + w + 1]);
                        }
                        else
                        {
                            int x0 = xs[x], y0 = ys[x];
                            v00 = At(p, w, h, x0, y0, f);
                            v10 = At(p, w, h, x0 + 1, y0, f);
                            v01 = At(p, w, h, x0, y0 + 1, f);
                            v11 = At(p, w, h, x0 + 1, y0 + 1, f);
                        }

                        float fx = fxs[x];
                        float top = v00 + (v10 - v00) * fx, bottom = v01 + (v11 - v01) * fx;
                        row[x] = (byte)(top + (bottom - top) * fys[x] + 0.5f);
                    }
                }
            }
        });
    }

    internal static float At(byte[] plane, int w, int h, int x, int y, byte fill) =>
        (uint)x < (uint)w && (uint)y < (uint)h ? plane[y * w + x] : fill;
}
