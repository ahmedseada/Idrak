// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using Idrak.Abstraction.Devices;

namespace Idrak.Vision;

/// <summary>Which ink of a page counts.</summary>
internal enum InkKind
{
    /// <summary>Everything darker than the paper, in any colour.</summary>
    Any,

    /// <summary>Coloured ink only (a blue pen over black print).</summary>
    Coloured,

    /// <summary>Black and grey ink only.</summary>
    Dark,
}

/// <summary>
/// A page as its ink: how far each pixel is from the paper around it, 0 (paper) to 255 (black), one byte a pixel, whatever
/// the paper's colour and however unevenly it is lit. The paper is measured in tiles (each channel's bright level), a tile
/// covered by ink taking its neighbours', and read between the tiles' middles; a pixel's ink is the channel darkest
/// against the paper, so a coloured pen counts as fully as a black one. The bytes are pooled: dispose the page.
/// </summary>
internal sealed class InkPage : IDisposable
{
    private byte[] _ink;

    private InkPage(byte[] ink, int width, int height) => (_ink, Width, Height) = (ink, width, height);

    public int Width { get; }

    public int Height { get; }

    /// <summary>The ink, row by row.</summary>
    public ReadOnlySpan<byte> Ink => _ink.AsSpan(0, Width * Height);

    /// <summary>The pooled array the ink is at the start of (for the warp, which takes arrays).</summary>
    public byte[] Array => _ink;

    public ReadOnlySpan<byte> Row(int y) => _ink.AsSpan(y * Width, Width);

    /// <summary>The ink of <paramref name="image"/> (grey, or its first three channels).</summary>
    public static InkPage Of(ImageData image, InkKind kind = InkKind.Any)
    {
        int width = image.Width, height = image.Height, channels = image.Channels >= 3 ? 3 : 1;
        var planes = Planes(image, channels, out var rented);
        byte[] ink = ArrayPool<byte>.Shared.Rent(width * height);
        try
        {
            var paper = new Paper(planes, width, height);
            HostParallel.For(height, Math.Max(1, (1 << 15) / width), (first, last) =>
            {
                // Each channel's paper along the row, then the row's ink, channel after channel.
                float[] level = ArrayPool<float>.Shared.Rent(width), least = ArrayPool<float>.Shared.Rent(width);
                try
                {
                    for (int y = first; y < last; y++)
                    {
                        var row = ink.AsSpan(y * width, width);
                        for (int c = 0; c < channels; c++)
                        {
                            paper.Row(c, y, level.AsSpan(0, width));
                            Cover(planes[c].Span.Slice(y * width, width), level, row, c == 0);
                            if (kind != InkKind.Any)
                            {
                                Least(planes[c].Span.Slice(y * width, width), level, least, c == 0);
                            }
                        }

                        if (kind != InkKind.Any)
                        {
                            // Coloured ink is at least a quarter less in its lightest channel than in its darkest.
                            for (int x = 0; x < width; x++)
                            {
                                bool coloured = channels == 3 && least[x] < 0.75f * row[x];
                                row[x] = coloured == (kind == InkKind.Coloured) ? row[x] : (byte)0;
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(level);
                    ArrayPool<float>.Shared.Return(least);
                }
            });
            return new InkPage(ink, width, height);
        }
        catch
        {
            ArrayPool<byte>.Shared.Return(ink);
            throw;
        }
        finally
        {
            foreach (byte[] plane in rented)
            {
                ArrayPool<byte>.Shared.Return(plane);
            }
        }
    }

    // A row's ink in one channel, 255 (paper - value) / paper, kept where it is more than the channels before it gave.
    private static void Cover(ReadOnlySpan<byte> values, ReadOnlySpan<float> paper, Span<byte> ink, bool first)
    {
        for (int x = 0; x < values.Length; x++)
        {
            float p = paper[x], v = (p - values[x]) * (255f / p) + 0.5f;
            byte b = v <= 0f ? (byte)0 : v >= 255f ? (byte)255 : (byte)v;
            ink[x] = first || b > ink[x] ? b : ink[x];
        }
    }

    // The least any channel gives, for telling coloured ink from dark.
    private static void Least(ReadOnlySpan<byte> values, ReadOnlySpan<float> paper, Span<float> least, bool first)
    {
        for (int x = 0; x < values.Length; x++)
        {
            float v = Math.Max(0f, (paper[x] - values[x]) * (255f / paper[x]));
            least[x] = first ? v : Math.Min(least[x], v);
        }
    }

    /// <summary>The first <paramref name="channels"/> channels of <paramref name="image"/> as 8-bit levels: its own planes, or pooled copies (<paramref name="rented"/>, the caller gives them back).</summary>
    internal static ReadOnlyMemory<byte>[] Planes(ImageData image, int channels, out List<byte[]> rented)
    {
        rented = [];
        int size = image.Width * image.Height;
        if (image.TryGetPlanes(out var own, out var levels) && Even(levels.Span))
        {
            return [.. own.Take(channels)];
        }

        var planes = new ReadOnlyMemory<byte>[channels];
        var pixels = image.Pixels;
        for (int c = 0; c < channels; c++)
        {
            byte[] plane = ArrayPool<byte>.Shared.Rent(size);
            rented.Add(plane);
            int start = c * size, width = image.Width;
            HostParallel.For(image.Height, Math.Max(1, (1 << 15) / width), (first, last) =>
            {
                for (int i = first * width; i < last * width; i++)
                {
                    plane[i] = (byte)Math.Clamp((int)(pixels[start + i] * 255f + 0.5f), 0, 255);
                }
            });
            planes[c] = plane.AsMemory(0, size);
        }

        return planes;
    }

    // Whether a plane's levels are the bytes over 255, as images are read.
    private static bool Even(ReadOnlySpan<float> levels)
    {
        for (int k = 0; k < levels.Length; k++)
        {
            if (Math.Abs(levels[k] - k / 255f) > 1f / 1024)
            {
                return false;
            }
        }

        return true;
    }

    public void Dispose()
    {
        if (_ink.Length > 0)
        {
            ArrayPool<byte>.Shared.Return(_ink);
            _ink = [];
        }
    }

    // The paper's level in each channel, measured in tiles and read between their middles.
    private sealed class Paper
    {
        private readonly int _tile, _across, _down;
        private readonly float[][] _levels;

        public Paper(ReadOnlyMemory<byte>[] planes, int width, int height)
        {
            // Tiles of about a fortieth of the page's shorter side: wider than a stroke, narrower than a shadow.
            _tile = Math.Clamp(Math.Min(width, height) / 40, 8, 256);
            _across = Math.Max(1, (width + _tile / 2) / _tile);
            _down = Math.Max(1, (height + _tile / 2) / _tile);
            _levels = new float[planes.Length][];
            for (int c = 0; c < planes.Length; c++)
            {
                _levels[c] = Measure(planes[c], width, height);
            }
        }

        private float[] Measure(ReadOnlyMemory<byte> plane, int width, int height)
        {
            var bright = new float[_across * _down];
            int step = Math.Max(1, _tile / 32);                                // about a thousand samples a tile
            HostParallel.For(_down, 1, (first, last) =>
            {
                Span<int> histogram = stackalloc int[256];
                var values = plane.Span;
                for (int j = first; j < last; j++)
                {
                    int top = j * _tile, bottom = j == _down - 1 ? height : Math.Min(height, top + _tile);
                    for (int i = 0; i < _across; i++)
                    {
                        int left = i * _tile, right = i == _across - 1 ? width : Math.Min(width, left + _tile);
                        histogram.Clear();
                        int count = 0;
                        for (int y = top; y < bottom; y += step)
                        {
                            var row = values.Slice(y * width, width);
                            for (int x = left; x < right; x += step)
                            {
                                histogram[row[x]]++;
                                count++;
                            }
                        }

                        // The level a sixth of the tile is brighter than: paper, unless ink covers nearly all of it.
                        int above = count / 6, level = 255;
                        while (level > 0 && (above -= histogram[level]) >= 0)
                        {
                            level--;
                        }

                        bright[j * _across + i] = Math.Max(1, level);
                    }
                }
            });

            // A tile much darker than one beside it is covered by ink: it takes the mean of its brighter neighbours.
            var cleaned = (float[])bright.Clone();
            var smooth = new float[bright.Length];
            for (int j = 0; j < _down; j++)
            {
                for (int i = 0; i < _across; i++)
                {
                    float own = bright[j * _across + i], most = own, sum = 0;
                    int brighter = 0;
                    Around(i, j, k => most = Math.Max(most, bright[k]));
                    if (own < 0.6f * most)
                    {
                        Around(i, j, k =>
                        {
                            if (bright[k] >= 0.6f * most)
                            {
                                sum += bright[k];
                                brighter++;
                            }
                        });
                        cleaned[j * _across + i] = sum / brighter;
                    }
                }
            }

            for (int j = 0; j < _down; j++)
            {
                for (int i = 0; i < _across; i++)
                {
                    float sum = 0;
                    int count = 0;
                    Around(i, j, k =>
                    {
                        sum += cleaned[k];
                        count++;
                    });
                    smooth[j * _across + i] = sum / count;
                }
            }

            return smooth;
        }

        // A tile and those around it.
        private void Around(int i, int j, Action<int> tile)
        {
            for (int b = Math.Max(0, j - 1); b <= Math.Min(_down - 1, j + 1); b++)
            {
                for (int a = Math.Max(0, i - 1); a <= Math.Min(_across - 1, i + 1); a++)
                {
                    tile(b * _across + a);
                }
            }
        }

        // The paper along row `y` of channel `c`, between the middles of the tiles around it (at least 1).
        public void Row(int c, int y, Span<float> level)
        {
            var levels = _levels[c];
            float v = (y + 0.5f) / _tile - 0.5f;
            int j = Math.Clamp((int)MathF.Floor(v), 0, Math.Max(0, _down - 2)), below = Math.Min(_down - 1, j + 1);
            float fy = Math.Clamp(v - j, 0f, 1f);
            int x = 0;
            for (int i = -1; i < _across; i++)
            {
                // From the middle of tile i to the next one's (the first and last tiles' levels out to the edges).
                int end = i == _across - 1 ? level.Length : Math.Min(level.Length, (int)((i + 1.5f) * _tile));
                int a = Math.Max(0, i), b = Math.Min(_across - 1, i + 1);
                float left = levels[j * _across + a] + (levels[below * _across + a] - levels[j * _across + a]) * fy;
                float right = levels[j * _across + b] + (levels[below * _across + b] - levels[j * _across + b]) * fy;
                float slope = (right - left) / _tile, start = left - slope * ((i + 0.5f) * _tile - 0.5f);
                for (; x < end; x++)
                {
                    level[x] = start + slope * x;
                }
            }
        }
    }
}
