// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// The memory the pixels of pages being measured may take together: a page waits for room before its pixels are made, and
/// gives it back when it is done. A page larger than all of it waits until no other holds any, so every page is measured.
/// </summary>
internal sealed class PixelMemory(long limit)
{
    // What a pixel of one channel costs while it is worked on: the decoded byte, the grey one, and a measure's own copy of
    // four bytes.
    private const int BytesAPixel = 6;

    private readonly object _gate = new();
    private long _used;

    private long Limit { get; } = Math.Max(1, limit);

    /// <summary>The room for one page of <paramref name="pixels"/> pixels (a page read later says how many: <see cref="Page.Size"/>).</summary>
    public Page For(long pixels, int channels) => new(this) { Size = pixels, Channels = channels };

    /// <summary>One page's room.</summary>
    public sealed class Page(PixelMemory memory) : IDisposable
    {
        private long _held;

        public long Size { get; set; }

        public int Channels { get; set; }

        /// <summary>The pixels <paramref name="make"/> gives, made once there is room for them.</summary>
        public ImageData Take(Func<ImageData> make)
        {
            long bytes = Math.Max(1, Size) * Math.Max(1, Channels) * BytesAPixel;
            lock (memory._gate)
            {
                while (memory._used > 0 && memory._used + bytes > memory.Limit)
                {
                    Monitor.Wait(memory._gate);
                }

                memory._used += bytes;
                _held += bytes;
            }

            return make();
        }

        public void Dispose()
        {
            if (_held == 0)
            {
                return;
            }

            lock (memory._gate)
            {
                memory._used -= _held;
                _held = 0;
                Monitor.PulseAll(memory._gate);
            }
        }
    }
}
