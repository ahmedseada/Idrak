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
    private long _used, _made = GC.GetTotalAllocatedBytes();
    private int _full = GC.CollectionCount(GC.MaxGeneration);

    private long Limit { get; } = Math.Max(1, limit);

    // Waits for room for this many bytes and takes it.
    private void Take(long bytes)
    {
        lock (_gate)
        {
            while (_used > 0 && _used + bytes > Limit)
            {
                Monitor.Wait(_gate);
            }

            _used += bytes;

            // The pixels of pages already measured lie in the heap until it is collected, which may be long where the machine
            // has much memory free: once as much as the limit was made since the last full collection, another is started
            // beside the work, so the limit bounds them too.
            int full = GC.CollectionCount(GC.MaxGeneration);
            long made = GC.GetTotalAllocatedBytes();
            if (full != _full)
            {
                (_full, _made) = (full, made);
            }
            else if (made - _made > Limit)
            {
                _made = made;
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: false);
            }
        }
    }

    private void Give(long bytes)
    {
        lock (_gate)
        {
            _used -= bytes;
            Monitor.PulseAll(_gate);
        }
    }

    private static long Bytes(long pixels, int channels) => Math.Max(1, pixels) * Math.Max(1, channels) * BytesAPixel;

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
            long bytes = Bytes(Size, Channels);
            memory.Take(bytes);
            _held += bytes;
            return make();
        }

        /// <summary>
        /// What <paramref name="make"/> works out from <paramref name="pixels"/> other pixels, which are held only meanwhile:
        /// before the page's own are taken, since a page that held some while it waits for more could wait for ever.
        /// </summary>
        public T Meanwhile<T>(long pixels, Func<T> make)
        {
            long bytes = Bytes(pixels, Channels);
            memory.Take(bytes);
            try
            {
                return make();
            }
            finally
            {
                memory.Give(bytes);
            }
        }

        public void Dispose()
        {
            if (_held == 0)
            {
                return;
            }

            memory.Give(_held);
            _held = 0;
        }
    }
}
