// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>
/// JBIG2's arithmetic-coded bitmaps (T.88, 6.2 and 6.3): each pixel decided under a context of the ones around it, in its
/// own bitmap (generic regions) and in the bitmap it refines. Both leave the bitmap white from the row where the data has
/// run out, and say so by returning false.
/// </summary>
internal static class Jbig2Regions
{
    /// <summary>The bytes of ones a decoder may read past its data before that data counts as cut short.</summary>
    public const int Slack = 64;

    private static readonly byte[] NoRow = new byte[4096];

    /// <summary>The contexts a generic region's template takes.</summary>
    public static int Contexts(int template) => template switch { 0 => 1 << 16, 1 => 1 << 13, _ => 1 << 10 };

    /// <summary>The contexts a refinement's template takes.</summary>
    public static int RefinementContexts(int template) => template == 0 ? 1 << 13 : 1 << 10;

    /// <summary>The adaptive pixels' usual places (x, y in turns): four for template 0, one for the others.</summary>
    public static ReadOnlySpan<sbyte> UsualPixels(int template) => template switch
    {
        0 => [3, -1, -3, -1, 2, -2, -2, -2],
        1 => [3, -1],
        _ => [2, -1],
    };

    /// <summary>The usual places of a refinement's two adaptive pixels.</summary>
    public static ReadOnlySpan<sbyte> UsualRefinement => [-1, -1, -1, -1];

    /// <summary>
    /// A generic region into <paramref name="target"/> (white before): <paramref name="pixels"/> places the adaptive
    /// pixels, <paramref name="typical"/> lets a row say it repeats the one above, <paramref name="skip"/> marks pixels
    /// that are not coded.
    /// </summary>
    public static bool Generic(ref MqDecoder mq, Span<byte> contexts, Jbig2Bitmap target, int template, ReadOnlySpan<sbyte> pixels, bool typical, Jbig2Bitmap? skip = null)
    {
        if (target.Width == 0 || target.Height == 0)
        {
            return true;
        }

        contexts = contexts[..Contexts(template)];
        bool usual = skip is null && pixels.SequenceEqual(UsualPixels(template));
        return template switch
        {
            0 => usual ? Rows<Template0>(ref mq, contexts, target, typical) : MovedRows<Template0>(ref mq, contexts, target, pixels, typical, skip),
            1 => usual ? Rows<Template1>(ref mq, contexts, target, typical) : MovedRows<Template1>(ref mq, contexts, target, pixels, typical, skip),
            2 => usual ? Rows<Template2>(ref mq, contexts, target, typical) : MovedRows<Template2>(ref mq, contexts, target, pixels, typical, skip),
            _ => usual ? Rows<Template3>(ref mq, contexts, target, typical) : MovedRows<Template3>(ref mq, contexts, target, pixels, typical, skip),
        };
    }

    /// <summary>
    /// A refinement of <paramref name="reference"/> (its pixel (x - dx, y - dy) under this one's (x, y)) into
    /// <paramref name="target"/>; <paramref name="pixels"/> places template 0's two adaptive pixels.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool Refine(ref MqDecoder mq, Span<byte> contexts, Jbig2Bitmap target, Jbig2Bitmap reference, int dx, int dy, int template, ReadOnlySpan<sbyte> pixels, bool typical)
    {
        int w = target.Width, h = target.Height;
        contexts = contexts[..RefinementContexts(template)];
        bool moved = template == 0 && !pixels.SequenceEqual(UsualRefinement);
        uint typicalContext = template == 0 ? 0x100u : 0x080u;
        ref byte cx = ref MemoryMarshal.GetReference(contexts);
        ref uint states = ref MqDecoder.States;
        ulong c = mq.C;
        uint a = mq.A, same = 0;
        int next = mq.Next, y = 0;
        for (; y < h && mq.PastEnd <= Slack; y++)
        {
            if (typical)
            {
                same ^= MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)typicalContext));
            }

            // Three pixels at a time of the rows around: the one above here, and the reference's three.
            var row = target.Row(y);
            var up = Row(target, y - 1);
            ReadOnlySpan<byte> r0 = Row(reference, (long)y - dy - 1), r1 = Row(reference, (long)y - dy), r2 = Row(reference, (long)y - dy + 1);
            long rx = -(long)dx;
            uint u = Pixel(up, 0) << 1 | Pixel(up, 1);
            uint w0 = Window(r0, rx), w1 = Window(r1, rx), w2 = Window(r2, rx), left = 0;
            for (int x = 0; x < w; x++, rx++)
            {
                uint d;
                if (same != 0 && w0 == w1 && w1 == w2 && w1 is (0 or 7))
                {
                    d = w1 & 1;
                }
                else
                {
                    uint context = template == 0
                        ? left | u << 1 | w2 << 4 | w1 << 7 | w0 << 10
                        : left | u << 1 | (w2 & 3) << 4 | w1 << 6 | (w0 >> 1 & 1) << 9;
                    if (moved)
                    {
                        context = context & ~0x1008u | target[x + pixels[0], y + pixels[1]] << 3
                            | reference[Within(rx + pixels[2]), Within((long)y - dy + pixels[3])] << 12;
                    }

                    d = MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)context));
                }

                row[x >> 3] |= (byte)(d << (7 - (x & 7)));
                left = d;
                u = (u << 1 | Pixel(up, x + 2)) & 7;
                w0 = (w0 << 1 | Pixel(r0, rx + 2)) & 7;
                w1 = (w1 << 1 | Pixel(r1, rx + 2)) & 7;
                w2 = (w2 << 1 | Pixel(r2, rx + 2)) & 7;
            }
        }

        (mq.C, mq.A, mq.Next) = (c, a, next);
        return y == h;

        static ReadOnlySpan<byte> Row(Jbig2Bitmap bitmap, long y) => y >= 0 && y < bitmap.Height ? bitmap.Row((int)y) : default;

        // Rows are padded with zeros to whole bytes, so a pixel past the width but in the row's bytes reads as white too.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static uint Pixel(ReadOnlySpan<byte> row, long x)
        {
            ulong at = (ulong)x >> 3;
            return at < (uint)row.Length ? (uint)row[(int)at] >> (7 - (int)(x & 7)) & 1 : 0;
        }

        static uint Window(ReadOnlySpan<byte> row, long x) => Pixel(row, x - 1) << 2 | Pixel(row, x) << 1 | Pixel(row, x + 1);

        static int Within(long at) => at is >= 0 and <= int.MaxValue ? (int)at : -1;
    }

    /// <summary>
    /// A template of T.88's figures 3 to 6 as the context's bits: the pixels of this row lowest, then the row above, then
    /// the one two above, each group's nearest pixel to the right lowest (the adaptive pixels at their usual places close
    /// the groups up).
    /// </summary>
    private interface ITemplate
    {
        /// <summary>The bits kept when the context moves a pixel on (all but each group's highest).</summary>
        static abstract uint Keep { get; }

        /// <summary>The lowest bit of the row above's group, and how far ahead of the pixel it stands.</summary>
        static abstract int Above { get; }

        static abstract int AboveAhead { get; }

        /// <summary>The same for the row two above (a bit past the context when the template takes none of it).</summary>
        static abstract int Higher { get; }

        static abstract int HigherAhead { get; }

        /// <summary>The context that codes whether a row repeats the one above.</summary>
        static abstract uint Typical { get; }

        /// <summary>The adaptive pixels' bits, a byte each from the lowest.</summary>
        static abstract uint Adaptive { get; }
    }

    private readonly struct Template0 : ITemplate
    {
        public static uint Keep => 0x7BF7;
        public static int Above => 4;
        public static int AboveAhead => 3;
        public static int Higher => 11;
        public static int HigherAhead => 2;
        public static uint Typical => 0x9B25;
        public static uint Adaptive => 0x0F0B0A04;
    }

    private readonly struct Template1 : ITemplate
    {
        public static uint Keep => 0x0EFB;
        public static int Above => 3;
        public static int AboveAhead => 3;
        public static int Higher => 9;
        public static int HigherAhead => 2;
        public static uint Typical => 0x0795;
        public static uint Adaptive => 3;
    }

    private readonly struct Template2 : ITemplate
    {
        public static uint Keep => 0x01BD;
        public static int Above => 2;
        public static int AboveAhead => 2;
        public static int Higher => 7;
        public static int HigherAhead => 1;
        public static uint Typical => 0x00E5;
        public static uint Adaptive => 2;
    }

    private readonly struct Template3 : ITemplate
    {
        public static uint Keep => 0x01F7;
        public static int Above => 4;
        public static int AboveAhead => 2;
        public static int Higher => 31;
        public static int HigherAhead => 0;
        public static uint Typical => 0x0195;
        public static uint Adaptive => 4;
    }

    // The adaptive pixels at their usual places: the context slides along the three rows, a byte of each at a time.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool Rows<T>(ref MqDecoder mq, Span<byte> contexts, Jbig2Bitmap target, bool typical)
        where T : struct, ITemplate
    {
        int w = target.Width, h = target.Height, stride = target.Stride;
        var bitmap = target.Pixels;
        ReadOnlySpan<byte> none = stride <= NoRow.Length ? NoRow.AsSpan(0, stride) : new byte[stride];
        ref byte cx = ref MemoryMarshal.GetReference(contexts);
        ref uint states = ref MqDecoder.States;
        ulong c = mq.C;
        uint a = mq.A, same = 0;
        int next = mq.Next, y = 0;
        for (; y < h && mq.PastEnd <= Slack; y++)
        {
            var row = bitmap.Slice(y * stride, stride);
            var up = y > 0 ? bitmap.Slice((y - 1) * stride, stride) : none;
            if (typical)
            {
                same ^= MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)T.Typical));
                if (same != 0)
                {
                    up.CopyTo(row);
                    continue;
                }
            }

            var higher = y > 1 ? bitmap.Slice((y - 2) * stride, stride) : none;
            uint u = up[0], v = higher[0];                                              // the byte the pixels are under, and later the one before it too
            uint context = Shifted(u, T.Above + T.AboveAhead - 7) & ~0u << T.Above;
            if (T.Higher < 16)
            {
                context |= Shifted(v, T.Higher + T.HigherAhead - 7) & ~0u << T.Higher;
            }

            for (int b = 0; b < row.Length; b++)
            {
                u = (u & 0xFF) << 8 | (b + 1 < up.Length ? up[b + 1] : 0u);
                v = (v & 0xFF) << 8 | (b + 1 < higher.Length ? higher[b + 1] : 0u);
                uint fromUp = Shifted(u, T.Above + T.AboveAhead - 7), fromHigher = T.Higher < 16 ? Shifted(v, T.Higher + T.HigherAhead - 7) : 0;
                int left = Math.Min(8, w - 8 * b);
                uint value = 0;
                for (int j = 7; j > 7 - left; j--)
                {
                    uint d = MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)context));
                    value |= d << j;
                    context = (context & T.Keep) << 1 | d | fromUp >> j & 1u << T.Above;
                    if (T.Higher < 16)
                    {
                        context |= fromHigher >> j & 1u << T.Higher;
                    }
                }

                row[b] = (byte)value;
            }
        }

        (mq.C, mq.A, mq.Next) = (c, a, next);
        return y == h;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Shifted(uint value, int by) => by >= 0 ? value << by : value >> -by;

    // Adaptive pixels elsewhere, or pixels skipped: the same sliding context, those bits taken from where they are.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool MovedRows<T>(ref MqDecoder mq, Span<byte> contexts, Jbig2Bitmap target, ReadOnlySpan<sbyte> pixels, bool typical, Jbig2Bitmap? skip)
        where T : struct, ITemplate
    {
        int w = target.Width, h = target.Height, count = 0;
        var usual = UsualPixels(contexts.Length == 1 << 16 ? 0 : contexts.Length == 1 << 13 ? 1 : 2);
        Span<(int X, int Y, int Bit)> moved = stackalloc (int, int, int)[4];
        uint fixedBits = ~0u;
        for (int k = 0; k < usual.Length / 2; k++)
        {
            if (pixels[2 * k] != usual[2 * k] || pixels[2 * k + 1] != usual[2 * k + 1])
            {
                int bit = (int)(T.Adaptive >> (8 * k) & 0xFF);
                moved[count++] = (pixels[2 * k], pixels[2 * k + 1], bit);
                fixedBits &= ~(1u << bit);
            }
        }

        moved = moved[..count];
        ref byte cx = ref MemoryMarshal.GetReference(contexts);
        ref uint states = ref MqDecoder.States;
        ulong c = mq.C;
        uint a = mq.A, same = 0;
        int next = mq.Next, y = 0;
        for (; y < h && mq.PastEnd <= Slack; y++)
        {
            var row = target.Row(y);
            if (typical)
            {
                same ^= MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)T.Typical));
                if (same != 0)
                {
                    if (y > 0)
                    {
                        target.Row(y - 1).CopyTo(row);
                    }

                    continue;
                }
            }

            uint context = 0;
            for (int k = 0; k <= T.AboveAhead; k++)
            {
                context |= target[k, y - 1] << (T.Above + T.AboveAhead - k);
            }

            for (int k = 0; T.Higher < 16 && k <= T.HigherAhead; k++)
            {
                context |= target[k, y - 2] << (T.Higher + T.HigherAhead - k);
            }

            for (int x = 0; x < w; x++)
            {
                uint d = 0;
                if (skip is null || skip[x, y] == 0)
                {
                    uint here = context & fixedBits;
                    foreach (var (ax, ay, bit) in moved)
                    {
                        here |= target[x + ax, y + ay] << bit;
                    }

                    d = MqDecoder.Decode(ref mq, ref states, ref c, ref a, ref next, ref Unsafe.Add(ref cx, (nint)here));
                    row[x >> 3] |= (byte)(d << (7 - (x & 7)));
                }

                context = (context & T.Keep) << 1 | d | target[x + 1 + T.AboveAhead, y - 1] << T.Above;
                if (T.Higher < 16)
                {
                    context |= target[x + 1 + T.HigherAhead, y - 2] << T.Higher;
                }
            }
        }

        (mq.C, mq.A, mq.Next) = (c, a, next);
        return y == h;
    }
}
