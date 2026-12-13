// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// x's digits for the products whose lanes take x as int8 digits (the integer-dot lanes, the integer-dot tile, the int8 and
// cooperative_matrix2 lanes): made by the standalone rounding (XDigits) explicitly, once by a group of products of one x
// for all of them (PromptMany, a few rows' group) or by a product alone for itself, and released by whoever made them
// after the last product. Nothing here keeps digits or a layout between calls, or matches an incoming x. This device
// writes no digits as it writes x (it answers no layout to Backend.StoredXLayout: its products round x themselves,
// measured as fast as with writers), so it has no writer kernels.
internal sealed partial class VulkanBackend
{
    // x [m, k]'s digits in Format (their storages: the digits, the blocks' scales, the chunks' sums where the format keeps
    // them), made explicitly (MakeDigits) by a product for itself or by a group of products of x once for all of them, and
    // released by whoever made them after the last product (reused in queue order).
    internal readonly record struct MadeDigits(XDigitFormat Format, Storage Digits, Storage Scales, Storage? Sums)
    {
        public void Release()
        {
            Digits.Release();
            Scales.Release();
            Sums?.Release();
        }
    }

    // x [m, k] rounded to `format` by the standalone kernel (XDigits) into storages of its own; null where x cannot be
    // rounded here (nothing run).
    private MadeDigits? MakeDigits(Storage x, int m, int k, XDigitFormat format)
    {
        if (DigitStorages(format, m, k) is not { } to)
        {
            return null;
        }

        var made = new MadeDigits(format, to.Digits, to.Scales, to.Sums);
        if (!XDigits(x, made.Digits, made.Scales, made.Sums, m, k, format))
        {
            made.Release();
            return null;
        }

        return made;
    }

    // The digits a product of x in `format` reads: `given` (made for a group of products of x) where they are in that
    // format, else made here (`own`: the caller releases them after its dispatches). Null where x cannot be rounded here.
    private (Storage Digits, Storage Scales, Storage? Sums)? DigitsFor(Storage x, int m, int k, XDigitFormat format, MadeDigits? given, out MadeDigits? own)
    {
        own = null;
        if (given is { } shared && shared.Format == format)
        {
            return (shared.Digits, shared.Scales, shared.Sums);
        }

        if (MakeDigits(x, m, k, format) is not { } made)
        {
            return null;
        }

        own = made;
        return (made.Digits, made.Scales, made.Sums);
    }

    // Storages for x [rows, cols]'s digits in `format`, or null where one would not fit a binding.
    private (Storage Digits, Storage Scales, Storage? Sums)? DigitStorages(XDigitFormat format, int rows, int cols)
    {
        if (format.DigitWords(rows, cols) > int.MaxValue)
        {
            return null;
        }

        var digits = Allocate((int)format.DigitWords(rows, cols), zeroed: false);
        var scales = Allocate((int)format.ScaleCount(rows, cols), zeroed: false);
        var sums = format.Chunk > 0 ? Allocate((int)format.SumCount(rows, cols), zeroed: false) : null;
        if (!Fit(digits, scales) || sums is not null && !Fit(sums))
        {
            digits.Release();
            scales.Release();
            sums?.Release();
            return null;
        }

        return (digits, scales, sums);
    }
}
