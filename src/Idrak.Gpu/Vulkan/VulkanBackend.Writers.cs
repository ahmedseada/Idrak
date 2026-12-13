// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Gpu.Vulkan;

// x's digits for the products whose lanes take x as int8 digits (the integer-dot lanes, the integer-dot tile, the int8 and
// cooperative_matrix2 lanes): made by the standalone rounding (XDigits) explicitly, once by a group of products of one x
// for all of them (PromptMany, a few rows' group) or by a product alone for itself, and released by whoever made them
// after the last product. Nothing here keeps digits or a layout between calls, or matches an incoming x.
//
// The kernels that round x as they write it (the norms, rms_norm_affine and add_rms_norm_affine over a float32 gain or
// one kept as stored, the gated activation, the decoding attention's combine: the standalone kernel's rounding block by
// block, VulkanKernels.XBlockOf) are run with an explicit format and return the digits they wrote (NormRounded,
// GatedRounded, CombineRounded): the device proof runs each against the standalone rounding. No step asks them here (this
// device answers no layout to Backend.StoredXLayout: its products round x themselves, measured as fast as with the
// writers), so their kernels run only when asked so.
internal sealed partial class VulkanBackend
{

    // The float32-gain norms', the gated activation's and the combine's writers, made together the first time one is needed.
    private XWriterKernels? _xWriters;

    // The writers' kinds: the RMS norm, residual + RMS norm (StoredNorm's order), the gated activation, the combine.
    private const int WriteNorm = 0, WriteAddNorm = 1, WriteGated = 2, WriteCombine = 3;

    /// <summary>
    /// One set of writers on a device: [kind, digits - 1 (1 or 2), chunk place (0 none, 16, 32)]; a kind a slot of
    /// formats, null where the set has no such kind.
    /// </summary>
    private sealed class XWriterKernels(VulkanKernel?[] kernels)
    {
        public VulkanKernel? this[int kind, XDigitFormat format] =>
            format.Digits is 1 or 2 && format.Chunk is 0 or 16 or 32 ? kernels[(kind * 2 + format.Digits - 1) * 3 + format.Chunk / 16] : null;

        // Makes a set of `kinds` kinds, each format's kernel by `make` (null where it does not apply).
        public static XWriterKernels Made(int kinds, Func<int, XDigitFormat, SpirvKernel?> make)
        {
            var kernels = new VulkanKernel?[kinds * 2 * 3];
            for (int kind = 0; kind < kinds; kind++)
            {
                for (int digits = 1; digits <= 2; digits++)
                {
                    for (int chunk = 0; chunk <= 32; chunk += 16)
                    {
                        if (make(kind, new XDigitFormat(digits, chunk)) is { } built)
                        {
                            kernels[(kind * 2 + digits - 1) * 3 + chunk / 16] =
                                new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes) { DefaultSubgroupSize = true };
                        }
                    }
                }
            }

            return new XWriterKernels(kernels);
        }
    }

    // The float32-gain norms' writers (a workgroup a row, their reductions through workgroup memory: the same bits as
    // every form of their own kernels), the gated activation's and the combine's, at this device's width.
    private XWriterKernels XWriters()
    {
        if (Volatile.Read(ref _xWriters) is { } made)
        {
            return made;
        }

        var set = XWriterKernels.Made(4, (kind, format) =>
        {
            string tail = $"_xd{format.Digits}_c{format.Chunk}";
            return VulkanKernels.BuiltAt(() => kind switch
            {
                WriteNorm => VulkanKernels.RmsNormAffine("rms_norm_affine" + tail, narrow: false, gains: null, format),
                WriteAddNorm => VulkanKernels.AddRmsNormAffine("add_rms_norm_affine" + tail, narrow: false, gains: null, format),
                WriteGated => VulkanKernels.GatedActivationDigits(format),
                _ => VulkanKernels.AttentionCombineDigits(format),
            }, Width, 0);
        });
        return Interlocked.CompareExchange(ref _xWriters, set, null) ?? set;
    }

    // The norms' writers over a gain kept in `reader`'s type (its pattern blocks read as its own norms read them).
    private XWriterKernels MakeGainWriters(VulkanReader reader)
    {
        string type = reader.Description.KeyNumber.ToString("x8", System.Globalization.CultureInfo.InvariantCulture);
        return XWriterKernels.Made(2, (kind, format) =>
        {
            string tail = $"_xd{format.Digits}_c{format.Chunk}_{type}";
            return VulkanKernels.BuiltAt(() => kind == WriteNorm
                ? VulkanKernels.RmsNormAffine("rms_norm_affine" + tail, narrow: false, reader, format)
                : VulkanKernels.AddRmsNormAffine("add_rms_norm_affine" + tail, narrow: false, reader, format), Width, 0);
        });
    }

    // ------------------------------------------------------------------ the products' side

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

    // ------------------------------------------------------------------ the writers' side, asked explicitly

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

    // Dispatches writer `kernel` over `storages` and the digits' storages: the digits it wrote (the caller releases them).
    private MadeDigits WriteRounded(VulkanKernel kernel, uint groups, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push, XDigitFormat format,
        (Storage Digits, Storage Scales, Storage? Sums) to)
    {
        var bound = new Storage[storages.Length + (to.Sums is null ? 2 : 3)];
        storages.CopyTo(bound);
        (bound[storages.Length], bound[storages.Length + 1]) = (to.Digits, to.Scales);
        if (to.Sums is { } sums)
        {
            bound[^1] = sums;
        }

        Dispatch(kernel, groups, 1, 1, bound, push);
        return new MadeDigits(format, to.Digits, to.Scales, to.Sums);
    }

    // rms_norm_affine or add_rms_norm_affine (`kind`, its own bindings and push constants) also writing its rows' digits in
    // `format`: a workgroup a row, over a float32 gain or one kept as stored (read by its type's reader). The digits, or
    // null where it does not take the rows (nothing run).
    private MadeDigits? NormRounded(int kind, Storage gain, ReadOnlySpan<Storage> storages, int rows, int cols, ReadOnlySpan<byte> push, XDigitFormat format)
    {
        if (rows <= 0 || !Fit(storages))
        {
            return null;
        }

        VulkanKernel? kernel;
        if (StoredOperand(gain))
        {
            if (ReaderOf(gain.Description) is not { } reader || !VulkanKernels.GainBlocks(reader, cols) || cols % VulkanKernels.DigitUnit(reader) != 0)
            {
                return null;
            }

            kernel = Kept(VulkanTypePlan.Of(gain.Description!)).Form(VulkanForm.Writers, () => MakeGainWriters(reader))[kind, format];
        }
        else
        {
            kernel = cols % XDigitFormat.Block == 0 ? XWriters()[kind, format] : null;
        }

        return kernel is null || DigitStorages(format, rows, cols) is not { } to ? null : WriteRounded(kernel, RowGroups(rows), storages, push, format, to);
    }

    // gated_activation also writing its outputs' digits in `format`, rows of `cols`: the digits, or null where it does not
    // take them (nothing run).
    private MadeDigits? GatedRounded(Storage gate, Storage up, Storage y, int n, int kind, XDigitFormat format, int cols)
    {
        if (n <= 0 || cols <= 0 || n % cols != 0 || cols % XDigitFormat.Block != 0 || XWriters()[WriteGated, format] is not { } kernel || !Fit(gate, up, y)
            || DigitStorages(format, n / cols, cols) is not { } to)
        {
            return null;
        }

        Span<byte> b = stackalloc byte[12];
        return WriteRounded(kernel, GridGroups(n / XDigitFormat.Block), [gate, up, y], new Push(b).I(n).I(kind).I(cols).Bytes, format, to);
    }

    // attention_combine also writing its outputs' digits in `format`, rows of `cols` (dim whole blocks of 32, so a block
    // lies in one row): the digits, or null where it does not take them (nothing run).
    private MadeDigits? CombineRounded(Storage part, Storage y, int rows, int splits, int dim, XDigitFormat format, int cols)
    {
        long n = (long)rows * dim;
        if (dim % XDigitFormat.Block != 0 || cols <= 0 || n % cols != 0 || cols % XDigitFormat.Block != 0 || XWriters()[WriteCombine, format] is not { } kernel
            || !Fit(part, y) || DigitStorages(format, (int)(n / cols), cols) is not { } to)
        {
            return null;
        }

        Span<byte> b = stackalloc byte[16];
        return WriteRounded(kernel, GridGroups(n / XDigitFormat.Block), [part, y], new Push(b).I(rows).I(splits).I(dim).I(cols).Bytes, format, to);
    }

    // ------------------------------------------------------------------ the proof of the writers

    // The writers the proof runs at each digit count a lane of the type takes (VP1's dot lanes: 1 and 2 where the gate
    // passes 1, 2 where it asks 2; the prompt lanes: the gate's): the norm and the residual norm at a decoding step's 3
    // rows and a prompt's 19, the gated activation at 3 and 19, and the combine of 4 splits of 4 heads of 128 (one row).
    private const int XWriterKinds = 7, XWriterCols = 512;

    // The first digit count and the chunk the writers are proven at for the type, and how many digit counts; null where no
    // lane of this device takes the type's x as int8 digits.
    private (int First, int Counts, int Chunk)? XWriterFormats(TypeDescription description) =>
        ReaderOf(description) is { Narrow: { Lanes: true } narrow } reader && narrow.Digits is 1 or 2
        && (Has(VulkanFeatures.Dot) || Has(VulkanFeatures.CoopS8) || Has(VulkanFeatures.Coop2)) && !KernelsOff
            ? (narrow.Digits, Has(VulkanFeatures.Dot) ? 3 - narrow.Digits : 1, reader.MinStep > 0 ? narrow.Chunk : 0) : null;

    public override int XRoundingWriters(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        return XWriterFormats(description) is { } f ? XWriterKinds * f.Counts : 0;
    }

    public override XRoundingRun? XRoundingWriter(int writer, TypeDescription description, Random random)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(random);
        if (XWriterFormats(description) is not { } f || writer < 0 || writer >= XWriterKinds * f.Counts)
        {
            return null;
        }

        var format = new XDigitFormat(f.First + writer / XWriterKinds, f.Chunk);
        int kind = writer % XWriterKinds;
        const int cols = XWriterCols, dim = 128, heads = 4, splits = 4;
        int rows = kind == 6 ? 1 : kind % 2 == 0 ? 3 : 19;
        var made = new List<Storage>();
        Storage Values(int length, float spread, float shift = 0f)
        {
            var values = new float[length];
            for (int i = 0; i < length; i++)
            {
                values[i] = (float)((random.NextDouble() * 2 - 1) * spread) + shift;
            }

            var storage = Allocate(length, zeroed: false);
            made.Add(storage);
            Upload(values, storage);
            return storage;
        }

        try
        {
            // Each writer asked for its digits in the format explicitly.
            Storage y;
            MadeDigits? wrote;
            string name, digitsSaid = $"{format.Digits} digit{(format.Digits == 1 ? "" : "s")}{(format.Chunk > 0 ? $", chunk sums of {format.Chunk}" : "")}";
            Span<byte> p = stackalloc byte[16];
            switch (kind)
            {
                case 0 or 1:
                {
                    var (x, gain) = (Values(rows * cols, 4f), Values(cols, 1f, 1f));
                    y = Values(rows * cols, 0f);
                    name = $"the norm rounding x (rms_norm_affine, {digitsSaid}), {rows}x{cols}";
                    wrote = NormRounded(WriteNorm, gain, [x, gain, y], rows, cols, new Push(p).I(rows).I(cols).F(1e-6f).F(0f).Bytes, format);
                    break;
                }

                case 2 or 3:
                {
                    var (a, b, gain) = (Values(rows * cols, 4f), Values(rows * cols, 1f), Values(cols, 1f, 1f));
                    var sum = Values(rows * cols, 0f);
                    y = Values(rows * cols, 0f);
                    name = $"the residual norm rounding x (add_rms_norm_affine, {digitsSaid}), {rows}x{cols}";
                    wrote = NormRounded(WriteAddNorm, gain, [a, b, sum, gain, y], rows, cols, new Push(p).I(rows).I(cols).F(1e-6f).F(1f).Bytes, format);
                    break;
                }

                case 4 or 5:
                {
                    var (gate, up) = (Values(rows * cols, 6f), Values(rows * cols, 3f));
                    y = Values(rows * cols, 0f);
                    name = $"the gated activation rounding x (gated_activation, SiLU, {digitsSaid}), {rows}x{cols}";
                    wrote = GatedRounded(gate, up, y, rows * cols, 0, format, cols);
                    break;
                }

                default:
                {
                    // Each split's state: its weighted values, then its max and a positive total.
                    var states = new float[heads * splits * (dim + 2)];
                    for (int s = 0; s < heads * splits; s++)
                    {
                        for (int d = 0; d < dim; d++)
                        {
                            states[s * (dim + 2) + d] = (float)(random.NextDouble() * 4 - 2);
                        }

                        states[s * (dim + 2) + dim] = (float)(random.NextDouble() * 2 - 1);
                        states[s * (dim + 2) + dim + 1] = (float)(random.NextDouble() * 3 + 0.5);
                    }

                    var part = Allocate(states.Length, zeroed: false);
                    made.Add(part);
                    Upload(states, part);
                    y = Values(heads * dim, 0f);
                    name = $"the decoding attention's combine rounding x (attention_combine, {splits} splits of {heads} heads of {dim}, {digitsSaid})";
                    wrote = CombineRounded(part, y, heads, splits, dim, format, cols);
                    break;
                }
            }

            if (wrote is not { } written)
            {
                return null;                                               // the writer does not round x here
            }

            made.Add(written.Digits);
            made.Add(written.Scales);
            if (written.Sums is { } writtenSums)
            {
                made.Add(writtenSums);
            }

            var values = new float[rows * cols];
            Download(y, values);
            var (codes, scales, sums) = Rounded(format, rows, cols, written.Digits, written.Scales, written.Sums);
            var own = DigitStorages(format, rows, cols) ?? throw new InvalidOperationException("The proof's digits do not fit one binding.");
            made.Add(own.Digits);
            made.Add(own.Scales);
            if (own.Sums is { } ownSumsAt)
            {
                made.Add(ownSumsAt);
            }

            if (!XDigits(y, own.Digits, own.Scales, own.Sums, rows, cols, format))
            {
                return null;
            }

            var (ownCodes, ownScales, ownSums) = Rounded(format, rows, cols, own.Digits, own.Scales, own.Sums);
            return new XRoundingRun(name, rows, cols, format.Digits, format.Chunk, values, codes, scales, sums, ownCodes, ownScales, ownSums);
        }
        finally
        {
            foreach (var storage in made)
            {
                storage.Release();
            }
        }

        // A rounding read back: the digits as int8s [digits, rows, cols], the block scales, the chunk sums (empty for none).
        (sbyte[] Codes, float[] Scales, float[] Sums) Rounded(XDigitFormat format, int rows, int cols, Storage digits, Storage scales, Storage? sums)
        {
            var words = new float[format.DigitWords(rows, cols)];
            Download(digits, words);
            var codes = MemoryMarshal.Cast<float, sbyte>(words.AsSpan()).ToArray();
            var blockScales = new float[format.ScaleCount(rows, cols)];
            Download(scales, blockScales);
            var chunkSums = new float[format.SumCount(rows, cols)];
            if (sums is not null)
            {
                Download(sums, chunkSums);
            }

            return (codes, blockScales, chunkSums);
        }
    }

    /// <summary>
    /// Tests: rms_norm_affine writing its rows' digits in <paramref name="format"/> beside y, over a float32 gain or one kept
    /// as stored, asked explicitly: the digits (the caller releases them), or null where it does not take the rows.
    /// </summary>
    internal MadeDigits? NormRoundedForTests(Storage x, Storage gain, Storage y, int rows, int cols, float eps, float offset, XDigitFormat format)
    {
        Span<byte> b = stackalloc byte[16];
        return NormRounded(WriteNorm, gain, [x, gain, y], rows, cols, new Push(b).I(rows).I(cols).F(eps).F(offset).Bytes, format);
    }
}
