// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Gpu.Vulkan;

// The kernels that round x for a stored product as they write it (CUDA's writers, CudaBackend.Typed.cs): the norms
// before queries, keys and values and before gate and up (rms_norm_affine, add_rms_norm_affine, over a float32 gain or
// one kept as stored), the gated activation before down, and the decoding attention's combine before the output
// projection. A product whose chosen lane takes x as int8 digits (the integer-dot lanes, the integer-dot tile, the int8
// and cooperative_matrix2 lanes) rounds x itself (XDigits) and leaves its layout (the digits' format and the row length)
// for the writers of the next x of that length; a writer that knows the layout writes x's digits beside x in it, the
// standalone kernel's rounding block by block (VulkanKernels.XBlockOf), and every product of that x in that format takes
// them while x is not written again (queries, keys and values all from one norm's digits; gate and up). Where no writer
// knows the layout, or a writer does not take the shape, the first such product rounds x itself and the others take its
// digits the same way.
internal sealed partial class VulkanBackend
{
    // The layouts of the last two roundings of x of different row lengths a product made itself (the latest first), a
    // prompt's and few rows' (at most 8) apart: a writer of rows of one of those lengths rounds them so.
    private (XDigitFormat Format, int Cols)? _ahead0, _ahead1, _aheadFew0, _aheadFew1;

    // The digits of X [Rows, Cols] in Format a writer wrote, or a product rounded (their storages, held here and released
    // when dropped), the span x's block was last written in when they were made, and whether a product took them: taken by
    // every product of X in that format while X is not written again (its block's last write still in that span).
    private (Storage X, int Rows, int Cols, XDigitFormat Format, ulong Span, Storage Digits, Storage Scales, Storage? Sums, bool Taken)? _written;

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

    // x [m, k]'s digits in `format` for a product's lane, held here (the caller does not release them): those a writer
    // wrote or an earlier product of x rounded, while x is not written again, or x rounded here (XDigits), kept for the
    // products of x after it and leaving the layout for the next writer of rows of k. Null where x cannot be rounded here.
    private (Storage Digits, Storage Scales, Storage? Sums)? DigitsOf(Storage x, int m, int k, XDigitFormat format)
    {
        // Inside a measurement each candidate rounds x itself (its digits kept only until the next, all dropped as it ends):
        // the candidates timed alike, as before the digits were shared.
        bool measuring = t_timing || t_firstRunsOf is not null;
        if (!measuring && _written is { } w && ReferenceEquals(w.X, x) && w.Rows == m && w.Cols == k && w.Format == format && Unwritten(w.X, w.Span))
        {
            w.Taken = true;
            _written = w;
            return (w.Digits, w.Scales, w.Sums);                           // its writer, or a product before, rounded x so
        }

        DropWritten();
        KeepLayout(format, k, few: m <= 8);
        var digits = Allocate((int)format.DigitWords(m, k), zeroed: false);
        var scales = Allocate((int)format.ScaleCount(m, k), zeroed: false);
        var sums = format.Chunk > 0 ? Allocate((int)format.SumCount(m, k), zeroed: false) : null;
        if (!XDigits(x, digits, scales, sums, m, k, format))
        {
            digits.Release();
            scales.Release();
            sums?.Release();
            return null;
        }

        _written = (x, m, k, format, BlockOf(x).WrittenIn, digits, scales, sums, true);
        return (digits, scales, sums);
    }

    // Whether x's storage was not written since its digits were made in span `span` (a command writing it after them comes
    // after a barrier, in a later span; a host write drops the digits: DigitsWrittenOver).
    private bool Unwritten(Storage x, ulong span) => BlockOf(x).WrittenIn == span;

    // The host writes `storage`: digits kept of it are dropped, and the staged term lane's terms of it.
    private void DigitsWrittenOver(Storage storage)
    {
        if (_written is { } w && ReferenceEquals(w.X, storage))
        {
            DropWritten();
        }

        if (_heldTerms is { } held && ReferenceEquals(held.X, storage))
        {
            DropTerms();                                                   // the staged term lane's terms of it likewise
        }
    }

    // A layout the products' own rounding leaves for the writers of the next x of its row length (the latest first, the
    // last two row lengths' kept, a prompt's and few rows' apart).
    private void KeepLayout(XDigitFormat format, int cols, bool few)
    {
        ref var latest = ref few ? ref _aheadFew0 : ref _ahead0;
        ref var before = ref few ? ref _aheadFew1 : ref _ahead1;
        if (latest is { } last && last.Cols != cols)
        {
            before = last;
        }

        latest = (format, cols);
    }

    // A product reading x [rows, cols] as it is (x exact, or its own terms) while a writer's digits of x are kept and no
    // product took them: they go unused, so the layout that made the writer write them is forgotten, and the digits
    // released. The writers of rows of that length then write x alone until a product rounds such x itself again (a
    // decoding step's norms before products that take x exact wrote digits on every layer, a product of the lm head's
    // length having rounded x once a step).
    private void DigitsUnused(Storage x)
    {
        if (_written is { } w && ReferenceEquals(w.X, x) && !w.Taken && Unwritten(w.X, w.Span))
        {
            bool few = w.Rows <= 8;
            ref var latest = ref few ? ref _aheadFew0 : ref _ahead0;
            ref var before = ref few ? ref _aheadFew1 : ref _ahead1;
            if (latest is { } last && last.Cols == w.Cols)
            {
                (latest, before) = (before, null);
            }
            else if (before is { } earlier && earlier.Cols == w.Cols)
            {
                before = null;
            }

            DropWritten();
        }
    }

    // The digits kept, released.
    private void DropWritten()
    {
        if (_written is { } w)
        {
            _written = null;
            w.Digits.Release();
            w.Scales.Release();
            w.Sums?.Release();
        }
    }

    // ------------------------------------------------------------------ a measurement leaves them as it found them

    /// <summary>The writers' state a measurement holds aside while its candidates run: the kept layouts and the digits a writer kept.</summary>
    private readonly record struct HeldRounding((XDigitFormat Format, int Cols)? Ahead0, (XDigitFormat Format, int Cols)? Ahead1,
        (XDigitFormat Format, int Cols)? AheadFew0, (XDigitFormat Format, int Cols)? AheadFew1,
        (Storage X, int Rows, int Cols, XDigitFormat Format, ulong Span, Storage Digits, Storage Scales, Storage? Sums, bool Taken)? Written);

    // Holds the writers' state aside as a measurement starts: a candidate that rounds x itself (a lane the step may not
    // choose) takes no writer's digits, and the layout it keeps lasts only until RestoreRounding. Without this, the fill's
    // step went on with layouts no chosen lane leaves (its decoding norms then ran as writers where a later process's ran
    // their own kernels, choices the fill never reached), so a measurement now leaves the step as a later process runs it.
    private HeldRounding HoldRounding()
    {
        var held = new HeldRounding(_ahead0, _ahead1, _aheadFew0, _aheadFew1, _written);
        _written = null;
        return held;
    }

    // The writers' state as the measurement found it: what its candidates kept released, the layouts back, and the digits
    // kept before it given back for the products after it (the candidates wrote only scratch storages, so x and its
    // digits are as they were).
    private void RestoreRounding(in HeldRounding held)
    {
        DropWritten();
        (_ahead0, _ahead1, _aheadFew0, _aheadFew1) = (held.Ahead0, held.Ahead1, held.AheadFew0, held.AheadFew1);
        _written = held.Written;
    }

    // ------------------------------------------------------------------ the writers' side

    // The layout a writer of `rows` rows of `cols` rounds them in: the kept one of that row length (few rows' or a prompt's).
    private XDigitFormat? Ahead(int rows, int cols)
    {
        bool few = rows <= 8;
        var (a, b) = few ? (_aheadFew0, _aheadFew1) : (_ahead0, _ahead1);
        return a is { } latest && latest.Cols == cols ? latest.Format : b is { } before && before.Cols == cols ? before.Format : null;
    }

    // The layout an output of n values is rounded in for the product after it (the gated activation, the combine): of the
    // kept layouts, the longest row length dividing n into whole rows, few rows' for at most 8 rows. Null where none is known.
    private (XDigitFormat Format, int Rows, int Cols)? AheadFor(long n)
    {
        (XDigitFormat Format, int Rows, int Cols)? chosen = null;
        foreach (var (candidate, few) in (ReadOnlySpan<((XDigitFormat Format, int Cols)?, bool)>)[(_ahead0, false), (_ahead1, false), (_aheadFew0, true), (_aheadFew1, true)])
        {
            if (candidate is { } layout && n > 0 && n % layout.Cols == 0 && n / layout.Cols <= int.MaxValue && n / layout.Cols <= 8 == few
                && (chosen is null || layout.Cols > chosen.Value.Cols))
            {
                chosen = (layout.Format, (int)(n / layout.Cols), layout.Cols);
            }
        }

        return chosen;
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

    // Dispatches writer `kernel` over `storages` and the digits' storages, and keeps what it wrote of y for the next product.
    private void WriteRounded(VulkanKernel kernel, uint groups, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push, Storage y, int rows, int cols,
        XDigitFormat format, (Storage Digits, Storage Scales, Storage? Sums) to)
    {
        var bound = new Storage[storages.Length + (to.Sums is null ? 2 : 3)];
        storages.CopyTo(bound);
        (bound[storages.Length], bound[storages.Length + 1]) = (to.Digits, to.Scales);
        if (to.Sums is { } sums)
        {
            bound[^1] = sums;
        }

        Dispatch(kernel, groups, 1, 1, bound, push);
        DropWritten();
        _written = (y, rows, cols, format, BlockOf(y).WrittenIn, to.Digits, to.Scales, to.Sums, false);
    }

    // rms_norm_affine or add_rms_norm_affine (`kind`, its own bindings and push constants) writing x's digits for the
    // product after it where a layout of its rows is known: a workgroup a row, over a float32 gain or one kept as stored
    // (read by its type's reader). False where it does not (its own kernel runs then).
    private bool NormRounded(int kind, Storage gain, ReadOnlySpan<Storage> storages, Storage y, int rows, int cols, ReadOnlySpan<byte> push)
    {
        if (rows <= 0 || Ahead(rows, cols) is not { } format || !Fit(storages))
        {
            return false;
        }

        VulkanKernel? kernel;
        if (StoredOperand(gain))
        {
            if (ReaderOf(gain.Description) is not { } reader || !VulkanKernels.GainBlocks(reader, cols) || cols % VulkanKernels.DigitUnit(reader) != 0)
            {
                return false;
            }

            kernel = Kept(VulkanTypePlan.Of(gain.Description!)).Form(VulkanForm.Writers, () => MakeGainWriters(reader))[kind, format];
        }
        else
        {
            kernel = cols % XDigitFormat.Block == 0 ? XWriters()[kind, format] : null;
        }

        if (kernel is null || DigitStorages(format, rows, cols) is not { } to)
        {
            return false;
        }

        WriteRounded(kernel, RowGroups(rows), storages, push, y, rows, cols, format, to);
        return true;
    }

    // gated_activation writing x's digits for the product after it where a layout of its outputs is known. False where not.
    private bool GatedRounded(Storage gate, Storage up, Storage y, int n, int kind)
    {
        if (n <= 0 || AheadFor(n) is not { } layout || layout.Cols % XDigitFormat.Block != 0 || XWriters()[WriteGated, layout.Format] is not { } kernel
            || !Fit(gate, up, y) || DigitStorages(layout.Format, layout.Rows, layout.Cols) is not { } to)
        {
            return false;
        }

        Span<byte> b = stackalloc byte[12];
        WriteRounded(kernel, GridGroups(n / XDigitFormat.Block), [gate, up, y], new Push(b).I(n).I(kind).I(layout.Cols).Bytes, y, layout.Rows, layout.Cols,
            layout.Format, to);
        return true;
    }

    // attention_combine writing x's digits for the product after it where a layout of the attention's outputs is known
    // (dim whole blocks of 32, so a block lies in one row). False where not (attention_combine runs then).
    private bool CombineRounded(Storage part, Storage y, int rows, int splits, int dim)
    {
        long n = (long)rows * dim;
        if (dim % XDigitFormat.Block != 0 || AheadFor(n) is not { } layout || layout.Cols % XDigitFormat.Block != 0
            || XWriters()[WriteCombine, layout.Format] is not { } kernel || !Fit(part, y) || DigitStorages(layout.Format, layout.Rows, layout.Cols) is not { } to)
        {
            return false;
        }

        Span<byte> b = stackalloc byte[16];
        WriteRounded(kernel, GridGroups(n / XDigitFormat.Block), [part, y], new Push(b).I(rows).I(splits).I(dim).I(layout.Cols).Bytes, y, layout.Rows, layout.Cols,
            layout.Format, to);
        return true;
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

        var kept = (_ahead0, _ahead1, _aheadFew0, _aheadFew1);
        DropWritten();
        try
        {
            // The writer's layout the only one known, at a prompt's rows or few.
            (_ahead0, _ahead1, _aheadFew0, _aheadFew1) = (rows > 8 ? (format, cols) : null, null, rows <= 8 ? (format, cols) : null, null);
            Storage y;
            string name, digitsSaid = $"{format.Digits} digit{(format.Digits == 1 ? "" : "s")}{(format.Chunk > 0 ? $", chunk sums of {format.Chunk}" : "")}";
            Span<byte> p = stackalloc byte[16];
            switch (kind)
            {
                case 0 or 1:
                {
                    var (x, gain) = (Values(rows * cols, 4f), Values(cols, 1f, 1f));
                    y = Values(rows * cols, 0f);
                    name = $"the norm rounding x (rms_norm_affine, {digitsSaid}), {rows}x{cols}";
                    NormRounded(WriteNorm, gain, [x, gain, y], y, rows, cols, new Push(p).I(rows).I(cols).F(1e-6f).F(0f).Bytes);
                    break;
                }

                case 2 or 3:
                {
                    var (a, b, gain) = (Values(rows * cols, 4f), Values(rows * cols, 1f), Values(cols, 1f, 1f));
                    var sum = Values(rows * cols, 0f);
                    y = Values(rows * cols, 0f);
                    name = $"the residual norm rounding x (add_rms_norm_affine, {digitsSaid}), {rows}x{cols}";
                    NormRounded(WriteAddNorm, gain, [a, b, sum, gain, y], y, rows, cols, new Push(p).I(rows).I(cols).F(1e-6f).F(1f).Bytes);
                    break;
                }

                case 4 or 5:
                {
                    var (gate, up) = (Values(rows * cols, 6f), Values(rows * cols, 3f));
                    y = Values(rows * cols, 0f);
                    name = $"the gated activation rounding x (gated_activation, SiLU, {digitsSaid}), {rows}x{cols}";
                    GatedRounded(gate, up, y, rows * cols, 0);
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
                    CombineRounded(part, y, heads, splits, dim);
                    break;
                }
            }

            if (_written is not { } written || !ReferenceEquals(written.X, y) || written.Rows != rows || written.Format != format)
            {
                return null;                                               // the writer did not round x here
            }

            _written = null;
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
            (_ahead0, _ahead1, _aheadFew0, _aheadFew1) = kept;
            DropWritten();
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

    /// <summary>Tests: the layout a product's own rounding leaves for a writer of rows of <paramref name="cols"/> (as a product would), and none kept.</summary>
    internal void KeepRoundingForTests(XDigitFormat format, int cols, bool few)
    {
        DropWritten();
        KeepLayout(format, cols, few);
    }

    /// <summary>Tests: whether a writer of <paramref name="rows"/> rows of <paramref name="cols"/> knows a layout to round them in (a product's own rounding left it).</summary>
    internal bool AheadForTests(int rows, int cols) => Ahead(rows, cols) is not null;

    /// <summary>Tests: the digits a writer kept for the next product (its output, rows and format), or null.</summary>
    internal (Storage X, int Rows, XDigitFormat Format)? WrittenForTests => _written is { } w ? (w.X, w.Rows, w.Format) : null;

    /// <summary>Tests: takes the digits a writer kept (the caller releases them), or null.</summary>
    internal (Storage Digits, Storage Scales, Storage? Sums)? TakeWrittenForTests()
    {
        var taken = _written is { } w ? (w.Digits, w.Scales, w.Sums) : ((Storage, Storage, Storage?)?)null;
        _written = null;
        return taken;
    }

    /// <summary>Tests: forgets the layouts the products' own roundings left, and the digits a writer kept.</summary>
    internal void ForgetRoundingsForTests()
    {
        DropWritten();
        (_ahead0, _ahead1, _aheadFew0, _aheadFew1) = (null, null, null, null);
    }
}
