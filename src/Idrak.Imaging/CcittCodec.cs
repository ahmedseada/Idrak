// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;

namespace Idrak.Imaging;

/// <summary>
/// Fax data (ITU-T T.4 Group 3, one- and two-dimensional, and T.6 Group 4) as a document holds it: the data names nothing
/// of itself, so everything comes from the container's parameters, a PDF's /DecodeParms by their names there: K (below 0
/// Group 4, 0 Group 3 one-dimensional, above 0 two-dimensional), Columns (1728), Rows, BlackIs1, EncodedByteAlign,
/// EndOfLine, EndOfBlock and DamagedRowsBeforeError. End-of-line codes are read wherever they stand, whether the
/// parameters promise them or not.
/// <para>
/// A damaged Group 3 row is left at the next end-of-line code and drawn as the row above it (white when that one was
/// damaged too); up to DamagedRowsBeforeError of them pass without a word, more are told in
/// <see cref="ImageSamples.Damage"/>. After damage no code can be found again in Group 4 data, or in Group 3 data without
/// end-of-line codes: the rows after it stay white, and that is told as well.
/// </para>
/// </summary>
internal sealed class CcittCodec : IImageCodec
{
    private const int LongestRow = 1 << 20;             // the most columns taken when the container's width does not call for more

    public string Name => "ccitt";

    /// <summary>None: fax data has no file of its own (a TIFF file holds it).</summary>
    public IReadOnlyCollection<string> Extensions => [];

    public ImageInfo? ReadInfo(ReadOnlySpan<byte> header) => null;

    public ImageData Decode(ReadOnlySpan<byte> file) => SampleImages.ToImage(DecodeSamples(file, ImageCodecOptions.None));

    public ImageSamples DecodeSamples(ReadOnlySpan<byte> data, ImageCodecOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        double k = options.Number("K", 0), columnsGiven = options.Number("Columns", 1728), rowsGiven = options.Number("Rows", 0);
        if (!(columnsGiven >= 1 && columnsGiven <= Math.Max(LongestRow, options.Width)))
        {
            throw new InvalidDataException($"fax data of {columnsGiven.ToString(CultureInfo.InvariantCulture)} columns.");
        }

        int columns = (int)columnsGiven, width = options.Width > 0 ? options.Width : columns;
        int rows = rowsGiven >= 1 && rowsGiven <= int.MaxValue ? (int)rowsGiven : 0;
        bool endOfBlock = options.Flag("EndOfBlock", true);

        // The rows wanted: the container's; its parameters'; or as many as the data holds.
        int height = options.Height > 0 ? options.Height : rows, stop = !endOfBlock && rows > 0 && height > 0 ? Math.Min(rows, height) : height;
        int stride = (int)(((long)width + 7) / 8);
        long most = options.MaxBytes > 0 ? Math.Min(options.MaxBytes, Array.MaxLength) : Array.MaxLength;
        if ((long)stride * Math.Max(1, height) > most)
        {
            throw new InvalidDataException($"a fax image of {width} x {height} pixels takes more than the {most.ToString("N0", CultureInfo.InvariantCulture)} bytes allowed.");
        }

        var reader = new Reader
        {
            K = k < 0 ? -1 : k > 0 ? 1 : 0,
            Columns = columns,
            Width = width,
            Stride = stride,
            Align = options.Flag("EncodedByteAlign", false),
            EndOfLine = options.Flag("EndOfLine", false),
            EndOfBlock = endOfBlock,
            Tolerated = options.Number("DamagedRowsBeforeError", 0),
            Most = most,
        };
        var (pixels, read) = reader.Read(data, stop, height);
        if (read == 0)
        {
            throw new InvalidDataException(data.IsEmpty ? "fax data that is empty." : "fax data that holds no row (its first is damaged, or its end mark comes first).");
        }

        height = height > 0 ? height : read;
        if (!options.Flag("BlackIs1", false))
        {
            SampleImages.Invert(pixels.AsSpan(0, stride * height));
        }

        return new ImageSamples(width, height, 1, [pixels.AsMemory(0, stride * height)]) { Colour = ImageSamples.Grey, Damage = reader.Damage(read, height) };
    }

    /// <summary>One image's rows, and what was wrong with them.</summary>
    private sealed class Reader
    {
        private int _substituted, _cut, _lost = -1;
        private bool _lines;                               // rows stand between end-of-line codes: the parameters say so, or the first does

        public int K { get; init; }

        public int Columns { get; init; }

        public int Width { get; init; }

        public int Stride { get; init; }

        public bool Align { get; init; }

        public bool EndOfLine { get; init; }

        public bool EndOfBlock { get; init; }

        public double Tolerated { get; init; }

        public long Most { get; init; }

        /// <summary>The rows, 1 for black: <paramref name="stop"/> of them at the most (0: as many as there are) in room for <paramref name="height"/>, and how many were read.</summary>
        public (byte[] Pixels, int Rows) Read(ReadOnlySpan<byte> data, int stop, int height)
        {
            var pixels = new byte[Stride * (height > 0 ? height : 64)];
            int[] first = ArrayPool<int>.Shared.Rent(FaxDecoder.Changes(Columns)), second = ArrayPool<int>.Shared.Rent(FaxDecoder.Changes(Columns));
            try
            {
                Span<int> above = first, current = second;
                FaxDecoder.End(above, 0, Columns);
                var bits = new FaxBits(data);
                _lines = EndOfLine || bits.Peek(11) == 0;       // no row's code starts with eleven zeros
                bool aboveDamaged = false;
                int y = 0;
                for (; stop == 0 || y < stop; y++)
                {
                    if (!Start(ref bits, out bool runs))
                    {
                        break;
                    }

                    if ((y + 1L) * Stride > pixels.Length)
                    {
                        if ((y + 1L) * Stride > Most)
                        {
                            throw new InvalidDataException($"fax rows take more than the {Most.ToString("N0", CultureInfo.InvariantCulture)} bytes allowed.");
                        }

                        Array.Resize(ref pixels, (int)Math.Min(Most, 2L * pixels.Length));
                    }

                    var row = runs ? FaxDecoder.RunRow(ref bits, current, Columns) : FaxDecoder.ReferenceRow(ref bits, above, current, Columns);
                    var target = pixels.AsSpan(y * Stride, Stride);
                    if (row != FaxDecoder.Row.Damaged)
                    {
                        _cut += row == FaxDecoder.Row.Cut ? 1 : 0;
                        aboveDamaged = false;
                    }
                    else if (K >= 0 && bits.AtNextEndOfLine())
                    {
                        // As the PDF specification says: the row above once, then white, and on from the next end of line.
                        _substituted++;
                        if (aboveDamaged)
                        {
                            FaxDecoder.End(above, 0, Columns);
                        }

                        aboveDamaged = true;
                        FaxDecoder.Paint(above, target, Width);
                        continue;
                    }
                    else
                    {
                        FaxDecoder.Paint(current, target, Width);
                        _lost = y;
                        break;
                    }

                    FaxDecoder.Paint(current, target, Width);
                    var swap = above;
                    above = current;
                    current = swap;
                }

                return (pixels, _substituted == y ? 0 : y);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(first);
                ArrayPool<int>.Shared.Return(second);
            }
        }

        /// <summary>What was damaged, for a person; null for nothing (or no more than the parameters tolerate).</summary>
        public string? Damage(int read, int height)
        {
            var parts = new List<string>(3);
            if (_substituted > Tolerated)
            {
                parts.Add($"{_substituted} damaged rows drawn as the row above them");
            }

            if (_cut > 0)
            {
                parts.Add($"{_cut} rows longer than their {Columns} columns cut");
            }

            if (_lost >= 0)
            {
                parts.Add($"row {_lost + 1} of {height} damaged, and the rows from there left white");
            }
            else if (read < height)
            {
                parts.Add($"the data ends after {read} of {height} rows, and the others are left white");
            }

            return parts.Count == 0 ? null : string.Join("; ", parts);
        }

        // To the next row's first code: past its end-of-line code, fill and tag. False at the data's end or its end mark.
        private bool Start(ref FaxBits bits, out bool runs)
        {
            runs = K == 0;
            bool line = false;
            if (Align && !_lines)
            {
                // A row's own zeros after the last one's fill can look like an end-of-line code: only two together count.
                bits.Align();
                if (bits.Peek(24) == 0x001001)
                {
                    line = bits.TryEndOfLine();
                }
            }
            else if (bits.Peek(11) == 0)
            {
                line = bits.TryEndOfLine();
            }

            if (Align && !line)
            {
                bits.Align();
            }

            for (int marks = line ? 1 : 0; ; marks++)
            {
                if (bits.Ends)
                {
                    return false;
                }

                if (K > 0)
                {
                    runs = bits.Read(1) == 1;
                }

                if (marks == 0 || bits.Peek(11) != 0 || !bits.TryEndOfLine())
                {
                    return true;
                }

                if (EndOfBlock)
                {
                    return false;                       // end-of-line codes with no row between them: the end of the block
                }
            }
        }
    }
}
