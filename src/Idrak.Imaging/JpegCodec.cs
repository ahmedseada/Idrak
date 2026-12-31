// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Buffers.Binary;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Idrak.Abstraction.Devices;

namespace Idrak.Imaging;

/// <summary>
/// JPEG (ITU-T T.81, as JFIF, EXIF and Adobe files use it), decoded without dependencies: baseline and extended
/// sequential (SOF0, SOF1) and progressive (SOF2) Huffman-coded frames at 8 bits: one component (grey), three (YCbCr,
/// or RGB when an Adobe APP14 segment says transform 0 or the component ids are 'R', 'G', 'B') or four (CMYK, or YCCK
/// when Adobe says transform 2; turned to RGB as Pillow's <c>convert("RGB")</c> does, always inverted, Adobe's
/// convention), any whole sampling ratio (4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1, ...), restart intervals, interleaved or
/// not. APPn and comment segments are skipped: neither the ICC profile nor the EXIF orientation is applied, as Pillow's
/// decoding and transformers' image processors do not (transformers' <c>load_image</c>, given a path or URL, does
/// rotate by the EXIF orientation with <c>exif_transpose</c>, as <see cref="ChatImageDecoder"/> does). Not read (a
/// <see cref="NotSupportedException"/> naming the variant): 12- and 16-bit samples, arithmetic coding, lossless and
/// hierarchical frames.
/// <para>
/// The pixels follow libjpeg-turbo's defaults (and so Pillow's, which transformers uses): the "islow" integer inverse
/// DCT of jidctint.c, the "fancy" (triangle) upsampling of jdsample.c for 2:1 ratios (h2v1, h1v2, h2v2; other ratios
/// repeat samples), and the fixed-point YCbCr to RGB tables of jdcolor.c, computed the same way, so the files of the
/// tests decode to Pillow's bytes exactly. The integer IDCT is used rather than a float AAN one because it is what the
/// reference decoder runs: matching it bit for bit costs nothing in speed here, and a float IDCT differs by 1 in a few
/// percent of pixels. Interblock smoothing (libjpeg's, for a progressive file whose scans stop before the last bit) is
/// not done; a complete progressive file does not use it.
/// </para>
/// </summary>
internal sealed class JpegCodec : IImageCodec
{
    public string Name => "jpeg";

    public IReadOnlyCollection<string> Extensions { get; } = [".jpg", ".jpeg", ".jpe", ".jfif"];

    public ImageInfo? ReadInfo(ReadOnlySpan<byte> header)
    {
        if (header.Length < 4 || header[0] != 0xFF || header[1] != 0xD8 || header[2] != 0xFF)
        {
            return null;
        }

        int position = 2;
        while (true)
        {
            while (position < header.Length && header[position] != 0xFF)
            {
                position++;
            }

            while (position < header.Length && header[position] == 0xFF)
            {
                position++;
            }

            if (position + 3 > header.Length)
            {
                return new ImageInfo(0, 0, 3, Name);                                    // the frame header lies beyond these bytes
            }

            byte marker = header[position++];
            if (marker is 0x01 or 0xD8 or >= 0xD0 and <= 0xD7)
            {
                continue;
            }

            if (marker is 0xD9 or 0xDA)
            {
                return new ImageInfo(0, 0, 3, Name);                                    // no frame header before the image data
            }

            int length = header[position] << 8 | header[position + 1];
            if (JpegDecoder.IsFrame(marker) && position + 8 <= header.Length)
            {
                int h = header[position + 3] << 8 | header[position + 4], w = header[position + 5] << 8 | header[position + 6];
                return new ImageInfo(w, h, header[position + 7] == 1 ? 1 : 3, Name);
            }

            position += length;
        }
    }

    public ImageData Decode(ReadOnlySpan<byte> file)
    {
        var decoded = JpegDecoder.Decode(file, out string? damage);
        return ToImage(decoded, damage);
    }

    /// <summary>
    /// The components as the file stores them, for a container that says what they mean (a PDF's image): one to four, light
    /// and colour differences made red, green and blue (or cyan, magenta and yellow, beside a fourth) when the file's Adobe
    /// marker says they are such, or without one the parameter ColorTransform does (by itself: three components are, four
    /// are not). Ink values are left as they stand: that Adobe's files hold them inverted is for the container to say.
    /// </summary>
    public ImageSamples DecodeSamples(ReadOnlySpan<byte> data, ImageCodecOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var (planes, height, width) = JpegDecoder.DecodeSamples(data, options.Number("ColorTransform", -1), out string? damage);
        return new ImageSamples(width, height, 8, [.. planes.Select(plane => (ReadOnlyMemory<byte>)plane)])
        {
            Colour = planes.Length switch { 1 => ImageSamples.Grey, 3 => ImageSamples.Rgb, 4 => ImageSamples.Cmyk, _ => null },
            Damage = damage,
        };
    }

    // An 8-bit image of the decoded planes (each cut to the image when it holds whole blocks), its values the bytes times
    // 1/255 as before, made only if someone reads them as floats: a file's, or a round trip's (JpegEncoder.RoundTrip).
    internal static ImageData ToImage((byte[][] Planes, int Height, int Width) decoded, string? damage = null)
    {
        var (planes, h, w) = decoded;
        for (int c = 0; c < planes.Length; c++)
        {
            if (planes[c].Length != h * w)
            {
                var cut = GC.AllocateUninitializedArray<byte>(h * w);
                int stride = planes[c].Length / h;
                for (int y = 0; y < h; y++)
                {
                    planes[c].AsSpan(y * stride, w).CopyTo(cut.AsSpan(y * w, w));
                }

                planes[c] = cut;
            }
        }

        return new ImageData(planes, h, w, ImageLevels.UnitLevels) { Damage = damage };
    }
}

/// <summary>The JPEG decoder of <see cref="JpegCodec"/>: whole files to 8-bit planes (grey, or red, green and blue).</summary>
internal sealed class JpegDecoder
{
    // The natural (row-major) index of each zig-zag position, with 16 extra entries so a damaged run cannot index past
    // the block (libjpeg's jpeg_natural_order does the same).
    private static readonly byte[] Natural =
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
        63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    ];

    // libjpeg's post-IDCT range limit (jdmaster.c prepare_range_limit_table, offset by CENTERJSAMPLE), indexed by a
    // descaled value masked to 10 bits: -128..127 map to 0..255, larger values to 255, smaller to 0 (and wild values
    // wrap as libjpeg's do).
    private static readonly byte[] IdctLimit = BuildIdctLimit();

    // jdcolor.c's YCbCr to RGB tables (16 fractional bits, rounded as libjpeg rounds them).
    private static readonly int[] CrToR = new int[256], CbToB = new int[256], CrToG = new int[256], CbToG = new int[256];

    private readonly byte[] data;                                                       // pooled: its first `fileSize` bytes are the file
    private readonly int fileSize;
    private readonly int[][] quant = new int[4][];                                       // natural order
    private readonly Huffman?[] dcTables = new Huffman?[4], acTables = new Huffman?[4];
    private Component[] components = [];
    private int width, height, maxH, maxV, mcusX, mcusY, restartInterval;
    private bool progressive, sawJfif, sawAdobe;
    private int adobeTransform = -1;

    // The bit reader: bits are taken from the top of `bits`, `count` of them valid; bytes come from `position`. A marker
    // stops the reader there and feeds zero bits, as libjpeg does on damaged or short data.
    private ulong bits;
    private int count, position, eobRun;

    // The zero bits fed since the scan's start or its last restart: more than the bits held means some were decoded, so the
    // data ran out before the blocks did. The first MCU row where that was met (-1: none), and whether a later scan did.
    private long fed;
    private int shortRow = -1;
    private bool shortScan;

    // What of the data was missing, for a person; null for nothing. What libjpeg does stands: the blocks left are plain.
    private string? Damage => shortRow >= 0
        ? string.Create(CultureInfo.InvariantCulture, $"JPEG data that runs out, or is damaged, at row {Math.Min(shortRow * 8 * maxV + 1, height)} of {height}: what it lacks is left grey")
        : shortScan ? "JPEG data that runs out, or is damaged, in one of its scans: what they lack is left out" : null;

    // The image is made a strip of MCU rows at a time (EmitStrip): each component's window of sample rows holds the strip's
    // rows after the row above them (the context the fancy upsampling reads), and the output rows the strip completes are
    // converted at once, so a decode holds a strip's samples, not the image's. A sequential file with one scan of every
    // component also decodes its coefficients a strip at a time (SequentialScan), so it holds a strip's blocks too.
    private const int Context = 1;
    private byte[][]? output;
    private byte[][] windows = [];
    private int[] windowFirst = [];
    private int stripMcuRows, rowsWritten;
    private bool rgb, ycck;

    // A container's image: every component as its own plane, no ink made light; whether they are light and colour
    // differences when no Adobe marker tells (below 0: not said).
    private bool asStored;
    private double transformSaid = -1;

    static JpegDecoder()
    {
        const int scale = 16, half = 1 << (scale - 1);
        for (int i = 0, x = -128; i < 256; i++, x++)
        {
            CrToR[i] = (Fix(1.40200) * x + half) >> scale;
            CbToB[i] = (Fix(1.77200) * x + half) >> scale;
            CrToG[i] = -Fix(0.71414) * x;
            CbToG[i] = -Fix(0.34414) * x + half;
        }

        static int Fix(double v) => (int)(v * (1 << scale) + 0.5);
    }

    // The pooled coefficients and sample windows back to the pool (after Output, or when decoding failed); a second call
    // does nothing.
    internal void ReturnCoefficients()
    {
        foreach (var c in components)
        {
            if (c.Pooled)
            {
                c.Pooled = false;
                ArrayPool<short>.Shared.Return(c.Coefficients);
                c.Coefficients = [];
                c.Whole = false;
            }
        }

        ReturnWindows();
    }

    private void ReturnWindows()
    {
        foreach (var window in windows)
        {
            ArrayPool<byte>.Shared.Return(window);
        }

        windows = [];
    }

    // Every block of a sequential frame's component, from the pool (a scan that is not decoded a strip at a time, or the
    // output of components no scan reached, needs them all); a progressive frame has them from its frame header.
    private static void EnsureWhole(Component c)
    {
        if (c.Whole)
        {
            return;
        }

        if (c.Pooled)
        {
            ArrayPool<short>.Shared.Return(c.Coefficients);
        }

        c.Coefficients = ArrayPool<short>.Shared.Rent(checked(c.BlocksPerLine * c.BlockRows * 64));
        (c.Pooled, c.Whole, c.BlockRow0) = (true, true, 0);
    }

    private JpegDecoder(byte[] data, int fileSize) => (this.data, this.fileSize) = (data, fileSize);

    /// <summary>Whether <paramref name="marker"/> starts a frame (SOF0 to SOF15, but DHT, JPG and DAC).</summary>
    public static bool IsFrame(byte marker) => marker is >= 0xC0 and <= 0xCF and not 0xC4 and not 0xC8 and not 0xCC;

    /// <summary>Decodes a whole file to one 8-bit plane (grey) or three (red, green, blue), each height x width.</summary>
    public static (byte[][] Planes, int Height, int Width) Decode(ReadOnlySpan<byte> file, out string? damage) => Decode(file, asStored: false, transformSaid: -1, out damage);

    /// <summary>
    /// Decodes a whole file to its components' planes, one to four, as <see cref="JpegCodec.DecodeSamples"/> gives them;
    /// <paramref name="transformSaid"/> is the container's word on colour differences (below 0: none).
    /// </summary>
    public static (byte[][] Planes, int Height, int Width) DecodeSamples(ReadOnlySpan<byte> file, double transformSaid, out string? damage) =>
        Decode(file, asStored: true, transformSaid, out damage);

    private static (byte[][] Planes, int Height, int Width) Decode(ReadOnlySpan<byte> file, bool asStored, double transformSaid, out string? damage)
    {
        byte[] data = ArrayPool<byte>.Shared.Rent(file.Length);
        JpegDecoder? decoder = null;
        try
        {
            file.CopyTo(data);
            decoder = new JpegDecoder(data, file.Length) { asStored = asStored, transformSaid = transformSaid };
            decoder.ReadSegments();
            damage = decoder.Damage;
            return (decoder.Output(), decoder.height, decoder.width);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(data);
            decoder?.ReturnCoefficients();
        }
    }

    /// <summary>
    /// A baseline frame made in memory instead of read from a file (<see cref="JpegEncoder"/>'s round trip): its frame
    /// header and quantization tables given as their segments' bodies (SOF0's and DQT's, after the length), its three
    /// components YCbCr as a JFIF file's are. The caller writes every block of every component (<see cref="Coefficients"/>)
    /// as a scan would leave it, then takes the image (<see cref="Pixels"/>); <see cref="ReturnCoefficients"/> if it fails.
    /// </summary>
    internal static JpegDecoder ForFrame(ReadOnlySpan<byte> frame, ReadOnlySpan<byte> tables)
    {
        var decoder = new JpegDecoder([], 0) { sawJfif = true };
        try
        {
            decoder.Frame(frame, isProgressive: false);
            decoder.QuantizationTables(tables);
            foreach (var c in decoder.components)
            {
                EnsureWhole(c);
                c.Scanned = true;                                                       // its blocks are all written by the caller
            }

            return decoder;
        }
        catch
        {
            decoder.ReturnCoefficients();
            throw;
        }
    }

    /// <summary>
    /// The coefficient array of component <paramref name="component"/> of a frame made by <see cref="ForFrame"/> (pooled:
    /// at least its blocks, a row of them after another, each block's 64 coefficients in natural order).
    /// </summary>
    internal short[] Coefficients(int component) => components[component].Coefficients;

    /// <summary>The image of the coefficients written (as <see cref="Decode(ReadOnlySpan{byte}, out string?)"/> gives a file's), the coefficients back to the pool.</summary>
    internal (byte[][] Planes, int Height, int Width) Pixels()
    {
        try
        {
            return (Output(), height, width);
        }
        finally
        {
            ReturnCoefficients();
        }
    }

    // ---------------------------------------------------------------- segments

    private void ReadSegments()
    {
        if (fileSize < 4 || data[0] != 0xFF || data[1] != 0xD8)
        {
            throw new InvalidDataException("not a JPEG file (no start-of-image marker).");
        }

        int at = 2;
        bool scanned = false;
        while (true)
        {
            int marker = NextMarker(ref at);
            if (marker < 0 || marker == 0xD9)
            {
                break;                                                                  // the end, or a file cut short after its last scan
            }

            if (marker is 0x01 or 0xD8 or >= 0xD0 and <= 0xD7)
            {
                continue;
            }

            if (at + 2 > fileSize)
            {
                break;
            }

            int length = data[at] << 8 | data[at + 1];
            if (length < 2 || at + length > fileSize)
            {
                if (scanned)
                {
                    break;
                }

                throw new InvalidDataException($"JPEG segment 0x{marker:X2} runs past the end of the file.");
            }

            var segment = data.AsSpan(at + 2, length - 2);
            switch (marker)
            {
                case 0xC0 or 0xC1 or 0xC2:
                    Frame(segment, marker == 0xC2);
                    break;
                case 0xC3 or 0xC7 or 0xCB or 0xCF:
                    throw new NotSupportedException("lossless JPEG is not read.");
                case 0xC5 or 0xC6 or 0xCD or 0xCE:
                    throw new NotSupportedException("hierarchical JPEG is not read.");
                case 0xC9 or 0xCA or 0xCC:
                    throw new NotSupportedException("arithmetic-coded JPEG is not read; re-save it with Huffman coding.");
                case 0xC4:
                    HuffmanTables(segment);
                    break;
                case 0xDB:
                    QuantizationTables(segment);
                    break;
                case 0xDD:
                    restartInterval = segment.Length >= 2 ? segment[0] << 8 | segment[1] : 0;
                    break;
                case 0xE0:
                    sawJfif |= segment.StartsWith("JFIF\0"u8);
                    break;
                case 0xEE:
                    if (segment.Length >= 12 && segment.StartsWith("Adobe"u8))
                    {
                        sawAdobe = true;
                        adobeTransform = segment[11];
                    }

                    break;
                case 0xDA:
                    if (components.Length == 0)
                    {
                        throw new InvalidDataException("a JPEG scan before its frame header.");
                    }

                    at = Scan(segment, at + length);
                    scanned = true;
                    continue;
            }

            at += length;
        }

        if (!scanned)
        {
            throw new InvalidDataException("a JPEG file without image data.");
        }
    }

    // The next marker at or after `at`, skipping fill bytes and stray data; `at` is left after the marker byte. -1 at the end.
    private int NextMarker(ref int at)
    {
        while (at + 1 < fileSize)
        {
            if (data[at] != 0xFF || data[at + 1] is 0x00 or 0xFF)
            {
                at++;
                continue;
            }

            at += 2;
            return data[at - 1];
        }

        return -1;
    }

    private void Frame(ReadOnlySpan<byte> s, bool isProgressive)
    {
        if (components.Length > 0)
        {
            throw new NotSupportedException("a JPEG file with more than one frame is not read.");
        }

        if (s.Length < 6)
        {
            throw new InvalidDataException("a JPEG frame header too short.");
        }

        if (s[0] != 8)
        {
            throw new NotSupportedException($"{s[0]}-bit JPEG is not read (only 8-bit samples).");
        }

        height = s[1] << 8 | s[2];
        width = s[3] << 8 | s[4];
        int n = s[5];
        if (n is not (1 or 3 or 4) && !(asStored && n == 2))
        {
            throw new NotSupportedException($"JPEG with {n} components is not read (only grey, colour, CMYK and YCCK).");
        }

        if (height == 0)
        {
            throw new NotSupportedException("a JPEG whose height comes after the first scan (a DNL marker) is not read.");
        }

        if (width == 0 || s.Length < 6 + 3 * n)
        {
            throw new InvalidDataException($"a JPEG frame of {width} x {height} with {n} components.");
        }

        progressive = isProgressive;
        components = new Component[n];
        for (int i = 0; i < n; i++)
        {
            int h = s[7 + 3 * i] >> 4, v = s[7 + 3 * i] & 15;
            if (h is < 1 or > 4 || v is < 1 or > 4)
            {
                throw new InvalidDataException($"JPEG sampling factors {h} x {v}.");
            }

            components[i] = new Component { Id = s[6 + 3 * i], H = h, V = v, Table = s[8 + 3 * i] & 3 };
            maxH = Math.Max(maxH, h);
            maxV = Math.Max(maxV, v);
        }

        mcusX = (width + 8 * maxH - 1) / (8 * maxH);
        mcusY = (height + 8 * maxV - 1) / (8 * maxV);
        foreach (var c in components)
        {
            if (maxH % c.H != 0 || maxV % c.V != 0)
            {
                throw new NotSupportedException($"JPEG sampling {c.H} x {c.V} against {maxH} x {maxV} (not a whole ratio) is not read.");
            }

            c.Width = (width * c.H + maxH - 1) / maxH;
            c.Height = (height * c.V + maxV - 1) / maxV;
            c.BlocksPerLine = mcusX * c.H;
            c.BlockRows = mcusY * c.V;
            // A progressive frame's scans add to every block, so its coefficients start as zeros, all of them; a sequential
            // frame's come from the pool when a scan needs them (each block cleared as the scan reaches it, in cache): a
            // strip's when one scan holds every component (SequentialScan), else every block (EnsureWhole).
            if (isProgressive)
            {
                c.Coefficients = new short[checked(c.BlocksPerLine * c.BlockRows * 64)];
                c.Whole = true;
            }
        }
    }

    private void HuffmanTables(ReadOnlySpan<byte> s)
    {
        while (s.Length >= 17)
        {
            int kind = s[0] >> 4, index = s[0] & 15;
            if (kind > 1 || index > 3)
            {
                throw new InvalidDataException($"a JPEG Huffman table of class {kind}, index {index}.");
            }

            var counts = s.Slice(1, 16);
            int total = 0;
            foreach (byte c in counts)
            {
                total += c;
            }

            if (total > 256 || s.Length < 17 + total)
            {
                throw new InvalidDataException("a JPEG Huffman table runs past its segment.");
            }

            var table = new Huffman(counts, s.Slice(17, total));
            (kind == 0 ? dcTables : acTables)[index] = table;
            s = s[(17 + total)..];
        }
    }

    private void QuantizationTables(ReadOnlySpan<byte> s)
    {
        while (s.Length >= 65)
        {
            int precision = s[0] >> 4, index = s[0] & 15;
            int size = precision == 0 ? 64 : 128;
            if (index > 3 || s.Length < 1 + size)
            {
                throw new InvalidDataException("a JPEG quantization table runs past its segment.");
            }

            var table = new int[64];
            for (int k = 0; k < 64; k++)
            {
                table[Natural[k]] = precision == 0 ? s[1 + k] : s[1 + 2 * k] << 8 | s[2 + 2 * k];
            }

            quant[index] = table;
            s = s[(1 + size)..];
        }
    }

    // ---------------------------------------------------------------- entropy-coded data

    // Decodes one scan whose header is `s` and whose data starts at `start`; returns where the data ends.
    private int Scan(ReadOnlySpan<byte> s, int start)
    {
        int n = s.Length > 0 ? s[0] : 0;
        if (n is < 1 or > 4 || s.Length < 4 + 2 * n)
        {
            throw new InvalidDataException("a JPEG scan header too short.");
        }

        var scan = new Component[n];
        for (int i = 0; i < n; i++)
        {
            int id = s[1 + 2 * i];
            scan[i] = Array.Find(components, c => c.Id == id) ?? throw new InvalidDataException($"a JPEG scan names component {id}, which the frame has not.");
            scan[i].DcTable = s[2 + 2 * i] >> 4 & 3;
            scan[i].AcTable = s[2 + 2 * i] & 3;
            scan[i].Predictor = 0;
        }

        int ss = s[1 + 2 * n], se = s[2 + 2 * n], ah = s[3 + 2 * n] >> 4, al = s[3 + 2 * n] & 15;
        if (progressive && (se > 63 || ss > se || ss == 0 && se != 0 || ss > 0 && n != 1 || al > 13))
        {
            throw new InvalidDataException($"a progressive JPEG scan of coefficients {ss} to {se}, bits {ah}/{al}.");
        }

        var mode = !progressive ? Mode.Sequential
            : ss == 0 ? ah == 0 ? Mode.DcFirst : Mode.DcRefine
            : ah == 0 ? Mode.AcFirst : Mode.AcRefine;
        foreach (var c in scan)
        {
            bool needsDc = mode is Mode.Sequential or Mode.DcFirst, needsAc = mode is Mode.Sequential or Mode.AcFirst or Mode.AcRefine;
            if (needsDc && dcTables[c.DcTable] is null || needsAc && acTables[c.AcTable] is null)
            {
                throw new InvalidDataException("a JPEG scan uses a Huffman table that was not defined.");
            }

            if (quant[c.Table] is null)
            {
                throw new InvalidDataException("a JPEG component uses a quantization table that was not defined.");
            }
        }

        position = start;
        bits = 0;
        count = 0;
        eobRun = 0;
        fed = 0;
        if (mode == Mode.Sequential)
        {
            // Every component in this one scan, and no scan after it (an SOS marker cannot appear in entropy-coded data):
            // the image is made as the scan goes, a strip at a time.
            ReadOnlySpan<byte> sos = [0xFF, 0xDA];
            bool strips = output is null && n == components.Length && data.AsSpan(start, fileSize - start).IndexOf(sos) < 0;
            SequentialScan(scan, strips);
            return position;
        }

        int done = 0;
        if (n == 1)
        {
            // One component: blocks in raster order over the component's own size, one block per MCU.
            var c = scan[0];
            int across = (c.Width + 7) / 8, down = (c.Height + 7) / 8;
            for (int by = 0; by < down; by++)
            {
                for (int bx = 0; bx < across; bx++)
                {
                    if (!RanOut)
                    {
                        Block(c, (by * c.BlocksPerLine + bx) * 64, mode, ss, se, ah, al);
                    }

                    if (restartInterval > 0 && ++done % restartInterval == 0 && done < across * down)
                    {
                        Restart(scan);
                    }
                }
            }
        }
        else
        {
            for (int my = 0; my < mcusY; my++)
            {
                for (int mx = 0; mx < mcusX; mx++)
                {
                    foreach (var c in RanOut ? [] : scan)
                    {
                        for (int v = 0; v < c.V; v++)
                        {
                            for (int h = 0; h < c.H; h++)
                            {
                                Block(c, ((my * c.V + v) * c.BlocksPerLine + mx * c.H + h) * 64, mode, ss, se, ah, al);
                            }
                        }
                    }

                    if (restartInterval > 0 && ++done % restartInterval == 0 && done < mcusX * mcusY)
                    {
                        Restart(scan);
                    }
                }
            }
        }

        shortScan |= RanOut;
        return position;
    }

    // Whether the scan's data ran out in an MCU before: the ones after it hold nothing, and are left as they are (zeros in a
    // first scan, so plain mid grey) up to the next restart, as libjpeg leaves them (jdhuff.c, insufficient_data).
    private bool RanOut => fed > count;

    private enum Mode
    {
        Sequential,
        DcFirst,
        DcRefine,
        AcFirst,
        AcRefine,
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Block(Component c, int offset, Mode mode, int ss, int se, int ah, int al)
    {
        var block = c.Coefficients.AsSpan(offset, 64);
        switch (mode)
        {
            case Mode.Sequential:
            {
                int t = dcTables[c.DcTable]!.Decode(this);
                c.Predictor += t == 0 ? 0 : Extend(Receive(t), t);
                block[0] = (short)c.Predictor;
                var ac = acTables[c.AcTable]!;
                for (int k = 1; k < 64;)
                {
                    int rs = ac.Decode(this), r = rs >> 4, size = rs & 15;
                    if (size == 0)
                    {
                        if (r != 15)
                        {
                            break;
                        }

                        k += 16;
                        continue;
                    }

                    k += r;
                    block[Natural[k]] = (short)Extend(Receive(size), size);
                    k++;
                }

                break;
            }

            case Mode.DcFirst:
            {
                int t = dcTables[c.DcTable]!.Decode(this);
                c.Predictor += t == 0 ? 0 : Extend(Receive(t), t);
                block[0] = (short)(c.Predictor << al);
                break;
            }

            case Mode.DcRefine:
                if (Receive(1) != 0)
                {
                    block[0] |= (short)(1 << al);
                }

                break;
            case Mode.AcFirst:
            {
                if (eobRun > 0)
                {
                    eobRun--;
                    break;
                }

                var ac = acTables[c.AcTable]!;
                for (int k = ss; k <= se;)
                {
                    int rs = ac.Decode(this), r = rs >> 4, size = rs & 15;
                    if (size == 0)
                    {
                        if (r < 15)
                        {
                            eobRun = (1 << r) - 1 + (r > 0 ? Receive(r) : 0);
                            break;
                        }

                        k += 16;
                        continue;
                    }

                    k += r;
                    block[Natural[k]] = (short)(Extend(Receive(size), size) * (1 << al));
                    k++;
                }

                break;
            }

            case Mode.AcRefine:
                AcRefine(c, block, ss, se, al);
                break;
        }
    }

    // A sequential scan (baseline and extended files): every block in one loop, the bit reader in locals. Bytes come eight
    // at a time while the next 0xFF (found with IndexOf) is at least eight bytes away, else one at a time as Fill takes
    // them (a stuffed 0xFF 0x00, or a marker that stops the reader and feeds zero bits). An AC code whose value bits also
    // lie in the lookahead is one lookup (Huffman.Combined). The same bits are read in the same order as Block reads them.
    // With `strips`, the blocks of a strip of MCU rows are decoded into a strip's buffer, and the strip is made into the
    // image's rows (EmitStrip) before the next is decoded.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void SequentialScan(Component[] scan, bool strips)
    {
        byte[] bytes = data;
        int size = fileSize, pos = position, nextFF = NextFF(bytes, pos, size);
        ulong bits = 0;
        int count = 0;
        var natural = Natural;
        int n = scan.Length;
        int unitsAcross = n == 1 ? (scan[0].Width + 7) / 8 : mcusX, unitsDown = n == 1 ? (scan[0].Height + 7) / 8 : mcusY;
        int units = unitsAcross * unitsDown, done = 0;

        // The blocks of one unit (an MCU, or one block of a lone component), in their order: component, row and column.
        int perUnit = 0, stripUnits = int.MaxValue;
        if (strips)
        {
            BeginOutput();
            stripUnits = n == 1 ? stripMcuRows * scan[0].V : stripMcuRows;            // a lone component's units are its block rows
        }

        foreach (var c in scan)
        {
            perUnit += n == 1 ? 1 : c.H * c.V;
            c.Scanned = true;                                                           // its blocks are all decoded below
            if (!strips)
            {
                EnsureWhole(c);
                continue;
            }

            if (c.Pooled)
            {
                ArrayPool<short>.Shared.Return(c.Coefficients);
            }

            c.Coefficients = ArrayPool<short>.Shared.Rent(checked(stripMcuRows * c.V * c.BlocksPerLine * 64));
            (c.Pooled, c.Whole, c.BlockRow0) = (true, false, 0);
        }

        var unitComponent = new Component[perUnit];
        var unitOffset = new int[perUnit];                                              // the block's offset at unit (0, 0)
        var unitDown = new int[perUnit];                                                // and per unit down and across
        var unitAcross = new int[perUnit];
        var unitDc = new Huffman[perUnit];
        var unitAc = new Huffman[perUnit];
        for (int i = 0, b = 0; i < n; i++)
        {
            var c = scan[i];
            int v = n == 1 ? 1 : c.V, h = n == 1 ? 1 : c.H;
            for (int dy = 0; dy < v; dy++)
            {
                for (int dx = 0; dx < h; dx++, b++)
                {
                    (unitComponent[b], unitOffset[b], unitDown[b], unitAcross[b]) = (c, (dy * c.BlocksPerLine + dx) * 64, v * c.BlocksPerLine * 64, h * 64);
                    (unitDc[b], unitAc[b]) = (dcTables[c.DcTable]!, acTables[c.AcTable]!);
                }
            }
        }

        ref byte zigzag = ref MemoryMarshal.GetArrayDataReference(natural);
        for (int uy = 0; uy < unitsDown; uy++)
        {
            int row = uy % stripUnits;                                                  // the unit row in the coefficients held
            for (int ux = 0; ux < unitsAcross; ux++)
            {
                bool ranOut = fed > count;                                              // in a unit before: nothing is left for this one (RanOut)
                for (int b = 0; b < perUnit; b++)
                {
                    var c = unitComponent[b];
                    var block = c.Coefficients.AsSpan(unitOffset[b] + row * unitDown[b] + ux * unitAcross[b], 64);
                    block.Clear();
                    if (ranOut)
                    {
                        continue;
                    }

                    ref short first = ref MemoryMarshal.GetReference(block);
                    var dc = unitDc[b];
                    var ac = unitAc[b];

                    // The DC difference.
                    if (count < 32)
                    {
                        Refill(ref bits, ref count, ref pos, ref nextFF, bytes, size);
                    }

                    int code = dc.Lookup(bits), length = code >> 8, t = code & 0xFF;
                    bits <<= length;
                    count -= length;
                    if (t != 0)
                    {
                        if (count < t)
                        {
                            Refill(ref bits, ref count, ref pos, ref nextFF, bytes, size);
                        }

                        int value = (int)(bits >> (64 - t));
                        bits <<= t;
                        count -= t;
                        c.Predictor += Extend(value, t);
                    }

                    block[0] = (short)c.Predictor;

                    // The AC coefficients.
                    var combined = ac.Combined;
                    for (int k = 1; k < 64;)
                    {
                        if (count < 32)
                        {
                            Refill(ref bits, ref count, ref pos, ref nextFF, bytes, size);
                        }

                        int entry = combined[(int)(bits >> (64 - Huffman.LookBits))];
                        if (entry != 0)
                        {
                            int used = entry & 0xFF;
                            k += (entry >> 8) & 0xFF;
                            bits <<= used;
                            count -= used;
                            Unsafe.Add(ref first, Unsafe.Add(ref zigzag, k)) = (short)(entry >> 16);   // k <= 78: Natural's length
                            k++;
                            continue;
                        }

                        code = ac.Lookup(bits);
                        length = code >> 8;
                        bits <<= length;
                        count -= length;
                        int rs = code & 0xFF;
                        int r = rs >> 4, s = rs & 15;
                        if (s == 0)
                        {
                            if (r != 15)
                            {
                                break;
                            }

                            k += 16;
                            continue;
                        }

                        k += r;
                        int coefficient = (int)(bits >> (64 - s));
                        bits <<= s;
                        count -= s;
                        Unsafe.Add(ref first, Unsafe.Add(ref zigzag, k)) = (short)Extend(coefficient, s);
                        k++;
                    }
                }

                if (restartInterval > 0 && ++done % restartInterval == 0 && done < units)
                {
                    // The bits left are padding; the next marker should be RSTn; predictions restart.
                    ranOut = fed > count;
                    shortRow = shortRow < 0 && ranOut ? n == 1 ? uy / scan[0].V : uy : shortRow;
                    bits = 0;
                    count = 0;
                    foreach (var c in scan)
                    {
                        c.Predictor = 0;
                    }

                    int at = pos;
                    bool restarts = NextMarker(ref at) is >= 0xD0 and <= 0xD7;
                    pos = restarts ? at : pos;
                    fed = ranOut && !restarts ? 1 : 0;                                  // out of data for good without the marker

                    nextFF = NextFF(bytes, pos, size);
                }
            }

            if (fed > count && shortRow < 0)
            {
                shortRow = n == 1 ? uy / scan[0].V : uy;
            }

            if (strips && (row == stripUnits - 1 || uy == unitsDown - 1))
            {
                EmitStrip(uy / stripUnits, last: uy == unitsDown - 1);
                foreach (var c in scan)
                {
                    c.BlockRow0 += stripMcuRows * c.V;                                  // the next strip's blocks go where these were
                }
            }
        }

        position = pos;
    }

    // Where the next 0xFF at or after `from` lies (the end when none does).
    private static int NextFF(byte[] bytes, int from, int size)
    {
        int found = from < size ? bytes.AsSpan(from, size - from).IndexOf((byte)0xFF) : -1;
        return found < 0 ? size : from + found;
    }

    // At least 57 bits in `bits` (zeros past a marker or the end): eight bytes at once while no 0xFF is among them (the bits
    // below `count` then hold the next byte's first bits, which the next load writes again), else a byte at a time as Fill.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Refill(ref ulong bits, ref int count, ref int pos, ref int nextFF, byte[] bytes, int size)
    {
        if (pos + 8 <= nextFF)
        {
            bits |= BinaryPrimitives.ReadUInt64BigEndian(bytes.AsSpan(pos, 8)) >> count;
            pos += (63 - count) >> 3;
            count |= 56;
            return;
        }

        (bits, count, pos, nextFF) = SlowRefill(bits, count, pos, nextFF, bytes, size);
    }

    // Refill's byte-at-a-time path (Fill's), its state passed and returned by value so the scan's locals stay in registers.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private (ulong Bits, int Count, int Pos, int NextFF) SlowRefill(ulong bits, int count, int pos, int nextFF, byte[] bytes, int size)
    {
        while (count <= 56)
        {
            int b = 0;
            if (pos < size)
            {
                b = bytes[pos];
                if (b == 0xFF)
                {
                    int next = pos + 1 < size ? bytes[pos + 1] : 0xD9;
                    if (next == 0x00)
                    {
                        pos += 2;
                    }
                    else
                    {
                        b = 0;                                                          // a marker: stay before it
                        fed += 8;
                    }
                }
                else
                {
                    pos++;
                }
            }
            else
            {
                fed += 8;
            }

            bits |= (ulong)b << (56 - count);
            count += 8;
        }

        if (pos > nextFF)
        {
            nextFF = NextFF(bytes, pos, size);
        }

        return (bits, count, pos, nextFF);
    }

    // A refinement scan of AC coefficients (T.81 G.1.2.3, as jdphuff.c decode_mcu_AC_refine): one more bit of every
    // coefficient already non-zero, and new coefficients of magnitude 1 << al.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AcRefine(Component c, Span<short> block, int ss, int se, int al)
    {
        int p1 = 1 << al, m1 = -1 << al;
        int k = ss;
        if (eobRun == 0)
        {
            var ac = acTables[c.AcTable]!;
            for (; k <= se; k++)
            {
                int rs = ac.Decode(this), r = rs >> 4, size = rs & 15, value = 0;
                if (size != 0)
                {
                    value = Receive(1) != 0 ? p1 : m1;                                  // size is always 1 here
                }
                else if (r != 15)
                {
                    eobRun = (1 << r) + (r > 0 ? Receive(r) : 0);
                    break;
                }

                do
                {
                    ref short coefficient = ref block[Natural[k]];
                    if (coefficient != 0)
                    {
                        Refine(ref coefficient, p1, m1);
                    }
                    else if (--r < 0)
                    {
                        break;                                                          // the zero the new value goes to
                    }

                    k++;
                }
                while (k <= se);

                if (value != 0)
                {
                    block[Natural[k]] = (short)value;
                }
            }
        }

        if (eobRun > 0)
        {
            for (; k <= se; k++)
            {
                ref short coefficient = ref block[Natural[k]];
                if (coefficient != 0)
                {
                    Refine(ref coefficient, p1, m1);
                }
            }

            eobRun--;
        }
    }

    private void Refine(ref short coefficient, int p1, int m1)
    {
        if (Receive(1) != 0 && (coefficient & p1) == 0)
        {
            coefficient += (short)(coefficient >= 0 ? p1 : m1);
        }
    }

    // After `restartInterval` MCUs: the bits left are padding; the next marker should be RSTn; predictions restart.
    private void Restart(Component[] scan)
    {
        bool ranOut = RanOut;
        shortScan |= ranOut;
        bits = 0;
        count = 0;
        eobRun = 0;
        foreach (var c in scan)
        {
            c.Predictor = 0;
        }

        int at = position;
        bool restarts = NextMarker(ref at) is >= 0xD0 and <= 0xD7;
        position = restarts ? at : position;
        fed = ranOut && !restarts ? 1 : 0;                                              // out of data for good without the marker
    }

    // Keeps at least 57 bits in the buffer (zeros past a marker or the end).
    private void Fill()
    {
        while (count <= 56)
        {
            int b = 0;
            if (position < fileSize)
            {
                b = data[position];
                if (b == 0xFF)
                {
                    int next = position + 1 < fileSize ? data[position + 1] : 0xD9;
                    if (next == 0x00)
                    {
                        position += 2;
                    }
                    else
                    {
                        b = 0;                                                          // a marker: stay before it
                        fed += 8;
                    }
                }
                else
                {
                    position++;
                }
            }
            else
            {
                fed += 8;
            }

            bits |= (ulong)b << (56 - count);
            count += 8;
        }
    }

    private int Receive(int n)
    {
        if (count < n)
        {
            Fill();
        }

        int value = (int)(bits >> (64 - n));
        bits <<= n;
        count -= n;
        return value;
    }

    // The value of `size` received bits (T.81 F.2.2.1's EXTEND).
    private static int Extend(int value, int size) => value < 1 << (size - 1) ? value - (1 << size) + 1 : value;

    private sealed class Component
    {
        public int Id, H, V, Table, DcTable, AcTable, Predictor;
        public int Width, Height, BlocksPerLine, BlockRows;
        public short[] Coefficients = [];
        public int BlockRow0;                                                           // the block row Coefficients starts at
        public bool Pooled, Scanned, Whole;
    }

    // A Huffman table: codes of up to 9 bits from one lookup, longer ones from the canonical code limits.
    private sealed class Huffman
    {
        public const int LookBits = 9;
        private readonly ushort[] fast = new ushort[1 << LookBits];                     // (length << 8 | symbol), 0 when longer
        private readonly int[] maxCode = new int[17], offset = new int[17];
        private readonly byte[] symbols;

        public Huffman(ReadOnlySpan<byte> counts, ReadOnlySpan<byte> values)
        {
            symbols = values.ToArray();
            int code = 0, k = 0;
            for (int length = 1; length <= 16; length++)
            {
                offset[length] = k - code;                                              // symbol index = code + offset
                for (int i = 0; i < counts[length - 1]; i++, k++, code++)
                {
                    if (length <= LookBits)
                    {
                        int shift = LookBits - length;
                        int run = symbols[k] >> 4, size = symbols[k] & 15;
                        for (int fill = 0; fill < 1 << shift; fill++)
                        {
                            fast[code << shift | fill] = (ushort)(length << 8 | symbols[k]);
                            if (size != 0 && length + size <= LookBits)
                            {
                                Combined[code << shift | fill] = Extend(fill >> (shift - size), size) << 16 | run << 8 | (length + size);
                            }
                        }
                    }
                }

                maxCode[length] = counts[length - 1] > 0 ? code - 1 : -1;
                code <<= 1;
            }

        }

        // For an AC table: a code and its value bits in one lookup where both lie in the lookahead, as
        // (value << 16 | run << 8 | bits used); 0 where they do not (EOB, ZRL, longer codes).
        public int[] Combined { get; } = new int[1 << LookBits];

        // The symbol the top of `bits` codes, as (length << 8 | symbol); a code that is not one (damaged data) is a zero of 16 bits.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int Lookup(ulong bits)
        {
            int entry = fast[(int)(bits >> (64 - LookBits))];
            return entry != 0 ? entry : LookupLong(bits);
        }

        private int LookupLong(ulong bits)
        {
            int look = (int)(bits >> 48);
            for (int length = LookBits + 1; length <= 16; length++)
            {
                int code = look >> (16 - length);
                if (code <= maxCode[length])
                {
                    int index = code + offset[length];
                    return length << 8 | ((uint)index < (uint)symbols.Length ? symbols[index] : 0);
                }
            }

            return 16 << 8;
        }

        public int Decode(JpegDecoder reader)
        {
            if (reader.count < 16)
            {
                reader.Fill();
            }

            int entry = fast[(int)(reader.bits >> (64 - LookBits))];
            if (entry != 0)
            {
                int length = entry >> 8;
                reader.bits <<= length;
                reader.count -= length;
                return entry & 0xFF;
            }

            int look = (int)(reader.bits >> 48);
            for (int length = LookBits + 1; length <= 16; length++)
            {
                int code = look >> (16 - length);
                if (code <= maxCode[length])
                {
                    reader.bits <<= length;
                    reader.count -= length;
                    int index = code + offset[length];
                    return (uint)index < (uint)symbols.Length ? symbols[index] : 0;
                }
            }

            reader.bits <<= 16;                                                         // not a code (damaged data): a zero, as libjpeg gives
            reader.count -= 16;
            return 0;
        }
    }

    // ---------------------------------------------------------------- pixels

    private byte[][] Output()
    {
        if (output is { } made)
        {
            return made;                                                                // made as its one scan went
        }

        foreach (var c in components)
        {
            if (!c.Whole)
            {
                EnsureWhole(c);
            }

            if (c.Pooled && !c.Scanned)
            {
                c.Coefficients.AsSpan().Clear();                                        // no scan reached it: zeros, as a new array
            }
        }

        BeginOutput();
        int strips = (mcusY + stripMcuRows - 1) / stripMcuRows;
        for (int strip = 0; strip < strips; strip++)
        {
            EmitStrip(strip, last: strip == strips - 1);
        }

        return output!;
    }

    // The output planes, and each component's window of sample rows for a strip of MCU rows: enough rows that the
    // conversion gives every CPU thread two bands of 16 rows (the whole image when it is shorter).
    private void BeginOutput()
    {
        int n = components.Length;
        rgb = n == 3 && (sawJfif ? false
            : sawAdobe ? adobeTransform == 0
            : components[0].Id == 'R' && components[1].Id == 'G' && components[2].Id == 'B');
        ycck = n == 4 && sawAdobe && adobeTransform == 2;
        if (asStored && !sawAdobe && transformSaid >= 0)
        {
            (rgb, ycck) = (n == 3 && transformSaid == 0, n == 4 && transformSaid != 0);
        }

        var planes = new byte[asStored ? n : n == 1 ? 1 : 3][];
        for (int i = 0; i < planes.Length; i++)
        {
            planes[i] = GC.AllocateUninitializedArray<byte>(checked(width * height));         // every byte written by EmitStrip
        }

        stripMcuRows = Math.Clamp((2 * 16 * ComputeResources.MaxCpuThreads + 8 * maxV - 1) / (8 * maxV), 1, mcusY);
        windows = new byte[n][];
        windowFirst = new int[n];
        for (int i = 0; i < n; i++)
        {
            var c = components[i];
            windows[i] = ArrayPool<byte>.Shared.Rent(checked((Context + stripMcuRows * c.V * 8) * c.BlocksPerLine * 8));   // every row read is written first
        }

        (output, rowsWritten) = (planes, 0);
    }

    // Strip `strip` of MCU rows: each component's blocks of it (its coefficients from block row BlockRow0) through the
    // inverse DCT into its window, after the row above the strip kept from the last; then every output row whose samples
    // are all there (all, for the last strip; else all but the last row, whose upsampling may read the next strip's
    // first) converted into the output planes.
    private void EmitStrip(int strip, bool last)
    {
        for (int i = 0; i < components.Length; i++)
        {
            var c = components[i];
            int perStrip = stripMcuRows * c.V, b0 = strip * perStrip, b1 = Math.Min(b0 + perStrip, (c.Height + 7) / 8);
            int stride = c.BlocksPerLine * 8, across = (c.Width + 7) / 8, row0 = c.BlockRow0;
            var window = windows[i];
            if (strip > 0)
            {
                int kept = b0 * 8 - Context - windowFirst[i];                           // where the row above the strip is now
                window.AsSpan(kept * stride, Context * stride).CopyTo(window);
            }

            windowFirst[i] = b0 * 8 - Context;
            var coefficients = c.Coefficients;
            var table = quant[c.Table] ?? throw new InvalidDataException("a JPEG component without a quantization table.");
            HostParallel.For(b1 - b0, 1, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (first, end) =>
            {
                Span<int> workspace = stackalloc int[64];
                for (int by = b0 + first; by < b0 + end; by++)
                {
                    for (int bx = 0; bx < across; bx++)
                    {
                        var block = coefficients.AsSpan(((by - row0) * c.BlocksPerLine + bx) * 64, 64);
                        var target = window.AsSpan((Context + (by - b0) * 8) * stride + bx * 8);
                        if (Vector256.IsHardwareAccelerated)
                        {
                            IdctVector(block, table, target, stride);
                        }
                        else
                        {
                            Idct(block, table, target, stride, workspace);
                        }
                    }
                }
            });
        }

        int rows = last ? height : Math.Min(height, (strip + 1) * stripMcuRows * maxV * 8 - Context);
        if (rows > rowsWritten)
        {
            ConvertRows(rowsWritten, rows);
            rowsWritten = rows;
        }

        if (last)
        {
            ReturnWindows();
        }
    }

    // Output rows [from, to): each row's samples of every component (a window's own row where the component is not
    // subsampled, else upsampled into a row buffer), then the colour conversion straight into the output planes, a band
    // of rows at a time over the cores.
    private void ConvertRows(int from, int to)
    {
        int n = components.Length, w = width, widest = 0;
        var planes = output!;
        foreach (var c in components)
        {
            widest = Math.Max(widest, c.Width);
        }

        HostParallel.For(to - from, 16, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (first, last) =>
        {
            var buffers = new byte[n][];
            int[] sums = ArrayPool<int>.Shared.Rent(widest);
            ushort[] narrowSums = ArrayPool<ushort>.Shared.Rent(widest + Vector<ushort>.Count);
            byte[] wide = ArrayPool<byte>.Shared.Rent(2 * widest);
            for (int i = 0; i < n; i++)
            {
                buffers[i] = ArrayPool<byte>.Shared.Rent(w);
            }

            try
            {
                for (int y = from + first; y < from + last; y++)
                {
                    int at = y * w;
                    var s0 = ComponentRow(0, y, buffers[0], sums, narrowSums, wide);
                    if (n == 1)
                    {
                        s0.CopyTo(planes[0].AsSpan(at, w));
                        continue;
                    }

                    var s1 = ComponentRow(1, y, buffers[1], sums, narrowSums, wide);
                    if (n == 2)
                    {
                        s0.CopyTo(planes[0].AsSpan(at, w));
                        s1.CopyTo(planes[1].AsSpan(at, w));
                        continue;
                    }

                    var s2 = ComponentRow(2, y, buffers[2], sums, narrowSums, wide);
                    if (n == 4 && asStored)
                    {
                        ComponentRow(3, y, buffers[3], sums, narrowSums, wide).CopyTo(planes[3].AsSpan(at, w));
                        if (ycck)
                        {
                            InkRow(s0, s1, s2, planes[0].AsSpan(at, w), planes[1].AsSpan(at, w), planes[2].AsSpan(at, w));
                        }
                        else
                        {
                            s0.CopyTo(planes[0].AsSpan(at, w));
                            s1.CopyTo(planes[1].AsSpan(at, w));
                            s2.CopyTo(planes[2].AsSpan(at, w));
                        }
                    }
                    else if (n == 4)
                    {
                        CmykRow(s0, s1, s2, ComponentRow(3, y, buffers[3], sums, narrowSums, wide), ycck,
                            planes[0].AsSpan(at, w), planes[1].AsSpan(at, w), planes[2].AsSpan(at, w));
                    }
                    else if (rgb)
                    {
                        s0.CopyTo(planes[0].AsSpan(at, w));
                        s1.CopyTo(planes[1].AsSpan(at, w));
                        s2.CopyTo(planes[2].AsSpan(at, w));
                    }
                    else
                    {
                        YccRow(s0, s1, s2, planes[0].AsSpan(at, w), planes[1].AsSpan(at, w), planes[2].AsSpan(at, w));
                    }
                }
            }
            finally
            {
                ArrayPool<int>.Shared.Return(sums);
                ArrayPool<ushort>.Shared.Return(narrowSums);
                ArrayPool<byte>.Shared.Return(wide);
                foreach (var buffer in buffers)
                {
                    ArrayPool<byte>.Shared.Return(buffer);
                }
            }
        });
    }

    // Output row y of component i at the image's size, from the component's window of sample rows (rows from windowFirst):
    // the window's own row when the component has the largest sampling; libjpeg's fancy (triangle) upsampling for 2:1 in either direction or both; repeated samples for other ratios.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private ReadOnlySpan<byte> ComponentRow(int i, int y, byte[] buffer, int[] sums, ushort[] narrowSums, byte[] wide)
    {
        var c = components[i];
        var plane = windows[i];
        int top = windowFirst[i];
        int stride = c.BlocksPerLine * 8, cw = c.Width, ch = c.Height, w = width;
        int rx = maxH / c.H, ry = maxV / c.V;
        if (rx == 1 && ry == 1)
        {
            return plane.AsSpan((y - top) * stride, w);
        }

        var target = buffer.AsSpan(0, w);
        bool fancy = rx == 2 && ry is 1 or 2 || rx == 1 && ry == 2;
        if (!fancy || cw < 2 && rx == 2)
        {
            var source = plane.AsSpan((Math.Min(y / ry, ch - 1) - top) * stride);
            for (int x = 0; x < w; x++)
            {
                target[x] = source[Math.Min(x / rx, cw - 1)];
            }

            return target;
        }

        int r = y / ry, v = y % ry;
        var current = plane.AsSpan((r - top) * stride, cw);
        if (ry == 1)
        {
            H2V1(current, target, wide);
            return target;
        }

        // Vertically: three parts of this row and one of the row above (for the upper output row) or below (for the
        // lower), the edges repeated.
        var other = plane.AsSpan((Math.Clamp(v == 0 ? r - 1 : r + 1, 0, ch - 1) - top) * stride, cw);
        if (rx == 2)
        {
            FancyH2V2(current, other, target, narrowSums, sums, wide);
            return target;
        }

        var row = sums.AsSpan(0, cw);
        for (int x = 0; x < cw; x++)
        {
            row[x] = current[x] * 3 + other[x];
        }

        if (rx == 1)
        {
            int bias = v == 0 ? 1 : 2;                                                  // jdsample.c h1v2_fancy_upsample
            for (int x = 0; x < w; x++)
            {
                target[x] = (byte)((row[x] + bias) >> 2);
            }
        }
        else
        {
            H2V2(row, target, wide);
        }

        return target;
    }

    // jdsample.c h2v2_fancy_upsample for one output row: the column sums (3/4 of `current`, 1/4 of `other`; at most 1,020,
    // so 16-bit lanes hold them and their weighted sums), then each output pair from a sum and its neighbours. Vectors of
    // pairs where they are accelerated on a little-endian host (a pair is one 16-bit lane, odd << 8 | even, stored as its
    // two bytes); the edges and the rest as H2V2.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FancyH2V2(ReadOnlySpan<byte> current, ReadOnlySpan<byte> other, Span<byte> target, ushort[] sums, int[] row, byte[] wide)
    {
        int n = current.Length, lanes = Vector<ushort>.Count;
        if (!Vector.IsHardwareAccelerated || !BitConverter.IsLittleEndian || n < lanes + 2)
        {
            for (int x = 0; x < n; x++)
            {
                row[x] = current[x] * 3 + other[x];
            }

            H2V2(row.AsSpan(0, n), target, wide);
            return;
        }

        var three = new Vector<ushort>(3);
        int x0 = 0;
        for (; x0 + Vector<byte>.Count <= n; x0 += Vector<byte>.Count)
        {
            Vector.Widen(new Vector<byte>(current[x0..]), out var c0, out var c1);
            Vector.Widen(new Vector<byte>(other[x0..]), out var o0, out var o1);
            (c0 * three + o0).CopyTo(sums.AsSpan(x0));
            (c1 * three + o1).CopyTo(sums.AsSpan(x0 + lanes));
        }

        for (; x0 < n; x0++)
        {
            sums[x0] = (ushort)(current[x0] * 3 + other[x0]);
        }

        // Pairs 1 .. n - 2 in vectors (each needs its left and right neighbour), the first and last pairs as H2V2 makes them.
        int w = target.Length;
        var eight = new Vector<ushort>(8);
        var seven = new Vector<ushort>(7);
        var pairs = MemoryMarshal.Cast<byte, ushort>(target);                             // whole pairs only: 2i + 1 < w
        int last = Math.Min(n - 2, (w >> 1) - 1);                                        // the last pair index written here
        int i = 1;
        for (; i + lanes - 1 <= last; i += lanes)
        {
            var s = new Vector<ushort>(sums.AsSpan(i));
            var left = new Vector<ushort>(sums.AsSpan(i - 1));
            var right = new Vector<ushort>(sums.AsSpan(i + 1));
            var even = Vector.ShiftRightLogical(s * three + left + eight, 4);
            var odd = Vector.ShiftRightLogical(s * three + right + seven, 4);
            (even | Vector.ShiftLeft(odd, 8)).CopyTo(pairs[i..]);
        }

        for (; i <= n - 2; i++)
        {
            int value = sums[i] * 3;
            Put(target, 2 * i, (value + sums[i - 1] + 8) >> 4);
            Put(target, 2 * i + 1, (value + sums[i + 1] + 7) >> 4);
        }

        Put(target, 0, (sums[0] * 4 + 8) >> 4);
        Put(target, 1, (sums[0] * 3 + sums[1] + 7) >> 4);
        Put(target, 2 * n - 2, (sums[n - 1] * 3 + sums[n - 2] + 8) >> 4);
        Put(target, 2 * n - 1, (sums[n - 1] * 4 + 7) >> 4);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Put(Span<byte> target, int at, int value)
        {
            if (at < target.Length)
            {
                target[at] = (byte)value;
            }
        }
    }

    // jdcolor.c's constants (16 fractional bits, rounded as libjpeg rounds them), the ones its tables are made of.
    private static readonly int FixCrToR = Fix(1.40200), FixCbToB = Fix(1.77200), FixCrToG = Fix(0.71414), FixCbToG = Fix(0.34414);

    private static int Fix(double v) => (int)(v * (1 << 16) + 0.5);

    // One row of YCbCr to RGB, as the tables give it (CrToR, CbToB, CbToG + CrToG): the same integer formula on a vector
    // of pixels at a time, then a scalar tail through the tables.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void YccRow(ReadOnlySpan<byte> luma, ReadOnlySpan<byte> cb, ReadOnlySpan<byte> cr, Span<byte> red, Span<byte> green, Span<byte> blue)
    {
        int x = 0, n = Vector<byte>.Count, w = red.Length;
        if (Vector.IsHardwareAccelerated && w >= n)
        {
            var half = new Vector<int>(1 << 15);
            var centre = new Vector<int>(128);
            var top = new Vector<int>(255);
            var toR = new Vector<int>(FixCrToR);
            var toB = new Vector<int>(FixCbToB);
            var crToG = new Vector<int>(-FixCrToG);
            var cbToG = new Vector<int>(-FixCbToG);
            for (; x <= w - n; x += n)
            {
                Vector.Widen(new Vector<byte>(luma[x..]), out var y01, out var y23);
                Vector.Widen(new Vector<byte>(cb[x..]), out var b01, out var b23);
                Vector.Widen(new Vector<byte>(cr[x..]), out var r01, out var r23);
                Vector.Widen(y01, out var y0, out var y1);
                Vector.Widen(y23, out var y2, out var y3);
                Vector.Widen(b01, out var b0, out var b1);
                Vector.Widen(b23, out var b2, out var b3);
                Vector.Widen(r01, out var r0, out var r1);
                Vector.Widen(r23, out var r2, out var r3);
                Pixel(y0, b0, r0, out var oR0, out var oG0, out var oB0);
                Pixel(y1, b1, r1, out var oR1, out var oG1, out var oB1);
                Pixel(y2, b2, r2, out var oR2, out var oG2, out var oB2);
                Pixel(y3, b3, r3, out var oR3, out var oG3, out var oB3);
                Vector.Narrow(Vector.Narrow(oR0, oR1), Vector.Narrow(oR2, oR3)).CopyTo(red[x..]);
                Vector.Narrow(Vector.Narrow(oG0, oG1), Vector.Narrow(oG2, oG3)).CopyTo(green[x..]);
                Vector.Narrow(Vector.Narrow(oB0, oB1), Vector.Narrow(oB2, oB3)).CopyTo(blue[x..]);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            void Pixel(Vector<uint> yy, Vector<uint> bb, Vector<uint> rr, out Vector<uint> oR, out Vector<uint> oG, out Vector<uint> oB)
            {
                var l = Vector.AsVectorInt32(yy);
                var xb = Vector.AsVectorInt32(bb) - centre;
                var xr = Vector.AsVectorInt32(rr) - centre;
                oR = Clamp(l + Vector.ShiftRightArithmetic(toR * xr + half, 16));
                oG = Clamp(l + Vector.ShiftRightArithmetic(cbToG * xb + half + crToG * xr, 16));
                oB = Clamp(l + Vector.ShiftRightArithmetic(toB * xb + half, 16));
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            Vector<uint> Clamp(Vector<int> v) => Vector.AsVectorUInt32(Vector.Min(Vector.Max(v, Vector<int>.Zero), top));
        }

        for (; x < w; x++)
        {
            int l = luma[x], b = cb[x], r = cr[x];
            red[x] = (byte)Math.Clamp(l + CrToR[r], 0, 255);
            green[x] = (byte)Math.Clamp(l + ((CbToG[b] + CrToG[r]) >> 16), 0, 255);
            blue[x] = (byte)Math.Clamp(l + CbToB[b], 0, 255);
        }
    }

    // One row of four components to RGB as Pillow gives them: libjpeg turns YCCK (Adobe transform 2) into CMYK (jdcolor.c
    // ycck_cmyk_convert: the inverse of the YCbCr colours, K kept); Pillow reads every CMYK JPEG as inverted (Adobe's
    // convention, its "CMYK;I", with or without the Adobe segment), then converts with its cmyk2rgb: each channel is
    // (255 - K) - C * (255 - K) / 255, rounded as Pillow's MULDIV255.
    private static void CmykRow(ReadOnlySpan<byte> c, ReadOnlySpan<byte> m, ReadOnlySpan<byte> y, ReadOnlySpan<byte> k, bool ycck,
        Span<byte> red, Span<byte> green, Span<byte> blue)
    {
        for (int i = 0; i < red.Length; i++)
        {
            int cyan = c[i], magenta = m[i], yellow = y[i], black = k[i];
            if (ycck)
            {
                int luma = cyan, chromaBlue = magenta, chromaRed = yellow;
                cyan = Math.Clamp(255 - (luma + CrToR[chromaRed]), 0, 255);
                magenta = Math.Clamp(255 - (luma + ((CbToG[chromaBlue] + CrToG[chromaRed]) >> 16)), 0, 255);
                yellow = Math.Clamp(255 - (luma + CbToB[chromaBlue]), 0, 255);
            }

            (cyan, magenta, yellow, black) = (255 - cyan, 255 - magenta, 255 - yellow, 255 - black);
            int nk = 255 - black;
            red[i] = (byte)Math.Clamp(nk - MulDiv255(cyan, nk), 0, 255);
            green[i] = (byte)Math.Clamp(nk - MulDiv255(magenta, nk), 0, 255);
            blue[i] = (byte)Math.Clamp(nk - MulDiv255(yellow, nk), 0, 255);
        }

        static int MulDiv255(int a, int b)
        {
            int t = a * b + 128;
            return ((t >> 8) + t) >> 8;
        }
    }

    // One row of light and colour differences to cyan, magenta and yellow (jdcolor.c's ycck_cmyk_convert: what the red,
    // green and blue of them lack of full light).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void InkRow(ReadOnlySpan<byte> light, ReadOnlySpan<byte> blueness, ReadOnlySpan<byte> redness, Span<byte> cyan, Span<byte> magenta, Span<byte> yellow)
    {
        YccRow(light, blueness, redness, cyan, magenta, yellow);
        SampleImages.Invert(cyan);
        SampleImages.Invert(magenta);
        SampleImages.Invert(yellow);
    }

    // jdsample.c h2v1_fancy_upsample: each output sample is 3/4 of the nearer input sample and 1/4 of the further one.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void H2V1(ReadOnlySpan<byte> input, Span<byte> target, byte[] wide)
    {
        int n = input.Length;
        wide[0] = input[0];
        wide[1] = (byte)((input[0] * 3 + input[1] + 2) >> 2);
        for (int i = 1; i < n - 1; i++)
        {
            int value = input[i] * 3;
            wide[2 * i] = (byte)((value + input[i - 1] + 1) >> 2);
            wide[2 * i + 1] = (byte)((value + input[i + 1] + 2) >> 2);
        }

        wide[2 * n - 2] = (byte)((input[n - 1] * 3 + input[n - 2] + 1) >> 2);
        wide[2 * n - 1] = input[n - 1];
        wide.AsSpan(0, target.Length).CopyTo(target);
    }

    // jdsample.c h2v2_fancy_upsample, horizontally, on column sums already 3/4 this row and 1/4 the other.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void H2V2(ReadOnlySpan<int> sums, Span<byte> target, byte[] wide)
    {
        int n = sums.Length;
        wide[0] = (byte)((sums[0] * 4 + 8) >> 4);
        wide[1] = (byte)((sums[0] * 3 + sums[1] + 7) >> 4);
        for (int i = 1; i < n - 1; i++)
        {
            int value = sums[i] * 3;
            wide[2 * i] = (byte)((value + sums[i - 1] + 8) >> 4);
            wide[2 * i + 1] = (byte)((value + sums[i + 1] + 7) >> 4);
        }

        wide[2 * n - 2] = (byte)((sums[n - 1] * 3 + sums[n - 2] + 8) >> 4);
        wide[2 * n - 1] = (byte)((sums[n - 1] * 4 + 7) >> 4);
        wide.AsSpan(0, target.Length).CopyTo(target);
    }

    // jidctint.c's islow on eight columns (then eight rows) at once, one Vector256<int> lane each: the same integer formula
    // as Idct, branch-free, with each zero-AC shortcut of Idct taken per lane (they equal the full formula except where its
    // 32-bit products wrap, so selecting them keeps every byte Idct gives).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void IdctVector(ReadOnlySpan<short> input, int[] q, Span<byte> output, int stride)
    {
        const int constBits = 13, pass1Bits = 2;
        ref short c0 = ref MemoryMarshal.GetReference(input);
        ref int q0 = ref MemoryMarshal.GetArrayDataReference(q);

        // Pass 1: the columns, a lane each; the rows of the block are the vectors.
        var i0 = Row(ref c0, ref q0, 0);
        var i1 = Row(ref c0, ref q0, 1);
        var i2 = Row(ref c0, ref q0, 2);
        var i3 = Row(ref c0, ref q0, 3);
        var i4 = Row(ref c0, ref q0, 4);
        var i5 = Row(ref c0, ref q0, 5);
        var i6 = Row(ref c0, ref q0, 6);
        var i7 = Row(ref c0, ref q0, 7);
        var rawAc = Vector128.LoadUnsafe(ref c0, 8) | Vector128.LoadUnsafe(ref c0, 16) | Vector128.LoadUnsafe(ref c0, 24) | Vector128.LoadUnsafe(ref c0, 32)
            | Vector128.LoadUnsafe(ref c0, 40) | Vector128.LoadUnsafe(ref c0, 48) | Vector128.LoadUnsafe(ref c0, 56);
        var acZero = Vector256.WidenLower(Vector128.Equals(rawAc, Vector128<short>.Zero).ToVector256Unsafe());
        Butterfly(i0, i1, i2, i3, i4, i5, i6, i7, out var w0, out var w1, out var w2, out var w3, out var w4, out var w5, out var w6, out var w7);
        const int shift1 = constBits - pass1Bits;
        var round1 = Vector256.Create(1 << (shift1 - 1));
        var dc = i0 << pass1Bits;
        w0 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w0 + round1, shift1));
        w1 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w1 + round1, shift1));
        w2 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w2 + round1, shift1));
        w3 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w3 + round1, shift1));
        w4 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w4 + round1, shift1));
        w5 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w5 + round1, shift1));
        w6 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w6 + round1, shift1));
        w7 = Vector256.ConditionalSelect(acZero, dc, Vector256.ShiftRightArithmetic(w7 + round1, shift1));

        // Pass 2: the rows, a lane each, after a transpose.
        Transpose(ref w0, ref w1, ref w2, ref w3, ref w4, ref w5, ref w6, ref w7);
        acZero = Vector256.Equals(w1 | w2 | w3 | w4 | w5 | w6 | w7, Vector256<int>.Zero);
        Butterfly(w0, w1, w2, w3, w4, w5, w6, w7, out var o0, out var o1, out var o2, out var o3, out var o4, out var o5, out var o6, out var o7);
        const int shift2 = constBits + pass1Bits + 3;
        var round2 = Vector256.Create(1 << (shift2 - 1));
        var flat = Limit(Vector256.ShiftRightArithmetic(w0 + Vector256.Create(1 << (pass1Bits + 2)), pass1Bits + 3));
        o0 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o0 + round2, shift2)));
        o1 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o1 + round2, shift2)));
        o2 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o2 + round2, shift2)));
        o3 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o3 + round2, shift2)));
        o4 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o4 + round2, shift2)));
        o5 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o5 + round2, shift2)));
        o6 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o6 + round2, shift2)));
        o7 = Vector256.ConditionalSelect(acZero, flat, Limit(Vector256.ShiftRightArithmetic(o7 + round2, shift2)));

        // Back to rows of samples (0..255 in each lane), eight bytes a row.
        Transpose(ref o0, ref o1, ref o2, ref o3, ref o4, ref o5, ref o6, ref o7);
        var r03 = Vector256.Narrow(Vector256.Narrow(o0.AsUInt32(), o1.AsUInt32()), Vector256.Narrow(o2.AsUInt32(), o3.AsUInt32())).AsUInt64();
        var r47 = Vector256.Narrow(Vector256.Narrow(o4.AsUInt32(), o5.AsUInt32()), Vector256.Narrow(o6.AsUInt32(), o7.AsUInt32())).AsUInt64();
        MemoryMarshal.Write(output, r03.GetElement(0));
        MemoryMarshal.Write(output[stride..], r03.GetElement(1));
        MemoryMarshal.Write(output[(2 * stride)..], r03.GetElement(2));
        MemoryMarshal.Write(output[(3 * stride)..], r03.GetElement(3));
        MemoryMarshal.Write(output[(4 * stride)..], r47.GetElement(0));
        MemoryMarshal.Write(output[(5 * stride)..], r47.GetElement(1));
        MemoryMarshal.Write(output[(6 * stride)..], r47.GetElement(2));
        MemoryMarshal.Write(output[(7 * stride)..], r47.GetElement(3));

        // Row r of the coefficients, dequantized, as ints.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<int> Row(ref short c0, ref int q0, int r) =>
            Vector256.WidenLower(Vector128.LoadUnsafe(ref Unsafe.Add(ref c0, 8 * r)).ToVector256Unsafe()) * Vector256.LoadUnsafe(ref Unsafe.Add(ref q0, 8 * r));

        // IdctLimit's table on every lane: the low 10 bits of v, signed, plus 128, held to 0..255.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<int> Limit(Vector256<int> v) =>
            Vector256.Min(Vector256.Max(Vector256.ShiftRightArithmetic(v << 22, 22) + Vector256.Create(128), Vector256<int>.Zero), Vector256.Create(255));
    }

    // The even and odd parts of jidctint.c's islow on eight lanes, before the descale: x0..x7 the inputs, y0..y7 the outputs
    // in their order (tmp10 + tmp3, tmp11 + tmp2, tmp12 + tmp1, tmp13 + tmp0, tmp13 - tmp0, tmp12 - tmp1, tmp11 - tmp2, tmp10 - tmp3).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Butterfly(Vector256<int> x0, Vector256<int> x1, Vector256<int> x2, Vector256<int> x3, Vector256<int> x4, Vector256<int> x5,
        Vector256<int> x6, Vector256<int> x7, out Vector256<int> y0, out Vector256<int> y1, out Vector256<int> y2, out Vector256<int> y3,
        out Vector256<int> y4, out Vector256<int> y5, out Vector256<int> y6, out Vector256<int> y7)
    {
        const int constBits = 13;
        const int fix0298631336 = 2446, fix0390180644 = 3196, fix0541196100 = 4433, fix0765366865 = 6270, fix0899976223 = 7373,
            fix1175875602 = 9633, fix1501321110 = 12299, fix1847759065 = 15137, fix1961570560 = 16069, fix2053119869 = 16819,
            fix2562915447 = 20995, fix3072711026 = 25172;
        var z1 = (x2 + x6) * Vector256.Create(fix0541196100);
        var tmp2 = z1 + x6 * Vector256.Create(-fix1847759065);
        var tmp3 = z1 + x2 * Vector256.Create(fix0765366865);
        var tmp0 = (x0 + x4) << constBits;
        var tmp1 = (x0 - x4) << constBits;
        Vector256<int> tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;

        z1 = x7 + x1;
        var z2 = x5 + x3;
        var z3 = x7 + x3;
        var z4 = x5 + x1;
        var z5 = (z3 + z4) * Vector256.Create(fix1175875602);
        tmp0 = x7 * Vector256.Create(fix0298631336);
        tmp1 = x5 * Vector256.Create(fix2053119869);
        tmp2 = x3 * Vector256.Create(fix3072711026);
        tmp3 = x1 * Vector256.Create(fix1501321110);
        z1 *= Vector256.Create(-fix0899976223);
        z2 *= Vector256.Create(-fix2562915447);
        z3 = z3 * Vector256.Create(-fix1961570560) + z5;
        z4 = z4 * Vector256.Create(-fix0390180644) + z5;
        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;

        y0 = tmp10 + tmp3;
        y7 = tmp10 - tmp3;
        y1 = tmp11 + tmp2;
        y6 = tmp11 - tmp2;
        y2 = tmp12 + tmp1;
        y5 = tmp12 - tmp1;
        y3 = tmp13 + tmp0;
        y4 = tmp13 - tmp0;
    }

    // An 8 x 8 transpose of ints, one row a vector, with portable operations only: 32-bit elements traded inside 64-bit
    // ones (shifts and masks), 64-bit ones inside 128-bit halves (an in-lane shuffle and a select), then the halves.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose(ref Vector256<int> r0, ref Vector256<int> r1, ref Vector256<int> r2, ref Vector256<int> r3,
        ref Vector256<int> r4, ref Vector256<int> r5, ref Vector256<int> r6, ref Vector256<int> r7)
    {
        Swap32(ref r0, ref r1);
        Swap32(ref r2, ref r3);
        Swap32(ref r4, ref r5);
        Swap32(ref r6, ref r7);
        Swap64(ref r0, ref r2);
        Swap64(ref r1, ref r3);
        Swap64(ref r4, ref r6);
        Swap64(ref r5, ref r7);
        Swap128(ref r0, ref r4);
        Swap128(ref r1, ref r5);
        Swap128(ref r2, ref r6);
        Swap128(ref r3, ref r7);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Swap32(ref Vector256<int> a, ref Vector256<int> b)
        {
            var mask = Vector256.Create(0x00000000FFFFFFFFUL);
            var t = (Vector256.ShiftRightLogical(a.AsUInt64(), 32) ^ b.AsUInt64()) & mask;
            b = (b.AsUInt64() ^ t).AsInt32();
            a = (a.AsUInt64() ^ (t << 32)).AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Swap64(ref Vector256<int> a, ref Vector256<int> b)
        {
            var odd = Vector256.Create(0UL, ulong.MaxValue, 0UL, ulong.MaxValue);
            var swappedA = Vector256.Shuffle(a.AsUInt64(), Vector256.Create(1UL, 0, 3, 2));
            var swappedB = Vector256.Shuffle(b.AsUInt64(), Vector256.Create(1UL, 0, 3, 2));
            var newA = Vector256.ConditionalSelect(odd, swappedB, a.AsUInt64());
            b = Vector256.ConditionalSelect(odd, b.AsUInt64(), swappedA).AsInt32();
            a = newA.AsInt32();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Swap128(ref Vector256<int> a, ref Vector256<int> b)
        {
            var newA = Vector256.Create(a.GetLower(), b.GetLower());
            b = Vector256.Create(a.GetUpper(), b.GetUpper());
            a = newA;
        }
    }

    private static byte[] BuildIdctLimit()
    {
        var table = new byte[1024];
        for (int i = 0; i < 1024; i++)
        {
            table[i] = (byte)(i < 128 ? i + 128 : i < 512 ? 255 : i < 896 ? 0 : i - 896);
        }

        return table;
    }

    // jidctint.c jpeg_idct_islow: the "slow but accurate" integer inverse DCT (13 fractional bits for the constants,
    // 2 extra bits between the passes), dequantizing as it reads. Columns first into `workspace`, then rows to samples.
    private static void Idct(ReadOnlySpan<short> input, int[] q, Span<byte> output, int stride, Span<int> ws)
    {
        const int constBits = 13, pass1Bits = 2;
        const int fix0298631336 = 2446, fix0390180644 = 3196, fix0541196100 = 4433, fix0765366865 = 6270, fix0899976223 = 7373,
            fix1175875602 = 9633, fix1501321110 = 12299, fix1847759065 = 15137, fix1961570560 = 16069, fix2053119869 = 16819,
            fix2562915447 = 20995, fix3072711026 = 25172;
        var limit = IdctLimit;
        for (int col = 0; col < 8; col++)
        {
            if (input[8 + col] == 0 && input[16 + col] == 0 && input[24 + col] == 0 && input[32 + col] == 0
                && input[40 + col] == 0 && input[48 + col] == 0 && input[56 + col] == 0)
            {
                int dc = input[col] * q[col] << pass1Bits;
                for (int r = 0; r < 8; r++)
                {
                    ws[r * 8 + col] = dc;
                }

                continue;
            }

            int z2 = input[16 + col] * q[16 + col], z3 = input[48 + col] * q[48 + col];
            int z1 = (z2 + z3) * fix0541196100;
            int tmp2 = z1 + z3 * -fix1847759065, tmp3 = z1 + z2 * fix0765366865;
            z2 = input[col] * q[col];
            z3 = input[32 + col] * q[32 + col];
            int tmp0 = (z2 + z3) << constBits, tmp1 = (z2 - z3) << constBits;
            int tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;

            tmp0 = input[56 + col] * q[56 + col];
            tmp1 = input[40 + col] * q[40 + col];
            tmp2 = input[24 + col] * q[24 + col];
            tmp3 = input[8 + col] * q[8 + col];
            z1 = tmp0 + tmp3;
            z2 = tmp1 + tmp2;
            z3 = tmp0 + tmp2;
            int z4 = tmp1 + tmp3, z5 = (z3 + z4) * fix1175875602;
            tmp0 *= fix0298631336;
            tmp1 *= fix2053119869;
            tmp2 *= fix3072711026;
            tmp3 *= fix1501321110;
            z1 *= -fix0899976223;
            z2 *= -fix2562915447;
            z3 = z3 * -fix1961570560 + z5;
            z4 = z4 * -fix0390180644 + z5;
            tmp0 += z1 + z3;
            tmp1 += z2 + z4;
            tmp2 += z2 + z3;
            tmp3 += z1 + z4;

            const int shift1 = constBits - pass1Bits, round1 = 1 << (shift1 - 1);
            ws[col] = (tmp10 + tmp3 + round1) >> shift1;
            ws[56 + col] = (tmp10 - tmp3 + round1) >> shift1;
            ws[8 + col] = (tmp11 + tmp2 + round1) >> shift1;
            ws[48 + col] = (tmp11 - tmp2 + round1) >> shift1;
            ws[16 + col] = (tmp12 + tmp1 + round1) >> shift1;
            ws[40 + col] = (tmp12 - tmp1 + round1) >> shift1;
            ws[24 + col] = (tmp13 + tmp0 + round1) >> shift1;
            ws[32 + col] = (tmp13 - tmp0 + round1) >> shift1;
        }

        const int shift2 = constBits + pass1Bits + 3, round2 = 1 << (shift2 - 1);
        for (int row = 0; row < 8; row++)
        {
            var w = ws.Slice(row * 8, 8);
            var o = output.Slice(row * stride, 8);
            if (w[1] == 0 && w[2] == 0 && w[3] == 0 && w[4] == 0 && w[5] == 0 && w[6] == 0 && w[7] == 0)
            {
                o.Fill(limit[((w[0] + (1 << (pass1Bits + 2))) >> (pass1Bits + 3)) & 1023]);
                continue;
            }

            int z2 = w[2], z3 = w[6];
            int z1 = (z2 + z3) * fix0541196100;
            int tmp2 = z1 + z3 * -fix1847759065, tmp3 = z1 + z2 * fix0765366865;
            int tmp0 = (w[0] + w[4]) << constBits, tmp1 = (w[0] - w[4]) << constBits;
            int tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;

            tmp0 = w[7];
            tmp1 = w[5];
            tmp2 = w[3];
            tmp3 = w[1];
            z1 = tmp0 + tmp3;
            z2 = tmp1 + tmp2;
            z3 = tmp0 + tmp2;
            int z4 = tmp1 + tmp3, z5 = (z3 + z4) * fix1175875602;
            tmp0 *= fix0298631336;
            tmp1 *= fix2053119869;
            tmp2 *= fix3072711026;
            tmp3 *= fix1501321110;
            z1 *= -fix0899976223;
            z2 *= -fix2562915447;
            z3 = z3 * -fix1961570560 + z5;
            z4 = z4 * -fix0390180644 + z5;
            tmp0 += z1 + z3;
            tmp1 += z2 + z4;
            tmp2 += z2 + z3;
            tmp3 += z1 + z4;

            o[0] = limit[((tmp10 + tmp3 + round2) >> shift2) & 1023];
            o[7] = limit[((tmp10 - tmp3 + round2) >> shift2) & 1023];
            o[1] = limit[((tmp11 + tmp2 + round2) >> shift2) & 1023];
            o[6] = limit[((tmp11 - tmp2 + round2) >> shift2) & 1023];
            o[2] = limit[((tmp12 + tmp1 + round2) >> shift2) & 1023];
            o[5] = limit[((tmp12 - tmp1 + round2) >> shift2) & 1023];
            o[3] = limit[((tmp13 + tmp0 + round2) >> shift2) & 1023];
            o[4] = limit[((tmp13 - tmp0 + round2) >> shift2) & 1023];
        }
    }
}
