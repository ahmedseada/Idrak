// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Text;

// Images a PDF holds encoded (JPEG, JPEG 2000, JBIG2, CCITT fax), under every colour space, /Decode array and mask: what
// their samples mean is the dictionary's to say, so each must give the pixels and the mask of the same samples stored raw
// (which the D4 samples check against their references), and a few against the standard's formulas worked out here.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DocumentPdfEncodedImagesGroup =
    [
        ("documents pdf: encoded images: JPEG, JPEG 2000, JBIG2 and CCITT images under every colour space (device, calibrated, ICC-based, Lab, indexed, Separation, DeviceN), /Decode array and colour key give the pixels and masks of the same samples stored raw; image masks, explicit and soft masks too", PdfEncodedColours),
        ("documents pdf: encoded images: a black Separation or DeviceN JPEG is not a negative; ink of a JPEG means what the dictionary says; a JPEG 2000 image's own colours, opacity and multiplied colours (/SMaskInData)", device => WithInks(DocumentInks.Plain, () => PdfEncodedMeaning(device))),
        ("documents pdf: encoded images: a soft mask's /Matte is taken back from the colours it was blended with (grey, RGB, ink, 16 bits, indexed, tints; raw and encoded images and masks; masks of another size; clear pixels left)", device => WithInks(DocumentInks.Plain, () => PdfEncodedMatte(device))),
        ("documents pdf: encoded images: a mask that is missing: none in a whole file, refused by name in a damaged one; an indexed space whose table is missing is refused by name, raw or encoded", PdfEncodedMissing),
        ("documents pdf: encoded images: damaged data gives what it holds, told in ImageData.Damage, or is refused naming the page, the object, the encoding and the reason; the limits hold", PdfEncodedDamage),
    ];

    /// <summary>An encoded image as a dictionary's entries and data, and how its codec reads it.</summary>
    private sealed record PdfEncodedImage(string Name, string Codec, string Filter, byte[] Data, ImageCodecOptions Options, int Components);

    private static List<PdfEncodedImage> PdfEncodedImages()
    {
        var scans = ScanImages().ToDictionary(i => i.Name);
        PdfEncodedImage Scan(string name, string filter, int components) => new(name, scans[name].Codec, filter, scans[name].Data, scans[name].Options, components);
        PdfEncodedImage Jpeg(string name, int components) => new(name, "jpeg", "/Filter /DCTDecode", File.ReadAllBytes(Path.Combine(JpegFixtures, name + ".jpg")), ImageCodecOptions.None, components);
        return
        [
            Jpeg("grey", 1), Jpeg("baseline-444", 3), Jpeg("rgb-adobe", 3), Jpeg("cmyk", 4), Jpeg("ycck", 4),
            Scan("levels-1", "/Filter /JPXDecode", 1), Scan("bits-4", "/Filter /JPXDecode", 1), Scan("bits-12", "/Filter /JPXDecode", 1),
            Scan("transform", "/Filter /JPXDecode", 3), Scan("bits-12-colour", "/Filter /JPXDecode", 3), Scan("file-inks", "/Filter /JPXDecode", 4),
            Scan("generic-0", "/Filter /JBIG2Decode", 1), Scan("text-shared-dictionaries", "/Filter /JBIG2Decode /DecodeParms << /JBIG2Globals 5 0 R >>", 1),
            Scan("group4-page", "/Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 171 /Rows 64 >>", 1),
            Scan("group4-black-is-1", "/Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 171 /BlackIs1 true >>", 1),
            Scan("group3-two-dimensions-page", "/Filter /CCITTFaxDecode /DecodeParms << /K 4 /Columns 171 /EndOfLine true >>", 1),
        ];
    }

    // Objects 5 to 8, which the images here name: the shared JBIG2 segments and three tint transforms.
    private static List<string> PdfEncodedShared() =>
    [
        PdfHandMadeStream("", ScanImages("jbig2").Single(i => i.Name == "text-shared-dictionaries").Options.Shared.ToArray()),
        PdfHandMadeStream("/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1 0 1]", "{ 0.25 }"u8.ToArray()),
        PdfHandMadeStream("/FunctionType 4 /Domain [0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1]", "{ pop 1 exch sub 3 1 roll 1 exch sub 3 1 roll 1 exch sub 3 1 roll }"u8.ToArray()),
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>",
    ];

    // A page that draws the given image objects in order (as object 9 and on), beside `more` objects after them.
    private static IDocument PdfEncodedDocument(IReadOnlyList<string> images, string name, IReadOnlyList<string>? more = null, DocumentOptions? options = null, bool broken = false)
    {
        var content = new StringBuilder();
        var names = new StringBuilder();
        for (int i = 0; i < images.Count; i++)
        {
            content.Append(CultureInfo.InvariantCulture, $"q 20 0 0 20 0 0 cm /Im{i} Do Q\n");
            names.Append(CultureInfo.InvariantCulture, $"/Im{i} {9 + i} 0 R ");
        }

        byte[] file = PdfHandMadeFile([
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            $"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R /Resources << /XObject << {names}>> >> >>",
            PdfHandMadeStream("", Encoding.Latin1.GetBytes(content.ToString())),
            .. PdfEncodedShared(), .. images, .. more ?? [],
        ]);
        if (broken)
        {
            int at = file.AsSpan().LastIndexOf("startxref"u8);
            file = [.. file.AsSpan(0, at), .. "startxref\n7\n%%EOF\n"u8];
        }

        return DocumentFormats.Open(file.AsMemory(), name, options);
    }

    private static string PdfEncodedObject(int width, int height, string entries, byte[] data) =>
        PdfHandMadeStream($"/Type /XObject /Subtype /Image /Width {width.ToString(CultureInfo.InvariantCulture)} /Height {height.ToString(CultureInfo.InvariantCulture)} {entries}", data);

    // The samples as a raw image stores them: each pixel's components together, rows from whole bytes.
    private static byte[] PdfRawSamples(ImageSamples samples)
    {
        int count = samples.Planes.Count, bits = samples.Bits, stride = (samples.Width * count * bits + 7) / 8;
        var raw = new byte[stride * samples.Height];
        for (int y = 0; y < samples.Height; y++)
        {
            for (int x = 0; x < samples.Width; x++)
            {
                for (int c = 0; c < count; c++)
                {
                    var row = samples.Planes[c].Span.Slice(y * samples.RowBytes, samples.RowBytes);
                    int at = (x * count + c) * bits;
                    if (bits == 16)
                    {
                        row.Slice(2 * x, 2).CopyTo(raw.AsSpan(y * stride + at / 8));
                    }
                    else
                    {
                        int value = row[x * bits >> 3] >> (8 - bits - (x * bits & 7)) & ((1 << bits) - 1);
                        raw[y * stride + (at >> 3)] |= (byte)(value << (8 - bits - (at & 7)));
                    }
                }
            }
        }

        return raw;
    }

    private static string PdfPixelsDiffer(ImageData found, ImageData expected)
    {
        if ((found.Channels, found.Height, found.Width) != (expected.Channels, expected.Height, expected.Width))
        {
            return $"{found.Channels} x {found.Height} x {found.Width}, not {expected.Channels} x {expected.Height} x {expected.Width}";
        }

        int count = 0, first = -1;
        for (int i = 0; i < expected.Pixels.Length; i++)
        {
            if (found.Pixels[i] != expected.Pixels[i])
            {
                (count, first) = (count + 1, first < 0 ? i : first);
            }
        }

        return count == 0 ? "" : $"{count} of {expected.Pixels.Length} values, the first ({first}) {found.Pixels[first] * 255}, not {expected.Pixels[first] * 255}";
    }

    private static void PdfEncodedColours(Device device)
    {
        CpuOnly(device);
        const string Table = "<00FF10 2040C0 FFFFFF 804020 102030 405060 708090 A0B0C0 D0E0F0 0F1F2F 3F4F5F 6F7F8F 9FAFBF CFDFEF FFEEDD CCBBAA>";
        var spaces = new Dictionary<int, (string Space, string[] Decodes)[]>
        {
            [1] =
            [
                ("/DeviceGray", ["", "/Decode [1 0]", "/Decode [0.2 0.7]"]),
                ("[/CalGray << /WhitePoint [0.9505 1 1.089] >>]", ["", "/Decode [1 0]"]),
                ("[/ICCBased << /N 1 >>]", ["", "/Decode [1 0]"]),
                ($"[/Indexed /DeviceRGB 15 {Table}]", ["", "/Decode [15 0]"]),
                ($"[/Indexed /DeviceGray 7 <FF00804020C01030>]", ["", "/Decode [0 7]"]),
                ("[/Indexed /DeviceCMYK 3 <00000000 FF000000 00FF8000 000000FF>]", ["", "/Decode [3 0]"]),
                ("[/Indexed [/Lab << /WhitePoint [0.9505 1 1.089] /Range [-100 100 -100 100] >>] 2 <FF8080 80A060 4060A0>]", [""]),
                ("[/Separation /Black /DeviceCMYK 8 0 R]", ["", "/Decode [1 0]"]),
                ("[/DeviceN [/Black] /DeviceCMYK 8 0 R]", ["", "/Decode [1 0]", "/Decode [0.9 0.1]"]),
                ("[/Separation /Spot /DeviceRGB << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0.8 0.1 0.3] /N 1.7 >>]", ["", "/Decode [1 0]"]),
            ],
            [3] =
            [
                ("/DeviceRGB", ["", "/Decode [1 0 1 0 1 0]", "/Decode [0 1 0.25 0.75 1 0]"]),
                ("[/CalRGB << /WhitePoint [0.9505 1 1.089] >>]", ["", "/Decode [1 0 1 0 1 0]"]),
                ("[/ICCBased << /N 3 >>]", ["", "/Decode [1 0 1 0 1 0]"]),
                ("[/Lab << /WhitePoint [0.9505 1 1.089] /Range [-100 100 -100 100] >>]", ["", "/Decode [100 0 -50 50 -50 50]"]),
                ("[/DeviceN [/One /Two /Three] /DeviceCMYK 6 0 R]", ["", "/Decode [1 0 1 0 1 0]"]),
            ],
            [4] =
            [
                ("/DeviceCMYK", ["", "/Decode [1 0 1 0 1 0 1 0]", "/Decode [0 0.5 0 1 1 0 0 1]"]),
                ("[/ICCBased << /N 4 >>]", ["", "/Decode [1 0 1 0 1 0 1 0]"]),
                ("[/DeviceN [/Cyan /Magenta /Yellow /Black] /DeviceRGB 7 0 R]", ["", "/Decode [1 0 1 0 1 0 1 0]"]),
            ],
        };
        var keys = new Dictionary<int, string> { [1] = "/Mask [0 0]", [3] = "/Mask [40 200 0 255 10 180]", [4] = "/Mask [0 120 0 255 0 255 0 200]" };

        // Pairs: an encoded image, then the same samples raw.
        var images = new List<string>();
        var what = new List<string>();
        foreach (var image in PdfEncodedImages())
        {
            void Add(string entries, ImageCodecOptions? options = null)
            {
                var samples = ImageCodecs.Get(image.Codec).DecodeSamples(image.Data, options ?? image.Options)!;
                images.Add(PdfEncodedObject(samples.Width, samples.Height, $"{entries} {image.Filter}", image.Data));
                images.Add(PdfEncodedObject(samples.Width, samples.Height, $"{entries} /BitsPerComponent {samples.Bits.ToString(CultureInfo.InvariantCulture)}", PdfRawSamples(samples)));
                what.Add($"{image.Name}, {entries}");
            }

            foreach (var (space, decodes) in spaces[image.Components])
            {
                bool indexed = space.StartsWith("[/Indexed", StringComparison.Ordinal);
                if (indexed && image.Name == "bits-12")
                {
                    continue;   // an index of more than 8 bits is none
                }

                foreach (string decode in decodes)
                {
                    Add($"/ColorSpace {space} {decode}", indexed ? image.Options with { Colour = ImageSamples.Indexed, Components = 1 } : null);
                }
            }

            Add($"/ColorSpace {spaces[image.Components][0].Space} {keys[image.Components]}");
            if (image.Codec is "jbig2" or "ccitt")
            {
                Add("/ImageMask true");
                Add("/ImageMask true /Decode [1 0]");
            }
        }

        using (var document = PdfEncodedDocument(images, "encoded.pdf"))
        {
            var page = document.ReadPage(0, DocumentParts.Images);
            Check(page.Images.Count == images.Count && page.Issues.All(i => i.Kind == DocumentIssue.ColourProfile), $"{page.Images.Count} of {images.Count} images, issues {string.Join("; ", page.Issues.Select(i => i.Detail))}");
            var wrong = new List<string>();
            for (int i = 0; i < what.Count; i++)
            {
                DocumentImage encoded = page.Images[2 * i], raw = page.Images[2 * i + 1];
                try
                {
                    var (pixels, mask) = (encoded.Decode(), encoded.Mask());
                    string different = PdfPixelsDiffer(pixels, raw.Decode()), masked = (mask, raw.Mask()) switch
                    {
                        (null, null) => "",
                        ({ } a, { } b) => PdfPixelsDiffer(a, b),
                        (null, _) => "no mask",
                        _ => "a mask the raw image has not",
                    };
                    if (different.Length + masked.Length > 0 || pixels.Damage is not null)
                    {
                        wrong.Add($"{what[i]}: {different} {(masked.Length > 0 ? $"mask: {masked}" : "")} {pixels.Damage}");
                    }
                }
                catch (Exception e) when (e is InvalidDataException or NotSupportedException)
                {
                    wrong.Add($"{what[i]}: {e.Message}");
                }
            }

            Check(wrong.Count == 0, $"{wrong.Count} of {what.Count}: {string.Join("; ", wrong.Take(12))}");
        }

        // The same images as masks of a plain one: soft masks of one component, explicit masks of one bit.
        images.Clear();
        what.Clear();
        var masks = new List<string>();
        foreach (var image in PdfEncodedImages().Where(i => i.Components == 1))
        {
            var samples = ImageCodecs.Get(image.Codec).DecodeSamples(image.Data, image.Options)!;
            foreach (string key in image.Codec is "jbig2" or "ccitt" ? new[] { "SMask", "Mask", "Mask /Decode [1 0]" } : ["SMask"])
            {
                string entries = key == "SMask" ? "/ColorSpace /DeviceGray" : $"/ImageMask true {key[4..]}";
                foreach (string mask in new[]
                         {
                             PdfEncodedObject(samples.Width, samples.Height, $"{entries} {image.Filter}", image.Data),
                             PdfEncodedObject(samples.Width, samples.Height, $"{entries} /BitsPerComponent {samples.Bits.ToString(CultureInfo.InvariantCulture)}", PdfRawSamples(samples)),
                         })
                {
                    masks.Add(mask);
                    images.Add($"/{key.Split(' ')[0]}");
                }

                what.Add($"{image.Name} as /{key}");
            }
        }

        int count = images.Count;
        for (int i = 0; i < count; i++)
        {
            images[i] = PdfEncodedObject(2, 2, $"/ColorSpace /DeviceGray /BitsPerComponent 8 {images[i]} {(9 + count + i).ToString(CultureInfo.InvariantCulture)} 0 R", [1, 2, 3, 4]);
        }

        using (var document = PdfEncodedDocument(images, "encoded-masks.pdf", masks))
        {
            var page = document.ReadPage(0, DocumentParts.Images);
            Check(page.Images.Count == count, $"{page.Images.Count} masked images");
            for (int i = 0; i < what.Count; i++)
            {
                string different = PdfPixelsDiffer(page.Images[2 * i].Mask()!, page.Images[2 * i + 1].Mask()!);
                Check(different.Length == 0, $"{what[i]}: {different}");
            }
        }
    }

    private static void PdfEncodedMeaning(Device device)
    {
        CpuOnly(device);
        var encoded = PdfEncodedImages().ToDictionary(i => i.Name);
        var scans = ScanImages().ToDictionary(i => i.Name);
        ImageSamples Samples(string name) => ImageCodecs.Get(encoded[name].Codec).DecodeSamples(encoded[name].Data, encoded[name].Options)!;
        string Object(string name, string entries) => PdfEncodedObject(Samples(name).Width, Samples(name).Height, $"{entries} {encoded[name].Filter}", encoded[name].Data);
        string Scan(string name, string entries) => PdfEncodedObject(61, 47, $"{entries} /Filter /JPXDecode", scans[name].Data);
        byte[] adobe = encoded["cmyk"].Data;
        Check(adobe.AsSpan().IndexOf("Adobe"u8) > 0, "the ink fixture has an Adobe marker");
        using var document = PdfEncodedDocument(
        [
            Object("grey", "/ColorSpace [/DeviceN [/Black] /DeviceCMYK 8 0 R]"), Object("levels-1", "/ColorSpace [/Separation /Black /DeviceCMYK 8 0 R]"),
            Object("cmyk", "/ColorSpace /DeviceCMYK"), Object("cmyk", "/ColorSpace /DeviceCMYK /Decode [1 0 1 0 1 0 1 0]"),
            Scan("transform", ""), Scan("file-palette", ""), Scan("file-palette", "/ColorSpace /DeviceRGB"),
            Scan("file-alpha", "/ColorSpace /DeviceRGB"), Scan("file-alpha", "/ColorSpace /DeviceRGB /SMaskInData 1"), Scan("file-alpha-multiplied", "/ColorSpace /DeviceRGB /SMaskInData 2"),
            Scan("light-and-colour-subsampled", "/ColorSpace /DeviceRGB"), Scan("transform", "/ColorSpace /DeviceGray"), Scan("levels-1", "/ImageMask true"),
            Scan("file-inks", "/ColorSpace /NoSuchSpace"),
        ], "meaning.pdf");
        var page = document.ReadPage(0, DocumentParts.Images);
        var images = page.Images;

        // Black ink: the more of it, the darker.
        foreach (var (image, name) in new[] { (images[0], "grey"), (images[1], "levels-1") })
        {
            int[] samples = ScanImageValues(Samples(name));
            byte[] pixels = PdfInterleaved(image.Decode());
            Check(pixels.Length == 3 * samples.Length && Enumerable.Range(0, pixels.Length).All(i => Math.Abs(pixels[i] - (255 - samples[i / 3])) <= 1), $"a black Separation {name}: {pixels[0]} for the tint {samples[0]}");
        }

        // Ink as stored, and turned over by /Decode: what a whole file of the same bytes shows, whose marker means just that.
        int[] ink = ScanImageValues(Samples("cmyk"));
        int size = ink.Length / 4;
        byte[] plain = PdfInterleaved(images[2].Decode()), turned = PdfInterleaved(images[3].Decode());
        for (int i = 0; i < size; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                double light = (255 - ink[3 * size + i]) * (255 - ink[c * size + i]) / 255.0;
                Check(Math.Abs(plain[3 * i + c] - light) <= 1, $"ink pixel {i}, colour {c}: {plain[3 * i + c]}, not {light:F1}");
            }
        }

        Check(turned.AsSpan().SequenceEqual(PdfInterleaved(ImageCodecs.Decode(adobe))), "ink under /Decode [1 0 ...] is the whole file's colours");

        // A JPEG 2000 image without a colour space, with a palette, with opacity, light and colour, one component of three.
        void Same(int index, string fixture, string about)
        {
            int[] expected = ScanImagePicture(Path.Combine(ScanImagesFolder(), scans[fixture].Case["pixels"]!.GetValue<string>()), 8);
            float[] found = images[index].Decode().Pixels;
            Check(found.Length == expected.Length && Enumerable.Range(0, found.Length).All(i => (int)MathF.Round(found[i] * 255) == expected[i]), $"{about}: other pixels");
        }

        Same(4, "transform", "a JPEG 2000 image that leaves its colour space to its data");
        Same(5, "file-palette", "a JPEG 2000 image with a palette");
        Same(6, "file-palette", "a JPEG 2000 image with a palette under DeviceRGB");
        Same(7, "file-alpha", "a JPEG 2000 image with opacity nobody asks for");
        Same(8, "file-alpha", "a JPEG 2000 image with opacity");
        Same(9, "file-alpha-multiplied", "a JPEG 2000 image whose colours are multiplied");
        Same(10, "light-and-colour-subsampled", "a sYCC image under DeviceRGB");
        Check(images[7].Mask() is null, "opacity without /SMaskInData is no mask");
        foreach (int index in new[] { 8, 9 })
        {
            int[] opacity = ScanImagePicture(Path.Combine(ScanImagesFolder(), scans["file-alpha-asked"].Case["opacity"]!.GetValue<string>()), 8);
            for (int read = 0; read < 2; read++)   // kept from the pixels' decoding, then read again
            {
                Check(images[index].Mask() is { } mask && PdfInterleaved(mask).Select(v => (int)v).SequenceEqual(opacity), $"/SMaskInData {index - 7}: the opacity, read {read + 1}");
            }
        }

        Check(images[11].Decode() is { Channels: 1 } one && PdfInterleaved(one).Select(v => (int)v).SequenceEqual(ScanImageValues(Samples("transform")).Take(61 * 47)), "the first of three components under DeviceGray");
        int[] grey = ScanImageValues(Samples("levels-1"));
        Check(PdfInterleaved(images[12].Mask()!).Select((v, i) => v == 255 - grey[i]).All(v => v), "a JPEG 2000 image mask paints where it is dark");

        // A colour space that is none: the data's own, told.
        Check(images[13].Decode().Channels == 3 && page.Issues.Count == 1 && page.Issues.Single() is { } told && told.Kind == DocumentIssue.DamagedStream
              && told.Detail.Contains("NoSuchSpace", StringComparison.Ordinal) && told.Detail.Contains("jpeg2000", StringComparison.Ordinal), $"issues: {string.Join("; ", page.Issues.Select(i => i.Detail))}");
    }

    private static void PdfEncodedMatte(Device device)
    {
        CpuOnly(device);
        var encoded = PdfEncodedImages().ToDictionary(i => i.Name);
        const int Width = 61, Height = 47;
        ImageSamples Samples(string name) => ImageCodecs.Get(encoded[name].Codec).DecodeSamples(encoded[name].Data, encoded[name].Options)!;
        byte[] alpha = [.. Enumerable.Range(0, Width * Height).Select(i => (byte)(i % 7 == 0 ? 255 : i % 11 == 0 ? 0 : i * 37 % 256))];
        byte[] half = [.. Enumerable.Range(0, 31 * 24).Select(i => (byte)(i * 53 % 256))];
        string levels = Encoding.Latin1.GetString(PdfRawSamples(Samples("levels-1")));
        string rgb = Encoding.Latin1.GetString(PdfRawSamples(Samples("transform"))), deep = Encoding.Latin1.GetString(PdfRawSamples(Samples("bits-12"))), inks = Encoding.Latin1.GetString(PdfRawSamples(Samples("file-inks")));
        byte[] Raw(string text) => Encoding.Latin1.GetBytes(text);

        // Each image, its space and matte, and the mask object's place among those after the images.
        var masks = new List<string>();
        var images = new List<string>();
        int Mask(string matte, string entries, byte[] data, int width = Width, int height = Height)
        {
            masks.Add(PdfEncodedObject(width, height, $"/ColorSpace /DeviceGray {matte} {entries}", data));
            return masks.Count - 1;
        }

        void Image(string entries, byte[] data, int mask) => images.Add($"{entries}|{Encoding.Latin1.GetString(data)}|{mask.ToString(CultureInfo.InvariantCulture)}");
        const string Bits = "/BitsPerComponent 8";
        Image($"/ColorSpace /DeviceGray {Bits}", Raw(levels), Mask("/Matte [0.4]", Bits, alpha));
        Image($"/ColorSpace /DeviceRGB {Bits}", Raw(rgb), Mask("/Matte [0 0.5 1]", Bits, alpha));
        Image("/ColorSpace /DeviceRGB /Filter /JPXDecode", encoded["transform"].Data, Mask("/Matte [0 0.5 1]", Bits, alpha));
        Image($"/ColorSpace /DeviceCMYK {Bits}", Raw(inks), Mask("/Matte [0 0 0 0]", Bits, alpha));
        Image("/ColorSpace /DeviceGray /BitsPerComponent 16", Raw(deep), Mask("/Matte [0]", Bits, alpha));
        Image($"/ColorSpace /DeviceGray {Bits}", Raw(levels), Mask("/Matte [0.4]", Bits, half, 31, 24));
        Image($"/ColorSpace /DeviceGray {Bits}", Raw(levels), Mask("/Matte [0.4]", encoded["levels-1"].Filter, encoded["levels-1"].Data));
        Image($"/ColorSpace /DeviceGray {Bits}", Raw(levels), Mask("/Matte [0.4 0.2]", Bits, alpha));                          // not a colour of the image's space
        Image($"/ColorSpace /DeviceGray {Bits}", Raw(levels), Mask("", Bits, alpha));                                           // no matte
        Image($"/ColorSpace [/Separation /Black /DeviceCMYK 8 0 R] {Bits}", Raw(levels), Mask("/Matte [0]", Bits, alpha));
        Image($"/ColorSpace [/Indexed /DeviceGray 255 <{Convert.ToHexString([.. Enumerable.Range(0, 256).Select(i => (byte)(255 - i))])}>] {Bits}", Raw(levels), Mask("/Matte [255]", Bits, alpha));
        int first = 9 + images.Count;
        using var document = PdfEncodedDocument([.. images.Select(text =>
        {
            string[] parts = text.Split('|', 2);
            int last = parts[1].LastIndexOf('|');
            return PdfEncodedObject(Width, Height, $"{parts[0]} /SMask {(first + int.Parse(parts[1].AsSpan(last + 1), CultureInfo.InvariantCulture)).ToString(CultureInfo.InvariantCulture)} 0 R", Raw(parts[1][..last]));
        })], "matte.pdf", masks);
        var page = document.ReadPage(0, DocumentParts.Images);
        Check(page.Images.Count == images.Count, $"{page.Images.Count} images with mattes");

        // c = m + (c' - m) / a, clamped; c' where a is 0.
        static double Back(double value, double matte, int a) => a is 0 or 255 ? value : Math.Clamp(matte + (value - matte) * 255 / a, 0, 255);
        int[] grey = ScanImageValues(Samples("levels-1")), colour = ScanImageValues(Samples("transform")), ink = ScanImageValues(Samples("file-inks")), wide = ScanImageValues(Samples("bits-12"));
        void Expect(int index, string about, int channels, Func<int, int, double> expected, double tolerance = 0.51)
        {
            var image = page.Images[index].Decode();
            Check(image.Channels == channels && image.Damage is null, $"{about}: {image.Channels} channels, {image.Damage}");
            for (int c = 0; c < channels; c++)
            {
                for (int i = 0; i < Width * Height; i++)
                {
                    double value = image.Pixels[c * Width * Height + i] * 255.0;
                    Check(Math.Abs(value - expected(c, i)) <= tolerance, $"{about}: pixel {i}, channel {c} is {value:F2}, not {expected(c, i):F2} (opacity {alpha[i]})");
                }
            }
        }

        Expect(0, "grey", 1, (_, i) => Back(grey[i], 0.4 * 255, alpha[i]));
        double[] matte = [0, 127.5, 255];
        Expect(1, "RGB", 3, (c, i) => Back(colour[c * Width * Height + i], matte[c], alpha[i]));
        Expect(2, "RGB, a JPEG 2000 image", 3, (c, i) => Back(colour[c * Width * Height + i], matte[c], alpha[i]));
        Expect(3, "ink", 3, (c, i) => (255 - Math.Round(Back(ink[3 * Width * Height + i], 0, alpha[i]))) * (255 - Math.Round(Back(ink[c * Width * Height + i], 0, alpha[i]))) / 255, tolerance: 1.5);
        Expect(4, "16 bits", 1, (_, i) => Back(wide[i] / 257.0, 0, alpha[i]), tolerance: 0.01);
        Expect(5, "a mask of another size", 1, (_, i) => Back(grey[i], 0.4 * 255, half[(int)((i / Width + 0.5) * 24 / Height) * 31 + (int)((i % Width + 0.5) * 31 / Width)]));
        Expect(6, "a JPEG 2000 mask", 1, (_, i) => Back(grey[i], 0.4 * 255, grey[i]));
        Expect(8, "no matte", 1, (_, i) => grey[i]);
        Expect(9, "a tint", 3, (_, i) => 255 - Back(grey[i], 0, alpha[i]), tolerance: 1.01);
        Expect(10, "an indexed space", 1, (_, i) => Back(255 - grey[i], 0, alpha[i]));
        var odd = page.Images[7].Decode();
        Check(odd.Damage is { } told && told.Contains("/Matte", StringComparison.Ordinal) && PdfInterleaved(odd).Select(v => (int)v).SequenceEqual(grey), $"a matte that is no colour of the space: {odd.Damage}");

        // The mask itself is the mask's, however often and in whatever order it is read; what a caller does to it stays the caller's.
        for (int read = 0; read < 3; read++)
        {
            var mask = page.Images[1].Mask()!;
            Check(PdfInterleaved(mask).AsSpan().SequenceEqual(alpha), $"the soft mask, read {read + 1}");
            mask.Pixels[0] = 0.5f;
            page.Images[1].Decode();
        }
    }

    private static void PdfEncodedMissing(Device device)
    {
        CpuOnly(device);
        string Grey(string entries) => PdfEncodedObject(2, 2, $"/ColorSpace /DeviceGray /BitsPerComponent 8 {entries}", [10, 20, 30, 40]);
        string[] images = [Grey("/SMask 99 0 R"), Grey("/Mask 98 0 R"), Grey("/SMask null"), Grey(""), PdfEncodedObject(2, 2, "/ColorSpace [/Indexed /DeviceRGB 3 97 0 R] /BitsPerComponent 8", [0, 1, 2, 3]),
            PdfEncodedObject(61, 47, "/ColorSpace [/Indexed /DeviceRGB 15 97 0 R] /Filter /JPXDecode", ScanImages("jpeg2000").Single(i => i.Name == "bits-4").Data),
            PdfEncodedObject(2, 2, "/ColorSpace [/Indexed /DeviceRGB 3 true] /BitsPerComponent 8", [0, 1, 2, 3])];
        foreach (bool broken in new[] { false, true })
        {
            using var document = PdfEncodedDocument(images, "missing.pdf", broken: broken);
            var page = document.ReadPage(0, DocumentParts.Images);
            Check(document.Info.Repaired == broken && page.Images.Count == images.Length, $"{page.Images.Count} images, repaired: {document.Info.Repaired}");
            foreach (var (index, key, number) in new[] { (0, "/SMask", "99"), (1, "/Mask", "98") })
            {
                Check(PdfInterleaved(page.Images[index].Decode()).AsSpan().SequenceEqual((byte[])[10, 20, 30, 40]), "the pixels stand either way");
                if (!broken)
                {
                    Check(page.Images[index].Mask() is null, $"{key} naming no object of a whole file is no mask");
                    continue;
                }

                ThrowsNaming<InvalidDataException>(() => page.Images[index].Mask(), $"{key} lost from a damaged file", key, $"object {number}", $"/Im{index} (object {9 + index})", "page 1", "missing");
            }

            Check(page.Images[2].Mask() is null && page.Images[3].Mask() is null, "a /SMask of null, and none");
            foreach (var (index, named) in new[] { (4, "object 97"), (5, "object 97"), (6, "true") })
            {
                ThrowsNaming<InvalidDataException>(() => page.Images[index].Decode(), "an indexed image without its table", $"/Im{index} (object {9 + index})", "table", named);
                Check(page.Issues.Any(i => i.Kind == DocumentIssue.DamagedStream && i.Detail.Contains($"/Im{index} (object {9 + index})", StringComparison.Ordinal) && i.Detail.Contains(named, StringComparison.Ordinal)),
                    $"issues: {string.Join("; ", page.Issues.Select(i => i.Detail))}");
            }
        }
    }

    private static void PdfEncodedDamage(Device device)
    {
        CpuOnly(device);
        var encoded = PdfEncodedImages().ToDictionary(i => i.Name);
        string Object(string name, string space, byte[] data)
        {
            var samples = ImageCodecs.Get(encoded[name].Codec).DecodeSamples(encoded[name].Data, encoded[name].Options)!;
            return PdfEncodedObject(samples.Width, samples.Height, $"/ColorSpace {space} {encoded[name].Filter}", data);
        }

        string Cut(string name, string space, double share) => Object(name, space, encoded[name].Data[..(int)(encoded[name].Data.Length * share)]);
        string[] cut = [Cut("grey", "/DeviceGray", 0.8), Cut("transform", "/DeviceRGB", 0.6), Cut("generic-0", "/DeviceGray", 0.6), Cut("group4-page", "/DeviceGray", 0.6),
            PdfEncodedObject(2, 2, "/ColorSpace /DeviceGray /BitsPerComponent 8", [1, 2, 3])];
        using (var document = PdfEncodedDocument(cut, "cut.pdf"))
        {
            var images = document.ReadPage(0, DocumentParts.Images).Images;
            for (int i = 0; i < cut.Length; i++)
            {
                Check(images[i].Decode().Damage is { Length: > 10 }, $"image {i} ({images[i].Encoding}), cut short, does not tell");
            }
        }

        string[] refused = [Object("grey", "/DeviceGray", [1, 2, 3, 4]), Object("transform", "/DeviceRGB", "stand-in"u8.ToArray()), Object("generic-0", "/DeviceGray", new byte[40]), Object("group4-page", "/DeviceGray", []),
            PdfEncodedObject(60, 47, "/ColorSpace /DeviceRGB /Filter /JPXDecode", encoded["transform"].Data), PdfEncodedObject(2, 2, "/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /NoSuchDecode", [1, 2, 3, 4])];
        string[] reasons = ["jpeg", "jpeg2000", "jbig2", "ccitt", "60 x 47", "NoSuchDecode"];
        using (var document = PdfEncodedDocument(refused, "refused.pdf"))
        {
            var page = document.ReadPage(0, DocumentParts.Images);
            for (int i = 0; i < refused.Length; i++)
            {
                int index = i;
                ThrowsNaming<InvalidDataException>(() => page.Images[index].Decode(), $"image {i}", "page 1", $"/Im{i} (object {9 + i})", reasons[i]);
            }
        }

        // An image whose pixels pass the limit its stored data keeps, in every encoding.
        foreach (string name in new[] { "baseline-444", "transform", "generic-0", "group4-page" })
        {
            using var document = PdfEncodedDocument([Object(name, encoded[name].Components == 3 ? "/DeviceRGB" : "/DeviceGray", encoded[name].Data)], "limit.pdf",
                options: new DocumentOptions { MaxStreamBytes = encoded[name].Data.Length + 500 });
            var page = document.ReadPage(0, DocumentParts.Images);
            ThrowsNaming<InvalidDataException>(() => page.Images[0].Decode(), name, "page 1", "/Im0 (object 9)", "MaxStreamBytes");
        }
    }
}
