// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;

// The image codecs of scanned documents, "ccitt", "jbig2" and "jpeg2000" (and the jpeg codec's samples as a file stores
// them), against the fixtures tools/documents/make_scan_images.py writes into tests/Idrak.Tests/data/scan-images: small
// generic pictures in every form the standards give them, each read back by reference decoders before it was committed.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ScanImageGroup =
    [
        ("scan images: fax data (Group 3 in one and two dimensions, Group 4, every /DecodeParms entry, every run length, damaged rows) decodes to its references' pixels", d => ScanImagesMatch(d, "ccitt", 25)),
        ("scan images: JBIG2 (generic regions of every template, typical rows, adaptive pixels, Group 4 coding, refinements, symbols and text in both codings, own tables, halftones, every operator, stripes, shared segments, whole files) decodes to its references' pixels", d => ScanImagesMatch(d, "jbig2", 89)),
        ("scan images: JPEG 2000 (both wavelets, every progression, tiles, precincts, layers, regions of interest, every code-block style, 1 to 16 bits, subsampled, palettes, opacity, sYCC, ink) decodes to its references' pixels", d => ScanImagesMatch(d, "jpeg2000", 64)),
        ("scan images: the jpeg codec gives a container the samples as the file stores them (ink not turned over, YCCK as ink, ColorTransform as the container says), and mid grey for what a file cut short lacks, as libjpeg", d => ScanImagesMatch(d, "jpeg", 9)),
        ("scan images: the same samples on one thread as on all of them", ScanImagesOneThread),
        ("scan images: data cut short or changed anywhere gives an image (told as damaged or not) or an InvalidDataException or NotSupportedException, never another error, more memory than allowed or a long wait", ScanImagesDamage),
        ("scan images: what a container says: sizes and colours it gives, segments shared, the most bytes, and variants the codecs do not read, refused by name", ScanImagesOptions),
        ("scan images: files of these kinds open wherever images open: extensions, header, pixels; an application's codec of the same name takes the library's place and gives it back", ScanImagesFiles),
    ];

    /// <summary>A fixture: its data, what the container says beside it, and the pixels it must give.</summary>
    private sealed record ScanImage(string Name, string Codec, byte[] Data, ImageCodecOptions Options, JsonNode Case)
    {
        public int Tolerance => Case["tolerance"]?.GetValue<int>() ?? 0;

        public bool Damaged => Case["damaged"]?.GetValue<bool>() ?? false;

        public bool Embedded => Case["embedded"]?.GetValue<bool>() ?? false;

        public string File => Path.Combine(ScanImagesFolder(), Case["file"]!.GetValue<string>());
    }

    private static string ScanImagesFolder() => TestData("scan-images");

    private static List<ScanImage> ScanImages(string? codec = null)
    {
        string folder = ScanImagesFolder();
        var images = new List<ScanImage>();
        foreach (var entry in JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "manifest.json")))!["cases"]!.AsArray())
        {
            string kind = entry!["codec"]!.GetValue<string>();
            if (codec is not null && kind != codec)
            {
                continue;
            }

            var parameters = new Dictionary<string, double>();
            foreach (var given in new[] { entry["parameters"], entry["options"]?["Parameters"] })
            {
                foreach (var (name, value) in given?.AsObject() ?? [])
                {
                    parameters[name] = value!.GetValue<double>();
                }
            }

            // As a document gives them: the size of its dictionary, but for whole files and where rows are for the data to say.
            bool sized = entry["embedded"] is not null || kind == "ccitt" && parameters.ContainsKey("Rows");
            byte[] data = File.ReadAllBytes(Path.Combine(folder, entry["file"]!.GetValue<string>()));
            images.Add(new ScanImage(entry["name"]!.GetValue<string>(), kind, data[..(entry["cut"]?.GetValue<int>() ?? data.Length)], new ImageCodecOptions
            {
                Width = sized ? entry["width"]!.GetValue<int>() : 0,
                Height = sized ? entry["height"]!.GetValue<int>() : 0,
                Colour = entry["options"]?["Colour"]?.GetValue<string>(),
                Components = entry["options"]?["Components"]?.GetValue<int>() ?? 0,
                Shared = entry["shared"] is { } shared ? File.ReadAllBytes(Path.Combine(folder, shared.GetValue<string>())) : default,
                Parameters = parameters,
            }, entry));
        }

        return images;
    }

    // Samples as numbers over their full range (a bit as 0 or 255), a component after another.
    private static int[] ScanImageValues(ImageSamples samples)
    {
        var values = new int[samples.Width * samples.Height * samples.Planes.Count];
        int at = 0, most = (1 << Math.Min(samples.Bits, 8)) - 1;
        foreach (var plane in samples.Planes)
        {
            for (int y = 0; y < samples.Height; y++)
            {
                var row = plane.Span.Slice(y * samples.RowBytes, samples.RowBytes);
                for (int x = 0; x < samples.Width; x++)
                {
                    values[at++] = samples.Bits == 16 ? BinaryPrimitives.ReadUInt16BigEndian(row[(2 * x)..])
                        : (row[x * samples.Bits >> 3] >> (8 - samples.Bits - (x * samples.Bits & 7)) & most) * 255 / most;
                }
            }
        }

        return values;
    }

    private static int[] ScanImagePicture(string file, int bits)
    {
        var picture = ImageCodecs.Decode(file);
        float most = bits == 16 ? 65535 : 255;
        return [.. picture.Pixels.Select(v => (int)MathF.Round(v * most))];
    }

    private static void ScanImagesMatch(Device device, string codec, int count)
    {
        CpuOnly(device);
        var images = ScanImages(codec);
        Check(images.Count == count, $"{images.Count} {codec} fixtures, {count} written");
        var wrong = new List<string>();
        foreach (var image in images)
        {
            if (ScanImageDifference(image) is { } difference)
            {
                wrong.Add($"{image.Name}: {difference}");
            }
        }

        Check(wrong.Count == 0, $"{wrong.Count} of {images.Count}: {string.Join("; ", wrong)}");
    }

    // What of a fixture's samples is not as its references have it, or null.
    private static string? ScanImageDifference(ScanImage image)
    {
        ImageSamples samples;
        try
        {
            samples = ImageCodecs.Get(image.Codec).DecodeSamples(image.Data, image.Options)!;
        }
        catch (Exception e)
        {
            return $"{e.GetType().Name}: {e.Message}";
        }

        int width = image.Case["width"]!.GetValue<int>(), height = image.Case["height"]!.GetValue<int>(), bits = image.Case["bits"]!.GetValue<int>(), components = image.Case["components"]!.GetValue<int>();
        if ((samples.Width, samples.Height, samples.Bits, samples.Planes.Count) != (width, height, bits, components))
        {
            return string.Create(CultureInfo.InvariantCulture, $"{samples.Planes.Count} planes of {samples.Width} x {samples.Height}, {samples.Bits} bits, not {components} of {width} x {height}, {bits}");
        }

        if (samples.Damage is null == image.Damaged)
        {
            return samples.Damage is null ? "its damage is not told" : $"told as damaged: {samples.Damage}";
        }

        int[] skipped = image.Case["not compared"] is JsonArray rows ? [.. rows.Select(r => r!.GetValue<int>())] : [0, 0];
        if (Compare(ScanImageValues(samples), ScanImagePicture(Path.Combine(ScanImagesFolder(), image.Case["pixels"]!.GetValue<string>()), bits)) is { } difference)
        {
            return difference;
        }

        string? opacity = image.Case["opacity"]?.GetValue<string>();
        if (samples.Opacity is null != opacity is null)
        {
            return opacity is null ? "opacity that was not asked for" : "no opacity";
        }

        return opacity is null ? null : Compare(ScanImageValues(samples.Opacity!), ScanImagePicture(Path.Combine(ScanImagesFolder(), opacity), samples.Opacity!.Bits)) is { } other ? $"opacity: {other}" : null;

        string? Compare(int[] found, int[] expected)
        {
            if (found.Length != expected.Length)
            {
                return $"{found.Length} samples, {expected.Length} expected";
            }

            int count = 0, first = -1, worst = 0;
            for (int i = 0; i < found.Length; i++)
            {
                int apart = Math.Abs(found[i] - expected[i]), y = i / width % height;
                if (apart > image.Tolerance && (y < skipped[0] || y >= skipped[1]))
                {
                    (count, first, worst) = (count + 1, first < 0 ? i : first, Math.Max(worst, apart));
                }
            }

            return count == 0 ? null
                : string.Create(CultureInfo.InvariantCulture, $"{count} of {found.Length} samples differ, by up to {worst}, the first at plane {first / (width * height)}, ({first % width}, {first / width % height}): {found[first]}, not {expected[first]}");
        }
    }

    private static void ScanImagesOneThread(Device device)
    {
        CpuOnly(device);
        int threads = ComputeResources.MaxCpuThreads;
        var images = ScanImages();
        var all = images.Select(Hash).ToList();
        try
        {
            ComputeResources.MaxCpuThreads = 1;
            for (int i = 0; i < images.Count; i++)
            {
                Check(Hash(images[i]) == all[i], $"{images[i].Name}: other samples on one thread");
            }
        }
        finally
        {
            ComputeResources.MaxCpuThreads = threads;
        }

        static string Hash(ScanImage image)
        {
            var samples = ImageCodecs.Get(image.Codec).DecodeSamples(image.Data, image.Options)!;
            using var hash = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
            foreach (var plane in samples.Planes.Concat(samples.Opacity?.Planes ?? []))
            {
                hash.AppendData(plane.Span[..(samples.RowBytes * samples.Height)]);
            }

            return Convert.ToHexString(hash.GetHashAndReset());
        }
    }

    private static void ScanImagesDamage(Device device)
    {
        CpuOnly(device);
        uint state = 2026;
        int decoded = 0, told = 0, refused = 0;
        var slowest = (Time: TimeSpan.Zero, Name: "");
        foreach (var image in ScanImages())
        {
            var options = image.Options with { MaxBytes = 4 << 20 };
            for (int trial = 0; trial < 40; trial++)
            {
                byte[] data = image.Data;
                string what;
                if (trial < 14)
                {
                    int length = (int)((long)data.Length * trial / 14);
                    data = data[..length];
                    what = $"cut at {length}";
                }
                else
                {
                    data = [.. data];
                    int at = (int)(Next() % (uint)data.Length), value = (int)(Next() & 255);
                    data[at] = trial % 3 == 0 ? (byte)(data[at] ^ (1 << (value & 7))) : (byte)value;
                    what = $"byte {at} as {data[at]}";
                    if (trial >= 34)
                    {
                        int more = (int)(Next() % (uint)data.Length);
                        data[more] = (byte)Next();
                        what += $", byte {more} as {data[more]}";
                    }
                }

                long start = Stopwatch.GetTimestamp();
                try
                {
                    var samples = ImageCodecs.Get(image.Codec).DecodeSamples(data, options);
                    decoded++;
                    told += samples!.Damage is null ? 0 : 1;
                }
                catch (Exception e) when (e is InvalidDataException or NotSupportedException)
                {
                    refused++;
                    Check(e.Message.Length > 10, $"{image.Name} ({what}): \"{e.Message}\" says nothing");
                }
                catch (Exception e)
                {
                    Check(false, $"{image.Name} ({what}): {e.GetType().Name}: {e.Message} {e.StackTrace?.Split('\n').FirstOrDefault()?.Trim()}");
                }

                var time = Stopwatch.GetElapsedTime(start);
                slowest = time > slowest.Time ? (time, $"{image.Name} ({what})") : slowest;
            }
        }

        Console.WriteLine($"  damaged data: {decoded} decoded ({told} told of damage), {refused} refused; the slowest {slowest.Time.TotalMilliseconds:F0} ms, {slowest.Name}");
        Check(slowest.Time < TimeSpan.FromSeconds(10), $"{slowest.Name} took {slowest.Time.TotalSeconds:F1} s");

        uint Next()
        {
            state ^= state << 13;
            state ^= state >> 17;
            return state ^= state << 5;
        }
    }

    private static void ScanImagesOptions(Device device)
    {
        CpuOnly(device);
        var images = ScanImages().ToDictionary(i => i.Name);
        ImageSamples Read(ScanImage image, Func<ImageCodecOptions, ImageCodecOptions> with, byte[]? data = null) =>
            ImageCodecs.Get(image.Codec).DecodeSamples(data ?? image.Data, with(image.Options))!;

        // Names in any case; a height the container gives past the data's rows, below them and not at all.
        var fax = images["group4-page"];
        var renamed = Read(fax, o => o with { Parameters = new Dictionary<string, double> { ["k"] = -1, ["columns"] = 171, ["ROWS"] = 64 } });
        Check(ScanImageValues(renamed).AsSpan().SequenceEqual(ScanImageValues(Read(fax, o => o))), "parameters named in another case");
        var free = new Dictionary<string, double> { ["K"] = -1, ["Columns"] = 171 };
        Check(Read(fax, o => o with { Height = 0, Parameters = free }).Height == 64, "the height of fax data that ends itself");
        var tall = Read(fax, o => o with { Height = 80, Parameters = free });
        Check(tall.Height == 80 && ScanImageValues(tall)[(64 * 171)..].All(v => v == 255), $"rows past the data's end: {tall.Height} rows, white");
        Check(Read(fax, o => o with { Height = 20, Parameters = free }).Height == 20, "fewer rows than the data holds");
        ThrowsNaming<InvalidDataException>(() => Read(fax, o => o with { Parameters = new Dictionary<string, double> { ["Columns"] = -5 } }), "columns below 1", "columns");

        // Shared segments missing, or damaged.
        var text = images["text-shared-dictionaries"];
        ThrowsNaming<InvalidDataException>(() => Read(text, o => o with { Shared = default }), "a text without its shared symbols", "segment 1", "missing");

        // The most bytes.
        foreach (string name in new[] { "group4-page", "generic-0", "transform" })
        {
            ThrowsNaming<InvalidDataException>(() => Read(images[name], o => o with { MaxBytes = 1000 }), $"{name} past the bytes allowed", "bytes");
        }

        // The colours of the container: grey of three components, indices as they stand, more components than there are.
        var colour = images["transform"];
        Check(Read(colour, o => o with { Colour = ImageSamples.Grey, Components = 1 }).Planes.Count == 1, "a container that takes one component of three");
        Check(Read(colour, o => o with { Colour = ImageSamples.Cmyk, Components = 4 }).Planes.Count == 3, "a container that takes more components than there are");
        Check(Read(images["bits-4"], o => o with { Colour = ImageSamples.Indexed, Components = 1 }) is { Bits: 8 } raw && ScanImageValues(raw).Max() == 15, "indices of 4 bits as they stand");

        // Variants not read, by name.
        byte[] styled = [.. images["blocks-plain"].Data];
        int cod = styled.AsSpan().IndexOf((ReadOnlySpan<byte>)[0xFF, 0x52]);
        styled[cod + 12] |= 0x40;
        ThrowsNaming<NotSupportedException>(() => Read(images["blocks-plain"], o => o, styled), "high-throughput code-blocks", "high-throughput", "Part 15");
        byte[] other = [.. images["blocks-plain"].Data];
        other[cod + 13] = 7;
        ThrowsNaming<NotSupportedException>(() => Read(images["blocks-plain"], o => o, other), "a wavelet of Part 2", "Part 2");
        byte[] extended = [.. images["generic-0"].Data];
        extended[30 + 11 + 17] |= 0x10;      // the page's segment, the region's header and place, its flags
        ThrowsNaming<NotSupportedException>(() => Read(images["generic-0"], o => o, extended), "a template of twelve adaptive pixels", "twelve adaptive pixels");
        foreach (string codec in new[] { "ccitt", "jbig2", "jpeg2000" })
        {
            Throws<InvalidDataException>(() => ImageCodecs.Get(codec).DecodeSamples([], ImageCodecOptions.None), $"{codec} data that is empty");
        }
    }

    // A codec an application registers under the library's name: whole files only, or samples too.
    private sealed class ScanStandInCodec(string name, ImageSamples? samples) : IImageCodec
    {
        public string Name => name;

        public IReadOnlyCollection<string> Extensions => [".jb2"];

        public ImageInfo? ReadInfo(ReadOnlySpan<byte> header) => header.Length > 4 && header[1..4].SequenceEqual("JB2"u8) ? new ImageInfo(3, 2, 1, name) : null;

        public ImageData Decode(ReadOnlySpan<byte> file) => new(new float[6], 1, 2, 3);

        public ImageSamples? DecodeSamples(ReadOnlySpan<byte> data, ImageCodecOptions options) => samples;
    }

    private static void ScanImagesFiles(Device device)
    {
        CpuOnly(device);
        foreach (string extension in new[] { ".jp2", ".j2k", ".jpx", ".j2c", ".jb2", ".jbig2" })
        {
            Check(ImageCodecs.CanDecode("a" + extension) && ImageCodecs.CanDecode("A" + extension.ToUpperInvariant()), $"{extension} files");
        }

        int files = 0;
        foreach (var image in ScanImages().Where(i => !i.Embedded && i.Codec is "jbig2" or "jpeg2000" && !i.Embedded && i.Case["options"] is null))
        {
            files++;
            int width = image.Case["width"]!.GetValue<int>(), height = image.Case["height"]!.GetValue<int>(), components = image.Case["components"]!.GetValue<int>();
            Check(ImageCodecs.ReadInfo(image.File) == new ImageInfo(width, height, components >= 3 ? 3 : 1, image.Codec), $"{image.Name}: header {ImageCodecs.ReadInfo(image.File)}");
            var read = ImageCodecs.Decode(image.File);
            Check((read.Width, read.Height, read.Channels, read.Damage) == (width, height, components >= 3 ? 3 : 1, null), $"{image.Name}: {read.Channels} x {read.Height} x {read.Width}, {read.Damage}");
            if (components != 4)
            {
                int bits = image.Case["bits"]!.GetValue<int>();
                var expected = ScanImagePicture(Path.Combine(ScanImagesFolder(), image.Case["pixels"]!.GetValue<string>()), bits);
                float most = bits == 16 ? 65535 : 255;
                for (int i = 0; i < expected.Length; i++)
                {
                    int found = (int)MathF.Round(read.Pixels[i] * most);
                    Check(Math.Abs(found - expected[i]) <= image.Tolerance, $"{image.Name}: value {i} is {found}, not {expected[i]}");
                }
            }
        }

        Check(files >= 60, $"{files} whole files");
        ThrowsNaming<InvalidDataException>(() => ImageCodecs.Get("jbig2").Decode(ScanImages().First(i => i.Name == "generic-0").Data), "a document's segments as a file", "signature");

        // An application's codec of the name.
        var file = ScanImages().First(i => i.Name == "file-sequential");
        foreach (var samples in new[] { null, new ImageSamples(3, 2, 8, [new byte[6]]) })
        {
            ImageCodecs.Register(new ScanStandInCodec("jbig2", samples));
            try
            {
                Check(ImageCodecs.Origin("jbig2") != Overrides.Library && ImageCodecs.Decode(file.File) is { Width: 3, Height: 2 }, "an application's jbig2 codec reads the file");
                Check((ImageCodecs.Get("jbig2").DecodeSamples(file.Data, ImageCodecOptions.None) is null) == (samples is null), "its samples, or none, are its own answer");
            }
            finally
            {
                ImageCodecs.Unregister("jbig2");
            }
        }

        // Beside the library's own, compared: the library's answer stands.
        ImageCodecs.Register(new ScanStandInCodec("jbig2", new ImageSamples(3, 2, 8, [new byte[6]])));
        try
        {
            ImageCodecs.SetPolicy("jbig2", SlotPolicy.Shadow, 1);
            Check(ImageCodecs.Get("jbig2").DecodeSamples(file.Data, ImageCodecOptions.None) is { Width: 163, Height: 90 }, "a shadowed codec's samples are the library's");
        }
        finally
        {
            ImageCodecs.SetPolicy("jbig2", SlotPolicy.Throw);
            ImageCodecs.Unregister("jbig2");
        }

        Check(ImageCodecs.Origin("jbig2") == Overrides.Library && ImageCodecs.Decode(file.File) is { Width: 163, Height: 90 }, "the library's jbig2 codec is back");
    }
}
