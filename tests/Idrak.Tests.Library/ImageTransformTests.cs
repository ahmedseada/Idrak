// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Idrak.Data;
using Idrak.Data.Abstractions;
using Idrak.Imaging;
using Idrak.Text;

// Plan 11, image transforms: the contract and registry (Idrak.Abstraction.Data), the library's transforms against
// Pillow 12.3 byte for byte, and the JPEG encoder against libjpeg-turbo 3.1 (tools/vlm/make_image_transforms.py writes
// tests/Idrak.Tests/data/image-transforms).
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ImageTransformGroup =
    [
        ("image transforms: grayscale, max_width/max_height (every resample), scale, pad, contrast, brightness, sharpness, autocontrast, equalize, gamma, blur, unsharp, median, min_filter, max_filter, binarize, invert and jpeg give Pillow 12.3's bytes exactly (fixtures and a scan-like page)", TransformsMatchPillow),
        ("image transforms: the JPEG encoder's files decode to the pixels of Pillow's at the same quality (grey, 4:2:0, 4:2:2, 4:4:4, odd sizes, qualities 10 to 100), and so does the jpeg round trip, which makes no file", JpegEncoderMatchesPillow),
        ("image transforms: the JPEG encoder writes its first version's files byte for byte (grey and colour; floats, 8-bit images, planes and 16-bit-like floats; sizes 1 x 1 to 1,001 x 701 not a multiple of 8; qualities 1 to 100; 4:2:0, 4:2:2, 4:4:4; standard and optimized tables), and a warm page encode allocates little beyond its file", JpegEncoderUnchanged),
        ("image transforms: the jpeg round trip gives its file's pixels without making the file (grey and colour; 8-bit and floats; sizes not a multiple of 8; qualities 1 to 100; 4:2:0, 4:2:2, 4:4:4; pages at the scan profiles' qualities), an app's jpeg codec still decodes a real file, and a warm page round trip allocates its pixels and little else", JpegRoundTripWithoutFile),
        ("image transforms: pipelines parse from text and JSON in the user's order; unknown names, options and bad values name what is registered", TransformPipelineParsing),
        ("image transforms: the library's are found by name and describe their inputs (a label, the value and each option key, ranges and choices that their checks accept); an app's transform handed over runs in a pipeline, and is not registered when it is not", TransformRegistry),
        ("image transforms: a chat request's transforms give transformers' pixels, features and 20 greedy tokens on the same Pillow-transformed image (tiny Gemma 3, compare_real.py --image-transform)", TransformedRequestMatchesTransformers),
    ];

    internal static string TransformFixtures => Path.Combine(DataFolder(), "image-transforms");

    internal static JsonObject TransformManifest() => JsonNode.Parse(File.ReadAllText(Path.Combine(TransformFixtures, "manifest.json")))!.AsObject();

    // An input of the manifest, decoded as a chat image is (codecs, EXIF upright).
    internal static ImageData TransformInput(string name)
    {
        string path = Path.Combine(DataFolder(), name.Split('#')[0].Replace('/', Path.DirectorySeparatorChar));
        var image = ChatImageDecoder.Decode(File.ReadAllBytes(path));
        return name.EndsWith("#L", StringComparison.Ordinal) ? ChatImageDecoder.Grayscale(image) : image;
    }

    // The 8-bit planes of an image, concatenated (Pillow's bytes in planar order).
    internal static byte[] PlanarBytes(ImageData image)
    {
        var bytes = new byte[image.Pixels.Length];
        for (int i = 0; i < bytes.Length; i++)
        {
            bytes[i] = (byte)Math.Clamp((int)MathF.Round(image.Pixels[i] * 255f), 0, 255);
        }

        return bytes;
    }

    internal static void TransformsMatchPillow(Device device)
    {
        _ = device;
        var manifest = TransformManifest();
        var cases = manifest["transforms"]!.AsArray();
        Check(cases.Count >= 200, $"{cases.Count} cases");
        var inputs = new Dictionary<string, ImageData>();
        var failures = new List<string>();
        foreach (var node in cases)
        {
            var entry = node!.AsObject();
            string input = (string)entry["input"]!, pipeline = (string)entry["pipeline"]!;
            if (!inputs.TryGetValue(input, out var image))
            {
                inputs[input] = image = TransformInput(input);
            }

            var output = LibraryImageTransforms.Parse(pipeline).Apply(image);
            int channels = (string)entry["mode"]! == "L" ? 1 : 3;
            if (output.Channels != channels || output.Width != (int)entry["width"]! || output.Height != (int)entry["height"]!)
            {
                failures.Add($"{input} | {pipeline}: {output.Channels} x {output.Height} x {output.Width}, Pillow {channels} x {entry["height"]} x {entry["width"]}");
                continue;
            }

            var bytes = PlanarBytes(output);
            if (Convert.ToHexStringLower(SHA256.HashData(bytes)) == (string)entry["sha256"]!)
            {
                continue;
            }

            string worst = "";
            if (entry["png"] is { } png)
            {
                var expected = PlanarBytes(ImageFileFormats.Decode(Path.Combine(TransformFixtures, (string)png!)));
                int most = 0, count = 0;
                for (int i = 0; i < bytes.Length; i++)
                {
                    int d = Math.Abs(bytes[i] - expected[i]);
                    most = Math.Max(most, d);
                    count += d > 0 ? 1 : 0;
                }

                worst = $" (largest difference {most}, {count} of {bytes.Length} bytes)";
            }

            failures.Add($"{input} | {pipeline}: differs from Pillow{worst}");
        }

        Check(failures.Count == 0, $"{failures.Count} of {cases.Count} differ from Pillow: {string.Join("; ", failures.Take(12))}");
    }

    internal static void JpegEncoderMatchesPillow(Device device)
    {
        _ = device;
        var cases = TransformManifest()["jpeg"]!.AsArray();
        Check(cases.Count >= 40, $"{cases.Count} JPEG cases");
        var failures = new List<string>();
        var roundTrips = new List<string>();
        int identical = 0;
        foreach (var node in cases)
        {
            var entry = node!.AsObject();
            string input = (string)entry["input"]!, sub = (string)entry["subsampling"]!;
            int quality = (int)entry["quality"]!;
            var image = TransformInput(input);
            var subsampling = sub switch { "4:4:4" => JpegSubsampling.Full444, "4:2:2" => JpegSubsampling.Half422, _ => JpegSubsampling.Half420 };
            var file = JpegEncoder.Encode(image, quality, optimize: true, subsampling);
            identical += Convert.ToHexStringLower(SHA256.HashData(file)) == (string)entry["sha256"]! ? 1 : 0;

            // The round trip (jpeg=Q) makes no file: its pixels are still those of Pillow's file decoded.
            if (Convert.ToHexStringLower(SHA256.HashData(PlanarBytes(PillowImageOps.JpegRoundTrip(image, quality, subsampling)))) != (string)entry["decoded_sha256"]!)
            {
                roundTrips.Add($"{input} q{quality} {sub}");
            }
            var decoded = ImageFileFormats.Decode(file);
            var bytes = PlanarBytes(decoded);
            if (Convert.ToHexStringLower(SHA256.HashData(bytes)) == (string)entry["decoded_sha256"]!)
            {
                continue;
            }

            string worst = "";
            if (entry["file"] is { } pillow)
            {
                var expected = PlanarBytes(ImageFileFormats.Decode(Path.Combine(TransformFixtures, (string)pillow!)));
                int most = 0;
                for (int i = 0; i < Math.Min(bytes.Length, expected.Length); i++)
                {
                    most = Math.Max(most, Math.Abs(bytes[i] - expected[i]));
                }

                worst = $" (largest difference {most})";
            }

            failures.Add($"{input} q{quality} {sub}: decoded pixels differ from Pillow's file{worst}");
        }

        Check(failures.Count == 0, $"{failures.Count} of {cases.Count}: {string.Join("; ", failures.Take(12))}");
        Check(roundTrips.Count == 0, $"{roundTrips.Count} of {cases.Count} round trips differ from Pillow's file decoded: {string.Join("; ", roundTrips.Take(12))}");

        // Optimized Huffman tables change the size, never the pixels; the files are libjpeg-turbo's, byte for byte.
        Check(identical == cases.Count, $"{identical} of {cases.Count} files are byte for byte Pillow's");
        var sample = TransformInput("vlm/image.png");
        var plain = ImageFileFormats.Decode(JpegEncoder.Encode(sample, 90));
        var optimized = ImageFileFormats.Decode(JpegEncoder.Encode(sample, 90, optimize: true));
        Check(PlanarBytes(plain).SequenceEqual(PlanarBytes(optimized)), "optimize changed the pixels");
        Check(JpegEncoder.Encode(sample, 90, optimize: true).Length < JpegEncoder.Encode(sample, 90).Length, "optimized tables are not smaller");
    }

    internal static void TransformPipelineParsing(Device device)
    {
        _ = device;
        var card = LibraryImageTransforms.Parse("grayscale, max_width=1024 ,contrast=1.5");
        Check(card.ToString() == "grayscale,max_width=1024,contrast=1.5" && card.Steps.Count == 3, $"the card's pipeline: {card}");
        Check(card.Steps[1].Integer() == 1024 && card.Steps[2].Number() == 1.5, "values");
        var resample = LibraryImageTransforms.Parse("max_width=1024,resample=bicubic,contrast=1.5,jpeg=95");
        Check(resample.Steps.Count == 3 && resample.Steps[0].Option("resample") == "bicubic" && resample.ToString() == "max_width=1024,resample=bicubic,contrast=1.5,jpeg=95",
            $"an option belongs to the step before it: {resample}");
        Check(LibraryImageTransforms.Parse("MAX_WIDTH=10,Resample=Box").Steps[0].Option("resample") == "Box", "names and keys ignore case");
        Check(LibraryImageTransforms.Parse(null).IsEmpty && LibraryImageTransforms.Parse(" none ").IsEmpty && LibraryImageTransforms.Parse("").IsEmpty, "empty");

        // The user's order.
        var order = LibraryImageTransforms.Parse("contrast=1.5,grayscale");
        Check(order.Steps[0].Name == "contrast" && order.Steps[1].Name == "grayscale", "order kept");
        var rgb = new ImageData([.. Enumerable.Range(0, 3 * 4 * 5).Select(i => i * 37 % 256 / 255f)], 3, 4, 5);
        Check(!PlanarBytes(order.Apply(rgb)).SequenceEqual(PlanarBytes(LibraryImageTransforms.Parse("grayscale,contrast=1.5").Apply(rgb))), "order changes the result");

        // JSON: a string, or an array of strings and objects.
        Check(LibraryImageTransforms.FromJson(JsonValue.Create("grayscale,contrast=1.5")).ToString() == "grayscale,contrast=1.5", "JSON string");
        var array = LibraryImageTransforms.FromJson(JsonNode.Parse("""["grayscale", {"name": "max_width", "value": 1024, "resample": "lanczos"}, {"name": "contrast", "value": 1.5}]"""));
        Check(array.ToString() == "grayscale,max_width=1024,resample=lanczos,contrast=1.5", $"JSON array: {array}");
        Check(LibraryImageTransforms.FromJson(null).IsEmpty, "JSON null");
        Check(array.Equals(LibraryImageTransforms.Parse(array.ToString())) && LibraryImageTransforms.Parse(array.ToJson()!.GetValue<string>()).Equals(array), "round trip");
        Check(card.Then(LibraryImageTransforms.Parse("jpeg=95")).ToString() == "grayscale,max_width=1024,contrast=1.5,jpeg=95", "Then");

        void Refused(Func<object> parse, string words, string what)
        {
            try
            {
                parse();
            }
            catch (ArgumentException e)
            {
                Check(e.Message.Contains(words, StringComparison.Ordinal), $"{what}: {e.Message}");
                return;
            }

            throw new InvalidOperationException($"{what}: accepted");
        }

        Refused(() => LibraryImageTransforms.Parse("grayscale,warp=2"), "Unknown image transform 'warp': not registered (the library's: grayscale, max_width, max_height, scale, pad, contrast", "unknown name");
        Refused(() => LibraryImageTransforms.Parse("max_width=1024,resample=bicubic,colour=2"), "Unknown image transform 'colour'", "unknown after a step");
        Refused(() => LibraryImageTransforms.Parse("resample=bicubic"), "Unknown image transform 'resample'", "an option without its step");
        Refused(() => LibraryImageTransforms.Parse("contrast=1.5,resample=bicubic"), "Unknown image transform 'resample'", "an option of another step");
        Refused(() => LibraryImageTransforms.Parse("max_width=1024,resample=nearest"), "lanczos, bicubic, bilinear, box or hamming", "a bad resample");
        Refused(() => LibraryImageTransforms.Parse("max_width"), "max_width needs a value", "a missing value");
        Refused(() => LibraryImageTransforms.Parse("max_width=-3"), "positive", "a negative size");
        Refused(() => LibraryImageTransforms.Parse("contrast=high"), "contrast takes a number, not 'high'", "a bad number");
        Refused(() => LibraryImageTransforms.Parse("grayscale=1"), "grayscale takes no value", "a value where none is taken");
        Refused(() => LibraryImageTransforms.Parse("jpeg=101"), "quality is 1 to 100", "a bad quality");
        Refused(() => LibraryImageTransforms.Parse("=3"), "NAME or NAME=VALUE", "no name");
        Refused(() => LibraryImageTransforms.FromJson(JsonNode.Parse("""[{"name": "max_width", "value": 10, "radius": 2}]""")), "does not take 'radius'; it takes: resample", "JSON unknown option");
        Refused(() => LibraryImageTransforms.FromJson(JsonNode.Parse("""[{"value": 2}]""")), "needs a \"name\"", "JSON without a name");
        Refused(() => LibraryImageTransforms.FromJson(JsonNode.Parse("""{"contrast": 2}""")), "a string or an array", "JSON object");
        Refused(() => LibraryImageTransforms.FromJson(JsonNode.Parse("""[3]""")), "a string or an object", "JSON number");

        // The card's arithmetic: a wider image to 1024 with int truncation of the height; a narrower one kept.
        var wide = new ImageData(new float[2000 * 3], 1, 3, 2000);
        Check(LibraryImageTransforms.Parse("max_width=1024").Apply(wide) is { Width: 1024, Height: 1 }, "int(3 * 1024 / 2000) = 1");
        var page = new ImageData(new float[700 * 1000], 1, 1000, 700);
        Check(ReferenceEquals(LibraryImageTransforms.Parse("max_width=1024").Apply(page), page), "a narrower image is not touched");
        Check(LibraryImageTransforms.Parse("max_height=896").Apply(page) is { Height: 896, Width: 627 }, "int(700 * 896 / 1000) = 627");
    }

    internal static void TransformedRequestMatchesTransformers(Device device)
    {
        string reference = TestData("vlm/compare/transformed");
        var manifest = JsonNode.Parse(File.ReadAllText(Path.Combine(reference, "manifest.json")))!;
        var pipeline = LibraryImageTransforms.FromJson(manifest["image_transforms"]);
        Check(pipeline.ToString() == "grayscale,max_width=64,resample=lanczos,contrast=1.5", $"the reference's transforms: {pipeline}");
        using var model = Idrak.Models.PretrainedModel.Load(TestData("vlm/tiny-gemma3"), new Idrak.Models.PretrainedOptions { Device = device, Families = Idrak.Vision.Plugins.BuiltInVisionFamilies.All, ChatTemplateReader = JinjaChatTemplate.Reader });
        var vision = model.Vision!;
        using var encoder = vision.CreateEncoder(new VisionEncoderOptions { Device = model.Device });
        var image = ChatImage.FromFile(TestData("vlm/image.jpg"));

        // Pixels and features: the transformed image as the encoder reads it, against transformers' on Pillow's.
        var transformed = pipeline.Apply(ChatImageDecoder.Decode(image));
        Check(transformed is { Channels: 1, Width: 64, Height: 48 }, $"transformed to {transformed.Channels} x {transformed.Height} x {transformed.Width}");
        using (var pixels = ((IVisionEncoderStages)encoder).PixelValues(transformed))
        {
            AssertClose(ReadNpyFloat32(Path.Combine(reference, "pixel_values.npy")), pixels.ToArray(), 1e-5f, "pixels after the transforms");
        }

        var features = encoder.Encode([transformed]);
        try
        {
            AssertClose(ReadNpyFloat32(Path.Combine(reference, "image_features.npy")), features[0].Features.ToArray(), 1e-5f, "features after the transforms");
        }
        finally
        {
            foreach (var f in features)
            {
                f.Dispose();
            }
        }

        // The chat request: the image as sent, its transforms on the request (the generator's own are none).
        int[] expected = [.. ReadNpyInt64(Path.Combine(reference, "generated_ids.npy")).Select(t => (int)t)];
        var chat = model.CreateChat();
        var reader = new Idrak.Text.Generation.ChatGenerator(chat.Generator, chat.Template) { Images = new Idrak.Text.Generation.ChatImages(encoder, vision.PromptFormat, vision.Attention) };
        var request = new ChatRequest([new ChatMessage("user", [image, new ChatText("What is in this image?")])])
        {
            Options = new GenerationOptions { Temperature = 0, NumPredict = 20, RepeatPenalty = 1 },
            ImageTransforms = LibraryImageTransforms.Parse("grayscale,max_width=64,contrast=1.5"),
        };
        var sampled = new List<int>();
        var answer = WithRecordedTokens(chat.Generator, sampled, () => reader.Chat(request));
        Check(sampled.SequenceEqual(expected), $"greedy tokens with the request's transforms: {string.Join(" ", sampled)}, transformers {string.Join(" ", expected)}");
        Check(answer.Stats!.PromptTokens == (int)manifest["prompt_tokens"]!, $"prompt tokens {answer.Stats.PromptTokens}");

        // The same transforms as the images' own (ChatImages.Transforms), and none on the request overriding them.
        var own = new Idrak.Text.Generation.ChatGenerator(chat.Generator, chat.Template)
        {
            Images = new Idrak.Text.Generation.ChatImages(encoder, vision.PromptFormat, vision.Attention) { Transforms = request.ImageTransforms },
        };
        sampled.Clear();
        WithRecordedTokens(chat.Generator, sampled, () => own.Chat(request with { ImageTransforms = null }));
        Check(sampled.SequenceEqual(expected), "ChatImages.Transforms");
        Check(own.Images.Read(image, request with { ImageTransforms = ImageTransformPipeline.Empty }) is { Width: 100, Height: 75, Channels: 3 }
              && own.Images.Read(image, request with { ImageTransforms = null }) is { Width: 64, Height: 48, Channels: 1 }, "an empty pipeline on the request: no transforms");
    }

    internal sealed class NegativeTransform : IImageTransform
    {
        public string Name => "negative";

        public string Summary => "invert: 1 - value (a test's own)";

        public IReadOnlyCollection<string> Keys { get; } = ["strength"];

        public void Check(ImageTransformStep step) => step.ThrowIfValue();

        public ImageData Apply(ImageData image, ImageTransformStep step) =>
            new([.. image.Pixels.Select(v => 1f - v)], image.Channels, image.Height, image.Width);
    }

    internal static void TransformRegistry(Device device)
    {
        _ = device;
        string[] library =
        [
            "grayscale", "max_width", "max_height", "scale", "pad", "contrast", "brightness", "sharpness", "autocontrast", "equalize", "gamma", "blur",
            "unsharp", "median", "min_filter", "max_filter", "binarize", "invert", "jpeg",
        ];
        Check(LibraryImageTransforms.All.Select(t => t.Name).SequenceEqual(library) && library.All(n => LibraryImageTransforms.Named(n.ToUpperInvariant()) is { } t && t.Name == n),
            $"the library's, by name ignoring case: {string.Join(", ", LibraryImageTransforms.All.Select(t => t.Name))}");
        foreach (string name in library)
        {
            var transform = LibraryImageTransforms.Named(name)!;
            var keys = transform.Parameters.Select(p => p.Key).Where(k => k.Length > 0).ToHashSet(StringComparer.Ordinal);
            Check(transform.Label.Length > 0 && keys.SetEquals(transform.Keys), $"{name}: label '{transform.Label}', inputs [{string.Join(", ", keys)}] for keys [{string.Join(", ", transform.Keys)}]");
            foreach (var input in transform.Parameters)
            {
                // Each input's range or choices are values the transform's own check accepts.
                var probes = input.Input == ImageTransformInput.Choice ? input.Choices
                    : [.. new[] { input.Min, input.Max }.OfType<double>().Select(v => (input.Input == ImageTransformInput.Integer ? Math.Round(v) : v).ToString(System.Globalization.CultureInfo.InvariantCulture))];
                Check(input.Input != ImageTransformInput.Choice || input.Choices.Count > 0, $"{name}.{input.Key}: a choice without choices");
                foreach (string probe in probes)
                {
                    string value = input.Key.Length == 0 ? probe : transform.Parameters.FirstOrDefault(p => p.Key.Length == 0) is { } main
                        ? (main.Input == ImageTransformInput.Choice ? main.Choices[0] : (main.Min ?? 1).ToString(System.Globalization.CultureInfo.InvariantCulture)) : "";
                    string text = input.Key.Length == 0 ? $"{name}={value}" : value.Length > 0 ? $"{name}={value},{input.Key}={probe}" : $"{name},{input.Key}={probe}";
                    try
                    {
                        LibraryImageTransforms.Parse(text);
                    }
                    catch (ArgumentException ex)
                    {
                        Check(false, $"{text}: the input's range is refused: {ex.Message}");
                    }
                }
            }
        }

        Check(LibraryImageTransforms.Named("contrast")!.Summary.StartsWith("contrast=F", StringComparison.Ordinal), "a summary");
        Check(LibraryImageTransforms.Named("nope") is null, "none of another name");
        IImageTransform[] own = [new NegativeTransform()];
        Check(LibraryImageTransforms.Named("NEGATIVE", own) == own[0] && LibraryImageTransforms.Named("negative") is null, "handed over, found by name");
        var pipeline = LibraryImageTransforms.Parse("grayscale,negative,strength=1", own);
        var grey = new ImageData([0f, 1f, 0.2f, 0.6f], 1, 2, 2);
        var output = pipeline.Apply(grey);
        Check(PlanarBytes(output).SequenceEqual(PlanarBytes(new ImageData([1f, 0f, 0.8f, 0.4f], 1, 2, 2))), "the app's transform runs");
        ExpectRefusal<ArgumentException>(() => LibraryImageTransforms.Parse("negative"), "not registered", "one's own not handed over");
    }
}
