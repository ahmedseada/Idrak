// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Cli.Shared;
using Idrak.Data;
using Idrak.Data.Abstractions;
using Idrak.Vision.Plugins.Gemma;
using Idrak.Generation;
using Idrak.Imaging;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text;
using Idrak.Text.Generation;

// Images on the command line: run --image and chat --image / /image with the tiny Gemma 3 of the reference
// give transformers' greedy tokens through the CLI's own path (the real encoder, and the reference's features fed in);
// --grayscale reads the pixels Pillow's convert("L") gives; EXIF orientations turn images as exif_transpose does; the
// chat template's image parts expand to the processor's ids; a text-only model refuses images.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] CliImageGroup =
    [
        ("cli images: EXIF orientations 1 to 8 (JPEG APP1, PNG eXIf) turn images as Pillow's exif_transpose; an 8-bit image stays 8-bit, turned to the same values as its float copy", CliImageExif),
        ("cli images: the Jinja chat template renders image parts; Gemma 3's image prompt format expands them to the processor's text and ids", CliImageTemplate),
        ("cli images: run --image with the tiny Gemma 3 gives transformers' 20 greedy tokens (real encoder and reference features), -j, --schema, --grayscale, an alias; chat --image and /image; a text-only model refuses", CliImageRun),
        ("cli images: vlm check reads tools/vlm/compare_real.py's folders (colour, grey from a JPEG, a tall page with pan and scan, image transforms) for the tiny Gemma 3 and reports exact agreement; a changed token is a near-tie or a real difference by --tie", CliImageCompare),
        ("cli images: run --out writes the answer, or the -j document, to a file as UTF-8 without a BOM", CliImageRunOut),
        ("cli images: run --vision-option gives the family its options (Gemma 3's pan and scan of a tall page: transformers' prompt and tokens); an alias keeps them; an unknown key names the family's", CliImageVisionOptions),
        ("cli vision tuning: idrak tune on ShareGPT with <image> (the tiny Gemma 3, images from a folder and a zip; the tiny LLaVA) writes adapters, projector and tuning_images.json; --metric cer before, every step and in the summary; -v's plan; run --adapter applies the projector and the preparation; tune evaluate --metric cer; another family's adapter refused", CliVisionTuning),
        ("cli vision tuning: an unregistered family exits with the registry's message before the data is read; image options on a text model and bad names refused", CliVisionTuningRefusals),
        ("cli vision tuning: tune init -P writes a vision example; tune.json's image keys (format, images, image_transform, vision, parts, feature_cache) and the disk feature cache", CliVisionTuneInit),
    ];

    private static void CliImageVisionOptions(Device device)
    {
        RegisterGemma3Vision();
        var tall = JsonNode.Parse(File.ReadAllText(TestData("vlm-pan-scan/manifest.json")))!["facts"]!["images"]!["tall"]!;
        int[] newTokens = [.. tall["new_tokens"]!.AsArray().Select(n => (int)n!)];
        string png = TestData("vlm-pan-scan/image-tall.png");
        string[] greedy = ["-s", "Read the scan.", "--temperature", "0", "--max-tokens", "20", "-j"];
        string[] panScan = ["--vision-option", "do_pan_and_scan=true", "--vision-option", "pan_and_scan_min_crop_size=32"];
        var sampled = new List<int>();
        var library = TokenSamplers.Default(TokenSamplers.DefaultName)!;
        TokenSamplers.Register(TestKinds.Sampler(TokenSamplers.DefaultName, request => new RecordingSampler(library.Create(request), sampled)));
        int code;
        string text, error;
        try
        {
            (code, text, error) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "What is in this image?", .. panScan, .. greedy]);
        }
        finally
        {
            TokenSamplers.Unregister(TokenSamplers.DefaultName);
        }

        var json = JsonOf(text, "run --vision-option");
        Check(code == 0 && (int)json["prompt_tokens"]! == ((JsonArray)tall["input_ids"]!).Count && sampled.SequenceEqual(newTokens),
            $"run --vision-option: {code} {string.Join(" ", sampled)} {text} {error}");
        (code, text, _) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "What is in this image?", .. greedy, "-v"]);
        var plain = JsonOf(text, "run without options");
        Check(code == 0 && (int)plain["prompt_tokens"]! == 38, $"without the options, one block: {text}");

        // -v adds where the memory went: the decoder's parts, the encoder it built, the KV cache, the peak's activations.
        Check(plain["memory"] is JsonObject memory && (long)memory["layers_bytes"]! > 0 && (long)memory["encoder_bytes"]! > 0
              && (long)memory["kv_cache_bytes"]! > 0 && (long)memory["activations_bytes"]! >= 0 && (long)memory["device_peak_bytes"]! > 0,
            $"run -v -j memory: {plain["memory"]?.ToJsonString()}");

        // An alias keeps them ("vision_options", as alias set writes it); the command line's go over the alias's per key.
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-cli-vision-options-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string config = Path.Combine(folder, "config.json");
            File.WriteAllText(config, "{}");
            var output = new StringWriter();
            code = StandardInput.With(new StringReader(""), () => Idrak.Cli.CommandLine.Run(
                ["alias", "set", "ocr", VlmModel, .. panScan, "-q", "-C", config], output, new StringWriter()));
            var saved = JsonNode.Parse(File.ReadAllText(config))!["aliases"]!["ocr"]!;
            Check(code == 0 && (string?)saved["vision_options"]?["do_pan_and_scan"] == "true" && (string?)saved["vision_options"]?["pan_and_scan_min_crop_size"] == "32",
                $"alias set --vision-option: {code} {saved}");
            foreach (var (extra, tokens) in new[] { (Array.Empty<string>(), 120), (["--vision-option", "do_pan_and_scan=false"], 38) })
            {
                output = new StringWriter();
                code = StandardInput.With(new StringReader(""), () => Idrak.Cli.CommandLine.Run(
                    ["run", "ocr", "--image", png, "What is in this image?", .. extra, .. greedy, "-d", device.ToString(), "-C", config], output, new StringWriter()));
                Check(code == 0 && (int)JsonOf(output.ToString(), "run with the alias")["prompt_tokens"]! == tokens, $"run with the alias {string.Join(" ", extra)}: {output}");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }

        // An unknown key: a usage error naming the keys Gemma 3 takes; a malformed one too.
        (code, _, error) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "hi", "--vision-option", "tiles=2"]);
        Check(code == 2 && error.Contains("tiles") && error.Contains("pan_and_scan_max_num_crops"), $"an unknown vision option: {code} {error}");
        (code, _, error) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "hi", "--vision-option", "do_pan_and_scan"]);
        Check(code == 2 && error.Contains("KEY=VALUE"), $"a vision option without a value: {code} {error}");
    }

    private static void CliImageExif(Device device)
    {
        _ = device;
        foreach (string file in Directory.GetFiles(TestData("vlm/exif"), "exif-*").Order(StringComparer.Ordinal))
        {
            string name = Path.GetFileName(file);
            int n = int.Parse(name[5..6], System.Globalization.CultureInfo.InvariantCulture);
            var image = ChatImage.FromFile(file);
            Check(ChatImageDecoder.Orientation(image.Data.Span) == n, $"{name}: orientation {ChatImageDecoder.Orientation(image.Data.Span)}, expected {n}");
            var upright = ImageInputs.Decode(image);
            Check(upright.TryGetPlanes(out _, out _), $"{name}: the decoder's 8-bit planes were widened to floats by the orientation");
            var expected = ImageCodecs.Decode(TestData($"vlm/exif/upright-{n}{Path.GetExtension(file)}.png"));
            Check(upright.Width == expected.Width && upright.Height == expected.Height && upright.Channels == expected.Channels
                  && upright.Pixels.Select(v => (int)MathF.Round(v * 255)).SequenceEqual(expected.Pixels.Select(v => (int)MathF.Round(v * 255))), $"{name}: {upright.Width} x {upright.Height} differs from Pillow's exif_transpose ({expected.Width} x {expected.Height})");

            // Every reader of image files gives that picture, and its size.
            var read = ImageCodecs.Decode(file);
            Check(read.TryGetPlanes(out _, out _) && ImageCodecs.ReadInfo(file) is { } info && (info.Width, info.Height) == (expected.Width, expected.Height)
                  && ChatImageDecoder.Size(image.Data.Span) == (expected.Width, expected.Height) && read.Pixels.AsSpan().SequenceEqual(upright.Pixels), $"{name}: the file read is not the upright picture");
        }

        Check(ChatImageDecoder.Orientation(File.ReadAllBytes(TestData("vlm/image.png"))) == 1 && ChatImageDecoder.Orientation(File.ReadAllBytes(TestData("vlm/image.jpg"))) == 1
              && ChatImageDecoder.Orientation(new byte[] { 0xFF, 0xD8, 0xFF, 0xE1, 0x00 }) == 1, "no EXIF (or a cut one): orientation 1");

        // An image of 8-bit planes larger than a turn's tile on both sides (and not a multiple of it): every orientation
        // turns its planes (still 8-bit, the same levels) and a float copy of it to the same values, those of exif_transpose
        // written pixel by pixel.
        const int H = 70, W = 131;
        var random = new Random(5);
        var planes = new byte[3][];
        for (int k = 0; k < 3; k++)
        {
            planes[k] = new byte[H * W];
            random.NextBytes(planes[k]);
        }

        var levels = Enumerable.Range(0, 256).Select(b => b / 255f).ToArray();
        for (int orientation = 1; orientation <= 8; orientation++)
        {
            var bytes = new ImageData(planes, H, W, levels);
            var floats = new ImageData(new ImageData(planes, H, W, levels).Pixels, 3, H, W);
            var fromBytes = ChatImageDecoder.Orient(bytes, orientation);
            var fromFloats = ChatImageDecoder.Orient(floats, orientation);
            bool swap = orientation >= 5;
            int oh = swap ? W : H, ow = swap ? H : W;
            Check(fromBytes.TryGetPlanes(out var turned, out var kept) && kept.Span.SequenceEqual(levels), $"orientation {orientation}: the planes were not kept");
            var reference = new float[3 * oh * ow];
            for (int k = 0; k < 3; k++)
            {
                for (int y = 0; y < oh; y++)
                {
                    for (int x = 0; x < ow; x++)
                    {
                        var (sy, sx) = orientation switch
                        {
                            2 => (y, W - 1 - x), 3 => (H - 1 - y, W - 1 - x), 4 => (H - 1 - y, x), 5 => (x, y),
                            6 => (H - 1 - x, y), 7 => (H - 1 - x, W - 1 - y), 8 => (x, W - 1 - y), _ => (y, x),
                        };
                        reference[(k * oh + y) * ow + x] = levels[planes[k][sy * W + sx]];
                        Check(turned[k].Span[y * ow + x] == planes[k][sy * W + sx], $"orientation {orientation}: plane {k} at ({y}, {x})");
                    }
                }
            }

            Check(fromBytes.Height == oh && fromBytes.Width == ow && fromFloats.Height == oh && fromFloats.Width == ow
                  && fromBytes.Pixels.AsSpan().SequenceEqual(reference) && fromFloats.Pixels.AsSpan().SequenceEqual(reference),
                $"orientation {orientation}: {fromBytes.Width} x {fromBytes.Height}, the values differ from exif_transpose's");
        }
    }

    private static void CliImageTemplate(Device device)
    {
        _ = device;
        var facts = JsonNode.Parse(File.ReadAllText(TestData("vlm/manifest.json")))!["facts"]!["image_prompt"]!;
        var tokenizer = BpeTokenizer.Load(VlmModel);
        var template = JinjaChatTemplate.Load(VlmModel, tokenizer)!;
        Check(template.PartKinds.SetEquals([ChatParts.Text, ChatParts.Image]), $"Gemma 3's template renders images: {string.Join(", ", template.PartKinds)}");
        Check(JinjaChatTemplate.Load(CliModel, BpeTokenizer.Load(CliModel))!.PartKinds.SetEquals(ChatParts.TextOnly), "a ChatML template renders text only");

        var image = ChatImage.FromFile(TestData("vlm/image.png"));
        List<ChatMessage> messages = [new("system", "Read the scan."), new("user", [image, new ChatText("What is in this image?")])];
        string rendered = template.Render(messages, [], null, addGenerationPrompt: true);
        Check(rendered == (string)facts["rendered_by_chat_template"]!, $"rendered: {rendered}");
        Check(template.Render([new("user", "hi")], [], null) == template.Render([new("user", [new ChatText("hi")])], [], null), "text-only messages render as before");

        RegisterGemma3Vision();
        var model = PretrainedModel.Load(VlmModel, new PretrainedOptions { Device = Device.Cpu });
        using (model)
        {
            // The prompt format and its token ids come from the family's registration (Idrak.Vision.Plugins).
            var vision = model.Vision!;
            var format = vision.PromptFormat;
            var layout = new ImageTokenLayout(4) { Grid = [2, 2] };
            string expanded = format.Expand(rendered, [[layout]], tokenizer);
            Check(expanded == (string)facts["expanded_text"]!, $"expanded: {expanded}");
            int[] ids = [.. facts["input_ids"]!.AsArray().Select(i => (int)i!)];
            Check(tokenizer.Encode(expanded).SequenceEqual(ids), $"ids: {string.Join(" ", tokenizer.Encode(expanded))}");
            Check(Fails(() => format.Expand(rendered, [[layout], [layout]], tokenizer)), "one marker for two images is refused");

            // A chat generator without images takes text only; with them, images, and batches refuse them.
            var chat = model.CreateChat(KeyValueFormat.Float32, 64);
            Check(chat.PartKinds.SetEquals(ChatParts.TextOnly), "a chat generator takes text unless given images");
            using var encoder = vision.CreateEncoder(new VisionEncoderOptions { Device = Device.Cpu });
            var withImages = new ChatGenerator(chat.Generator, chat.Template) { Images = new ChatImages(encoder, format, vision.Attention) };
            Check(withImages.PartKinds.Contains(ChatParts.Image) && withImages.RenderPrompt(new ChatRequest(messages)) == expanded, "RenderPrompt expands the images");
            Check(Fails(() => withImages.ChatBatch([new ChatRequest(messages)])), "a chat batch with images is refused");
        }
    }

    private static void CliImageRun(Device device)
    {
        // Without the Gemma 3 vision family registered (the tool registering none of its plug-in packages), the vision
        // checkpoint is refused, naming the registry.
        Gemma3VisionNotRegistered(device);
        var (refusedCode, _, refused) = WithoutPluginPackages(() => RunIdrakOn(device, null, "run", VlmModel, "--image", TestData("vlm/image.png"), "hi"));
        Check(refusedCode != 0 && refused.Contains("Vision family 'Gemma3ForConditionalGeneration' is not registered", StringComparison.Ordinal)
              && refused.Contains("VisionFamilies.Register", StringComparison.Ordinal), $"run --image without the family: {refusedCode} {refused}");
        RegisterGemma3Vision();
        var facts = JsonNode.Parse(File.ReadAllText(TestData("vlm/manifest.json")))!["facts"]!;
        int[] newTokens = [.. facts["generate"]!["new_tokens"]!.AsArray().Select(n => (int)n!)];
        string expected = BpeTokenizer.Load(VlmModel).Decode(newTokens).Trim();
        float[] reference = ReadNpyFloat32(TestData("vlm/reference/image_features.npy"));
        string png = TestData("vlm/image.png");
        string[] greedy = ["-s", "Read the scan.", "--temperature", "0", "--max-tokens", "20"];

        // The real encoder (SigLIP and the projector of the reference) through the CLI; the tokens seen by a sampler that records them.
        var sampled = new List<int>();
        var library = TokenSamplers.Default(TokenSamplers.DefaultName)!;
        TokenSamplers.Register(TestKinds.Sampler(TokenSamplers.DefaultName, request => new RecordingSampler(library.Create(request), sampled)));
        int code;
        string text, error;
        JsonObject json;
        try
        {
            (code, text, error) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "What is in this image?", .. greedy, "-j"]);
        }
        finally
        {
            TokenSamplers.Unregister(TokenSamplers.DefaultName);
        }

        json = JsonOf(text, "run --image");
        string answer = (string?)json["text"] ?? "";
        Check(sampled.SequenceEqual(newTokens), $"run --image: greedy tokens {string.Join(" ", sampled)}, expected {string.Join(" ", newTokens)}");
        Check(code == 0 && ((string)json["text"]!).Length == expected.Length && (int)json["prompt_tokens"]! == 38 && (int)json["generated_tokens"]! == 20
              && json["images"] is JsonArray { Count: 1 } && (bool)json["grayscale"]! == false, $"run --image: {code} {text} {error}; expected '{expected}'");

        // Reference features fed in, the pixels each image is read with recorded.
        var pixels = new List<float[]>();
        int calls = 0;
        ImageInputs.EncoderFactory = (model, options) => new ReferenceEncoder(((Gemma3Vision)model.Vision!).Preprocessor(options.Grayscale), reference, model.Device, images =>
        {
            calls++;
            return images;
        }, pixels);
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-cli-image-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            (code, text, _) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "What is in this image?", .. greedy, "-j"]);
            Check(code == 0 && (string?)JsonOf(text, "run, reference features")["text"] == answer, $"run with the reference's features: {text}");
            AssertClose(ReadNpyFloat32(TestData("vlm/reference/pixel_values-png.npy")), pixels[^1], 1e-5f, "the pixels read");

            // --grayscale: Pillow's convert("L"), as the reference wrote it; then the same as an alias setting.
            (code, text, _) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "--grayscale", "What is in this image?", .. greedy, "-j"]);
            Check(code == 0 && (bool)JsonOf(text, "run --grayscale")["grayscale"]!, $"run --grayscale: {text}");
            float[] grey = ReadNpyFloat32(TestData("vlm/reference/pixel_values-png-gray.npy"));
            AssertClose(grey, pixels[^1], 1e-5f, "--grayscale pixels");
            string config = Path.Combine(folder, "config.json");
            File.WriteAllText(config, new JsonObject { ["aliases"] = new JsonObject { ["ocr"] = new JsonObject { ["model"] = VlmModel, ["grayscale"] = true } } }.ToJsonString());
            int before = pixels.Count;
            var output = new StringWriter();
            code = StandardInput.With(new StringReader(""), () => Idrak.Cli.CommandLine.Run(
                ["run", "ocr", "--image", png, "hi", "--max-tokens", "2", "-q", "-d", device.ToString(), "-C", config], output, new StringWriter()));
            Check(code == 0 && pixels.Count == before + 1, "run with an alias");
            AssertClose(grey, pixels[^1], 1e-5f, "an alias's grayscale setting");

            // Two images, and --schema with -j (the tiny model's answer is not JSON: exit 1, schema_valid false).
            (code, text, _) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "--image", TestData("vlm/image.jpg"), "Compare.", "--max-tokens", "3", "-j"]);
            Check(code == 0 && (int)JsonOf(text, "two images")["prompt_tokens"]! > 38 && calls > 0, $"two images: {text}");
            string schema = Path.Combine(folder, "schema.json");
            File.WriteAllText(schema, """{"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}""");
            (code, text, _) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "Read it.", "--schema", schema, "--max-tokens", "4", "-j"]);
            json = JsonOf(text, "run --schema");
            Check(code == 1 && (bool)json["schema_valid"]! == false && json["images"] is JsonArray, $"run --image --schema: {code} {text}");

            // Chat: --image goes with the first message, /image with the next; each answer reads the conversation's images again.
            calls = 0;
            (code, text, error) = RunIdrakOn(device, "What is in this image?\n/image " + png + "\nAnd this one?\n/exit\n", ["chat", VlmModel, "--image", png, .. greedy, "-j"]);
            json = JsonOf(text, "chat --image");
            var messages = json["messages"]!.AsArray();
            Check(code == 0 && messages.Count == 5 && (string?)messages[2]!["content"] == answer && calls == 2, $"chat --image: {code} {calls} calls {text} {error}");
            Check(messages[1]!["content"] is JsonArray { Count: 2 } first && (string?)first[0]!["type"] == "image"
                  && messages[3]!["content"] is JsonArray { Count: 2 }, "chat: the images are parts of their messages");

            // A text-only model refuses images; a missing file is a usage error.
            (code, _, error) = RunIdrakOn(device, null, "run", CliModel, "--image", png, "hi");
            Check(code == 2 && error.Contains("reads text only") && error.Contains("--image"), $"a text model given --image: {error}");
            (code, text, _) = RunIdrakOn(device, "/image " + png + "\n/exit\n", "chat", CliModel);
            Check(code == 0 && text.Contains("reads text only"), $"a text model given /image: {text}");
            (code, _, error) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "What is in this image?", "--context", "32", "--max-tokens", "2"]);
            Check(code == 1 && error.Contains("context window"), $"a prompt with an image never cut to the window: {error}");
            (code, _, error) = RunIdrakOn(device, null, "run", VlmModel, "--image", Path.Combine(folder, "missing.png"), "hi");
            Check(code == 2 && error.Contains("Image file not found"), $"a missing image: {error}");
        }
        finally
        {
            ImageInputs.EncoderFactory = null;
            Directory.Delete(folder, recursive: true);
        }
    }

    // The reference's features for every image, recording the pixels each image is read with (the family's preprocessing).
    private sealed class ReferenceEncoder(ImagePreprocessor preprocessor, float[] features, Device device, Func<IReadOnlyList<ImageData>, IReadOnlyList<ImageData>> seen,
        List<float[]> pixels) : IVisionEncoder
    {
        private static readonly ImageTokenLayout Grid = new(4) { Grid = [2, 2] };

        public int Width => 24;

        public Device Device => device;

        public IReadOnlyList<ImageTokenLayout> Blocks(ImageData image, VisionOptions? options = null) => [Grid];

        public IReadOnlyList<ImageFeatures> Encode(IReadOnlyList<ImageData> images, VisionOptions? options = null)
        {
            pixels.AddRange(seen(images).Select(preprocessor.Pixels));
            return [.. images.Select(_ => new ImageFeatures(Tensor.From(features, [4, 24], device), Grid))];
        }

        public void Dispose()
        {
        }
    }

    private static void CliImageCompare(Device device)
    {
        RegisterGemma3Vision();
        // color and gray: the comparison's folders; pan-scan: a tall page with pan and scan (compare_real.py --pan-and-scan), its
        // manifest's "vision_options" given to the encoder: 4 blocks of pixels and features, a 120-token prompt.
        // transformed: compare_real.py --image-transform grayscale,max_width=64,contrast=1.5 (Pillow), run by vlm check through
        // the library's transforms from the manifest's "image_transforms": the same pixels.
        foreach (string name in new[] { "color", "gray", "pan-scan", "transformed" })
        {
            string reference = name == "pan-scan" ? TestData("vlm-pan-scan/compare") : TestData($"vlm/compare/{name}");
            var (code, text, error) = RunIdrakOn(device, null, "vlm", "check", VlmModel, "--reference", reference, "-j");
            var json = JsonOf(text, $"vlm check {name}");
            var forced = json["teacher_forced"]!;
            Check(code == 0 && (bool)json["ok"]! && (int)forced["agree"]! == 20 && (int)forced["steps"]! == 20
                  && (int)json["teacher_forced_reference_features"]!["agree"]! == 20 && json["greedy"]!["first_divergence"] is null
                  && (int)forced["prompt_rows_agree"]! == (int)forced["prompt_rows"]!, $"vlm check {name}: {code} {error} {text}");
            Check((float)json["pixels"]!["max_abs"]! <= 1e-5f && (double)json["features"]!["cosine"]! > 0.99999 && (float)json["features"]!["max_abs"]! < 1e-4f
                  && (bool)json["prompt"]!["same"]! && (bool)json["grayscale"]! == (name == "gray") && (float)forced["max_top5_logit_difference"]! < 1e-4f,
                $"vlm check {name}: pixels, features, prompt: {text}");
            Check(name != "transformed" || (string?)json["image_transforms"] == "grayscale,max_width=64,resample=lanczos,contrast=1.5", $"vlm check {name}: the transforms: {text}");
            (code, text, _) = RunIdrakOn(device, null, "vlm", "check", VlmModel, "--reference", reference);
            Check(code == 0 && text.Contains("Verdict: Idrak picks transformers' token at all 20 steps and its own greedy answer is the same.", StringComparison.Ordinal), $"vlm check {name} as text: {text}");
        }

        // Without the reference's transforms (--image-transform none) the pixels are not the reference's.
        var (noneCode, noneText, _) = RunIdrakOn(device, null, "vlm", "check", VlmModel, "--reference", TestData("vlm/compare/transformed"), "--image-transform", "none", "-j");
        Check((float)JsonOf(noneText, "vlm check --image-transform none")["pixels"]!["max_abs"]! > 0.01f, $"vlm check without the transforms: {noneCode} {noneText}");

        // A reference whose last answer token (step 19, so nothing is fed after it) is its second choice: Idrak disagrees there
        // only; a near-tie or a real difference by --tie.
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-vlm-check-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            foreach (string file in Directory.GetFiles(TestData("vlm/compare/color")))
            {
                File.Copy(file, Path.Combine(folder, Path.GetFileName(file)));
            }

            File.WriteAllText(Path.Combine(folder, "manifest.json"), File.ReadAllText(Path.Combine(folder, "manifest.json")).Replace("\"../../image.png\"", "null", StringComparison.Ordinal));
            long[] second = ReadNpyInt64(Path.Combine(folder, "gen_top_ids.npy"));
            string ids = Path.Combine(folder, "generated_ids.npy");
            byte[] bytes = File.ReadAllBytes(ids);
            int start = 10 + BitConverter.ToUInt16(bytes, 8);
            BitConverter.TryWriteBytes(bytes.AsSpan(start + 19 * 8), second[19 * 5 + 1]);
            File.WriteAllBytes(ids, bytes);

            var (code, text, _) = RunIdrakOn(device, null, "vlm", "check", VlmModel, "--reference", folder, "--tie", "1000", "-j");
            var json = JsonOf(text, "vlm check, a changed token");
            var first = json["teacher_forced"]!["disagreements"]![0]!;
            Check(code == 0 && (int)first["step"]! == 19 && (bool)first["near_tie"]! && (int)first["idrak"]![0]!["id"]! == (int)second[19 * 5]
                  && json["teacher_forced"]!["disagreements"]!.AsArray().Count == 1 && (int)json["greedy"]!["first_divergence"]! == 19 && json["pixels"] is null
                  && ((string)json["verdict"]!).Contains("Every disagreement (1) is a near-tie", StringComparison.Ordinal), $"a changed token, --tie 1000: {code} {text}");
            (code, text, _) = RunIdrakOn(device, null, "vlm", "check", VlmModel, "--reference", folder, "--tie", "0");
            Check(code == 1 && text.Contains("REAL DIFFERENCE", StringComparison.Ordinal) && text.Contains("reference top-5:", StringComparison.Ordinal)
                  && text.Contains("NOT a near-tie", StringComparison.Ordinal) && text.Contains("first divergence at step 19", StringComparison.Ordinal), $"a changed token, --tie 0: {code} {text}");

            Check(RunIdrakOn(device, null, "vlm", "check", VlmModel).Code == 2 && RunIdrakOn(device, null, "vlm", "check", VlmModel, "--reference", TestData("vlm/reference")).Code == 2,
                "vlm check: --reference is required and must be compare_real.py's folder");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void CliImageRunOut(Device device)
    {
        RegisterGemma3Vision();
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-run-out-{Guid.NewGuid():N}");
        try
        {
            string png = TestData("vlm/image.png");
            string answerFile = Path.Combine(folder, "sub", "answer.txt"), jsonFile = Path.Combine(folder, "answer.json");
            string[] greedy = ["-s", "Read the scan.", "--temperature", "0", "--max-tokens", "20"];
            var (code, text, error) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "What is in this image?", .. greedy, "-j", "--out", jsonFile]);
            byte[] bytes = File.ReadAllBytes(jsonFile);
            string written = new System.Text.UTF8Encoding(false, throwOnInvalidBytes: true).GetString(bytes);
            Check(code == 0 && !(bytes is [0xEF, 0xBB, 0xBF, ..]) && written == text && JsonOf(written, "--out -j")["text"] is not null, $"run -j --out: {code} {error}\n{written}\n{text}");
            string answer = (string)JsonOf(text, "run -j")["text"]!;
            Check(answer.Any(c => c > 127), $"the tiny model's answer holds non-ASCII text (byte fallback): {answer}");

            (code, text, _) = RunIdrakOn(device, null, ["run", VlmModel, "--image", png, "What is in this image?", .. greedy, "-o", answerFile]);
            bytes = File.ReadAllBytes(answerFile);
            written = new System.Text.UTF8Encoding(false, throwOnInvalidBytes: true).GetString(bytes);
            Check(code == 0 && !(bytes is [0xEF, 0xBB, 0xBF, ..]) && written == answer.Trim() + Environment.NewLine && text.Contains(answer.Trim(), StringComparison.Ordinal), $"run -o: {code}\n{written}\n{text}");
        }
        finally
        {
            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, recursive: true);
            }
        }
    }
}
