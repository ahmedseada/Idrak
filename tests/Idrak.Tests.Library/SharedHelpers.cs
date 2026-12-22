// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json.Nodes;
using System.Text;
using Idrak.Abstraction.Cluster;
using Idrak.Abstraction.Reinforcement;
using Idrak.Cluster;
using Idrak.Data;
using Idrak.Datasets;
using Idrak.Imaging;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Reinforcement;
using Idrak.Text.Abstractions;
using Idrak.Text.Plugins.DeepSeek;
using Idrak.Text.Plugins.Gemma;
using Idrak.Text.Plugins.Harmony;
using Idrak.Text.Plugins.Llama;
using Idrak.Text.Plugins.Mistral;
using Idrak.Text.Plugins.Qwen;
using Idrak.Text;
using Idrak.Training;
using Idrak.Vision.Plugins.Gemma;
using Idrak.Vision;
using Idrak;

// Helpers that groups of both sides use (plan 34, M2): they were written beside a group of the console runner (a CLI,
// cluster or ONNX group) and are used by groups of this library too, so they live here, where both see them.
internal abstract partial class Tests
{

    // From InventoryTests.cs.
    // These checks do not depend on the device: each runs once, on the first device of the run. The group runs first.
    internal static readonly HashSet<string> InventoryDone = [];

    internal static bool FirstRun(string check)
    {
        lock (InventoryDone)
        {
            return InventoryDone.Add(check);
        }
    }

    // From BenchText.cs.
    // The fixture corpus as tools/tokenizers/make_fixtures.py --bench takes it: the lines that are not blank (blank as
    // Python's str.strip sees it, so the \x1c-\x1f separators count as blank too), repeated whole until they hold
    // `codePoints` code points (Python's len), so both sides encode the same texts. Shared with "tokenizers: unigram: speed".
    internal static List<string> TokenizerBenchTexts(int codePoints)
    {
        static bool Blank(string line) => line.All(c => char.IsWhiteSpace(c) || c is >= '\u001c' and <= '\u001f');
        static int CodePoints(string text) => text.Length - text.Count(char.IsLowSurrogate);
        var lines = TokenizerCorpusLines().Where(line => !Blank(line)).ToArray();
        long perCopy = lines.Sum(CodePoints);
        var texts = new List<string>();
        for (long total = 0; total < codePoints; total += perCopy)
        {
            texts.AddRange(lines);
        }

        return texts;
    }

    // From CliImageTests.cs.
    internal static string VlmModel => TestData("vlm/tiny-gemma3");

    internal static bool Fails(Action action)
    {
        try
        {
            action();
            return false;
        }
        catch (Exception e) when (e is InvalidOperationException or NotSupportedException or ArgumentException)
        {
            return true;
        }
    }

    // From VisionContractTests.cs.
    internal static string LlavaData(string name) => TestData($"vlm-llava/{name}");

    // From OnnxTests.cs.
    internal static float[] TransposeRows(float[] values, int rows, int columns)
    {
        var result = new float[values.Length];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                result[j * rows + i] = values[i * columns + j];
            }
        }

        return result;
    }

    internal static Tensor RandomInput(Device device, Random r, params int[] shape) =>
        Tensor.From([.. Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float)(r.NextDouble() * 2 - 1))], shape, device);

    internal static Tensor RandomIds(Device device, Random r, int vocabulary, params int[] shape) =>
        Tensor.From([.. Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (float)r.Next(vocabulary))], shape, device);

    // From CliDesignTests.cs.
    // A grayscale 8-bit PNG (filter 0 on every row), with real CRCs.
    internal static byte[] GrayPng(byte[] pixels, int width, int height)
    {
        var raw = new MemoryStream();
        for (int y = 0; y < height; y++)
        {
            raw.WriteByte(0);
            raw.Write(pixels, y * width, width);
        }

        var compressed = new MemoryStream();
        using (var z = new ZLibStream(compressed, CompressionLevel.Optimal, leaveOpen: true))
        {
            z.Write(raw.ToArray());
        }

        var png = new MemoryStream();
        png.Write([0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        void Chunk(string type, byte[] data)
        {
            var header = new byte[4];
            BinaryPrimitives.WriteInt32BigEndian(header, data.Length);
            png.Write(header);
            byte[] body = [.. Encoding.ASCII.GetBytes(type), .. data];
            png.Write(body);
            BinaryPrimitives.WriteUInt32BigEndian(header, Crc32(body));
            png.Write(header);
        }

        var ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr, width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4), height);
        ihdr[8] = 8;                                                                    // bit depth; colour type 0 (gray)
        Chunk("IHDR", ihdr);
        Chunk("IDAT", compressed.ToArray());
        Chunk("IEND", []);
        return png.ToArray();
    }

    internal static uint Crc32(byte[] data)
    {
        uint crc = 0xFFFFFFFF;
        foreach (byte b in data)
        {
            crc ^= b;
            for (int k = 0; k < 8; k++)
            {
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320 : crc >> 1;
            }
        }

        return ~crc;
    }

    // From CliHealthTests.cs.
    // Sets environment variables for the length of an action, then restores them.
    internal static void WithEnvironment(IReadOnlyDictionary<string, string?> values, Action action)
    {
        var old = values.Keys.ToDictionary(k => k, Environment.GetEnvironmentVariable);
        try
        {
            foreach (var (k, v) in values)
            {
                Environment.SetEnvironmentVariable(k, v);
            }

            action();
        }
        finally
        {
            foreach (var (k, v) in old)
            {
                Environment.SetEnvironmentVariable(k, v);
            }
        }
    }

    // From ClusterTrainingTests.cs.
    // `world` ranks of one node, every one carved from `device`.
    internal static ClusterTopology DpTopology(Device device, int world) => DpTopology([.. Enumerable.Repeat(device.ToString(), world)]);

    // Different devices in the node (cpu beside a CUDA, Vulkan or HIP device) are joined by pcie, measured here; ranks on one device by same-device.
    internal static ClusterTopology DpTopology(IReadOnlyList<string> devices) =>
        ClusterTopology.Create([new ClusterNodeSpec("box", null, [.. devices.Select(d => new ClusterDeviceSpec(d, null))])],
            devices.Distinct(StringComparer.OrdinalIgnoreCase).Count() > 1 ? "pcie" : null, null);

    // Equal splits (no speed measured), so a rerun splits alike.
    internal static ClusterOptions DpOptions() => new() { Providers = ClusterBuiltInProviders, DeviceKinds = Idrak.Gpu.BuiltInDevices.All, RebalanceSteps = 0, Timeout = TimeSpan.FromSeconds(300) };

    // Runs `work` on every rank of an in-process cluster and returns each rank's result, failing with every rank's error.
    internal static T[] DpRun<T>(IClusterTopology topology, ClusterOptions options, Func<ClusterRank, T> work)
    {
        var results = new T[topology.WorldSize];
        InProcessCluster.Run(topology, options, rank => results[rank.Rank] = work(rank)).ThrowIfFailed();
        return results;
    }

    internal static float Gap(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).DefaultIfEmpty(0f).Max();

    internal static PretrainingOptions DpPretraining(string tokens, int steps, ICollectives? cluster, ClusterOptions? options) => new()
    {
        Stages = [new PretrainingStage("text") { Sources = [new PretrainingSource(PretrainingSources.Tokens, [tokens])], Steps = steps, LearningRate = 0.2f, Schedule = "constant", WarmupFraction = 0 }],
        MaxLength = 32, BatchTokens = 64, GradientAccumulation = 2, Optimizer = "sgd", WeightDecay = 0f, Momentum = 0f, MaxGradientNorm = 0f, CudaGraphs = false,
        KeepCheckpoints = 0, Seed = 3, Cluster = cluster, ClusterOptions = options,
    };

    // A pipeline stage's own tensors' bytes: its parameters and the weights its modules keep as stored (typed buffers: a
    // float32 product weight a deferred or CPU load keeps [out, in]), each once.
    internal static long StageOwnBytes(Idrak.Training.PipelineStage pipe) =>
        pipe.Parameters.Concat(pipe.Modules.SelectMany(m => Idrak.Layers.ModuleExtensions.Descendants(m)).SelectMany(m => m.Buffers()).Where(b => b.Storage.Typed))
            .Distinct(ReferenceEqualityComparer.Instance).Cast<Tensor>()
            .Sum(t => t.Storage.Typed ? t.Type.ByteCount(t.Size) : (long)t.Size * sizeof(float));

    // A pretraining run's losses and its last checkpoint's weights (concatenated in name order).
    internal static (float[] Losses, float[] Weights) DpPretrain(Device device, PretrainingOptions options, string folder, Action<string>? trace = null, PretrainingCheckpoint? resume = null,
        string? model = null)
    {
        using var loaded = PretrainedModel.Load(model ?? TinyLlama, new PretrainedOptions { Device = device, Families = Idrak.Text.Plugins.BuiltInFamilies.All });
        var result = Pretrainer.Train(loaded, options, folder, resume, trace: trace);
        float[] weights = result.LastCheckpoint is { } last && File.Exists(Path.Combine(last, "model.safetensors"))
            ? [.. ReadTensors(Path.Combine(last, "model.safetensors")).OrderBy(t => t.Key, StringComparer.Ordinal).SelectMany(t => t.Value.Values)]
            : [];
        return ([.. result.Losses], weights);
    }

    // The vision-language tests' checkpoints are read with Idrak.Vision.Plugins' families (the text ones they build on with
    // them) and the Jinja chat template reader, handed over as an app does.
    internal static PretrainedOptions VlmOptions(Device device) => new()
    {
        Device = device, Families = Idrak.Vision.Plugins.BuiltInVisionFamilies.All, ChatTemplateReader = JinjaChatTemplate.Reader,
    };

    /// <summary>
    /// The tiny Gemma 3 vision checkpoint read with the text families alone (an app that hands over Idrak.Text.Plugins'
    /// families only) is refused naming its architecture: no fallback to any family, and a text checkpoint needs no
    /// vision family.
    /// </summary>
    internal static void Gemma3VisionNotRegistered(Device device)
    {
        try
        {
            using var _ = PretrainedModel.Load(TestData("vlm/tiny-gemma3-v5"), new PretrainedOptions { Device = device, Families = Idrak.Text.Plugins.BuiltInFamilies.All });
            Check(false, "a vision checkpoint whose family is not handed over is refused");
        }
        catch (NotSupportedException e)
        {
            Check(e.Message.Contains("'Gemma3ForConditionalGeneration'", StringComparison.Ordinal) && e.Message.Contains("none of the families handed over states that name", StringComparison.Ordinal),
                $"the error names the architecture: {e.Message}");
        }
    }

    // A checkpoint folder copied with its safetensors rewritten as bfloat16 (every tensor rounded to bfloat16, as real
    // checkpoints store them; those asFloat32 picks kept float32), beside its other files; the caller deletes the folder.
    internal static string BFloat16Copy(string folder, Func<string, int, bool>? asFloat32 = null)
    {
        string copy = Path.Combine(Path.GetTempPath(), $"idrak-bf16-{Guid.NewGuid():N}");
        Directory.CreateDirectory(copy);
        foreach (string file in Directory.GetFiles(folder))
        {
            File.Copy(file, Path.Combine(copy, Path.GetFileName(file)));
        }

        foreach (string file in Directory.GetFiles(copy, "*.safetensors"))
        {
            RewriteSafetensors(file, "BF16", Idrak.Abstraction.Types.BF16.Type, asFloat32);
        }

        return copy;
    }

    // From ClusterOverlapTests.cs.
    // Runs `work` on every rank with the network telemetry recorded.
    internal static (T[] Results, MetricsRecorder Metrics) OverlapRun<T>(IClusterTopology topology, ClusterOptions options, Func<ClusterRank, T> work)
    {
        var metrics = new MetricsRecorder(TelemetryLevel.Network);
        T[] results;
        using (Telemetry.Subscribe(metrics))
        {
            results = DpRun(topology, options, work);
        }

        return (results, metrics);
    }

    // From ReinforcementTests.cs.
    internal static (Space Observations, Space Actions) Spaces(IEnvironmentKind kind)
    {
        using var environment = kind.Create(new EnvironmentRequest());
        return (environment.ObservationSpace, environment.ActionSpace);
    }

    internal static string? SameBits(float[] expected, float[] actual, string what)
    {
        if (expected.Length != actual.Length)
        {
            return $"{what}: {actual.Length} values, {expected.Length} expected";
        }

        for (int i = 0; i < expected.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
            {
                return FormattableString.Invariant($"{what}: element {i} is {actual[i]:R}, {expected[i]:R} expected");
            }
        }

        return null;
    }

    // Trains until `done` says so (the run is then cancelled before its next iteration); the iteration it was reached at, or 0.
    internal static (ReinforcementResult Result, int Reached) TrainUntil<TAction>(IEnvironmentKind kind, IPolicy<float[], TAction> policy, ReinforcementOptions options,
        Func<IterationSummary, bool> done)
    {
        using var stop = new CancellationTokenSource();
        int reached = 0;
        var trainer = new ReinforcementTrainer<float[], TAction>(kind, policy, options)
        {
            OnIteration = s =>
            {
                if (reached == 0 && done(s))
                {
                    reached = s.Iteration;
                    stop.Cancel();
                }
            },
        };
        return (trainer.Train(stop.Token), reached);
    }

    // From CliVisionTuningTests.cs.
    // The fixture's three records as LlamaFactory writes them (train.json): a JSON array of ShareGPT records.
    internal static string WriteShareGpt(string folder, string family, string name, int records = 3)
    {
        var tuning = JsonNode.Parse(File.ReadAllText(TuningData($"{family}/tuning.json")))!;
        var array = new JsonArray();
        foreach (var record in tuning["records"]!.AsArray().Take(records))
        {
            var sharegpt = record!["sharegpt"]?.DeepClone() ?? ShareGptOf(record);
            array.Add(sharegpt);
        }

        string path = Path.Combine(folder, name);
        File.WriteAllText(path, array.ToJsonString());
        return path;
    }

    // A record's messages in ShareGPT (for a model whose fixture keeps none): <image> where each image part is.
    internal static JsonNode ShareGptOf(JsonNode record)
    {
        var conversations = new JsonArray();
        string? system = null;
        foreach (var m in record["messages"]!.AsArray())
        {
            string role = (string)m!["role"]!;
            string text = m["content"] is JsonValue v ? (string)v! : string.Concat(m["content"]!.AsArray().Select(p => (string?)p!["type"] == "image" ? "<image>" : (string?)p!["text"]));
            if (role == "system")
            {
                system = text;
                continue;
            }

            conversations.Add(new JsonObject { ["from"] = role == "user" ? "human" : "gpt", ["value"] = text });
        }

        var json = new JsonObject { ["conversations"] = conversations, ["images"] = record["images"]!.DeepClone() };
        if (system is not null)
        {
            json["system"] = system;
        }

        return json;
    }

    // The images the records name, in a folder and in a zip.
    internal static (string Folder, string Zip) WriteTuningImages(string folder)
    {
        string images = Path.Combine(folder, "images");
        Directory.CreateDirectory(images);
        foreach (string name in new[] { "image.png", "image-palette.png" })
        {
            File.Copy(TestData($"vlm/{name}"), Path.Combine(images, name));
        }

        string zip = Path.Combine(folder, "images.zip");
        ZipFile.CreateFromDirectory(images, zip);
        return (images, zip);
    }

    // From FontTests.cs.
    internal static string FontData(string name) => TestData($"fonts/{name}");

    internal static IFontFace SubsetFace() => new OpenTypeFormat().Read(File.ReadAllBytes(FontData("dejavu-sans-subset.ttf")), "dejavu-sans-subset").Single();

    // From GenericVisionComponentTests.cs.
    // A line of dark marks on a light page: a full stroke for a, the upper half for b, the lower half for c, a gap between.
    internal static ImageData LineImage(string text, int height = 12)
    {
        int width = 2 + text.Length * 5;
        var pixels = new float[width * height];
        Array.Fill(pixels, 0.95f);
        for (int i = 0; i < text.Length; i++)
        {
            int x = 2 + i * 5;
            var (top, bottom) = text[i] switch { 'a' => (1, height - 1), 'b' => (1, height / 2), 'c' => (height / 2, height - 1), _ => (0, 0) };
            for (int y = top; y < bottom; y++)
            {
                pixels[y * width + x] = pixels[y * width + x + 1] = pixels[y * width + x + 2] = 0.1f;
            }
        }

        return new ImageData(pixels, 1, height, width);
    }
}
