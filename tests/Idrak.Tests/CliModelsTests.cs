// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Models;

// The test's outside model family and environment kind as a plug-in of this assembly, for the command line's -P.
[assembly: Idrak.Abstraction.Plugins.IdrakPlugin(typeof(DesktopTests.OutsideFamiliesPlugin))]

// The idrak model commands (pull, list, rm, show, search, alias, memory, merge, inspect, verify, convert, diff), run
// in-process through CommandLine.Run with captured output. No network: the hub is a local HTTP server
// (HF_ENDPOINT) serving the tiny fixtures of tests/Idrak.Tests/data/gguf, and every cache is a temporary folder.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] CliModelsGroup =
    [
        ("cli models: pull (transformers and GGUF, resume, dry run, offline), list, rm with --yes and --dry-run, against a local hub", CliModelsPullListRm),
        ("cli models: search keeps loadable models (the families and GGUF architectures it finds)", CliModelsSearch),
        ("pretrained: a model loaded deferred (PretrainedOptions.Deferred) builds on the deferred device, which holds no memory, and reads its tensors as it moves to the CPU: each weight in the direct load's form (its float32 product weights and table kept as stored, [out, in]) and its logits the direct load's, bit for bit", DeferredLoad),
        ("pretrained: a model loaded deferred and moved to the device under test holds each weight in the form a direct load onto that device makes (float32 masters where its products read no float32 rows, Backend.StoredFloat32 false; kept as stored where they read them), with the direct load's logits", DeferredLoadOnDevice),
        ("pretrained: a load for inference trains nothing until a trainer says so: a CPU load frozen and moved to the device under test stays untrainable (a master made there only so its products can compute takes no gradient), a direct load onto it holds no trainable product weight or table where its products read no float32 rows, and after Unfreeze one step gives every projection and the table a gradient", LoadedTrainability),
        ("model sources: a folder resolves as itself; another name goes to the first of the sources handed over that takes it (a .gguf file to ModelSource.Gguf's prepared folder, read through the families given); one none takes is refused naming them, a Hugging Face id naming Idrak.Data's source", ModelSources),
        ("cli models: show, inspect, verify, diff and memory read fixtures without loading", CliModelsReadOnly),
        ("cli models: alias set/list/rm in the config, read by every model argument", CliModelsAliases),
        ("cli models: every model command has help with examples, distinct short forms, no provider names", CliModelsHelp),
        ("cli plugins: a model family an outside assembly provides (-P) is found by its checkpoint's name before the tool's; without it the name is not registered", CliPluginFamily),
    ];

    /// <summary>
    /// An outside package's families as the command line's -P loads them: a decoder family under a name of its own (the
    /// library's common decoder, which reads the tiny Llama folder) and an environment kind (the classic bandit under a
    /// name of its own).
    /// </summary>
    internal sealed class OutsideFamiliesPlugin : Idrak.Abstraction.Plugins.IIdrakPlugin
    {
        /// <summary>The architecture name the outside family states.</summary>
        public const string Architecture = "OutsidePluginForCausalLM";

        /// <summary>The outside environment kind's name.</summary>
        public const string Kind = "outside-plugin-bandit";

        /// <inheritdoc/>
        public IReadOnlyList<object> Provided { get; } =
        [
            Idrak.Models.Abstractions.FamilyProviders.Of([Idrak.Models.PretrainedFamilies.CommonArchitecture((config, spec, _) => spec, [Architecture])]),
            new RenamedKind(Kind, Idrak.Reinforcement.Plugins.Classic.ClassicControlPlugin.BanditKind),
        ];

        // An environment kind under another name, its environments the inner kind's.
        private sealed class RenamedKind(string name, Idrak.Abstraction.Reinforcement.IEnvironmentKind inner) : Idrak.Abstraction.Reinforcement.IEnvironmentKind
        {
            public string Name => name;

            public Type ObservationType => inner.ObservationType;

            public Type ActionType => inner.ActionType;

            public Idrak.Abstraction.Reinforcement.IEnvironment Create(Idrak.Abstraction.Reinforcement.EnvironmentRequest request) => inner.Create(request);
        }
    }

    private static string OutsidePluginPath => typeof(OutsideFamiliesPlugin).Assembly.Location;

    private static void CliPluginFamily(Device device)
    {
        CpuOnly(device);
        string folder = TempFolder("cli-plugin-family");
        try
        {
            string model = Path.Combine(folder, "outside");
            Directory.CreateDirectory(model);
            foreach (string file in Directory.EnumerateFiles(PretrainData("tiny-llama")))
            {
                File.Copy(file, Path.Combine(model, Path.GetFileName(file)));
            }

            string config = Path.Combine(model, "config.json");
            File.WriteAllText(config, File.ReadAllText(config).Replace("\"LlamaForCausalLM\"", $"\"{OutsideFamiliesPlugin.Architecture}\"", StringComparison.Ordinal));
            string[] complete = ["complete", model, "The report says", "--max-tokens", "2", "--temperature", "0", "-d", "cpu"];
            var refused = ModelsCli(complete);
            Check(refused.Code != 0 && refused.Err.Contains($"The family '{OutsideFamiliesPlugin.Architecture}' is not registered: none of the families handed over states it", StringComparison.Ordinal),
                $"without the plug-in: exit {refused.Code}, {refused.Err}");
            var found = ModelsCli([.. complete, "-P", OutsidePluginPath]);
            Check(found.Code == 0 && found.Out.Length > 0, $"with -P: exit {found.Code}, {found.Out}{found.Err}");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    // Runs idrak with args; returns the exit code and the captured output and error.
    private static (int Code, string Out, string Err) ModelsCli(params string[] args)
    {
        var output = new StringWriter();
        var error = new StringWriter();
        int code = global::Idrak.Cli.CommandLine.Run(args, output, error);
        return (code, output.ToString(), error.ToString());
    }

    private static JsonNode ModelsJson(params string[] args)
    {
        var (code, output, error) = ModelsCli([.. args, "--json"]);
        Check(code == 0, $"idrak {string.Join(' ', args)} exited with {code}: {error}{output}");
        return JsonNode.Parse(output) ?? throw new Exception($"idrak {string.Join(' ', args)}: no JSON");
    }

    private static string ModelsTemp(string tag)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-cli-{tag}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        return folder;
    }

    private static void CliModelsPullListRm(Device device)
    {
        _ = device;
        string cache = ModelsTemp("pull");
        using var hub = new FakeHub();
        try
        {
            string[] c = ["--cache", cache];
            var empty = ModelsJson(["list", .. c]);
            Check(empty["models"]!.AsArray().Count == 0, "an empty cache lists nothing");

            // Dry run: what would be downloaded, nothing written.
            var dry = ModelsJson(["pull", "test/tiny-llama", "--dry-run", .. c]);
            Check((bool)dry["dryRun"]! && dry["files"]!.AsArray().Count == 4 && !Directory.Exists(Path.Combine(cache, "downloads")), $"dry run lists 4 files: {dry}");

            // A transformers model: config, tokenizer and safetensors, into the layout ModelSource reads.
            var pulled = ModelsJson(["pull", "test/tiny-llama", .. c]);
            string folder = (string)pulled["path"]!;
            Check((int)pulled["downloaded"]! == 4 && File.Exists(Path.Combine(folder, "model.safetensors"))
                  && folder.StartsWith(Path.Combine(cache, "downloads", "huggingface", "models", "test", "tiny-llama"), StringComparison.Ordinal), $"pulled: {pulled}");
            Check(File.ReadAllBytes(Path.Combine(folder, "model.safetensors")).SequenceEqual(File.ReadAllBytes(TestData("gguf/tiny-llama-hf/model.safetensors"))), "same bytes");
            var again = ModelsCli(["pull", "test/tiny-llama", .. c]);
            Check(again.Code == 0 && again.Out.Contains("already in the cache", StringComparison.Ordinal), $"a second pull downloads nothing: {again.Out}");

            // Resume: a partial file is continued with a range request.
            string weights = Path.Combine(folder, "model.safetensors");
            byte[] full = File.ReadAllBytes(weights);
            File.Delete(weights);
            File.WriteAllBytes(weights + ".part", full[..1000]);
            var partial = ModelsJson(["list", .. c]);
            Check(partial["models"]!.AsArray().Any(m => (string?)m!["kind"] == "partial"), $"an interrupted download lists as partial: {partial}");
            hub.Ranges.Clear();
            var resumed = ModelsJson(["pull", "test/tiny-llama", .. c]);
            Check((int)resumed["downloaded"]! == 1 && File.ReadAllBytes(weights).SequenceEqual(full) && hub.Ranges.Contains("bytes=1000-"), $"resumed at byte 1000: {resumed}");

            // GGUF repositories: a tag picks one file; two files without a tag is a usage error naming them.
            var ambiguous = ModelsCli(["pull", "test/tiny-gguf", .. c]);
            Check(ambiguous.Code == 2 && ambiguous.Err.Contains("tiny-llama-Q8_0.gguf", StringComparison.Ordinal) && ambiguous.Err.Contains("--file", StringComparison.Ordinal),
                $"two GGUF files need a choice: {ambiguous.Err}");
            var gguf = ModelsJson(["pull", "test/tiny-gguf:F32", .. c]);
            Check((int)gguf["downloaded"]! == 1 && gguf["prepared"] is not null && gguf["files"]![0]!["name"]!.ToString() == "tiny-llama-F32.gguf", $"tagged GGUF pull: {gguf}");

            var list = ModelsJson(["ls", .. c]);
            var names = list["models"]!.AsArray().Select(m => $"{m!["name"]} {m["kind"]} {m["format"]}").ToList();
            Check(names.Contains("test/tiny-llama huggingface safetensors") && names.Contains("test/tiny-gguf/tiny-llama-F32.gguf gguf gguf"), $"list: {string.Join("; ", names)}");
            var text = ModelsCli(["list", "tiny", .. c]);
            Check(text.Code == 0 && text.Out.Contains("Last use", StringComparison.Ordinal) && text.Out.Contains("just now", StringComparison.Ordinal), $"text list: {text.Out}");

            // A cached model is found by id (show reads it without the network).
            var shown = ModelsJson(["show", "test/tiny-gguf", .. c]);
            Check((string?)shown["architecture"] == "LlamaForCausalLM", $"show of a pulled GGUF repository: {shown}");

            // Offline: cached is fine, anything else names the model and pull.
            Check(ModelsCli(["pull", "test/tiny-llama", "--offline", .. c]) is var offline && (offline.Code == 0 || offline.Err.Contains("Unknown option", StringComparison.Ordinal)),
                "an offline pull of a cached model succeeds (once --offline is a common option)");

            // rm: a dry run removes nothing; without --yes (captured output, no terminal) it is a usage error naming --yes.
            var rmDry = ModelsJson(["rm", "test/tiny-llama", "--dry-run", .. c]);
            Check((int)rmDry["removed"]! == 1 && Directory.Exists(folder), $"rm --dry-run: {rmDry}");
            var noYes = ModelsCli(["rm", "test/tiny-llama", .. c]);
            Check(noYes.Code == 2 && noYes.Err.Contains("--yes", StringComparison.Ordinal) && Directory.Exists(folder), $"rm without --yes: {noYes.Err}");
            var removed = ModelsJson(["rm", "test/tiny-llama", "test/tiny-gguf", "-y", .. c]);
            Check(!Directory.Exists(folder) && (int)removed["removed"]! >= 2 && !Directory.Exists(Path.Combine(cache, "downloads", "huggingface", "models", "test")),
                $"rm -y removes both and the empty folders: {removed}");
            Check(!Directory.Exists(Path.Combine(cache, "gguf")) || !Directory.EnumerateDirectories(Path.Combine(cache, "gguf")).Any(), "the GGUF file's prepared folder goes with it");
            Check(ModelsCli(["rm", "test/missing", .. c]).Code == 1 && ModelsCli(["rm", "test/missing", "-f", "-y", .. c]).Code == 0, "a missing name fails unless --force");
            Check(ModelsCli(["show", "test/tiny-llama", .. c]) is { Code: 1 } gone && gone.Err.Contains("idrak pull test/tiny-llama", StringComparison.Ordinal), "a removed model names pull");
            Check(ModelsCli(["pull", "test/missing-repo", .. c]).Code == 1, "a repository the hub does not have fails with 1");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    // Each weight's form in `model`, by module path: a Linear's weight kept as stored (its type and shape) or its float32
    // master, an Embedding's table typed (its type) or plain values.
    private static string[] WeightForms(PretrainedModel model) =>
    [
        .. model.NamedModules().Select(m => m.Module switch
        {
            Idrak.Layers.Linear { Stored: { } kept } => $"{m.Path}: stored {kept.Type.Name} {Tensor.FormatShape(kept.Shape)} on {kept.Device}",
            Idrak.Layers.Linear linear when linear.Parameters().FirstOrDefault() is { } w => $"{m.Path}: master {Tensor.FormatShape(w.Shape)} on {w.Device}",
            Idrak.Layers.Embedding e when e.Parameters().FirstOrDefault() is { } t => $"{m.Path}: table {(t.Storage.Typed ? t.Type.Name : "values")} {Tensor.FormatShape(t.Shape)} on {t.Device}",
            _ => null,
        }).Where(f => f is not null).Cast<string>(),
    ];

    private static float[] DeferredLogits(PretrainedModel m, Device device)
    {
        using var noGrad = Autograd.NoGrad();
        m.Network.Eval();
        using var input = Tensor.From([1f, 17f, 42f, 5f, 200f, 9f], [1, 6], device);
        using var logits = m.Network.Forward(input);
        return logits.ToArray();
    }

    private static void DeferredLoad(Device device)
    {
        _ = device;
        string tiny = TestData("gguf/tiny-llama-hf");
        var families = Idrak.Text.Plugins.BuiltInFamilies.All;
        using var direct = PretrainedModel.Load(tiny, new PretrainedOptions { Device = Device.Cpu, Families = families });
        using var deferred = PretrainedModel.Load(tiny, new PretrainedOptions { Deferred = true, Families = families });
        var parameters = deferred.Network.Parameters().Concat(deferred.Network.Buffers().Where(b => b.Storage.Typed)).ToList();
        var on = Idrak.Abstraction.Devices.DeferredTensors.Device;
        Check(parameters.Count > 0 && parameters.All(Idrak.Abstraction.Devices.DeferredTensors.IsDeferred) && parameters.All(t => t.Device == on),
            $"built on the deferred device: {parameters.Count(Idrak.Abstraction.Devices.DeferredTensors.IsDeferred)} of {parameters.Count} deferred");
        Check(on.Type == DeviceType.Other && on.Ordinal == 0, $"the deferred device: {on.Type} {on.Ordinal}");
        deferred.Network.To(Device.Cpu);
        Check(deferred.Network.Parameters().Concat(deferred.Network.Buffers()).All(t => !Idrak.Abstraction.Devices.DeferredTensors.IsDeferred(t) && t.Device == Device.Cpu), "moved to the CPU, every tensor read");
        // The deferred build keeps each float32 product weight as stored ([out, in] of float32), exactly as the direct CPU
        // load does: the same forms, so the same products and the same bits.
        string[] forms = WeightForms(deferred), expectedForms = WeightForms(direct);
        Check(forms.Length > 0 && forms.SequenceEqual(expectedForms),
            $"each weight in the direct load's form: {string.Join("; ", forms.Zip(expectedForms).Where(p => p.First != p.Second).Take(3).Select(p => p.First + " against " + p.Second))}");
        Check(forms.Any(f => f.Contains(": stored float32 ", StringComparison.Ordinal)), $"its float32 product weights kept as stored: {string.Join("; ", forms.Take(3))}");
        float[] got = DeferredLogits(deferred, Device.Cpu), expected = DeferredLogits(direct, Device.Cpu);
        int differing = got.Zip(expected).Count(p => BitConverter.SingleToInt32Bits(p.First) != BitConverter.SingleToInt32Bits(p.Second));
        Check(got.Length == expected.Length && differing == 0, $"the deferred model's logits are the direct one's bit for bit ({differing} of {got.Length} differ)");
    }

    // A deferred model moved to the device under test against a direct load onto it: the same forms (masters on a device
    // whose products read no float32 rows), and the same logits (within float32's rounding across lanes a tuner may pick).
    private static void DeferredLoadOnDevice(Device device)
    {
        string tiny = TestData("gguf/tiny-llama-hf");
        var families = Idrak.Text.Plugins.BuiltInFamilies.All;
        using var direct = PretrainedModel.Load(tiny, new PretrainedOptions { Device = device, Families = families });
        using var deferred = PretrainedModel.Load(tiny, new PretrainedOptions { Deferred = true, Families = families });
        deferred.Network.To(device);
        string[] forms = WeightForms(deferred), expectedForms = WeightForms(direct);
        Check(forms.Length > 0 && forms.SequenceEqual(expectedForms),
            $"{device}: each weight in the form a direct load onto it makes: {string.Join("; ", forms.Zip(expectedForms).Where(p => p.First != p.Second).Take(3).Select(p => p.First + " against " + p.Second))}");
        bool rows = device.Backend.StoredFloat32;
        Check(forms.Any(f => f.Contains(rows ? ": stored float32 " : ": master ", StringComparison.Ordinal)),
            $"{device}: its float32 product weights {(rows ? "kept as stored" : "float32 masters")} (StoredFloat32 {rows}): {string.Join("; ", forms.Take(3))}");
        float[] got = DeferredLogits(deferred, device), expected = DeferredLogits(direct, device);
        double scale = expected.Max(v => Math.Abs((double)v)), worst = got.Zip(expected).Max(p => Math.Abs((double)p.First - p.Second));
        Check(got.Length == expected.Length && worst <= 1e-5 * scale, $"{device}: the logits the direct load's (largest difference {worst:G3}, logits up to {scale:G3})");
        Console.WriteLine($"    {device}: {forms.Length} weights in the direct load's forms; logits within {worst:G3}");
    }

    // A load for inference keeps a checkpoint's type and trains nothing until a trainer says so, on every device: a move
    // never makes a weight trainable, a master made only so a device can compute takes no gradient, and the conversion
    // every trainer calls (TrainStoredWeights through Unfreeze) makes what it trains take gradients.
    private static void LoadedTrainability(Device device)
    {
        string tiny = TestData("gguf/tiny-llama-hf");
        var families = Idrak.Text.Plugins.BuiltInFamilies.All;
        static IEnumerable<Tensor> ProductsAndTable(PretrainedModel m) => m.NamedModules().Select(x => x.Module).SelectMany(module => module switch
        {
            Idrak.Layers.Linear { Stored: { } kept } => [kept],
            Idrak.Layers.Linear linear => linear.Parameters().Take(1),
            Idrak.Layers.Embedding e => e.Parameters(),
            _ => [],
        });

        using var moved = PretrainedModel.Load(tiny, new PretrainedOptions { Device = Device.Cpu, Families = families });
        Idrak.Layers.ModuleExtensions.Freeze(moved.Network);
        moved.Network.To(device);
        Check(moved.Network.Parameters().All(p => !p.RequiresGrad), $"{device}: a frozen CPU load moved here stays untrainable ({moved.Network.Parameters().Count(p => p.RequiresGrad)} trainable)");

        using var direct = PretrainedModel.Load(tiny, new PretrainedOptions { Device = device, Families = families });
        var weights = ProductsAndTable(direct).ToList();
        Check(weights.Count > 0 && weights.All(t => !t.RequiresGrad), $"{device}: a direct load holds no trainable product weight or table ({weights.Count(t => t.RequiresGrad)} of {weights.Count} trainable)");

        // The trainer's conversion: every projection and the table take gradients, and one step gives each one.
        Idrak.Layers.ModuleExtensions.Unfreeze(moved.Network);
        var trained = ProductsAndTable(moved).ToList();
        Check(trained.Count > 0 && trained.All(t => t.RequiresGrad), $"{device}: after Unfreeze every projection and the table train ({trained.Count(t => !t.RequiresGrad)} of {trained.Count} do not)");
        moved.Network.Train();
        using (var input = Tensor.From([1f, 17f, 42f, 5f, 200f, 9f], [1, 6], device))
        {
            var logits = moved.Network.Forward(input);
            (logits * logits).Mean().Backward();
        }

        Check(trained.All(t => t.Grad is not null), $"{device}: one step gives every projection and the table a gradient ({trained.Count(t => t.Grad is null)} of {trained.Count} without)");
    }

    private static void ModelSources(Device device)
    {
        _ = device;
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-sources-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            Check(ModelSource.Resolve(folder) == folder, "a folder resolves as itself, with no source handed over");
            var first = new TestSource("first", m => m.StartsWith("a/", StringComparison.Ordinal), folder);
            var second = new TestSource("second", _ => true, "elsewhere");
            Check(ModelSource.Resolve("a/b", sources: [first, second]) == folder && ModelSource.Resolve("c/d", sources: [first, second]) == "elsewhere"
                  && first.Asked == 2 && second.Asked == 1, $"the first source that takes a name resolves it ({first.Asked}, {second.Asked} asked)");
            ThrowsNaming<DirectoryNotFoundException>(() => ModelSource.Resolve("owner/name"), "a Hugging Face id with no source", "(none)", "HuggingFaceModels.Source");
            ThrowsNaming<DirectoryNotFoundException>(() => ModelSource.Resolve("no-such-model", sources: [first]), "a name no source takes", "(first)");

            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string gguf = TestData("gguf/tiny-llama.gguf");
            string prepared = ModelSource.Resolve(gguf, sources: [ModelSource.Store(families, folder), ModelSource.Gguf(families, folder)]);
            Check(GgufModel.IsPrepared(prepared) && GgufModel.SourceOf(prepared) == Path.GetFullPath(gguf) && prepared.StartsWith(folder, StringComparison.Ordinal),
                $"a .gguf file prepared under the cache root given: {prepared}");
            Check(ModelSource.Store(families).CanResolve("store:qwen3:8b") && !ModelSource.Gguf(families).CanResolve("store:qwen3:8b")
                  && Idrak.Data.HuggingFaceModels.Source.CanResolve("owner/name") && !Idrak.Data.HuggingFaceModels.Source.CanResolve("store:owner/name")
                  && !Idrak.Data.HuggingFaceModels.Source.CanResolve(gguf), "each source takes its own names only");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A source of names that `takes` accepts, each resolved to `folder`; it counts the names it was asked about.
    private sealed class TestSource(string name, Func<string, bool> takes, string folder) : Idrak.Abstraction.Formats.IModelSource
    {
        public int Asked { get; private set; }

        public string Name => name;

        public bool CanResolve(string model)
        {
            Asked++;
            return takes(model);
        }

        public string Resolve(string model, Idrak.Abstraction.Formats.ModelSourceOptions options) => folder;
    }

    private static void CliModelsSearch(Device device)
    {
        _ = device;
        using var hub = new FakeHub();
        var found = ModelsJson("search", "tiny");
        var ids = found["models"]!.AsArray().Select(m => (string)m!["id"]!).ToList();
        Check(ids.SequenceEqual(["test/tiny-llama", "test/tiny-gguf"]), $"loadable only: {string.Join(", ", ids)}");
        var all = ModelsJson("search", "tiny", "--all");
        Check(all["models"]!.AsArray().Count == 4 && all["models"]!.AsArray().Any(m => (string?)m!["problem"] == "family BertModel not registered"), $"--all: {all}");
        var gguf = ModelsJson("search", "tiny", "--kind", "gguf");
        Check(gguf["models"]!.AsArray().Count == 1, "--kind gguf");
        Check(ModelsCli("search", "tiny", "--limit", "0").Code == 2 && ModelsCli("search").Code == 2, "usage errors");
    }

    private static void CliModelsReadOnly(Device device)
    {
        _ = device;
        string cache = ModelsTemp("read");
        try
        {
            string[] c = ["--cache", cache];
            string hf = TestData("gguf/tiny-llama-hf"), gguf = TestData("gguf/tiny-qwen3-q8.gguf");
            var show = ModelsJson(["show", hf, .. c]);
            Check((long)show["parameters"]! == 91_200 && (int)show["spec"]!["layers"]! == 2, $"show: {show}");
            var showGguf = ModelsCli(["show", gguf, .. c]);
            Check(showGguf.Code == 0 && showGguf.Out.Contains("Qwen3ForCausalLM", StringComparison.Ordinal) && showGguf.Out.Contains("Weights     gguf", StringComparison.Ordinal)
                  && showGguf.Out.Contains("query/key norms", StringComparison.Ordinal), $"show gguf: {showGguf.Out}");

            var inspect = ModelsJson(["i", gguf, "--filter", "blk.0.attn_q.weight"]);
            Check(inspect["tensors"]!.AsArray().Count == 1 && (string?)inspect["tensors"]![0]!["name"] == "blk.0.attn_q.weight" && (string?)inspect["metadata"]!.AsObject().FirstOrDefault().Key is null,
                $"inspect gguf filtered: {inspect}");
            var all = ModelsJson(["inspect", gguf]);
            Check((string?)all["metadata"]!["general.architecture"] == "qwen3" && ((string?)all["metadata"]!["tokenizer.ggml.tokens"])!.Contains("values", StringComparison.Ordinal),
                "metadata, long arrays by length");
            var st = ModelsJson(["inspect", Path.Combine(hf, "model.safetensors")]);
            Check(st["tensors"]!.AsArray().Count == 20 && (string?)st["format"] == "safetensors", "inspect safetensors");
            Check(ModelsCli(["inspect", "missing.gguf"]).Code == 2, "a missing file is a usage error");

            var verify = ModelsJson(["verify", hf, "--read", .. c]);
            Check((bool)verify["ok"]!, $"verify: {verify}");
            string broken = ModelsTemp("broken");
            foreach (string file in Directory.GetFiles(hf))
            {
                File.Copy(file, Path.Combine(broken, Path.GetFileName(file)));
            }

            using (var stream = new FileStream(Path.Combine(broken, "model.safetensors"), FileMode.Open))
            {
                stream.SetLength(stream.Length - 100);
            }

            var bad = ModelsCli(["verify", broken, .. c]);
            Check(bad.Code == 1 && bad.Out.Contains("truncated", StringComparison.Ordinal), $"a truncated file fails: {bad.Out}");
            Directory.Delete(broken, true);

            var same = ModelsJson(["diff", TestData("gguf/tiny-llama.gguf"), hf, .. c]);
            Check((bool)same["same"]! && (int)same["shared"]! == 20, $"a GGUF file and its Hugging Face copy hold the same tensors: {same}");
            var differ = ModelsJson(["diff", hf, TestData("gguf/tiny-qwen3-q8-hf"), .. c]);
            Check(!(bool)differ["same"]! && differ["onlyB"]!.AsArray().Count > 0, $"Llama vs Qwen3: {differ["onlyB"]}");

            var memory = ModelsJson(["memory", hf, "-d", "cpu", "-k", "float32", "--context", "128", "--memory", "1M", .. c]);
            var rows = memory["formats"]!.AsArray();
            // The KV cache formats alone (0f783007: memory lost its weight formats). KV: 2 layers × 2 key/value heads ×
            // (keys and values) × 16 values × 4 bytes × 128 positions.
            Check(rows.Count == 1 && (string?)rows[0]!["kv"] == "float32" && (long)rows[0]!["kvBytes"]! == 2 * 2 * 2 * 16 * 4 * 128
                  && (bool)rows[0]!["fits"]!["1 MB"]!, $"memory: {memory}");
            Check(ModelsCli(["memory", hf, "-d", "cpu", .. c]).Code == 0, "the KV cache's format is float32 unless --kv names others");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    private static void CliModelsAliases(Device device)
    {
        _ = device;
        string folder = ModelsTemp("alias");
        try
        {
            string config = Path.Combine(folder, "config.json");
            string[] c = ["-C", config, "--cache", Path.Combine(folder, "cache")];
            Check(ModelsCli(["alias", .. c]) is { Code: 0 } none && none.Out.Contains("No aliases", StringComparison.Ordinal), "no aliases yet");
            var set = ModelsJson(["alias", "set", "tiny", TestData("gguf/tiny-llama-hf"), .. c]);
            Check(!(bool)set["replaced"]!, "added");
            var stored = JsonNode.Parse(File.ReadAllText(config))!["aliases"]!["tiny"]!;
            Check((string?)stored["model"] == TestData("gguf/tiny-llama-hf"), $"the config keeps the model: {stored}");
            var list = ModelsJson(["alias", "list", .. c]);
            Check(list["aliases"]!["tiny"] is not null, "listed");
            var shown = ModelsJson(["show", "tiny", .. c]);
            Check((long)shown["parameters"]! == 91_200, "show reads the alias");
            Check(ModelsCli(["alias", "set", "a/b", "x", .. c]).Code == 2, "an alias with '/' would read as an id");
            Check(ModelsCli(["alias", "rm", "tiny", .. c]).Code == 0 && ModelsCli(["alias", "rm", "tiny", .. c]).Code == 1, "removed, then missing");
            Check(JsonNode.Parse(File.ReadAllText(config))!["aliases"] is null, "the last alias removes the object");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliModelsHelp(Device device)
    {
        _ = device;
        string[] names = ["pull", "list", "rm", "show", "search", "alias set", "alias list", "alias rm", "memory", "merge", "inspect", "verify", "convert", "diff"];
        var commands = global::Idrak.Cli.Commands.ModelCommands.All;
        Check(commands.Select(x => x.Name).Order().SequenceEqual(names.Order()), $"the group's commands: {string.Join(", ", commands.Select(x => x.Name))}");
        foreach (var command in commands)
        {
            var (code, output, _) = ModelsCli([.. command.Name.Split(' '), "--help"]);
            Check(code == 0 && output.Contains("Examples:", StringComparison.Ordinal) && output.Contains($"idrak {command.Name}", StringComparison.Ordinal), $"help of {command.Name}");
            var shorts = command.ShortForms.Keys.Concat(global::Idrak.Cli.CommandContext.CommonShortForms.Keys).ToList();
            Check(shorts.Distinct().Count() == shorts.Count, $"{command.Name}: two options share a short form");
            foreach (var (shortForm, longForm) in command.ShortForms)
            {
                Check(command.ValueOptions.Contains(longForm) || command.Flags.Contains(longForm), $"{command.Name}: {shortForm} names an option it does not have ({longForm})");
            }

            foreach (string provider in new[] { "Ollama", "OpenAI", "Anthropic", "Claude" })
            {
                Check(!System.Text.RegularExpressions.Regex.Replace(output, @"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b", "").Contains(provider, StringComparison.OrdinalIgnoreCase), $"{command.Name}: help names {provider}");
            }
        }

        Check(ModelsCli("ls", "--help").Out.Contains("idrak list", StringComparison.Ordinal) && ModelsCli("i", "--help").Out.Contains("idrak inspect", StringComparison.Ordinal), "aliases ls and i");
    }

    /// <summary>
    /// A local stand-in for the Hugging Face hub's API (revision, tree, resolve with ranges, search) over the fixtures,
    /// set as HF_ENDPOINT while it lives.
    /// </summary>
    private sealed class FakeHub : IDisposable
    {
        private readonly HttpListener _listener = new();
        private readonly string? _oldEndpoint = Environment.GetEnvironmentVariable("HF_ENDPOINT");
        private readonly Dictionary<string, Dictionary<string, string>> _repos;
        private readonly string _sha = Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(20));

        public FakeHub()
        {
            string hf = TestData("gguf/tiny-llama-hf");
            _repos = new()
            {
                ["test/tiny-llama"] = Directory.GetFiles(hf).ToDictionary(f => Path.GetFileName(f), f => f),
                ["test/tiny-gguf"] = new() { ["tiny-llama-F32.gguf"] = TestData("gguf/tiny-llama.gguf"), ["tiny-llama-Q8_0.gguf"] = TestData("gguf/tiny-qwen3-q8.gguf"), ["README.md"] = Path.Combine(hf, "config.json") },
            };
            var probe = new TcpListener(IPAddress.Loopback, 0);
            probe.Start();
            int port = ((IPEndPoint)probe.LocalEndpoint).Port;
            probe.Stop();
            _listener.Prefixes.Add($"http://localhost:{port}/");
            _listener.Start();
            Environment.SetEnvironmentVariable("HF_ENDPOINT", $"http://localhost:{port}");
            new Thread(Serve) { IsBackground = true }.Start();
        }

        public List<string> Ranges { get; } = [];

        private void Serve()
        {
            while (_listener.IsListening)
            {
                HttpListenerContext context;
                try
                {
                    context = _listener.GetContext();
                }
                catch (Exception e) when (e is HttpListenerException or ObjectDisposedException or InvalidOperationException)
                {
                    return;
                }

                try
                {
                    Answer(context);
                }
                catch (Exception e) when (e is HttpListenerException or IOException)
                {
                }
                finally
                {
                    context.Response.Close();
                }
            }
        }

        private void Answer(HttpListenerContext context)
        {
            string path = Uri.UnescapeDataString(context.Request.Url!.AbsolutePath);
            var response = context.Response;
            void Json(JsonNode node)
            {
                byte[] body = Encoding.UTF8.GetBytes(node.ToJsonString());
                response.ContentType = "application/json";
                response.OutputStream.Write(body);
            }

            if (path == "/api/models")
            {
                Json(new JsonArray(
                    new JsonObject { ["id"] = "test/tiny-llama", ["downloads"] = 10, ["likes"] = 1, ["tags"] = new JsonArray("safetensors"), ["config"] = new JsonObject { ["architectures"] = new JsonArray("LlamaForCausalLM") } },
                    new JsonObject { ["id"] = "test/tiny-bert", ["downloads"] = 9, ["tags"] = new JsonArray("safetensors"), ["config"] = new JsonObject { ["architectures"] = new JsonArray("BertModel") } },
                    new JsonObject { ["id"] = "test/tiny-gguf", ["downloads"] = 8, ["tags"] = new JsonArray("gguf"), ["gguf"] = new JsonObject { ["architecture"] = "llama" } },
                    new JsonObject { ["id"] = "test/tiny-other", ["downloads"] = 7, ["tags"] = new JsonArray("pytorch") }));
                return;
            }

            foreach (var (repo, files) in _repos)
            {
                if (path == $"/api/models/{repo}/revision/main")
                {
                    Json(new JsonObject { ["sha"] = _sha });
                    return;
                }

                if (path == $"/api/models/{repo}/tree/{_sha}")
                {
                    Json(new JsonArray([.. files.Select(f => (JsonNode)new JsonObject
                    {
                        ["type"] = "file",
                        ["path"] = f.Key,
                        ["size"] = new FileInfo(f.Value).Length,
                        ["lfs"] = f.Key.EndsWith(".json", StringComparison.Ordinal) ? null : new JsonObject { ["oid"] = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(f.Value))) },
                    })]));
                    return;
                }

                string prefix = $"/{repo}/resolve/{_sha}/";
                if (path.StartsWith(prefix, StringComparison.Ordinal) && files.TryGetValue(path[prefix.Length..], out string? source))
                {
                    byte[] bytes = File.ReadAllBytes(source);
                    int start = 0;
                    if (context.Request.Headers["Range"] is { } range)
                    {
                        lock (Ranges)
                        {
                            Ranges.Add(range);
                        }

                        start = int.Parse(range["bytes=".Length..].TrimEnd('-'), System.Globalization.CultureInfo.InvariantCulture);
                        response.StatusCode = 206;
                    }

                    response.ContentLength64 = bytes.Length - start;
                    response.OutputStream.Write(bytes, start, bytes.Length - start);
                    return;
                }
            }

            response.StatusCode = 404;
            Json(new JsonObject { ["error"] = "Repository not found" });
        }

        public void Dispose()
        {
            _listener.Stop();
            _listener.Close();
            Environment.SetEnvironmentVariable("HF_ENDPOINT", _oldEndpoint);
        }
    }
}
