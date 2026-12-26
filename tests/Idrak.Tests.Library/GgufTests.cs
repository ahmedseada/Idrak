// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text;
using Idrak.Text.Abstractions;
using Idrak.Text.Plugins.Llama;

// GGUF: files loaded by their own names through the families handed over; and the answer metrics' scores.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] GgufGroup =
    [
        ("evaluation: final numbers (#### n), exact, contains and F1 scores of answers", EvaluationMetrics),
        ("gguf: chat templates: a file's own chat template is written as it is, with no note", GgufChatTemplateFallbacks),
        ("gguf: a Qwen3 file loads by its own names (its architecture, tokenizer model and pre-tokenizer), its weights as stored, as its Hugging Face twin reads; its own chat template read by the reader handed over", GgufQwen3Loads),
        ("gguf: a Llama file's interleaved query and key rows put back on their stored bytes: every projection kept as stored, the bytes and logits of the float32 file written as that type", GgufLlamaRowsAsStored),
        ("gguf: a typed file's rows read alone as float32 values are the whole read's (the query and key rows back in order), and a load written as float32 on the CPU reads no matrix whole, its bytes the whole reads'", GgufRowsReadInPieces),
        ("gguf: a Gemma file's norm gains kept as stored with the converter's 1 in them, the 1 applied in the norm at use: the norms' outputs as before, the gains saved as the family's", GgufGemmaGainsAsStored),
        ("gguf: experts stored together read one expert's rows where they lie, as stored: every expert kept as stored, the bytes and logits of the float32 file written as that type", GgufExpertsAsStored),
        ("gguf: a mixture of experts kept as stored (q8_0, q4_0, float16, bfloat16 experts and router) routes where the tensors are on the CPU, CUDA and Vulkan: its logits and greedy text against a float32 copy of the same values, and against the CPU's", GgufExpertsRouted),
        ("gguf: the writer copies a file whole (its metadata entries as stored, every tensor's bytes); a load written as another type keeps its converted copy and a later load reads it (the same bytes and logits bit for bit, the copy a GGUF file of its own), a changed source or a damaged copy converted again, the bound giving back the least recently used, 0 keeping none; idrak's ConvertGguf writes the same file", GgufConvertedCopies),
        ("gguf: a split model (llama.cpp's gguf-split parts, each ending where a tensor ends) read as one from any part or its folder: its tensors, rows, mapped rows and values the unsplit file's bit for bit, its load's projections and logits, a split mixture's experts and logits, its converted copy (one file, every tensor the unsplit model's copy's, its key covering every part) and the measured plan the unsplit file's; a missing part, a part in another's place and a part under another name refused, naming it", GgufSplitRead),
        ("gguf: weight mix: the roles' types for each role (table and head, the stepped-up value, attention-output and down, the rest the type asked; a wide type every matrix the type), the caller's types over a mix (a name, a * pattern, a role), the registry of mixes (pure, roles, measured, a plug-in's first, an unknown one refused), the measured plan the default", WeightMixRoles),
        ("gguf: weight mix: the measured plan on a tiny model (every group measured, each a probed type within the roles' bytes), kept and read again, a probe stopped part way resumed, another calibration text another plan, the caller's types over it, a load's time spent leaving the roles' types until every group is measured (said), 0 measuring nothing, a mixture's experts banded, a wide type never measured; the placements count the mixed types; the converted copy's key holds the mix and its plan", WeightMixMeasured),
        ("gguf: a typed file's projections loaded on the CPU are held where the file lies (its mapping: every one read in place, the experts' slices of their stacks too, none of them in the CPU's own memory and nothing copied), their logits the copied load's bit for bit; an expert moved to another device and back takes its mapping again with no copy; IDRAK_MAP_WEIGHTS off copies them into the CPU's memory", GgufWeightsMapped),
    ];

    // tiny-llama.gguf made a mixture of three experts a layer (as GgufExpertsAsStored makes it), every matrix (the experts'
    // stacks and the router among them) written as each type; and a float32 copy whose values are that file's (each matrix's
    // values written as the type and read back). The typed file loads with every expert and the router kept as stored; on a
    // device that runs the experts kept as stored, a decoding step routes there (nothing read back); its logits and greedy
    // text against the float32 copy's (the old widened reading: the same values, the float32 products' rounding) and, on a
    // CUDA, Vulkan or HIP device, against the CPU's.
    internal static void GgufExpertsRouted(Device device)
    {
        string cache = TempFolder();
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string source = Path.Combine(DataFolder(), "gguf", "tiny-llama.gguf");
            const int Experts = 3;
            (string, uint)[] keys = [("llama.expert_count", Experts), ("llama.expert_used_count", 2)];
            static IEnumerable<(string, ulong[], float[])>? Stack(string name, ulong[] dims, float[] values)
            {
                if (name.Split('.') is not ["blk", var layer, var part and ("ffn_gate" or "ffn_up" or "ffn_down"), "weight"])
                {
                    return null;
                }

                var stacked = new float[values.Length * Experts];
                for (int j = 0; j < Experts; j++)
                {
                    for (int i = 0; i < values.Length; i++)
                    {
                        stacked[j * values.Length + i] = values[i] * (1f + 0.25f * j);
                    }
                }

                var parts = new List<(string, ulong[], float[])> { ($"blk.{layer}.{part}_exps.weight", [dims[0], dims[1], Experts], stacked) };
                if (part == "ffn_gate")
                {
                    int dim = (int)dims[0];
                    var router = new float[dim * Experts];
                    for (int j = 0; j < Experts; j++)
                    {
                        for (int c = 0; c < dim; c++)
                        {
                            router[j * dim + c] = MathF.Sin(j * 7 + c * 0.3f) * 0.5f;
                        }
                    }

                    parts.Add(($"blk.{layer}.ffn_gate_inp.weight", [dims[0], Experts], router));
                }

                return parts;
            }

            var options = new Idrak.Abstraction.Generation.GenerationOptions { TopK = 1, NumPredict = 12, Seed = 1 };
            var cpu = Device.Cpu;
            foreach (var (type, id) in new (IElementType, uint)[] { (Idrak.Types.Q8_0.Type, 8), (Idrak.Types.Q4_0.Type, 2), (Idrak.Abstraction.Types.F16.Type, 1), (Idrak.Abstraction.Types.BF16.Type, 30) })
            {
                string typed = Path.Combine(cache, $"moe-{type.Name}.gguf"), copy = Path.Combine(cache, $"moe-{type.Name}-f32.gguf");
                RewriteGguf(source, typed, type, id, keys, Stack);
                IEnumerable<(string, ulong[], float[])> Rounded(string name, ulong[] dims, float[] values)
                {
                    foreach (var (part, partDims, partValues) in Stack(name, dims, values) ?? [(name, dims, values)])
                    {
                        if (partDims.Length < 2 || type.ByteCount(2 * (long)partDims[0]) != 2 * type.ByteCount((long)partDims[0]))
                        {
                            yield return (part, partDims, partValues);
                            continue;
                        }

                        var bytes = new byte[type.ByteCount(partValues.Length)];
                        type.Write(partValues, bytes);
                        var read = new float[partValues.Length];
                        type.Read(bytes, read);
                        yield return (part, partDims, read);
                    }
                }

                RewriteGguf(source, copy, type, id, keys, Rounded, _ => false);
                string typedFolder = GgufModel.Prepare(typed, cache, families), copyFolder = GgufModel.Prepare(copy, cache, families);
                using var model = PretrainedModel.Load(typedFolder, new PretrainedOptions { Device = device, Families = families });
                using var floats = PretrainedModel.Load(copyFolder, new PretrainedOptions { Device = device, Families = families });
                var mixtures = model.Network.Descendants().OfType<MixtureOfExperts>().ToList();
                Check(mixtures.Count == 2 && mixtures.All(m => m.Experts.All(e => e.Gate!.Stored?.Type == type && e.Up.Stored?.Type == type && e.Down.Stored?.Type == type)),
                    $"{type.Name}: every expert kept as stored");
                Check(mixtures.All(m => m.Router.Stored?.Type == type), $"{type.Name}: the router kept as stored: {string.Join(", ", mixtures.Select(m => m.Router.Stored?.Type.Name ?? "float32"))}");
                bool routes = device.Backend.RoutesStoredExperts;
                Check(mixtures.All(m => m.RoundTrips(device.Backend) == !routes), $"{type.Name} on {device.Backend.Name}: a decoding step reads the routing back: {!routes}");

                float[] Logits(PretrainedModel m, Device on)
                {
                    using var noGrad = Autograd.NoGrad();
                    m.Network.Eval();
                    using var input = Tensor.From([1f, 17f, 42f, 5f, 200f, 9f], [1, 6], on);
                    using var logits = m.Network.Forward(input);
                    return logits.ToArray();
                }

                static float Largest(float[] a, float[] b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max();
                string Text(PretrainedModel m) => new TextGenerator(m.Network, m.Tokenizer!, 64).Generate("hello", options).Text;

                var logits = Logits(model, device);
                var copied = Logits(floats, device);
                float scale = copied.Max(MathF.Abs), apart = Largest(logits, copied);
                string text;
                using (var trace = Idrak.Abstraction.Operations.Kernels.Trace(device.Backend))
                {
                    text = Text(model);
                    long fallbacks = trace.HostCallsByOperation.GetValueOrDefault(nameof(Idrak.Abstraction.Operations.Ops.RouteTopK));
                    long calls = trace.Calls(Idrak.Abstraction.Operations.Ops.RouteTopK);
                    Check(!routes || calls > 0 && fallbacks == 0, $"{type.Name} on {device.Backend.Name}: generating, RouteTopK on the device {calls} times, the routing read back to the host {fallbacks} times");
                }

                string copyText = Text(floats);
                Console.WriteLine($"  {type.Name} on {device.Backend.Name}: logits against the float32 copy's, largest difference {apart} (logits to {scale}); greedy text {(text == copyText ? "the same" : $"'{text}' against '{copyText}'")}");
                // The same values: the products' rounding apart (a lane that rounds x to int8 digits, as the CPU's integer
                // arithmetic and the int8 lanes do, moves the logits most; a 16-bit type's lanes take x as it is).
                bool roundsX = Idrak.Abstraction.Devices.Cpu.CpuBackend.DescribedArithmetic(type.Description, 64) == "integer";
                Check(apart <= (roundsX ? 5e-2f : 1e-3f) * Math.Max(scale, 1f), $"{type.Name}: the logits against the float32 copy's of the same values, largest difference {apart} (logits to {scale})");
                Check(text == copyText, $"{type.Name}: the greedy text '{text}' against the float32 copy's '{copyText}'");
                if (device.Type != DeviceType.Cpu)
                {
                    using var onCpu = PretrainedModel.Load(typedFolder, new PretrainedOptions { Device = cpu, Families = families });
                    var cpuLogits = Logits(onCpu, cpu);
                    float fromCpu = Largest(logits, cpuLogits);
                    string cpuText = Text(onCpu);
                    Console.WriteLine($"  {type.Name}: {device.Backend.Name}'s logits against the CPU's, largest difference {fromCpu}; greedy text {(text == cpuText ? "the same" : $"'{text}' against '{cpuText}'")}");
                    Check(fromCpu <= (roundsX ? 5e-2f : 1e-3f) * Math.Max(scale, 1f) && text == cpuText, $"{type.Name}: {device.Backend.Name} against the CPU: logits {fromCpu} apart, text '{text}' against '{cpuText}'");
                }
            }
        }
        finally
        {
            Directory.Delete(cache, recursive: true);
        }
    }

    // tiny-llama.gguf made a mixture of experts (each layer's feed-forward block as three experts stored together, the dense
    // weights times 1, 1.25 and 1.5, and a float32 router), once in float32 and once with every matrix and stack of them as
    // q8_0: each expert's rows of the q8_0 stacks are read where they lie, as stored (never float32), and the model is the
    // float32 file's written as q8_0 at load, byte for byte and logit for logit; the experts run as stored products.
    // tiny-llama.gguf made a mixture of TinyMoeExperts experts a layer (its feed-forward projections stacked, each expert's
    // its own scaled values, and a router): `floats` with every tensor float32, `typed` with every matrix but the router
    // written as q8_0.
    private const int TinyMoeExperts = 3;

    private static void WriteTinyMoe(string floats, string typed)
    {
        const int Experts = TinyMoeExperts;
        string source = Path.Combine(DataFolder(), "gguf", "tiny-llama.gguf");
        (string, uint)[] keys = [("llama.expert_count", Experts), ("llama.expert_used_count", 2)];
        static IEnumerable<(string, ulong[], float[])>? Stack(string name, ulong[] dims, float[] values)
        {
            if (name.Split('.') is not ["blk", var layer, var part and ("ffn_gate" or "ffn_up" or "ffn_down"), "weight"])
            {
                return null;
            }

            var stacked = new float[values.Length * Experts];
            for (int j = 0; j < Experts; j++)
            {
                for (int i = 0; i < values.Length; i++)
                {
                    stacked[j * values.Length + i] = values[i] * (1f + 0.25f * j);
                }
            }

            var parts = new List<(string, ulong[], float[])> { ($"blk.{layer}.{part}_exps.weight", [dims[0], dims[1], Experts], stacked) };
            if (part == "ffn_gate")
            {
                int dim = (int)dims[0];
                var router = new float[dim * Experts];
                for (int j = 0; j < Experts; j++)
                {
                    for (int c = 0; c < dim; c++)
                    {
                        router[j * dim + c] = MathF.Sin(j * 7 + c * 0.3f) * 0.5f;
                    }
                }

                parts.Add(($"blk.{layer}.ffn_gate_inp.weight", [dims[0], Experts], router));
            }

            return parts;
        }

        RewriteGguf(source, floats, Idrak.Types.Q8_0.Type, 8, keys, Stack, _ => false);
        RewriteGguf(source, typed, Idrak.Types.Q8_0.Type, 8, keys, Stack, name => !name.Contains("ffn_gate_inp", StringComparison.Ordinal));
    }

    internal static void GgufExpertsAsStored(Device device)
    {
        string cache = TempFolder();
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string floats = Path.Combine(cache, "tiny-moe.gguf"), typed = Path.Combine(cache, "tiny-moe-q8.gguf");
            const int Experts = TinyMoeExperts;
            WriteTinyMoe(floats, typed);
            string folder = GgufModel.Prepare(typed, cache, families);
            using (var store = GgufModel.OpenTensors(folder, families))
            {
                var experts = store.Names.Where(n => n.Contains(".experts.", StringComparison.Ordinal)).ToList();
                Check(experts.Count == 2 * 3 * Experts, $"the experts' tensors under the family's names: {experts.Count}");
                foreach (string tensor in experts)
                {
                    var type = store.TypeOf(tensor);
                    var stored = store.ReadStored(tensor);
                    var values = new float[store.ShapeOf(tensor).Aggregate(1, (a, b) => a * b)];
                    type.Read(stored, values);
                    int rows = store.ShapeOf(tensor)[0], rowBytes = stored.Length / rows;
                    var piece = new byte[3 * rowBytes];
                    int rowValues = values.Length / rows;
                    var valueRows = new float[3 * rowValues];
                    Check(type == Idrak.Types.Q8_0.Type && values.AsSpan().SequenceEqual(store.Read(tensor))
                          && store.ReadStoredRows(tensor, 5, 3, piece) && piece.AsSpan().SequenceEqual(stored.AsSpan(5 * rowBytes, 3 * rowBytes))
                          && store.ReadRows(tensor, 5, 3, valueRows) && valueRows.AsSpan().SequenceEqual(values.AsSpan(5 * rowValues, 3 * rowValues)),
                        $"{tensor}: kept as {type.Name}, its rows read where they lie in the stack (as stored and as float32 values), as the float32 read gives them");
                }
            }

            using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families });
            using var written = PretrainedModel.Load(GgufModel.Prepare(floats, cache, families),
                new PretrainedOptions { Device = device, Families = families, Weights = Idrak.Types.Q8_0.Type });
            var mixtures = model.Network.Descendants().OfType<MixtureOfExperts>().ToList();
            var projections = Linears(model.Network).Where(l => l.TiedTo is null && l.OutFeatures != Experts).ToList();
            var twins = Linears(written.Network).Where(l => l.TiedTo is null && l.OutFeatures != Experts).ToList();
            Check(mixtures.Count == 2 && mixtures.All(m => m.Experts.Count == Experts) && projections.Count == twins.Count
                  && projections.All(l => l.Stored?.Type == Idrak.Types.Q8_0.Type),
                $"every expert and projection kept as stored, q8_0: {string.Join(", ", projections.Select(l => l.Stored?.Type.Name ?? "float32"))}");
            for (int i = 0; i < projections.Count; i++)
            {
                Check(projections[i].Stored!.ToBytes().AsSpan().SequenceEqual(twins[i].Stored!.ToBytes()), $"projection {i}: the bytes of the float32 file's written as q8_0");
            }

            float[] Logits(PretrainedModel m)
            {
                using var noGrad = Autograd.NoGrad();
                m.Network.Eval();
                using var input = Tensor.From([1f, 17f, 42f, 5f, 200f, 9f], [1, 6], device);
                using var logits = m.Network.Forward(input);
                return logits.ToArray();
            }

            Check(Logits(model).AsSpan().SequenceEqual(Logits(written)), "the logits are the float32 file's written as q8_0, bit for bit");
        }
        finally
        {
            Directory.Delete(cache, recursive: true);
        }
    }

    internal static void GgufConvertedCopies(Device device)
    {
        string cache = TempFolder();
        long? bound = ComputeResources.ConvertedCacheBytes;
        string folder = ConvertedCopies.Folder;
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string floats = Path.Combine(cache, "tiny-moe.gguf"), typed = Path.Combine(cache, "tiny-moe-q8.gguf");
            WriteTinyMoe(floats, typed);

            // The writer: a file copied whole (every entry and every tensor's bytes as the source holds them).
            string whole = Path.Combine(cache, "whole.gguf");
            using (var source = GgufFile.Open(floats))
            {
                var tensors = source.Tensors.Values.Select(t => new GgufTensorEntry(t.Name, t.Dimensions, t.ElementType!, output =>
                {
                    var bytes = new byte[t.ElementType!.ByteCount(t.Count)];
                    source.ReadRange(bytes, t.Offset);
                    output.Write(bytes);
                })).ToList();
                GgufWriter.Write(whole, source.Entries(), tensors);
                using var copy = GgufFile.Open(whole);
                var a = source.Entries();
                var b = copy.Entries();
                bool same = a.Count == b.Count && a.Zip(b).All(p => p.First.Key == p.Second.Key && p.First.Encoded.Span.SequenceEqual(p.Second.Encoded.Span))
                    && source.Tensors.Count == copy.Tensors.Count && source.Tensors.Values.All(t => copy.Tensors.TryGetValue(t.Name, out var c) && c.Type == t.Type
                        && c.Dimensions.SequenceEqual(t.Dimensions) && Bytes(source, t).AsSpan().SequenceEqual(Bytes(copy, c)));
                Check(same, $"the writer's copy: {b.Count} of {a.Count} entries, {copy.Tensors.Count} of {source.Tensors.Count} tensors, each as stored");
            }

            static byte[] Bytes(GgufFile file, GgufTensorInfo t)
            {
                var bytes = new byte[t.ElementType!.ByteCount(t.Count)];
                file.ReadRange(bytes, t.Offset);
                return bytes;
            }

            float[] Logits(PretrainedModel m)
            {
                using var noGrad = Autograd.NoGrad();
                m.Network.Eval();
                using var input = Tensor.From([1f, 17f, 42f, 5f, 200f, 9f], [1, 6], device);
                using var logits = m.Network.Forward(input);
                return logits.ToArray();
            }

            List<byte[]> Projections(PretrainedModel m) => [.. Linears(m.Network).Where(l => l.TiedTo is null && l.Stored is not null).Select(l => l.Stored!.ToBytes())];
            string copies = Path.Combine(cache, "converted");
            ConvertedCopies.Folder = copies;
            ComputeResources.ConvertedCacheBytes = null;
            // Each file described in the test's cache (made again where its time changed).
            PretrainedModel Load(string file, IElementType? weights) =>
                PretrainedModel.Load(GgufModel.Prepare(file, cache, families), new PretrainedOptions { Device = device, Families = families, Weights = weights });
            string? Note(PretrainedModel m) => m.Notes.FirstOrDefault(n => n.StartsWith("converted ", StringComparison.Ordinal));

            // Converted and kept; a later load reads the copy: the same bytes and logits bit for bit. A write a stopped process
            // left half done is given back.
            Directory.CreateDirectory(copies);
            string halfDone = Path.Combine(copies, "stopped.gguf.writing-0123");
            File.WriteAllBytes(halfDone, new byte[100]);
            var q8 = Idrak.Types.Q8_0.Type;
            float[] convertedLogits;
            List<byte[]> convertedBytes;
            using (var converted = Load(floats, q8))
            {
                (convertedLogits, convertedBytes) = (Logits(converted), Projections(converted));
                Check(Note(converted)?.StartsWith("converted and kept", StringComparison.Ordinal) == true && Directory.GetFiles(copies, "*.gguf").Length == 1 && !File.Exists(halfDone),
                    $"the first load converts and keeps its copy, the half-done write given back: {Note(converted) ?? "no note"}");
            }

            string kept = Directory.GetFiles(copies, "*.gguf").Single();
            using (var reused = Load(floats, q8))
            {
                Check(Note(reused)?.StartsWith("converted copy reused", StringComparison.Ordinal) == true, $"the second load reads the copy: {Note(reused) ?? "no note"}");
                var bytes = Projections(reused);
                Check(bytes.Count == convertedBytes.Count && bytes.Zip(convertedBytes).All(p => p.First.AsSpan().SequenceEqual(p.Second)),
                    $"the copy's projections are the converted load's, byte for byte ({bytes.Count} of {convertedBytes.Count})");
                Check(Logits(reused).AsSpan().SequenceEqual(convertedLogits), "the copy's logits are the converted load's, bit for bit");
            }

            // The copy is a GGUF file of its own: loaded as it is (no type asked), the same logits; its experts and
            // projections stored as q8_0, the router as the source stores it.
            using (var copy = Load(kept, null))
            {
                Check(Logits(copy).AsSpan().SequenceEqual(convertedLogits) && Note(copy) is null, "the copy loaded as a file of its own: the converted load's logits, bit for bit");
            }

            using (var file = GgufFile.Open(kept))
            {
                var router = file.Tensors.Values.Where(t => t.Name.Contains("ffn_gate_inp", StringComparison.Ordinal)).ToList();
                var experts = file.Tensors.Values.Where(t => t.Name.Contains("_exps", StringComparison.Ordinal)).ToList();
                Check(router.All(t => t.ElementType == Idrak.Abstraction.Types.F32.Type) && experts.Count > 0 && experts.All(t => t.ElementType == q8)
                      && file.Get("idrak.converted.type", "") == q8.Name,
                    $"the copy: the experts' stacks q8_0 ({experts.Count}), the router as stored ({string.Join(", ", router.Select(t => t.ElementType?.Name))})");
            }

            // A changed source (its time of change) is converted again: its copy is another's, the stale one never read.
            File.SetLastWriteTimeUtc(floats, File.GetLastWriteTimeUtc(floats).AddMinutes(1));
            using (var changed = Load(floats, q8))
            {
                Check(Note(changed)?.StartsWith("converted and kept", StringComparison.Ordinal) == true && Directory.GetFiles(copies, "*.gguf").Length == 2,
                    $"a changed source converts again: {Note(changed) ?? "no note"}");
            }

            // A damaged copy (cut short) is not read: deleted, converted again.
            string latest = Directory.GetFiles(copies, "*.gguf").Single(f => f != kept);
            using (var stream = new FileStream(latest, FileMode.Open))
            {
                stream.SetLength(stream.Length / 2);
            }

            using (var damaged = Load(floats, q8))
            {
                Check(Note(damaged)?.StartsWith("converted and kept", StringComparison.Ordinal) == true, $"a damaged copy converts again: {Note(damaged) ?? "no note"}");
                Check(Logits(damaged).AsSpan().SequenceEqual(convertedLogits), "converted again, the same logits bit for bit");
            }

            // The bound: room for one copy gives back the least recently used (the stale one), a bound below one copy keeps
            // none, 0 converts with no copy and no note.
            long size = new FileInfo(latest).Length;
            ComputeResources.ConvertedCacheBytes = size + size / 2;
            File.SetLastAccessTimeUtc(kept, DateTime.UtcNow.AddHours(-1));
            File.SetLastWriteTimeUtc(floats, File.GetLastWriteTimeUtc(floats).AddMinutes(1));
            using (var bounded = Load(floats, q8))
            {
                Check(Note(bounded)?.Contains("least recently used given back", StringComparison.Ordinal) == true && !File.Exists(kept),
                    $"past the bound, the least recently used given back: {Note(bounded) ?? "no note"}");
            }

            ComputeResources.ConvertedCacheBytes = 1;
            File.SetLastWriteTimeUtc(floats, File.GetLastWriteTimeUtc(floats).AddMinutes(1));
            using (var tooBig = Load(floats, q8))
            {
                Check(Note(tooBig)?.StartsWith("converted copy not kept", StringComparison.Ordinal) == true, $"a copy past the bound alone is not kept: {Note(tooBig) ?? "no note"}");
            }

            ComputeResources.ConvertedCacheBytes = 0;
            int before = Directory.GetFiles(copies, "*.gguf").Length;
            File.SetLastWriteTimeUtc(floats, File.GetLastWriteTimeUtc(floats).AddMinutes(1));
            using (var none = Load(floats, q8))
            {
                Check(Note(none) is null && Directory.GetFiles(copies, "*.gguf").Length == before && Logits(none).AsSpan().SequenceEqual(convertedLogits),
                    $"0 keeps none: {Note(none) ?? "no note"}, {Directory.GetFiles(copies, "*.gguf").Length} copies");
            }

            // ConvertGguf writes the copy where it is asked: the file the cache keeps for the same source, byte for byte.
            ComputeResources.ConvertedCacheBytes = null;
            string asked = Path.Combine(cache, "asked-q8_0.gguf");
            string said = PretrainedModel.ConvertGguf(GgufModel.Prepare(floats, cache, families), asked, q8, families);
            using (var again = Load(floats, q8))
            {
                string cached = Directory.GetFiles(copies, "*.gguf").OrderByDescending(File.GetLastAccessTimeUtc).First();
                Check(File.ReadAllBytes(asked).AsSpan().SequenceEqual(File.ReadAllBytes(cached)), $"ConvertGguf's file is the cache's, byte for byte ({said})");
            }
        }
        finally
        {
            ConvertedCopies.Folder = folder;
            ComputeResources.ConvertedCacheBytes = bound;
            Directory.Delete(cache, recursive: true);
        }
    }

    internal static void GgufWeightsMapped(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                          // the CPU holds weights over a file's mapping
        }

        string cache = TempFolder();
        bool mapWeights = ComputeResources.MapWeights;
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string floats = Path.Combine(cache, "tiny-moe.gguf"), typed = Path.Combine(cache, "tiny-moe-q8.gguf");
            WriteTinyMoe(floats, typed);
            string folder = GgufModel.Prepare(typed, cache, families);
            long InUse() => Device.Cpu.Backend.GetMemoryUsage().InUse;
            float[] Logits(PretrainedModel m)
            {
                using var noGrad = Autograd.NoGrad();
                m.Network.Eval();
                using var input = Tensor.From([1f, 17f, 42f, 5f, 200f, 9f], [1, 6], device);
                using var logits = m.Network.Forward(input);
                return logits.ToArray();
            }

            List<Linear> Typed(PretrainedModel m) => [.. Linears(m.Network).Where(l => l.TiedTo is null && l.Stored?.Type == Idrak.Types.Q8_0.Type)];

            // Mapped: every q8_0 projection whose bytes lie in the file as the product reads them (every expert's, each an
            // expert's rows of its stack, and the attention's but the query's and the key's, whose rows Llama's file
            // interleaves and the load puts back in order: copied) read in place, its bytes counted as mapped, nothing
            // copied; the CPU's own memory holds none of them.
            ComputeResources.MapWeights = true;
            var before = MappedWeights.Read();
            long held = InUse();
            using var mapped = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families });
            var counted = MappedWeights.Read().Since(before);
            long mappedHeld = InUse() - held;
            static bool InPlace(Linear l) => l.Stored!.Storage is Idrak.Abstraction.Devices.Cpu.MappedStorage;
            var projections = Typed(mapped).Where(InPlace).ToList();
            long bytes = projections.Sum(l => l.Stored!.Type.ByteCount(l.Stored.Size));
            var mixtures = mapped.Network.Descendants().OfType<MixtureOfExperts>().ToList();
            var expertProjections = mixtures.SelectMany(m => m.Experts).SelectMany(e => Linears(e)).ToList();
            int moved = Typed(mapped).Count(l => !InPlace(l));
            Check(expertProjections.Count == 3 * mixtures.Sum(m => m.Experts.Count) && expertProjections.All(InPlace) && moved == 2 * mixtures.Count
                  && counted.MappedBytes == bytes && counted.CopiedBytes == 0,
                $"mapped: {projections.Count} projections ({expertProjections.Count} of the experts'), {moved} copied as their rows are put back in order, {counted.MappedBytes} of {bytes} bytes read in place, {counted.CopiedBytes} copied");

            // Copied (IDRAK_MAP_WEIGHTS off): the same projections in the CPU's memory, the same logits bit for bit.
            ComputeResources.MapWeights = false;
            held = InUse();
            using var copied = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families });
            long copiedHeld = InUse() - held;
            // (A second load shares what the first made once, the rotary tables among it: each load's own count is compared
            // with the projections' bytes, not with the other's.)
            Check(Typed(copied).All(l => !InPlace(l)) && copiedHeld >= bytes && mappedHeld < bytes,
                $"copied: the CPU's memory holds them ({copiedHeld} bytes in use, mapped {mappedHeld}; the projections read in place {bytes})");
            Check(Logits(mapped).AsSpan().SequenceEqual(Logits(copied)), "mapped and copied, the logits bit for bit");

            // An expert moved to another device copies its bytes there once, read from its file (MappedReads) or uploaded from
            // its mapping (Tensor.StoredOnto: the same bytes either way); moved back it takes its mapping again, no copy.
            var expert = mapped.Network.Descendants().OfType<MixtureOfExperts>().First().Experts[0];
            var weight = Linears(expert).First(l => l.Stored is not null);
            var storage = weight.Stored!.Storage;
            var expertWeights = Linears(expert).Where(l => l.Stored is not null).ToList();
            var mappedBytes = expertWeights.Select(l => l.Stored!.ToBytes()).ToList();
            long expertBytes = expertWeights.Sum(l => l.Stored!.Type.ByteCount(l.Stored.Size));
            var reads = ComputeResources.MappedUploadReads;
            bool? pastCache = ComputeResources.FileReadsUnbuffered;
            long? tier = ComputeResources.HostWeightCacheBytes;
            long? reserve = ComputeResources.HostWeightCacheReserveBytes;
            try
            {
                ComputeResources.HostWeightCacheBytes = 0;                    // every move reads (the host tier below)
                foreach (var (read, past) in new (MappedUploadReading, bool?)[] { (MappedUploadReading.Always, false), (MappedUploadReading.Always, true), (MappedUploadReading.Mapping, null) })
                {
                    (ComputeResources.MappedUploadReads, ComputeResources.FileReadsUnbuffered) = (read, past);
                    string how = read == MappedUploadReading.Always ? $"read from its file{(past == true ? " past the system's cache" : "")}" : "copied out of its mapping";
                    var moving = MappedWeights.Read();
                    var other = PlacementDevice(device);
                    expert.To(other);
                    var there = MappedWeights.Read().Since(moving);
                    Check(expertWeights.All(l => l.Stored!.Device == other && l.Stored.Storage is not Idrak.Abstraction.Devices.Cpu.MappedStorage)
                          && expertWeights.Select(l => l.Stored!.ToBytes()).Zip(mappedBytes).All(p => p.First.AsSpan().SequenceEqual(p.Second)) && there.CopiedBytes == expertBytes,
                        $"an expert moved to {other}, {how}: its bytes there are its mapping's ({there.CopiedBytes} of {expertBytes} bytes counted as copied out of the mapping)");
                    expert.To(Device.Cpu);
                    var back = MappedWeights.Read().Since(moving);
                    Check(ReferenceEquals(weight.Stored!.Storage, storage) && there.CopiedBytes > 0 && back.CopiedBytes == there.CopiedBytes && back.ReleasedBytes == 0,
                        $"an expert's round trip, {how}: {there.CopiedBytes} bytes copied there, {back.CopiedBytes - there.CopiedBytes} back, its mapping {(ReferenceEquals(weight.Stored.Storage, storage) ? "taken again" : "lost")}");
                }

                // The experts' weights read from the file as a move reads them (MappedReads): half read ahead, half on their
                // take, in pieces of a page three at once, through the system's cache and past it: the mapping's bytes.
                var stores = expertProjections.Select(l => l.Stored!.Storage).OfType<Idrak.Abstraction.Devices.Cpu.MappedStorage>().ToList();
                long piece = ComputeResources.FileReadPieceBytes;
                int inFlight = ComputeResources.FileReadsInFlight;
                try
                {
                    (ComputeResources.FileReadPieceBytes, ComputeResources.FileReadsInFlight) = (4096, 3);
                    ComputeResources.MappedUploadReads = MappedUploadReading.Always;
                    foreach (bool past in new[] { false, true })
                    {
                        ComputeResources.FileReadsUnbuffered = past;
                        Idrak.Abstraction.Devices.MappedReads.ReadAhead(stores.Take(stores.Count / 2), wait: false);
                        int differing = 0;
                        foreach (var s in stores)
                        {
                            using var staged = Idrak.Abstraction.Devices.MappedReads.Take(s);
                            if (staged is null || !staged.Bytes.SequenceEqual(s.Mapping.Bytes(0, (int)s.Mapping.Length)))
                            {
                                differing++;
                            }
                        }

                        Check(stores.Count > 1 && differing == 0, $"{stores.Count} experts' weights read from the file{(past ? " past the system's cache" : "")}: {differing} differ from their mapping");
                    }
                }
                finally
                {
                    (ComputeResources.FileReadPieceBytes, ComputeResources.FileReadsInFlight) = (piece, inFlight);
                }

                // The host tier: an expert read from its file and moved to the other device keeps its bytes after the upload;
                // moved there again it uploads them and reads nothing, its bytes there its mapping's still; a bound under one
                // weight's bytes, or a reserve past the host's memory, keeps none.
                (ComputeResources.MappedUploadReads, ComputeResources.FileReadsUnbuffered) = (MappedUploadReading.Always, false);
                (ComputeResources.HostWeightCacheBytes, ComputeResources.HostWeightCacheReserveBytes) = (null, 0);
                var placed = PlacementDevice(device);
                var tierStart = MappedWeights.Read();
                expert.To(placed);
                expert.To(Device.Cpu);
                long kept = Idrak.Abstraction.Devices.MappedReads.TierBytes;
                var firstMove = MappedWeights.Read().Since(tierStart);
                expert.To(placed);
                var secondMove = MappedWeights.Read().Since(tierStart);
                bool sameThere = expertWeights.Select(l => l.Stored!.ToBytes()).Zip(mappedBytes).All(p => p.First.AsSpan().SequenceEqual(p.Second));
                expert.To(Device.Cpu);
                Check(firstMove.CopiedBytes == expertBytes && secondMove.CopiedBytes == expertBytes && kept >= expertBytes && sameThere,
                    $"the host tier: {kept} bytes kept after the first move ({firstMove.CopiedBytes} read of {expertBytes}); the second move read {secondMove.CopiedBytes - firstMove.CopiedBytes} more, its bytes {(sameThere ? "the mapping's" : "not the mapping's")}");
                foreach (var (bound, keep) in new (long?, long?)[] { (1, 0), (null, long.MaxValue) })
                {
                    (ComputeResources.HostWeightCacheBytes, ComputeResources.HostWeightCacheReserveBytes) = (bound, keep);
                    expert.To(placed);
                    expert.To(Device.Cpu);
                    Check(Idrak.Abstraction.Devices.MappedReads.TierBytes == 0,
                        $"the host tier under a bound of {bound?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "auto"} and a reserve of {keep} keeps {Idrak.Abstraction.Devices.MappedReads.TierBytes} bytes");
                }

                // Auto, decided once the file (so last here): a host whose memory the file passes and a tier the least share
                // asks no room of reads the file, and says why.
                double leastShare = ComputeResources.HostWeightCacheLeastShare;
                try
                {
                    (ComputeResources.MappedUploadReads, ComputeResources.FileReadsUnbuffered) = (MappedUploadReading.Auto, null);
                    (ComputeResources.HostWeightCacheBytes, ComputeResources.HostWeightCacheReserveBytes, ComputeResources.HostWeightCacheLeastShare) = (null, 0, 0);
                    Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = () => 1;
                    var autoStart = MappedWeights.Read();
                    expert.To(placed);
                    var autoMove = MappedWeights.Read().Since(autoStart);
                    bool autoThere = expertWeights.Select(l => l.Stored!.ToBytes()).Zip(mappedBytes).All(p => p.First.AsSpan().SequenceEqual(p.Second));
                    expert.To(Device.Cpu);
                    Check(autoMove.CopiedFor.Any(p => p.Key.StartsWith("read from its file", StringComparison.Ordinal)) && autoThere
                          && autoMove.AutoChoice is { } why && why.StartsWith("read", StringComparison.Ordinal),
                        $"auto on a host the file passes: {autoMove.AutoChoice ?? "no choice"}; the bytes there {(autoThere ? "the mapping's" : "not the mapping's")}");
                }
                finally
                {
                    Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = null;
                    ComputeResources.HostWeightCacheLeastShare = leastShare;
                }
            }
            finally
            {
                (ComputeResources.MappedUploadReads, ComputeResources.FileReadsUnbuffered) = (reads, pastCache);
                (ComputeResources.HostWeightCacheBytes, ComputeResources.HostWeightCacheReserveBytes) = (tier, reserve);
            }

            Check(Logits(mapped).AsSpan().SequenceEqual(Logits(copied)), "after the round trip, the logits bit for bit");
        }
        finally
        {
            ComputeResources.MapWeights = mapWeights;
            Directory.Delete(cache, recursive: true);
        }
    }

    // tiny-gemma, gemma2 and gemma3 (llama.cpp's converter wrote every norm gain as 1 + gain): each RMS norm's gain holds the
    // stored values bit for bit, its offset the family's 1 less the 1 added (0), so (stored + 0) is the scale; its outputs
    // are the norm's over the gain read with the 1 taken off (offset 1) wherever that read is exact, bit for bit; a saved
    // checkpoint holds the family's gains (the stored values less 1).
    internal static void GgufGemmaGainsAsStored(Device device)
    {
        string cache = TempFolder();
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            foreach (string name in new[] { "tiny-gemma", "tiny-gemma2", "tiny-gemma3" })
            {
                string folder = GgufModel.Prepare(Path.Combine(DataFolder(), "gguf", name + ".gguf"), cache, families);
                using var store = GgufModel.OpenTensors(folder, families);
                using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families });
                var norms = model.Network.Descendants().OfType<RMSNorm>().ToList();
                int kept = 0;
                foreach (var stored in model.StoredTensors().Where(t => store.Contains(t.Name) && store.AddedOffset(t.Name) != 0))
                {
                    var norm = norms.Single(n => ReferenceEquals(n.Gain, stored.Tensor));
                    var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(store.ReadStored(stored.Name)).ToArray();
                    Check(stored.Added == 1f && norm.Offset == 0f && norm.Gain.ToArray().AsSpan().SequenceEqual(words),
                        $"{name}: {stored.Name} kept as stored (added {stored.Added}, offset {norm.Offset}), its values the file's");
                    var taken = store.Read(stored.Name);
                    bool exact = Enumerable.Range(0, taken.Length).All(i => taken[i] + 1f == words[i]);
                    var random = new Random(kept + 5);
                    var xs = Enumerable.Range(0, 3 * norm.Features).Select(_ => (float)(random.NextDouble() * 4 - 2)).ToArray();
                    // Where the norm's layer computes (a device that does not read the file's projections where they lie
                    // leaves its layers to the CPU, as stored).
                    var on = norm.Gain.Device;
                    using var noGrad = Autograd.NoGrad();
                    using var x = Tensor.From(xs, [3, norm.Features], on);
                    using var before = RMSNorm.FromWeights(Tensor.Persistent(taken, [norm.Features], on), norm.Epsilon, 1f);
                    using var y = norm.Forward(x);
                    using var expected = before.Forward(x);
                    Check(!exact || y.ToArray().AsSpan().SequenceEqual(expected.ToArray()), $"{name}: {stored.Name}'s outputs are the norm's over the gain with the 1 taken off");
                    kept++;
                }

                Check(kept > 0, $"{name}: no norm gain kept with the converter's 1");
                string saved = Path.Combine(cache, name + "-saved");
                model.SaveHuggingFace(saved);
                using var written = SafeTensorsReader.Open(Path.Combine(saved, "model.safetensors"));
                foreach (var stored in model.StoredTensors().Where(t => t.Added != 0))
                {
                    Check(written.Read(stored.Name).AsSpan().SequenceEqual(store.Read(stored.Name)), $"{name}: {stored.Name} saved as the family's gain (the stored values less 1)");
                }

                Console.WriteLine($"  {name}.gguf: {kept} norm gains kept as stored, the 1 applied in the norm; saved as the family's");
            }
        }
        finally
        {
            Directory.Delete(cache, recursive: true);
        }
    }

    // tiny-llama.gguf (float32) rewritten with every matrix as q8_0 (each row's blocks from its own values): its query and key
    // rows, which llama.cpp interleaved per head, are put back in order as whole rows of stored bytes (never read as float32);
    // the model is the float32 file's written as q8_0 at load, byte for byte and logit for logit.
    internal static void GgufLlamaRowsAsStored(Device device)
    {
        string cache = TempFolder();
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string source = Path.Combine(DataFolder(), "gguf", "tiny-llama.gguf");
            string typed = Path.Combine(cache, "tiny-llama-q8.gguf");
            RewriteGguf(source, typed, Idrak.Types.Q8_0.Type, 8);
            string folder = GgufModel.Prepare(typed, cache, families);
            using (var store = GgufModel.OpenTensors(folder, families))
            {
                foreach (string tensor in new[] { "model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.k_proj.weight" })
                {
                    var type = store.TypeOf(tensor);
                    var stored = store.ReadStored(tensor);
                    var values = new float[store.ShapeOf(tensor).Aggregate(1, (a, b) => a * b)];
                    type.Read(stored, values);
                    Check(type == Idrak.Types.Q8_0.Type && values.AsSpan().SequenceEqual(store.Read(tensor)),
                        $"{tensor}: kept as {type.Name}, its stored bytes the values the float32 read puts back in order");
                    int rows = store.ShapeOf(tensor)[0], rowBytes = stored.Length / rows;
                    var piece = new byte[5 * rowBytes];
                    for (int first = 0; first + 5 <= rows; first += 7)
                    {
                        Check(store.ReadStoredRows(tensor, first, 5, piece) && piece.AsSpan().SequenceEqual(stored.AsSpan(first * rowBytes, 5 * rowBytes)),
                            $"{tensor}: rows [{first}, {first + 5}) read alone are the whole tensor's");
                    }
                }
            }

            using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families });
            using var written = PretrainedModel.Load(GgufModel.Prepare(source, cache, families),
                new PretrainedOptions { Device = device, Families = families, Weights = Idrak.Types.Q8_0.Type });
            var projections = Linears(model.Network).Where(l => l.TiedTo is null).ToList();
            var twins = Linears(written.Network).Where(l => l.TiedTo is null).ToList();
            Check(projections.Count == twins.Count && projections.All(l => l.Stored?.Type == Idrak.Types.Q8_0.Type),
                $"every projection kept as stored, q8_0: {string.Join(", ", projections.Select(l => l.Stored?.Type.Name ?? "float32"))}");
            for (int i = 0; i < projections.Count; i++)
            {
                Check(projections[i].Stored!.ToBytes().AsSpan().SequenceEqual(twins[i].Stored!.ToBytes()), $"projection {i}: the bytes of the float32 file's written as q8_0");
            }

            float[] Logits(PretrainedModel m)
            {
                using var noGrad = Autograd.NoGrad();
                m.Network.Eval();
                using var input = Tensor.From([1f, 17f, 42f, 5f, 200f], [1, 5], device);
                using var logits = m.Network.Forward(input);
                return logits.ToArray();
            }

            var got = Logits(model);
            Check(got.AsSpan().SequenceEqual(Logits(written)), "the logits are the float32 file's written as q8_0, bit for bit");
            Console.WriteLine($"  tiny-llama as q8_0: {projections.Count} projections as stored (q and k rows moved as bytes), logits equal");
        }
        finally
        {
            Directory.Delete(cache, recursive: true);
        }
    }

    // tiny-llama written as q8_0 (Llama's query and key rows interleaved in the file): every matrix's rows read alone as
    // float32 values (ITensorStore.ReadRows) are the whole read's, bit for bit, in pieces that cross the heads (the query and
    // key rows put back in order). The network built from it on the CPU with its weights written as float32 (the CPU keeps
    // float32 as a stored type: CheckpointWeights.Kept writes each a piece of rows at a time) reads no matrix whole, and
    // every projection's and the table's bytes are those of the build whose store reads no rows apart (each read whole).
    internal static void GgufRowsReadInPieces(Device device)
    {
        string cache = TempFolder();
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string source = Path.Combine(DataFolder(), "gguf", "tiny-llama.gguf");
            string typed = Path.Combine(cache, "tiny-llama-q8.gguf");
            RewriteGguf(source, typed, Idrak.Types.Q8_0.Type, 8);
            string folder = GgufModel.Prepare(typed, cache, families);
            int matrices = 0;
            using (var store = GgufModel.OpenTensors(folder, families))
            {
                foreach (string tensor in store.Names)
                {
                    var shape = store.ShapeOf(tensor);
                    if (shape.Length < 2)
                    {
                        continue;
                    }

                    var whole = store.Read(tensor);
                    int rows = shape[0], rowValues = whole.Length / rows;
                    var piece = new float[5 * rowValues];
                    for (int first = 0; first < rows; first += 3)
                    {
                        int count = Math.Min(5, rows - first);
                        Check(store.ReadRows(tensor, first, count, piece)
                              && System.Runtime.InteropServices.MemoryMarshal.AsBytes(piece.AsSpan(0, count * rowValues))
                                  .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(whole.AsSpan(first * rowValues, count * rowValues))),
                            $"{tensor} ({store.TypeOf(tensor).Name}): rows [{first}, {first + count}) read alone as float32 values are the whole read's");
                    }

                    matrices++;
                }
            }

            Check(matrices > 0, "the file has matrices");
            var config = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "config.json")))!.AsObject();
            string name = (string)config["architectures"]![0]!;
            (List<byte[]> Bytes, int Whole) Build(bool pieces)
            {
                using var counted = new WholeReadsCounted(GgufModel.OpenTensors(folder, families), pieces);
                IPretrainedArchitecture architecture = families.Families.First(f => f.Names.Contains(name, StringComparer.Ordinal));
                if (architecture is ICheckpointFittedArchitecture fit)
                {
                    architecture = fit.ForCheckpoint(counted.Names.ToHashSet(StringComparer.Ordinal));
                }

                var spec = architecture.Spec(config, []);
                using var network = spec.Build(new CheckpointWeights(counted, architecture) { Writes = Idrak.Abstraction.Types.F32.Type },
                    new DecoderBuildOptions { Device = Device.Cpu });
                var bytes = Linears(network).Where(l => l.TiedTo is null)
                    .Select(l => l.Stored is { } stored && stored.Type == Idrak.Abstraction.Types.F32.Type ? stored.ToBytes() : [])
                    .Concat(network.Descendants().OfType<Embedding>().Select(e => e.Weight.ToBytes())).ToList();
                return (bytes, counted.WholeMatrices);
            }

            var (inPieces, wholeInPieces) = Build(pieces: true);
            var (asBefore, wholeBefore) = Build(pieces: false);
            Check(inPieces.Count > 1 && inPieces.All(b => b.Length > 0), $"every projection kept as float32 on the CPU: {string.Join(", ", inPieces.Select(b => b.Length))} bytes");
            Check(wholeInPieces == 0 && wholeBefore > 0, $"the matrices read whole: {wholeInPieces} in pieces, {wholeBefore} where the store reads no rows apart");
            Check(inPieces.Count == asBefore.Count, $"{inPieces.Count} tensors against {asBefore.Count}");
            for (int i = 0; i < inPieces.Count; i++)
            {
                Check(inPieces[i].AsSpan().SequenceEqual(asBefore[i]), $"tensor {i}: the bytes written from rows read in pieces are those written from the whole read");
            }

            Console.WriteLine($"  tiny-llama as q8_0: {matrices} matrices read in pieces as the whole read gives them; {inPieces.Count} tensors written as float32 with no matrix read whole ({wholeBefore} read whole before)");
        }
        finally
        {
            Directory.Delete(cache, recursive: true);
        }
    }

    // A store that counts its matrices read whole (Read, ReadStored, ReadTransposed of a tensor of two or more dimensions)
    // and, where `pieces` is false, reads no rows apart (ReadRows and ReadStoredRows answer false: each tensor read whole).
    private sealed class WholeReadsCounted(Idrak.Abstraction.Formats.ITensorStore inner, bool pieces) : Idrak.Abstraction.Formats.ITensorStore
    {
        public int WholeMatrices { get; private set; }

        public IEnumerable<string> Names => inner.Names;

        public bool Contains(string name) => inner.Contains(name);

        public int[] ShapeOf(string name) => inner.ShapeOf(name);

        public float[] Read(string name) => Counted(name, inner.Read(name));

        public IElementType TypeOf(string name) => inner.TypeOf(name);

        public byte[] ReadStored(string name) => Counted(name, inner.ReadStored(name));

        public bool ReadStoredRows(string name, int first, int count, Span<byte> destination) => pieces && inner.ReadStoredRows(name, first, count, destination);

        public float AddedOffset(string name) => inner.AddedOffset(name);

        public bool SameValues(string first, string second) => inner.SameValues(first, second);

        public float[] ReadTransposed(string name) => Counted(name, inner.ReadTransposed(name));

        public bool ReadRows(string name, int first, int count, Span<float> destination) => pieces && inner.ReadRows(name, first, count, destination);

        public string? IdentityOf(string name) => inner.IdentityOf(name);

        public void Dispose() => inner.Dispose();

        private T Counted<T>(string name, T read)
        {
            if (inner.ShapeOf(name).Length >= 2)
            {
                WholeMatrices++;
            }

            return read;
        }
    }

    // The GGUF file `from` copied to `to` with every matrix (or stack of them) whose rows are whole blocks of `type`, and that
    // `typed` keeps (all by default), written as it (ggml's id `id`): each row's blocks from its own float32 values, its rows
    // in the file's order; `reshape` may make other float32 tensors of each float32 one (null: it as it is) and `added` adds
    // uint32 metadata entries; the header, metadata and every other tensor as they are.
    internal static void RewriteGguf(string from, string to, IElementType type, uint id, IReadOnlyList<(string Key, uint Value)>? added = null,
        Func<string, ulong[], float[], IEnumerable<(string Name, ulong[] Dims, float[] Values)>?>? reshape = null, Func<string, bool>? typed = null)
    {
        var bytes = File.ReadAllBytes(from);
        int at = 8;
        ulong U64() { ulong v = BitConverter.ToUInt64(bytes, at); at += 8; return v; }
        uint U32() { uint v = BitConverter.ToUInt32(bytes, at); at += 4; return v; }
        string Str() { int n = checked((int)U64()); string s = System.Text.Encoding.UTF8.GetString(bytes, at, n); at += n; return s; }
        void Skip(uint kind)
        {
            switch (kind)
            {
                case 0 or 1 or 7: at += 1; break;
                case 2 or 3: at += 2; break;
                case 4 or 5 or 6: at += 4; break;
                case 8: Str(); break;
                case 9:
                    uint item = U32();
                    ulong count = U64();
                    for (ulong i = 0; i < count; i++)
                    {
                        Skip(item);
                    }

                    break;
                default: at += 8; break;
            }
        }

        ulong tensors = U64(), keys = U64();
        int metadata = at;
        for (ulong i = 0; i < keys; i++)
        {
            Str();
            Skip(U32());
        }

        int metadataEnd = at;
        var infos = new List<(string Name, ulong[] Dims, uint Type)>();
        for (ulong i = 0; i < tensors; i++)
        {
            string name = Str();
            var dims = new ulong[U32()];
            for (int d = 0; d < dims.Length; d++)
            {
                dims[d] = U64();
            }

            uint kind = U32();
            U64();
            infos.Add((name, dims, kind));
        }

        using var file = GgufFile.Open(from);
        var data = new List<(string Name, ulong[] Dims, byte[] Bytes, uint Kind)>();
        foreach (var (name, dims, kind) in infos)
        {
            if (kind != 0)
            {
                data.Add((name, dims, file.ReadStored(name), kind));
                continue;
            }

            var values = file.Read(name);
            foreach (var (part, partDims, partValues) in reshape?.Invoke(name, dims, values) ?? [(name, dims, values)])
            {
                bool written = partDims.Length >= 2 && (typed?.Invoke(part) ?? true) && type.ByteCount(2 * (long)partDims[0]) == 2 * type.ByteCount((long)partDims[0]);
                byte[] stored = written ? new byte[type.ByteCount(partValues.Length)] : System.Runtime.InteropServices.MemoryMarshal.AsBytes(partValues.AsSpan()).ToArray();
                if (written)
                {
                    type.Write(partValues, stored);
                }

                data.Add((part, partDims, stored, written ? id : 0u));
            }
        }

        using var output = File.Create(to);
        using var w = new BinaryWriter(output);
        w.Write(bytes, 0, 8);
        w.Write((ulong)data.Count);
        w.Write(keys + (ulong)(added?.Count ?? 0));
        w.Write(bytes, metadata, metadataEnd - metadata);
        foreach (var (key, value) in added ?? [])
        {
            var utf8 = System.Text.Encoding.UTF8.GetBytes(key);
            w.Write((ulong)utf8.Length);
            w.Write(utf8);
            w.Write(4u);
            w.Write(value);
        }

        ulong offset = 0;
        for (int i = 0; i < data.Count; i++)
        {
            var (name, dims, _, _) = data[i];
            var utf8 = System.Text.Encoding.UTF8.GetBytes(name);
            w.Write((ulong)utf8.Length);
            w.Write(utf8);
            w.Write((uint)dims.Length);
            foreach (ulong d in dims)
            {
                w.Write(d);
            }

            w.Write(data[i].Kind);
            w.Write(offset);
            offset = (offset + (ulong)data[i].Bytes.Length + 31) / 32 * 32;
        }

        w.Flush();
        output.Write(new byte[(32 - output.Position % 32) % 32]);
        foreach (var (_, _, stored, _) in data)
        {
            output.Write(stored);
            output.Write(new byte[(32 - stored.Length % 32) % 32]);
        }
    }

    // The tiny Qwen3 GGUF fixture (q8_0 weights) prepared and loaded through the built-in families, each part found by the
    // file's own names: its projections kept as q8_0, their values the Hugging Face twin's, its tokenizer the twin's ids,
    // generating; written as q4_k too.
    internal static void GgufQwen3Loads(Device device)
    {
        CpuOnly(device);
        string cache = TempFolder();
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string folder = GgufModel.Prepare(Path.Combine(DataFolder(), "gguf", "tiny-qwen3-q8.gguf"), cache, families);
            string twin = Path.Combine(DataFolder(), "gguf", "tiny-qwen3-q8-hf");
            using var gguf = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families, ChatTemplateReader = JinjaChatTemplate.Reader });
            using var hf = PretrainedModel.Load(twin, new PretrainedOptions { Device = device, Families = families });
            Check(gguf.Architecture.Names.Contains("Qwen3ForCausalLM") && !gguf.Notes.Any(n => n.Contains("pre-tokenizer", StringComparison.Ordinal)),
                $"the family and the pre-tokenizer found by the file's own names: {string.Join("; ", gguf.Notes)}");
            // Its chat template the file's own (tokenizer.chat_template), read by the reader handed over; none without one.
            using (var file = GgufFile.Open(Path.Combine(DataFolder(), "gguf", "tiny-qwen3-q8.gguf")))
            {
                string? own = file.Get<string?>("tokenizer.chat_template", null);
                Check(own is not null && gguf.ChatTemplate is JinjaChatTemplate template && template.Source == own && hf.ChatTemplate is null,
                    "the file's own chat template read by the reader handed over (and none read without one)");
            }

            var projections = Linears(gguf.Network).Where(l => l.TiedTo is null).ToList();
            Check(projections.Count > 0 && projections.All(l => l.Stored?.Type == Idrak.Types.Q8_0.Type),
                $"every projection kept as stored, q8_0: {string.Join(", ", projections.Select(l => l.Stored?.Type.Name ?? "float32"))}");
            using var reader = SafeTensorsReader.Open(Path.Combine(twin, "model.safetensors"));
            var q = projections[0].Stored!.ToArray();
            var expected = reader.Read("model.layers.0.self_attn.q_proj.weight");
            double worst = 0;
            for (int i = 0; i < q.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(q[i] - expected[i]));
            }

            Check(q.Length == expected.Length && worst < 1e-6, $"the first projection's values are the twin's: worst difference {worst}");
            const string text = "hello world, the tokenizer reads 123 numbers";
            Check(gguf.Tokenizer!.Encode(text).SequenceEqual(hf.Tokenizer!.Encode(text)), "the file's tokenizer gives the twin's ids");
            var options = new Idrak.Abstraction.Generation.GenerationOptions { TopK = 1, NumPredict = 6, Seed = 1 };
            _ = new TextGenerator(gguf.Network, gguf.Tokenizer, 64).Generate("hello", options);

            // The other fixtures, each by its own names: its query and key projections and norm gains as its twin's, its
            // tokenizer's ids, generating (Gemma 3's RoPE scaling, linear, read by the method's own name).
            foreach (string name in new[] { "tiny-llama", "tiny-gemma", "tiny-gemma2", "tiny-gemma3" })
            {
                string other = GgufModel.Prepare(Path.Combine(DataFolder(), "gguf", name + ".gguf"), cache, families);
                string otherTwin = Path.Combine(DataFolder(), "gguf", name + "-hf");
                using var store = GgufModel.OpenTensors(other, families);
                using var twinStore = SafeTensorsReader.Open(Directory.GetFiles(otherTwin, "*.safetensors").Single());
                foreach (string tensor in new[] { "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight", "model.layers.0.input_layernorm.weight" })
                {
                    var a = store.Read(tensor);
                    var b = twinStore.Read(tensor);
                    double most = 0;
                    for (int i = 0; i < Math.Min(a.Length, b.Length); i++)
                    {
                        most = Math.Max(most, Math.Abs(a[i] - b[i]));
                    }

                    Check(a.Length == b.Length && most < 1e-3, $"{name}: {tensor} differs from the twin's by {most}");
                }

                using var otherModel = PretrainedModel.Load(other, new PretrainedOptions { Device = device, Families = families });
                using var otherHf = PretrainedModel.Load(otherTwin, new PretrainedOptions { Device = device, Families = families });
                Check(otherModel.Tokenizer!.Encode(text).SequenceEqual(otherHf.Tokenizer!.Encode(text)), $"{name}: the file's tokenizer gives the twin's ids");
                _ = new TextGenerator(otherModel.Network, otherModel.Tokenizer, 64).Generate("hello", options);
                Console.WriteLine($"  {name}.gguf: a {otherModel.Architecture.Names[0]} by its own names, its tensors and token ids the twin's, generating");
            }

            using var written = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families, Weights = Idrak.Types.Q4_K.Type });
            var rewritten = Linears(written.Network).Where(l => l.TiedTo is null).ToList();
            Check(rewritten.All(l => l.Stored is { } s && (s.Type == Idrak.Types.Q4_K.Type || s.Shape[1] % 256 != 0 && s.Type == Idrak.Types.Q8_0.Type)),
                $"written as q4_k where its rows are whole blocks: {string.Join(", ", rewritten.Select(l => l.Stored?.Type.Name ?? "float32"))}");
            Console.WriteLine($"  tiny-qwen3-q8.gguf: {projections.Count} projections as q8_0, the twin's values and token ids, generating; written as {string.Join("/", rewritten.Select(l => l.Stored!.Type.Name).Distinct())}");
        }
        finally
        {
            Directory.Delete(cache, recursive: true);
        }
    }

    internal static void EvaluationMetrics(Device device)
    {
        _ = device;
        Check(TuningMetrics.FinalNumber("so 4 * 3 = 12\n#### 1,200") == 1200m && TuningMetrics.FinalNumber("The answer is $8.") == 8m
              && TuningMetrics.FinalNumber("-3.5 then 7") == 7m && TuningMetrics.FinalNumber("none") is null, "final numbers");
        static double Score(string metric, string answer, string reference) => new AnswerMatchMetric(metric).Score(answer, reference).Value;
        Check(Score(TuningMetrics.NumberMatch, "Tom gets 20 - 12 = $8 back.", "20-12=8\n#### 8") == 1
              && Score(TuningMetrics.NumberMatch, "#### 9", "#### 8") == 0, "number");
        Check(Score(TuningMetrics.ExactMatch, "  Paris. ", "paris") == 1 && Score(TuningMetrics.ContainsMatch, "It is Paris, France", "paris") == 1, "exact, contains");
        Check(Math.Abs(Score(TuningMetrics.WordF1, "the cat sat", "the cat ran") - 2.0 / 3) < 1e-9 && Score(TuningMetrics.WordF1, "dog", "cat") == 0, "f1");
    }

    internal static void GgufChatTemplateFallbacks(Device device)
    {
        _ = device;
        var root = Directory.CreateTempSubdirectory("idrak-gguf-template-");
        try
        {
            // A GGUF tokenizer of these tokens and its own template, prepared: the chat template written, and the notes.
            var notes = new List<string>();
            List<KeyValuePair<string, object>> metadata =
                [new("tokenizer.ggml.model", "gpt2"), new("tokenizer.ggml.tokens", new[] { "a", "b", "<|im_start|>", "<|im_end|>" }), new("tokenizer.chat_template", "{{ 'own' }}")];
            string folder = PrepareGgufTokenizer(root.FullName, "t0", metadata, notes, Idrak.Text.Plugins.BuiltInFamilies.All);
            string? written = (string?)JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "tokenizer_config.json")))!["chat_template"];
            Check(written == "{{ 'own' }}" && notes.Count == 0, $"a file's own template is kept, no fallback asked: {written}; {string.Join("; ", notes)}");

            // Without one: the library's ChatML for ChatML's tokens, else the families' own (Llama 3's), else none.
            int count = 1;
            (string? Template, List<string> Notes, string Folder) Prepared(string[] tokens, IFamilyProvider? families)
            {
                var noted = new List<string>();
                string made = PrepareGgufTokenizer(root.FullName, $"t{count++}", [new("tokenizer.ggml.model", "gpt2"), new("tokenizer.ggml.tokens", tokens)], noted, families);
                return ((string?)JsonNode.Parse(File.ReadAllText(Path.Combine(made, "tokenizer_config.json")))!["chat_template"], noted, made);
            }

            var builtIn = Idrak.Text.Plugins.BuiltInFamilies.All;
            string[] chatMl = ["a", "b", "<|im_start|>", "<|im_end|>"], llama3 = ["a", "b", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"];
            var (chat, chatNotes, _) = Prepared(chatMl, builtIn);
            Check(chat == GgufModel.ChatML && chatNotes.Any(n => n.Contains("the library's ChatML", StringComparison.Ordinal)), $"ChatML's tokens: {string.Join("; ", chatNotes)}");
            var (llama, llamaNotes, _) = Prepared(llama3, builtIn);
            Check(llama == Idrak.Text.Plugins.Llama.LlamaArchitectures.ChatTemplateText && llamaNotes.Any(n => n.Contains("its family's fallback", StringComparison.Ordinal)),
                $"Llama 3's tokens, through the families: {string.Join("; ", llamaNotes)}");
            Check(Prepared([.. chatMl, .. llama3[2..]], builtIn).Template == GgufModel.ChatML, "both: the library's ChatML, asked first");
            var (none, why, _) = Prepared(llama3, null);
            Check(none is null && why.Any(n => n.Contains("no fallback", StringComparison.Ordinal) && n.Contains("chat is not available", StringComparison.Ordinal)),
                $"no families handed over: no template, as a folder without one: {string.Join("; ", why)}");
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }
}
