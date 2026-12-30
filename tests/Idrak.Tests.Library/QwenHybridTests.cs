// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Text;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Text.Plugins.Qwen;

// Qwen3.5 and Qwen4 (their text models): tiny random checkpoints in the published layout against transformers' logits, a pass at a
// time and cached; the same with every matrix stored in a type (stacked experts and the parts of the n-gram table included)
// against the values it stores; experts and layers off the device; and the matrices a checkpoint keeps inside larger tensors.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] QwenHybridGroup =
    [
        ("qwen hybrid: matrices inside larger tensors (an expert of a stack, rows in turns) are read alone, as values, transposed, as bfloat16 and as the stored bytes of any type with their scales, and are placed in the file; wrong ones are refused", SlicedStore),
        ("qwen hybrid: Qwen4, Qwen3.5 and its mixture of experts give transformers' logits from checkpoints in the published layout; what is left unread is noted", d => OnKernels(d, HybridReference)),
        ("qwen hybrid: cached decoding gives the full pass's logits, one token at a time, in pieces and from a saved position", d => OnKernels(d, HybridCached)),
        ("qwen hybrid: recorded decoding steps, the experts routed on the device and the n-gram rows written before each replay, give the logits of steps run as they are", d => OnKernels(d, HybridRecorded)),
        ("qwen hybrid: checkpoints with every matrix, stack and table part in a type (q8_0, q4_0, q4_k, iq2_xxs, a made-up one) stay in it and give the logits of the values they store", d => OnKernels(d, HybridStored)),
        ("qwen hybrid: experts and layers off the device, read on first use, the table in memory: the logits of the model held whole", HybridPlaced),
        ("qwen hybrid: a deferred model names its weights and tables as the checkpoint does, and the slices put its stacks together again", HybridDeferred),
        ("qwen hybrid: GGUF files as llama.cpp's converter writes them (joined projections, value heads in turns, one n-gram table with its hashes) give transformers' logits, whole and cached", d => OnKernels(d, HybridGguf)),
        ("qwen hybrid: GGUF files with their matrices in a type (q8_0, a made-up one) keep it, joined projections and experts included, and give the logits of the values they store", d => OnKernels(d, HybridGgufStored)),
        ("qwen hybrid: GGUF names, joined tensors and pre-tokenizers are the family's; files that cannot be read as it are refused", HybridGgufMapping),
        ("qwen hybrid: a model read from a GGUF file is saved, converted and adapted as its family's checkpoints are (heads, stacks, taps, hashes, config.json), tensor for tensor, or refused with the reason", HybridGgufSaved),
        ("qwen hybrid: configurations as published give their specs and the published n-gram hashes; what is not read is refused", HybridConfigurations),
    ];

    private static string HybridModel(string name) => TestData($"plugins/qwen-hybrid/{name}");

    private static readonly string[] HybridModels = ["tiny-qwen4", "tiny-qwen35", "tiny-qwen35-moe"];

    private static JsonObject HybridJson(string folder, string file) => (JsonObject)JsonNode.Parse(File.ReadAllText(Path.Combine(folder, file)))!;

    private static int[] HybridIds(string name) => [.. HybridJson(HybridModel(name), "reference.json")["ids"]!.AsArray().Select(v => (int)v!)];

    private static float[] HybridLogits(PretrainedModel model, int[] ids, Device device)
    {
        using var input = PartInput(ids, device);
        using var logits = model.Network.Predict(input);
        return logits.ToArray();
    }

    // The logits of ids fed in pieces to a context.
    private static float[] HybridFed(PretrainedModel model, int[] ids, Device device, DecodingContext context, params int[] pieces)
    {
        var logits = new List<float>();
        using var noGrad = Autograd.NoGrad();
        foreach (int piece in pieces)
        {
            using var scope = new TensorScope();
            logits.AddRange(model.Network.ForwardCached(PartInput(ids.AsSpan(context.Length, piece).ToArray(), device), context).ToArray());
        }

        return [.. logits];
    }

    // ---------------------------------------------------------------------------------------------- files

    private readonly record struct RawTensor(string Name, string DType, int[] Shape, byte[] Bytes);

    // A safetensors file of bytes as given: the library's writer keeps a stack in float32, and other tools do not.
    private static void WriteRawTensors(string path, IReadOnlyList<RawTensor> tensors)
    {
        var header = new JsonObject();
        long at = 0;
        foreach (var tensor in tensors)
        {
            header[tensor.Name] = new JsonObject
            {
                ["dtype"] = tensor.DType, ["shape"] = new JsonArray([.. tensor.Shape.Select(d => (JsonNode)d)]), ["data_offsets"] = new JsonArray(at, at + tensor.Bytes.Length),
            };
            at += tensor.Bytes.Length;
        }

        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString()), length = new byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(length, json.Length);
        using var file = File.Create(path);
        file.Write(length);
        file.Write(json);
        foreach (var tensor in tensors)
        {
            file.Write(tensor.Bytes);
        }
    }

    private static byte[] Bytes(float[] values) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    // The transpose of a matrix [n, k].
    private static float[] HybridTurned(float[] values, int n, int k)
    {
        var turned = new float[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            turned[i % k * n + i / k] = values[i];
        }

        return turned;
    }

    // Values as the type's blocks, whatever its rows are: how the library itself encodes them, as one row.
    private static byte[] Encoded(ElementType type, float[] values)
    {
        using var stream = new MemoryStream();
        using (var writer = new PieceWriter(stream))
        {
            WeightEncoding.Write(writer, SavedTensor.From("values", [1, values.Length], () => values), type);
        }

        return stream.ToArray();
    }

    private static float[] Decoded(ElementType type, byte[] bytes, int count)
    {
        var values = new float[count];
        WeightEncoding.Decode(type, bytes, values);
        return values;
    }

    // The checkpoint with each matrix stored in the type where its rows are whole blocks (a stack's too, and a part of a table whose
    // blocks fill it whole), and the same with the values those hold as float32. How many tensors took the type.
    private static int WriteTyped(string source, ElementType type, string typedFolder, string plainFolder)
    {
        var typed = new List<RawTensor>();
        var plain = new List<RawTensor>();
        int held = 0;
        using ITensorStore reader = SafeTensorsReader.Open(source);
        foreach (string name in reader.Names)
        {
            int[] shape = reader.ShapeOf(name);
            float[] values = reader.Read(name);
            bool whole = shape.Length >= 2 && WeightEncoding.WholeRows(type, shape[^1])
                || name.Contains(".shard_", StringComparison.Ordinal) && WeightEncoding.WholeRows(type, values.Length);
            if (whole)
            {
                byte[] bytes = Encoded(type, values);
                typed.Add(new(name, SafeTensorsWriter.DTypeOf(type).Name, shape, bytes));
                values = Decoded(type, bytes, values.Length);
                held++;
            }
            else
            {
                typed.Add(new(name, "F32", shape, Bytes(values)));
            }

            plain.Add(new(name, "F32", shape, Bytes(values)));
        }

        foreach (var (folder, tensors) in new[] { (typedFolder, typed), (plainFolder, plain) })
        {
            Directory.CreateDirectory(folder);
            File.Copy(Path.Combine(source, "config.json"), Path.Combine(folder, "config.json"), overwrite: true);
            WriteRawTensors(Path.Combine(folder, "model.safetensors"), tensors);
        }

        return held;
    }

    // tiny-qwen4 eight times as wide (every dimension that is a width), of random values: rows of 256 values for the types of long blocks.
    private static void WriteWide(string folder)
    {
        string source = HybridModel("tiny-qwen4");
        const int Layers = 3, Wider = 8;
        var config = HybridJson(source, "config.json");
        var text = (JsonObject)config["text_config"]!;
        foreach (string key in new[] { "hidden_size", "head_dim", "linear_key_head_dim", "linear_value_head_dim", "moe_intermediate_size", "shared_expert_intermediate_size", "ple_embed_dim", "indexer_head_dim" })
        {
            text[key] = (int)text[key]! * Wider;
        }

        text["num_hidden_layers"] = Layers;
        text["ple_layer_ids"] = new JsonArray(2);
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString());
        var tensors = new List<RawTensor>();
        using ITensorStore reader = SafeTensorsReader.Open(source);
        foreach (string name in reader.Names.Where(n => !Enumerable.Range(Layers, 6).Any(i => n.Contains($".layers.{i}.", StringComparison.Ordinal))))
        {
            int[] shape = [.. reader.ShapeOf(name).Select(d => d % Wider == 0 ? d * Wider : d)];
            var random = new Random(name.Aggregate(17, (hash, c) => unchecked(hash * 31 + c)));
            bool gain = name.Contains("norm", StringComparison.Ordinal), own = name.EndsWith("A_log", StringComparison.Ordinal);
            float scale = gain ? 0.2f : shape.Length == 1 || name.Contains("embed", StringComparison.Ordinal) ? 1f : 2f / MathF.Sqrt(shape[^1]);
            float[] values = RandomArray(random, shape.Aggregate(1, (a, b) => a * b), scale);
            tensors.Add(new(name, "F32", shape, Bytes(own ? [.. values.Select(v => MathF.Abs(v) + 0.1f)] : values)));
        }

        WriteRawTensors(Path.Combine(folder, "model.safetensors"), tensors);
    }

    // ---------------------------------------------------------------------------------------------- slices

    // Runs a test and checks that every operation ran on the device's kernels: one that took the host fallback gives the same
    // values, slowly.
    private static void OnKernels(Device device, Action<Device> run)
    {
        var fallbacks = new HostFallbacks(device.Backend.Kind);
        using (Telemetry.Subscribe(fallbacks))
        {
            run(device);
        }

        string[] host = [.. fallbacks.Events.GroupBy(e => e.Operation).Select(g => $"{g.Key} {g.Count()}")];
        Check(device.Type == DeviceType.Cpu || host.Length == 0, $"{device} took the host fallback for {string.Join(", ", host)}");
    }

    internal static void SlicedStore(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(SlicedStore)))
        {
            return;
        }

        string folder = TempFolder();
        var madeUp = MadeUpTableType();
        ElementTypes.Register(madeUp);
        try
        {
            const int Stack = 3, Rows = 8, Columns = 32;
            int[] shape = [Stack, Rows, Columns];
            float[] values = RandomArray(new Random(91), Stack * Rows * Columns);
            TensorSlice[] slices =
            [
                TensorSlice.Rows("one", "stack", shape, Rows, Rows),                                     // the second matrix of the stack
                TensorSlice.Turns("even", "stack", shape, 4, 0, 2), TensorSlice.Turns("odd", "stack", shape, 4, 1, 2),
            ];
            foreach (string typeName in new[] { "float32", "bfloat16", "q8_0", "q4_0", madeUp.Name })
            {
                var type = ElementTypes.Get(typeName);
                byte[] stored = Encoded(type, values);
                float[] held = Decoded(type, stored, values.Length);
                string path = Path.Combine(folder, $"{typeName}.safetensors");
                WriteRawTensors(path, [new("stack", SafeTensorsWriter.DTypeOf(type).Name, shape, stored), new("other", "F32", [2], Bytes([1f, 2f]))]);
                using var shown = new SlicedTensorStore(SafeTensorsReader.Open(path), slices);
                Check(shown.Names.Order(StringComparer.Ordinal).SequenceEqual(["even", "odd", "one", "other"]) && !shown.Contains("stack") && shown.Inner.Contains("stack"),
                    $"{typeName}: the names shown are {string.Join(", ", shown.Names)}");
                Check(shown.Read("other") is [1f, 2f], $"{typeName}: a tensor of the store's own");
                int rowBytes = checked((int)type.ByteCount(Columns));
                foreach (var slice in slices)
                {
                    int rows = slice.Shape[0];
                    float[] expected = [.. Enumerable.Range(0, rows).SelectMany(r => held.AsSpan((int)slice.RowOf(r) * Columns, Columns).ToArray())];
                    byte[] bytes = [.. Enumerable.Range(0, rows).SelectMany(r => stored.AsSpan((int)slice.RowOf(r) * rowBytes, rowBytes).ToArray())];
                    string what = $"{typeName}, {slice.Name} ({slice.Describe()})";
                    AssertClose(expected, shown.Read(slice.Name), 0f, what);
                    AssertClose(HybridTurned(expected, rows, Columns), shown.ReadTransposed(slice.Name), 0f, $"{what}, transposed");
                    var part = new float[5 * Columns];
                    Check(shown.ReadRows(slice.Name, 2, 5, part), $"{what}: rows of it");
                    AssertClose(expected[(2 * Columns)..(7 * Columns)], part, 0f, $"{what}, rows 2 to 6");

                    var typed = (IStoredWeightStore)shown;
                    if (typed.StoredTypeOf(slice.Name) is { } kept)
                    {
                        var read = new byte[rows * rowBytes];
                        Check(kept.Name == typeName && typed.ReadStored(slice.Name, read) && read.AsSpan().SequenceEqual(bytes), $"{what}: its stored bytes");
                        read = new byte[3 * rowBytes];
                        Check(typed.ReadStoredRows(slice.Name, 3, 3, read) && read.AsSpan().SequenceEqual(bytes.AsSpan(3 * rowBytes, 3 * rowBytes)), $"{what}: the stored bytes of rows 3 to 5");
                    }
                    else
                    {
                        Check(typeName is "float32" or "bfloat16", $"{what}: it is not read as stored");
                    }

                    if (typeName == "bfloat16")
                    {
                        var bits = new ushort[rows * Columns];
                        Check(shown.ReadBFloat16(slice.Name, false, bits, Columns) && System.Runtime.InteropServices.MemoryMarshal.AsBytes(bits.AsSpan()).SequenceEqual(bytes), $"{what}: its bfloat16 values");
                        var turned = new ushort[Columns * (rows + 1)];
                        Check(shown.ReadBFloat16(slice.Name, true, turned, rows + 1), $"{what}: its bfloat16 values, transposed");
                        Check(Enumerable.Range(0, rows).All(r => Enumerable.Range(0, Columns).All(c => turned[c * (rows + 1) + r] == bits[r * Columns + c])), $"{what}: transposed at a stride");
                    }

                    var place = shown.Locate(slice.Name, out string? why);
                    if (slice.OneRun && place is { } at)
                    {
                        byte[] file = File.ReadAllBytes(path);
                        Check(file.AsSpan(checked((int)at.Offset), checked((int)at.Length)).SequenceEqual(bytes), $"{what}: its place in the file");
                    }
                    else
                    {
                        Check(!string.IsNullOrEmpty(why), $"{what}: no place and no reason");
                        Check(!slice.OneRun || typeName == "bfloat16", $"{what} has no place in the file: {why}");
                    }
                }
            }

            // Whole numbers with a scale a tensor's last axes share: each slice has its own of them.
            string scaled = Path.Combine(folder, "scaled.safetensors");
            byte[] codes = [.. Enumerable.Range(0, Stack * Rows * Columns).Select(i => (byte)(sbyte)(i * 37 % 255 - 127))];
            float[] scales = [.. Enumerable.Range(0, Stack * Rows).Select(i => 0.01f * (i + 1))];
            WriteRawTensors(scaled, [new("stack.weight", "I8", shape, codes), new("stack.weight_scale", "F32", [Stack, Rows, 1], Bytes(scales))]);
            using (var reader = SafeTensorsReader.Open(scaled))
            {
                using var shown = new SlicedTensorStore(reader, [.. slices.Select(s => s with { Stored = "stack.weight" })], ownsInner: false);
                float[] whole = reader.Read("stack.weight");
                AssertClose([.. codes.Select((c, i) => (sbyte)c * scales[i / Columns])], whole, 1e-6f, "the scaled stack");
                foreach (var slice in slices)
                {
                    float[] expected = [.. Enumerable.Range(0, slice.Shape[0]).SelectMany(r => whole.AsSpan((int)slice.RowOf(r) * Columns, Columns).ToArray())];
                    AssertClose(expected, shown.Read(slice.Name), 0f, $"scaled, {slice.Name}");
                    if (((IStoredWeightStore)shown).ScalingOf(slice.Name) is { } scaling)
                    {
                        AssertClose([.. Enumerable.Range(0, slice.Shape[0]).Select(r => scales[slice.RowOf(r)])], scaling.Scales, 0f, $"scaled, {slice.Name}: its own scales");
                    }
                    else
                    {
                        throw new Exception($"scaled, {slice.Name}: no scales of its own");
                    }
                }
            }

            string any = Path.Combine(folder, "float32.safetensors");
            void Refused(string contains, params TensorSlice[] wrong)
            {
                using var reader = SafeTensorsReader.Open(any);
                string message = Failure<InvalidDataException>(() => new SlicedTensorStore(reader, wrong, ownsInner: false).Dispose()).Message;
                Check(message.Contains(contains, StringComparison.Ordinal), $"'{message}' does not say '{contains}'");
            }

            Refused("does not have", TensorSlice.Rows("a", "none", shape, 0, 1));
            Refused("which the checkpoint stores as [3, 8, 32]", TensorSlice.Rows("a", "stack", [3, 8, 16], 0, 1));
            Refused("is not rows of 'stack'", TensorSlice.Rows("a", "stack", shape, Stack * Rows - 1, 2));
            Refused("Two tensors are named 'other'", TensorSlice.Rows("other", "stack", shape, 0, 1));
            Check(Failure<ArgumentException>(() => TensorSlice.Turns("a", "stack", shape, 5, 0, 2)).Message.Contains("24 rows", StringComparison.Ordinal), "rows that are not whole turns");
        }
        finally
        {
            ElementTypes.Unregister(madeUp.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    // ---------------------------------------------------------------------------------------------- against transformers

    internal static void HybridReference(Device device)
    {
        var faults = new FaultList();
        foreach (string name in HybridModels)
        {
            faults.Try(name, () =>
            {
                var reference = HybridJson(HybridModel(name), "reference.json");
                float[] expected = [.. reference["logits"]!.AsArray().SelectMany(row => row!.AsArray().Select(v => (float)v!))];
                using var model = PretrainedModel.Load(HybridModel(name), new PretrainedOptions { Device = device });
                // Its float64 values. A step of these random models can lose digits of float32 (transformers' own is off by 2e-4 of the
                // largest logit there), so the bound is a share of that.
                AssertClose(expected, HybridLogits(model, HybridIds(name), device), 5e-4f * expected.Max(MathF.Abs), $"{name} against transformers {reference["transformers"]}");
                bool nested = name != "tiny-qwen35-moe";
                Check(model.Notes.Any(n => n.Contains("the vision tower is left unread (1 tensors, model.visual.*)", StringComparison.Ordinal)) == nested
                      && model.Notes.Any(n => n.Contains("multi-token prediction is left unread (2 tensors, mtp.*)", StringComparison.Ordinal)) == nested
                      && !model.Notes.Any(n => n.Contains("unused", StringComparison.OrdinalIgnoreCase)), $"{name}, its notes: {string.Join(" | ", model.Notes)}");
                Check(model.Vision is null, $"{name}: a text model");
                if (reference["ngrams"] is { } hashes)
                {
                    var spec = model.Spec.TokenMemory!;
                    var (multipliers, sizes, offsets) = new HashedNgrams(model.Spec.Vocabulary, spec.Int("longest"), spec.Int("headsPerRun"), spec.Int("rows"), spec.Int("multiple"), 1234, 0, 0).Hashes;
                    long[] Of(string key) => [.. hashes[key]!.AsArray().Select(v => (long)v!)];
                    Check(multipliers.SequenceEqual(Of("layer_multipliers")) && sizes.SequenceEqual(Of("ngram_heads_vocab_sizes")) && offsets.SequenceEqual(Of("ngram_heads_offsets")), "the first table's hashes");
                }
            });
        }

        faults.Throw();
    }

    internal static void HybridCached(Device device)
    {
        var faults = new FaultList();
        foreach (string name in HybridModels)
        {
            int[] ids = HybridIds(name);
            using var model = PretrainedModel.Load(HybridModel(name), new PretrainedOptions { Device = device });
            float[] full = HybridLogits(model, ids, device);
            int vocabulary = model.Spec.Vocabulary;
            foreach (int[] pieces in new int[][] { [.. Enumerable.Repeat(1, ids.Length)], [ids.Length], [7, 1, 1, 13, 2, 16] })
            {
                string what = $"{name}, cached in pieces of {string.Join(", ", pieces)}";
                faults.Try(what, () =>
                {
                    using var context = new DecodingContext(device, 1, 64);
                    AssertClose(full, HybridFed(model, ids, device, context, pieces), 1e-3f, what);
                });
            }

            faults.Try($"{name}, from a saved position", () =>
            {
                using var context = new DecodingContext(device, 1, 64);
                HybridFed(model, ids, device, context, 12);
                context.SaveStates();
                HybridFed(model, ids, device, context, 1, 9);
                context.Truncate(12);
                AssertClose(full[(12 * vocabulary)..], HybridFed(model, ids, device, context, 1, 20, 7), 1e-3f, $"{name}, from a saved position again");
            });
        }

        faults.Throw();
    }

    internal static void HybridRecorded(Device device)
    {
        var faults = new FaultList();
        foreach (string name in HybridModels)
        {
            faults.Try(name, () =>
            {
                using var model = PretrainedModel.Load(HybridModel(name), new PretrainedOptions { Device = device });
                HybridSteps(name, model, HybridIds(name), device);
            });
        }

        faults.Throw();
    }

    // Steps of a model run as they are and replayed, in a context its key selector reads whole.
    private static void HybridSteps(string what, PretrainedModel model, int[] ids, Device device)
    {
        int capacity = model.Network.Descendants().OfType<CompressedKeySelector>().Select(s => s.Budget).DefaultIfEmpty(ids.Length).Min();
        int[] fed = ids[..Math.Min(ids.Length, capacity)];
        float[] direct = SteppedLogits(model.Network, model.Spec.Vocabulary, fed, 1, 3, capacity, device, record: false, out _);
        float[] replayed = SteppedLogits(model.Network, model.Spec.Vocabulary, fed, 1, 3, capacity, device, record: true, out var step);
        AssertClose(direct, replayed, 1e-4f * Math.Max(1f, direct.Max(MathF.Abs)), $"{what}: replayed steps");
        bool records = device.Backend.SupportsGraphs && (model.Spec.Experts == 0 || device.Backend.RoutesExperts && MixtureOfExperts.RoutesOnDevice);
        Check(step!.IsRecorded == records, $"{what}: the step is {(step.IsRecorded ? "" : "not ")}recorded ({step.FailureReason})");
    }

    // ---------------------------------------------------------------------------------------------- stored types

    internal static void HybridStored(Device device)
    {
        string folder = TempFolder();
        var madeUp = MadeUpTableType();
        ElementTypes.Register(madeUp);
        var faults = new FaultList();
        try
        {
            string wide = Path.Combine(folder, "wide");
            WriteWide(wide);
            foreach (var (source, types) in new[] { (HybridModel("tiny-qwen4"), new[] { "q8_0", "q4_0", madeUp.Name }), (HybridModel("tiny-qwen35"), [madeUp.Name]), (wide, ["q4_k", "iq2_xxs", madeUp.Name]) })
            {
                foreach (string type in types)
                {
                    string what = $"{Path.GetFileName(source)}, {type}";
                    faults.Try(what, () =>
                    {
                        string typed = Path.Combine(folder, "typed"), plain = Path.Combine(folder, "plain");
                        int held = WriteTyped(source, ElementTypes.Get(type), typed, plain);
                        int[] ids = HybridIds("tiny-qwen4");
                        using var original = PretrainedModel.Load(plain, new PretrainedOptions { Device = device });
                        float[] expected = HybridLogits(original, ids, device);
                        using var kept = PretrainedModel.Load(typed, new PretrainedOptions { Device = device, KeepPacked = true });
                        AssertClose(expected, HybridLogits(kept, ids, device), 5e-3f * Math.Max(1f, expected.Max(MathF.Abs)), $"{what}: {held} tensors against their values in float32");

                        // Every expert's matrices stay in the type.
                        var experts = NamedLinears(kept.Network).Where(l => l.Path.Contains(".experts.", StringComparison.Ordinal)).ToList();
                        var expanded = experts.Where(l => l.Layer.PackedWeight is null).Select(l => l.Path).ToList();
                        Check(experts.Count == (kept.Spec.Experts == 0 ? 0 : 3 * kept.Spec.Experts * kept.Spec.Layers) && expanded.Count == 0, $"{what}: {expanded.Count} of {experts.Count} expert matrices are expanded, {string.Join(", ", expanded.Take(3))}");
                        if (kept.StoredTables().Count > 0)
                        {
                            using var inMemory = PretrainedModel.Load(typed, new PretrainedOptions { Device = device, KeepPacked = true, RowTables = RowTables.Memory });
                            Check(inMemory.StoredTables().All(t => t.Table.Format.Contains(type, StringComparison.Ordinal)), $"{what}: the table is held as {inMemory.StoredTables()[0].Table.Format}");
                            AssertClose(HybridLogits(kept, ids, device), HybridLogits(inMemory, ids, device), 1e-4f, $"{what}, the table in memory");

                            // A type named for the table is no reason to hold it when its file stores it so; another one is.
                            foreach (var (named, inFile) in new[] { (type, true), ("bfloat16", false) })
                            {
                                using var chosen = PretrainedModel.Load(typed, new PretrainedOptions { Device = device, KeepPacked = true, WeightTypes = $"memory={named}" });
                                Check(chosen.StoredTables().All(t => t.Table.HeldBytes == 0 == inFile), $"{what}, {named} named for the table: it is {chosen.StoredTables()[0].Table.Format}");
                            }
                        }

                        using var context = new DecodingContext(device, 1, 64);
                        AssertClose(expected, HybridFed(kept, ids, device, context, 9, 1, 1, 29), 5e-3f * Math.Max(1f, expected.Max(MathF.Abs)), $"{what}, cached");
                        HybridSteps(what, kept, ids, device);
                    });
                }
            }

            faults.Throw();
        }
        finally
        {
            ElementTypes.Unregister(madeUp.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    // ---------------------------------------------------------------------------------------------- GGUF

    // The checkpoints as llama.cpp's own converter wrote them in bfloat16; its format holds one n-gram table, so that model has one
    // and a reference of its own.
    private static readonly string[] HybridGgufModels = ["tiny-qwen35", "tiny-qwen35-moe", "tiny-qwen4"];

    private static string HybridGgufFile(string name) => TestData($"plugins/qwen-hybrid/gguf/{name}.gguf");

    private static JsonObject HybridGgufReference(string name) => name == "tiny-qwen4" ? HybridJson(TestData("plugins/qwen-hybrid/gguf"), "tiny-qwen4.json") : HybridJson(HybridModel(name), "reference.json");

    internal static void HybridGguf(Device device)
    {
        string folder = TempFolder();
        var faults = new FaultList();
        try
        {
            foreach (string name in HybridGgufModels)
            {
                faults.Try(name, () =>
                {
                    var reference = HybridGgufReference(name);
                    int[] ids = [.. reference["ids"]!.AsArray().Select(v => (int)v!)];
                    float[] expected = [.. reference["logits"]!.AsArray().SelectMany(row => row!.AsArray().Select(v => (float)v!))];
                    using var model = PretrainedModel.Load(GgufModel.Prepare(HybridGgufFile(name), folder), new PretrainedOptions { Device = device });
                    float[] full = HybridLogits(model, ids, device);
                    AssertClose(expected, full, 5e-4f * expected.Max(MathF.Abs), $"{name}.gguf against transformers {reference["transformers"]}");
                    Check(!model.Notes.Any(n => n.Contains("unused", StringComparison.OrdinalIgnoreCase)), $"{name}.gguf, its notes: {string.Join(" | ", model.Notes)}");
                    using var context = new DecodingContext(device, 1, 64);
                    AssertClose(full, HybridFed(model, ids, device, context, 7, 1, 1, ids.Length - 9), 1e-3f, $"{name}.gguf, cached");
                    HybridSteps($"{name}.gguf", model, ids, device);
                });
            }

            faults.Throw();
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // The file with every matrix whose rows are whole blocks of a type (stacks and the table included) stored in it, and the same
    // with the values those hold as float32. How many tensors took the type.
    private static int WriteTypedGguf(string source, int id, ElementType type, string typedPath, string plainPath)
    {
        using var file = GgufFile.Open(source);
        var typed = new List<(string, int, long[], byte[])>();
        var plain = new List<(string, int, long[], byte[])>();
        int held = 0;
        foreach (var info in file.Tensors.Values)
        {
            float[] values = file.Read(info.Name);
            if (info.Dimensions.Length >= 2 && WeightEncoding.WholeRows(type, checked((int)info.Dimensions[0])))
            {
                byte[] bytes = Encoded(type, values);
                typed.Add((info.Name, id, info.Dimensions, bytes));
                plain.Add((info.Name, 0, info.Dimensions, Bytes(Decoded(type, bytes, values.Length))));
                held++;
            }
            else
            {
                typed.Add((info.Name, 0, info.Dimensions, Bytes(values)));
                plain.Add(typed[^1]);
            }
        }

        var metadata = file.Metadata.Where(p => p.Key != "general.alignment").ToList();
        WriteGguf(typedPath, metadata, typed);
        WriteGguf(plainPath, metadata, plain);
        return held;
    }

    internal static void HybridGgufStored(Device device)
    {
        const int MadeUpId = 233;
        string folder = TempFolder();
        var levels = new BlockTable([.. Enumerable.Range(0, 16).Select(i => MathF.Sinh((i - 7.5f) / 4f))]);
        var faults = new FaultList();
        GgufTypes.Register(MadeUpId, GgufType.FromPrograms("MADE_UP_GGUF_LEVELS", BlockProgram.Create(8, 6, (b, i) => b.Half(0) * b.Table(levels, (b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15))));
        try
        {
            foreach (string name in HybridGgufModels)
            {
                foreach (var (id, type) in new[] { (8, "q8_0"), (MadeUpId, "made_up_gguf_levels") })
                {
                    string what = $"{name}.gguf, {type}";
                    faults.Try(what, () =>
                    {
                        string typed = Path.Combine(folder, $"{name}-{type}.gguf"), plain = Path.Combine(folder, $"{name}-{type}-values.gguf");
                        int held = WriteTypedGguf(HybridGgufFile(name), id, ElementTypes.Get(type), typed, plain);
                        int[] ids = [.. HybridGgufReference(name)["ids"]!.AsArray().Select(v => (int)v!)];
                        using var original = PretrainedModel.Load(GgufModel.Prepare(plain, folder), new PretrainedOptions { Device = device });
                        using var kept = PretrainedModel.Load(GgufModel.Prepare(typed, folder), new PretrainedOptions { Device = device, KeepPacked = true });
                        float[] expected = HybridLogits(original, ids, device);
                        AssertClose(expected, HybridLogits(kept, ids, device), 5e-3f * Math.Max(1f, expected.Max(MathF.Abs)), $"{what}: {held} tensors against their values in float32");

                        var layers = NamedLinears(kept.Network).ToList();
                        var experts = layers.Where(l => l.Path.Contains(".experts.", StringComparison.Ordinal)).ToList();
                        Check(experts.Count == (kept.Spec.Experts == 0 ? 0 : 3 * kept.Spec.Experts * kept.Spec.Layers) && experts.All(l => l.Layer.PackedWeight is not null), $"{what}: {experts.Count(l => l.Layer.PackedWeight is null)} of {experts.Count} expert matrices are expanded");
                        // The rates "b" and "a", a value a head each, are held exactly whatever their file's type.
                        var mixers = layers.Where(l => l.Path.EndsWith(".mixer.qkv", StringComparison.Ordinal) || l.Path.EndsWith(".mixer.z", StringComparison.Ordinal) || l.Path.EndsWith(".mixer.o", StringComparison.Ordinal)).ToList();
                        Check(mixers.Count > 0 && mixers.All(l => l.Layer.PackedWeight is not null), $"{what}: expanded projections of the linear attentions, {string.Join(", ", mixers.Where(l => l.Layer.PackedWeight is null).Select(l => l.Path).Take(4))} of {mixers.Count}");
                        // The table's rows are 8 values: whole blocks of the made-up type only.
                        if (id == MadeUpId && kept.StoredTables().Count > 0)
                        {
                            using var inMemory = PretrainedModel.Load(GgufModel.Prepare(typed, folder), new PretrainedOptions { Device = device, KeepPacked = true, RowTables = RowTables.Memory });
                            Check(inMemory.StoredTables().All(t => t.Table.Format.Contains(type, StringComparison.Ordinal)), $"{what}: the table is held as {inMemory.StoredTables()[0].Table.Format}");
                            AssertClose(HybridLogits(kept, ids, device), HybridLogits(inMemory, ids, device), 1e-4f, $"{what}, the table in memory");
                        }
                    });
                }
            }

            faults.Throw();
        }
        finally
        {
            GgufTypes.Unregister(MadeUpId);
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void HybridGgufMapping(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HybridGgufMapping)))
        {
            return;
        }

        string folder = TempFolder();
        try
        {
            // Every tensor of the checkpoint is found under its own name, with its own values, but for the value heads' order.
            foreach (string name in HybridGgufModels[..2])
            {
                using ITensorStore checkpoint = SafeTensorsReader.Open(HybridModel(name));
                using var file = GgufModel.OpenTensors(GgufModel.Prepare(HybridGgufFile(name), folder));
                string prefix = checkpoint.Names.Any(n => n.StartsWith("model.language_model.", StringComparison.Ordinal)) ? "model.language_model." : "model.";
                foreach (string stored in file.Names)
                {
                    string published = stored.StartsWith("model.", StringComparison.Ordinal) ? prefix + stored[6..] : stored;
                    if (stored.Contains(".experts.", StringComparison.Ordinal))
                    {
                        continue;                                                // a stack in the checkpoint; the logits prove these
                    }

                    Check(checkpoint.Contains(published), $"{name}.gguf: '{stored}' is no tensor of the checkpoint");
                    bool ordered = stored.Contains("linear_attn", StringComparison.Ordinal) && !stored.EndsWith("conv1d.weight", StringComparison.Ordinal) && !stored.EndsWith("linear_attn.norm.weight", StringComparison.Ordinal);
                    float[] here = file.Read(stored), there = checkpoint.Read(published);
                    if (ordered || stored.EndsWith("conv1d.weight", StringComparison.Ordinal))
                    {
                        (here, there) = ([.. here.Order()], [.. there.Order()]);  // the same values, heads in another order
                    }

                    AssertClose(there, here, 1e-2f * Math.Max(1e-3f, there.Max(MathF.Abs)), $"{name}.gguf: {stored}");
                }
            }

            // One matrix of two tensors: read across them, in a type only when both are stored in it without scales.
            const int Columns = 32;
            float[] values = RandomArray(new Random(17), 6 * Columns);
            var type = ElementTypes.Get("q8_0");
            byte[] first = Encoded(type, values[..(4 * Columns)]), second = Encoded(type, values[(4 * Columns)..]);
            string dtype = SafeTensorsWriter.DTypeOf(type).Name, path = Path.Combine(folder, "pieces.safetensors");
            WriteRawTensors(path, [new("a", dtype, [4, Columns], first), new("b", dtype, [2, Columns], second), new("c", "F32", [2, Columns], Bytes(values[(4 * Columns)..]))]);
            TensorSlice A(int from, int rows) => TensorSlice.Rows("a", "a", [4, Columns], from, rows);
            var joined = TensorSlice.Joined("whole", A(1, 3), TensorSlice.Rows("b", "b", [2, Columns], 0, 2));
            Check(joined is { Name: "whole", OneRun: false, Shape: [5, Columns], Next: { Stored: "b", Shape: [2, Columns] } }, $"joined: {joined.Describe()}");
            float[] held = [.. Decoded(type, first, 4 * Columns)[Columns..], .. Decoded(type, second, 2 * Columns)];
            using (var shown = new SlicedTensorStore(SafeTensorsReader.Open(path), [joined]))
            {
                AssertClose(held, shown.Read("whole"), 0f, "rows of two tensors");
                AssertClose(HybridTurned(held, 5, Columns), shown.ReadTransposed("whole"), 0f, "rows of two tensors, transposed");
                var part = new float[3 * Columns];
                Check(shown.ReadRows("whole", 2, 3, part), "rows across the two");
                AssertClose(held[(2 * Columns)..], part, 0f, "rows across the two");
                var bytes = new byte[first.Length / 4 * 5];
                Check(shown.StoredTypeOf("whole")?.Name == "q8_0" && shown.ReadStored("whole", bytes) && bytes.AsSpan().SequenceEqual([.. first[(first.Length / 4)..], .. second]), "the stored bytes of both");
                Check(shown.Locate("whole", out string? why) is null && !string.IsNullOrEmpty(why) && !shown.Contains("a") && !shown.Contains("b"), "no one place in the file");
            }

            using (var shown = new SlicedTensorStore(SafeTensorsReader.Open(path), [TensorSlice.Joined("whole", A(1, 3), TensorSlice.Rows("c", "c", [2, Columns], 0, 2))]))
            {
                Check(shown.StoredTypeOf("whole") is null && shown.ScalingOf("whole") is null, "pieces of two types have none in common");
                AssertClose([.. held[..(3 * Columns)], .. values[(4 * Columns)..]], shown.Read("whole"), 0f, "pieces of two types");
            }

            _ = Failure<ArgumentException>(() => TensorSlice.Joined("none"));
            _ = Failure<ArgumentException>(() => TensorSlice.Joined("uneven", A(0, 1), TensorSlice.Rows("d", "d", [2, 16], 0, 1)));

            // The small Qwen4's file with other metadata, or other tensors, in float32.
            string Changed(string name, Action<Dictionary<string, object>> change, Action<List<(string Name, int Type, long[] Dimensions, byte[] Data)>>? tensors = null)
            {
                string changed = Path.Combine(folder, name + ".gguf");
                using var file = GgufFile.Open(HybridGgufFile("tiny-qwen4"));
                var metadata = file.Metadata.Where(p => p.Key != "general.alignment").ToDictionary(p => p.Key, p => p.Value);
                var kept = file.Tensors.Values.Select(t => (t.Name, 0, t.Dimensions, Bytes(file.Read(t.Name)))).ToList();
                change(metadata);
                tensors?.Invoke(kept);
                WriteGguf(changed, metadata, kept);
                return changed;
            }

            // A file that has the multi-token prediction counts its layer among the blocks: left unread, experts and all, and noted.
            int[] ids = [.. HybridGgufReference("tiny-qwen4")["ids"]!.AsArray().Select(v => (int)v!)];
            string predicting = Changed("predicting", m => (m["qwen4exp.block_count"], m["qwen4exp.nextn_predict_layers"]) = (7L, 1L),
                t => t.AddRange([.. t.Where(x => x.Name.StartsWith("blk.5.", StringComparison.Ordinal)).Select(x => (x.Name.Replace("blk.5.", "blk.6.", StringComparison.Ordinal), x.Type, x.Dimensions, x.Data)),
                    ("blk.6.nextn.eh_proj.weight", 0, [2 * Columns, Columns], Bytes(new float[2 * Columns * Columns]))]));
            using (var plain = PretrainedModel.Load(GgufModel.Prepare(Changed("plain", _ => { }), folder), new PretrainedOptions { Device = Device.Cpu }))
            using (var model = PretrainedModel.Load(GgufModel.Prepare(predicting, folder), new PretrainedOptions { Device = Device.Cpu }))
            {
                Check(model.Spec.Layers == 6 && model.Notes.Any(n => n.Contains("multi-token prediction is left unread", StringComparison.Ordinal)) && !model.Notes.Any(n => n.Contains("unused", StringComparison.OrdinalIgnoreCase)),
                    $"{model.Spec.Layers} layers, notes: {string.Join(" | ", model.Notes)}");
                AssertClose(HybridLogits(plain, ids, Device.Cpu), HybridLogits(model, ids, Device.Cpu), 0f, "with the prediction's layer in the file");
            }

            // What the format cannot say, or says of another model.
            void Refused<T>(string contains, Action<Dictionary<string, object>> change, Action<List<(string Name, int Type, long[] Dimensions, byte[] Data)>>? tensors = null) where T : Exception
            {
                string changed = Changed("refused", change, tensors);
                string message = Failure<T>(() => GgufModel.OpenTensors(GgufModel.Prepare(changed, folder)).Dispose()).Message;
                Check(message.Contains(contains, StringComparison.Ordinal), $"'{message}' does not name {contains}");
            }

            Refused<NotSupportedException>("one layer", m => m["qwen4exp.ple.layers"] = new long[] { 1, 3 });
            Refused<NotSupportedException>("a scale beside it", _ => { }, t => t.Add(("per_layer_token_embd.scale", 0, [1], Bytes([0.5f]))));
            Refused<InvalidDataException>("qwen4exp.ssm.group_count", m => m.Remove("qwen4exp.ssm.group_count"));
            Refused<InvalidDataException>("attn_qkv_gate.weight", m => m["qwen4exp.ssm.inner_size"] = 512L);

            // The pre-tokenizers: marks belong to words, and Qwen4's takes a word the vocabulary has before any merge.
            Check(QwenPlugin.MarkedPreTokenizers.All(n => GgufPreTokenizers.TryGet(n, out string? pattern) && pattern == QwenArchitectures.MarkedSplitPattern)
                  && GgufPreTokenizers.TakesWholeWords("qwen4") && !GgufPreTokenizers.TakesWholeWords("qwen35") && !GgufPreTokenizers.TakesWholeWords("qwen2") && !GgufPreTokenizers.TakesWholeWords("nobody's"), "the pre-tokenizers' rules");
            string[] tokens = ["a", "b", "c", "ab", "abc", "bc", "Ġ"];
            int[] Encode(string pre)
            {
                string prepared = PrepareGgufTokenizer(folder, $"words-{pre}",
                [
                    new("tokenizer.ggml.model", "gpt2"), new("tokenizer.ggml.pre", pre), new("tokenizer.ggml.tokens", tokens),
                    new("tokenizer.ggml.token_type", tokens.Select(_ => 1L).ToArray()), new("tokenizer.ggml.merges", new[] { "b c" }),
                ]);
                return [.. PretrainedTokenizers.Load(prepared).Encode("abc")];
            }

            Check(Encode("qwen35") is [0, 5] && Encode("qwen4") is [4], $"'abc' is {string.Join(", ", Encode("qwen35"))} by merges and {string.Join(", ", Encode("qwen4"))} as a whole word");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A saved folder's logits against `expected`.
    private static void HybridReads(string what, string folder, int[] ids, float[] expected, float tolerance, Device device, PretrainedOptions? options = null)
    {
        Check(!File.Exists(Path.Combine(folder, "gguf.json")), $"{what}: the folder still says its weights are the GGUF file's");
        using var model = PretrainedModel.Load(folder, options ?? new PretrainedOptions { Device = device });
        Check(!model.Notes.Any(n => n.Contains("unused", StringComparison.OrdinalIgnoreCase) || n.Contains("not used", StringComparison.OrdinalIgnoreCase)), $"{what}, its notes: {string.Join(" | ", model.Notes)}");
        AssertClose(expected, HybridLogits(model, ids, device), tolerance * expected.Max(MathF.Abs), what);
    }

    internal static void HybridGgufSaved(Device device)
    {
        string folder = TempFolder();
        var faults = new FaultList();
        string[] own = ["linear_value_head_order", "ple_table_rows", "ple_eos_token_id", "ple_layer_multipliers", "ple_head_vocab_sizes", "ple_head_offsets", "rope_theta", "partial_rotary_factor"];
        try
        {
            foreach (string name in HybridGgufModels)
            {
                var reference = HybridGgufReference(name);
                int[] ids = [.. reference["ids"]!.AsArray().Select(v => (int)v!)];
                float[] expected = [.. reference["logits"]!.AsArray().SelectMany(row => row!.AsArray().Select(v => (float)v!))];
                string prepared = GgufModel.Prepare(HybridGgufFile(name), folder), saved = Path.Combine(folder, $"{name}-saved");
                faults.Try($"{name}, saved", () =>
                {
                    using (var model = PretrainedModel.Load(prepared, new PretrainedOptions { Device = device }))
                    {
                        model.SaveHuggingFace(saved);
                    }

                    HybridReads($"{name}.gguf saved, against transformers {reference["transformers"]}", saved, ids, expected, 5e-4f, device);
                    var config = HybridJson(saved, "config.json");
                    Check(own.All(key => config[key] is null) && ((string?)config["model_type"])!.EndsWith("_text", StringComparison.Ordinal) && (float?)config["rope_parameters"]?["partial_rotary_factor"] == 0.5f, $"{name}, its config.json: {config.ToJsonString()}");

                    // Every tensor of the original under its own name and shape, with its own values. The original of the one with a
                    // table has two of them and other values: its names and shapes.
                    using var original = SafeTensorsReader.Open(HybridModel(name));
                    using var written = SafeTensorsReader.Open(saved);
                    string Alone(string stored) => stored.Replace("model.language_model.", "model.", StringComparison.Ordinal);
                    bool Read(string stored) => !stored.StartsWith("mtp.", StringComparison.Ordinal) && !stored.StartsWith("model.visual.", StringComparison.Ordinal)
                        && !(name == "tiny-qwen4" && (stored.Contains(".layers.3.ple.", StringComparison.Ordinal) || stored.Contains(".ngram_embedding.", StringComparison.Ordinal)));
                    string[] there = [.. original.Tensors.Keys.Concat(original.LeftOut.Keys).Where(Read).Select(Alone).Order(StringComparer.Ordinal)];
                    string[] here = [.. written.Tensors.Keys.Concat(written.LeftOut.Keys).Where(Read).Order(StringComparer.Ordinal)];
                    Check(there.SequenceEqual(here), $"{name}: only the original has {string.Join(", ", there.Except(here).Take(5))}; only the saved one {string.Join(", ", here.Except(there).Take(5))}");
                    foreach (string stored in original.Tensors.Keys.Where(Read))
                    {
                        Check(original.Tensors[stored].Shape.AsSpan().SequenceEqual(written.Tensors[Alone(stored)].Shape), $"{name}: {Alone(stored)} is [{string.Join(", ", written.Tensors[Alone(stored)].Shape)}], the original [{string.Join(", ", original.Tensors[stored].Shape)}]");
                        if (name != "tiny-qwen4")
                        {
                            AssertClose(original.Read(stored), written.Read(Alone(stored)), 0f, $"{name}: {Alone(stored)}");
                        }
                    }

                    foreach (string list in original.LeftOut.Keys.Where(Read))
                    {
                        IRawTensorStore a = original, b = written;
                        byte[] first = new byte[sizeof(long) * a.RawOf(list).Shape[0]], second = new byte[first.Length];
                        a.ReadRaw(list, 0, first);
                        b.ReadRaw(Alone(list), 0, second);
                        Check(b.RawOf(Alone(list)).Type.Name == "I64" && first.AsSpan().SequenceEqual(second), $"{name}: {list}");
                    }
                });

                faults.Try($"{name}, converted without a model", () =>
                {
                    string converted = Path.Combine(folder, $"{name}-converted");
                    var tensors = CheckpointConversion.Convert(HybridGgufFile(name), converted, TypePolicies.Get("experts=q8_0"));
                    Check(tensors.Where(t => t.Name.Contains(".experts.", StringComparison.Ordinal)) is var stacks && stacks.All(t => t.Shape.Count == 3 && t.To.Name == "q8_0") && stacks.Any() == (name != "tiny-qwen35"),
                        $"{name}, its stacks: {string.Join(", ", stacks.Select(t => $"{t.Name} {t.To.Name}"))}");
                    using (var plain = PretrainedModel.Load(converted, new PretrainedOptions { Device = device, KeepPacked = false }))
                    {
                        expected = HybridLogits(plain, ids, device);                 // the experts' own rounding apart
                    }

                    using var typed = PretrainedModel.Load(prepared, new PretrainedOptions { Device = device, KeepPacked = true, WeightTypes = "experts=q8_0" });
                    AssertClose(expected, HybridLogits(typed, ids, device), 5e-3f * expected.Max(MathF.Abs), $"{name}, converted, against the file's own with the same types");
                });
            }

            faults.Try("types", () => HybridGgufSavedTypes(folder, device));
            faults.Try("adapters", () => HybridGgufAdapted(folder, device));
            faults.Try("what cannot be turned back", () => HybridGgufNotSaved(folder, device));
            faults.Throw();
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // Weights kept in a type: rows are moved as stored, columns across the type's blocks are encoded again, or widened where nothing
    // encodes it (the made-up type, whose writer is taken away while it is saved).
    private static void HybridGgufSavedTypes(string folder, Device device)
    {
        const int MadeUpId = 234;
        var levels = new BlockTable([.. Enumerable.Range(0, 16).Select(i => MathF.Sinh((i - 7.5f) / 4f))]);
        GgufTypes.Register(MadeUpId, GgufType.FromPrograms("MADE_UP_SAVED_LEVELS", BlockProgram.Create(16, 10, (b, i) => b.Half(0) * b.Table(levels, (b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15))));
        var madeUp = ElementTypes.Get("made_up_saved_levels");
        SafeTensorTypes.Register("MADE_UP_SAVED", madeUp);
        try
        {
            foreach (var (id, type) in new[] { (8, ElementTypes.Get("q8_0")), (MadeUpId, madeUp) })
            {
                string what = $"tiny-qwen4 in {type.Name}", typed = Path.Combine(folder, $"saved-{type.Name}.gguf");
                WriteTypedGguf(HybridGgufFile("tiny-qwen4"), id, type, typed, Path.Combine(folder, "values.gguf"));
                int[] ids = [.. HybridGgufReference("tiny-qwen4")["ids"]!.AsArray().Select(v => (int)v!)];
                using var kept = PretrainedModel.Load(GgufModel.Prepare(typed, folder), new PretrainedOptions { Device = device, KeepPacked = true });
                float[] expected = HybridLogits(kept, ids, device);
                string own = Path.Combine(folder, $"saved-{type.Name}"), half = Path.Combine(folder, $"half-{type.Name}"), full = Path.Combine(folder, $"full-{type.Name}");
                bool onlyRead = id == MadeUpId;
                int mixers = kept.Spec.SequenceMixerLayers!.Count(mixes => mixes);
                string? writers = BlockWriters.Choice;
                try
                {
                    BlockWriters.Choice = onlyRead ? $"{type.Name}=none" : writers;
                    kept.SaveHuggingFace(own, type);
                }
                finally
                {
                    BlockWriters.Choice = writers;
                }

                Check(kept.Widened.Count(w => w.Rearranged) == (onlyRead ? mixers : 0) && kept.Widened.All(w => w.Rearranged == w.Name.EndsWith("out_proj.weight", StringComparison.Ordinal) && !w.Merged) && (onlyRead || kept.Widened.Count == 0),
                    $"{what}, widened: {string.Join(" ", kept.Widened)}");
                kept.SaveHuggingFace(full, SafeTensorType.F32);
                kept.SaveHuggingFace(half, ElementType.BFloat16);
                HybridReads($"{what}, saved as F32", full, ids, expected, 5e-3f, device);

                // The other two hold the same values, to the rounding of what is encoded again: columns in another order, and what the
                // model held as values. (That may send a token to another expert, so the logits say less of it.)
                using ITensorStore values = SafeTensorsReader.Open(full), written = SafeTensorsReader.Open(own), rounded = SafeTensorsReader.Open(half);
                foreach (string tensor in values.Names)
                {
                    float[] exact = values.Read(tensor);
                    float largest = exact.Max(MathF.Abs);
                    AssertClose(exact, written.Read(tensor), onlyRead ? 0f : largest / 127f, $"{what}, saved in it: {tensor}");
                    AssertClose(exact, rounded.Read(tensor), largest / 256f, $"{what}, saved in the element type bfloat16: {tensor}");
                }

                using (var loaded = PretrainedModel.Load(own, new PretrainedOptions { Device = device, KeepPacked = true }))
                {
                    int held = NamedLinears(loaded.Network).Count(l => l.Layer.PackedWeight is not null), before = NamedLinears(kept.Network).Count(l => l.Layer.PackedWeight is not null);
                    int widened = onlyRead ? mixers : 0;
                    Check(held == before - widened && HybridLogits(loaded, ids, device).All(float.IsFinite), $"{what}, saved in it: {held} layers keep the type, {before} did and {widened} were widened");
                }

                // The rows of a projection by value heads: the file's bytes, each head's where the published layout has it.
                using var file = GgufModel.OpenTensors(GgufModel.Prepare(typed, folder));
                const string Gate = "model.layers.0.linear_attn.in_proj_z.weight";
                byte[] here = new byte[type.ByteCount(32 * 32)], there = new byte[here.Length];
                Check(((IStoredWeightStore)file).ReadStored(Gate, here) && ((IStoredWeightStore)written).ReadStored(Gate, there), $"{what}: {Gate} is not stored in it");
                int head = here.Length / 4;
                Check(((IStoredWeightStore)written).StoredTypeOf(Gate) is { } stored && stored.Name == type.Name && there.AsSpan().SequenceEqual([.. here[..head], .. here[(2 * head)..(3 * head)], .. here[head..(2 * head)], .. here[(3 * head)..]]),
                    $"{what}: the bytes of {Gate}");
            }
        }
        finally
        {
            SafeTensorTypes.Unregister("MADE_UP_SAVED");
            GgufTypes.Unregister(MadeUpId);
        }
    }

    // An adapter trained on the file's model fits the published checkpoint, and the other way round.
    private static void HybridGgufAdapted(string folder, Device device)
    {
        const string Name = "tiny-qwen35-moe";
        int[] ids = [.. HybridGgufReference(Name)["ids"]!.AsArray().Select(v => (int)v!)];
        string prepared = GgufModel.Prepare(HybridGgufFile(Name), folder);
        foreach (bool dora in new[] { false, true })
        {
            string what = dora ? "DoRA" : "LoRA", from = Path.Combine(folder, $"{what}-file"), back = Path.Combine(folder, $"{what}-published"), merged = Path.Combine(folder, $"{what}-merged");
            float[] expected;
            using (var model = PretrainedModel.Load(prepared, new PretrainedOptions { Device = device }))
            {
                var random = new Random(7);
                _ = dora ? model.Network.AddDora(2, 4, l => l.Name is not "router", freezeBase: true, random) : model.Network.AddLora(2, 4, l => l.Name is not "router", freezeBase: true, random);
                foreach (var peft in model.Network.Descendants().OfType<IAdaptableLinear>().Select(l => l.Adapter).OfType<IPeftAdapter>())
                {
                    peft.B.Load(RandomArray(random, peft.B.Size));
                }

                float[] plain;
                using (var without = PretrainedModel.Load(prepared, new PretrainedOptions { Device = device }))
                {
                    plain = HybridLogits(without, ids, device);
                }

                expected = HybridLogits(model, ids, device);
                Check(expected.Zip(plain, (a, b) => MathF.Abs(a - b)).Max() > 0.05f * plain.Max(MathF.Abs), $"{what}: the adapter changes nothing");
                model.SaveAdapter(from);
                model.SaveHuggingFace(merged, SafeTensorType.F32);
            }

            float close = 2e-3f * expected.Max(MathF.Abs);
            HybridReads($"{what} merged into the saved checkpoint", merged, ids, expected, 2e-3f, device);
            using (var published = PretrainedModel.Load(HybridModel(Name), new PretrainedOptions { Device = device }))
            {
                published.LoadAdapter(from);
                AssertClose(expected, HybridLogits(published, ids, device), close, $"{what} from the file's model on the published checkpoint");
                published.SaveAdapter(back);
            }

            using (var again = PretrainedModel.Load(prepared, new PretrainedOptions { Device = device }))
            {
                again.LoadAdapter(back);
                AssertClose(expected, HybridLogits(again, ids, device), close, $"{what} from the published checkpoint on the file's model");
                again.LoadAdapter(from);
                AssertClose(expected, HybridLogits(again, ids, device), close, $"{what} loaded over the one there");
            }

            using var folded = PretrainedModel.Load(prepared, new PretrainedOptions { Device = device, MergeAdapter = back });
            AssertClose(expected, HybridLogits(folded, ids, device), close, $"{what} merged while the file's model is read");
        }
    }

    // Hashes the published configuration does not give are refused before anything is written; another end token is said.
    private static void HybridGgufNotSaved(string folder, Device device)
    {
        string Changed(string name, Action<Dictionary<string, object>> change)
        {
            string changed = Path.Combine(folder, name + ".gguf");
            using var file = GgufFile.Open(HybridGgufFile("tiny-qwen4"));
            var metadata = file.Metadata.Where(p => p.Key != "general.alignment").ToDictionary(p => p.Key, p => p.Value);
            change(metadata);
            WriteGguf(changed, metadata, [.. file.Tensors.Values.Select(t => (t.Name, 0, t.Dimensions, Bytes(file.Read(t.Name))))]);
            return GgufModel.Prepare(changed, folder);
        }

        string other = Changed("other-hashes", m => m["qwen4exp.ple.layer_multipliers"] = new long[] { 3, 5, 7 }), target = Path.Combine(folder, "refused");
        using (var model = PretrainedModel.Load(other, new PretrainedOptions { Device = device }))
        {
            foreach (var save in new Action[] { () => model.SaveHuggingFace(target), () => model.SaveHuggingFace(target, ElementTypes.Get("q8_0")), () => CheckpointConversion.Convert(other, target, TypePolicies.Get("experts=q8_0")) })
            {
                string message = Failure<NotSupportedException>(save).Message;
                Check(message.Contains("seed 1234", StringComparison.Ordinal) && message.Contains("3, 5, 7", StringComparison.Ordinal) && !Directory.Exists(target), $"'{message}'");
            }
        }

        int[] ids = [.. HybridGgufReference("tiny-qwen4")["ids"]!.AsArray().Select(v => (int)v!)];
        string ended = Changed("other-end", m => m["qwen4exp.ple.eos_token_id"] = (long)ids[^3]);
        float[] expected;
        using (var model = PretrainedModel.Load(ended, new PretrainedOptions { Device = device }))
        {
            expected = HybridLogits(model, ids, device);
            model.SaveHuggingFace(target, SafeTensorType.F32);
        }

        Check(HybridJson(target, "config.json")["eos_token_id"] is JsonArray ends && ends.Select(id => (int)id!).SequenceEqual([ids[^3], 0]), "the hashes' end token first, then the text's");
        HybridReads("another end token", target, ids, expected, 5e-4f, device);
    }

    // ---------------------------------------------------------------------------------------------- placement

    internal static void HybridPlaced(Device device)
    {
        string folder = TempFolder();
        var faults = new FaultList();
        try
        {
            string typed = Path.Combine(folder, "typed"), plain = Path.Combine(folder, "plain");
            WriteTyped(HybridModel("tiny-qwen4"), ElementTypes.Get("q8_0"), typed, plain);
            int[] ids = HybridIds("tiny-qwen4");
            foreach (string source in new[] { HybridModel("tiny-qwen4"), typed })
            {
                float[] expected;
                using (var whole = PretrainedModel.Load(source, new PretrainedOptions { Device = device, WeightPlacement = WeightPlacements.AllOnDevice }))
                {
                    expected = HybridLogits(whole, ids, device);
                }

                foreach (var (name, options) in new (string, PretrainedOptions)[]
                {
                    ("experts offloaded", new() { Device = device, ExpertPlacement = "offload", DeviceExpertBytes = 40_000 }),
                    ("experts offloaded, the cold ones on the CPU", new() { Device = device, ExpertPlacement = "offload", DeviceExpertBytes = 40_000, ColdExpertsOnCpu = true }),
                    ("experts read on first use", new() { Device = device, ExpertPlacement = "offload", DeviceExpertBytes = 40_000, LazyLayers = true }),
                    ("two layers on the device", new() { Device = device, WeightPlacement = WeightPlacements.Split, DeviceLayers = 2 }),
                    ("two layers on the device, the others mapped", new() { Device = device, WeightPlacement = WeightPlacements.Split, DeviceLayers = 2, LazyLayers = true, WeightMapping = WeightMappings.Map }),
                    ("layers streamed", new() { Device = device, WeightPlacement = "stream" }),
                    ("the table in memory", new() { Device = device, RowTables = "memory" }),
                })
                {
                    string what = $"{(source == typed ? "q8_0" : "bfloat16")}, {name}";
                    faults.Try(what, () =>
                    {
                        using var model = PretrainedModel.Load(source, options);
                        AssertClose(expected, HybridLogits(model, ids, device), 2e-3f, what);
                        using var context = new DecodingContext(device, 1, 64);
                        AssertClose(expected, HybridFed(model, ids, device, context, 9, 1, 1, 29), 2e-3f, $"{what}, cached");
                    });
                }
            }

            faults.Throw();
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // ---------------------------------------------------------------------------------------------- the checkpoint's own names

    internal static void HybridDeferred(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HybridDeferred)))
        {
            return;
        }

        foreach (string name in HybridModels)
        {
            using ITensorStore reader = SafeTensorsReader.Open(HybridModel(name));
            foreach (bool deferred in new[] { false, true })
            {
                using var model = PretrainedModel.Load(HybridModel(name), new PretrainedOptions { Device = Device.Cpu, Deferred = deferred });
                string what = $"{name}{(deferred ? ", deferred" : "")}";
                var together = new Dictionary<string, (int[] Shape, float[] Values, int Rows)>(StringComparer.Ordinal);
                foreach (var tensor in model.StoredTensors())
                {
                    if (tensor.Slice is not { } slice)
                    {
                        Check(reader.Contains(tensor.Name) && reader.ShapeOf(tensor.Name).SequenceEqual(tensor.Shape), $"{what}: '{tensor.Name}' [{string.Join(", ", tensor.Shape)}] is not a tensor of the checkpoint");
                        together.Add(tensor.Name, (tensor.Shape, [], -1));
                        continue;
                    }

                    Check(reader.ShapeOf(slice.Stored).SequenceEqual(slice.StoredShape) && tensor.Shape.SequenceEqual(slice.Shape), $"{what}: '{tensor.Name}' in '{slice.Stored}'");
                    if (deferred)
                    {
                        continue;                                               // its values come at first use; the names and places are what a save asks
                    }

                    float[] values = tensor.Tensor.ToArray();
                    values = tensor.Transposed ? HybridTurned(values, tensor.Shape[1], tensor.Shape[0]) : values;
                    int columns = slice.Shape[1];
                    var whole = together.TryGetValue(slice.Stored, out var begun) ? begun : (slice.StoredShape, new float[slice.StoredShape.Aggregate(1, (a, b) => a * b)], 0);
                    for (int row = 0; row < slice.Shape[0]; row++)
                    {
                        values.AsSpan(row * columns, columns).CopyTo(whole.Item2.AsSpan(checked((int)slice.RowOf(row) * columns)));
                    }

                    together[slice.Stored] = (whole.Item1, whole.Item2, whole.Item3 + slice.Shape[0]);
                }

                foreach (var (stored, (shape, values, rows)) in together.Where(t => t.Value.Rows >= 0))
                {
                    Check(rows == values.Length / shape[^1], $"{what}: the slices hold {rows} rows of '{stored}' [{string.Join(", ", shape)}]");
                    AssertClose(reader.Read(stored), values, 0f, $"{what}: '{stored}' put together again");
                }

                foreach (var table in model.StoredTables())
                {
                    Check(reader.ShapeOf(table.Name).SequenceEqual(table.Shape), $"{what}: '{table.Name}' [{string.Join(", ", table.Shape)}]");
                    var rows = new float[table.Shape[0] * table.Shape[1]];
                    table.Table.Read([.. Enumerable.Range(0, table.Shape[0]).Select(r => table.First + r)], rows);
                    AssertClose(reader.Read(table.Name), rows, 0f, $"{what}: the rows of '{table.Name}'");
                    together.Add(table.Name, (table.Shape, [], -1));
                }

                // Every tensor of the text model but its whole-number buffers and what is left unread.
                if (!deferred)
                {
                    var missing = reader.Names.Where(n => !together.ContainsKey(n) && !n.StartsWith("mtp.", StringComparison.Ordinal) && !n.StartsWith("model.visual.", StringComparison.Ordinal)).ToList();
                    Check(missing.Count == 0, $"{what}: {string.Join(", ", missing)} not named");
                    Check(model.StoredTables().Count == (name == "tiny-qwen4" ? 8 : 0), $"{what}: {model.StoredTables().Count} parts of tables");
                }
            }
        }
    }

    // ---------------------------------------------------------------------------------------------- configurations

    internal static void HybridConfigurations(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(HybridConfigurations)))
        {
            return;
        }

        // Qwen4-35B-A3B's text_config, the keys that are read.
        var published = (JsonObject)JsonNode.Parse("""
            {
              "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
              "text_config": {
                "vocab_size": 248320, "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "hidden_act": "silu", "max_position_embeddings": 1048576, "rms_norm_eps": 1e-6, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "num_experts": 256, "num_experts_per_tok": 8, "eos_token_id": 248044, "ple_layer_ids": [2], "ple_embed_dim": 2048, "output_gate_type": "sigmoid",
                "hc_count": 4, "hc_lowrank": 256, "indexer_head_dim": 128, "indexer_budget": 2048, "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000, "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
                "rope_parameters": { "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25 }
              },
              "tie_word_embeddings": false
            }
            """)!;
        var architecture = PretrainedArchitectures.Get(QwenPlugin.Qwen4MoeForConditionalGeneration);
        var spec = architecture.Spec(published, []);
        Check(spec is { Layers: 40, Dim: 2048, Heads: 16, HeadDim: 256, Experts: 256, ExpertsPerToken: 8, ExpertHidden: 512, QkNorm: true, NormOffset: 1f, AttentionGate: true, TieEmbeddings: false, Rope.RotaryDim: 64 }
              && spec.Residual!.Type == "hyper" && spec.KeySelector!.Int("budget") == 2048 && spec.SequenceMixer!.Type == "gated-delta"
              && spec.SequenceMixerLayers!.Select((linear, i) => linear == ((i + 1) % 4 != 0)).All(x => x) && spec.TokenMemoryLayers!.Select((has, i) => has == (i == 1)).All(x => x), $"Qwen4: {spec.ToJson().ToJsonString()}");

        // The checkpoint's own buffers beside its table.
        var memory = spec.TokenMemory!;
        var ngrams = new HashedNgrams(spec.Vocabulary, memory.Int("longest"), memory.Int("headsPerRun"), memory.Int("rows"), memory.Int("multiple"), 1234, 0, memory.Int("end"));
        var (multipliers, sizes, offsets) = ngrams.Hashes;
        Check(ngrams.Rows == 128L * 1250028 && multipliers.SequenceEqual([23703573157769L, 20109073645365L, 8052911324071L]), $"{ngrams.Rows} rows, multipliers {string.Join(", ", multipliers)}");
        Check(sizes.SequenceEqual([10000019L, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]), $"sizes {string.Join(", ", sizes)}");
        Check(offsets.SequenceEqual([0L, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]), $"offsets {string.Join(", ", offsets)}");

        JsonObject With(string key, JsonNode? value)
        {
            var changed = (JsonObject)published.DeepClone();
            ((JsonObject)changed["text_config"]!)[key] = value;
            return changed;
        }

        void Refused<T>(string contains, JsonObject config) where T : Exception
        {
            string message = Failure<T>(() => architecture.Spec(config, [])).Message;
            Check(message.Contains(contains, StringComparison.Ordinal), $"'{message}' does not name {contains}");
        }

        Refused<NotSupportedException>("hidden_act", With("hidden_act", "gelu"));
        Refused<NotSupportedException>("attention_bias", With("attention_bias", true));
        Refused<NotSupportedException>("indexer_kv_heads", With("indexer_kv_heads", 2));
        Refused<NotSupportedException>("sliding_attention", With("layer_types", new JsonArray([.. Enumerable.Range(0, 40).Select(_ => (JsonNode)"sliding_attention")])));
        Refused<InvalidDataException>("ple_layer_ids", With("ple_layer_ids", new JsonArray(0)));
        Refused<InvalidDataException>("ple_layer_ids", With("ple_layer_ids", new JsonArray(41)));
        Refused<InvalidDataException>("eos_token_id", With("eos_token_id", null));

        // Qwen3.5 turns a quarter of each head when nothing says how much.
        var dense = (JsonObject)JsonNode.Parse("""
            {
              "vocab_size": 97, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
              "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_parameters": { "rope_type": "default", "rope_theta": 10000.0 }, "tie_word_embeddings": true
            }
            """)!;
        var plain = PretrainedArchitectures.Get(QwenPlugin.Qwen35ForCausalLM).Spec(dense, []);
        Check(plain is { Rope.RotaryDim: 4, TieEmbeddings: true, Experts: 0, Residual: null, KeySelector: null, TokenMemory: null } && plain.SequenceMixerLayers!.Count(l => !l) == 2
              && plain.SequenceMixer!.Text("gate", "") == "silu", $"Qwen3.5: {plain.ToJson().ToJsonString()}");
        Check(((IPartlyReadArchitecture)architecture).Unread.Count == 2 && QwenPlugin.Architectures.All(n => PretrainedArchitectures.Names.Contains(n)), "the families are registered");
    }
}
