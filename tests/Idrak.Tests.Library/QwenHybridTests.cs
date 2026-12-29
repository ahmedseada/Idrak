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
        ("qwen hybrid: Qwen4, Qwen3.5 and its mixture of experts give transformers' logits from checkpoints in the published layout; what is left unread is noted", HybridReference),
        ("qwen hybrid: cached decoding gives the full pass's logits, one token at a time, in pieces and from a saved position", HybridCached),
        ("qwen hybrid: recorded decoding steps, the experts routed on the device and the n-gram rows written before each replay, give the logits of steps run as they are", HybridRecorded),
        ("qwen hybrid: checkpoints with every matrix, stack and table part in a type (q8_0, q4_0, q4_k, iq2_xxs, a made-up one) stay in it and give the logits of the values they store", HybridStored),
        ("qwen hybrid: experts and layers off the device, read on first use, the table in memory: the logits of the model held whole", HybridPlaced),
        ("qwen hybrid: a deferred model names its weights and tables as the checkpoint does, and the slices put its stacks together again", HybridDeferred),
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
