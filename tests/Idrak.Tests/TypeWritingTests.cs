// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Abstraction.Diagnostics;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Abstraction.Retrieval;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Networking.Abstractions;
using Idrak.Text.Abstractions;
using Idrak.Training;

// How a type is written belongs to the type: its own program or method, else the general method, and before both the one a user
// chose by name. Each check goes over every registered type and made-up ones, so a type added later is covered as it is.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] TypeWritingGroup =
    [
        ("type writing: every type's bytes follow from each block alone, a NaN or an infinity spoils no value beside it, and nothing is worse than storing zeros", BlocksAlone),
        ("type writing: a type that does not say how it is written goes to the method registered as generic, the library's or an app's in its place, in a save, a cache and packed weights, and is refused where a user leaves it none", GenericWriting),
        ("type writing: over every type, a copy with its writing changed is what a save, packed weights and a cache on the device write; a method chosen by name comes before it; unregistered, the library's bytes are back", ChangedWriting),
        ("type writing: an adapter merged into a model saved in every type, as the type's registered version writes it, and with the library's bytes once unregistered", ChangedWritingMerged),
        ("type writing: activations, optimizer moments, vectors, gradient compression, deferred loads and packed weights named after a built-in take an app's version of it", ChangedWritingElsewhere),
        ("type writing: a device writes a type's bytes as the CPU does; one only the CPU writes goes there, counted, and the event names the type and the method", DeviceBytes),
        ("type writing: a division in a type's encoder gives the CPU's bits on every device that writes the type itself: any two floats, subnormals, infinities and results at both ends of the range", DeviceDivisions),
        ("type writing: a copied type keeps every part, a part given anew drops the copied ones it contradicts, and two ways to write one type are refused", CopiedTypes),
        ("type writing: methods by name: rules for every type, one type and its scaled forms, none, the effort and the values' weights, and what is refused", MethodChoices),
        .. GeneralWriterGroup,
    ];

    // Every registered type, the made-up ones (3 values in 7 bytes, 5-bit codes into a table, 12-bit floats with no scale, 3-bit
    // codes across bytes, and OddTypes) and plain integers with their scales.
    private static List<ElementType> WrittenTypes() =>
        [.. ElementTypes.All, .. MadeUpTypes(), .. OddTypes(), TinyScaled(), ScaledTypes.Of(ElementType.Int4), ScaledTypes.Of(ElementType.UInt8, 64), ScaledTypes.Of(ElementType.Int8, 16)];

    // Whether real values are stored in the type itself: not a whole number's (a scaled form holds those), nor true and false.
    private static bool HoldsReals(ElementType type) => !ReferenceEquals(type, ElementType.Bool) && type.Name != ElementType.Bool.Name && !ScaledTypes.NeedsScale(type) && type.ToFloat32 is not null;

    // The fewest values a row of whole blocks and whole bytes holds, at least `least`.
    private static int RowOf(ElementType type, int least)
    {
        int unit = type.BlockSize;
        while (unit / type.BlockSize * (long)type.BlockBits % 8 != 0)
        {
            unit += type.BlockSize;
        }

        return (least + unit - 1) / unit * unit;
    }

    // A method that stores the same bytes whatever the values, and counts its calls: what it wrote is told apart anywhere.
    private static BlockWriter Marking(string name, byte mark, StrongBox<int>? calls = null) => new(name, "stores the same bytes whatever the values", (type, _, _, _, destination) =>
    {
        if (calls is not null)
        {
            Interlocked.Increment(ref calls.Value);
        }

        destination.Fill(mark);
    });

    private static bool Marked(ReadOnlySpan<byte> bytes, byte mark) => bytes.Length > 0 && !bytes.ContainsAnyExcept(mark);

    private static float[] Normals(Random random, int count, float scale = 1f) =>
        [.. Enumerable.Range(0, count).Select(_ => (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble())) * scale)];

    // As a save writes them, or at the effort given (a cache's: BlockWriters.StepEffort).
    private static byte[] EncodedIn(ElementType type, float[] values, int? effort = null)
    {
        byte[] bytes = new byte[type.ByteCount(values.Length)];
        type.Write(values, bytes, default, effort);
        return bytes;
    }

    // The error's energy over the values'.
    private static double RelativeError(ElementType type, float[] values, byte[] bytes)
    {
        float[] back = new float[values.Length];
        type.Decode(bytes, back);
        return values.Zip(back).Sum(p => Math.Pow((double)p.First - p.Second, 2)) / values.Sum(v => (double)v * v);
    }

    private static void With(ElementType type, Action run)
    {
        ElementTypes.Register(type);
        try
        {
            run();
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void BlocksAlone(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(BlocksAlone)))
        {
            return;
        }

        var types = WrittenTypes().Where(HoldsReals).ToList();
        string?[] errors = new string?[types.Count];
        ForTypes(types, (type, at) =>
        {
            var random = new Random(61 + at);
            int row = RowOf(type, 1), count = RowOf(type, 512);
            count = Math.Max(row * 2, count);
            float[] values = Normals(random, count, 0.1f);
            foreach (int effort in new[] { 1, 0 })
            {
                byte[] whole = EncodedIn(type, values, effort);
                byte[] pieces = [.. Enumerable.Range(0, count / row).SelectMany(p => EncodedIn(type, values[(p * row)..((p + 1) * row)], effort))];
                Check(whole.AsSpan().SequenceEqual(pieces), $"effort {effort}: a row's bytes depend on the rows written with it");
                double error = RelativeError(type, values, whole);
                Check(error < 0.95, $"effort {effort}: an error of {error} of the values' energy is no better than storing zeros'");
                if (type.IsBlock)
                {
                    errors[at] = string.Create(CultureInfo.InvariantCulture, $"{errors[at] ?? type.Name} {Math.Sqrt(error):F4}");
                }

                if (!type.IsBlock || type.Name == TinyScaled().Name)              // the made-up encoder makes no promise of this
                {
                    continue;
                }

                float[] plain = values[..row], b = new float[row];
                plain[type.BlockSize / 2] = 0f;
                type.Decode(EncodedIn(type, plain, effort), b);
                foreach (float odd in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
                {
                    float[] spoiled = values[..row], a = new float[row];
                    spoiled[type.BlockSize / 2] = odd;
                    type.Decode(EncodedIn(type, spoiled, effort), a);
                    double Beside(float[] decoded) => Enumerable.Range(0, row).Where(i => i != type.BlockSize / 2).Sum(i => Math.Pow((double)plain[i] - decoded[i], 2));
                    double energy = plain.Sum(v => (double)v * v), with = Beside(a), without = Beside(b);
                    Check(with <= without * 2.5 + 0.05 * energy, $"effort {effort}: beside a value of {odd} the others' error is {with}, {without} beside a 0 (energy {energy})");
                }
            }
        });

        // A plain integer type saved with a scale a row: the row's other codes are the ones it has with a 0 there.
        float[] infinite = Normals(new Random(62), 2 * 40), zero = (float[])infinite.Clone();
        (infinite[7], zero[7]) = (float.PositiveInfinity, 0f);
        (infinite[45], zero[45]) = (float.NaN, 0f);
        byte[] withOdd = SavedIn(ElementType.Int8, infinite, 2), withZero = SavedIn(ElementType.Int8, zero, 2);
        Check(Enumerable.Range(0, infinite.Length).All(i => i is 7 or 45 || withOdd[i] == withZero[i]), "int8 saved with a scale a row: a NaN or an infinity changes the codes beside it");

        Console.WriteLine($"    root of the error's share of the energy, normal values, searched and a first guess: {string.Join(", ", errors.OfType<string>())}");
    }

    // The bytes of a saved tensor, and the dtype it was saved under.
    private static (string DType, byte[] Bytes) SavedBytes(string path, string tensor)
    {
        using var reader = SafeTensorsReader.Open(path);
        var info = reader.Tensors[tensor];
        using var file = File.OpenHandle(info.File);
        byte[] bytes = new byte[info.Length];
        Check(RandomAccess.Read(file, bytes, info.Offset) == bytes.Length, $"{tensor}: {info.Length} bytes at {info.Offset}");
        return (info.DType, bytes);
    }

    private static byte[] SavedIn(ElementType type, float[] values, int rows)
    {
        string folder = Directory.CreateTempSubdirectory("idrak-type-writing-").FullName;
        try
        {
            string path = Path.Combine(folder, "model.safetensors");
            SafeTensorsWriter.Write(path, [("w", new[] { rows, values.Length / rows }, values)], type);
            var (dtype, bytes) = SavedBytes(path, "w");
            Check(dtype == SafeTensorsWriter.DTypeOf(type).Name && bytes.Length == type.ByteCount(values.Length), $"{type.Name}: saved as {dtype} in {bytes.Length} bytes");
            return bytes;
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static byte[] RawBytes(Tensor stored) => MemoryMarshal.AsBytes<float>(stored.ToArray()).ToArray();

    // The rows of a cache written through the format a type's name gives: [heads, steps] rows of `dim` values from position 1.
    private static byte[][] CachedRows(string name, float[] source, int heads, int steps, int dim, Device device)
    {
        var layout = KeyValueLayouts.Get(name);
        using var scope = new TensorScope();
        using var noGrad = Autograd.NoGrad();
        using var cache = new KeyValueCache(heads, steps + 3, dim, device, layout);
        using var position = Tensor.From([1f], [1], device);
        var rows = Tensor.From(source, [heads, steps, dim], device);
        layout.Write(rows, rows, cache, position);
        var type = ElementTypes.Get(name);
        int stride = 4 * layout.RowWidth(dim), size = (int)type.ByteCount(type.RowValues(dim));
        byte[] keys = RawBytes(cache.Keys), values = RawBytes(cache.Values);
        Check(keys.AsSpan().SequenceEqual(values), $"{name}: the same rows as keys and as values are not the same bytes");
        return [.. Enumerable.Range(0, heads * steps).Select(r => keys.AsSpan((r / steps * (steps + 3) + 1 + r % steps) * stride, size).ToArray())];
    }

    // What the CPU writes for each of those rows at every step, filled up to whole blocks with zeros.
    private static byte[][] ExpectedRows(ElementType type, float[] source, int dim) => [.. source.Chunk(dim).Select(row =>
    {
        float[] whole = new float[type.RowValues(dim)];
        row.CopyTo(whole, 0);
        return EncodedIn(type, whole, BlockWriters.StepEffort);
    })];

    private static bool SameRows(byte[][] a, byte[][] b) => a.Length == b.Length && a.Zip(b).All(p => p.First.AsSpan().SequenceEqual(p.Second));

    private static byte[] PackedBytes(string name, float[] values, int rows, int columns, Device device)
    {
        using var weight = PackedWeightFormats.Pack(PackedWeightFormats.Get(name), values, rows, columns, device);
        Check(weight is StoredWeight, $"{name}: packed as {weight.Name}, not kept in the type");
        var stored = (StoredWeight)weight;
        return stored.StoredValues.ToBytes()[..checked((int)(columns * stored.Type.ByteCount(stored.Type.RowValues(rows))))];
    }

    private static void GenericWriting(Device device)
    {
        const byte Mark = 0x77;
        var random = new Random(67);
        var silent = WrittenTypes().Where(t => HoldsReals(t) && t.Writer is null && BlockWriters.For(t) is GeneralBlockWriter).ToList();
        Check(silent.Count >= MadeUpTypes().Count() + OddTypes().Count + 20, $"types with no writing of their own: {string.Join(", ", silent.Select(t => t.Name))}");
        foreach (var type in silent)
        {
            bool registered = ElementTypes.Find(type.Name) is not null;
            if (!registered)
            {
                ElementTypes.Register(type);
            }

            try
            {
                int row = RowOf(type, 1);
                float[] values = Normals(random, 2 * row, 0.05f);

                // The library's, then an app's in its place, then the library's again.
                foreach (bool app in new[] { false, true, false })
                {
                    if (app)
                    {
                        BlockWriters.Register(Marking(BlockWriters.Generic, Mark));
                    }

                    try
                    {
                        string by = app ? "the app's general method" : "the library's general method";
                        byte[] expected = EncodedIn(type, values);
                        Check(BlockWriters.For(type) is GeneralBlockWriter == !app && Marked(expected, Mark) == app, $"{type.Name} is written by {BlockWriters.For(type)?.GetType().Name ?? "nothing"}, not {by}");
                        Check(SavedIn(type, values, 2).AsSpan().SequenceEqual(expected), $"{type.Name}: the save holds other bytes than {by} writes");
                        if (KeyValueLayouts.FormatOf(KeyValueLayouts.Get(type.Name)) == KeyValueFormat.Custom)
                        {
                            Check(SameRows(CachedRows(type.Name, values, 1, 2, row, device), ExpectedRows(type, values, row)), $"{device}, {type.Name}: the cache holds other bytes than {by} writes");
                        }

                        // The packed matrix is [inputs, outputs], each output's column a row of the type.
                        Check(PackedBytes(type.Name, Transposed(values, 2, row), row, 2, device).AsSpan().SequenceEqual(expected), $"{device}, {type.Name}: packed weights hold other bytes than {by} writes");
                    }
                    finally
                    {
                        if (app)
                        {
                            BlockWriters.Unregister(BlockWriters.Generic);
                        }
                    }
                }

                // Left without a method by the user: a type with a quick form goes on with that, any other is read only.
                BlockWriters.Choice = $"{type.Name}=none";
                try
                {
                    if (type.QuickWriting && type.Encoder is not null)
                    {
                        Check(EncodedIn(type, values).AsSpan().SequenceEqual(EncodedIn(type, values, 0)), $"{type.Name}: with no method its quick form writes at every effort");
                        continue;
                    }

                    Check(type.FromFloat32 is null && type.Encoder is null, $"{type.Name} is still written with no general method");
                    ThrowsNaming<NotSupportedException>(() => type.Encode(values, new byte[type.ByteCount(values.Length)]), "encoding in a type nothing writes", type.Name, "Encoder", "none");
                    ThrowsNaming<NotSupportedException>(() => SafeTensorsWriter.DTypeOf(type), "a save in a type nothing writes", type.Name, "Encoder", "none");
                    ThrowsNaming<NotSupportedException>(() => KeyValueLayouts.Get(type.Name), "a cache in a type nothing writes", type.Name, "Encoder", "none");
                }
                finally
                {
                    BlockWriters.Choice = null;
                }
            }
            finally
            {
                if (!registered)
                {
                    ElementTypes.Unregister(type.Name);
                }
            }
        }
    }

    // Whether matrices are saved in the type: buffers' types and unregistered ones are not.
    private static bool Saves(ElementType type)
    {
        try
        {
            SafeTensorsWriter.DTypeOf(type);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    private static void ChangedWriting(Device device)
    {
        const byte Own = 0x11, Named = 0x22;
        var random = new Random(71);
        int saved = 0, cached = 0;
        BlockWriters.Register(Marking("test-named", Named));
        try
        {
            foreach (var type in WrittenTypes())
            {
                bool registered = ElementTypes.Find(type.Name) is not null;
                bool reals = HoldsReals(type), written = type.FromFloat32 is not null;
                int row = RowOf(type, 16);
                float[] values = Normals(random, 2 * row);
                float[] matrix = Transposed(values, 2, row);
                byte[]? library = null;
                With(new ElementType(type) { Writer = Marking("test-own", Own) }, () =>
                {
                    var mine = ElementTypes.Get(type.Name);
                    Check(!ReferenceEquals(mine, type) && ReferenceEquals(ElementTypes.Registered(type), mine) && !ElementTypes.IsUnchanged(type) && !ElementTypes.IsUnchanged(mine),
                        $"{type.Name}: an app's version is registered");
                    Check(type.FromFloat32 is not null == written, $"{type.Name}: the library's own is changed by a copy of it");
                    foreach (byte mark in new[] { Own, Named, Own })
                    {
                        BlockWriters.Choice = mark == Named ? $"{type.Name}=test-named" : null;
                        string by = mark == Named ? "the method chosen by name" : "the type's own version";
                        if (Saves(mine))
                        {
                            Check(Marked(SavedIn(mine, values, 2), mark), $"{type.Name}: the save is not written by {by}");
                            saved++;
                        }

                        if (reals)
                        {
                            Check(CachedRows(type.Name, values, 1, 2, row, device).All(r => Marked(r, mark)), $"{device}, {type.Name}: the cache is not written by {by}");
                            Check(Marked(PackedBytes(type.Name, matrix, row, 2, device), mark), $"{device}, {type.Name}: packed weights are not written by {by}");
                            cached++;
                        }
                    }
                });

                var back = ElementTypes.Find(type.Name);
                Check(registered ? ReferenceEquals(back, type) && ElementTypes.IsUnchanged(type) : back is null || ReferenceEquals(back, type), $"{type.Name}: unregistered, the library's is back");
                if (registered && written && Saves(type))
                {
                    library = SavedIn(type, values, 2);
                    float[] scaled = values;
                    if (type is { IsInteger: true, BlockSize: 1 })                 // saved with a scale a row
                    {
                        scaled = [.. values.Chunk(row).SelectMany(r => r.Select(v => v / (r.Max(MathF.Abs) / (float)type.MaxValue)))];
                    }

                    Check(library.AsSpan().SequenceEqual(EncodedIn(type, scaled)) && !Marked(library, Own), $"{type.Name}: unregistered, the save does not hold the library's bytes");
                }

                if (registered && written && reals)
                {
                    // The tuned formats of the built-in names lay a cache out their own way; the others are the type's rows.
                    if (KeyValueLayouts.FormatOf(KeyValueLayouts.Get(type.Name)) == KeyValueFormat.Custom && type.Name != ElementType.Float32.Name)
                    {
                        Check(SameRows(CachedRows(type.Name, values, 1, 2, row, device), ExpectedRows(type, values, row)), $"{device}, {type.Name}: unregistered, the cache does not hold the library's bytes");
                    }
                }
            }
        }
        finally
        {
            BlockWriters.Choice = null;
            BlockWriters.Unregister("test-named");
        }

        Check(saved > 60 && cached > 60, $"{saved} saves and {cached} caches checked");
    }

    private static void ChangedWritingMerged(Device device)
    {
        string folder = Directory.CreateTempSubdirectory("idrak-type-writing-").FullName;
        try
        {
            // An adapter with updates on two projections, merged as the model loads: one as wide as the largest block.
            string adapter = Path.Combine(folder, "adapter"), hf = WideModel(Path.Combine(folder, "wide"));
            using (var model = PretrainedModel.Load(hf, new PretrainedOptions { Device = Device.Cpu }))
            {
                model.AddAdapters(2, 4, ["q", "v"], seed: 1);
                model.SaveAdapter(adapter);
            }

            string adapterFile = Path.Combine(adapter, "adapter_model.safetensors");
            List<(string, int[], float[])> tensors;
            using (var reader = SafeTensorsReader.Open(adapterFile))
            {
                var random = new Random(3);
                tensors = [.. reader.Tensors.Values.Select(t => (t.Name, t.Shape, reader.Read(t.Name).Select(_ => (random.NextSingle() - 0.5f) * 0.2f).ToArray()))];
            }

            SafeTensorsWriter.Write(adapterFile, tensors, SafeTensorType.F32);
            using var merged = PretrainedModel.Load(hf, new PretrainedOptions { Device = device, MergeAdapter = adapter });
            const string Changed = "model.layers.0.self_attn.q_proj.weight";
            Dictionary<string, (string DType, int[] Shape, byte[] Bytes)> Save(ElementType type)
            {
                string into = Path.Combine(folder, "merged");
                merged.SaveHuggingFace(into, type);
                string path = Path.Combine(into, "model.safetensors");
                using var reader = SafeTensorsReader.Open(path);
                var all = reader.Tensors.Values.ToDictionary(t => t.Name, t => (t.DType, t.Shape, SavedBytes(path, t.Name).Bytes));
                reader.Dispose();
                Directory.Delete(into, recursive: true);
                return all;
            }

            var plain = Save(ElementType.Float32);
            float[] unmerged;
            float[] Values(string name) => MemoryMarshal.Cast<byte, float>(plain[name].Bytes).ToArray();
            using (var reader = SafeTensorsReader.Open(Path.Combine(hf, "model.safetensors")))
            {
                unmerged = reader.Read(Changed);
                Check(!SameBits(Values(Changed), unmerged), "the adapter changes the projection it is merged into");
            }

            // The commands write the type they are asked for: an adapter merged, and a file whose own weights are in blocks converted.
            string[] on = ["--cache", Path.Combine(folder, "cache"), "-d", device.ToString()];
            // Its merge adds in another order than a load's (the last bit of a value may differ), so its typed files are held against its own float32 one.
            ModelsJson(["merge", hf, adapter, "-o", Path.Combine(folder, "by-command"), "--type", "float32", .. on]);
            float[] byIt = MemoryMarshal.Cast<byte, float>(SavedBytes(Path.Combine(folder, "by-command", "model.safetensors"), Changed).Bytes).ToArray();
            Check(byIt.Zip(Values(Changed)).All(v => MathF.Abs(v.First - v.Second) <= 1e-6f), "the command's merge is the load's within rounding");
            foreach (string name in new[] { "q8_0", "q5_1", "fp8", "q4_k", "iq4_xs", "iq2_s" })
            {
                string byCommand = Path.Combine(folder, "by-command-" + name), converted = Path.Combine(folder, "converted-" + name);
                ModelsJson(["merge", hf, adapter, "-o", byCommand, "--type", name, .. on]);
                var type = ElementTypes.Get(name);
                string dtype = SafeTensorsWriter.DTypeOf(type).Name;
                var (stored, bytes) = SavedBytes(Path.Combine(byCommand, "model.safetensors"), Changed);
                Check(stored == dtype && bytes.AsSpan().SequenceEqual(EncodedIn(type, byIt)), $"idrak merge --type {name}: the merged projection is {stored}, or not the type's bytes; {bytes.Zip(EncodedIn(type, byIt)).Count(b => b.First != b.Second)} of {bytes.Length} bytes differ");
                ModelsJson(["convert", hf, converted, "--type", name, .. on]);
                (stored, bytes) = SavedBytes(Path.Combine(converted, "model.safetensors"), Changed);
                Check(stored == dtype && bytes.AsSpan().SequenceEqual(EncodedIn(type, unmerged)), $"idrak convert --type {name}: the projection is {stored}, or not the type's bytes; {bytes.Zip(EncodedIn(type, unmerged)).Count(b => b.First != b.Second)} of {bytes.Length} bytes differ");
            }

            const byte Own = 0x11;
            int matrices = 0;
            foreach (var type in WrittenTypes())
            {
                bool registered = ElementTypes.Find(type.Name) is not null;
                With(new ElementType(type) { Writer = Marking("test-own", Own) }, () =>
                {
                    var mine = ElementTypes.Get(type.Name);
                    if (!Saves(mine))
                    {
                        return;
                    }

                    string dtype = SafeTensorsWriter.DTypeOf(mine).Name;
                    int unit = RowOf(type, 1);
                    foreach (var (name, (stored, shape, bytes)) in Save(mine).Where(t => t.Value.Shape.Length == 2 && !t.Key.EndsWith("_scale", StringComparison.Ordinal)))
                    {
                        bool fits = shape[1] % unit == 0;
                        Check(fits == (stored == dtype) || type.Name == ElementType.Float32.Name, $"{type.Name}: {name} [{string.Join(", ", shape)}] saved as {stored}");
                        if (fits)
                        {
                            Check(Marked(bytes, Own), $"{type.Name}: {name} of the merged model is not written by the app's version");
                            matrices++;
                        }
                    }
                });

                if (!registered || type.FromFloat32 is null || !Saves(type) || type is { IsInteger: true, BlockSize: 1 })
                {
                    continue;
                }

                foreach (var (name, (stored, shape, bytes)) in Save(type).Where(t => t.Value.Shape.Length == 2 && t.Value.Shape[1] % RowOf(type, 1) == 0))
                {
                    Check(bytes.AsSpan().SequenceEqual(EncodedIn(type, Values(name))), $"{type.Name}: unregistered, {name} of the merged model does not hold the library's bytes ({stored})");
                }
            }

            Check(matrices > 100, $"{matrices} matrices of merged models checked");

            // A k and an iq format whole: the saved model loads, and answers near the one it was made from.
            var sequence = new TrainingSequence([1, 5, 9, 14, 3, 7], [true, true, true, true, true, true]);
            float[] exact = SequenceLogits(merged, sequence);
            foreach (string name in new[] { "q6_k", "iq4_xs" })
            {
                string into = Path.Combine(folder, "whole-" + name);
                merged.SaveHuggingFace(into, ElementTypes.Get(name));
                using var read = PretrainedModel.Load(into, new PretrainedOptions { Device = device });
                float[] given = SequenceLogits(read, sequence);
                double off = Math.Sqrt(exact.Zip(given).Sum(p => Math.Pow((double)p.First - p.Second, 2)) / exact.Sum(v => (double)v * v));
                Check(off < (name == "q6_k" ? 0.06 : 0.25), $"{device}: a model saved in {name} answers {off} of the logits' size away");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // A one-layer model of random weights whose rows are 256 or 512 values: whole blocks of every registered type. The tiny
    // model's tokenizer.
    private static string WideModel(string folder)
    {
        const int Width = 256, Hidden = 512;
        string tiny = TestData(Path.Combine("gguf", "tiny-llama-hf"));
        Directory.CreateDirectory(folder);
        foreach (string file in new[] { "tokenizer.json", "tokenizer_config.json" })
        {
            File.Copy(Path.Combine(tiny, file), Path.Combine(folder, file));
        }

        var config = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(tiny, "config.json")))!;
        (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"], config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]) = (Width, Hidden, 1, 8, 8, 32);
        File.WriteAllText(Path.Combine(folder, "config.json"), config.ToJsonString());
        var random = new Random(7);
        int vocabulary = (int)config["vocab_size"]!;
        List<(string, int[], float[])> tensors = [("model.norm.weight", [Width], Filled(Width))];
        void Matrix(string name, int rows, int columns) => tensors.Add((name, [rows, columns], Normals(random, rows * columns, 1f / MathF.Sqrt(columns))));
        Matrix("model.embed_tokens.weight", vocabulary, Width);
        foreach (string name in new[] { "q", "k", "v", "o" })
        {
            Matrix($"model.layers.0.self_attn.{name}_proj.weight", Width, Width);
        }

        Matrix("model.layers.0.mlp.gate_proj.weight", Hidden, Width);
        Matrix("model.layers.0.mlp.up_proj.weight", Hidden, Width);
        Matrix("model.layers.0.mlp.down_proj.weight", Width, Hidden);
        tensors.Add(("model.layers.0.input_layernorm.weight", [Width], Filled(Width)));
        tensors.Add(("model.layers.0.post_attention_layernorm.weight", [Width], Filled(Width)));
        SafeTensorsWriter.Write(Path.Combine(folder, "model.safetensors"), tensors, SafeTensorType.F32);
        return folder;

        static float[] Filled(int count)
        {
            float[] ones = new float[count];
            Array.Fill(ones, 1f);
            return ones;
        }
    }

    private static void ChangedWritingElsewhere(Device device)
    {
        var random = new Random(73);
        foreach (string name in new[] { "bfloat16", "float16", "fp8", "q8_0", "q4_0" })
        {
            var library = ElementTypes.Get(name);
            var calls = new StrongBox<int>();
            // The library's bytes of half the values, so everything still runs and the calls are counted.
            var half = new BlockWriter("test-half", "half of each value", (_, values, _, effort, destination) =>
            {
                Interlocked.Increment(ref calls.Value);
                float[] less = new float[values.Length];
                for (int i = 0; i < less.Length; i++)
                {
                    less[i] = values[i] * 0.5f;
                }

                library.Write(less, destination, default, effort);
            });
            int Calls(Action run)
            {
                int before = Volatile.Read(ref calls.Value);
                run();
                return Volatile.Read(ref calls.Value) - before;
            }

            With(new ElementType(library) { Writer = half }, () =>
            {
                var mine = ElementTypes.Get(name);
                int dim = library.RowValues(32);
                float[] x = Normals(random, 4 * dim), w = Normals(random, dim * 3);
                int held = Calls(() =>
                {
                    using var scope = new TensorScope();
                    using var weight = Tensor.Persistent(w, [dim, 3], device, requiresGrad: true);
                    var input = Tensor.From(x, [4, dim], device);
                    using (ActivationMemory.CompressTo(ActivationMemory.Choose(name, compress: true)))
                    {
                        Check(ReferenceEquals(ActivationMemory.StoredType, mine) && !ActivationMemory.BFloat16, $"activations named {name} are held in {ActivationMemory.StoredType}");
                        var y = input.MatMul(weight);
                        ActivationMemory.Compress(input);
                        y.Sum().Backward();
                    }

                    float[] expected = [.. Enumerable.Range(0, dim).Select(c => Enumerable.Range(0, 4).Sum(r => x[r * dim + c]) * 0.5f)];
                    float[] given = weight.Grad!.ToArray();
                    float worst = Enumerable.Range(0, dim).Max(c => MathF.Abs(given[c * 3] - expected[c]));
                    Check(worst < 0.25f, $"{device}, activations in {name}: a gradient is {worst} from half of the inputs' sum");
                });
                Check(held > 0, $"{device}: activations named {name} are not written by the app's version");

                int moments = Calls(() =>
                {
                    using var parameter = Tensor.Persistent(Normals(random, 8192), [8192], device, requiresGrad: true);
                    using var optimizer = (Optimizer)OptimizerKinds.Get($"adamw/{name}").Create(new OptimizerRequest([parameter], new OptimizerSettings(0.01f, 0f)));
                    using var scope = new TensorScope();
                    parameter.Square().Sum().Backward();
                    optimizer.Step();
                });
                Check(moments > 0, $"{device}: moments named {name} are not written by the app's version");

                if (GradientCompressions.Find(name) is { } compression)
                {
                    Check(compression.Name == mine.Name && compression.Name != "bf16", $"gradients named {name} are sent by {compression.Name}");
                }

                Check(PackedWeightFormats.BuiltInOf(PackedWeightFormats.Get(name)) is null, $"weights named {name} are the library's own packing");
                foreach (bool deferred in new[] { false, true })
                {
                    int loads = Calls(() =>
                    {
                        using var model = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightTypes = $"layers.*={name}", Deferred = deferred });
                        if (deferred)
                        {
                            model.Place();
                        }

                        var wrong = model.NamedModules().Where(m => m.Path.StartsWith("layers.", StringComparison.Ordinal) && m.Module is Linear l
                            && !(l.PackedWeight is StoredWeight s && ReferenceEquals(s.Type, mine))).Select(m => m.Path).ToList();
                        Check(wrong.Count == 0, $"{device}, {name}, deferred {deferred}: not kept in the app's version: {string.Join(", ", wrong)}");
                    });
                    Check(loads > 0, $"{device}: weights loaded as {name} (deferred {deferred}) are not written by the app's version");
                }

                int vectors = Calls(() =>
                {
                    var index = new VectorIndex(dim, VectorMetric.Dot, mine);
                    index.Add(x[..dim]);
                    Check(MathF.Abs(index[0][0] - x[0] * 0.5f) < 0.5f, $"a vector's first value in {name}: {index[0][0]} for half of {x[0]}");
                });
                Check(vectors > 0, $"vectors in {name} are not written by the app's version");
            });

            Check(ElementTypes.IsUnchanged(library), $"{name}: the library's is back");
        }

        Check(PackedWeightFormats.BuiltInOf(PackedWeightFormats.Get("bfloat16")) == PackedFormat.BFloat16 && KeyValueLayouts.FormatOf(KeyValueLayouts.Get("bfloat16")) == KeyValueFormat.BFloat16
            && GradientCompressions.Find("bfloat16")?.Name == "bf16" && ReferenceEquals(ActivationMemory.Choose(null, compress: true), ElementType.BFloat16), "unregistered, bfloat16 takes its own kernels again");
    }

    private static void DeviceDivisions(Device device)
    {
        // Blocks of two values, stored as the first over the second.
        With(new ElementType
        {
            Name = "made_up_ratio", Summary = "two values' quotient", BlockSize = 2, BlockBits = 32, IsFloat = true, IsSigned = true, Decoder = BlockProgram.Create(2, 4, (b, _) => b.Single(0)),
            Encoder = BlockProgram.CreateEncoder(2, 4, b => [(b.Value(0) / b.Value(1)).AsInt()]),
        }, () =>
        {
            const int Steps = 64, Dim = 4096;
            var type = ElementTypes.Get("made_up_ratio");
            var random = new Random(83);
            using var scope = new TensorScope();
            using var none = Autograd.NoGrad();
            Func<int, float>[] kinds =
            [
                _ => BitConverter.Int32BitsToSingle(random.Next(int.MinValue, int.MaxValue)),                                    // any bits
                _ => BitConverter.Int32BitsToSingle(0x3F800000 | random.Next(1 << 23)),                                          // the hardest to round
                i => (random.NextSingle() - 0.5f) * MathF.ScaleB(1f, i % 2 == 0 ? -random.Next(100, 140) : random.Next(-20, 20)),    // subnormal results
            ];
            foreach (var kind in kinds)
            {
                float[] pairs = [.. Enumerable.Range(0, Steps * Dim).Select(kind)];
                (pairs[0], pairs[1], pairs[2], pairs[3], pairs[4], pairs[5]) = (0f, 0f, 1f, 0f, float.NegativeInfinity, float.PositiveInfinity);
                Tensor source = Tensor.From(pairs, [1, Steps, Dim], device), cache = Tensor.Zeros([1, Steps, type.RowWords(Dim)], device), position = Tensor.From([0f], [1], device);
                device.Backend.KeyValueWriteStored(source.Storage, cache.Storage, position.Storage, 1, Steps, Steps, Dim, type);
                float[] given = cache.ToArray(), expected = [.. Enumerable.Range(0, given.Length).Select(i => pairs[2 * i] / pairs[2 * i + 1])];
                if (!SameFloats(expected, given, out int at))
                {
                    throw new InvalidOperationException($"{device}: {pairs[2 * at]:R} / {pairs[2 * at + 1]:R} is {expected[at]:R}, not {given[at]:R}");
                }
            }
        });
    }

    private static void DeviceBytes(Device device)
    {
        var random = new Random(79);
        var differ = new List<string>();
        int same = 0;
        foreach (var type in WrittenTypes().Where(t => HoldsReals(t) && KeyValueLayouts.FormatOf(KeyValueLayouts.For(t)) == KeyValueFormat.Custom && t.Name != ElementType.Float32.Name))
        {
            bool registered = ElementTypes.Find(type.Name) is not null;
            if (!registered)
            {
                ElementTypes.Register(type);
            }

            try
            {
                foreach (int dim in new[] { RowOf(type, 16), RowOf(type, 16) + 1 })     // whole blocks, and a row filled up with zeros
                {
                    // Ordinary sizes, a row of zeros, ties and large values: what a formula rounds and where it stops.
                    float[] source = [.. Normals(random, 3 * dim), .. new float[dim], .. Enumerable.Range(0, dim).Select(i => (i % 9 - 4) * 0.25f), .. Normals(random, dim, 1000f)];
                    byte[][] given = CachedRows(type.Name, source, 2, 3, dim, device), expected = ExpectedRows(type, source, dim);
                    int off = given.Zip(expected).Count(p => !p.First.AsSpan().SequenceEqual(p.Second));
                    if (off > 0)
                    {
                        differ.Add($"{type.Name} (rows of {dim}): {off} of {given.Length} rows");
                    }
                    else
                    {
                        same++;
                    }
                }
            }
            finally
            {
                if (!registered)
                {
                    ElementTypes.Unregister(type.Name);
                }
            }
        }

        Check(differ.Count == 0 && same > 80, $"{device} writes other bytes than the CPU: {string.Join("; ", differ)} ({same} the same)");

        // One only the CPU writes: the CPU's bytes on the device, counted, and the event says which type and why.
        var made = MadeUpTypes().First();
        string name = $"made_up_{device.Backend.Kind}_only";
        var silent = new ElementType { Name = name, Summary = made.Summary, BlockSize = made.BlockSize, BlockBits = made.BlockBits, IsFloat = true, IsSigned = true, Decoder = made.Decoder };
        var fallbacks = new HostFallbacks(device.Backend.Kind);
        float[] rows = Normals(random, 6 * made.BlockSize);
        foreach (string method in new[] { "test-own-method", BlockWriters.Generic, "test-chosen-method" })
        {
            long before = Kernels.HostCalls(device.Backend);
            using (Telemetry.Subscribe(fallbacks))
            {
                void Write()
                {
                    byte[][] given = CachedRows(name, rows, 2, 3, made.BlockSize, device);
                    Check(SameRows(given, ExpectedRows(ElementTypes.Get(name), rows, made.BlockSize)), $"{device}: a type written by '{method}' holds other bytes on the device");
                }

                if (method == "test-own-method")
                {
                    With(new ElementType(silent) { Writer = Marking(method, 0x33) }, Write);
                }
                else if (method == BlockWriters.Generic)
                {
                    int most = BlockWriters.ProgramSize;
                    BlockWriters.ProgramSize = 0;                                  // no program made for devices
                    try
                    {
                        With(silent, Write);
                    }
                    finally
                    {
                        BlockWriters.ProgramSize = most;
                    }
                }
                else
                {
                    BlockWriters.Register(Marking(method, 0x44));
                    BlockWriters.Choice = method;
                    try
                    {
                        With(silent, Write);
                    }
                    finally
                    {
                        BlockWriters.Choice = null;
                        BlockWriters.Unregister(method);
                    }
                }
            }

            bool cpu = device.Backend.Kind == "cpu";
            long calls = Kernels.HostCalls(device.Backend) - before;
            var named = fallbacks.Events.Where(e => e.Reason is { } why && why.Contains(name, StringComparison.Ordinal) && why.Contains($"'{method}'", StringComparison.Ordinal)).ToList();
            Check(cpu ? calls == 0 && fallbacks.Events.Count == 0 : calls > 0 && named.Count == 1,
                $"{device}: {calls} host calls for a type written by '{method}'; events: {string.Join("; ", fallbacks.Events)}");
        }
    }

    private static void CopiedTypes(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(CopiedTypes)))
        {
            return;
        }

        var random = new Random(83);
        var mark = Marking("test-own", 0x55);
        foreach (var type in WrittenTypes())
        {
            var copy = new ElementType(type);
            Check(copy.Name == type.Name && copy.Summary == type.Summary && copy.BlockSize == type.BlockSize && copy.BlockBits == type.BlockBits && copy.IsFloat == type.IsFloat
                && copy.IsSigned == type.IsSigned && copy.IsInteger == type.IsInteger && Equals(copy.Scales, type.Scales) && copy.Kernels.SequenceEqual(type.Kernels)
                && copy.Encoder?.Signature == type.Encoder?.Signature && ReferenceEquals(copy.Writer, type.Writer) && copy.QuickWriting == type.QuickWriting && copy.Decoder?.Signature == type.Decoder?.Signature,
                $"a copy of {type.Name} differs");
            if (type.FromFloat32 is not null && type.ToFloat32 is not null)
            {
                float[] values = Normals(random, RowOf(type, 64), 3f);
                Check(EncodedIn(type, values).AsSpan().SequenceEqual(EncodedIn(copy, values)), $"a copy of {type.Name} writes other bytes");
            }

            var renamed = new ElementType(type) { Name = "made_up_copy" };
            Check(renamed.Encoder?.Signature == type.Encoder?.Signature && renamed.FromFloat32 is not null == (type.FromFloat32 is not null), $"{type.Name} under another name is written otherwise");

            var changed = new ElementType(type) { Writer = mark };
            Check(changed.Encoder is null && ReferenceEquals(BlockWriters.For(changed), mark) && !changed.QuickWriting && changed.Decoder?.Signature == type.Decoder?.Signature && changed.Kernels.SequenceEqual(type.Kernels),
                $"{type.Name} with a writer of its own: encoder {changed.Encoder}, written by {BlockWriters.For(changed)?.Name}");
            if (type.Decoder is { } decoder && type.IsBlock)
            {
                var reread = new ElementType(type) { Decoder = decoder };
                Check(BlockWriters.For(reread, 0) is GeneralBlockWriter && reread.Writer is null && !reread.QuickWriting && reread.Kernels.Count == 0, $"{type.Name} read another way keeps the writing of the old one");
            }
        }

        var scaled = TinyScaled();
        var wider = new ElementType(scaled) { BlockBits = 64 };
        Check(wider.Decoder is null && wider.Encoder is null && wider.ToFloat32 is null, "a copy with another block keeps programs of the old one");
        ThrowsNaming<ArgumentException>(() => _ = new ElementType(scaled) { Encoder = scaled.Encoder, Writer = mark }, "a type given two ways to write", scaled.Name, "Writer", "Encoder");
        ThrowsNaming<ArgumentException>(() => _ = new ElementType(scaled) { Writer = mark, FromFloat32 = (_, _) => { } }, "a type given two ways to write", scaled.Name, "Writer", "FromFloat32");

        // A program and a conversion that write other bytes are found when the first kernel is made from the type.
        var apart = new ElementType(scaled) { Encoder = scaled.Encoder, FromFloat32 = (_, bytes) => bytes.Fill(1) };
        ThrowsNaming<InvalidOperationException>(() => apart.DecoderFor(1), "a type whose two ways to write differ", scaled.Name, "Encoder", "FromFloat32");
        var agree = new ElementType(scaled) { Encoder = scaled.Encoder, FromFloat32 = scaled.Encoder!.Encode };
        Check(agree.DecoderFor(1) is not null, "a type whose two ways to write agree is taken");

        // One step of a general method changed on the type: the method itself, made with the step, is what the type holds.
        var refused = new ElementType(scaled) { Writer = new BlockWriter("test-other", "never", (_, _, _, _, _) => { }, _ => false) };
        ThrowsNaming<NotSupportedException>(() => _ = refused.FromFloat32, "a type given a method that does not write it", scaled.Name, "test-other");
    }

    private static void MethodChoices(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(MethodChoices)))
        {
            return;
        }

        (int Values, float[] Weights, int Effort) seen = (0, [], -1);
        var method = new BlockWriter("test-seen", "keeps what it is given", (_, values, weights, effort, destination) =>
        {
            seen = (values.Length, weights.ToArray(), effort);
            destination.Fill(0x66);
        }, type => type.Name != "tq2_0");
        BlockWriters.Register(method);
        try
        {
            ElementType q8 = ElementTypes.Get("q8_0"), bf16 = ElementType.BFloat16, int4 = ElementType.Int4, plain = ElementType.Float32;
            IBlockWriter? By(ElementType type) => BlockWriters.For(type);
            var tiny = TinyScaled();
            Check(By(q8) is GeneralBlockWriter && q8.Encoder is not null && By(tiny) is null && ReferenceEquals(tiny.Encoder, new ElementType(tiny).Encoder), "nothing chosen: q8_0 is written by the general method, a type with a program by that");

            BlockWriters.Choice = "test-seen";                                      // for every type there is something to choose in
            Check(By(q8) == method && q8.Encoder is null && By(tiny) == method && tiny.Encoder is null && By(bf16) == method && By(ScaledTypes.Of(int4)) == method && By(ElementTypes.Get("q4_k")) == method, "one method for every type it writes");
            Check(By(plain) is null && By(int4) is null && By(ElementType.Int64) is null && By(ElementTypes.Get("tq2_0")) is GeneralBlockWriter, "float32, whole numbers and types it does not write keep their own");
            Check(!ElementTypes.IsUnchanged(bf16) && KeyValueLayouts.FormatOf(KeyValueLayouts.Get("bfloat16")) == KeyValueFormat.Custom && KeyValueLayouts.Get("bfloat16").Name == "bfloat16", "bfloat16 by a method takes no kernels of its own bytes");

            BlockWriters.Choice = "bf16=test-seen; int4=test-seen; q8_0=none; q4_1=none";
            Check(By(bf16) == method && By(q8) is null && q8.FromFloat32 is null && By(ElementTypes.Get("q4_1")) is null && ElementTypes.Get("q4_1").FromFloat32 is not null && By(ElementTypes.Get("q4_0")) is GeneralBlockWriter,
                "rules for one type each, a short name among them");
            Check(By(ScaledTypes.Of(int4)) == method && By(ScaledTypes.Of(int4, 64)) == method && By(int4) == method, "an integer's name stands for its scaled forms");

            BlockWriters.Choice = "q4_k=none";
            Check(ElementTypes.Get("q4_k").FromFloat32 is null && ElementTypes.Get("q5_k").FromFloat32 is not null, "none leaves q4_k with nothing that writes it");
            BlockWriters.Choice = "none";
            Check(ElementTypes.Get("q5_k").FromFloat32 is null && bf16.FromFloat32 is not null && tiny.FromFloat32 is not null, "none for every type: each is written as it says itself");
            BlockWriters.Choice = "generic; q4_k=test-seen";
            Check(By(tiny) is GeneralBlockWriter && By(bf16) is GeneralBlockWriter && By(plain) is null && By(ElementTypes.Get("q4_k")) == method, "the general method chosen by name comes before the types' own writing");

            BlockWriters.Choice = "q8_0=test-seen";
            float[] values = Normals(new Random(5), 64), weights = [.. values.Select(MathF.Abs)];
            byte[] bytes = new byte[q8.ByteCount(64)];
            q8.Encode(values, bytes);
            Check(seen.Values == 64 && seen.Weights.Length == 0 && seen.Effort == BlockWriters.Effort, $"encoding gives a method no weights and the effort set: {seen.Effort}");
            int effort = BlockWriters.Effort;
            BlockWriters.Effort = 3;
            try
            {
                q8.Encode(values, bytes);
                Check(seen.Effort == 3, $"the effort set reaches the method: {seen.Effort}");
                q8.Write(values, bytes, weights, effort: 0);
                Check(seen.Effort == 0 && SameBits(seen.Weights, weights), $"a call's own effort and weights reach the method: {seen.Effort}, {seen.Weights.Length} weights");
            }
            finally
            {
                BlockWriters.Effort = effort;
            }

            ThrowsNaming<ArgumentException>(() => q8.Write(values, bytes, weights.AsSpan(1)), "fewer weights than values", "63", "64");
            ThrowsNaming<NotRegisteredException>(() => BlockWriters.Choice = "no-such-method", "a method nobody registered", "no-such-method", "test-seen");
            ThrowsNaming<ArgumentException>(() => BlockWriters.Choice = "q8_0=", "a rule without a method", "q8_0=");
            Check(BlockWriters.Choice == "q8_0=test-seen", $"a refused choice changes nothing: {BlockWriters.Choice}");
            BlockWriters.Choice = "tq2_0=test-seen";
            ThrowsNaming<NotSupportedException>(() => BlockWriters.For(ElementTypes.Get("tq2_0")), "a method chosen for a type it does not write", "tq2_0", "test-seen");
            BlockWriters.Choice = "float32=generic";
            ThrowsNaming<NotSupportedException>(() => BlockWriters.For(plain), "the general method chosen for a type it does not write", "float32", "generic");
            ThrowsNaming<ArgumentException>(() => BlockWriters.Register(Marking("none", 0)), "a method named none", "none");
        }
        finally
        {
            BlockWriters.Choice = null;
            BlockWriters.Unregister("test-seen");
        }

        Check(ElementTypes.IsUnchanged(ElementType.BFloat16), "with no choice every type is the library's again");
    }
}
