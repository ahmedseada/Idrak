// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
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
using Idrak.Training;

// How a type is written belongs to the type: its own program or method, else the general method, and before both the one a user
// chose by name. Each check goes over every registered type and made-up ones, so a type added later is covered as it is.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] TypeWritingGroup =
    [
        ("type writing: the block formats written by formula give the ggml library's own bytes for a recorded sample, except the shared exponent one, whose error is never above it", FormulaBytes),
        ("type writing: every type's bytes follow from each block alone, a NaN or an infinity spoils no value beside it, and nothing is worse than storing zeros", BlocksAlone),
        ("type writing: a type that does not say how it is written goes to the method registered as generic (a slow one of the tests), in a save, a cache and packed weights, and is refused again without it", GenericWriting),
        ("type writing: over every type, a copy with its writing changed is what a save, packed weights and a cache on the device write; a method chosen by name comes before it; unregistered, the library's bytes are back", ChangedWriting),
        ("type writing: an adapter merged into a model saved in every type, as the type's registered version writes it, and with the library's bytes once unregistered", ChangedWritingMerged),
        ("type writing: activations, optimizer moments, vectors, gradient compression, deferred loads and packed weights named after a built-in take an app's version of it", ChangedWritingElsewhere),
        ("type writing: a device writes a type's bytes as the CPU does; one only the CPU writes goes there, counted, and the event names the type and the method", DeviceBytes),
        ("type writing: a division in a type's encoder gives the CPU's bits on every device that writes the type itself: any two floats, subnormals, infinities and results at both ends of the range", DeviceDivisions),
        ("type writing: a copied type keeps every part, a part given anew drops the copied ones it contradicts, and two ways to write one type are refused", CopiedTypes),
        ("type writing: methods by name: rules for every type, one type and its scaled forms, none, the effort and the values' weights, and what is refused", MethodChoices),
    ];

    // Every registered type, the made-up ones (3 values in 7 bytes, 5-bit codes into a table, 12-bit floats with no scale, 3-bit
    // codes across bytes) and plain integers with their scales.
    private static List<ElementType> WrittenTypes() =>
        [.. ElementTypes.All, .. MadeUpTypes(), TinyScaled(), ScaledTypes.Of(ElementType.Int4), ScaledTypes.Of(ElementType.UInt8, 64), ScaledTypes.Of(ElementType.Int8, 16)];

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

    private static byte[] EncodedIn(ElementType type, float[] values)
    {
        byte[] bytes = new byte[type.ByteCount(values.Length)];
        type.Encode(values, bytes);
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

    private static void WithGeneric(Action run)
    {
        BlockWriters.Register(new SlowWriter());
        try
        {
            run();
        }
        finally
        {
            BlockWriters.Unregister(BlockWriters.Generic);
        }
    }

    // A general method, plainly slow, that knows only what a type says of itself: which bits one value alone follows is found by
    // flipping each bit of a few blocks and decoding them. For given other bits (scales, patterns' numbers) the best of every code
    // is taken for each value; the other bytes are tried one at a time, every value of each, in one pass and one more per effort.
    private sealed class SlowWriter : IBlockWriter
    {
        private sealed record Shape(byte[] Own, (int At, byte Mask)[][] Places, (int Combinations, byte[] Mask, byte[] Bits)[] Rounds);

        private sealed record Work(byte[] All, float[] Decoded, byte[] Picked, byte[] Best, byte[] Trial, byte[] Tried);

        private static readonly ConditionalWeakTable<ElementType, Shape> Shapes = [];

        // What it wrote, by the block's values, weights and effort: a test writes the same blocks more than once.
        private static readonly ConditionalWeakTable<ElementType, ConcurrentDictionary<string, byte[]>> Done = [];

        public string Name => BlockWriters.Generic;

        public string Summary => "every code of every value, tried (the tests' own)";

        public bool Writes(ElementType type) => type.Decoder is not null && type.BlockBits % 8 == 0;

        public void Write(ElementType type, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, int effort, Span<byte> destination)
        {
            var shape = Shapes.GetValue(type, Probe);
            int size = type.BlockSize, bytes = type.BlockBits / 8, most = shape.Rounds.Select(r => r.Combinations).DefaultIfEmpty(1).Max();
            var work = new Work(new byte[most * bytes], new float[most * size], new byte[bytes], new byte[bytes], new byte[bytes], new byte[bytes]);
            var done = Done.GetOrCreateValue(type);
            for (int at = 0; at < values.Length / size; at++)
            {
                ReadOnlySpan<float> block = values.Slice(at * size, size), counts = weights.IsEmpty ? default : weights.Slice(at * size, size);
                var into = destination.Slice(at * bytes, bytes);
                string key = $"{effort} {Convert.ToHexString(MemoryMarshal.AsBytes(block))} {Convert.ToHexString(MemoryMarshal.AsBytes(counts))}";
                if (!done.TryGetValue(key, out byte[]? written))
                {
                    WriteBlock(type, shape, work, block, counts, effort, into);
                    done[key] = into.ToArray();
                }
                else
                {
                    written.CopyTo(into);
                }
            }
        }

        private static Shape Probe(ElementType type)
        {
            int size = type.BlockSize, bytes = type.BlockBits / 8;
            var random = new Random(77);
            int[] owner = [.. Enumerable.Repeat(-1, type.BlockBits)];              // the value a bit changes, -1 none, -2 several
            byte[] block = new byte[bytes];
            float[] before = new float[size], after = new float[size];
            for (int round = 0; round < 6; round++)
            {
                random.NextBytes(block);
                type.Decode(block, before);
                for (int bit = 0; bit < owner.Length; bit++)
                {
                    block[bit >> 3] ^= (byte)(1 << (bit & 7));
                    type.Decode(block, after);
                    block[bit >> 3] ^= (byte)(1 << (bit & 7));
                    for (int v = 0; v < size; v++)
                    {
                        if (BitConverter.SingleToInt32Bits(before[v]) != BitConverter.SingleToInt32Bits(after[v]))
                        {
                            owner[bit] = owner[bit] == -1 || owner[bit] == v ? v : -2;
                        }
                    }
                }
            }

            byte[] own = new byte[bytes];
            var codes = Enumerable.Range(0, size).Select(v => Enumerable.Range(0, owner.Length).Where(b => owner[b] == v).Reverse().ToArray()).ToArray();   // highest first
            foreach (int bit in codes.SelectMany(c => c))
            {
                own[bit >> 3] |= (byte)(1 << (bit & 7));
            }

            // Eight bits of each value's code at a time, the highest first.
            var rounds = new List<(int, byte[], byte[])>();
            for (int first = 0; first < codes.Max(c => c.Length); first += 8)
            {
                int width = Math.Min(8, codes.Max(c => c.Length) - first);
                byte[] mask = new byte[bytes], bits = new byte[bytes << width];
                foreach (int[] code in codes)
                {
                    foreach (var (bit, place) in code.Skip(first).Take(width).Select((b, i) => (b, width - 1 - i)))
                    {
                        mask[bit >> 3] |= (byte)(1 << (bit & 7));
                        for (int c = 0; c < 1 << width; c++)
                        {
                            bits[c * bytes + (bit >> 3)] |= (byte)(((c >> place) & 1) << (bit & 7));
                        }
                    }
                }

                rounds.Add((1 << width, mask, bits));
            }

            var places = codes.Select(c => c.GroupBy(b => b >> 3).Select(g => (g.Key, (byte)g.Aggregate(0, (m, b) => m | 1 << (b & 7)))).ToArray());
            return new Shape(own, [.. places], [.. rounds]);
        }

        private static void WriteBlock(ElementType type, Shape shape, Work work, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, int effort, Span<byte> destination)
        {
            int bytes = destination.Length;
            byte[] best = work.Best, trial = work.Trial, tried = work.Tried;
            new Random(5).NextBytes(best);
            double least = Fit(type, shape, work, values, weights, best);
            for (int pass = 0; pass <= effort; pass++)
            {
                for (int at = bytes - 1; at >= 0; at--)
                {
                    int shared = ~shape.Own[at] & 0xFF;
                    if (shared == 0)
                    {
                        continue;
                    }

                    best.CopyTo(trial, 0);
                    for (int given = 0; given < 256; given++)
                    {
                        if ((given & ~shared) != 0)
                        {
                            continue;
                        }

                        trial.CopyTo(tried, 0);
                        tried[at] = (byte)(trial[at] & shape.Own[at] | given);
                        double error = Fit(type, shape, work, values, weights, tried);
                        if (error < least)
                        {
                            least = error;
                            tried.CopyTo(best, 0);
                        }
                    }
                }
            }

            best.CopyTo(destination);
        }

        // The best code of each value for the block's other bits, put in `block`; the error left.
        private static double Fit(ElementType type, Shape shape, Work work, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, byte[] block)
        {
            int bytes = block.Length, size = values.Length;
            for (int i = 0; i < bytes; i++)
            {
                block[i] &= (byte)~shape.Own[i];
            }

            foreach (var (combinations, mask, bits) in shape.Rounds)
            {
                var all = work.All.AsSpan(0, bits.Length);
                var decoded = work.Decoded.AsSpan(0, combinations * size);
                for (int c = 0; c < bits.Length; c += bytes)
                {
                    for (int i = 0; i < bytes; i++)
                    {
                        all[c + i] = (byte)(block[i] | bits[c + i]);
                    }
                }

                type.Decode(all, decoded);
                byte[] picked = work.Picked;
                Array.Clear(picked);
                for (int v = 0; v < size; v++)
                {
                    int code = 0;
                    double nearest = double.PositiveInfinity;
                    for (int c = 0; c < combinations; c++)
                    {
                        double error = Cost(values[v], decoded[c * size + v], 1f);
                        if (error < nearest)
                        {
                            (nearest, code) = (error, c);
                        }
                    }

                    foreach (var (at, own) in shape.Places[v])
                    {
                        picked[at] |= (byte)(bits[code * bytes + at] & own);
                    }
                }

                for (int i = 0; i < bytes; i++)
                {
                    block[i] = (byte)(block[i] & ~mask[i] | picked[i]);
                }
            }

            var result = work.Decoded.AsSpan(0, size);
            type.Decode(block, result);
            double total = 0;
            for (int v = 0; v < size; v++)
            {
                total += Cost(values[v], result[v], weights.IsEmpty ? 1f : weights[v]);
            }

            return total;
        }

        // A value that is no number counts for nothing; a code that gives none is never taken.
        private static double Cost(float value, float decoded, float weight)
        {
            double off = (double)value - decoded;
            return !float.IsFinite(value) ? 0 : !float.IsFinite(decoded) ? double.PositiveInfinity : weight * off * off;
        }
    }

    private static void FormulaBytes(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(FormulaBytes)))
        {
            return;
        }

        // The count of values, the values, then the ggml library's bytes of them in each format, in this order.
        byte[] file = File.ReadAllBytes(TestData(Path.Combine("gguf", "formula-encoders.bin")));
        int count = BitConverter.ToInt32(file), at = 4 + 4 * count;
        float[] values = MemoryMarshal.Cast<byte, float>(file.AsSpan(4, 4 * count)).ToArray();
        foreach (string name in new[] { "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "tq1_0", "tq2_0", "mxfp4" })
        {
            var type = ElementTypes.Get(name);
            int size = (int)type.ByteCount(count), block = type.BlockBits / 8;
            byte[] expected = file[at..(at + size)], given = EncodedIn(type, values);
            at += size;
            if (name != "mxfp4")
            {
                int differs = expected.AsSpan().CommonPrefixLength(given);
                Check(differs == size, $"{name}: byte {differs % block} of block {differs / block} is {given[Math.Min(differs, size - 1)]}, not {expected[Math.Min(differs, size - 1)]}");
                continue;
            }

            float[] mine = new float[count], theirs = new float[count];
            type.Decode(given, mine);
            type.Decode(expected, theirs);
            int same = 0, blocks = count / type.BlockSize;
            for (int b = 0; b < blocks; b++)
            {
                double Error(float[] decoded) => Enumerable.Range(b * type.BlockSize, type.BlockSize).Sum(i => Math.Pow((double)values[i] - decoded[i], 2));
                double a = Error(mine), other = Error(theirs);
                same += expected.AsSpan(b * block, block).SequenceEqual(given.AsSpan(b * block, block)) ? 1 : 0;
                Check(a <= other * (1 + 1e-6), $"{name}, block {b}: error {a}, the ggml library's {other}");
            }

            Check(same > blocks / 2, $"{name}: {same} of {blocks} blocks the same as the ggml library's");
        }

        Check(at == file.Length, $"the sample holds {file.Length} bytes, read {at}");
    }

    private static void BlocksAlone(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(BlocksAlone)))
        {
            return;
        }

        WithGeneric(() =>
        {
            var types = WrittenTypes().Where(HoldsReals).ToList();
            string?[] errors = new string?[types.Count];
            Parallel.For(0, types.Count, at =>                                      // the general method is slow
            {
                var random = new Random(61 + at);
                var type = types[at];
                bool own = type.Encoder is not null || BlockWriters.For(type) is null;
                int row = RowOf(type, 1), count = Math.Max(row * 2, own ? RowOf(type, 512) : row * 2);
                float[] values = Normals(random, count, 0.1f);
                byte[] whole = EncodedIn(type, values);
                byte[] pieces = [.. Enumerable.Range(0, count / row).SelectMany(p => EncodedIn(type, values[(p * row)..((p + 1) * row)]))];
                Check(whole.AsSpan().SequenceEqual(pieces), $"{type.Name}: a row's bytes depend on the rows written with it");
                double error = RelativeError(type, values, whole);
                Check(error < 0.95, $"{type.Name}: an error of {error} of the values' energy is no better than storing zeros'");
                if (type.IsBlock)
                {
                    errors[at] = string.Create(CultureInfo.InvariantCulture, $"{type.Name} {Math.Sqrt(error):F4}{(own ? "" : "*")}");
                }

                if (!type.IsBlock || type.Name == TinyScaled().Name)               // the made-up encoder makes no promise of this
                {
                    return;
                }

                float[] plain = values[..row], b = new float[row];
                plain[type.BlockSize / 2] = 0f;
                type.Decode(EncodedIn(type, plain), b);
                foreach (float odd in own ? [float.NaN, float.PositiveInfinity, float.NegativeInfinity] : new[] { float.NaN })
                {
                    float[] spoiled = values[..row], a = new float[row];
                    spoiled[type.BlockSize / 2] = odd;
                    type.Decode(EncodedIn(type, spoiled), a);
                    double Beside(float[] decoded) => Enumerable.Range(0, row).Where(i => i != type.BlockSize / 2).Sum(i => Math.Pow((double)plain[i] - decoded[i], 2));
                    double energy = plain.Sum(v => (double)v * v), with = Beside(a), without = Beside(b);
                    Check(with <= without * 1.5 + 1e-3 * energy, $"{type.Name}: beside a value of {odd} the others' error is {with}, {without} beside a 0 (energy {energy})");
                }
            });

            // A plain integer type saved with a scale a row: the row's other codes are the ones it has with a 0 there.
            float[] odd = Normals(new Random(62), 2 * 40), zero = (float[])odd.Clone();
            (odd[7], zero[7]) = (float.PositiveInfinity, 0f);
            (odd[45], zero[45]) = (float.NaN, 0f);
            byte[] withOdd = SavedIn(ElementType.Int8, odd, 2), withZero = SavedIn(ElementType.Int8, zero, 2);
            Check(Enumerable.Range(0, odd.Length).All(i => i is 7 or 45 || withOdd[i] == withZero[i]), "int8 saved with a scale a row: a NaN or an infinity changes the codes beside it");

            Console.WriteLine($"    root of the error's share of the energy, normal values (* the tests' slow general method): {string.Join(", ", errors.OfType<string>())}");
        });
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

    // What the CPU's conversion writes for each of those rows, filled up to whole blocks with zeros.
    private static byte[][] ExpectedRows(ElementType type, float[] source, int dim) => [.. source.Chunk(dim).Select(row =>
    {
        float[] whole = new float[type.RowValues(dim)];
        row.CopyTo(whole, 0);
        return EncodedIn(type, whole);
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
        var random = new Random(67);
        int effort = BlockWriters.Effort;
        var silent = WrittenTypes().Where(t => HoldsReals(t) && t.FromFloat32 is null).ToList();
        Check(silent.Count >= MadeUpTypes().Count(), $"types with no writing of their own: {string.Join(", ", silent.Select(t => t.Name))}");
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
                ThrowsNaming<NotSupportedException>(() => SafeTensorsWriter.DTypeOf(type), "a save in a type nothing writes", type.Name, "Encoder", "generic");
                ThrowsNaming<NotSupportedException>(() => KeyValueLayouts.Get(type.Name), "a cache in a type nothing writes", type.Name, "Encoder", "generic");
                BlockWriters.Effort = 0;                                           // the method is slow, and the bytes' way is the test
                WithGeneric(() =>
                {
                    Check(BlockWriters.For(type) is SlowWriter && type.Encoder is null, $"{type.Name} is written by {BlockWriters.For(type)?.Name ?? "nothing"}");
                    byte[] expected = EncodedIn(type, values);
                    Check(SavedIn(type, values, 2).AsSpan().SequenceEqual(expected), $"{type.Name}: the save holds other bytes than the general method writes");
                    Check(SameRows(CachedRows(type.Name, values, 1, 2, row, device), ExpectedRows(type, values, row)), $"{device}, {type.Name}: the cache holds other bytes than the general method writes");
                    // The packed matrix is [inputs, outputs], each output's column a row of the type.
                    Check(PackedBytes(type.Name, Transposed(values, 2, row), row, 2, device).AsSpan().SequenceEqual(expected), $"{device}, {type.Name}: packed weights hold other bytes than the general method writes");
                });
                Check(type.FromFloat32 is null, $"{type.Name} is still written with no general method");
                ThrowsNaming<NotSupportedException>(() => type.Encode(values, new byte[type.ByteCount(values.Length)]), "encoding in a type nothing writes", type.Name);
            }
            finally
            {
                BlockWriters.Effort = effort;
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
        int effort = BlockWriters.Effort;
        string folder = Directory.CreateTempSubdirectory("idrak-type-writing-").FullName;
        try
        {
            // An adapter with updates on two projections, merged as the model loads.
            string adapter = Path.Combine(folder, "adapter"), hf = TestData(Path.Combine("gguf", "tiny-llama-hf"));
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
            float[] Values(string name) => MemoryMarshal.Cast<byte, float>(plain[name].Bytes).ToArray();
            using (var reader = SafeTensorsReader.Open(Path.Combine(hf, "model.safetensors")))
            {
                Check(!SameBits(Values(Changed), reader.Read(Changed)), "the adapter changes the projection it is merged into");
            }

            // The commands write the type they are asked for: an adapter merged, and a file whose own weights are in blocks converted.
            string[] on = ["--cache", Path.Combine(folder, "cache"), "-d", device.ToString()];
            foreach (string name in new[] { "q8_0", "q5_1", "fp8" })
            {
                string byCommand = Path.Combine(folder, "by-command-" + name), converted = Path.Combine(folder, "converted-" + name);
                ModelsJson(["merge", hf, adapter, "-o", byCommand, "--type", name, .. on]);
                var type = ElementTypes.Get(name);
                string dtype = SafeTensorsWriter.DTypeOf(type).Name;
                var (stored, bytes) = SavedBytes(Path.Combine(byCommand, "model.safetensors"), Changed);
                Check(stored == dtype && bytes.AsSpan().SequenceEqual(EncodedIn(type, Values(Changed))), $"idrak merge --type {name}: the merged projection is {stored}, or not the type's bytes");
                ModelsJson(["convert", TestData("gguf/tiny-qwen3-q8.gguf"), converted, "--type", name, .. on]);
                Check(SavedBytes(Path.Combine(converted, "model.safetensors"), Changed).DType == dtype, $"idrak convert --type {name}: a matrix is not saved in it");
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

            // One the general method writes, whole: the saved model loads, and holds what the method wrote.
            var made = MadeUpTypes().Last();
            With(made, () => WithGeneric(() =>
            {
                BlockWriters.Effort = 0;                                           // a whole model by the slow method
                var save = Save(made);
                Check(save[Changed].Bytes.AsSpan().SequenceEqual(EncodedIn(made, Values(Changed))), $"{made.Name}: the merged projection is not the general method's bytes");
                double error = RelativeError(made, Values(Changed), save[Changed].Bytes);
                Check(error < 0.05, $"{made.Name}: the merged projection's error is {error} of its energy");
            }));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            BlockWriters.Effort = effort;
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
            var half = new BlockWriter("test-half", "half of each value", (_, values, _, _, destination) =>
            {
                Interlocked.Increment(ref calls.Value);
                float[] less = new float[values.Length];
                for (int i = 0; i < less.Length; i++)
                {
                    less[i] = values[i] * 0.5f;
                }

                library.Encode(less, destination);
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
        foreach (var type in WrittenTypes().Where(t => HoldsReals(t) && t.Encoder is not null && KeyValueLayouts.FormatOf(KeyValueLayouts.For(t)) == KeyValueFormat.Custom && t.Name != ElementType.Float32.Name))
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

        Check(differ.Count == 0 && same > 20, $"{device} writes other bytes than the CPU: {string.Join("; ", differ)} ({same} the same)");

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
                    With(silent, () => WithGeneric(Write));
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
                && ReferenceEquals(copy.Encoder, type.Encoder) && ReferenceEquals(copy.Writer, type.Writer) && copy.Decoder?.Signature == type.Decoder?.Signature, $"a copy of {type.Name} differs");
            if (type.FromFloat32 is not null && type.ToFloat32 is not null)
            {
                float[] values = Normals(random, RowOf(type, 64), 3f);
                Check(EncodedIn(type, values).AsSpan().SequenceEqual(EncodedIn(copy, values)), $"a copy of {type.Name} writes other bytes");
            }

            var renamed = new ElementType(type) { Name = "made_up_copy" };
            Check(ReferenceEquals(renamed.Encoder, type.Encoder) && renamed.FromFloat32 is not null == (type.FromFloat32 is not null), $"{type.Name} under another name is written otherwise");

            var changed = new ElementType(type) { Writer = mark };
            Check(changed.Encoder is null && ReferenceEquals(BlockWriters.For(changed), mark) && changed.Decoder?.Signature == type.Decoder?.Signature && changed.Kernels.SequenceEqual(type.Kernels),
                $"{type.Name} with a writer of its own: encoder {changed.Encoder}, written by {BlockWriters.For(changed)?.Name}");
            if (type.Decoder is { } decoder && type.IsBlock)
            {
                var reread = new ElementType(type) { Decoder = decoder };
                Check(reread.Encoder is null && reread.FromFloat32 is null && reread.Kernels.Count == 0, $"{type.Name} read another way keeps the writing of the old one");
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
            Check(By(q8) is null && q8.Encoder is not null, "nothing chosen: q8_0 is written by its own program");

            BlockWriters.Choice = "test-seen";                                      // for every type there is something to choose in
            Check(By(q8) == method && q8.Encoder is null && By(bf16) == method && By(ScaledTypes.Of(int4)) == method && By(ElementTypes.Get("q4_k")) == method, "one method for every type it writes");
            Check(By(plain) is null && By(int4) is null && By(ElementType.Int64) is null && By(ElementTypes.Get("tq2_0")) is null, "float32, whole numbers and types it does not write keep their own");
            Check(!ElementTypes.IsUnchanged(bf16) && KeyValueLayouts.FormatOf(KeyValueLayouts.Get("bfloat16")) == KeyValueFormat.Custom && KeyValueLayouts.Get("bfloat16").Name == "bfloat16", "bfloat16 by a method takes no kernels of its own bytes");

            BlockWriters.Choice = "bf16=test-seen; int4=test-seen; q8_0=none";
            Check(By(bf16) == method && By(q8) is null && q8.Encoder is not null && By(ElementTypes.Get("q4_0")) is null, "rules for one type each, a short name among them");
            Check(By(ScaledTypes.Of(int4)) == method && By(ScaledTypes.Of(int4, 64)) == method && By(int4) == method, "an integer's name stands for its scaled forms");

            WithGeneric(() =>
            {
                BlockWriters.Choice = "q4_k=none";
                Check(ElementTypes.Get("q4_k").FromFloat32 is null && ElementTypes.Get("q5_k").FromFloat32 is not null, "none leaves q4_k with nothing that writes it");
                BlockWriters.Choice = "none";
                Check(ElementTypes.Get("q5_k").FromFloat32 is null && q8.FromFloat32 is not null, "none for every type: each is written as it says itself");
            });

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
