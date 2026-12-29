// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Generation;

// Element types' decoding described once for every device (BlockProgram): the programs' values against the types' own
// conversions, widened and at constant positions, a type an app defines from its program alone, and the input's gradient
// through stored weights.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] BlockProgramsGroup =
    [
        ("block programs: every registered type's decoder (each of ggml's block formats has one) gives its conversion's values bit for bit, plain, widened to 2 to 32 lanes and at constant positions; a program that disagrees with its type is refused naming the type", BlockProgramValues),
        ("block programs: blocks of any number of values (3, 5, 6, 7, 12, 1,021 and more) widen to 2 to 64 lanes as whole blocks joined, giving the plain program's values bit for bit at a position known only as it runs and at constant ones, where nothing is left of finding the block; joined blocks past 32,768 values are refused, and programs whose lanes divide their blocks stay the ones they were", JoinedBlocks),
        ("block programs: types an app defines from a decoder alone (5 bits a value with a codebook, 3 values in 7 bytes, 12-bit floats) multiply as the float32 weights bit for bit on every device that stores decoded formats", AppDefinedTypes),
        ("block programs: the input's gradient through stored weights equals the float32 weights' bit for bit on the CPU and within rounding on a device, with nothing expanded whole", StoredGradients),
        ("block programs: the CPU's compiled vector code gives the interpreted values bit for bit, for every registered type and made-up ones, from one block to many (blocks that fill no whole vector, shifts and tables read from the data)", CompiledPrograms),
        ("block programs: a type's encoder as the CPU's vector code stores the interpreter's bytes, 8 blocks at a time and 4, whole vectors of blocks or a rest (halves, whole numbers past their range, NaNs, words that share a block's end)", CompiledEncoders),
        ("block programs: the decoders shipped as C# are what the types' programs give (--write-decoders)", ShippedDecodersAreCurrent),
        ("block programs: the CPU's stored product gives the float32 product's bits whichever vectors run it (8 lanes, 4 as on ARM, or a panel), for few rows and many, widths that fill no vector, and a scale a row", StoredProductVectors),
        ("block programs: a type described both ways stores and reads a key/value cache on every device (a row's padding zeros, blocks ending within a word), attends as the float32 cache over its values, and its tables and experts give the float32 ones'", TypedCacheAndTables),
    ];

    private static bool SameFloats(ReadOnlySpan<float> a, ReadOnlySpan<float> b, out int at)
    {
        for (at = 0; at < a.Length; at++)
        {
            if (BitConverter.SingleToInt32Bits(a[at]) != BitConverter.SingleToInt32Bits(b[at]) && !(float.IsNaN(a[at]) && float.IsNaN(b[at])))
            {
                return false;
            }
        }

        return true;
    }

    private static void BlockProgramValues(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(BlockProgramValues)))
        {
            return;
        }

        var random = new Random(11);
        foreach (var type in ElementTypes.All.Where(t => t.ToFloat32 is not null))
        {
            if (type.Decoder is not { } plain)
            {
                Check(!type.IsBlock && type.BlockBits >= 32, $"{type}: no decoder");
                continue;
            }

            Check(ReferenceEquals(type.DecoderFor(1), plain), $"{type}: one lane is the decoder");
            int values = 32 * Math.Max(plain.BlockValues, 8);
            var bytes = new byte[type.ByteCount(values)];
            random.NextBytes(bytes);
            float[] expected = new float[values], given = new float[values];
            type.ToFloat32!(bytes, expected);
            for (int lanes = 1; lanes <= 32; lanes *= 2)
            {
                if (!plain.CanWiden(lanes) || values % plain.Widen(lanes).BlockValues != 0)
                {
                    continue;
                }

                plain.Widen(lanes).Decode(bytes, given);
                Check(SameFloats(expected, given, out int at), $"{type}, {lanes} lanes: value {at} is {given[at < values ? at : 0]}, not {expected[at < values ? at : 0]}");
            }

            // A constant position decodes that value for every position of the block.
            for (int first = 0; first < plain.BlockValues; first += Math.Max(1, plain.BlockValues / 7))
            {
                plain.At(first).Decode(bytes, given);
                bool same = Enumerable.Range(0, values / plain.BlockValues).All(b =>
                    given[b * plain.BlockValues].Equals(expected[b * plain.BlockValues + first]));
                Check(same, $"{type} at {first}");
            }
        }

        var wrong = new ElementType
        {
            Name = "wrong", Summary = "a decoder that disagrees with its conversion", BlockBits = 8,
            Decoder = BlockProgram.Create(1, 1, (b, i) => (b.Byte(0) + 1).ToFloat()), ToFloat32 = ElementType.UInt8.ToFloat32,
        };
        try
        {
            wrong.DecoderFor(1);
            Check(false, "a decoder that disagrees was taken");
        }
        catch (InvalidOperationException e)
        {
            Check(e.Message.Contains("wrong", StringComparison.Ordinal), e.Message);
        }
    }

    private static void JoinedBlocks(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(JoinedBlocks)))
        {
            return;
        }

        var random = new Random(31);
        foreach (int size in (int[])[3, 5, 6, 7, 12, 1021])
        {
            // Codes of 4 bits and a float16 scale.
            int blockBytes = 2 + (size + 1) / 2;
            var plain = BlockProgram.Create(size, blockBytes, (b, i) => b.Half(0) * (((b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15) - 8).ToFloat());
            for (int lanes = 2; lanes <= 64; lanes *= 2)
            {
                int blocks = lanes / Math.Min(lanes, size & -size), joined = blocks * size;
                Check(plain.CanWiden(lanes) == joined <= 32768, $"blocks of {size} at {lanes} lanes: {(joined <= 32768 ? "refused" : "taken")}");
                if (joined > 32768)
                {
                    bool refused = false;
                    try
                    {
                        plain.Widen(lanes);
                    }
                    catch (ArgumentException)
                    {
                        refused = true;
                    }

                    Check(refused, $"{lanes} lanes over blocks of {size} were joined");
                    continue;
                }

                var wide = plain.Widen(lanes);
                Check(wide.BlockValues == joined && wide.BlockBytes == blocks * blockBytes && wide.Lanes == lanes && wide.JoinedBlocks == blocks, $"blocks of {size} at {lanes} lanes: {wide.JoinedBlocks} joined, {wide.BlockValues} values");
                var bytes = new byte[2 * wide.BlockBytes];
                random.NextBytes(bytes);
                float[] expected = new float[2 * joined], given = new float[2 * joined];
                for (int i = 0; i < expected.Length; i++)
                {
                    int at = i / size * blockBytes, place = i % size;
                    expected[i] = (float)BitConverter.ToHalf(bytes, at) * (((bytes[at + 2 + place / 2] >> (4 * (place & 1))) & 15) - 8);
                }

                wide.Decode(bytes, given);
                Check(SameFloats(expected, given, out int differs), $"blocks of {size}, {lanes} lanes: value {differs}");
                if (lanes > 2)
                {
                    plain.Widen(2).Widen(lanes).Decode(bytes, given);
                    Check(SameFloats(expected, given, out differs), $"blocks of {size}, widened to 2 and to {lanes} lanes: value {differs}");
                }

                for (int first = 0; first < joined; first += lanes * Math.Max(1, joined / lanes / 7))
                {
                    var fixedAt = wide.At(first);
                    fixedAt.Decode(bytes, given);
                    Check(SameFloats(expected.AsSpan(first, lanes), given.AsSpan(0, lanes), out differs) && SameFloats(expected.AsSpan(joined + first, lanes), given.AsSpan(joined, lanes), out differs),
                        $"blocks of {size}, {lanes} lanes at {first}: value {differs}");
                    Check(!fixedAt.Instructions.ToArray().Any(x => x is { Op: BlockOp.Multiply, Kind: BlockKind.Int }) && fixedAt.JoinedBlocks == blocks, $"blocks of {size}, {lanes} lanes at {first}: the block is still worked out");
                }
            }
        }

        // Every size to 200 at 64 lanes, and the longest joined block of each number of lanes: each value says its block and its place.
        foreach (var (size, lanes) in Enumerable.Range(3, 198).Select(s => (s, 64)).Concat([(16383, 2), (8191, 4), (4095, 8), (2047, 16), (1023, 32), (511, 64)]))
        {
            var wide = BlockProgram.Create(size, 1, (b, i) => (b.Byte(0) * 65536 + i).ToFloat()).Widen(lanes);
            var bytes = Enumerable.Range(0, wide.BlockBytes).Select(i => (byte)(i * 37 + 1)).ToArray();
            float[] given = new float[wide.BlockValues];
            wide.Decode(bytes, given);
            int differs = Enumerable.Range(0, given.Length).FirstOrDefault(i => given[i] != bytes[i / size] * 65536 + i % size, -1);
            Check(differs < 0, $"blocks of {size} at {lanes} lanes: value {differs} is {given[Math.Max(0, differs)]}");
        }

        // What devices keep and apps ship is found by the program's signature: these were so before blocks of any size widened.
        var coded = MadeUpTypes().First(t => t.Name == "made_up_5bit").Decoder!;
        foreach (var (lanes, signature) in ((int, string)[])
                 [(4, "3941188e2ef60f88ff32b146b08aef0e7db796d35ed77207e40c41126603c36b"), (8, "f5ae50d02da895ee1509127f3a6aa7fd6d62502bd88e6a94e852cdc780b52b6c"),
                  (32, "696d649c98399e48f1cc18f82b6026d9cb9059f0e67c60f83856b35cc6596042")])
        {
            Check(coded.Widen(lanes).Signature == signature, $"{lanes} lanes: another program, {coded.Widen(lanes).Signature}");
        }
    }

    // Types with features no built-in has.
    private static IEnumerable<ElementType> MadeUpTypes()
    {
        var codebook = new BlockTable(Enumerable.Range(0, 32).Select(i => MathF.Sinh((i - 15.5f) / 6f)).ToArray());
        yield return new ElementType
        {
            Name = "made_up_5bit", Summary = "16 codes of 5 bits into a codebook, a float16 scale", BlockSize = 16, BlockBits = 96, IsFloat = true, IsSigned = true,
            // The codes' low 4 bits in bytes 2 to 9, their fifth in bytes 10 and 11.
            Decoder = BlockProgram.Create(16, 12, (b, i) =>
                b.Half(0) * b.Table(codebook, ((b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15) | (((b.UInt16(10) >> i) & 1) << 4))),
        };
        yield return new ElementType
        {
            Name = "made_up_odd", Summary = "3 values of 16 bits and a shared exponent byte", BlockSize = 3, BlockBits = 56, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(3, 7, (b, i) => b.UInt16((i << 1) + 1).SignExtend(16).ToFloat() * (((b.Byte(0) & 31) + 100) << 23).AsFloat()),
        };
        yield return new ElementType
        {
            Name = "made_up_float12", Summary = "a 12-bit float, two in 3 bytes", BlockSize = 2, BlockBits = 24, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(2, 3, (b, i) => (((b.UInt16(i) >> (i << 2)) & 0xFFF) << 4).HalfToFloat()),
        };
    }

    private static void AppDefinedTypes(Device device)
    {
        var random = new Random(23);
        foreach (var type in MadeUpTypes())
        {
            if (!WeightStorage.Multiplies(device.Backend, type))
            {
                Check(!device.Backend.Capabilities.StoresAnyFormat && !device.Backend.Capabilities.StoresDecodedFormats, $"{device} does not multiply {type}");
                continue;
            }

            int n = 13, k = 6 * type.BlockSize;
            var (bytes, values) = RandomBlocks(type, n * k, random);
            using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
            SameProducts(device, stored, Transposed(values, n, k), type.Name, random);
        }
    }

    private static void StoredGradients(Device device)
    {
        var random = new Random(29);
        foreach (var type in ElementTypes.All.Where(t => t.IsBlock || t == ElementType.Int8 || t == ElementType.Int4).Concat(MadeUpTypes()).Where(t => WeightStorage.Multiplies(device.Backend, t)))
        {
            int n = 13, k = 2 * type.BlockSize * (type.BlockSize == 1 ? 32 : 1);
            var (bytes, values) = RandomBlocks(type, n * k, random);
            using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
            using var plain = Tensor.Persistent(Transposed(values, n, k), [k, n], device);
            foreach (int m in new[] { 1, 37 })
            {
                using var scope = new TensorScope();
                var start = Enumerable.Range(0, m * k).Select(_ => random.NextSingle() * 2 - 1).ToArray();
                var pull = Tensor.From(Enumerable.Range(0, m * n).Select(_ => random.NextSingle() * 2 - 1).ToArray(), [m, n], device);
                float[] Gradient(Func<Tensor, Tensor> product)
                {
                    using var x = Tensor.From(start, [m, k], device, requiresGrad: true);
                    (product(x) * pull).Sum().Backward();
                    return x.Grad!.ToArray();
                }

                float[] a = Gradient(x => x.MatMul(plain)), b = Gradient(stored.MatMul);
                if (device.Backend.Capabilities.StoresAnyFormat && device.Type != DeviceType.Vulkan)
                {
                    Check(SameFloats(a, b, out int at), $"{type} on {device}, {m} rows: gradient {at}");
                }
                else
                {
                    // Vulkan adds each sum in as many parts as measured fastest; in one order (one part) it has float32's bits.
                    float scale = a.Max(MathF.Abs);
                    int bad = Enumerable.Range(0, a.Length).FirstOrDefault(i => !(MathF.Abs(a[i] - b[i]) <= 1e-5f * scale + 1e-30f), -1);
                    Check(bad < 0, $"{type} on {device}, {m} rows: gradient {bad} is {b[Math.Max(bad, 0)]}, not {a[Math.Max(bad, 0)]}");
                    if (device.Type == DeviceType.Vulkan && device.Backend.Capabilities.StoresAnyFormat)
                    {
                        int? parts = Idrak.Gpu.Vulkan.VulkanBackend.StoredParts;
                        Idrak.Gpu.Vulkan.VulkanBackend.StoredParts = 1;
                        try
                        {
                            Check(SameFloats(a, Gradient(stored.MatMul), out int at), $"{type} on {device}, {m} rows, in one order: gradient {at}");
                        }
                        finally
                        {
                            Idrak.Gpu.Vulkan.VulkanBackend.StoredParts = parts;
                        }
                    }
                }
            }
        }
    }

    // 8 values: a float32 scale of their largest magnitude, then 3-bit codes in 3 bytes (7 bytes a block, ending within a word).
    private static ElementType TinyScaled() => new()
    {
        Name = "made_up_3bit", Summary = "8 codes of 3 bits and a float32 scale", BlockSize = 8, BlockBits = 56, IsFloat = true, IsSigned = true,
        Decoder = BlockProgram.Create(8, 7, (b, i) =>
        {
            var codes = b.UInt16(4) | (b.Byte(6) << 16);
            return b.Single(0) * (((codes >> (i * 3)) & 7) - 3).ToFloat();
        }),
        Encoder = BlockProgram.CreateEncoder(8, 7, b =>
        {
            var most = b.Value(0).Abs();
            for (int i = 1; i < 8; i++)
            {
                most = b.Max(most, b.Value(i).Abs());
            }

            var scale = most * (1f / 3f);
            var inverse = b.Select(b.Float(0f) < scale, b.Float(1f) / scale, b.Float(0f));
            var codes = b.Int(0);
            for (int i = 0; i < 8; i++)
            {
                codes |= (b.Min(b.Max((b.Value(i) * inverse).Round(), b.Int(-3)), b.Int(3)) + 3) << (3 * i);
            }

            return [scale.AsInt(), codes];
        }),
    };

    private static void TypedCacheAndTables(Device device)
    {
        var random = new Random(31);
        var type = TinyScaled();
        var backend = device.Backend;
        float[] Floats(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        int heads = 3, capacity = 11, steps = 4, group = 2;
        foreach (int dim in new[] { 16, 20 })                              // whole blocks, and a row with padding
        {
            using var scope = new TensorScope();
            int words = type.RowWords(dim);
            Tensor Cache() => Tensor.Zeros([heads, capacity, words], device);
            Tensor keys = Cache(), values = Cache();
            float[] keyFloats = new float[heads * capacity * dim], valueFloats = new float[heads * capacity * dim];
            var steppers = new[] { (At: 0, Steps: steps), (At: steps, Steps: 1) };
            foreach (var (at, count) in steppers)
            {
                using var position = Tensor.From([(float)at], [1], device);
                foreach (var (cache, floats) in new[] { (keys, keyFloats), (values, valueFloats) })
                {
                    var source = Floats(heads * count * dim);
                    using var s = Tensor.From(source, [heads * count, dim], device);
                    backend.KeyValueWriteStored(s.Storage, cache.Storage, position.Storage, heads, count, capacity, dim, type);
                    float[] row = new float[type.RowValues(dim)], back = new float[row.Length];
                    var bytes = new byte[type.ByteCount(row.Length)];
                    for (int r = 0; r < heads * count; r++)
                    {
                        Array.Clear(row);
                        source.AsSpan(r * dim, dim).CopyTo(row);
                        type.Encode(row, bytes);
                        type.Decode(bytes, back);
                        back.AsSpan(0, dim).CopyTo(floats.AsSpan((r / count * capacity + at + r % count) * dim));
                    }
                }
            }

            foreach (var (cache, floats) in new[] { (keys, keyFloats), (values, valueFloats) })
            {
                var y = Tensor.Empty([heads * capacity, dim], device);
                backend.KeyValueExpandStored(cache.Storage, y.Storage, heads * capacity, dim, type);
                var given = y.ToArray();
                int bad = Enumerable.Range(0, given.Length).FirstOrDefault(i => !(MathF.Abs(given[i] - floats[i]) <= 1e-6f), -1);
                Check(bad < 0, $"{device}, dim {dim}: cached value {bad} is {given[Math.Max(0, bad)]}, not {floats[Math.Max(0, bad)]}");
            }

            using var last = Tensor.From([(float)steps], [1], device);
            var q = Tensor.From(Floats(heads * group * dim), [heads, group, dim], device);
            Tensor a = Tensor.Empty([heads, group, dim], device), b = Tensor.Empty([heads, group, dim], device);
            using Tensor fk = Tensor.From(keyFloats, [heads, capacity, dim], device), fv = Tensor.From(valueFloats, [heads, capacity, dim], device);
            backend.AttentionDecode(q.Storage, fk.Storage, fv.Storage, last.Storage, a.Storage, heads, group, 1, capacity, dim, 0.25f);
            backend.AttentionStored(q.Storage, keys.Storage, values.Storage, last.Storage, b.Storage, heads, group, 1, capacity, dim, 0.25f, false, type);
            float[] av = a.ToArray(), bv = b.ToArray();
            Check(device.Type == DeviceType.Cpu ? SameFloats(av, bv, out _) : av.Zip(bv).All(p => MathF.Abs(p.First - p.Second) <= 2e-5f), $"{device}, dim {dim}: attention over the stored cache differs");
        }

        // A stored table's rows and stored experts, against their float32 ones.
        int n = 9, k = 24, rows = 7;
        using var all = new TensorScope();
        var weights = Enumerable.Range(0, 3).Select(_ => RandomBlocks(MadeUpTypes().First(), n * 32, random)).ToArray();
        var made = MadeUpTypes().First();
        k = 32;
        using var table = StoredWeight.FromStored(made, weights[0].Bytes, k, n, null, device);
        int[] picks = [8, 0, 3, 3];
        var ids = Tensor.Indices(picks, device);
        var found = Tensor.Empty([picks.Length, k], device);
        backend.StoredGather(table.StoredValues.Storage, null, null, ids.Storage, found.Storage, picks.Length, k, n, default);
        Check(SameFloats(found.ToArray(), picks.SelectMany(p => weights[0].Values.Skip(p * k).Take(k)).ToArray(), out int miss), $"{device}: gathered value {miss}");
        var input = Floats(rows * k);
        var x = Tensor.From(input, [rows, k], device);
        var offsets = Tensor.Indices([0, 3, 3, 7], device);
        var stored = weights.Select(w => StoredWeight.FromStored(made, w.Bytes, k, n, null, device)).ToArray();
        var expanded = weights.Select(w => Tensor.From(Transposed(w.Values, n, k), [k, n], device)).ToArray();
        var bias = Tensor.From(Floats(n), [n], device);
        Tensor ya = Tensor.Empty([rows, n], device), yb = Tensor.Empty([rows, n], device);
        backend.ExpertMatMul(x.Storage, offsets.Storage, [.. expanded.Select(w => (w.Storage, (Storage?)bias.Storage))], ya.Storage, rows, k, n);
        backend.ExpertStoredMatMul(x.Storage, offsets.Storage, [.. stored.Select(w => (w.StoredValues.Storage, (Storage?)null, (Storage?)null, (Storage?)bias.Storage))], yb.Storage, rows, k, n, default);
        float[] ea = ya.ToArray(), eb = yb.ToArray();
        float most = ea.Max(MathF.Abs);
        Check(ea.Zip(eb).All(p => MathF.Abs(p.First - p.Second) <= 1e-5f * most), $"{device}: stored experts differ");
        foreach (var w in stored)
        {
            w.Dispose();
        }
    }

    private static void CompiledPrograms(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var random = new Random(77);
        var table = new BlockTable(Enumerable.Range(0, 300).Select(i => i * 0.5f - 7f).ToArray());
        BlockProgram[] odd =
        [
            // 5-bit codes across bytes, the second byte's place kept inside the block (positions chosen by Min).
            BlockProgram.Create(32, 22, (b, i) =>
            {
                var bit = i * 5;
                var at = (bit >> 3) + 2;
                return b.Half(0) * ((((b.Byte(at) | (b.Byte(b.Min(at + 1, b.Int(21))) << 8)) >> (bit & 7)) & 31) - 16).ToFloat();
            }),
            BlockProgram.Create(3, 7, (b, i) => b.Single(0) * b.Byte(i + 4).ToFloat()),                                             // no whole vector a block
            BlockProgram.Create(8, 7, (b, i) => (((b.UInt16(4) | (b.Byte(6) << 16)) >> (i * 3)) & 7).ToFloat() * b.Half(0)),
            BlockProgram.Create(5, 9, (b, i) => b.Table(table, b.Byte(i) + (b.Byte(8) & 31))),                                       // a table that holds every index
            BlockProgram.Create(16, 17, (b, i) => (b.Byte(i) >> (b.Byte(16) & 7)).ToFloat() - (b.Int(3) << (b.Byte(i) & 15)).ToFloat()),   // counts from the data
            BlockProgram.Create(1, 1, (b, i) => b.Select(b.Byte(0) < 100, b.Byte(0).ToFloat(), b.Float(-1f))),
            BlockProgram.Create(256, 257, (b, i) => b.SByte(i + 1).ToFloat() + b.Byte(0).ToFloat()),
        ];
        int compiled = 0;
        bool vectors = CompiledBlocks.Width > 0, code = System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeCompiled;
        foreach (var (name, program) in ElementTypes.Names.Select(n => (n, ElementTypes.Get(n).Decoder)).Concat(odd.Select((p, i) => ($"made up {i}", (BlockProgram?)p))))
        {
            if (program is null)
            {
                continue;
            }

            // Every way this machine can run it: made here and shipped with the library, 8 values a vector and 4.
            foreach (int width in vectors ? CompiledBlocks.Width == 8 ? new[] { 8, 4 } : [4] : [])
            {
                foreach (bool shipped in new[] { false, true })
                {
                    var made = BlockRunner.TryCreate(program, width, shipped, !shipped);
                    if (made is null)
                    {
                        Check(shipped ? name.StartsWith("made up", StringComparison.Ordinal) : !code, $"{name}: no {width}-value vector code {(shipped ? "shipped" : "made")}");
                        continue;
                    }

                    compiled++;
                    foreach (int blocks in new[] { 1, 2, 3, 7, 8, 9, 61 })
                    {
                        var bytes = new byte[blocks * program.BlockBytes];
                        random.NextBytes(bytes);
                        float[] expected = new float[blocks * program.BlockValues + 1], given = new float[expected.Length];
                        expected[^1] = given[^1] = 12345f;                 // nothing past the blocks is written
                        new BlockEvaluator(program).Run(bytes, expected.AsSpan(0, expected.Length - 1), blocks);
                        made.Run(bytes, given.AsSpan(0, given.Length - 1));
                        Check(SameFloats(expected, given, out int at), $"{name}, {blocks} blocks, {width} values a vector, {(shipped ? "shipped" : "made here")}: value {at} is {given[Math.Min(at, given.Length - 1)]}, not {expected[Math.Min(at, given.Length - 1)]}");
                    }
                }
            }
        }

        Check(compiled > 0 || !vectors || !code, "no program was compiled");
    }

    // The decoders shipped as C# (ElementDecoders.g.cs, GgufDecoders.g.cs), written from the programs: dotnet run --project
    // tests/Idrak.Tests -- --write-decoders.
    internal static IEnumerable<(string Path, string Text)> ShippedDecoders()
    {
        // Idrak.Abstraction's own types are the ones it names (ElementType's fields); the rest of the registry is Idrak's.
        ElementType[] library = [.. typeof(ElementType).GetFields(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static).Where(f => f.FieldType == typeof(ElementType))
            .OrderBy(f => f.MetadataToken).Select(f => (ElementType)f.GetValue(null)!)];
        yield return ("src/Idrak.Abstraction/Tensors/ElementDecoders.g.cs",
            CompiledBlocks.ToCSharp("Idrak.Abstraction", "ElementDecoders", [.. library.Where(t => t.Decoder is not null).Select(t => (t.Name, t.Decoder!)), .. library.Where(t => t.Encoder is not null).Select(t => (t.Name, t.Encoder!))]));
        yield return ("src/Idrak/Models/GgufDecoders.g.cs", CompiledBlocks.ToCSharp("Idrak.Models", "GgufCompiledDecoders",
            ElementTypes.Names.Select(n => ElementTypes.Get(n)).Where(t => t.Decoder is not null && !library.Contains(t)).OrderBy(t => t.Name, StringComparer.Ordinal).Select(t => (t.Name, t.Decoder!))));
    }

    internal static int WriteDecoders()
    {
        foreach (var (path, text) in ShippedDecoders())
        {
            File.WriteAllText(Path.Combine(RepositoryRoot(), path), text);
            Console.WriteLine($"{path}: {text.Count(c => c == '\n')} lines, {text.Length / 1024} KiB");
        }

        return 0;
    }

    private static void ShippedDecodersAreCurrent(Device device)
    {
        string root = RepositoryRoot();
        foreach (var (path, text) in ShippedDecoders())
        {
            Check(File.Exists(Path.Combine(root, path)) && File.ReadAllText(Path.Combine(root, path)).ReplaceLineEndings("\n") == text,
                $"{path} is not what the types' programs give now: write it again with dotnet run --project tests/Idrak.Tests -- --write-decoders");
        }
    }

    private static void StoredProductVectors(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var random = new Random(5);
        var backend = device.Backend;
        foreach (var (name, n, k) in new[] { ("q4_0", 37, 96), ("q8_0", 16, 1056), ("int8", 21, 203), ("bf16", 5, 7), ("q4_k", 50, 512) })
        {
            var type = ElementTypes.Get(name);
            var bytes = new byte[type.ByteCount((long)n * k)];
            random.NextBytes(bytes);
            var values = new float[n * k];
            type.ToFloat32!(bytes, values);
            if (!Array.TrueForAll(values, v => MathF.Abs(v) < 1e6f))
            {
                // Random scales reach infinities: ordinary values stored where the type stores them, else a quiet pattern.
                Array.Fill(bytes, (byte)0x35);
                type.ToFloat32!(bytes, values);
            }

            using var scope = new TensorScope();
            using var stored = StoredWeight.FromStored(type, bytes, k, n, null, device);
            var scales = Enumerable.Range(0, n).Select(_ => random.NextSingle() + 0.1f).ToArray();
            using var perRow = Tensor.From(scales, [n], device);
            foreach (bool scaled in new[] { false, true })
            {
                var plain = scaled ? values.Select((v, i) => v * scales[i / k]).ToArray() : values;
                using var w = Tensor.From(Transposed(plain, n, k), [k, n], device);
                var layout = scaled ? new StoredScales(1, k, 1) : default;
                foreach (int m in new[] { 1, 3, 17, 90 })
                {
                    var x = Tensor.From(Enumerable.Range(0, m * k).Select(_ => random.NextSingle() - 0.5f).ToArray(), [m, k], device);
                    Tensor expected = Tensor.Empty([m, n], device), given = Tensor.Empty([m, n], device);
                    backend.MatMul(x.Storage, w.Storage, expected.Storage, m, n, k, false, false, 0f);
                    foreach (int? lanes in new int?[] { null, 4, 0 })
                    {
                        CpuBackend.StoredLanes = lanes;
                        try
                        {
                            backend.StoredMatMul(x.Storage, stored.StoredValues.Storage, scaled ? perRow.Storage : null, null, given.Storage, m, n, k, layout);
                        }
                        finally
                        {
                            CpuBackend.StoredLanes = null;
                        }

                        Check(SameFloats(expected.ToArray(), given.ToArray(), out int at), $"{name} [{n}, {k}], {m} rows, {lanes?.ToString() ?? "the machine's"} lanes{(scaled ? ", scaled" : "")}: output {at} differs");
                    }
                }
            }
        }
    }

    private static void CompiledEncoders(Device device)
    {
        BlockValue Clamp(BlockBuilder b, BlockValue value, int least, int most) => b.Max(b.Min(value, b.Int(most)), b.Int(least));

        BlockValue Largest(BlockBuilder b, int values)
        {
            var most = b.Value(0).Abs();
            for (int i = 1; i < values; i++)
            {
                most = b.Max(most, b.Value(i).Abs());
            }

            return most;
        }

        // `bits` bits a value under one scale of the block, a float32 or a half, its codes packed tight.
        BlockProgram Packed(int values, int bits, bool half)
        {
            int start = half ? 2 : 4, bytes = start + (values * bits + 7) / 8, most = (1 << (bits - 1)) - 1;
            return BlockProgram.CreateEncoder(values, bytes, b =>
            {
                var words = Enumerable.Repeat(b.Int(0), (bytes + 3) / 4).ToArray();
                var scale = Largest(b, values) * (1f / most);
                var inverse = b.Select(b.Float(0f) < scale, b.Float(1f) / scale, b.Float(0f));
                words[0] = half ? scale.ToHalf() : scale.AsInt();
                for (int i = 0; i < values; i++)
                {
                    var code = Clamp(b, (b.Value(i) * inverse).Round(), -most, most) & ((1 << bits) - 1);
                    int at = start * 8 + i * bits;
                    words[at / 32] |= code << (at % 32);
                    if (at % 32 + bits > 32)
                    {
                        words[at / 32 + 1] |= code >> (32 - at % 32);
                    }
                }

                return words;
            });
        }

        (string Name, BlockProgram Program)[] encoders =
        [
            ("3 bits, 8 values", Packed(8, 3, half: false)), ("4 bits, 32 values, a half", Packed(32, 4, half: true)), ("5 bits, 32 values, a half", Packed(32, 5, half: true)),
            ("7 bits, 3 values", Packed(3, 7, half: false)), ("8 bits, 64 values", Packed(64, 8, half: false)), ("6 bits, 256 values", Packed(256, 6, half: true)),
            ("a half", BlockProgram.CreateEncoder(1, 2, b => [b.Value(0).ToHalf()])),
            ("a whole number", BlockProgram.CreateEncoder(1, 4, b => [b.Value(0).Round()])),
            ("a byte", BlockProgram.CreateEncoder(1, 1, b => [Clamp(b, b.Value(0).Round(), -128, 127) & 255])),
            ("two in three bytes", BlockProgram.CreateEncoder(2, 3, b => [(Clamp(b, b.Value(0).Round(), -2048, 2047) & 0xFFF) | ((Clamp(b, b.Value(1).Round(), -2048, 2047) & 0xFFF) << 12)])),
            .. ElementTypes.Names.Select(n => (n, ElementTypes.Get(n).Encoder)).Where(t => t.Encoder is not null).Select(t => (t.n, t.Encoder!)),
        ];
        var random = new Random(31);
        bool vectors = CompiledBlocks.Width > 0, code = System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeCompiled;
        foreach (var (name, program) in encoders)
        {
            var own = ElementTypes.Find(name) is { Encoder: { } described } type && ReferenceEquals(described, program)
                ? (ElementEncoder)((source, stored) => type.Write(source, stored, default, BlockWriters.StepEffort)) : null;   // as hard as a device's program searches
            foreach (int width in vectors ? CompiledBlocks.Width == 8 ? new[] { 8, 4 } : [4] : [])
            {
                var made = BlockRunner.TryCreate(program, width, shipped: false, generated: true);
                Check(made is not null || !code, $"{name}: no {width}-lane code");
                foreach (int blocks in made is null ? [] : new[] { 1, 3, 4, 5, 8, 9, 31, 64, 301 })
                {
                    var values = new float[blocks * program.BlockValues];
                    for (int i = 0; i < values.Length; i++)
                    {
                        values[i] = random.Next(12) switch
                        {
                            0 => BitConverter.Int32BitsToSingle(random.Next() * 2 + random.Next(2)),         // any bits
                            1 => (random.Next(4096) + 0.5f) * (random.Next(2) == 0 ? 1f : -1f),              // halfway between whole numbers
                            2 => BitConverter.Int32BitsToSingle(((random.Next(0x33000000, 0x47900000) >> 12) << 12) | (random.Next(2) << 31)),   // halfway between halves
                            3 => BitConverter.Int32BitsToSingle(((random.Next(0x3A000000, 0x47900000) >> 19) << 19) | (random.Next(2) << 31)),   // halfway between 8-bit floats
                            _ => (random.NextSingle() - 0.5f) * 4f,
                        };
                    }

                    byte[] expected = new byte[blocks * program.BlockBytes + 5], given = new byte[expected.Length];
                    expected.AsSpan().Fill(0xA5);
                    given.AsSpan().Fill(0xA5);                              // nothing past the blocks is written
                    new BlockEvaluator(program).Run(values, expected, blocks);
                    if (own is not null)
                    {
                        byte[] plain = new byte[blocks * program.BlockBytes];
                        own(values, plain);
                        int off = plain.AsSpan().CommonPrefixLength(expected);
                        Check(off == plain.Length, $"{name}: {(off < plain.Length ? values[off / program.BlockBytes] : 0f):R} is stored as {expected[off]}, not {(off < plain.Length ? plain[off] : 0)} as its own conversion does");
                    }

                    made!.Encode(values, given);
                    int at = expected.AsSpan().CommonPrefixLength(given);
                    Check(at == expected.Length, $"{name}, {blocks} blocks, {width} lanes: byte {at} (block {at / program.BlockBytes}) is {(at < given.Length ? given[at] : 0)}, not {(at < given.Length ? expected[at] : 0)}");
                }
            }
        }
    }
}
