// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;

// Element types' decoding described once for every device (BlockProgram): the programs' values against the types' own
// conversions, widened and at constant positions, a type an app defines from its program alone, and the input's gradient
// through stored weights.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] BlockProgramsGroup =
    [
        ("block programs: every registered type's decoder (each of ggml's block formats has one) gives its conversion's values bit for bit, plain, widened to 2 to 32 lanes and at constant positions; a program that disagrees with its type is refused naming the type", BlockProgramValues),
        ("block programs: types an app defines from a decoder alone (5 bits a value with a codebook, 3 values in 7 bytes, 12-bit floats) multiply as the float32 weights bit for bit on every device that stores decoded formats", AppDefinedTypes),
        ("block programs: the input's gradient through stored weights equals the float32 weights' bit for bit on the CPU and within rounding on a device, with nothing expanded whole", StoredGradients),
        ("block programs: the CPU's compiled vector code gives the interpreted values bit for bit, for every registered type and made-up ones, from one block to many (blocks that fill no whole vector, shifts and tables read from the data)", CompiledPrograms),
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
                if (device.Backend.Capabilities.StoresAnyFormat)
                {
                    Check(SameFloats(a, b, out int at), $"{type} on {device}, {m} rows: gradient {at}");
                }
                else
                {
                    float scale = a.Max(MathF.Abs);
                    int bad = Enumerable.Range(0, a.Length).FirstOrDefault(i => !(MathF.Abs(a[i] - b[i]) <= 1e-5f * scale + 1e-30f), -1);
                    Check(bad < 0, $"{type} on {device}, {m} rows: gradient {bad} is {b[Math.Max(bad, 0)]}, not {a[Math.Max(bad, 0)]}");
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
            BlockProgram.Create(3, 7, (b, i) => b.Single(0) * b.Byte(i + 4).ToFloat()),                                             // no whole vector a block
            BlockProgram.Create(8, 7, (b, i) => (((b.UInt16(4) | (b.Byte(6) << 16)) >> (i * 3)) & 7).ToFloat() * b.Half(0)),
            BlockProgram.Create(5, 9, (b, i) => b.Table(table, b.Byte(i) + (b.Byte(8) & 31))),                                       // a table that holds every index
            BlockProgram.Create(16, 17, (b, i) => (b.Byte(i) >> (b.Byte(16) & 7)).ToFloat() - (b.Int(3) << (b.Byte(i) & 15)).ToFloat()),   // counts from the data
            BlockProgram.Create(1, 1, (b, i) => b.Select(b.Byte(0) < 100, b.Byte(0).ToFloat(), b.Float(-1f))),
            BlockProgram.Create(256, 257, (b, i) => b.SByte(i + 1).ToFloat() + b.Byte(0).ToFloat()),
        ];
        int compiled = 0;
        foreach (var (name, program) in ElementTypes.Names.Select(n => (n, ElementTypes.Get(n).Decoder)).Concat(odd.Select((p, i) => ($"made up {i}", (BlockProgram?)p))))
        {
            if (program is null)
            {
                continue;
            }

            var made = BlockCompiler.TryCreate(program);
            if (made is null)
            {
                Check(!System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeCompiled || !System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated, $"{name}: its program was not compiled");
                continue;
            }

            compiled++;
            foreach (int blocks in new[] { 1, 2, 3, 7, 8, 9, 61 })
            {
                var bytes = new byte[blocks * program.BlockBytes];
                random.NextBytes(bytes);
                float[] expected = new float[blocks * program.BlockValues + 1], given = new float[expected.Length];
                expected[^1] = given[^1] = 12345f;                         // nothing past the blocks is written
                new BlockEvaluator(program).Run(bytes, expected.AsSpan(0, expected.Length - 1), blocks);
                made.Run(bytes, given.AsSpan(0, given.Length - 1));
                Check(SameFloats(expected, given, out int at), $"{name}, {blocks} blocks: value {at} is {given[Math.Min(at, given.Length - 1)]}, not {expected[Math.Min(at, given.Length - 1)]}");
            }
        }

        Check(compiled > 0 || !System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeCompiled, "no program was compiled");
    }
}
