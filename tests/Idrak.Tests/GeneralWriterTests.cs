// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Generation;
using Idrak.Models;

// The general method (GeneralBlockWriter): it writes any type from its decoder alone, so each check goes over every registered
// type and over made-up ones no format has, and a type added later is covered as it is.
internal abstract partial class DesktopTests
{
    private static readonly (string Name, Action<Device> Run)[] GeneralWriterGroup =
    [
        ("type writing: the general method's error is below the ggml library's own in each of its 22 formats (its recorded bytes of the same values), and the quick forms kept give its bytes", ReferenceErrors),
        ("type writing: the general method over every type: a block's bytes are the same alone, on any number of threads and with any of the CPU's instructions; a NaN or an infinity spoils nothing beside it, no size of values breaks it, a search is never worse than a guess", GeneralBlocks),
        ("type writing: over every type, the program made for devices writes the CPU's bytes, NaN and infinities among them; one longer than the limit is not made", DevicePrograms),
        ("type writing: a type that changes only how its codes are chosen is written so in a save, packed weights and a cache, and the rest of the general method stays", OneStepChanged),
        ("type writing: weights stored to stay are searched and caches take the first guess, each with its own setting; a type's quick form writes at effort 0 only", EffortByUse),
        ("type writing: a type the general method cannot write is refused in every use, saying what in it cannot be written", GeneralRefusals),
        ("type writing: a block of thousands of values is found or refused with no more work and memory for each value than a shorter one, codes that repeat share their levels, and it is written as well", LongBlocks),
        ("type writing: the numbers types are found with are a seeded System.Random's, drawn one by one or many at a time", SeededDraws),
    ];

    // Types no format has, each with something a method could stumble on.
    private static List<ElementType> OddTypes()
    {
        var uneven = new BlockTable([-3.7f, -1.9f, -0.8f, -0.2f, 0.25f, 0.9f, 2.1f, 4.4f]);
        var unscaled = new BlockTable([-0.09f, -0.045f, -0.02f, -0.005f, 0.005f, 0.02f, 0.045f, 0.09f]);
        float[] pairs = new float[128];
        for (int e = 0; e < 64; e++)
        {
            double turn = 2 * Math.PI * e / 64 * 7, length = 0.35 + 2.4 * e / 63.0;
            (pairs[2 * e], pairs[2 * e + 1]) = ((float)Math.Round(length * Math.Cos(turn) * 16) / 16, (float)Math.Round(length * Math.Sin(turn) * 16) / 16);
        }

        var entries = new BlockTable((ReadOnlySpan<float>)pairs);

        // Code i of `bits` bits, one after another from byte `first`, across bytes, in a block of `bytes`.
        static BlockValue Across(BlockBuilder b, BlockValue i, int bits, int first, int bytes)
        {
            BlockValue at = i * bits, from = (at >> 3) + first;
            return ((b.Byte(from) | (b.Byte(b.Min(from + 1, b.Int(bytes - 1))) << 8)) >> (at & 7)) & ((1 << bits) - 1);
        }

        static BlockValue Half(BlockBuilder b, BlockValue i, int first) => (b.Byte((i >> 1) + first) >> ((i & 1) * 4)) & 15;

        return
        [
            Made("odd_5bit", 7, 7, "7 values of 5 bits across bytes, a float16 scale", (b, i) => (Across(b, i, 5, 2, 7).ToFloat() - b.Float(16f)) * b.Half(0)),
            Made("odd_uneven", 24, 11, "24 values of 3 bits into 8 uneven levels, a bfloat16 scale", (b, i) => b.Table(uneven, Across(b, i, 3, 2, 11)) * b.UInt16(0).BFloat16ToFloat()),
            Made("odd_fixed", 8, 3, "8 values of 3 bits into 8 fixed levels, no scale", (b, i) => b.Table(unscaled, Across(b, i, 3, 0, 3))),
            Made("odd_halvings", 64, 40, "4 groups of 16, each halving a float32 scale 0 to 7 times; levels -7.5 to 7.5, no zero", (b, i) =>
                (Half(b, i, 8).ToFloat() - b.Float(7.5f)) * ((b.Int(127) - (b.Byte((i >> 4) + 4) & 7)) << 23).AsFloat() * b.Single(0)),
            Made("odd_zero_point", 32, 37, "8-bit codes less an 8-bit zero point, times a float32 scale", (b, i) => (b.Byte(i + 5).ToFloat() - b.Byte(4).ToFloat()) * b.Single(0)),
            Made("odd_float6", 16, 13, "6-bit floats (1 sign, 3 exponent, 2 mantissa bits) times a shared power of two of 8 bits", (b, i) =>
            {
                BlockValue code = Across(b, i, 6, 1, 13), exponent = (code >> 2) & 7, mantissa = code & 3;
                var size = b.Select(exponent.Is(0), mantissa.ToFloat() * 0.25f, (((exponent + 126) << 23) | (mantissa << 21)).AsFloat());
                return b.Select((code >> 5).Is(1), size * -1f, size) * ((b.Byte(0) + 1) << 23).AsFloat();
            }),
            Made("odd_two_widths", 16, 12, "4 values of 8 bits and 12 of 4 bits under one float16 scale", (b, i) =>
            {
                var rest = b.Max(i - 4, b.Int(0));
                return b.Select(i < 4, b.Byte(b.Min(i, b.Int(3)) + 2).SignExtend(8).ToFloat(), Half(b, rest, 6).SignExtend(4).ToFloat() * 16f) * b.Half(0);
            }),
            Made("odd_pairs", 32, 28, "pairs of values from 64 entries, 4 groups with an 8-bit multiplier, a float32 scale", (b, i) =>
                b.Table(entries, (b.Byte((i >> 1) + 8) & 63) * 2 + (i & 1)) * (b.Byte((i >> 3) + 4).ToFloat() + 1f) * b.Single(0)),
            Made("odd_offsets", 32, 24, "4 groups with a 4-bit multiplier and a 4-bit zero point each, a float32 scale", (b, i) =>
            {
                var own = b.Byte((i >> 3) + 4);
                return (Half(b, i, 8).ToFloat() - (own >> 4).ToFloat()) * ((own & 15) + 1).ToFloat() * b.Single(0);
            }),
            Made("odd_small", 4, 2, "4 values of 3 bits and a 4-bit power of two", (b, i) => (((b.UInt16(0) >> (i * 3)) & 7).ToFloat() - b.Float(4f)) * (((b.UInt16(0) >> 12) + 118) << 23).AsFloat()),
            Made("odd_steps", 4, 2, "4 values of 2 bits, a 4-bit scale and a 4-bit offset of fixed steps", (b, i) =>
                ((b.UInt16(0) >> (i * 2)) & 3).ToFloat() * (((b.UInt16(0) >> 8) & 15) + 1).ToFloat() * 0.004f + ((b.UInt16(0) >> 12).ToFloat() - b.Float(11f)) * 0.008f),
            Made("odd_cubic", 32, 20, "levels c + c³ / 100: uneven, by arithmetic and not by a table", (b, i) =>
            {
                var c = Half(b, i, 4).ToFloat() - b.Float(7.5f);
                return c * b.Single(0) + c * c * c * 0.01f * b.Single(0);
            }),
        ];
    }

    private static ElementType Made(string name, int values, int bytes, string summary, BlockDecode decode) => new()
    {
        Name = name, Summary = summary, BlockSize = values, BlockBits = 8 * bytes, IsFloat = true, IsSigned = true, Decoder = BlockProgram.Create(values, bytes, decode),
    };

    // Two the general method cannot write, and what it says of them.
    private static List<(ElementType Type, string Why)> UnwritableTypes() =>
    [
        (Made("odd_running", 16, 10, "each value is the one before it plus a 4-bit step", (b, i) =>
        {
            var sum = b.Float(0);
            for (int j = 0; j < 16; j++)
            {
                sum += b.Select(b.Int(j) < i + 1, ((b.Byte((j >> 1) + 2) >> ((j & 1) * 4)) & 15).ToFloat() - b.Float(7.5f), b.Float(0));
            }

            return sum * b.Half(0);
        }), "another value's code"),
        (Made("odd_two_scales", 32, 24, "two scales, one for the codes and one for their cubes", (b, i) =>
        {
            var c = ((b.Byte((i >> 1) + 8) >> ((i & 1) * 4)) & 15).ToFloat() - b.Float(7.5f);
            return c * b.Single(0) + c * c * c * b.Single(4);
        }), "neither scale nor shift"),
    ];

    // Kinds of blocks of any length, in 16ths: codes alone, codes with a multiplier each group and a scale for all, a float32 scale
    // each group (so that hardly any random block is without a number out of range), and two the general method cannot write.
    private static ElementType LongType(string kind, int n) => kind switch
    {
        "codes" => Made($"long_codes_{n}", n, n, "signed bytes at a fixed step", (b, i) => b.SByte(i).ToFloat() * 0.03125f),
        "groups" => Made($"long_groups_{n}", n, 4 + n / 16 + n / 2, "4-bit codes, an 8-bit multiplier each 16 and a float32 scale", (b, i) =>
            (HalfByte(b, i, 4 + n / 16).ToFloat() - b.Float(8f)) * (b.Byte((i >> 4) + 4) + 1).ToFloat() * b.Single(0)),
        "scales" => Made($"long_scales_{n}", n, n / 4 + n / 2, "4-bit codes and a float32 scale each 16", (b, i) =>
            (HalfByte(b, i, n / 4).ToFloat() - b.Float(8f)) * b.UInt32((i >> 4) << 2).AsFloat()),
        "cut" => Made($"long_cut_{n}", n, n + 4, "signed bytes times a number of 23 bits", (b, i) => b.SByte(i + 4).ToFloat() * ((b.UInt32(0) & 0x007FFFFF) | 0x3C000000).AsFloat()),
        _ => Made($"long_chain_{n}", n, n + 4, "each value also takes the code before it", (b, i) => (b.SByte(i + 4) + b.SByte(b.Max(i - 1, b.Int(0)) + 4)).ToFloat() * b.Single(0)),
    };

    private static BlockValue HalfByte(BlockBuilder b, BlockValue i, int first) => (b.Byte((i >> 1) + first) >> ((i & 1) * 4)) & 15;

    private static void LongBlocks(Device device)
    {
        const int Short = 2048, Long = 8192;
        foreach (string kind in new[] { "codes", "groups", "scales" })
        {
            var structure = Grown(kind);
            Check(structure is not null, $"{kind}: not found");
            var books = structure!.Groups.SelectMany(g => g.Scopes).SelectMany(s => s.Units).Select(u => u.Books[0]).ToHashSet(ReferenceEqualityComparer.Instance);
            Check(books.Count == 1 && structure.Groups.Length == (kind == "codes" ? 1 : Long / 16), $"{kind}: {books.Count} sets of levels in {structure.Groups.Length} groups");

            // As near as the same kind of block at a usual length; with nothing shared, the same bytes.
            ElementType type = LongType(kind, Long), usual = LongType(kind, 64);
            float[] x = Normals(new Random(103), 3 * Long);
            byte[] written = GeneralBytes(type, x), shorter = GeneralBytes(usual, x);
            double error = RelativeError(type, x, written), least = RelativeError(usual, x, shorter);
            Console.WriteLine($"    {kind}: error {error:G4}, {least:G4} in blocks of 64");
            Check(kind == "codes" ? written.AsSpan().SequenceEqual(shorter) : error < 1.1 * least, $"{kind}: error {error}, in blocks of 64 {least}");
        }

        foreach (var (kind, why) in new[] { ("cut", "23 bits that are not a float32"), ("chain", "bits decide") })
        {
            Check(Grown(kind) is null, $"{kind}: found");
            string text = BlockWriters.Refusal(LongType(kind, Long)) ?? "";
            Check(text.Contains(why, StringComparison.Ordinal), $"{kind}: refused with \"{text}\"");
        }

        // The structure of the long block, found with about what the short one takes for each value: a little more where random
        // blocks are mended (it goes with the logarithm of the groups); work that goes with the square would be four times as much.
        static BlockStructure? Grown(string kind)
        {
            var (few, little, _) = Finding(LongType(kind, Short));
            var (many, much, structure) = Finding(LongType(kind, Long));
            string took = $"{kind}: for each value of {Long} {many:F0} are decoded and {much:F0} bytes allocated, of {Short} {few:F0} and {little:F0}";
            Console.WriteLine($"    {took}");
            Check(many <= 2 * few && much <= 2 * little, took);
            return structure;
        }

        // The values decoded and the bytes allocated for each value of the block until its structure is known, and the structure.
        static (double Decoded, double Bytes, BlockStructure? Structure) Finding(ElementType type)
        {
            long decoded = 0, before = GC.GetAllocatedBytesForCurrentThread();
            BlockStructure? found = null;
            try
            {
                found = BlockStructureFinder.Find(type.BlockSize, (int)type.ByteCount(type.BlockSize), (from, to) =>
                {
                    decoded += to.Length;
                    type.Decode(from, to);
                });
            }
            catch (CannotWriteException)
            {
                // Refused: why is checked where it is told.
            }

            return ((double)decoded / type.BlockSize, (double)(GC.GetAllocatedBytesForCurrentThread() - before) / type.BlockSize, found);
        }
    }

    private static void SeededDraws(Device device)
    {
        foreach (int seed in new[] { 1, 37, 1001, 3001 })
        {
            var (random, some) = (new Random(seed), new SeededNumbers(seed));
            for (int round = 0; round < 300; round++)
            {
                byte[] expected = new byte[round * 7 % 101], given = new byte[expected.Length];
                random.NextBytes(expected);
                some.NextBytes(given);
                Check(expected.AsSpan().SequenceEqual(given), $"seed {seed}, round {round}: other bytes");
                int count = 1 + round * 31;
                Check(random.Next(count) == some.Next(count), $"seed {seed}, round {round}: another number below {count}");
                Check(random.NextSingle() == some.NextSingle(), $"seed {seed}, round {round}: another number below 1");
                int bits = round % 32;
                Check((uint)random.NextInt64(1L << bits) == some.Pattern(bits), $"seed {seed}, round {round}: another pattern of {bits} bits");

                // Bits one by one, eight of a byte, and across bytes.
                int[] places = [3, 5, .. Enumerable.Range(16, 8 * (round % 5)), .. Enumerable.Range(70, 13), 100 + round % 20];
                byte[] block = new byte[16], drawn = new byte[16];
                foreach (int place in places)
                {
                    block[place >> 3] = (byte)(block[place >> 3] & ~(1 << (place & 7)) | random.Next(2) << (place & 7));
                }

                some.Into(drawn, new BitPlaces(places));
                Check(block.AsSpan().SequenceEqual(drawn), $"seed {seed}, round {round}: other bits");
            }
        }
    }

    private static byte[] GeneralBytes(ElementType type, float[] values, float[]? weights = null, int effort = 1)
    {
        byte[] bytes = new byte[type.ByteCount(values.Length)];
        BlockWriters.Get(BlockWriters.Generic).Write(type, values, weights, effort, bytes);
        return bytes;
    }

    // Every type the general method writes.
    private static List<ElementType> GeneralTypes() => [.. WrittenTypes().AsParallel().AsOrdered().Where(BlockWriters.Get(BlockWriters.Generic).Writes)];

    // Over the types on every core; what failed, all of it.
    private static void ForTypes(IReadOnlyList<ElementType> types, Action<ElementType, int> check)
    {
        var failed = new string?[types.Count];
        Parallel.For(0, types.Count, at =>
        {
            try
            {
                check(types[at], at);
            }
            catch (Exception e)
            {
                failed[at] = $"{types[at].Name}: {e.Message}";
            }
        });
        Check(failed.All(f => f is null), string.Join("; ", failed.OfType<string>()));
    }

    // The squared error, each block's over its own energy (blocks of zeros left out), summed.
    private static double BlockErrors(ElementType type, float[] values, byte[] bytes, int first, int count)
    {
        float[] back = new float[values.Length];
        type.Decode(bytes, back);
        double total = 0;
        for (int b = first; b < first + count; b += type.BlockSize)
        {
            double error = 0, energy = 0;
            for (int i = b; i < b + type.BlockSize; i++)
            {
                (error, energy) = (error + Math.Pow((double)values[i] - back[i], 2), energy + (double)values[i] * values[i]);
            }

            total += energy == 0 ? error : error / energy;
        }

        return total;
    }

    private static void ReferenceErrors(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(ReferenceErrors)))
        {
            return;
        }

        // The count of values, the values (512 of each of 8 kinds), then the ggml library's bytes of them in each format, in this
        // order; those its search needs weights for were given equal ones.
        byte[] file = File.ReadAllBytes(TestData(Path.Combine("gguf", "ggml-encoders.bin")));
        int count = BitConverter.ToInt32(file), at = 4 + 4 * count;
        float[] values = MemoryMarshal.Cast<byte, float>(file.AsSpan(4, 4 * count)).ToArray();
        string[] kinds = ["normal", "a size per block", "heavy tails", "all positive", "few levels", "zeros, constants, single values", "from float16", "tiny"];
        var lines = new List<string>();
        foreach (string name in new[] { "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "tq1_0", "tq2_0", "mxfp4", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s", "iq1_m" })
        {
            var type = ElementTypes.Get(name);
            int size = (int)type.ByteCount(count);
            byte[] theirs = file[at..(at + size)], guess = GeneralBytes(type, values, effort: 0), search = GeneralBytes(type, values);
            at += size;
            for (int k = 0; k < kinds.Length; k++)
            {
                double reference = BlockErrors(type, values, theirs, k * 512, 512), searched = BlockErrors(type, values, search, k * 512, 512);
                Check(searched <= reference * 1.001 + 1e-4, $"{name}, {kinds[k]}: the general method's error is {searched}, the ggml library's {reference}");
            }

            double all = BlockErrors(type, values, theirs, 0, count), first = BlockErrors(type, values, guess, 0, count), best = BlockErrors(type, values, search, 0, count);
            Check(first <= all * 1.01 && best <= all, $"{name}: errors of {first} (a guess) and {best} (searched), the ggml library's {all}");
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"{name} {first / all:F2} {best / all:F2}"));
            if (type.QuickWriting && type.Encoder is { } quick)
            {
                byte[] given = new byte[size];
                quick.Encode(values, given);
                int differs = theirs.AsSpan().CommonPrefixLength(given), block = type.BlockBits / 8;
                Check(BlockWriters.For(type, 0) is not null || differs == size, $"{name}'s quick form: byte {differs % block} of block {differs / block} is not the ggml library's");
            }
        }

        Check(at == file.Length, $"the sample holds {file.Length} bytes, read {at}");
        Console.WriteLine($"    error over the ggml library's, a guess and a search: {string.Join(", ", lines)}");
    }

    private static void GeneralBlocks(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(GeneralBlocks)))
        {
            return;
        }

        var types = GeneralTypes();
        Check(types.Count > 45, $"{types.Count} types");
        ForTypes(types, (type, at) =>
        {
            var random = new Random(11 + at);
            int unit = type.RowValues(1), blocks = Math.Max(24, 512 / unit / 8 * 8) + 5, bytes = (int)type.ByteCount(unit);
            float[] x = [.. Normals(random, blocks * unit, 0.02f).Select((v, i) => v * MathF.ScaleB(1, i / unit % 5))], weights = [.. x.Select(_ => random.NextSingle() + 0.1f)];
            float[] Read(byte[] stored)
            {
                float[] back = new float[stored.Length / bytes * unit];
                type.Decode(stored, back);
                return back;
            }

            // What sums in float32 cannot tell apart is no difference.
            double guess = double.PositiveInfinity, unseen = 1e-8 * x.Sum(v => (double)v * v);
            foreach (int effort in new[] { 0, 1 })
            {
                foreach (float[]? w in new[] { null, weights })
                {
                    string how = $"effort {effort}{(w is null ? "" : ", with weights")}";
                    byte[] all = GeneralBytes(type, x, w, effort);
                    float[] back = Read(all);
                    double error = x.Zip(back).Select((p, i) => (w?[i] ?? 1) * Math.Pow((double)p.First - p.Second, 2)).Sum();
                    if (w is null)
                    {
                        Check(error <= guess * 1.0001 + unseen, $"{how}: the error is {error}, a guess's {guess}");
                        guess = error;
                    }

                    for (int b = 0; b < blocks; b++)
                    {
                        byte[] alone = GeneralBytes(type, x[(b * unit)..((b + 1) * unit)], w?[(b * unit)..((b + 1) * unit)], effort);
                        Check(alone.AsSpan().SequenceEqual(all.AsSpan(b * bytes, bytes)), $"{how}: block {b} alone gives other bytes than among others");
                    }

                    // One value of a block no number, one of another infinite: the other blocks' bytes stay, and the rest of those two come back.
                    int[] odd = [3 * unit + unit / 2, 9 * unit + unit - 1];
                    float[] spoiled = (float[])x.Clone();
                    (spoiled[odd[0]], spoiled[odd[1]]) = (float.NaN, float.PositiveInfinity);
                    byte[] with = GeneralBytes(type, spoiled, w, effort);
                    Check(Enumerable.Range(0, blocks).All(b => b is 3 or 9 || with.AsSpan(b * bytes, bytes).SequenceEqual(all.AsSpan(b * bytes, bytes))), $"{how}: a NaN or an infinity changes another block");
                    float[] rest = Read(with);
                    foreach (int b in new[] { 3, 9 })
                    {
                        var beside = Enumerable.Range(b * unit, unit).Where(i => float.IsFinite(spoiled[i])).ToList();
                        double before = beside.Sum(i => Math.Pow((double)x[i] - back[i], 2)), after = beside.Sum(i => Math.Pow((double)x[i] - rest[i], 2)), energy = beside.Sum(i => (double)x[i] * x[i]);
                        Check(after <= 2.5 * before + 0.05 * energy, $"{how}: beside a value that is no number the error goes from {before} to {after} (energy {energy})");
                    }

                    foreach (float by in new[] { 1e-36f, 1e-20f, 1e15f, 1e36f })
                    {
                        float[] sized = Read(GeneralBytes(type, [.. x.Select(v => v * by)], w, effort));
                        Check(sized.All(float.IsFinite), $"{how}: values about {by} come back as no numbers");
                    }

                    float most = Read(GeneralBytes(type, new float[2 * unit], w is null ? null : new float[2 * unit], effort)).Max(MathF.Abs);
                    Check(most <= (type.Name == "odd_fixed" ? 0.0051f : 1e-3f), $"{how}: zeros come back as {most}");
                }
            }
        });

        // The settings below are the process's: apart from the types' own loop.
        var (threads, vectors) = (ComputeResources.MaxCpuThreads, ComputeResources.CpuVectors);
        try
        {
            foreach (var type in types)
            {
                float[] x = Normals(new Random(13), type.RowValues(1) * Math.Max(40, 20000 / type.RowValues(1)), 0.02f);
                foreach (int effort in new[] { 0, 1 })
                {
                    ComputeResources.MaxCpuThreads = threads;
                    ComputeResources.CpuVectors = CpuVectorPaths.Automatic;
                    byte[] expected = GeneralBytes(type, x, null, effort);
                    ComputeResources.MaxCpuThreads = 1;
                    Check(GeneralBytes(type, x, null, effort).AsSpan().SequenceEqual(expected), $"{type.Name}, effort {effort}: one thread writes other bytes than {threads}");
                    ComputeResources.CpuVectors = CpuVectorPaths.Portable;
                    Check(GeneralBytes(type, x, null, effort).AsSpan().SequenceEqual(expected), $"{type.Name}, effort {effort}: other bytes without the CPU's own instructions");
                }
            }
        }
        finally
        {
            (ComputeResources.MaxCpuThreads, ComputeResources.CpuVectors) = (threads, vectors);
        }
    }

    private static void DevicePrograms(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(DevicePrograms)))
        {
            return;
        }

        var types = GeneralTypes();
        var sizes = new string?[types.Count];
        var general = BlockWriters.Get(BlockWriters.Generic);
        ForTypes(types, (type, at) =>
        {
            if (general.Program(type, 0) is not { } program)
            {
                sizes[at] = $"{type.Name} -";
                return;
            }

            sizes[at] = $"{type.Name} {program.Instructions.Length}";
            Check(program.Encodes && program.Instructions.Length <= BlockWriters.ProgramSize, $"{program}");
            var random = new Random(17 + at);
            int unit = program.BlockValues;
            foreach (int effort in program.Instructions.Length < 1500 ? [0, 1] : new[] { 0 })
            {
                if (general.Program(type, effort) is not { } made)
                {
                    continue;
                }

                // Ordinary sizes, zeros, few levels, far from 0, and every size of values with NaN, infinities and zeros among them.
                float[] x = [.. Normals(random, 16 * unit, 0.02f), .. new float[unit], .. Normals(random, 8 * unit).Select(v => MathF.Round(v * 2) / 4), .. Normals(random, 8 * unit).Select(v => 3 + v / 8),
                    .. Normals(random, 60 * unit).Select((v, i) => random.Next(40) switch { 0 => float.NaN, 1 => float.PositiveInfinity, 2 => float.NegativeInfinity, 3 => 0f, _ => v * MathF.Pow(10, i / unit - 30) })];
                byte[] expected = GeneralBytes(type, x, null, effort), given = new byte[expected.Length];
                made.Encode(x, given);
                int differs = expected.AsSpan().CommonPrefixLength(given);
                Check(differs == expected.Length, $"effort {effort}: the program writes other bytes from block {differs / made.BlockBytes} on");
            }

            Check(type.IsBlock == false || type.Encoder is not null, "a device has a program and the type gives it none");
        });
        Console.WriteLine($"    a program's instructions (- longer than {BlockWriters.ProgramSize}: the CPU writes for devices): {string.Join(", ", sizes)}");
        Check(sizes.Count(s => !s!.EndsWith('-')) >= types.Count - 9, "the types with no program for devices");

        // The limit is a setting, and the type follows it.
        var q4 = ElementTypes.Get("q4_0");
        int most = BlockWriters.ProgramSize;
        try
        {
            BlockWriters.ProgramSize = 100;
            Check(q4.Encoder is null && general.Program(q4, 0) is null && q4.FromFloat32 is not null, "a program past the limit is not made");
            BlockWriters.ProgramSize = 0;
            Check(ElementTypes.Get("q4_1").Encoder is not null, "a type's own program is no method's");
        }
        finally
        {
            BlockWriters.ProgramSize = most;
        }

        Check(q4.Encoder is { Encodes: true }, "the limit set back, the program is made again");
    }

    // Rounds each value with what the one before it lost, so sums over neighbours come back nearer than each value does.
    private sealed class CarriedCodes : IBlockCodes
    {
        public void Choose(BlockCodeGroup group, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, Span<int> codes)
        {
            float carried = 0;
            for (int f = 0; f < codes.Length; f++)
            {
                var field = group.Fields[f];
                float wanted = values[field.Positions[0]] + carried;
                codes[f] = field.Nearest(wanted);
                carried = Math.Clamp(wanted - field.Levels()[codes[f]], -1, 1);
            }
        }
    }

    // What the general method does itself, for types of single values.
    private sealed class NearestCodes : IBlockCodes
    {
        public void Choose(BlockCodeGroup group, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, Span<int> codes)
        {
            for (int f = 0; f < codes.Length; f++)
            {
                codes[f] = group.Fields[f].Nearest(values[group.Fields[f].Positions[0]]);
            }
        }
    }

    // A code outside the field.
    private sealed class WrongCodes : IBlockCodes
    {
        public void Choose(BlockCodeGroup group, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, Span<int> codes) => codes.Fill(1 << 20);
    }

    private static void OneStepChanged(Device device)
    {
        var random = new Random(89);
        foreach (var plain in OddTypes().Where(t => t.Name is "odd_uneven" or "odd_halvings" or "odd_offsets"))
        {
            var step = new GeneralBlockWriter(new CarriedCodes());
            With(new ElementType(plain) { Writer = step }, () =>
            {
                var type = ElementTypes.Get(plain.Name);
                int row = RowOf(type, 64);
                float[] values = Normals(random, 8 * row, 0.1f);
                byte[] carried = EncodedIn(type, values), general = EncodedIn(plain, values);
                Check(ReferenceEquals(BlockWriters.For(type), step) && step.Name == nameof(CarriedCodes) && type.Encoder is null, $"{type.Name} is written by {BlockWriters.For(type)?.Name}, on devices by {type.Encoder}");
                Check(!carried.AsSpan().SequenceEqual(general), $"{type.Name}: the step changes nothing");

                // Its own: neighbours' sums; the general method's: scales and offsets, without which nothing would come back.
                double Sums(byte[] bytes)
                {
                    float[] back = new float[values.Length];
                    type.Decode(bytes, back);
                    return values.Zip(back).Chunk(8).Sum(c => Math.Pow(c.Sum(p => (double)p.First - p.Second), 2));
                }

                double own = Sums(carried), theirs = Sums(general), error = RelativeError(type, values, carried);
                Check(own < 0.85 * theirs && error < 4 * RelativeError(type, values, general), $"{type.Name}: sums of 8 are off by {own}, {theirs} without the step; error {error}");

                Check(SavedIn(type, values, 8).AsSpan().SequenceEqual(carried), $"{type.Name}: the save is not written with the step");
                Check(SameRows(CachedRows(type.Name, values, 2, 4, row, device), ExpectedRows(type, values, row)), $"{device}, {type.Name}: the cache is not written with the step");
                Check(PackedBytes(type.Name, Transposed(values, 8, row), row, 8, device).AsSpan().SequenceEqual(carried), $"{device}, {type.Name}: packed weights are not written with the step");
            });

            // The step that does what the general one does: every other step is the same.
            var same = new ElementType(plain) { Writer = new GeneralBlockWriter(new NearestCodes()) };
            float[] x = Normals(random, 64 * plain.BlockSize, 0.1f), w = [.. x.Select(_ => random.NextSingle() + 0.1f)];
            foreach (int effort in new[] { 0, 1, 2 })
            {
                byte[] a = new byte[plain.ByteCount(x.Length)], b = new byte[a.Length];
                same.Write(x, a, w, effort);
                plain.Write(x, b, w, effort);
                Check(a.AsSpan().SequenceEqual(b), $"{plain.Name}, effort {effort}: the nearest codes chosen by a type's step are not the general method's bytes");
            }

            var wrong = new ElementType(plain) { Writer = new GeneralBlockWriter(new WrongCodes()) };
            ThrowsNaming<InvalidOperationException>(() => EncodedIn(wrong, x), "a step that chooses a code the type cannot store", nameof(WrongCodes));
        }
    }

    private static void EffortByUse(Device device)
    {
        var random = new Random(97);
        var (effort, step) = (BlockWriters.Effort, BlockWriters.StepEffort);
        Check((effort, step) == (1, 0), $"the efforts set: {effort} to stay, {step} at every step");
        try
        {
            foreach (string name in new[] { "q4_k", "q4_1", "int8_x32", "iq4_xs", "q8_0" })
            {
                var type = ElementTypes.Get(name);
                bool quick = type.QuickWriting && BlockWriters.For(type, 0) is null;
                Check(quick == name is "q4_1" or "int8_x32" && BlockWriters.For(type) is GeneralBlockWriter, $"{name}: a quick form: {quick}, written to stay by {BlockWriters.For(type)?.Name}");
                float[] x = Normals(random, 8 * type.RowValues(256));
                byte[] At(int hard)
                {
                    byte[] bytes = new byte[type.ByteCount(x.Length)];
                    type.Write(x, bytes, default, hard);
                    return bytes;
                }

                byte[] guess = At(0), search = At(1);
                Check(!guess.AsSpan().SequenceEqual(search) && RelativeError(type, x, search) < RelativeError(type, x, guess), $"{name}: a search is not nearer than a guess");
                Check(EncodedIn(type, x).AsSpan().SequenceEqual(search), $"{name}: what is stored to stay is not searched");
                Check(CachedRows(name, x, 2, 4, x.Length / 8, device).SelectMany(r => r).SequenceEqual(guess), $"{device}, {name}: a cache does not take the first guess");
                BlockWriters.StepEffort = 1;
                BlockWriters.Effort = 0;
                Check(EncodedIn(type, x).AsSpan().SequenceEqual(guess) && CachedRows(name, x, 2, 4, x.Length / 8, device).SelectMany(r => r).SequenceEqual(search), $"{device}, {name}: the two efforts set do not reach a save and a cache");
                (BlockWriters.Effort, BlockWriters.StepEffort) = (effort, step);

                // Weights take part at every effort: a quick form knows none.
                float[] w = [.. x.Select((_, i) => i % 3 == 0 ? 10f : 0.1f)];
                byte[] weighted = new byte[guess.Length];
                type.Write(x, weighted, w, 0);
                double Counted(byte[] bytes)
                {
                    float[] back = new float[x.Length];
                    type.Decode(bytes, back);
                    return x.Zip(back).Select((p, i) => w[i] * Math.Pow((double)p.First - p.Second, 2)).Sum();
                }

                type.Write(x, search, w, 1);
                Check(Counted(search) < Counted(At(1)), $"{name}: weights make their values no nearer");
            }
        }
        finally
        {
            (BlockWriters.Effort, BlockWriters.StepEffort) = (effort, step);
        }

        // An app's own way to write is used as it is, unless the app says it is the quick one; a copy keeps what it says.
        var tiny = TinyScaled();
        var marked = new ElementType(tiny) { QuickWriting = true };
        Check(!tiny.QuickWriting && BlockWriters.For(tiny) is null && BlockWriters.For(marked) is GeneralBlockWriter && BlockWriters.For(marked, 0) is null && ReferenceEquals(marked.Encoder, tiny.Encoder),
            "an app's program writes always, one marked quick at effort 0");
        Check(new ElementType(marked).QuickWriting && !new ElementType(marked) { Encoder = tiny.Encoder }.QuickWriting && new ElementType(marked) { QuickWriting = true, Encoder = tiny.Encoder }.QuickWriting,
            "a copy keeps the mark, and drops it with the writing it was said of");
        var method = Marking("test-quick", 0x77);
        var byMethod = new ElementType(tiny) { Writer = method, QuickWriting = true };
        Check(ReferenceEquals(BlockWriters.For(byMethod, 0), method) && BlockWriters.For(byMethod, 1) is GeneralBlockWriter, "a method marked quick writes at effort 0");
        ThrowsNaming<ArgumentOutOfRangeException>(() => BlockWriters.StepEffort = -1, "an effort below 0");
        ThrowsNaming<ArgumentOutOfRangeException>(() => BlockWriters.ProgramSize = -1, "a size below 0");
    }

    private static void GeneralRefusals(Device device)
    {
        foreach (var (type, why) in UnwritableTypes())
        {
            string text = BlockWriters.Refusal(type) ?? "";
            Check(text.Contains(why, StringComparison.Ordinal) && type.FromFloat32 is null && type.Encoder is null && BlockWriters.For(type) is null, $"{type.Name}: {text}");
            ElementTypes.Register(type);
            try
            {
                string name = type.Name;
                float[] x = new float[2 * type.BlockSize];
                ThrowsNaming<NotSupportedException>(() => EncodedIn(type, x), "encoding", name, why);
                ThrowsNaming<NotSupportedException>(() => SafeTensorsWriter.DTypeOf(type), "a save", name, why);
                ThrowsNaming<NotSupportedException>(() => KeyValueLayouts.Get(name), "a cache", name, why);
                ThrowsNaming<NotSupportedException>(() => PackedWeightFormats.Pack(PackedWeightFormats.Get(name), x, type.BlockSize, 2, device), "packed weights", name, why);

                // Read it still can be, and written once it says how.
                With(new ElementType(type) { Writer = Marking("test-own", 0x11) }, () => Check(Marked(SavedIn(ElementTypes.Get(name), x, 2), 0x11), $"{name}: written by a method of its own"));
            }
            finally
            {
                ElementTypes.Unregister(type.Name);
            }
        }

        foreach (var wide in new[] { ElementType.Float32, ElementType.Int64 })
        {
            Check(BlockWriters.Get(BlockWriters.Generic).Refusal(wide) is { } why && why.Contains($"{wide.BlockBits} bits", StringComparison.Ordinal) && wide.FromFloat32 is not null,
                $"{wide.Name} is written by its own conversion");
        }
    }
}
