// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Models;
using Idrak.Tests.Gcn;
using Idrak.Text;
using Idrak.Text.Abstractions;

// HIP's kernels over stored types (GcnStoredKernels, GcnKernels.Stored, .StoredAttention), written at run time around a
// type's own program and run by the GCN interpreter: the planner itself runs, with the interpreter for its device, so
// what is proven is the kernel and the launch the backend makes. For every registered type that describes its blocks
// and for made-up ones no kernel was written for (3 values in 7 bytes, 2-bit codes, blocks of 256 values, a table of
// 8,192 entries, a codebook, an encoder), on gfx90c, gfx906, gfx1030 and gfx1100: the decoded values are the type's own
// conversion's bit for bit (NaN's payload aside), and each product, gather, cache and attention gives what the float32
// kernels of the same device give over the expanded values, bit for bit. The interpreter reports a missing wait, a race, a
// register read before it is written and an access out of range (a report fails the run).
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] GcnStoredGroup =
    [
        ("gcn kernels: stored: every registered type with a decoder and made-up ones (3 values in 7 bytes, 2-bit codes, 256-value blocks, an 8,192-entry table, a codebook) expand and gather to their conversion's values bit for bit on gfx90c, gfx906, gfx1030 and gfx1100, at every number of values at a time", AlsoInexact(GcnStoredValues)),
        ("gcn kernels: stored: with aligned reads alone (IDRAK_HIP_UNALIGNED=0) every type decodes to the same bits and no access is misaligned", GcnStoredAligned),
        ("gcn kernels: stored: a product over stored weights equals gemv_nn_f32's (few rows, sliced sums) and matmul_f32's (one chain; few rows and tiles) over the expanded weights bit for bit, for 1 to 70 rows, every type, with scales and zero points a row, a block of columns and a block of rows", GcnStoredProducts),
        ("gcn kernels: stored: every way of decoding a few-row product may take (the lanes a device times, each block's bytes read once) gives the float32 product's bits, slices starting within a block included; the choice made without timing reads the weights once", GcnStoredSteps),
        ("gcn kernels: stored: blocks of 3, 5, 6, 7, 12 and 1,021 values, joined to be decoded 1 to 16 at a time: products of 1, 8 and 64 rows, the input's gradient, the expansion and gathered rows equal the float32 kernels' over the types' values bit for bit", GcnStoredBlockSizes),
        ("gcn kernels: stored: a stored product of few rows plus a bias equals gemv_multi_f32's over the expanded weights with that bias bit for bit (what a float32 layer with a bias runs)", GcnStoredBias),
        ("gcn kernels: stored: the input's gradient equals matmul_f32's over the transposed expanded weights bit for bit, added to what dx held", GcnStoredTransposed),
        ("gcn kernels: stored: experts of few rows, many rows and none, with biases and without, more than a launch's, equal expert_matmul_f32's over the expanded weights bit for bit", GcnStoredExperts),
        ("gcn kernels: stored: a key/value cache written with a type's encoder holds the CPU's bytes (a row's padding zeros, blocks ending within a word, blocks of 2,400 bytes, many tables read at a place below zero and a constant), the first kernel tried fitting for every type, leaves the other positions alone, and expands to the CPU's values", AlsoInexact(GcnStoredCache)),
        ("gcn kernels: stored: an encoder written straight, as loops (random ones too) and with aligned accesses alone gives a cache the CPU's bytes; straight, more values alive at once than registers go to local memory", GcnStoredCacheForms),
        ("gcn kernels: stored: attention over a stored cache equals attention_decode_f32's and attention_tiled_r2/r4/r8_f32's over the expanded cache bit for bit (a window, a soft-cap, two splits merged)", AlsoInexact(GcnStoredAttention)),
        ("gcn kernels: stored: kernels are made once for a program and its shape whatever the type's name, tables kept once, more lanes than the registers hold halved until they fit, the settings obeyed, and a type past every register refused without a failure", GcnStoredPlans),
        ("gcn kernels: stored: a cache is written by the program of the effort set at the time, as the CPU writes it, and by the first one's again when that is set back; over every type with a program for devices at each effort", GcnStoredCacheEfforts),
        ("gcn kernels: stored: a later start on the same device takes every kernel, choice and refusal from what the first kept, writing and assembling none, with the same results; kernels gone, answers spoiled or other settings are worked out anew", GcnStoredLaterStart),
        ("gcn kernels: stored: a type whose program takes more registers than the GPU has is refused before it is kept: a GGUF model loads it as float32, its summary naming the device and the type, with no stored operation through the host; the file's own type is kept there", GcnStoredRefusedAtLoad),
        ("hip: the kernel set's image declares every kernel within the launch's argument bytes (the experts' about a kilobyte)", HipKernelSetLayouts),
    ];

    private static readonly GcnIsaVersion[] StoredIsas = [GcnIsaVersion.Parse("gfx90c"), GcnIsaVersion.Parse("gfx906"), GcnIsaVersion.Parse("gfx1030"), GcnIsaVersion.Parse("gfx1100")];

    // What a device keeps on disk between starts: its answers, and its code objects by name.
    private sealed class StoredKept
    {
        public Dictionary<string, string> Answers { get; } = new(StringComparer.Ordinal);

        public Dictionary<string, object> Kernels { get; } = new(StringComparer.Ordinal);
    }

    // The interpreter as the stored kernels' device: each kernel assembled for one CPU, its printed text read back to the
    // same bytes, and each launch run in a wave order and a block order of its own.
    private sealed class StoredInterpreter(GcnIsaVersion isa, bool alignedOnly = false, int localMemory = 65536, StoredKept? kept = null) : IGcnStoredHost
    {
        private ulong _seed;
        private int _fitted;

        /// <summary>Kernels assembled only to tell whether they fit.</summary>
        public int Fitted => _fitted;

        public GcnMemory Memory { get; } = new();

        public GcnIsaVersion Isa => isa;

        public int Tables { get; private set; }

        /// <summary>Every kernel loaded: its name, its registers and whether it fitted.</summary>
        public List<(string Name, int Vgprs, char Exhausted)> Loads { get; } = [];

        public long Instructions { get; private set; }

        public (int X, int Y) MostBlocks => (int.MaxValue, int.MaxValue);

        public int LocalMemory => localMemory;

        public bool Named => true;

        public ulong Keep(int[] words)
        {
            Tables++;
            return Memory.Map<int>("tables", words);
        }

        public string? Recall(string key) => kept?.Answers.GetValueOrDefault(key);

        public void Remember(string key, string answer)
        {
            if (kept is not null)
            {
                kept.Answers[key] = answer;
            }
        }

        public object? LoadKept(string name) => kept?.Kernels.GetValueOrDefault(name);

        public object? Load(GcnKernelSource kernel, out char exhausted, out string? name)
        {
            object? made = Load(kernel, out exhausted);
            name = made is null || kept is null ? null : $"5 {kept.Kernels.Count} {kernel.Name}";
            if (name is not null)
            {
                kept!.Kernels[name] = made!;
            }

            return made;
        }

        private object? Load(GcnKernelSource kernel, out char exhausted)
        {
            exhausted = default;
            var target = KernelTarget(isa);
            using var asm = new GcnAssembler(target, isa);
            GcnKernelCode code;
            try
            {
                code = asm.AssembleKernel(kernel.Text);
            }
            catch (GcnAllocationException e)
            {
                exhausted = e.File;
                Loads.Add((kernel.Name, 0, exhausted));
                return null;
            }
            catch (Exception e) when (e is GcnSyntaxException or ArgumentException)
            {
                throw new InvalidOperationException($"{kernel.Name} ({isa}): {e.Message}\n{System.Text.Encoding.UTF8.GetString(kernel.Text)}", e);
            }

            byte[] again = AssembleGcn(target, isa, asm.PrintedText);
            Check(again.AsSpan().SequenceEqual(code.Code.Span), $"{kernel.Name} ({isa}): its printed text reads back to other bytes:\n{asm.PrintedText}");
            var image = GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), kernel.Name);
            Loads.Add((kernel.Name, image.Descriptor.Vgprs, default));
            return (code, image, System.Text.Encoding.UTF8.GetString(kernel.Text));
        }

        public bool Fits(GcnKernelSource kernel)
        {
            Interlocked.Increment(ref _fitted);
            using var asm = new GcnAssembler(KernelTarget(isa), isa);
            try
            {
                _ = asm.AssembleKernel(kernel.Text);
                return true;
            }
            catch (GcnAllocationException)
            {
                return false;
            }
        }

        public void Launch(object kernel, int blocksX, int blocksY, ReadOnlySpan<ulong> values, string what, double flops)
        {
            var (code, image, text) = ((GcnKernelCode, GcnKernelImage, string))kernel;
            var arguments = new byte[GcnCodeObject.KernargBytes(code)];
            GcnKernels.PackArguments(code.Arguments, arguments, values);
            _seed++;
            try
            {
                Instructions += GcnInterpreter.Run(image, Memory, new GcnDispatch
                {
                    Workgroups = (blocksX, blocksY, 1), WorkgroupSize = code.RequiredWorkgroupSize!.Value, Arguments = arguments, Seed = _seed, ShuffleGroups = _seed > 1, AlignedOnly = alignedOnly,
                }).Instructions;
            }
            catch (Exception e) when (Environment.GetEnvironmentVariable("IDRAK_GCN_PRINTED") is { Length: > 0 } folder)
            {
                Directory.CreateDirectory(folder);
                File.WriteAllText(Path.Combine(folder, "failed.s"), $"; {what} ({isa})\n; {e.Message.ReplaceLineEndings("\n; ")}\n{text}");
                throw;
            }
        }
    }

    // ---- Types -------------------------------------------------------------------------------------------------------

    private static readonly ElementType[] StoredMadeUp = [.. StoredMadeUpTypes()];

    // Types with features no registered one has, told by their programs alone.
    private static IEnumerable<ElementType> StoredMadeUpTypes()
    {
        yield return new ElementType
        {
            Name = "made_up_odd", Summary = "3 values of 16 bits and a shared exponent byte", BlockSize = 3, BlockBits = 56, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(3, 7, (b, i) => b.UInt16((i << 1) + 1).SignExtend(16).ToFloat() * (((b.Byte(0) & 31) + 100) << 23).AsFloat()),
        };
        yield return new ElementType
        {
            Name = "made_up_2bit", Summary = "a 2-bit code a value", BlockSize = 1, BlockBits = 2, IsFloat = false, IsSigned = true,
            Decoder = BlockProgram.Create(4, 1, (b, i) => (((b.Byte(0) >> (i << 1)) & 3) - 1).ToFloat()),
        };
        yield return new ElementType
        {
            Name = "made_up_256", Summary = "256 codes of 3 bits, a float16 scale for each 32 and a float32 one for all", BlockSize = 256, BlockBits = 8 * (96 + 16 + 4), IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(256, 116, (b, i) =>
            {
                var bit = i * 3;
                var code = (b.UInt16(b.Min(bit >> 3, b.Int(94))) >> (bit - (b.Min(bit >> 3, b.Int(94)) << 3))) & 7;
                return b.UInt16(((i >> 5) << 1) + 96).HalfToFloat() * b.Single(112) * (code - 4).ToFloat();
            }),
        };
        var large = new BlockTable(Enumerable.Range(0, 8192).Select(i => MathF.Sin(i * 0.37f) * MathF.Exp((i % 97 - 48) / 12f)).ToArray());
        yield return new ElementType
        {
            Name = "made_up_table", Summary = "two 13-bit codes in 4 bytes into 8,192 entries", BlockSize = 2, BlockBits = 32, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(2, 4, (b, i) => b.Table(large, (b.UInt32(0) >> (i * 13 + 3)) & 8191)),
        };
        var codebook = new BlockTable(Enumerable.Range(0, 32).Select(i => MathF.Sinh((i - 15.5f) / 6f)).ToArray());
        yield return new ElementType
        {
            Name = "made_up_5bit", Summary = "16 codes of 5 bits into a codebook, a float16 scale", BlockSize = 16, BlockBits = 96, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(16, 12, (b, i) =>
                b.Half(0) * b.Table(codebook, ((b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15) | (((b.UInt16(10) >> i) & 1) << 4))),
        };
        yield return StoredScaled();

        // The first one's blocks with a decoder of its own for four values: eight blocks (24 values) at a time, which a row of
        // whole 3-value blocks need not be whole ones of.
        static BlockValue Odd(BlockBuilder b, BlockValue value)
        {
            var block = (value * 11) >> 5;                                        // a third, for values below 24
            var at = block * 7;
            return b.UInt16(at + ((value - block * 3) << 1) + 1).SignExtend(16).ToFloat() * (((b.Byte(at) & 31) + 100) << 23).AsFloat();
        }

        yield return new ElementType
        {
            Name = "made_up_lanes", Summary = "3 values of 16 bits and a shared exponent byte, four values at a time", BlockSize = 3, BlockBits = 56, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(3, 7, (b, i) => b.UInt16((i << 1) + 1).SignExtend(16).ToFloat() * (((b.Byte(0) & 31) + 100) << 23).AsFloat()),
            LaneDecoder = BlockProgram.CreateLanes(24, 56, 4, (b, i) => [Odd(b, i), Odd(b, i + 1), Odd(b, i + 2), Odd(b, i + 3)]),
        };

        // Bytes read at a table's entry and a constant: the entry is below zero where the constant brings it back into the block,
        // the first block's included.
        var order = new BlockTable([-5, 2, -3, 0, 1, -1, -4, -2]);
        yield return new ElementType
        {
            Name = "made_up_order", Summary = "8 bytes in an order of their own", BlockSize = 8, BlockBits = 64, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(8, 8, (b, i) => b.SByte(b.Table(order, i) + 5).ToFloat() * 0.25f),
        };

        // A byte a value whose zero is 128: a row's bytes past its last block are told from an encoded zero.
        yield return new ElementType
        {
            Name = "made_up_offset", Summary = "3 values of a byte, zero at 128", BlockSize = 3, BlockBits = 24, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(3, 3, (b, i) => (b.Byte(i) - 128).ToFloat() * 0.0625f),
            Encoder = BlockProgram.CreateEncoder(3, 3, b =>
            {
                var bytes = b.Int(0);
                for (int i = 0; i < 3; i++)
                {
                    bytes |= (b.Min(b.Max((b.Value(i) * 16f).Round(), b.Int(-128)), b.Int(127)) + 128) << (8 * i);
                }

                return [bytes];
            }),
        };
    }

    // 8 values: a float32 scale of their largest magnitude, then 3-bit codes in 3 bytes (7 bytes a block), both ways.
    private static ElementType StoredScaled() => new()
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

    // A byte a value from a table of 600 words of its own, read at the rounded value (of either sign) + 300: more tables than a
    // kernel keeps addresses for.
    private static ElementType StoredGrids(int values)
    {
        var grids = Enumerable.Range(0, values).Select(t => new BlockTable([.. Enumerable.Range(-300, 600).Select(x => (x * (2 * t + 7) + 13 * t) & 255)])).ToArray();
        return new()
        {
            Name = $"made_up_grids_{values}", Summary = "a byte a value, each through a table of its own", BlockSize = values, BlockBits = 8 * values, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(values, values, (b, i) => b.SByte(i).ToFloat() * 0.03125f),
            Encoder = BlockProgram.CreateEncoder(values, values, b =>
            {
                var words = new BlockValue[values / 4];
                for (int w = 0; w < words.Length; w++)
                {
                    words[w] = b.Int(0);
                    for (int i = 0; i < 4; i++)
                    {
                        int at = 4 * w + i;
                        words[w] |= b.Table(grids[at], b.Min(b.Max((b.Value(at) * 60f).Round(), b.Int(-300)), b.Int(299)) + 300) << (8 * i);
                    }
                }

                return words;
            }),
        };
    }

    // An encoder of random passes over its block: results read in order, from the last, further on or one for all; values that run
    // from element to element; choices by a truth value, a pass late too; tables, one for all or one each.
    private static ElementType StoredRandomPasses(int seed)
    {
        var random = new Random(seed);
        int values = 4 * random.Next(4, 17), stages = random.Next(3, 9);
        var tables = Enumerable.Range(0, values).Select(t => new BlockTable([.. Enumerable.Range(0, 16 + t % 3).Select(_ => random.Next(-128, 128))])).ToArray();
        return new()
        {
            Name = $"made_up_passes_{seed}", Summary = "a byte a value after random passes", BlockSize = values, BlockBits = 8 * values, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(values, values, (b, i) => b.SByte(i).ToFloat()),
            Encoder = BlockProgram.CreateEncoder(values, values, b =>
            {
                var floats = new List<BlockValue[]> { Enumerable.Range(0, values).Select(b.Value).ToArray() };
                var codes = new List<BlockValue[]> { Enumerable.Range(0, values).Select(i => b.Value(i).AsInt() >> 20).ToArray() };
                for (int s = 0; s < stages; s++)
                {
                    BlockValue[] x = floats[random.Next(floats.Count)], y = floats[^1], k = codes[random.Next(codes.Count)], made = new BlockValue[values];
                    int way = random.Next(5), shift = random.Next(values), stage = random.Next(7);
                    float factor = random.NextSingle() - 0.5f;
                    int At(int i) => way switch { 0 => values - 1 - i, 1 => (i + shift) % values, 2 => shift, 3 => i / 2, _ => i };
                    var run = random.Next(2) == 0 ? b.Float(0.25f) : y[shift];
                    var before = b.Float(0f) < y[0];
                    for (int i = 0; i < values; i++)
                    {
                        switch (stage)
                        {
                            case 0:
                                made[i] = x[At(i)] * factor + y[i];
                                break;
                            case 1:
                                made[i] = run = b.Max(run * 0.75f, x[At(i)].Abs());
                                break;
                            case 2:
                                made[i] = b.Select(x[At(i)] < y[i], y[i], x[i] * 0.5f);
                                break;
                            case 3:
                                (made[i], before) = (b.Select(before, x[i], y[At(i)]), x[i] < y[At(i)]);
                                break;
                            case 4:
                                made[i] = b.Min(b.Max((x[At(i)] * 3f).Round(), b.Int(-8)), b.Int(7));
                                break;
                            case 5:
                                made[i] = b.Table(tables[way == 0 ? shift : i], (k[At(i)] + i) & 15);
                                break;
                            default:
                                made[i] = (k[At(i)] ^ (i * 5)) + (k[i] >> 1);
                                break;
                        }
                    }

                    (stage < 4 ? floats : codes).Add(made);
                }

                var words = new BlockValue[values / 4];
                for (int w = 0; w < words.Length; w++)
                {
                    words[w] = floats[^1][4 * w].AsInt() ^ floats[^1][4 * w + 2].AsInt();
                    for (int i = 0; i < 4; i++)
                    {
                        words[w] ^= (codes[^1][4 * w + i] & 255) << (8 * i);
                    }
                }

                return words;
            }),
        };
    }

    private static IEnumerable<ElementType> StoredTypes => ElementTypes.All.Where(t => t.Decoder is not null).Concat(StoredMadeUp);

    // A row length of whole blocks of the type, at least `least` values.
    private static int StoredRow(ElementType type, int least)
    {
        int unit = Math.Max(type.BlockSize, type.Decoder!.BlockValues);
        return (least + unit - 1) / unit * unit;
    }

    // Random blocks and their values. `finite`: a block with a value past what products are compared over is zeros.
    private static (byte[] Bytes, float[] Values) StoredBlocks(ElementType type, int values, Random random, bool finite = true)
    {
        var bytes = new byte[type.ByteCount(values)];
        random.NextBytes(bytes);
        var program = type.Decoder!;
        var block = new float[program.BlockValues];
        for (int b = 0; finite && b < values / program.BlockValues; b++)
        {
            var span = bytes.AsSpan(b * program.BlockBytes, program.BlockBytes);
            type.Decode(span, block);
            if (!block.All(v => float.IsFinite(v) && MathF.Abs(v) <= 1e6f))
            {
                span.Clear();
            }
        }

        var widened = new float[values];
        type.Decode(bytes, widened);
        return (bytes, widened);
    }

    // The bytes mapped for the interpreter exactly as long as they are, so a read past them fails the run.
    private static ulong StoredMap(StoredInterpreter device, ElementType type, byte[] bytes) => device.Memory.Map<byte>(type.Name, bytes);

    // Bit for bit; two NaNs are equal whatever their payloads.
    private static void StoredSame(ReadOnlySpan<float> given, ReadOnlySpan<float> expected, string what)
    {
        Check(given.Length == expected.Length, $"{what}: {given.Length} values, not {expected.Length}");
        for (int i = 0; i < given.Length; i++)
        {
            Check(BitConverter.SingleToInt32Bits(given[i]) == BitConverter.SingleToInt32Bits(expected[i]) || (float.IsNaN(given[i]) && float.IsNaN(expected[i])),
                $"{what}: value {i} is {given[i]:R} (0x{BitConverter.SingleToInt32Bits(given[i]):X8}), not {expected[i]:R} (0x{BitConverter.SingleToInt32Bits(expected[i]):X8})");
        }
    }

    private static float[] StoredTransposed(float[] values, int n, int k)
    {
        var w = new float[values.Length];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < k; i++)
            {
                w[i * n + j] = values[j * k + i];
            }
        }

        return w;
    }

    // ---- Values ------------------------------------------------------------------------------------------------------

    private static void StoredDecodes(bool aligned)
    {
        var random = new Random(61);
        const int Rows = 67;                                                      // a full wave and a part of one
        foreach (var type in StoredTypes)
        {
            int k = StoredRow(type, 64);
            var (bytes, values) = StoredBlocks(type, Rows * k, random, finite: false);
            int[] picks = [66, 0, 13, 13, 5];
            float[] expected = StoredTransposed(values, Rows, k), gathered = [.. picks.SelectMany(p => values.Skip(p * k).Take(k))];
            foreach (var isa in StoredIsas)
            {
                foreach (int lanes in aligned ? (int[])[4] : [1, 2, 4, 8, 16, 32])
                {
                    if (type.DecoderFor(lanes) is null || !type.Decoder!.CanWiden(lanes))
                    {
                        continue;
                    }

                    var device = new StoredInterpreter(isa, alignedOnly: aligned);
                    var kernels = new GcnStoredKernels(device, new() { Lanes = lanes, Unaligned = !aligned });
                    var matrix = new GcnStoredMatrix(type, StoredMap(device, type, bytes), 0, 0, Rows, k, default);
                    ulong w = device.Memory.Map("w", 4 * Rows * k), y = device.Memory.Map("y", 4 * picks.Length * k);
                    Check(kernels.Expand(matrix, w), $"{type} ({isa}): not expanded");
                    StoredSame(device.Memory.Read<float>(w, Rows * k), expected, $"{type} expanded, {lanes} lanes ({isa})");
                    Check(kernels.Gather(matrix, device.Memory.Map<int>("picks", picks), y, picks.Length), $"{type} ({isa}): not gathered");
                    StoredSame(device.Memory.Read<float>(y, picks.Length * k), gathered, $"{type} gathered, {lanes} lanes ({isa})");
                }
            }
        }
    }

    internal static void GcnStoredValues(Device device)
    {
        _ = device;
        StoredDecodes(aligned: false);
    }

    internal static void GcnStoredAligned(Device device)
    {
        _ = device;
        StoredDecodes(aligned: true);
    }

    // ---- Products ----------------------------------------------------------------------------------------------------

    private static int Per(int items, int each) => (items + each - 1) / each;

    // y [m, n] = x [m, k] · w [k, n] by the device's float32 kernels: gemv_nn_f32 (sliced) or matmul_f32, or with `into` the
    // product by the transposed weights added to it.
    private static float[] FloatProductOf(GcnIsaVersion isa, float[] x, float[] w, int m, int n, int k, bool sliced, float[]? into = null)
    {
        var memory = new GcnMemory();
        ulong a = memory.Map<float>("x", x), b = memory.Map<float>("w", w), y = memory.Map<float>("y", into ?? new float[m * n]);
        if (sliced)
        {
            ProductDispatch("gemv_nn_f32", isa, memory, (Per(n, GcnKernels.GemvNnColumns), Per(m, GcnKernels.GemvRows), 1), GcnKernels.GemvThreads, 3,
                args => GcnKernels.PackGemv(args.AsSpan(0, GcnKernels.GemvArgumentBytes), a, b, y, (uint)m, (uint)n, (uint)k, 0f, (ulong)(m * k), (ulong)(k * n), (ulong)(m * n)));
        }
        else
        {
            ProductDispatch("matmul_f32", isa, memory, (Per(n, GcnKernels.MatMulTile), Per(m, GcnKernels.MatMulTile), 1), GcnKernels.MatMulThreads, 3,
                args => GcnKernels.PackMatMul(args.AsSpan(0, GcnKernels.MatMulArgumentBytes), a, b, y, (uint)m, (uint)n, (uint)k, false, into is not null, into is null ? 0f : 1f,
                    (uint)(m * k), (uint)(k * n), (uint)(m * n), 1f, 0UL));
        }

        return memory.Read<float>(y, m * n);
    }

    // The values with their scales and zero points, as the CPU applies them.
    private static float[] StoredScaledValues(float[] values, float[] scales, float[]? zeros, StoredScales layout, int n, int k)
    {
        var scaled = new float[values.Length];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < k; i++)
            {
                int s = (int)layout.IndexOf(j, i);
                float value = values[j * k + i];
                scaled[j * k + i] = zeros is null ? value * scales[s] : (value - zeros[s]) * scales[s];
            }
        }

        return scaled;
    }

    internal static void GcnStoredProducts(Device device)
    {
        _ = device;
        var random = new Random(62);
        foreach (var type in StoredTypes)
        {
            int k = StoredRow(type, 24), n = 70;
            var (bytes, values) = StoredBlocks(type, n * k, random);
            float[] w = StoredTransposed(values, n, k);
            foreach (var isa in StoredIsas)
            {
                var host = new StoredInterpreter(isa);
                var kernels = new GcnStoredKernels(host, new());
                var matrix = new GcnStoredMatrix(type, StoredMap(host, type, bytes), 0, 0, n, k, default);
                foreach (var (m, sliced) in ((int, bool)[])[(1, true), (3, true), (1, false), (11, false), (70, false)])
                {
                    StoredProductCase(host, kernels, matrix, w, RowsRandom(random, m * k, 1f), m, sliced, type.Name);
                }
            }
        }

        // Products too small for a float: sums of -0, which the float32 products turn into +0 when k is no multiple of their step.
        foreach (int k in (int[])[24, 32])
        {
            const int Outputs = 3;
            var halves = Enumerable.Range(0, Outputs * k).Select(i => (Half)(0.01f + 0.001f * i)).ToArray();
            float[] w = StoredTransposed([.. halves.Select(h => (float)h)], Outputs, k);
            foreach (var isa in StoredIsas)
            {
                var host = new StoredInterpreter(isa);
                var kernels = new GcnStoredKernels(host, new());
                var matrix = new GcnStoredMatrix(ElementType.Float16, StoredMap(host, ElementType.Float16, MemoryMarshal.AsBytes(halves.AsSpan()).ToArray()), 0, 0, Outputs, k, default);
                foreach (var (m, sliced) in ((int, bool)[])[(1, true), (2, false), (20, false)])
                {
                    float[] x = [.. Enumerable.Repeat(-float.Epsilon, m * k)];

                    // What the float32 kernels give, so that the case holds what it is for: with 32 values each chain (and each of the four
                    // slices) ends at -0; with 24 a step's products of +0, or the slice left empty, make the sum +0.
                    float[] plain = FloatProductOf(isa, x, w, m, Outputs, k, sliced);
                    Check(plain.All(v => v == 0f && float.IsNegative(v) == (k == 32)), $"{m} rows{(sliced ? ", sliced" : "")} over k = {k} ({isa}): the float32 sums are {string.Join(", ", plain)}");
                    StoredProductCase(host, kernels, matrix, w, x, m, sliced, "sums of -0");
                }
            }
        }

        // Scales and zero points: a row's one, a block of columns' and a block of rows'.
        foreach (var (type, layout, zeros) in ((ElementType, StoredScales, bool)[])
                 [(ElementType.Int8, new(1, 64, 1), false), (ElementType.Int8, new(1, 16, 4), true), (ElementType.Int4, new(8, 32, 2), true), (StoredMadeUp[0], new(3, 48, 2), false)])
        {
            int k = StoredRow(type, layout.BlockColumns * layout.ScaleColumns), n = 70, count = (int)layout.IndexOf(n - 1, k - 1) + 1;
            var (bytes, values) = StoredBlocks(type, n * k, random);
            float[] scales = RowsRandom(random, count, 0.5f), zero = [.. RowsRandom(random, count, 3f).Select(v => MathF.Round(v))];
            float[] scaled = StoredScaledValues(values, scales, zeros ? zero : null, layout, n, k), w = StoredTransposed(scaled, n, k);
            foreach (var isa in StoredIsas)
            {
                var host = new StoredInterpreter(isa);
                var kernels = new GcnStoredKernels(host, new());
                var matrix = new GcnStoredMatrix(type, StoredMap(host, type, bytes), host.Memory.Map<float>("scales", scales), zeros ? host.Memory.Map<float>("zeros", zero) : 0, n, k, layout);
                foreach (var (m, sliced) in ((int, bool)[])[(2, true), (5, false), (70, false)])
                {
                    StoredProductCase(host, kernels, matrix, w, RowsRandom(random, m * k, 1f), m, sliced, $"{type.Name} scaled a [{layout.BlockRows}, {layout.BlockColumns}]");
                }

                ulong expanded = host.Memory.Map("w", 4 * n * k), rows = host.Memory.Map("rows", 4 * 2 * k);
                Check(kernels.Expand(matrix, expanded) && kernels.Gather(matrix, host.Memory.Map<int>("picks", [n - 1, 4]), rows, 2), $"{type} ({isa}): not expanded");
                StoredSame(host.Memory.Read<float>(expanded, n * k), w, $"{type.Name} scaled, expanded ({isa})");
                StoredSame(host.Memory.Read<float>(rows, 2 * k), [.. scaled.Skip((n - 1) * k).Take(k), .. scaled.Skip(4 * k).Take(k)], $"{type.Name} scaled, gathered ({isa})");
            }
        }
    }

    // Every way a device may time against the others for a few-row product: its slices start within the blocks a step joins,
    // and within the type's own where they are long.
    internal static void GcnStoredSteps(Device device)
    {
        _ = device;
        var random = new Random(71);
        const int Rows = 64;                                                      // a lane each, so that no byte is read for two
        foreach (var type in StoredTypes)
        {
            int unit = StoredRow(type, 1), k = 256 * unit / (int)BigInteger.GreatestCommonDivisor(256, unit);
            k *= Math.Max(1, (1280 + k - 1) / k);
            var (bytes, values) = StoredBlocks(type, Rows * k, random);
            float[] w = StoredTransposed(values, Rows, k);
            foreach (var isa in (GcnIsaVersion[])[StoredIsas[0], StoredIsas[^1]])
            {
                var host = new StoredInterpreter(isa);
                var kernels = new GcnStoredKernels(host, new());
                var matrix = new GcnStoredMatrix(type, StoredMap(host, type, bytes), 0, 0, Rows, k, default);
                foreach (var (m, sliced) in ((int, bool)[])[(1, true), (8, true), (8, false)])
                {
                    // The blocks a slice starts or ends within are read by both slices; a few bytes twice, where words overlap (codes across bytes).
                    int slice = sliced ? k / 4 : k, slices = k / slice;
                    double once = Enumerable.Range(0, slices).Sum(s => (double)(Per((s + 1) * slice, unit) - s * slice / unit)) * unit / k;
                    var (choices, usual) = kernels.ProductLanes(matrix, m, sliced);
                    Check(choices.Contains(usual), $"{type} ({isa}), {m} rows: {usual} is not one of {string.Join(", ", choices)}");
                    float[] x = RowsRandom(random, m * k, 1f), expected = FloatProductOf(isa, x, w, m, Rows, k, sliced);
                    ulong at = host.Memory.Map<float>("x", x), y = host.Memory.Map("y", 4 * m * Rows);
                    foreach (int choice in choices.OrderBy(c => c != usual))
                    {
                        int loads = host.Loads.Count;
                        string what = $"{type.Name} {m}x{Rows}x{k}{(sliced ? ", sliced" : "")}, choice {choice} ({isa})";
                        long before = host.Memory.Loaded(matrix.Weight);
                        Check(kernels.Product(at, matrix, y, m, sliced, choice), $"{what}: no product");
                        StoredSame(host.Memory.Read<float>(y, m * Rows), expected, what);
                        double read = (double)(host.Memory.Loaded(matrix.Weight) - before) / bytes.Length;
                        Check(choice != usual || read <= 1.5 * once, $"{what}: each byte of the weights read {read:F2} times, not {once:F2}");
                        Check(choice != usual || host.Loads.Count == loads + 1, $"{what}: the first kernel written does not fit: {string.Join(", ", host.Loads.Skip(loads))}");
                    }

                    host.Memory.Unmap(at);
                    host.Memory.Unmap(y);
                }
            }
        }
    }

    // Blocks of any number of values: codes of 4 bits and a float16 scale.
    private static ElementType StoredSized(int values) => new()
    {
        Name = $"made_up_{values}_values", Summary = "codes of 4 bits and a float16 scale", BlockSize = values, BlockBits = 8 * (2 + (values + 1) / 2), IsFloat = true, IsSigned = true,
        Decoder = BlockProgram.Create(values, 2 + (values + 1) / 2, (b, i) => b.Half(0) * (((b.Byte((i >> 1) + 2) >> ((i & 1) << 2)) & 15) - 8).ToFloat()),
    };

    internal static void GcnStoredBlockSizes(Device device)
    {
        _ = device;
        var random = new Random(70);
        foreach (var type in StoredMadeUp.Where(t => t.Name == "made_up_odd").Concat(((int[])[3, 5, 6, 7, 12, 1021]).Select(StoredSized)))
        {
            // Rows that 16 values at a time divide (8 of the longest, whose joined blocks are 8,168 values).
            bool longest = type.BlockSize == 1021;
            int k = (longest ? 8 : 16) * type.BlockSize, n = longest ? 5 : 67;
            var (bytes, values) = StoredBlocks(type, n * k, random);
            float[] w = StoredTransposed(values, n, k);
            int[] picks = [n - 1, 0, 2, 2];
            float[] gathered = [.. picks.SelectMany(p => values.Skip(p * k).Take(k))];
            foreach (var isa in longest ? StoredIsas[1..2] : StoredIsas)
            {
                foreach (int? lanes in (int?[])[null, 1, 2, 4, 8, 16])
                {
                    if (lanes > (longest ? 8 : 16))
                    {
                        continue;
                    }

                    var host = new StoredInterpreter(isa);
                    var kernels = new GcnStoredKernels(host, new() { Lanes = lanes });
                    string what = $"{type.Name}, {(lanes is { } set ? $"{set} at a time" : "the planner's lanes")}";
                    var matrix = new GcnStoredMatrix(type, StoredMap(host, type, bytes), 0, 0, n, k, default);
                    Check(GcnStoredKernels.LanesOf(kernels.ProductLanes(matrix, 1, false).Default) is var picked && (lanes is { } forced ? picked == forced : longest || picked > 1), $"{what} ({isa}): {picked} values at a time");
                    foreach (var (m, sliced) in ((int, bool)[])[(1, true), (1, false), (8, true), (8, false), (64, false)])
                    {
                        StoredProductCase(host, kernels, matrix, w, RowsRandom(random, m * k, 1f), m, sliced, what);
                    }

                    float[] g = RowsRandom(random, 64 * n, 1f), old = RowsRandom(random, 64 * k, 1f);
                    ulong dx = host.Memory.Map<float>("dx", old), expanded = host.Memory.Map("w", 4 * n * k), rows = host.Memory.Map("rows", 4 * picks.Length * k);
                    Check(kernels.ProductTransposed(host.Memory.Map<float>("g", g), matrix, dx, 64), $"{what} ({isa}): no gradient");
                    StoredSame(host.Memory.Read<float>(dx, 64 * k), FloatProductOf(isa, g, w, 64, k, n, false, old), $"{what}, transposed ({isa})");
                    Check(kernels.Expand(matrix, expanded) && kernels.Gather(matrix, host.Memory.Map<int>("picks", picks), rows, picks.Length), $"{what} ({isa}): not expanded");
                    StoredSame(host.Memory.Read<float>(expanded, n * k), w, $"{what}, expanded ({isa})");
                    StoredSame(host.Memory.Read<float>(rows, picks.Length * k), gathered, $"{what}, gathered ({isa})");
                }
            }
        }
    }

    internal static void GcnStoredBias(Device device)
    {
        _ = device;
        var random = new Random(69);
        foreach (var type in StoredTypes)
        {
            int k = StoredRow(type, 40), n = 70;
            var (bytes, values) = StoredBlocks(type, n * k, random);
            float[] w = StoredTransposed(values, n, k), bias = RowsRandom(random, n, 1f);
            foreach (var isa in StoredIsas)
            {
                foreach (int m in (int[])[1, GcnKernels.GemvRows])
                {
                    float[] x = RowsRandom(random, m * k, 1f);
                    var host = new StoredInterpreter(isa);
                    ulong y = host.Memory.Map("y", 4 * m * n);
                    Check(new GcnStoredKernels(host, new()).Product(host.Memory.Map<float>("x", x), new(type, StoredMap(host, type, bytes), 0, 0, n, k, default), y, m, sliced: true), $"{type} ({isa}): no product");
                    float[] kept = [.. host.Memory.Read<float>(y, m * n).Select((v, i) => v + bias[i % n])];

                    var memory = new GcnMemory();
                    ulong a = memory.Map<float>("x", x), b = memory.Map<float>("w", w), add = memory.Map<float>("bias", bias), c = memory.Map("y", 4 * m * n);
                    DecodingPacked("gemv_multi_f32", isa, memory, (Per(n, GcnKernels.GemvNnColumns), 1, 1), 3,
                        args => GcnKernels.PackGemvMulti(args, a, (uint)m, (uint)k, [new GcnKernels.FloatProduct(b, add, c, (uint)n)]));
                    StoredSame(kept, memory.Read<float>(c, m * n), $"{type.Name} {m}x{n}x{k} with a bias ({isa})");
                }
            }
        }
    }

    // One stored product against the float32 kernel's over the expanded weights.
    private static void StoredProductCase(StoredInterpreter host, GcnStoredKernels kernels, in GcnStoredMatrix matrix, float[] w, float[] x, int m, bool sliced, string what)
    {
        int n = matrix.Rows, k = matrix.Values;
        ulong at = host.Memory.Map<float>("x", x), y = host.Memory.Map("y", 4 * m * n);
        Check(kernels.Product(at, matrix, y, m, sliced), $"{what} ({host.Isa}): no product of {m} rows");
        StoredSame(host.Memory.Read<float>(y, m * n), FloatProductOf(host.Isa, x, w, m, n, k, sliced), $"{what} {m}x{n}x{k}{(sliced ? ", sliced" : "")} ({host.Isa})");
        host.Memory.Unmap(at);
        host.Memory.Unmap(y);
    }

    internal static void GcnStoredTransposed(Device device)
    {
        _ = device;
        var random = new Random(63);
        foreach (var type in StoredTypes)
        {
            int k = StoredRow(type, 70), n = 37;
            var (bytes, values) = StoredBlocks(type, n * k, random);
            float[] w = StoredTransposed(values, n, k);
            foreach (var isa in StoredIsas)
            {
                foreach (int m in (int[])[1, 65])
                {
                    var host = new StoredInterpreter(isa);
                    var kernels = new GcnStoredKernels(host, new());
                    float[] g = RowsRandom(random, m * n, 1f), old = RowsRandom(random, m * k, 1f);
                    ulong dx = host.Memory.Map<float>("dx", old);
                    Check(kernels.ProductTransposed(host.Memory.Map<float>("g", g), new(type, StoredMap(host, type, bytes), 0, 0, n, k, default), dx, m), $"{type} ({isa}): no gradient");
                    StoredSame(host.Memory.Read<float>(dx, m * k), FloatProductOf(isa, g, w, m, k, n, false, old), $"{type.Name} transposed {m}x{k}x{n} ({isa})");
                }
            }
        }
    }

    internal static void GcnStoredExperts(Device device)
    {
        _ = device;
        var random = new Random(64);
        const int Outputs = 70, Experts = 35;                                     // more than one launch's
        int[] rowsOf = [.. Enumerable.Range(0, Experts).Select(e => e switch { 0 => 3, 1 => 0, 2 => 70, 3 => 17, 34 => 1, _ => e % 9 == 0 ? 2 : 0 })];
        int[] offsets = [0, .. rowsOf.Select((_, e) => rowsOf.Take(e + 1).Sum())];
        int rows = offsets[^1];
        foreach (var type in (ElementType[])[ElementType.Int8, ElementTypes.All.First(t => t.IsBlock && t.Decoder is not null), StoredMadeUp[0], StoredMadeUp[3]])
        {
            int k = StoredRow(type, 40);
            float[] x = RowsRandom(random, rows * k, 1f);
            var weights = Enumerable.Range(0, Experts).Select(_ => StoredBlocks(type, Outputs * k, random)).ToArray();
            var biases = weights.Select(_ => RowsRandom(random, Outputs, 1f)).ToArray();
            foreach (var isa in StoredIsas)
            {
                var memory = new GcnMemory();
                ulong fx = memory.Map<float>("x", x), fo = memory.Map<int>("offsets", offsets), fy = memory.Map("y", 4 * rows * Outputs);
                for (int first = 0; first < Experts; first += GcnKernels.ExpertsPerLaunch)
                {
                    int count = Math.Min(GcnKernels.ExpertsPerLaunch, Experts - first);
                    var values = new ulong[7 + 2 * GcnKernels.ExpertsPerLaunch];
                    (values[0], values[1], values[2], values[3], values[4], values[5], values[6]) = (fx, fo, fy, (ulong)first, (ulong)count, (ulong)k, (ulong)Outputs);
                    for (int j = 0; j < count; j++)
                    {
                        values[7 + 2 * j] = memory.Map<float>("weight", StoredTransposed(weights[first + j].Values, Outputs, k));
                        values[8 + 2 * j] = (first + j) % 3 == 0 ? 0UL : memory.Map<float>("bias", biases[first + j]);
                    }

                    RoutingDispatch("expert_matmul_f32", isa, memory, Per(rows * Outputs, 256), 5, values);
                }

                var host = new StoredInterpreter(isa);
                var kernels = new GcnStoredKernels(host, new());
                ulong y = host.Memory.Map("y", 4 * rows * Outputs);
                var experts = weights.Select((w, e) => (StoredMap(host, type, w.Bytes), 0UL, 0UL, e % 3 == 0 ? 0UL : host.Memory.Map<float>("bias", biases[e]))).ToArray();
                Check(kernels.Experts(host.Memory.Map<float>("x", x), host.Memory.Map<int>("offsets", offsets), new(type, 0, 0, 0, Outputs, k, default), experts, y, rows), $"{type} ({isa}): no experts");
                StoredSame(host.Memory.Read<float>(y, rows * Outputs), memory.Read<float>(fy, rows * Outputs), $"{type.Name} experts, {rows} rows of {k} into {Outputs} ({isa})");

                // The same experts in runs, as when not all are stored alike: each run told its place among them all.
                ulong parts = host.Memory.Map("parts", 4 * rows * Outputs), fx2 = host.Memory.Map<float>("x2", x), fo2 = host.Memory.Map<int>("offsets2", offsets);
                foreach (var (from, to) in ((int, int)[])[(0, 2), (2, 3), (3, 20), (20, Experts)])
                {
                    Check(kernels.Experts(fx2, fo2, new(type, 0, 0, 0, Outputs, k, default), experts.AsSpan(from, to - from), parts, rows, from, Experts), $"{type} ({isa}): no experts {from} to {to}");
                }

                Check(host.Memory.Read<float>(parts, rows * Outputs).AsSpan().SequenceEqual(host.Memory.Read<float>(y, rows * Outputs)), $"{type.Name} experts in runs differ from all at once ({isa})");
            }
        }
    }

    // ---- A cache -----------------------------------------------------------------------------------------------------

    // A byte a value under one of two scales, the one whose squared error is less: both sets of codes are held until it is
    // known, which for 128 values passes a device's registers, and for 256 a wave's part of local memory as well.
    private static ElementType StoredBetter(int values) => new()
    {
        Name = $"made_up_better_{values}", Summary = "a byte a value under the better of two scales", BlockSize = values, BlockBits = 8 * (values + 4), IsFloat = true, IsSigned = true,
        Decoder = BlockProgram.Create(values, values + 4, (b, i) => b.Byte(i + 4).SignExtend(8).ToFloat() * b.Single(0)),
        Encoder = BlockProgram.CreateEncoder(values, values + 4, b =>
        {
            var (fine, less) = Under(0.03f);
            var (coarse, more) = Under(0.05f);
            var second = more < less;
            var words = new BlockValue[values / 4 + 1];
            words[0] = b.Select(second, b.Float(0.05f), b.Float(0.03f)).AsInt();
            for (int w = 1; w < words.Length; w++)
            {
                words[w] = b.Int(0);
                for (int i = 0; i < 4; i++)
                {
                    int at = 4 * (w - 1) + i;
                    words[w] |= (b.Select(second, coarse[at], fine[at]) & 255) << (8 * i);
                }
            }

            return words;

            (BlockValue[] Codes, BlockValue Error) Under(float scale)
            {
                var error = b.Float(0f);
                var codes = new BlockValue[values];
                for (int i = 0; i < values; i++)
                {
                    codes[i] = b.Min(b.Max((b.Value(i) * (1f / scale)).Round(), b.Int(-127)), b.Int(127));
                    var off = codes[i].ToFloat() * scale - b.Value(i);
                    error += off * off;
                }

                return (codes, error);
            }
        }),
    };

    // A block longer than an instruction's constant reaches: the address moves on as its words are written.
    private static ElementType StoredLongest() => new()
    {
        Name = "made_up_long", Summary = "600 float32 values, each turned over", BlockSize = 600, BlockBits = 600 * 32, IsFloat = true, IsSigned = true,
        Decoder = BlockProgram.Create(600, 2400, (b, i) => (b.UInt32(i << 2) ^ -1).AsFloat()),
        Encoder = BlockProgram.CreateEncoder(600, 2400, b => [.. Enumerable.Range(0, 600).Select(i => b.Value(i).AsInt() ^ -1)]),
    };

    internal static void GcnStoredCache(Device device)
    {
        _ = device;
        var random = new Random(65);
        foreach (var type in (ElementType[])[.. StoredTypes.Where(t => t.Encoder is not null), StoredLongest(), StoredGrids(16), StoredGrids(64), StoredBetter(128), StoredBetter(256)])
        {
            foreach (int dim in (int[])[StoredRow(type, 16), StoredRow(type, 16) + 1, 5])
            {
                StoredCacheCase(type, dim, random, StoredIsas, new(), refused: false);
            }
        }
    }

    // The encoders of random passes written as loops.
    private const int StoredRandomEncoders = 48;

    internal static void GcnStoredCacheForms(Device device)
    {
        _ = device;
        var random = new Random(68);
        // Beside the first ones: straight code beside a loop whose results there are of another kind or operation, or as far apart
        // as another loop's; and one whose loops take more registers than there are, which is written straight.
        const int PastRegisters = 469;
        foreach (int seed in (int[])[.. Enumerable.Range(0, StoredRandomEncoders), 113, 176, 180, 209, 232, 358, 389, 3057, PastRegisters])
        {
            var type = StoredRandomPasses(seed);
            StoredCacheCase(type, 2 * type.BlockSize + seed % 2, random, [StoredIsas[seed % StoredIsas.Length]], new() { Straight = 0 }, refused: seed == PastRegisters);
        }

        ElementType[] better = [StoredBetter(128), StoredBetter(256)];
        foreach (var type in (ElementType[])[.. ElementTypes.All.Where(t => t.Encoder is { JoinedBlocks: 1 }), StoredScaled(), StoredGrids(16), StoredGrids(64), .. better])
        {
            int row = StoredRow(type, 16);
            bool many = type.Encoder!.Instructions.Length > 4096;
            foreach (int dim in (int[])[row, row + 1])
            {
                // Straight, whatever its length: a long one's values pass the registers, those of 256 a wave's part of local memory as well.
                if (!many || better.Contains(type))
                {
                    StoredCacheCase(type, dim, random, StoredIsas[..1], new() { Straight = int.MaxValue }, refused: better.Contains(type));
                }

                StoredCacheCase(type, dim, random, StoredIsas[2..3], new() { Straight = 0 }, refused: false);
                if (type.Encoder.BlockBytes % 4 != 0)
                {
                    StoredCacheCase(type, dim, random, StoredIsas[..1], new() { Unaligned = false }, refused: false);
                }
            }
        }
    }

    internal static void GcnStoredCacheEfforts(Device device)
    {
        _ = device;
        const int Heads = 2, Capacity = 3, Steps = 2, Position = 1;
        var random = new Random(69);
        var cpu = CpuBackend.Instance;
        int usual = BlockWriters.StepEffort;
        var seen = new List<string>();
        int told = 0;
        try
        {
            foreach (var type in ElementTypes.All.Where(t => t.Decoder is not null))
            {
                (BlockWriters.StepEffort, var programs) = (1, new BlockProgram?[2]);
                programs[1] = type.Encoder;
                BlockWriters.StepEffort = 0;
                programs[0] = type.Encoder;
                if (programs is not [{ } guess, { } search] || guess.Signature == search.Signature)
                {
                    continue;
                }

                seen.Add($"{type.Name} ({guess.Instructions.Length} and {search.Instructions.Length} steps)");
                int dim = StoredRow(type, 16), words = type.RowWords(dim);
                float[] source = RowsRandom(random, Heads * Steps * dim, 2f), before = new float[Heads * Capacity * words];
                random.NextBytes(MemoryMarshal.AsBytes(before.AsSpan()));
                var host = new StoredInterpreter(StoredIsas[0]);
                var kernels = new GcnStoredKernels(host, new());
                var written = new List<uint[]>();
                foreach (int effort in (int[])[0, 1, 0])
                {
                    BlockWriters.StepEffort = effort;
                    uint[] wanted = MemoryMarshal.Cast<float, uint>(RowsOnCpu([source, before, [Position]], (_, s) => cpu.KeyValueWriteStored(s[0], s[1], s[2], Heads, Steps, Capacity, dim, type))[1].AsSpan()).ToArray();
                    ulong cache = host.Memory.Map<float>("cache", before);
                    Check(kernels.Write(type, host.Memory.Map<float>("source", source), cache, host.Memory.Map<float>("position", [Position]), Heads, Steps, Capacity, dim), $"{type.Name} at effort {effort}: not written");
                    uint[] given = host.Memory.Read<uint>(cache, before.Length);
                    int same = given.AsSpan().CommonPrefixLength(wanted);
                    Check(same == given.Length, $"{type.Name} at effort {effort}: word {same} (row {same / words}, word {same % words} of {words}) is not the CPU's");
                    written.Add(given);
                }

                Check(written[0].AsSpan().SequenceEqual(written[2]), $"{type.Name}: the first effort writes other bytes when it is set again");
                told += written[0].AsSpan().SequenceEqual(written[1]) ? 0 : 1;      // both may choose the same codes for these rows
            }
        }
        finally
        {
            BlockWriters.StepEffort = usual;
        }

        Check(told > 0 && 2 * told >= seen.Count, $"the efforts' bytes differ for {told} types of {seen.Count} with a program at each: too few to tell the programs apart");
        Console.WriteLine($"    {string.Join(", ", seen)}");
    }

    // Rows written into a cache whose every word holds something else, beside the CPU's; `refused`: whether a kernel tried before
    // the one that ran took more registers than there are.
    private static void StoredCacheCase(ElementType type, int dim, Random random, GcnIsaVersion[] isas, GcnStoredSettings settings, bool refused)
    {
        const int Heads = 3, Capacity = 7, Steps = 3, Position = 2;
        var cpu = CpuBackend.Instance;
        int words = type.RowWords(dim);
        float[] source = RowsRandom(random, Heads * Steps * dim, 2f), before = new float[Heads * Capacity * words];
        source.AsSpan(0, dim).Clear();                                            // a row of zeros
        random.NextBytes(MemoryMarshal.AsBytes(before.AsSpan()));
        float[][] expected = RowsOnCpu([source, before, [Position]], (_, s) => cpu.KeyValueWriteStored(s[0], s[1], s[2], Heads, Steps, Capacity, dim, type));
        foreach (var isa in isas)
        {
            var host = new StoredInterpreter(isa, alignedOnly: !settings.Unaligned);
            var kernels = new GcnStoredKernels(host, settings);
            ulong cache = host.Memory.Map<float>("cache", before), y = host.Memory.Map("y", 4 * Heads * Capacity * dim);
            string what = $"{type.Name} cache, heads of {dim} ({isa}{(settings.Straight is { } most ? $", {most} steps straight" : "")}{(settings.Unaligned ? "" : ", aligned")})";
            Check(kernels.Write(type, host.Memory.Map<float>("source", source), cache, host.Memory.Map<float>("position", [Position]), Heads, Steps, Capacity, dim), $"{what}: not written ({string.Join(", ", host.Loads)})");
            Check(host.Loads.Any(l => l.Exhausted != default) == refused, $"{what}: {(refused ? "nothing" : "a kernel")} was refused before one fitted: {string.Join(", ", host.Loads)}");
            uint[] given = host.Memory.Read<uint>(cache, before.Length), wanted = MemoryMarshal.Cast<float, uint>(expected[1].AsSpan()).ToArray();
            int wrong = given.AsSpan().CommonPrefixLength(wanted);
            Check(wrong == given.Length, $"{what}: word {wrong} (row {wrong / words}, word {wrong % words} of {words}) is 0x{given[Math.Min(wrong, given.Length - 1)]:X8}, not 0x{wanted[Math.Min(wrong, given.Length - 1)]:X8}");
            Check(kernels.ExpandRows(type, cache, y, Heads * Capacity, dim), $"{what}: not expanded");
            float[] rows = RowsOnCpu([expected[1], new float[Heads * Capacity * dim]], (_, s) => cpu.KeyValueExpandStored(s[0], s[1], Heads * Capacity, dim, type))[1];
            StoredSame(host.Memory.Read<float>(y, rows.Length), rows, what);
        }
    }

    internal static void GcnStoredAttention(Device device)
    {
        _ = device;
        const int Heads = 2;
        const float Scale = 0.21f;
        var random = new Random(66);
        (int Rows, int Steps, int Capacity, int Position, int Dim, int Window, float Softcap, int Chunk)[] cases =
        [
            (1, 1, 5, 4, 37, 0, 0f, 0),
            (4, 2, 300, 295, 32, 0, 0f, 256),                                     // two splits merged
            (9, 9, 60, 20, 30, 7, 3f, 0),                                         // a window and a soft-cap
        ];
        foreach (var type in StoredTypes)
        {
            foreach (var (rph, steps, capacity, position, dim, window, softcap, chunk) in cases)
            {
                int rows = Heads * rph, words = type.RowWords(dim), padded = type.RowValues(dim);
                float[] q = RowsRandom(random, rows * dim, 2f);
                var (keyBytes, keys) = Cache();
                var (valueBytes, values) = Cache();
                var (splits, size) = TestSplits(capacity, chunk);
                foreach (var isa in StoredIsas)
                {
                    string what = $"{type.Name} attention, {Heads} heads x {rph} rows, cache {capacity} at {position}, head {dim}, window {window}, cap {softcap} ({isa})";
                    var host = new StoredInterpreter(isa);
                    var kernels = new GcnStoredKernels(host, new());
                    var memory = host.Memory;
                    ulong at = memory.Map<float>("position", [position]), query = memory.Map<float>("q", q);
                    ulong sk = memory.Map<byte>("keys", keyBytes), sv = memory.Map<byte>("values", valueBytes);
                    ulong fk = memory.Map<float>("float keys", keys), fv = memory.Map<float>("float values", values);
                    float[] Run(Action<ulong, ulong> launch)
                    {
                        ulong y = memory.Map("y", 4 * rows * dim), part = splits > 1 ? memory.Map("part", 4 * rows * splits * (dim + 2)) : 0;
                        launch(y, part);
                        if (part != 0)
                        {
                            AttentionDispatch("attention_merge_f32", isa, memory, (rows, 1), 2, part, y, 0UL, (ulong)splits, (ulong)dim, 1UL, (ulong)rows, 0UL, 0UL, (ulong)dim, (ulong)rows);
                        }

                        return memory.Read<float>(y, rows * dim);
                    }

                    float[] decoded = Run((y, part) => AttentionDispatch("attention_decode_f32", isa, memory, (rows, splits), 2, query, fk, fv, at, y, 0UL, part, 0UL,
                        (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim, Bits(Scale), (ulong)window, Bits(softcap), (ulong)size, (ulong)splits, (ulong)rows));
                    var one = kernels.AttentionKernel(type, dim, 1);
                    Check(one is not null, $"{what}: no kernel");
                    float[] stored = Run((y, part) => host.Launch(one!.Kernel, rows, splits, [query, sk, sv, at, y, 0, part, 0, one.Tables, one.MoreTables,
                        (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim, Bits(Scale), (ulong)words, (ulong)window, Bits(softcap), (ulong)size, (ulong)splits, (ulong)rows], what, 0));
                    StoredSame(stored, decoded, what);
                    if (splits > 1 || rph == 1)
                    {
                        continue;
                    }

                    foreach (int perBlock in GcnKernels.AttentionTiledRows)
                    {
                        int blocksPerHead = Per(rph, perBlock), blocks = Heads * blocksPerHead;
                        float[] tiled = Run((y, _) => AttentionDispatch(GcnKernels.AttentionTiledKernel(perBlock), isa, memory, (blocks, 1), 2, query, fk, fv, at, y, 0UL,
                            (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim, Bits(Scale), (ulong)window, Bits(softcap), (ulong)blocksPerHead, (ulong)blocks));
                        var tile = kernels.AttentionKernel(type, dim, perBlock);
                        Check(tile is not null, $"{what}: no tiled kernel of {perBlock} rows");
                        StoredSame(Run((y, _) => host.Launch(tile!.Kernel, blocks, 1, [query, sk, sv, at, y, 0, tile.Tables, tile.MoreTables,
                            (ulong)rph, (ulong)steps, (ulong)capacity, (ulong)dim, Bits(Scale), (ulong)words, (ulong)window, Bits(softcap), (ulong)blocksPerHead, (ulong)blocks], what, 0)),
                            tiled, $"{what}, {perBlock} rows a block");
                    }
                }

                // Heads · capacity rows of whole words, their values past the head whatever the blocks hold.
                (byte[] Bytes, float[] Values) Cache()
                {
                    var bytes = new byte[4 * words * Heads * capacity];
                    var floats = new float[Heads * capacity * dim];
                    for (int r = 0; r < Heads * capacity; r++)
                    {
                        var (row, decodedRow) = StoredBlocks(type, padded, random);
                        for (int i = 0; i < decodedRow.Length; i++)
                        {
                            if (MathF.Abs(decodedRow[i]) > 100f)                  // scores past the exponential's range: a row of zeros
                            {
                                Array.Clear(row);
                                type.Decode(row, decodedRow);
                                break;
                            }
                        }

                        row.CopyTo(bytes, 4 * words * r);
                        decodedRow.AsSpan(0, dim).CopyTo(floats.AsSpan(r * dim));
                    }

                    return (bytes, floats);
                }
            }
        }
    }

    // ---- The planner -------------------------------------------------------------------------------------------------

    // A value of `held` words that are all held at once.
    private static ElementType StoredWide(int held) => new()
    {
        Name = $"made_up_wide_{held}", Summary = "a value of many parts held together", BlockSize = 1, BlockBits = 32 * held, IsFloat = true, IsSigned = true,
        Decoder = BlockProgram.Create(1, 4 * held, (b, _) =>
        {
            var parts = Enumerable.Range(0, held).Select(i => b.UInt32(4 * i)).ToArray();
            var sum = b.Int(0);
            for (int i = 0; i < held; i++)
            {
                sum = (sum ^ parts[i]) * 5;
            }

            for (int i = held - 1; i >= 0; i--)
            {
                sum = (sum << 1) + parts[i];                                  // every part again, the last first: all are held
            }

            return (sum >> 8).ToFloat();
        }),
    };

    internal static void GcnStoredLaterStart(Device device)
    {
        _ = device;
        var isa = StoredIsas[0];
        ElementType[] types =
        [
            StoredMadeUp.First(t => t.Name == "made_up_5bit"), StoredMadeUp.First(t => t.LaneDecoder is not null),                 // tables; a lane decoder
            ElementTypes.All.First(t => t.Decoder is { BlockValues: >= 256 }), ElementTypes.All.First(t => t.Encoder is { BlockValues: >= 16 and <= 96 }),
            StoredWide(60),                                                                                                          // a decoder refused with more values at a time
            StoredBetter(256),                                                                                                       // an encoder in loops, or straight one refused twice before it fits
        ];

        // Every choice made and everything written by a start of its own.
        (List<string> Choices, List<byte[]> Results) Start(StoredInterpreter host, GcnStoredSettings settings)
        {
            var random = new Random(71);
            var kernels = new GcnStoredKernels(host, settings);
            var (choices, results) = (new List<string>(), new List<byte[]>());
            foreach (var type in types)
            {
                const int N = 3;
                int k = StoredRow(type, 64);
                var matrix = new GcnStoredMatrix(type, StoredMap(host, type, StoredBlocks(type, N * k, random).Bytes), 0, 0, N, k, default);
                choices.Add($"{type}: supported {kernels.Supports(type)}");
                foreach (int m in (int[])[1, 8, 40])
                {
                    var (candidates, usual) = kernels.ProductLanes(matrix, m, false);
                    choices.Add($"{type}, {m} rows: {usual} of {string.Join(' ', candidates)}");
                    ulong x = host.Memory.Map<float>("x", RowsRandom(random, m * k, 1f)), y = host.Memory.Map("y", 4 * m * N);
                    foreach (int choice in m == 1 ? [0, .. candidates] : (int[])[0])
                    {
                        Check(kernels.Product(x, matrix, y, m, false, choice), $"{type}, {m} rows, {choice}: no product");
                        results.Add(host.Memory.Read<byte>(y, 4 * m * N));
                    }
                }

                if (type.Encoder is not null)
                {
                    int bytes = 4 * type.RowWords(k);
                    ulong cache = host.Memory.Map("cache", bytes);
                    Check(kernels.Write(type, host.Memory.Map<float>("source", RowsRandom(random, k, 1f)), cache, host.Memory.Map<float>("position", [0f]), 1, 1, 1, k), $"{type}: not written");
                    results.Add(host.Memory.Read<byte>(cache, bytes));
                }
            }

            return (choices, results);
        }

        void Same((List<string> Choices, List<byte[]> Results) first, (List<string> Choices, List<byte[]> Results) then, string what)
        {
            Check(first.Choices.SequenceEqual(then.Choices), $"{what}: other choices:\n{string.Join('\n', then.Choices)}\nnot\n{string.Join('\n', first.Choices)}");
            Check(first.Results.Zip(then.Results).All(r => r.First.AsSpan().SequenceEqual(r.Second)), $"{what}: other results");
        }

        var kept = new StoredKept();
        var one = new StoredInterpreter(isa, kept: kept);
        var made = Start(one, new());
        Check(one.Loads.Any(l => l.Exhausted != default) && one.Fitted > 0, "nothing was refused: the start shows less than it should");

        var two = new StoredInterpreter(isa, kept: kept);
        Same(made, Start(two, new()), "a later start");
        Check(two.Loads.Count == 0 && two.Fitted == 0, $"a later start assembled {two.Fitted} to tell and wrote {string.Join(", ", two.Loads)}");

        // Its code objects gone: written again, what was refused not.
        kept.Kernels.Clear();
        var three = new StoredInterpreter(isa, kept: kept);
        Same(made, Start(three, new()), "the kernels gone");
        Check(three.Loads.Count == one.Loads.Count(l => l.Exhausted == default) && three.Loads.All(l => l.Exhausted == default) && three.Fitted == 0,
            $"the kernels gone: {string.Join(", ", three.Loads)}");

        // Other settings ask other questions, and keep their answers beside the first's.
        var set = new GcnStoredSettings { Lanes = 4, Straight = int.MaxValue };
        var four = new StoredInterpreter(isa, kept: kept);
        Same(Start(new(isa), set), Start(four, set), "other settings");
        Check(four.Loads.Count(l => l.Name == "stored_kv_write" && l.Exhausted != default) >= 2, $"an encoder of 256 values fits straight: {string.Join(", ", four.Loads)}");
        var five = new StoredInterpreter(isa, kept: kept);
        Same(Start(new(isa), set), Start(five, set), "other settings, a later start");
        Check(five.Loads.Count == 0 && five.Fitted == 0, $"a later start with other settings assembled {five.Fitted} to tell and wrote {string.Join(", ", five.Loads)}");

        // Answers that say nothing, or a step no program has: worked out as if there were none.
        foreach (string answer in (string[])["", "x y", "3 0", "64 9", "1073741824 0", "refused", "99999999999 1"])
        {
            var spoiled = new StoredKept();
            foreach (string key in kept.Answers.Keys)
            {
                spoiled.Answers[key] = answer;
            }

            Same(made, Start(new(isa, kept: spoiled), new()), $"the answers all '{answer}'");
        }
    }

    internal static void GcnStoredPlans(Device device)
    {
        _ = device;
        var random = new Random(67);
        var isa = StoredIsas[0];
        var type = StoredMadeUp.First(t => t.Name == "made_up_5bit");
        var twin = new ElementType
        {
            Name = "made_up_twin", Summary = type.Summary, BlockSize = type.BlockSize, BlockBits = type.BlockBits, IsFloat = true, IsSigned = true, Decoder = type.Decoder,
        };
        int k = StoredRow(type, 64), n = 5;
        var (bytes, values) = StoredBlocks(type, n * k, random);
        var host = new StoredInterpreter(isa);
        var kernels = new GcnStoredKernels(host, new());
        ulong weight = StoredMap(host, type, bytes), y = host.Memory.Map("y", 4 * 3 * n), x = host.Memory.Map<float>("x", RowsRandom(random, 3 * k, 1f));
        foreach (var each in (ElementType[])[type, twin, type])
        {
            Check(kernels.Product(x, new(each, weight, 0, 0, n, k, default), y, 1, false), $"{each}: no product");
        }

        Check(kernels.KernelCount == 1 && host.Tables == 1, $"{kernels.KernelCount} kernels and {host.Tables} tables for one program of two names");
        Check(kernels.Product(x, new(type, weight, 0, 0, n, k, default), y, 3, false) && kernels.KernelCount == 2 && host.Tables == 1, "another number of rows is another kernel over the same tables");

        // A type's own lane decoder runs where a row is whole blocks of it, and the plain one widened where it is not: 72 and 36
        // values of blocks of 24 and of 12, which a row of 72 first must not decide for the other.
        var own = StoredMadeUp.First(t => t.LaneDecoder is not null);
        var lanesHost = new StoredInterpreter(isa);
        var lanesKernels = new GcnStoredKernels(lanesHost, new());
        foreach (var (values4, made) in ((int, int)[])[(72, 1), (36, 2), (72, 2)])
        {
            var (ownBytes, ownValues) = StoredBlocks(own, 3 * values4, random);
            float[] ox = RowsRandom(random, values4, 1f);
            var ownMatrix = new GcnStoredMatrix(own, StoredMap(lanesHost, own, ownBytes), 0, 0, 3, values4, default);
            ulong oy = lanesHost.Memory.Map("y", 4 * 3);
            int picked = GcnStoredKernels.LanesOf(lanesKernels.ProductLanes(ownMatrix, 1, false).Default);
            Check(picked > 1, $"rows of {values4}: {picked} values at a time");
            Check(lanesKernels.Product(lanesHost.Memory.Map<float>("x", ox), ownMatrix, oy, 1, false), $"rows of {values4}: no product");
            Check(lanesKernels.KernelCount == made, $"rows of {values4}: {lanesKernels.KernelCount} kernels, not {made} (one for its lane decoder, one for its decoder widened)");
            StoredSame(lanesHost.Memory.Read<float>(oy, 3), FloatProductOf(isa, ox, StoredTransposed(ownValues, 3, values4), 1, 3, values4, false), $"{own.Name}, rows of {values4}");
        }

        // Eight rows' inputs share the scalar registers: the first kernel tried fits.
        var eight = new StoredInterpreter(isa);
        var wideRow = ElementTypes.All.First(t => t.Decoder is { BlockValues: >= 64 });
        int wk = StoredRow(wideRow, 64);
        ulong ey = eight.Memory.Map("y", 4 * 8 * n);
        Check(new GcnStoredKernels(eight, new()).Product(eight.Memory.Map<float>("x", RowsRandom(random, 8 * wk, 1f)),
                  new(wideRow, StoredMap(eight, wideRow, StoredBlocks(wideRow, n * wk, random).Bytes), 0, 0, n, wk, default), ey, 8, false) && eight.Loads.Count == 1,
            $"{wideRow}, 8 rows: {string.Join(", ", eight.Loads)}");

        // The settings: the lanes, the depth and the rows.
        foreach (int lanes in (int[])[1, 8, 1000])
        {
            var set = new GcnStoredKernels(new StoredInterpreter(isa), new() { Lanes = lanes });
            var (candidates, usual) = set.ProductLanes(new(type, weight, 0, 0, n, k, default), 1, false);
            Check(candidates.Length == 1 && GcnStoredKernels.LanesOf(usual) is var picked && picked <= lanes && (lanes > 64 || picked == lanes), $"{lanes} lanes asked: {usual}");
        }

        var tiles = new StoredInterpreter(isa);
        var tiled = new GcnStoredKernels(tiles, new() { FewRows = 0, Depth = 16 });
        ulong ty = tiles.Memory.Map("y", 4 * n), tw = StoredMap(tiles, type, bytes);
        float[] one = RowsRandom(random, k, 1f);
        Check(tiled.Product(tiles.Memory.Map<float>("x", one), new(type, tw, 0, 0, n, k, default), ty, 1, false) && tiles.Loads is [{ Name: var name }] && name.Contains("tile", StringComparison.Ordinal),
            $"no few rows asked: {string.Join(", ", tiles.Loads)}");
        StoredSame(tiles.Memory.Read<float>(ty, n), FloatProductOf(isa, one, StoredTransposed(values, n, k), 1, n, k, false), "one row through tiles of 16");

        // A device with little local memory gets a tile that fits it.
        var small = new StoredInterpreter(isa, localMemory: GcnKernels.StoredTileLdsBytes(16));
        ulong sy = small.Memory.Map("y", 4 * 20 * n);
        Check(new GcnStoredKernels(small, new()).Product(small.Memory.Map<float>("x", RowsRandom(random, 20 * k, 1f)), new(type, StoredMap(small, type, bytes), 0, 0, n, k, default), sy, 20, false), "no tile fits");

        // Every registered and made-up type has a kernel for each operation, on each kind of card.
        foreach (var target in StoredIsas)
        {
            var asked = new GcnStoredKernels(new StoredInterpreter(target), new());
            string refused = string.Join(", ", StoredTypes.Concat([StoredBetter(256), StoredGrids(64)]).Where(t => !asked.Supports(t)));
            Check(refused.Length == 0, $"refused on {target}: {refused}");
        }

        // A program that takes many registers a value: as many lanes as fit, and refused when one does not.
        foreach (var (held, fits) in ((int, bool)[])[(60, true), (300, false)])
        {
            var wide = StoredWide(held);
            var kept = new StoredKept();
            var registers = new StoredInterpreter(isa, kept: kept);
            var planned = new GcnStoredKernels(registers, new() { Lanes = 8 });
            var (wideBytes, wideValues) = StoredBlocks(wide, 3 * 16, random, finite: false);
            float[] wx = RowsRandom(random, 16, 1e-6f);
            ulong wy = registers.Memory.Map("y", 4 * 3);
            bool made = planned.Product(registers.Memory.Map<float>("x", wx), new(wide, StoredMap(registers, wide, wideBytes), 0, 0, 3, 16, default), wy, 1, false);
            Check(made == fits, $"{held} registers a value: {(made ? "" : "no ")}kernel ({string.Join(", ", registers.Loads)})");
            Check(registers.Loads.Any(l => l.Exhausted == 'v'), $"{held} registers a value at 8 lanes fit: {string.Join(", ", registers.Loads)}");
            int loads = registers.Loads.Count;
            Check(planned.Supports(wide) == fits && planned.Supports(wide) == fits && registers.Loads.Count == loads, $"{held} registers a value: supported is {!fits}, or a kernel was loaded to tell");

            // A later start knows both without assembling anything.
            var later = new StoredInterpreter(isa, kept: kept);
            var known = new GcnStoredKernels(later, new() { Lanes = 8 });
            Check(known.Supports(wide) == fits && known.Product(later.Memory.Map<float>("x", wx), new(wide, StoredMap(later, wide, wideBytes), 0, 0, 3, 16, default), later.Memory.Map("y", 4 * 3), 1, false) == fits
                  && later.Loads.Count == 0 && later.Fitted == 0, $"{held} registers a value, a later start: {later.Fitted} assembled to tell, {string.Join(", ", later.Loads)}");
            if (made)
            {
                StoredSame(registers.Memory.Read<float>(wy, 3), FloatProductOf(isa, wx, StoredTransposed(wideValues, 3, 16), 1, 3, 16, false), wide.Name);
            }
        }

        // A program longer than a branch reaches over, which holds few registers: refused as well, whoever asks.
        var endless = new ElementType
        {
            Name = "made_up_endless", Summary = "a value of 40,000 steps", BlockSize = 1, BlockBits = 32, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(1, 4, (b, _) =>
            {
                var value = b.UInt32(0);
                for (int i = 0; i < 20000; i++)
                {
                    value = (value ^ (i + 100)) * 5;
                }

                return (value >> 8).ToFloat();
            }),
        };
        var lengths = new StoredInterpreter(isa);
        var refusing = new GcnStoredKernels(lengths, new());
        ulong ly = lengths.Memory.Map("y", 4 * 3);
        Check(!refusing.Supports(endless) && !refusing.Product(lengths.Memory.Map<float>("x", RowsRandom(random, 16, 1f)), new(endless, StoredMap(lengths, endless, new byte[4 * 3 * 16]), 0, 0, 3, 16, default), ly, 1, false)
              && lengths.Loads.Count > 0 && lengths.Loads.All(l => l.Exhausted == 'c'), $"a program of 40,000 steps: {string.Join(", ", lengths.Loads)}");

        Check(HipBackend.StoredSettings(null, null, null, null, "2048") is { Straight: 2048 } && HipBackend.StoredSettings(null, null, null, null, "-1") is { Straight: null }, "the longest straight encoder's setting");
        var settings = HipBackend.StoredSettings("8", "32", "0", "off");
        Check(settings is { Lanes: 8, Depth: 32, FewRows: 0, Unaligned: false }, $"the settings read: {settings}");
        Check(HipBackend.StoredSettings(null, "deep", "-1", "1") is { Lanes: null, Depth: null, FewRows: null, Unaligned: true }, "settings that say nothing");
    }

    // ---- A load ------------------------------------------------------------------------------------------------------

    // Memory and copies like the minimum backend's, its capabilities a test's, and for a type the answer HIP gives.
    internal sealed class TypedBackend(BackendCapabilities capabilities, Func<ElementType, bool>? supports = null) : MinimalBackend
    {
        public override BackendCapabilities Capabilities { get; } = capabilities;

        public override string Kind => "typed";

        public override string Name => "typed (tests)";

        public override bool SupportsStoredType(ElementType type) => base.SupportsStoredType(type) && supports?.Invoke(type) != false;
    }

    private sealed class TypedProvider(Backend backend) : IDeviceProvider
    {
        public string Name => "typed";

        public string Summary => "a test device that takes the stored types HIP's planner has kernels for";

        public DeviceType Type => DeviceType.Other;

        public int Count => 1;

        public Backend Create(int ordinal) => backend;

        public bool IsStarted(int ordinal) => false;

        public bool Listed(int ordinal) => false;

        public string? Note(int ordinal) => "test backend: by name only";
    }

    internal static void GcnStoredRefusedAtLoad(Device device)
    {
        _ = device;

        // q8_0's values by a program that holds hundreds of integers together: every part joined twice, so that they cancel.
        var heavy = new ElementType
        {
            Name = "q8_0", Summary = "q8_0's blocks, decoded with more registers than a GPU has", BlockSize = 32, BlockBits = 8 * 34, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(32, 34, (b, i) =>
            {
                var code = b.SByte(i + 2);
                var parts = Enumerable.Range(1, 300).Select(p => (code + p) * (2 * p + 1)).ToArray();
                var none = b.Int(0);
                foreach (var part in parts.Concat(parts))
                {
                    none ^= part;
                }

                return (code + none).ToFloat() * b.Half(0);
            }),
        };
        var planner = new GcnStoredKernels(new StoredInterpreter(StoredIsas[1]), new());
        Check(!planner.Supports(heavy) && planner.Supports(ElementTypes.Get("q8_0")), "the heavy type fits the registers, or q8_0 does not");
        var backend = new TypedBackend(CpuBackend.Instance.Capabilities with { SpanAttentionHeadDim = 0, StoresAnyFormat = false, StoresDecodedFormats = true }, planner.Supports);
        string cache = Path.Combine(Path.GetTempPath(), "ns-refused-" + Guid.NewGuid().ToString("N"));
        DeviceProviders.Register(new TypedProvider(backend));
        try
        {
            var typed = Device.Get("typed");
            string folder = GgufModel.Prepare(TestData("gguf/tiny-qwen3-q8.gguf"), cache);
            (float Loss, StoredWeightsSummary? Weights, string[] Stored) Run(bool keep)
            {
                using var trace = Kernels.Trace(backend);
                using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = typed, KeepPacked = keep });
                int[] ids = [.. model.Tokenizer!.Encode("the answer is in the thin rain, and then another answer")];
                float loss = FineTuner.Evaluate(model, [new TrainingSequence(ids, [.. ids.Select(_ => true)])]);
                return (loss, model.KeptWeights, [.. trace.HostCallsByOperation.Keys.Where(o => o.Contains("Stored", StringComparison.Ordinal)).Order(StringComparer.Ordinal)]);
            }

            var expanded = Run(keep: false);
            ElementTypes.Register(heavy);
            (float Loss, StoredWeightsSummary? Weights, string[] Stored) refused;
            try
            {
                refused = Run(keep: true);
            }
            finally
            {
                ElementTypes.Unregister(heavy.Name);
            }

            Check(refused.Weights is { Kept: 0, Expanded: > 0, Why: { } why } && why.Contains("typed", StringComparison.Ordinal) && why.Contains("q8_0", StringComparison.Ordinal),
                $"refused: {refused.Weights}");
            Check(refused.Stored.Length == 0, $"stored operations through the host: {string.Join(", ", refused.Stored)}");
            Check(BitConverter.SingleToInt32Bits(refused.Loss) == BitConverter.SingleToInt32Bits(expanded.Loss), $"loss {refused.Loss} refused, {expanded.Loss} asked for as float32");

            // What the check is for: q8_0's own program is taken, and this device, which has no kernel for it, runs it on the host.
            var kept = Run(keep: true);
            Check(kept.Weights is { Kept: > 0, Expanded: 0 } && kept.Stored.Contains(nameof(Backend.StoredMatMul)), $"kept: {kept.Weights}, through the host: {string.Join(", ", kept.Stored)}");
        }
        finally
        {
            DeviceProviders.Unregister("typed");
            if (Directory.Exists(cache))
            {
                Directory.Delete(cache, true);
            }
        }
    }

    // The set as a device's load checks it: every kernel's layout read from the image's own metadata.
    internal static void HipKernelSetLayouts(Device device)
    {
        _ = device;
        foreach (var isa in StoredIsas)
        {
            var target = KernelTarget(isa);
            var codes = GcnKernels.All.Select(kernel =>
            {
                using var asm = new GcnAssembler(target, isa);
                return asm.AssembleKernel(kernel.Text);
            }).ToArray();
            string? reason = HipBackend.Layouts(GcnCodeObject.Write(target, isa, 5, codes), GcnKernels.All, out var layouts);
            Check(reason is null && layouts.Count == codes.Length, $"{isa}: {reason ?? $"{layouts.Count} of {codes.Length} kernels"}");
        }
    }
}
