// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Cli;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;

// Element types an app defines, in files: safetensors, GGUF and module files, saved, loaded back and kept as stored; scales
// laid out as an app says; models saved from what they keep, a piece at a time; and kernels chosen by the type.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] TypedFilesGroup =
    [
        ("typed files: safetensors holds a type an app registered once (3 values in 7 bytes): its matrices of whole blocks read back as the type rounds them, whole and by rows, the others float32; a copy through any piece size has the same bytes and needs no encoder; the type registered again with another block, or not at all, is refused naming it", d => { CpuOnly(d); TypedSafeTensors(); }),
        ("typed files: safetensors scales laid out as an app's convention says (one a column, the stored scale dividing), one a tensor, one a row and one a block with zero points read as (code - zero) · scale, are kept so, and a copy gives the same values bit for bit; int8 weights are saved with a scale per row", d => { CpuOnly(d); TypedScales(); }),
        ("typed files: one GgufTypes.Register, of programs alone, keeps a GGUF model's matrices as stored on every device that decodes formats, with the logits of the weights expanded; the model saved in the type copies its bytes, and loads again kept", TypedGguf),
        ("typed files: GGUF tensors read as float32 go through their type's element type in ranges on every thread: every library type gives ggml's own computation over the whole tensor bit for bit; an app's dequantizer over a library type is called once when it splits the work itself, on ranges when it says it does not, and its values are the ones read", d => { CpuOnly(d); GgufReadsByType(); }),
        ("typed files: a module file (.ikw) holds linear weights in any type, by their outputs: widened into the module's own tensors, or kept as stored; a module holding kept weights saves and loads them unchanged, scales and zero points too; a type with another block is refused naming both", TypedModuleFiles),
        ("typed files: a model kept as stored, and one whose weights were not read, save with an adapter (LoRA, DoRA) merged as the float32 model merges it, a piece at a time, themselves unchanged; in the type they are stored in every weight the adapter leaves alone keeps its bytes", d => { CpuOnly(d); KeptModelsSave(); }),
        ("typed files: saving, copying and loading a large matrix hold a few pieces of it, never a second copy", d => { CpuOnly(d); TypedPieces(); }),
        ("typed files: a tensor of any type read into the caller's memory, as stored or transposed, holds the values its arrays hold, from safetensors and GGUF, in any piece size; a layer built from a checkpoint on the CPU holds its weights once", d => { CpuOnly(d); ReadsInPlace(); }),
        ("typed files: idrak create --dtype writes a new model's matrices in a type an app registered, the values the float32 one rounds to and the rest unchanged, and the model runs; a type that is only read is refused before anything is written", d => { CpuOnly(d); CreatesTyped(); }),
        ("typed files: a checkpoint of any family converts with a type for each part: stacked experts, tables whose blocks run across rows, weights with scales; what no rule names is copied byte for byte, in any piece size", d => { CpuOnly(d); ConvertsByParts(); }),
        ("typed files: a model whose checkpoint stacks its experts and reads a table by rows is saved under the checkpoint's names and shapes again: every byte in the type it came in, stacks and matrices in a type asked for, the table as it was, and it loads", d => { CpuOnly(d); SavesStacks(); }),
        ("typed files: a stack of matrices held in a block type is written in every plain type as its values, never as the blocks it holds under that type's name", d => { CpuOnly(d); PlainStacks(); }),
        ("typed files: a kernel registered for a type (Kernels.RegisterFor) runs for the calls of that type alone, of a weight or of a key/value cache, the device's own for the others, and is what a load asks before it keeps such weights", d => { CpuOnly(d); KernelsForTypes(); }),
    ];

    private static void PlainStacks()
    {
        string folder = TempFolder(), parts = Path.Combine(folder, "parts.safetensors"), file = Path.Combine(folder, "stack.safetensors");
        const int Count = 3, Rows = 4, Columns = 64;
        try
        {
            var random = new Random(91);
            var type = ElementTypes.Get("q8_0");
            SafeTensorsWriter.Write(parts, [.. Enumerable.Range(0, Count).Select(i => ($"part.{i}", (int[])[Rows, Columns], RandomFloats(random, Rows * Columns)))], type);
            using IRawTensorStore reader = SafeTensorsReader.Open(parts);
            SavedTensor Stack() => SavedTensor.Joined("stack", [Count, Rows, Columns],
                [.. Enumerable.Range(0, Count).Select(i => (new TensorSlice($"part.{i}", [Rows, Columns], "stack", [Count, Rows, Columns], i * Rows, Rows, Rows), SavedTensor.From($"part.{i}", reader, $"part.{i}")))]);
            float[] values = [.. Enumerable.Range(0, Count).SelectMany(i => reader.Read($"part.{i}"))];
            foreach (var (plain, write) in new (string, Action)[]
                {
                    ("F32", () => SafeTensorsWriter.Write(file, [Stack()], SafeTensorType.F32)), ("BF16", () => SafeTensorsWriter.Write(file, [Stack()], SafeTensorType.BF16)),
                    ("float32", () => SafeTensorsWriter.Write(file, [Stack()], ElementType.Float32)), ("float16", () => SafeTensorsWriter.Write(file, [Stack()], ElementType.Float16)),
                    ("bfloat16", () => SafeTensorsWriter.Write(file, [Stack()], ElementType.BFloat16)),
                })
            {
                write();
                using IRawTensorStore written = SafeTensorsReader.Open(file);
                float[] read = written.Read("stack");
                Check(read.Length == values.Length && read.Zip(values).All(p => Math.Abs(p.First - p.Second) <= 0.004f * Math.Abs(p.Second) + 1e-7f), $"a stack held in {type.Name} written as {plain} reads as other values");
            }
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void SavesStacks()
    {
        string folder = TempFolder();
        try
        {
            foreach (string name in new[] { "tiny-qwen4", "tiny-qwen35-moe" })
            {
                string source = TestData($"plugins/qwen-hybrid/{name}"), plain = Path.Combine(folder, name), typed = plain + "-typed", again = plain + "-again";
                var type = ElementTypes.Get("q8_0");
                using (var model = PretrainedModel.Load(source, new PretrainedOptions { Device = Device.Cpu }))
                {
                    model.SaveHuggingFace(plain, SafeTensorType.BF16);
                    model.SaveHuggingFace(typed, type);
                }

                using IRawTensorStore before = SafeTensorsReader.Open(source), same = SafeTensorsReader.Open(plain), small = SafeTensorsReader.Open(typed);
                var unread = before.RawNames.Except(same.RawNames).ToList();
                Check(unread.All(n => n.Contains("visual", StringComparison.Ordinal) || n.StartsWith("mtp", StringComparison.Ordinal)) && !same.RawNames.Except(before.RawNames).Any()
                    && small.RawNames.Order().SequenceEqual(same.RawNames.Order()), $"{name}: not saved: {string.Join(", ", unread)}; not in the checkpoint: {string.Join(", ", same.RawNames.Except(before.RawNames))}");
                int stacks = 0, tables = 0;
                foreach (string tensor in same.RawNames)
                {
                    Check(before.RawOf(tensor).Shape.SequenceEqual(same.RawOf(tensor).Shape) && RawBytes(before, tensor).AsSpan().SequenceEqual(RawBytes(same, tensor)), $"{name}, {tensor}: not its bytes in the checkpoint");
                    bool stack = tensor.Contains(".experts.", StringComparison.Ordinal), table = tensor.Contains("ngram_embedding", StringComparison.Ordinal);
                    (stacks, tables) = (stacks + (stack ? 1 : 0), tables + (table ? 1 : 0));
                    Check((table ? ElementType.BFloat16 : stack ? type : small.RawOf(tensor).Type.Type) == small.RawOf(tensor).Type.Type && small.RawOf(tensor).Shape.SequenceEqual(before.RawOf(tensor).Shape),
                        $"{name}, {tensor}: saved in {small.RawOf(tensor).Type.Type}");
                    if (stack)
                    {
                        Check(SameFloats(Rounded(type, ((ITensorStore)before).Read(tensor)), ((ITensorStore)small).Read(tensor), out _), $"{name}, {tensor}: not the values rounded to {type.Name}");
                    }
                }

                Check(stacks > 4 && (tables > 0) == (name == "tiny-qwen4"), $"{name}: {stacks} stacks, {tables} tables");
                using (var packed = PretrainedModel.Load(typed, new PretrainedOptions { Device = Device.Cpu }))
                {
                    packed.SaveHuggingFace(again, type);
                }

                using IRawTensorStore twice = SafeTensorsReader.Open(again);
                foreach (string tensor in small.RawNames.Where(n => !RawBytes(small, n).AsSpan().SequenceEqual(RawBytes(twice, n))))
                {
                    // Only a matrix its part holds as float32 is written anew: its values rounded once more, half a step off at most.
                    float[] once = ((ITensorStore)small).Read(tensor), more = ((ITensorStore)twice).Read(tensor);
                    float apart = once.Zip(more, (a, b) => MathF.Abs(a - b)).Max(), step = once.Max(MathF.Abs) / 127f;
                    Check(!tensor.Contains(".experts.", StringComparison.Ordinal) && apart <= 0.51f * step,
                        $"{name}, {tensor}: a packed model saved in its own type is {apart} off, a step is {step}");
                }
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static byte[] RawBytes(IRawTensorStore store, string name)
    {
        var (type, shape) = store.RawOf(name);
        var bytes = new byte[type.Type.ByteCount(shape.Aggregate(1L, (a, b) => a * b))];
        store.ReadRaw(name, 0, bytes);
        return bytes;
    }

    // A checkpoint of no known family: stacked experts, a table of rows shorter than a block, weights with a scale, a norm and a buffer.
    private static void ConvertsByParts()
    {
        var random = new Random(61);
        string folder = TempFolder(), small = Path.Combine(folder, "small"), again = Path.Combine(folder, "again"), source = Path.Combine(folder, "source");
        var app = new ElementType
        {
            Name = "made_up_parts", Summary = "64 values of four levels and a half scale", BlockSize = 64, BlockBits = 18 * 8, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(64, 18, (b, i) => ((((b.Byte((i >> 2) + 2) >> ((i & 3) << 1)) & 3) << 1) - 3).ToFloat() * b.Half(0)),
        };
        ElementTypes.Register(app);
        try
        {
            Directory.CreateDirectory(source);
            byte[] BFloat16Of(int count)
            {
                var bytes = new byte[count * 2];
                ElementType.BFloat16.Encode(Noise(random, count), bytes);
                return bytes;
            }

            byte[] position = [.. Enumerable.Range(0, 7 * 8).Select(i => (byte)i)], codes = [.. Enumerable.Range(0, 6 * 64).Select(_ => (byte)random.Next(256))];
            byte[] stack = BFloat16Of(3 * 4 * 128), table = BFloat16Of(10 * 32), odd = BFloat16Of(3 * 50), norm = MemoryMarshal.AsBytes(Noise(random, 128).AsSpan()).ToArray();
            byte[] scales = MemoryMarshal.AsBytes(Noise(random, 6).Select(MathF.Abs).ToArray().AsSpan()).ToArray(), kept = [.. codes.Reverse()];
            WriteRaw(Path.Combine(source, "model.safetensors"), ("net.0.mlp.experts.up_proj", "BF16", [3, 4, 128], stack), ("net.0.word_embedding.weight", "BF16", [10, 32], table),
                ("net.0.mlp.odd.weight", "BF16", [3, 50], odd), ("net.0.norm.weight", "F32", [128], norm), ("net.position_ids", "I64", [7], position),
                ("net.0.mlp.scaled.weight", "I8", [6, 64], codes), ("net.0.mlp.scaled.weight_scale", "F32", [6, 1], scales),
                ("net.1.mlp.scaled.weight", "I8", [6, 64], kept), ("net.1.mlp.scaled.weight_scale", "F32", [6, 1], scales));
            File.WriteAllText(Path.Combine(source, "config.json"), """{"architectures":["NobodyKnowsThis"],"quantization_config":{"quant_method":"compressed-tensors"}}""");
            foreach (long piece in new[] { 1L, 700, 1 << 20 })
            {
                WithPieces(piece, () =>
                {
                    var parts = CheckpointConversion.Convert(source, small, TypePolicies.Get("net.0.*=made_up_parts; experts=q4_0; net.0.norm*=bfloat16")).ToDictionary(t => t.Name);
                    string Types(string name) => $"{parts[name].From?.Name} {parts[name].To.Name} {parts[name].Asked?.Name}";
                    Check(Types("net.0.mlp.experts.up_proj") == "bfloat16 q4_0 q4_0" && Types("net.0.word_embedding.weight") == "bfloat16 made_up_parts made_up_parts"
                        && Types("net.0.mlp.odd.weight") == "bfloat16 bfloat16 made_up_parts" && Types("net.0.norm.weight") == "float32 bfloat16 bfloat16" && Types("net.position_ids") == "int64 int64 "
                        && Types("net.0.mlp.scaled.weight") == "int8 made_up_parts made_up_parts" && Types("net.1.mlp.scaled.weight") == "int8 int8 " && !parts.ContainsKey("net.0.mlp.scaled.weight_scale")
                        && parts.Count == 8, $"the types of the parts: {string.Join("; ", parts.Keys.Select(n => $"{n}: {Types(n)}"))}");
                });
                using ITensorStore before = SafeTensorsReader.Open(source), after = SafeTensorsReader.Open(small);
                foreach (var (name, type) in new[] { ("net.0.mlp.experts.up_proj", ElementTypes.Get("q4_0")), ("net.0.word_embedding.weight", app), ("net.0.mlp.scaled.weight", app), ("net.0.norm.weight", ElementType.BFloat16),
                    ("net.0.mlp.odd.weight", ElementType.BFloat16), ("net.1.mlp.scaled.weight", ElementType.Float32) })
                {
                    float[] wanted = Rounded(type, before.Read(name)), given = after.Read(name);
                    Check(before.ShapeOf(name).AsSpan().SequenceEqual(after.ShapeOf(name)) && SameFloats(wanted, given, out _), $"{name} in {type.Name}, pieces of {piece} bytes: not the values the type rounds to");
                }

                IRawTensorStore from = (IRawTensorStore)before, to = (IRawTensorStore)after;
                foreach (string name in new[] { "net.0.mlp.odd.weight", "net.position_ids", "net.1.mlp.scaled.weight", "net.1.mlp.scaled.weight_scale" })
                {
                    Check(RawBytes(from, name).AsSpan().SequenceEqual(RawBytes(to, name)), $"{name}: not copied unchanged");
                }

                // Converted once more with a rule for nothing in it: every byte again, the table whose blocks run across its rows too.
                WithPieces(piece, () => CheckpointConversion.Convert(small, again, TypePolicies.Get("nothing=float32")));
                using IRawTensorStore copied = SafeTensorsReader.Open(again);
                Check(to.RawNames.Order().SequenceEqual(copied.RawNames.Order()) && to.RawNames.All(n => RawBytes(to, n).AsSpan().SequenceEqual(RawBytes(copied, n))), $"pieces of {piece} bytes: a copy differs");
            }

            Check(File.ReadAllText(Path.Combine(small, "config.json")).Contains("quantization_config"), "the config no longer describes the weights kept with their scales");
            var output = new StringWriter();
            string cli = Path.Combine(folder, "cli");
            Check(CommandLine.Run(["convert", source, cli, "--type", "experts=made_up_parts"], output, output) == 0 && output.ToString().Contains("bfloat16 to made_up_parts"), output.ToString());
            using ITensorStore written = SafeTensorsReader.Open(cli);
            using ITensorStore original = SafeTensorsReader.Open(source);
            Check(SameFloats(Rounded(app, original.Read("net.0.mlp.experts.up_proj")), written.Read("net.0.mlp.experts.up_proj"), out _), "idrak convert wrote other values than the type rounds to");
        }
        finally
        {
            ElementTypes.Unregister(app.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    // 3 values in 7 bytes: a shared power of two, then 16-bit codes across the byte boundaries.
    private static ElementType SharedExponent(bool encodes = true) => new()
    {
        Name = "made_up_shared", Summary = "3 values of 16 bits and a shared exponent byte", BlockSize = 3, BlockBits = 56, IsFloat = true, IsSigned = true,
        Decoder = BlockProgram.Create(3, 7, (b, i) => b.UInt16((i << 1) + 1).SignExtend(16).ToFloat() * (((b.Byte(0) & 63) + 80) << 23).AsFloat()),
        Encoder = !encodes ? null : BlockProgram.CreateEncoder(3, 7, b =>
        {
            var most = b.Max(b.Max(b.Value(0).Abs(), b.Value(1).Abs()), b.Value(2).Abs());
            var exponent = b.Min(b.Max((most.AsInt() >> 23) - 14, b.Int(80)), b.Int(143));       // the largest code in [2^14, 2^15]
            var inverse = ((b.Int(254) - exponent) << 23).AsFloat();
            BlockValue Code(int i) => b.Min(b.Max((b.Value(i) * inverse).Round(), b.Int(-32767)), b.Int(32767)) & 0xFFFF;
            return [(exponent - 80) | (Code(0) << 8) | ((Code(1) & 0xFF) << 24), (Code(1) >> 8) | (Code(2) << 8)];
        }),
    };

    // While the type of that name is one Idrak only reads: no method writes it, the general one neither.
    private static void OnlyRead(string name, Action run)
    {
        string? before = BlockWriters.Choice;
        BlockWriters.Choice = $"{name}=none";
        try
        {
            run();
        }
        finally
        {
            BlockWriters.Choice = before;
        }
    }

    private static float[] Rounded(ElementType type, float[] values)
    {
        var bytes = new byte[type.ByteCount(values.Length)];
        var back = new float[values.Length];
        type.Encode(values, bytes);
        type.Decode(bytes, back);
        return back;
    }

    private static float[] Noise(Random random, int count) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * MathF.Pow(2, random.Next(-6, 3)))];

    private static byte[] StoredBytes(IStoredWeightStore store, string name, int[] shape)
    {
        var bytes = new byte[store.StoredTypeOf(name)!.ByteCount((long)shape[0] * shape[1])];
        Check(store.ReadStored(name, bytes), $"'{name}': its stored bytes");
        return bytes;
    }

    private static void WithPieces(long bytes, Action action)
    {
        long before = ComputeResources.WeightPieceBytes;
        ComputeResources.WeightPieceBytes = bytes;
        try
        {
            action();
        }
        finally
        {
            ComputeResources.WeightPieceBytes = before;
        }
    }

    private static void TypedSafeTensors()
    {
        string folder = TempFolder();
        var type = SharedExponent();
        var random = new Random(41);
        try
        {
            ElementTypes.Register(type);
            float[] matrix = Noise(random, 11 * 18), odd = Noise(random, 4 * 7), vector = Noise(random, 18), stacked = Noise(random, 24);
            var tensors = new List<(string, int[], float[])> { ("matrix", [11, 18], matrix), ("odd", [4, 7], odd), ("vector", [18], vector), ("stacked", [2, 3, 4], stacked) };
            string path = Path.Combine(folder, "typed.safetensors");
            SafeTensorsWriter.Write(path, tensors, type);
            var expected = Rounded(type, matrix);
            Check(expected.Zip(matrix).All(p => MathF.Abs(p.First - p.Second) <= 8f / 16384), "the made-up type keeps about 15 bits");
            string copy = Path.Combine(folder, "copy.safetensors");
            using (var reader = SafeTensorsReader.Open(path))
            {
                Check(reader.Tensors["matrix"].DType == "MADE_UP_SHARED" && ReferenceEquals(((IStoredWeightStore)reader).StoredTypeOf("matrix"), type), $"the matrix's dtype: {reader.Tensors["matrix"].DType}");
                Check(reader.Tensors["odd"].Type == SafeTensorType.F32 && reader.Tensors["vector"].Type == SafeTensorType.F32 && reader.Tensors["stacked"].Type == SafeTensorType.F32,
                    "a matrix of part blocks, a vector and a stacked weight stay float32");
                AssertSameBits(reader.Read("matrix"), expected, "the matrix, whole");
                AssertSameBits(reader.ReadTransposed("matrix"), Transposed(expected, 11, 18), "the matrix, transposed");
                var rows = new float[5 * 18];
                Check(reader.ReadRows("matrix", 4, 5, rows), "rows read");
                AssertSameBits(rows, expected.AsSpan(4 * 18, rows.Length).ToArray(), "rows 4 to 8");
                AssertSameBits(reader.Read("odd"), odd, "the matrix of part blocks");
                AssertSameBits(reader.Read("vector"), vector, "the vector");
                AssertSameBits(reader.Read("stacked"), stacked, "the stacked weight");

                // Copied, with a piece of a row, of a few rows and of everything, by the type and by one that cannot encode.
                foreach (long piece in new[] { 1L, 100L, 1L << 20 })
                {
                    foreach (var target in new[] { type, SharedExponent(encodes: false) })
                    {
                        void Copy() => WithPieces(piece, () => SafeTensorsWriter.Write(copy, tensors.Select(t => SavedTensor.From(t.Item1, reader, t.Item1)).ToList(), target));
                        if (target.Encoder is null)
                        {
                            OnlyRead(target.Name, Copy);
                        }
                        else
                        {
                            Copy();
                        }

                        Check(File.ReadAllBytes(copy).AsSpan().SequenceEqual(File.ReadAllBytes(path)), $"a copy in pieces of {piece} bytes{(target.Encoder is null ? ", without an encoder" : "")}");
                    }

                    WithPieces(piece, () => SafeTensorsWriter.Write(copy, tensors.Select(t => SavedTensor.From(t.Item1, t.Item2, () => t.Item3)).ToList(), type));
                    Check(File.ReadAllBytes(copy).AsSpan().SequenceEqual(File.ReadAllBytes(path)), $"encoded in pieces of {piece} bytes");
                }

                OnlyRead("made_up_shared", () => ThrowsNaming<NotSupportedException>(() => SafeTensorsWriter.Write(copy, tensors, SharedExponent(encodes: false)),
                    "float values in a type that is only read", "made_up_shared", nameof(ElementType.Encoder)));
            }

            // The name with another block, and nobody's name.
            ElementTypes.Register(new ElementType { Name = type.Name, Summary = "another type of that name", BlockSize = 2, BlockBits = 24, IsFloat = true, IsSigned = true,
                Decoder = BlockProgram.Create(2, 3, (b, i) => (((b.UInt16(i) >> (i << 2)) & 0xFFF) << 4).HalfToFloat()) });
            ThrowsNaming<InvalidDataException>(() => SafeTensorsReader.Open(path).Dispose(), "the type registered with another block", "'matrix'", "MADE_UP_SHARED");
            ElementTypes.Unregister(type.Name);
            ThrowsNaming<NotRegisteredException>(() => SafeTensorsReader.Open(path).Dispose(), "a type nobody registered", "MADE_UP_SHARED", "SafeTensorTypes.Register");
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    // A safetensors file of raw bytes, as another tool writes it.
    private static void WriteRaw(string path, params (string Name, string DType, int[] Shape, byte[] Bytes)[] tensors)
    {
        var header = new JsonObject();
        long at = 0;
        foreach (var (name, dtype, shape, bytes) in tensors)
        {
            header[name] = new JsonObject { ["dtype"] = dtype, ["shape"] = new JsonArray([.. shape.Select(d => (JsonNode)d)]), ["data_offsets"] = new JsonArray(at, at + bytes.Length) };
            at += bytes.Length;
        }

        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString());
        var length = new byte[8];
        BinaryPrimitives.WriteInt64LittleEndian(length, json.Length);
        File.WriteAllBytes(path, [.. length, .. json, .. tensors.SelectMany(t => t.Bytes)]);
    }

    private static void TypedScales()
    {
        string folder = TempFolder();
        var random = new Random(43);
        const string Columns = "made-up-columns";
        try
        {
            SafeTensorScales.Register(new SafeTensorScaleConvention
            {
                Name = Columns, Summary = "one factor a column, which the codes are divided by", ScaleName = weight => weight.EndsWith(".weight", StringComparison.Ordinal) ? weight + ".factors" : null,
                Layout = shapes => shapes.Scale is [var c] && c == shapes.Weight[^1] ? new SafeTensorScaleLayout(new StoredScales(shapes.Weight[^2], 1, c)) : null, Reciprocal = true,
            });
            int rows = 8, columns = 12;
            var codes = new byte[rows * columns];
            random.NextBytes(codes);
            float[] Scales(int count) => [.. Enumerable.Range(0, count).Select(_ => MathF.Pow(2, random.Next(-8, 0)))];     // powers of two: their reciprocals are exact
            static byte[] RawBytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            float[] factors = Scales(columns), perTensor = [0.0371f], perRow = [.. Scales(rows).Select(s => s * 1.1f)], perBlock = [.. Scales(6).Select(s => s * 0.7f)], zeros = [3, -4, 0, 17, 1, -1];
            string path = Path.Combine(folder, "scaled.safetensors");
            WriteRaw(path,
                ("a.weight", "I8", [rows, columns], codes), ("a.weight.factors", "F32", [columns], RawBytes(factors)),
                ("tensor", "I8", [rows, columns], codes), ("tensor_scale", "F32", [1], RawBytes(perTensor)),
                ("row", "I8", [rows, columns], codes), ("row_scale", "F32", [rows, 1], RawBytes(perRow)),
                ("block", "I8", [rows, columns], codes), ("block_scale", "F32", [2, 3], RawBytes(perBlock)), ("block_zero_point", "F32", [2, 3], RawBytes(zeros)));
            float[] Expected(Func<int, int, (float Scale, float Zero)> of) =>
                [.. Enumerable.Range(0, codes.Length).Select(i => of(i / columns, i % columns) is var (scale, zero) ? ((sbyte)codes[i] - zero) * scale : 0)];
            var expected = new Dictionary<string, float[]>
            {
                ["a.weight"] = Expected((_, c) => (1f / factors[c], 0)), ["tensor"] = Expected((_, _) => (perTensor[0], 0)), ["row"] = Expected((r, _) => (perRow[r], 0)),
                ["block"] = Expected((r, c) => (perBlock[r / 4 * 3 + c / 4], zeros[r / 4 * 3 + c / 4])),
            };
            string copy = Path.Combine(folder, "copy.safetensors");
            using (var reader = SafeTensorsReader.Open(path))
            {
                foreach (var (name, values) in expected)
                {
                    AssertSameBits(reader.Read(name), values, name);
                    var scaling = ((IStoredWeightStore)reader).ScalingOf(name);
                    Check(ReferenceEquals(((IStoredWeightStore)reader).StoredTypeOf(name), ElementType.Int8) && scaling is not null, $"{name} is handed out as stored");
                    using var kept = StoredWeight.FromStored(ElementType.Int8, StoredBytes(reader, name, [rows, columns]), columns, rows, scaling, Device.Cpu);
                    using var widened = kept.Dequantize();
                    AssertSameBits(widened.ToArray(), Transposed(values, rows, columns), $"{name}, kept as stored");
                }

                // Copied under the library's convention, and the columns' under the app's own.
                foreach (var (scales, names) in new (string?, string[])[] { (null, [.. expected.Keys]), (Columns, ["a.weight"]) })
                {
                    WithPieces(50, () => SafeTensorsWriter.Write(copy, names.Select(n => SavedTensor.From(n, reader, n)).ToList(), ElementType.Int8, scales: scales));
                    using var again = SafeTensorsReader.Open(copy);
                    foreach (string name in names)
                    {
                        Check(StoredBytes(again, name, [rows, columns]).AsSpan().SequenceEqual(codes), $"{name}: its codes copied");
                        AssertSameBits(again.Read(name), expected[name], $"{name}, copied with the convention {scales ?? "scale"}");
                    }

                    Check(again.QuantizationScales.ContainsKey(scales is null ? "a.weight_scale" : "a.weight.factors"), $"the scales' names: {string.Join(", ", again.QuantizationScales.Keys)}");
                }
            }

            // Float weights saved as int8: a scale per row, the largest value of each kept.
            float[] weights = Noise(random, rows * columns);
            SafeTensorsWriter.Write(copy, [("w", [rows, columns], weights)], ElementType.Int8);
            using (var saved = SafeTensorsReader.Open(copy))
            {
                var read = saved.Read("w");
                for (int r = 0; r < rows; r++)
                {
                    float most = weights.Skip(r * columns).Take(columns).Max(MathF.Abs), worst = Enumerable.Range(r * columns, columns).Max(i => MathF.Abs(read[i] - weights[i]));
                    Check(worst <= most / 127 * 0.51f, $"row {r}: off by {worst} where its largest is {most}");
                }

                Check(((IStoredWeightStore)saved).ScalingOf("w") is { Zeros: null } per && per.Scales.Length == rows && per.Layout.BlockRows == 1, "one scale a row");
            }

            // The app's convention lays out no scale per row: weights to encode are refused saying so.
            ThrowsNaming<NotSupportedException>(() => SafeTensorsWriter.Write(copy, [SavedTensor.From("a.weight", [rows, columns], () => weights)], ElementType.Int8, scales: Columns), "a convention without rows", Columns, "one scale per row");
        }
        finally
        {
            SafeTensorScales.Unregister(Columns);
            Directory.Delete(folder, recursive: true);
        }
    }

    // tiny-llama.gguf with its blocks' matrices stored in `type` (GGUF id `id`).
    private static void Retyped(string source, string target, int id, ElementType type)
    {
        using var file = GgufFile.Open(source);
        var tensors = new List<(string, int, long[], byte[])>();
        foreach (var info in file.Tensors.Values)
        {
            var values = file.Read(info.Name);
            bool matrix = info.Dimensions.Length == 2 && info.Name.StartsWith("blk.", StringComparison.Ordinal) && info.Dimensions[0] % type.BlockSize == 0;
            var data = matrix ? new byte[type.ByteCount(values.Length)] : MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
            if (matrix)
            {
                type.Encode(values, data);
            }

            tensors.Add((info.Name, matrix ? id : 0, info.Dimensions, data));
        }

        WriteGguf(target, file.Metadata.Where(p => p.Key != "general.alignment"), tensors);
    }

    private static void TypedGguf(Device device)
    {
        const int Id = 231;
        string folder = TempFolder();
        var programs = TinyScaled();
        try
        {
            string gguf = Path.Combine(folder, "typed.gguf");
            GgufTypes.Register(Id, GgufType.FromPrograms("MADE_UP_3BIT", programs.Decoder!, programs.Encoder));
            var type = ElementTypes.Get("made_up_3bit");
            Check(type.Encoder is not null && type.Decoder is not null && type.BlockSize == 8 && type.BlockBits == 56, $"the element type of the one registration: {type.Describe()}");
            Retyped(TestData("gguf/tiny-llama.gguf"), gguf, Id, type);
            string cache = GgufModel.Prepare(gguf, Path.Combine(folder, "cache"));
            using var kept = PretrainedModel.Load(cache, new PretrainedOptions { Device = device, KeepPacked = true });
            using var expanded = PretrainedModel.Load(cache, new PretrainedOptions { Device = device, KeepPacked = false });
            bool multiplies = WeightStorage.Multiplies(device.Backend, type);
            Check(multiplies == (device.Backend.Capabilities.StoresAnyFormat || device.Backend.Capabilities.StoresDecodedFormats), $"{device} multiplies a type with a decoder: {multiplies}");
            Check(kept.KeptWeights is { } summary && (multiplies ? summary is { Kept: > 0, Expanded: 0 } && summary.Formats.Contains("made_up_3bit") : summary.Kept == 0), $"kept: {kept.KeptWeights}");
            float[] Logits(PretrainedModel model)
            {
                using var ids = Tensor.From([5f, 17f, 101f, 3f, 64f, 200f, 9f, 42f], [1, 8], device);
                using var logits = model.Network.Predict(ids);
                return logits.ToArray();
            }

            var reference = Logits(expanded);
            if (device.Type == DeviceType.Cpu)
            {
                AssertSameBits(Logits(kept), reference, "logits of the kept weights");
            }
            else
            {
                AssertClose(reference, Logits(kept), 1e-3f, "logits of the kept weights");
            }

            // Saved in the type: the same bytes, a safetensors model that keeps them again.
            string saved = Path.Combine(folder, "saved");
            WithPieces(300, () => kept.SaveHuggingFace(saved, type));
            Check(!File.Exists(Path.Combine(saved, "gguf.json")), "the saved folder's weights are its own, not the GGUF file's");
            using (var from = CheckpointFormats.For(cache).Open(cache))
            using (ITensorStore to = SafeTensorsReader.Open(saved))
            {
                int same = 0;
                foreach (string name in to.Names)
                {
                    if (((IStoredWeightStore)from).StoredTypeOf(name) is { } stored && ReferenceEquals(stored, type))
                    {
                        Check(StoredBytes((IStoredWeightStore)to, name, to.ShapeOf(name)).AsSpan().SequenceEqual(StoredBytes((IStoredWeightStore)from, name, to.ShapeOf(name))) || !multiplies, $"'{name}': the GGUF file's bytes");
                        same++;
                    }
                    else
                    {
                        // The embedding table, float32 in the GGUF file, is a matrix of whole blocks: encoded.
                        bool encoded = ((SafeTensorsReader)to).Tensors[name].DType == "MADE_UP_3BIT";
                        AssertSameBits(to.Read(name), encoded ? Rounded(type, from.Read(name)) : from.Read(name), name);
                    }
                }

                Check(same > 0, "matrices of the type compared");
            }

            using var again = PretrainedModel.Load(saved, new PretrainedOptions { Device = device, KeepPacked = true });
            int typed;                                                         // the embedding table among them: a table is kept in its type too
            using (var file = SafeTensorsReader.Open(saved))
            {
                typed = file.Tensors.Values.Count(t => t.DType == "MADE_UP_3BIT");
            }

            Check(typed > kept.KeptWeights!.Kept && again.KeptWeights?.Kept == (multiplies ? typed : 0), $"loaded again: {again.KeptWeights}, {typed} in the file");
            if (device.Type == DeviceType.Cpu)
            {
                using var floats = PretrainedModel.Load(saved, new PretrainedOptions { Device = device, KeepPacked = false });
                AssertClose(Logits(floats), Logits(again), 1e-5f, "logits of the saved model, kept and expanded");     // the tied head adds its table's rows in another order
            }
        }
        finally
        {
            GgufTypes.Unregister(Id);
            Directory.Delete(folder, recursive: true);
        }

        Check(ElementTypes.Find("made_up_3bit") is null, "the element type goes with its GGUF type");
    }

    // A type that splits its blocks across the threads itself, or says that it does not.
    private sealed class CountedType(IGgufType of, bool splits) : IGgufType
    {
        private int _calls;

        public int Calls => _calls;

        public string Name => of.Name;

        public int BlockValues => of.BlockValues;

        public int BlockBytes => of.BlockBytes;

        public bool SplitsWork => splits;

        public void Dequantize(ReadOnlySpan<byte> raw, Span<float> values)
        {
            Interlocked.Increment(ref _calls);
            of.Dequantize(raw, values);
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = -values[i];
            }
        }
    }

    private static void GgufReadsByType()
    {
        var random = new Random(59);
        const int Count = 5 * 65536 + 2048;                                  // more than a thread's share, and a part of one
        float[] expected = new float[Count], values = new float[Count];
        foreach (int id in GgufTypes.Ids.Where(i => GgufTypes.Default(i) is not null))
        {
            var type = GgufTypes.Default(id)!;
            var raw = new byte[Count / type.BlockValues * type.BlockBytes];
            random.NextBytes(raw);
            type.Dequantize(raw, expected);
            GgufFile.Dequantize(id, raw, values);
            Check(SameFloats(expected, values, out int at), $"{type.Name}: value {at} is {values[Math.Min(at, Count - 1)]:R}, ggml's {expected[Math.Min(at, Count - 1)]:R}");
        }

        const int Q8 = 8;
        var library = GgufTypes.Default(Q8)!;
        var blocks = RandomBlocks(ElementTypes.Get("q8_0"), Count, random).Bytes;
        library.Dequantize(blocks, expected);
        for (int i = 0; i < Count; i++)
        {
            expected[i] = -expected[i];
        }

        foreach (bool splits in new[] { true, false })
        {
            var counted = new CountedType(library, splits);
            GgufTypes.Register(Q8, counted);
            try
            {
                GgufFile.Dequantize(Q8, blocks, values);
                Check(SameFloats(expected, values, out int at), $"the app's dequantizer{(splits ? "" : ", on ranges")}: value {at}");
                Check(splits ? counted.Calls == 1 : counted.Calls > 1 || ComputeResources.MaxCpuThreads == 1, $"called {counted.Calls} times, splitting the work itself: {splits}");
            }
            finally
            {
                GgufTypes.Unregister(Q8);
            }
        }
    }

    private static void TypedModuleFiles(Device device)
    {
        string folder = TempFolder();
        var type = SharedExponent();
        var random = new Random(47);
        try
        {
            ElementTypes.Register(type);
            Sequential Build(int seed) => new(new Linear(24, 9, device: device, random: new Random(seed)), new Linear(9, 5, device: device, random: new Random(seed + 1)), new Linear(5, 4, device: device, random: new Random(seed + 2)));
            using var module = Build(1);
            var linears = module.Descendants().OfType<Linear>().ToArray();
            float[][] weights = [.. linears.Select(l => l.Weight.ToArray())];
            string path = Path.Combine(folder, "typed.ikw");
            WithPieces(100, () => module.Save(path, type));
            float[] first = Transposed(Rounded(type, Transposed(weights[0], 24, 9)), 9, 24), second = Transposed(Rounded(type, Transposed(weights[1], 9, 5)), 5, 9);
            float[] input = Noise(random, 3 * 24);
            float[] Run(Module m)
            {
                using var x = Tensor.From(input, [3, 24], device);
                using var y = m.Predict(x);
                return y.ToArray();
            }

            // Widened into the module's own tensors (what they were before a save rounded them); the 5-wide matrix is no whole block.
            using var plain = Build(10);
            var own = plain.Descendants().OfType<Linear>().Select(l => l.Weight).ToArray();
            WithPieces(64, () => plain.Load(path));
            var read = plain.Descendants().OfType<Linear>().ToArray();
            Check(read.Zip(own).All(p => ReferenceEquals(p.First.Weight, p.Second)), "the weights are the module's own tensors");
            AssertSameBits(read[0].Weight.ToArray(), first, "the first layer, rounded by its outputs");
            AssertSameBits(read[1].Weight.ToArray(), second, "the second layer");
            AssertSameBits(read[2].Weight.ToArray(), weights[2], "the layer whose inputs are no whole blocks, as float32");
            AssertSameBits(read[0].Bias!.ToArray(), linears[0].Bias!.ToArray(), "a bias");

            // Kept as stored, saved from that and loaded once more.
            if (WeightStorage.Multiplies(device.Backend, type))
            {
                using var kept = Build(20);
                kept.Load(path, keepStored: true);
                Check(kept.Descendants().OfType<Linear>().Select(l => l.PackedWeight is StoredWeight).SequenceEqual([true, true, false]), "the two typed layers are kept as stored");
                if (device.Type == DeviceType.Cpu)
                {
                    AssertSameBits(Run(kept), Run(plain), "the kept layers' outputs");
                }
                else
                {
                    AssertClose(Run(plain), Run(kept), 1e-4f, "the kept layers' outputs");
                }

                string resaved = Path.Combine(folder, "kept.ikw");
                kept.Save(resaved);
                using var again = Build(30);
                again.Load(resaved);
                Check(again.Descendants().OfType<Linear>().Count(l => l.PackedWeight is StoredWeight) == (WeightStorage.DefaultKeep ? 2 : 0), "weights the module kept are kept again");
                AssertSameBits(Run(again), Run(kept), "the outputs after a second round");
                again.Load(resaved, keepStored: false);
                Check(again.Descendants().OfType<Linear>().All(l => l.PackedWeight is null), "widened when asked");
                AssertSameBits(again.Descendants().OfType<Linear>().First().Weight.ToArray(), first, "widened over kept weights");

                // int8 codes with block scales and zero points, held by a layer and through a stream that does not seek.
                var codes = new byte[9 * 24];
                random.NextBytes(codes);
                var scaling = new StoredScaling([0.5f, 0.25f, 0.125f, 0.75f, 0.3f, 0.2f], [1, 0, -3, 5, 0, 2], new StoredScales(5, 8, 3));
                using var scaled = Build(40);
                ((IPackableLinear)scaled.Descendants().OfType<Linear>().First()).Hold(StoredWeight.FromStored(ElementType.Int8, codes, 24, 9, scaling, device));
                var bytes = new MemoryStream();
                scaled.Save(new OneWay(bytes));
                using var loaded = Build(50);
                loaded.Load(new OneWay(new MemoryStream(bytes.ToArray())), keepStored: true);
                var held = loaded.Descendants().OfType<Linear>().First().PackedWeight as StoredWeight;
                var back = new byte[codes.Length];
                held!.ReadStoredRows(0, 9, back);
                var scales = held.ReadScaling()!;
                Check(back.AsSpan().SequenceEqual(codes) && scales.Layout == scaling.Layout && scales.Scales.SequenceEqual(scaling.Scales) && scales.Zeros!.SequenceEqual(scaling.Zeros!), "int8 codes, scales, zero points and their layout");
                ThrowsNaming<ArgumentException>(() => ((IPackableLinear)loaded.Descendants().OfType<Linear>().Last()).Hold(held), "a weight of another size", "[24, 9]");
            }

            // An integer type takes a scale per output.
            module.Save(path, ElementType.Int8);
            using (var eight = Build(60))
            {
                eight.Load(path);
                var values = eight.Descendants().OfType<Linear>().First().Weight.ToArray();
                for (int o = 0; o < 9; o++)
                {
                    float most = Enumerable.Range(0, 24).Max(i => MathF.Abs(weights[0][i * 9 + o])), worst = Enumerable.Range(0, 24).Max(i => MathF.Abs(weights[0][i * 9 + o] - values[i * 9 + o]));
                    Check(worst <= most / 127 * 0.51f, $"output {o}: off by {worst} where its largest is {most}");
                }
            }

            // Another block under the name; the name gone.
            module.Save(path, type);
            ElementTypes.Register(new ElementType { Name = type.Name, Summary = "another type of that name", BlockSize = 2, BlockBits = 24, IsFloat = true, IsSigned = true,
                Decoder = BlockProgram.Create(2, 3, (b, i) => (((b.UInt16(i) >> (i << 2)) & 0xFFF) << 4).HalfToFloat()) });
            ThrowsNaming<InvalidDataException>(() => plain.Load(path), "loading with another block", type.Name, "blocks of 3 values and 56 bits", "blocks of 2 values and 24 bits");
            ThrowsNaming<ArgumentException>(() => module.Save(path, type), "saving in a type that is not the registered one", type.Name, "could not be loaded");
            ElementTypes.Unregister(type.Name);
            ThrowsNaming<NotRegisteredException>(() => plain.Load(path), "loading with the type not registered", type.Name);
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    // A stream read or written once from start to end, as a network's.
    private sealed class OneWay(Stream inner) : Stream
    {
        public override bool CanRead => inner.CanRead;

        public override bool CanSeek => false;

        public override bool CanWrite => inner.CanWrite;

        public override long Length => throw new NotSupportedException();

        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

        public override void Flush() => inner.Flush();

        public override int Read(byte[] buffer, int offset, int count) => inner.Read(buffer, offset, Math.Min(count, 1000));

        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();

        public override void SetLength(long value) => throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) => inner.Write(buffer, offset, count);
    }

    private static void KeptModelsSave()
    {
        string root = TempFolder();
        try
        {
            string cache = GgufModel.Prepare(TestData("gguf/tiny-qwen3-q8.gguf"), Path.Combine(root, "cache"));
            var q8 = ElementTypes.Get("q8_0");
            foreach (bool dora in new[] { false, true })
            {
                // An adapter with updates that matter.
                string adapter = Path.Combine(root, dora ? "dora" : "lora"), file = Path.Combine(adapter, "adapter_model.safetensors");
                using (var model = PretrainedModel.Load(cache, new PretrainedOptions { Device = Device.Cpu, KeepPacked = false }))
                {
                    if (dora)
                    {
                        model.Network.AddDora(2, 4, l => l.Name is "q" or "down", freezeBase: true, new Random(1));
                    }
                    else
                    {
                        model.AddAdapters(2, 4, ["q", "down"], seed: 1);
                    }

                    model.SaveAdapter(adapter);
                }

                List<(string, int[], float[])> updates;
                using (var reader = SafeTensorsReader.Open(file))
                {
                    var random = new Random(3);
                    updates = [.. reader.Tensors.Values.Select(t => (t.Name, t.Shape, reader.Read(t.Name).Select(v => t.Name.Contains("magnitude", StringComparison.Ordinal) ? v * 1.25f : (random.NextSingle() - 0.5f) * 0.2f).ToArray()))];
                }

                SafeTensorsWriter.Write(file, updates, SafeTensorType.F32);
                string Saved(string name, PretrainedOptions options, long piece, Action<PretrainedModel> check, ElementType? type = null)
                {
                    string folder = Path.Combine(root, (dora ? "dora-" : "lora-") + name);
                    using var model = PretrainedModel.Load(cache, options with { Device = Device.Cpu });
                    model.LoadAdapter(adapter);
                    WithPieces(piece, () =>
                    {
                        if (type is null)
                        {
                            model.SaveHuggingFace(folder, SafeTensorType.F32);
                        }
                        else
                        {
                            model.SaveHuggingFace(folder, type);
                        }
                    });
                    check(model);
                    return folder;
                }

                string reference = Saved("float32", new PretrainedOptions { KeepPacked = false }, 1 << 20, _ => { });
                var keptNames = new HashSet<string>();
                void Unchanged(PretrainedModel model)
                {
                    keptNames.UnionWith(model.StoredTensors().Where(t => t.Kept is not null).Select(t => t.Name));
                    Check(model.Network.Descendants().OfType<Linear>().Count(l => l.PackedWeight is StoredWeight) == model.KeptWeights!.Kept
                    && model.Network.Descendants().OfType<Linear>().Any(l => l.Adapter is not null), "the model keeps its weights as stored and its adapters");
                }

                void Unread(PretrainedModel model) => Check(model.StoredTensors().All(t => Idrak.Abstraction.Devices.DeferredTensors.IsUnread(t.Tensor)), "no weight was read into the model");
                var changed = updates.Select(u => u.Item1["base_model.model.".Length..u.Item1.IndexOf(".lora_", StringComparison.Ordinal)] + ".weight").ToHashSet();
                using ITensorStore expected = SafeTensorsReader.Open(reference);
                using var source = CheckpointFormats.For(cache).Open(cache);
                foreach (var (name, folder) in new[]
                         {
                             ("kept", Saved("kept", new PretrainedOptions { KeepPacked = true }, 1 << 20, Unchanged)),
                             ("kept, a row at a time", Saved("kept-rows", new PretrainedOptions { KeepPacked = true }, 1, Unchanged)),
                             ("not read", Saved("unread", new PretrainedOptions { Deferred = true }, 700, Unread)),
                             ("kept, as q8_0", Saved("kept-q8", new PretrainedOptions { KeepPacked = true }, 700, Unchanged, q8)),
                             ("not read, as q8_0", Saved("unread-q8", new PretrainedOptions { Deferred = true }, 700, Unread, q8)),
                         })
                {
                    using ITensorStore actual = SafeTensorsReader.Open(folder);
                    Check(actual.Names.Order(StringComparer.Ordinal).SequenceEqual(expected.Names.Order(StringComparer.Ordinal)), $"{name}: the tensors' names");
                    int merged = 0, copied = 0;
                    foreach (string tensor in expected.Names)
                    {
                        float[] a = expected.Read(tensor), b = actual.Read(tensor);
                        if (changed.Contains(tensor))
                        {
                            // Saved in the type, a merged weight is what the type makes of the float32 model's: read back as that rounds.
                            bool rounded = ((SafeTensorsReader)actual).Tensors[tensor].DType == "Q8_0";
                            Check(rounded == name.EndsWith("q8_0", StringComparison.Ordinal), $"{name}: {tensor} is written in the type asked for");
                            AssertClose(rounded ? Rounded(q8, a) : a, b, rounded ? 1e-4f : 1e-5f, $"{(dora ? "DoRA" : "LoRA")}, {name}: {tensor} merged");
                            Check(!b.AsSpan().SequenceEqual(source.Read(tensor)), $"{name}: the adapter changes {tensor}");
                            merged++;
                            continue;
                        }

                        AssertSameBits(b, a, $"{name}: {tensor}");
                        if (name.EndsWith("q8_0", StringComparison.Ordinal) && ReferenceEquals(((IStoredWeightStore)source).StoredTypeOf(tensor), q8)
                            && (name.StartsWith("not read", StringComparison.Ordinal) || keptNames.Contains(tensor)))       // a loaded model holds its embedding table as floats
                        {
                            Check(((SafeTensorsReader)actual).Tensors[tensor].DType == "Q8_0" && StoredBytes((IStoredWeightStore)actual, tensor, actual.ShapeOf(tensor)).AsSpan().SequenceEqual(StoredBytes((IStoredWeightStore)source, tensor, actual.ShapeOf(tensor))),
                                $"{name}: {tensor} keeps its bytes");
                            copied++;
                        }
                    }

                    Check(merged == changed.Count && merged > 0 && (copied > 0 || !name.EndsWith("q8_0", StringComparison.Ordinal)), $"{name}: {merged} merged, {copied} copied");
                }
            }

            // A kept layer whose adapter is folded in for good holds float32 weights from then on.
            using var folded = PretrainedModel.Load(cache, new PretrainedOptions { Device = Device.Cpu, KeepPacked = true });
            folded.LoadAdapter(Path.Combine(root, "lora"));
            var layer = folded.Network.Descendants().OfType<Linear>().First(l => l.Adapter is not null);
            layer.MergeAdapter();
            Check(layer is { PackedWeight: null, Adapter: null }, "merged in place");

            // A float model asked for a type it is only read in.
            using var floats = PretrainedModel.Load(TestData("gguf/tiny-llama-hf"), new PretrainedOptions { Device = Device.Cpu });
            var readOnly = SharedExponent(encodes: false);
            ElementTypes.Register(readOnly);
            try
            {
                OnlyRead(readOnly.Name, () => ThrowsNaming<NotSupportedException>(() => floats.SaveHuggingFace(Path.Combine(root, "none"), readOnly), "float weights in a type nothing writes", readOnly.Name,
                    nameof(ElementType.Encoder)));
            }
            finally
            {
                ElementTypes.Unregister(readOnly.Name);
            }

            Check(!Directory.Exists(Path.Combine(root, "none")), "refused before anything is written");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static void CreatesTyped()
    {
        string folder = TempFolder();
        var type = SharedExponent();
        var unwritable = new ElementType { Name = "made_up_read_only", Summary = "read only", BlockSize = type.BlockSize, BlockBits = type.BlockBits, IsFloat = true, IsSigned = true, Decoder = type.Decoder };
        try
        {
            ElementTypes.Register(type);
            ElementTypes.Register(unwritable);
            string spec = Path.Combine(folder, "spec.json");
            File.WriteAllText(spec, "{\"format\": \"idrak-create/1\", \"tokenizer\": " + JsonValue.Create(PretrainData("tokenizer/tokenizer.json")).ToJsonString()
                + ", \"spec\": {\"dim\": 24, \"layers\": 2, \"heads\": 4, \"ffDim\": 48, \"maxPositions\": 64}}");
            string plain = Path.Combine(folder, "plain"), typed = Path.Combine(folder, "typed"), refused = Path.Combine(folder, "refused");
            ModelsJson("create", spec, "-o", plain, "--seed", "5");
            ModelsJson("create", spec, "-o", typed, "--seed", "5", "--dtype", type.Name);
            using (var floats = SafeTensorsReader.Open(Path.Combine(plain, "model.safetensors")))
            using (var stored = SafeTensorsReader.Open(Path.Combine(typed, "model.safetensors")))
            {
                Check(floats.Tensors.Keys.Order().SequenceEqual(stored.Tensors.Keys.Order()), "the same tensors");
                int matrices = 0;
                foreach (string name in floats.Tensors.Keys)
                {
                    bool matrix = floats.Tensors[name].Shape.Length == 2;
                    matrices += matrix ? 1 : 0;
                    Check(ReferenceEquals(((IStoredWeightStore)stored).StoredTypeOf(name), matrix ? type : null), $"{name} is stored as {stored.Tensors[name].DType}");
                    AssertSameBits(stored.Read(name), matrix ? Rounded(type, floats.Read(name)) : floats.Read(name), name);
                }

                Check(matrices >= 14, $"{matrices} matrices");
            }

            var (code, _, error) = Idrak.Cli.Shared.StandardInput.With(TextReader.Null, () => ModelsCli("run", typed, "read the page", "--max-tokens", "2", "--temperature", "0", "-d", "cpu"));
            Check(code == 0, $"the created model runs: {error}");
            OnlyRead(unwritable.Name, () => (code, _, error) = ModelsCli("create", spec, "-o", refused, "--dtype", unwritable.Name));
            Check(code != 0 && error.Contains(unwritable.Name, StringComparison.Ordinal) && !Directory.Exists(refused), $"a type that is only read: {code} {error}");
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
            ElementTypes.Unregister(unwritable.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    // Every tensor of the store read into place, both ways, in pieces of a few rows and whole: the arrays' bits.
    private static void SameInPlace(ITensorStore store, string what)
    {
        foreach (string name in store.Names)
        {
            var shape = store.ShapeOf(name);
            var values = store.Read(name);
            foreach (long piece in new[] { 1L, 200L, 1L << 20 })
            {
                WithPieces(piece, () =>
                {
                    var into = new float[values.Length];
                    store.ReadInto(name, transposed: false, into);
                    AssertSameBits(into, values, $"{what}, '{name}' read into place in pieces of {piece} bytes");
                    if (shape.Length == 2)
                    {
                        store.ReadInto(name, transposed: true, into);
                        AssertSameBits(into, Transposed(values, shape[0], shape[1]), $"{what}, '{name}' read transposed into place in pieces of {piece} bytes");
                        AssertSameBits(store.ReadTransposed(name), into, $"{what}, '{name}' read transposed in pieces of {piece} bytes");
                    }
                });
            }

            ThrowsNaming<ArgumentException>(() => store.ReadInto(name, transposed: false, new float[values.Length + 1]), $"{what}, a destination of another size", $"'{name}'");
        }
    }

    private static void ReadsInPlace()
    {
        string folder = TempFolder();
        var type = SharedExponent();
        var random = new Random(71);
        try
        {
            ElementTypes.Register(type);
            var tensors = new List<(string, int[], float[])> { ("matrix", [11, 18], Noise(random, 11 * 18)), ("odd", [4, 7], Noise(random, 4 * 7)), ("vector", [18], Noise(random, 18)), ("stacked", [2, 3, 4], Noise(random, 24)) };
            foreach (var target in new[] { ElementType.Float32, ElementType.Float16, ElementType.BFloat16, ElementType.Int8, type })
            {
                string path = Path.Combine(folder, target.Name + ".safetensors");
                SafeTensorsWriter.Write(path, tensors, target);
                using var reader = SafeTensorsReader.Open(path);
                SameInPlace(reader, target.Name);
            }

            // GGUF: float types and blocks, and Llama's q / k rows put back in order.
            foreach (string file in new[] { "gguf/tiny-qwen3-q8.gguf", "gguf/tiny-llama.gguf" })
            {
                using var store = GgufModel.OpenTensors(GgufModel.Prepare(TestData(file), Path.Combine(folder, "cache")));
                SameInPlace(store, file);
            }

            // A layer of 24 MB of float32 built from the file: its own memory and a few pieces, not an array beside it.
            const int Rows = 2048, Columns = 3072;
            long whole = (long)Rows * Columns * sizeof(float);
            string large = Path.Combine(folder, "large.safetensors");
            using var made = new Linear(Columns, Rows, bias: false, device: Device.Cpu, random: new Random(1));
            WithPieces(256 << 10, () =>
            {
                foreach (var target in new[] { ElementType.Float32, ElementType.Int8 })
                {
                    SafeTensorsWriter.Write(large, [SavedTensor.From("w.weight", made.Weight, transposed: true)], target);
                    using var reader = SafeTensorsReader.Open(large);
                    long before = GC.GetTotalAllocatedBytes(precise: true);
                    using var layer = StoredWeights.Linear(reader, "w", EncoderWeights.Float32, Device.Cpu);
                    long allocated = GC.GetTotalAllocatedBytes(precise: true) - before;
                    Check(allocated < whole + whole / 2, $"a layer from {target.Name} allocated {allocated:N0} bytes for a matrix of {whole:N0}");
                    AssertSameBits(layer.Weight.ToArray(), reader.ReadTransposed("w.weight"), $"the layer read from {target.Name}");
                }
            });
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void TypedPieces()
    {
        string folder = TempFolder();
        try
        {
            // 24 MB of float32; pieces of 256 KB. A second copy of the matrix would allocate its size on the host.
            const int Rows = 2048, Columns = 3072;
            long whole = (long)Rows * Columns * sizeof(float);
            using var layer = new Linear(Columns, Rows, bias: false, device: Device.Cpu, random: new Random(1));
            static long Allocated(Action action)
            {
                long before = GC.GetTotalAllocatedBytes(precise: true);
                action();
                return GC.GetTotalAllocatedBytes(precise: true) - before;
            }

            WithPieces(256 << 10, () =>
            {
                string file = Path.Combine(folder, "w.safetensors"), copy = Path.Combine(folder, "copy.safetensors"), module = Path.Combine(folder, "w.ikw");
                var saved = new Dictionary<string, long>
                {
                    ["saving as bfloat16"] = Allocated(() => SafeTensorsWriter.Write(file, [SavedTensor.From("w", layer.Weight, transposed: true)], SafeTensorType.BF16)),
                    ["saving as int8 with a scale per row"] = Allocated(() => SafeTensorsWriter.Write(file, [SavedTensor.From("w", layer.Weight, transposed: true)], ElementType.Int8)),
                    ["copying"] = Allocated(() =>
                    {
                        using var reader = SafeTensorsReader.Open(file);
                        SafeTensorsWriter.Write(copy, [SavedTensor.From("w", reader, "w")], ElementType.Int8);
                    }),
                    ["saving a module"] = Allocated(() => layer.Save(module, ElementType.Int8)),
                };
                foreach (var (what, bytes) in saved)
                {
                    Check(bytes < whole / 4, $"{what} allocated {bytes:N0} bytes for a matrix of {whole:N0}");
                }

                // Loading holds the stored weight, once.
                long loading = Allocated(() => layer.Load(module, keepStored: true));
                Check(layer.PackedWeight is StoredWeight && loading < whole / 4 + whole / 4, $"loading kept allocated {loading:N0} bytes for {whole / 4:N0} stored");
            });
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static void KernelsForTypes()
    {
        var cpu = Device.Cpu;
        var type = TinyScaled();
        var random = new Random(53);
        int n = 5, k = 16, calls = 0, writes = 0;
        var (bytes, values) = RandomBlocks(type, n * k, random);
        var (otherBytes, _) = RandomBlocks(ElementTypes.Get("q8_0"), 32 * n, random);
        using var weight = StoredWeight.FromStored(type, bytes, k, n, null, cpu);
        using var other = StoredWeight.FromStored(ElementTypes.Get("q8_0"), otherBytes, 32, n, null, cpu);
        float[] Product(StoredWeight w)
        {
            using var scope = new TensorScope();
            return w.MatMul(Tensor.From([.. Enumerable.Range(0, w.Rows).Select(i => i * 0.25f - 1)], [1, w.Rows], cpu)).ToArray();
        }

        float[] own = Product(weight), others = Product(other);
        void Kernel(Idrak.Abstraction.Devices.Backend backend, Idrak.Abstraction.Devices.Storage x, Idrak.Abstraction.Devices.Storage w, Idrak.Abstraction.Devices.Storage? scales, Idrak.Abstraction.Devices.Storage? zeros,
            Idrak.Abstraction.Devices.Storage y, int m, int outputs, int inputs, StoredScales layout)
        {
            calls++;
            backend.Upload([.. Enumerable.Repeat(7f, m * outputs)], y);
        }

        using (Kernels.RegisterFor(Ops.StoredMatMul, "cpu", [type], Kernel))
        {
            Check(Product(weight).All(v => v == 7f) && calls == 1, "the type's product runs the kernel registered for it");
            AssertSameBits(Product(other), others, "another type's product runs the device's own");
            Check(calls == 1 && Kernels.RegisteredFor(Ops.StoredMatMul, cpu.Backend, type) && !Kernels.RegisteredFor(Ops.StoredMatMul, cpu.Backend, other.Type), "which types the kernel is registered for");

            // The type registered again is the same; one of its name with another block is not.
            using var again = StoredWeight.FromStored(TinyScaled(), bytes, k, n, null, cpu);
            Check(Product(again).All(v => v == 7f), "the type made again is the kernel's");
            Check(!Kernels.RegisteredFor(Ops.StoredMatMul, cpu.Backend, new ElementType { Name = type.Name, Summary = "another block", BlockSize = 4, BlockBits = 32, ToFloat32 = type.ToFloat32 }), "another block is another type");
        }

        AssertSameBits(Product(weight), own, "the device's own after the registration ends");
        Check(!Kernels.RegisteredFor(Ops.StoredMatMul, cpu.Backend, type), "no kernel registered");

        // An operation whose type is an argument: a cache's.
        void Write(ElementType of)
        {
            using var scope = new TensorScope();
            var cache = Tensor.Zeros([1, 2, of.RowWords(8)], cpu);
            var position = Tensor.From([0f], [1], cpu);
            cpu.Backend.KeyValueWriteStored(Tensor.From(new float[8], [1, 8], cpu).Storage, cache.Storage, position.Storage, 1, 1, 2, 8, of);
        }

        using (Kernels.RegisterFor(Ops.KeyValueWriteStored, "cpu", [type], (_, _, _, _, _, _, _, _, _) => writes++))
        {
            Write(type);
            Check(writes == 1, "a cache of the type is written by the kernel registered for it");
            Write(ElementType.Int8);
            Check(writes == 1, "a cache of another type by the device's own");
        }

        ThrowsNaming<ArgumentException>(() => Kernels.RegisterFor(Ops.Fill, "cpu", [type], (_, _, _, _) => { }), "an operation without a type", "of no element type");
    }
}
