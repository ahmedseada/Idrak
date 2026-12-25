// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Reflection;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Layers;

// Typed operands on the CPU: an input of any type read through its type a chunk at a time (the same bits as its values as
// float32), values float32 cannot hold computed in float64 (never narrowed), the 16-bit floats' native lane (the same bits
// as the type's own read), and proof 4: no operation makes a wider copy of an operand.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] TypedOperandGroup =
    [
        ("typed operands: every (operation, operand) a device's kernel declares it reads kept as stored (ReadsStoredAttribute) runs on the device with that operand stored (bfloat16 values, int32 index words, a bfloat16 cache) and no host call; an operation's declared operand without a probe here fails naming it", DeclaredStoredOperands),
        ("typed operands: a model whose learned position table is kept as bfloat16 (a BERT- or GPT-2-style embedding and positions, saved and loaded through an IKW6 file, which keeps the table in its type) gives the CPU's outputs bit for bit on the device: the table read through its type or added on the host, never its words read as floats", StoredPositionTable),
        ("typed operands: every value a type reads as -0 (float8_e4m3's and float8_e5m2's code 0x80, float16's and bfloat16's 0x8000, a block of E2M1 codes under a float8_e4m3 scale whose code is 0x80) reads -0 on the device: a gather of its rows gives the type's own read bit for bit (NaNs as NaNs), an RMS norm over it as the gain the norm's bits over its float32 values, and the codes times 1 the product over their float32 values (the device's, or the CPU's where the device sends the call to the host), every -0 kept", StoredNegativeZero),
        ("typed operands: Permute from bfloat16, float16, int8 and float8_e4m3 kept as stored into float32 (written and added: a recurrent layer's weights into the float32 Uᵀ its gradient reads) and between two storages of one such type gives the CPU's values bit for bit on the device: a float32 permutation never reads a stored type's words as floats", StoredPermute),
        ("typed operands: an RMS norm's gain kept as stored in every built-in type is read through its type where the norm reads it (alone, after a residual addition, with an offset): its float32 values' bits, on every device", StoredGainsInNorms),
        ("typed operands: a bias (added, and under gelu) and a layer norm's gain and shift (both, either) kept as stored in every built-in type are read through their type where the operation reads it (Vulkan: a value at a time, or a row's pattern blocks): their float32 values' bits, on every device", StoredRowOperands),
        ("typed operands: the queries' and keys' norms with the rotation over gains kept as stored (one tensor, the pair, the heads' pass) read each gain through its type: the float32 gain's bits where the pass reads the type in registers", StoredGainsInNormRope),
        ("typed operands: the queries' and keys' norm and rotation (RmsNormRope, and NormRopeHeads into a cache) over gains kept as stored in every built-in type of one value a block read each gain value through its type where the norm uses it: the float32 gains' bits, on the CPU", StoredGainsInHeadNorms),
        ("typed operands: on every device, the element-wise and row operations, the sums, Copy2D, ArgMax and the float32 product read an input of every built-in type through its type a chunk at a time (rows across its units, past two chunks): the same bits as on its values as float32", TypedInputsReadThroughTheirTypes),
        ("typed operands: values float32 cannot hold (float64, int64, int32, uint32, uint64) are computed in float64 by unary, binary, affine, the sums and the product, never narrowed (the float64 result rounded once); an operation without a float64 lane refuses them, naming itself", WideInputsInFloat64),
        ("typed operands: the 16-bit floats' native lane (bfloat16, float16 by their bits) reads every one of the 65,536 codes as the type's own read does, bit for bit, at once and in pieces of every length to 40 (each vector round and the tail), and Gather gives the same rows by either read", NativeKindLaneReads),
        ("typed operands: proof 4: no operation makes a wider copy of an operand: once warm, the managed bytes Unary, Sum, Softmax, Gather, MatMul and StoredMatMul allocate on an input of each built-in type stay below a quarter of the input's values as float32", NoWiderCopies),
        ("typed operands: the layout, grouped-norm, layer norm gradient, attention (a typed cache and query), image, CTC, top-k, routing, experts', loss, optimizer and cache-write operations read an input of every built-in type through its type where they read it (a row, a group's run, a plane, a block of keys, a strided view's window): the same bits as on its values as float32; a typed cache is written as its type writes it", TypedOperandsWhereRead),
        ("typed operands: sampling, the heads' norm and rotation, resizing (floats, and an 8-bit image as bytes) and the recurrent steps' typed weights (forward and back) give every built-in type's float32 values' bits; operands written in place (SGD's and Adam's parameters and moments, the cross-entropy's logits) hold the float32 results written through their type; views that are no plane (a product's operand, attention's cache, a cache's source) are read in place, typed or not, with their contiguous copies' bits", TypedOperandsInPlaceAndViews),
        ("typed operands: a view of a typed tensor is copied in its own type where its bytes move exactly (a transpose of a type of one value a block, rows of whole blocks of any type), never wider, and exp of the view gives its float32 values' bits", TypedViewsKeepTheirType),
        ("typed operands: float64 lanes beyond the first five (power, clamp, leaky ReLU, where, a transposed copy, a row's bias) and float64 tensors' gradients (element-wise, the sum, the product) keep values past float32's 24 bits exact, every result and gradient float64", WideLanesAndGradients),
        ("typed operands: an operation computed in float64 (an input of float64 or int64: sums, scaling, absolute values, the sum, the product) gives a float64 result, never rounded to float32", WideResultsStayWide),
        ("typed operands: the described lane multiplies codes under a level shared over a group of one-value blocks (int8 in groups of 32, 64, 96, 128 and 2048, a float32 scale after them; int8 and int16 rows under a float32 scale first) as their values read: within the int8 activations' rounding", SharedLevelProducts),
    ];

    // Every storage parameter a device's kernel declares it reads holding other words than float32's (ReadsStoredAttribute,
    // Backend.StoredReads): its operation run on the device with that operand stored (a value operand as bfloat16, an index
    // operand as int32 words, a cache as bfloat16 rows), every other operand float32's, and no host call. A declared operand
    // this test has no probe for fails, naming it, so a declaration and its probe come together.
    internal static void DeclaredStoredOperands(Device device)
    {
        var backend = device.Backend;
        if (device.Type == DeviceType.Cpu)
        {
            return;                                                          // the CPU reads every type itself: no declarations
        }

        var bf16 = Idrak.Abstraction.Types.BF16.Type;
        var i32 = Idrak.Abstraction.Types.I32.Type;
        var random = new Random(53);
        var held = new List<Tensor>();
        Storage Floats(int n, float low = -1f, float high = 1f)
        {
            var t = Tensor.From(Enumerable.Range(0, n).Select(_ => low + random.NextSingle() * (high - low)).ToArray(), [n], device);
            held.Add(t);
            return t.Storage;
        }

        Storage Values(int n, float low, float high, string operand, params string[] names)
        {
            if (!names.Contains(operand))
            {
                return Floats(n, low, high);
            }

            var t = Tensor.Stored(bf16, Enumerable.Range(0, n).Select(_ => low + random.NextSingle() * (high - low)).ToArray(), [n], device);
            held.Add(t);
            return t.Storage;
        }

        Storage Words(int[] ids, bool typed)
        {
            var t = typed ? Tensor.Stored(i32, ids.Select(i => (float)i).ToArray(), [ids.Length], device) : Tensor.From(ids.Select(i => (float)i).ToArray(), [ids.Length], device);
            held.Add(t);
            return t.Storage;
        }

        Storage Zeros(int n) => Floats(n, 0f, 0f);
        var conv = new ConvGeometry(1, 2, 5, 5, 3, 3, 1, 1, 1, 1);
        var probes = new Dictionary<string, Action<string>>(StringComparer.Ordinal)
        {
            ["AddRowVector"] = o => backend.AddRowVector(Floats(64), Values(16, -1, 1, o, "v"), Zeros(64), 4, 16),
            ["BiasGelu"] = o => backend.BiasGelu(Floats(64), Values(16, -1, 1, o, "bias"), Zeros(64), 64, 16),
            ["RmsNormAffine"] = o => backend.RmsNormAffine(Floats(64), Values(16, 0.5f, 1.5f, o, "gain"), Zeros(64), 4, 16, 1e-5f, 0f),
            ["AddRmsNormAffine"] = o => backend.AddRmsNormAffine(Floats(64), Floats(64), Zeros(64), Values(16, 0.5f, 1.5f, o, "gain"), Zeros(64), 4, 16, 1e-5f, 0f),
            // Rows of 32 values rotated by halves of 16 (half = cols / 2, as a model's heads have): a stored gain's reader takes
            // whole blocks of its values (16 for bfloat16 on Vulkan), and a typed cache's row is `cols` elements (stride = cols).
            ["RmsNormRope"] = o => backend.RmsNormRope(Floats(128), Values(32, 0.5f, 1.5f, o, "gain"), Floats(32), Floats(32), Words([0, 1], false), Zeros(128), 4, 32, 1e-5f, 0f, 2, 2, 16, false),
            ["RmsNormRopePair"] = o => backend.RmsNormRopePair(Floats(128), Values(32, 0.5f, 1.5f, o, "gain", "gain2"), Zeros(128), 4, 1e-5f, 0f, 2, Floats(64),
                Values(32, 0.5f, 1.5f, o, "gain", "gain2"), Zeros(64), 2, 1e-5f, 0f, 1, Floats(32), Floats(32), Words([0, 1], false), 32, 2, 16, false),
            ["NormRopeHeads"] = o =>
            {
                bool cache = o is "yk" or "yv";
                Storage Cache() => cache ? Values(4 * 32, 0, 0, "c", "c") : Zeros(4 * 32);
                Check(backend.NormRopeHeads(Floats(128), Floats(64), Floats(64), 1, 2, 2, 1, 32, Values(32, 0.5f, 1.5f, o, "gainQ", "gainK"), 1e-5f, 0f,
                    Values(32, 0.5f, 1.5f, o, "gainQ", "gainK"), 1e-5f, 0f, Floats(32), Floats(32), Words([0, 1], false), 16, false, Zeros(128), Cache(), Cache(),
                    Words([0], false), 4, 32), $"NormRopeHeads with {o} stored ran on the device (returned false)");
            },
            ["AddRmsNormAffineDigits"] = o =>
            {
                // The norm writing x's digits takes the layout a stored product reads (StoredXLayout over its settled lane): one
                // q8_0 product of 512 columns settles it, the tuners off so nothing is measured; no layout, no digits to write.
                if (Idrak.BuiltInTypes.All.Types.FirstOrDefault(t => string.Equals(t.Name, "q8_0", StringComparison.OrdinalIgnoreCase)) is not { } q8
                    || !backend.Reads(q8.Description))
                {
                    return;
                }

                const int M = 3, K = 512, N = 128;
                bool cudaTunes = Idrak.Gpu.Cuda.CudaBackend.Autotune, vulkanTunes = Idrak.Gpu.Vulkan.VulkanBackend.Autotune, hipTunes = Idrak.Gpu.Hip.HipBackend.Autotune;
                Idrak.Gpu.Cuda.CudaBackend.Autotune = Idrak.Gpu.Vulkan.VulkanBackend.Autotune = Idrak.Gpu.Hip.HipBackend.Autotune = false;
                try
                {
                    var weight = Tensor.Stored(q8, LaneBitsBytes(q8.Description, K, N, random), [N, K], device);
                    held.Add(weight);
                    backend.StoredMatMul(Floats(M * K), weight.Storage, Zeros(M * N), M, N, K);
                    if (backend.StoredXLayout(M, K, [(weight.Storage, N)]) is not { } layout)
                    {
                        return;
                    }

                    using var digits = backend.AddRmsNormAffineDigits(Floats(M * K), Floats(M * K), Zeros(M * K), Values(K, 0.5f, 1.5f, o, "gain"), Zeros(M * K), M, K, 1e-6f, 0f, layout);
                    Check(digits is not null, $"AddRmsNormAffineDigits with {o} stored wrote no digits (returned null)");
                }
                finally
                {
                    (Idrak.Gpu.Cuda.CudaBackend.Autotune, Idrak.Gpu.Vulkan.VulkanBackend.Autotune, Idrak.Gpu.Hip.HipBackend.Autotune) = (cudaTunes, vulkanTunes, hipTunes);
                }
            },
            ["LayerNormFused"] = o => backend.LayerNormFused(Floats(64), Values(16, 0.5f, 1.5f, o, "gamma", "beta"), Values(16, -1, 1, o, "gamma", "beta"), Zeros(64), 4, 16, 1e-5f),
            ["LayerNormTrain"] = o => backend.LayerNormTrain(Floats(64), Values(16, 0.5f, 1.5f, o, "gamma", "beta"), Values(16, -1, 1, o, "gamma", "beta"), Zeros(64), Zeros(8), 4, 16, 1e-5f),
            ["LayerNormBackward"] = o => backend.LayerNormBackward(Floats(64), Values(16, 0.5f, 1.5f, o, "gamma"), Floats(64), Floats(8, 0.5f, 1.5f), Zeros(64), null, null, 4, 16),
            ["GroupScaleShift"] = o => backend.GroupScaleShift(Floats(64), Values(4, 0.5f, 1.5f, o, "scale", "shift"), Values(4, -1, 1, o, "scale", "shift"), Zeros(64), 64, 4, 16, false),
            ["Convolution"] = o => backend.Convolution(Floats(50), Values(72, -1, 1, o, "weight", "bias"), Values(4, -1, 1, o, "bias"), Zeros(100), conv, 4, 1, ConvActivation.None),
            ["ConvolutionBackwardInput"] = o => backend.ConvolutionBackwardInput(Floats(100), Values(72, -1, 1, o, "weight"), Zeros(50), conv, 4, 1),
            ["BatchedMatMul"] = o => backend.BatchedMatMul(Floats(24), Values(40, -1, 1, o, "b"), Zeros(15), 1, 3, 5, 8, false, false, 0f),
            ["StoredMatMul"] = o => backend.StoredMatMul(Floats(32), Values(128, -1, 1, o, "weight"), Zeros(16), 2, 8, 16),
            ["StoredGradient"] = o => backend.StoredGradient(Floats(16), Values(128, -1, 1, o, "weight"), Zeros(32), 2, 8, 16),
            ["StoredMatMulAddRmsNorm"] = o => backend.StoredMatMulAddRmsNorm(Floats(16), Values(128, -1, 1, "weight", "weight"), Zeros(8), 1, 8, 16, Floats(8), Zeros(8),
                Values(8, 0.5f, 1.5f, o, "gain"), Zeros(8), 1e-5f, 0f),
            ["ExpertStoredMatMul"] = o => backend.ExpertStoredMatMul(Floats(48), Words([0, 2, 3], o == "offsets"), [Values(128, -1, 1, "w", "w"), Values(128, -1, 1, "w", "w")], Zeros(24), 3, 2, 16, 8),
            ["ExpertStoredGatedPair"] = o => backend.ExpertStoredGatedPair(Floats(48), Words([0, 2, 3], o == "offsets"),
                [(Values(128, -1, 1, "w", "w"), Values(128, -1, 1, "w", "w")), (Values(128, -1, 1, "w", "w"), Values(128, -1, 1, "w", "w"))], Zeros(24), 3, 2, 16, 8, 0),
            ["ExpertMatMul"] = o => backend.ExpertMatMul(Floats(48), Words([0, 2, 3], true), [(Floats(128), null), (Floats(128), null)], Zeros(24), 3, 16, 8),
            ["ExpertGatedPair"] = o => backend.ExpertGatedPair(Floats(48), Words([0, 2, 3], true),
                [(Floats(128), null, Floats(128), null), (Floats(128), null, Floats(128), null)], Zeros(24), 3, 16, 8, 0),
            ["Gather"] = o => backend.Gather(Values(160, -1, 1, o, "table"), Words([1, 4, 7], o == "indices"), Zeros(48), 3, 16, 10),
            ["OneHot"] = o => backend.OneHot(Words([1, 4, 7], o == "indices"), Zeros(30), 3, 10),
            ["ScatterAdd"] = o => backend.ScatterAdd(Floats(48), Words([1, 4, 7], o == "indices"), Zeros(160), 3, 16, 10),
            ["HistoryPush"] = o => backend.HistoryPush(Words([3, 5], o == "ids"), Words(new int[8], o == "history"), Words([0, 0], o == "length"), 2, 4),
            ["PenalizeRows"] = o => backend.PenalizeRows(Floats(20), Zeros(20), Words([1, 2, 3, 4, 5, 6, 7, 8], o == "history"), Words([4, 4], o == "length"), 2, 10, 10, 0, 4, 4, 1.1f, 0f, 0f),
            // The sampler's own ids (int32 words, Tensor.ZeroIndices) and statistics of 13 a row, whichever operand is the one declared.
            ["SampleRows"] = o => backend.SampleRows(Floats(20), Words([0, 0], true), Zeros(2 * 13), Words([0], o == "step"), 2, 10, 10, 0, 1f, 0, 1f, 0f, 7u),
            ["RouteTopK"] = o => backend.RouteTopK(Floats(12, 0f, 1f), Zeros(6), Words(new int[4], true), Words(new int[6], true), Words(new int[6], true), 3, 3, 2, true),
            ["LogSoftmaxTopK"] = o => backend.LogSoftmaxTopK(Floats(20), Zeros(4), Words(new int[4], o == "indices"), 2, 10, 2),
            // A permutation and a strided copy move words: int32 words on both sides (CpuBackend.PermutesWords), a bfloat16
            // view into bfloat16 (one type both sides), whichever operand is the one declared.
            ["Permute"] = o => backend.Permute(Words([.. Enumerable.Range(0, 32)], true), Words(new int[32], true), [4, 8], [1, 4], false),
            ["StridedCopy"] = o => backend.StridedCopy(Values(32, -1, 1, "s", "s"), 0, [4, 8], [1, 4], Values(32, 0, 0, "s", "s")),
        };

        var missing = new List<string>();
        var failed = new List<string>();
        int ran = 0;
        foreach (var field in typeof(Idrak.Abstraction.Operations.OperationIndex).GetFields(BindingFlags.Public | BindingFlags.Static))
        {
            if (field.Name == "Count" || field.GetValue(null) is not int index || backend.StoredReads(index) is var mask && (mask == 0 || mask == ulong.MaxValue))
            {
                continue;
            }

            var method = typeof(Backend).GetMethods(BindingFlags.Public | BindingFlags.Instance).FirstOrDefault(m => m.Name == field.Name && !m.Name.EndsWith("Kernel", StringComparison.Ordinal));
            string[] storages = method is null ? [] : [.. method.GetParameters().Where(p => p.ParameterType == typeof(Storage)).Select(p => p.Name!)];
            for (int bit = 0; bit < storages.Length; bit++)
            {
                if ((mask & (1UL << bit)) == 0)
                {
                    continue;
                }

                if (!probes.TryGetValue(field.Name, out var probe))
                {
                    missing.Add($"{field.Name}.{storages[bit]}");
                    continue;
                }

                long before = Idrak.Abstraction.Operations.Kernels.HostCalls(backend), routed = backend.StoredRoutes(index);
                try
                {
                    probe(storages[bit]);
                    backend.Synchronize();
                }
                catch (Exception e)
                {
                    failed.Add($"{field.Name}.{storages[bit]}: {e.Message}");
                    continue;
                }

                long hosted = Idrak.Abstraction.Operations.Kernels.HostCalls(backend) - before, sent = backend.StoredRoutes(index) - routed;
                if (hosted != 0 || sent != 0)
                {
                    failed.Add($"{field.Name} with {storages[bit]} stored took {hosted} host calls ({sent} sent there for a stored operand)");
                    continue;
                }

                ran++;
            }
        }

        if (backend.Copy2DReads != 0)
        {
            // Copy2D (plumbing, not an operation) declared on its device's copy: a bfloat16 block narrowed into bfloat16.
            long before = Idrak.Abstraction.Operations.Kernels.HostCalls(backend);
            backend.Copy2D(Values(32, -1, 1, "s", "s"), 2, 8, Values(16, 0, 0, "s", "s"), 0, 4, 4, 4, accumulate: false);
            backend.Synchronize();
            if (Idrak.Abstraction.Operations.Kernels.HostCalls(backend) != before)
            {
                failed.Add("Copy2D with bfloat16 operands took a host call");
            }
            else
            {
                ran++;
            }
        }

        foreach (var t in held)
        {
            t.Dispose();
        }

        Check(failed.Count == 0, $"{device}: declared stored operands that did not run on the device with no host call: {string.Join("; ", failed)}");
        Check(missing.Count == 0, $"{device}: declared stored operands with no probe in this test: {string.Join(", ", missing)}");
        Console.WriteLine($"    {device}: {ran} declared stored operands ran on the device, no host call");
    }

    // A learned position table kept as bfloat16 (PositionEmbedding: input + its rows, an element-wise add of a stored operand)
    // in a model saved and loaded through an IKW6 file (which keeps each tensor in its type): the device's outputs are the
    // CPU's bit for bit (a gather and one add each).
    internal static void StoredPositionTable(Device device)
    {
        const int Vocabulary = 11, Dim = 32, Positions = 8, Tokens = 6;
        var random = new Random(41);
        float[] words = [.. Enumerable.Range(0, Vocabulary * Dim).Select(_ => random.NextSingle() * 2 - 1)];
        float[] positions = [.. Enumerable.Range(0, Positions * Dim).Select(_ => random.NextSingle() * 2 - 1)];
        var bf16 = Idrak.Abstraction.Types.BF16.Type;
        Sequential Made(Device on, bool zero) => new()
        {
            Embedding.FromWeights(Tensor.From(zero ? new float[words.Length] : words, [Vocabulary, Dim], on)),
            new PositionEmbedding(Tensor.Stored(bf16, zero ? new float[positions.Length] : positions, [Positions, Dim], on)),
        };

        string folder = Path.Combine(Path.GetTempPath(), "idrak-stored-positions-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            using var noGrad = Autograd.NoGrad();
            using var saved = Made(Device.Cpu, zero: false);
            string path = Path.Combine(folder, "positions.ikw");
            saved.Save(path);
            using var loaded = Made(device, zero: true);
            loaded.Load(path);
            var table = loaded.Parameters().Concat(loaded.Buffers()).Single(t => t.Shape.SequenceEqual([Positions, Dim]));
            Check(table.Storage.Typed && table.Type.Name == bf16.Name, $"{device}: the loaded position table kept as {table.Type.Name}");
            float[] ids = [3, 1, 4, 1, 5, 9];
            using var hostIds = Tensor.From(ids, [1, Tokens], Device.Cpu);
            using var deviceIds = Tensor.From(ids, [1, Tokens], device);
            using var expected = saved.Forward(hostIds);
            using var got = loaded.Forward(deviceIds);
            float[] e = expected.ToArray(), g = got.ToArray();
            int wrong = Enumerable.Range(0, e.Length).FirstOrDefault(i => BitConverter.SingleToInt32Bits(e[i]) != BitConverter.SingleToInt32Bits(g[i]), -1);
            Check(e.Length == Tokens * Dim && wrong < 0,
                $"{device}: the outputs with a bfloat16 position table are the CPU's bit for bit (element {wrong}: {(wrong < 0 ? 0 : g[wrong]):R} against {(wrong < 0 ? 0 : e[wrong]):R})");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // Every value a type reads as -0 reads -0 on the device: each built-in type of one value a unit of one or two bytes with a
    // code it reads as -0 (every code of it in a table), and a block of 16 E2M1 codes under a float8_e4m3 scale with the
    // scale's codes 0x80 (-0), 0x00 and 0x38 (1). A gather of the rows against the type's own read, bit for bit; an RMS norm
    // over the codes as its gain against the norm over their float32 values (on the device, or on the host where the device
    // reads the type there).
    internal static void StoredNegativeZero(Device device)
    {
        using var noGrad = Autograd.NoGrad();
        int checkedTypes = 0;
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Unwritable is null && !CpuBackend.WideValues(t)
            && t.Description is { Values: 1, Group: 1, UnitBytes: 1 or 2 } d && d.Scales is null or { Count: 0 } && d.Mins is null or { Count: 0 }))
        {
            int unit = type.Description.UnitBytes, codes = 1 << (8 * unit);
            var bytes = new byte[codes * unit];
            for (int c = 0; c < codes; c++)
            {
                bytes[c * unit] = (byte)c;
                if (unit == 2)
                {
                    bytes[c * unit + 1] = (byte)(c >> 8);
                }
            }

            var values = new float[codes];
            type.Read(bytes, values);
            if (!values.Any(v => BitConverter.SingleToInt32Bits(v) == int.MinValue))
            {
                continue;
            }

            NegativeZeroCase(device, type, bytes, values, unit == 1 ? 16 : 256);
            checkedTypes++;
        }

        Check(checkedTypes >= 4, $"{checkedTypes} built-in types with a code read as -0 checked");
        var e4m3 = NumberType.Floating(4, 3, specials: FloatSpecials.AllOnesNaN);
        IElementType block = new DescribedOnly(new TypeDescription(16, 9, NumberType.Floating(2, 1, bias: 1, specials: FloatSpecials.None), [new CodePlane(0, 4, 2)],
            Scales: [new BlockScale(e4m3, 16, 8)]), "16 E2M1 codes under a float8_e4m3 scale");
        var blocks = new byte[6 * 9];
        for (int b = 0; b < 6; b++)
        {
            for (int k = 0; k < 8; k++)
            {
                blocks[9 * b + k] = (byte)(2 * k | (2 * k + 1) << 4);
            }

            blocks[9 * b + 8] = (b / 2) switch { 0 => 0x80, 1 => 0x00, _ => 0x38 };
        }

        var blockValues = new float[6 * 16];
        block.Read(blocks, blockValues);
        Check(blockValues.Any(v => BitConverter.SingleToInt32Bits(v) == int.MinValue), "the block type reads -0 under its scale's -0");
        NegativeZeroCase(device, block, blocks, blockValues, 32);
    }

    // `bytes` stored as `type` ([rows, dim], its values `values` as the type reads them): gathered on the device, and an RMS
    // norm over them as the gain of a row of ones.
    private static void NegativeZeroCase(Device device, IElementType type, byte[] bytes, float[] values, int dim)
    {
        static bool Same(float a, float b) => BitConverter.SingleToInt32Bits(a) == BitConverter.SingleToInt32Bits(b) || float.IsNaN(a) && float.IsNaN(b);
        int count = values.Length, rows = count / dim;
        using var table = Tensor.Stored(type, bytes, [rows, dim], device);
        using var ids = Tensor.From(Enumerable.Range(0, rows).Select(r => (float)r).ToArray(), [rows], device);
        using var gathered = Tensor.Zeros([rows, dim], device);
        device.Backend.Gather(table.Storage, ids.Storage, gathered.Storage, rows, dim, rows);
        var got = gathered.ToArray();
        int wrong = Enumerable.Range(0, count).FirstOrDefault(i => !Same(got[i], values[i]), -1);
        Check(wrong < 0, $"{type.Name} gathered on {device}: element {wrong} is {(wrong < 0 ? 0 : got[wrong]):R}, the type reads {(wrong < 0 ? 0 : values[wrong]):R}");

        using var gain = Tensor.Stored(type, bytes, [count], device);
        using var plain = Tensor.From(values, [count], device);
        using var hostPlain = Tensor.From(values, [count], Device.Cpu);
        using var ones = Tensor.From(Enumerable.Repeat(1f, count).ToArray(), [1, count], device);
        using var hostOnes = Tensor.From(Enumerable.Repeat(1f, count).ToArray(), [1, count], Device.Cpu);
        using var normed = ones.RmsNormAffine(gain, 1e-6f, 0f);
        using var expected = ones.RmsNormAffine(plain, 1e-6f, 0f);
        using var host = hostOnes.RmsNormAffine(hostPlain, 1e-6f, 0f);
        float[] n = normed.ToArray(), e = expected.ToArray(), h = host.ToArray();
        bool onDevice = Enumerable.Range(0, count).All(i => Same(n[i], e[i])), onHost = Enumerable.Range(0, count).All(i => Same(n[i], h[i]));
        int first = Enumerable.Range(0, count).FirstOrDefault(i => !Same(n[i], e[i]), -1);
        Check(onDevice || onHost, $"{type.Name} as an RMS norm's gain on {device}: element {first} is {(first < 0 ? 0 : n[first]):R}, over its float32 values {(first < 0 ? 0 : e[first]):R}");

        // The element-wise read (a chunk at a time through the type, or the host's where the device's kernel does not
        // declare it): x · 1 against the same product over its float32 values on the device or on the CPU, every -0 kept.
        using var flat = Tensor.Stored(type, bytes, [count], device);
        using var floats = Tensor.From(values, [count], device);
        using var unit = Tensor.From(Enumerable.Repeat(1f, count).ToArray(), [count], device);
        using var product = Tensor.Zeros([count], device);
        using var plainProduct = Tensor.Zeros([count], device);
        device.Backend.Binary(BinaryOp.Mul, flat.Storage, unit.Storage, product.Storage, count);
        device.Backend.Binary(BinaryOp.Mul, floats.Storage, unit.Storage, plainProduct.Storage, count);
        float[] times = product.ToArray(), plainTimes = plainProduct.ToArray();
        float[] hostTimes = [.. values.Select(v => v * 1f)];
        int off = Enumerable.Range(0, count).FirstOrDefault(i => !Same(times[i], plainTimes[i]) && !Same(times[i], hostTimes[i]), -1);
        Check(off < 0, $"{type.Name} times 1 on {device}: element {off} is {(off < 0 ? 0 : times[off]):R}, over its float32 values {(off < 0 ? 0 : plainTimes[off]):R}");
        int zero = Enumerable.Range(0, count).FirstOrDefault(i => BitConverter.SingleToInt32Bits(values[i]) == int.MinValue && BitConverter.SingleToInt32Bits(times[i]) != int.MinValue, -1);
        Check(zero < 0, $"{type.Name} times 1 on {device}: element {zero}, -0 as the type reads it, is {(zero < 0 ? 0 : times[zero]):R}");
    }

    // Permute from a stored type into float32, written and added (a recurrent layer's weights [H, 4H] into the float32 Uᵀ
    // its gradient reads), and into a storage of the same type: the CPU's values bit for bit on the device (a device whose
    // float32 permutation would read the type's words as floats takes the host's).
    internal static void StoredPermute(Device device)
    {
        var random = new Random(37);
        const int Rows = 70, Cols = 4 * 70, N = Rows * Cols;
        int[] shape = [Cols, Rows], strides = [1, Cols];
        foreach (var type in (IElementType[])[Idrak.Abstraction.Types.BF16.Type, Idrak.Abstraction.Types.F16.Type, Idrak.Abstraction.Types.I8.Type,
            Idrak.Abstraction.Types.F8E4M3.Type])
        {
            float[] values = [.. Enumerable.Range(0, N).Select(_ => (float)(random.NextDouble() * 4 - 2))];
            float[] start = [.. Enumerable.Range(0, N).Select(_ => (float)(random.NextDouble() * 2 - 1))];
            using var noGrad = Autograd.NoGrad();
            using var stored = Tensor.Stored(type, values, [N], device);
            using var hostStored = Tensor.Stored(type, values, [N], Device.Cpu);
            foreach (bool accumulate in new[] { false, true })
            {
                using var y = Tensor.From(start, [N], device);
                using var expected = Tensor.From(start, [N], Device.Cpu);
                device.Backend.Permute(stored.Storage, y.Storage, shape, strides, accumulate);
                CpuBackend.Instance.Permute(hostStored.Storage, expected.Storage, shape, strides, accumulate);
                Check(y.ToArray().AsSpan().SequenceEqual(expected.ToArray()), $"{type.Name} permuted into float32{(accumulate ? ", added" : "")} on {device}: the CPU's values");
            }

            using var copy = Tensor.Stored(type, new float[N], [N], device);
            using var hostCopy = Tensor.Stored(type, new float[N], [N], Device.Cpu);
            device.Backend.Permute(stored.Storage, copy.Storage, shape, strides, accumulate: false);
            CpuBackend.Instance.Permute(hostStored.Storage, hostCopy.Storage, shape, strides, accumulate: false);
            Check(copy.ToArray().AsSpan().SequenceEqual(hostCopy.ToArray()), $"{type.Name} permuted into {type.Name} on {device}: the CPU's values");
        }
    }

    // Every built-in type a gain can be written as (its values within float32's): an RMS norm over a gain kept as that type
    // gives bit for bit the norm over the same values as float32, alone and after a residual addition (each with an offset
    // added to the gain), for rows of whole fours and not, few rows and many.
    internal static void StoredGainsInNorms(Device device)
    {
        var random = new Random(31);
        int checkedTypes = 0;
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Unwritable is null && !CpuBackend.WideValues(t) && t.Native != NativeKind.Float32))
        {
            foreach (int cols in new[] { 512, 72 })
            {
                if (type.ByteCount(2L * cols) != 2 * type.ByteCount(cols) || type.Description.Values > cols || cols % type.Description.Values != 0)
                {
                    continue;
                }

                var values = Enumerable.Range(0, cols).Select(_ => (float)(random.NextDouble() * 2 - 0.5)).ToArray();
                using var stored = Tensor.Stored(type, values, [cols], device);
                var exact = stored.ToArray();
                using var gain = Tensor.From(exact, [cols], device);
                foreach (int rows in new[] { 1, 5 })
                {
                    var xs = Enumerable.Range(0, rows * cols).Select(_ => (float)(random.NextDouble() * 4 - 2)).ToArray();
                    var bs = Enumerable.Range(0, rows * cols).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
                    using var noGrad = Autograd.NoGrad();
                    using var x = Tensor.From(xs, [rows, cols], device);
                    using var b = Tensor.From(bs, [rows, cols], device);
                    // The float32 gain's bits on the device, or on the host where the device reads the type through the host.
                    using var hx = Tensor.From(xs, [rows, cols], Device.Cpu);
                    using var hb = Tensor.From(bs, [rows, cols], Device.Cpu);
                    using var hgain = Tensor.From(exact, [cols], Device.Cpu);
                    static bool Same(Tensor a, Tensor b) => a.ToArray().AsSpan().SequenceEqual(b.ToArray());
                    // CUDA reads every type its described lane reads on the device (a type of blocks through its plan, the
                    // rest a value at a time): the device's float32 gain's bits, nothing through the host.
                    // Vulkan reads every type its reader reads there in rows of whole pattern blocks (VulkanBackend.Gains.cs).
                    bool onDevice = device.Type == DeviceType.Cpu || device.Kind is "cuda" && Idrak.Gpu.Cuda.CudaBackend.DescribedReason(type.Description) is null
                        || device.Backend is Idrak.Gpu.Vulkan.VulkanBackend vulkan && vulkan.ReadsGain(type.Description, cols);
                    foreach (float offset in new[] { 0f, 1f })
                    {
                        using var trace = Idrak.Abstraction.Operations.Kernels.Trace(device.Backend);
                        using var got = x.RmsNormAffine(stored, 1e-6f, offset);
                        using var expected = x.RmsNormAffine(gain, 1e-6f, offset);
                        using var host = hx.RmsNormAffine(hgain, 1e-6f, offset);
                        Check(Same(got, expected) || !onDevice && Same(got, host), $"{type.Name}: [{rows}, {cols}] RMS norm, offset {offset}: the float32 gain's bits");
                        var (sum, normed) = Tensor.AddRmsNormAffine(x, b, stored, 1e-6f, offset);
                        var (sum2, normed2) = Tensor.AddRmsNormAffine(x, b, gain, 1e-6f, offset);
                        var (sum3, normed3) = Tensor.AddRmsNormAffine(hx, hb, hgain, 1e-6f, offset);
                        Check(Same(sum, sum2) && (Same(normed, normed2) || !onDevice && Same(normed, normed3)),
                            $"{type.Name}: [{rows}, {cols}] residual and RMS norm, offset {offset}: the float32 gain's bits");
                        long hostNorms = trace.HostCallsByOperation.GetValueOrDefault("RmsNormAffine") + trace.HostCallsByOperation.GetValueOrDefault("AddRmsNormAffine");
                        Check(!onDevice || device.Type == DeviceType.Cpu || hostNorms == 0, $"{type.Name}: [{rows}, {cols}] the norms read the gain on the device ({hostNorms} through the host)");
                        foreach (var t in new[] { sum, normed, sum2, normed2, sum3, normed3 })
                        {
                            t.Dispose();
                        }
                    }
                }

                checkedTypes++;
            }
        }

        Check(checkedTypes > 10, $"only {checkedTypes} type and width pairs checked");
        Console.WriteLine($"  {checkedTypes} stored gains: the float32 gain's bits");
    }

    // Every built-in type a bias or a layer norm's gain and shift can be written as: x + the bias, gelu of it, and the layer
    // norm over a stored gain and shift (both of one type, or one beside float32's words) give bit for bit the same
    // operations over the same values as float32, for rows of whole pattern blocks and not, few rows and many. Vulkan reads
    // every type its reader reads a value at a time (one value a unit), or in rows of whole pattern blocks: no host call.
    internal static void StoredRowOperands(Device device)
    {
        var random = new Random(37);
        int checkedTypes = 0, read = 0;
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Unwritable is null && !CpuBackend.WideValues(t) && t.Native != NativeKind.Float32))
        {
            foreach (int cols in new[] { 512, 72 })
            {
                if (type.ByteCount(2L * cols) != 2 * type.ByteCount(cols) || type.Description.Values > cols || cols % type.Description.Values != 0)
                {
                    continue;
                }

                float[] Draw(int n, double low, double high) => [.. Enumerable.Range(0, n).Select(_ => (float)(low + random.NextDouble() * (high - low)))];
                using var bias = Tensor.Stored(type, Draw(cols, -1.5, 1.5), [cols], device);
                using var gamma = Tensor.Stored(type, Draw(cols, -0.5, 1.5), [cols], device);
                using var beta = Tensor.Stored(type, Draw(cols, -1, 1), [cols], device);
                using var biasValues = Tensor.From(bias.ToArray(), [cols], device);
                using var gammaValues = Tensor.From(gamma.ToArray(), [cols], device);
                using var betaValues = Tensor.From(beta.ToArray(), [cols], device);
                using var biasHost = Tensor.From(bias.ToArray(), [cols], Device.Cpu);
                using var gammaHost = Tensor.From(gamma.ToArray(), [cols], Device.Cpu);
                using var betaHost = Tensor.From(beta.ToArray(), [cols], Device.Cpu);
                bool onDevice = device.Type == DeviceType.Cpu || device.Backend is Idrak.Gpu.Vulkan.VulkanBackend vulkan && vulkan.ReadsRowOperand(type.Description, cols);
                foreach (int rows in new[] { 1, 5 })
                {
                    var xs = Draw(rows * cols, -2, 2);
                    using var noGrad = Autograd.NoGrad();
                    using var x = Tensor.From(xs, [rows, cols], device);
                    using var hx = Tensor.From(xs, [rows, cols], Device.Cpu);
                    static bool Same(Tensor a, Tensor b) => a.ToArray().AsSpan().SequenceEqual(b.ToArray());
                    foreach (var (what, op) in new (string, Func<Tensor, Tensor?, Tensor?, Tensor?, Tensor>)[]
                    {
                        ("x + a stored bias", (t, v, _, _) => t + v!),
                        ("gelu(x + a stored bias)", (t, v, _, _) => t.BiasGelu(v!)),
                        ("layer norm, stored gain and shift", (t, _, g, b) => t.LayerNormFused(g!, b!, 1e-5f)),
                    })
                    {
                        foreach (int kept in what.StartsWith("layer", StringComparison.Ordinal) ? new[] { 3, 1, 2 } : new[] { 3 })
                        {
                            using var trace = Idrak.Abstraction.Operations.Kernels.Trace(device.Backend);
                            using var got = op(x, bias, (kept & 1) != 0 ? gamma : gammaValues, (kept & 2) != 0 ? beta : betaValues);
                            long hostCalls = trace.HostCallsByOperation.Values.Sum();
                            using var expected = op(x, biasValues, gammaValues, betaValues);
                            using var host = op(hx, biasHost, gammaHost, betaHost);
                            string name = $"{type.Name}: [{rows}, {cols}] {what}{(kept == 3 ? "" : kept == 1 ? " (the gain alone)" : " (the shift alone)")}";
                            Check(Same(got, expected) || !onDevice && Same(got, host), $"{name}: the float32 values' bits");
                            Check(!onDevice || device.Type == DeviceType.Cpu || hostCalls == 0, $"{name}: read on the device ({hostCalls} host calls)");
                            read += onDevice && device.Type != DeviceType.Cpu ? 1 : 0;
                        }
                    }
                }

                checkedTypes++;
            }
        }

        Check(checkedTypes > 10 && (device.Backend is not Idrak.Gpu.Vulkan.VulkanBackend || read > 0), $"only {checkedTypes} type and width pairs checked, {read} operations on the device");
        Console.WriteLine($"  {checkedTypes} stored biases, gains and shifts: the float32 values' bits{(device.Type == DeviceType.Cpu ? "" : $" ({read} operations read on the device)")}");
    }

    // The queries' and keys' norms with the rotation over gains kept as stored (RmsNormRope, RmsNormRopePair and the heads'
    // pass NormRopeHeads, whose block a head and warp a head the device measures): every built-in type a head's gain can be
    // written as, against the same operations over the float32 gain of its values on the same device: its bits where the
    // device reads the type in registers in the fused pass; within the rotation's rounding where it composes the passes.
    internal static void StoredGainsInNormRope(Device device)
    {
        var backend = device.Backend;
        var random = new Random(37);
        const int Cols = 64, Half = 32, Heads = 4, KvHeads = 2, Steps = 3, Positions = 8;
        int rows1 = Steps * Heads, rows2 = Steps * KvHeads, fused = 0, composed = 0, vulkanHeads = 0;
        float[] Values(int count, double low, double span) => [.. Enumerable.Range(0, count).Select(_ => (float)(low + random.NextDouble() * span))];
        using var cos = Tensor.From(Values(Positions * Half, -1, 2), [Positions, Half], device);
        using var sin = Tensor.From(Values(Positions * Half, -1, 2), [Positions, Half], device);
        using var positions = Tensor.From([5f, 6f, 7f], [Steps], device);
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Unwritable is null && !CpuBackend.WideValues(t) && t.Native != NativeKind.Float32))
        {
            if (type.ByteCount(2L * Cols) != 2 * type.ByteCount(Cols) || type.Description.Values > Cols || Cols % type.Description.Values != 0)
            {
                continue;
            }

            var values = Values(Cols, -0.5, 2);
            using var storedQ = Tensor.Stored(type, values, [Cols], device);
            using var storedK = Tensor.Stored(type, Values(Cols, -0.5, 2), [Cols], device);
            using var gainQ = Tensor.From(storedQ.ToArray(), [Cols], device);
            using var gainK = Tensor.From(storedK.ToArray(), [Cols], device);
            using var q = Tensor.From(Values(rows1 * Cols, -2, 4), [rows1, Cols], device);
            using var k = Tensor.From(Values(rows2 * Cols, -2, 4), [rows2, Cols], device);
            using var v = Tensor.From(Values(rows2 * Cols, -2, 4), [rows2, Cols], device);
            // The heads' pass reads a stored gain in registers on the CPU and CUDA, and on Vulkan where its reader reads the type
            // a value at a time (else it declines: its caller composes); Vulkan's norms read it (one tensor and the pair) where
            // its reader reads the type in whole pattern blocks of the rows and the rotated pairs.
            bool headsInRegisters = device.Type == DeviceType.Cpu || device.Kind is "cuda" && Idrak.Gpu.Cuda.DescribedPlan.ElementRead(type.Description) is not null
                || device.Backend is Idrak.Gpu.Vulkan.VulkanBackend reads && reads.ReadsOperand(type.Description);
            bool inRegisters = headsInRegisters;
            float worst = 0;
            bool Same(Tensor a, Tensor b, string what)
            {
                var (x, y) = (a.ToArray(), b.ToArray());
                float apart = x.Zip(y, (p, r) => MathF.Abs(p - r)).Max();
                worst = Math.Max(worst, apart);
                bool same = x.AsSpan().SequenceEqual(y);
                Check(same || !inRegisters && apart <= 1e-5f, $"{type.Name}: {what}: {(inRegisters ? "the float32 gain's bits" : "within the rotation's rounding")} ({apart} apart)");
                return same;
            }

            foreach (bool interleaved in new[] { false, true })
            {
                inRegisters = headsInRegisters || device.Backend is Idrak.Gpu.Vulkan.VulkanBackend vulkan && vulkan.ReadsGain(type.Description, Cols, Half, interleaved);
                using var y = Tensor.Empty([rows1, Cols], device, track: false);
                using var expected = Tensor.Empty([rows1, Cols], device, track: false);
                backend.RmsNormRope(q.Storage, storedQ.Storage, cos.Storage, sin.Storage, positions.Storage, y.Storage, rows1, Cols, 1e-6f, 1f, Heads, Steps, Half, interleaved);
                backend.RmsNormRope(q.Storage, gainQ.Storage, cos.Storage, sin.Storage, positions.Storage, expected.Storage, rows1, Cols, 1e-6f, 1f, Heads, Steps, Half, interleaved);
                Same(y, expected, $"RmsNormRope{(interleaved ? ", interleaved" : "")}");

                using var y2 = Tensor.Empty([rows2, Cols], device, track: false);
                using var expected2 = Tensor.Empty([rows2, Cols], device, track: false);
                backend.RmsNormRopePair(q.Storage, storedQ.Storage, y.Storage, rows1, 1e-6f, 0f, Heads, k.Storage, storedK.Storage, y2.Storage, rows2, 1e-5f, 0f, KvHeads,
                    cos.Storage, sin.Storage, positions.Storage, Cols, Steps, Half, interleaved);
                backend.RmsNormRopePair(q.Storage, gainQ.Storage, expected.Storage, rows1, 1e-6f, 0f, Heads, k.Storage, gainK.Storage, expected2.Storage, rows2, 1e-5f, 0f, KvHeads,
                    cos.Storage, sin.Storage, positions.Storage, Cols, Steps, Half, interleaved);
                Same(y, expected, "RmsNormRopePair's queries");
                Same(y2, expected2, "RmsNormRopePair's keys");

                using var yq = Tensor.Empty([rows1 * Cols], device, track: false);
                using var yk = Tensor.Empty([rows2 * Cols], device, track: false);
                using var yv = Tensor.Empty([rows2 * Cols], device, track: false);
                using var eq = Tensor.Empty([rows1 * Cols], device, track: false);
                using var ek = Tensor.Empty([rows2 * Cols], device, track: false);
                using var ev = Tensor.Empty([rows2 * Cols], device, track: false);
                bool heads = backend.NormRopeHeads(q.Storage, k.Storage, v.Storage, 1, Steps, Heads, KvHeads, Cols, storedQ.Storage, 1e-6f, 0f, storedK.Storage, 1e-6f, 0f,
                    cos.Storage, sin.Storage, positions.Storage, Half, interleaved, yq.Storage, yk.Storage, yv.Storage, null, Steps, Cols);
                bool headsExpected = backend.NormRopeHeads(q.Storage, k.Storage, v.Storage, 1, Steps, Heads, KvHeads, Cols, gainQ.Storage, 1e-6f, 0f, gainK.Storage, 1e-6f, 0f,
                    cos.Storage, sin.Storage, positions.Storage, Half, interleaved, eq.Storage, ek.Storage, ev.Storage, null, Steps, Cols);
                if (heads && headsExpected)
                {
                    Same(yq, eq, "NormRopeHeads' queries");
                    Same(yk, ek, "NormRopeHeads' keys");
                    Same(yv, ev, "NormRopeHeads' values");
                }

                Check(heads == headsExpected || !headsInRegisters, $"{type.Name}: the heads' pass over the stored gains {(heads ? "ran" : "did not run")}, over the float32 gains {(headsExpected ? "ran" : "did not")}");

                // Vulkan: every candidate of the heads' pass (a workgroup a head at each width and reduction, a team a head)
                // over the stored gains gives the float32 gains' bits by the same candidate.
                if (device.Backend is Idrak.Gpu.Vulkan.VulkanBackend lanes && headsInRegisters)
                {
                    try
                    {
                        foreach (int candidate in lanes.HeadRowCandidates)
                        {
                            Idrak.Gpu.Vulkan.VulkanBackend.HeadRowsLane = candidate;
                            Check(backend.NormRopeHeads(q.Storage, k.Storage, v.Storage, 1, Steps, Heads, KvHeads, Cols, storedQ.Storage, 1e-6f, 0f, storedK.Storage, 1e-6f, 0f,
                                cos.Storage, sin.Storage, positions.Storage, Half, interleaved, yq.Storage, yk.Storage, yv.Storage, null, Steps, Cols)
                                && backend.NormRopeHeads(q.Storage, k.Storage, v.Storage, 1, Steps, Heads, KvHeads, Cols, gainQ.Storage, 1e-6f, 0f, gainK.Storage, 1e-6f, 0f,
                                cos.Storage, sin.Storage, positions.Storage, Half, interleaved, eq.Storage, ek.Storage, ev.Storage, null, Steps, Cols), $"{type.Name}: the heads' pass by candidate {candidate:x8} runs");
                            Same(yq, eq, $"NormRopeHeads' queries by candidate {candidate:x8}");
                            Same(yk, ek, $"NormRopeHeads' keys by candidate {candidate:x8}");
                            Same(yv, ev, $"NormRopeHeads' values by candidate {candidate:x8}");
                            vulkanHeads++;
                        }
                    }
                    finally
                    {
                        Idrak.Gpu.Vulkan.VulkanBackend.HeadRowsLane = null;
                    }
                }
            }

            if (inRegisters)
            {
                fused++;                                                         // the last rotation order's reading
            }
            else
            {
                composed++;
            }
        }

        Check(fused > 3 || device.Type != DeviceType.Cpu && device.Kind is not ("cuda" or "vulkan"), $"only {fused} types read in registers");
        Console.WriteLine($"  {fused} stored gains' types in the fused passes (the float32 gain's bits), {composed} composed"
            + (device.Backend is Idrak.Gpu.Vulkan.VulkanBackend ? $"; the heads' pass over stored gains by each candidate: {vulkanHeads} runs with the float32 gains' bits" : ""));
    }

    // The queries' and keys' RMS norm and rotation over a gain kept as stored (each type of one value a block): the CPU reads
    // each gain value through its type where the norm's step uses it, never into a buffer; the bits of the float32 gains.
    internal static void StoredGainsInHeadNorms(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // the CPU's kernels; the devices' in StoredGainsInNorms
        }

        var random = new Random(37);
        const int Heads = 3, Kv = 1, Cols = 24, Half = 8, Steps = 2, Capacity = 4;
        float[] Draw(int n, double low, double high) => [.. Enumerable.Range(0, n).Select(_ => (float)(low + random.NextDouble() * (high - low)))];
        using var cos = Tensor.From(Draw(8 * Half, -1, 1), [8, Half], device);
        using var sin = Tensor.From(Draw(8 * Half, -1, 1), [8, Half], device);
        using var positions = Tensor.Indices([3, 6], device);
        int checkedTypes = 0;
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Unwritable is null && !CpuBackend.WideValues(t) && t.Native != NativeKind.Float32 && t.Description.UnitValues == 1))
        {
            using var noGrad = Autograd.NoGrad();
            using var storedQ = Tensor.Stored(type, Draw(Cols, -0.5, 1.5), [Cols], device);
            using var storedK = Tensor.Stored(type, Draw(Cols, -0.5, 1.5), [Cols], device);
            using var gainQ = Tensor.From(storedQ.ToArray(), [Cols], device);
            using var gainK = Tensor.From(storedK.ToArray(), [Cols], device);
            using var rows = Tensor.From(Draw(Steps * Heads * Cols, -2, 2), [1, Steps, Heads, Cols], device);
            foreach (bool interleaved in new[] { false, true })
            {
                using var got = rows.RmsNormRope(storedQ, 1e-6f, 0.5f, cos, sin, positions, Half, interleaved);
                using var expected = rows.RmsNormRope(gainQ, 1e-6f, 0.5f, cos, sin, positions, Half, interleaved);
                Check(SameBits(got.ToArray(), expected.ToArray()), $"{type.Name}: RmsNormRope over a stored gain, interleaved {interleaved}: not the float32 gain's bits");
            }

            // NormRopeHeads: [1, steps, heads·cols] queries and [1, steps, kv·cols] keys and values into [1, heads, steps, cols]
            // and a cache [1, kv, capacity, cols].
            using var q = Tensor.From(Draw(Steps * Heads * Cols, -2, 2), [Steps * Heads * Cols], device);
            using var k = Tensor.From(Draw(Steps * Kv * Cols, -2, 2), [Steps * Kv * Cols], device);
            using var v = Tensor.From(Draw(Steps * Kv * Cols, -2, 2), [Steps * Kv * Cols], device);
            float[] Heads2(Tensor gq, Tensor gk)
            {
                using var yq = Tensor.Zeros([Heads * Steps * Cols], device);
                using var yk = Tensor.Zeros([Kv * Capacity * Cols], device);
                using var yv = Tensor.Zeros([Kv * Capacity * Cols], device);
                Check(device.Backend.NormRopeHeads(q.Storage, k.Storage, v.Storage, 1, Steps, Heads, Kv, Cols, gq.Storage, 1e-6f, 0f, gk.Storage, 1e-5f, 1f, cos.Storage,
                    sin.Storage, positions.Storage, Half, false, yq.Storage, yk.Storage, yv.Storage, null, Capacity, Cols), "NormRopeHeads runs on the CPU");
                return [.. yq.ToArray(), .. yk.ToArray(), .. yv.ToArray()];
            }

            Check(SameBits(Heads2(storedQ, storedK), Heads2(gainQ, gainK)), $"{type.Name}: NormRopeHeads over stored gains: not the float32 gains' bits");
            Check(SameBits(Heads2(storedQ, gainK), Heads2(gainQ, gainK)), $"{type.Name}: NormRopeHeads over a stored queries' gain and a float32 keys' one: not the float32 gains' bits");
            checkedTypes++;
        }

        Check(checkedTypes >= 8, $"only {checkedTypes} types checked");
        Console.WriteLine($"  {checkedTypes} types: the heads' norms over stored gains give the float32 gains' bits");
    }

    // int8 codes in groups of `group` one-value blocks, a float32 scale over the group after its codes (a shared level).
    private static TypeDescription GroupedInt8(int group) => new(1, 1, NumberType.Integer(8, signed: true), [new CodePlane(0, 8, 1)],
        Scales: [new BlockScale(NumberType.Floating(8, 23), group, group)], Group: group, GroupBytes: group + 4);

    private sealed class DescribedOnly(TypeDescription description, string name) : IElementType
    {
        public TypeDescription Description { get; } = description;

        public string Name { get; } = name;
    }

    internal static void SharedLevelProducts(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var random = new Random(21);
        var cases = new List<(IElementType Type, int K)>();
        foreach (int group in new[] { 32, 64, 96, 128, 2048 })
        {
            var grouped = new DescribedOnly(GroupedInt8(group), $"int8 groups of {group}, a float32 scale after them");
            cases.Add((grouped, group == 2048 ? 2048 : 384));
            cases.Add((grouped, group == 2048 ? 4096 : 768));
        }

        cases.Add((Idrak.Abstraction.Types.I8.Type.ForRow(96), 96));
        cases.Add((Idrak.Abstraction.Types.I16.Type.ForRow(96), 96));
        cases.Add((Idrak.Abstraction.Types.I16.Type.ForRow(2048), 2048));
        var wrong = new List<string>();
        foreach (var (type, k) in cases)
        {
            const int M = 3, N = 7;
            var w = new float[N * k];
            for (int i = 0; i < w.Length; i++)
            {
                w[i] = (float)(Math.Pow(10, random.NextDouble() * 2 - 1) * (random.NextDouble() * 2 - 1));
            }

            using var scope = new TensorScope();
            var weight = Tensor.Stored(type, w, [N, k], Device.Cpu);
            var values = weight.ToArray();
            var xs = RandomArray(random, M * k);
            var x = Tensor.From(xs, [M, k], Device.Cpu);
            var y = Tensor.Zeros([M, N], Device.Cpu);
            Device.Cpu.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, M, N, k);
            var product = y.ToArray();
            double worst = 0;
            for (int i = 0; i < M; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    double reference = 0, magnitude = 0;
                    for (int p = 0; p < k; p++)
                    {
                        reference += (double)xs[i * k + p] * values[j * k + p];
                        magnitude += Math.Abs((double)xs[i * k + p] * values[j * k + p]);
                    }

                    worst = Math.Max(worst, Math.Abs(product[i * N + j] - reference) / magnitude);
                }
            }

            string? route = CpuBackend.DescribedRoute(type.Description, k);
            Console.WriteLine($"  {type.Name}, rows of {k}: {route ?? "the default product"}, worst error {worst:0.0e+0} of the magnitudes");
            if (!(worst < 5e-3) || route is null)
            {
                wrong.Add($"{type.Name} ({route ?? "not read by the described lane"}): worst error {worst}");
            }
        }

        Check(wrong.Count == 0, string.Join("; ", wrong));
    }

    // The built-in types the encoder writes whose values float32 holds (the float32 path), and those it does not (float64).
    private static IEnumerable<IElementType> TypedWritable(bool wide) =>
        BuiltInTypes.All.Types.Where(t => t.Unwritable is null && CpuBackend.WideValues(t) == wide && t.Native != NativeKind.Float32);

    // A typed storage of `count` values written as `type` from values in [-2, 2] (their read values as float32 too).
    private static (Tensor Typed, Tensor Plain) TypedPair(IElementType type, int count, int seed)
    {
        var random = new Random(seed);
        var values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = random.NextSingle() * 4f - 2f;
        }

        var typed = Tensor.Stored(type, values, [count], Device.Cpu);
        return (typed, Tensor.From(typed.ToArray(), [count], Device.Cpu));
    }

    // Runs `op` on the typed input and on its values as float32 into outputs of `outputs` floats: the same bits.
    private static void SameOnTyped(string what, Tensor typed, Tensor plain, int outputs, Action<Storage, Storage> op)
    {
        var backend = Device.Cpu.Backend;
        var a = backend.Allocate(Math.Max(1, outputs), zeroed: true);
        var b = backend.Allocate(Math.Max(1, outputs), zeroed: true);
        try
        {
            op(typed.Storage, a);
            op(plain.Storage, b);
            var (x, y) = (new float[outputs], new float[outputs]);
            backend.Download(a, x);
            backend.Download(b, y);
            int at = Enumerable.Range(0, outputs).FirstOrDefault(i => BitConverter.SingleToInt32Bits(x[i]) != BitConverter.SingleToInt32Bits(y[i]), -1);
            Check(at < 0, $"{what}: output {at} is {(at < 0 ? 0 : x[at])} from the typed input, {(at < 0 ? 0 : y[at])} from its values as float32");
        }
        finally
        {
            a.Release();
            b.Release();
        }
    }

    internal static void TypedInputsReadThroughTheirTypes(Device device)
    {
        // On every device: an input of every built-in type gives the device's own bits over its values as float32 where
        // the device reads the type in its kernel, or the CPU's over the typed input where the device sends the operation
        // to the host (Backend's wrappers: a kernel that does not declare the operand, ReadsStoredAttribute); never its
        // words read as floats.
        const int Cols = 300, Rows = 134, Count = Rows * Cols;                       // rows across units; past two chunks
        var backend = device.Backend;
        var host = Device.Cpu.Backend;
        int checkedTypes = 0;
        foreach (var type in TypedWritable(wide: false))
        {
            using var scope = new TensorScope();
            var (hostTyped, hostPlain) = TypedPair(type, Count, 7);
            using var typed = Tensor.Stored(type, hostTyped.ToBytes(), [Count], device);         // its bytes as the CPU's
            using var plain = Tensor.From(hostPlain.ToArray(), [Count], device);
            float[] others = RandomArray(new Random(8), Count), gains = RandomArray(new Random(9), Cols);
            using var other = Tensor.From(others, [Count], device);
            using var gain = Tensor.From(gains, [Cols], device);
            var hostOther = Tensor.From(others, [Count], Device.Cpu);
            var hostGain = Tensor.From(gains, [Cols], Device.Cpu);
            string name = $"{type.Name} on {device}";
            void Same(string what, int outputs, Action<Backend, Storage, Storage, Storage, Storage> op) =>
                SameOnDevice(what, backend, host, typed.Storage, plain.Storage, hostTyped.Storage, outputs, (b, x, y) =>
                    op(b, x, y, ReferenceEquals(b, host) ? hostOther.Storage : other.Storage, ReferenceEquals(b, host) ? hostGain.Storage : gain.Storage));
            Same($"{name}: unary exp", Count, (b, x, y, _, _) => b.Unary(UnaryOp.Exp, x, y, Count));
            Same($"{name}: unary SiLU", Count, (b, x, y, _, _) => b.Unary(UnaryOp.Silu, x, y, Count));
            Same($"{name}: binary add", Count, (b, x, y, o, _) => b.Binary(BinaryOp.Add, x, o, y, Count));
            Same($"{name}: binary maximum (typed second)", Count, (b, x, y, o, _) => b.Binary(BinaryOp.Maximum, o, x, y, Count));
            Same($"{name}: affine", Count, (b, x, y, _, _) => b.Affine(x, y, Count, 1.5f, -0.25f));
            Same($"{name}: sum", 1, (b, x, y, _, _) => b.Sum(x, y, Count, 0.5f));
            Same($"{name}: sum of squares", 1, (b, x, y, _, _) => b.SumSquares(x, y, Count));
            Same($"{name}: softmax", Count, (b, x, y, _, _) => b.Softmax(x, y, Rows, Cols, false));
            Same($"{name}: RMS norm with a gain", Count, (b, x, y, _, g) => b.RmsNormAffine(x, g, y, Rows, Cols, 1e-6f, 0f));
            Same($"{name}: layer norm", Count, (b, x, y, _, g) => b.LayerNormFused(x, g, g, y, Rows, Cols, 1e-5f));
            Same($"{name}: row vector", Count, (b, x, y, _, g) => b.AddRowVector(x, g, y, Rows, Cols));
            Same($"{name}: arg max", Rows, (b, x, y, _, _) => b.ArgMax(x, y, Rows, Cols));
            Same($"{name}: copy 2d (a narrowed block)", 40 * 17, (b, x, y, _, _) => b.Copy2D(x, 3 * Cols + 5, Cols, y, 0, 17, 40, 17, false));
            Same($"{name}: the product, B typed", 3 * Cols, (b, x, y, o, _) => b.MatMul(o, x, y, 3, Cols, Rows, false, false, 0f));
            Same($"{name}: the product, B typed and transposed", 3 * Rows, (b, x, y, o, _) => b.MatMul(o, x, y, 3, Rows, Cols, false, true, 0f));
            Same($"{name}: the product, A typed", Rows * 5, (b, x, y, o, _) => b.MatMul(x, o, y, Rows, 5, Cols, false, false, 0f));
            checkedTypes++;
        }

        Check(checkedTypes >= 10, $"{checkedTypes} built-in types checked");
    }

    // `op` on `backend` over the typed input and over its values as float32, into outputs of `outputs` floats: the same
    // bits, or (the device sent the typed call to the host) the CPU's bits over the typed input (`hostTyped` on `host`).
    private static void SameOnDevice(string what, Backend backend, Backend host, Storage typed, Storage plain, Storage hostTyped, int outputs,
        Action<Backend, Storage, Storage> op)
    {
        float[] Run(Backend b, Storage x)
        {
            var y = b.Allocate(Math.Max(1, outputs), zeroed: true);
            try
            {
                op(b, x, y);
                var values = new float[outputs];
                b.Download(y, values);
                return values;
            }
            finally
            {
                y.Release();
            }
        }

        static bool Equal(float[] p, float[] q) => p.Zip(q).All(z => BitConverter.SingleToInt32Bits(z.First) == BitConverter.SingleToInt32Bits(z.Second));
        float[] got = Run(backend, typed), floats = Run(backend, plain);
        if (Equal(got, floats))
        {
            return;
        }

        float[] cpu = Run(host, hostTyped);
        int at = Enumerable.Range(0, outputs).FirstOrDefault(i => BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(cpu[i]), -1);
        Check(at < 0, $"{what}: output {at} is {(at < 0 ? 0 : got[at])} from the typed input, {(at < 0 ? 0 : floats[at])} from its values as float32 on the device, {(at < 0 ? 0 : cpu[at])} on the CPU");
    }

    internal static void WideInputsInFloat64(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var backend = Device.Cpu.Backend;
        using var scope = new TensorScope();
        foreach (var type in TypedWritable(wide: true))
        {
            // Values float32 does not hold: (2^b + 1) and −2^b (their sum 1; 0 where they were narrowed first), b = 40, or 30
            // for a 32-bit integer.
            var code = type.Description.Code;
            double Big = code.Kind == NumberKind.Integer && code.Bits <= 32 ? 1073741824d : 1099511627776d;
            bool signed = code.Signed;
            double low = signed ? -Big : 0, high = Big + 1;
            var bytes = new byte[type.ByteCount(2)];
            type.Write([high, low], bytes);
            var x = Tensor.Stored(type, bytes, [2], Device.Cpu);
            var y = Tensor.Empty([2], Device.Cpu);
            var one = Tensor.Empty([1], Device.Cpu);
            backend.Sum(x.Storage, one.Storage, 2, 1f);
            float expected = (float)(high + low);
            Check(one.ToArray()[0] == expected, $"{type.Name}: the sum of (2^40 + 1) and {low} is {one.ToArray()[0]}, {expected} in float64 (never narrowed)");
            backend.Affine(x.Storage, y.Storage, 2, 1f, (float)-Big);
            Check(y.ToArray()[0] == 1f, $"{type.Name}: affine x − 2^40 of 2^40 + 1 is {y.ToArray()[0]}, 1 in float64");
            var minus = Tensor.From([(float)-Big, 0f], [2], Device.Cpu);
            backend.Binary(BinaryOp.Add, x.Storage, minus.Storage, y.Storage, 2);
            Check(y.ToArray()[0] == 1f, $"{type.Name}: binary (2^40 + 1) + (−2^40) is {y.ToArray()[0]}, 1 in float64");
            var ones = Tensor.From([1f, 1f], [1, 2], Device.Cpu);
            var product = Tensor.Empty([1], Device.Cpu);
            backend.MatMul(ones.Storage, x.Storage, product.Storage, 1, 1, 2, false, false, 0f);
            Check(product.ToArray()[0] == expected, $"{type.Name}: the product [1 1] · [2^40 + 1, {low}] is {product.ToArray()[0]}, {expected} in float64");
            backend.Unary(UnaryOp.Abs, x.Storage, y.Storage, 2);
            Check(y.ToArray()[0] == (float)high, $"{type.Name}: |2^40 + 1| rounded once");
            var refused = Refusal(() => backend.Softmax(x.Storage, y.Storage, 1, 2, false));
            Check(refused?.Contains("never narrows", StringComparison.Ordinal) == true && refused.Contains("Softmax", StringComparison.Ordinal),
                $"{type.Name}: softmax (no float64 lane) refuses, naming itself: {refused ?? "ran"}");
        }

        static string? Refusal(Action run)
        {
            try
            {
                run();
                return null;
            }
            catch (NotSupportedException e)
            {
                return e.Message;
            }
        }
    }

    internal static void NativeKindLaneReads(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Native is NativeKind.BFloat16 or NativeKind.Float16))
        {
            var codes = new ushort[65536];
            for (int c = 0; c < codes.Length; c++)
            {
                codes[c] = (ushort)c;
            }

            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(codes.AsSpan()).ToArray();
            var expected = new float[codes.Length];
            type.Read(bytes, expected);
            var actual = new float[codes.Length];
            CpuBackend.NativeRead(type, codes, actual);

            int at = Enumerable.Range(0, codes.Length).FirstOrDefault(i => BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]), -1);
            Check(at < 0, $"{type.Name}: code 0x{(at < 0 ? 0 : at):X4} reads 0x{(at < 0 ? 0 : BitConverter.SingleToInt32Bits(actual[at])):X8} by the kind's lane, 0x{(at < 0 ? 0 : BitConverter.SingleToInt32Bits(expected[at])):X8} by the type's read");

            // The same codes read in pieces of every length to 40, then 333 and 1000, over and over (each vector round and the
            // tail, a NaN anywhere in them): the same bits.
            int[] lengths = [.. Enumerable.Range(1, 40), 333, 1000];
            var pieces = new float[codes.Length];
            for (int from = 0, p = 0; from < codes.Length; p = (p + 1) % lengths.Length)
            {
                int n = Math.Min(lengths[p], codes.Length - from);
                CpuBackend.NativeRead(type, codes.AsSpan(from, n), pieces.AsSpan(from, n));
                from += n;
            }

            at = Enumerable.Range(0, codes.Length).FirstOrDefault(i => BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(pieces[i]), -1);
            Check(at < 0, $"{type.Name}: code 0x{(at < 0 ? 0 : at):X4} reads 0x{(at < 0 ? 0 : BitConverter.SingleToInt32Bits(pieces[at])):X8} by the kind's lane in pieces, 0x{(at < 0 ? 0 : BitConverter.SingleToInt32Bits(expected[at])):X8} by the type's read");

            // Gather over a table of the type: the same rows by either read.
            using var scope = new TensorScope();
            var table = Tensor.Stored(type, bytes, [256, 256], Device.Cpu);
            var ids = Tensor.Indices([0, 5, 127, 200, 255, 3], Device.Cpu);
            var rows = new float[2][];
            foreach (bool native in new[] { false, true })
            {
                CpuBackend.ForcedNativeRead = native;
                try
                {
                    rows[native ? 1 : 0] = table.EmbeddingLookup(ids).ToArray();
                }
                finally
                {
                    CpuBackend.ForcedNativeRead = null;
                }
            }

            Check(rows[0].Select(BitConverter.SingleToInt32Bits).SequenceEqual(rows[1].Select(BitConverter.SingleToInt32Bits)), $"{type.Name}: Gather's rows by either read");
        }
    }

    internal static void NoWiderCopies(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        const int Cols = 512, Rows = 128, Count = Rows * Cols;
        var backend = Device.Cpu.Backend;
        var report = new List<string>();
        foreach (var type in TypedWritable(wide: false))
        {
            using var scope = new TensorScope();
            var (typed, _) = TypedPair(type, Count, 11);
            var y = Tensor.Empty([Count], Device.Cpu);
            var x = Tensor.From(RandomArray(new Random(12), 4 * Cols), [4, Cols], Device.Cpu);
            var ids = Tensor.Indices([0, 7, 64, 127], Device.Cpu);
            long bound = (long)Count * sizeof(float) / 4;
            foreach (var (name, run) in new (string, Action)[]
                     {
                         ("Unary", () => backend.Unary(UnaryOp.Exp, typed.Storage, y.Storage, Count)),
                         ("Sum", () => backend.Sum(typed.Storage, y.Storage, Count, 1f)),
                         ("Softmax", () => backend.Softmax(typed.Storage, y.Storage, Rows, Cols, false)),
                         ("Gather", () => backend.Gather(typed.Storage, ids.Storage, y.Storage, 4, Cols, Rows)),
                         ("MatMul", () => backend.MatMul(x.Storage, typed.Storage, y.Storage, 4, Rows, Cols, false, true, 0f)),
                         ("StoredMatMul", () => backend.StoredMatMul(x.Storage, typed.Storage, y.Storage, 4, Rows, Cols)),
                     })
            {
                run();
                run();                                                                // warm: measured, compiled, buffers made
                long least = long.MaxValue;
                for (int round = 0; round < 3; round++)
                {
                    long before = GC.GetTotalAllocatedBytes(precise: true);
                    run();
                    least = Math.Min(least, GC.GetTotalAllocatedBytes(precise: true) - before);
                }

                report.Add($"{type.Name} {name} {least} B");
                Check(least < bound, $"{type.Name}: {name} allocated {least} bytes once warm, a wider copy of the input being {(long)Count * sizeof(float)} (bound {bound})");
            }
        }

        Console.WriteLine($"  proof 4, bytes allocated once warm (input {Count} values, {(long)Count * sizeof(float)} B as float32): {string.Join("; ", report)}");
    }
}
