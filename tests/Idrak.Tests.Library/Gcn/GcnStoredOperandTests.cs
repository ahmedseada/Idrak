// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's kernels over operands kept as stored in a per-element type (GcnKernels.StoredOperands.cs, plan A3), run by the GCN
// interpreter: a bias, a norm's gain, gamma and beta of bfloat16, float16, float8_e4m3 (through its table), int8 and
// uint16, each read through its type in registers. Each kernel gives the float32 kernel's bits over the values the
// operand holds as its type reads them, and the CPU's operation over the stored operand within the kernels' tolerance.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] GcnStoredOperandGroup =
    [
        ("gcn kernels: stored operands: a bias, a norm's gain, gamma and beta kept as bfloat16, float16, float8_e4m3 (through its table), int8 or uint16 read through their type in registers (HipTypePlan's element read, GcnKernels.StoredOperands): add_rowvec, bias_gelu, rms_norm_affine, layernorm fused, train and backward, the product by a stored B (matmul_stored_f32, B and Bᵀ, batched), the convolutions over stored filters (depthwise and the implicit products on both tiles, forward with a bias of the filters' type, a float32 bias and none, and the input gradient) group_scale_shift over a stored scale and shift, the recurrent kernels (a GRU cell's stored candidate bias; the LSTM and GRU step and sequence kernels over stored weights, a GRU's candidate bias of their type or float32), the decoding norms' stored gains (add_rms_norm_affine, rms_norm_rope, rms_norm_rope2, norm_rope_heads into float32 rows and into a float16, bfloat16 or int8 cache), and permute_f32 from a stored source into float32 (written and added) give the float32 kernel's bits over the values as the type reads them, and the CPU's operation over the stored operand within the row kernels' tolerance, on gfx906, gfx1030 and gfx1100 (the main loop and the tail); a type of blocks (q8_0) has no element read", GcnStoredOperands),
    ];

    internal static void GcnStoredOperands(Device device)
    {
        if (!FirstRun(nameof(GcnStoredOperands)))
        {
            return;
        }

        _ = device;
        Check(GcnKernels.ElementRead.Of(HipTypePlan.Of(Idrak.Types.Q8_0.Type.Description!)) is null, "q8_0 (blocks under a scale): no element read, the host's");
        (IElementType Type, float Low, float High)[] types =
        [
            (Idrak.Abstraction.Types.BF16.Type, -3f, 3f), (Idrak.Abstraction.Types.F16.Type, -3f, 3f), (Idrak.Abstraction.Types.F8E4M3.Type, -3f, 3f),
            (Idrak.Abstraction.Types.I8.Type, -100f, 100f), (Idrak.Abstraction.Types.U16.Type, 0f, 3000f),
        ];
        var random = new Random(73);
        int checkedCases = 0;
        foreach (string target in (string[])["gfx906", "gfx1030", "gfx1100"])
        {
            var isa = GcnIsaVersion.Parse(target);
            foreach (var (type, low, high) in types)
            {
                var read = GcnKernels.ElementRead.Of(HipTypePlan.Of(type.Description!));
                Check(read is not null, $"{type.Name}: an element read");
                for (int which = 0; which < GcnKernels.StoredOperandNames.Length; which++)
                {
                    StoredOperandCase(isa, type, read!, which, low, high, random);
                    checkedCases++;
                }
            }
        }

        Console.WriteLine($"    {checkedCases} kernels over stored operands: the float32 kernel's bits, the CPU's within tolerance");
    }

    // One kernel over a stored operand on `isa`: against the float32 kernel over its values, and against the CPU.
    private static void StoredOperandCase(GcnIsaVersion isa, IElementType type, GcnKernels.ElementRead read, int which, float low, float high, Random random)
    {
        if (which >= GcnKernels.StoredDepthwise && which < GcnKernels.StoredGroupScaleShift)
        {
            StoredConvolutionCase(isa, type, read, which, low, high, random);
            return;
        }

        if (which == GcnKernels.StoredPermute)
        {
            StoredPermuteCase(isa, type, read, low, high, random);
            return;
        }

        if (which >= GcnKernels.StoredAddRmsNormAffine)
        {
            StoredDecodingCase(isa, type, read, which, low, high, random);
            return;
        }

        if (which >= GcnKernels.StoredGruCell)
        {
            StoredRecurrentCase(isa, type, read, which, low, high, random);
            return;
        }

        if (which == GcnKernels.StoredGroupScaleShift)
        {
            StoredGroupCase(isa, type, read, low, high, random);
            return;
        }

        if (which == GcnKernels.StoredMatMul)
        {
            foreach (bool transposed in (bool[])[false, true])
            {
                StoredProductCase(isa, type, read, transposed, low, high, random);
            }

            return;
        }

        string name = GcnKernels.StoredOperandNames[which];
        bool rows = which >= GcnKernels.StoredRmsNormAffine;
        int count = rows ? 3 : 40, cols = rows ? 1037 : 13, n = count * cols;
        string what = $"{name} over {type.Name} ({isa}, {count} rows of {cols})";
        float[] Random(int length, float scale) => [.. Enumerable.Range(0, length).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale)];
        (byte[] Stored, float[] Values) Operand()
        {
            float[] chosen = [.. Enumerable.Range(0, cols).Select(_ => low + (float)random.NextDouble() * (high - low))];
            var stored = new byte[(type.ByteCount(cols) + 3) / 4 * 4];
            type.Write(chosen, stored);
            var values = new float[cols];
            type.Read(stored, values);
            return (stored, values);
        }

        byte[] Bytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        float[] Floats(byte[] bytes) => MemoryMarshal.Cast<byte, float>(bytes.AsSpan()).ToArray();
        var tables = Bytes(HipTypePlan.Of(type.Description!).Tables.Length > 0 ? HipTypePlan.Of(type.Description!).Tables : [0f]);
        var typedSource = GcnKernels.StoredOperandKernel(read, which);
        var floatSource = (rows ? GcnKernels.Rows : GcnKernels.Pointwise).Single(k => k.Name == name);
        (int, int) grid = rows ? (count, 1) : (2, 1);
        int block = rows ? GcnKernels.RowThreads : GcnKernels.PointwiseBlock;

        // The buffers: the operands' places (stored or float32), the rest float32; the arguments their addresses, then values.
        var x = Random(n, 2f);
        var first = Operand();
        var second = Operand();
        var dy = Random(n, 1f);
        var stats = new float[2 * count];
        for (int r = 0; r < count; r++)
        {
            (stats[r], stats[count + r]) = ((float)random.NextDouble() - 0.5f, 0.5f + (float)random.NextDouble());
        }

        var dx = Random(n, 0.5f);
        ulong Bits(float value) => BitConverter.SingleToUInt32Bits(value);
        const float Eps = 1e-5f, Offset = 0.25f;

        // Each kernel's buffers as (typed run's, float32 run's), the written ones' places, and its values after the pointers.
        (byte[] Typed, byte[] Float)[] buffers;
        int[] written;
        ulong[] values;
        switch (which)
        {
            case GcnKernels.StoredAddRow:
            case GcnKernels.StoredBiasGelu:
                buffers = [(Bytes(x), Bytes(x)), (first.Stored, Bytes(first.Values)), (new byte[4 * n], new byte[4 * n])];
                (written, values) = ([2], [(ulong)cols, (ulong)n]);
                break;
            case GcnKernels.StoredRmsNormAffine:
                buffers = [(Bytes(x), Bytes(x)), (first.Stored, Bytes(first.Values)), (new byte[4 * n], new byte[4 * n])];
                (written, values) = ([2], [(ulong)cols, Bits(Eps), Bits(Offset), (ulong)count]);
                break;
            case GcnKernels.StoredLayerNorm:
                buffers = [(Bytes(x), Bytes(x)), (first.Stored, Bytes(first.Values)), (second.Stored, Bytes(second.Values)), (new byte[4 * n], new byte[4 * n])];
                (written, values) = ([3], [(ulong)cols, Bits(Eps), (ulong)count]);
                break;
            case GcnKernels.StoredLayerNormTrain:
                buffers = [(Bytes(x), Bytes(x)), (first.Stored, Bytes(first.Values)), (second.Stored, Bytes(second.Values)), (new byte[4 * n], new byte[4 * n]),
                    (new byte[8 * count], new byte[8 * count])];
                (written, values) = ([3, 4], [(ulong)cols, Bits(Eps), (ulong)count]);
                break;
            default:
                buffers = [(Bytes(x), Bytes(x)), (first.Stored, Bytes(first.Values)), (Bytes(dy), Bytes(dy)), (Bytes(stats), Bytes(stats)), (Bytes(dx), Bytes(dx))];
                (written, values) = ([4], [(ulong)cols, (ulong)count]);
                break;
        }

        byte[][] typedBuffers = [.. buffers.Select(b => b.Typed), .. read.Table ? [tables] : Array.Empty<byte[]>()];
        byte[][] floatBuffers = [.. buffers.Select(b => b.Float)];
        var typed = OperandDispatch(typedSource, isa, typedBuffers, at => [.. at, .. values], grid, block, what);
        var plain = OperandDispatch(floatSource, isa, floatBuffers, at => [.. at, .. values], grid, block, what + ", the float32 kernel");
        foreach (int w in written)
        {
            Check(typed[w].AsSpan().SequenceEqual(plain[w]), $"{what}: buffer {w} is not the float32 kernel's over the values the type reads");
        }

        // The CPU over the stored operand (its own element read).
        var cpu = CpuBackend.Instance;
        using var xs = Tensor.From(x, [n], Device.Cpu);
        using var firstStored = Tensor.Stored(type, first.Stored.AsSpan(0, (int)type.ByteCount(cols)), [cols], Device.Cpu);
        using var secondStored = Tensor.Stored(type, second.Stored.AsSpan(0, (int)type.ByteCount(cols)), [cols], Device.Cpu);
        using var output = Tensor.Zeros([n], Device.Cpu);
        float[] expected;
        int at;
        switch (which)
        {
            case GcnKernels.StoredAddRow:
                cpu.AddRowVectorKernel(xs.Storage, firstStored.Storage, output.Storage, count, cols);
                (expected, at) = (output.ToArray(), 2);
                break;
            case GcnKernels.StoredBiasGelu:
                cpu.BiasGeluKernel(xs.Storage, firstStored.Storage, output.Storage, n, cols);
                (expected, at) = (output.ToArray(), 2);
                break;
            case GcnKernels.StoredRmsNormAffine:
                cpu.RmsNormAffineKernel(xs.Storage, firstStored.Storage, output.Storage, count, cols, Eps, Offset);
                (expected, at) = (output.ToArray(), 2);
                break;
            case GcnKernels.StoredLayerNorm:
                cpu.LayerNormFusedKernel(xs.Storage, firstStored.Storage, secondStored.Storage, output.Storage, count, cols, Eps);
                (expected, at) = (output.ToArray(), 3);
                break;
            case GcnKernels.StoredLayerNormTrain:
            {
                using var statsOut = Tensor.Zeros([2 * count], Device.Cpu);
                cpu.LayerNormTrainKernel(xs.Storage, firstStored.Storage, secondStored.Storage, output.Storage, statsOut.Storage, count, cols, Eps);
                (expected, at) = (output.ToArray(), 3);
                break;
            }

            default:
            {
                using var dys = Tensor.From(dy, [n], Device.Cpu);
                using var statsIn = Tensor.From(stats, [2 * count], Device.Cpu);
                using var dxs = Tensor.From(dx, [n], Device.Cpu);
                cpu.LayerNormBackwardKernel(xs.Storage, firstStored.Storage, dys.Storage, statsIn.Storage, dxs.Storage, null, null, count, cols);
                (expected, at) = (dxs.ToArray(), 4);
                break;
            }
        }

        float[] device = Floats(typed[at]);
        bool exact = which == GcnKernels.StoredAddRow;
        for (int i = 0; i < n; i++)
        {
            double gap = Math.Abs((double)device[i] - expected[i]) / Math.Max(1.0, Math.Abs((double)expected[i]));
            Check(exact ? BitConverter.SingleToInt32Bits(device[i]) == BitConverter.SingleToInt32Bits(expected[i]) : gap <= RowsTolerance,
                $"{what}: element {i} is {device[i]:R}, the CPU's {expected[i]:R}");
        }
    }

    // The product by a stored B (B [k, n] or Bᵀ [n, k] a matrix, two of them) on `isa`: against the same kernel over float32
    // words of B's values (its bits), and against the CPU's product over the stored B (within the row kernels' tolerance).
    private static void StoredProductCase(GcnIsaVersion isa, IElementType type, GcnKernels.ElementRead read, bool transposed, float low, float high, Random random)
    {
        const int Batch = 2, M = 3, N = 37, K = 45;
        int outputs = Batch * M * N, bValues = Batch * K * N;
        string what = $"matmul_stored_f32 over {type.Name} ({isa}, {(transposed ? "Bᵀ" : "B")}, {Batch} of {M}x{N}x{K})";
        float[] a = [.. Enumerable.Range(0, Batch * M * K).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        float[] chosen = [.. Enumerable.Range(0, bValues).Select(_ => low + (float)random.NextDouble() * (high - low))];
        var stored = new byte[(type.ByteCount(bValues) + 3) / 4 * 4];
        type.Write(chosen, stored);
        var values = new float[bValues];
        type.Read(stored, values);
        var plan = HipTypePlan.Of(type.Description!);
        byte[] Bytes(float[] v) => MemoryMarshal.AsBytes(v.AsSpan()).ToArray();
        ulong[] scalars = [M, N, K, transposed ? 1UL : 0UL, (ulong)outputs];
        byte[][] typedBuffers = [Bytes(a), stored, new byte[4 * outputs], .. read.Table ? [Bytes(plan.Tables)] : Array.Empty<byte[]>()];
        var typed = OperandDispatch(GcnKernels.StoredOperandKernel(read, GcnKernels.StoredMatMul), isa, typedBuffers, at => [.. at, .. scalars], (2, 1),
            GcnKernels.StoredMatMulBlock, what);
        var plain = OperandDispatch(GcnKernels.StoredOperandKernel(GcnKernels.Float32Words, GcnKernels.StoredMatMul), isa, [Bytes(a), Bytes(values), new byte[4 * outputs]],
            at => [.. at, .. scalars], (2, 1), GcnKernels.StoredMatMulBlock, what + ", over float32 words");
        Check(typed[2].AsSpan().SequenceEqual(plain[2]), $"{what}: not the float32 words' bits over the values the type reads");

        var cpu = CpuBackend.Instance;
        using var xs = Tensor.From(a, [Batch * M * K], Device.Cpu);
        using var bs = Tensor.Stored(type, stored.AsSpan(0, (int)type.ByteCount(bValues)), [bValues], Device.Cpu);
        using var cs = Tensor.Zeros([outputs], Device.Cpu);
        cpu.BatchedMatMul(xs.Storage, bs.Storage, cs.Storage, Batch, M, N, K, false, transposed, 0f);
        float[] expected = cs.ToArray(), device = MemoryMarshal.Cast<byte, float>(typed[2].AsSpan()).ToArray();
        for (int i = 0; i < outputs; i++)
        {
            double gap = Math.Abs((double)device[i] - expected[i]) / Math.Max(1.0, Math.Abs((double)expected[i]));
            Check(gap <= RowsTolerance, $"{what}: output {i} is {device[i]:R}, the CPU's {expected[i]:R}");
        }
    }

    // A convolution kernel over stored filters (`which`: the depthwise forward pass or input gradient, an implicit product's
    // on either tile) on `isa`: against the float32 kernel over the values the filters (and a bias of their type) hold as the
    // type reads them (its bits), and against the CPU's pass over the stored operands (within the row kernels' tolerance);
    // the forward pass with a bias of the filters' type, a float32 bias and none.
    private static void StoredConvolutionCase(GcnIsaVersion isa, IElementType type, GcnKernels.ElementRead read, int which, float low, float high, Random random)
    {
        bool depthwise = which < GcnKernels.StoredImplicit(input: false, blocked: false);
        bool input = depthwise ? which == GcnKernels.StoredDepthwiseInput
            : which == GcnKernels.StoredImplicit(input: true, blocked: false) || which == GcnKernels.StoredImplicit(input: true, blocked: true);
        bool blocked = !depthwise && which >= GcnKernels.StoredImplicit(input: false, blocked: true);
        var (g, filters, groups) = depthwise ? (new ConvGeometry(2, 3, 6, 5, 3, 3, 1, 1, 1, 1), 6, 3) : (new ConvGeometry(2, 4, 7, 6, 3, 3, 1, 1, 1, 1), 6, 2);
        string name = GcnKernels.StoredOperandNames[which];
        int inputs = g.N * g.C * g.H * g.W, outputs = g.N * filters * g.OH * g.OW, weights = filters * (g.PatchSize / groups);
        var plan = HipTypePlan.Of(type.Description!);
        byte[][] Tabled(byte[][] buffers) => read.Table ? [.. buffers, OperandBytes(plan.Tables)] : buffers;
        int Tile(int count) => (count + (blocked ? GcnKernels.ConvBlockedEdge : GcnKernels.ConvTileEdge) - 1) / (blocked ? GcnKernels.ConvBlockedEdge : GcnKernels.ConvTileEdge);
        (int X, int Y) grid = depthwise ? (2, 1) : input ? (Tile(g.H * g.W), Tile(g.C / groups)) : (Tile(g.OH * g.OW), Tile(filters / groups));
        ulong[] Arguments(ulong[] at, int flags) => depthwise ? [.. ImplicitArgs(at, g, filters, groups, flags, 1), (ulong)(input ? inputs : outputs)]
            : ImplicitArgs(at, g, filters, groups, flags, 1);
        var typedSource = GcnKernels.StoredOperandKernel(read, which);
        var floatSource = GcnKernels.Convolution.Single(k => k.Name == name);
        var (wStored, wValues) = StoredValues(type, weights, low, high, random);
        var cpu = CpuBackend.Instance;
        using var ws = Tensor.Stored(type, wStored.AsSpan(0, (int)type.ByteCount(weights)), [weights], Device.Cpu);
        string shape = $"{isa}, {Describe(g)}, {filters} filters, {groups} groups";
        if (input)
        {
            float[] dy = TrainingRandom(random, outputs, -1, 1), dx = TrainingRandom(random, inputs, -1, 1);
            string what = $"{name} over {type.Name} filters ({shape})";
            var typed = OperandDispatch(typedSource, isa, Tabled([OperandBytes(dy), wStored, OperandBytes(dx)]), at => Arguments(at, 0), grid, GcnKernels.RowThreads, what);
            var plain = OperandDispatch(floatSource, isa, [OperandBytes(dy), OperandBytes(wValues), OperandBytes(dx)], at => Arguments(at, 0), grid, GcnKernels.RowThreads,
                what + ", the float32 kernel");
            Check(typed[2].AsSpan().SequenceEqual(plain[2]), $"{what}: not the float32 kernel's bits over the values the type reads");
            using var dys = Tensor.From(dy, [outputs], Device.Cpu);
            using var dxs = Tensor.From(dx, [inputs], Device.Cpu);
            cpu.ConvolutionBackwardInput(dys.Storage, ws.Storage, dxs.Storage, g, filters, groups);
            OperandNear(what, OperandFloats(typed[2]), dxs.ToArray());
            return;
        }

        float[] x = TrainingRandom(random, inputs, -1, 1), floatBias = TrainingRandom(random, filters, -0.5f, 0.5f);
        var (bStored, bValues) = StoredValues(type, filters, low, high, random);
        foreach (var (bias, activation) in new[] { ("of the filters' type", ConvActivation.Gelu), ("of float32", ConvActivation.Relu), ("", ConvActivation.None) })
        {
            bool stored = bias == "of the filters' type";
            int flags = (bias.Length == 0 ? 0 : 1) | (int)activation << 1;
            string what = $"{name} over {type.Name} filters ({shape}, {activation}{(bias.Length == 0 ? "" : ", a bias " + bias)})";
            byte[] typedBias = stored ? bStored : bias.Length > 0 ? OperandBytes(floatBias) : new byte[4 * filters];
            byte[] plainBias = stored ? OperandBytes(bValues) : bias.Length > 0 ? OperandBytes(floatBias) : new byte[4 * filters];
            var typed = OperandDispatch(typedSource, isa, Tabled([OperandBytes(x), wStored, typedBias, new byte[4 * outputs]]),
                at => Arguments(at, flags | (stored ? GcnKernels.StoredBiasFlag : 0)), grid, GcnKernels.RowThreads, what);
            var plain = OperandDispatch(floatSource, isa, [OperandBytes(x), OperandBytes(wValues), plainBias, new byte[4 * outputs]], at => Arguments(at, flags), grid,
                GcnKernels.RowThreads, what + ", the float32 kernel");
            Check(typed[3].AsSpan().SequenceEqual(plain[3]), $"{what}: not the float32 kernel's bits over the values the type reads");
            using var xs = Tensor.From(x, [inputs], Device.Cpu);
            using var ys = Tensor.Zeros([outputs], Device.Cpu);
            using var bs = stored ? Tensor.Stored(type, bStored.AsSpan(0, (int)type.ByteCount(filters)), [filters], Device.Cpu) : Tensor.From(floatBias, [filters], Device.Cpu);
            cpu.Convolution(xs.Storage, ws.Storage, bias.Length == 0 ? null : bs.Storage, ys.Storage, g, filters, groups, activation);
            OperandNear(what, OperandFloats(typed[3]), ys.ToArray());
        }
    }

    // group_scale_shift_f32 over a stored scale and shift (a convolution's bias of a type of its own, a group norm's affine)
    // on `isa`: both stored and added to y; a stored shift alone; a stored scale with a float32 shift. Against the float32
    // kernel over the values they hold as the type reads them (its bits), and against the CPU's over the stored operands.
    private static void StoredGroupCase(GcnIsaVersion isa, IElementType type, GcnKernels.ElementRead read, float low, float high, Random random)
    {
        const int Outer = 4, Groups = 6, Inner = 25, N = Outer * Groups * Inner;
        var plan = HipTypePlan.Of(type.Description!);
        float[] x = TrainingRandom(random, N, -1, 1), y = TrainingRandom(random, N, -1, 1), floatShift = TrainingRandom(random, Groups, -0.5f, 0.5f);
        var (sStored, sValues) = StoredValues(type, Groups, low, high, random);
        var (hStored, hValues) = StoredValues(type, Groups, low, high, random);
        var typedSource = GcnKernels.StoredOperandKernel(read, GcnKernels.StoredGroupScaleShift);
        var floatSource = GcnKernels.Training.Single(k => k.Name == "group_scale_shift_f32");
        var cpu = CpuBackend.Instance;
        foreach (var (scaled, storedShift, accumulate) in new[] { (true, true, true), (false, true, false), (true, false, false) })
        {
            int flags = (scaled ? 1 : 0) | 2 | (accumulate ? 4 : 0);
            int typedFlags = flags | (scaled ? GcnKernels.StoredScaleFlag : 0) | (storedShift ? GcnKernels.StoredShiftFlag : 0);
            string what = $"group_scale_shift_f32 over {type.Name} ({isa}, {(scaled ? "a stored scale, " : "")}a {(storedShift ? "stored" : "float32")} shift{(accumulate ? ", added" : "")})";
            byte[][] typedBuffers = [OperandBytes(x), scaled ? sStored : new byte[4 * Groups], storedShift ? hStored : OperandBytes(floatShift), OperandBytes(y),
                .. read.Table ? [OperandBytes(plan.Tables)] : Array.Empty<byte[]>()];
            byte[][] plainBuffers = [OperandBytes(x), scaled ? OperandBytes(sValues) : new byte[4 * Groups], OperandBytes(storedShift ? hValues : floatShift), OperandBytes(y)];
            var typed = OperandDispatch(typedSource, isa, typedBuffers, at => [.. at, Groups, Inner, (ulong)typedFlags, N], (2, 1), GcnKernels.RowThreads, what);
            var plain = OperandDispatch(floatSource, isa, plainBuffers, at => [.. at, Groups, Inner, (ulong)flags, N], (2, 1), GcnKernels.RowThreads,
                what + ", the float32 kernel");
            Check(typed[3].AsSpan().SequenceEqual(plain[3]), $"{what}: not the float32 kernel's bits over the values the type reads");
            using var xs = Tensor.From(x, [N], Device.Cpu);
            using var ys = Tensor.From(y, [N], Device.Cpu);
            using var scales = Tensor.Stored(type, sStored.AsSpan(0, (int)type.ByteCount(Groups)), [Groups], Device.Cpu);
            using var shifts = storedShift ? Tensor.Stored(type, hStored.AsSpan(0, (int)type.ByteCount(Groups)), [Groups], Device.Cpu) : Tensor.From(floatShift, [Groups], Device.Cpu);
            cpu.GroupScaleShift(xs.Storage, scaled ? scales.Storage : null, shifts.Storage, ys.Storage, N, Groups, Inner, accumulate);
            OperandNear(what, OperandFloats(typed[3]), ys.ToArray());
        }
    }

    // A recurrent kernel over a stored operand (`which`: a GRU cell's candidate bias; the LSTM or GRU step or sequence
    // kernel's weights, a GRU's candidate bias of their type and of float32) on `isa`: against the float32 kernel over the
    // values they hold as the type reads them (its bits, every storage it writes), and against the CPU's over the stored
    // operands (within the row kernels' tolerance). Values small enough that the gates do not saturate: an integer type's
    // codes -1, 0 and 1 (or 0 and 1).
    private static void StoredRecurrentCase(GcnIsaVersion isa, IElementType type, GcnKernels.ElementRead read, int which, float low, float high, Random random)
    {
        const int Batch = 2, Steps = 3, H = 70, Step = 1, Previous = 0;
        (low, high) = high > 10 ? (low < 0 ? -1.4f : 0f, 1.4f) : (-0.2f, 0.2f);
        bool gru = which is GcnKernels.StoredGruCell or GcnKernels.StoredGruStep or GcnKernels.StoredGruSequence;
        bool cell = which == GcnKernels.StoredGruCell, sequence = which is GcnKernels.StoredLstmSequence or GcnKernels.StoredGruSequence;
        int gates = gru ? 3 : 4, blocks = Batch * ((H + GcnKernels.StepUnits - 1) / GcnKernels.StepUnits);
        string name = GcnKernels.StoredOperandNames[which];
        var plan = HipTypePlan.Of(type.Description!);
        var (wStored, wValues) = StoredValues(type, H * gates * H, low, high, random);
        var (bStored, bValues) = StoredValues(type, H, low, high, random);
        float[] projected = TrainingRandom(random, Batch * Steps * gates * H, -1, 1), recurrent = TrainingRandom(random, Batch * gates * H, -1, 1);
        float[] state = TrainingRandom(random, Batch * H, -1, 1), output = TrainingRandom(random, Batch * Steps * H, -1, 1);
        float[] floatBias = TrainingRandom(random, H, -0.2f, 0.2f);
        var typedSource = GcnKernels.StoredOperandKernel(read, which);
        var floatSource = GcnKernels.Recurrent.Single(k => k.Name == name);
        var cpu = CpuBackend.Instance;
        bool[] storedBiases = !gru ? [false] : cell ? [true] : [true, false];
        foreach (bool storedBias in storedBiases)
        {
            string what = $"{name} over {type.Name} ({isa}, {Batch} x {H}, {Steps} steps{(gru ? storedBias ? ", a candidate bias of the type" : ", a float32 candidate bias" : "")})";
            byte[] typedBias = storedBias ? bStored : OperandBytes(floatBias), plainBias = OperandBytes(storedBias ? bValues : floatBias);
            byte[] typedWeights = cell ? OperandBytes(wValues) : wStored, plainWeights = OperandBytes(wValues);
            int biasFlag = storedBias && !cell ? GcnKernels.StoredHiddenBiasFlag : 0;
            byte[] Gates() => new byte[4 * Batch * Steps * 4 * H];
            byte[] Rows() => new byte[4 * Batch * Steps * H];

            // Each kernel's storages (typed run's, float32 run's), the written ones, its values and grid.
            (byte[] Typed, byte[] Float)[] buffers;
            int[] written;
            Func<int, ulong[]> values;
            (int, int) grid;
            switch (which)
            {
                case GcnKernels.StoredGruCell:
                    buffers = [(OperandBytes(projected), OperandBytes(projected)), (OperandBytes(recurrent), OperandBytes(recurrent)), (typedBias, plainBias),
                        (OperandBytes(state), OperandBytes(state)), (OperandBytes(output), OperandBytes(output)), (Gates(), Gates())];
                    (written, values, grid) = ([3, 4, 5], flags => [Step, Steps, H, (ulong)(3 | flags), Batch * H], (2, 1));
                    break;
                case GcnKernels.StoredLstmStep:
                    buffers = [(OperandBytes(projected), OperandBytes(projected)), (typedWeights, plainWeights), (OperandBytes(state), OperandBytes(state)),
                        (OperandBytes(output), OperandBytes(output)), (Gates(), Gates()), (Rows(), Rows())];
                    (written, values, grid) = ([2, 3, 4, 5], flags => [Step, Previous, Steps, H, (ulong)(7 | flags)], (blocks, 1));
                    break;
                case GcnKernels.StoredGruStep:
                    buffers = [(OperandBytes(projected), OperandBytes(projected)), (typedWeights, plainWeights), (typedBias, plainBias),
                        (OperandBytes(output), OperandBytes(output)), (Gates(), Gates())];
                    (written, values, grid) = ([3, 4], flags => [Step, Previous, Steps, H, (ulong)(7 | flags)], (blocks, 1));
                    break;
                case GcnKernels.StoredLstmSequence:
                    buffers = [(OperandBytes(projected), OperandBytes(projected)), (typedWeights, plainWeights), (OperandBytes(state), OperandBytes(state)),
                        (OperandBytes(output), OperandBytes(output)), (Gates(), Gates()), (Rows(), Rows())];
                    (written, values, grid) = ([2, 3, 4, 5], flags => [Steps, H, (ulong)(3 | flags), Batch], (1, 1));
                    break;
                default:
                    buffers = [(OperandBytes(projected), OperandBytes(projected)), (typedWeights, plainWeights), (typedBias, plainBias),
                        (OperandBytes(output), OperandBytes(output)), (Gates(), Gates())];
                    (written, values, grid) = ([3, 4], flags => [Steps, H, (ulong)(3 | flags), Batch], (1, 1));
                    break;
            }

            // A sequence kernel's grid barrier (two zero words) after its storages and the table buffer.
            byte[][] barrier = sequence ? [new byte[8]] : [];
            byte[][] typedBuffers = [.. buffers.Select(b => b.Typed), .. read.Table ? [OperandBytes(plan.Tables)] : Array.Empty<byte[]>(), .. barrier];
            byte[][] floatBuffers = [.. buffers.Select(b => b.Float), .. barrier];
            var typed = OperandDispatch(typedSource, isa, typedBuffers, at => [.. at, .. values(biasFlag)], grid, GcnKernels.RowThreads, what);
            var plain = OperandDispatch(floatSource, isa, floatBuffers, at => [.. at, .. values(0)], grid, GcnKernels.RowThreads, what + ", the float32 kernel");
            foreach (int o in written)
            {
                Check(typed[o].AsSpan().SequenceEqual(plain[o]), $"{what}: storage {o} is not the float32 kernel's bits over the values the type reads");
            }

            // The CPU's over the stored operands: the same storages, its result in each written one.
            using var ws = Tensor.Stored(type, wStored.AsSpan(0, (int)type.ByteCount(H * gates * H)), [H * gates * H], Device.Cpu);
            using var bs = storedBias ? Tensor.Stored(type, bStored.AsSpan(0, (int)type.ByteCount(H)), [H], Device.Cpu) : Tensor.From(floatBias, [H], Device.Cpu);
            var held = buffers.Select((b, i) => i == 1 && !cell ? ws : i == 2 && gru ? bs : Tensor.From(OperandFloats(b.Float), [b.Float.Length / 4], Device.Cpu)).ToArray();
            Storage S(int i) => held[i].Storage;
            bool ran = which switch
            {
                GcnKernels.StoredGruCell => cpu.GruCell(S(0), S(1), S(2), S(3), S(4), S(5), Step, Steps, Batch, H),
                GcnKernels.StoredLstmStep => cpu.LstmStep(S(0), S(1), S(2), S(3), S(4), S(5), Step, Previous, Steps, Batch, H),
                GcnKernels.StoredGruStep => cpu.GruStep(S(0), S(1), S(2), S(3), S(4), Step, Previous, Steps, Batch, H),
                GcnKernels.StoredLstmSequence => cpu.LstmSequence(S(0), S(1), S(2), S(3), S(4), S(5), Steps, Batch, H, reverse: false),
                _ => cpu.GruSequence(S(0), S(1), S(2), S(3), S(4), Steps, Batch, H, reverse: false),
            };
            Check(ran, $"{what}: the CPU runs it");
            foreach (int o in written)
            {
                OperandNear($"{what}, storage {o}", OperandFloats(typed[o]), held[o].ToArray());
            }

            foreach (var t in held)
            {
                if (!ReferenceEquals(t, ws) && !ReferenceEquals(t, bs))
                {
                    t.Dispose();
                }
            }
        }
    }

    // A decoding norm over gains kept as stored (`which`: add_rms_norm_affine_f32, rms_norm_rope_f32, rms_norm_rope2_f32,
    // norm_rope_heads_f32 and its forms into a float16, bfloat16 or int8 cache) on `isa`: against the float32 kernel over
    // the values the gains hold as the type reads them (its bits, every storage it writes), and against the CPU's over the
    // stored gains within the row kernels' tolerance (the heads' pass: its float32 kernel's bits, which the decoding group
    // holds to the CPU's; its gains are read by rms_norm_rope2_f32's generator, checked against the CPU here).
    private static void StoredDecodingCase(GcnIsaVersion isa, IElementType type, GcnKernels.ElementRead read, int which, float low, float high, Random random)
    {
        const float Eps = 1e-5f, Offset = 0.25f, Eps2 = 1e-6f, Offset2 = 0.5f;
        const int Heads = 3, Steps = 2, Cols = 40, Half = 16, Rows1 = Heads * Steps;
        string name = GcnKernels.StoredOperandNames[which];
        var plan = HipTypePlan.Of(type.Description!);
        ulong Bits(float value) => BitConverter.SingleToUInt32Bits(value);
        float[] Random(int count, float scale) => TrainingRandom(random, count, -scale, scale);
        float[] cos = Random(10 * Half, 1f), sin = Random(10 * Half, 1f), positions = [5f, 7f];
        bool wide = which == GcnKernels.StoredAddRmsNormAffine;
        int cols = wide ? 1037 : Cols;
        var (gStored, gValues) = StoredValues(type, cols, low, high, random);
        var (g2Stored, g2Values) = StoredValues(type, cols, low, high, random);
        string what = $"{name} over {type.Name} gains ({isa})";

        // Each kernel's storages (typed run's, float32 run's), the written ones, its values.
        (byte[] Typed, byte[] Float)[] buffers;
        int[] written;
        ulong[] values;
        (byte[], byte[]) Same(float[] v) => (OperandBytes(v), OperandBytes(v));
        (byte[], byte[]) Out(int floats) => (new byte[4 * floats], new byte[4 * floats]);
        (byte[], byte[]) Gain = (gStored, OperandBytes(gValues)), Gain2 = (g2Stored, OperandBytes(g2Values));
        const int Rows2 = Steps, KvHeads = 1, Capacity = 4, Start = 1;
        switch (which)
        {
            case GcnKernels.StoredAddRmsNormAffine:
                buffers = [Same(Random(3 * cols, 2f)), Same(Random(3 * cols, 1f)), Out(3 * cols), Gain, Out(3 * cols)];
                (written, values) = ([2, 4], [(ulong)cols, Bits(Eps), Bits(Offset), 3]);
                break;
            case GcnKernels.StoredRmsNormRope:
                buffers = [Same(Random(Rows1 * Cols, 2f)), Gain, Same(cos), Same(sin), Same(positions), Out(Rows1 * Cols)];
                (written, values) = ([5], [Cols, Bits(Eps), Bits(Offset), Heads, Steps, Half, 1, Rows1]);
                break;
            case GcnKernels.StoredRmsNormRopePair:
                buffers = [Same(Random(Rows1 * Cols, 2f)), Gain, Same(cos), Same(sin), Same(positions), Out(Rows1 * Cols), Same(Random(Rows2 * Cols, 2f)), Gain2,
                    Out(Rows2 * Cols)];
                (written, values) = ([5, 8], [Cols, Bits(Eps), Bits(Offset), Heads, Steps, Half, 0, Rows1, Bits(Eps2), Bits(Offset2), 1, Rows1 + Rows2]);
                break;
            default:
            {
                // One sequence of 2 steps: 3 query heads, 1 key and value head, into rows of 40 words of a cache of 4 at row 1.
                int keys = KvHeads * Capacity * Cols;
                buffers = [Same(Random(Rows1 * Cols, 2f)), Gain, Same(Random(Rows2 * Cols, 2f)), Gain2, Same(Random(Rows2 * Cols, 2f)), Same(cos), Same(sin),
                    Same(positions), Same([Start]), Out(Rows1 * Cols), Out(keys), Out(keys)];
                (written, values) = ([9, 10, 11], [Cols, Bits(Eps), Bits(Offset), Heads, Bits(Eps2), Bits(Offset2), KvHeads, Steps, Half, 1, Rows1, Rows2, 1 | 4,
                    Capacity, Cols, Rows1 + 2 * Rows2]);
                break;
            }
        }

        var typedSource = GcnKernels.StoredOperandKernel(read, which);
        var floatSource = GcnKernels.Decoding.Single(k => k.Name == name);
        byte[][] typedBuffers = [.. buffers.Select(b => b.Typed), .. read.Table ? [OperandBytes(plan.Tables)] : Array.Empty<byte[]>()];
        byte[][] floatBuffers = [.. buffers.Select(b => b.Float)];
        var typed = OperandDispatch(typedSource, isa, typedBuffers, at => [.. at, .. values], (2, 1), GcnKernels.RowThreads, what);
        var plain = OperandDispatch(floatSource, isa, floatBuffers, at => [.. at, .. values], (2, 1), GcnKernels.RowThreads, what + ", the float32 kernel");
        foreach (int o in written)
        {
            Check(typed[o].AsSpan().SequenceEqual(plain[o]), $"{what}: storage {o} is not the float32 kernel's bits over the values the type reads");
        }

        if (which > GcnKernels.StoredRmsNormRopePair)
        {
            return;
        }

        // The CPU's over the stored gains: the same storages, its result in each written one.
        var cpu = CpuBackend.Instance;
        using var gains = Tensor.Stored(type, gStored.AsSpan(0, (int)type.ByteCount(cols)), [cols], Device.Cpu);
        using var gains2 = Tensor.Stored(type, g2Stored.AsSpan(0, (int)type.ByteCount(cols)), [cols], Device.Cpu);
        var held = buffers.Select((b, i) => Tensor.From(OperandFloats(b.Float), [b.Float.Length / 4], Device.Cpu)).ToArray();
        Storage S(int i) => held[i].Storage;
        switch (which)
        {
            case GcnKernels.StoredAddRmsNormAffine:
                cpu.AddRmsNormAffine(S(0), S(1), S(2), gains.Storage, S(4), 3, cols, Eps, Offset);
                break;
            case GcnKernels.StoredRmsNormRope:
                cpu.RmsNormRope(S(0), gains.Storage, S(2), S(3), S(4), S(5), Rows1, Cols, Eps, Offset, Heads, Steps, Half, interleaved: true);
                break;
            default:
                cpu.RmsNormRopePair(S(0), gains.Storage, S(5), Rows1, Eps, Offset, Heads, S(6), gains2.Storage, S(8), Rows2, Eps2, Offset2, 1, S(2), S(3), S(4), Cols, Steps,
                    Half, interleaved: false);
                break;
        }

        foreach (int o in written)
        {
            OperandNear($"{what}, storage {o}", OperandFloats(typed[o]), held[o].ToArray());
        }

        foreach (var t in held)
        {
            t.Dispose();
        }
    }

    // permute_f32 from a source kept as stored into float32 (a recurrent layer's weights [70, 280] into the Uᵀ [280, 70] its
    // gradient reads, and a permutation of three dimensions), written and added, on `isa`: the float32 kernel's bits over the
    // values the type reads, and the CPU's permutation over the stored source bit for bit.
    private static void StoredPermuteCase(GcnIsaVersion isa, IElementType type, GcnKernels.ElementRead read, float low, float high, Random random)
    {
        const int R = GcnKernels.ShapePermuteRank;
        var plan = HipTypePlan.Of(type.Description!);
        var floatSource = GcnKernels.Shapes.Single(k => k.Name == "permute_f32");
        var typedSource = GcnKernels.StoredOperandKernel(read, GcnKernels.StoredPermute);
        var cpu = CpuBackend.Instance;
        foreach (var (shape, strides) in new (int[], int[])[] { ([280, 70], [1, 280]), ([6, 5, 4], [1, 6, 30]) })
        {
            int n = shape.Aggregate(1, (a, b) => a * b);
            var (stored, values) = StoredValues(type, n, low, high, random);
            float[] start = TrainingRandom(random, n, -1, 1);
            ulong[] Scalars(bool accumulate)
            {
                var s = new ulong[2 * R + 2];
                int pad = R - shape.Length;
                for (int d = 0; d < R; d++)
                {
                    s[d] = d < pad ? 1UL : (ulong)shape[d - pad];
                    s[R + d] = d < pad ? 0UL : (ulong)strides[d - pad];
                }

                (s[2 * R], s[2 * R + 1]) = (accumulate ? 1UL : 0UL, (ulong)n);
                return s;
            }

            foreach (bool accumulate in new[] { false, true })
            {
                string what = $"permute_f32 from {type.Name} ({isa}, [{string.Join(", ", shape)}]{(accumulate ? ", added" : "")})";
                byte[][] typedBuffers = [stored, OperandBytes(start), .. read.Table ? [OperandBytes(plan.Tables)] : Array.Empty<byte[]>()];
                var typed = OperandDispatch(typedSource, isa, typedBuffers, at => [.. at, .. Scalars(accumulate)], (2, 1), GcnKernels.ShapeBlock, what);
                var plain = OperandDispatch(floatSource, isa, [OperandBytes(values), OperandBytes(start)], at => [.. at, .. Scalars(accumulate)], (2, 1), GcnKernels.ShapeBlock,
                    what + ", the float32 kernel");
                Check(typed[1].AsSpan().SequenceEqual(plain[1]), $"{what}: not the float32 kernel's bits over the values the type reads (a -0 read as +0 among them)");
                using var xs = Tensor.Stored(type, stored.AsSpan(0, (int)type.ByteCount(n)), [n], Device.Cpu);
                using var ys = Tensor.From(start, [n], Device.Cpu);
                cpu.Permute(xs.Storage, ys.Storage, shape, strides, accumulate);
                Check(typed[1].AsSpan().SequenceEqual(OperandBytes(ys.ToArray())), $"{what}: not the CPU's permutation's bits");
            }
        }
    }

    // `count` values of `type` drawn from [low, high): its stored bytes (whole words) and the values the type reads from them.
    private static (byte[] Stored, float[] Values) StoredValues(IElementType type, int count, float low, float high, Random random)
    {
        float[] chosen = [.. Enumerable.Range(0, count).Select(_ => low + (float)random.NextDouble() * (high - low))];
        var stored = new byte[(type.ByteCount(count) + 3) / 4 * 4];
        type.Write(chosen, stored);
        var values = new float[count];
        type.Read(stored, values);
        return (stored, values);
    }

    private static byte[] OperandBytes(float[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    private static float[] OperandFloats(byte[] bytes) => MemoryMarshal.Cast<byte, float>(bytes.AsSpan()).ToArray();

    // Each of `device` within the row kernels' tolerance of `expected` (the CPU's).
    private static void OperandNear(string what, float[] device, float[] expected)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            double gap = Math.Abs((double)device[i] - expected[i]) / Math.Max(1.0, Math.Abs((double)expected[i]));
            Check(gap <= RowsTolerance, $"{what}: element {i} is {device[i]:R}, the CPU's {expected[i]:R}");
        }
    }

    // A kernel run once by the interpreter over `buffers` (each mapped as its bytes), its arguments the buffers' addresses
    // and values as `values` makes them; the buffers read back.
    private static byte[][] OperandDispatch(GcnKernelSource source, GcnIsaVersion isa, byte[][] buffers, Func<ulong[], ulong[]> values, (int X, int Y) grid, int block, string what)
    {
        var (code, image, _) = DescribedImage(source, isa);
        var memory = new GcnMemory();
        ulong[] at = [.. buffers.Select((b, i) => memory.Map<byte>($"buffer {i}", b.Length == 0 ? new byte[4] : b))];
        var arguments = new byte[GcnCodeObject.KernargBytes(code)];
        GcnKernels.PackArguments(code.Arguments, arguments, values(at));
        try
        {
            GcnInterpreter.Run(image, memory, new GcnDispatch { Workgroups = (grid.X, grid.Y, 1), WorkgroupSize = (block, 1, 1), Arguments = arguments, Seed = 11 });
        }
        catch (GcnInterpreterException e)
        {
            throw new Exception($"{what}: the interpreter reports {e.Kind}: {e.Message}", e);
        }

        return [.. buffers.Select((b, i) => memory.Read<byte>(at[i], Math.Max(4, b.Length)))];
    }
}
