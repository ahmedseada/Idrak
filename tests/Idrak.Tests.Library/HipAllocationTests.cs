// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Operations;
using Idrak.Gpu.Hip;

// What HIP's operations make on the managed heap once warm: nothing (rule 77). On a HIP device its own launches; without
// one the runtime's calls are answered here (HipStandIn), which runs all of the backend's code but the kernels themselves.
internal abstract partial class Tests
{
    internal static void HipOperationsAllocateNothing(Device device)
    {
        if (device.Backend is HipBackend real)
        {
            if (((IKernelAvailability)real).KernelsUnavailable() is { } off)
            {
                Skip($"{device}'s kernels are unavailable ({off}): its operations take the host fallback, which allocates its copies");
            }

            HipCallsAllocateNothing(real, null);
            return;
        }

        if (device != Device.Cpu)
        {
            return;                                                        // another device's own test (FewRowProductsAllocateNothing)
        }

        if (HipBackend.DeviceCount > 0 || HipRuntime.LoadedFrom.Length > 0)
        {
            Skip("a HIP runtime is loaded here: this test runs on its devices (IDRAK_DEVICES=hip)");
        }

        // Nothing of the made-up device goes into the cache folder.
        string[] caches = ["IDRAK_TUNING_CACHE", "IDRAK_HIP_KERNEL_CACHE"];
        string?[] before = [.. caches.Select(Environment.GetEnvironmentVariable)];
        try
        {
            foreach (string cache in caches)
            {
                Environment.SetEnvironmentVariable(cache, "0");
            }

            using var standIn = new HipStandIn("gfx90c");
            Check(((IKernelAvailability)standIn.Backend).KernelsUnavailable() is null, $"the stand-in's kernels: {standIn.Backend.KernelsUnavailableReason}");
            HipCallsAllocateNothing(standIn.Backend, () => HipStandIn.Launches);
        }
        finally
        {
            foreach (var (cache, value) in caches.Zip(before))
            {
                Environment.SetEnvironmentVariable(cache, value);
            }
        }
    }

    // Every call warm (its kernel loaded, its choice measured, the pool's blocks there), then counted; the ones that made
    // something are named together, each with the types. `launches`: the stand-in's count, which also shows that a call
    // reaches a kernel (a device's calls are held to that by the host fallbacks counted).
    private static void HipCallsAllocateNothing(HipBackend hip, Func<long>? launches)
    {
        const int Warm = 64, Calls = 64;
        var owned = new List<Storage>();
        var wrong = new List<string>();
        try
        {
            foreach (var (name, call) in HipCalls(hip, launches is not null, owned))
            {
                long host = Kernels.HostCalls(hip);
                for (int i = 0; i < Warm; i++)
                {
                    call();
                }

                hip.Synchronize();
                long launched = launches?.Invoke() ?? 0, start = GC.GetAllocatedBytesForCurrentThread();
                for (int i = 0; i < Calls; i++)
                {
                    call();
                }

                double bytes = (GC.GetAllocatedBytesForCurrentThread() - start) / (double)Calls;
                launched = (launches?.Invoke() ?? 0) - launched;
                hip.Synchronize();
                if (Kernels.HostCalls(hip) != host)
                {
                    wrong.Add($"{name}: took a host fallback");
                }
                else if (launches is not null && launched < Calls)
                {
                    wrong.Add($"{name}: {launched} launches in {Calls} calls");
                }
                else if (bytes > 1)
                {
                    wrong.Add($"{name}: {AllocatedTypes(call, 1 << 20, 20_000)}");
                    hip.Synchronize();
                }
            }
        }
        finally
        {
            foreach (var storage in owned)
            {
                storage.Release();
            }
        }

        Check(wrong.Count == 0, $"{hip.Name}: {wrong.Count} operations made something once warm, none expected{string.Concat(wrong.Select(w => $"{Environment.NewLine}    {w}"))}");
    }

    // The operations of a decoding step first, then a prompt's, attention's gradients, the row operations of training and the
    // convolutions; buffers of zeros (indices, positions and ranges of 0 are valid on a device). `measured`: with the
    // convolutions' own choice of a path too, which on a device may be the composed one (its patches are tensors of their own).
    private static IEnumerable<(string Name, Action Call)> HipCalls(HipBackend hip, bool measured, List<Storage> owned)
    {
        Storage Owned(Storage storage)
        {
            owned.Add(storage);
            return storage;
        }

        Storage F(int count) => Owned(hip.Allocate(count, zeroed: true));
        Storage I(int count) => Owned(hip.Allocate(ElementType.Int32, count, zeroed: true));

        // Products of packed weights: a decoding step's rows (1, 2, 4) and a small batch's (8), alone and fused.
        const int K = 1024, N = 3072, Most = 8;
        Storage x = F(Most * K), up = F(Most * K), y = F(Most * N), y2 = F(Most * N), hidden = F(Most * N), bias = F(N);
        Storage residual = F(Most * N), sum = F(Most * N), gain = F(N), normalized = F(Most * N);
        foreach (var format in new[] { PackedFormat.Int8, PackedFormat.Int4, PackedFormat.BFloat16 })
        {
            Storage w = F(K * (format == PackedFormat.BFloat16 ? N / 2 : format == PackedFormat.Int8 ? N / 4 : N / 8));
            Storage? scales = format == PackedFormat.BFloat16 ? null : F(format == PackedFormat.Int4 ? (K + 31) / 32 * N : N);
            foreach (int m in new[] { 1, 2, 4, Most })
            {
                yield return ($"{format}, {m} rows", format switch
                {
                    PackedFormat.Int8 => () => hip.Int8MatMul(x, w, scales!, y, m, N, K),
                    PackedFormat.Int4 => () => hip.Int4MatMul(x, w, scales!, y, m, N, K),
                    _ => () => hip.BFloat16MatMul(x, w, y, m, N, K),
                });
                yield return ($"{format}, gated, {m} rows", () => hip.PackedMatMulGated(format, 0, x, up, w, scales, y, m, N, K));
                yield return ($"{format} with a residual and a norm, {m} rows",
                    () => hip.PackedMatMulAddRmsNorm(format, x, w, scales, y, m, N, K, residual, sum, gain, normalized, 1e-6f, 0f));
                yield return ($"{format}, two products of one input, {m} rows",
                    () => hip.PackedMatMulMany(format, x, m, K, [(w, scales, bias, y, N), (w, scales, null, y2, N)]));
                yield return ($"{format}, gate and up, {m} rows",
                    () => hip.PackedMatMulGatedPair(format, 0, x, m, K, [(w, scales, null, y, N), (w, scales, null, y2, N)], hidden));
            }
        }

        // Weights kept in a type's own blocks: a whole byte a value, blocks under a word, and one with scales.
        foreach (var type in new[] { ElementType.Int8, ElementType.Int4, ElementType.BFloat16 })
        {
            const int Inputs = 256, Outputs = 512, Rows = 32;
            Storage weight = Owned(hip.Allocate(type, Inputs * Outputs, zeroed: true)), scales = F(Outputs), ids = I(4), gathered = F(4 * Inputs);
            foreach (int m in new[] { 1, 4, Rows })
            {
                yield return ($"stored {type.Name}, {m} rows", () => hip.StoredMatMul(x, weight, null, null, y, m, Outputs, Inputs, default));
                yield return ($"stored {type.Name} with scales, {m} rows", () => hip.StoredMatMul(x, weight, scales, null, y, m, Outputs, Inputs, new StoredScales(1, Inputs, 1)));
            }

            yield return ($"stored {type.Name}, rows gathered", () => hip.StoredGather(weight, null, null, ids, gathered, 4, Inputs, Outputs, default));
            const int Experts = 8;
            Storage offsets = I(Experts + 1);
            var experts = Enumerable.Repeat((weight, (Storage?)null, (Storage?)null, (Storage?)null), Experts).ToArray();
            yield return ($"stored {type.Name}, {Experts} experts", () => hip.ExpertStoredMatMul(x, offsets, experts, y, Rows, Inputs, Outputs / Experts, default));
        }

        // Attention over a cache long enough for its positions to be split, then its gradients.
        const int Heads = 8, KvHeads = 4, Dim = 64, Capacity = 2048, Steps = 64;
        const float Scale = 0.125f;
        Storage q = F(Heads * Steps * Dim), keys = F(Heads * Capacity * Dim), values = F(Heads * Capacity * Dim), attended = F(Heads * Steps * Dim), lse = F(Heads * Steps);
        Storage keyScales = F(Heads * Capacity), valueScales = F(Heads * Capacity), last = Owned(hip.Allocate(1, zeroed: true)), starts = F(Capacity), ends = F(Capacity);
        hip.Upload([Capacity - 1f], last);
        Storage start = F(1), dOutput = F(Heads * Steps * Dim), dq = F(Heads * Steps * Dim), dk = F(Heads * Capacity * Dim), dv = F(Heads * Capacity * Dim);
        yield return ("cache write", () => hip.KeyValueWrite(q, keys, start, Heads, 1, Capacity, Dim));
        yield return ("cache write, bfloat16", () => hip.KeyValueWriteBFloat16(q, keys, start, Heads, 1, Capacity, Dim));
        yield return ("cache write, int8", () => hip.KeyValueWriteInt8(q, keys, keyScales, start, Heads, 1, Capacity, Dim));
        yield return ("attention, a row a head", () => hip.AttentionDecode(q, keys, values, last, attended, Heads, 1, 1, Capacity, Dim, Scale));
        yield return ("attention, a row a head, bfloat16", () => hip.AttentionBFloat16(q, keys, values, last, attended, Heads, 1, 1, Capacity, Dim, Scale, tiled: false));
        yield return ("attention, a row a head, int8",
            () => hip.AttentionInt8(q, keys, values, keyScales, valueScales, last, attended, Heads, 1, 1, Capacity, Dim, Scale, tiled: false));
        yield return ("attention over rows of their own starts", () => hip.AttentionRows(q, keys, values, last, attended, starts, Heads, Heads / 4, 1, 1, Capacity, Dim, Scale));
        yield return ("attention, a prompt", () => hip.AttentionTiled(q, keys, values, start, attended, lse, Heads, Steps, Steps, Capacity, Dim, Scale));
        yield return ("attention over ranges", () => hip.AttentionSpans(q, keys, values, starts, ends, attended, lse, Heads, KvHeads, Heads, Steps, Capacity, Dim, Scale));
        yield return ("attention over packed sequences",
            () => hip.AttentionSegmented(q, keys, values, attended, lse, starts, ends, Heads, Heads, Steps, Steps, Dim, Scale));
        yield return ("attention's gradient, a prompt",
            () => hip.AttentionTiledBackward(q, keys, values, attended, lse, dOutput, dq, dk, dv, Heads, Steps, Steps, Steps, Dim, Scale));
        yield return ("attention's gradient over ranges",
            () => hip.AttentionSpansBackward(q, keys, values, starts, ends, attended, lse, dOutput, dq, dk, dv, Heads, KvHeads, Heads, Steps, Steps, Dim, Scale));
        yield return ("attention's gradient over packed sequences",
            () => hip.AttentionSegmentedBackward(q, keys, values, attended, lse, dOutput, dq, dk, dv, starts, ends, Heads, Heads, Steps, Steps, Dim, Scale));
        foreach (var type in new[] { ElementType.Float8E4M3, ElementType.BFloat16 })
        {
            yield return ($"cache write, stored {type.Name}", () => hip.KeyValueWriteStored(q, keys, start, Heads, 1, Capacity, Dim, type));
            yield return ($"attention, a row a head, stored {type.Name}",
                () => hip.AttentionStored(q, keys, values, last, attended, Heads, 1, 1, Capacity, Dim, Scale, tiled: false, type));
        }

        // The recurrence and the convolution before it, a step.
        const int KeyHeads = 4, KeyDim = 16, ValueDim = 32, Taps = 4;
        Storage state = F(Heads * KeyDim * ValueDim), decay = F(Heads), history = F(Taps * N), taps = F(Taps * N);
        yield return ("the linear attention's recurrence", () => hip.GatedDelta(q, keys, values, decay, starts, state, attended, 1, 1, KeyHeads, Heads, KeyDim, ValueDim, 1));
        yield return ("the short causal convolution", () => hip.CausalDepthwise(x, history, taps, y, 1, 1, K, Taps, 1, silu: true));

        // Rotations, norms and the sampler, greedy, through the candidates and over the whole row.
        const int Vocabulary = 16384;
        Storage logits = F(2 * Vocabulary), work = F(2 * Vocabulary), picked = I(2), statistics = F(2 * 13), step = F(1), recent = I(2 * 64), length = F(1);
        Storage cos = F(Capacity * Dim / 2), sin = F(Capacity * Dim / 2);
        yield return ("rotary embedding", () => hip.Rope(q, attended, cos, sin, start, Heads, Heads, 1, Dim, Dim / 2, false, 1f));
        yield return ("RMS norm", () => hip.RmsNormAffine(x, gain, y, 1, K, 1e-6f, 1f));
        yield return ("penalties", () => hip.PenalizeRows(logits, work, recent, length, 2, Vocabulary, Vocabulary, 0, 64, 64, 1.1f, 0.1f, 0.05f));
        yield return ("history", () => hip.HistoryPush(picked, recent, length, 2, 64));
        foreach (var (kind, topK, topP) in new[] { ("greedy", 1, 1f), ("top-k", 40, 1f), ("top-p", 0, 0.9f) })
        {
            yield return ($"sampler, {kind}", () => hip.SampleRows(logits, picked, statistics, step, 2, Vocabulary, Vocabulary, 0, 0.8f, topK, topP, 0f, 7u));
        }

        // Training's reductions, whose blocks' sums are added by a second launch.
        const int Many = 1 << 18, Cols = 256, Lines = Many / Cols;
        Storage a = F(Many), b = F(Many), one = F(Many), lineStatistics = F(2 * Lines), columns = F(Cols), columns2 = F(Cols), tokens = I(Lines);
        yield return ("layer norm's gradient", () => hip.LayerNormBackward(a, columns, b, lineStatistics, one, columns, columns2, Lines, Cols));
        yield return ("sum of columns", () => hip.SumColumns(a, 0, Cols, columns, Lines, Cols));
        yield return ("sum of rows", () => hip.SumRows(a, columns, Lines, Cols));
        yield return ("sum", () => hip.Sum(a, one, Many, 1f));
        yield return ("sum of squares", () => hip.SumSquares(a, one, Many));
        yield return ("sum over an axis", () => hip.SumAxis(a, one, Lines, Cols, 1, 1f, accumulate: false));
        yield return ("group statistics", () => hip.NormStats(a, columns, columns2, one, 2, 8, Many / 16, 1e-5f));
        yield return ("group sums", () => hip.GroupReduce(a, b, columns, columns2, 2, 8, Many / 16));
        yield return ("an embedding's gradient", () => hip.ScatterAdd(a, tokens, one, Lines, Cols, Lines));
        yield return ("Adam", () => hip.AdamStep(a, b, one, one, Many, 1e-4f, 0.9f, 0.999f, 1e-8f));

        // The convolutions on their implicit products, depthwise, and resampling.
        const int Channels = 8, Side = 64;
        var g = new ConvGeometry(4, Channels, Side, Side, 3, 3, 1, 1, 1, 1);
        Storage image = F(4 * Channels * Side * Side), features = F(4 * Channels * Side * Side), kernel = F(Channels * Channels * 9), dKernel = F(Channels * Channels * 9);
        (string, Action)[] Convolutions(string how, int groups) =>
        [
            ($"{how} convolution", () => hip.Convolution(image, kernel, bias, features, g, Channels, groups, ConvActivation.Relu)),
            ($"{how} convolution, the input's gradient", () => hip.ConvolutionBackwardInput(features, kernel, image, g, Channels, groups)),
            ($"{how} convolution, the weight's gradient", () => hip.ConvolutionBackwardWeight(image, features, dKernel, g, Channels, groups)),
        ];
        foreach (var call in Convolutions("depthwise", Channels))
        {
            yield return call;
        }

        foreach (int path in measured ? new[] { 1, 2, -1 } : [1, 2])
        {
            foreach (var (name, call) in Convolutions(path < 0 ? "measured" : $"path {path}", 1))
            {
                yield return (name, () =>
                {
                    int? kept = HipBackend.ConvolutionPath;
                    HipBackend.ConvolutionPath = path < 0 ? null : path;
                    call();
                    HipBackend.ConvolutionPath = kept;
                });
            }
        }

        yield return ("average pooling to a size", () => hip.AdaptiveAvgPool(image, features, 4 * Channels, Side, Side, 7, 7));
        yield return ("bilinear resampling",
            () => hip.Interpolate2d(image, features, 4 * Channels, Side / 2, Side / 2, Side, Side, InterpolationMode.Bilinear, false, 0.5f, 0.5f));
    }
}
