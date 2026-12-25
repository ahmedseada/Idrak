// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Generation;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;
using Idrak.Gpu.Vulkan;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// The float16 key/value cache and the attention lanes, each lane forced in turn against a float64 reference: over a
// float32 cache within float32 arithmetic, over a float16 cache within the kernel's own arithmetic of the cache as stored
// and within the float16 rounding's bound of the keys and values as given. CUDA forces its lanes by number; Vulkan and
// HIP their decoding kernels' split counts and, for prompts, the tiled kernel or the decoding kernel.
internal abstract partial class Tests
{
    // CUDA's decoding lanes (lane · 128 + splits): 0 attention_decode_f32; 1 the tensor cores in one kernel (one block or a
    // cluster); 2 the tensor cores' parts and the combine; 3 SIMT.
    private static readonly int[] FloatDecodeLanes = [0, 384 + 1, 384 + 3, 384 + 8];
    private static readonly int[] HalfDecodeLanes = [128 + 1, 128 + 2, 128 + 4, 128 + 8, 256 + 2, 256 + 3, 256 + 16, 384 + 1, 384 + 4];

    // Vulkan's (lane · 128 + splits): 0 the SIMT decoding kernel at its split counts (merged by attention_combine past
    // one), over a float16 cache 1 the KHR cooperative lane and 2 the cooperative_matrix2 lane at their split counts.
    private static readonly int[] VulkanDecodeSplits = [1, 4, 16];
    private static readonly int[] VulkanHalfDecodeLanes = [1, 4, 16, 128 + 1, 128 + 4, 128 + 16, 256 + 1, 256 + 4, 256 + 16];

    private static bool OnVulkan(Device device) => device.Backend is VulkanBackend;

    // HIP's decoding lanes: its decoding kernels' split counts (HipBackend.DecodeSplits; a cache of 1,024 positions takes
    // up to 4 splits of whole tiles, one of 512 up to 2); its prompt lanes 0 the decoding kernel (a block a row) and 1 the
    // tiled kernel (8 rows a block, or the most the device's LDS allows).
    private static readonly int[] HipDecodeSplits = [1, 2, 4];

    private static bool OnHip(Device device) => device.Backend is HipBackend;

    // IDRAK_HIP_ATTENTION_ROWS as the process was given it (restored after a forced prompt lane).
    private static readonly int? HipRowsSetting = HipBackend.AttentionRowsSetting(Environment.GetEnvironmentVariable(HipBackend.AttentionRowsVariable));

    // Whether Vulkan offers a forced lane for head size `dim` (the cooperative lane only where the device has float16
    // cooperative matrices and its kernel builds).
    private static bool VulkanOffers(Device device, int lane, int dim) =>
        lane < 128 || (lane < 256 ? ((VulkanBackend)device.Backend).HalfCoopOffered(dim) : ((VulkanBackend)device.Backend).HalfCoop2Offered(dim));

    // Forces the device's decoding lane (null: the measured one again).
    private static void ForceDecodeLane(Device device, int? lane)
    {
        if (OnHip(device))
        {
            HipBackend.DecodeSplits = lane;
        }
        else if (OnVulkan(device))
        {
            VulkanBackend.AttentionSplits = lane % 128;
            VulkanBackend.HalfCoopLane = lane is int forced ? forced is >= 128 and < 256 : null;
            VulkanBackend.HalfCoop2Lane = lane is int forced2 ? forced2 >= 256 : null;
        }
        else
        {
            CudaBackend.ForcedDecodeLane = lane;
        }
    }

    // Forces the device's prompt lane (Vulkan: 0 the decoding kernel, 1 the tiled kernel, 2 the cooperative lane: over a
    // float16 cache its KHR float16 one, over a float32 cache its cooperative_matrix2 bfloat16-term one; 3 the
    // cooperative_matrix2 lane over a float16 cache; null: the measured one again).
    private static void ForcePromptLane(Device device, int? lane)
    {
        if (OnHip(device))
        {
            HipBackend.ForcedAttentionRows = lane is null ? HipRowsSetting : lane == 0 ? 1 : 8;
        }
        else if (OnVulkan(device))
        {
            VulkanBackend.TiledAttentionKernel = lane is int forced && forced < 2 ? forced == 1 : null;
            VulkanBackend.HalfCoopLane = lane is int coop ? coop == 2 : null;
            VulkanBackend.FloatCoopLane = lane is int floats ? floats == 2 : null;
            VulkanBackend.HalfCoop2Lane = lane is int coop2 ? coop2 == 3 : null;
        }
        else
        {
            CudaBackend.ForcedPromptLane = lane;
        }
    }

    // The CPU's auto cache, the precision gate's choice over a decoder's layers: float16 (the CPU's float16 rows) where the
    // key and value weights' types admit one float16 rounding (q8_0, q4_k), float32 for float16 and float32 weights;
    // float32 asked for (the format, IDRAK_KV_CACHE_TYPE through the default layout) cached float32 whatever the weights;
    // the float16 cache auto chose decodes.
    internal static void CpuAutoHalf(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            Skip($"the CPU's auto cache (not on {device})");
            return;
        }

        var letters = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .");
        var spec = new DecoderSpec
        {
            Vocabulary = letters.VocabularySize, Dim = 256, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 64, FfDim = 256, MaxPositions = 64,
            Rope = new RopeSettings(10000f), NormEpsilon = 1e-5f,
        };
        var float16 = KeyValueLayouts.For(KeyValueFormat.Float16);
        var float32 = KeyValueLayouts.For(KeyValueFormat.Float32);
        foreach (var (type, expected) in new (IElementType?, IKeyValueLayout)[]
        {
            (Idrak.Types.Q8_0.Type, float16), (Idrak.Types.Q4_K.Type, float16), (Idrak.Abstraction.Types.F16.Type, float32), (null, float32),
        })
        {
            using var model = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 1 });
            int stored = 0;
            if (type is not null)
            {
                foreach (var attention in model.Descendants().OfType<CausalSelfAttention>())
                {
                    foreach (var linear in new[] { attention.Key, attention.Value })
                    {
                        // W [out, in] from the layer's [in, out] values, written as the type stores it.
                        var values = ((Idrak.Abstraction.Modules.ILinearLayer)linear).WeightValues();
                        var rowsFirst = new float[values.Length];
                        for (int c = 0; c < linear.InFeatures; c++)
                        {
                            for (int o = 0; o < linear.OutFeatures; o++)
                            {
                                rowsFirst[o * linear.InFeatures + c] = values[c * linear.OutFeatures + o];
                            }
                        }

                        var bytes = new byte[type.ByteCount(rowsFirst.Length)];
                        type.Write(rowsFirst, bytes);
                        linear.HoldStored(Tensor.Stored(type, bytes, [linear.OutFeatures, linear.InFeatures], device));
                        stored++;
                    }
                }

                Check(stored == 2 * spec.Layers, $"{type.Name}: every layer's key and value weights held as stored ({stored})");
            }

            string what = type is null ? "float32 weights" : $"{type.Name} key and value weights";
            var auto = new TextGenerator(model, letters, 64) { CacheFormat = KeyValueFormat.Auto, KeepCache = false };
            Check(ReferenceEquals(auto.ChosenCacheLayout, expected),
                $"{what}: auto on the CPU caches {KeyValueLayouts.NameOf(auto.ChosenCacheLayout)}, expected {KeyValueLayouts.NameOf(expected)}");
            var forced = new TextGenerator(model, letters, 64) { CacheFormat = KeyValueFormat.Float32, KeepCache = false };
            Check(ReferenceEquals(forced.ChosenCacheLayout, float32), $"{what}: float32 asked for caches {KeyValueLayouts.NameOf(forced.ChosenCacheLayout)}");
            if (ReferenceEquals(expected, float16))
            {
                var result = auto.Generate("abc", new GenerationOptions { NumPredict = 4, Temperature = 0f, Seed = 1 });
                Check(result.Stats.GeneratedTokens > 0, $"{what}: the float16 cache auto chose decodes ({result.Stats.GeneratedTokens} tokens, {result.DoneReason})");
            }
        }

        // IDRAK_KV_CACHE_TYPE=float32 (as --kv float32 names the format): the default layout float32, which no gate changes.
        string? saved = Environment.GetEnvironmentVariable(KeyValueLayouts.FormatVariable);
        try
        {
            Environment.SetEnvironmentVariable(KeyValueLayouts.FormatVariable, "float32");
            Check(ReferenceEquals(KeyValueLayouts.DefaultLayout, float32), $"IDRAK_KV_CACHE_TYPE=float32: the default layout {KeyValueLayouts.NameOf(KeyValueLayouts.DefaultLayout)}");
            Environment.SetEnvironmentVariable(KeyValueLayouts.FormatVariable, null);
            Check(KeyValueLayouts.FormatOf(KeyValueLayouts.DefaultLayout) == KeyValueFormat.Auto, "IDRAK_KV_CACHE_TYPE not set: the default layout auto");
        }
        finally
        {
            Environment.SetEnvironmentVariable(KeyValueLayouts.FormatVariable, saved);
        }
    }

    internal static void KeyValueHalfLanes(Device device)
    {
        Check(KeyValueLayouts.Chosen(KeyValueLayouts.For(KeyValueFormat.Auto), []) == KeyValueLayouts.For(KeyValueFormat.Float32),
            "auto with no layers to judge caches float32");
        Check(KeyValueLayouts.FormatOf(KeyValueLayouts.For(KeyValueFormat.Float16)) == KeyValueFormat.Float16, "the float16 layout's format");
        if (!device.Backend.SupportsHalfKeyValues(128))
        {
            Skip($"{device} holds no float16 key/value cache");
        }

        var random = new Random(11);
        var lines = new List<string>();
        foreach (int dim in new[] { 64, 128 })
        {
            foreach (var (rowsPerHead, steps) in new[] { (2, 1), (9, 1), (6, 3) })
            {
                const int heads = 2, filled = 700, capacity = 1024;
                float scale = 1f / MathF.Sqrt(dim);
                float[] q = Spread(random, heads * rowsPerHead * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
                using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
                using var kt = Tensor.From(k, [heads, filled, dim], device);
                using var vt = Tensor.From(v, [heads, filled, dim], device);
                using var zero = Tensor.From([0f], [1], device);
                using var position = Tensor.From([filled - steps + 0f], [1], device);
                foreach (var format in new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 })
                {
                    bool half = format == KeyValueFormat.Float16;
                    using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
                    cache.Layout.Write(kt, vt, cache, zero);
                    double[] stored = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, filled - steps, dim, scale);
                    double[] given = Reference(q, k, v, heads, rowsPerHead, steps, filled - steps, dim, scale);
                    foreach (int lane in OnHip(device) ? HipDecodeSplits : OnVulkan(device) ? half ? VulkanHalfDecodeLanes : VulkanDecodeSplits : half ? HalfDecodeLanes : FloatDecodeLanes)
                    {
                        ForceDecodeLane(device, lane);
                        try
                        {
                            if (!Offers(qt, cache, position, steps, scale, half))
                            {
                                lines.Add($"decode {format} dim {dim} rows {rowsPerHead} steps {steps} lane {lane}: not offered here");
                                continue;
                            }

                            using var y = half ? Tensor.AttentionDecodeHalf(qt, cache, position, steps, scale) : Tensor.AttentionDecode(qt, cache, position, steps, scale);
                            float[] got = y.ToArray();
                            double own = RelativeRms(got, stored), total = RelativeRms(got, given);
                            lines.Add($"decode {format} dim {dim} rows {rowsPerHead} steps {steps} lane {lane}: {own:E2} (stored), {total:E2} (given)");
                            Check(own <= (half ? 1e-5 : 1e-6), $"decoding lane {lane} over a {format} cache (dim {dim}, {rowsPerHead} rows a head, {steps} steps): {own:E2} from the float64 reference over the cache as stored");
                            Check(!half || total <= 6e-4, $"decoding lane {lane} over a float16 cache: {total:E2} from the float64 reference over the keys and values as given");
                        }
                        finally
                        {
                            ForceDecodeLane(device, null);
                        }
                    }
                }
            }

            // A window of 100 positions and capped scores (cap 3): the SIMT lanes and attention_decode_f32.
            {
                const int heads = 2, rowsPerHead = 4, steps = 2, filled = 300, capacity = 512, window = 100;
                const float cap = 3f;
                float scale = 1f / MathF.Sqrt(dim);
                var variant = new AttentionVariant(window, cap);
                float[] q = Spread(random, heads * rowsPerHead * dim, 2f), k = Spread(random, heads * filled * dim, 2f), v = Spread(random, heads * filled * dim, 1f);
                using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
                using var kt = Tensor.From(k, [heads, filled, dim], device);
                using var vt = Tensor.From(v, [heads, filled, dim], device);
                using var zero = Tensor.From([0f], [1], device);
                using var position = Tensor.From([filled - steps + 0f], [1], device);
                foreach (var format in new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 })
                {
                    bool half = format == KeyValueFormat.Float16;
                    using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
                    cache.Layout.Write(kt, vt, cache, zero);
                    double[] stored = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, filled - steps, dim, scale, window, cap);
                    foreach (int lane in OnHip(device) ? new[] { 1, 2 } : OnVulkan(device) ? half ? new[] { 1, 4, 128 + 1, 128 + 4, 256 + 1, 256 + 4 } : new[] { 1, 4 } : half ? new[] { 384 + 1, 384 + 4 } : new[] { 0, 384 + 1, 384 + 4 })
                    {
                        if (OnVulkan(device) && !VulkanOffers(device, lane, dim))
                        {
                            lines.Add($"decode {format} dim {dim} window {window} cap {cap} lane {lane}: not offered here");
                            continue;
                        }

                        ForceDecodeLane(device, lane);
                        try
                        {
                            using var y = half ? Tensor.AttentionDecodeHalf(qt, cache, position, steps, scale, variant) : Tensor.AttentionDecode(qt, cache, position, steps, scale, variant);
                            double own = RelativeRms(y.ToArray(), stored);
                            lines.Add($"decode {format} dim {dim} window {window} cap {cap} lane {lane}: {own:E2} (stored)");
                            Check(own <= (half ? 1e-5 : 1e-6), $"decoding lane {lane} over a {format} cache with a window and capped scores (dim {dim}): {own:E2} from the float64 reference");
                        }
                        finally
                        {
                            ForceDecodeLane(device, null);
                        }
                    }
                }
            }

            // Prompts: 40 steps after 17 positions, and 150 after 30 (blocks of rows seeing from one tile of keys to six), two
            // query heads a cache head.
            foreach (var (before, steps, capacity) in new[] { (17, 40, 64), (30, 150, 192) })
            {
                const int heads = 2, group = 2;
                int rowsPerHead = group * steps, filled = before + steps;
                float scale = 1f / MathF.Sqrt(dim);
                float[] q = Spread(random, heads * rowsPerHead * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
                using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
                using var kt = Tensor.From(k, [heads, filled, dim], device);
                using var vt = Tensor.From(v, [heads, filled, dim], device);
                using var zero = Tensor.From([0f], [1], device);
                using var position = Tensor.From([before + 0f], [1], device);
                foreach (var format in new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 })
                {
                    bool half = format == KeyValueFormat.Float16;
                    using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
                    cache.Layout.Write(kt, vt, cache, zero);
                    double[] stored = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, before, dim, scale);
                    double[] given = Reference(q, k, v, heads, rowsPerHead, steps, before, dim, scale);
                    foreach (int lane in OnVulkan(device) ? half ? new[] { 0, 1, 2, 3 } : new[] { 0, 1, 2 } : half && !OnHip(device) ? new[] { 1 } : new[] { 0, 1 })
                    {
                        if (OnVulkan(device) && (lane == 2 && !(half ? VulkanOffers(device, 128, dim) : ((VulkanBackend)device.Backend).FloatCoopOffered(dim))
                            || lane == 3 && !VulkanOffers(device, 256, dim)))
                        {
                            lines.Add($"prompt {format} dim {dim} lane {lane}: not offered here");
                            continue;
                        }

                        ForcePromptLane(device, lane);
                        try
                        {
                            using var y = half ? Tensor.AttentionTiledHalf(qt, cache, position, steps, scale) : Tensor.AttentionTiled(qt, cache.Keys, cache.Values, position, steps, scale);
                            if (y is null)
                            {
                                lines.Add($"prompt {format} dim {dim} lane {lane}: no tiled pass here (the decoding pass instead)");
                                continue;
                            }

                            float[] got = y.ToArray();
                            double own = RelativeRms(got, stored), total = RelativeRms(got, given);
                            lines.Add($"prompt {format} dim {dim} steps {steps} lane {lane}: {own:E2} (stored), {total:E2} (given)");
                            Check(own <= (half ? 1e-5 : 1e-6), $"prompt lane {lane} over a {format} cache (dim {dim}, {steps} steps): {own:E2} from the float64 reference over the cache as stored");
                            Check(!half || total <= 6e-4, $"prompt lane {lane} over a float16 cache: {total:E2} from the float64 reference over the keys and values as given");

                            // Vulkan's lanes take a window and capped scores in prompts too (a window of 20, a cap of 3).
                            if (OnVulkan(device))
                            {
                                var windowed = new AttentionVariant(20, 3f);
                                double[] reference = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, before, dim, scale, 20, 3f);
                                using var w = half ? Tensor.AttentionTiledHalf(qt, cache, position, steps, scale, windowed)! : Tensor.AttentionTiled(qt, cache.Keys, cache.Values, position, steps, scale, windowed);
                                double error = RelativeRms(w.ToArray(), reference);
                                lines.Add($"prompt {format} dim {dim} window 20 cap 3 lane {lane}: {error:E2} (stored)");
                                Check(error <= (half ? 1e-5 : 1e-6), $"prompt lane {lane} over a {format} cache with a window and capped scores (dim {dim}): {error:E2} from the float64 reference");
                            }
                        }
                        finally
                        {
                            ForcePromptLane(device, null);
                        }
                    }
                }
            }
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.WriteAllLines(path, lines);
        }
    }

    // The paths outside the lanes over a float16 cache (the span kernels: the tiled one where it takes the head size, and
    // the generic one, forced there too), each against the float64 reference: within float32 arithmetic of the cache as
    // stored, within the float16 rounding's bound of the keys and values as given.
    internal static void KeyValueHalfSpans(Device device)
    {
        if (!device.Backend.SupportsHalfKeyValues(128))
        {
            Skip($"{device} holds no float16 key/value cache");
        }

        var random = new Random(23);
        var lines = new List<string>();
        foreach (int dim in new[] { 64, 128, 80, 90, 130, 320, 600 })
        {
            if (!device.Backend.SupportsHalfKeyValues(dim))
            {
                Check(dim > 256, $"a float16 cache of head size {dim}: held wherever the generic span kernel's class fits a device");
                lines.Add($"dim {dim}: no float16 cache of this head size here");
                continue;
            }

            // CUDA: the tiled span kernel where it takes the head size, and the generic one forced; Vulkan has the tiled one.
            foreach (bool generic in OnVulkan(device) ? new[] { false } : PtxKernels.SpanFloatDim(dim) > 0 ? new[] { false, true } : [true])
            {
                CudaBackend.ForcedGenericHalfSpans = generic;
                try
                {
                    HalfCausalPaths(device, random, dim, generic ? "generic" : "tiled", lines);
                    HalfImageSpans(device, random, dim, generic ? "generic" : "tiled", lines);
                }
                finally
                {
                    CudaBackend.ForcedGenericHalfSpans = false;
                }
            }
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.AppendAllLines(path, lines);
        }
    }

    // Causal ranges from the position (two cache rows, two query heads each, three steps after 297 positions): plain, a
    // window of 100 with scores capped at 3, a position bias over the filled slots (its rows repeating over the cache
    // rows) and all three; then decoding through the device's own pass where the lanes do not take the head size.
    private static void HalfCausalPaths(Device device, Random random, int dim, string kernel, List<string> lines)
    {
        const int heads = 2, group = 2, steps = 3, filled = 300, capacity = 512, window = 100;
        int rows = group * steps;
        float scale = 1f / MathF.Sqrt(dim);
        float[] q = Spread(random, heads * rows * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
        float[] bias = Spread(random, rows * filled, 1.5f);
        using var qt = Tensor.From(q, [heads, rows, dim], device);
        using var kt = Tensor.From(k, [heads, filled, dim], device);
        using var vt = Tensor.From(v, [heads, filled, dim], device);
        using var bt = Tensor.From(bias, [rows, filled], device);
        using var zero = Tensor.From([0f], [1], device);
        using var position = Tensor.From([filled - steps + 0f], [1], device);
        using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16));
        cache.Layout.Write(kt, vt, cache, zero);
        float[] hk = Halved(k), hv = Halved(v);
        foreach (var (name, variant, biased) in new[]
                 {
                     ("causal", default(AttentionVariant), false), ($"window {window}, cap 3", new AttentionVariant(window, 3f), false),
                     ("bias", default(AttentionVariant), true), ($"bias, window {window}, cap 3", new AttentionVariant(window, 3f), true),
                 })
        {
            (int, int) Range(int h, int i)
            {
                int limit = filled - steps + i % steps + 1;
                return (variant.Window > 0 && limit > variant.Window ? limit - variant.Window : 0, limit);
            }

            double Bias(int h, int i, int c) => biased ? bias[(h * rows + i) % rows * filled + c] : 0;
            double[] stored = SpanReference(q, hk, hv, heads, heads, rows, filled, dim, scale, Range, variant.Softcap, Bias);
            double[] given = SpanReference(q, k, v, heads, heads, rows, filled, dim, scale, Range, variant.Softcap, Bias);
            using var y = Tensor.AttentionComposedHalf(qt, cache, position, steps, scale, variant, biased ? bt : null);
            float[] got = y.ToArray();
            double own = RelativeRms(got, stored), total = RelativeRms(got, given);
            lines.Add($"causal {kernel} dim {dim} {name}: {own:E2} (stored), {total:E2} (given)");
            Check(own <= 1e-5, $"the {kernel} span kernel over a float16 cache ({name}, dim {dim}): {own:E2} from the float64 reference over the cache as stored");
            Check(total <= 6e-4, $"the {kernel} span kernel over a float16 cache ({name}, dim {dim}): {total:E2} from the float64 reference over the keys and values as given");
        }

        if (OnVulkan(device) || !PtxKernels.AttentionTakes(dim))
        {
            double[] stored = SpanReference(q, hk, hv, heads, heads, rows, filled, dim, scale, (h, i) => (0, filled - steps + i % steps + 1));
            using var y = Tensor.AttentionDecodeHalf(qt, cache, position, steps, scale);
            double own = RelativeRms(y.ToArray(), stored);
            lines.Add($"decode {kernel} dim {dim}: {own:E2} (stored)");
            Check(own <= 1e-5, $"decoding over a float16 cache of head size {dim} (the device's own pass): {own:E2} from the float64 reference");
        }
    }

    // An image prefill's ranges: two sequences (two tables) of 40 steps after 17 positions, one cache row each read by two
    // query heads; causal, the image block [10, 25) seen whole, row 5 of nothing, the second sequence a window of 30;
    // plain and capped at 2.5.
    private static void HalfImageSpans(Device device, Random random, int dim, string kernel, List<string> lines)
    {
        const int sequences = 2, group = 2, before = 17, steps = 40, capacity = 64;
        int kvHeads = sequences, heads = kvHeads * group, filled = before + steps;
        float scale = 1f / MathF.Sqrt(dim);
        var starts = new float[sequences * steps];
        var ends = new float[sequences * steps];
        for (int b = 0; b < sequences; b++)
        {
            for (int i = 0; i < steps; i++)
            {
                int end = before + (i is >= 10 and < 25 ? 25 : i + 1), start = b == 1 && end > 30 ? end - 30 : 0;
                (starts[b * steps + i], ends[b * steps + i]) = i == 5 ? (0f, 0f) : (start, end);
            }
        }

        float[] q = Spread(random, heads * steps * dim, 1f), k = Spread(random, kvHeads * filled * dim, 1f), v = Spread(random, kvHeads * filled * dim, 2f);
        using var qt = Tensor.From(q, [heads, steps, dim], device);
        using var kt = Tensor.From(k, [kvHeads, filled, dim], device);
        using var vt = Tensor.From(v, [kvHeads, filled, dim], device);
        using var st = Tensor.From(starts, [sequences * steps], device);
        using var en = Tensor.From(ends, [sequences * steps], device);
        using var zero = Tensor.From([0f], [1], device);
        using var cache = new KeyValueCache(kvHeads, capacity, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16));
        cache.Layout.Write(kt, vt, cache, zero);
        (int, int) Range(int h, int i) => ((int)starts[h / (heads / sequences) * steps + i], (int)ends[h / (heads / sequences) * steps + i]);
        foreach (float cap in new[] { 0f, 2.5f })
        {
            double[] stored = SpanReference(q, Halved(k), Halved(v), heads, kvHeads, steps, filled, dim, scale, Range, cap);
            double[] given = SpanReference(q, k, v, heads, kvHeads, steps, filled, dim, scale, Range, cap);
            using var y = cache.Layout.AttendSpans(qt, cache, st, en, scale, new AttentionVariant(0, cap), null);
            float[] got = y.ToArray();
            double own = RelativeRms(got, stored), total = RelativeRms(got, given);
            lines.Add($"spans {kernel} dim {dim} cap {cap}: {own:E2} (stored), {total:E2} (given)");
            Check(own <= 1e-5, $"image spans over a float16 cache (the {kernel} span kernel, dim {dim}, cap {cap}): {own:E2} from the float64 reference over the cache as stored");
            Check(total <= 6e-4, $"image spans over a float16 cache (the {kernel} span kernel, dim {dim}, cap {cap}): {total:E2} from the float64 reference over the keys and values as given");
            Check(got.AsSpan(5 * dim, dim).IndexOfAnyExcept(0f) < 0, "a row of no slots gets zeros");
        }
    }

    // The layers over a float16 cache against the same layers over a float32 cache, token by token and a prompt at once:
    // the multi-head attention layer (head size 8), a decoder (head size 6; with a window and capped scores through the
    // kernels, and with the window kernels off through the composed path; an image block in the prompt), a multi-head
    // attention layer and a decoder block with a position bias (head size 4). Each within the float16 rounding of the keys
    // and values.
    internal static void KeyValueHalfLayers(Device device)
    {
        if (!device.Backend.SupportsHalfKeyValues(128))
        {
            Skip($"{device} holds no float16 key/value cache");
        }

        var float32 = KeyValueLayouts.For(KeyValueFormat.Float32);
        var float16 = KeyValueLayouts.For(KeyValueFormat.Float16);
        var lines = new List<string>();
        // The outputs a step at a time (or the whole input as one prompt): `opens` when the model opens no step itself (a
        // bare layer; a Sequential opens its own).
        float[][] Decode(Func<Tensor, DecodingContext, Tensor> model, IKeyValueLayout layout, float[][] inputs, int[] shape, bool prompt, bool opens)
        {
            using var context = new DecodingContext(device, 1, 16, layout);
            var outputs = new List<float[]>();
            using var noGrad = Autograd.NoGrad();
            for (int at = 0; at < inputs.Length;)
            {
                int count = prompt ? inputs.Length : 1;
                using var scope = new TensorScope();
                float[] x = [.. inputs.Skip(at).Take(count).SelectMany(row => row)];
                if (opens)
                {
                    context.BeginStep(count);
                }

                float[] y = model(Tensor.From(x, [1, count, .. shape[2..]], device), context).ToArray();
                if (opens)
                {
                    context.EndStep(count);
                }

                int per = y.Length / count;
                for (int i = 0; i < count; i++)
                {
                    outputs.Add(y[(i * per)..((i + 1) * per)]);
                }

                at += count;
            }

            return [.. outputs];
        }

        void Compare(string name, Func<Tensor, DecodingContext, Tensor> model, float[][] inputs, int[] shape, bool opens = false)
        {
            foreach (bool prompt in new[] { false, true })
            {
                var reference = Decode(model, float32, inputs, shape, prompt, opens);
                var half = Decode(model, float16, inputs, shape, prompt, opens);
                float largest = 0f;
                for (int i = 0; i < inputs.Length; i++)
                {
                    for (int j = 0; j < reference[i].Length; j++)
                    {
                        largest = MathF.Max(largest, MathF.Abs(reference[i][j] - half[i][j]) / MathF.Max(1f, MathF.Abs(reference[i][j])));
                    }

                    AssertClose(reference[i], half[i], 1e-2f, $"{name}, {(prompt ? "prompt" : "token by token")}, position {i}");
                }

                lines.Add($"{name} {(prompt ? "prompt" : "steps")}: {largest:E2} from the float32 cache's");
            }
        }

        int[] ids = [1, 5, 3, 7, 2, 9, 4, 8, 6, 10];
        float[][] tokens = [.. ids.Select(id => new[] { (float)id })];
        var (attentionModel, _) = TinyLanguageModel(device);
        using (attentionModel)
        {
            Compare("multi-head attention", attentionModel.ForwardCached, tokens, [1, 1]);
        }

        bool saved = CausalSelfAttention.WindowKernels;
        try
        {
            foreach (bool kernels in new[] { true, false })
            {
                CausalSelfAttention.WindowKernels = kernels;
                foreach (var (name, spec) in new[] { ("decoder", SmallSpec), ("decoder, window 3, cap 5", SmallSpec with { SlidingWindow = 3, AttentionSoftcap = 5f }) })
                {
                    using var decoder = spec.Build(new RandomWeights(41), new DecoderBuildOptions { Device = device });
                    Compare($"{name}{(kernels ? "" : ", window kernels off")}", decoder.ForwardCached, tokens, [1, 1]);
                }
            }
        }
        finally
        {
            CausalSelfAttention.WindowKernels = saved;
        }

        // An image block in the prompt (seen whole), then tokens a step at a time: the decoder's image spans over the cache
        // (IKeyValueLayout.AttendSpans), plain and with a window of 3 and scores capped at 5.
        foreach (var (name, spec) in new[] { ("decoder with an image", SmallSpec), ("decoder with an image, window 3, cap 5", SmallSpec with { SlidingWindow = 3, AttentionSoftcap = 5f }) })
        {
            using var decoder = spec.Build(new RandomWeights(41), new DecoderBuildOptions { Device = device });
            float[] features = RandomArray(new Random(9), 4 * spec.Dim);
            float[] Run(IKeyValueLayout layout)
            {
                using var context = new DecodingContext(device, 1, 16, layout);
                using var noGrad = Autograd.NoGrad();
                using var scope = new TensorScope();
                var image = Tensor.From(features, [4, spec.Dim], device);
                var outputs = new List<float>(decoder.ForwardCached(Tensor.From([1f, 5, 0, 0, 0, 0, 3, 7, 2, 9], [1, 10], device), [new PromptImage(2, image)],
                    new ImageBlocksRule(), context).ToArray());
                foreach (int id in new[] { 4, 8, 6 })
                {
                    outputs.AddRange(decoder.ForwardCached(Tensor.From([(float)id], [1, 1], device), context).ToArray());
                }

                return [.. outputs];
            }

            float[] reference = Run(float32), half = Run(float16);
            float largest = 0f;
            for (int j = 0; j < reference.Length; j++)
            {
                largest = MathF.Max(largest, MathF.Abs(reference[j] - half[j]) / MathF.Max(1f, MathF.Abs(reference[j])));
            }

            AssertClose(reference, half, 1e-2f, name);
            lines.Add($"{name}: {largest:E2} from the float32 cache's");
        }

        // A position bias: a causal multi-head attention layer and a decoder block over hidden states.
        const int d = 16, heads = 4;
        var random = new Random(31);
        float[][] states = [.. Enumerable.Range(0, 9).Select(_ => RandomArray(random, d))];
        var relative = new RelativePositionBias(heads, 4, bidirectional: false, device, new Random(2));
        using (var layer = new MultiHeadAttention(new Linear(d, 3 * d, device: device, random: random), new Linear(d, d, device: device, random: random), heads, causal: true)
               { PositionBias = relative })
        {
            Compare("multi-head attention with a position bias", layer.ForwardCached, states, [1, 1, d], opens: true);
        }

        var bias = new RelativePositionBias(heads, 3, bidirectional: false, device, new Random(5));
        var attention = new CausalSelfAttention(d, heads, heads, d / heads, null, 9, device: device, random: random) { PositionBias = bias };
        using (var block = new Sequential(new DecoderBlock(new RMSNorm(d, device: device), attention, new RMSNorm(d, device: device),
                   new FeedForward(d, 2 * d, false, FeedForwardActivation.Gelu, device: device, random: random))))
        {
            Compare("a decoder block with a position bias", block.ForwardCached, states, [1, 1, d]);
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.AppendAllLines(path, lines);
        }
    }

    // The cache's writes, bit for bit: each key and value rounded to nearest even as .NET's (Half) conversion rounds it
    // (ties both ways, float16 subnormals and their ties, the largest float16 and the overflow past it, infinities, signed
    // zeros; a NaN stays a NaN, its payload the device's), by the device's write and by its fused norm/rope pass where it
    // has one.
    internal static void KeyValueHalfWrites(Device device)
    {
        const int heads = 2, steps = 3, dim = 64;
        if (!device.Backend.SupportsHalfKeyValues(dim))
        {
            Skip($"{device} holds no float16 key/value cache");
        }

        float[] edges =
        [
            0f, -0f, 1f, -1f, 65504f, 65519.99f, 65520f, -65520f, 1e10f, float.PositiveInfinity, float.NegativeInfinity, float.Epsilon,
            MathF.Pow(2, -14), MathF.Pow(2, -24), MathF.Pow(2, -25), -MathF.Pow(2, -25), MathF.Pow(2, -25) * 1.0001f, 3 * MathF.Pow(2, -25),
            5 * MathF.Pow(2, -25), 1 + MathF.Pow(2, -11), 1 + 3 * MathF.Pow(2, -11), -(1 + 3 * MathF.Pow(2, -11)), 1023.5f, 1024.5f, 2049f,
            2051f, 0.1f, -0.3f, 3.14159265f, 6.0975552e-5f, 6.1035156e-5f - 2.9802322e-8f, 1e-8f, -1e-8f, 4.0e-5f, -6.0e-6f,
            BitConverter.UInt32BitsToSingle(0x477FEFFF), BitConverter.UInt32BitsToSingle(0x387FC000), BitConverter.UInt32BitsToSingle(0x387FE000),
            float.NaN, BitConverter.UInt32BitsToSingle(0x7FC12345), BitConverter.UInt32BitsToSingle(0xFF800001),
        ];
        var random = new Random(5);
        float[] keys = new float[heads * steps * dim], values = new float[keys.Length];
        for (int i = 0; i < keys.Length; i++)
        {
            // The edge values, then numbers spread over every float16 binade and past it, either sign.
            keys[i] = i < edges.Length ? edges[i] : (float)((random.NextDouble() * 2 - 1) * Math.Pow(2, random.Next(-28, 18)));
            values[i] = i < edges.Length ? -edges[edges.Length - 1 - i] : BitConverter.UInt32BitsToSingle((uint)random.Next() << 1 | (uint)random.Next(2));
        }

        var lines = new List<string>();
        using var kt = Tensor.From(keys, [heads, steps, dim], device);
        using var vt = Tensor.From(values, [heads, steps, dim], device);
        using var position = Tensor.From([4f], [1], device);
        int Compare(string name, KeyValueCache cache, float[] k, float[] v)
        {
            int capacity = cache.Capacity;
            int wrong = 0, compared = 0;
            foreach (var (cached, given) in new[] { (cache.Keys, k), (cache.Values, v) })
            {
                float[] words = cached.ToArray();
                for (int h = 0; h < heads; h++)
                {
                    for (int t = 0; t < steps; t++)
                    {
                        for (int d = 0; d < dim; d++)
                        {
                            int slot = 4 + t;
                            float x = given[(h * steps + t) * dim + d];
                            uint word = slot < capacity ? BitConverter.SingleToUInt32Bits(words[(h * capacity + slot) * (dim / 2) + d / 2]) : 0;
                            ushort got = (ushort)(word >> (16 * (d % 2))), expected = BitConverter.HalfToUInt16Bits((Half)x);
                            bool same = float.IsNaN(x) ? (got & 0x7C00) == 0x7C00 && (got & 0x3FF) != 0 : got == expected;
                            if (slot < capacity && !same && wrong++ < 8)
                            {
                                lines.Add($"{name}: {x:R} (0x{BitConverter.SingleToUInt32Bits(x):X8}) cached as 0x{got:X4}, not 0x{expected:X4}");
                            }

                            compared += slot < capacity ? 1 : 0;
                        }
                    }
                }

                // Slots before the position, and past the capacity, are not written (the cache starts at zeros).
                for (int h = 0; h < heads; h++)
                {
                    for (int slot = 0; slot < 4; slot++)
                    {
                        Check(words.AsSpan((h * capacity + slot) * (dim / 2), dim / 2).IndexOfAnyExcept(0f) < 0, $"{name}: slot {slot} before the position was written");
                    }
                }
            }

            lines.Add($"{name}: {compared - wrong} of {compared} values bit for bit");
            return wrong;
        }

        using (var cache = new KeyValueCache(heads, 6, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16)))
        {
            cache.Layout.Write(kt, vt, cache, position);                      // slots 4, 5 and (past the capacity, not written) 6
            Check(Compare("the write", cache, keys, values) == 0, "the float16 cache's write rounds every key and value as the CPU's conversion does");
        }

        // The fused pass: no norms and no rotation, so it writes the keys and values as given ([batch, steps, kvHeads · dim]);
        // the keys' numbers for both (each value passes through a product by 1 there, which may quiet a NaN's payload).
        float[] Rows(float[] x)
        {
            var rows = new float[x.Length];
            for (int h = 0; h < heads; h++)
            {
                for (int t = 0; t < steps; t++)
                {
                    Array.Copy(x, (h * steps + t) * dim, rows, (t * heads + h) * dim, dim);
                }
            }

            return rows;
        }

        using (var cache = new KeyValueCache(heads, 8, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16)))
        using (var q = Tensor.From(Rows(keys), [1, steps, heads * dim], device))
        using (var k = Tensor.From(Rows(keys), [1, steps, heads * dim], device))
        using (var v = Tensor.From(Rows(keys), [1, steps, heads * dim], device))
        using (var positions = Tensor.From([4f, 5f, 6f], [steps], device))
        using (var scope = new TensorScope())
        {
            if (RMSNorm.NormRopeHeads(q, k, v, heads, heads, dim, null, null, null, null, positions, false, cache, position) is null)
            {
                lines.Add("the fused pass: none here");
            }
            else
            {
                Check(Compare("the fused pass", cache, keys, keys) == 0, "the fused norm/rope pass rounds every key and value into the float16 cache as the CPU's conversion does");
            }
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.AppendAllLines(path, lines);
        }
    }

    // A float16 cache the device would not hold (Vulkan: a storage larger than its kernels bind, here a binding range
    // lowered for the test) is never chosen: auto takes float32 for caches of that size, and the float16 layout asked
    // for is refused when the generator chooses its layout, naming why, rather than mid-generation; the float32 cache past
    // one binding still runs (through the host).
    internal static void KeyValueHalfBinding(Device device)
    {
        if (!OnVulkan(device) || !device.Backend.SupportsHalfKeyValues(64))
        {
            Skip($"{device}: the binding range is Vulkan's (and the device holds a float16 cache)");
        }

        var backend = (VulkanBackend)device.Backend;
        var lines = new List<string>();
        long saved = backend.LimitStorageRange(64 << 10);                        // 64 KiB a binding
        try
        {
            // A layer of 2 key/value heads of size 64: 100 positions are 6,400 words (25.6 KB), 1,000 are 64,000 (256 KB).
            var layer = new HalfLayer(2, 64, positions => device.Backend.HalfKeyValueRefusal(64, 2 * positions * 32));
            string? refused = layer.HalfCacheRefusal(1000);
            Check(layer.HalfCacheRefusal(100) is null && refused is not null, $"refusal at 100 positions: {layer.HalfCacheRefusal(100) ?? "none"}; at 1000: {refused ?? "none"}");
            lines.Add($"1000 positions: {refused}");
            var auto = KeyValueLayouts.For(KeyValueFormat.Auto);
            var float16 = KeyValueLayouts.For(KeyValueFormat.Float16);
            Check(KeyValueLayouts.ChosenAt(auto, [layer], 100) == float16, "auto caches float16 where the device holds the cache");
            Check(KeyValueLayouts.ChosenAt(auto, [layer], 1000) == KeyValueLayouts.For(KeyValueFormat.Float32), "auto caches float32 where the device would not hold the float16 cache");
            Check(KeyValueLayouts.Chosen(auto, [layer]) == float16, "auto without the caches' size decides by the gate alone");
            Check(KeyValueLayouts.ChosenAt(float16, [layer], 100) == float16, "float16 asked for where the device holds it");
            Check(!KeyValueLayouts.Holds(float16, [layer], 1000) && KeyValueLayouts.Holds(KeyValueLayouts.For(KeyValueFormat.Float32), [layer], 1000),
                "a batch's caches past the binding: float16 not held, float32 held");
            try
            {
                KeyValueLayouts.ChosenAt(float16, [layer], 1000);
                Check(false, "float16 asked for past the binding is refused when the layout is chosen");
            }
            catch (NotSupportedException e)
            {
                lines.Add($"float16 asked for, 1000 positions: {e.Message}");
                Check(e.Message.Contains("binds", StringComparison.Ordinal), $"the refusal names the binding: {e.Message}");
            }

            // A decoder on the device: 2 key/value heads of size 8 at 64 positions are 512 words (2 KB) a layer, past a
            // 1 KiB binding.
            backend.LimitStorageRange(1 << 10);
            var letters = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .");
            var spec = new DecoderSpec
            {
                Vocabulary = letters.VocabularySize, Dim = 16, Layers = 2, Heads = 2, KvHeads = 2, HeadDim = 8, FfDim = 24, MaxPositions = 64,
                Rope = new RopeSettings(500f), NormEpsilon = 1e-5f,
            };
            using var model = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 1 });
            var forced = new TextGenerator(model, letters, 64) { CacheFormat = KeyValueFormat.Float16, KeepCache = false };
            try
            {
                _ = forced.ChosenCacheLayout;
                Check(false, "a decoder's float16 cache past the binding is refused when the generator chooses its layout");
            }
            catch (NotSupportedException e)
            {
                lines.Add($"decoder, float16 asked for: {e.Message}");
            }

            var floats = new TextGenerator(model, letters, 64) { CacheFormat = KeyValueFormat.Float32, KeepCache = false };
            long before = Idrak.Abstraction.Operations.Kernels.HostCalls(backend);
            var result = floats.Generate("abc", new GenerationOptions { NumPredict = 4, Temperature = 0f, Seed = 1 });
            long host = Idrak.Abstraction.Operations.Kernels.HostCalls(backend) - before;
            lines.Add($"decoder, float32 cache past the binding: {result.Stats.GeneratedTokens} tokens, {host} host calls");
            Check(result.Stats.GeneratedTokens > 0, "the float32 cache past one binding runs (through the host)");
        }
        finally
        {
            backend.LimitStorageRange(saved);
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.AppendAllLines(path, lines);
        }
    }

    // A layer that would cache float16 (its gate passes), refused past a size by `refusal`.
    private sealed class HalfLayer(int kvHeads, int headDim, Func<long, string?> refusal) : IAttentionCacheInfo
    {
        public int KvHeads => kvHeads;

        public int HeadDim => headDim;

        public int? SlidingWindow => null;

        public bool CachesHalf => true;

        public string? HalfCacheRefusal(long positions) => refusal(positions);

        public bool SupportsRows(Backend backend) => false;

        public bool SupportsPacking() => false;

        public bool SupportsSpans() => false;
    }

    // Attention in float64 of q [heads, rows, dim] over k, v [kvHeads, keyRows, dim] (query head h reads key/value head
    // h / (heads / kvHeads)): row i of head h over the slots range(h, i) = [first, end), its scores scale · q·k capped to
    // cap · tanh(s / cap), plus bias(h, i, slot); a row of no slots gets zeros.
    private static double[] SpanReference(float[] q, float[] k, float[] v, int heads, int kvHeads, int rows, int keyRows, int dim, float scale,
        Func<int, int, (int First, int End)> range, float cap = 0f, Func<int, int, int, double>? bias = null)
    {
        var y = new double[heads * rows * dim];
        var weights = new double[keyRows];
        int group = heads / kvHeads;
        for (int h = 0; h < heads; h++)
        {
            int g = h / group;
            for (int i = 0; i < rows; i++)
            {
                var (first, end) = range(h, i);
                int row = h * rows + i;
                if (end <= first)
                {
                    continue;
                }

                double top = double.NegativeInfinity;
                for (int p = first; p < end; p++)
                {
                    double s = 0;
                    for (int c = 0; c < dim; c++)
                    {
                        s += (double)q[row * dim + c] * k[(g * keyRows + p) * dim + c];
                    }

                    weights[p] = (cap > 0 ? cap * Math.Tanh(s * scale / cap) : s * scale) + (bias?.Invoke(h, i, p) ?? 0);
                    top = Math.Max(top, weights[p]);
                }

                double sum = 0;
                for (int p = first; p < end; p++)
                {
                    weights[p] = Math.Exp(weights[p] - top);
                    sum += weights[p];
                }

                for (int p = first; p < end; p++)
                {
                    double w = weights[p] / sum;
                    for (int c = 0; c < dim; c++)
                    {
                        y[row * dim + c] += w * v[(g * keyRows + p) * dim + c];
                    }
                }
            }
        }

        return y;
    }

    // Whether the forced decoding lane is offered for this shape (a cluster the device runs, a split count the capacity takes).
    private static bool Offers(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, bool half)
    {
        try
        {
            using var y = half ? Tensor.AttentionDecodeHalf(q, cache, position, steps, scale) : Tensor.AttentionDecode(q, cache, position, steps, scale);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    private static float[] Spread(Random random, int length, float spread)
    {
        var values = new float[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = (float)((random.NextDouble() * 2 - 1) * spread);
        }

        return values;
    }

    // The values as a float16 cache holds them.
    private static float[] Halved(float[] values) => [.. values.Select(x => (float)(Half)x)];

    // Attention in float64: row r of head h (step r % steps) over positions [0, before + r % steps], with a window from
    // its last position back, scores capped to cap · tanh(s / cap).
    private static double[] Reference(float[] q, float[] k, float[] v, int heads, int rowsPerHead, int steps, int before, int dim, float scale,
        int window = 0, float cap = 0f)
    {
        int filled = k.Length / (heads * dim);
        var y = new double[heads * rowsPerHead * dim];
        var weights = new double[filled];
        for (int h = 0; h < heads; h++)
        {
            for (int r = 0; r < rowsPerHead; r++)
            {
                int limit = before + r % steps + 1, row = h * rowsPerHead + r, first = window > 0 && limit > window ? limit - window : 0;
                double top = double.NegativeInfinity;
                for (int p = first; p < limit; p++)
                {
                    double s = 0;
                    for (int d = 0; d < dim; d++)
                    {
                        s += (double)q[row * dim + d] * k[(h * filled + p) * dim + d];
                    }

                    weights[p] = cap > 0 ? cap * Math.Tanh(s * scale / cap) : s * scale;
                    top = Math.Max(top, weights[p]);
                }

                double sum = 0;
                for (int p = first; p < limit; p++)
                {
                    weights[p] = Math.Exp(weights[p] - top);
                    sum += weights[p];
                }

                for (int p = first; p < limit; p++)
                {
                    double w = weights[p] / sum;
                    for (int d = 0; d < dim; d++)
                    {
                        y[row * dim + d] += w * v[(h * filled + p) * dim + d];
                    }
                }
            }
        }

        return y;
    }

    // HIP's decoding split measured (TuneOp.DecodeSplits) over a float32 and a float16 cache of 1,792 positions (7 tiles,
    // so 1 to 7 splits): once a shape, then read without measuring; every count it is measured among forced in turn and
    // the measured one within float32 arithmetic of the float64 reference over the cache as stored.
    internal static void HipDecodeSplitsMeasured(Device device)
    {
        if (device.Backend is not HipBackend hip)
        {
            Skip($"{device} is not a HIP device");
            return;
        }

        if (!HipBackend.Autotune)
        {
            Skip("IDRAK_AUTOTUNE=0: HIP measures no choices");
        }

        const int heads = 2, rowsPerHead = 2, steps = 1, filled = 1500, capacity = 1792, dim = 64;
        var random = new Random(37);
        var lines = new List<string>();
        float scale = 1f / MathF.Sqrt(dim);
        float[] q = Spread(random, heads * rowsPerHead * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
        using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
        using var kt = Tensor.From(k, [heads, filled, dim], device);
        using var vt = Tensor.From(v, [heads, filled, dim], device);
        using var zero = Tensor.From([0f], [1], device);
        using var position = Tensor.From([filled - steps + 0f], [1], device);
        Span<int> room = stackalloc int[16];
        int[] counts = room[..HipBackend.DecodeSplitCandidates(heads * rowsPerHead, capacity, dim, 4, int.MaxValue, room)].ToArray();
        Check(counts.SequenceEqual([1, 2, 3, 4, 7]), $"the counts a cache of 7 tiles is measured among: {string.Join(", ", counts)}");
        foreach (var format in device.Backend.SupportsHalfKeyValues(dim) ? new[] { KeyValueFormat.Float32, KeyValueFormat.Float16 } : [KeyValueFormat.Float32])
        {
            bool half = format == KeyValueFormat.Float16;
            using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(format));
            cache.Layout.Write(kt, vt, cache, zero);
            double[] stored = Reference(q, half ? Halved(k) : k, half ? Halved(v) : v, heads, rowsPerHead, steps, filled - steps, dim, scale);
            float[] Decode()
            {
                using var y = half ? Tensor.AttentionDecodeHalf(qt, cache, position, steps, scale) : Tensor.AttentionDecode(qt, cache, position, steps, scale);
                return y.ToArray();
            }

            // The decoding kernel's key as the backend makes it (HipBackend.SplitKey: the capacity's class): attention_decode_f32's
            // (0) or attention_decode_h's (2), + DeepVariant where its deep form is measured beside it, whose counts are then
            // candidates too (past 64: the deep form at that count less 64).
            bool deep = half && HipBackend.DeepOffered(dim);
            var key = HipBackend.SplitKey(HipBackend.DecodeSplitVariant(half ? "attention_decode_h" : "attention_decode_f32", default, capacity, logSumExp: false)
                + (deep ? HipBackend.DeepVariant : 0), heads * rowsPerHead, capacity, dim);
            var both = new int[2 * counts.Length];
            counts.CopyTo(both, 0);
            int[] candidates = deep ? both[..HipBackend.DeepSplitCandidates(both, counts.Length)] : counts;
            double measured = RelativeRms(Decode(), stored);
            Check(hip.Tuning.TryKnown(key, candidates, out int chosen), $"{format}: decoding's split count known after the first decoding (measured, or kept in the cache folder)");
            long before = Backend.TuningMeasurements;
            double again = RelativeRms(Decode(), stored);
            Check(Backend.TuningMeasurements == before, $"{format}: the split count read again without measuring");
            lines.Add($"{format}: measured {(chosen > GcnKernels.AttentionMostSplits ? $"{chosen - GcnKernels.AttentionMostSplits} splits of the deep form" : $"{chosen} splits")}: {measured:E2}, then {again:E2} (stored)");
            Check(measured <= (half ? 1e-5 : 1e-6) && again <= (half ? 1e-5 : 1e-6), $"{format}: the measured split ({chosen}): {measured:E2} and {again:E2} from the float64 reference");
            foreach (int count in counts)
            {
                HipBackend.DecodeSplits = count;
                try
                {
                    double error = RelativeRms(Decode(), stored);
                    lines.Add($"{format}: {count} splits forced: {error:E2} (stored)");
                    Check(error <= (half ? 1e-5 : 1e-6), $"{format}: {count} splits forced: {error:E2} from the float64 reference over the cache as stored");
                }
                finally
                {
                    HipBackend.DecodeSplits = null;
                }
            }
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.WriteAllLines(path, lines);
        }
    }

    // HIP's prompt lane (TuneOp.AttentionPath 200: the tiled kernel at 2, 4 or 8 rows a block against the decoding kernel,
    // over a float32 and a float16 cache) and its split over tables of ranges (TuneOp.DecodeSplits over tables) measured: each known after its first call and
    // read again without measuring; every lane and count forced in turn, and the measured ones, within float32 arithmetic
    // of the float64 reference.
    internal static void HipAttentionLanesMeasured(Device device)
    {
        if (device.Backend is not HipBackend hip)
        {
            Skip($"{device} is not a HIP device");
            return;
        }

        if (!HipBackend.Autotune)
        {
            Skip("IDRAK_AUTOTUNE=0: HIP measures no choices");
        }

        var random = new Random(53);
        var lines = new List<string>();
        var backend = device.Backend;

        // A prompt: 40 steps after 17 positions, two query heads a cache head, over a float32 cache; with and without the log-sum-exp.
        {
            const int heads = 2, before = 17, steps = 40, group = 2, capacity = 64, dim = 64;
            int rowsPerHead = group * steps, filled = before + steps;
            float scale = 1f / MathF.Sqrt(dim);
            float[] q = Spread(random, heads * rowsPerHead * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
            using var qt = Tensor.From(q, [heads, rowsPerHead, dim], device);
            using var kt = Tensor.From(k, [heads, filled, dim], device);
            using var vt = Tensor.From(v, [heads, filled, dim], device);
            using var zero = Tensor.From([0f], [1], device);
            using var position = Tensor.From([before + 0f], [1], device);
            using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(KeyValueFormat.Float32));
            cache.Layout.Write(kt, vt, cache, zero);
            double[] stored = Reference(q, k, v, heads, rowsPerHead, steps, before, dim, scale);
            foreach (bool lse in new[] { false, true })
            {
                float[] Prompt()
                {
                    using var y = Tensor.Empty([heads, rowsPerHead, dim], device);
                    using var l = Tensor.Empty([heads, rowsPerHead], device);
                    backend.AttentionTiled(qt.Storage, cache.Keys.Storage, cache.Values.Storage, position.Storage, y.Storage, lse ? l.Storage : null, heads, rowsPerHead, steps,
                        capacity, dim, scale);
                    return y.ToArray();
                }

                var key = HipBackend.PromptLaneKey(heads, rowsPerHead, capacity, dim, lse, default);
                double measured = RelativeRms(Prompt(), stored);
                Check(hip.Tuning.TryKnown(key, [1, 2, 4, 8], out int chosen), $"a prompt's lane{(lse ? " with the log-sum-exp" : "")}: known after its first call (measured, or kept in the cache folder)");
                long count = Backend.TuningMeasurements;
                double again = RelativeRms(Prompt(), stored);
                Check(Backend.TuningMeasurements == count, $"a prompt's lane{(lse ? " with the log-sum-exp" : "")}: read again without measuring");
                lines.Add($"prompt{(lse ? ", log-sum-exp" : "")}: measured lane {chosen}: {measured:E2}, then {again:E2}");
                Check(measured <= 1e-6 && again <= 1e-6, $"a prompt's measured lane ({chosen}): {measured:E2} and {again:E2} from the float64 reference");
                foreach (int rows in new[] { 1, 2, 4, 8 })
                {
                    HipBackend.ForcedAttentionRows = rows;
                    try
                    {
                        double error = RelativeRms(Prompt(), stored);
                        lines.Add($"prompt{(lse ? ", log-sum-exp" : "")}: {rows} rows a block forced: {error:E2}");
                        Check(error <= 1e-6, $"a prompt at {rows} rows a block{(lse ? " with the log-sum-exp" : "")}: {error:E2} from the float64 reference");
                    }
                    finally
                    {
                        HipBackend.ForcedAttentionRows = HipRowsSetting;
                    }
                }
            }

            // The same prompt over a float16 cache: attention_tiled_r{R}_h and its split-rows form attention_tiled_r{R}_hs against
            // attention_decode_h, keyed apart (flag 8, and 32 where the split lanes are offered); with IDRAK_HIP_HIDE's
            // attention.tiled.h no tiled pass (the caller decodes, as before), with attention.tiled.hs no split lane.
            if (device.Backend.SupportsHalfKeyValues(dim))
            {
                using var halfCache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16));
                halfCache.Layout.Write(kt, vt, halfCache, zero);
                double[] halved = Reference(q, Halved(k), Halved(v), heads, rowsPerHead, steps, before, dim, scale);
                float[]? HalfPrompt()
                {
                    using var y = Tensor.AttentionTiledHalf(qt, halfCache, position, steps, scale);
                    return y?.ToArray();
                }

                if (HipBackend.TiledHalfHidden)
                {
                    Check(HalfPrompt() is null, "IDRAK_HIP_HIDE's attention.tiled.h: no tiled pass over the float16 cache (the caller decodes)");
                    lines.Add("prompt over a float16 cache: attention.tiled.h hidden, decoded");
                }
                else
                {
                    bool split = !HipBackend.TiledHalfSplitHidden && dim <= GcnKernels.AttentionTiledSplitMaxDim;
                    var key = HipBackend.PromptLaneKey(heads, rowsPerHead, capacity, dim, false, default, GcnKernels.AttentionCache.Half16, split);
                    int[] offered = split ? [1, 2, 4, 8, HipBackend.SplitLaneBase + 2, HipBackend.SplitLaneBase + 4, HipBackend.SplitLaneBase + 8] : [1, 2, 4, 8];
                    float[] first = HalfPrompt() ?? throw new InvalidOperationException("no tiled pass over the float16 cache");
                    double measured = RelativeRms(first, halved);
                    Check(hip.Tuning.TryKnown(key, offered, out int chosen),
                        $"a prompt's lane over a float16 cache: known after its first call (measured, or kept in the cache folder), among {string.Join(",", offered)}");
                    long count = Backend.TuningMeasurements;
                    double again = RelativeRms(HalfPrompt()!, halved);
                    Check(Backend.TuningMeasurements == count, "a prompt's lane over a float16 cache: read again without measuring");
                    lines.Add($"prompt, float16 cache: measured lane {chosen}: {measured:E2}, then {again:E2} (stored)");
                    Check(measured <= 1e-5 && again <= 1e-5, $"a prompt's measured lane over a float16 cache ({chosen}): {measured:E2} and {again:E2} from the float64 reference over the cache as stored");
                    foreach (int rows in new[] { 1, 2, 4, 8 })
                    {
                        HipBackend.ForcedAttentionRows = rows;
                        try
                        {
                            float[] plain = HalfPrompt()!;
                            double error = RelativeRms(plain, halved);
                            lines.Add($"prompt, float16 cache: {rows} rows a block forced: {error:E2} (stored)");
                            Check(error <= 1e-5, $"a prompt over a float16 cache at {rows} rows a block: {error:E2} from the float64 reference over the cache as stored");
                            if (split && rows >= 2)
                            {
                                // The split-rows kernel at those rows: attention_tiled_r{R}_h's bits.
                                HipBackend.ForcedAttentionSplit = true;
                                float[] halves = HalfPrompt()!;
                                lines.Add($"prompt, float16 cache: {rows} rows a block, split rows forced: {RelativeRms(halves, halved):E2} (stored)");
                                Check(MemoryMarshal.AsBytes(halves.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(plain.AsSpan())),
                                    $"a prompt over a float16 cache at {rows} rows a block: attention_tiled_r{rows}_hs differs from attention_tiled_r{rows}_h bit for bit");
                            }
                        }
                        finally
                        {
                            HipBackend.ForcedAttentionRows = HipRowsSetting;
                            HipBackend.ForcedAttentionSplit = false;
                        }
                    }
                }
            }
        }

        // Attention over a table of ranges: 2 heads of 3 rows over 1,500 key rows (6 tiles: 1 to 6 splits).
        {
            const int heads = 2, rows = 3, keyRows = 1500, dim = 64;
            float scale = 1f / MathF.Sqrt(dim);
            float[] q = Spread(random, heads * rows * dim, 1f), k = Spread(random, heads * keyRows * dim, 1f), v = Spread(random, heads * keyRows * dim, 2f);
            float[] starts = [0f, 100f, 700f], ends = [1500f, 1200f, 1500f];
            var expected = new double[heads * rows * dim];
            for (int h = 0; h < heads; h++)
            {
                for (int r = 0; r < rows; r++)
                {
                    int first = (int)starts[r], last = (int)ends[r], row = h * rows + r;
                    var weights = new double[last - first];
                    double top = double.NegativeInfinity, sum = 0;
                    for (int c = first; c < last; c++)
                    {
                        double s = 0;
                        for (int d = 0; d < dim; d++)
                        {
                            s += (double)q[row * dim + d] * k[(h * keyRows + c) * dim + d];
                        }

                        weights[c - first] = s * scale;
                        top = Math.Max(top, s * scale);
                    }

                    for (int c = first; c < last; c++)
                    {
                        weights[c - first] = Math.Exp(weights[c - first] - top);
                        sum += weights[c - first];
                    }

                    for (int c = first; c < last; c++)
                    {
                        for (int d = 0; d < dim; d++)
                        {
                            expected[row * dim + d] += weights[c - first] / sum * v[(h * keyRows + c) * dim + d];
                        }
                    }
                }
            }

            using var qt = Tensor.From(q, [heads, rows, dim], device);
            using var kt = Tensor.From(k, [heads, keyRows, dim], device);
            using var vt = Tensor.From(v, [heads, keyRows, dim], device);
            using var st = Tensor.From(starts, [rows], device);
            using var et = Tensor.From(ends, [rows], device);
            Span<int> room = stackalloc int[16];
            int[] counts = room[..HipBackend.DecodeSplitCandidates(heads * rows, keyRows, dim, 3, int.MaxValue, room)].ToArray();
            Check(counts.SequenceEqual([1, 2, 3, 6]), $"the counts 1,500 key rows (6 tiles) are measured among: {string.Join(", ", counts)}");
            foreach (bool lse in new[] { false, true })
            {
                float[] Spans()
                {
                    using var y = Tensor.Empty([heads, rows, dim], device);
                    using var l = Tensor.Empty([heads, rows], device);
                    backend.AttentionSpans(qt.Storage, kt.Storage, vt.Storage, st.Storage, et.Storage, y.Storage, lse ? l.Storage : null, heads, heads, heads, rows, keyRows,
                        dim, scale);
                    return y.ToArray();
                }

                var key = HipBackend.SplitKey(HipBackend.DecodeSplitVariant("attention_spans_f32", default, keyRows, lse, tables: true), heads * rows, keyRows, dim);
                double measured = RelativeRms(Spans(), expected);
                Check(hip.Tuning.TryKnown(key, counts, out int chosen), $"the split over tables{(lse ? " with the log-sum-exp" : "")}: known after its first call");
                long count = Backend.TuningMeasurements;
                double again = RelativeRms(Spans(), expected);
                Check(Backend.TuningMeasurements == count, $"the split over tables{(lse ? " with the log-sum-exp" : "")}: read again without measuring");
                lines.Add($"tables{(lse ? ", log-sum-exp" : "")}: measured {chosen} splits: {measured:E2}, then {again:E2}");
                Check(measured <= 1e-6 && again <= 1e-6, $"the measured split over tables ({chosen}): {measured:E2} and {again:E2} from the float64 reference");
                foreach (int splits in counts)
                {
                    HipBackend.DecodeSplits = splits;
                    try
                    {
                        double error = RelativeRms(Spans(), expected);
                        lines.Add($"tables{(lse ? ", log-sum-exp" : "")}: {splits} splits forced: {error:E2}");
                        Check(error <= 1e-6, $"{splits} splits over tables forced{(lse ? " with the log-sum-exp" : "")}: {error:E2} from the float64 reference");
                    }
                    finally
                    {
                        HipBackend.DecodeSplits = null;
                    }
                }
            }
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.WriteAllLines(path, lines);
        }
    }

    private static double RelativeRms(float[] got, double[] expected)
    {
        double error = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            error += (got[i] - expected[i]) * (got[i] - expected[i]);
            norm += expected[i] * expected[i];
        }

        return Math.Sqrt(error / Math.Max(norm, double.Epsilon));
    }
}
