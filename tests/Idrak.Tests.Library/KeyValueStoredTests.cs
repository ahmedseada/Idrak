// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Generation;
using Idrak.Gpu.Cuda;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// The key/value caches of stored rows (KeyValueLayouts.Stored: int8 rows with a scale per 32 values, int8row's with a
// float32 scale a row, bfloat16, and float16 on a device without float16 kernels of its own): the write rounds each row
// once into the type, bit for bit as
// KeyValueLayouts.RoundRows; every attention reads the cache as stored, against a float64 reference over the cache as stored
// (float32 arithmetic) and within the format's bound of the keys and values as given; the layers over such a cache as
// over a float32 one within its rounding; the names, and a device that holds no such cache refusing it up front.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] KeyValueStoredGroup =
    [
        ("kv stored: int8 rows (a scale per 32 values), int8row's (a float32 scale a row), bfloat16 and, without float16 kernels, float16 rows: the write rounds each key and value row once into the type, bit for bit as KeyValueLayouts.RoundRows (an int8 group by its largest magnitude, a per-element type to nearest); decoding, a prompt, a window and a cap, a position bias (the composed path) and image spans read the cache as stored through the layout, against the float64 reference over the cache as stored and within the format's bound over the keys and values as given", KeyValueStoredAttention),
        ("kv stored: the layers attend over a stored cache, token by token and a prompt at once, as over a float32 cache within its rounding: the multi-head attention layer, a decoder (windows and caps through the kernels and the composed path, an image block), a position bias", KeyValueStoredLayers),
        ("kv stored: the built-in names (float32, float16, int8, bfloat16, int8row, auto) and IDRAK_KV_CACHE_TYPE's default layout; the cache's rounding of a row and of a row of groups; a cache's rows are whole words; a device that holds no such cache refuses it when its format is chosen and when a cache is made, naming why", KeyValueStoredNames),
        ("kv stored: the fused heads' pass (Backend.NormRopeHeads: norms, rotation, the heads' layout) writes the keys and values into a cache of stored rows, each row bit for bit as KeyValueLayouts.RoundRows rounds the same pass's float32 keys and values, its queries the same bits, the slots it does not write left zero; the CPU, CUDA, Vulkan and HIP fuse it", KeyValueStoredFused),
        ("kv stored: RoundRows rounds only the built-in int8 layouts' rows by their scales (int8's a float32 scale per 32 values, int8row's one a row), bit for bit by the rule; every built-in type (q8_0, q8_1, q8_k among them), int16's rows written by their own writers, their types' bytes", KeyValueRoundRowsTypes),
    ];

    // The small decoder with a head size of 8: an int8 row (its scale and 8 codes) and a bfloat16 row are whole words.
    private static DecoderSpec StoredSpec => SmallSpec with { HeadDim = 8 };

    // The stored layouts `device` holds a cache of head size `dim` in: int8 (a scale per 32 values), int8row (a scale a
    // row) and bfloat16 rows, and float16 where the device has no float16 kernels of its own (its float16 cache is then
    // stored rows of float16).
    private static List<(KeyValueLayout Layout, IElementType Row)> StoredLayouts(Device device, int dim)
    {
        var held = new List<(KeyValueLayout, IElementType)>();
        foreach (string name in new[] { "int8", "int8row", "bfloat16", "float16" })
        {
            var layout = KeyValueLayouts.Of(name);
            if (((IStoredKeyValueLayout)layout).StoredRow(dim, device) is { } row && device.Backend.StoredKeyValueRefusal(row, dim, 0) is null)
            {
                held.Add((layout, row));
            }
        }

        return held;
    }

    // Half a rounding step of a row's value, relative: a float's half ulp (2^-(mantissa + 1)), an integer code with a scale
    // a row's half step of its largest code (the row's largest value at the largest code).
    private static double HalfStep(IElementType row)
    {
        var code = row.Description.Code;
        return code.Kind == NumberKind.Float ? Math.Pow(2, -(code.Mantissa + 1)) : 0.5 / ((1 << (code.Bits - (code.Signed ? 1 : 0))) - 1);
    }

    // The values rows of `dim` values come back as after one rounding into `row` (the cache's rounding, then the type's reader).
    private static float[] Rounded(IElementType row, float[] values, int dim)
    {
        var result = new float[values.Length];
        var bytes = new byte[row.ByteCount(dim)];
        for (int at = 0; at < values.Length; at += dim)
        {
            KeyValueLayouts.RoundRows(row, values.AsSpan(at, dim), bytes);
            row.Read(bytes, result.AsSpan(at, dim));
        }

        return result;
    }

    internal static void KeyValueStoredAttention(Device device)
    {
        var lines = new List<string>();
        var random = new Random(29);
        foreach (int dim in new[] { 64, 128, 80 })
        {
            var layouts = StoredLayouts(device, dim);
            if (layouts.Count == 0)
            {
                Skip($"{device} holds no key/value cache of stored rows (its StoredKeyValueRefusal)");
            }

            foreach (var (layout, row) in layouts)
            {
                StoredWrites(device, random, layout, row, dim, lines);
                StoredCausal(device, random, layout, row, dim, lines);
                StoredSpans(device, random, layout, row, dim, lines);
            }
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.AppendAllLines(path, lines);
        }
    }

    // The cache's bytes after its write (two cache rows, 37 positions written as a prompt at slot 3, then one more at 40),
    // each row bit for bit the type's own writer's; the slots never written stay zero.
    private static void StoredWrites(Device device, Random random, KeyValueLayout layout, IElementType row, int dim, List<string> lines)
    {
        const int heads = 2, first = 3, steps = 37, capacity = 48;
        float[] k = Spread(random, heads * steps * dim, 3f), v = Spread(random, heads * steps * dim, 0.25f);
        float[] k1 = Spread(random, heads * dim, 7f), v1 = Spread(random, heads * dim, 1e-3f);
        using var cache = new KeyValueCache(heads, capacity, dim, device, layout);
        Check(cache.Keys.Storage.Typed && cache.Keys.Storage.Type.Description == row.Description,
            $"a {layout.Name} cache holds rows of {row.Name}, not {cache.Keys.Storage.Type.Name}");
        using (var kt = Tensor.From(k, [heads, steps, dim], device))
        using (var vt = Tensor.From(v, [heads, steps, dim], device))
        using (var at = Tensor.From([first + 0f], [1], device))
        {
            cache.Layout.Write(kt, vt, cache, at);
        }

        using (var kt = Tensor.From(k1, [heads, 1, dim], device))
        using (var vt = Tensor.From(v1, [heads, 1, dim], device))
        using (var at = Tensor.From([first + steps + 0f], [1], device))
        {
            cache.Layout.Write(kt, vt, cache, at);
        }

        int rowBytes = checked((int)row.ByteCount(dim));
        var expected = new byte[rowBytes];
        foreach (var (name, tensor, given, single) in new[] { ("keys", cache.Keys, k, k1), ("values", cache.Values, v, v1) })
        {
            int differ = 0;
            var words = new float[tensor.Storage.Length];
            tensor.Backend.Download(tensor.Storage, words);
            var bytes = MemoryMarshal.AsBytes(words.AsSpan());
            for (int h = 0; h < heads; h++)
            {
                for (int slot = 0; slot < capacity; slot++)
                {
                    var stored = bytes.Slice((h * capacity + slot) * rowBytes, rowBytes);
                    if (slot >= first && slot < first + steps)
                    {
                        KeyValueLayouts.RoundRows(row, given.AsSpan((h * steps + slot - first) * dim, dim), expected);
                    }
                    else if (slot == first + steps)
                    {
                        KeyValueLayouts.RoundRows(row, single.AsSpan(h * dim, dim), expected);
                    }
                    else
                    {
                        expected.AsSpan().Clear();
                    }

                    if (!stored.SequenceEqual(expected))
                    {
                        differ++;
                    }
                }
            }

            Check(differ == 0, $"a {layout.Name} cache (head size {dim}): {differ} of {heads * capacity} {name} rows differ from the cache's rounding (KeyValueLayouts.RoundRows)");
        }

        lines.Add($"{layout.Name} dim {dim}: the write's rows bit for bit");
    }

    // KeyValueLayouts.RoundRows' own rounding takes only the int8 layouts' rows (int8: a float32 scale per 32 values,
    // GroupScale of I8; int8row: one a row, I8's ForRow), bit for bit by the rule written again here (float16 group
    // scales: KeyValueStoredNames); every built-in type (q8_0, q8_1 and q8_k among them) and int16's rows are written by
    // their own writers, the bytes their types' (a stored type's shape that reads as an int8 row with scales does not make it one).
    internal static void KeyValueRoundRowsTypes(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            Skip($"the host's rounding of a cache's rows (not on {device})");
            return;
        }

        var random = new Random(41);
        int checkedTypes = 0;
        var names = BuiltInTypes.All.Types.Select(t => t.Name).ToHashSet();
        Check(names.Contains("q8_0") && names.Contains("q8_1") && names.Contains("q8_k"), $"the built-in types include q8_0, q8_1 and q8_k: {string.Join(", ", names)}");
        IElementType[] others = [Idrak.Abstraction.Types.I16.Type.ForRow(128)];
        foreach (var type in BuiltInTypes.All.Types.Concat(others))
        {
            int unit = Math.Max(1, type.Description.UnitValues), n = unit * Math.Max(1, 256 / unit);
            float[] values = Spread(random, n, 3f);
            byte[]? own = null, rounded = null;
            string? ownFailure = null, roundedFailure = null;
            try
            {
                own = new byte[type.ByteCount(n)];
                type.Write(values, own);
            }
            catch (Exception e) when (e is NotSupportedException or ArgumentException or OverflowException)
            {
                ownFailure = e.GetType().Name;
            }

            try
            {
                rounded = new byte[type.ByteCount(n)];
                KeyValueLayouts.RoundRows(type, values, rounded);
            }
            catch (Exception e) when (e is NotSupportedException or ArgumentException or OverflowException)
            {
                roundedFailure = e.GetType().Name;
            }

            Check(ownFailure == roundedFailure && (ownFailure is not null || own.AsSpan().SequenceEqual(rounded)),
                $"{type.Name}: RoundRows writes its rows as its own writer does ({ownFailure ?? "written"}; {roundedFailure ?? "rounded"})");
            checkedTypes++;
        }

        // The int8 layouts' own rows: each group's largest magnitude over 127 its float32 scale (the scales first), each code
        // the nearest to the value over the scale, a tie to even, within ±127 (the codes from the first word after them).
        foreach (var (name, group) in new[] { ("int8", KeyValueLayouts.Int8Group), ("int8row", 128) })
        {
            var row = ((IStoredKeyValueLayout)KeyValueLayouts.Of(name)).StoredRow(128, device)!;
            int scales = 128 / group, codesAt = 4 * scales, rowBytes = codesAt + 128;
            Check(row.ByteCount(128) == rowBytes, $"{name}: a row of 128 values takes {row.ByteCount(128)} bytes, expected {rowBytes}");
            float[] values = Spread(random, 3 * 128, 3f);
            values[5] = 0f;
            Array.Clear(values, 128, group);                                   // a group of zeros: scale and codes 0
            var expected = new byte[3 * rowBytes];
            for (int r = 0; r < 3; r++)
            {
                for (int g = 0; g < scales; g++)
                {
                    float extreme = 0f;
                    for (int i = 0; i < group; i++)
                    {
                        extreme = MathF.Max(extreme, MathF.Abs(values[r * 128 + g * group + i]));
                    }

                    float scale = extreme / 127;
                    System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(expected.AsSpan(r * rowBytes + 4 * g), scale);
                    for (int i = 0; i < group; i++)
                    {
                        int code = scale == 0f ? 0 : (int)Math.Clamp(MathF.Round(values[r * 128 + g * group + i] / scale, MidpointRounding.ToEven), -127, 127);
                        expected[r * rowBytes + codesAt + g * group + i] = (byte)(sbyte)code;
                    }
                }
            }

            var stored = new byte[3 * rowBytes];
            KeyValueLayouts.RoundRows(row, values, stored);
            Check(stored.AsSpan().SequenceEqual(expected), $"{name}: RoundRows rounds the layout's rows by their scales (a float32 scale per {group} values), bit for bit");
        }

        Console.WriteLine($"  {checkedTypes} types written as their own writers write them; the int8 and int8row layouts' rows by their scales");
    }

    // The fused heads' pass into each stored cache the device holds: 3 steps at slot 4 of 9, four query heads over two
    // key/value heads, the norms' gains given, the rotation over all but the last 8 values (the pass's rotated pairs and
    // its rest; interleaved pairs at head size 80). The same pass without a cache gives the float32 keys and values each
    // cache row must be RoundRows' rounding of, and the queries the fused pass must give bit for bit.
    internal static void KeyValueStoredFused(Device device)
    {
        const int heads = 4, kvHeads = 2, steps = 3, first = 4, capacity = 9;
        var lines = new List<string>();
        var random = new Random(31);
        bool fuses = device.Backend is Idrak.Abstraction.Devices.Cpu.CpuBackend or CudaBackend or Idrak.Gpu.Vulkan.VulkanBackend or Idrak.Gpu.Hip.HipBackend;
        int tried = 0;
        foreach (int dim in new[] { 64, 128, 80 })
        {
            int half = dim / 2 - 4, positions = first + steps;
            bool interleaved = dim == 80;
            var cos = new float[positions * half];
            var sin = new float[positions * half];
            for (int p = 0; p < positions; p++)
            {
                for (int i = 0; i < half; i++)
                {
                    double angle = p * Math.Pow(10000, -2.0 * i / dim);
                    (cos[p * half + i], sin[p * half + i]) = ((float)Math.Cos(angle), (float)Math.Sin(angle));
                }
            }

            foreach (var (layout, row) in StoredLayouts(device, dim))
            {
                tried++;
                float[] q = Spread(random, steps * heads * dim, 2f), k = Spread(random, steps * kvHeads * dim, 3f), v = Spread(random, steps * kvHeads * dim, 0.5f);
                using var cache = new KeyValueCache(kvHeads, capacity, dim, device, layout);
                using var qt = Tensor.From(q, [1, steps, heads * dim], device);
                using var kt = Tensor.From(k, [1, steps, kvHeads * dim], device);
                using var vt = Tensor.From(v, [1, steps, kvHeads * dim], device);
                using var gainQ = Tensor.From(Spread(random, dim, 1f), [dim], device);
                using var gainK = Tensor.From(Spread(random, dim, 1f), [dim], device);
                using var cosT = Tensor.From(cos, [positions, half], device);
                using var sinT = Tensor.From(sin, [positions, half], device);
                using var steps0 = Tensor.From([first + 0f, first + 1f, first + 2f], [steps], device);
                using var at = Tensor.From([first + 0f], [1], device);
                using var yq = Tensor.Empty([1, heads, steps, dim], device);
                using var eq = Tensor.Empty([1, heads, steps, dim], device);
                using var ek = Tensor.Empty([1, kvHeads, steps, dim], device);
                using var ev = Tensor.Empty([1, kvHeads, steps, dim], device);
                var backend = device.Backend;
                bool fused = backend.NormRopeHeads(qt.Storage, kt.Storage, vt.Storage, 1, steps, heads, kvHeads, dim, gainQ.Storage, 1e-6f, 0f, gainK.Storage, 1e-6f, 0f,
                    cosT.Storage, sinT.Storage, steps0.Storage, half, interleaved, yq.Storage, cache.Keys.Storage, cache.Values.Storage, at.Storage, capacity, dim);
                // Vulkan's pass without a cache runs the candidate the device measures (HeadRowCandidates: a workgroup a head
                // at each width and reduction, a team of lanes a head), whose sums may differ in the last bit; its stored rows'
                // pass is the default candidate's (the device's width and reductions). The pass without a cache is held to
                // that candidate, so both sum in one order.
                var vulkan = backend as Idrak.Gpu.Vulkan.VulkanBackend;
                try
                {
                    if (vulkan is not null)
                    {
                        Idrak.Gpu.Vulkan.VulkanBackend.HeadRowsLane = vulkan.HeadRowCandidates[0];
                    }

                    Check(backend.NormRopeHeads(qt.Storage, kt.Storage, vt.Storage, 1, steps, heads, kvHeads, dim, gainQ.Storage, 1e-6f, 0f, gainK.Storage, 1e-6f, 0f,
                        cosT.Storage, sinT.Storage, steps0.Storage, half, interleaved, eq.Storage, ek.Storage, ev.Storage, null, steps, dim),
                        $"{device}: the heads' pass without a cache (head size {dim})");
                }
                finally
                {
                    if (vulkan is not null)
                    {
                        Idrak.Gpu.Vulkan.VulkanBackend.HeadRowsLane = null;
                    }
                }
                if (!fused)
                {
                    Check(!fuses, $"{device} does not fuse the heads' pass into a {layout.Name} cache of head size {dim}");
                    lines.Add($"{layout.Name} dim {dim}: no fused pass on {device}");
                    continue;
                }

                float[] gotQ = yq.ToArray(), wantQ = eq.ToArray();
                int queries = 0;
                for (int i = 0; i < gotQ.Length; i++)
                {
                    queries += BitConverter.SingleToInt32Bits(gotQ[i]) == BitConverter.SingleToInt32Bits(wantQ[i]) ? 0 : 1;
                }

                Check(queries == 0, $"a {layout.Name} cache (head size {dim}): {queries} of {gotQ.Length} queries of the fused pass differ from the pass without a cache");
                int rowBytes = checked((int)row.ByteCount(dim));
                var expected = new byte[rowBytes];
                foreach (var (name, tensor, given) in new[] { ("keys", cache.Keys, ek.ToArray()), ("values", cache.Values, ev.ToArray()) })
                {
                    var words = new float[tensor.Storage.Length];
                    tensor.Backend.Download(tensor.Storage, words);
                    var bytes = MemoryMarshal.AsBytes(words.AsSpan());
                    int differ = 0;
                    for (int h = 0; h < kvHeads; h++)
                    {
                        for (int slot = 0; slot < capacity; slot++)
                        {
                            if (slot >= first && slot < first + steps)
                            {
                                KeyValueLayouts.RoundRows(row, given.AsSpan((h * steps + slot - first) * dim, dim), expected);
                            }
                            else
                            {
                                expected.AsSpan().Clear();
                            }

                            differ += bytes.Slice((h * capacity + slot) * rowBytes, rowBytes).SequenceEqual(expected) ? 0 : 1;
                        }
                    }

                    Check(differ == 0, $"a {layout.Name} cache (head size {dim}{(interleaved ? ", interleaved pairs" : "")}): {differ} of {kvHeads * capacity} {name} rows of the fused pass differ from KeyValueLayouts.RoundRows over the pass's float32 {name}");
                }

                lines.Add($"{layout.Name} dim {dim}{(interleaved ? " interleaved" : "")}: the fused pass's rows bit for bit");
            }
        }

        if (tried == 0)
        {
            Skip($"{device} holds no key/value cache of stored rows (its StoredKeyValueRefusal)");
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.AppendAllLines(path, lines);
        }
    }

    // Decoding (one step, two query heads a cache row) and a prompt (12 steps) after 288 positions over two cache rows,
    // through the layout as the layers attend (its decoding and prompt paths; with a window of 100 and scores capped at 3
    // its variant path; with a position bias over the filled slots, alone and with the window and cap, its composed path).
    private static void StoredCausal(Device device, Random random, KeyValueLayout layout, IElementType row, int dim, List<string> lines)
    {
        const int heads = 2, group = 2, before = 288, capacity = 320, window = 100;
        float scale = 1f / MathF.Sqrt(dim);
        foreach (int steps in new[] { 1, 12 })
        {
            int filled = before + steps, rows = group * steps;
            float[] q = Spread(random, heads * rows * dim, 1f), k = Spread(random, heads * filled * dim, 1f), v = Spread(random, heads * filled * dim, 2f);
            float[] bias = Spread(random, steps * filled, 1.5f);                // a row a step, repeating over the heads' rows as a mask's
            float[] rk = Rounded(row, k, dim), rv = Rounded(row, v, dim);
            using var qt = Tensor.From(q, [heads, rows, dim], device);
            using var kt = Tensor.From(k, [heads, filled, dim], device);
            using var vt = Tensor.From(v, [heads, filled, dim], device);
            using var bt = Tensor.From(bias, [steps, filled], device);
            using var zero = Tensor.From([0f], [1], device);
            using var cache = new KeyValueCache(heads, capacity, dim, device, layout);
            cache.Layout.Write(kt, vt, cache, zero);
            using var context = new DecodingContext(device, 1, capacity, layout);
            context.BeginStep(before);
            context.EndStep(before);
            context.BeginStep(steps);
            foreach (var (name, variant, biased) in new[]
                     {
                         ("causal", default(AttentionVariant), false), ($"window {window}, cap 3", new AttentionVariant(window, 3f), false),
                         ("bias", default(AttentionVariant), true), ($"bias, window {window}, cap 3", new AttentionVariant(window, 3f), true),
                     })
            {
                (int, int) Range(int h, int i)
                {
                    int limit = before + i % steps + 1;
                    return (variant.Window > 0 && limit > variant.Window ? limit - variant.Window : 0, limit);
                }

                double Bias(int h, int i, int c) => biased ? bias[(h * rows + i) % steps * filled + c] : 0;
                double[] stored = SpanReference(q, rk, rv, heads, heads, rows, filled, dim, scale, Range, variant.Softcap, Bias);
                double[] given = SpanReference(q, k, v, heads, heads, rows, filled, dim, scale, Range, variant.Softcap, Bias);

                // A decoding step through the device's decoding lane: its measured choice, then each forced in turn (CUDA,
                // lane · 128 + splits: the SIMT lane at one split, 4 and 16 where it takes the head size, and over int8
                // rows causal the tensor-core lane in one block and at 2 and 4 splits, offered wherever the device decodes
                // a float16 cache on the tensor cores; Vulkan: the decoding kernel's splits 1, 4 and 16).
                bool cuda = device.Backend is CudaBackend && dim % 32 == 0, vulkan = device.Backend is Idrak.Gpu.Vulkan.VulkanBackend;
                bool tensor = cuda && steps == 1 && !biased && variant.IsPlain && layout.Name is "int8" or "int8row" && dim <= PtxKernels.AttentionMmaMaxDim;
                bool tensorOffered = tensor && ((CudaBackend)device.Backend).TensorDecodesForTests(dim);
                // (Vulkan over int8 rows: also the grouped block lane, -1, and its two-dispatch form, -2, forced where the device
                // offers them, each checked to have run.)
                var vulkanBackend = device.Backend as Idrak.Gpu.Vulkan.VulkanBackend;
                bool codes = vulkan && steps == 1 && !biased && layout.Name is "int8" or "int8row";
                bool grouped = codes && vulkanBackend!.Has(Idrak.Gpu.Vulkan.VulkanFeatures.MemoryModel | Idrak.Gpu.Vulkan.VulkanFeatures.AttentionBlocks)
                    && !Idrak.Gpu.Vulkan.VulkanHide.Process.GroupedBlocksHidden;
                bool parted = codes && vulkanBackend!.Has(Idrak.Gpu.Vulkan.VulkanFeatures.AttentionBlocks) && !Idrak.Gpu.Vulkan.VulkanHide.Process.PartsHidden;
                // (A prompt over int8 rows on CUDA and Vulkan: widened as the process sets it, float16 by default, then to
                // float32, -3; on CUDA float16 where the float16 cache's tensor-core prompt kernel takes the shape, required
                // wherever the device decodes a float16 cache on the tensor cores at a plain causal variant.)
                bool vulkanPrompt = vulkan && steps >= 8 && !biased && layout.Name is "int8" or "int8row";
                bool cudaPrompt = device.Backend is CudaBackend && steps >= 8 && !biased && layout.Name is "int8" or "int8row" && dim % 4 == 0 && dim <= PtxKernels.FlashMaxDim;
                bool cudaHalfExpected = cudaPrompt && variant.IsPlain && dim % 32 == 0 && ((CudaBackend)device.Backend).TensorDecodesForTests(dim);
                int?[] lanes = steps == 1 && !biased && (cuda || vulkan)
                    ? cuda ? tensor ? [null, 384 + 1, 384 + 4, 384 + 16, 128 + 1, 256 + 2, 256 + 4] : [null, 384 + 1, 384 + 4, 384 + 16]
                    : [null, 1, 4, 16, .. grouped ? new int?[] { -1 } : [], .. parted ? new int?[] { -2 } : []]
                    : vulkanPrompt || cudaPrompt ? [null, -3] : [null];
                bool exactSetting = Idrak.Abstraction.ComputeResources.StoredPromptsInFloat32;
                foreach (int? lane in lanes)
                {
                    CudaBackend.ForcedDecodeLane = cuda && lane > 0 ? lane : null;
                    Idrak.Gpu.Vulkan.VulkanBackend.AttentionSplits = vulkan && lane > 0 ? lane : null;
                    Idrak.Gpu.Vulkan.VulkanBackend.GroupedLane = vulkan && lane == -1 ? true : null;
                    Idrak.Gpu.Vulkan.VulkanBackend.PartsLane = vulkan && lane == -2 ? true : null;
                    long groupedRuns = vulkanBackend?.GroupedLaneRuns ?? 0, partsRuns = vulkanBackend?.PartsLaneRuns ?? 0;
                    Idrak.Abstraction.ComputeResources.StoredPromptsInFloat32 = exactSetting || lane == -3;
                    bool exactNow = Idrak.Abstraction.ComputeResources.StoredPromptsInFloat32;
                    int halfRuns = CudaBackend.HalfWidenedRunsForTests;
                    float[] got;
                    int tiled = CudaBackend.TiledStoredRunsForTests, vulkanTiled = Idrak.Gpu.Vulkan.VulkanBackend.TiledStoredRunsForTests;
                    try
                    {
                        using var y = biased ? layout.AttendComposed(qt, cache, context, steps, scale, variant, bt)
                            : variant.IsPlain ? layout.Attend(qt, cache, context, steps, scale, decoderKernels: true)
                            : ((ISlidingWindowLayout)layout).AttendVariant(qt, cache, context, steps, scale, variant)!;
                        got = y.ToArray();
                    }
                    catch (NotSupportedException) when (cuda && lane is < 384 && !tensorOffered)
                    {
                        lines.Add($"{layout.Name} dim {dim} decoding (lane {lane}) {name}: not offered here");
                        continue;
                    }
                    finally
                    {
                        CudaBackend.ForcedDecodeLane = null;
                        Idrak.Gpu.Vulkan.VulkanBackend.AttentionSplits = null;
                        Idrak.Gpu.Vulkan.VulkanBackend.GroupedLane = null;
                        Idrak.Gpu.Vulkan.VulkanBackend.PartsLane = null;
                        Idrak.Abstraction.ComputeResources.StoredPromptsInFloat32 = exactSetting;
                    }

                    if (device.Backend is CudaBackend && layout.Name is "int8" or "int8row" && steps >= 8 && !biased && dim % 4 == 0 && dim <= PtxKernels.FlashMaxDim)
                    {
                        Check(CudaBackend.TiledStoredRunsForTests > tiled, $"a prompt over a {layout.Name} cache ({name}, dim {dim}) through the tiled path over its widened rows");
                    }

                    if (vulkan && layout.Name is "int8" or "int8row" && steps >= 8 && !biased)
                    {
                        Check(Idrak.Gpu.Vulkan.VulkanBackend.TiledStoredRunsForTests > vulkanTiled,
                            $"a prompt over a {layout.Name} cache ({name}, dim {dim}) on Vulkan through a float cache's tiled pass over its widened rows");
                    }

                    bool cudaHalf = CudaBackend.HalfWidenedRunsForTests > halfRuns;
                    bool halfWidened = vulkanPrompt && !exactNow || cudaHalf;
                    if (cudaPrompt)
                    {
                        Check(!cudaHalf || !exactNow, $"a prompt over a {layout.Name} cache ({name}, dim {dim}) widened to float16 where float32 was set");
                        Check(cudaHalf || exactNow || !cudaHalfExpected, $"a prompt over a {layout.Name} cache ({name}, dim {dim}) widened to float16 by default");
                    }

                    double own = RelativeRms(got, stored);
                    double bound = FormatBound(q, k, v, rk, rv, heads, rows, filled, dim, scale), total = LargestGap(got, given);
                    string what = steps == 1
                        ? lane is int forced ? cuda ? $"decoding (lane {forced})" : forced == -1 ? "decoding (the grouped lane)" : forced == -2 ? "decoding (the grouped lane's two dispatches)" : $"decoding ({forced} splits)"
                        : "decoding"
                        : vulkanPrompt || cudaPrompt ? halfWidened ? "a prompt (widened to float16)" : "a prompt (widened to float32)" : "a prompt";
                    if (vulkan && lane is -1 or -2)
                    {
                        long ran = lane == -1 ? vulkanBackend!.GroupedLaneRuns - groupedRuns : vulkanBackend!.PartsLaneRuns - partsRuns;
                        Check(ran == 1, $"{what} over a {layout.Name} cache ({name}, dim {dim}): the forced lane ran ({ran} runs)");
                    }
                    lines.Add($"{layout.Name} dim {dim} {what} {name}: {own:E2} (stored), {total:E2} of a bound {bound:E2} (given)");
                    // Widened to float16, each value takes one float16 rounding past the int8 row's (within float16's 2^-11 of
                    // the value): the cache as stored is then held within that; every other path within 1e-5 of it.
                    double ownBound = halfWidened ? 1.0 / 2048 : 1e-5;
                    Check(own <= ownBound, $"{what} over a {layout.Name} cache ({name}, dim {dim}): {own:E2} from the float64 reference over the cache as stored, past {ownBound:E2}");
                    Check(total <= bound, $"{what} over a {layout.Name} cache ({name}, dim {dim}): {total:E2} from the float64 reference over the keys and values as given, past the format's bound {bound:E2}");
                }
            }
        }
    }

    // An image prefill's ranges over a stored cache (two sequences, one cache row each read by two query heads): causal, an
    // image block seen whole, a row of nothing, the second sequence a window of 30; plain and capped at 2.5.
    private static void StoredSpans(Device device, Random random, KeyValueLayout layout, IElementType row, int dim, List<string> lines)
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
        float[] rk = Rounded(row, k, dim), rv = Rounded(row, v, dim);
        using var qt = Tensor.From(q, [heads, steps, dim], device);
        using var kt = Tensor.From(k, [kvHeads, filled, dim], device);
        using var vt = Tensor.From(v, [kvHeads, filled, dim], device);
        using var st = Tensor.From(starts, [sequences * steps], device);
        using var en = Tensor.From(ends, [sequences * steps], device);
        using var zero = Tensor.From([0f], [1], device);
        using var cache = new KeyValueCache(kvHeads, capacity, dim, device, layout);
        cache.Layout.Write(kt, vt, cache, zero);
        (int, int) Range(int h, int i) => ((int)starts[h / (heads / sequences) * steps + i], (int)ends[h / (heads / sequences) * steps + i]);
        foreach (float cap in new[] { 0f, 2.5f })
        {
            double[] stored = SpanReference(q, rk, rv, heads, kvHeads, steps, filled, dim, scale, Range, cap);
            double[] given = SpanReference(q, k, v, heads, kvHeads, steps, filled, dim, scale, Range, cap);
            using var y = cache.Layout.AttendSpans(qt, cache, st, en, scale, new AttentionVariant(0, cap), null);
            float[] got = y.ToArray();
            double own = RelativeRms(got, stored);
            double bound = FormatBound(q, k, v, rk, rv, heads, steps, filled, dim, scale, kvHeads), total = LargestGap(got, given);
            lines.Add($"{layout.Name} dim {dim} spans cap {cap}: {own:E2} (stored), {total:E2} of a bound {bound:E2} (given)");
            Check(own <= 1e-5, $"image spans over a {layout.Name} cache (dim {dim}, cap {cap}): {own:E2} from the float64 reference over the cache as stored");
            Check(total <= bound, $"image spans over a {layout.Name} cache (dim {dim}, cap {cap}): {total:E2} from the float64 reference over the keys and values as given, past the format's bound {bound:E2}");
            Check(got.AsSpan(5 * dim, dim).IndexOfAnyExcept(0f) < 0, "a row of no slots gets zeros");
        }
    }

    // The format's bound on attention's output from rounding the keys and values once (to first order, with half again for
    // the rest): a score moves by at most scale · |q|₁ · the largest key's rounding, so each weight by at most twice that
    // relative, the output by that times the largest value, plus the largest value's rounding.
    private static double FormatBound(float[] q, float[] k, float[] v, float[] rk, float[] rv, int heads, int rows, int keyRows, int dim, float scale, int kvHeads = 0)
    {
        double keyGap = 0, valueGap = 0, largestValue = 0, largestQ = 0;
        for (int i = 0; i < k.Length; i++)
        {
            keyGap = Math.Max(keyGap, Math.Abs(k[i] - rk[i]));
            valueGap = Math.Max(valueGap, Math.Abs(v[i] - rv[i]));
            largestValue = Math.Max(largestValue, Math.Abs(v[i]));
        }

        for (int r = 0; r < q.Length / dim; r++)
        {
            double sum = 0;
            for (int j = 0; j < dim; j++)
            {
                sum += Math.Abs(q[r * dim + j]);
            }

            largestQ = Math.Max(largestQ, sum);
        }

        double score = scale * largestQ * keyGap;
        return 1.5 * (valueGap + 2 * score * largestValue);
    }

    private static double LargestGap(float[] got, double[] expected)
    {
        double largest = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            largest = Math.Max(largest, Math.Abs(got[i] - expected[i]));
        }

        return largest;
    }

    internal static void KeyValueStoredLayers(Device device)
    {
        var layouts = StoredLayouts(device, 8);
        if (layouts.Count == 0)
        {
            Skip($"{device} holds no key/value cache of stored rows (its StoredKeyValueRefusal)");
        }

        var float32 = KeyValueLayouts.For(KeyValueFormat.Float32);
        var lines = new List<string>();
        foreach (var (stored, row) in layouts)
        {
            // Twenty half steps of the format's rounding, relative (float16's: the float16 cache's own 1e-2).
            float tolerance = (float)(20 * HalfStep(row));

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
                    var got = Decode(model, stored, inputs, shape, prompt, opens);
                    float largest = 0f;
                    for (int i = 0; i < inputs.Length; i++)
                    {
                        for (int j = 0; j < reference[i].Length; j++)
                        {
                            largest = MathF.Max(largest, MathF.Abs(reference[i][j] - got[i][j]) / MathF.Max(1f, MathF.Abs(reference[i][j])));
                        }

                        AssertClose(reference[i], got[i], tolerance, $"{stored.Name}: {name}, {(prompt ? "prompt" : "token by token")}, position {i}");
                    }

                    lines.Add($"{stored.Name} {name} {(prompt ? "prompt" : "steps")}: {largest:E2} from the float32 cache's (tolerance {tolerance:E2})");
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
                    foreach (var (name, spec) in new[] { ("decoder", StoredSpec), ("decoder, window 3, cap 5", StoredSpec with { SlidingWindow = 3, AttentionSoftcap = 5f }) })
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

            // An image block in the prompt (seen whole), then tokens a step at a time: the decoder's image spans.
            foreach (var (name, spec) in new[] { ("decoder with an image", StoredSpec), ("decoder with an image, window 3, cap 5", StoredSpec with { SlidingWindow = 3, AttentionSoftcap = 5f }) })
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

                float[] reference = Run(float32), got = Run(stored);
                AssertClose(reference, got, tolerance, $"{stored.Name}: {name}");
                lines.Add($"{stored.Name} {name}: within {tolerance:E2} of the float32 cache's");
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
        }

        if (Environment.GetEnvironmentVariable("IDRAK_TEST_PRINT") is { Length: > 0 } path)
        {
            File.AppendAllLines(path, lines);
        }
    }

    internal static void KeyValueStoredNames(Device device)
    {
        Check(KeyValueLayouts.BuiltIns.Select(l => l.Name).SequenceEqual(["float32", "float16", "int8", "bfloat16", "int8row", "auto"]),
            $"the built-in layouts: {string.Join(", ", KeyValueLayouts.BuiltIns.Select(l => l.Name))}");
        Check(ReferenceEquals(KeyValueLayouts.Of(" INT8 "), KeyValueLayouts.Of("int8")) && ReferenceEquals(KeyValueLayouts.Of("BFloat16"), KeyValueLayouts.Stored(Idrak.Abstraction.Types.BF16.Type))
              && KeyValueLayouts.NameOf(KeyValueLayouts.Of("int8")) == "int8" && KeyValueLayouts.FormatOf(KeyValueLayouts.Of("int8")) == KeyValueFormat.Custom,
            "by name, case and spaces ignored; the built-in stored layout of a type; a report's name");
        var refused = Failure<NotSupportedException>(() => KeyValueLayouts.Of("int4"));
        Check(refused.Message.Contains("'int4' is not registered", StringComparison.Ordinal) && refused.Message.Contains("int8, bfloat16", StringComparison.Ordinal), refused.Message);

        // The cache's rounding of an int8 row: the scale its largest magnitude over 127, each code the nearest, a tie to even
        // (-2 / (4 / 127) = -63.5 → -64); a row of zeros all zeros; bfloat16 its nearest number.
        var int8Row = Idrak.Abstraction.Types.I8.Type.ForRow(4);
        var bytes = new byte[int8Row.ByteCount(4)];
        KeyValueLayouts.RoundRows(int8Row, [1f, -2f, 0.5f, 4f], bytes);
        Check(BitConverter.ToSingle(bytes, 0) == 4f / 127f && ((sbyte[])[(sbyte)bytes[4], (sbyte)bytes[5], (sbyte)bytes[6], (sbyte)bytes[7]]).SequenceEqual(new sbyte[] { 32, -64, 16, 127 }),
            $"an int8 row: {string.Join(" ", bytes)}");
        KeyValueLayouts.RoundRows(int8Row, [0f, 0f, 0f, 0f], bytes);
        Check(bytes.All(b => b == 0), "a row of zeros");

        // A row of two groups of 4 (the int8 layout's form, GroupScale): each group's scale its own largest over 127, the
        // scales first, then the codes; float16 scales rounded to the nearest float16 first, each code by the scale as stored.
        float[] two = [1f, -2f, 0.5f, 4f, 0.25f, 0.75f, -1f, 0f];
        foreach (var scaleType in new[] { NumberType.Floating(8, 23), NumberType.Floating(5, 10) })
        {
            IElementType groups = Idrak.Abstraction.Types.GroupScale.Of(Idrak.Abstraction.Types.I8.Type, 8, 4, scaleType);
            var grouped = new byte[groups.ByteCount(8)];
            KeyValueLayouts.RoundRows(groups, two, grouped);
            bool half = scaleType.Bits == 16;
            float[] scales = [.. new[] { 4f / 127f, 1f / 127f }.Select(s => half ? (float)(Half)s : s)];
            float[] stored = half ? [(float)BitConverter.ToHalf(grouped, 0), (float)BitConverter.ToHalf(grouped, 2)] : [BitConverter.ToSingle(grouped, 0), BitConverter.ToSingle(grouped, 4)];
            sbyte[] codes = [.. two.Select((x, i) => (sbyte)Math.Clamp(MathF.Round(x / scales[i / 4], MidpointRounding.ToEven), -127, 127))];
            Check(grouped.Length == (half ? 4 : 8) + 8 && stored.SequenceEqual(scales) && grouped.Skip(half ? 4 : 8).Select(b => (sbyte)b).SequenceEqual(codes),
                $"a row of two groups ({(half ? "float16" : "float32")} scales): {string.Join(" ", grouped)}");
        }
        var brain = new byte[4];
        KeyValueLayouts.RoundRows(Idrak.Abstraction.Types.BF16.Type, [1f + 1f / 256, 3f], brain);
        Check(BitConverter.ToUInt16(brain, 0) == 0x3F80 && BitConverter.ToUInt16(brain, 2) == 0x4040, $"bfloat16: {BitConverter.ToString(brain)} (1 + 2^-8 a tie to even 1)");

        // A row of whole words: an odd head size of bfloat16 takes a half word.
        var odd = Failure<NotSupportedException>(() => KeyValueLayouts.Of("bfloat16").RowWidth(5));
        Check(odd.Message.Contains("whole four-byte words", StringComparison.Ordinal), odd.Message);
        // The int8 layout's rows on this device: a scale per 32 values on every device whose kernels read them (the CPU,
        // CUDA, Vulkan and HIP).
        var int8Rows = ((IStoredKeyValueLayout)KeyValueLayouts.Of("int8")).StoredRow(128, device)!;
        const int expectedGroup = 32;
        Check(int8Rows.Description.Scales is [{ Values: var perScale }] && perScale == expectedGroup,
            $"int8's rows of 128 on {device}: {int8Rows.Name} (a scale per {expectedGroup} expected)");
        Check(KeyValueLayouts.Of("int8").RowWidth(128) == 36 && KeyValueLayouts.Of("int8row").RowWidth(128) == 33 && KeyValueLayouts.Of("bfloat16").RowWidth(128) == 64,
            $"a row's words: int8's 128 values and 4 scales, int8row's 128 values and scale, bfloat16's 128 values ({KeyValueLayouts.Of("int8").RowWidth(128)})");

        string? saved = Environment.GetEnvironmentVariable(KeyValueLayouts.FormatVariable);
        try
        {
            Environment.SetEnvironmentVariable(KeyValueLayouts.FormatVariable, "int8");
            Check(ReferenceEquals(KeyValueLayouts.DefaultLayout, KeyValueLayouts.Of("int8")) && KeyValueLayouts.DefaultFormat == KeyValueFormat.Custom,
                "IDRAK_KV_CACHE_TYPE=int8: the default layout");
            Environment.SetEnvironmentVariable(KeyValueLayouts.FormatVariable, "int3");
            var bad = Failure<InvalidOperationException>(() => KeyValueLayouts.DefaultLayout);
            Check(bad.Message.Contains("int3", StringComparison.Ordinal) && bad.Message.Contains("bfloat16", StringComparison.Ordinal), bad.Message);
        }
        finally
        {
            Environment.SetEnvironmentVariable(KeyValueLayouts.FormatVariable, saved);
        }

        // A device that holds no cache of a type's rows refuses it, naming why: when a decoder's format is chosen and when a
        // cache is made; one that holds it makes the cache of that type.
        using var decoder = StoredSpec.Build(new RandomWeights(41), new DecoderBuildOptions { Device = device });
        var layers = decoder.Descendants().OfType<IAttentionCacheInfo>().ToList();
        Check(layers.Count > 0, "the decoder's attention layers");
        using (var narrow = SmallSpec.Build(new RandomWeights(41), new DecoderBuildOptions { Device = device }))
        {
            // Head size 6: an int8 row (its scale and 6 codes) is 10 bytes, so the format is refused when it is chosen.
            var notWords = Failure<NotSupportedException>(() => KeyValueLayouts.ChosenAt(KeyValueLayouts.Of("int8"), [.. narrow.Descendants().OfType<IAttentionCacheInfo>()], 64));
            Check(notWords.Message.Contains("whole four-byte words", StringComparison.Ordinal) && notWords.Message.Contains("float32", StringComparison.Ordinal), notWords.Message);
        }

        foreach (var layout in new[] { KeyValueLayouts.Of("int8"), KeyValueLayouts.Of("int8row"), KeyValueLayouts.Of("bfloat16") })
        {
            var row = ((IStoredKeyValueLayout)layout).StoredRow(StoredSpec.HeadDim, device)!;
            if (device.Backend.StoredKeyValueRefusal(row, StoredSpec.HeadDim, 0) is { } why)
            {
                var chosen = Failure<NotSupportedException>(() => KeyValueLayouts.ChosenAt(layout, layers, 64));
                var made = Failure<NotSupportedException>(() => new KeyValueCache(2, 8, StoredSpec.HeadDim, device, layout));
                Check(chosen.Message.Contains(why, StringComparison.Ordinal) && made.Message.Contains(why, StringComparison.Ordinal) && !KeyValueLayouts.Holds(layout, layers, 64),
                    $"{layout.Name} on {device}: {chosen.Message} | {made.Message}");
            }
            else
            {
                Check(ReferenceEquals(KeyValueLayouts.ChosenAt(layout, layers, 64), layout) && KeyValueLayouts.Holds(layout, layers, 64), $"{layout.Name} held on {device}");
                using var cache = new KeyValueCache(2, 8, StoredSpec.HeadDim, device, layout);
                Check(cache.Keys.Storage.Type.Description == row.Description && ReferenceEquals(cache.FusedWriteLayout, cache.Layout) && cache.Bytes == 2L * cache.Keys.Storage.Length * 4,
                    $"{layout.Name}'s cache on {device}: rows of {cache.Keys.Storage.Type.Name}, the fused write's layout {(cache.FusedWriteLayout is null ? "none" : "its own")}, {cache.Bytes} bytes");
            }
        }
    }
}
