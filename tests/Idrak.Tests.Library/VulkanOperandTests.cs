// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Gpu.Vulkan;

// Vulkan's operands, norms and fused passes (VulkanBackend.Fused.cs, VulkanBackend.Strided.cs): each lane against the
// CPU's results, on the Vulkan device itself.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] VulkanOperandGroup =
    [
        ("vulkan fused heads: every lane of the queries' and keys' norms with the rotation (a workgroup a head at each width and reduction, a team of a subgroup's lanes a head at each width) gives the CPU's heads (norms or none, every pair or some, interleaved or not, values copied, a cache at a position with padded rows) within the sums' rounding, the same bits on every run", VulkanHeadRowLanes),
        ("vulkan fused heads: every lane of the float16 cache's heads' pass (a workgroup a head, a team of a subgroup's lanes a head at each width: halfheads) gives the CPU's queries and its keys and values within float16's rounding, two runs the same bits", VulkanHalfHeadLanes),
        ("vulkan strided copy: views of floats and of a type's codes of 1, 2, 4 and 8 bytes (permutations, slices at an offset, broadcasts, steps, one element) are copied on the device as the CPU copies them, bit for bit, with no host copy", VulkanStridedCopy),
        ("vulkan fused passes: the gate/up pair's gated pass over stored weights (SiLU, tanh GELU, ReLU) at each group gives the gate's and the up's outputs the bits of their own rows dispatches there and act(gate) · up the gated_activation kernel's bits on them (1 to 8 rows); the measured pass the bits of one of its lanes, and StoredEpilogueFused says what it measured", VulkanStoredGated),
        ("vulkan fused passes: a group of 2 or 3 stored weights sharing x (types of blocks starting on words and not, a float of 2 bytes) in one dispatch at each group gives each output the bits of the rows lane's own dispatch at that group (1 to 8 rows, rows not filling a workgroup), and the measured group gives the bits of one of its lanes", VulkanStoredGroups),
        ("vulkan fused passes: a stored weight's product with its residual and RMS norm in one dispatch (the workgroups counting themselves, the last one normalizing) at each group gives y, residual + y and the norm the bits of the rows lane's own dispatch there then add_rms_norm_affine (1, 3 and 8 rows, rows wider than a workgroup), the same bits when run again, and the measured pass the bits of one of its lanes; without the Vulkan memory model (IDRAK_VULKAN_HIDE=memorymodel), or where the device's workgroup hand-off check at its opening refused the pass (its result named in idrak devices), the caller composes", VulkanStoredAddNorm),
        ("vulkan fused passes: decoding attention's block lane (blocks of 32 positions, a workgroup a row's block, the row's last workgroup merging them in the tree of their indices) over float32 and float16 caches (head sizes 64, 128 and 256; one row and grouped rows; capacities past several blocks; a window with a soft-cap) is within float32's rounding of the other decoding lanes, gives the same bits when run again (its counts back at zero), and is not offered without the Vulkan memory model", VulkanAttentionBlocks),
        ("vulkan fused passes: decoding attention's block lane forced against the float64 reference of decoding attention, within every decoding lane's bounds (a float32 cache 1e-6 of the rms; a float16 cache 1e-5 of the cache as stored, 6e-4 of the keys and values as given): positions on and around the blocks' edges from one position to a full cache, a window of whole blocks with a soft-cap at its edges, 2 to 8 heads, one row a head and grouped rows, head sizes 64, 128 and 256", VulkanAttentionBlocksReference),
        ("vulkan fused passes: decoding attention's grouped block lane (a workgroup a key/value head's block of 32 positions for all of its query rows, a key's score the tree of its invocations' partial dot products) forced against the float64 reference of decoding attention, within every decoding lane's bounds (a float32 cache 1e-6 of the rms; a float16 cache 1e-5 of the cache as stored, 6e-4 of the keys and values as given): positions on and around the blocks' edges from one position to a full cache, one row a head and 2, 3, 4 and 6, two steps without a window, a window of whole blocks with a soft-cap; the same bits run again and with its partials added in workgroup memory as in subgroups; its two-dispatch form (the merge a dispatch of its own, no memory model) the same, with the bits of the last workgroup's merge where both run", VulkanAttentionGroupedReference),
    ];

    // Decoding attention's block lane (VulkanBackend.Blocks.cs) forced on, against the other lanes forced to run (the SIMT
    // kernel, the float16 cache's cooperative lanes as measured), and run twice.
    internal static void VulkanAttentionBlocks(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(79);
        bool model = backend.Has(VulkanFeatures.MemoryModel);
        int cases = 0;
        var halves = (Idrak.Abstraction.Devices.IHalfKeyValueBackend)backend;
        float[] Values(int count, float scale) => [.. Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale)];
        foreach (var (dim, heads, rowsPerHead, capacity, position, window) in new[] { (64, 2, 1, 300, 250, 0), (128, 8, 2, 160, 140, 0), (256, 2, 1, 90, 60, 0), (128, 1, 4, 520, 500, 100) })
        {
            int rows = heads * rowsPerHead, slots = heads * capacity;
            var variant = new AttentionVariant(window, window > 0 ? 30f : 0f);
            float scale = 1f / MathF.Sqrt(dim);
            foreach (bool half in new[] { false, true })
            {
                using var noGrad = Autograd.NoGrad();
                // A float16 cache: two values a word, rounded to float16 on the host.
                float[] Cache()
                {
                    var values = Values(slots * dim, 1);
                    if (!half)
                    {
                        return values;
                    }

                    var words = new float[slots * dim / 2];
                    for (int w = 0; w < words.Length; w++)
                    {
                        uint low = BitConverter.HalfToUInt16Bits((Half)values[2 * w]), high = BitConverter.HalfToUInt16Bits((Half)values[2 * w + 1]);
                        words[w] = BitConverter.UInt32BitsToSingle(low | high << 16);
                    }

                    return words;
                }

                var made = new List<Tensor> { Tensor.From(Values(rows * dim, 2), [rows * dim], device) };
                var (keysValues, valuesValues) = (Cache(), Cache());
                made.Add(Tensor.From(keysValues, [keysValues.Length], device));
                made.Add(Tensor.From(valuesValues, [valuesValues.Length], device));
                made.Add(Tensor.From([(float)position], [1], device));
                made.AddRange(Enumerable.Range(0, 3).Select(_ => Tensor.Zeros([rows * dim], device)));
                try
                {
                    var (q, keys, values, pos) = (made[0].Storage, made[1].Storage, made[2].Storage, made[3].Storage);
                    float[] Run(bool lane, Tensor y)
                    {
                        VulkanBackend.BlocksLane = lane;
                        try
                        {
                            if (half)
                            {
                                halves.AttentionDecodeHalf(q, keys, values, pos, y.Storage, heads, rowsPerHead, 1, capacity, dim, scale, variant);
                            }
                            else
                            {
                                backend.AttentionDecodeKernel(q, keys, values, pos, y.Storage, heads, rowsPerHead, 1, capacity, dim, scale, variant);
                            }
                        }
                        finally
                        {
                            VulkanBackend.BlocksLane = null;
                        }

                        return y.ToArray();
                    }

                    string what = $"{(half ? "float16" : "float32")} cache, head size {dim}, {heads} heads × {rowsPerHead} rows, capacity {capacity}, position {position}{(window > 0 ? $", window {window}" : "")}";
                    var (other, blocks, again) = (Run(false, made[4]), Run(true, made[5]), Run(true, made[6]));
                    if (!model)
                    {
                        Check(blocks.Zip(other).All(p => BitConverter.SingleToInt32Bits(p.First) == BitConverter.SingleToInt32Bits(p.Second)), $"{what}: no block lane without the memory model");
                        continue;
                    }

                    float most = other.Zip(blocks, (a, b) => MathF.Abs(a - b)).Max(), size = Math.Max(other.Max(MathF.Abs), 1f);
                    Check(most <= 1e-5f * size, $"{what}: the block lane within float32's rounding of the other lanes (largest difference {most}, values to {size})");
                    Check(blocks.Zip(again).All(p => BitConverter.SingleToInt32Bits(p.First) == BitConverter.SingleToInt32Bits(p.Second)), $"{what}: the same bits when run again");
                    cases++;
                }
                finally
                {
                    foreach (var t in made)
                    {
                        t.Dispose();
                    }
                }
            }
        }

        Check(!model || cases == 8, $"{cases} block lane cases of 8");
        Console.WriteLine($"  {cases} block lane cases within float32's rounding of the other decoding lanes, the same bits run again");
    }

    // Decoding attention's block lane (VulkanBackend.Blocks.cs) forced on, against the float64 reference of decoding
    // attention (Reference, KeyValueHalfTests.cs) within the bounds every decoding lane is held to there: over a float32
    // cache 1e-6 of the rms (float32 arithmetic), over a float16 cache 1e-5 of the rms of the cache as stored (the kernel's
    // own arithmetic) and 6e-4 of the keys and values as given (the float16 rounding's bound). Positions on and around the
    // blocks' edges (one position, a block less two, less one, a block, a block and one, two blocks less one, two blocks, a
    // full cache), and with a window of three blocks and a soft-cap the window's edges (its positions all from 0, then its
    // first position on a block's start and one past it); 2 to 8 heads, one row a head and grouped rows, head sizes 64, 128
    // and 256, capacities of whole blocks and not. Each run is counted as the block lane's own dispatch.
    internal static void VulkanAttentionBlocksReference(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        if (!backend.Has(VulkanFeatures.MemoryModel | VulkanFeatures.AttentionBlocks))
        {
            Skip($"no block lane on {device}: it takes the Vulkan memory model (IDRAK_VULKAN_HIDE=memorymodel or blocks hides it)");
            return;
        }

        const int Block = VulkanKernels.AttentionBlockPositions;
        var random = new Random(83);
        var halves = (Idrak.Abstraction.Devices.IHalfKeyValueBackend)backend;
        int cases = 0, expected = 0;
        double floatMost = 0, halfMost = 0, givenMost = 0;

        // A float16 cache's words: two values a word (the lower half the even dimension), rounded to float16 on the host.
        static float[] HalfWords(float[] values)
        {
            var words = new float[values.Length / 2];
            for (int w = 0; w < words.Length; w++)
            {
                uint low = BitConverter.HalfToUInt16Bits((Half)values[2 * w]), high = BitConverter.HalfToUInt16Bits((Half)values[2 * w + 1]);
                words[w] = BitConverter.UInt32BitsToSingle(low | high << 16);
            }

            return words;
        }

        foreach (var (dim, heads, rowsPerHead, capacity, window, cap) in new[]
        {
            (64, 4, 1, 4 * Block + 8, 0, 0f),
            (128, 2, 4, 3 * Block, 0, 0f),
            (256, 3, 2, 2 * Block + 1, 0, 0f),
            (128, 8, 2, 16 * Block + 4, 3 * Block, 5f),
        })
        {
            int rows = heads * rowsPerHead, slots = heads * capacity;
            float scale = 1f / MathF.Sqrt(dim);
            var variant = new AttentionVariant(window, cap);
            float[] q = Spread(random, rows * dim, 1f), k = Spread(random, slots * dim, 1f), v = Spread(random, slots * dim, 2f);
            int[] edges = window > 0
                ? [Block - 1, window - 1, window, window + Block - 1, window + Block, 2 * window + 1, capacity - 1]
                : [0, Block - 2, Block - 1, Block, Block + 1, 2 * Block - 1, 2 * Block, capacity - 1];
            int[] positions = [.. edges.Where((p, i) => p < capacity && (i == 0 || p > edges[i - 1]))];   // in order, each once
            foreach (bool half in new[] { false, true })
            {
                using var noGrad = Autograd.NoGrad();
                expected += positions.Length;
                float[] keysStored = half ? Halved(k) : k, valuesStored = half ? Halved(v) : v;
                var made = new List<Tensor>
                {
                    Tensor.From(q, [rows * dim], device),
                    half ? Tensor.From(HalfWords(k), [slots * dim / 2], device) : Tensor.From(k, [slots * dim], device),
                    half ? Tensor.From(HalfWords(v), [slots * dim / 2], device) : Tensor.From(v, [slots * dim], device),
                    Tensor.Zeros([rows * dim], device),
                };
                try
                {
                    var (qs, keys, values, y) = (made[0].Storage, made[1].Storage, made[2].Storage, made[3].Storage);
                    foreach (int position in positions)
                    {
                        using var at = Tensor.From([(float)position], [1], device);
                        long before = backend.BlockLaneRuns;
                        VulkanBackend.BlocksLane = true;
                        try
                        {
                            if (half)
                            {
                                halves.AttentionDecodeHalf(qs, keys, values, at.Storage, y, heads, rowsPerHead, 1, capacity, dim, scale, variant);
                            }
                            else
                            {
                                backend.AttentionDecodeKernel(qs, keys, values, at.Storage, y, heads, rowsPerHead, 1, capacity, dim, scale, variant);
                            }
                        }
                        finally
                        {
                            VulkanBackend.BlocksLane = null;
                        }

                        float[] got = made[3].ToArray();
                        string what = $"{(half ? "float16" : "float32")} cache, head size {dim}, {heads} heads × {rowsPerHead} rows, capacity {capacity}, position {position}"
                                      + (window > 0 ? $", window {window}, soft-cap {cap}" : "");
                        long ran = backend.BlockLaneRuns - before;
                        Check(ran == 1, $"{what}: the forced block lane ran ({ran} block lane dispatches)");
                        double own = RelativeRms(got, Reference(q, keysStored, valuesStored, heads, rowsPerHead, 1, position, dim, scale, window, cap));
                        Check(own <= (half ? 1e-5 : 1e-6), $"{what}: {own:E2} from the float64 reference over the cache as stored");
                        if (half)
                        {
                            double given = RelativeRms(got, Reference(q, k, v, heads, rowsPerHead, 1, position, dim, scale, window, cap));
                            Check(given <= 6e-4, $"{what}: {given:E2} from the float64 reference over the keys and values as given");
                            (halfMost, givenMost) = (Math.Max(halfMost, own), Math.Max(givenMost, given));
                        }
                        else
                        {
                            floatMost = Math.Max(floatMost, own);
                        }

                        cases++;
                    }
                }
                finally
                {
                    foreach (var t in made)
                    {
                        t.Dispose();
                    }
                }
            }
        }

        Check(cases == expected, $"{cases} block lane cases of {expected}");
        Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"  {cases} block lane cases against the float64 reference: float32 cache at most {floatMost:E2} of the rms (bound 1e-6); float16 cache at most {halfMost:E2} of the cache as stored (bound 1e-5), {givenMost:E2} of the values as given (bound 6e-4)"));
    }

    // Decoding attention's grouped block lane (VulkanBackend.BlocksGrouped.cs) forced on, against the float64 reference of
    // decoding attention (Reference, KeyValueHalfTests.cs) within the bounds every decoding lane is held to there, as the
    // block lane's (VulkanAttentionBlocksReference): positions on and around the blocks' edges, and with a window of three
    // blocks and a soft-cap the window's edges; heads of 1, 2, 3 (a pass of 4 rows, one empty), 4 and 6 query rows (two
    // passes), and 2 steps a head without a window (rows of a head seeing positions of their own); head sizes 64, 128 and
    // 256. Both its forms where the device offers them: the last workgroup's merge (the Vulkan memory model) and its parts
    // merged by a dispatch of their own (none needed). Each run is counted as its form's own, gives the same bits run
    // again, and the same bits with its partial dot products added in workgroup memory where the device adds them in
    // subgroups; the two forms give the same bits where both run.
    internal static void VulkanAttentionGroupedReference(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        bool handOff = backend.Has(VulkanFeatures.MemoryModel | VulkanFeatures.AttentionBlocks) && !VulkanHide.Process.GroupedBlocksHidden;
        bool parted = backend.Has(VulkanFeatures.AttentionBlocks) && !VulkanHide.Process.PartsHidden;
        if (!handOff && !parted)
        {
            Skip($"no grouped block lane on {device} (IDRAK_VULKAN_HIDE=blocks, or blocks.grouped with memorymodel and blocks.parts, hides it)");
            return;
        }

        Console.WriteLine($"  forms on {device}: {(handOff ? "the last workgroup's merge" : "no last workgroup's merge (no memory model)")}, {(parted ? "the merge's own dispatch" : "no merge's own dispatch")}");

        const int Block = VulkanKernels.AttentionBlockPositions;
        var random = new Random(89);
        var halves = (Idrak.Abstraction.Devices.IHalfKeyValueBackend)backend;
        int cases = 0, expected = 0;
        double floatMost = 0, halfMost = 0, givenMost = 0;

        static float[] HalfWords(float[] values)
        {
            var words = new float[values.Length / 2];
            for (int w = 0; w < words.Length; w++)
            {
                uint low = BitConverter.HalfToUInt16Bits((Half)values[2 * w]), high = BitConverter.HalfToUInt16Bits((Half)values[2 * w + 1]);
                words[w] = BitConverter.UInt32BitsToSingle(low | high << 16);
            }

            return words;
        }

        foreach (var (dim, heads, rowsPerHead, steps, capacity, window, cap) in new[]
        {
            (64, 4, 1, 1, 4 * Block + 8, 0, 0f),
            (128, 2, 4, 1, 3 * Block, 0, 0f),
            (128, 3, 3, 1, 3 * Block + 5, 0, 0f),
            (256, 3, 2, 1, 2 * Block + 1, 0, 0f),
            (128, 2, 6, 1, 2 * Block + 7, 0, 0f),
            (128, 2, 4, 2, 3 * Block + 3, 0, 0f),
            (128, 8, 2, 1, 16 * Block + 4, 3 * Block, 5f),
        })
        {
            int rows = heads * rowsPerHead, slots = heads * capacity;
            float scale = 1f / MathF.Sqrt(dim);
            var variant = new AttentionVariant(window, cap);
            float[] q = Spread(random, rows * dim, 1f), k = Spread(random, slots * dim, 1f), v = Spread(random, slots * dim, 2f);
            int[] edges = window > 0
                ? [Block - 1, window - 1, window, window + Block - 1, window + Block, 2 * window + 1, capacity - 1]
                : [0, Block - 2, Block - 1, Block, Block + 1, 2 * Block - 1, 2 * Block, capacity - steps];
            int[] positions = [.. edges.Where((p, i) => p >= 0 && p + steps - 1 < capacity && (i == 0 || p > edges[i - 1]))];   // in order, each once
            foreach (bool half in new[] { false, true })
            {
                using var noGrad = Autograd.NoGrad();
                expected += positions.Length;
                float[] keysStored = half ? Halved(k) : k, valuesStored = half ? Halved(v) : v;
                var made = new List<Tensor>
                {
                    Tensor.From(q, [rows * dim], device),
                    half ? Tensor.From(HalfWords(k), [slots * dim / 2], device) : Tensor.From(k, [slots * dim], device),
                    half ? Tensor.From(HalfWords(v), [slots * dim / 2], device) : Tensor.From(v, [slots * dim], device),
                    Tensor.Zeros([rows * dim], device),
                };
                try
                {
                    var (qs, keys, values, y) = (made[0].Storage, made[1].Storage, made[2].Storage, made[3].Storage);
                    foreach (int position in positions)
                    {
                        using var at = Tensor.From([(float)position], [1], device);
                        float[] Run(bool parts, bool? subgroups)
                        {
                            long before = parts ? backend.PartsLaneRuns : backend.GroupedLaneRuns;
                            (VulkanBackend.GroupedLane, VulkanBackend.PartsLane, VulkanBackend.GroupedSubgroups) = (!parts, parts ? true : null, subgroups);
                            try
                            {
                                if (half)
                                {
                                    halves.AttentionDecodeHalf(qs, keys, values, at.Storage, y, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                                }
                                else
                                {
                                    backend.AttentionDecodeKernel(qs, keys, values, at.Storage, y, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                                }
                            }
                            finally
                            {
                                (VulkanBackend.GroupedLane, VulkanBackend.PartsLane, VulkanBackend.GroupedSubgroups) = (null, null, null);
                            }

                            long ran = (parts ? backend.PartsLaneRuns : backend.GroupedLaneRuns) - before;
                            Check(ran == 1, $"the forced grouped lane's {(parts ? "two-dispatch form" : "form with the last workgroup's merge")} ran ({ran} runs)");
                            return made[3].ToArray();
                        }

                        string what = $"{(half ? "float16" : "float32")} cache, head size {dim}, {heads} heads × {rowsPerHead} rows, {steps} step(s), capacity {capacity}, position {position}"
                                      + (window > 0 ? $", window {window}, soft-cap {cap}" : "");
                        float[]? first = null;
                        foreach (bool parts in new[] { false, true })
                        {
                            if (!(parts ? parted : handOff))
                            {
                                continue;
                            }

                            string form = $"{what}, {(parts ? "the merge's own dispatch" : "the last workgroup's merge")}";
                            float[] got = Run(parts, null), again = Run(parts, null), inMemory = Run(parts, false);
                            Check(got.AsSpan().SequenceEqual(again), $"{form}: the same bits run again");
                            Check(got.AsSpan().SequenceEqual(inMemory), $"{form}: the same bits with the partials added in workgroup memory");
                            Check(first is null || got.AsSpan().SequenceEqual(first), $"{form}: the bits of the last workgroup's merge");
                            first ??= got;
                            double own = RelativeRms(got, Reference(q, keysStored, valuesStored, heads, rowsPerHead, steps, position, dim, scale, window, cap));
                            Check(own <= (half ? 1e-5 : 1e-6), $"{form}: {own:E2} from the float64 reference over the cache as stored");
                            if (half)
                            {
                                double given = RelativeRms(got, Reference(q, k, v, heads, rowsPerHead, steps, position, dim, scale, window, cap));
                                Check(given <= 6e-4, $"{form}: {given:E2} from the float64 reference over the keys and values as given");
                                (halfMost, givenMost) = (Math.Max(halfMost, own), Math.Max(givenMost, given));
                            }
                            else
                            {
                                floatMost = Math.Max(floatMost, own);
                            }
                        }

                        cases++;
                    }
                }
                finally
                {
                    foreach (var t in made)
                    {
                        t.Dispose();
                    }
                }
            }
        }

        Check(cases == expected, $"{cases} grouped lane cases of {expected}");
        Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"  {cases} grouped lane cases against the float64 reference: float32 cache at most {floatMost:E2} of the rms (bound 1e-6); float16 cache at most {halfMost:E2} of the cache as stored (bound 1e-5), {givenMost:E2} of the values as given (bound 6e-4)"));
    }

    // StoredMatMulAddRmsNormKernel's lanes (VulkanBackend.Many.cs): the fused pass at each group against the rows lane's own
    // dispatch at that group then add_rms_norm_affine, run again over cleared outputs (the count back at zero); the
    // composed lane and the measured pass; the composition alone where the device has no Vulkan memory model.
    internal static void VulkanStoredAddNorm(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(67);
        int cases = 0;
        const int K = 512, N = 300;
        const float Eps = 1e-6f, Offset = 1f;
        bool model = backend.Has(VulkanFeatures.MemoryModel);
        Console.WriteLine($"  workgroup hand-off on {backend.Name}: {backend.HandOffChoice}");
        Check(model || !backend.Features.Has(VulkanFeatures.MemoryModel) || backend.HandOffChoice.StartsWith("refused: ", StringComparison.Ordinal),
            $"a device with the Vulkan memory model composes the pass only where its hand-off check refused it ({backend.HandOffChoice})");
        float[] Values(int count, float scale, float shift) => [.. Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale + shift)];
        foreach (var type in new[] { "q4_k", "q4_0", "float16" }.Select(name => BuiltInTypes.All.Types.FirstOrDefault(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase))))
        {
            if (type is null || !backend.Reads(type.Description))
            {
                continue;
            }

            foreach (int m in new[] { 1, 3, 8 })
            {
                using var noGrad = Autograd.NoGrad();
                var made = new List<Tensor>
                {
                    Tensor.From(Values(m * K, 1, 0), [m, K], device),
                    Tensor.Stored(type, Values(N * K, 0.5f, 0), [N, K], device),
                    Tensor.From(Values(m * N, 2, 0), [m, N], device),
                    Tensor.From(Values(N, 0.25f, 0), [N], device),
                };
                var (x, weight, residual, gain) = (made[0].Storage, made[1].Storage, made[2].Storage, made[3].Storage);
                Tensor Zeros()
                {
                    var t = Tensor.Zeros([m, N], device);
                    made.Add(t);
                    return t;
                }

                try
                {
                    var (y, sum, normalized, ownY, ownSum, ownNormalized) = (Zeros(), Zeros(), Zeros(), Zeros(), Zeros(), Zeros());
                    static bool Same(Tensor a, Tensor b) => a.ToArray().AsSpan().SequenceEqual(b.ToArray());
                    string what = $"{type.Name}, {m} rows";
                    bool Fused(int lane) => backend.StoredAddNormLane(lane, x, weight, y.Storage, m, N, K, residual, sum.Storage, gain, normalized.Storage, Eps, Offset);
                    if (!model)
                    {
                        Check(!Fused(1), $"{what}: no fused pass without the Vulkan memory model");
                        Check(!device.Backend.StoredMatMulAddRmsNorm(x, weight, y.Storage, m, N, K, residual, sum.Storage, gain, normalized.Storage, Eps, Offset),
                            $"{what}: the caller composes without the Vulkan memory model");
                        Check(device.Backend.StoredEpilogueFused(1, 0, type.Description, m, N, K) == false, $"{what}: StoredEpilogueFused says the composition");
                        cases++;
                        continue;
                    }

                    var cleared = new float[m * N];
                    Array.Fill(cleared, float.NaN);
                    for (int g = 0; g < VulkanBackend.GroupedPlaces; g++)
                    {
                        string at = $"{what}, {PlaceName(g)}";
                        if (!backend.StoredRowsLane(g, x, weight, ownY.Storage, m, N, K))
                        {
                            Check(!Fused(1 + g), $"{at}: no fused pass where the rows lane does not run");
                            continue;
                        }

                        Check(Fused(1 + g), $"{at}: the fused pass runs");
                        device.Backend.AddRmsNormAffine(residual, ownY.Storage, ownSum.Storage, gain, ownNormalized.Storage, m, N, Eps, Offset);
                        Check(Same(y, ownY) && Same(sum, ownSum) && Same(normalized, ownNormalized),
                            $"{at}: y, residual + y and the norm have the bits of the rows dispatch then add_rms_norm_affine");
                        var first = normalized.ToArray();
                        backend.Upload(cleared, normalized.Storage);
                        backend.Upload(cleared, sum.Storage);
                        Check(Fused(1 + g) && normalized.ToArray().AsSpan().SequenceEqual(first) && Same(sum, ownSum), $"{at}: the same bits when run again");
                        cases++;
                    }

                    Check(backend.StoredAddNormLane(0, x, weight, y.Storage, m, N, K, residual, sum.Storage, gain, normalized.Storage, Eps, Offset), $"{what}: the composed lane runs");
                    var composed = normalized.ToArray();
                    Check(device.Backend.StoredMatMulAddRmsNorm(x, weight, y.Storage, m, N, K, residual, sum.Storage, gain, normalized.Storage, Eps, Offset), $"{what}: the measured pass runs");
                    bool asComposed = normalized.ToArray().AsSpan().SequenceEqual(composed);
                    bool asFused = Enumerable.Range(0, VulkanBackend.GroupedPlaces).Any(g =>
                    {
                        if (!backend.StoredRowsLane(g, x, weight, ownY.Storage, m, N, K))
                        {
                            return false;
                        }

                        device.Backend.AddRmsNormAffine(residual, ownY.Storage, ownSum.Storage, gain, ownNormalized.Storage, m, N, Eps, Offset);
                        return Same(normalized, ownNormalized);
                    });
                    Check(asComposed || asFused, $"{what}: the measured pass gives the bits of one of its lanes");
                    var said = device.Backend.StoredEpilogueFused(1, 0, type.Description, m, N, K);
                    Check(said is not null || !VulkanBackend.Autotune, $"{what}: StoredEpilogueFused says what was measured ({said?.ToString() ?? "nothing"})");
                }
                finally
                {
                    foreach (var t in made)
                    {
                        t.Dispose();
                    }
                }
            }
        }

        Check(cases >= (model ? 2 * 3 * 4 : 2 * 3), $"only {cases} residual and norm passes checked");
        Console.WriteLine(model ? $"  {cases} residual and norm passes: the rows dispatch's and add_rms_norm_affine's bits, again the same"
            : $"  {cases} shapes: no Vulkan memory model here, the caller composes");
    }

    // A rows lane's place (VulkanKernels.DescribedPlaces) as the checks name it: its group and its split.
    private static string PlaceName(int place) =>
        $"group {VulkanKernels.DescribedGroups[place % VulkanKernels.DescribedGroups.Length]}, {VulkanKernels.DescribedSplits[place % VulkanKernels.DescribedPlaces / VulkanKernels.DescribedGroups.Length]} lanes a block{(place >= VulkanKernels.DescribedPlaces ? ", factored" : "")}";

    // StoredMatMulGatedPairKernel's lanes (VulkanBackend.Many.cs): each gated pass at a rows lane's place against the rows
    // lane's own dispatches at that place and the gated_activation kernel on their outputs; the composed lane and the
    // measured pass.
    internal static void VulkanStoredGated(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(61);
        int cases = 0;
        const int K = 512, N = 72;
        foreach (var type in new[] { "q4_k", "q4_0", "float16" }.Select(name => BuiltInTypes.All.Types.FirstOrDefault(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase))))
        {
            if (type is null || !backend.Reads(type.Description))
            {
                continue;
            }

            foreach (int m in new[] { 1, 5 })
            {
                using var noGrad = Autograd.NoGrad();
                using var x = Tensor.From([.. Enumerable.Range(0, m * K).Select(_ => (float)(random.NextDouble() * 2 - 1))], [m, K], device);
                var weights = new[] { 0, 1 }.Select(_ => Tensor.Stored(type, [.. Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() - 0.5))], [N, K], device)).ToArray();
                var made = new List<Tensor>(weights);
                Tensor Zeros()
                {
                    var t = Tensor.Zeros([m, N], device);
                    made.Add(t);
                    return t;
                }

                try
                {
                    var (gate, up, hidden, ownGate, ownUp, ownHidden) = (Zeros(), Zeros(), Zeros(), Zeros(), Zeros(), Zeros());
                    var pair = new[] { (weights[0].Storage, gate.Storage, N), (weights[1].Storage, up.Storage, N) };
                    static bool Same(Tensor a, Tensor b) => a.ToArray().AsSpan().SequenceEqual(b.ToArray());
                    foreach (int activation in new[] { 0, 1, 2 })
                    {
                        string what = $"{type.Name}, {m} rows, activation {activation}";
                        for (int g = 0; g < VulkanBackend.GroupedPlaces; g++)
                        {
                            if (!backend.StoredRowsLane(g, x.Storage, weights[0].Storage, ownGate.Storage, m, N, K))
                            {
                                Check(!backend.StoredGatedLane(1 + g, activation, x.Storage, m, K, pair, hidden.Storage), $"{what}, {PlaceName(g)}: no gated pass where the rows lane does not run");
                                continue;
                            }

                            Check(backend.StoredGatedLane(1 + g, activation, x.Storage, m, K, pair, hidden.Storage), $"{what}: the gated pass at {PlaceName(g)} runs");
                            backend.StoredRowsLane(g, x.Storage, weights[1].Storage, ownUp.Storage, m, N, K);
                            device.Backend.GatedActivation(ownGate.Storage, ownUp.Storage, ownHidden.Storage, m * N, activation);
                            Check(Same(gate, ownGate) && Same(up, ownUp) && Same(hidden, ownHidden),
                                $"{what}, {PlaceName(g)}: the outputs and act(gate) · up have the bits of the rows dispatches and the gated_activation kernel");
                            cases++;
                        }

                        Check(backend.StoredGatedLane(0, activation, x.Storage, m, K, pair, hidden.Storage), $"{what}: the composed lane runs");
                        var composed = hidden.ToArray();
                        Check(device.Backend.StoredMatMulGatedPair(activation, x.Storage, m, K, pair, hidden.Storage), $"{what}: the measured pass runs");
                        bool asComposed = hidden.ToArray().AsSpan().SequenceEqual(composed);
                        bool asFused = Enumerable.Range(0, VulkanBackend.GroupedPlaces).Any(g =>
                        {
                            if (!backend.StoredRowsLane(g, x.Storage, weights[0].Storage, ownGate.Storage, m, N, K))
                            {
                                return false;
                            }

                            backend.StoredRowsLane(g, x.Storage, weights[1].Storage, ownUp.Storage, m, N, K);
                            device.Backend.GatedActivation(ownGate.Storage, ownUp.Storage, ownHidden.Storage, m * N, activation);
                            return Same(hidden, ownHidden);
                        });
                        Check(asComposed || asFused, $"{what}: the measured pass gives the bits of one of its lanes");
                        var said = device.Backend.StoredEpilogueFused(0, activation, type.Description, m, N, K);
                        Check(said is not null || !VulkanBackend.Autotune, $"{what}: StoredEpilogueFused says what was measured ({said?.ToString() ?? "nothing"})");
                        Check(backend.Has(VulkanFeatures.MemoryModel) || device.Backend.StoredEpilogueFused(1, 0, type.Description, m, N, K) == false,
                            $"{what}: no fused residual and norm without the Vulkan memory model");
                    }
                }
                finally
                {
                    foreach (var t in made)
                    {
                        t.Dispose();
                    }
                }
            }
        }

        Check(cases >= 2 * 2 * 3 * 4, $"only {cases} gated passes checked");
        Console.WriteLine($"  {cases} gated passes: the rows dispatches' and the gated_activation kernel's bits");
    }

    // StoredMatMulManyKernel's lanes (VulkanBackend.Many.cs): each one dispatch at a group against the rows lane's own
    // dispatches at that group, the split lane against each product's measured lane, and the measured group against both.
    internal static void VulkanStoredGroups(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(59);
        int cases = 0;
        const int K = 512;
        foreach (var type in new[] { "q4_k", "q8_0", "q4_0", "iq4_nl", "float16" }.Select(name => BuiltInTypes.All.Types.FirstOrDefault(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase))))
        {
            if (type is null || !backend.Reads(type.Description))
            {
                continue;
            }

            foreach (int[] widths in new[] { new[] { 96, 40 }, new[] { 64, 24, 136 } })
            {
                foreach (int m in new[] { 1, 3, 8 })
                {
                    using var noGrad = Autograd.NoGrad();
                    using var x = Tensor.From([.. Enumerable.Range(0, m * K).Select(_ => (float)(random.NextDouble() * 2 - 1))], [m, K], device);
                    var weights = widths.Select(n => Tensor.Stored(type, [.. Enumerable.Range(0, n * K).Select(_ => (float)(random.NextDouble() - 0.5))], [n, K], device)).ToArray();
                    var outputs = widths.Select(n => Tensor.Zeros([m, n], device)).ToArray();
                    var own = widths.Select(n => Tensor.Zeros([m, n], device)).ToArray();
                    try
                    {
                        var group = widths.Select((n, p) => (weights[p].Storage, outputs[p].Storage, n)).ToArray();
                        string what = $"{type.Name}, {widths.Length} weights, {m} rows";
                        for (int g = 0; g < VulkanBackend.GroupedPlaces; g++)
                        {
                            if (!backend.StoredRowsLane(g, x.Storage, weights[0].Storage, own[0].Storage, m, widths[0], K))
                            {
                                Check(!backend.StoredManyLane(1 + g, x.Storage, m, K, group), $"{what}: no one dispatch at {PlaceName(g)} where the rows lane does not run");
                                continue;
                            }

                            Check(backend.StoredManyLane(1 + g, x.Storage, m, K, group), $"{what}: the one dispatch at {PlaceName(g)} runs");
                            for (int p = 0; p < widths.Length; p++)
                            {
                                Check(backend.StoredRowsLane(g, x.Storage, weights[p].Storage, own[p].Storage, m, widths[p], K), $"{what}: the rows lane at {PlaceName(g)} runs");
                                Check(outputs[p].ToArray().AsSpan().SequenceEqual(own[p].ToArray()), $"{what}, {PlaceName(g)}: weight {p}'s output has the bits of its own dispatch");
                            }

                            cases++;
                        }

                        // The measured group: each output the bits of the split lane's or of its one dispatch's.
                        Check(backend.StoredManyLane(0, x.Storage, m, K, group), $"{what}: the split lane runs");
                        var split = outputs.Select(o => o.ToArray()).ToArray();
                        Check(device.Backend.StoredMatMulMany(x.Storage, m, K, group), $"{what}: the measured group runs");
                        bool asSplit = outputs.Select((o, p) => o.ToArray().AsSpan().SequenceEqual(split[p])).All(same => same);
                        bool asOne = Enumerable.Range(0, VulkanBackend.GroupedPlaces).Any(g =>
                        {
                            for (int p = 0; p < widths.Length; p++)
                            {
                                if (!backend.StoredRowsLane(g, x.Storage, weights[p].Storage, own[p].Storage, m, widths[p], K))
                                {
                                    return false;
                                }
                            }

                            return outputs.Select((o, p) => o.ToArray().AsSpan().SequenceEqual(own[p].ToArray())).All(same => same);
                        });
                        Check(asSplit || asOne, $"{what}: the measured group gives the bits of one of its lanes");
                    }
                    finally
                    {
                        foreach (var t in weights.Concat(outputs).Concat(own))
                        {
                            t.Dispose();
                        }
                    }
                }
            }
        }

        Check(cases >= 4 * 3 * 2 * 3, $"only {cases} groups checked");
        Console.WriteLine($"  {cases} groups: each output the bits of its own rows dispatch at the group");
    }

    // NormRopeHeads by each candidate the device measures (VulkanBackend.HeadRowCandidates, forced by HeadRowsLane) against
    // the CPU's pass on the same operands.
    internal static void VulkanHeadRowLanes(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(53);
        const int Batch = 2, Steps = 3, Heads = 4, KvHeads = 2, Positions = 16;
        int[] candidates = backend.HeadRowCandidates;
        int teams = candidates.Count(c => (c & (1 << 22)) != 0), cases = 0;
        float[] Draw(int count, double low, double span) => [.. Enumerable.Range(0, count).Select(_ => (float)(low + random.NextDouble() * span))];
        try
        {
            foreach (int cols in new[] { 128, 80 })
            {
                foreach (int half in new[] { cols / 2, 16, 0 })
                {
                    foreach (bool interleaved in new[] { false, true })
                    {
                        foreach (bool norms in new[] { true, false })
                        {
                            foreach (bool cache in new[] { false, true })
                            {
                                int rows1 = Batch * Steps * Heads, rows2 = Batch * Steps * KvHeads;
                                int capacity = cache ? 8 : Steps, stride = cache ? cols + 4 : cols;
                                var data = new[]
                                {
                                    Draw(rows1 * cols, -2, 4), Draw(rows2 * cols, -2, 4), Draw(rows2 * cols, -2, 4), Draw(cols, -0.5, 2), Draw(cols, -0.5, 2),
                                    Draw(Positions * Math.Max(half, 1), -1, 2), Draw(Positions * Math.Max(half, 1), -1, 2), [3f, 5f, 9f], [2f],
                                };

                                // The pass on `on` by the lane in force: queries, keys and values as written.
                                float[][] Run(Device on)
                                {
                                    var t = data.Select((values, i) => Tensor.From(values, [values.Length], on)).ToArray();
                                    using var yq = Tensor.Zeros([rows1 * cols], on);
                                    using var yk = Tensor.Zeros([Batch * KvHeads * capacity * stride], on);
                                    using var yv = Tensor.Zeros([Batch * KvHeads * capacity * stride], on);
                                    try
                                    {
                                        bool ran = on.Backend.NormRopeHeads(t[0].Storage, t[1].Storage, t[2].Storage, Batch, Steps, Heads, KvHeads, cols,
                                            norms ? t[3].Storage : null, 1e-6f, 0.5f, norms ? t[4].Storage : null, 1e-5f, 0f,
                                            half > 0 ? t[5].Storage : null, half > 0 ? t[6].Storage : null, half > 0 ? t[7].Storage : null, half, interleaved,
                                            yq.Storage, yk.Storage, yv.Storage, cache ? t[8].Storage : null, capacity, stride);
                                        Check(ran, $"NormRopeHeads did not run on {on}");
                                        return [yq.ToArray(), yk.ToArray(), yv.ToArray()];
                                    }
                                    finally
                                    {
                                        foreach (var tensor in t)
                                        {
                                            tensor.Dispose();
                                        }
                                    }
                                }

                                VulkanBackend.HeadRowsLane = null;
                                var expected = Run(Device.Cpu);
                                foreach (int lane in candidates)
                                {
                                    VulkanBackend.HeadRowsLane = lane;
                                    var first = Run(device);
                                    var second = Run(device);
                                    string what = $"lane {lane:x}, cols {cols}, {half} pairs{(interleaved ? " interleaved" : "")}, {(norms ? "norms" : "no norm")}{(cache ? ", a cache" : "")}";
                                    for (int i = 0; i < 3; i++)
                                    {
                                        AssertClose(expected[i], first[i], 2e-5f, $"{what}: {(i == 0 ? "queries" : i == 1 ? "keys" : "values")}");
                                        Check(first[i].AsSpan().SequenceEqual(second[i]), $"{what}: two runs differ");
                                    }

                                    cases++;
                                }
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            VulkanBackend.HeadRowsLane = null;
        }

        Check(teams > 0 || !backend.Limits.SubgroupReductions, "the device has subgroup shuffles, yet no team lane is a candidate");
        Console.WriteLine($"  {candidates.Length} lanes ({teams} a team a head), {cases} lane and shape cases: the CPU's heads");
    }

    // The float16 cache's heads' pass by each candidate the device measures (VulkanBackend.HalfHeadCandidates, forced by
    // HeadRowsLane) against the CPU's pass into a float32 cache on the same operands: the queries within 2e-5, each key and
    // value the CPU's within float16's rounding (the words unpacked), two runs the same bits.
    internal static void VulkanHalfHeadLanes(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var random = new Random(59);
        const int Batch = 2, Steps = 3, Heads = 4, KvHeads = 2, Positions = 16, Capacity = 8;
        int[] candidates = backend.HalfHeadCandidates;
        int teams = candidates.Count(c => (c & (1 << 22)) != 0), cases = 0;
        float[] Draw(int count, double low, double span) => [.. Enumerable.Range(0, count).Select(_ => (float)(low + random.NextDouble() * span))];
        try
        {
            foreach (int cols in new[] { 128, 80 })
            {
                foreach (int half in new[] { cols / 2, 16, 0 })
                {
                    foreach (bool interleaved in new[] { false, true })
                    {
                        foreach (bool norms in new[] { true, false })
                        {
                            int rows1 = Batch * Steps * Heads, rows2 = Batch * Steps * KvHeads;
                            var data = new[]
                            {
                                Draw(rows1 * cols, -2, 4), Draw(rows2 * cols, -2, 4), Draw(rows2 * cols, -2, 4), Draw(cols, -0.5, 2), Draw(cols, -0.5, 2),
                                Draw(Positions * Math.Max(half, 1), -1, 2), Draw(Positions * Math.Max(half, 1), -1, 2), [3f, 5f, 9f], [2f],
                            };

                            // The pass on `on` by the lane in force into a cache of `stride` words a row: queries, keys, values.
                            float[][] Run(Device on, int stride)
                            {
                                var t = data.Select((values, i) => Tensor.From(values, [values.Length], on)).ToArray();
                                using var yq = Tensor.Zeros([rows1 * cols], on);
                                using var yk = Tensor.Zeros([Batch * KvHeads * Capacity * stride], on);
                                using var yv = Tensor.Zeros([Batch * KvHeads * Capacity * stride], on);
                                try
                                {
                                    bool ran = on.Backend.NormRopeHeads(t[0].Storage, t[1].Storage, t[2].Storage, Batch, Steps, Heads, KvHeads, cols,
                                        norms ? t[3].Storage : null, 1e-6f, 0.5f, norms ? t[4].Storage : null, 1e-5f, 0f,
                                        half > 0 ? t[5].Storage : null, half > 0 ? t[6].Storage : null, half > 0 ? t[7].Storage : null, half, interleaved,
                                        yq.Storage, yk.Storage, yv.Storage, t[8].Storage, Capacity, stride);
                                    Check(ran, $"NormRopeHeads did not run on {on}");
                                    return [yq.ToArray(), yk.ToArray(), yv.ToArray()];
                                }
                                finally
                                {
                                    foreach (var tensor in t)
                                    {
                                        tensor.Dispose();
                                    }
                                }
                            }

                            VulkanBackend.HeadRowsLane = null;
                            var expected = Run(Device.Cpu, cols);
                            foreach (int lane in candidates)
                            {
                                VulkanBackend.HeadRowsLane = lane;
                                var first = Run(device, cols / 2);
                                var second = Run(device, cols / 2);
                                string what = $"lane {lane:x}, cols {cols}, {half} pairs{(interleaved ? " interleaved" : "")}, {(norms ? "norms" : "no norm")}";
                                AssertClose(expected[0], first[0], 2e-5f, $"{what}: queries");
                                for (int i = 1; i < 3; i++)
                                {
                                    int off = 0;
                                    for (int e = 0; e < expected[i].Length; e++)
                                    {
                                        int word = BitConverter.SingleToInt32Bits(first[i][e / cols * (cols / 2) + e % cols / 2]);
                                        float got = (float)BitConverter.UInt16BitsToHalf((ushort)(e % 2 == 0 ? word : word >> 16));
                                        off += Math.Abs(got - expected[i][e]) <= Math.Abs(expected[i][e]) * (1f / 1024f) + 1e-6f ? 0 : 1;
                                    }

                                    Check(off == 0, $"{what}: {off} {(i == 1 ? "keys" : "values")} past float16's rounding of the CPU's");
                                    Check(first[i].AsSpan().SequenceEqual(second[i]), $"{what}: two runs differ");
                                }

                                cases++;
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            VulkanBackend.HeadRowsLane = null;
        }

        Check(teams > 0 || !backend.Limits.SubgroupReductions || !backend.Has(VulkanFeatures.HalfHeads), "the device has subgroup shuffles, yet no team lane of the float16 cache is a candidate");
        Console.WriteLine($"  {candidates.Length} lanes ({teams} a team a head), {cases} lane and shape cases: the CPU's heads, the cache's float16 rounding");
    }

    // StridedCopy of views on the device against the CPU's copy of the same view of the same bytes.
    internal static void VulkanStridedCopy(Device device)
    {
        if (device.Backend is not VulkanBackend backend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own kernel (not on {device})");
            return;
        }

        var random = new Random(59);
        IElementType?[] types = [null, Idrak.Abstraction.Types.I8.Type, Idrak.Abstraction.Types.F16.Type, Idrak.Abstraction.Types.U32.Type, Idrak.Abstraction.Types.F64.Type];
        (int[] Shape, long[] Strides, long Offset)[] views =
        [
            ([4, 5, 6], [30, 6, 1], 0),                                          // as stored
            ([6, 5, 4], [1, 6, 30], 0),                                          // a permutation
            ([2, 3, 4], [30, 6, 1], 37),                                         // a slice at an offset
            ([3, 4, 6], [0, 6, 1], 2),                                           // a broadcast
            ([7, 2], [3, 50], 1),                                                // steps
            ([2, 3, 2, 2, 2, 2], [60, 20, 10, 5, 2, 1], 0),                     // six dimensions
            ([], [], 41),                                                        // one element
            ([13], [9], 3),
        ];
        long before = Idrak.Abstraction.Operations.Kernels.HostCalls(backend);
        int copies = 0;
        foreach (var type in types)
        {
            int size = type is null ? 4 : (int)type.ByteCount(1);
            const int Elements = 120;
            var bytes = new byte[Elements * size];
            random.NextBytes(bytes);
            var words = new float[(bytes.Length + 3) / 4];
            Buffer.BlockCopy(bytes, 0, words, 0, bytes.Length);
            foreach (var (shape, strides, offset) in views)
            {
                int total = shape.Aggregate(1, (a, b) => a * b);

                // y's bytes after the copy on `on` (y's words past the view's set beforehand, so a kept tail shows).
                byte[] Copied(Device on)
                {
                    var b = on.Backend;
                    var x = type is null ? b.Allocate(words.Length, zeroed: true) : b.Allocate(type, Elements, zeroed: true);
                    var y = type is null ? b.Allocate(total, zeroed: true) : b.Allocate(type, total, zeroed: true);
                    try
                    {
                        b.Upload(words.AsSpan(0, x.Length), x);
                        var tail = Enumerable.Repeat(BitConverter.Int32BitsToSingle(0x5A5A5A5A), y.Length).ToArray();
                        b.Upload(tail, y);
                        b.StridedCopy(x, offset, shape, strides, y);
                        var back = new float[y.Length];
                        b.Download(y, back);
                        var result = new byte[4 * back.Length];
                        Buffer.BlockCopy(back, 0, result, 0, result.Length);
                        return result;
                    }
                    finally
                    {
                        x.Release();
                        y.Release();
                    }
                }

                var host = Copied(Device.Cpu);
                var vulkan = Copied(device);
                Check(host.AsSpan(0, total * size).SequenceEqual(vulkan.AsSpan(0, total * size)),
                    $"{type?.Name ?? "floats"}: the view [{string.Join(", ", shape)}] by [{string.Join(", ", strides)}] at {offset} differs from the CPU's copy");
                copies++;
            }
        }

        long hostCalls = Idrak.Abstraction.Operations.Kernels.HostCalls(backend) - before;
        Check(hostCalls == 0, $"{hostCalls} strided copies took the host's path");
        Console.WriteLine($"  {copies} views copied as the CPU copies them, no host copy");
    }
}
