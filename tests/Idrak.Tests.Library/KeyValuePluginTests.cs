// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// Key/value cache formats defined outside the library: written with public operations, and attended over as they store
// them (masked products over the stored rows and their scales, no rescaled copy) by decoder and multi-head attention layers.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] KeyValuePluginGroup =
    [
        ("kv plugins: a decoder and a multi-head attention model decode token by token through a format of one's own like the float32 cache; a prompt at once too", KeyValuePluginDecoding),
        ("kv float16: every decoding and prompt lane over a float32 and a float16 cache, forced in turn, against the float64 reference (float32 arithmetic over the float32 cache; the float16 cache within its rounding's bound)", KeyValueHalfLanes),
        ("kv float16: the cache's writes round each key and value to nearest even as the CPU's conversion does, bit for bit (the write and the fused norm/rope pass): ties, subnormals, the largest float16 and the overflow past it, infinities, signed zeros, NaNs kept NaNs", KeyValueHalfWrites),
        ("kv float16: a cache the device would not hold (past the binding a Vulkan device's kernels take) is never chosen: auto takes float32, float16 asked for is refused when the layout is chosen, a batch past it decodes in float32; the float32 cache past one binding runs through the host", KeyValueHalfBinding),
        ("kv float16: every path besides the lanes reads the cache as stored (the span kernels, tiled and generic): causal ranges with a window, a cap and a position bias, image spans (two tables, grouped heads, a cap, an empty range), decoding at head sizes the lanes do not take (80 to 600), against the float64 reference", KeyValueHalfSpans),
        ("kv float16: the layers attend over a float16 cache as stored, token by token and a prompt at once, as over a float32 cache within its rounding: the multi-head attention layer, a decoder (windows and caps through the kernels and, with them off, the composed path; an image block in the prompt), and a position bias in both", KeyValueHalfLayers),
        ("kv float16: the CPU's auto cache, the precision gate's choice over a decoder: float16 (the CPU's float16 rows) where the key and value weights' types admit one float16 rounding (q8_0, q4_k), float32 for float16 and float32 weights; float32 asked for (the format, IDRAK_KV_CACHE_TYPE) cached float32; the float16 cache auto chose decodes", CpuAutoHalf),
        ("kv cache: the CPU's decoding over runs of 64 positions (a key/value head's paired rows reading the keys once, the runs merged in order by their log-sum-exps) against the float64 reference within float32 arithmetic (1e-6 of the rms): positions on and around the runs' edges, one row a head and paired rows, two steps, a window with a soft-cap; the same bits run again and on one thread", CpuDecodeRuns),
        ("kv cache: the CPU's float16 cache: its rows written by the runtime's conversion with the bytes of the type's own writer (ties to even, subnormals, past the largest, infinities, NaNs; rows of every length to 40, a NaN in each vector round and the tail); its attention within float32 arithmetic of the cache as stored (1e-6 of the rms from the float64 reference): decoding over runs and a row at a time, one row a head and paired rows, two steps, a window with a soft-cap, and a prompt's paired rows; the same bits run again, and with the rows a call reads widened once (a prompt's) the bits of every unit's own read, widened a group of heads at a time (a head, two of three) the bits of all at once; a prompt's heads written token-major by the format (plain, and a window with a soft-cap) with the bits of its heads' own output; the fused heads' pass's rows (a NaN in one) the bytes of RoundRows", CpuHalfCache),
        ("kv cache: the CPU's prompt attention as tiles of a head's rows (its keys and values read a block at a time once for the tile) bit for bit as a unit at a time, outputs and log-sum-exps: pairs of query heads, two pairs a step written token-major, a pair and a lone row, rows alone, a window with a soft-cap; tiles that do not divide a head's units, blocks the rows cross; over float32 keys and values and the float16 cache", CpuAttentionTiles),
    ];

    // The CPU's decoding attention over runs of positions (CpuBackend.DecodeRuns) against the float64 reference
    // (KeyValueHalfTests' Reference): positions on and around the runs' edges (a run's worth and fewer take the row path),
    // heads of one row and of 2, 3 and 6 rows (pairs, and a pair's odd row alone), two
    // steps, a window with a soft-cap; the same bits run again and with the CPU limited to one thread.
    internal static void CpuDecodeRuns(Device device)
    {
        if (device.Backend is not CpuBackend backend)
        {
            Skip($"the CPU's own attention (not on {device})");
            return;
        }

        const int Run = 64;
        var random = new Random(97);
        int cases = 0;
        double most = 0;
        foreach (var (dim, heads, rowsPerHead, steps, capacity, window, cap) in new[]
        {
            (64, 4, 1, 1, 5 * Run + 9, 0, 0f),
            (128, 2, 2, 1, 4 * Run, 0, 0f),
            (128, 3, 3, 1, 3 * Run + 5, 0, 0f),
            (128, 2, 6, 2, 3 * Run + 3, 0, 0f),
            (128, 8, 2, 1, 9 * Run, 3 * Run, 5f),
        })
        {
            int rows = heads * rowsPerHead;
            float scale = 1f / MathF.Sqrt(dim);
            var variant = new AttentionVariant(window, cap);
            float[] q = Spread(random, rows * dim, 1f), k = Spread(random, heads * capacity * dim, 1f), v = Spread(random, heads * capacity * dim, 2f);
            int[] edges = window > 0
                ? [Run, window - 1, window, window + Run, 2 * window + 1, capacity - 1]
                : [Run - 2, Run - 1, Run, Run + 1, 2 * Run - 1, 2 * Run, capacity - steps];
            using var noGrad = Autograd.NoGrad();
            using var tq = Tensor.From(q, [rows * dim], device);
            using var tk = Tensor.From(k, [heads * capacity * dim], device);
            using var tv = Tensor.From(v, [heads * capacity * dim], device);
            foreach (int position in edges.Where(p => p >= 0 && p + steps - 1 < capacity).Distinct().Order())
            {
                using var at = Tensor.From([(float)position], [1], device);
                float[] Attend()
                {
                    using var y = Tensor.Zeros([rows * dim], device);
                    backend.AttentionDecode(tq.Storage, tk.Storage, tv.Storage, at.Storage, y.Storage, heads, rowsPerHead, steps, capacity, dim, scale, variant);
                    return y.ToArray();
                }

                string what = $"head size {dim}, {heads} heads × {rowsPerHead} rows, {steps} step(s), capacity {capacity}, position {position}"
                              + (window > 0 ? $", window {window}, soft-cap {cap}" : "");
                float[] got = Attend(), again = Attend();
                int threads = ComputeResources.MaxCpuThreads;
                float[] alone;
                ComputeResources.MaxCpuThreads = 1;
                try
                {
                    alone = Attend();
                }
                finally
                {
                    ComputeResources.MaxCpuThreads = threads;
                }

                Check(got.AsSpan().SequenceEqual(again), $"{what}: the same bits run again");
                Check(got.AsSpan().SequenceEqual(alone), $"{what}: the same bits on one thread");
                double own = RelativeRms(got, Reference(q, k, v, heads, rowsPerHead, steps, position, dim, scale, window, cap));
                Check(own <= 1e-6, $"{what}: {own:E2} from the float64 reference");
                most = Math.Max(most, own);
                cases++;
            }
        }

        Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"  {cases} decoding cases over runs: at most {most:E2} of the rms from the float64 reference (bound 1e-6)"));
    }

    // The CPU's float16 cache: its rows as written (KeyValueLayouts.RoundRows, the runtime's conversion) against the type's
    // own writer, byte for byte; its attention against the float64 reference (KeyValueHalfTests' Reference) over the cache
    // as stored within float32 arithmetic: decoding over runs (past a run's 64 positions) and a row at a time (within
    // one), heads of one row and of two (a pair), two steps, a window with a soft-cap; and a prompt (the tiled entry, its
    // paired rows); the same bits run again.
    internal static void CpuHalfCache(Device device)
    {
        if (device.Backend is not CpuBackend backend)
        {
            Skip($"the CPU's own attention (not on {device})");
            return;
        }

        var random = new Random(101);

        // The cache's float16 rows as written (KeyValueLayouts.RoundRows: the runtime's conversion) the bytes of the type's
        // own writer: ties to even, subnormals, the largest and past it, infinities, signed zeros, and numbers spread over
        // every binade (a row holding a NaN goes to the type's writer itself).
        float[] edges =
        [
            0f, -0f, 1f, -1f, 65504f, 65519.99f, 65520f, -65520f, 1e10f, float.PositiveInfinity, float.NegativeInfinity, float.Epsilon,
            MathF.Pow(2, -14), MathF.Pow(2, -24), MathF.Pow(2, -25), -MathF.Pow(2, -25), MathF.Pow(2, -25) * 1.0001f, 3 * MathF.Pow(2, -25),
            5 * MathF.Pow(2, -25), 1 + MathF.Pow(2, -11), 1 + 3 * MathF.Pow(2, -11), -(1 + 3 * MathF.Pow(2, -11)), 1023.5f, 1024.5f, 2049f, 2051f,
            BitConverter.UInt32BitsToSingle(0x477FEFFF), BitConverter.UInt32BitsToSingle(0x387FC000), BitConverter.UInt32BitsToSingle(0x387FE000),
        ];
        float[] row = [.. edges, .. Enumerable.Range(0, 4096).Select(_ => (float)((random.NextDouble() * 2 - 1) * Math.Pow(2, random.Next(-28, 18))))];
        var written = new byte[2 * row.Length];
        var writer = new byte[2 * row.Length];
        KeyValueLayouts.RoundRows(Idrak.Abstraction.Types.F16.Type, row, written);
        Idrak.Abstraction.Types.F16.Type.Write(row, writer);
        Check(written.AsSpan().SequenceEqual(writer), "the cache's float16 rows as written: the bytes of the type's own writer");
        float[] withNaN = [1f, float.NaN, BitConverter.UInt32BitsToSingle(0x7FC12345), -2f];
        var (nanWritten, nanOwn) = (new byte[8], new byte[8]);
        KeyValueLayouts.RoundRows(Idrak.Abstraction.Types.F16.Type, withNaN, nanWritten);
        Idrak.Abstraction.Types.F16.Type.Write(withNaN, nanOwn);
        Check(nanWritten.AsSpan().SequenceEqual(nanOwn), "a float16 row holding NaNs as written: the bytes of the type's own writer");

        // Rows of every length to 40 (the CPU's 16-value and 8-value vector rounds and the value-at-a-time tail), and a row
        // of 45 with a NaN in its first round, its second, its 8-value round and its tail: the type's own writer's bytes.
        for (int n = 1; n <= 40; n++)
        {
            var (some, own) = (new byte[2 * n], new byte[2 * n]);
            KeyValueLayouts.RoundRows(Idrak.Abstraction.Types.F16.Type, row.AsSpan(3, n), some);
            Idrak.Abstraction.Types.F16.Type.Write(row.AsSpan(3, n), own);
            Check(some.AsSpan().SequenceEqual(own), $"a float16 row of {n} values as written: the bytes of the type's own writer");
        }

        foreach (int at in new[] { 3, 20, 35, 43 })
        {
            float[] some = [.. row.AsSpan(0, 45)];
            some[at] = at % 2 == 0 ? float.NaN : BitConverter.UInt32BitsToSingle(0xFFC0_0001);
            var (someWritten, own) = (new byte[90], new byte[90]);
            KeyValueLayouts.RoundRows(Idrak.Abstraction.Types.F16.Type, some, someWritten);
            Idrak.Abstraction.Types.F16.Type.Write(some, own);
            Check(someWritten.AsSpan().SequenceEqual(own), $"a float16 row of 45 values, a NaN at {at}, as written: the bytes of the type's own writer");
        }

        int cases = 0;
        double most = 0;
        foreach (var (dim, heads, rowsPerHead, steps, before, capacity, window, cap, prompt) in new[]
        {
            (64, 4, 1, 1, 300, 320, 0, 0f, false),
            (128, 2, 2, 1, 40, 64, 0, 0f, false),
            (128, 8, 2, 1, 520, 640, 0, 0f, false),
            (128, 2, 4, 2, 200, 256, 0, 0f, false),
            (128, 3, 2, 1, 500, 512, 192, 5f, false),
            (128, 2, 80, 40, 17, 64, 0, 0f, true),
            (64, 3, 6, 3, 30, 64, 0, 0f, true),
        })
        {
            int rows = heads * rowsPerHead;
            float scale = 1f / MathF.Sqrt(dim);
            var variant = new AttentionVariant(window, cap);
            float[] q = Spread(random, rows * dim, 1f), k = Spread(random, heads * capacity * dim, 1f), v = Spread(random, heads * capacity * dim, 2f);
            using var noGrad = Autograd.NoGrad();
            using var cache = new KeyValueCache(heads, capacity, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16));
            using (var kt = Tensor.From(k, [heads, capacity, dim], device))
            using (var vt = Tensor.From(v, [heads, capacity, dim], device))
            using (var zero = Tensor.From([0f], [1], device))
            {
                cache.Layout.Write(kt, vt, cache, zero);
            }

            using var tq = Tensor.From(q, [rows * dim], device);
            using var at = Tensor.From([(float)before], [1], device);
            float[] Attend()
            {
                using var y = Tensor.Zeros([rows * dim], device);
                if (prompt)
                {
                    backend.AttentionTiled(tq.Storage, cache.Keys.Storage, cache.Values.Storage, at.Storage, y.Storage, null, heads, rowsPerHead, steps, capacity, dim, scale,
                        variant);
                }
                else
                {
                    backend.AttentionDecode(tq.Storage, cache.Keys.Storage, cache.Values.Storage, at.Storage, y.Storage, heads, rowsPerHead, steps, capacity, dim, scale,
                        variant);
                }

                return y.ToArray();
            }

            string what = $"{(prompt ? "prompt" : "decoding")}, head size {dim}, {heads} heads × {rowsPerHead} rows, {steps} step(s), position {before}, capacity {capacity}"
                          + (window > 0 ? $", window {window}, soft-cap {cap}" : "");
            float[] got = Attend(), again = Attend(), unwidened;
            CpuRetimes.WidenHidden = true;
            try
            {
                unwidened = Attend();
            }
            finally
            {
                CpuRetimes.WidenHidden = false;
            }

            Check(got.AsSpan().SequenceEqual(again), $"{what}: the same bits run again");
            Check(got.AsSpan().SequenceEqual(unwidened), $"{what}: the rows widened once a call give the bits of every unit's own read");

            // The heads' rows widened a group at a time (ComputeResources.CpuWidenedBytes: a head, then two of three): the bits
            // of all heads widened at once.
            int widened = Math.Min(capacity, before + steps) - Math.Max(0, variant.Start(Math.Min(capacity, before + 1)));
            var saved = ComputeResources.CpuWidenedBytes;
            foreach (long bytes in heads > 2 ? new[] { 1L, 2L * 2 * widened * dim * sizeof(float) } : new[] { 1L })
            {
                float[] grouped;
                ComputeResources.CpuWidenedBytes = bytes;
                try
                {
                    grouped = Attend();
                }
                finally
                {
                    ComputeResources.CpuWidenedBytes = saved;
                }

                Check(got.AsSpan().SequenceEqual(grouped), $"{what}: the rows widened {(bytes == 1 ? "a head" : "two heads")} at a time give the bits of all at once");
            }
            double own = RelativeRms(got, Reference(q, Halved(k), Halved(v), heads, rowsPerHead, steps, before, dim, scale, window, cap));
            Check(own <= 1e-6, $"{what}: {own:E2} from the float64 reference over the cache as stored");
            most = Math.Max(most, own);
            cases++;
        }

        Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"  {cases} float16 cache cases: at most {most:E2} of the rms from the float64 reference (bound 1e-6)"));

        // A prompt over the CPU's float16 cache through the format's token-major pass (IMergedHeadsLayout: the float32
        // layout's tiled pass over the rows as stored) against its heads' own output rearranged, plain and with a window and
        // a soft-cap: the same bits, each query head's step at row s, columns (kv · group + g) · dim.
        {
            const int kvHeads = 2, group = 2, dim = 128, steps = 40, capacity = 64;
            float scale = 1f / MathF.Sqrt(dim);
            using var noGrad = Autograd.NoGrad();
            using var context = new DecodingContext(device, 1, capacity, KeyValueLayouts.For(KeyValueFormat.Float16));
            var cache = context.CacheFor(new object(), kvHeads, dim);
            Check(cache.Keys.Storage.Typed && cache.MergedHeadsLayout is not null && cache.SlidingWindowLayout is not null,
                "the CPU's float16 cache: rows of float16 values whose format writes a prompt's heads token-major");
            using (var kt = Tensor.From(Spread(random, kvHeads * steps * dim, 1f), [kvHeads, steps, dim], device))
            using (var vt = Tensor.From(Spread(random, kvHeads * steps * dim, 2f), [kvHeads, steps, dim], device))
            {
                cache.Layout.Write(kt, vt, cache, context.PositionOf(cache));
            }

            using var qt = Tensor.From(Spread(random, kvHeads * group * steps * dim, 1f), [kvHeads, group * steps, dim], device);
            foreach (var variant in new[] { default, new AttentionVariant(16, 5f) })
            {
                using var heads = variant.IsPlain ? cache.Layout.Attend(qt, cache, context, steps, scale, decoderKernels: true)
                    : cache.SlidingWindowLayout!.AttendVariant(qt, cache, context, steps, scale, variant)!;
                using var merged = cache.MergedHeadsLayout!.AttendMerged(qt, cache, context, steps, scale, kvHeads, variant);
                string what = $"a prompt of {steps} steps over the float16 cache{(variant.IsPlain ? "" : ", window 16, soft-cap 5")}";
                Check(merged is not null && merged.Shape.SequenceEqual([1, steps, kvHeads * group * dim]), $"{what}: the heads written token-major");
                float[] own = heads.ToArray(), rows = merged!.ToArray();
                int differ = 0;
                for (int kv = 0; kv < kvHeads; kv++)
                {
                    for (int g = 0; g < group; g++)
                    {
                        for (int s = 0; s < steps; s++)
                        {
                            for (int d = 0; d < dim; d++)
                            {
                                float a = own[((kv * group + g) * steps + s) * dim + d], b = rows[((s * kvHeads + kv) * group + g) * dim + d];
                                differ += BitConverter.SingleToInt32Bits(a) == BitConverter.SingleToInt32Bits(b) ? 0 : 1;
                            }
                        }
                    }
                }

                Check(differ == 0, $"{what}: {differ} values written token-major differ from the heads' own output");
            }
        }

        // The fused heads' pass into the float16 cache (NormRopeHeads: a row written by HalvesOf, the row type's checks once a
        // call) with a NaN in a value row (that row through RoundRows, the type's writer): every key and value row the bytes
        // RoundRows gives the pass's own float32 keys and values.
        {
            const int queryHeads = 4, kvHeads = 2, dim = 64, capacity = 8, slot = 3;
            using var noGrad = Autograd.NoGrad();
            using var cache = new KeyValueCache(kvHeads, capacity, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16));
            float[] vs = Spread(random, kvHeads * dim, 1f);
            vs[dim + 5] = float.NaN;
            using var qt = Tensor.From(Spread(random, queryHeads * dim, 1f), [1, 1, queryHeads * dim], device);
            using var kt = Tensor.From(Spread(random, kvHeads * dim, 3f), [1, 1, kvHeads * dim], device);
            using var vt = Tensor.From(vs, [1, 1, kvHeads * dim], device);
            using var gainQ = Tensor.From(Spread(random, dim, 1f), [dim], device);
            using var gainK = Tensor.From(Spread(random, dim, 1f), [dim], device);
            using var at = Tensor.From([(float)slot], [1], device);
            using var yq = Tensor.Empty([1, queryHeads, 1, dim], device);
            using var eq = Tensor.Empty([1, queryHeads, 1, dim], device);
            using var ek = Tensor.Empty([1, kvHeads, 1, dim], device);
            using var ev = Tensor.Empty([1, kvHeads, 1, dim], device);
            Check(backend.NormRopeHeads(qt.Storage, kt.Storage, vt.Storage, 1, 1, queryHeads, kvHeads, dim, gainQ.Storage, 1e-6f, 0f, gainK.Storage, 1e-6f, 0f, null, null,
                null, 0, false, yq.Storage, cache.Keys.Storage, cache.Values.Storage, at.Storage, capacity, dim), "the heads' pass fused into the CPU's float16 cache");
            Check(backend.NormRopeHeads(qt.Storage, kt.Storage, vt.Storage, 1, 1, queryHeads, kvHeads, dim, gainQ.Storage, 1e-6f, 0f, gainK.Storage, 1e-6f, 0f, null, null,
                null, 0, false, eq.Storage, ek.Storage, ev.Storage, null, 1, dim), "the heads' pass without a cache");
            var expected = new byte[2 * dim];
            foreach (var (name, tensor, given) in new[] { ("keys", cache.Keys, ek.ToArray()), ("values", cache.Values, ev.ToArray()) })
            {
                var words = new float[tensor.Storage.Length];
                tensor.Backend.Download(tensor.Storage, words);
                var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan());
                for (int h = 0; h < kvHeads; h++)
                {
                    KeyValueLayouts.RoundRows(Idrak.Abstraction.Types.F16.Type, given.AsSpan(h * dim, dim), expected);
                    Check(bytes.Slice((h * capacity + slot) * 2 * dim, 2 * dim).SequenceEqual(expected),
                        $"the fused pass's float16 {name} row of head {h}{(name == "values" && h == 1 ? " (a NaN in it)" : "")}: the bytes of RoundRows over the pass's own float32 row");
                }
            }
        }
    }

    // A prompt's attention as tiles (CpuBackend.CausalTiles: a tile of a head's units, its keys and values read a block at
    // a time once for the tile) against a unit at a time, bit for bit (outputs and log-sum-exps): pairs of query heads, two
    // pairs a step (written token-major), a pair and a lone row, rows alone, a window with a soft-cap; tiles that do not
    // divide a head's units, blocks the rows cross; over float32 keys and values and the CPU's float16 cache.
    internal static void CpuAttentionTiles(Device device)
    {
        if (device.Backend is not CpuBackend backend)
        {
            Skip($"the CPU's own attention (not on {device})");
            return;
        }

        var random = new Random(211);
        int cases = 0;
        foreach (var (dim, kvHeads, group, steps, before, capacity, window, cap, tile, block, merged) in new[]
        {
            (128, 2, 2, 40, 0, 64, 0, 0f, 4, 16, false),
            (128, 2, 4, 37, 17, 64, 0, 0f, 5, 8, true),
            (64, 3, 3, 20, 9, 40, 0, 0f, 3, 4, false),
            (128, 2, 2, 50, 100, 160, 32, 5f, 8, 16, false),
            (64, 1, 1, 30, 5, 40, 0, 0f, 4, 8, false),
        })
        {
            int rowsPerHead = group * steps, rows = kvHeads * rowsPerHead;
            float scale = 1f / MathF.Sqrt(dim);
            var variant = new AttentionVariant(window, cap) { Merged = merged ? kvHeads : 0 };
            float[] q = Spread(random, rows * dim, 1f), k = Spread(random, kvHeads * capacity * dim, 1f), v = Spread(random, kvHeads * capacity * dim, 2f);
            using var noGrad = Autograd.NoGrad();
            using var tq = Tensor.From(q, [rows * dim], device);
            using var at = Tensor.From([(float)before], [1], device);
            using var kt = Tensor.From(k, [kvHeads, capacity, dim], device);
            using var vt = Tensor.From(v, [kvHeads, capacity, dim], device);
            using var cache = new KeyValueCache(kvHeads, capacity, dim, device, KeyValueLayouts.For(KeyValueFormat.Float16));
            using (var zero = Tensor.From([0f], [1], device))
            {
                cache.Layout.Write(kt, vt, cache, zero);
            }

            foreach (bool half in new[] { false, true })
            {
                (float[] Y, float[] L) Attend((int, int) form)
                {
                    using var y = Tensor.Zeros([rows * dim], device);
                    using var lse = Tensor.Zeros([rows], device);
                    CpuBackend.ForcedAttentionTiles = form;
                    try
                    {
                        backend.AttentionTiled(tq.Storage, half ? cache.Keys.Storage : kt.Storage, half ? cache.Values.Storage : vt.Storage, at.Storage, y.Storage,
                            half ? null : lse.Storage, kvHeads, rowsPerHead, steps, capacity, dim, scale, variant);
                    }
                    finally
                    {
                        CpuBackend.ForcedAttentionTiles = null;
                    }

                    return (y.ToArray(), lse.ToArray());
                }

                string what = $"head size {dim}, {kvHeads} key/value heads × {group} query heads, {steps} steps from {before}, capacity {capacity}"
                              + (window > 0 ? $", window {window}, soft-cap {cap}" : "") + (merged ? ", token-major" : "") + $", tiles of {tile}, blocks of {block}"
                              + (half ? ", the float16 cache" : ", float32");
                var (rowsY, rowsL) = Attend((1, block));
                var (tilesY, tilesL) = Attend((tile, block));
                int differ = 0;
                for (int i = 0; i < rowsY.Length; i++)
                {
                    differ += BitConverter.SingleToInt32Bits(rowsY[i]) == BitConverter.SingleToInt32Bits(tilesY[i]) ? 0 : 1;
                }

                Check(differ == 0, $"{what}: {differ} of {rowsY.Length} outputs of the tiles differ from a unit at a time");
                Check(rowsL.Select(BitConverter.SingleToInt32Bits).SequenceEqual(tilesL.Select(BitConverter.SingleToInt32Bits)),
                    $"{what}: the tiles' log-sum-exps differ from a unit at a time");
                cases++;
            }
        }

        Console.WriteLine($"  {cases} prompt attention cases: tiles bit for bit as a unit at a time");
    }

    internal const string KeyValuePluginName = "test-kv-scaled";

    // Each cached row divided by its mean magnitude, the magnitude kept as the row's scale: device work only, from
    // public operations; attended over as stored, each scale applied to the scores and weights of its slot.
    internal sealed class ScaledLayout : KeyValueLayout, IScaledLayout
    {
        public int Writes { get; private set; }

        public int Attends { get; private set; }

        public override string Name => KeyValuePluginName;

        public override int RowWidth(int headDim) => headDim;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Writes++;
            WriteScaled(keys, cache.Keys, cache.KeyScales!, position);
            WriteScaled(values, cache.Values, cache.ValueScales!, position);
        }

        private static void WriteScaled(Tensor source, Tensor rows, Tensor scales, Tensor position)
        {
            int n = source.Shape[0], steps = source.Shape[1], dim = source.Shape[2];
            var scale = source.Abs().Mean(2, keepDim: true) + 1e-6f;              // [n, steps, 1]
            var inverse = (scale.Log() * -1f).Exp().Reshape(n * steps, 1);
            WriteRows(source * Widen(inverse, dim).Reshape(n, steps, dim), rows, position);
            WriteRows(scale, scales.Reshape(n, scales.Shape[1], 1), position);
        }

        // [r, 1] → [r, dim], each row's value repeated along it (a product with a row of ones).
        private static Tensor Widen(Tensor column, int dim)
        {
            using var ones = Tensor.Ones([1, dim], column.Device);
            return column.MatMul(ones);
        }

        // softmax(scale · (q · r_c) · k_c + mask) over the stored rows r_c and their scales, then Σ_c w_c · v_c · r_c: each
        // score times its key's scale, each weight times its value's scale before the product with the stored rows.
        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels)
        {
            Attends++;
            int n = cache.Keys.Shape[0], capacity = cache.Keys.Shape[1], queries = q.Shape[1];
            var scores = q.MatMul(cache.Keys, transposeB: true) * Slots(cache.KeyScales!, n, queries, capacity);
            var weights = scores.ScaleMaskSoftmax(scale, context.MaskOf(cache)) * Slots(cache.ValueScales!, n, queries, capacity);
            return weights.MatMul(cache.Values);
        }

        // Scales [n, capacity] over [n, queries, capacity]: each slot's scale down its column (a broadcast view).
        private static Tensor Slots(Tensor scales, int n, int queries, int capacity) => scales.Reshape(n, 1, capacity).Expand(n, queries, capacity);
    }

    internal static void KeyValuePluginDecoding(Device device)
    {
        var layout = new ScaledLayout();
        float[][] Decode(Sequential model, IKeyValueLayout cacheLayout, int[] ids, int vocabulary, bool prompt)
        {
            using var context = new DecodingContext(device, 1, 16, cacheLayout);
            var steps = new List<float[]>();
            using (Autograd.NoGrad())
            {
                if (prompt)
                {
                    using var scope = new TensorScope();
                    var all = model.ForwardCached(Tensor.From([.. ids.Select(i => (float)i)], [1, ids.Length], device), context).ToArray();
                    for (int i = 0; i < ids.Length; i++)
                    {
                        steps.Add(all[(i * vocabulary)..((i + 1) * vocabulary)]);
                    }
                }
                else
                {
                    foreach (int id in ids)
                    {
                        using var scope = new TensorScope();
                        steps.Add(model.ForwardCached(Tensor.From([id], [1, 1], device), context).ToArray()[^vocabulary..]);
                    }
                }
            }

            return [.. steps];
        }

        var float32 = KeyValueLayouts.For(KeyValueFormat.Float32);
        int[] ids = [1, 5, 3, 7, 2, 9, 4, 8, 6, 10];
        using var decoder = SmallSpec.Build(new RandomWeights(41), new DecoderBuildOptions { Device = device });
        var (attentionModel, tokenizer) = TinyLanguageModel(device);
        foreach (var (name, model, vocabulary) in new[] { ("decoder", decoder, SmallSpec.Vocabulary), ("multi-head attention", attentionModel, tokenizer.VocabularySize) })
        {
            foreach (bool prompt in new[] { false, true })
            {
                int writes = layout.Writes, attends = layout.Attends;
                var reference = Decode(model, float32, ids, vocabulary, prompt);
                var actual = Decode(model, layout, ids, vocabulary, prompt);
                Check(layout.Writes > writes && layout.Attends > attends, $"{name}: written and attended through the layout");
                for (int i = 0; i < ids.Length; i++)
                {
                    AssertClose(reference[i], actual[i], 1e-3f, $"{name}, {(prompt ? "prompt" : "token by token")}, position {i}");
                }
            }
        }
    }

}
