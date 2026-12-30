// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Diagnostics;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Generation;
using Idrak.Gpu.Vulkan;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Text;
using Idrak.Text.Abstractions;

// The Vulkan kernels made from element types' programs (VulkanBackend.Stored.cs): every way a product can run, forced, whatever
// the device's measurement picks; values and scales a device that flushes subnormals would lose; lookup tables in the kernel
// and in storages; attention tiled and decoding; and all of it in a recorded graph. None of it may take the host fallback.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] VulkanStoredGroup =
    [
        ("vulkan stored: every way of a stored product and of its transpose (an invocation an output, tiles, panels; every lane count, depth and width) gives the float32 product's bits, sums added in parts the same to rounding, for odd blocks, large tables and sub-byte types, with no host fallback", VulkanStoredWays),
        ("vulkan stored: a weight larger than a storage binding is read in windows of its rows (blocks of 34, 7 and 13 bytes): products both ways, lookups and panels as with one binding, with no host fallback", VulkanStoredWindows),
        ("vulkan stored: expanded and gathered values equal the CPU's bit for bit, subnormal values, scales and results included, with tables kept in the kernel and in storages", VulkanStoredValues),
        ("vulkan stored: attention over a cache kept in a type's blocks, tiled and decoding, with a window and a softcap, equals the float32 cache's", VulkanStoredAttention),
        ("vulkan stored: small tables bound, inside the kernel and where the device measured them faster give the same bits in products, gradients, lookups, expansions, experts and caches, and the same attention; the place is measured once", VulkanStoredTables),
        ("vulkan stored: decoding attention over a cache whose type has a small table gives the float32 cache's result at every workgroup width, split and number of values at a time", VulkanStoredAttentionWidths),
        ("vulkan stored: a kernel an app registers for one element type runs in place of the generated one, for that type alone, until it is removed", VulkanStoredOwnKernel),
        ("vulkan stored: a model whose weights and cache are kept as stored generates: its Q8_0 weights give the expanded model's loss, ids and log-probabilities, a cache of any described type those of the same cache expanded, to rounding, with nothing more on the host", VulkanStoredModel),
        ("vulkan stored: experts whose weights one dispatch reads by address give the bits of a dispatch an expert, the way of a device without buffer addresses (products of any type, float32 ones, gated pairs)", VulkanExpertsByAddress),
        ("vulkan stored: stored products, lookups and attention recorded in a graph replay with new inputs as they run directly", VulkanStoredGraph),
        ("vulkan stored: while the driver builds the kernel that writes a cache's type the CPU writes the same rows and no graph is ready to record; then the kernel does, and a graph recorded before it is there builds it", VulkanBuildsBeside),
    ];

    // A table far too large for a kernel's constants, and values that are subnormal at every step.
    private static IEnumerable<ElementType> HardTypes()
    {
        var large = new BlockTable(Enumerable.Range(0, 8192).Select(i => (i - 4096) * 0.37f).ToArray());
        yield return new ElementType
        {
            Name = "made_up_large_table", Summary = "13-bit codes into 8,192 floats, 8 in 13 bytes", BlockSize = 8, BlockBits = 104, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(8, 13, (b, i) =>
            {
                var bit = i * 13;
                var at = b.Min(bit >> 3, b.Int(10));
                return b.Table(large, ((b.Byte(at) | (b.Byte(at + 1) << 8) | (b.Byte(at + 2) << 16)) >> (bit - (at << 3))) & 0x1FFF);
            }),
        };
        yield return new ElementType
        {
            Name = "made_up_subnormal", Summary = "8-bit codes times a float16 scale far below the smallest normal float32", BlockSize = 4, BlockBits = 48, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(4, 6, (b, i) => b.SByte(i + 2).ToFloat() * (b.Half(0) * MathF.ScaleB(1f, -130)) + b.SByte(i + 2).ToFloat() * MathF.ScaleB(1f, -147)),
        };
    }

    private static void VulkanBuildsBeside(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        // Types of this run alone, so that no driver has kept their kernels.
        var random = new Random();
        ElementType New(string name)
        {
            float unit = 0.5f + random.NextSingle();
            return new()
            {
                Name = name, Summary = "32 signed bytes and a half scale in a unit of its own", BlockSize = 32, BlockBits = 34 * 8, IsFloat = true, IsSigned = true,
                Decoder = BlockProgram.Create(32, 34, (b, i) => b.SByte(i + 2).ToFloat() * (b.Half(0) * unit)),
            };
        }

        const int heads = 3, steps = 4, capacity = 8, dim = 64;
        float[] source = [.. Enumerable.Range(0, heads * steps * dim).Select(_ => random.NextSingle() * 2 - 1)];
        using var scope = new TensorScope();
        void Same(ElementType type, Tensor cache, Tensor wanted, string when)
        {
            float[] Values(Tensor t)
            {
                var values = new float[heads * capacity * dim];
                type.Decode(MemoryMarshal.AsBytes(t.ToArray().AsSpan()).ToArray().Chunk(type.RowWords(dim) * 4).SelectMany(r => r.Take((int)type.ByteCount(dim))).ToArray(), values);
                return values;
            }

            float apart = Values(cache).Zip(Values(wanted), (a, b) => MathF.Abs(a - b)).Max();
            Check(apart <= 1.01f / 127, $"{type.Name} on {device}, {when}: a cached value is {apart} from the CPU's");
        }

        int wait = VulkanBackend.BuildWait;
        VulkanBackend.BuildWait = 0;
        try
        {
            var type = New("made_up_beside");
            Tensor Cache(Device on, ElementType of) => Tensor.Zeros([heads, capacity, of.RowWords(dim)], on);
            void Write(Device on, Tensor cache, ElementType of) => on.Backend.KeyValueWriteStored(Tensor.From(source, [heads * steps, dim], on).Storage, cache.Storage,
                Tensor.From([2f], [1], on).Storage, heads, steps, capacity, dim, of);
            Tensor wanted = Cache(Device.Cpu, type), cache = Cache(device, type);
            Write(Device.Cpu, wanted, type);
            long host = backend.HostCalls;
            Write(device, cache, type);
            Check(backend.HostCalls == host + 1, $"{device}: the first write waited for its kernel");
            Same(type, cache, wanted, "while its kernel is built");
            var spent = System.Diagnostics.Stopwatch.StartNew();
            while (backend.Building > 0 && spent.Elapsed.TotalSeconds < 120)
            {
                Thread.Sleep(5);
            }

            Check(((IGraphCaptureBackend)backend).CaptureReady, $"{device}: a kernel is still being built after {spent.Elapsed.TotalSeconds:F0} s");
            host = backend.HostCalls;
            cache = Cache(device, type);
            Write(device, cache, type);
            Check(backend.HostCalls == host, $"{device}: the CPU wrote although the kernel is built");
            Same(type, cache, wanted, "by its kernel");

            var recorded = New("made_up_recorded_beside");
            Tensor other = Cache(Device.Cpu, recorded), replayed = Cache(device, recorded), input = Tensor.From(source, [heads * steps, dim], device), at = Tensor.From([2f], [1], device);
            Write(Device.Cpu, other, recorded);
            using var graph = ComputeGraph.Capture(device, () => backend.KeyValueWriteStored(input.Storage, replayed.Storage, at.Storage, heads, steps, capacity, dim, recorded));
            Check(graph.FailureReason is null, $"{device}: {graph.FailureReason}");
            graph.Replay();
            Check(backend.HostCalls == host, $"{device}: the recording took the CPU's way");
            Same(recorded, replayed, other, "recorded before its kernel was built");
        }
        finally
        {
            VulkanBackend.BuildWait = wait;
        }
    }

    private static void VulkanExpertsByAddress(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } shared)
        {
            return;
        }

        if (!shared.Addresses)
        {
            Console.WriteLine($"    {device}: no buffer device addresses here: a dispatch an expert is its only way (nothing to compare)");
            return;
        }

        const int Rows = 70, N = 48, K = 256;
        int[] cuts = [2, 2, 3, 40, 40, 40, 57, 64, 64, 66, 68];
        int experts = cuts.Length - 1;
        bool? before = VulkanBackend.AddressesOverride;
        VulkanBackend apart;
        VulkanBackend.AddressesOverride = false;
        try
        {
            apart = VulkanBackend.CreateSeparate(device.Ordinal, preferMapped: true);
        }
        finally
        {
            VulkanBackend.AddressesOverride = before;
        }

        int wait = VulkanBackend.BuildWait;
        VulkanBackend.BuildWait = -1;
        try
        {
            Check(!apart.Addresses, $"{device}: a backend made with addresses off has none");
            ElementType?[] types = [null, .. StoredKernelTypes(device)];
            foreach (var type in types)
            {
                int k = type is null ? K : WholeBlocks(type, K);
                bool scaled = type is { BlockSize: 1 };
                var layout = scaled ? new StoredScales(1, 32, (k + 31) / 32) : default;
                (string What, float[] Values)[] Run(VulkanBackend backend)
                {
                    var random = new Random(191);
                    var owned = new List<Storage>();
                    Storage On(float[] values)
                    {
                        owned.Add(FloatsOn(backend, values));
                        return owned[^1];
                    }

                    try
                    {
                        long host = backend.HostCalls;
                        Storage x = On(RandomFloats(random, Rows * k)), offsets = StoredOn(backend, ElementType.Int32, MemoryMarshal.AsBytes(cuts.AsSpan()).ToArray(), cuts.Length);
                        owned.Add(offsets);
                        var biases = Enumerable.Range(0, experts).Select(e => e % 3 == 1 ? null : On(RandomFloats(random, N))).ToArray();
                        var results = new List<(string, float[])>();
                        if (type is null)
                        {
                            Storage[] gates = [.. Enumerable.Range(0, experts).Select(_ => On(RandomFloats(random, k * N)))], ups = [.. Enumerable.Range(0, experts).Select(_ => On(RandomFloats(random, k * N)))];
                            var y = On(new float[Rows * N]);
                            backend.ExpertMatMul(x, offsets, [.. gates.Select((w, e) => (w, biases[e]))], y, Rows, k, N);
                            results.Add(("float32 products", Read(backend, y, Rows * N)));
                            for (int activation = 0; activation < 4; activation++)
                            {
                                backend.ExpertGatedPair(x, offsets, [.. gates.Select((w, e) => (w, biases[e], ups[e], biases[^(e + 1)]))], y, Rows, k, N, activation);
                                results.Add(($"gated pairs, activation {activation}", Read(backend, y, Rows * N)));
                            }
                        }
                        else
                        {
                            foreach (bool zeros in scaled ? new[] { false, true } : [false])
                            {
                                var weights = Enumerable.Range(0, experts).Select(_ => StoredOn(backend, type, RandomBlocks(type, N * k, random).Bytes, N * k)).ToArray();
                                owned.AddRange(weights);
                                Storage? Parts(bool any) => any ? On(RandomFloats(random, N * ((k + 31) / 32))) : null;
                                var y = On(new float[Rows * N]);
                                backend.ExpertStoredMatMul(x, offsets, [.. weights.Select((w, e) => (w, Parts(scaled), Parts(zeros), biases[e]))], y, Rows, k, N, layout);
                                results.Add(($"{type.Name} products{(zeros ? ", zero points" : "")}", Read(backend, y, Rows * N)));
                            }
                        }

                        Check(backend.HostCalls == host, $"{device}, {type?.Name ?? "float32"}: experts took the host fallback");
                        return [.. results];
                    }
                    finally
                    {
                        owned.ForEach(s => s.Release());
                    }
                }

                foreach (var ((what, values), (_, expected)) in Run(shared).Zip(Run(apart)))
                {
                    int bad = Enumerable.Range(0, values.Length).FirstOrDefault(i => BitConverter.SingleToInt32Bits(values[i]) != BitConverter.SingleToInt32Bits(expected[i]), -1);
                    Check(bad < 0, $"{device}, {what}: output {bad} is {values[Math.Max(bad, 0)]:R} by address, {expected[Math.Max(bad, 0)]:R} with a dispatch an expert");
                    Check(expected.Any(v => v != 0f), $"{device}, {what}: nothing was written");
                }
            }
        }
        finally
        {
            VulkanBackend.BuildWait = wait;
            apart.Shutdown();
        }
    }

    private static Storage StoredOn(Backend backend, ElementType type, byte[] bytes, int values)
    {
        var storage = backend.Allocate(type, values, zeroed: false);
        var words = new byte[(bytes.Length + 3) / 4 * 4];
        bytes.CopyTo(words, 0);
        backend.Upload(MemoryMarshal.Cast<byte, float>(words), storage);
        return storage;
    }

    private static Storage FloatsOn(Backend backend, float[] values)
    {
        var storage = backend.Allocate(values.Length, zeroed: false);
        backend.Upload(values, storage);
        return storage;
    }

    private static float[] Read(Backend backend, Storage storage, int count)
    {
        var values = new float[count];
        backend.Download(storage, values);
        return values;
    }

    // Rows of whole blocks, at least `least` values.
    private static int WholeBlocks(ElementType type, int least) => (least + type.BlockSize - 1) / type.BlockSize * type.BlockSize;

    private static void VulkanStoredWays(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        var random = new Random(53);
        float[] Floats(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        var widths = new[] { 64, 128, 256 }.Where(w => w <= backend.Limits.MaxInvocations).ToArray();
        var ways = new List<VulkanBackend.StoredChoice?> { null, new(VulkanBackend.StoredWay.Panels, backend.Width) };
        foreach (int width in widths)
        {
            ways.AddRange(new[] { 1, 2, 4, 16, 64 }.Select(lanes => (VulkanBackend.StoredChoice?)new VulkanBackend.StoredChoice(VulkanBackend.StoredWay.Direct, width, 1, 0, lanes)));
            ways.AddRange(new[] { 2, 8 }.Select(rows => (VulkanBackend.StoredChoice?)new VulkanBackend.StoredChoice(VulkanBackend.StoredWay.Direct, width, rows, 0, 32, Inside: rows == 2)));
            ways.AddRange(new[] { 16, 64 }.Select(depth => (VulkanBackend.StoredChoice?)new VulkanBackend.StoredChoice(VulkanBackend.StoredWay.Tile, width, 1, depth)));
        }

        var types = new[] { "q4_0", "q8_0", "q4_k", "iq2_xxs", "int4" }.Select(n => ElementTypes.Get(n)).Concat(MadeUpTypes()).Concat(HardTypes().Take(1));
        long host = backend.HostCalls;
        long? panel = VulkanBackend.StoredPanelBytes;
        int? parts = VulkanBackend.StoredParts;
        VulkanBackend.StoredProduct = null;

        // A product's sums in parts: every width, few invocations an output and many, passes shorter and longer than a block, one output a time and several, a row and several.
        var sums = new List<VulkanBackend.StoredChoice?> { null };
        foreach (int width in widths)
        {
            sums.AddRange(new[] { (1, 8, 64, 4), (1, 2, 1, 1), (2, 16, 32, 8), (8, 4, 16, 2) }
                .Select(s => (VulkanBackend.StoredChoice?)new VulkanBackend.StoredChoice(VulkanBackend.StoredWay.Split, width, s.Item1, s.Item2, s.Item3, Inside: s.Item1 == 2, Columns: s.Item4)));
        }

        // A gradient's sums added in parts: every width, few parts and many, few values a time and many, a row and several.
        var split = new List<VulkanBackend.StoredChoice?> { null };
        foreach (int width in widths)
        {
            split.AddRange(new[] { (1, width, 64), (1, 2, 1), (2, 16, 8), (8, 64, 4) }
                .Select(s => (VulkanBackend.StoredChoice?)new VulkanBackend.StoredChoice(VulkanBackend.StoredWay.Split, width, s.Item1, s.Item2, s.Item3, Inside: s.Item1 == 2)));
        }

        try
        {
            foreach (var type in types)
            {
                int n = 70, k = WholeBlocks(type, 150);
                var (bytes, values) = RandomBlocks(type, n * k, random);
                Storage weight = StoredOn(backend, type, bytes, n * k), full = FloatsOn(backend, Transposed(values, n, k));
                foreach (int m in new[] { 1, 5, 40 })                      // 5: rows left over after an invocation's last whole group
                {
                    float[] xs = Floats(m * k), gs = Floats(m * n), start = Floats(m * k);
                    Storage x = FloatsOn(backend, xs), g = FloatsOn(backend, gs), y = backend.Allocate(m * n, zeroed: false), dx = FloatsOn(backend, start);
                    float[] forward = [], back = [];
                    void Floating()
                    {
                        backend.Upload(start, dx);
                        backend.MatMul(x, full, y, m, n, k, false, false, 0f);
                        backend.BatchedMatMul(g, full, dx, 1, m, k, n, false, true, 1f);
                        (forward, back) = (Read(backend, y, m * n), Read(backend, dx, m * k));
                    }

                    // The measured way gives the bits of the float32 kernel measured for the shape (a gradient's with its sums in
                    // one order: one part). A forced one runs only beside a float32 kernel that adds in order (beside the matrix
                    // units, whose order is theirs, panels do), so that is forced with it.
                    VulkanBackend.StoredParts = 1;
                    long measured;
                    int calls = 0;
                    do
                    {
                        measured = backend.Measurements;                   // both measured to the end first, over as many calls as that takes
                        Floating();
                        backend.StoredMatMul(x, weight, null, null, y, m, n, k, default);
                        backend.StoredMatMulTransposed(g, weight, null, null, dx, m, n, k, default);
                    }
                    while (backend.Measurements != measured && ++calls < 100);

                    Floating();
                    foreach (var way in ways)
                    {
                        if (way is not null && VulkanBackend.MatMulKernel is null)
                        {
                            VulkanBackend.MatMulKernel = 2;
                            Floating();
                        }

                        VulkanBackend.StoredProduct = way;
                        VulkanBackend.StoredPanelBytes = way is null ? panel : 64 << 10;       // panels of a part of the outputs
                        backend.StoredMatMul(x, weight, null, null, y, m, n, k, default);
                        Check(SameFloats(forward, Read(backend, y, m * n), out int at), $"{type} on {device}, {m} rows, {way}: output {at}");
                        backend.Upload(start, dx);
                        backend.StoredMatMulTransposed(g, weight, null, null, dx, m, n, k, default);
                        Check(SameFloats(back, Read(backend, dx, m * k), out at), $"{type} on {device}, {m} rows, {way}: transposed output {at}");
                    }

                    // In parts it adds the same terms in another order. A sum of n products and dx rounds n + 2 times at most
                    // whatever the order, so each result is within γ = (n + 2)u / (1 − (n + 2)u) times the sum of the terms'
                    // magnitudes of the exact one, and two are within twice that (u = 2^-24).
                    (VulkanBackend.StoredParts, VulkanBackend.StoredPanelBytes) = (parts, panel);
                    double[] bound = SumBounds(gs, values, start, m, n, k);
                    foreach (var way in split)
                    {
                        VulkanBackend.StoredProduct = way;
                        backend.Upload(start, dx);
                        backend.StoredMatMulTransposed(g, weight, null, null, dx, m, n, k, default);
                        float[] got = Read(backend, dx, m * k);
                        int bad = Enumerable.Range(0, got.Length).FirstOrDefault(i => !(Math.Abs((double)got[i] - back[i]) <= bound[i]), -1);
                        Check(bad < 0, $"{type} on {device}, {m} rows, {way}: transposed output {bad} is {got[Math.Max(bad, 0)]}, not {back[Math.Max(bad, 0)]} within {bound[Math.Max(bad, 0)]:G3}");
                    }

                    // The product's sums the same: k terms, none before them; few rows of x in one order whatever the choice.
                    float[]? ordered = null;
                    bound = SumBounds(xs, Transposed(values, n, k), new float[m * n], m, k, n);
                    foreach (var way in sums)
                    {
                        VulkanBackend.StoredProduct = way;
                        backend.StoredMatMul(x, weight, null, null, y, m, n, k, default);
                        float[] got = Read(backend, y, m * n);
                        int bad = Enumerable.Range(0, got.Length).FirstOrDefault(i => !(Math.Abs((double)got[i] - forward[i]) <= bound[i]), -1);
                        Check(bad < 0, $"{type} on {device}, {m} rows, {way}: output {bad} is {got[Math.Max(bad, 0)]}, not {forward[Math.Max(bad, 0)]} within {bound[Math.Max(bad, 0)]:G3}");
                        Check(m >= 16 || SameFloats(ordered ??= got, got, out bad), $"{type} on {device}, {m} rows, {way}: output {bad} is not the measured choice's");
                    }

                    (VulkanBackend.StoredProduct, VulkanBackend.MatMulKernel) = (null, null);
                    foreach (var storage in new[] { x, g, y, dx })
                    {
                        storage.Release();
                    }
                }

                weight.Release();
                full.Release();
            }
        }
        finally
        {
            (VulkanBackend.StoredProduct, VulkanBackend.MatMulKernel, VulkanBackend.StoredParts) = (null, null, parts);
            VulkanBackend.StoredPanelBytes = panel;
        }

        Check(backend.HostCalls == host, $"{device}: {backend.HostCalls - host} operations took the host fallback");
    }

    // How far two sums start + g · W, [m, k], over the same n rows of W in any two orders may be apart, by output.
    private static double[] SumBounds(float[] g, float[] w, float[] start, int m, int n, int k)
    {
        double rounds = (n + 2) * Math.Pow(2, -24), gamma = rounds / (1 - rounds);
        return [.. Enumerable.Range(0, m * k).Select(o => 2 * gamma * (Math.Abs(start[o]) + Enumerable.Range(0, n).Sum(j => Math.Abs((double)g[o / k * n + j] * w[j * k + o % k]))))];
    }

    private static void VulkanStoredWindows(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        var random = new Random(71);
        float[] Floats(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        long host = backend.HostCalls, range = backend.LimitStorageRange(null);
        try
        {
            foreach (var type in new[] { ElementTypes.Get("q8_0"), MadeUpTypes().Single(t => t.BlockSize == 3), HardTypes().First() })
            {
                const int M = 3, N = 2000;
                int k = WholeBlocks(type, 500);
                var (bytes, _) = RandomBlocks(type, N * k, random);
                Storage weight = StoredOn(backend, type, bytes, N * k), x = FloatsOn(backend, Floats(M * k)), g = FloatsOn(backend, Floats(M * N));
                Storage y = backend.Allocate(M * N, zeroed: false), dx = backend.Allocate(M * k, zeroed: false), rows = backend.Allocate(4 * k, zeroed: false);
                using var ids = Tensor.Indices([N - 1, 0, 77, 101], device);
                float[][] Run()
                {
                    backend.StoredMatMul(x, weight, null, null, y, M, N, k, default);
                    backend.Fill(dx, M * k, 0f);
                    backend.StoredMatMulTransposed(g, weight, null, null, dx, M, N, k, default);
                    backend.StoredGather(weight, null, null, ids.Storage, rows, 4, k, N, default);
                    return [Read(backend, y, M * N), Read(backend, dx, M * k), Read(backend, rows, 4 * k)];
                }

                foreach (var way in new VulkanBackend.StoredChoice?[] { new(VulkanBackend.StoredWay.Direct, backend.Width, 1, 0, 32), new(VulkanBackend.StoredWay.Tile, backend.Width, 1, 16), new(VulkanBackend.StoredWay.Panels, backend.Width) })
                {
                    VulkanBackend.StoredProduct = way;
                    backend.LimitStorageRange(range);
                    float[][] whole = Run();
                    backend.LimitStorageRange(bytes.Length / 3);            // four windows or more, whose starts fall within a word
                    float[][] windowed = Run();
                    backend.LimitStorageRange(range);
                    foreach (int o in new[] { 0, 2 })
                    {
                        Check(SameFloats(whole[o], windowed[o], out int at), $"{type} on {device}, {way}: output {o} differs at {at} in windows");
                    }

                    // The transposed product adds each window's sums to dx in turn: the same terms, rounded in another order.
                    float most = whole[1].Max(MathF.Abs);
                    Check(whole[1].Zip(windowed[1]).All(p => MathF.Abs(p.First - p.Second) <= 1e-5f * most), $"{type} on {device}, {way}: transposed product in windows");
                }

                foreach (var storage in new[] { weight, x, g, y, dx, rows })
                {
                    storage.Release();
                }
            }
        }
        finally
        {
            VulkanBackend.StoredProduct = null;
            backend.LimitStorageRange(range);
        }

        Check(backend.HostCalls == host, $"{device}: {backend.HostCalls - host} operations took the host fallback");
    }

    private static void VulkanStoredValues(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        var random = new Random(59);
        var cpu = CpuBackend.Instance;
        long host = backend.HostCalls;
        int? inline = VulkanBackend.StoredTableEntries;
        ElementType[] scaled = [ElementType.Int8, ElementType.Int4, ElementType.Float8E4M3, ElementType.Float8E5M2];
        try
        {
            foreach (var type in ElementTypes.All.Where(t => t.Decoder is not null).Concat(MadeUpTypes()).Concat(HardTypes()))
            {
                int n = 9, k = WholeBlocks(type, 64);
                var (bytes, _) = RandomBlocks(type, n * k, random);
                var forms = new List<(StoredScales Layout, float[]? Scales, float[]? Zeros)> { (default, null, null) };
                if (scaled.Contains(type))
                {
                    // Scales from 2^-150 to 2^-120: products that are subnormal, tied or lost.
                    float[] Scales(int count) => Enumerable.Range(0, count).Select(_ => MathF.ScaleB(1 + random.NextSingle(), random.Next(-150, -120))).ToArray();
                    forms.Add((new StoredScales(n, k, 1), Scales(1), null));
                    forms.Add((new StoredScales(1, k, 1), Scales(n), Enumerable.Range(0, n).Select(_ => (float)random.Next(-5, 5)).ToArray()));
                    forms.Add((new StoredScales(3, k / 4, 4), Scales(12), null));
                }

                foreach (var (entries, lanes) in new (int?, int)[] { (null, 1), (null, 4), (64, 16), (256, 64) })
                {
                    (VulkanBackend.StoredTableEntries, VulkanBackend.StoredLanes) = (entries ?? inline, lanes);
                    foreach (var (layout, scales, zeros) in forms)
                    {
                        int[] picks = [8, 0, 3, 3, 5];
                        (float[], float[]) Run(Backend on)
                        {
                            var weight = StoredOn(on, type, bytes, n * k);
                            Storage? s = scales is null ? null : FloatsOn(on, scales), z = zeros is null ? null : FloatsOn(on, zeros);
                            Storage w = on.Allocate(n * k, zeroed: false), y = on.Allocate(picks.Length * k, zeroed: false);
                            using var ids = Tensor.Indices(picks, on == cpu ? Device.Cpu : device);
                            on.ExpandStored(weight, s, z, w, n, k, layout);
                            on.StoredGather(weight, s, z, ids.Storage, y, picks.Length, k, n, layout);
                            var results = (Read(on, w, n * k), Read(on, y, picks.Length * k));
                            foreach (var storage in new[] { weight, s, z, w, y })
                            {
                                storage?.Release();
                            }

                            return results;
                        }

                        var (expected, given) = (Run(cpu), Run(backend));
                        Check(SameFloats(expected.Item1, given.Item1, out int at), $"{type} on {device}, {layout}, tables {entries}, {lanes} values at a time: expanded value {at} is {given.Item1[Math.Min(at, n * k - 1)]:g9}, not {expected.Item1[Math.Min(at, n * k - 1)]:g9}");
                        Check(SameFloats(expected.Item2, given.Item2, out at), $"{type} on {device}, {layout}, tables {entries}, {lanes} values at a time: gathered value {at}");
                    }
                }
            }
        }
        finally
        {
            (VulkanBackend.StoredTableEntries, VulkanBackend.StoredLanes) = (inline, null);
        }

        Check(backend.HostCalls == host, $"{device}: {backend.HostCalls - host} operations took the host fallback");
    }

    private static void VulkanStoredAttention(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        var random = new Random(61);
        float[] Floats(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        const int Heads = 3, Capacity = 70, Steps = 50;
        long host = backend.HostCalls;
        try
        {
            var half = new ElementType
            {
                Name = "made_up_half", Summary = "a float16 described both ways", BlockBits = 16, IsFloat = true, IsSigned = true,
                Decoder = BlockProgram.Create(1, 2, (b, i) => b.Half(0)),
                Encoder = BlockProgram.CreateEncoder(1, 2, b => [b.Value(0).ToHalf()]),
            };
            foreach (var type in new[] { TinyScaled(), half })
            {
                foreach (int dim in new[] { 16, 20 })
                {
                    int words = type.RowWords(dim), rows = Heads * Capacity;
                    Storage keys = backend.Allocate(rows * words, zeroed: true), values = backend.Allocate(rows * words, zeroed: true);
                    Storage fk = backend.Allocate(rows * dim, zeroed: false), fv = backend.Allocate(rows * dim, zeroed: false);
                    Storage start = FloatsOn(backend, [0f]);
                    foreach (var (cache, floats) in new[] { (keys, fk), (values, fv) })
                    {
                        var source = FloatsOn(backend, Floats(Heads * Steps * dim));
                        backend.KeyValueWriteStored(source, cache, start, Heads, Steps, Capacity, dim, type);
                        backend.KeyValueExpandStored(cache, floats, rows, dim, type);
                        source.Release();
                    }

                    foreach (var variant in new[] { default, new AttentionVariant(9, 0f), new AttentionVariant(0, 2.5f), new AttentionVariant(9, 2.5f) })
                    {
                        // The queries' own positions are the cache's last ones: a prompt of Steps rows, all of it cached.
                        var q = FloatsOn(backend, Floats(Heads * Steps * dim));
                        Storage a = backend.Allocate(Heads * Steps * dim, zeroed: false), b = backend.Allocate(Heads * Steps * dim, zeroed: false);
                        VulkanBackend.TiledAttentionKernel = null;
                        backend.AttentionDecode(q, fk, fv, start, a, Heads, Steps, Steps, Capacity, dim, 0.25f, variant);
                        float[] expected = Read(backend, a, Heads * Steps * dim);
                        foreach (var (tiled, lanes) in new (bool?, int?)[] { (null, null), (true, null), (false, null), (true, 1), (false, 1), (true, 64), (false, 64) })
                        {
                            (VulkanBackend.TiledAttentionKernel, VulkanBackend.StoredLanes) = (tiled, lanes);
                            backend.AttentionStored(q, keys, values, start, b, Heads, Steps, Steps, Capacity, dim, 0.25f, true, type, variant);
                            float[] given = Read(backend, b, Heads * Steps * dim);
                            int bad = Enumerable.Range(0, given.Length).FirstOrDefault(i => !(MathF.Abs(given[i] - expected[i]) <= 2e-5f), -1);
                            Check(bad < 0, $"{type} on {device}, dim {dim}, {variant}, tiled {tiled}, {lanes} values at a time: value {bad} is {given[Math.Max(bad, 0)]}, not {expected[Math.Max(bad, 0)]}");
                        }

                        foreach (var storage in new[] { q, a, b })
                        {
                            storage.Release();
                        }
                    }

                    foreach (var storage in new[] { keys, values, fk, fv, start })
                    {
                        storage.Release();
                    }
                }
            }
        }
        finally
        {
            (VulkanBackend.TiledAttentionKernel, VulkanBackend.StoredLanes) = (null, null);
        }

        Check(backend.HostCalls == host, $"{device}: {backend.HostCalls - host} operations took the host fallback");
    }

    // Every kernel the measuring may choose, not only the one it does here: a driver's compiler may break one width alone.
    private static void VulkanStoredAttentionWidths(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } own)
        {
            return;
        }

        const int Heads = 2, Steps = 12, Capacity = 32, Dim = 16;
        var random = new Random(83);
        float[] rows = [.. Enumerable.Range(0, Heads * Steps * Dim).Select(_ => random.NextSingle() * 2 - 1)];
        var type = SmallTables();
        int? inline = VulkanBackend.StoredTableEntries, splits = VulkanBackend.AttentionSplits, savedWidth = DeviceLimits.WidthOverride;
        try
        {
            for (int width = VulkanKernels.MinWidth; width <= Math.Min(VulkanKernels.MaxWidth, own.Limits.MaxInvocations); width *= 2)
            {
                // Twice: a driver may compile a kernel otherwise when it finds it in its own cache.
                for (int round = 0; round < 2; round++)
                {
                    DeviceLimits.WidthOverride = width;
                    var backend = VulkanBackend.CreateSeparate(device.Ordinal, preferMapped: false);
                    try
                    {
                        if (backend.Width != width || !backend.Capabilities.StoresDecodedFormats)
                        {
                            continue;
                        }

                        Storage source = FloatsOn(backend, rows), start = FloatsOn(backend, [0f]), y = backend.Allocate(rows.Length, zeroed: true);
                        Storage cache = backend.Allocate(Heads * Capacity * type.RowWords(Dim), zeroed: true), wide = backend.Allocate(Heads * Capacity * Dim, zeroed: true);
                        backend.KeyValueWriteStored(source, cache, start, Heads, Steps, Capacity, Dim, type);
                        backend.KeyValueExpandStored(cache, wide, Heads * Capacity, Dim, type);
                        foreach (int split in new[] { 1, 2 })
                        {
                            VulkanBackend.AttentionSplits = split;
                            backend.AttentionDecode(source, wide, wide, start, y, Heads, Steps, Steps, Capacity, Dim, 0.25f);
                            float[] expected = Read(backend, y, rows.Length);
                            foreach (var (entries, lanes) in new[] { (0, 1), (0, 4), (0, 8), (256, 1), (256, 8) })
                            {
                                (VulkanBackend.StoredTableEntries, VulkanBackend.StoredLanes) = (entries, lanes);
                                backend.AttentionStored(source, cache, cache, start, y, Heads, Steps, Steps, Capacity, Dim, 0.25f, false, type);
                                float[] given = Read(backend, y, rows.Length);
                                int bad = Enumerable.Range(0, given.Length).FirstOrDefault(i => !(MathF.Abs(given[i] - expected[i]) <= 2e-5f), -1);
                                Check(bad < 0, $"{device}, width {width}, {split} splits, tables {(entries == 0 ? "bound" : "inside")}, {lanes} values at a time: value {bad} is {given[Math.Max(bad, 0)]}, not {expected[Math.Max(bad, 0)]}");
                            }
                        }
                    }
                    finally
                    {
                        backend.Shutdown();
                    }
                }
            }
        }
        finally
        {
            (VulkanBackend.StoredTableEntries, VulkanBackend.StoredLanes, VulkanBackend.AttentionSplits, DeviceLimits.WidthOverride) = (inline, null, splits, savedWidth);
        }
    }

    // 4-bit codes, 8 in 4 bytes, times a float32: a value's level and an encoded code's place are both read from small tables.
    private static ElementType SmallTables()
    {
        int[] places = [3, 14, 7, 0, 9, 12, 5, 10, 1, 15, 6, 11, 2, 8, 13, 4];
        var place = new BlockTable(places);
        var level = new BlockTable(Enumerable.Range(0, 16).Select(p => Array.IndexOf(places, p) - 7.5f).ToArray());
        return new()
        {
            Name = "made_up_small_tables", Summary = "8 codes of 4 bits into 16 levels, and a float32 scale", BlockSize = 8, BlockBits = 64, IsFloat = true, IsSigned = true,
            Decoder = BlockProgram.Create(8, 8, (b, i) => b.Single(0) * b.Table(level, (b.Byte((i >> 1) + 4) >> ((i & 1) << 2)) & 15)),
            Encoder = BlockProgram.CreateEncoder(8, 8, b =>
            {
                var most = b.Value(0).Abs();
                for (int i = 1; i < 8; i++)
                {
                    most = b.Max(most, b.Value(i).Abs());
                }

                var scale = most * 0.125f;
                var inverse = b.Select(b.Float(0f) < scale, b.Float(1f) / scale, b.Float(0f));
                var codes = b.Int(0);
                for (int i = 0; i < 8; i++)
                {
                    codes |= b.Table(place, b.Min(b.Max((b.Value(i) * inverse + 7.5f).Round(), b.Int(0)), b.Int(15))) << (4 * i);
                }

                return [scale.AsInt(), codes];
            }),
        };
    }

    private static void VulkanStoredTables(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        const int M = 3, N = 40, K = 64, Rows = 9, Heads = 2, Steps = 12, Capacity = 32, Dim = 16;
        var random = new Random(83);
        float[] Floats(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        var type = SmallTables();
        long host = backend.HostCalls;
        int? inline = VulkanBackend.StoredTableEntries, parts = VulkanBackend.StoredParts;
        var owned = new List<Storage>();
        Storage On(float[] values)
        {
            owned.Add(FloatsOn(backend, values));
            return owned[^1];
        }

        try
        {
            Storage[] weights = [.. Enumerable.Range(0, 3).Select(_ => StoredOn(backend, type, RandomBlocks(type, N * K, random).Bytes, N * K))];
            owned.AddRange(weights);
            float[] pull = Floats(M * N);
            Storage x = On(Floats(Rows * K)), g = On(pull), source = On(Floats(Heads * Steps * Dim)), start = On([0f]);
            using Tensor ids = Tensor.Indices([N - 1, 0, 7, 7], device), offsets = Tensor.Indices([0, 4, 4, Rows], device);
            int words = type.RowWords(Dim);
            (string What, float[] Values)[] Run()
            {
                Storage Out(int count) => On(new float[count]);
                Storage y = Out(M * N), dx = Out(M * K), split = Out(M * K), found = Out(4 * K), w = Out(N * K), experts = Out(Rows * N), cache = Out(Heads * Capacity * words), wide = Out(Heads * Capacity * Dim);
                Storage tiled = Out(Heads * Steps * Dim), decoded = Out(Heads * Steps * Dim);
                backend.StoredMatMul(x, weights[0], null, null, y, M, N, K, default);
                VulkanBackend.StoredParts = 1;
                backend.StoredMatMulTransposed(g, weights[0], null, null, dx, M, N, K, default);
                VulkanBackend.StoredParts = parts;
                backend.StoredMatMulTransposed(g, weights[0], null, null, split, M, N, K, default);
                backend.StoredGather(weights[0], null, null, ids.Storage, found, 4, K, N, default);
                backend.ExpandStored(weights[0], null, null, w, N, K, default);
                backend.ExpertStoredMatMul(x, offsets.Storage, [.. weights.Select(e => (e, (Storage?)null, (Storage?)null, (Storage?)null))], experts, Rows, K, N, default);
                backend.KeyValueWriteStored(source, cache, start, Heads, Steps, Capacity, Dim, type);
                backend.KeyValueExpandStored(cache, wide, Heads * Capacity, Dim, type);
                VulkanBackend.TiledAttentionKernel = true;
                backend.AttentionStored(source, cache, cache, start, tiled, Heads, Steps, Steps, Capacity, Dim, 0.25f, true, type);
                VulkanBackend.TiledAttentionKernel = false;
                backend.AttentionStored(source, cache, cache, start, decoded, Heads, Steps, Steps, Capacity, Dim, 0.25f, false, type);
                return
                [
                    ("the product", Read(backend, y, M * N)), ("the gradient", Read(backend, dx, M * K)), ("the gradient in parts", Read(backend, split, M * K)), ("the lookup", Read(backend, found, 4 * K)), ("the expansion", Read(backend, w, N * K)),
                    ("the experts", Read(backend, experts, Rows * N)), ("the cache", Read(backend, cache, Heads * Capacity * words)), ("the cache's values", Read(backend, wide, Heads * Capacity * Dim)),
                    ("tiled attention", Read(backend, tiled, Heads * Steps * Dim)), ("decoding attention", Read(backend, decoded, Heads * Steps * Dim)),
                ];
            }

            VulkanBackend.StoredTableEntries = 0;
            var bound = Run();
            Check(bound.All(r => r.Values.Any(v => v != 0f)), $"{device}: an operation wrote nothing");
            double[] apart = SumBounds(pull, Transposed(bound.Single(r => r.What == "the expansion").Values, K, N), new float[M * K], M, N, K);
            foreach (var (entries, lanes) in new (int?, int?)[] { (256, 2), (0, 8), (256, 64), (256, null), (0, null), (null, null) })
            {
                (VulkanBackend.StoredTableEntries, VulkanBackend.StoredLanes) = (entries, lanes);
                foreach (var ((what, values), (_, expected)) in Run().Zip(bound))
                {
                    // Attention's sums and a gradient's are split as each kernel measured fastest; every other operation has one order.
                    double Apart(int i) => what.EndsWith("attention", StringComparison.Ordinal) ? 2e-5 : what.EndsWith("parts", StringComparison.Ordinal) ? apart[i] : 0;
                    int bad = Enumerable.Range(0, values.Length).FirstOrDefault(i => BitConverter.SingleToInt32Bits(values[i]) != BitConverter.SingleToInt32Bits(expected[i])
                        && !(Apart(i) > 0 && Math.Abs((double)values[i] - expected[i]) <= Apart(i)), -1);
                    Check(bad < 0, $"{device}: {what} with the tables {(entries switch { null => "where measured faster", 0 => "bound", _ => "inside the kernel" })}, {lanes?.ToString(CultureInfo.InvariantCulture) ?? "the measured number of"} values at a time, gives {values[Math.Max(bad, 0)]} at {bad}, bound tables {expected[Math.Max(bad, 0)]} (within {Apart(Math.Max(bad, 0)):G3})");
                }
            }

            long measured;
            int passes = 0;
            do
            {
                measured = backend.Measurements;                           // what one call leaves open, the next ones finish
                _ = Run();
            }
            while (backend.Measurements != measured && ++passes < 50);

            _ = Run();
            Check(backend.Measurements == measured, $"{device}: {backend.Measurements - measured} choices were measured again");
        }
        finally
        {
            (VulkanBackend.StoredTableEntries, VulkanBackend.StoredLanes, VulkanBackend.StoredParts) = (inline, null, parts);
            VulkanBackend.TiledAttentionKernel = null;
            foreach (var storage in owned)
            {
                storage.Release();
            }
        }

        Check(backend.HostCalls == host, $"{device}: {backend.HostCalls - host} operations took the host fallback");
    }

    private static void VulkanStoredOwnKernel(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        const int N = 8, K = 64;
        var random = new Random(73);
        ElementType mine = ElementTypes.Get("q4_0"), other = ElementTypes.Get("q8_0");
        var x = FloatsOn(backend, [.. Enumerable.Range(0, K).Select(_ => random.NextSingle())]);
        var y = backend.Allocate(N, zeroed: false);
        Storage[] weights = [.. new[] { mine, other }.Select(t => StoredOn(backend, t, RandomBlocks(t, N * K, random).Bytes, N * K))];
        float[] Product(Storage weight)
        {
            backend.StoredMatMul(x, weight, null, null, y, 1, N, K, default);
            return Read(backend, y, N);
        }

        float[][] generated = [.. weights.Select(Product)];
        using (Kernels.RegisterFor(Ops.StoredMatMul, backend.Kind, [mine], (b, _, _, _, _, output, m, n, _, _) => b.Fill(output, m * n, 7f)))
        {
            Check(Product(weights[0]).All(v => v == 7f), $"{device}: the app's kernel for {mine} did not run");
            Check(SameFloats(generated[1], Product(weights[1]), out _), $"{device}: the app's kernel for {mine} ran for {other}");
        }

        Check(SameFloats(generated[0], Product(weights[0]), out _), $"{device}: {mine} after the app's kernel was removed");
        foreach (var storage in weights.Concat([x, y]))
        {
            storage.Release();
        }
    }

    // A cache in the blocks of a type described both ways, as an app would add it: attended by the kernels made from the
    // type's description, or (`expanded`) by the base's float32 products over the whole cache expanded.
    private sealed class DescribedLayout(ElementType type, bool expanded) : KeyValueLayout, IRecordableLayout
    {
        public override string Name => type.Name + (expanded ? "-expanded" : "");

        public override int RowWidth(int headDim) => type.RowWords(headDim);

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            foreach (var (from, to) in new[] { (keys, cache.Keys), (values, cache.Values) })
            {
                from.Backend.KeyValueWriteStored(from.Storage, to.Storage, position.Storage, from.Shape[0], from.Shape[1], to.Shape[1], cache.HeadDim, type);
            }
        }

        public override Tensor Expand(KeyValueCache cache, bool keys)
        {
            var rows = keys ? cache.Keys : cache.Values;
            var wide = Tensor.Empty([rows.Shape[0], rows.Shape[1], cache.HeadDim], rows.Device);
            rows.Backend.KeyValueExpandStored(rows.Storage, wide.Storage, rows.Shape[0] * rows.Shape[1], cache.HeadDim, type);
            return wide;
        }

        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels)
        {
            if (expanded)
            {
                return base.Attend(q, cache, context, steps, scale, decoderKernels);
            }

            var y = Tensor.Empty(q.Shape, q.Device);
            q.Backend.AttentionStored(q.Storage, cache.Keys.Storage, cache.Values.Storage, context.PositionOf(cache).Storage, y.Storage, q.Shape[0], q.Shape[1], steps, cache.Keys.Shape[1],
                cache.HeadDim, scale, tiled: steps >= 8, type);
            return y;
        }
    }

    private static void VulkanStoredModel(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend)
        {
            return;
        }

        string cache = Path.Combine(Path.GetTempPath(), "ns-stored-model-" + Guid.NewGuid().ToString("N"));
        try
        {
            string folder = GgufModel.Prepare(TestData("gguf/tiny-qwen3-q8.gguf"), cache);
            using var kept = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, KeepPacked = true });
            using var expanded = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, KeepPacked = false });
            Check(kept.KeptWeights is { Kept: > 0, Expanded: 0 } && expanded.KeptWeights is { Kept: 0 }, $"{device}: {kept.KeptWeights}; {expanded.KeptWeights}");
            const string Prompt = "the answer is in the thin rain, and then another answer";
            int[] ids = [.. kept.Tokenizer!.Encode(Prompt)];
            TrainingSequence[] probe = [new TrainingSequence(ids, [.. ids.Select(_ => true)])];
            float lossKept = FineTuner.Evaluate(kept, probe), lossExpanded = FineTuner.Evaluate(expanded, probe);
            Check(MathF.Abs(lossKept - lossExpanded) <= 1e-5f * MathF.Abs(lossExpanded), $"{device}: loss {lossKept:g9} with the weights as stored, {lossExpanded:g9} expanded");

            // Drawn from the whole distribution with one seed, so a difference shows in the log-probabilities (this untrained
            // model's text is mostly undecodable) and soon in the ids. In float32: the model's own precision (bfloat16) is for
            // the products of matrices, which the expanded cache is attended with and the attention kernels are not.
            using var exact = MixedPrecision.Use(MatMulPrecision.Float32);
            var options = new GenerationOptions { TopK = 0, TopP = 1f, Temperature = 1f, RepeatPenalty = 1f, NumPredict = 24, NumCtx = 96, Seed = 1, ReturnLogProbabilities = true };
            (int[] Ids, float[] Logs, long Host) Reply(PretrainedModel model, IKeyValueLayout? layout)
            {
                long before = backend.HostCalls;
                var tokens = new TextGenerator(model.Network, model.Tokenizer!, 96) { KeepCache = false, CacheLayout = layout }.Stream(Prompt, options).Last().Tokens!;
                return (tokens.Reply, tokens.LogProbabilities!, backend.HostCalls - before);
            }

            // How far the log-probabilities of two replies are apart, infinitely when an id differs. Not their bits: each
            // operation's are held by the tests above, but the kernels measured fastest differ from one shape to another and
            // add in their own orders, so two float32 runs of this model are a unit in the last place apart too (5e-7; the
            // expanded cache's products 1.5e-6). A coarser cache soon draws other ids.
            static float Apart((int[] Ids, float[] Logs, long) a, (int[] Ids, float[] Logs, long) b) =>
                a.Ids.SequenceEqual(b.Ids) ? a.Logs.Zip(b.Logs, (x, y) => MathF.Abs(x - y)).Max() : float.PositiveInfinity;
            const float Rounding = 2e-5f;
            var plain = Reply(expanded, null);
            var stored = Reply(kept, null);
            Check(plain.Ids.Distinct().Count() > 8, $"{device}: ids [{string.Join(", ", plain.Ids)}] tell runs apart");
            Check(Apart(stored, plain) <= Rounding, $"{device}: ids [{string.Join(", ", stored.Ids)}] with the weights as stored, [{string.Join(", ", plain.Ids)}] expanded, log p {Apart(stored, plain):g3} apart");
            Check(stored.Host <= plain.Host, $"{device}: {stored.Host} operations on the host with the weights as stored, {plain.Host} expanded");
            var whole = new ElementType
            {
                Name = "made_up_whole", Summary = "a float32 described both ways", BlockBits = 32, IsFloat = true, IsSigned = true,
                Decoder = BlockProgram.Create(1, 4, (b, i) => b.Single(0)),
                Encoder = BlockProgram.CreateEncoder(1, 4, b => [b.Value(0).AsInt()]),
            };
            foreach (var type in new[] { whole, SmallTables(), TinyScaled() })
            {
                var (kernels, products) = (Reply(kept, new DescribedLayout(type, expanded: false)), Reply(kept, new DescribedLayout(type, expanded: true)));
                Check(Apart(kernels, products) <= Rounding,
                    $"{device}: ids [{string.Join(", ", kernels.Ids)}] over a cache of {type}, [{string.Join(", ", products.Ids)}] over it expanded, log p {Apart(kernels, products):g3} apart");
                Check(kernels.Host <= plain.Host, $"{device}: {kernels.Host} operations on the host over a cache of {type}, {plain.Host} over a float32 one");
                float apart = Apart(kernels, plain);
                Check(type == whole ? apart <= Rounding : apart > 1e-3f, $"{device}: a cache of {type} gives a reply {apart:g3} apart from the float32 cache's");
            }
        }
        finally
        {
            if (Directory.Exists(cache))
            {
                Directory.Delete(cache, true);
            }
        }
    }

    private static void VulkanStoredGraph(Device device)
    {
        if (device.Backend is not VulkanBackend { Capabilities.StoresDecodedFormats: true } backend || !backend.SupportsGraphs)
        {
            return;
        }

        var random = new Random(67);
        float[] Floats(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        var capture = (IGraphCaptureBackend)backend;
        long host = backend.HostCalls;
        int? parts = VulkanBackend.StoredParts;
        const int M = 3, N = 24, Heads = 2, Capacity = 12, Dim = 16;
        foreach (var type in new[] { ElementTypes.Get("iq2_xxs"), HardTypes().First() })
        {
            var cached = TinyScaled();
            int k = WholeBlocks(type, 64), words = cached.RowWords(Dim);
            var (bytes, values) = RandomBlocks(type, N * k, random);
            Storage weight = StoredOn(backend, type, bytes, N * k), full = FloatsOn(backend, Transposed(values, N, k));
            Storage x = FloatsOn(backend, Floats(M * k)), source = FloatsOn(backend, Floats(Heads * Dim)), position = FloatsOn(backend, [0f]);
            Storage[] outputs = [backend.Allocate(M * N, zeroed: false), backend.Allocate(M * k, zeroed: true), backend.Allocate(2 * k, zeroed: false), backend.Allocate(Heads * Dim, zeroed: false),
                backend.Allocate(M * N, zeroed: false), backend.Allocate(M * k, zeroed: true), backend.Allocate(M * k, zeroed: true), backend.Allocate(M * N, zeroed: false)];
            var cache = backend.Allocate(Heads * Capacity * words, zeroed: true);
            using var ids = Tensor.Indices([N - 1, 2], device);
            void Step()
            {
                // Scratch the recording frees before the first use of a kernel's tables: a table must not be carved from it.
                var scratch = backend.Allocate(8192, zeroed: true);
                backend.Affine(scratch, scratch, 8192, 1f, 1f);
                scratch.Release();
                VulkanBackend.StoredParts = 1;                             // both in the float32 product's order, then as they are by default
                backend.StoredMatMul(x, weight, null, null, outputs[0], M, N, k, default);
                backend.StoredMatMulTransposed(outputs[0], weight, null, null, outputs[1], M, N, k, default);
                VulkanBackend.StoredParts = parts;
                backend.StoredMatMul(x, weight, null, null, outputs[7], M, N, k, default);
                backend.StoredMatMulTransposed(outputs[0], weight, null, null, outputs[6], M, N, k, default);
                backend.StoredGather(weight, null, null, ids.Storage, outputs[2], 2, k, N, default);
                backend.KeyValueWriteStored(source, cache, position, Heads, 1, Capacity, Dim, cached);
                backend.AttentionStored(source, cache, cache, position, outputs[3], Heads, 1, 1, Capacity, Dim, 0.25f, false, cached);
                backend.MatMul(x, full, outputs[4], M, N, k, false, false, 0f);
                backend.BatchedMatMul(outputs[4], full, outputs[5], 1, M, k, N, false, true, 1f);
            }

            IntPtr graph, handle;
            List<Storage> owned;
            capture.BeginCapture();
            try
            {
                Step();
                (graph, handle, owned) = capture.EndCapture();
            }
            catch
            {
                capture.AbortCapture().ForEach(s => s.Release());
                throw;
            }

            for (int round = 0; round < 3; round++)
            {
                backend.Upload(Floats(M * k), x);
                backend.Upload(Floats(Heads * Dim), source);
                backend.Upload([(float)round], position);
                var results = new float[2][][];
                for (int run = 0; run < 2; run++)
                {
                    backend.Fill(outputs[1], M * k, 0f);
                    backend.Fill(outputs[5], M * k, 0f);
                    backend.Fill(outputs[6], M * k, 0f);
                    if (run == 0)
                    {
                        capture.ReplayGraph(graph);
                    }
                    else
                    {
                        Step();
                    }

                    results[run] = [.. outputs.Select(o => Read(backend, o, o.Length))];
                }

                // A product's bits are the float32 product's of the same run. (A recording measures nothing, so a shape it is
                // the first to see takes the formula's kernel, whose sums a direct run's measured one may round otherwise.)
                for (int run = 0; run < 2; run++)
                {
                    string how = run == 0 ? "replayed" : "directly";
                    Check(SameFloats(results[run][4], results[run][0], out int at), $"{type} on {device}, round {round}, {how}: output {at}");
                    Check(SameFloats(results[run][5], results[run][1], out at), $"{type} on {device}, round {round}, {how}: transposed output {at}");
                }

                Check(SameFloats(results[1][7], results[0][7], out int apart), $"{type} on {device}, round {round}: a product in parts, whose order is one, differs replayed at {apart}");
                foreach (int o in new[] { 0, 1, 2, 3, 6, 7 })
                {
                    float[] replayed = results[0][o], direct = results[1][o];
                    float most = direct.Max(MathF.Abs);
                    int bad = Enumerable.Range(0, direct.Length).FirstOrDefault(i => !(MathF.Abs(direct[i] - replayed[i]) <= 1e-5f * most), -1);
                    Check(bad < 0, $"{type} on {device}, round {round}: output {o} differs at {bad}: {replayed[Math.Max(bad, 0)]}, directly {direct[Math.Max(bad, 0)]}");
                }
            }

            backend.Synchronize();
            capture.DestroyGraph(graph, handle);
            owned.ForEach(s => s.Release());
            foreach (var storage in outputs.Concat([weight, full, x, source, position, cache]))
            {
                storage.Release();
            }
        }

        Check(backend.HostCalls == host, $"{device}: {backend.HostCalls - host} operations took the host fallback");
    }
}
