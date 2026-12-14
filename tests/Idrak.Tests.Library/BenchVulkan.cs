// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using Idrak;
using Idrak.Datasets.Abstractions;
using Idrak.Generation;
using Idrak.Gpu.Vulkan;
using Idrak.Layers;
using Idrak.Models.Abstractions;

// dotnet run -c Release --project tests/Idrak.Tests -- --bench-vulkan [dispatch|copies|matmul|attention|sampling|window|decoder …]

// Every Vulkan device found (listed or not, so software drivers too), or the ones IDRAK_DEVICES names (vulkan:0, …):
// dispatch overhead, copies, element-wise bandwidth, matrix products, decoding attention and whole decoders generating
// text (all of them, or the sections named).
internal abstract partial class Tests
{
    internal static int BenchVulkan(string[] sections)
    {
        List<Device> devices = Environment.GetEnvironmentVariable("IDRAK_DEVICES") is { Length: > 0 } chosen
            ? [.. chosen.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(name => DeviceNamed(name, Idrak.Gpu.BuiltInDevices.All.Kinds)).Where(d => d.Type == DeviceType.Vulkan)]
            : [.. Idrak.Gpu.Vulkan.VulkanDevices.Kind.Devices];
        if (devices.Count == 0)
        {
            Console.WriteLine($"no Vulkan device ({(VulkanBackend.DeviceCount == 0 ? VulkanBackend.UnavailableReason : "IDRAK_DEVICES names none")})");
            return 1;
        }

        foreach (var device in devices)
        {
            BenchVulkanDevice(device, sections.Length == 0 ? null : [.. sections]);
        }

        return 0;
    }

    // An empty kernel (one binding it never touches): what a dispatch costs with no work in it.
    internal static readonly Lazy<VulkanKernel> EmptyKernel = new(() =>
    {
        var k = new KernelBuilder("empty", 64);
        k.Buffer("unused");
        var built = k.Build();
        return new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name);
    });

    internal static void BenchVulkanDevice(Device device, HashSet<string>? sections)
    {
        bool Run(string section) => sections is null || sections.Contains(section);
        var backend = (VulkanBackend)device.Backend;
        Console.WriteLine($"== {device}: {backend.Describe()}");
        Console.WriteLine($"   kernels: {backend.Limits}; choices measured on first use{(VulkanBackend.Autotune ? "" : " off (IDRAK_AUTOTUNE=0)")}, stored in {VulkanBackend.TuningCacheFile ?? "memory only"}");
        var random = new Random(5);
        float[] Values(long n)
        {
            var values = new float[n];
            for (long i = 0; i < n; i++)
            {
                values[i] = random.NextSingle() - 0.5f;
            }

            return values;
        }

        static string Row(string name, string value) => $"  {name,-52} {value}";

        // The kernels one run of `run` dispatched (its measured choice already settled): "cooperative matrices
        // (coop2_bf16x3_…)" when the cooperative_matrix2 kernel ran, else the float32 kernels' names.
        string MatrixPath(Action run)
        {
            var kernels = new System.Collections.Concurrent.ConcurrentDictionary<string, long>();
            backend.DispatchedKernel = name => kernels.AddOrUpdate(name, 1, static (_, n) => n + 1);
            try
            {
                run();
                device.Synchronize();
            }
            finally
            {
                backend.DispatchedKernel = null;
            }

            string names = string.Join(", ", kernels.Keys.Order(StringComparer.Ordinal));
            return kernels.Keys.Any(k => k.StartsWith("coop2_", StringComparison.Ordinal)) ? $"cooperative matrices ({names})" : $"no matrix units ({names})";
        }

        // Average time of `run` in µs over `repeats` calls (after one warm-up), the device drained before and after.
        double Micros(Action run, int repeats)
        {
            run();
            device.Synchronize();
            var watch = Stopwatch.StartNew();
            for (int i = 0; i < repeats; i++)
            {
                run();
            }

            device.Synchronize();
            return watch.Elapsed.TotalMilliseconds * 1000 / repeats;
        }

        // ---- dispatch overhead
        if (Run("dispatch"))
        {
            var one = backend.Allocate(64, zeroed: true);
            var many = Enumerable.Range(0, 8).Select(_ => backend.Allocate(64, zeroed: true)).ToArray();
            var push = new byte[8];
            BitConverter.TryWriteBytes(push, 1);
            BitConverter.TryWriteBytes(push.AsSpan(4), 2f);
            var built = VulkanKernels.FillKernel.Built(VulkanKernels.MaxWidth, 0);
            var fill = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes);
            long submissions = backend.Submissions, barriers = backend.Barriers, dispatches = backend.Dispatches;
            const int Batch = 2000;
            Console.WriteLine(Row("descriptors", backend.PushDescriptors ? "pushed (VK_KHR_push_descriptor)" : "descriptor sets"));
            Console.WriteLine(Row("empty kernel, batched", $"{Micros(() => backend.Dispatch(EmptyKernel.Value, 1, 1, 1, [one], []), Batch):F2} µs per dispatch"));
            Console.WriteLine(Row("tiny kernel (fill 1), same buffer: a barrier each", $"{Micros(() => backend.Dispatch(fill, 1, 1, 1, [one], push), Batch):F2} µs per dispatch"));
            int next = 0;
            Console.WriteLine(Row("tiny kernel, 8 buffers in turn: a barrier every 8", $"{Micros(() => backend.Dispatch(fill, 1, 1, 1, [many[next++ & 7]], push), Batch):F2} µs per dispatch"));
            Console.WriteLine(Row("tiny kernel then wait (round trip)", $"{Micros(() => { backend.Dispatch(fill, 1, 1, 1, [one], push); backend.Synchronize(); }, 200):F1} µs"));
            Console.WriteLine(Row("  (submissions, barriers per dispatch above)",
                $"{backend.Submissions - submissions}, {(backend.Barriers - barriers) / (double)(backend.Dispatches - dispatches):F2}"));

            // The host's share: recording 200 dispatches (fewer than a batch holds, so nothing is submitted or waited for).
            device.Synchronize();
            long allocated = GC.GetAllocatedBytesForCurrentThread();
            var watch = Stopwatch.StartNew();
            for (int i = 0; i < 200; i++)
            {
                backend.Dispatch(fill, 1, 1, 1, [many[i & 7]], push);
            }

            double recording = watch.Elapsed.TotalMilliseconds * 1000 / 200;
            allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
            device.Synchronize();
            Console.WriteLine(Row("recording a dispatch (host side only)", $"{recording:F2} µs, {allocated / 200.0:F0} bytes allocated"));
            one.Release();
            foreach (var s in many)
            {
                s.Release();
            }
        }

        // ---- copies and bandwidth
        if (Run("copies"))
        {
            const int N = 16 << 20;                                          // 16M floats, 64 MB
            var host = Values(N);
            var a = backend.Allocate(N, zeroed: false);
            var b = backend.Allocate(N, zeroed: false);
            var c = backend.Allocate(N, zeroed: false);
            double up = Micros(() => backend.Upload(host, a), 5);
            double down = Micros(() => backend.Download(a, host), 5);
            Console.WriteLine(Row("upload 64 MB", $"{N * 4.0 / (up * 1e3):F2} GB/s"));
            Console.WriteLine(Row("download 64 MB", $"{N * 4.0 / (down * 1e3):F2} GB/s"));
            backend.Upload(host, b);
            double add = Micros(() => backend.Binary(BinaryOp.Add, a, b, c, N), 10);
            Console.WriteLine(Row("element-wise c = a + b, 16M floats", $"{3.0 * N * 4 / (add * 1e3):F1} GB/s ({add / 1000:F2} ms)"));
            double axpy = Micros(() => backend.Axpy(a, c, N, 0.5f), 10);
            Console.WriteLine(Row("element-wise y += alpha x, 16M floats", $"{3.0 * N * 4 / (axpy * 1e3):F1} GB/s ({axpy / 1000:F2} ms)"));
            a.Release();
            b.Release();
            c.Release();
        }

        // ---- matrix products
        double? gflops1024 = null;
        foreach (int size in Run("matmul") ? new[] { 1024, 4096 } : [])
        {
            long elements = (long)size * size;
            if (size == 4096)
            {
                // Skip what would take over two minutes at the 1024³ rate, or does not fit.
                double seconds = 2.0 * size * size * size * 3 / ((gflops1024 ?? 1) * 1e9);
                if (seconds > 120 || elements * 4 * 3 > backend.MaxStorageBytes * 3)
                {
                    Console.WriteLine(Row($"matrix product {size}³", $"skipped (about {seconds:F0} s at the 1024³ rate)"));
                    continue;
                }
            }

            var a = backend.Allocate((int)elements, zeroed: false);
            var b = backend.Allocate((int)elements, zeroed: false);
            var c = backend.Allocate((int)elements, zeroed: false);
            var values = Values(elements);
            backend.Upload(values, a);
            backend.Upload(values, b);
            int repeats = size == 1024 ? 5 : 2;
            void Product() => backend.BatchedMatMul(a, b, c, 1, size, size, size, false, false, 0f);
            double us = Micros(Product, repeats);
            double gflops = 2.0 * size * size * size / (us * 1e3);
            gflops1024 ??= gflops;
            Console.WriteLine(Row($"matrix product {size}³ (float32)", $"{gflops:F1} GFLOP/s ({us / 1000:F1} ms), {MatrixPath(Product)}"));

            // Each kernel forced once (the device's width), what the measured choice picks among: tiled, register-blocked and
            // cooperative matrices at float32 accuracy.
            string Candidates()
            {
                var parts = new List<string>();
                foreach (var (kernel, name) in new[] { (1, "tiled"), (2, "blocked"), (4, "cooperative_matrix2, float32-accurate") })
                {
                    VulkanBackend.MatMulKernel = kernel;
                    try
                    {
                        string path = MatrixPath(Product);
                        bool ran = kernel switch { 4 => path.Contains("coop2_"), _ => !path.Contains("coop2_") };
                        parts.Add(ran ? $"{name} {Micros(Product, repeats) / 1000:F1} ms" : $"{name} n/a");
                    }
                    finally
                    {
                        VulkanBackend.MatMulKernel = null;
                    }
                }

                return string.Join(", ", parts);
            }

            bool timeEach = us < 1e6;                                           // each kernel timed when a product takes under a second
            if (timeEach)
            {
                Console.WriteLine(Row("  kernels (float32)", Candidates()));
            }

            a.Release();
            b.Release();
            c.Release();
        }

        // ---- decoding attention: one new row per query head (8 key/value heads × 2 query heads, head size 128)
        if (Run("attention"))
        {
            using var noGrad = Autograd.NoGrad();
            const int Heads = 8, Dim = 128, Capacity = 4096;
            using var q = Tensor.From(Values(Heads * 2 * Dim), [Heads, 2, Dim], device);
            foreach (var format in new[] { KeyValueFormat.Float32 })
            {
                using var cache = new KeyValueCache(Heads, Capacity, Dim, device, format);
                var line = new System.Text.StringBuilder();
                foreach (int length in new[] { 200, 1000, 4000 })
                {
                    using var position = Tensor.From([length - 1f], [1], device);
                    Action run = () => Tensor.AttentionDecode(q, cache, position, 1, 0.088f).Dispose();
                    line.Append($"{length}: {Micros(run, 10),8:F1} µs  ");
                }

                Console.WriteLine(Row($"attention decode, {format} cache", line.ToString()));
            }

            // The float16 cache: the SIMT kernel (its own measured splits), the cooperative lane at each split count, and
            // the measured choice between them; then a prompt of 512 steps (two query rows a cache row a step) through
            // the decoding kernel, the tiled kernel, the cooperative lane and the measured choice.
            if (device.Backend.SupportsHalfKeyValues(Dim))
            {
                using var half = new KeyValueCache(Heads, Capacity, Dim, device, KeyValueFormat.Float16);
                bool coop = backend.HalfCoopOffered(Dim), coop2 = backend.HalfCoop2Offered(Dim);
                foreach (var (name, lane, lane2, splits) in new (string, bool?, bool?, int?)[]
                         {
                             ("simt", false, false, null), ("coop 1", true, null, 1), ("coop 4", true, null, 4), ("coop 16", true, null, 16), ("coop 32", true, null, 32),
                             ("coop2 1", null, true, 1), ("coop2 4", null, true, 4), ("coop2 16", null, true, 16), ("coop2 32", null, true, 32), ("measured", null, null, null),
                         })
                {
                    if (lane == true && !coop || lane2 == true && !coop2)
                    {
                        continue;
                    }

                    (VulkanBackend.HalfCoopLane, VulkanBackend.HalfCoop2Lane) = (lane, lane2);
                    VulkanBackend.AttentionSplits = splits;
                    try
                    {
                        var line = new System.Text.StringBuilder();
                        foreach (int length in new[] { 200, 1000, 4000 })
                        {
                            using var position = Tensor.From([length - 1f], [1], device);
                            Action run = () => Tensor.AttentionDecodeHalf(q, half, position, 1, 0.088f).Dispose();
                            line.Append($"{length}: {Micros(run, 10),8:F1} µs  ");
                        }

                        Console.WriteLine(Row($"attention decode, Float16 cache, {name}", line.ToString()));
                    }
                    finally
                    {
                        (VulkanBackend.HalfCoopLane, VulkanBackend.HalfCoop2Lane, VulkanBackend.AttentionSplits) = (null, null, null);
                    }
                }

                const int Steps = 512;
                using var prompt = Tensor.From(Values(Heads * 2 * Steps * Dim), [Heads, 2 * Steps, Dim], device);
                using var start = Tensor.From([512f], [1], device);
                using var fullKeys = Tensor.From(Values(Heads * Capacity * Dim), [Heads, Capacity, Dim], device);
                using var floats = new KeyValueCache(Heads, Capacity, Dim, device, KeyValueFormat.Float32);
                using (var zero = Tensor.From([0f], [1], device))
                {
                    half.Layout.Write(fullKeys, fullKeys, half, zero);
                    floats.Layout.Write(fullKeys, fullKeys, floats, zero);
                }

                foreach (var (name, tiled, lane) in new (string, bool?, bool?)[] { ("tiled", true, false), ("coop bf16x3", null, true), ("measured", null, null) })
                {
                    if (lane == true && !backend.FloatCoopOffered(Dim))
                    {
                        continue;
                    }

                    (VulkanBackend.TiledAttentionKernel, VulkanBackend.FloatCoopLane) = (tiled, lane);
                    try
                    {
                        double us = Micros(() => Tensor.AttentionTiled(prompt, floats.Keys, floats.Values, start, Steps, 0.088f).Dispose(), 5);
                        Console.WriteLine(Row($"attention prompt, Float32 cache, {name}", $"{us,8:F1} µs"));
                    }
                    finally
                    {
                        (VulkanBackend.TiledAttentionKernel, VulkanBackend.FloatCoopLane) = (null, null);
                    }
                }

                foreach (var (name, tiled, lane, lane2) in new (string, bool?, bool?, bool?)[]
                         {
                             ("decoding kernel", false, false, false), ("tiled", true, false, false), ("coop", null, true, null), ("coop2", null, null, true),
                             ("measured", null, null, null),
                         })
                {
                    if (lane == true && !coop || lane2 == true && !coop2)
                    {
                        continue;
                    }

                    (VulkanBackend.TiledAttentionKernel, VulkanBackend.HalfCoopLane, VulkanBackend.HalfCoop2Lane) = (tiled, lane, lane2);
                    try
                    {
                        double us = Micros(() => Tensor.AttentionTiledHalf(prompt, half, start, Steps, 0.088f)!.Dispose(), 5);
                        Console.WriteLine(Row($"attention prompt, Float16 cache, {name}", $"{us,8:F1} µs"));
                    }
                    finally
                    {
                        (VulkanBackend.TiledAttentionKernel, VulkanBackend.HalfCoopLane, VulkanBackend.HalfCoop2Lane) = (null, null, null);
                    }
                }
            }
        }

        // ---- sampling one token (penalties, the draw, the history), as a decoding step does
        if (Run("sampling"))
        {
            foreach (int vocabulary in new[] { 40, 151_936 })
            {
                using var logits = Tensor.From([.. Values(vocabulary).Select(v => v * 16)], [1, vocabulary], device);
                foreach (var (name, topK, topP, penalty) in new[] { ("plain", 0, 1f, 1f), ("top-k 40", 40, 1f, 1f), ("top-k 20, top-p 0.95, penalties", 20, 0.95f, 1.1f), ("top-p 0.95", 0, 0.95f, 1f) })
                {
                    using var sampler = new TokenSampler(device, 1, vocabulary, 1000) { Temperature = 0.7f, TopK = topK, TopP = topP, RepeatPenalty = penalty, Seed = 1 };
                    sampler.SetHistory([1, 2, 3, 2]);
                    long fallbacks = Idrak.Abstraction.Operations.Kernels.HostCalls(backend);
                    double us = Micros(() => sampler.Sample(logits), 50);
                    string note = Idrak.Abstraction.Operations.Kernels.HostCalls(backend) > fallbacks ? " (host fallback)" : "";
                    Console.WriteLine(Row($"sampling {vocabulary} tokens, {name}", $"{us,9:F1} µs{note}"));
                    sampler.Reset();
                }
            }
        }

        // ---- sliding windows and soft-caps (BenchWindowDevice), with this device's dispatch counts
        if (Run("window"))
        {
            BenchWindowDevice(device, () => (backend.Dispatches, Idrak.Abstraction.Operations.Kernels.HostCalls(backend)));
        }

        // ---- whole decoders generating text
        if (!Run("decoder"))
        {
            return;
        }

        var tokenizer = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .,<>|/_{}\":\n");
        var small = new DecoderSpec
        {
            Vocabulary = tokenizer.VocabularySize, Dim = 16, Layers = 2, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 256,
            Rope = new RopeSettings(500f), NormEpsilon = 1e-5f,
        };
        var sampling = new GenerationOptions { Seed = 3, NumPredict = 64, Temperature = 0.8f, TopK = 40, TopP = 0.95f, RepeatPenalty = 1.1f };
        foreach (var (name, spec, options, packed, tokens) in new (string, DecoderSpec, DecoderBuildOptions, string, int)[]
        {
            ("small decoder (dim 16, 2 layers), float32", small, new DecoderBuildOptions { Device = device, Seed = 1 }, "", 64),
        })
        {
            using var model = spec.Build(null, options);
            var generator = new TextGenerator(model, tokenizer, 256) { KeepCache = false };
            var run = sampling with { NumPredict = tokens };
            generator.Generate("hello", run with { NumPredict = 4 });                // warm-up: pipelines built
            long fallbacks = Idrak.Abstraction.Operations.Kernels.HostCalls(backend), dispatches = backend.Dispatches;
            var stats = generator.Generate("hello", run).Stats;
            double perToken = 1.0 / Math.Max(1, stats.GeneratedTokens);
            Console.WriteLine(Row($"{name}", $"{stats.TokensPerSecond:F1} tokens/s ({(backend.Dispatches - dispatches) * perToken:F0} dispatches, "
                + $"{(Idrak.Abstraction.Operations.Kernels.HostCalls(backend) - fallbacks) * perToken:F1} host fallbacks per token)"));

            // The same generation again (choices measured by the first one are known now), and without recorded graphs
            // (every step recorded by the host), so a slow replay or a slow first use shows apart from the kernels.
            var again = generator.Generate("hello", run).Stats;
            long direct = backend.Dispatches;
            var plain = generator.Generate("hello", run with { UseGraph = false }).Stats;
            Console.WriteLine(Row("    again; without graphs", $"{again.TokensPerSecond:F1} tokens/s; {plain.TokensPerSecond:F1} tokens/s "
                + $"({(backend.Dispatches - direct) / (double)Math.Max(1, plain.GeneratedTokens):F0} dispatches per token)"));

            // One more run counting by kernel and by fallback (prompt included, so the counts are per generation).
            var kernels = new System.Collections.Concurrent.ConcurrentDictionary<string, long>();
            var operations = new System.Collections.Concurrent.ConcurrentDictionary<string, long>();
            backend.DispatchedKernel = name => kernels.AddOrUpdate(name, 1, static (_, n) => n + 1);
            CountHostCalls(backend, operations);
            try
            {
                generator.Generate("hello", run);
            }
            finally
            {
                backend.DispatchedKernel = null;
                CountHostCalls(backend, null);
            }

            Console.WriteLine(Row("  kernels per token", string.Join(", ", kernels.OrderByDescending(p => p.Value).Select(p => $"{p.Key} {p.Value * perToken:F1}"))));
            if (!operations.IsEmpty)
            {
                Console.WriteLine(Row("  host fallbacks per token", string.Join(", ", operations.OrderByDescending(p => p.Value).Select(p => $"{p.Key} {p.Value * perToken:F1}"))));
            }
        }

        Console.WriteLine();
    }
}
