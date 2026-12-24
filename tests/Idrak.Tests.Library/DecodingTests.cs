// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Generation;
using Idrak.Layers;

// Tests for fused inference kernels, KV-cache decoding, on-device sampling and compute graphs.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] Decoding =
    [
        ("decoding: SampleRows refuses ids or statistics smaller than its rows need (13 statistics a row), on every device, before any kernel could write past them, naming the sizes", SampleRowsRefusesShortBuffers),
        ("fused kernels match their unfused equivalents", FusedKernels),
        ("KV-cache decoding matches the full forward pass at every position", CachedDecodingMatchesFull),
        ("KV-cache decoding: paged: 4 requests sharing a 48-position prompt hold its pages once and one page each (measured in use against 4 unpaged caches), each with its own cache's logits bit for bit; closed, the pages stay idle up to one context's worth and ReleaseIdle frees them", PagedCacheSharedMemory),
        ("KV-cache decoding: paged generations (TextGenerator.SharePrefix): two interleaved generations share the system prompt's pages and give the kept cache's replies; the telemetry reports pages in use, shared and bytes saved; ReleaseCache frees the idle pages", PagedCacheGenerator),
        ("batched cached decoding matches sequences decoded one by one", BatchedDecoding),
        ("graph replay gives the same tokens as direct execution", GraphReplay),
        ("graph replay of several steps at once (the token loop on CUDA, a launch a step, the steps re-run) gives the tokens of direct execution", GraphReplaySteps),
        ("cuda copy between element types: every pair of plain number types (floats of 8, 16, 32, 64 bits, integers of 8 to 64, a storage of floats) gives the host's bits (every small code; NaNs with payloads and signs, infinities, signed zeros, subnormals, ties, out of range), on the device", CudaCopyBetweenTypes),
        ("vulkan copy between element types: every pair of plain number types (floats of 8, 16, 32, 64 bits, integers of 8 to 64, a storage of floats) gives the host's bits (every small code; NaNs with payloads and signs, infinities, signed zeros, subnormals, ties, out of range), on the device", VulkanCopyBetweenTypes),
        ("sampler: distribution, top-k, temperature, determinism, CPU parity", SamplerBehaviour),
        ("sampler: top-p, min-p, repeat/presence/frequency penalties, history", SamplerFilters),
        ("sampler: the CPU kernel's one-pass top-k, top-p and top-5 equal the scan-per-choice reference exactly", SamplerSinglePass),
        ("sampler: greedy rows (top-k 1) over a large vocabulary on CUDA: the candidate kernel's finish gives the sampling kernel's tokens and statistics bit for bit (one best score, ties, +∞, NaN, nothing finite, near overflow, first and last token; top-p, min-p, several steps)", SamplerGreedyRows),
        ("cuda: every kernel's declared parameter count is known (launch argument check)", KernelSignatures),
        ("cuda tuning: a type's CUDA plan is held by its description (made once; a copy makes its own) and its key number comes from the description's fields (equal descriptions made apart give the same number, another type another)", CudaPlanSlots),
    ];

    // SampleRows' argument check (Backend.CheckSampleRows, called first by its public method on every device): statistics
    // or ids too small for its rows fail loudly, and nothing is written into them.
    internal static void SampleRowsRefusesShortBuffers(Device device)
    {
        const int Rows = 2, Vocabulary = 10;
        using var z = Tensor.From([.. Enumerable.Range(0, Rows * Vocabulary).Select(i => (float)(i % 7))], [Rows, Vocabulary], device);
        using var ids = Tensor.ZeroIndices(Rows, device, track: false);
        using var fewIds = Tensor.ZeroIndices(Rows - 1, device, track: false);
        using var stats = Tensor.Zeros([Rows * 13], device);
        using var fewStats = Tensor.Zeros([Rows * 13 - 1], device);
        using var step = Tensor.From([0f], [1], device);
        string? Refusal(Storage idsOf, Storage statsOf)
        {
            try
            {
                device.Backend.SampleRows(z.Storage, idsOf, statsOf, step.Storage, Rows, Vocabulary, Vocabulary, 0, 1f, 0, 1f, 0f, 3u);
                return null;
            }
            catch (ArgumentException e)
            {
                return e.Message;
            }
        }

        string? shortStats = Refusal(ids.Storage, fewStats.Storage), shortIds = Refusal(fewIds.Storage, stats.Storage);
        const string None = "no refusal";
        Check(shortStats?.Contains("statistics hold 25 floats, fewer than its 2 rows' 26", StringComparison.Ordinal) == true,
            $"{device}: statistics of 25 floats for 2 rows refused, naming the sizes (got {shortStats ?? None})");
        Check(fewStats.ToArray().All(v => v == 0f), $"{device}: nothing written into the refused statistics");
        Check(shortIds?.Contains("ids hold 1 values, fewer than its 2 rows", StringComparison.Ordinal) == true,
            $"{device}: ids of 1 value for 2 rows refused (got {shortIds ?? None})");
        Check(Refusal(ids.Storage, stats.Storage) is null, $"{device}: ids and statistics of its rows' sizes taken");
    }

    internal static void CudaPlanSlots(Device device)
    {
        CpuOnly(device);
        var q8 = Idrak.Types.Q8_0.Type.Description;
        var q4 = Idrak.Types.Q4_K.Type.Description;
        var plan = Idrak.Gpu.Cuda.CudaTypePlan.Of(q8);
        Check(ReferenceEquals(Idrak.Gpu.Cuda.CudaTypePlan.Of(q8), plan) && (plan.Plan is null) == (plan.Reason is not null), "made once, held by the description");
        var copy = q8 with { };
        var apart = Idrak.Gpu.Cuda.CudaTypePlan.Of(copy);
        Check(copy == q8 && !ReferenceEquals(copy, q8) && !ReferenceEquals(apart, plan), "a copy (equal, another object) makes its own plan");
        Check(apart.KeyNumber == plan.KeyNumber && plan.KeyNumber == q8.KeyNumber && plan.KeyNumber >= 0, $"the same fields, the same number: {plan.KeyNumber}");
        Check(Idrak.Gpu.Cuda.CudaTypePlan.Of(q4).KeyNumber != plan.KeyNumber, "another type, another number");
        Check(plan.Plan is null || ReferenceEquals(plan.Plan.Owner, plan), "the described plan knows the type's plan it belongs to");
        Console.WriteLine($"    q8_0 {plan.KeyNumber} ({(plan.Plan is null ? plan.Reason : "the described lane reads it")}), q4_k {Idrak.Gpu.Cuda.CudaTypePlan.Of(q4).KeyNumber}");
    }

    internal static Sequential TinyGpt(Device device, int vocabulary = 11, int dim = 16, int context = 12, bool positions = true)
    {
        var random = new Random(50);
        var model = new Sequential { new Embedding(vocabulary, dim, device, random) };
        if (positions)
        {
            model.Add(new PositionalEncoding(context, dim, device));
        }

        model.Add(new TransformerEncoderLayer(dim, 4, ffDim: 32, dropout: 0f, causal: true, device: device, random: random));
        model.Add(new TransformerEncoderLayer(dim, 4, ffDim: 32, dropout: 0f, causal: true, device: device, random: random));
        model.Add(new LayerNorm(dim, device: device));
        model.Add(new Linear(dim, vocabulary, device: device, random: random));
        model.Eval();
        return model;
    }

    internal static void FusedKernels(Device device)
    {
        var random = new Random(51);
        using var x = Tensor.From(RandomArray(random, 3 * 4 * 6, 3f), [3, 4, 6], device);
        using var mask = Tensor.From(RandomArray(random, 4 * 6, 2f), [4, 6], device);
        float[] reference, fused;
        using (Autograd.NoGrad())
        {
            fused = x.ScaleMaskSoftmax(0.7f, mask).ToArray();
        }

        reference = (x * 0.7f + mask).Softmax().ToArray();
        AssertClose(reference, fused, 1e-5f, "scale + mask + softmax");

        var norm = new LayerNorm(6, device: device);
        norm.Gamma.Load(RandomArray(random, 6, 2f));
        norm.Beta.Load(RandomArray(random, 6));
        reference = norm.Forward(x).ToArray();                  // autograd on: the three-kernel path
        using (Autograd.NoGrad())
        {
            fused = norm.Forward(x).ToArray();                  // inference: the fused kernel
        }

        AssertClose(reference, fused, 1e-4f, "fused LayerNorm");

        using var bias = Tensor.From(RandomArray(random, 6), device);
        reference = (x + bias).Gelu().ToArray();
        using (Autograd.NoGrad())
        {
            fused = x.BiasGelu(bias).ToArray();
        }

        AssertClose(reference, fused, 1e-5f, "bias + GELU");
    }

    internal static void CachedDecodingMatchesFull(Device device)
    {
        const int T = 10, V = 11;
        using var model = TinyGpt(device);
        var ids = new float[T];
        var random = new Random(52);
        for (int t = 0; t < T; t++)
        {
            ids[t] = random.Next(V);
        }

        using (Autograd.NoGrad())
        {
            using var sequence = Tensor.From(ids, [1, T], device);
            var full = model.Forward(sequence).ToArray();                                   // [1, T, V]

            using var context = new DecodingContext(device, 1, 12);
            using var prompt = Tensor.From(ids.AsSpan(0, 4), [1, 4], device);
            var prefill = model.ForwardCached(prompt, context).ToArray();                   // positions 0-3 at once
            AssertClose(full[..(4 * V)], prefill, 1e-4f, "prefill logits");
            for (int t = 4; t < T; t++)
            {
                using var next = Tensor.From(ids.AsSpan(t, 1), [1, 1], device);
                var step = model.ForwardCached(next, context).ToArray();                    // one new position
                AssertClose(full[(t * V)..((t + 1) * V)], step, 1e-4f, $"cached step {t}");
            }

            Check(context.Length == T, "context length");
        }
    }

    internal static void BatchedDecoding(Device device)
    {
        const int B = 3, T = 7, V = 11;
        using var model = TinyGpt(device);
        var random = new Random(53);
        var ids = new float[B * T];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = random.Next(V);
        }

        using (Autograd.NoGrad())
        {
            using var batchContext = new DecodingContext(device, B, 12);
            var batched = new List<float[]>();
            using (var prompt = Tensor.From([.. Enumerable.Range(0, B).SelectMany(b => ids.Skip(b * T).Take(2))], [B, 2], device))
            {
                model.ForwardCached(prompt, batchContext);
            }

            for (int t = 2; t < T; t++)
            {
                using var next = Tensor.From([.. Enumerable.Range(0, B).Select(b => ids[b * T + t])], [B, 1], device);
                batched.Add(model.ForwardCached(next, batchContext).ToArray());
            }

            for (int b = 0; b < B; b++)
            {
                using var context = new DecodingContext(device, 1, 12);
                using (var prompt = Tensor.From(ids.AsSpan(b * T, 2), [1, 2], device))
                {
                    model.ForwardCached(prompt, context);
                }

                for (int t = 2; t < T; t++)
                {
                    using var next = Tensor.From(ids.AsSpan(b * T + t, 1), [1, 1], device);
                    var single = model.ForwardCached(next, context).ToArray();
                    AssertClose(single, batched[t - 2][(b * V)..((b + 1) * V)], 1e-4f, $"sequence {b} step {t}");
                }
            }
        }
    }

    internal static void GraphReplay(Device device)
    {
        const int B = 2, V = 11, Steps = 8;
        using var pinned = RecordedSteps(device);
        using var model = TinyGpt(device);
        int[][] Run(bool useGraph)
        {
            using var context = new DecodingContext(device, B, 12);
            using var sampler = new TokenSampler(device, B, V, Steps + 1) { Temperature = 0.9f, Seed = 7 };
            using (Autograd.NoGrad())
            {
                using (var scope = new TensorScope())
                {
                    sampler.Sample(model.ForwardCached(Tensor.From([1f, 2f, 3f, 4f], [B, 2], device), context));
                }

                void Step() => sampler.Sample(model.ForwardCached(sampler.Ids.Reshape(B, 1), context));
                using var graph = useGraph ? context.CaptureStep(Step) : null;
                for (int s = 0; s < Steps; s++)
                {
                    if (graph is not null)
                    {
                        context.ReplayStep(graph);
                    }
                    else
                    {
                        using var scope = new TensorScope();
                        Step();
                    }
                }

                if (graph is not null && device.Type is DeviceType.Cuda or DeviceType.Vulkan or DeviceType.Hip && device.Backend.SupportsGraphs)
                {
                    Check(graph.IsRecorded, $"{device.Kind} graph recording failed: {graph.FailureReason}");
                }
            }

            return [.. sampler.Read(0, Steps + 1).Select(step => step.Select(t => t.Id).ToArray())];
        }

        var direct = Run(useGraph: false);
        var replayed = Run(useGraph: true);
        for (int s = 0; s < direct.Length; s++)
        {
            Check(direct[s].SequenceEqual(replayed[s]), $"step {s}: direct [{string.Join(",", direct[s])}] vs graph [{string.Join(",", replayed[s])}]");
        }
    }

    // CudaBackend.Copy between element types (CudaBackend.Convert.cs): for every pair of the plain number types the kernel
    // takes (and a storage of floats), the same codes copied on the host and on CUDA give the same bytes. Sources: every
    // code of a type of 8 or 16 bits; for 32 and 64 bits the edges (NaNs with payloads and both signs, infinities, signed
    // zeros, subnormals, ties of every destination, the integers' ranges) and random bit patterns. The kernel must run (no
    // host copy): counted by the device's host calls.
    internal static void CudaCopyBetweenTypes(Device device)
    {
        if (device.Backend is not Idrak.Gpu.Cuda.CudaBackend)
        {
            Skip($"CUDA's own kernel (not on {device})");
        }

        CopyBetweenTypes(device);
    }

    // VulkanBackend.Copy between element types (VulkanBackend.Convert.cs, integer arithmetic on 32-bit words): as CUDA's.
    internal static void VulkanCopyBetweenTypes(Device device)
    {
        if (device.Backend is not Idrak.Gpu.Vulkan.VulkanBackend || VulkanKernelsOff)
        {
            Skip($"Vulkan's own kernel (not on {device})");
        }

        CopyBetweenTypes(device);
    }

    // The same codes copied between every pair of plain number types on the host and on `device`: the same bytes, no host copy.
    private static void CopyBetweenTypes(Device device)
    {
        IElementType?[] types =
        [
            null, Idrak.Abstraction.Types.F32.Type, Idrak.Abstraction.Types.F64.Type, Idrak.Abstraction.Types.F16.Type, Idrak.Abstraction.Types.BF16.Type, Idrak.Abstraction.Types.F8E4M3.Type,
            Idrak.Abstraction.Types.F8E5M2.Type, Idrak.Abstraction.Types.F8E8M0.Type, Idrak.Abstraction.Types.I8.Type, Idrak.Abstraction.Types.U8.Type, Idrak.Abstraction.Types.I16.Type, Idrak.Abstraction.Types.U16.Type,
            Idrak.Abstraction.Types.I32.Type, Idrak.Abstraction.Types.U32.Type, Idrak.Abstraction.Types.I64.Type, Idrak.Abstraction.Types.U64.Type,
        ];
        string Name(IElementType? t) => t?.Name ?? "floats";
        int Bytes(IElementType? t) => t is null ? 4 : (int)t.ByteCount(1);
        var random = new Random(61);

        // A source's codes as little-endian bytes.
        byte[] Codes(IElementType? t)
        {
            int size = Bytes(t);
            var codes = new List<ulong>();
            if (size <= 2)
            {
                for (ulong c = 0; c < 1UL << (8 * size); c++)
                {
                    codes.Add(c);
                }
            }
            else
            {
                var doubles = new List<double>
                {
                    0, -0.0, 1, -1, 0.5, 1.5, 2.5, -2.5, 3.5, 127, 127.5, 128, -128.5, -129, 255.5, 256, 32767.5, 32768, -32768.5, 65535.5, 65536,
                    65504, 65519.99, 65520, 65536, 448, 464, 480, 57344, 61440, 2147483647.5, 2147483648, -2147483648.5, -2147483649, 4294967295.5,
                    4294967296, 9.2233720368547758e18, -9.2233720368547758e18, 1.8446744073709552e19, 1e-8, 5.9604644775390625e-8, 2.98e-8,
                    1.1754943508222875e-38, 1.4e-45, 3.4028234663852886e38, 3.4028235677973366e38, 1e39, 1e300, 5e-324, double.MaxValue,
                    double.PositiveInfinity, double.NegativeInfinity, 2.0 / 3, -1.0 / 3, Math.ScaleB(1, -14), Math.ScaleB(1, -24), Math.ScaleB(3, -26),
                    Math.ScaleB(1, -126), Math.ScaleB(1, -133), Math.ScaleB(1, -134), Math.ScaleB(1, 127), Math.ScaleB(1.5, 127), Math.ScaleB(1, 128),
                };
                foreach (double d in doubles.ToArray())
                {
                    doubles.Add(-d);
                    doubles.Add(Math.BitIncrement(d));
                    doubles.Add(Math.BitDecrement(d));
                }

                bool integer = t is not null && t.Description.Code.Kind == NumberKind.Integer;
                foreach (double d in doubles)
                {
                    if (integer)
                    {
                        codes.Add(t!.Description.Code.Signed ? (ulong)(long)Math.Clamp(d, long.MinValue, long.MaxValue)
                            : (ulong)Math.Clamp(d, 0, ulong.MaxValue));
                    }
                    else
                    {
                        codes.Add(size == 4 ? BitConverter.SingleToUInt32Bits((float)d) : BitConverter.DoubleToUInt64Bits(d));
                    }
                }

                if (size == 4)
                {
                    codes.AddRange([0x7FC00000, 0xFFC00000, 0x7FC12345, 0xFFC00001, 0x7F800001, 0xFF800123, 0x00000001, 0x007FFFFF, 0x80000001,
                        0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x7F7FFFFF]);
                }
                else
                {
                    codes.AddRange([0x7FF8000000000000, 0xFFF8000000000000, 0x7FF8000012345678, 0xFFF0000000000001, 0x7FF0000000000001,
                        0x0000000000000001, 0x000FFFFFFFFFFFFF, 0x8000000000000000, 0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x0000000080000000]);
                }

                for (int i = 0; i < 4096; i++)
                {
                    codes.Add((ulong)random.NextInt64() ^ ((ulong)random.Next() << 63));
                }
            }

            var bytes = new byte[codes.Count * size];
            for (int i = 0; i < codes.Count; i++)
            {
                for (int b = 0; b < size; b++)
                {
                    bytes[i * size + b] = (byte)(codes[i] >> (8 * b));
                }
            }

            return bytes;
        }

        // y's bytes after a copy of x's codes on `on`.
        byte[] Copied(Device on, IElementType? from, IElementType? to, byte[] codes, int n)
        {
            var backend = on.Backend;
            var words = new float[(codes.Length + 3) / 4];
            Buffer.BlockCopy(codes, 0, words, 0, codes.Length);
            var x = from is null ? backend.Allocate(words.Length, zeroed: true) : backend.Allocate(from, n, zeroed: true);
            var y = to is null ? backend.Allocate(n, zeroed: true) : backend.Allocate(to, n, zeroed: true);
            try
            {
                backend.Upload(words.AsSpan(0, x.Length), x);
                backend.Copy(x, y, n);
                var back = new float[y.Length];
                backend.Download(y, back);
                var bytes = new byte[n * Bytes(to)];
                Buffer.BlockCopy(back, 0, bytes, 0, bytes.Length);
                return bytes;
            }
            finally
            {
                x.Release();
                y.Release();
            }
        }

        int pairs = 0, differ = 0;
        long values = 0;
        long hostBefore = device.Backend.HostCalls;
        foreach (var from in types)
        {
            var codes = Codes(from);
            int n = codes.Length / Bytes(from);
            foreach (var to in types)
            {
                if (from == to || from is null && to == Idrak.Abstraction.Types.F32.Type || from == Idrak.Abstraction.Types.F32.Type && to is null)
                {
                    continue;                                                   // one type: its bytes copied as they are
                }

                var host = Copied(Device.Cpu, from, to, codes, n);
                var onDevice = Copied(device, from, to, codes, n);
                pairs++;
                values += n;
                int size = Bytes(to), shown = 0;
                for (int i = 0; i < n; i++)
                {
                    if (!host.AsSpan(i * size, size).SequenceEqual(onDevice.AsSpan(i * size, size)))
                    {
                        differ++;
                        if (shown++ < 3)
                        {
                            Console.WriteLine($"    {Name(from)} -> {Name(to)}: code {Convert.ToHexString(codes, i * Bytes(from), Bytes(from))}: host {Convert.ToHexString(host, i * size, size)}, {device.Kind} {Convert.ToHexString(onDevice, i * size, size)}");
                        }
                    }
                }
            }
        }

        long hostCalls = device.Backend.HostCalls - hostBefore;
        Console.WriteLine($"    {pairs} pairs, {values} values, {differ} differ; host calls {hostCalls}");
        Check(differ == 0, $"{differ} values differ from the host's copy");
        Check(hostCalls == 0, $"{hostCalls} copies took the host's path");
    }

    // DecodingContext.ReplaySteps: a recorded step replayed 4, 2 and 3 times at once gives each step's tokens as the steps
    // run directly; on CUDA by each lane forced in turn (one launch of the token loop where the driver has conditional
    // nodes, which must then have run; a launch a step), elsewhere by the device's replays. The model without its
    // positional encoding, whose position ids a device converts to int32 on the host (not recorded on CUDA).
    internal static void GraphReplaySteps(Device device)
    {
        const int B = 2, V = 11;
        using var pinned = RecordedSteps(device);
        int[] chunks = [4, 2, 3];
        using var model = TinyGpt(device, positions: false);
        int[][] Run(bool useGraph, int[]? parts = null)
        {
            parts ??= chunks;
            int steps = parts.Sum();
            using var context = new DecodingContext(device, B, steps + 3);
            using var sampler = new TokenSampler(device, B, V, steps + 1) { Temperature = 0.9f, Seed = 7 };
            using (Autograd.NoGrad())
            {
                using (var scope = new TensorScope())
                {
                    sampler.Sample(model.ForwardCached(Tensor.From([1f, 2f, 3f, 4f], [B, 2], device), context));
                }

                void Step() => sampler.Sample(model.ForwardCached(sampler.Ids.Reshape(B, 1), context));
                context.Reserve(context.Length + steps);                   // the caches hold every step before the recording
                using var graph = useGraph ? context.CaptureStep(Step) : null;
                if (graph is not null && device.Type is DeviceType.Cuda or DeviceType.Vulkan or DeviceType.Hip && device.Backend.SupportsGraphs)
                {
                    Check(graph.IsRecorded, $"{device.Kind} graph recording failed: {graph.FailureReason}");
                }

                foreach (int n in parts)
                {
                    if (graph is not null)
                    {
                        Check(context.StepsAtOnce(n) == n, $"{n} steps at once at length {context.Length}");
                        context.ReplaySteps(graph, n);
                    }
                    else
                    {
                        for (int s = 0; s < n; s++)
                        {
                            using var scope = new TensorScope();
                            Step();
                        }
                    }
                }

                Check(context.Length == 2 + steps, $"length {context.Length} after the steps");
            }

            return [.. sampler.Read(0, steps + 1).Select(step => step.Select(t => t.Id).ToArray())];
        }

        var direct = Run(useGraph: false);
        void Compare(int[][] replayed, string how, int[][]? against = null)
        {
            against ??= direct;
            for (int s = 0; s < against.Length; s++)
            {
                Check(against[s].SequenceEqual(replayed[s]), $"{how}, step {s}: direct [{string.Join(",", against[s])}] vs [{string.Join(",", replayed[s])}]");
            }
        }

        if (device.Backend is not Idrak.Gpu.Cuda.CudaBackend cuda)
        {
            Compare(Run(useGraph: true), "replayed");
            return;
        }

        // The loop where the device has conditional nodes and loads its kernel (IDRAK_CUDA_HIDE=plain: PTX 8.3 is not plain).
        bool loops = (cuda.Limits.Features & (Idrak.Gpu.Cuda.CudaFeatures.Graphs | Idrak.Gpu.Cuda.CudaFeatures.GraphLoop))
                     == (Idrak.Gpu.Cuda.CudaFeatures.Graphs | Idrak.Gpu.Cuda.CudaFeatures.GraphLoop) && !cuda.Limits.PlainOnly;
        try
        {
            foreach (int lane in (int[])[1, 0])
            {
                Idrak.Gpu.Cuda.CudaBackend.ForcedTokenLoop = lane;
                int before = cuda.TokenLoopLaunches;
                Compare(Run(useGraph: true), lane == 1 ? "the token loop" : "a launch a step");
                // The loop lane's first chunk of a recording runs a launch a step while the loop is made (IDRAK_CUDA_HIDE's
                // loop.first: the loop from the first chunk).
                int launched = cuda.TokenLoopLaunches - before;
                Check(lane == 0 ? launched == 0 : !loops || launched == chunks.Skip(cuda.Limits.LoopFromFirst ? 0 : 1).Count(n => n >= 2),
                    $"lane {lane}: {launched} token loop launches (the driver {(loops ? "has" : "has no")} conditional nodes)");
                Console.WriteLine($"    lane {lane}: {launched} token loop launches; conditional nodes {(loops ? "here" : "not here")}");
            }

            // The measured choice: four chunks of four steps, timed by halves as they run (the recording's first chunk a launch
            // a step while the loop is made), the tokens those of direct execution, and the choice kept.
            Idrak.Gpu.Cuda.CudaBackend.ForcedTokenLoop = null;
            int[] timed = [4, 4, 4, 4];
            cuda.ForgetMeasurements(Idrak.Gpu.Cuda.TuneOp.TokenLoop);
            int measured = cuda.MeasuredCount;
            Compare(Run(useGraph: true, timed), "the measured lane", Run(useGraph: false, timed));
            Check(!loops || !Idrak.Gpu.Cuda.CudaBackend.Autotune || cuda.MeasuredCount > measured,
                $"the token loop's choice measured on the chunks ({cuda.MeasuredCount - measured} measured)");
        }
        finally
        {
            Idrak.Gpu.Cuda.CudaBackend.ForcedTokenLoop = null;
        }
    }

    internal static void SamplerBehaviour(Device device)
    {
        const int Rows = 2000, V = 5;
        float[] logits = [2f, 1f, 0f, -1f, 0.5f];
        var all = new float[Rows * V];
        for (int r = 0; r < Rows; r++)
        {
            logits.CopyTo(all, r * V);
        }

        using var x = Tensor.From(all, [Rows, V], device);
        float[] Frequencies(TokenSampler sampler)
        {
            sampler.Sample(x);
            var counts = new float[V];
            foreach (var t in Sampled(sampler, $"{V} tokens, temperature {sampler.Temperature}, top-k {sampler.TopK}"))
            {
                counts[t.Id]++;
            }

            return [.. counts.Select(c => c / Rows)];
        }

        using var plain = new TokenSampler(device, Rows, V, 1) { Temperature = 1f, Seed = 3 };
        var expected = logits.Select(MathF.Exp).ToArray();
        float sum = expected.Sum();
        var observed = Frequencies(plain);
        for (int j = 0; j < V; j++)
        {
            Check(MathF.Abs(observed[j] - expected[j] / sum) < 0.035f, $"token {j}: frequency {observed[j]:F3}, probability {expected[j] / sum:F3}");
        }

        var stats = plain.Read(0, 1)[0][0];
        AssertClose([expected[stats.Id] / sum], [stats.Probability], 1e-4f, "reported probability");
        double entropy = -expected.Sum(e => e / sum * Math.Log2(e / sum));
        AssertClose([(float)entropy], [stats.Entropy], 1e-3f, "reported entropy");
        Check(stats.Alternatives[0].Id == 0 && stats.Alternatives[1].Id == 1 && stats.Alternatives[2].Id == 4, "top alternatives in order");

        using var topTwo = new TokenSampler(device, Rows, V, 1) { TopK = 2, Seed = 3 };
        var restricted = Frequencies(topTwo);
        Check(restricted[2] == 0 && restricted[3] == 0 && restricted[4] == 0, "top-k must exclude all but the two best tokens");
        Check(MathF.Abs(restricted[0] - MathF.E / (MathF.E + 1)) < 0.035f, "top-k renormalizes");

        using var cold = new TokenSampler(device, Rows, V, 1) { Temperature = 0.05f, Seed = 3 };
        Check(Frequencies(cold)[0] == 1f, "low temperature is greedy");

        using var again = new TokenSampler(device, Rows, V, 1) { Temperature = 1f, Seed = 3 };
        Check(Frequencies(again).SequenceEqual(observed), "same seed, same samples");

        if (device.Type != DeviceType.Cpu)
        {
            using var cpuX = Tensor.From(all, [Rows, V], Device.Cpu);
            using var cpu = new TokenSampler(Device.Cpu, Rows, V, 1) { Temperature = 1f, Seed = 3 };
            cpu.Sample(cpuX);
            var cpuIds = cpu.Read(0, 1)[0].Select(t => t.Id).ToArray();
            var deviceIds = plain.Read(0, 1)[0].Select(t => t.Id).ToArray();
            int differences = cpuIds.Zip(deviceIds).Count(p => p.First != p.Second);
            Check(differences <= Rows / 200, $"{differences} of {Rows} samples differ between CPU and {device} (rounding only)");
        }

        // A large vocabulary with top-k: the device may pick candidates block by block first. Same tokens as the CPU
        // sampler, including rows where every score ties, or many do (more candidates than fit a slice's slots).
        const int LargeRows = 48, LargeV = 30000;
        var random = new Random(11);
        var large = new float[LargeRows * LargeV];
        for (int i = 0; i < large.Length; i++)
        {
            large[i] = (float)(random.NextDouble() * 6 - 3);
        }

        for (int i = 0; i < LargeV; i++)
        {
            large[i] = 0.5f;                                                   // row 0: all tied
        }

        // Row 1: a slice of low scores with 300 ties (like a checkpoint's padding tokens) that top-k never keeps.
        Array.Fill(large, -5f, LargeV + 3 * 2048, 2048);
        Array.Fill(large, -4f, LargeV + 3 * 2048, 300);
        // Row 2: the same ties are among the top-k scores (three higher scores, then the ties, then everything else).
        Array.Fill(large, -3f, 2 * LargeV, LargeV);
        Array.Fill(large, -0.5f, 2 * LargeV + 5 * 2048, 300);
        (large[2 * LargeV + 10], large[2 * LargeV + 11], large[2 * LargeV + 12]) = (2f, 1.5f, 1f);
        // Row 3: 100 ties at the row's largest score.
        Array.Fill(large, 10f, 3 * LargeV + 7 * 2048, 100);

        using var largeX = Tensor.From(large, [LargeRows, LargeV], device);
        using var largeCpuX = Tensor.From(large, [LargeRows, LargeV], Device.Cpu);
        foreach (var (topK, topP, minP) in new[] { (1, 1f, 0f), (5, 1f, 0f), (40, 0.9f, 0f), (64, 0.95f, 0.02f) })
        {
            using var onDevice = new TokenSampler(device, LargeRows, LargeV, 1) { TopK = topK, TopP = topP, MinP = minP, Seed = 5 };
            using var onCpu = new TokenSampler(Device.Cpu, LargeRows, LargeV, 1) { TopK = topK, TopP = topP, MinP = minP, Seed = 5 };
            onDevice.Sample(largeX);
            onCpu.Sample(largeCpuX);
            var got = Sampled(onDevice, $"{LargeV} tokens, top-k {topK}, top-p {topP}, min-p {minP}");
            var want = onCpu.Read(0, 1)[0];
            int differ = got.Zip(want).Count(p => p.First.Id != p.Second.Id);
            Check(differ <= 1, $"top-k {topK}: {differ} of {LargeRows} tokens differ from the CPU sampler");
            for (int r = 1; r < LargeRows; r++)
            {
                if (got[r].Id == want[r].Id)
                {
                    AssertClose([want[r].Probability], [got[r].Probability], 1e-3f, $"top-k {topK}, row {r}: probability");
                    Check(got[r].Alternatives[0].Id == want[r].Alternatives[0].Id, $"top-k {topK}, row {r}: best alternative");
                }
            }
        }
    }

    // A sampler's tokens of step 0, a failure naming the case it sampled.
    internal static SampledToken[] Sampled(TokenSampler sampler, string what)
    {
        try
        {
            return sampler.Read(0, 1)[0];
        }
        catch (InvalidOperationException ex)
        {
            throw new InvalidOperationException($"{what}: {ex.Message}", ex);
        }
    }

    // Runs without a CUDA device: the PTX is generated on the host. CudaBackend.Launch compares every launch's argument count
    // with these numbers, so a missing argument fails with a clear message instead of CUDA_ERROR_INVALID_VALUE.
    internal static void KernelSignatures(Device device)
    {
        _ = device;
        var counts = Idrak.Gpu.Cuda.PtxKernels.ParameterCountsOf(Idrak.Gpu.Cuda.PtxKernels.Source).ToDictionary(e => e.Name, e => e.Parameters);
        string[] all = [.. Idrak.Gpu.Cuda.PtxKernels.Names, .. Idrak.Gpu.Cuda.PtxKernels.AdvancedNames,
            .. Idrak.Gpu.Cuda.PtxKernels.DecodingNames, .. Idrak.Gpu.Cuda.PtxKernels.DecoderNames, .. Idrak.Gpu.Cuda.PtxKernels.RowNames,
            .. Idrak.Gpu.Cuda.PtxKernels.ConvolutionNames, .. Idrak.Gpu.Cuda.PtxKernels.ResamplingNames, .. Idrak.Gpu.Cuda.PtxKernels.CtcNames, .. Idrak.Gpu.Cuda.PtxKernels.RecurrentNames,
            .. Idrak.Gpu.Cuda.PtxKernels.PointwiseNames, .. Idrak.Gpu.Cuda.PtxKernels.RoutingNames];
        Check(counts.Count == all.Length && all.All(k => counts.TryGetValue(k, out int n) && n > 0), $"{counts.Count} kernels parsed, {all.Length} expected");
        // Parameter names must be unique within a kernel (a duplicate makes the whole module fail to load on the CUDA device).
        foreach (var entry in System.Text.RegularExpressions.Regex.Matches(Idrak.Gpu.Cuda.PtxKernels.Source, @"\.entry (\w+)\(([^)]*)\)"))
        {
            var match = (System.Text.RegularExpressions.Match)entry;
            var names = System.Text.RegularExpressions.Regex.Matches(match.Groups[2].Value, @"\.param \.\w+ (\w+)").Select(m => m.Groups[1].Value).ToList();
            Check(names.Count == names.Distinct().Count(), $"{match.Groups[1].Value}: duplicate parameter names {string.Join(", ", names)}");
        }

        Check(counts["sample_rows_f32"] == 14 && counts["penalize_rows_f32"] == 14 && counts["history_push_f32"] == 6,
            $"sampler kernels: {counts["sample_rows_f32"]}, {counts["penalize_rows_f32"]}, {counts["history_push_f32"]}");
    }

    internal static void SamplerFilters(Device device)
    {
        const int Rows = 2000, V = 5;
        float[] logits = [2f, 1f, 0f, -1f, 0.5f];     // probabilities ≈ 0.563, 0.207, 0.076, 0.028, 0.126
        var all = new float[Rows * V];
        for (int r = 0; r < Rows; r++)
        {
            logits.CopyTo(all, r * V);
        }

        using var x = Tensor.From(all, [Rows, V], device);
        int[] Sample(TokenSampler sampler)
        {
            sampler.Sample(x);
            return [.. sampler.Read(0, 1)[0].Select(t => t.Id)];
        }

        using (var topP = new TokenSampler(device, Rows, V, 1) { TopP = 0.7f, Seed = 5 })
        {
            var ids = Sample(topP);
            Check(ids.All(i => i is 0 or 1), "top-p 0.7 keeps exactly the two most likely tokens (0.563 + 0.207)");
            Check(ids.Contains(1), "top-p keeps the second token");
        }

        using (var narrow = new TokenSampler(device, Rows, V, 1) { TopP = 0.5f, Seed = 5 })
        {
            Check(Sample(narrow).All(i => i == 0), "top-p below the best token's probability is greedy");
        }

        using (var minP = new TokenSampler(device, Rows, V, 1) { MinP = 0.2f, Seed = 5 })
        {
            var ids = Sample(minP);
            Check(ids.All(i => i is 0 or 1 or 4), "min-p 0.2 drops tokens less than 0.2 x as likely as the best");
            Check(ids.Contains(4), "min-p keeps token 4 (ratio 0.22)");
        }

        // Penalties, greedy, one row: history [0, 0, 1].
        using var one = Tensor.From(logits, [1, V], device);
        int Greedy(Action<TokenSampler> configure)
        {
            using var sampler = new TokenSampler(device, 1, V, 1) { Temperature = 0.01f, Seed = 1 };
            configure(sampler);
            sampler.SetHistory([0, 0, 1]);
            sampler.Sample(one);
            return sampler.Read(0, 1)[0][0].Id;
        }

        Check(Greedy(s => s.RepeatPenalty = 2f) == 0, "repeat penalty 2: scores 1, 0.5, 0, -1, 0.5 -> token 0");
        Check(Greedy(s => s.PresencePenalty = 3f) == 4, "presence penalty 3: scores -1, -2, 0, -1, 0.5 -> token 4");
        Check(Greedy(s => { s.RepeatPenalty = 2f; s.FrequencyPenalty = 1f; }) == 4, "repeat 2 + frequency 1: scores -1, -0.5, 0, -1, 0.5 -> token 4");
        Check(Greedy(s => { s.PresencePenalty = 3f; s.RepeatLastN = 1; }) == 0, "a window of 1 only sees token 1: token 0 stays best");

        // Each sampled token joins the history: a large frequency penalty forces a new token every step.
        using var cycle = new TokenSampler(device, 1, V, 5) { Temperature = 0.01f, FrequencyPenalty = 10f, Seed = 1 };
        for (int step = 0; step < 5; step++)
        {
            cycle.Sample(one);
        }

        var sequence = cycle.Read(0, 5).Select(s => s[0].Id).ToArray();
        Check(sequence.SequenceEqual([0, 1, 4, 2, 3]), $"history-driven penalties give 0 1 4 2 3, got {string.Join(" ", sequence)}");

        if (device.Type != DeviceType.Cpu)
        {
            using var cpuX = Tensor.From(all, [Rows, V], Device.Cpu);
            using var cpu = new TokenSampler(Device.Cpu, Rows, V, 1) { TopP = 0.9f, MinP = 0.05f, RepeatPenalty = 1.3f, Seed = 9 };
            using var gpu = new TokenSampler(device, Rows, V, 1) { TopP = 0.9f, MinP = 0.05f, RepeatPenalty = 1.3f, Seed = 9 };
            cpu.SetHistory([0, 4]);
            gpu.SetHistory([0, 4]);
            cpu.Sample(cpuX);
            gpu.Sample(x);
            var a = cpu.Read(0, 1)[0].Select(t => t.Id).ToArray();
            var b = gpu.Read(0, 1)[0].Select(t => t.Id).ToArray();
            int differences = a.Zip(b).Count(p => p.First != p.Second);
            Check(differences <= Rows / 200, $"{differences} of {Rows} filtered samples differ between CPU and {device}");
        }
    }

    // CUDA samples a greedy row with one best score in the candidate kernel's last block and leaves the other rows to the
    // sampling kernel; the same calls with that finish turned off are the reference (two vocabularies: 20 and 293 blocks
    // a row, so the last block also reads more partial results than it has threads). Other devices have no such path.
    internal static void SamplerGreedyRows(Device device)
    {
        if (device.Type != DeviceType.Cuda)
        {
            return;
        }

        const int Rows = 12;
        var b = device.Backend;
        var random = new Random(23);
        foreach (int V in new[] { 40_000, 600_000 })
        {
            var logits = new float[Rows * V];
            for (int i = 0; i < logits.Length; i++)
            {
                logits[i] = (float)(random.NextDouble() * 20 - 10);
            }

            Span<float> Row(int r) => logits.AsSpan(r * V, V);
            Row(1)[777] = 50f;                                                 // two best scores
            Row(1)[V - 3] = 50f;
            Row(2)[1234] = float.PositiveInfinity;
            Row(3).Fill(float.NaN);
            Row(4).Fill(float.NegativeInfinity);
            for (int j = 0; j < V; j += 3)
            {
                Row(5)[j] = float.NaN;                                         // NaN beside a best score
            }

            Row(5)[4] = 30f;
            Row(6).Fill(-1f);
            Row(6)[10] = 0f;                                                   // +0 and -0 tie
            Row(6)[V / 2] = -0f;
            Row(7).Fill(-3e38f);
            Row(7)[99] = -2.5e38f;                                             // one best score, near overflow
            Row(8)[V - 1] = 40f;
            Row(9)[0] = 40f;
            Row(10).Slice(2048 * 3, 100).Fill(60f);                           // 100 ties in one slice
            using var x = Tensor.From(logits, [Rows, V], device);
            foreach (var (temperature, topP, minP) in new[] { (1f, 1f, 0f), (0.7f, 0.9f, 0.05f), (1.3f, 0.5f, 0.5f) })
            {
                (float[] Ids, float[] Stats) Run(bool greedyRows)
                {
                    Idrak.Gpu.Cuda.CudaBackend.GreedyRows = greedyRows;
                    try
                    {
                        using var ids = Tensor.From(new float[Rows], [Rows], device);
                        using var stats = Tensor.From(new float[3 * Rows * 13], [3 * Rows * 13], device);
                        for (int s = 0; s < 3; s++)
                        {
                            using var step = Tensor.From([(float)s], [1], device);
                            b.SampleRows(x.Storage, ids.Storage, stats.Storage, step.Storage, Rows, V, V, 0, temperature, 1, topP, minP, 41u + (uint)s);
                        }

                        return (ids.ToArray(), stats.ToArray());
                    }
                    finally
                    {
                        Idrak.Gpu.Cuda.CudaBackend.GreedyRows = true;
                    }
                }

                var (fastIds, fast) = Run(true);
                var (ids, reference) = Run(false);
                string what = $"vocabulary {V}, temperature {temperature}, top-p {topP}, min-p {minP}";
                Check(fastIds.SequenceEqual(ids), $"{what}: tokens {string.Join(' ', fastIds)}, expected {string.Join(' ', ids)}");
                for (int i = 0; i < fast.Length; i++)
                {
                    Check(BitConverter.SingleToInt32Bits(fast[i]) == BitConverter.SingleToInt32Bits(reference[i]),
                        $"{what}: statistic {i % 13} of step {i / (13 * Rows)}, row {i / 13 % Rows} is {fast[i]}, the sampling kernel's {reference[i]}");
                }
            }
        }
    }

    internal static void SamplerSinglePass(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var random = new Random(91);
        const int Rows = 3, Vocabulary = 700;
        foreach (var (topK, topP, minP, ties) in new[] { (0, 0f, 0f, false), (20, 0f, 0f, false), (20, 0.9f, 0f, true), (0, 0.5f, 0.05f, false),
                                                         (650, 0.95f, 0f, true), (5, 0f, 0f, true), (40, 0.8f, 0.01f, true), (699, 0f, 0f, false) })
        {
            // Ties: scores from a few values (repeated cut-off scores and equal weights among the top five).
            float[] logits = [.. Enumerable.Range(0, Rows * Vocabulary).Select(_ => ties ? random.Next(-12, 12) * 0.5f : random.NextSingle() * 16 - 8)];
            if (topK == 699)
            {
                logits = [.. logits.Select(v => MathF.Round(v))];                  // fewer distinct scores than k
            }

            using var z = Tensor.From(logits, [Rows, Vocabulary], device);
            using var ids = Tensor.Zeros([Rows], device);
            using var stats = Tensor.Zeros([2 * Rows * 13], device);
            using var step = Tensor.From([1f], [1], device);
            device.Backend.SampleRows(z.Storage, ids.Storage, stats.Storage, step.Storage, Rows, Vocabulary, Vocabulary, 0, 0.8f, topK, topP, minP, 5);
            var (expectedIds, expectedStats) = SampleReference(logits, Rows, Vocabulary, 1, 0.8f, topK, topP, minP, 5);
            Check(ids.ToArray().SequenceEqual(expectedIds), $"top-k {topK}, top-p {topP}, min-p {minP}: chosen tokens");
            Check(stats.ToArray().Skip(Rows * 13).SequenceEqual(expectedStats), $"top-k {topK}, top-p {topP}, min-p {minP}: statistics");
        }
    }

    // The CPU sampler as it was: a full scan per top-k step, per bisection step and per top-5 entry.
    internal static (float[] Ids, float[] Stats) SampleReference(float[] lv, int rows, int vocabulary, uint stepNumber, float temperature,
        int topK, float topP, float minP, uint seed)
    {
        float invT = 1f / MathF.Max(temperature, 1e-3f);
        var e = new float[vocabulary];
        var iv = new float[rows];
        var sv = new float[rows * 13];
        Span<int> taken = stackalloc int[5];
        for (int r = 0; r < rows; r++)
        {
            var z = lv.AsSpan(r * vocabulary, vocabulary);
            float max = float.NegativeInfinity;
            foreach (float v in z)
            {
                max = MathF.Max(max, v * invT);
            }

            float threshold = float.NegativeInfinity;
            if (topK > 0 && topK < vocabulary)
            {
                threshold = float.PositiveInfinity;
                for (int k = 0; k < topK; k++)
                {
                    float next = float.NegativeInfinity;
                    foreach (float v in z)
                    {
                        float s = v * invT;
                        if (s < threshold && s > next)
                        {
                            next = s;
                        }
                    }

                    threshold = next;
                }
            }

            if (minP > 0f)
            {
                threshold = MathF.Max(threshold, max + Idrak.Abstraction.Devices.Cpu.CpuMath.Log(minP));
            }

            if (topP > 0f && topP < 1f)
            {
                float total = 0f;
                foreach (float v in z)
                {
                    float s = v * invT;
                    total += s >= threshold ? Idrak.Abstraction.Devices.Cpu.CpuMath.Exp(s - max) : 0f;
                }

                float goal = total * topP, lo = MathF.Max(max - 40f, threshold), hi = max;
                for (int it = 0; it < 24; it++)
                {
                    float mid = (lo + hi) * 0.5f, mass = 0f;
                    foreach (float v in z)
                    {
                        float s = v * invT;
                        mass += s >= threshold && s >= mid ? Idrak.Abstraction.Devices.Cpu.CpuMath.Exp(s - max) : 0f;
                    }

                    if (mass >= goal)
                    {
                        lo = mid;
                    }
                    else
                    {
                        hi = mid;
                    }
                }

                threshold = lo;
            }

            float sum = 0f;
            for (int j = 0; j < vocabulary; j++)
            {
                float s = z[j] * invT;
                e[j] = s >= threshold ? Idrak.Abstraction.Devices.Cpu.CpuMath.Exp(s - max) : 0f;
                sum += e[j];
            }

            float target = Idrak.Abstraction.Devices.CounterRandom.Uniform(seed, stepNumber, (uint)r) * sum;
            int chosen = -1;
            float cumulative = 0f;
            for (int j = 0; j < vocabulary; j++)
            {
                if (e[j] > 0f)
                {
                    chosen = j;
                    cumulative += e[j];
                    if (cumulative > target)
                    {
                        break;
                    }
                }
            }

            float entropy = 0f;
            for (int j = 0; j < vocabulary; j++)
            {
                if (e[j] > 0f)
                {
                    float p = e[j] / sum;
                    entropy -= p * (Idrak.Abstraction.Devices.Cpu.CpuMath.Log(p) * 1.44269504f);   // as the CPU kernel: its own ln, times log2 e
                }
            }

            iv[r] = chosen;
            int o = r * 13;
            sv[o] = chosen;
            sv[o + 1] = e[chosen] / sum;
            sv[o + 2] = entropy;
            for (int a = 0; a < 5; a++)
            {
                int best = -1;
                for (int j = 0; j < vocabulary; j++)
                {
                    if (e[j] > 0f && (best < 0 || e[j] > e[best]) && taken[..a].IndexOf(j) < 0)
                    {
                        best = j;
                    }
                }

                taken[a] = best;
                sv[o + 3 + 2 * a] = best;
                sv[o + 4 + 2 * a] = best < 0 ? 0f : e[best] / sum;
            }
        }

        return (iv, sv);
    }
}
