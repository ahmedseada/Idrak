// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Diagnostics;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;

// A hybrid decoder (linear-mixer layers between attention layers, DecoderSpec.LinearMixer) through the library's paths,
// and a plug-in's own token mixer built only from public pieces (the state contract, the causal convolution, existing
// operations) in a decoder block.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] LinearMixerGroup =
    [
        ("linear attention: a hybrid decoder (linear-mixer layers between attention layers, an output gate on the attention, the D skip term, a convolution with its carry): its plain pass, its cached prompt and its token-by-token steps give the same logits; its blocks name their mixers (Attention refuses a linear block); its spec round-trips JSON; its memory counts the state apart from the cache; a generator reuses a shared prompt through the state's snapshot and answers as a fresh one does", HybridDecoderPaths),
        ("linear attention: a hybrid decoder through shared pages (TextGenerator.SharePrefix): the state is kept beside the pages at a page's end, a prompt that starts alike opens there with that state and answers as a fresh generator does, pages are shared, and a page with no state kept is not opened at", HybridDecoderPages),
        ("linear attention: a mixer's broadcasts (the gate steps' bias and scale, the output norm's gain, D) run over each row where the rows lie, the values of a copy of the vector to every row and the operation (a scale with no shift its fma: a product of 0 keeps no sign), a scale and shift a column each element's fma (the CPU's column path); a hybrid decoder's cached prompt on a device that keeps no views takes no strided copy on the host", MixerBroadcastsInPlace),
        ("linear attention: a plug-in's own token mixer from public pieces alone (an in-projection, a gated short convolution over the state contract's carry, an out-projection) in a decoder block: a plain pass, a cached prompt and token-by-token steps agree", PluginTokenMixer),
        ("linear attention: a hybrid decoder with experts (the key heads tiled, the attention's gate in its query) on a device with memory of its own: a long prompt's logits, its plain pass and its cached prompt, with the experts held on the host (cold ones copied in, or computed by the CPU), with the layers split between the device and the host, with linear layers moved to the host between two steps of the prompt (DecoderLayers.MoveTo, as a placement that follows the memory moves them: the mixer's own tensors and its state with it), and the whole model moved to the host and back, those of every layer on the device", HybridExpertsPlacedApart),
        ("moe placement: a prompt's pass that meets a shortage gives back the experts' caches first (a quarter of each, once a pass; the room taken kept beside the caches alone, the layers' working memory as it was), then smaller pieces down to the least, and only then layers (1, 2, … at a time); a cache grows back no further than its placed size; with IDRAK_MOE_CACHE_ELASTIC off, smaller pieces first, then layers; a generation under a limit just above the model answers as without one", ExpertsMakeRoomFirst),
        ("moe placement: a step boundary short of the run's working memory takes the room from the experts' caches where they hold it (the least used back to the host, spread over the caches, as few as cover it), every layer kept, and the next boundary neither takes again nor grows into it; short of more than they hold beside one expert each, layers go back as before", ExpertsGiveAtStepBoundary),
    ];

    // The mixer's broadcasts as it runs them (a vector over each row where the rows lie: LinearGateSteps' bias and scale,
    // the output norm's gain, D) give the values of the copy of the vector to every row and the element-wise operation
    // (equal as floats: a scale with no shift is fma(x, s, 0), so a product of 0 keeps no sign), the CPU's column path
    // (a scale and shift over each row) each element's fma; and a hybrid decoder's pass on a device that keeps no views
    // copies none (no strided copy on the host).
    internal static void MixerBroadcastsInPlace(Device device)
    {
        var random = new Random(23);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => random.NextSingle() * 4 - 2)];
        foreach (var (rows, cols) in new[] { (37, 24), (5, 130), (1, 7) })
        {
            using var scope = new TensorScope();
            float[] xs = Values(rows * cols), ts = Values(cols), us = Values(cols);
            var x = Tensor.From(xs, [rows, cols], device);
            var t = Tensor.From(ts, [cols], device);
            var u = Tensor.From(us, [cols], device);
            var copied = t.Reshape(1, cols).Expand(rows, cols);
            float[] mulOld = (x * copied).ToArray(), mulNew = x.GroupAffine(t, null, cols, 1).ToArray();
            float[] addOld = (x + copied).ToArray(), addNew = (x + t).ToArray();
            float[] fused = x.GroupAffine(t, u, cols, 1).ToArray();
            for (int i = 0; i < xs.Length; i++)
            {
                int c = i % cols;
                Check(mulNew[i] == mulOld[i], $"{rows}x{cols}: the scale over each row ({mulNew[i]}) is the copy's product ({mulOld[i]}) at {i}");
                Check(BitConverter.SingleToInt32Bits(addNew[i]) == BitConverter.SingleToInt32Bits(addOld[i]), $"{rows}x{cols}: the bias over each row is the copy's sum at {i}");
                float expected = MathF.FusedMultiplyAdd(xs[i], ts[c], us[c]);
                Check(BitConverter.SingleToInt32Bits(fused[i]) == BitConverter.SingleToInt32Bits(expected), $"{rows}x{cols}: a scale and shift over each row at {i} is {fused[i]}, the fma {expected}");
            }

            // A scale a head over its values ([rows, heads · dim]: groups the heads, inner the values a head).
            const int heads = 3, dim = 4;
            float[] hs = Values(heads), ys = Values(rows * heads * dim);
            var h = Tensor.From(hs, [heads], device);
            var y = Tensor.From(ys, [rows, heads * dim], device);
            float[] headOld = (y * h.Reshape(heads, 1).Expand(heads, dim).Contiguous().Reshape(1, heads * dim).Expand(rows, heads * dim)).ToArray();
            float[] headNew = y.GroupAffine(h, null, heads, dim).ToArray();
            for (int i = 0; i < ys.Length; i++)
            {
                Check(headNew[i] == headOld[i], $"{rows} rows: a head's scale at {i} is {headNew[i]}, the copy's {headOld[i]}");
            }
        }

        if (device.Backend.Capabilities.StridedInputs.Contains(Idrak.Abstraction.Operations.Ops.StridedCopy))
        {
            Console.WriteLine($"    {device}: keeps views (an expand there copies nothing)");
            return;
        }

        // A hybrid decoder's cached prompt (grouped key heads, the gate's bias and scale, the output norm's gain, D): no
        // strided copy taken by the host.
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        tiny.Dispose();
        using var model = HybridSpec(tokenizer.VocabularySize).Build(null, new DecoderBuildOptions { Device = device, Seed = 5 });
        model.Eval();
        long Strided() => Idrak.Abstraction.Operations.Kernels.HostCallsByOperation(device.Backend).TryGetValue("StridedCopy", out long n) ? n : 0;
        long before = Strided();
        using (var context = new DecodingContext(device, 1, 64) { LastPositionOnly = true })
        using (Autograd.NoGrad())
        using (var scope = new TensorScope())
        using (var input = Tensor.From([3f, 7, 1, 4, 2, 6, 5], [1, 7], device))
        {
            _ = model.ForwardCached(input, context).ToArray();
        }

        long copies = Strided() - before;
        Check(device.Backend is Idrak.Abstraction.Devices.Cpu.CpuBackend || copies == 0, $"{device}: a hybrid decoder's cached prompt took {copies} strided copies on the host");
        Console.WriteLine($"    {device}: the mixer's broadcasts over each row, the copies' values; {copies} strided copies on the host in a cached prompt");
    }

    private static DecoderSpec HybridSpec(int vocabulary) => new()
    {
        Vocabulary = vocabulary, Dim = 16, Layers = 3, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 24, MaxPositions = 64,
        Rope = new RopeSettings(500f, null, false), AttentionOutputGate = true,
        LinearMixer = new LinearMixerSpec
        {
            Shape = new LinearAttentionShape(4, 2, 4, 6, 5, "delta", "per-head", LinearQueryKeyNorm.L2, 1e-6f, 1f / MathF.Sqrt(6f)),
            ConvWidth = 3,
            GateSteps = [new("add-bias", "dt_bias"), new("softplus"), new("scale", Constant: -0.5f)],
            Beta = true,
            Skip = LinearSkip.PerHead,
            OutputNorm = LinearOutputNorm.GatedRms,
        },
        LinearLayers = [true, false, true],
    };

    // A hybrid decoder with experts in the form of a gated delta-rule model: three linear layers then an attention layer,
    // fewer key heads than state heads shared in turn, the attention's output gate in its query, a shared expert.
    private static DecoderSpec HybridExpertSpec() => new()
    {
        Vocabulary = 40, Dim = 24, Layers = 4, Heads = 4, KvHeads = 2, HeadDim = 6, FfDim = 32, MaxPositions = 256,
        Rope = new RopeSettings(500f, 4, false), QkNorm = true, NormOffset = 1f, AttentionOutputGate = true, AttentionGateInQuery = true,
        Experts = 8, ExpertsPerToken = 2, ExpertFfDim = 12, SharedExpertFfDim = 12, NormalizeTopK = true,
        LinearMixer = new LinearMixerSpec
        {
            Shape = new LinearAttentionShape(4, 2, 4, 6, 6, "delta", "per-head", LinearQueryKeyNorm.L2, 1e-6f, 1f / MathF.Sqrt(6f)),
            ConvWidth = 4,
            GateSteps = [new("add-bias", "dt_bias"), new("softplus"), new("scale", Constant: -0.5f)],
            Beta = true,
            OutputNorm = LinearOutputNorm.GatedRms,
            KeyHeadSharing = LinearHeadSharing.Tiled,
        },
        LinearLayers = [true, true, true, false],
    };

    internal static void ExpertsMakeRoomFirst(Device device)
    {
        var target = PlacementDevice(device);
        var letters = new CharTokenizer("abcdefghijklmnopqrstuvwxyz .,");
        var spec = HybridExpertSpec() with { Vocabulary = letters.VocabularySize, MaxPositions = 1024 };
        var request = Idrak.Models.AutoWeights.PlacementRequest(spec, 1024, target, null, null);
        var apart = new ExpertPlan("offload", true, 6, false, "the test's");
        DecoderBuildOptions Options() => new()
        {
            Device = target, Seed = 5, HostDevice = Device.Cpu, Experts = apart,
            FollowMemory = (new WeightPlacements.AutoPlacement(), request with { AvailableBytes = null }),
        };

        var greedy = new GenerationOptions { Seed = 0, NumPredict = 8, Temperature = 1f, TopK = 1, RepeatPenalty = 1f, NumCtx = 1024 };
        var fake = new ResourceLimitExceededException("Allocating 1,000 bytes on the device would exceed its memory limit of 10 bytes (0 in use). Raise the limit.");
        bool elastic = ComputeResources.ElasticExpertCaches;
        long? limit = ComputeResources.GpuMemoryLimit;
        try
        {
            // The order: the caches give a quarter once a pass (6 to 5), then the piece halves to the least (630, 315, 256), and
            // only then layers go back 1, 2, 1 (the device's last).
            ComputeResources.ElasticExpertCaches = true;
            using (var model = spec.Build(null, Options()))
            {
                var layers = model.Descendants().OfType<DecoderBlock>().First().Layers ?? throw new InvalidOperationException("layers that follow the memory have their placement");
                var caches = model.Descendants().OfType<MixtureOfExperts>().Select(m => m.Cache!).ToList();
                var generator = new TextGenerator(model, letters, 1024) { KeepCache = false };
                using var context = new DecodingContext(target, 1, 700);
                var tried = new List<string>();
                var seen = new List<string>();
                long working = layers.Follows!.Value.Request.WorkingBytes;
                var workings = new List<long>();
                int piece = 630;
                for (int attempt = 1; attempt <= 10 && generator.MakeRoom(fake, context, 630, attempt, piece, true, greedy, tried) is { } next; attempt++)
                {
                    piece = next;
                    seen.Add($"{caches.Max(c => c.Capacity)}/{layers.DeviceLayers}/{piece}");
                    workings.Add(layers.Follows!.Value.Request.WorkingBytes);
                }

                Check(seen.SequenceEqual(["5/4/630", "5/4/315", "5/4/256", "5/3/256", "5/1/256", "5/0/256"]) && tried.Count(t => t.Contains("experts of the caches' room given back", StringComparison.Ordinal)) == 1 && tried[0].Contains("experts of the caches' room given back", StringComparison.Ordinal)
                      && caches.All(c => c.Resident <= c.Capacity),
                    $"the caches give first, then smaller pieces, then layers: {string.Join(", ", seen)} (the most a cache holds / the device's layers / the piece); {string.Join(" | ", tried)}");
                Check(workings[0] == working, "the experts' room given back is the caches' need alone: the layers' working memory stays through the experts' give-back");
                caches[0].Grow(1000);
                Check(caches[0].Capacity == caches[0].PlacedCapacity && caches[0].PlacedCapacity == 6, $"a cache grows back to its placed size at most ({caches[0].Capacity} of {caches[0].PlacedCapacity})");
            }

            // Off: the caches as placed; the piece halves first, and a layer goes back once it is at its least.
            ComputeResources.ElasticExpertCaches = false;
            using (var model = spec.Build(null, Options()))
            {
                var layers = model.Descendants().OfType<DecoderBlock>().First().Layers!;
                var generator = new TextGenerator(model, letters, 1024) { KeepCache = false };
                using var context = new DecodingContext(target, 1, 700);
                var tried = new List<string>();
                int? halved = generator.MakeRoom(fake, context, 630, 1, 630, true, greedy, tried);
                int left = layers.DeviceLayers;
                Check(halved == 315 && left == 4 && generator.MakeRoom(fake, context, 630, 2, 256, true, greedy, tried) is not null && layers.DeviceLayers == 3
                      && model.Descendants().OfType<MixtureOfExperts>().All(m => m.Cache!.Capacity == 6),
                    $"with the caches kept, the piece halves first ({halved}, {left} of 4 layers left), then a layer goes back ({layers.DeviceLayers} of 4 left)");
            }

            // A generation under a limit just above what the model holds answers as without one.
            ComputeResources.ElasticExpertCaches = true;
            string prompt = string.Concat(Enumerable.Repeat("the quick brown fox jumps over the lazy dog. ", 14));
            string expected;
            using (var model = spec.Build(null, Options()))
            {
                expected = new TextGenerator(model, letters, 1024) { KeepCache = false }.Generate(prompt, greedy).Text;
            }

            using (var model = spec.Build(null, Options()))
            {
                target.Backend.ReleaseCachedMemory();
                ComputeResources.GpuMemoryLimit = target.Backend.GetMemoryUsage().InUse + (256L << 10);
                string reply = new TextGenerator(model, letters, 1024) { KeepCache = false }.Generate(prompt, greedy).Text;
                Check(reply == expected, $"under the limit, the answer without one ('{reply}', '{expected}')");
            }
        }
        finally
        {
            ComputeResources.ElasticExpertCaches = elastic;
            ComputeResources.GpuMemoryLimit = limit;
        }
    }

    internal static void ExpertsGiveAtStepBoundary(Device device)
    {
        var target = PlacementDevice(device);
        var spec = HybridExpertSpec() with { MaxPositions = 1024 };
        var request = Idrak.Models.AutoWeights.PlacementRequest(spec, 1024, target, null, null);
        var apart = new ExpertPlan("offload", true, 6, false, "the test's");
        float[] ids = [.. Enumerable.Range(0, 64).Select(i => (float)((i * 11 + 5) % spec.Vocabulary))];
        bool elastic = ComputeResources.ElasticExpertCaches;
        long? limit = ComputeResources.GpuMemoryLimit;
        try
        {
            ComputeResources.ElasticExpertCaches = true;
            foreach (bool covered in new[] { true, false })
            {
                ComputeResources.GpuMemoryLimit = null;
                using var model = spec.Build(null, new DecoderBuildOptions
                {
                    Device = target, Seed = 5, HostDevice = Device.Cpu, Experts = apart,
                    FollowMemory = (new WeightPlacements.AutoPlacement(), request with { AvailableBytes = null }),
                });
                model.Eval();
                using var noGrad = Autograd.NoGrad();
                var layers = model.Descendants().OfType<DecoderBlock>().First().Layers ?? throw new InvalidOperationException("layers that follow the memory have their placement");
                var caches = model.Descendants().OfType<MixtureOfExperts>().Select(m => m.Cache!).ToList();
                using var context = new DecodingContext(target, 1, 700);
                using (var scope = new TensorScope())
                {
                    // A pass over the prompt fills the caches (and the layers watch the context's step boundaries).
                    context.BeginStep(ids.Length);
                    using var input = Tensor.From(ids, [1, ids.Length], target);
                    _ = model.ForwardCached(input, context);
                    context.EndStep(ids.Length);
                }

                int deviceLayers = layers.DeviceLayers;
                int[] resident = [.. caches.Select(c => c.Resident)], capacity = [.. caches.Select(c => c.Capacity)];
                long expert = caches[0].ExpertBytes, spare = caches.Sum(c => (long)Math.Max(0, c.Resident - 1) * c.ExpertBytes);
                long working = layers.Follows!.Value.Request.WorkingBytes;
                long shortfall = covered ? Math.Max(1, spare / 2) : spare + 1;
                target.Backend.ReleaseCachedMemory();
                ComputeResources.GpuMemoryLimit = target.Backend.GetMemoryUsage().InUse + working - shortfall;
                context.BeginStep(1);
                context.EndStep(1);
                long freed = caches.Select((c, i) => (long)(resident[i] - c.Resident) * c.ExpertBytes).Sum();
                if (covered)
                {
                    int[] after = [.. caches.Select(c => c.Capacity)];
                    Check(spare > expert && layers.DeviceLayers == deviceLayers && freed >= shortfall && freed < shortfall + expert && caches.All(c => c.Resident >= 1 && c.Resident <= c.Capacity)
                          && caches.Where((c, i) => c.Resident < resident[i]).All(c => c.Capacity >= after.Max() - 1),
                        $"short {shortfall} bytes, the caches hold {spare} beside one expert each: {freed} bytes of experts back to the host, {layers.DeviceLayers} of {deviceLayers} layers kept (capacities {string.Join(",", capacity)} then {string.Join(",", after)})");

                    // The next boundary under the same limit: the room taken stands, nothing taken or grown again.
                    context.BeginStep(1);
                    context.EndStep(1);
                    Check(caches.Select(c => c.Capacity).SequenceEqual(after) && layers.DeviceLayers == deviceLayers,
                        $"the next boundary keeps the caches as they gave ({string.Join(",", caches.Select(c => c.Capacity))} against {string.Join(",", after)}) and every layer");
                }
                else
                {
                    Check(layers.DeviceLayers < deviceLayers && freed == 0 && caches.Select(c => c.Capacity).SequenceEqual(capacity),
                        $"short {shortfall} bytes, more than the caches hold beside one expert each ({spare}): layers go back ({layers.DeviceLayers} of {deviceLayers} kept), the caches as they were ({freed} bytes given)");
                }
            }
        }
        finally
        {
            ComputeResources.ElasticExpertCaches = elastic;
            ComputeResources.GpuMemoryLimit = limit;
        }
    }

    internal static void HybridExpertsPlacedApart(Device device)
    {
        var target = PlacementDevice(device);
        var spec = HybridExpertSpec();
        float[] ids = [.. Enumerable.Range(0, 96).Select(i => (float)((i * 7 + 3) % spec.Vocabulary))];
        float[] Logits(DecoderBuildOptions options, bool cached)
        {
            using var model = spec.Build(null, options with { Device = target, Seed = 11 });
            model.Eval();
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            using var input = Tensor.From(ids, [1, ids.Length], target);
            if (!cached)
            {
                return model.Forward(input).ToArray();
            }

            using var context = new DecodingContext(target, 1, spec.MaxPositions);
            return model.ForwardCached(input, context).ToArray();
        }

        var expertsApart = new ExpertPlan("offload", true, 2, false, "the test's");
        foreach (bool cached in new[] { false, true })
        {
            var expected = Logits(new DecoderBuildOptions(), cached);
            foreach (var (what, options) in new (string, DecoderBuildOptions)[]
                     {
                         ("the experts held on the host, cold ones copied in", new DecoderBuildOptions { Experts = expertsApart, HostDevice = Device.Cpu }),
                         ("the experts held on the host, cold ones computed by the CPU", new DecoderBuildOptions { Experts = expertsApart with { ColdOnCpu = true }, HostDevice = Device.Cpu }),
                         ("the layers split, two on the device", new DecoderBuildOptions { DeviceLayers = 2, HostDevice = Device.Cpu }),
                         ("the layers split and the experts held on the host", new DecoderBuildOptions { DeviceLayers = 2, Experts = expertsApart, HostDevice = Device.Cpu }),
                     })
            {
                var got = Logits(options, cached);
                double worst = expected.Zip(got, (a, b) => Math.Abs(a - b) / (1 + Math.Abs(a))).Max();
                Check(got.Length == expected.Length && worst < 1e-5,
                    $"{what}, {(cached ? "the cached prompt" : "the plain pass")} of {ids.Length} tokens on {target}: the logits of every layer on the device (largest relative difference {worst:G3})");
            }
        }

        void Same(float[] expected, float[] got, string what)
        {
            double worst = expected.Zip(got, (a, b) => Math.Abs(a - b) / (1 + Math.Abs(a))).Max();
            Check(got.Length == expected.Length && worst < 1e-5, $"{what}: the logits of every layer on the device (largest relative difference {worst:G3})");
        }

        // Linear layers moved to the host between two steps of the prompt, as a placement that follows the memory moves them,
        // against every layer on the device fed the same two steps.
        int half = ids.Length / 2;
        float[] Halves(Sequential model, DecodingContext context, Action? between)
        {
            float[] Part(int from, int count)
            {
                using var scope = new TensorScope();
                using var input = Tensor.From(ids[from..(from + count)], [1, count], target);
                return model.ForwardCached(input, context).ToArray();
            }

            var first = Part(0, half);
            between?.Invoke();
            return [.. first, .. Part(half, ids.Length - half)];
        }

        float[] steps;
        using (var resident = spec.Build(null, new DecoderBuildOptions { Device = target, Seed = 11 }))
        using (Autograd.NoGrad())
        using (var context = new DecodingContext(target, 1, spec.MaxPositions))
        {
            resident.Eval();
            steps = Halves(resident, context, null);
        }

        using (var split = spec.Build(null, new DecoderBuildOptions { Device = target, Seed = 11, DeviceLayers = 3, HostDevice = Device.Cpu, Experts = expertsApart }))
        using (Autograd.NoGrad())
        using (var context = new DecodingContext(target, 1, spec.MaxPositions))
        {
            split.Eval();
            var layers = split.Descendants().OfType<DecoderBlock>().First().Layers ?? throw new InvalidOperationException("a split build has its layers' placement");
            var moved = Halves(split, context, () => layers.MoveTo(1, context));
            Check(split.Descendants().OfType<LinearAttentionMixer>().Skip(1).All(m => m.Conv!.Device == Device.Cpu && m.Norm!.Device == Device.Cpu),
                "the moved layers' mixers hold their own tensors on the host");
            Same(steps, moved, $"layers 1 and 2 moved to the host after {half} of the prompt's tokens");
        }

        // The whole model moved to the host, and back: the host's logits those of the model built there, the device's again
        // those of the model built on it.
        float[] Plain(Sequential model, Device on)
        {
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            using var input = Tensor.From(ids, [1, ids.Length], on);
            return model.Forward(input).ToArray();
        }

        var plain = Logits(new DecoderBuildOptions(), cached: false);
        float[] host;
        using (var built = spec.Build(null, new DecoderBuildOptions { Device = Device.Cpu, Seed = 11 }))
        {
            built.Eval();
            host = Plain(built, Device.Cpu);
        }

        using (var moved = spec.Build(null, new DecoderBuildOptions { Device = target, Seed = 11 }))
        {
            moved.Eval();
            moved.To(Device.Cpu);
            Same(host, Plain(moved, Device.Cpu), "the model moved to the host, against the model built there");
            moved.To(target);
            Same(plain, Plain(moved, target), "the model moved back to the device");
        }
    }

    internal static void HybridDecoderPaths(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        tiny.Dispose();
        var spec = HybridSpec(tokenizer.VocabularySize);
        using var model = spec.Build(null, new DecoderBuildOptions { Device = device, Seed = 5 });
        model.Eval();
        int vocabulary = tokenizer.VocabularySize;
        float[] ids = [3, 7, 1, 4, 2, 6, 5];

        // The blocks name their mixers.
        var blocks = model.Descendants().OfType<DecoderBlock>().ToArray();
        Check(blocks.Length == 3 && blocks[0].Mixer is LinearAttentionMixer && blocks[1].Mixer is CausalSelfAttention { OutputGate: not null } && blocks[2].Mixer is LinearAttentionMixer,
            "layers 0 and 2 mix by the linear mixer, layer 1 by attention with its output gate");
        Check(Throws<InvalidOperationException>(() => _ = blocks[0].Attention), "Attention refuses a linear block (read its Mixer)");
        Check(blocks[1].Attention.OutputGate is not null, "an attention block's Attention is as before");

        // The plain pass, the cached prompt and token-by-token steps.
        float[] Plain()
        {
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            using var input = Tensor.From(ids, [1, ids.Length], device);
            var logits = model.Forward(input).ToArray();
            return logits[^vocabulary..];
        }

        float[] Cached(int split)
        {
            using var context = new DecodingContext(device, 1, 64) { LastPositionOnly = true };
            using var noGrad = Autograd.NoGrad();
            float[] last = [];
            int done = 0;
            while (done < ids.Length)
            {
                int count = split == 0 ? ids.Length : done == 0 ? split : 1;
                using var scope = new TensorScope();
                using var input = Tensor.From(ids[done..(done + count)], [1, count], device);
                last = model.ForwardCached(input, context).ToArray()[^vocabulary..];
                done += count;
            }

            Check(context.StateBytes > 0 && context.CacheBytes > 0, "a cached pass holds the linear layers' state and the attention layer's cache");
            return last;
        }

        var plain = Plain();
        foreach (var (what, split) in new[] { ("the cached prompt", 0), ("a prompt then token by token", 3), ("token by token", 1) })
        {
            var cached = Cached(split);
            double worst = plain.Zip(cached, (a, b) => Math.Abs(a - b) / (1 + Math.Abs(a))).Max();
            Check(worst < 1e-4, $"{what}: the last position's logits match the plain pass's (largest relative difference {worst:G3})");
        }

        // The spec round-trips JSON; the memory estimate counts the state apart from the cache.
        var again = DecoderSpec.FromJson(spec.ToJson());
        Check(again.LinearMixer is { } m && m.ToJson().ToJsonString() == spec.LinearMixer!.ToJson().ToJsonString() && again.LinearLayers!.SequenceEqual(spec.LinearLayers!)
            && again.AttentionOutputGate, "the spec's linear mixer, linear layers and output gate round-trip JSON");
        var s = spec.LinearMixer!.Shape;
        int channels = 2 * s.KeyHeads * s.KeyDim + s.ValueHeads * s.ValueDim;
        long state = 2L * (4L * s.Heads * s.KeyDim * s.ValueDim + 4L * (spec.LinearMixer.ConvWidth - 1) * channels);
        Check(ModelMemory.StateBytes(spec) == state, $"the state estimate is two linear layers' ({ModelMemory.StateBytes(spec)}, expected {state})");
        long cacheOne = 2L * spec.KvHeads * 64 * spec.HeadDim * 4;
        Check(ModelMemory.KeyValueCacheBytes(spec, 64, KeyValueLayouts.For(KeyValueFormat.Float32)) == cacheOne, "the cache estimate counts the attention layer alone");

        // A kept context reuses a shared prompt through the state's snapshot: the same answers as a fresh generator's.
        var greedy = new GenerationOptions { Temperature = 0f, TopK = 1, NumPredict = 6, Seed = 0 };
        var keeping = new TextGenerator(model, tokenizer, 64) { KeepCache = true };
        string first = keeping.Generate("hello there", greedy).Text;
        string second = keeping.Generate("hello there friend", greedy).Text;
        var fresh = new TextGenerator(model, tokenizer, 64) { KeepCache = false };
        Check(fresh.Generate("hello there", greedy).Text == first && fresh.Generate("hello there friend", greedy).Text == second,
            $"a kept context's answers equal a fresh generator's ('{first}', '{second}')");
    }

    internal static void HybridDecoderPages(Device device)
    {
        var (tiny, tokenizer) = TinyLanguageModel(device, context: 64);
        tiny.Dispose();
        using var model = HybridSpec(tokenizer.VocabularySize).Build(null, new DecoderBuildOptions { Device = device, Seed = 7 });
        model.Eval();
        var greedy = new GenerationOptions { Temperature = 0f, TopK = 1, NumPredict = 5, Seed = 0 };
        string[] prompts = ["the quick brown fox", "the quick brown dog", "the quick red fox jumps", "a different start"];
        var fresh = new TextGenerator(model, tokenizer, 64) { KeepCache = false };
        var expected = prompts.Select(p => fresh.Generate(p, greedy).Text).ToArray();
        var shared = new TextGenerator(model, tokenizer, 64) { KeepCache = true, SharePrefix = true, PageTokens = 4 };
        for (int i = 0; i < prompts.Length; i++)
        {
            var (text, _, stats) = shared.Generate(prompts[i], greedy);
            Check(text == expected[i], $"through shared pages, prompt {i} ('{prompts[i]}') answers '{text}', a fresh generator '{expected[i]}'");
            if (i == 1)
            {
                Check(stats.CachedTokens > 0, $"the second prompt opens at a shared page with its state ({stats.CachedTokens} positions read from the pages)");
            }
        }

        Check(shared.PageStats is { Pages: > 0 }, "the pages are kept");
    }

    // ------------------------------------------------------------------ a plug-in's own token mixer

    // An in-projection to 2·C, a short causal convolution over the first C channels with its carry (the state contract's
    // "carry" kind), gated by sigmoid of the other C, and an out-projection: built from public pieces alone.
    private sealed class GatedConvMixer : Module, ITokenMixer, IStatefulModule
    {
        private readonly Linear _in;
        private readonly Tensor _conv;
        private readonly int _channels, _width;

        public GatedConvMixer(int width, int channels, int convWidth, Device device, Random random)
        {
            float[] Values(int count, float bound) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * bound)];
            (_channels, _width) = (channels, convWidth);
            Width = width;
            _in = Linear.FromWeights(Tensor.Persistent(Values(width * 2 * channels, 0.5f), [width, 2 * channels], device));
            Output = Linear.FromWeights(Tensor.Persistent(Values(channels * width, 0.5f), [channels, width], device));
            _conv = Tensor.Persistent(Values(channels * convWidth, 0.7f), [channels, convWidth], device);
            States = [new SequenceStateSpec("carry", [convWidth - 1, channels], SequenceStateKinds.CarryName)];
        }

        public int Width { get; }

        public Linear Output { get; }

        public IReadOnlyList<SequenceStateSpec> States { get; }

        public override IEnumerable<Module> Children() => [_in, Output];

        public override IEnumerable<Tensor> Parameters() => [.. base.Parameters(), _conv];

        protected override Tensor ForwardCore(Tensor input)
        {
            using var state = SequenceState.Create(States, input.Shape[0], input.Device);
            return Output.Forward(Mix(input, state));
        }

        public Tensor ForwardCached(Tensor input, DecodingContext context) => Output.Forward(MixedCached(input, context));

        public Tensor MixedCached(Tensor input, DecodingContext context) => Mix(input, context.StateFor(this, States));

        public long MoveTo(DecodingContext context, Device device) => context.MoveState(this, device);

        public long CachedBytes(DecodingContext context) => context.FindState(this)?.Bytes ?? 0;

        private Tensor Mix(Tensor x, SequenceState state)
        {
            var projected = _in.Forward(x);
            var a = projected.Narrow(2, 0, _channels).Contiguous();
            var b = projected.Narrow(2, _channels, _channels).Contiguous();
            var convolved = Tensor.CausalConv(a, _conv, null, state["carry"], ConvActivation.None);
            return convolved * b.Sigmoid();
        }
    }

    internal static void PluginTokenMixer(Device device)
    {
        var random = new Random(9);
        const int Width = 12, Channels = 10;
        var mixer = new GatedConvMixer(Width, Channels, 4, device, random);
        var feedForward = new FeedForward(Width, 20, gated: true, FeedForwardActivation.Silu, device: device, random: random);
        using var block = new DecoderBlock(new RMSNorm(Width, device: device), mixer, new RMSNorm(Width, device: device), feedForward);
        block.Eval();
        Check(ReferenceEquals(block.Mixer, mixer) && Throws<InvalidOperationException>(() => _ = block.Attention), "the block mixes by the plug-in's mixer");
        var x = Enumerable.Range(0, 2 * 9 * Width).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        float[] Plain()
        {
            using var noGrad = Autograd.NoGrad();
            using var scope = new TensorScope();
            using var input = Tensor.From(x, [2, 9, Width], device);
            return block.Forward(input).ToArray();
        }

        float[] Cached(int split)
        {
            using var context = new DecodingContext(device, 2, 16);
            using var noGrad = Autograd.NoGrad();
            var y = new float[x.Length];
            int done = 0;
            while (done < 9)
            {
                int count = split == 0 ? 9 : done == 0 ? split : 1;
                using var scope = new TensorScope();
                using var input = Tensor.From(Slice(x, 2, 9, Width, done, count), [2, count, Width], device);
                context.BeginStep(count);
                Place(block.ForwardCached(input, context).ToArray(), y, 2, 9, Width, done, count);
                context.EndStep(count);
                done += count;
            }

            Check(context.StateBytes == 4L * 2 * 3 * Channels, $"the mixer's carry is held for both sequences ({context.StateBytes} bytes)");
            return y;
        }

        var plain = Plain();
        foreach (var (what, split) in new[] { ("a cached prompt", 0), ("a prompt then token by token", 4), ("token by token", 1) })
        {
            var cached = Cached(split);
            double worst = plain.Zip(cached, (a, b) => Math.Abs(a - b) / (1 + Math.Abs(a))).Max();
            Check(worst < 1e-5, $"the plug-in's mixer, {what}: the block's outputs match its plain pass's (largest relative difference {worst:G3})");
        }
    }
}
