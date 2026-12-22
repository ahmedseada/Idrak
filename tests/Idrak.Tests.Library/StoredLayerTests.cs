// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Operations;
using Idrak.Abstraction.Types;
using Idrak.Audio;
using Idrak.Audio.Abstractions;
using Idrak.Audio.Layers;
using Idrak.Audio.Plugins.OpenVoice;
using Idrak.Audio.Plugins.Vits;
using Idrak.Gpu.Cuda;
using Idrak.Layers;
using Idrak.Models;

// Layers read from a checkpoint kept as stored (StoredLayers loaded to speak): a bias, a layer norm's gain and shift, a
// group's scale and shift, a convolution's filters and bias read through their type where the operations use them (the
// bits of their float32 values: widening is exact), and tiny VITS, HiFi-GAN and OpenVoice models loaded from bfloat16 and
// float16 checkpoints against the same values in float32.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] StoredLayerGroup =
    [
        ("stored layers: the input's gradient through a frozen weight kept as stored (float16, bfloat16, float8 e4m3 and e5m2, float32's rows, and through the device's gradient product every GGUF block type, int8's rows and int8; on CUDA, Vulkan and HIP q4_0, q8_0, q4_k and q6_k on the device's own kernel, and the types read a value at a time on rows of whole pattern blocks through its own gradient kernel where it takes them, StoredGradientTakes, never the CPU's; HIP's also their rows of 40, whole words, by its plan of 8 values a pattern) is float64's dy · W of its stored values, and a LoRA adapter's gradients on the layer before it are float64's; short LoRA runs over a float16 checkpoint and over q8_0 and q4_0 projections lower the loss", StoredInputGradient),
        ("stored layers: a bias (added, and under gelu), a layer norm's gain and shift, a group's scale and shift, a convolution's and a transposed convolution's filters and bias, and a GRU's weights and candidate bias kept as stored in every built-in type of one value a block give their float32 values' bits (each implicit product, the depthwise kernels and the composed path; a device's GRU within float32's sums), on every device", StoredOperandsInLayers),
        ("stored layers: tiny HiFi-GAN, VITS and OpenVoice models loaded from bfloat16 and float16 checkpoints keep their filters, biases, norms and linear weights as stored and speak as the same values in float32 do: HiFi-GAN bit for bit where both run one lane (within float32's rounding on HIP, whose stored lane sums in its own order), VITS and OpenVoice through their stored products", StoredModelsSpeak),
        ("stored layers: a decoding step's output projection and a feed-forward block's down projection (q4_k, q8_0; 1 and 3 rows) with their residual addition and the next RMS norm (Linear.StoredAddRmsNorm, FeedForward.DownAddNorm) run as one StoredMatMulAddRmsNorm call where the device offers it (CUDA; Vulkan with its memory model) and give the composition's sum and norm within the products' rounding, the norm that of its own sum; the CPU and a device without the pass leave the composition to the caller", StoredProjectionNorms),
        ("stored layers: on CUDA, the register-blocked and register-tiled products over a B kept as stored (bfloat16, float16, float8 e4m3; each candidate forced, and the measured one): unsplit, the input's gradient through a frozen weight gives the gradient kernel's bits and a product by a stored B (as stored and transposed) the thread-an-output kernel's; the register-tiled with their depth split, and the gradient of fewer rows than the blocked tiles take over a deep W (measured against the gradient kernel), within float64's products", StoredTilesOnCuda),
    ];

    internal static void StoredInputGradient(Device device)
    {
        const int Rows = 5, In = 40, Out = 24, Rank = 4;
        const float Scale = 0.5f;
        var random = new Random(23);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        static double Worst(float[] got, double[] want)
        {
            double top = want.Select(Math.Abs).DefaultIfEmpty(0).Max(), worst = 0;
            for (int i = 0; i < want.Length; i++)
            {
                worst = Math.Max(worst, Math.Abs(got[i] - want[i]) / Math.Max(1e-6, top));
            }

            return worst;
        }

        // The types read a value at a time on rows of 40 values (the device's product of a B kept as stored, but on HIP, whose
        // gradient kernel reads rows of whole words that are not whole pattern blocks by the plan of 8 values a pattern,
        // HipTypePlan.For) and of 64 (the device's gradient product where its own kernel takes them, StoredGradientTakes);
        // every GGUF block type, int8's rows and int8 (the device's gradient product) on
        // rows of whole units: 64 values, 256 for the 256-value blocks. Every one on the CPU; on CUDA, Vulkan and HIP the types read a value
        // at a time and the four GGUF types the device's own gradient kernel is checked on (the others share its generator, their
        // reading proven by the stored products' tests, and the CPU run covers the operation over every type).
        (IElementType Type, int Hidden, bool Gpu)[] types =
        [
            (F16.Type, 40, true), (BF16.Type, 40, true), (F8E4M3.Type, 40, true), (F8E5M2.Type, 40, true), (F32.Type, 40, true),
            (F16.Type, 64, true), (BF16.Type, 64, true), (F8E4M3.Type, 64, true), (F8E5M2.Type, 64, true),
            (Idrak.Types.Q4_0.Type, 64, true), (Idrak.Types.Q4_1.Type, 64, false), (Idrak.Types.Q5_0.Type, 64, false), (Idrak.Types.Q5_1.Type, 64, false),
            (Idrak.Types.Q8_0.Type, 64, true), (Idrak.Types.IQ4_NL.Type, 64, false), (Idrak.Types.MXFP4.Type, 64, false), (Idrak.Types.Q2_K.Type, 256, false),
            (Idrak.Types.Q3_K.Type, 256, false), (Idrak.Types.Q4_K.Type, 256, true), (Idrak.Types.Q5_K.Type, 256, false), (Idrak.Types.Q6_K.Type, 256, true),
            (Idrak.Types.IQ4_XS.Type, 256, false), (Idrak.Types.IQ3_S.Type, 256, false), (Idrak.Types.IQ2_XXS.Type, 256, false), (Idrak.Types.TQ2_0.Type, 256, false),
            (I8.Type.ForRow(64), 64, false), (I8.Type, 40, false),
        ];
        foreach (var (type, hidden, _) in types.Where(t => t.Gpu || device.Type == DeviceType.Cpu))
        {
            // W [Out, hidden] as stored, its values as the type reads them back (the reference's).
            var bytes = new byte[type.ByteCount(Out * hidden)];
            type.Write(Values(Out * hidden), bytes);
            var w = new double[Out * hidden];
            type.Read(bytes, w);
            float[] r = Values(Rows * Out);
            using var frozen = Linear.FromStored(Tensor.Stored(type, bytes, [Out, hidden], device));

            // dx = dy · W.
            float[] xv = Values(Rows * hidden);
            using (var x = Tensor.From(xv, [Rows, hidden], device, requiresGrad: true))
            using (var dy = Tensor.From(r, [Rows, Out], device))
            {
                // CUDA's, Vulkan's and HIP's own gradient product over the common GGUF types they read: no host fallback. A type
                // read a value at a time takes the gradient product where the device's own kernel takes it (on a device that is
                // not the CPU and reads the type, its rows of 64: whole pattern blocks; on HIP its rows of 40 too), else the
                // product of a B kept as stored.
                bool own = device.Type is DeviceType.Cuda or DeviceType.Vulkan or DeviceType.Hip && type.Name is "q4_0" or "q8_0" or "q4_k" or "q6_k"
                           && device.Backend.Reads(type.Description);
                bool perElement = type.Name is "float16" or "bfloat16" or "float8_e4m3" or "float8_e5m2";
                bool takes = perElement && device.Backend.StoredGradientTakes(frozen.Stored!.Storage, Rows, Out, hidden);
                Check(!perElement || takes == (device.Type != DeviceType.Cpu && (hidden == 64 || device.Type == DeviceType.Hip) && device.Backend.Reads(type.Description)),
                    $"{type.Name} rows of {hidden}: {device}'s own gradient kernel {(takes ? "takes" : "does not take")} them");
                long fallbacks = 0, gradients = 0;
                using (var trace = Kernels.Trace(device.Backend))
                {
                    frozen.Forward(x).Backward(dy);
                    fallbacks = trace.HostCallsByOperation.GetValueOrDefault(nameof(Ops.StoredGradient));
                    gradients = trace.Calls(Ops.StoredGradient);
                }

                Check(!(own || takes) || fallbacks == 0, $"{type.Name}: the input's gradient on {device}'s own kernel, {fallbacks} host fallbacks");
                Check(!perElement || gradients == (takes ? 1 : 0), $"{type.Name} rows of {hidden}: {gradients} gradient products where {(takes ? "the device's own kernel takes one" : "the product of a B kept as stored computes it")}");
                var dx = new double[Rows * hidden];
                for (int i = 0; i < Rows; i++)
                {
                    for (int c = 0; c < hidden; c++)
                    {
                        double sum = 0;
                        for (int j = 0; j < Out; j++)
                        {
                            sum += (double)r[i * Out + j] * w[j * hidden + c];
                        }

                        dx[i * hidden + c] = sum;
                    }
                }

                double worst = Worst(x.Grad!.ToArray(), dx);
                Check(worst < 1e-5, $"{type.Name}: dx against float64's dy · W within 1e-5 ({worst:G3})");
            }

            // A LoRA adapter on the layer before the frozen one: h = x · W1 + s · (x · A) · B, y = h · Wᵀ.
            float[] x1 = Values(Rows * In), w1 = Values(In * hidden), av = Values(In * Rank), bv = Values(Rank * hidden);
            using var first = Linear.FromWeights(Tensor.Persistent(w1, [In, hidden], device, requiresGrad: false));
            var a = Tensor.Persistent(av, [In, Rank], device, requiresGrad: true);
            var bb = Tensor.Persistent(bv, [Rank, hidden], device, requiresGrad: true);
            first.Adapter = new LoraAdapter(a, bb, Rank, Scale);
            using (var input = Tensor.From(x1, [Rows, In], device))
            using (var dy = Tensor.From(r, [Rows, Out], device))
            {
                frozen.Forward(first.Forward(input)).Backward(dy);
                // dh = dy · W; dB = s · (x · A)ᵀ · dh; dA = s · xᵀ · (dh · Bᵀ).
                var dh = new double[Rows * hidden];
                var xa = new double[Rows * Rank];
                for (int i = 0; i < Rows; i++)
                {
                    for (int c = 0; c < hidden; c++)
                    {
                        double sum = 0;
                        for (int j = 0; j < Out; j++)
                        {
                            sum += (double)r[i * Out + j] * w[j * hidden + c];
                        }

                        dh[i * hidden + c] = sum;
                    }

                    for (int q = 0; q < Rank; q++)
                    {
                        double sum = 0;
                        for (int c = 0; c < In; c++)
                        {
                            sum += (double)x1[i * In + c] * av[c * Rank + q];
                        }

                        xa[i * Rank + q] = sum;
                    }
                }

                var dB = new double[Rank * hidden];
                var dA = new double[In * Rank];
                for (int q = 0; q < Rank; q++)
                {
                    for (int c = 0; c < hidden; c++)
                    {
                        double sum = 0;
                        for (int i = 0; i < Rows; i++)
                        {
                            sum += xa[i * Rank + q] * dh[i * hidden + c];
                        }

                        dB[q * hidden + c] = Scale * sum;
                    }
                }

                for (int c = 0; c < In; c++)
                {
                    for (int q = 0; q < Rank; q++)
                    {
                        double sum = 0;
                        for (int i = 0; i < Rows; i++)
                        {
                            double back = 0;
                            for (int h = 0; h < hidden; h++)
                            {
                                back += dh[i * hidden + h] * bv[q * hidden + h];
                            }

                            sum += x1[i * In + c] * back;
                        }

                        dA[c * Rank + q] = Scale * sum;
                    }
                }

                double worstA = Worst(a.Grad!.ToArray(), dA), worstB = Worst(bb.Grad!.ToArray(), dB);
                Check(worstA < 1e-5 && worstB < 1e-5, $"{type.Name}: the adapter's gradients through the frozen stored layer within 1e-5 of float64's (A {worstA:G3}, B {worstB:G3})");
            }
        }

        // Short LoRA runs over TinyLlama's attention and feed-forward projections kept as stored in q8_0 and in q4_0 (as a
        // GGUF file of those types keeps them), frozen: the loss falls.
        foreach (var blockType in new[] { Idrak.Types.Q8_0.Type, Idrak.Types.Q4_0.Type })
        {
            using var model = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, Families = Idrak.Text.Plugins.BuiltInFamilies.All });
            int kept = 0;
            foreach (var linear in model.Network.Descendants().OfType<Linear>().Where(l => l.TiedTo is null && l.InFeatures % 32 == 0).ToList())
            {
                // W [out, in] from the layer's [in, out] values (a float32 weight's, or as the CPU keeps a float32 checkpoint's),
                // written as the type stores it.
                var values = ((Idrak.Abstraction.Modules.ILinearLayer)linear).WeightValues();
                var rowsFirst = new float[values.Length];
                for (int c = 0; c < linear.InFeatures; c++)
                {
                    for (int o = 0; o < linear.OutFeatures; o++)
                    {
                        rowsFirst[o * linear.InFeatures + c] = values[c * linear.OutFeatures + o];
                    }
                }

                var stored = new byte[blockType.ByteCount(rowsFirst.Length)];
                blockType.Write(rowsFirst, stored);
                linear.HoldStored(Tensor.Stored(blockType, stored, [linear.OutFeatures, linear.InFeatures], device));
                kept++;
            }

            var tokensRandom = new Random(4);
            var sequences = Enumerable.Range(0, 4).Select(_ =>
            {
                int[] tokens = [.. Enumerable.Range(0, 12).Select(i => (i * 37 + tokensRandom.Next(3)) % 250)];
                return new Idrak.Text.Abstractions.TrainingSequence(tokens, [.. tokens.Select(_ => true)]);
            }).ToList();
            var options = new Idrak.Text.FineTuningOptions
            {
                Rank = 4, Alpha = 8, LearningRate = 2e-2f, Epochs = 15, BatchTokens = 256, WarmupFraction = 0f, Seed = 5, Targets = ["q", "k", "v", "o"],
            };
            float before = Idrak.Text.FineTuner.Evaluate(model, sequences);
            Idrak.Text.FineTuner.Train(model, sequences, null, options);
            float after = Idrak.Text.FineTuner.Evaluate(model, sequences);
            Check(kept > 0 && model.Network.Descendants().OfType<Linear>().Count(l => l.Stored is { } w && w.Type.Name == blockType.Name) == kept && after < before * 0.8f,
                $"a LoRA run over {kept} projections kept as stored {blockType.Name}: loss {before:F3} → {after:F3}");
        }

        // A short LoRA run over a float16 checkpoint (every projection kept as stored, frozen): the loss falls.
        string half = Float16Copy(TinyLlama);
        try
        {
            using var model = PretrainedModel.Load(half, new PretrainedOptions { Device = device, Families = Idrak.Text.Plugins.BuiltInFamilies.All });
            var tokensRandom = new Random(4);
            var sequences = Enumerable.Range(0, 4).Select(_ =>
            {
                int[] tokens = [.. Enumerable.Range(0, 12).Select(i => (i * 37 + tokensRandom.Next(3)) % 500)];
                return new Idrak.Text.Abstractions.TrainingSequence(tokens, [.. tokens.Select(_ => true)]);
            }).ToList();
            var options = new Idrak.Text.FineTuningOptions
            {
                Rank = 4, Alpha = 8, LearningRate = 2e-2f, Epochs = 15, BatchTokens = 256, WarmupFraction = 0f, Seed = 5, Targets = ["q", "k", "v", "o"],
            };
            float before = Idrak.Text.FineTuner.Evaluate(model, sequences);
            Idrak.Text.FineTuner.Train(model, sequences, null, options);
            float after = Idrak.Text.FineTuner.Evaluate(model, sequences);
            Check(model.Network.Descendants().OfType<Linear>().Count(l => l.Stored is { } kept && kept.Type.Name == F16.Type.Name) > 0 && after < before * 0.8f,
                $"a LoRA run over float16 projections kept as stored: loss {before:F3} → {after:F3}");
        }
        finally
        {
            Directory.Delete(half, recursive: true);
        }
    }

    // Linear.StoredAddRmsNorm and FeedForward.DownAddNorm (a decoder block's residual and next norm) against the layers then
    // Tensor.AddRmsNormAffine: one device call each where the device offers the pass (its measured lane: the fused pass or
    // the product then the norm, each within the products' rounding of the composition), none where it does not.
    internal static void StoredProjectionNorms(Device device)
    {
        var random = new Random(43);
        const int Dim = 256, Hidden = 512;
        const float Eps = 1e-6f;
        int offered = 0, cases = 0;
        float[] Values(int count, float bound, float shift = 0f) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2 - 1) * bound + shift)];
        static float Most(float[] a, float[] b) => a.Zip(b, (p, q) => MathF.Abs(p - q)).Max();
        foreach (var type in new IElementType[] { Idrak.Types.Q4_K.Type, Idrak.Types.Q8_0.Type })
        {
            using var block = new FeedForward(StoredLinear(type, Values(Hidden * Dim, 0.3f), Hidden, Dim, device), StoredLinear(type, Values(Hidden * Dim, 0.3f), Hidden, Dim, device),
                StoredLinear(type, Values(Dim * Hidden, 0.3f), Dim, Hidden, device), FeedForwardActivation.Silu);
            using var output = StoredLinear(type, Values(Dim * Dim, 0.3f), Dim, Dim, device);
            using var norm = RMSNorm.FromWeights(Tensor.From(Values(Dim, 0.5f, 1f), [Dim], device), Eps);
            foreach (int m in new[] { 1, 3 })
            {
                using var noGrad = Autograd.NoGrad();
                using var scope = new TensorScope();
                var input = Tensor.From(Values(m * Dim, 1f), [1, m, Dim], device);
                var residual = Tensor.From(Values(m * Dim, 2f), [1, m, Dim], device);
                string what = $"{type.Name}, {m} rows";
                var (sum, normalized) = Tensor.AddRmsNormAffine(residual, block.Forward(input), norm.Gain, Eps, 0f);
                var (projectedSum, projectedNormalized) = Tensor.AddRmsNormAffine(residual, output.Forward(input), norm.Gain, Eps, 0f);
                bool downOffered = Linear.StoredAddNormOffered(block.Down, m, device), outputOffered = Linear.StoredAddNormOffered(output, m, device);
                (Tensor Sum, Tensor Normalized)? fused, projected;
                long calls;
                using (var trace = Kernels.Trace(device.Backend))
                {
                    fused = block.DownAddNorm(input, residual, norm) is { } down ? (down.Sum, down.Normalized) : null;   // (no readers: no digits)
                    projected = Linear.StoredAddRmsNorm(input, output, residual, norm);
                    calls = trace.Calls(Ops.StoredMatMulAddRmsNorm);
                }

                Check(device.Type != DeviceType.Cpu || !downOffered && !outputOffered, $"{what}: the CPU offers no residual and norm pass");
                Check(fused.HasValue == downOffered && projected.HasValue == outputOffered && calls == (downOffered ? 1 : 0) + (outputOffered ? 1 : 0),
                    $"{what}: offered {downOffered} and {outputOffered}, ran {fused.HasValue} and {projected.HasValue}, {calls} StoredMatMulAddRmsNorm calls");
                foreach (var (got, expectedSum, expectedNormalized, name) in new[] { (fused, sum, normalized, "down"), (projected, projectedSum, projectedNormalized, "output") })
                {
                    if (got is not { } pass)
                    {
                        continue;
                    }

                    var (s, e, n, en) = (pass.Sum.ToArray(), expectedSum.ToArray(), pass.Normalized.ToArray(), expectedNormalized.ToArray());
                    float scale = Math.Max(e.Max(MathF.Abs), 1f), normScale = Math.Max(en.Max(MathF.Abs), 1f);
                    Check(pass.Sum.Shape.SequenceEqual(residual.Shape) && pass.Normalized.Shape.SequenceEqual(residual.Shape), $"{what}, {name}: the residual's shape");
                    Check(Most(s, e) <= 1e-2f * scale && Most(n, en) <= 1e-2f * normScale,
                        $"{what}, {name}: the composition's sum and norm within the products' rounding (largest differences {Most(s, e)} and {Most(n, en)}, values to {scale} and {normScale})");
                    var own = pass.Sum.RmsNormAffine(norm.Gain, Eps, 0f).ToArray();
                    Check(Most(n, own) <= 1e-5f * normScale, $"{what}, {name}: the norm of its own sum (largest difference {Most(n, own)})");
                    offered++;
                }

                cases++;
                Idrak.Tests.Runner.TestRunner.Progressed();
            }
        }

        Check(cases == 4, $"{cases} shapes run");
        Console.WriteLine($"  {cases} shapes: {offered} passes on {device.Backend.Name}'s StoredMatMulAddRmsNorm, the rest composed by the caller");
    }

    // Whether two tensors hold the same bits (0 and -0 told apart).
    private static bool SameBits(Tensor a, Tensor b) => a.Shape.SequenceEqual(b.Shape) && SameBits(a.ToArray(), b.ToArray());

    internal static void StoredOperandsInLayers(Device device)
    {
        var random = new Random(23);
        int checkedTypes = 0, onDevice = 0, vulkanOps = 0;
        foreach (var type in BuiltInTypes.All.Types.Where(t => t.Unwritable is null && !CpuBackend.WideValues(t) && t.Native != NativeKind.Float32 && t.Description.UnitValues == 1))
        {
            using var noGrad = Autograd.NoGrad();
            // On CUDA a type of a per-element read runs every stored operation on the device (its stored operands' kernels):
            // no host call but the expected results' own.
            bool deviceReads = device.Type == DeviceType.Cuda && DescribedPlan.ElementRead(type.Description) is { } read && PtxKernels.StoredFilters(read);
            long hostCalls = 0;
            var made = new List<Tensor>();
            try
            {
                float[] Draw(int n, double low, double high) => [.. Enumerable.Range(0, n).Select(_ => (float)(low + random.NextDouble() * (high - low)))];

                // The operand kept as `type` on the device, and its values (the type's own read) as float32 on the device and the host.
                (Tensor Stored, Tensor Values, Tensor Host) Kept(float[] values, int[] shape)
                {
                    var stored = Tensor.Stored(type, values, shape, device);
                    var exact = stored.ToArray();
                    var result = (stored, Tensor.From(exact, shape, device), Tensor.From(exact, shape, Device.Cpu));
                    made.AddRange([result.Item1, result.Item2, result.Item3]);
                    return result;
                }

                Tensor On(Tensor t)
                {
                    made.Add(t);
                    return t;
                }

                // The device's result over the stored operands against its result over their float32 values, or the host's
                // where the device reads the stored type on the host. Vulkan reads a bias, a layer norm's gain and shift, a
                // group's scale and shift and a convolution's filters through their type where its reader reads it a value at
                // a time (`vulkanReads`): there the float32 values' bits with no host call.
                void Same(Func<Tensor> stored, Tensor expected, Func<Tensor> host, string what, bool vulkanReads = false)
                {
                    long before = device.Backend.HostCalls;
                    var got = stored();
                    long calls = device.Backend.HostCalls - before;
                    hostCalls += calls;
                    made.AddRange([got, expected]);
                    if (vulkanReads && device.Backend is Idrak.Gpu.Vulkan.VulkanBackend vulkan && vulkan.ReadsOperand(type.Description))
                    {
                        vulkanOps++;
                        Check(SameBits(got, expected) && calls == 0, $"{type.Name}: {what}: on Vulkan {(SameBits(got, expected) ? "" : "not the float32 operands' bits, ")}{calls} host calls");
                        return;
                    }

                    if (SameBits(got, expected))
                    {
                        return;
                    }

                    var onHost = On(host());
                    string Differ()
                    {
                        float[] g = got.ToArray(), e = expected.ToArray(), h = onHost.ToArray();
                        for (int i = 0; i < g.Length; i++)
                        {
                            if (BitConverter.SingleToInt32Bits(g[i]) != BitConverter.SingleToInt32Bits(e[i]))
                            {
                                return $" (element {i}: {BitConverter.SingleToInt32Bits(g[i]):x8}, expected {BitConverter.SingleToInt32Bits(e[i]):x8}, the host's {BitConverter.SingleToInt32Bits(h[i]):x8})";
                            }
                        }

                        return "";
                    }

                    Check(device.Type != DeviceType.Cpu && SameBits(got, onHost), $"{type.Name}: {what}: not the float32 operands' bits{Differ()}");
                }

                foreach (int cols in new[] { 37, 512 })
                {
                    const int Rows = 3;
                    var xs = Draw(Rows * cols, -2, 2);
                    var x = On(Tensor.From(xs, [Rows, cols], device));
                    var hx = On(Tensor.From(xs, [Rows, cols], Device.Cpu));
                    var bias = Kept(Draw(cols, -1.5, 1.5), [cols]);
                    var gamma = Kept(Draw(cols, -0.5, 1.5), [cols]);
                    var beta = Kept(Draw(cols, -1, 1), [cols]);
                    Same(() => x + bias.Stored, x + bias.Values, () => hx + bias.Host, $"[{Rows}, {cols}] + a stored bias", vulkanReads: true);
                    Same(() => x.BiasGelu(bias.Stored), x.BiasGelu(bias.Values), () => hx.BiasGelu(bias.Host), $"[{Rows}, {cols}] gelu(x + a stored bias)", vulkanReads: true);
                    Same(() => x.LayerNormFused(gamma.Stored, beta.Stored, 1e-5f), x.LayerNormFused(gamma.Values, beta.Values, 1e-5f),
                        () => hx.LayerNormFused(gamma.Host, beta.Host, 1e-5f), $"[{Rows}, {cols}] layer norm, stored gain and shift", vulkanReads: true);
                    Same(() => x.LayerNormFused(gamma.Stored, beta.Values, 1e-5f), x.LayerNormFused(gamma.Values, beta.Values, 1e-5f),
                        () => hx.LayerNormFused(gamma.Host, beta.Host, 1e-5f), $"[{Rows}, {cols}] layer norm, stored gain", vulkanReads: true);
                    Same(() => x.LayerNormFused(gamma.Values, beta.Stored, 1e-5f), x.LayerNormFused(gamma.Values, beta.Values, 1e-5f),
                        () => hx.LayerNormFused(gamma.Host, beta.Host, 1e-5f), $"[{Rows}, {cols}] layer norm, stored shift", vulkanReads: true);
                }

                // A group's scale and shift: [2, 5, 7] by channel.
                {
                    var xs = Draw(2 * 5 * 7, -2, 2);
                    var x = On(Tensor.From(xs, [2, 5, 7], device));
                    var hx = On(Tensor.From(xs, [2, 5, 7], Device.Cpu));
                    var scale = Kept(Draw(5, 0.25, 2), [5]);
                    var shift = Kept(Draw(5, -1, 1), [5]);
                    Same(() => x.GroupAffine(scale.Values, shift.Stored, 5, 7), x.GroupAffine(scale.Values, shift.Values, 5, 7),
                        () => hx.GroupAffine(scale.Host, shift.Host, 5, 7), "a group's stored shift", vulkanReads: true);
                    Same(() => x.GroupAffine(scale.Stored, shift.Stored, 5, 7), x.GroupAffine(scale.Values, shift.Values, 5, 7),
                        () => hx.GroupAffine(scale.Host, shift.Host, 5, 7), "a group's stored scale and shift", vulkanReads: true);
                    Same(() => x.GroupAffine(scale.Stored, null, 5, 7), x.GroupAffine(scale.Values, null, 5, 7),
                        () => hx.GroupAffine(scale.Host, null, 5, 7), "a group's stored scale", vulkanReads: true);
                }

                // Convolutions: over time (dilated), depthwise, grouped, and 2-D with stride; no bias, a float32 bias, a stored
                // one; with and without an activation. On CUDA and Vulkan each implicit kernel forced in turn (the same sum's order).
                foreach (var (n, c, h, w, f, kh, kw, sh, sw, ph, pw, dh, dw, groups) in new[]
                {
                    (2, 6, 1, 17, 8, 1, 3, 1, 1, 0, 2, 1, 2, 1), (2, 6, 1, 19, 6, 1, 5, 1, 1, 0, 2, 1, 1, 6), (1, 6, 1, 15, 4, 1, 3, 1, 1, 0, 1, 1, 1, 2),
                    (1, 3, 9, 10, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1),
                })
                {
                    var g = new ConvGeometry(n, c, h, w, kh, kw, sh, sw, ph, pw) { DH = dh, DW = dw };
                    int patch = c / groups * kh * kw;
                    var xs = Draw(n * c * h * w, -2, 2);
                    var x = On(Tensor.From(xs, [n, c, h, w], device));
                    var hx = On(Tensor.From(xs, [n, c, h, w], Device.Cpu));
                    var filters = Kept(Draw(f * patch, -1, 1), [f, patch]);
                    var convBias = Kept(Draw(f, -1, 1), [f]);
                    foreach (int biasKind in new[] { 0, 1, 2 })
                    {
                        foreach (var activation in new[] { ConvActivation.None, ConvActivation.Relu })
                        {
                            Tensor? Bias(int kind, bool host) => kind switch { 0 => null, 1 => host ? convBias.Host : convBias.Values, _ => host ? convBias.Host : convBias.Stored };
                            string what = $"convolution {c}->{f} {h}x{w} k{kh}x{kw} s{sh} d{dh}x{dw} g{groups}, bias {biasKind}, {activation}";
                            foreach (int? path in device.Type is DeviceType.Cuda || device.Kind is "vulkan" ? new int?[] { 1, 2, 3 } : new int?[] { null })
                            {
                                if (path == 3 && groups != c)
                                {
                                    continue;
                                }

                                try
                                {
                                    (CudaBackend.ConvolutionPath, Idrak.Gpu.Vulkan.VulkanBackend.ConvolutionPath) = (path, path);
                                    Same(() => x.Convolution(filters.Stored, Bias(biasKind, false), g, groups, activation),
                                        x.Convolution(filters.Values, biasKind == 2 ? convBias.Values : Bias(biasKind, false), g, groups, activation),
                                        () => hx.Convolution(filters.Host, Bias(biasKind, true), g, groups, activation), $"{what}, path {path}", vulkanReads: true);
                                }
                                finally
                                {
                                    (CudaBackend.ConvolutionPath, Idrak.Gpu.Vulkan.VulkanBackend.ConvolutionPath) = (null, null);
                                }
                            }
                        }
                    }

                    // The transposed convolution (an upsampler's): x [n, f, OH, OW] to [n, c, h, w], its filters [f, patch], bias [c].
                    var ys = Draw(n * f * g.OH * g.OW, -2, 2);
                    var y = On(Tensor.From(ys, [n, f, g.OH, g.OW], device));
                    var hy = On(Tensor.From(ys, [n, f, g.OH, g.OW], Device.Cpu));
                    var upBias = Kept(Draw(c, -1, 1), [c]);
                    foreach (int? path in device.Type is DeviceType.Cuda || device.Kind is "vulkan" ? new int?[] { 1, 2, 3 } : new int?[] { null })
                    {
                        if (path == 3 && groups != c)
                        {
                            continue;
                        }

                        try
                        {
                            (CudaBackend.ConvolutionPath, Idrak.Gpu.Vulkan.VulkanBackend.ConvolutionPath) = (path, path);
                            Same(() => y.ConvolutionTranspose(filters.Stored, upBias.Stored, g, groups), y.ConvolutionTranspose(filters.Values, upBias.Values, g, groups),
                                () => hy.ConvolutionTranspose(filters.Host, upBias.Host, g, groups), $"transposed convolution {f}->{c} k{kh}x{kw} s{sw} g{groups}, path {path}", vulkanReads: true);
                        }
                        finally
                        {
                            (CudaBackend.ConvolutionPath, Idrak.Gpu.Vulkan.VulkanBackend.ConvolutionPath) = (null, null);
                        }
                    }
                }

                // A product over a B kept as stored (a recurrent layer's weights), [k, n] and transposed [n, k], two in a batch,
                // with beta 0 and 1: the float32 values' bits where the device reads the type (each output's terms in order).
                foreach (bool transB in new[] { false, true })
                {
                    const int Batch = 2, M = 3, K = 37, N = 20;
                    var bs = Draw(Batch * K * N, -1, 1);
                    var b = Kept(bs, transB ? [Batch, N, K] : [Batch, K, N]);
                    var a = On(Tensor.From(Draw(Batch * M * K, -1, 1), [Batch, M, K], device));
                    foreach (float beta in new[] { 0f, 1f })
                    {
                        var start = Draw(Batch * M * N, -1, 1);
                        var got = On(Tensor.From(start, [Batch, M, N], device));
                        var expected = On(Tensor.From(start, [Batch, M, N], device));
                        long before = device.Backend.HostCalls;
                        device.Backend.BatchedMatMul(a.Storage, b.Stored.Storage, got.Storage, Batch, M, N, K, false, transB, beta);
                        long calls = device.Backend.HostCalls - before;
                        device.Backend.BatchedMatMul(a.Storage, b.Values.Storage, expected.Storage, Batch, M, N, K, false, transB, beta);
                        bool reads = device.Backend is Idrak.Gpu.Vulkan.VulkanBackend vulkan && vulkan.ReadsOperand(type.Description);
                        float apart = Relative(expected.ToArray(), got.ToArray());
                        Check(reads ? SameBits(got, expected) && calls == 0 : apart <= 1e-5f,
                            $"{type.Name}: a product over a stored B{(transB ? "ᵀ" : "")}, beta {beta}: {apart:E3} of the peak apart, {calls} host calls");
                        vulkanOps += reads ? 1 : 0;
                    }
                }

                // A GRU's weights and candidate bias kept as stored (a reference encoder's), against the same values as float32
                // loaded by LoadGateWeights: the CPU's bits; a device's within float32's sums (its fused sequence kernels sum
                // the recurrent product in slices, the stored weights' products a term at a time).
                {
                    const int Inputs = 12, Hidden = 8, Size = 3 * Hidden;
                    float[] TypeValues(float[] v)
                    {
                        var bytes = new byte[type.ByteCount(v.Length)];
                        type.Write(v, bytes);
                        type.Read(bytes, v);
                        return v;
                    }

                    byte[] Bytes(float[] v)
                    {
                        var bytes = new byte[type.ByteCount(v.Length)];
                        type.Write(v, bytes);
                        return bytes;
                    }

                    float[] Transposed(float[] v, int rows, int columns)
                    {
                        var t = new float[v.Length];
                        for (int r = 0; r < rows; r++)
                        {
                            for (int c = 0; c < columns; c++)
                            {
                                t[c * rows + r] = v[r * columns + c];
                            }
                        }

                        return t;
                    }

                    float[] ih = TypeValues(Draw(Inputs * Size, -0.5, 0.5)), hh = TypeValues(Draw(Hidden * Size, -0.5, 0.5));   // [inputs, size], [hidden, size]
                    float[] biasIh = TypeValues(Draw(Size, -0.5, 0.5)), biasHh = TypeValues(Draw(Size, -0.5, 0.5));
                    using var keptGru = new Idrak.Layers.GRU(Inputs, Hidden, true, false, 1, candidateBias: true, device);
                    using var plainGru = new Idrak.Layers.GRU(Inputs, Hidden, true, false, 1, candidateBias: true, device);
                    keptGru.KeepGateWeights(0, false, Tensor.Stored(type, ih, [Inputs, Size], device), Tensor.Stored(type, hh, [Hidden, Size], device),
                        new StoredValues(type, Bytes(biasIh), "bias_ih"), new StoredValues(type, Bytes(biasHh), "bias_hh"), Tensor.Stored(type, biasHh.AsSpan(2 * Hidden), [Hidden], device));
                    plainGru.LoadGateWeights(0, false, Transposed(ih, Inputs, Size), Transposed(hh, Hidden, Size), biasIh, biasHh);
                    var xs = Draw(2 * 5 * Inputs, -1, 1);
                    var gx = On(Tensor.From(xs, [2, 5, Inputs], device));
                    long before = device.Backend.HostCalls;
                    Tensor got;
                    using (var trace = Idrak.Abstraction.Operations.Kernels.Trace(device.Backend))
                    {
                        got = On(keptGru.Forward(gx));
                        long products = trace.HostCallsByOperation.GetValueOrDefault("BatchedMatMul");
                        Check(device.Backend is not Idrak.Gpu.Vulkan.VulkanBackend vulkan || !vulkan.ReadsOperand(type.Description) || products == 0,
                            $"{type.Name}: a GRU's stored weights read by Vulkan's product ({products} products through the host)");
                    }

                    hostCalls += device.Backend.HostCalls - before;
                    var expected = On(plainGru.Forward(gx));
                    float apart = Relative(expected.ToArray(), got.ToArray());
                    Check(SameBits(got, expected) || device.Type != DeviceType.Cpu && apart <= 1e-5f, $"{type.Name}: a GRU over stored weights: {apart:E3} of the peak from the float32 weights'");
                }

                Check(!deviceReads || hostCalls == 0, $"{type.Name}: {hostCalls} host calls over stored operands the device reads");
                onDevice += deviceReads ? 1 : 0;
                checkedTypes++;
            }
            finally
            {
                foreach (var t in made)
                {
                    t.Dispose();
                }
            }
        }

        Check(checkedTypes >= 8 && (device.Type != DeviceType.Cuda || onDevice >= 4), $"only {checkedTypes} types checked, {onDevice} on the device");
        Check(device.Backend is not Idrak.Gpu.Vulkan.VulkanBackend || vulkanOps >= 8 * 8, $"only {vulkanOps} stored operations read by Vulkan's own kernels");
        Console.WriteLine($"  {checkedTypes} types: stored biases, norms, groups and filters give the float32 values' bits{(device.Type == DeviceType.Cuda ? $" ({onDevice} read by the device's own kernels)" : "")}"
            + (device.Backend is Idrak.Gpu.Vulkan.VulkanBackend ? $" ({vulkanOps} operations read by Vulkan's own kernels, no host call)" : ""));
    }

    internal static void StoredModelsSpeak(Device device)
    {
        string folder = TempFolder("stored-layers");
        try
        {
            foreach (var (dtype, type) in new (string, IElementType)[] { ("BF16", BF16.Type), ("F16", F16.Type) })
            {
                StoredHifiGan(device, folder, dtype, type);
                StoredVits(device, folder, dtype, type);
                StoredOpenVoice(device, folder, dtype, type);
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // `source` (a float32 safetensors file) written twice under `folder`: as `type` (typed/) and as float32 of the values
    // `type` gives (twin/), each beside the files `beside` names.
    private static (string Typed, string Twin) TypedAndTwin(string folder, string what, string source, string dtype, IElementType type, params string[] beside)
    {
        string typed = Path.Combine(folder, what, dtype, "typed"), twin = Path.Combine(folder, what, dtype, "twin");
        foreach (string target in new[] { typed, twin })
        {
            Directory.CreateDirectory(target);
            File.Copy(source, Path.Combine(target, "model.safetensors"), overwrite: true);
            foreach (string file in beside)
            {
                File.Copy(file, Path.Combine(target, Path.GetFileName(file)), overwrite: true);
            }
        }

        RewriteSafetensors(Path.Combine(typed, "model.safetensors"), dtype, type);
        RewriteSafetensors(Path.Combine(twin, "model.safetensors"), dtype, type, asFloat32: (_, _) => true);
        return (typed, twin);
    }

    // The largest difference of two outputs over their largest magnitude.
    private static float Relative(float[] expected, float[] actual)
    {
        float peak = 1e-12f, worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            peak = Math.Max(peak, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }

        return worst / peak;
    }

    private static void StoredHifiGan(Device device, string folder, string dtype, IElementType type)
    {
        var random = new Random(9);
        var config = new HifiGanVocoderConfig { Mels = 4, SamplingRate = 800, UpsampleInitialChannel = 8, UpsampleRates = [2, 2], UpsampleKernelSizes = [4, 4], ResblockKernelSizes = [3], ResblockDilationSizes = [[1, 3]] };
        using var store = new TensorDictionary();
        DrawLayer(store, random, "conv_pre", [8, 4, 7]);
        for (int i = 0; i < 2; i++)
        {
            DrawLayer(store, random, $"upsampler.{i}", [8 >> i, 8 >> (i + 1), 4], biasRows: 8 >> (i + 1));
            for (int d = 0; d < 2; d++)
            {
                DrawLayer(store, random, $"resblocks.{i}.convs1.{d}", [8 >> (i + 1), 8 >> (i + 1), 3], normed: d == 1);
                DrawLayer(store, random, $"resblocks.{i}.convs2.{d}", [8 >> (i + 1), 8 >> (i + 1), 3]);
            }
        }

        DrawLayer(store, random, "conv_post", [1, 2, 7]);
        store.Add("mean", [4], [0.1f, -0.2f, 0.3f, 0.5f]);
        store.Add("scale", [4], [1.5f, 0.5f, 2f, 1f]);
        string source = Path.Combine(folder, "hifigan.safetensors");
        SafeTensorsWriter.Write(source, store.Names.Select(n => (n, store.ShapeOf(n), store.Read(n))));
        var (typed, twin) = TypedAndTwin(folder, "hifigan", source, dtype, type);
        using var typedStore = SafeTensorsReader.Open(typed);
        using var twinStore = SafeTensorsReader.Open(twin);
        var typedLayers = new StoredLayers(typedStore, device);
        Check(typedLayers.KeptAsStored("conv_pre.weight") && !new StoredLayers(typedStore, device, trainable: true).KeptAsStored("conv_pre.weight"),
            $"{dtype}: kept as stored to speak, a float32 master copy to train");
        using (var conv = typedLayers.Conv("conv_pre", 4, 8, 7, 3))
        {
            Check(conv.Weight.Type == type && conv.Bias?.Type == type, $"{dtype}: a convolution's filters and bias kept as {type.Name}, not {conv.Weight.Type.Name} and {conv.Bias?.Type.Name}");
        }

        using var typedVocoder = HifiGanVocoder.FromStored(typedLayers, "", config);
        using var twinVocoder = HifiGanVocoder.FromStored(new StoredLayers(twinStore, device), "", config);
        float[] mel = [.. Enumerable.Range(0, 30 * 4).Select(_ => random.NextSingle() * 4 - 6)];
        using var logMel = Tensor.From(mel, [30, 4], Device.Cpu);
        try
        {
            CudaBackend.ConvolutionPath = device.Type == DeviceType.Cuda ? 1 : null;   // on CUDA, one implicit kernel for both
            var got = typedVocoder.Synthesize(logMel, device).Samples;
            var expected = twinVocoder.Synthesize(logMel, device).Samples;

            // Bit for bit where both run the same lane: the CPU's, CUDA's one implicit kernel forced above, Vulkan's. HIP
            // reads stored filters in their own lane, which sums in another order than its float32 one: there the samples
            // agree within float32's rounding (this file's bound for a stored lane against the float32 product).
            bool ownLane = device.Backend is Idrak.Gpu.Hip.HipBackend;
            float apart = Relative(expected, got);
            Check(ownLane ? apart <= 1e-5f : SameBits(got, expected),
                $"{dtype}: HiFi-GAN's samples differ from the float32 twin's by {apart:E3} of the peak ({(ownLane ? "within 1E-5 asked: the stored lane's own order" : "bit for bit asked")})");
        }
        finally
        {
            CudaBackend.ConvolutionPath = null;
        }

        var measured = typedVocoder.Synthesize(logMel, device).Samples;
        var measuredTwin = twinVocoder.Synthesize(logMel, device).Samples;
        Console.WriteLine($"  {dtype} HiFi-GAN: {(device.Backend is Idrak.Gpu.Hip.HipBackend ? "within float32's rounding (HIP's stored lane)" : "bit for bit")} with one kernel forced; each measured choice: {Relative(measuredTwin, measured):E3} of the peak apart");
    }

    private static void StoredVits(Device device, string folder, string dtype, IElementType type)
    {
        string fixture = TinyVits;
        var (typed, twin) = TypedAndTwin(folder, "vits", Path.Combine(fixture, "model.safetensors"), dtype, type,
            Path.Combine(fixture, "config.json"), Path.Combine(fixture, "vocab.json"));
        float[] Speak(string path, out int[] durations)
        {
            using var tensors = SafeTensorsReader.Open(path);
            var config = JsonNode.Parse(File.ReadAllText(Path.Combine(path, "config.json")))!.AsObject();
            var checkpoint = new SpeechSynthesisCheckpoint(VitsSpeechFamily.Architecture, config, tensors, path, () => SafeTensorsReader.Open(path), []);
            using var synthesizer = (VitsSynthesizer)new VitsSpeechFamily().Read(checkpoint, new SpeechSynthesisLoadOptions { Device = device });
            var (audio, spoken) = synthesizer.Synthesize(synthesizer.Tokenizer.Encode("abc ab cab"), new SpeechSynthesisOptions { NoiseScale = 0, DurationNoiseScale = 0 });
            durations = spoken;
            return audio.Samples;
        }

        using (var tensors = SafeTensorsReader.Open(typed))
        {
            var layers = new StoredLayers(tensors, device);
            using var q = layers.Linear("text_encoder.encoder.layers.0.attention.q_proj", 32, 32);
            Check(q.Stored is { } w && w.Type == type && q.Bias!.Type == type, $"{dtype}: VITS's linear weight and bias kept as stored");
            using var norm = layers.Norm("text_encoder.encoder.layers.0.layer_norm", 32, 1e-5f);
            Check(norm.Gamma.Type == type && norm.Beta.Type == type, $"{dtype}: VITS's layer norm kept as stored");
        }

        var got = Speak(typed, out var gotDurations);
        var expected = Speak(twin, out var expectedDurations);
        float apart = got.Length == expected.Length ? Relative(expected, got) : float.NaN;
        Check(gotDurations.SequenceEqual(expectedDurations) && apart <= 1e-3f, $"{dtype}: VITS's durations [{string.Join(",", gotDurations)}] against [{string.Join(",", expectedDurations)}], samples {apart:E3} of the peak apart");
        Console.WriteLine($"  {dtype} VITS: the same durations, samples {apart:E3} of the peak apart{(SameBits(got, expected) ? " (bit for bit)" : "")}");
    }

    private static void StoredOpenVoice(Device device, string folder, string dtype, IElementType type)
    {
        string fixture = TinyOpenVoice;
        var (typed, twin) = TypedAndTwin(folder, "openvoice", Path.Combine(fixture, "model.safetensors"), dtype, type, Path.Combine(fixture, "config.json"));
        var (source, clips) = OpenVoiceInputs();
        (float[] Embedding, float[] Converted) Convert(string path)
        {
            using var tensors = SafeTensorsReader.Open(path);
            var config = JsonNode.Parse(File.ReadAllText(Path.Combine(path, "config.json")))!.AsObject();
            var converter = new OpenVoiceFamily().Read(new VoiceConverterCheckpoint(config, tensors, path, []), new VoiceConverterLoadOptions { Device = device });
            try
            {
                var embedding = converter.Embed(clips);
                return (embedding, converter.Convert(source, embedding, new VoiceConversionOptions { Tau = 0, Seed = 1 }).Samples);
            }
            finally
            {
                (converter as IDisposable)?.Dispose();
            }
        }

        using (var tensors = SafeTensorsReader.Open(typed))
        {
            // The reference encoder's GRU reads its weights and candidate bias kept as stored (OpenVoiceReferenceEncoder: all
            // three kept as stored), through OpenVoice's names, which give the stored types.
            var layers = new StoredLayers(OpenVoiceTensors.Over(tensors), device);
            Check(layers.KeptAsStored("ref_enc.gru.weight_ih_l0") && layers.KeptAsStored("ref_enc.gru.weight_hh_l0") && layers.KeptAsStored("ref_enc.gru.bias_hh_l0")
                && layers.KeptTransposed("ref_enc.gru.weight_hh_l0") is var hh && hh.Type == type && hh.Shape[0] == layers.Shape("ref_enc.gru.weight_hh_l0")[1],
                $"{dtype}: OpenVoice's GRU weights kept as stored");
        }

        var (gotEmbedding, got) = Convert(typed);
        var (expectedEmbedding, expected) = Convert(twin);
        float embeddingApart = Relative(expectedEmbedding, gotEmbedding), apart = got.Length == expected.Length ? Relative(expected, got) : float.NaN;
        Check(embeddingApart <= 1e-3f && apart <= 1e-3f, $"{dtype}: OpenVoice's embedding {embeddingApart:E3} and converted samples {apart:E3} of the peak apart");
        Console.WriteLine($"  {dtype} OpenVoice: embedding {embeddingApart:E3}, converted samples {apart:E3} of the peak apart{(SameBits(got, expected) ? " (bit for bit)" : "")}");
    }

    // CUDA's register-blocked tiles over a stored B (CudaBackend.StoredTiles): the gradient dx += dy · W and the product
    // a · B (B as stored, then transposed) on each tile forced, and on the measured one, against the kernels they replace
    // (the gradient kernel, the thread-an-output product: StoredTilesOff), bit for bit, and float64's within 1e-5.
    internal static void StoredTilesOnCuda(Device device)
    {
        if (device.Type != DeviceType.Cuda)
        {
            Skip($"{device} is not a CUDA device");
            return;
        }

        const int M = 96, N = 80, K = 128;
        var random = new Random(29);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        var backend = device.Backend;
        foreach (var type in new IElementType[] { BF16.Type, F16.Type, F8E4M3.Type })
        {
            // W [N, K] as stored; its values as the type reads them (the reference's).
            var bytes = new byte[type.ByteCount(N * K)];
            type.Write(Values(N * K), bytes);
            var w = new double[N * K];
            type.Read(bytes, w);
            using var stored = Tensor.Stored(type, bytes, [N, K], device);
            float[] dyValues = Values(M * N), dxValues = Values(M * K), aValues = Values(M * N), bValues = Values(M * K);

            // dx += dy · W: dy [rows, depth], dx [rows, K], W [depth, K] as stored.
            float[] GradientOf(Tensor weight, float[] dyOf, float[] dxOf, int rows, int depth, bool tilesOff, int? tile)
            {
                CudaBackend.StoredTilesOff = tilesOff;
                CudaBackend.ForcedStoredTile = tile;
                try
                {
                    using var dy = Tensor.From(dyOf, [rows, depth], device);
                    using var dx = Tensor.From(dxOf, [rows, K], device);
                    Check(backend.StoredGradientTakes(weight.Storage, rows, depth, K), $"{type.Name}: CUDA's own kernels take the gradient of {rows} rows ({(tilesOff ? "the gradient kernel" : "the tiles")})");
                    backend.StoredGradient(dy.Storage, weight.Storage, dx.Storage, rows, depth, K);
                    return dx.ToArray();
                }
                finally
                {
                    (CudaBackend.StoredTilesOff, CudaBackend.ForcedStoredTile) = (false, null);
                }
            }

            float[] Gradient(bool tilesOff, int? tile) => GradientOf(stored, dyValues, dxValues, M, N, tilesOff, tile);

            // c = a · W ([M, N] · [N, K]) and c = b · Wᵀ ([M, K] · [K, N]), W as stored.
            float[] Product(bool transposed, bool tilesOff, int? tile)
            {
                CudaBackend.StoredTilesOff = tilesOff;
                CudaBackend.ForcedStoredTile = tile;
                try
                {
                    using var a = transposed ? Tensor.From(bValues, [M, K], device) : Tensor.From(aValues, [M, N], device);
                    using var c = Tensor.Empty(transposed ? [M, N] : [M, K], device);
                    if (transposed)
                    {
                        backend.BatchedMatMul(a.Storage, stored.Storage, c.Storage, 1, M, N, K, false, true, 0f);
                    }
                    else
                    {
                        backend.BatchedMatMul(a.Storage, stored.Storage, c.Storage, 1, M, K, N, false, false, 0f);
                    }

                    return c.ToArray();
                }
                finally
                {
                    (CudaBackend.StoredTilesOff, CudaBackend.ForcedStoredTile) = (false, null);
                }
            }

            static bool Same(float[] x, float[] y) => x.Length == y.Length && x.Zip(y).All(p => BitConverter.SingleToUInt32Bits(p.First) == BitConverter.SingleToUInt32Bits(p.Second));
            double Apart(float[] got, Func<int, double> want)
            {
                double top = 0, worst = 0;
                for (int i = 0; i < got.Length; i++)
                {
                    top = Math.Max(top, Math.Abs(want(i)));
                }

                for (int i = 0; i < got.Length; i++)
                {
                    worst = Math.Max(worst, Math.Abs(got[i] - want(i)) / Math.Max(1e-6, top));
                }

                return worst;
            }

            // The candidates forced in turn: the register-blocked tiles (64, 128), the register-tiled shapes unsplit (1000 + 100 ·
            // shape + 1, neither operand transposed), and the measured one (which may split: Same or within the bound); the
            // register-tiled shapes with their depth split in 2 and 4 (within the bound).
            int?[] all = [128, 64, .. Enumerable.Range(0, Idrak.Gpu.Cuda.PtxKernels.GemmTiles.Length).Select(shape => (int?)(1000 + 100 * shape + 1)), null];
            int[] split = [.. Enumerable.Range(0, Idrak.Gpu.Cuda.PtxKernels.GemmTiles.Length).SelectMany(shape => new[] { 1000 + 100 * shape + 2, 1000 + 100 * shape + 4 })];
            const double Bound = 1e-5;
            double GradientApart(float[] got, float[] dyOf, float[] dxOf, double[] wOf, int depth) => Apart(got, i =>
            {
                int row = i / K, column = i % K;
                double sum = dxOf[i];
                for (int j = 0; j < depth; j++)
                {
                    sum += (double)dyOf[row * depth + j] * wOf[j * K + column];
                }

                return sum;
            });

            float[] kernel = Gradient(tilesOff: true, null);
            foreach (int? tile in all)
            {
                var got = Gradient(false, tile);
                Check(Same(got, kernel) || tile is null && GradientApart(got, dyValues, dxValues, w, N) < Bound,
                    $"{type.Name}: the gradient on the tiles ({tile?.ToString() ?? "measured"}) gives the gradient kernel's bits{(tile is null ? " or is within the bound" : "")}");
            }

            foreach (int tile in split)
            {
                double apart = GradientApart(Gradient(false, tile), dyValues, dxValues, w, N);
                Check(apart < Bound, $"{type.Name}: the gradient on the tiles, its depth split ({tile}), against float64's dx + dy · W within {Bound} ({apart:G3})");
            }

            double gradientApart = GradientApart(kernel, dyValues, dxValues, w, N);
            Check(gradientApart < Bound, $"{type.Name}: the gradient against float64's dx + dy · W within {Bound} ({gradientApart:G3})");

            // Fewer rows of dy than the blocked tiles take over a deep W (GradientSplit, a head's last rows of a chunk): the
            // gradient kernel, the register-tiled shapes unsplit (its bits) and split (within the bound), and the measured one.
            const int Few = 24, Deep = 512;
            var deepBytes = new byte[type.ByteCount(Deep * K)];
            type.Write(Values(Deep * K), deepBytes);
            var wDeep = new double[Deep * K];
            type.Read(deepBytes, wDeep);
            using var deep = Tensor.Stored(type, deepBytes, [Deep, K], device);
            float[] fewDy = Values(Few * Deep), fewDx = Values(Few * K);
            float[] fewKernel = GradientOf(deep, fewDy, fewDx, Few, Deep, tilesOff: true, null);
            double fewApart = GradientApart(fewKernel, fewDy, fewDx, wDeep, Deep);
            Check(fewApart < Bound, $"{type.Name}: {Few} rows' gradient by the gradient kernel against float64's within {Bound} ({fewApart:G3})");
            for (int shape = 0; shape < Idrak.Gpu.Cuda.PtxKernels.GemmTiles.Length; shape++)
            {
                Check(Same(GradientOf(deep, fewDy, fewDx, Few, Deep, false, 1000 + 100 * shape + 1), fewKernel),
                    $"{type.Name}: {Few} rows' gradient on the register-tiled shape {shape} unsplit gives the gradient kernel's bits");
                foreach (int splits in new[] { 4, 16 })
                {
                    double apart = GradientApart(GradientOf(deep, fewDy, fewDx, Few, Deep, false, 1000 + 100 * shape + splits), fewDy, fewDx, wDeep, Deep);
                    Check(apart < Bound, $"{type.Name}: {Few} rows' gradient on the register-tiled shape {shape}, its depth in {splits} splits, within {Bound} ({apart:G3})");
                }
            }

            var fewMeasured = GradientOf(deep, fewDy, fewDx, Few, Deep, false, null);
            double measuredApart = GradientApart(fewMeasured, fewDy, fewDx, wDeep, Deep);
            Check(Same(fewMeasured, fewKernel) || measuredApart < Bound, $"{type.Name}: {Few} rows' measured gradient is the gradient kernel's bits or within {Bound} ({measuredApart:G3})");
            foreach (bool transposed in new[] { false, true })
            {
                float[] thread = Product(transposed, tilesOff: true, null);
                double ProductApart(float[] got) => Apart(got, i =>
                {
                    double sum = 0;
                    if (transposed)
                    {
                        int row = i / N, column = i % N;
                        for (int j = 0; j < K; j++)
                        {
                            sum += (double)bValues[row * K + j] * w[column * K + j];
                        }
                    }
                    else
                    {
                        int row = i / K, column = i % K;
                        for (int j = 0; j < N; j++)
                        {
                            sum += (double)aValues[row * N + j] * w[j * K + column];
                        }
                    }

                    return sum;
                });

                foreach (int? tile in transposed ? new int?[] { 128, 64, null } : all)
                {
                    var got = Product(transposed, false, tile);
                    Check(Same(got, thread) || tile is null && ProductApart(got) < Bound,
                        $"{type.Name}: the product{(transposed ? " by Wᵀ" : "")} on the tiles ({tile?.ToString() ?? "measured"}) gives the thread-an-output kernel's bits{(tile is null ? " or is within the bound" : "")}");
                }

                foreach (int tile in transposed ? [] : split)
                {
                    double apart = ProductApart(Product(transposed, false, tile));
                    Check(apart < Bound, $"{type.Name}: the product on the tiles, its depth split ({tile}), against float64's within {Bound} ({apart:G3})");
                }

                double productApart = Apart(thread, i =>
                {
                    double sum = 0;
                    if (transposed)
                    {
                        int row = i / N, column = i % N;
                        for (int j = 0; j < K; j++)
                        {
                            sum += (double)bValues[row * K + j] * w[column * K + j];
                        }
                    }
                    else
                    {
                        int row = i / K, column = i % K;
                        for (int j = 0; j < N; j++)
                        {
                            sum += (double)aValues[row * N + j] * w[j * K + column];
                        }
                    }

                    return sum;
                });
                Check(productApart < 1e-5, $"{type.Name}: the product{(transposed ? " by Wᵀ" : "")} against float64's within 1e-5 ({productApart:G3})");
            }
        }
    }
}
