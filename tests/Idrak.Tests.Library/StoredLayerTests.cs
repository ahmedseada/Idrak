// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Abstraction.Types;
using Idrak.Audio;
using Idrak.Audio.Abstractions;
using Idrak.Audio.Layers;
using Idrak.Audio.Plugins.OpenVoice;
using Idrak.Audio.Plugins.Vits;
using Idrak.Gpu.Cuda;
using Idrak.Models;

// Layers read from a checkpoint kept as stored (StoredLayers loaded to speak): a bias, a layer norm's gain and shift, a
// group's scale and shift, a convolution's filters and bias read through their type where the operations use them (the
// bits of their float32 values: widening is exact), and tiny VITS, HiFi-GAN and OpenVoice models loaded from bfloat16 and
// float16 checkpoints against the same values in float32.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] StoredLayerGroup =
    [
        ("stored layers: a bias (added, and under gelu), a layer norm's gain and shift, a group's scale and shift, a convolution's and a transposed convolution's filters and bias, and a GRU's weights and candidate bias kept as stored in every built-in type of one value a block give their float32 values' bits (each implicit product, the depthwise kernels and the composed path; a device's GRU within float32's sums), on every device", StoredOperandsInLayers),
        ("stored layers: tiny HiFi-GAN, VITS and OpenVoice models loaded from bfloat16 and float16 checkpoints keep their filters, biases, norms and linear weights as stored and speak as the same values in float32 do: HiFi-GAN bit for bit, VITS and OpenVoice through their stored products", StoredModelsSpeak),
    ];

    // Whether two tensors hold the same bits (0 and -0 told apart).
    private static bool SameBits(Tensor a, Tensor b) => a.Shape.SequenceEqual(b.Shape) && SameBits(a.ToArray(), b.ToArray());

    internal static void StoredOperandsInLayers(Device device)
    {
        var random = new Random(23);
        int checkedTypes = 0, onDevice = 0;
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
                // where the device reads the stored type on the host.
                void Same(Func<Tensor> stored, Tensor expected, Func<Tensor> host, string what)
                {
                    long before = device.Backend.HostCalls;
                    var got = stored();
                    hostCalls += device.Backend.HostCalls - before;
                    made.AddRange([got, expected]);
                    if (SameBits(got, expected))
                    {
                        return;
                    }

                    var onHost = On(host());
                    Check(device.Type != DeviceType.Cpu && SameBits(got, onHost), $"{type.Name}: {what}: not the float32 operands' bits");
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
                    Same(() => x + bias.Stored, x + bias.Values, () => hx + bias.Host, $"[{Rows}, {cols}] + a stored bias");
                    Same(() => x.BiasGelu(bias.Stored), x.BiasGelu(bias.Values), () => hx.BiasGelu(bias.Host), $"[{Rows}, {cols}] gelu(x + a stored bias)");
                    Same(() => x.LayerNormFused(gamma.Stored, beta.Stored, 1e-5f), x.LayerNormFused(gamma.Values, beta.Values, 1e-5f),
                        () => hx.LayerNormFused(gamma.Host, beta.Host, 1e-5f), $"[{Rows}, {cols}] layer norm, stored gain and shift");
                    Same(() => x.LayerNormFused(gamma.Stored, beta.Values, 1e-5f), x.LayerNormFused(gamma.Values, beta.Values, 1e-5f),
                        () => hx.LayerNormFused(gamma.Host, beta.Host, 1e-5f), $"[{Rows}, {cols}] layer norm, stored gain");
                    Same(() => x.LayerNormFused(gamma.Values, beta.Stored, 1e-5f), x.LayerNormFused(gamma.Values, beta.Values, 1e-5f),
                        () => hx.LayerNormFused(gamma.Host, beta.Host, 1e-5f), $"[{Rows}, {cols}] layer norm, stored shift");
                }

                // A group's scale and shift: [2, 5, 7] by channel.
                {
                    var xs = Draw(2 * 5 * 7, -2, 2);
                    var x = On(Tensor.From(xs, [2, 5, 7], device));
                    var hx = On(Tensor.From(xs, [2, 5, 7], Device.Cpu));
                    var scale = Kept(Draw(5, 0.25, 2), [5]);
                    var shift = Kept(Draw(5, -1, 1), [5]);
                    Same(() => x.GroupAffine(scale.Values, shift.Stored, 5, 7), x.GroupAffine(scale.Values, shift.Values, 5, 7),
                        () => hx.GroupAffine(scale.Host, shift.Host, 5, 7), "a group's stored shift");
                    Same(() => x.GroupAffine(scale.Stored, shift.Stored, 5, 7), x.GroupAffine(scale.Values, shift.Values, 5, 7),
                        () => hx.GroupAffine(scale.Host, shift.Host, 5, 7), "a group's stored scale and shift");
                    Same(() => x.GroupAffine(scale.Stored, null, 5, 7), x.GroupAffine(scale.Values, null, 5, 7),
                        () => hx.GroupAffine(scale.Host, null, 5, 7), "a group's stored scale");
                }

                // Convolutions: over time (dilated), depthwise, grouped, and 2-D with stride; no bias, a float32 bias, a stored
                // one; with and without an activation. On CUDA each implicit kernel forced in turn (the same sum's order).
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
                            foreach (int? path in device.Type == DeviceType.Cuda ? new int?[] { 1, 2, 3 } : new int?[] { null })
                            {
                                if (path == 3 && groups != c)
                                {
                                    continue;
                                }

                                try
                                {
                                    CudaBackend.ConvolutionPath = path;
                                    Same(() => x.Convolution(filters.Stored, Bias(biasKind, false), g, groups, activation),
                                        x.Convolution(filters.Values, biasKind == 2 ? convBias.Values : Bias(biasKind, false), g, groups, activation),
                                        () => hx.Convolution(filters.Host, Bias(biasKind, true), g, groups, activation), $"{what}, path {path}");
                                }
                                finally
                                {
                                    CudaBackend.ConvolutionPath = null;
                                }
                            }
                        }
                    }

                    // The transposed convolution (an upsampler's): x [n, f, OH, OW] to [n, c, h, w], its filters [f, patch], bias [c].
                    var ys = Draw(n * f * g.OH * g.OW, -2, 2);
                    var y = On(Tensor.From(ys, [n, f, g.OH, g.OW], device));
                    var hy = On(Tensor.From(ys, [n, f, g.OH, g.OW], Device.Cpu));
                    var upBias = Kept(Draw(c, -1, 1), [c]);
                    foreach (int? path in device.Type == DeviceType.Cuda ? new int?[] { 1, 2, 3 } : new int?[] { null })
                    {
                        if (path == 3 && groups != c)
                        {
                            continue;
                        }

                        try
                        {
                            CudaBackend.ConvolutionPath = path;
                            Same(() => y.ConvolutionTranspose(filters.Stored, upBias.Stored, g, groups), y.ConvolutionTranspose(filters.Values, upBias.Values, g, groups),
                                () => hy.ConvolutionTranspose(filters.Host, upBias.Host, g, groups), $"transposed convolution {f}->{c} k{kh}x{kw} s{sw} g{groups}, path {path}");
                        }
                        finally
                        {
                            CudaBackend.ConvolutionPath = null;
                        }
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
                    var got = On(keptGru.Forward(gx));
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
        Console.WriteLine($"  {checkedTypes} types: stored biases, norms, groups and filters give the float32 values' bits{(device.Type == DeviceType.Cuda ? $" ({onDevice} read by the device's own kernels)" : "")}");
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
            Check(SameBits(got, expected), $"{dtype}: HiFi-GAN's samples differ from the float32 twin's by {Relative(expected, got):E3} of the peak");
        }
        finally
        {
            CudaBackend.ConvolutionPath = null;
        }

        var measured = typedVocoder.Synthesize(logMel, device).Samples;
        var measuredTwin = twinVocoder.Synthesize(logMel, device).Samples;
        Console.WriteLine($"  {dtype} HiFi-GAN: bit for bit with one kernel forced; each measured choice: {Relative(measuredTwin, measured):E3} of the peak apart");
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
}
