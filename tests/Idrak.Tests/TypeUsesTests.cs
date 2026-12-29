// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Retrieval;
using Idrak.Abstraction.Training;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models.Abstractions;
using Idrak.Networking.Abstractions;

// Every use of an element type takes any registered one: an app's type as weights, key/value cache, experts, a tied
// embedding, activations, optimizer moments, vectors and gradients on the wire, against the float32 values decoded from it.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] TypeUsesGroup =
    [
        ("type uses: the built-in floats' encoders give their conversions' codes bit for bit (subnormals, rounding ties, saturation, NaN)", BuiltInEncoders),
        ("type uses: a type an app defines (8 values in 7 bytes with a scale) as the weights, key/value cache, experts and tied embedding of a tiny model generates the text of the float32 values decoded from it, in a fraction of their memory", AppTypeModels),
        ("type uses: experts kept in an app's type and placed apart move in that type and give the resident experts' outputs bit for bit", AppTypeExpertCache),
        ("type uses: names take any type (a cache of one or two types, weight rules, optimizer moments, gradient compression, plain integers scaled), and a type without an encoder is refused naming it and the missing part", TypeNames),
        ("type uses: activations held in an app's type give the gradients of their decoded values bit for bit; vectors held in it search as their decoded values, also after saving", TypedActivationsAndVectors),
        ("type uses: Adam's moments in bfloat16 follow float32 AdamW within its rounding, in an app's type they still train, and their state saves and loads unchanged", StoredOptimizerMoments),
    ];

    // Each row of `dim` values through the type: filled up to whole blocks with zeros, encoded and decoded.
    private static float[] Rounded(ElementType type, float[] values, int dim)
    {
        var all = (float[])values.Clone();
        var row = new float[type.RowValues(dim)];
        var bytes = new byte[type.ByteCount(row.Length)];
        for (int r = 0; r < all.Length / dim; r++)
        {
            Array.Clear(row);
            all.AsSpan(r * dim, dim).CopyTo(row);
            type.Encode(row, bytes);
            type.Decode(bytes, row);
            row.AsSpan(0, dim).CopyTo(all.AsSpan(r * dim, dim));
        }

        return all;
    }

    private static void BuiltInEncoders(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(BuiltInEncoders)))
        {
            return;
        }

        var random = new Random(5);
        var values = new List<float>
        {
            0f, -0f, 1f, -1f, 448f, 449f, 464f, 480f, 57344f, 61440f, 65504f, 65520f, 1e-8f, -1e-8f, float.Epsilon, 1.17549435e-38f, 5.96e-8f, 2.98e-8f,
            1.953125e-3f, 9.765625e-4f, float.PositiveInfinity, float.NegativeInfinity, float.NaN, float.MaxValue, -float.MaxValue,
        };
        for (int i = 0; i < 4000; i++)
        {
            values.Add(BitConverter.Int32BitsToSingle(random.Next()) * (random.Next(2) == 0 ? 1f : -1f));
        }

        for (int i = 0; i < 400; i++)
        {
            values.Add(BitConverter.Int32BitsToSingle((random.Next() & ~0xFFFF) | 0x8000));          // bfloat16's ties
            values.Add(BitConverter.Int32BitsToSingle((random.Next() & ~0x1FFF) | 0x1000));          // float16's
            values.Add(BitConverter.Int32BitsToSingle((random.Next(0x3000_0000, 0x4400_0000) & ~0xFFFFF) | 0x80000));   // fp8's, in range
        }

        foreach (var type in new[] { ElementType.Float32, ElementType.BFloat16, ElementType.Float16, ElementType.Float8E4M3, ElementType.Float8E5M2 })
        {
            Check(type.Encoder is { Encodes: true }, $"{type.Name} has an encoder");
            int count = values.Count / type.BlockSize * type.BlockSize;
            var source = values.Take(count).ToArray();
            byte[] byProgram = new byte[type.ByteCount(count)], byConversion = new byte[byProgram.Length];
            type.Encoder!.Encode(source, byProgram);
            type.Encode(source, byConversion);
            float[] a = new float[count], b = new float[count];
            type.Decode(byProgram, a);
            type.Decode(byConversion, b);
            int bad = Enumerable.Range(0, count).FirstOrDefault(i => !(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]) || float.IsNaN(a[i]) && float.IsNaN(b[i])), -1);
            int at = Math.Max(bad, 0);
            Check(bad < 0, string.Create(CultureInfo.InvariantCulture, $"{type.Name}: {source[at]:R} encodes to {a[at]:R} by its program, {b[at]:R} by its conversion"));
        }
    }

    // Float32 keys and values rounded through the type as they are written: the cache of the float32 values decoded from it.
    private sealed class RoundingLayout(ElementType type) : KeyValueLayout
    {
        public int Writes { get; private set; }

        public override string Name => "test-rounded-" + type.Name;

        public override int RowWidth(int headDim) => headDim;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Writes++;
            WriteRows(Through(keys), cache.Keys, position);
            WriteRows(Through(values), cache.Values, position);
        }

        public override Tensor Expand(KeyValueCache cache, bool keys) => (keys ? cache.Keys : cache.Values) * 1f;

        private Tensor Through(Tensor x) => Tensor.From(Rounded(type, x.ToArray(), x.Shape[^1]), [.. x.Shape], x.Device);
    }

    // Greedy decoding: the prompt at once, then `count` tokens one by one, each the most likely; the logits each was picked from.
    private static (int[] Tokens, float[][] Logits) Greedy(Sequential model, IKeyValueLayout layout, int[] prompt, int count, int vocabulary, Device device)
    {
        using var context = new DecodingContext(device, 1, prompt.Length + count + 1, layout);
        var tokens = new List<int>();
        var logits = new List<float[]>();
        using var noGrad = Autograd.NoGrad();
        float[] last;
        using (var scope = new TensorScope())
        {
            last = model.ForwardCached(Tensor.From([.. prompt.Select(i => (float)i)], [1, prompt.Length], device), context).ToArray()[^vocabulary..];
        }

        for (int i = 0; i < count; i++)
        {
            logits.Add(last);
            int next = Array.IndexOf(last, last.Max());
            tokens.Add(next);
            using var scope = new TensorScope();
            last = model.ForwardCached(Tensor.From([(float)next], [1, 1], device), context).ToArray()[^vocabulary..];
        }

        return ([.. tokens], [.. logits]);
    }

    private static void AppTypeModels(Device device)
    {
        var type = TinyScaled();
        ElementTypes.Register(type);
        try
        {
            // Rows of 32 and 44 values (the down projection's: filled up to whole blocks), heads of 8, a tied head.
            var dense = SmallSpec with { Dim = 32, HeadDim = 8, FfDim = 44, TieEmbeddings = true, MaxPositions = 40 };
            var experts = dense with { Experts = 4, ExpertsPerToken = 2, ExpertFfDim = 20 };
            var policy = TypeRules.Parse(type.Name, "the test");
            foreach (var (name, spec) in new[] { ("dense", dense), ("experts", experts) })
            {
                using var kept = spec.Build(new RandomWeights(43), new DecoderBuildOptions { Device = device, Types = policy });
                using var reference = spec.Build(new RandomWeights(43), new DecoderBuildOptions { Device = device, Types = policy });
                reference.ToFloat32();

                var linears = kept.Descendants().OfType<Linear>().Where(l => l.OutFeatures != spec.Experts).ToList();   // the routers stay float32
                var table = kept.Descendants().OfType<Embedding>().Single();
                var stored = linears.Select(l => l.PackedWeight).OfType<StoredWeight>().Append(table.Stored).OfType<StoredWeight>().Distinct().ToList();
                Check(linears.All(l => l.PackedWeight is StoredWeight w && w.Type == type) && table.Format == type.Name,
                    $"{name}: every matrix and the table kept as {type.Name}: {string.Join(", ", linears.Select(l => l.PackedWeight?.Name ?? "float32").Distinct())}; table {table.Format}");
                Check(stored.Count(w => w.Rows == spec.Dim && w.Columns == spec.Vocabulary) == 1, $"{name}: the tied head and the table are one copy ({stored.Count} stored matrices)");
                Check(reference.Descendants().OfType<Linear>().All(l => l.PackedWeight is null), $"{name}: the reference holds float32 matrices");
                long storedBytes = stored.Sum(w => w.Bytes), floatBytes = stored.Sum(w => 4L * w.Rows * w.Columns);
                Check(storedBytes * 10 < floatBytes * 3, $"{name}: {storedBytes} bytes stored for {floatBytes} as float32");

                var layout = KeyValueLayouts.Get(type.Name);
                var rounding = new RoundingLayout(type);
                int[] prompt = [3, 17, 5, 5, 22, 0, 9];
                var (tokens, logits) = Greedy(kept, layout, prompt, 14, spec.Vocabulary, device);
                var (expected, expectedLogits) = Greedy(reference, rounding, prompt, 14, spec.Vocabulary, device);
                Check(rounding.Writes > 0 && tokens.SequenceEqual(expected), $"{name}: generated [{string.Join(", ", tokens)}], the decoded float32 values [{string.Join(", ", expected)}]");
                for (int i = 0; i < logits.Length; i++)
                {
                    float scale = expectedLogits[i].Max(MathF.Abs), worst = logits[i].Zip(expectedLogits[i]).Max(p => MathF.Abs(p.First - p.Second));
                    Check(worst <= 1e-4f * scale + 1e-6f, $"{name}, step {i}: logits differ by {worst} (largest {scale})");
                }

                using var cache = new KeyValueCache(spec.KvHeads, spec.MaxPositions, spec.HeadDim, device, layout);
                using var floatCache = new KeyValueCache(spec.KvHeads, spec.MaxPositions, spec.HeadDim, device, KeyValueLayouts.For(KeyValueFormat.Float32));
                Check(cache.Bytes * 3 < floatCache.Bytes, $"{name}: the cache takes {cache.Bytes} bytes, float32's {floatCache.Bytes}");
                if (device.Backend.Kind == "cpu")
                {
                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"    {name}: weights {storedBytes} bytes as {type.Name} ({100.0 * storedBytes / floatBytes:F1}% of float32's {floatBytes}); cache {cache.Bytes} ({100.0 * cache.Bytes / floatCache.Bytes:F1}% of {floatCache.Bytes})"));
                }
            }
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void AppTypeExpertCache(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(AppTypeExpertCache)))
        {
            return;
        }

        if (DeviceProviders.Find("moe-offload-test") is null)
        {
            DeviceProviders.Register(new OffloadCapableProvider());
        }

        var capable = Device.Get("moe-offload-test");
        var type = TinyScaled();
        var random = new Random(29);
        using var moe = new MixtureOfExperts(16, 24, 4, 2, normalizeTopK: true, device: capable, random: new Random(30));
        int packed = moe.PackWeights(type, l => l is Linear { OutFeatures: not 4 });             // the router stays float32
        var expertLinears = moe.Descendants().OfType<Linear>().Where(l => l.OutFeatures != 4).ToList();
        long expertBytes = expertLinears.Sum(l => ((StoredWeight)l.PackedWeight!).Bytes) / 4, expertFloat = expertLinears.Sum(l => 4L * l.InFeatures * l.OutFeatures) / 4;
        using var input = Tensor.From([.. Enumerable.Range(0, 6 * 16).Select(_ => random.NextSingle() * 2 - 1)], [6, 16], capable);
        float[] Run()
        {
            using var scope = new TensorScope();
            using (Autograd.NoGrad())
            {
                return moe.Forward(input).ToArray();
            }
        }

        string Kinds() => string.Join(", ", expertLinears.Select(l => l.PackedWeight?.Name ?? "float32").Distinct());
        var resident = Run();
        var cache = moe.OffloadExperts(capable, 2, host: Device.Cpu);
        Check(Kinds() == type.Name, $"placed apart on the host, the experts stay {type.Name}: {Kinds()}");
        var apart = Run();
        var again = Run();
        Check(packed == 12 && expertLinears.All(l => l.PackedWeight is StoredWeight w && w.Type == type),
            $"{packed} expert matrices kept as {type.Name}: {string.Join(", ", expertLinears.Select(l => $"{l.InFeatures}x{l.OutFeatures} {l.PackedWeight?.Name ?? "float32"}"))}");
        Check(SameBits(resident, apart) && SameBits(resident, again), "placed apart, the experts give the resident outputs bit for bit");
        Check(cache.Misses > 0 && cache.CopiedBytes > 0 && cache.CopiedBytes <= cache.Misses * expertBytes + cache.Misses * 4L * (24 + 16 + 24),
            $"{cache.Misses} experts copied in, {cache.CopiedBytes} bytes ({expertBytes} stored a expert, {expertFloat} as float32)");
        Check(expertLinears.All(l => l.PackedWeight is StoredWeight { Type: var t } w && t == type && (w.Device == capable || w.Device == Device.Cpu)), "each expert moved in its stored type");
    }

    private static void TypeNames(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(TypeNames)))
        {
            return;
        }

        var type = TinyScaled();
        var readOnly = new ElementType
        {
            Name = "made_up_read_only", Summary = "decoded only", BlockSize = 8, BlockBits = 56, IsFloat = true, IsSigned = true, Decoder = type.Decoder,
        };
        ElementTypes.Register(type);
        ElementTypes.Register(readOnly);
        try
        {
            var one = KeyValueLayouts.Find(type.Name);
            Check(one is not null && one.Name == type.Name && one.RowWidth(16) == type.RowWords(16), $"a cache of {type.Name}: {one?.Name}, rows of {one?.RowWidth(16)} words");
            string pairName = $"{ElementType.Float8E4M3.Name}/{type.Name}";
            var pair = KeyValueLayouts.Find(pairName);
            Check(pair is not null && pair.RowWidth(16, keys: true) == ElementType.Float8E4M3.RowWords(16) && pair.RowWidth(16, keys: false) == type.RowWords(16),
                $"{pairName}: keys of {pair?.RowWidth(16, keys: true)} words, values of {pair?.RowWidth(16, keys: false)}");
            Check(KeyValueLayouts.FormatOf(KeyValueLayouts.Get("int8")) == KeyValueFormat.Int8 && KeyValueLayouts.FormatOf(KeyValueLayouts.Get("bfloat16")) == KeyValueFormat.BFloat16,
                "the built-in names keep their tuned formats");
            Check(PackedWeightFormats.Find(type.Name)?.Name == type.Name && PackedWeightFormats.Find("int8")?.Name == "int8", "weights: any type by name, the built-in names their own");

            var rules = TypeRules.Parse($"experts=int4_x32; embed={type.Name}; layers.0.*=float32", "the test");
            string? For(string name) => rules.TypeFor(new StoredUse(name, TypeRoles.Of(name), [16, 24], Device.Cpu, null));
            Check(For("layers.1.mlp.experts.2.up") == "int4_x32" && For("embed") == type.Name && For("layers.0.self_attn.q_proj") == "float32" && For("layers.1.self_attn.q_proj") is null,
                $"rules by role and name: experts {For("layers.1.mlp.experts.2.up")}, embed {For("embed")}, layer 0 {For("layers.0.self_attn.q_proj")}, layer 1 {For("layers.1.self_attn.q_proj") ?? "none"}");

            var adam = OptimizerKinds.Get($"adamw/{type.Name}");
            Check(adam.Name == $"adamw/{type.Name}" && adam.StoresState, $"an optimizer with its moments in {type.Name}: {adam.Name}");
            ThrowsNaming<NotSupportedException>(() => OptimizerKinds.Get("sgd/bfloat16"), "a type for an optimizer that keeps its state its own way", "its own way");
            ThrowsNaming<NotSupportedException>(() => OptimizerKinds.Get("adamw/no_such_type"), "an unknown type for the moments", "no_such_type", "not registered");

            Check(GradientCompressions.Find(type.Name)?.Name == type.Name && GradientCompressions.Find("bfloat16")?.Name == "bf16" && GradientCompressions.Find("float32")?.Name == "none",
                "gradient compression: any type by name; bfloat16 and float32 are the plain ones");

            var scaled = ElementTypes.Find("int4_x64");
            Check(scaled is { BlockSize: 64 } && ReferenceEquals(scaled, ScaledTypes.Of(ElementType.Int4, 64)), $"int4_x64: {scaled?.Name}, {scaled?.BlockSize} values a scale");
            var random = new Random(3);
            var values = Enumerable.Range(0, 128).Select(_ => random.NextSingle() * 4 - 2).ToArray();
            var back = Rounded(scaled!, values, 128);
            float largest = values.Take(64).Max(MathF.Abs);
            Check(values.Take(64).Zip(back).All(p => MathF.Abs(p.First - p.Second) <= largest / 7f / 2f * 1.0001f), "int4_x64 holds real values within half a step of its scale");

            Check(ReferenceEquals(ActivationMemory.Choose(type.Name, compress: true), type) && ActivationMemory.Choose(null, compress: false) is null, "activations: a type by name, none without compressing");

            ThrowsNaming<NotSupportedException>(() => KeyValueLayouts.Get(readOnly.Name), "a cache of a type without an encoder", readOnly.Name, "Encoder");
            ThrowsNaming<NotSupportedException>(() => PackedWeightFormats.Pack(PackedWeightFormats.Get(readOnly.Name), new float[64], 8, 8, Device.Cpu), "weights re-encoded in a type without an encoder", readOnly.Name, "Encoder");
            ThrowsNaming<NotSupportedException>(() => OptimizerKinds.Get($"adam/{readOnly.Name}"), "moments in a type without an encoder", readOnly.Name, "Encoder");
            ThrowsNaming<NotSupportedException>(() => _ = new VectorIndex(8, VectorMetric.Dot, readOnly), "vectors in a type without an encoder", readOnly.Name, "Encoder");
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
            ElementTypes.Unregister(readOnly.Name);
        }
    }

    private static void TypedActivationsAndVectors(Device device)
    {
        var type = TinyScaled();
        var random = new Random(17);
        float[] Floats(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        int rows = 5, dim = 20, n = 6;                                      // rows of 20: blocks filled up with zeros
        float[] x = Floats(rows * dim), w = Floats(dim * n);
        float[] Gradient(bool held)
        {
            using var scope = new TensorScope();
            using var weight = Tensor.Persistent(w, [dim, n], device, requiresGrad: true);
            var input = Tensor.From(held ? x : Rounded(type, x, dim), [rows, dim], device);
            using (ActivationMemory.CompressTo(held ? type : null))
            {
                var y = input.MatMul(weight);
                ActivationMemory.Compress(input);
                y.Sum().Backward();                                         // the gradient reads the input, not the forward's result
            }

            return weight.Grad!.ToArray();
        }

        var heldGradient = Gradient(held: true);
        Check(SameBits(heldGradient, Gradient(held: false)), $"{device}: the weight's gradient with its input held as {type.Name} equals the decoded input's");
        if (!FirstRun(nameof(TypedActivationsAndVectors)))
        {
            return;
        }

        ElementTypes.Register(type);
        try
        {
            int dims = 20, count = 40;
            var vectors = Enumerable.Range(0, count).Select(_ => Floats(dims)).ToArray();
            var index = new VectorIndex(dims, VectorMetric.Dot, type);
            var plain = new VectorIndex(dims, VectorMetric.Dot);
            var store = new InMemoryVectorStore(dims, VectorMetric.Dot, type);
            var plainStore = new InMemoryVectorStore(dims, VectorMetric.Dot);
            for (int i = 0; i < count; i++)
            {
                index.Add(vectors[i]);
                plain.Add(Rounded(type, vectors[i], dims));
            }

            store.UpsertAsync([.. vectors.Select((v, i) => new VectorRecord(i.ToString(CultureInfo.InvariantCulture), v))]).AsTask().GetAwaiter().GetResult();
            plainStore.UpsertAsync([.. vectors.Select((v, i) => new VectorRecord(i.ToString(CultureInfo.InvariantCulture), Rounded(type, v, dims)))]).AsTask().GetAwaiter().GetResult();
            var query = Floats(dims);
            var hits = index.Search(query, 7);
            Check(hits.SequenceEqual(plain.Search(query, 7)) && SameBits(index[3], plain[3]), $"the index in {type.Name} finds what its decoded vectors find");
            Check(index.VectorBytes * 3 < plain.VectorBytes && index.Type == type, $"{index.VectorBytes} bytes of vectors, {plain.VectorBytes} as float32");
            using var saved = new MemoryStream();
            index.Save(saved);
            saved.Position = 0;
            var loaded = VectorIndex.Load(saved);
            Check(loaded.Type == type && loaded.Count == count && loaded.Search(query, 7).SequenceEqual(hits), "saved and loaded in its type, it finds the same");
            var matches = store.SearchAsync(query, 5).AsTask().GetAwaiter().GetResult();
            var plainMatches = plainStore.SearchAsync(query, 5).AsTask().GetAwaiter().GetResult();
            Check(matches.Select(m => (m.Id, m.Score)).SequenceEqual(plainMatches.Select(m => (m.Id, m.Score))), "the store in the type finds what its decoded vectors find");
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void StoredOptimizerMoments(Device device)
    {
        var random = new Random(11);
        int size = 5000, small = 10, steps = 20;                            // one parameter above StoredAdam's 4096, one below
        float[] Floats(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        float[] start = Floats(size), target = Floats(size), startSmall = Floats(small), targetSmall = Floats(small);
        const float Rate = 0.01f;
        Tensor[] Parameters() => [Tensor.Persistent(start, [size], device, requiresGrad: true), Tensor.Persistent(startSmall, [small], device, requiresGrad: true)];
        float StepOnce(Optimizer optimizer)
        {
            optimizer.ZeroGrad();
            using var scope = new TensorScope();
            using var goal = Tensor.From(target, [size], device);
            using var goalSmall = Tensor.From(targetSmall, [small], device);
            var loss = (optimizer.Parameters[0] - goal).Square().Mean() + (optimizer.Parameters[1] - goalSmall).Square().Mean();
            loss.Backward();
            optimizer.Step();
            return loss.Item();
        }

        var plainParameters = Parameters();
        var halfParameters = Parameters();
        using var plain = new AdamW(plainParameters, Rate, weightDecay: 0.01f);
        using var half = (Optimizer)OptimizerKinds.Get("adamw/bfloat16").Create(new OptimizerRequest(halfParameters, new OptimizerSettings(Rate, 0.01f)));
        for (int i = 0; i < steps; i++)
        {
            StepOnce(plain);
            StepOnce(half);
        }

        Check(half is StoredAdam { StateType.Name: "bfloat16" }, $"adamw/bfloat16 makes {half.GetType().Name}");
        var a = plainParameters[0].ToArray();
        var b = halfParameters[0].ToArray();
        float worst = a.Zip(b).Max(p => MathF.Abs(p.First - p.Second));
        Check(worst <= steps * Rate * 0.05f, $"{device}: bfloat16 moments end {worst} from float32 AdamW's parameters after {steps} steps of {Rate}");
        Check(SameBits(plainParameters[1].ToArray(), halfParameters[1].ToArray()), "a parameter below the minimum size keeps float32 moments: the same steps bit for bit");
        long stateBytes = ((StoredAdam)half).StateBytes;
        Check(stateBytes < 8L * (size + small) * 6 / 10, $"bfloat16 moments take {stateBytes} bytes, float32's {8L * (size + small)}");

        var type = TinyScaled();
        var coarse = Parameters();
        using (var app = new StoredAdam(coarse, type, Rate * 5))
        {
            float first = StepOnce(app), last = first;
            for (int i = 0; i < steps; i++)
            {
                last = StepOnce(app);
            }

            Check(float.IsFinite(last) && last < first * 0.8f, $"{device}: moments in {type.Name} train: loss {first} to {last}");
            if (device.Backend.Kind == "cpu")
            {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"    optimizer moments: bfloat16 {stateBytes} bytes, {type.Name} {app.StateBytes} bytes, float32 {8L * (size + small)} bytes"));
            }

            // The state saved after these steps, loaded into a new optimizer over a copy: the next step is the same bit for bit.
            var copy = Parameters();
            for (int i = 0; i < copy.Length; i++)
            {
                copy[i].Load(coarse[i].ToArray());
            }

            using var resumed = new StoredAdam(copy, type, Rate * 5);
            resumed.LoadState(app.SaveState());
            StepOnce(app);
            StepOnce(resumed);
            Check(SameBits(coarse[0].ToArray(), copy[0].ToArray()) && SameBits(coarse[1].ToArray(), copy[1].ToArray()) && resumed.StepCount == app.StepCount,
                "resumed from the saved state, the next step is the same bit for bit");
        }
    }
}
