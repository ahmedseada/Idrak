// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak;
using Idrak.Abstraction.Cluster;
using Idrak.Abstraction.Generation;
using Idrak.Abstraction.Operations;
using Idrak.Abstraction.Retrieval;
using Idrak.Abstraction.Training;
using Idrak.Cluster;
using Idrak.Generation;
using Idrak.Gpu.Cuda;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;
using Idrak.Networking.Abstractions;
using Idrak.Text;
using Idrak.Training;
using DataLoader = Idrak.Datasets.DataLoader;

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
        ("type uses: the CPU steps an optimizer's typed state a few rows at a time as the operations one after another do (Adam and SGD, a size that fills no row, state in parts), and an app's own step kernel is still the one that runs", RowSteps),
        ("type uses: Adam's moments in bfloat16 follow float32 AdamW within its rounding, in an app's type they still train, and their state saves and loads unchanged", StoredOptimizerMoments),
        ("type uses: SGD's momentum in bfloat16 follows float32 SGD within its rounding, in an app's type it still trains, and its state saves and loads unchanged", StoredSgdMomentum),
        ("type uses: LoRA adapters train over weights kept in an app's type as over the float32 values decoded from it, the base staying in the type, and merging into it is refused", AppTypeLora),
        ("type uses: a cache in an app's type, alone and as values beside fp8 keys, slides with a window bit for bit as the full cache, attends from row starts as each row alone, and generates as the float32 values decoded from its two types", AppTypeCacheFeatures),
        ("type uses: a sharded run sends each owner its piece in an app's type and in int8: every rank ends with the same weights, near the float32 run's", ShardedTypedGradients),
        ("type uses: a deferred load takes the weight types: each weight read and encoded in its type as its layer is placed gives the whole load's outputs bit for bit, nothing read at the load; packings made from whole matrices are refused naming what to use", DeferredTypedLoad),
        ("type uses: a pipeline of 2 stages over a deferred model whose one table, in an app's type, serves the lookup and the head: both stages hold it, each reads only its own weights, and the last gives the whole model's outputs bit for bit", TypedPipeline),
        ("type uses: activations held in an app's type record a training step where the device writes and reads the type itself, else the trace names the type and why; recorded and ordinary steps train alike", TypedActivationGraphs),
        ("type uses: on the device, a decoding step over a cache in an app's type and int4, a tied head and a lookup in q4_k and the app's type, and Adam's step with moments in them, against float32 (measured)", TypeSpeed),
        ("type uses: the cache, experts, embeddings and optimizer moments in int4, q4_k (kept as read: no encoder, so refused where values are written) and an app's type take their types' share of float32's memory", TypeMemory),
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

    // Float32 keys and values rounded through the types as they are written: the cache of the float32 values decoded from them.
    private sealed class RoundingLayout(ElementType type, ElementType? valueType = null) : KeyValueLayout
    {
        public int Writes { get; private set; }

        public override string Name => "test-rounded-" + type.Name + (valueType is null ? "" : "/" + valueType.Name);

        public override int RowWidth(int headDim) => headDim;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Writes++;
            WriteRows(Through(keys, type), cache.Keys, position);
            WriteRows(Through(values, valueType ?? type), cache.Values, position);
        }

        public override Tensor Expand(KeyValueCache cache, bool keys) => (keys ? cache.Keys : cache.Values) * 1f;

        private static Tensor Through(Tensor x, ElementType through) => Tensor.From(Rounded(through, x.ToArray(), x.Shape[^1]), [.. x.Shape], x.Device);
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
            ThrowsNaming<NotSupportedException>(() => OptimizerKinds.Get("adamw8bit/bfloat16"), "a type for an optimizer that keeps its state its own way", "its own way");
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

            // Saved by a run that widened its moments whole, loaded by one that widens them two rows at a time: the same step.
            var cut = Parameters();
            for (int i = 0; i < cut.Length; i++)
            {
                cut[i].Load(coarse[i].ToArray());
            }

            using var narrow = new StoredAdam(cut, type, Rate * 5) { ScratchValues = 2 * 256 };
            narrow.LoadState(app.SaveState());
            StepOnce(app);
            StepOnce(narrow);
            Check(SameBits(coarse[0].ToArray(), cut[0].ToArray()) && SameBits(coarse[1].ToArray(), cut[1].ToArray()),
                "the state loaded by an optimizer widening its moments in parts of two rows: the next step is the same bit for bit");
        }

        // The adversarial speech trainer gives Adam its own betas also when the moments are in a type.
        using var voice = Idrak.Audio.AdversarialSynthesisTrainer.Optimizer([.. Parameters()], new Idrak.Audio.SpeechTrainingOptions { Optimizer = "adamw/bfloat16" },
            new Idrak.Audio.Abstractions.AdversarialSynthesisOptions(), Rate);
        var adversarial = new Idrak.Audio.Abstractions.AdversarialSynthesisOptions();
        Check(voice is StoredAdam typedVoice && typedVoice.Beta1 == adversarial.Beta1 && typedVoice.Beta2 == adversarial.Beta2,
            $"adamw/bfloat16 in the adversarial speech trainer takes its betas: {voice.GetType().Name}");
    }

    private static void RowSteps(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        const int Size = 5003, Steps = 12;
        const float Rate = 0.01f, Bound = Steps * Rate * 0.01f;            // a hundredth of the way a value can go
        var random = new Random(23);
        float[] Floats(float size) => [.. Enumerable.Range(0, Size).Select(_ => (random.NextSingle() * 2 - 1) * size)];
        float[] start = Floats(1f);
        float[][] gradients = [.. Enumerable.Range(0, Steps).Select(i => Floats(i % 3 == 0 ? 1f : 1e-3f))];
        int asked = 0;
        float[] Run(Func<Tensor[], Optimizer> make, bool registered)
        {
            using var parameter = Tensor.Persistent(start, [Size], device, requiresGrad: true);
            using var adam = registered ? Kernels.Register(Ops.AdamStep, device.Backend.Kind, (backend, p, g, m, v, n, rate, beta1, beta2, epsilon) =>
                {
                    Interlocked.Increment(ref asked);
                    backend.AdamStepKernel(p, g, m, v, n, rate, beta1, beta2, epsilon);
                }) : null;
            using var sgd = registered ? Kernels.Register(Ops.SgdStep, device.Backend.Kind, (backend, p, g, v, n, rate, momentum) =>
                {
                    Interlocked.Increment(ref asked);
                    backend.SgdStepKernel(p, g, v, n, rate, momentum);
                }) : null;
            using var optimizer = make([parameter]);
            foreach (float[] gradient in gradients)
            {
                optimizer.ZeroGrad();
                using var scope = new TensorScope();
                using var slope = Tensor.From(gradient, [Size], device);
                (parameter * slope).Sum().Backward();
                optimizer.Step();
            }

            return parameter.ToArray();
        }

        foreach (var type in new[] { ElementType.BFloat16, ElementTypes.Get("int8_x32"), ElementTypes.Get("int4_x32") })
        {
            foreach (int? scratch in new int?[] { null, 2 * 256 })
            {
                (string Name, Func<Tensor[], Optimizer> Make)[] optimizers =
                [
                    ("Adam", ps => new StoredAdam(ps, type, Rate) { ScratchValues = scratch }),
                    ("SGD", ps => new StoredSgd(ps, type, Rate) { ScratchValues = scratch }),
                ];
                foreach (var (name, make) in optimizers)
                {
                    asked = 0;
                    float[] rows = Run(make, registered: false);
                    Check(asked == 0, $"{name}: a kernel no one registered ran");
                    float[] whole = Run(make, registered: true);
                    Check(asked >= Steps, $"{name} in {type.Name}: the app's step kernel ran {asked} times in {Steps} steps");
                    int moved = rows.Zip(start).Count(t => t.First != t.Second);
                    Check(moved > Size * 9 / 10, $"{name} in {type.Name}: {moved} of {Size} values moved");
                    int apart = rows.Zip(whole).Count(t => MathF.Abs(t.First - t.Second) > Bound);
                    Check(apart <= Size / 200, $"{name} in {type.Name} (parts of {scratch}): {apart} of {Size} values end more than {Bound} from the operations one after another");
                }
            }
        }
    }

    private static void StoredSgdMomentum(Device device)
    {
        var random = new Random(13);
        int size = 5000, small = 10, steps = 20;
        float[] Floats(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        float[] start = Floats(size), target = Floats(size), startSmall = Floats(small), targetSmall = Floats(small);
        const float Rate = 0.5f;
        Tensor[] Parameters() => [Tensor.Persistent(start, [size], device, requiresGrad: true), Tensor.Persistent(startSmall, [small], device, requiresGrad: true)];
        float StepOnce(Optimizer optimizer)
        {
            optimizer.ZeroGrad();
            using var scope = new TensorScope();
            using var goal = Tensor.From(target, [size], device);
            using var goalSmall = Tensor.From(targetSmall, [small], device);
            var loss = (optimizer.Parameters[0] - goal).Square().Mean() * size + (optimizer.Parameters[1] - goalSmall).Square().Mean();
            loss.Backward();
            optimizer.Step();
            return loss.Item();
        }

        var plainParameters = Parameters();
        var halfParameters = Parameters();
        using var plain = new Sgd(plainParameters, Rate, momentum: 0.9f, weightDecay: 0.01f);
        using var half = OptimizerKinds.Get("sgd/bfloat16").Create(new OptimizerRequest(halfParameters, new OptimizerSettings(Rate, 0.01f, 0.9f)));
        for (int i = 0; i < steps; i++)
        {
            StepOnce(plain);
            StepOnce(half);
        }

        Check(half is StoredSgd { StateType.Name: "bfloat16" }, $"sgd/bfloat16 makes {half.GetType().Name}");
        var a = plainParameters[0].ToArray();
        var b = halfParameters[0].ToArray();
        float worst = a.Zip(b).Max(p => MathF.Abs(p.First - p.Second)), moved = a.Zip(start).Max(p => MathF.Abs(p.First - p.Second));
        Check(worst <= moved * 0.02f, $"{device}: bfloat16 momentum ends {worst} from float32 SGD's parameters after {steps} steps (which moved them {moved})");
        Check(SameBits(plainParameters[1].ToArray(), halfParameters[1].ToArray()), "a parameter below the minimum size keeps float32 momentum: the same steps bit for bit");
        long stateBytes = ((StoredSgd)half).StateBytes;
        Check(stateBytes < 4L * (size + small) * 6 / 10, $"bfloat16 momentum takes {stateBytes} bytes, float32's {4L * (size + small)}");
        Check(OptimizerKinds.Get("sgd").Create(new OptimizerRequest(Parameters(), new OptimizerSettings(Rate, 0f, 0f) { StateType = ElementType.BFloat16 })) is Sgd,
            "with no momentum there is nothing to store: plain SGD");

        var type = TinyScaled();
        var coarse = Parameters();
        using var app = new StoredSgd(coarse, type, Rate, momentum: 0.9f);
        float first = StepOnce(app), last = first;
        for (int i = 0; i < steps; i++)
        {
            last = StepOnce(app);
        }

        Check(float.IsFinite(last) && last < first * 0.5f, $"{device}: momentum in {type.Name} trains: loss {first} to {last}");
        if (device.Backend.Kind == "cpu")
        {
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    SGD momentum: bfloat16 {stateBytes} bytes, {type.Name} {app.StateBytes} bytes, float32 {4L * (size + small)} bytes"));
        }

        var copy = Parameters();
        for (int i = 0; i < copy.Length; i++)
        {
            copy[i].Load(coarse[i].ToArray());
        }

        using var resumed = new StoredSgd(copy, type, Rate, momentum: 0.9f);
        resumed.LoadState(app.SaveState());
        StepOnce(app);
        StepOnce(resumed);
        Check(SameBits(coarse[0].ToArray(), copy[0].ToArray()) && SameBits(coarse[1].ToArray(), copy[1].ToArray()), "resumed from the saved state, the next step is the same bit for bit");
        ThrowsNaming<ArgumentException>(() => new StoredSgd(Parameters(), ElementType.BFloat16, Rate).LoadState(app.SaveState()), "momentum saved in another type", type.Name, "bfloat16");
    }

    private static void AppTypeLora(Device device)
    {
        var type = TinyScaled();
        ElementTypes.Register(type);
        try
        {
            var spec = SmallSpec with { Dim = 32, HeadDim = 8, FfDim = 44 };
            var policy = TypeRules.Parse(type.Name, "the test");
            using var kept = spec.Build(new RandomWeights(47), new DecoderBuildOptions { Device = device, Types = policy });
            using var reference = spec.Build(new RandomWeights(47), new DecoderBuildOptions { Device = device, Types = policy });
            reference.ToFloat32();
            static bool Targets(IAdaptableLinear l) => l.Name is "q" or "v" or "down";
            int adapters = kept.AddLora(rank: 2, alpha: 4, targets: Targets, freezeBase: true, random: new Random(48));
            Check(adapters == 3 * spec.Layers && reference.AddLora(rank: 2, alpha: 4, targets: Targets, freezeBase: true, random: new Random(48)) == adapters,
                $"{adapters} adapters on the q, v and down projections");

            var random = new Random(49);
            var ids = Enumerable.Range(0, 4 * 9).Select(_ => (float)random.Next(spec.Vocabulary)).ToArray();
            using var input = Tensor.From(ids, [4, 9], device);
            using var targets = Tensor.OneHot(Tensor.From([.. ids.Select((_, i) => ids[(i / 9) * 9 + (i % 9 + 1) % 9])], [4, 9], device), spec.Vocabulary);
            (float[] Losses, float[] Adapters) Train(Sequential model)
            {
                using var optimizer = new AdamW(model.TrainableParameters(), 0.02f);
                model.Train();
                var losses = new float[12];
                for (int step = 0; step < losses.Length; step++)
                {
                    using var scope = new TensorScope();
                    var loss = Losses.CrossEntropy(model.Forward(input), targets);
                    optimizer.ZeroGrad();
                    loss.Backward();
                    optimizer.Step();
                    losses[step] = loss.Item();
                }

                return (losses, [.. model.TrainableParameters().SelectMany(p => p.ToArray())]);
            }

            var (losses, trained) = Train(kept);
            var (expected, expectedTrained) = Train(reference);
            var linears = kept.Descendants().OfType<Linear>().Where(l => l.Lora is not null).ToList();
            var lora = linears.SelectMany(l => new[] { l.Lora!.A, l.Lora.B }).ToHashSet();
            Check(linears.Count == adapters && linears.All(l => l.PackedWeight is StoredWeight w && w.Type == type) && kept.TrainableParameters().All(lora.Contains),
                $"the adapted layers keep their base in {type.Name}, and only the adapters train: {string.Join(", ", linears.Select(l => l.PackedWeight?.Name ?? "float32").Distinct())}");
            float lossGap = losses.Zip(expected).Max(p => MathF.Abs(p.First - p.Second)), range = expectedTrained.Max(MathF.Abs), gap = Gap(trained, expectedTrained);
            Check(losses[^1] < losses[0] * 0.9f, $"{device}: LoRA over {type.Name} trains: loss {losses[0]} to {losses[^1]}");
            Check(lossGap <= 1e-4f * expected[0] && gap <= 1e-4f * range,
                $"{device}: the losses {lossGap} and adapters {gap} (largest {range}) from training over the decoded float32 values");
            if (device.Backend.Kind == "cpu")
            {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    LoRA over {type.Name}: losses within {lossGap:G3}, adapters within {gap:G3} of the decoded float32 base's"));
            }

            // Merging folds the adapters into the values the type decodes to: the layers that had one are float32 from then on.
            var others = kept.Descendants().OfType<Linear>().Where(l => l.Lora is null && l.PackedWeight is StoredWeight).ToList();
            kept.Eval();
            float[] apart = kept.Predict(input).ToArray();
            kept.MergeLora();
            float[] joined = kept.Predict(input).ToArray();
            Check(Gap(joined, apart) <= 1e-4f * apart.Max(MathF.Abs), $"{device}: the merged model's outputs are {Gap(joined, apart)} from the ones with its adapters apart");
            Check(linears.All(l => l is { PackedWeight: null, Lora: null }) && others.All(l => l.PackedWeight is StoredWeight), $"merged: the adapted layers in float32, the {others.Count} others still in {type.Name}");
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void AppTypeCacheFeatures(Device device)
    {
        var type = TinyScaled();
        ElementTypes.Register(type);
        try
        {
            string pairName = $"{ElementType.Float8E4M3.Name}/{type.Name}";
            var layouts = new[] { KeyValueLayouts.Get(type.Name), KeyValueLayouts.Get(pairName) };

            // A sliding window (window 5, steps of at most 3) against the full cache, heads of 6 (blocks of 8 filled up).
            var windowed = SmallSpec with { MaxPositions = 64, SlidingWindow = 5, SlidingWindowLayers = [true, false], QkNorm = true };
            using (var model = windowed.Build(new RandomWeights(91), new DecoderBuildOptions { Device = device }))
            {
                model.Eval();
                var random = new Random(92);
                const int Batch = 2, Capacity = 48, Steps = 3;
                int[] ids = [.. Enumerable.Range(0, Batch * 40).Select(_ => random.Next(windowed.Vocabulary))];
                foreach (var layout in layouts)
                {
                    List<float[]> Run(int sliding, out long bytes, out int slots)
                    {
                        var logits = new List<float[]>();
                        using var context = new DecodingContext(device, Batch, Capacity, layout) { SlidingWindowSteps = sliding };
                        using (Autograd.NoGrad())
                        {
                            int at = 0;
                            foreach (int n in new[] { 3, 1, 1, 2, 1, 3, 1, 1, 1, 2, 2, 1, 3, 1, 1, 1, 1, 2, 1, 3, 1, 1 })
                            {
                                var step = new float[Batch * n];
                                for (int b = 0; b < Batch; b++)
                                {
                                    for (int t = 0; t < n; t++)
                                    {
                                        step[b * n + t] = ids[b * 40 + at + t];
                                    }
                                }

                                using var input = Tensor.From(step, [Batch, n], device);
                                using var output = model.ForwardCached(input, context);
                                logits.Add(output.ToArray());
                                at += n;
                            }
                        }

                        bytes = context.CacheBytes;
                        slots = model.Descendants().OfType<CausalSelfAttention>().Min(a => context[a]!.Capacity);
                        return logits;
                    }

                    var full = Run(0, out long fullBytes, out _);
                    var slid = Run(Steps, out long slidBytes, out int slots);
                    Check(slots == windowed.SlidingWindow - 1 + Steps && slidBytes < fullBytes, $"{layout.Name}: the windowed layer's cache holds {slots} positions, {slidBytes} bytes against {fullBytes}");
                    for (int i = 0; i < full.Count; i++)
                    {
                        Check(SameBits(full[i], slid[i]), $"{layout.Name}, step {i}: the sliding window's logits differ from the full cache's (largest {full[i].Zip(slid[i], (x, y) => MathF.Abs(x - y)).Max()})");
                    }
                }
            }

            var spec = SmallSpec with { MaxPositions = 40, QkNorm = true };
            using var plain = spec.Build(new RandomWeights(93), new DecoderBuildOptions { Device = device });
            plain.Eval();

            // Keys in fp8 and values in the app's type, against float32 values rounded through those two types as written.
            var rounding = new RoundingLayout(ElementType.Float8E4M3, type);
            int[] prompt = [3, 17, 5, 5, 22, 0, 9];
            var (tokens, logits) = Greedy(plain, layouts[1], prompt, 12, spec.Vocabulary, device);
            var (expected, expectedLogits) = Greedy(plain, rounding, prompt, 12, spec.Vocabulary, device);
            Check(rounding.Writes > 0 && tokens.SequenceEqual(expected), $"{pairName}: generated [{string.Join(", ", tokens)}], the decoded float32 values [{string.Join(", ", expected)}]");
            for (int i = 0; i < logits.Length; i++)
            {
                float scale = expectedLogits[i].Max(MathF.Abs), worst = logits[i].Zip(expectedLogits[i]).Max(p => MathF.Abs(p.First - p.Second));
                Check(worst <= 1e-4f * scale + 1e-6f, $"{pairName}, step {i}: logits differ by {worst} (largest {scale})");
            }

            // Rows of 5, 9 and 7 tokens padded at the front (row starts), then 4 positions each, against each row alone.
            var rows = new Random(94);
            int[] lengths = [5, 9, 7];
            int longest = lengths.Max(), vocabulary = spec.Vocabulary;
            var prompts = lengths.Select(n => Enumerable.Range(0, n).Select(_ => (float)rows.Next(vocabulary)).ToArray()).ToArray();
            var next = lengths.Select(_ => Enumerable.Range(0, 4).Select(_ => (float)rows.Next(vocabulary)).ToArray()).ToArray();
            using var noGrad = Autograd.NoGrad();
            foreach (var layout in layouts)
            {
                var batched = lengths.Select(_ => new List<float[]>()).ToArray();
                using (var scope = new TensorScope())
                using (var context = new DecodingContext(device, lengths.Length, 32, layout) { LastPositionOnly = true })
                {
                    context.SetRowStarts([.. lengths.Select(n => longest - n)]);
                    var input = new float[lengths.Length * longest];
                    for (int r = 0; r < lengths.Length; r++)
                    {
                        prompts[r].CopyTo(input, r * longest + longest - lengths[r]);
                    }

                    void Collect(Tensor output)
                    {
                        var values = output.ToArray();
                        for (int r = 0; r < lengths.Length; r++)
                        {
                            batched[r].Add(values[(r * vocabulary)..((r + 1) * vocabulary)]);
                        }
                    }

                    Collect(plain.ForwardCached(Tensor.From(input, [lengths.Length, longest], device), context));
                    for (int step = 0; step < 4; step++)
                    {
                        Collect(plain.ForwardCached(Tensor.From([.. next.Select(n => n[step])], [lengths.Length, 1], device), context));
                    }
                }

                for (int r = 0; r < lengths.Length; r++)
                {
                    using var scope = new TensorScope();
                    using var context = new DecodingContext(device, 1, 32, layout) { LastPositionOnly = true };
                    var alone = new List<float[]> { plain.ForwardCached(Tensor.From(prompts[r], [1, lengths[r]], device), context).ToArray() };
                    for (int step = 0; step < 4; step++)
                    {
                        alone.Add(plain.ForwardCached(Tensor.From([next[r][step]], [1, 1], device), context).ToArray());
                    }

                    for (int i = 0; i < alone.Count; i++)
                    {
                        float scale = alone[i].Max(MathF.Abs), worst = alone[i].Zip(batched[r][i]).Max(p => MathF.Abs(p.First - p.Second));
                        Check(worst <= 1e-5f * scale + 1e-6f, $"{layout.Name}, row {r} (start {longest - lengths[r]}), step {i}: logits {worst} from the row alone (largest {scale})");
                    }
                }
            }
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void ShardedTypedGradients(Device device)
    {
        if (!FirstRun(nameof(ShardedTypedGradients)))
        {
            return;
        }

        var type = TinyScaled();
        ElementTypes.Register(type);
        try
        {
            // SGD, whose step is the gradient's own size, so what the codes round stays as small in the weights.
            var data = Spirals(30, 3, 1);
            (float[] Weights, float First, float Last) Fit(ClusterRank rank, ClusterOptions options)
            {
                using var model = ShardModel(rank.Device);
                using var optimizer = new Sgd(model.Parameters(), 0.1f, momentum: 0.9f);
                var history = new Trainer(model, optimizer, Losses.CrossEntropy) { Cluster = rank.Collectives, ClusterOptions = options }
                    .Fit(new DataLoader(data, 30 / rank.Collectives.WorldSize, shuffle: true, device: rank.Device, seed: 7), 4);
                return ([.. model.Parameters().SelectMany(p => p.ToArray())], (float)history.Epochs[0].Loss, (float)history.Epochs[^1].Loss);
            }

            var exact = DpOptions() with { Collective = "ring", BucketBytes = 512, Shard = ShardMode.Optimizer };
            var plain = DpRun(DpTopology(device, 3), exact, rank => Fit(rank, exact));
            float range = plain[0].Weights.Max(MathF.Abs);
            foreach (string compression in new[] { "int8", type.Name })
            {
                // The sharded run rounds each rank's piece of an owner once, a scale for each parameter's part of it; the
                // unsharded one (3 ranks: exchanged) a third of the bucket under one scale, and the owner's sum again.
                var options = exact with { Compression = compression };
                var whole = options with { Shard = ShardMode.None };
                var results = DpRun(DpTopology(device, 3), options, rank => Fit(rank, options));
                var unsharded = DpRun(DpTopology(device, 3), whole, rank => Fit(rank, whole));
                Check(results.All(r => r.Weights.SequenceEqual(results[0].Weights)), $"{compression}, sharded: every rank ends with the same weights, bit for bit");
                float gap = Gap(results[0].Weights, plain[0].Weights), wholeGap = Gap(unsharded[0].Weights, plain[0].Weights);
                float drop = plain[0].First - plain[0].Last;
                Check(MathF.Abs(results[0].Last - plain[0].Last) <= 0.1f * drop && gap <= 0.05f * range,
                    $"{compression}, sharded: loss {results[0].First} to {results[0].Last} (float32 {plain[0].First} to {plain[0].Last}); the weights {gap} from the float32 run's, "
                    + $"the unsharded {compression} run's {wholeGap} (largest {range})");
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"    {compression} on the wire, 4 epochs: the sharded weights {gap:G3} from the float32 run's, the unsharded {wholeGap:G3} (largest {range:G3})"));

                // One owner's piece holding a parameter of small gradients beside one of large ones (each rank's values times
                // its rank + 1): each part has its own scale, so the small one's sum keeps its size instead of rounding to zero.
                float[] small = [.. Enumerable.Range(0, 6).Select(i => (i - 2.5f) * 1e-3f)], large = [.. Enumerable.Range(0, 6).Select(i => (i - 2.5f) * 0.5f)];
                var sums = DpRun(DpTopology(device, 3), options, rank =>
                {
                    using var p0 = Tensor.Persistent(new float[6], [6], rank.Device, requiresGrad: true);
                    using var p1 = Tensor.Persistent(new float[6], [6], rank.Device, requiresGrad: true);
                    using var compressor = GradientCompressions.Find(compression)!.Create(rank.Collectives, [p0, p1], options);
                    float[] values = [.. small.Concat(large).Select(v => v * (rank.Rank + 1))];
                    ((IScatteringGradientCompressor)compressor).ReduceScatter(values, 1f, [new GradientPiece(0, 0, 6, 0), new GradientPiece(1, 0, 6, 6)], [12, 0, 0]);
                    return values;
                });
                float smallError = Enumerable.Range(0, 6).Max(i => MathF.Abs(sums[0][i] - 6 * small[i])) / (6 * small.Max(MathF.Abs));
                float largeError = Enumerable.Range(0, 6).Max(i => MathF.Abs(sums[0][6 + i] - 6 * large[i])) / (6 * large.Max(MathF.Abs));
                float bound = compression == "int8" ? 0.03f : 0.75f;
                Check(smallError <= bound && largeError <= bound, string.Create(CultureInfo.InvariantCulture,
                    $"{compression}: a small parameter beside a large one in one owner's piece sums within {smallError:P1} of its size (the large {largeError:P1}; bound {bound:P0})"));
            }
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void DeferredTypedLoad(Device device)
    {
        var type = TinyScaled();
        ElementTypes.Register(type);
        try
        {
            var fp8 = ElementTypes.Get("fp8");
            string rules = $"layers.*={type.Name}; layers.0.*={fp8.Name}; embed={type.Name}";
            float[] Logits(PretrainedModel model)
            {
                using var scope = new TensorScope();
                using var noGrad = Autograd.NoGrad();
                using var tokens = Tensor.From([3f, 17f, 5f, 9f, 2f, 11f], [1, 6], device);
                return model.Network.Forward(tokens).ToArray();
            }

            float[] whole;
            using (var loaded = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightTypes = rules }))
            {
                whole = Logits(loaded);
            }

            using (var deferred = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightTypes = rules, Deferred = true }))
            {
                long atLoad = deferred.BytesRead ?? -1;
                bool wasDeferred = deferred.IsDeferred;
                deferred.Place();
                Check(wasDeferred && atLoad == 0 && !deferred.IsDeferred && deferred.BytesRead > 0,
                    $"the load read nothing ({atLoad} bytes) and left the model deferred ({wasDeferred}); placed, it read {deferred.BytesRead} bytes");
                var layers = deferred.NamedModules().Where(m => m.Path.StartsWith("layers.", StringComparison.Ordinal) && m.Module is Linear).ToList();
                var wrong = layers.Where(m => !(((Linear)m.Module).PackedWeight is StoredWeight w
                    && ReferenceEquals(w.Type, m.Path.StartsWith("layers.0.", StringComparison.Ordinal) ? fp8 : type))).Select(m => m.Path).ToList();
                var table = deferred.Network.Descendants().OfType<Embedding>().Single();
                Check(layers.Count > 0 && wrong.Count == 0 && table.Format == type.Name,
                    $"every projection of the layers in its rule's type ({layers.Count}; not: {string.Join(", ", wrong)}), the table in {table.Format}");
                float[] placed = Logits(deferred);
                Check(SameBits(placed, whole), $"the deferred load's outputs are the whole load's, bit for bit (first {placed[0]} and {whole[0]})");
            }

            // A bfloat16 table of its own beside a head in the type goes where LookupTables says when the model is placed.
            string beside = $"layers.*={type.Name}; embed=bfloat16; head={type.Name}";
            using (var loaded = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightTypes = beside, LookupTables = LookupTablePlacement.DeviceMemory }))
            {
                whole = Logits(loaded);
            }

            using (var deferred = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightTypes = beside, LookupTables = LookupTablePlacement.HostMemory, Deferred = true }))
            {
                long before = (device.Backend as CudaBackend)?.PlacedOnHost ?? 0;
                deferred.Place();
                long moved = ((device.Backend as CudaBackend)?.PlacedOnHost ?? 0) - before;
                Check(deferred.Network.Descendants().OfType<Embedding>().Single().BFloat16 is not null, "the table is bfloat16, of its own");
                Check(moved == (device.Backend is CudaBackend && device.Backend.Offload is not null ? 1 : 0), $"{device}: the placed table went to system memory as asked ({moved} moved)");
                Check(SameBits(Logits(deferred), whole), "a table in system memory gives the same outputs, bit for bit");
            }

            // Values encoded for the deferred device are encoded when the weight is placed, from a copy: the caller's may change by then.
            float[] values = [.. Enumerable.Range(0, 24 * 7).Select(i => MathF.Sin(i * 0.7f))];
            using (var now = StoredWeight.Encode(type, values, 24, 7, device))
            using (var table = Embedding.FromStored(StoredWeight.Encode(type, values, 24, 7, DeferredTensors.Device)))
            {
                Array.Clear(values);
                table.To(device);
                using var expected = now.Dequantize();
                using var later = table.Stored!.Dequantize();
                Check(SameBits(later.ToArray(), expected.ToArray()), "values encoded for the deferred device are, once placed, the ones encoded at once");
            }

            ThrowsNaming<ArgumentException>(() => PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, Int8 = true, Deferred = true }).Dispose(),
                "int8 packing in a deferred load", "Int8", "PackedFormatName", ScaledTypes.Of(ElementType.Int8).Name);
            ThrowsNaming<NotSupportedException>(() => PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightTypes = "layers.*=int8", Deferred = true }).Dispose(),
                "a packing made from whole matrices in a deferred load", "int8", "block of rows", "element type");
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void TypedPipeline(Device device)
    {
        var type = TinyScaled();
        ElementTypes.Register(type);
        try
        {
            string rules = $"layers.*={type.Name}; embed={type.Name}; head={type.Name}";
            float[] ids = [3f, 17f, 5f, 9f, 2f, 11f];
            float[] whole;
            long wholeRead;
            using (var model = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = device, WeightTypes = rules }))
            {
                using var scope = new TensorScope();
                using var noGrad = Autograd.NoGrad();
                whole = model.Network.Forward(Tensor.From(ids, [1, ids.Length], device)).ToArray();
                wholeRead = FileTensorBytes(TinyLlama).Values.Sum();
            }

            var options = PipeOptions();
            var ranks = DpRun(DpTopology(device, 2), options, rank =>
            {
                using var model = PretrainedModel.Load(TinyLlama, new PretrainedOptions { Device = rank.Device, WeightTypes = rules, Deferred = true });
                var table = model.Network.Descendants().OfType<Embedding>().Single();
                bool shared = table.Head is not null;
                long atLoad = model.BytesRead ?? -1;
                using var pipe = PipelineStage.Place(model.Network, rank.Collectives, options);
                long read = model.BytesRead ?? -1;
                bool holdsTable = table.Head?.PackedWeight is StoredWeight stored && ReferenceEquals(stored.Type, type) && stored.Buffers().All(b => !DeferredTensors.IsDeferred(b));
                float[] outputs = [];
                pipe.Evaluate(1, _ => Tensor.From(ids, [1, ids.Length], rank.Device), (_, y) =>
                {
                    outputs = y.ToArray();
                    return y.Mean();
                });
                return (pipe.Stage, pipe.IsLast, Shared: shared, AtLoad: atLoad, Read: read, HoldsTable: holdsTable, Outputs: outputs);
            });

            foreach (var r in ranks)
            {
                Check(r.Shared && r.AtLoad == 0 && r.HoldsTable, $"stage {r.Stage}: one table for the lookup and the head ({r.Shared}), nothing read at the load ({r.AtLoad:N0} B), the table in {type.Name} on its device ({r.HoldsTable})");
                Check(r.Read > 0 && r.Read < wholeRead, $"stage {r.Stage}: read {r.Read:N0} B from the checkpoint of its {wholeRead:N0} B");
            }

            float[] last = ranks.Single(r => r.IsLast).Outputs;
            Check(last.Length == whole.Length && SameBits(last, whole), $"the last stage's outputs are the whole model's, bit for bit ({last.Length} and {whole.Length} values, first {last.FirstOrDefault()} and {whole[0]})");
        }
        finally
        {
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void TypedActivationGraphs(Device device)
    {
        var type = TinyScaled();
        ElementTypes.Register(type);
        // CUDA packs sequences, which a recorded step needs, on its tensor cores only: heads of 64, in bfloat16.
        using var precision = MixedPrecision.Use(device.Type == DeviceType.Cuda ? MatMulPrecision.BFloat16 : MatMulPrecision.Float32);
        string folder = WriteChatModel(TinyChatSpec() with { Dim = 128, HeadDim = 64 });
        try
        {
            var sequences = RandomSequences(24, 71);
            var options = new FineTuningOptions { Rank = 4, Alpha = 8, LearningRate = 3e-3f, BatchTokens = 160, Epochs = 2, Seed = 3, ActivationType = type.Name, CudaGraphs = true };
            var graphs = TrainTiny(folder, device, sequences, options);
            var ordinary = TrainTiny(folder, device, sequences, options with { CudaGraphs = false });
            bool runs = TypeUses.Runs(type, device.Backend, written: true, Idrak.Abstraction.Operations.Ops.KeyValueWriteStored, Idrak.Abstraction.Operations.Ops.KeyValueExpandStored);
            bool recorded = graphs.Trace.Contains("recorded one training step as a graph", StringComparison.Ordinal);
            string reason = $"activations held in {type.Name}";
            if (!device.Backend.SupportsGraphs)
            {
                Check(!recorded, $"{device} records no graphs:\n{graphs.Trace}");
            }
            else if (!runs)
            {
                Check(!recorded && graphs.Trace.Contains(reason, StringComparison.Ordinal) && graphs.Trace.Contains("through the host", StringComparison.Ordinal),
                    $"{device} writes {type.Name} through the host: not recorded, and the trace says why:\n{graphs.Trace}");
            }
            else
            {
                Check(!graphs.Trace.Contains(reason, StringComparison.Ordinal) && (recorded || graphs.Trace.Contains("graph not used (", StringComparison.Ordinal)),
                    $"{device} writes and reads {type.Name} itself: the step is recorded, or the recording's own reason is traced:\n{graphs.Trace}");
            }

            Check(graphs.Losses.Count == ordinary.Losses.Count && ordinary.Losses[^1] < ordinary.Losses[0],
                $"activations in {type.Name} train: {ordinary.Losses[0]} to {ordinary.Losses[^1]} ({graphs.Losses.Count} and {ordinary.Losses.Count} steps)");
            CloseByNorm([.. ordinary.Losses], [.. graphs.Losses], 2e-4f, "recorded and ordinary steps: losses");
            CloseByNorm(ordinary.Adapters, graphs.Adapters, 2e-4f, "recorded and ordinary steps: adapters");
            Console.WriteLine($"    {device}: activations in {type.Name}: {(recorded ? "steps recorded as graphs" : device.Backend.SupportsGraphs ? "ordinary steps (" + (runs ? "the recording's reason" : "written through the host") + ")" : "ordinary steps (no graphs on this device)")}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
            ElementTypes.Unregister(type.Name);
        }
    }

    private static void TypeSpeed(Device device)
    {
        var app = TinyScaled();
        ElementTypes.Register(app);
        try
        {
            var random = new Random(17);
            float[] Floats(int count, float scale) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() - 0.5f) * scale)];

            // The time of one call of `run`, warm: the median of 5 rounds of `reps` calls, each round drained.
            double Time(Action run, int reps)
            {
                for (int i = 0; i < 2; i++)
                {
                    run();
                }

                device.Synchronize();
                var rounds = new double[5];
                for (int r = 0; r < rounds.Length; r++)
                {
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < reps; i++)
                    {
                        run();
                    }

                    device.Synchronize();
                    rounds[r] = clock.Elapsed.TotalMilliseconds / reps;
                }

                Array.Sort(rounds);
                return rounds[2];
            }

            string Line(string what, double plain, IEnumerable<(string Name, double Ms)> typed) =>
                string.Create(CultureInfo.InvariantCulture, $"    {device}: {what}: float32 {plain:F3} ms; {string.Join("; ", typed.Select(t => $"{t.Name} {t.Ms:F3} ms ({t.Ms / plain:F2}x)"))}");

            // A decoding step of a small model (4 layers of 256, 4 heads of 64) after a prompt of 384 tokens: the cache's
            // write and attention over the filled positions in each layer.
            var spec = SmallSpec with { Dim = 256, HeadDim = 64, Heads = 4, KvHeads = 4, Layers = 4, FfDim = 512, Vocabulary = 512, MaxPositions = 448 };
            using var model = spec.Build(new RandomWeights(5), new DecoderBuildOptions { Device = device });
            int[] prompt = [.. Enumerable.Range(0, 384).Select(i => (i * 37) % spec.Vocabulary)];
            double Step(IKeyValueLayout layout)
            {
                using var context = new DecodingContext(device, 1, spec.MaxPositions, layout);
                using var noGrad = Autograd.NoGrad();
                using (var scope = new TensorScope())
                {
                    _ = model.ForwardCached(Tensor.From([.. prompt.Select(i => (float)i)], [1, prompt.Length], device), context).ToArray();
                }

                using var token = Tensor.From([7f], [1, 1], device);
                return Time(() =>
                {
                    using var scope = new TensorScope();
                    _ = model.ForwardCached(token, context);
                }, 6);                                                       // 2 + 5 · 6 = 32 steps: within the 448 positions
            }

            var int4 = ScaledTypes.Of(ElementType.Int4);
            double floatStep = Step(KeyValueLayouts.For(KeyValueFormat.Float32));
            Console.WriteLine(Line("a decoding step at 384 positions (4 layers), by cache type", floatStep,
                [(int4.Name, Step(KeyValueLayouts.For(int4))), (app.Name, Step(KeyValueLayouts.For(app))), ("bfloat16", Step(KeyValueLayouts.For(KeyValueFormat.BFloat16)))]));

            // What the fused projection kernel not writing a type costs a layer a step: one token's keys and values (8 heads of
            // 128) written after it, against float32 rows copied in (what a device without that kernel does for float32 too).
            double Write(IKeyValueLayout layout)
            {
                using var cache = new KeyValueCache(8, 1024, 128, device, layout);
                using var keys = Tensor.From(Floats(8 * 128, 1f), [8, 1, 128], device);
                using var values = Tensor.From(Floats(8 * 128, 1f), [8, 1, 128], device);
                using var position = Tensor.From([5f], [1], device);
                return Time(() => layout.Write(keys, values, cache, position), 20);
            }

            Console.WriteLine(Line("one token's keys and values written into a layer's cache after the projections", Write(KeyValueLayouts.For(KeyValueFormat.Float32)),
                [(int4.Name, Write(KeyValueLayouts.For(int4))), (app.Name, Write(KeyValueLayouts.For(app)))]));

            // The tied head (512 -> 32000) for one token, and a lookup of 64 ids from its table.
            const int Dim = 512, Vocabulary = 32000;
            var q4k = ElementTypes.Get("q4_k");
            StoredWeight Stored(ElementType type) => type.FromFloat32 is not null
                ? StoredWeight.Encode(type, Floats(Dim * Vocabulary, 0.1f), Dim, Vocabulary, device)
                : StoredWeight.FromStored(type, new byte[checked((int)(Vocabulary * type.ByteCount(Dim)))], Dim, Vocabulary, null, device);
            using var x = Tensor.From(Floats(Dim, 1f), [1, Dim], device);
            using var ids = Tensor.From([.. Enumerable.Range(0, 64).Select(_ => (float)random.Next(Vocabulary))], [1, 64], device);
            using var plainHead = new Linear(Dim, Vocabulary, bias: false, device: device, random: new Random(5));
            using var plainTable = new Embedding(Vocabulary, Dim, device, new Random(6));
            double Run(Func<Tensor> make) => Time(() =>
            {
                using var noGrad = Autograd.NoGrad();
                using var scope = new TensorScope();
                _ = make();
            }, 10);

            double floatHead = Run(() => plainHead.Forward(x)), floatLookup = Run(() => plainTable.Forward(ids));
            var heads = new List<(string, double)>();
            var lookups = new List<(string, double)>();
            foreach (var type in new[] { q4k, app })
            {
                using var head = Linear.FromPacked(Stored(type));
                using var table = Embedding.FromHead(head);
                heads.Add((type.Name, Run(() => head.Forward(x))));
                lookups.Add((type.Name, Run(() => table.Forward(ids))));
            }

            Console.WriteLine(Line("the tied head 512 -> 32000, one token", floatHead, heads));
            Console.WriteLine(Line("a lookup of 64 ids from that table", floatLookup, lookups));

            // Adam's step over a parameter of 2^20 values, its gradient set.
            double AdamStep(Func<Tensor[], Optimizer> make)
            {
                using var parameter = Tensor.Persistent(Floats(1 << 20, 1f), [1 << 20], device, requiresGrad: true);
                using (var scope = new TensorScope())
                {
                    (parameter * parameter).Sum().Backward();
                }

                using var optimizer = make([parameter]);
                return Time(optimizer.Step, 5);
            }

            double floatAdam = AdamStep(ps => new AdamW(ps, 1e-3f));
            Console.WriteLine(Line("an AdamW step over 2^20 values, by moments' type", floatAdam,
                [("bfloat16", AdamStep(ps => new StoredAdam(ps, ElementType.BFloat16, 1e-3f))), (int4.Name, AdamStep(ps => new StoredAdam(ps, int4, 1e-3f))),
                 (app.Name, AdamStep(ps => new StoredAdam(ps, app, 1e-3f)))]));
            using var refused = Tensor.Persistent(new float[1 << 12], [1 << 12], device, requiresGrad: true);
            ThrowsNaming<NotSupportedException>(() => new StoredAdam([refused], q4k).Dispose(), "q4_k moments", "q4_k", "Encoder");
        }
        finally
        {
            ElementTypes.Unregister(app.Name);
        }
    }

    private static void TypeMemory(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(TypeMemory)))
        {
            return;
        }

        var app = TinyScaled();
        ElementTypes.Register(app);
        try
        {
            var types = new[] { ElementTypes.Get("int4"), ElementTypes.Get("q4_k"), app };
            const int KvHeads = 8, Positions = 1024, HeadDim = 128, Dim = 512, Hidden = 1024, Experts = 8, Vocabulary = 32000, Moments = 1 << 20;
            var rows = new List<(string Use, long Float32, long?[] Typed)>();

            // The cache of one layer: keys and values of 8 heads over 1024 positions of 128.
            long Cache(IKeyValueLayout layout)
            {
                using var cache = new KeyValueCache(KvHeads, Positions, HeadDim, Device.Cpu, layout);
                return cache.Bytes;
            }

            rows.Add(("key/value cache", Cache(KeyValueLayouts.For(KeyValueFormat.Float32)),
                [.. types.Select(t => t.FromFloat32 is null ? (long?)null : Cache(KeyValueLayouts.For(t)))]));
            ThrowsNaming<NotSupportedException>(() => KeyValueLayouts.For(types[1]), "a cache of a type with no encoder", "q4_k", "Encoder");

            // A matrix of `inputs` x `outputs` as the type stores it (a checkpoint's own bytes for a type with no encoder).
            long Matrix(ElementType type, int inputs, int outputs)
            {
                var stored = TypeUses.For(type, "weights", written: false);
                using var weight = StoredWeight.FromStored(stored, new byte[checked((int)(outputs * stored.ByteCount(stored.RowValues(inputs))))], inputs, outputs, null, Device.Cpu);
                return weight.Bytes;
            }

            rows.Add(("experts (8 of 512 -> 1024 -> 512)", Experts * 3L * 4 * Dim * Hidden,
                [.. types.Select(t => (long?)(Experts * (2 * Matrix(t, Dim, Hidden) + Matrix(t, Hidden, Dim))))]));
            rows.Add(("embedding table (32000 x 512, one copy with a tied head)", 4L * Vocabulary * Dim, [.. types.Select(t => (long?)Matrix(t, Dim, Vocabulary))]));

            // A lookup of 64 ids from each table, warm: what reading a stored table costs a step (rows decoded as read).
            var random = new Random(3);
            using var ids = Tensor.From([.. Enumerable.Range(0, 64).Select(_ => (float)random.Next(Vocabulary))], [1, 64], Device.Cpu);
            double Lookup(Embedding table)
            {
                using (table)
                using (Autograd.NoGrad())
                {
                    for (int i = 0; i < 5; i++)
                    {
                        using var scope = new TensorScope();
                        _ = table.Forward(ids).ToArray();
                    }

                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    const int Reps = 200;
                    for (int i = 0; i < Reps; i++)
                    {
                        using var scope = new TensorScope();
                        _ = table.Forward(ids).ToArray();
                    }

                    return clock.Elapsed.TotalMicroseconds / Reps;
                }
            }

            Embedding Stored(ElementType type)
            {
                var stored = TypeUses.For(type, "weights", written: false);
                return Embedding.FromStored(StoredWeight.FromStored(stored, new byte[checked((int)(Vocabulary * stored.ByteCount(stored.RowValues(Dim))))], Dim, Vocabulary, null, Device.Cpu));
            }

            double plainLookup = Lookup(new Embedding(Vocabulary, Dim, Device.Cpu, new Random(4)));
            var lookups = types.Select(t => Lookup(Stored(t))).ToArray();
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    a lookup of 64 ids from a 32000 x 512 table, warm: float32 {plainLookup:F1} us; {string.Join("; ", types.Select((t, i) => $"{TypeUses.For(t, "weights", written: false).Name} {lookups[i]:F1} us"))}"));

            // The tied head over that table: one token's scores (a decoding step) and 64 tokens' (a prompt), warm.
            (double One, double Many) Head(Linear head)
            {
                using (head)
                using (Autograd.NoGrad())
                {
                    double Time(int tokens)
                    {
                        using var x = Tensor.From([.. Enumerable.Range(0, tokens * Dim).Select(_ => random.NextSingle() - 0.5f)], [tokens, Dim], Device.Cpu);
                        for (int i = 0; i < 3; i++)
                        {
                            using var scope = new TensorScope();
                            _ = head.Forward(x).ToArray();
                        }

                        var clock = System.Diagnostics.Stopwatch.StartNew();
                        const int Reps = 20;
                        for (int i = 0; i < Reps; i++)
                        {
                            using var scope = new TensorScope();
                            _ = head.Forward(x).ToArray();
                        }

                        return clock.Elapsed.TotalMilliseconds / Reps;
                    }

                    return (Time(1), Time(64));
                }
            }

            // Zero codes: a block's decoding runs the same instructions whatever its bytes, and decodes to no NaN or subnormal.
            StoredWeight StoredHead(ElementType type)
            {
                var stored = TypeUses.For(type, "weights", written: false);
                return StoredWeight.FromStored(stored, new byte[checked((int)(Vocabulary * stored.ByteCount(stored.RowValues(Dim))))], Dim, Vocabulary, null, Device.Cpu);
            }

            var plainHead = Head(new Linear(Dim, Vocabulary, bias: false, device: Device.Cpu, random: new Random(5)));
            var heads = types.Select(t => Head(Linear.FromPacked(StoredHead(t), null))).ToArray();
            string headTimes = string.Join("; ", types.Select((t, i) => string.Create(CultureInfo.InvariantCulture,
                $"{TypeUses.For(t, "weights", written: false).Name} {heads[i].One:F2} / {heads[i].Many:F2} ms")));
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"    the tied head (512 -> 32000), warm, 1 token / 64 tokens: float32 {plainHead.One:F2} / {plainHead.Many:F2} ms; {headTimes}"));

            // Adam's two moments and SGD's momentum over a parameter of 2^20 values, after a step.
            long State(Func<Tensor[], Optimizer> make)
            {
                using var parameter = Tensor.Persistent(new float[Moments], [Moments], Device.Cpu, requiresGrad: true);
                using var optimizer = make([parameter]);
                using (var scope = new TensorScope())
                {
                    parameter.Sum().Backward();
                }

                optimizer.Step();
                return optimizer switch { StoredAdam a => a.StateBytes, StoredSgd s => s.StateBytes, _ => 0 };
            }

            rows.Add(("Adam's moments (2^20 values)", 8L * Moments, [.. types.Select(t => t.FromFloat32 is null ? (long?)null : State(ps => new StoredAdam(ps, t)))]));
            rows.Add(("SGD's momentum (2^20 values)", 4L * Moments, [.. types.Select(t => t.FromFloat32 is null ? (long?)null : State(ps => new StoredSgd(ps, t)))]));
            using (var one = Tensor.Persistent(new float[8], [8], Device.Cpu, requiresGrad: true))
            {
                ThrowsNaming<NotSupportedException>(() => new StoredAdam([one], types[1]), "moments in a type with no encoder", "q4_k", "Encoder");
            }

            Console.WriteLine($"    {"use",-58} {"float32",12} {string.Join(" ", types.Select(t => $"{TypeUses.For(t, "weights", written: false).Name,18}"))}");
            foreach (var (use, plain, typed) in rows)
            {
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"    {use,-58} {plain,12:N0} {string.Join(" ", typed.Select(b => b is { } v ? $"{v,11:N0} {100.0 * v / plain,5:F1}%" : $"{"refused",18}"))}"));
                for (int i = 0; i < types.Length; i++)
                {
                    var stored = TypeUses.For(types[i], "weights", written: false);
                    double share = stored.BitsPerValue / 32.0, most = share * 1.1 + (use.Contains("moment", StringComparison.Ordinal) ? 0.02 : 0.005);
                    Check(typed[i] is not { } bytes || bytes <= plain * most, $"{use} as {stored.Name}: {typed[i]} bytes against {plain} as float32 ({100 * share:F1}% expected)");
                }
            }
        }
        finally
        {
            ElementTypes.Unregister(app.Name);
        }
    }
}
