// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Builds the network a <see cref="DecoderSpec"/> (Idrak.Abstraction) describes from Idrak's layers: token embedding,
/// <see cref="DecoderBlock"/>s (normalization, <see cref="CausalSelfAttention"/>, <see cref="FeedForward"/> or
/// <see cref="MixtureOfExperts"/>), final normalization and output head, in a <see cref="Sequential"/>.
/// </summary>
public static class DecoderBuilder
{
    /// <summary>
    /// Creates the model: with <paramref name="weights"/>, every layer is made from the named weights; without, from a seeded random initialization.
    /// </summary>
    /// <param name="spec">The model to create.</param>
    /// <param name="weights">The named weights to read, or null for a random initialization.</param>
    /// <param name="options">Device, context length and initialization.</param>
    public static Sequential Build(this DecoderSpec spec, IWeightSource? weights = null, DecoderBuildOptions? options = null)
    {
        options ??= new DecoderBuildOptions();
        if (spec.SlidingWindowLayers is { } windowed && windowed.Count != spec.Layers)
        {
            throw new ArgumentException($"SlidingWindowLayers has {windowed.Count} entries for {spec.Layers} layers.");
        }

        if (spec.ExpertLayers is { } expertLayers && expertLayers.Count != spec.Layers)
        {
            throw new ArgumentException($"ExpertLayers has {expertLayers.Count} entries for {spec.Layers} layers.");
        }

        if (spec.Experts < 0 || spec.Experts > 0 && (spec.ExpertsPerToken < 1 || spec.ExpertsPerToken > spec.Experts))
        {
            throw new ArgumentException($"{spec.ExpertsPerToken} experts per token of {spec.Experts}: each token goes to between 1 and {spec.Experts}.");
        }

        var mainDevice = options.Device ?? Device.Default;
        var device = mainDevice;                                         // where the part being made goes (the local functions read it)
        // The device that runs the part, where it is made elsewhere (an expert made on the host for the layer's device and
        // its cache): its weights take that device's form. Null: the part runs where it is made.
        Device? runsOn = null;
        // A weight placement's split: the first DeviceLayers layers on the device, the rest on the host device.
        var hostDevice = options.HostDevice ?? Device.Cpu;
        int deviceLayers = Math.Clamp(options.DeviceLayers ?? spec.Layers, 0, spec.Layers);
        bool split = deviceLayers < spec.Layers && hostDevice != mainDevice;
        int maxPositions = options.MaxPositions ?? spec.MaxPositions;
        // Whether a layer's projections are read in place from the checkpoint's file mapping (plan 37, W3): asked per
        // projection, for the layer being made (a split's CPU layer, a lazy build's) on the device it is made on.
        bool inLayer = false, cpuLayer = false;
        var random = new Random(options.Seed);
        var created = new List<Module>();
        Linear? head = null;
        try
        {
            // A checkpoint's float32 values made on a device a bounded piece at a time (CheckpointWeights.ReadOnto: no whole
            // host arrays of the tensor), or null: read as values.
            Tensor? Onto(string name, int[] shape) => weights is Idrak.Models.CheckpointWeights checkpoint ? checkpoint.ReadOnto(name, shape, device) : null;

            Tensor Tensor(string name, int[] shape, Func<float[]> fallback)
            {
                if (Onto(name, shape) is { } made)
                {
                    return made;
                }

                var values = weights is null ? fallback() : weights.Read(name, shape) ?? throw new InvalidDataException($"The weights have no '{name}' {Idrak.Abstraction.Tensor.FormatShape(shape)}.");
                return Idrak.Abstraction.Tensor.Persistent(values, shape, device, requiresGrad: true);
            }

            // A vector the layers read as it is (a norm's gain or shift, a bias): kept as its checkpoint stores it (its stored
            // type, never widened, never written as the weights' type), else its float32 values; and what its checkpoint
            // added to every value (0 for values read: taken off then), which the layer applies at use.
            (Tensor Values, float Added) Kept(string name, int features, Func<float[]> fallback) =>
                weights?.ReadAsStored(name, [features], device) is { } kept ? (kept, weights.AddedOffset(name)) : (Tensor(name, [features], fallback), 0f);

            // A vector of a layer that applies no added offset (a bias, a layer norm's gain or shift).
            Tensor KeptVector(string name, int features, Func<float[]> fallback)
            {
                var (kept, added) = Kept(name, features, fallback);
                if (added != 0)
                {
                    kept.Dispose();
                    throw new NotSupportedException($"'{name}' is stored with {added} added to every value, which only an RMS norm's gain applies at use; this layer applies none.");
                }

                return kept;
            }

            // An RMS norm over its gain as stored, what the checkpoint added to it applied at use with the family's offset.
            RMSNorm Rms(string name, int features)
            {
                var (gain, added) = Kept(name, features, () => Enumerable.Repeat(1f - spec.NormOffset, features).ToArray());
                return RMSNorm.FromStored(gain, spec.NormEpsilon, spec.NormOffset, added);
            }

            float[] Uniform(int count, float bound) => [.. Enumerable.Range(0, count).Select(_ => (random.NextSingle() * 2f - 1f) * bound)];

            float[] Normal(int count, float std)
            {
                var values = new float[count];
                for (int i = 0; i < count; i++)
                {
                    double u1 = 1.0 - random.NextDouble(), u2 = random.NextDouble();
                    values[i] = (float)(std * Math.Sqrt(-2 * PortableMath.Log(u1)) * PortableMath.Cos(2 * Math.PI * u2));
                }

                return values;
            }

            float[] Initial(int count, float uniformBound) => options.InitStd is { } std ? Normal(count, std) : Uniform(count, uniformBound);

            // A tied head's weights are the embedding table's transpose, [dim, vocabulary]: `tiedTable` gives the table's
            // float values (read once).
            Linear Projection(string name, int inputs, int outputs, bool bias, Func<float[]>? tiedTable = null)
            {
                int[] shape = [inputs, outputs];
                float[] Values() => tiedTable is not null ? Transpose(tiedTable(), outputs, inputs)
                    : weights?.Read($"{name}.weight", shape) ?? (weights is null
                        ? Initial(inputs * outputs, MathF.Sqrt(6f / (inputs + outputs)))
                        : throw new InvalidDataException($"The weights have no '{name}.weight' [{inputs}, {outputs}]."));
                var b = bias ? KeptVector($"{name}.bias", outputs, () => new float[outputs]) : null;
                // A weight its checkpoint stores in a type of its own: kept as stored, [out, in], never widened.
                // A projection's weight is read only by products: a checkpoint's may be held where its file lies (on a device
                // whose products read it in place: CheckpointWeights.Kept).
                var kept = tiedTable is not null ? null
                    : weights is Idrak.Models.CheckpointWeights checkpoint ? checkpoint.ReadStoredFor($"{name}.weight", [outputs, inputs], device, runsOn ?? device, inPlace: true)
                    : weights?.ReadStored($"{name}.weight", [outputs, inputs], device);
                if (kept is { } stored)
                {
                    return Linear.FromStored(stored, b);
                }

                // A float32 weight a CPU would keep as stored, made a master only so this device can compute it: no gradient
                // until a trainer makes it (a load for inference keeps a checkpoint's type).
                var master = tiedTable is null ? Onto($"{name}.weight", shape) : null;
                var projection = Linear.FromWeights(master ?? Idrak.Abstraction.Tensor.Persistent(Values(), shape, device, requiresGrad: true), b);
                return tiedTable is null && weights is Idrak.Models.CheckpointWeights computed && computed.ComputesAsMaster($"{name}.weight", [outputs, inputs], runsOn ?? device)
                    ? projection.AsComputeMaster() : projection;
            }

            Module Normalization(string name, int features)
            {
                return spec.Norm == DecoderNorm.Rms
                    ? Rms($"{name}.weight", features)
                    : LayerNorm.FromWeights(KeptVector($"{name}.weight", features, () => Enumerable.Repeat(1f, features).ToArray()),
                        KeptVector($"{name}.bias", features, () => new float[features]), spec.NormEpsilon);
            }

            // The table's float values: drawn now for a random build (so the draws keep their order), read when first needed
            // from weights.
            float[]? embeddingValues = weights is null
                ? (options.InitStd is { } embedStd ? Normal(spec.Vocabulary * spec.Dim, embedStd) : [.. Enumerable.Range(0, spec.Vocabulary * spec.Dim).Select(_ => (float)(random.NextDouble() * 2 - 1) * 0.02f)])
                : null;
            float[] EmbeddingValues() => embeddingValues ??= weights!.Read("embed.weight", [spec.Vocabulary, spec.Dim])
                ?? throw new InvalidDataException($"The weights have no 'embed.weight' [{spec.Vocabulary}, {spec.Dim}].");

            // A table its checkpoint stores in a type of its own stays as stored (a tied head then multiplies by it as stored).
            var keptTable = weights?.ReadStored("embed.weight", [spec.Vocabulary, spec.Dim], device);
            var embedding = Embedding.FromWeights(keptTable ?? Onto("embed.weight", [spec.Vocabulary, spec.Dim])
                ?? Idrak.Abstraction.Tensor.Persistent(EmbeddingValues(), [spec.Vocabulary, spec.Dim], device, requiresGrad: true));
            if (keptTable is null && weights is Idrak.Models.CheckpointWeights tableWeights && tableWeights.ComputesAsMaster("embed.weight", [spec.Vocabulary, spec.Dim], device))
            {
                embedding.AsComputeTable();                                    // float32 values only so this device can compute: untrained as stored
            }
            embedding.Name = "embed";
            created.Add(embedding);

            embeddingValues = null;
            if (spec.EmbeddingScale is { } scale)
            {
                created.Add(new Scale(scale) { Name = "embed_scale" });
            }

            if (spec.LearnedPositions)
            {
                created.Add(new PositionEmbedding(Tensor("pos.weight", [maxPositions, spec.Dim],
                    () => options.InitStd is { } std ? Normal(maxPositions * spec.Dim, std) : Uniform(maxPositions * spec.Dim, 0.02f))) { Name = "pos" });
            }

            if (spec.Dropout > 0f)
            {
                created.Add(new Dropout(spec.Dropout, new Random(random.Next())) { Name = "embed_drop" });
            }

            if (options.LazyLayers && weights is null)
            {
                throw new ArgumentException("A lazy build (LazyLayers) reads each layer's weights on its first use: give the weights.", nameof(options));
            }

            // Layer i made on `on`; its attention norm made already (a lazy build makes the norms at once: the block before
            // reads its successor's), else first, as before.
            var norms = new Module?[spec.Layers];
            DecoderBlock MakeBlock(int i, Device on)
            {
                var outer = device;
                var (outerInLayer, outerCpuLayer) = (inLayer, cpuLayer);
                (device, inLayer, cpuLayer) = (on, true, split && on == hostDevice);
                try
                {
                    return MakeBlockOn(i);
                }
                finally
                {
                    (device, inLayer, cpuLayer) = (outer, outerInLayer, outerCpuLayer);
                }
            }

            // Layer i's linear mixer from its weights under `{p}.mixer.` (LinearMixerSpec names them).
            LinearAttentionMixer LinearMixer(string p)
            {
                var m = spec.LinearMixer!;
                var s = m.Shape;
                string at = $"{p}.mixer";
                int qk = s.KeyHeads * s.KeyDim, values = s.ValueHeads * s.ValueDim, channels = 2 * qk + values, heads = s.Heads * s.ValueDim;
                Linear[] projections = m.FusedProjection
                    ? [Projection($"{at}.in_proj", spec.Dim, channels, false)]
                    : [Projection($"{at}.q_proj", spec.Dim, qk, false), Projection($"{at}.k_proj", spec.Dim, qk, false), Projection($"{at}.v_proj", spec.Dim, values, false)];
                var gateForm = LinearAttentionGates.Of(s.Gate, options.Provided);
                int gateValues = gateForm.Input(s)?.Values ?? 0;
                bool gateProjected = gateValues > 0 && (m.GateSteps.Count == 0 || !m.GateSteps[0].Step.Equals("constant", StringComparison.OrdinalIgnoreCase));
                var gateTensors = new List<(string, Tensor)>();
                foreach (var step in m.GateSteps)
                {
                    if (step.Tensor is { } named && !gateTensors.Any(g => g.Item1 == named))
                    {
                        int[] shape = step.Shape is { } given ? [.. given] : [s.Heads * Math.Max(1, gateValues)];
                        gateTensors.Add((named, Tensor($"{at}.{named}", shape, () => new float[shape.Aggregate(1, (a, d) => a * d)])));
                    }
                }

                Tensor? normGain = m.OutputNorm == LinearOutputNorm.None ? null
                    : Tensor($"{at}.norm.weight", [m.OutputNormPerHead ? heads : s.ValueDim], () => Enumerable.Repeat(1f - m.OutputNormOffset, m.OutputNormPerHead ? heads : s.ValueDim).ToArray());
                Tensor? skip = m.Skip switch
                {
                    LinearSkip.PerHead => Tensor($"{at}.D", [s.Heads], () => Enumerable.Repeat(1f, s.Heads).ToArray()),
                    LinearSkip.PerHeadChannel => Tensor($"{at}.D", [s.Heads, s.ValueDim], () => Enumerable.Repeat(1f, heads).ToArray()),
                    _ => null,
                };
                return new LinearAttentionMixer(m, spec.Dim, projections, Projection($"{at}.out_proj", heads, spec.Dim, false),
                    gateProjected ? Projection($"{at}.gate_proj", spec.Dim, s.Heads * gateValues, false) : null,
                    m.Beta ? Projection($"{at}.beta_proj", spec.Dim, s.Heads, false) : null,
                    m.OutputNorm == LinearOutputNorm.GatedRms ? Projection($"{at}.z_proj", spec.Dim, heads, false) : null,
                    m.ConvWidth > 0 ? Tensor($"{at}.conv.weight", [channels, m.ConvWidth], () => Uniform(channels * m.ConvWidth, 1f / MathF.Sqrt(m.ConvWidth))) : null,
                    m.ConvWidth > 0 && m.ConvBias ? Tensor($"{at}.conv.bias", [channels], () => new float[channels]) : null,
                    normGain, skip, gateTensors, options.Provided);
            }

            DecoderBlock MakeBlockOn(int i)
            {
                string p = $"layers.{i}";
                var attentionNorm = norms[i] ?? Normalization($"{p}.attn_norm", spec.Dim);
                ITokenMixer mixer = spec.IsLinearLayer(i) ? LinearMixer(p) : AttentionOf(i, p);
                var feedForwardNorm = spec.ParallelBlocks ? null : Normalization($"{p}.mlp_norm", spec.Dim);
                return Block(i, p, attentionNorm, mixer, feedForwardNorm);
            }

            CausalSelfAttention AttentionOf(int i, string p)
            {
                // The output gate: its own projection, or the query's rows after each head's query (AttentionGateInQuery).
                bool inQuery = spec.AttentionOutputGate && spec.AttentionGateInQuery;
                return new CausalSelfAttention(
                    Projection($"{p}.attn.q", spec.Dim, (inQuery ? 2 : 1) * spec.Heads * spec.HeadDim, spec.QkvBias),
                    Projection($"{p}.attn.k", spec.Dim, spec.KvHeads * spec.HeadDim, spec.QkvBias),
                    Projection($"{p}.attn.v", spec.Dim, spec.KvHeads * spec.HeadDim, spec.QkvBias),
                    Projection($"{p}.attn.o", spec.Heads * spec.HeadDim, spec.Dim, spec.OutputBias),
                    spec.QkNorm ? Rms($"{p}.attn.q_norm.weight", spec.HeadDim) : null,
                    spec.QkNorm ? Rms($"{p}.attn.k_norm.weight", spec.HeadDim) : null,
                    spec.Heads, spec.KvHeads, spec.HeadDim, spec.IsWindowed(i) ? spec.SlidingWindowRope ?? spec.Rope : spec.Rope, maxPositions, queryGate: inQuery)
                {
                    SlidingWindow = spec.IsWindowed(i) ? spec.SlidingWindow : null,
                    ScoreScale = spec.AttentionScale ?? 1f / MathF.Sqrt(spec.HeadDim),
                    ScoreSoftcap = spec.AttentionSoftcap,
                    OutputGate = spec.AttentionOutputGate && !inQuery ? Projection($"{p}.attn.gate", spec.Dim, spec.Heads * spec.HeadDim, false) : null,
                };
            }

            DecoderBlock Block(int i, string p, Module attentionNorm, ITokenMixer mixer, Module? feedForwardNorm)
            {
                FeedForward Dense(string name, int hidden) => new(
                    spec.Gated ? Projection($"{name}.gate", spec.Dim, hidden, spec.FeedForwardBias) : null,
                    Projection($"{name}.up", spec.Dim, hidden, spec.FeedForwardBias),
                    Projection($"{name}.down", hidden, spec.Dim, spec.FeedForwardBias),
                    spec.Activation);

                // The router and the shared expert's gate: kept as their checkpoint stores them where that is a type of its own
                // ([out, in] of it, never widened, the product of stored weights reading it), and never written as the type the
                // weights are written as (they are small, and every token's routing reads them); else float32 values.
                Linear Float(string name, int outputs) => weights?.ReadAsStored($"{name}.weight", [outputs, spec.Dim], device) is { } kept
                    ? Linear.FromStored(kept)
                    : Linear.FromWeights(Tensor($"{name}.weight", [spec.Dim, outputs], () => Initial(spec.Dim * outputs, MathF.Sqrt(6f / (spec.Dim + outputs)))));

                // A mixture's experts (plan 37, R1): where the layer is, or (an expert placement that offloads) made on the host
                // with a cache on the device; with a lazy build, placeholders each read the first time the router picks it.
                MixtureOfExperts Mixture()
                {
                    var layerDevice = device;
                    var host = hostDevice;
                    bool apart = options.Experts is { Offload: true } && layerDevice != host;
                    bool lazyExperts = options.LazyExperts && weights is not null;
                    FeedForward Expert(int j, Device on)
                    {
                        var (outer, outerRuns) = (device, runsOn);
                        // Made on the host for the layer's device: in the form the layer's device runs (its cache copies it in).
                        (device, runsOn) = (on, on == layerDevice ? outerRuns : layerDevice);
                        try
                        {
                            return Dense($"{p}.mlp.experts.{j}", spec.ExpertHidden);
                        }
                        finally
                        {
                            (device, runsOn) = (outer, outerRuns);
                        }
                    }

                    // Made in the order the weights are read: the router, the experts, the shared expert, its gate.
                    var router = Float($"{p}.mlp.router", spec.Experts);
                    FeedForward[] experts = [.. Enumerable.Range(0, spec.Experts).Select(j => lazyExperts ? ExpertPlaceholder() : Expert(j, apart ? host : layerDevice))];
                    var shared = spec.SharedExpertFfDim > 0 ? Dense($"{p}.mlp.shared", spec.SharedExpertFfDim) : null;
                    var sharedGate = spec.SharedExpertFfDim > 0 ? Float($"{p}.mlp.shared_gate", 1) : null;
                    var mixture = new MixtureOfExperts(router, experts, spec.ExpertsPerToken, spec.NormalizeTopK, shared, sharedGate);
                    if (lazyExperts)
                    {
                        mixture.LazyExperts(layerDevice, host, apart ? options.Experts!.DeviceExperts : spec.Experts, apart && options.Experts!.ColdOnCpu, Expert);
                    }
                    else if (apart)
                    {
                        mixture.OffloadExperts(layerDevice, options.Experts!.DeviceExperts, options.Experts.ColdOnCpu, host);
                    }

                    return mixture;
                }

                // An expert not read yet: its projections' shapes on the deferred device, holding no memory.
                FeedForward ExpertPlaceholder()
                {
                    using (DeferredTensors.Build())
                    {
                        var on = DeferredTensors.Device;
                        Linear Unread(int inputs, int outputs) => Linear.FromWeights(
                            Idrak.Abstraction.Tensor.Persistent(DeferredTensors.Placeholder(inputs * outputs), [inputs, outputs], on, requiresGrad: true),
                            spec.FeedForwardBias ? Idrak.Abstraction.Tensor.Persistent(DeferredTensors.Placeholder(outputs), [outputs], on, requiresGrad: true) : null);
                        return new FeedForward(spec.Gated ? Unread(spec.Dim, spec.ExpertHidden) : null, Unread(spec.Dim, spec.ExpertHidden), Unread(spec.ExpertHidden, spec.Dim),
                            spec.Activation);
                    }
                }

                Module feedForward = spec.IsExpertLayer(i) ? Mixture() : Dense($"{p}.mlp", spec.FfDim);
                return new DecoderBlock(attentionNorm, mixer, feedForwardNorm, feedForward,
                    spec.PostNorms ? Normalization($"{p}.post_attn_norm", spec.Dim) : null,
                    spec.PostNorms ? Normalization($"{p}.post_mlp_norm", spec.Dim) : null,
                    spec.Dropout > 0f ? new Dropout(spec.Dropout, new Random(random.Next())) : null) { Name = p };
            }

            Device Target(int i) => split && i >= deviceLayers ? hostDevice : mainDevice;

            // The build never passes the device: a layer the placement put there whose weights do not fit as the device
            // takes them (its driver's rounding, what else it holds) is made on the host instead, it and every layer after
            // it, and the reason said (DecoderBuildOptions.Fell); the room the partial layer took is given back first.
            bool canFall = hostDevice != mainDevice && !options.LazyLayers;
            void FallToHost(int at, ResourceLimitExceededException full)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
                mainDevice.Backend.ReleaseCachedMemory();                // the partial layer's blocks back to the driver
                (deviceLayers, split) = (at, true);
                options.Fell?.Invoke(at, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"layer {at} of {spec.Layers} did not fit {mainDevice} as it was built ({full.Message}); it and the {spec.Layers - at - 1} after it are computed by {hostDevice}"));
            }

            var slots = new Module[spec.Layers];
            for (int i = 0; i < spec.Layers; i++)
            {
                if (options.LazyLayers)
                {
                    var outer = device;
                    device = Target(i);
                    norms[i] = Normalization($"layers.{i}.attn_norm", spec.Dim);
                    device = outer;
                    slots[i] = new LazyLayer(i) { Name = $"layers.{i}" };
                }
                else if (canFall && Target(i) == mainDevice)
                {
                    try
                    {
                        slots[i] = MakeBlock(i, mainDevice);
                    }
                    catch (ResourceLimitExceededException full)
                    {
                        FallToHost(i, full);
                        slots[i] = MakeBlock(i, hostDevice);
                    }
                }
                else
                {
                    slots[i] = MakeBlock(i, Target(i));
                }

                created.Add(slots[i]);
            }

            device = mainDevice;                                         // the final norm and the head: on the device
            var norm = Normalization("norm", spec.Dim);
            norm.Name = "norm";
            created.Add(norm);
            // A tied head reads the embedding table in place. One that does not fit beside the device's layers takes the
            // last of them to the host, one at a time, until it fits (none left: the device is full).
            while (head is null)
            {
                try
                {
                    head = spec.TieEmbeddings
                        ? Linear.Tied(embedding, spec.HeadBias ? KeptVector("head.bias", spec.Vocabulary, () => new float[spec.Vocabulary]) : null)
                        : Projection("head", spec.Dim, spec.Vocabulary, spec.HeadBias);
                }
                catch (ResourceLimitExceededException full) when (canFall && deviceLayers > 0 && Target(deviceLayers - 1) == mainDevice)
                {
                    int last = deviceLayers - 1, at = created.IndexOf(slots[last]);
                    slots[last].Dispose();                                 // its device memory given back, made again on the host
                    FallToHost(last, full);
                    slots[last] = MakeBlock(last, hostDevice);
                    created[at] = slots[last];
                }
            }

            head.Name = "head";
            head.OutputSoftcap = spec.LogitSoftcap;
            created.Add(head);
            // Where each layer computes, the norms computed ahead with a block, a split's crossings (DecoderLayers.Relink); the
            // layers' manager stays with them when they are split, built lazily or follow the memory.
            var layers = new DecoderLayers(slots, norms, norm, mainDevice, split ? hostDevice : mainDevice, split ? deviceLayers : spec.Layers,
                options.LazyLayers ? (i, on) => MakeBlock(i, on) : null)
            {
                Follows = options.FollowMemory is { } follows && hostDevice != mainDevice ? follows : null,
            };
            if (layers.Follows is not null && !split)
            {
                // Following the memory from every layer on the device: the host is where the layers it gives back go.
                layers = new DecoderLayers(slots, norms, norm, mainDevice, hostDevice, spec.Layers, options.LazyLayers ? (i, on) => MakeBlock(i, on) : null)
                {
                    Follows = options.FollowMemory,
                };
            }

            layers.Relink();
            bool managed = split || options.LazyLayers || layers.Follows is not null;
            if (!managed)
            {
                foreach (var block in slots.OfType<DecoderBlock>())
                {
                    block.Layers = null;                                  // nothing moves or builds later
                }
            }

            var model = new Sequential(created) { Name = "decoder" };
            layers.Model = model;
            spec.Describe(model);
            return model;
        }
        catch
        {
            created.ForEach(m => m.Dispose());
            if (head is not null && !created.Contains(head))
            {
                head.Dispose();
            }

            throw;
        }
        finally
        {
            (weights as Idrak.Models.CheckpointWeights)?.ReleaseScratch();   // the transposed weights' scratches, made: given back
        }
    }

    private static float[] Transpose(float[] values, int rows, int columns) => HostParallel.Transpose(values, rows, columns);
}
