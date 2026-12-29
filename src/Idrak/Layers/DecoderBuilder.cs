// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// Builds the network a <see cref="DecoderSpec"/> (Idrak.Abstraction) describes from Idrak's layers: token embedding,
/// <see cref="DecoderBlock"/>s (normalization, <see cref="CausalSelfAttention"/>, <see cref="FeedForward"/> or
/// <see cref="MixtureOfExperts"/>), final normalization and output head, in a <see cref="Sequential"/>. A layer the spec gives a
/// registered part (<see cref="DecoderPart"/>: a sequence mixer in the place of attention, a token memory, residual
/// connections of another kind) is a <see cref="ComposedDecoderBlock"/> of what those kinds build.
/// </summary>
public static class DecoderBuilder
{
    /// <summary>
    /// Creates the model: with <paramref name="weights"/>, every layer is made from the named weights (and quantized to
    /// int8 on the host when <see cref="DecoderBuildOptions.Int8"/>); without, from a seeded random initialization.
    /// </summary>
    /// <param name="spec">The model to create.</param>
    /// <param name="weights">The named weights to read, or null for a random initialization.</param>
    /// <param name="options">Device, packed weight format, context length and initialization.</param>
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

        if (spec.SequenceMixerLayers is { } mixerLayers && mixerLayers.Count != spec.Layers)
        {
            throw new ArgumentException($"SequenceMixerLayers has {mixerLayers.Count} entries for {spec.Layers} layers.");
        }

        if (spec.TokenMemoryLayers is { } memoryLayers && memoryLayers.Count != spec.Layers)
        {
            throw new ArgumentException($"TokenMemoryLayers has {memoryLayers.Count} entries for {spec.Layers} layers.");
        }

        // What flows between the layers: the plain connection keeps the layers it always had, unless an app put its own under that name.
        var residual = spec.Residual ?? new DecoderPart(ResidualConnections.Plain, []);
        bool plainResidual = residual.Type.Equals(ResidualConnections.Plain, StringComparison.OrdinalIgnoreCase);
        var connections = ResidualConnections.Get(residual.Type);
        bool connected = !plainResidual || ResidualConnections.Origin(residual.Type) != Overrides.Library;
        bool Composed(int i) => connected || spec.IsMixerLayer(i) || spec.HasTokenMemory(i);
        if ((spec.ParallelBlocks || spec.PostNorms || spec.Dropout > 0f) && Enumerable.Range(0, spec.Layers).Any(Composed))
        {
            throw new ArgumentException("A decoder with a sequence mixer, a token memory or residual connections of another kind has one norm before each branch and no dropout: "
                + "ParallelBlocks, PostNorms and Dropout go with attention layers alone.");
        }

        if (spec.Experts < 0 || spec.Experts > 0 && (spec.ExpertsPerToken < 1 || spec.ExpertsPerToken > spec.Experts))
        {
            throw new ArgumentException($"{spec.ExpertsPerToken} experts per token of {spec.Experts}: each token goes to between 1 and {spec.Experts}.");
        }

        var mainDevice = options.Device ?? Device.Default;
        var device = mainDevice;                                         // where the part being made goes (the local functions read it)
        // A weight placement's split: the first DeviceLayers layers on the device, the rest on the host device.
        var hostDevice = options.HostDevice ?? Device.Cpu;
        int deviceLayers = Math.Clamp(options.DeviceLayers ?? spec.Layers, 0, spec.Layers);
        bool split = deviceLayers < spec.Layers && hostDevice != mainDevice;
        int maxPositions = options.MaxPositions ?? spec.MaxPositions;
        // Whether a layer's projections are read in place from the checkpoint's file mapping: asked per
        // projection, for the layer being made (a split's CPU layer, a lazy build's) on the device it is made on.
        var weightMapping = weights is null ? null : options.WeightMapping ?? WeightMappings.Get(WeightMappings.DefaultName);
        bool inLayer = false, cpuLayer = false;
        var random = new Random(options.Seed);
        var created = new List<Module>();
        var norms = new Module?[spec.Layers];                            // each layer's attention norm, when a lazy build makes it first
        Linear? head = null;
        try
        {
            Tensor Tensor(string name, int[] shape, Func<float[]> fallback)
            {
                return weights is null ? Idrak.Abstraction.Tensor.Persistent(fallback(), shape, device, requiresGrad: true) : Trainable(weights, name, shape, device);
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

            // The format the projections are packed in (frozen weights), or null for trainable float32 ones; a format named
            // in the options is looked up before anything is read.
            PackedFormat? packed = options.Int8 ? PackedFormat.Int8 : options.Int4 ? PackedFormat.Int4 : options.BFloat16 ? PackedFormat.BFloat16 : null;
            string? packedName = options.PackedFormatName;
            var factory = packedName is null ? null : PackedWeightFormats.Get(packedName);
            // The head's own format (a bfloat16 head beside int8 or int4 projections keeps the checkpoint's scores).
            string? headName = options.HeadFormatName;
            if (headName is not null && packed is null && factory is null)
            {
                throw new ArgumentException($"HeadFormatName '{headName}' packs the head of a build whose projections are packed (Int8, Int4, BFloat16 or PackedFormatName); this build keeps float32 weights.", nameof(options));
            }

            var headFactory = headName is null ? null : PackedWeightFormats.Get(headName);

            // Whether weights packed as `format` (by name) are the library's bfloat16 ones: those are read through
            // IWeightSource.ReadBFloat16, which a bfloat16 checkpoint answers with its stored bits (the same weights, with
            // no float32 copy of the matrix). A format or an element type an app registered under that name packs float values itself.
            static bool LibraryBFloat16(string format) => PackedWeightFormats.Find(format) is { } found && PackedWeightFormats.BuiltInOf(found) == PackedFormat.BFloat16;
            bool headBFloat16 = headName is not null ? LibraryBFloat16(headName) : packedName is not null ? LibraryBFloat16(packedName) : packed == PackedFormat.BFloat16;
            bool projectionsBFloat16 = packedName is not null ? LibraryBFloat16(packedName) : packed == PackedFormat.BFloat16;

            string? buildFormat = packedName ?? packed switch
            {
                PackedFormat.Int8 => "int8",
                PackedFormat.Int4 => "int4",
                PackedFormat.BFloat16 => "bfloat16",
                _ => null,
            };

            // The policy's type for a weight, over the build's format; null leaves it as the build makes it.
            string? Picked(string name, int inputs, int outputs, string? format) =>
                options.Types?.TypeFor(new StoredUse(name, TypeRoles.Of(name), [inputs, outputs], options.PlacedOn ?? device, format));

            // A tied head's weights are the embedding table's transpose, [dim, vocabulary]: `tiedTable` gives the table's
            // float values (read once, for a head packed from floats).
            Linear Projection(string name, int inputs, int outputs, bool bias, Func<float[]>? tiedTable = null, bool isHead = false, string? type = null)
            {
                int[] shape = [inputs, outputs];
                string? picked = type ?? Picked(name, inputs, outputs, isHead && headName is not null ? headName : buildFormat);
                bool pickedFloat = picked is not null && TypeRules.IsFloat32(picked);
                // The named format the weight is packed in, if one is named for it: the policy's, the head's or the build's.
                var own = picked is not null ? pickedFloat ? null : PackedWeightFormats.Get(picked) : isHead && headFactory is not null ? headFactory : factory;
                bool toBFloat16 = picked is not null ? !pickedFloat && LibraryBFloat16(picked) : isHead ? headBFloat16 : projectionsBFloat16;
                float[] Values() => tiedTable is not null ? Transpose(tiedTable(), outputs, inputs)
                    : weights?.Read($"{name}.weight", shape) ?? (weights is null
                        ? Initial(inputs * outputs, MathF.Sqrt(6f / (inputs + outputs)))
                        : throw new InvalidDataException($"The weights have no '{name}.weight' [{inputs}, {outputs}]."));
                var b = bias ? Tensor($"{name}.bias", [outputs], () => new float[outputs]) : null;
                if (weights is not null && toBFloat16)
                {
                    var bits = tiedTable is not null
                        ? weights.ReadBFloat16("embed.weight", [outputs, inputs], device, transposed: true)
                        : weights.ReadBFloat16($"{name}.weight", shape, device);
                    return Linear.FromPacked(bits ?? throw new InvalidDataException($"The weights have no '{(tiedTable is not null ? "embed" : name)}.weight'."), b);
                }

                if (picked is null ? packed is null && factory is null : pickedFloat)
                {
                    bool keep = options.KeepPacked && !pickedFloat;
                    // A layer's weight the file holds as the product reads it (float32, or a format kept as stored) is read
                    // there in place where the mapping asks: the same products bit for bit, no second copy.
                    if (weights is not null && tiedTable is null && inLayer && weightMapping!.Maps(new WeightMappingRequest(device, cpuLayer, options.LazyLayers))
                        && weights.ReadMapped($"{name}.weight", shape, device, keep) is { } mapped)
                    {
                        return Linear.FromPacked(mapped, b);
                    }

                    // A weight the source stores in a format of its own stays in it where the device multiplies it:
                    // the float32 product's bits, about the file's size in memory. The source counts it either way.
                    if (weights is not null && tiedTable is null && weights.ReadStored($"{name}.weight", shape, device, keep) is { } kept)
                    {
                        return Linear.FromPacked(kept, b);
                    }

                    return Linear.FromWeights(weights is not null && tiedTable is null ? Trainable(weights, $"{name}.weight", shape, device)
                        : Idrak.Abstraction.Tensor.Persistent(Values(), shape, device, requiresGrad: true), b);
                }

                // Packed weights a load keeps (PretrainedOptions.PackedCache): read back when kept for the same stored tensor,
                // shape, format and packing version; otherwise packed, then kept. Only a format whose layout comes from where
                // the format itself does (the library's for the built-in ones), so kept bits are always that format's.
                bool named = own is not null;
                string format = picked ?? (isHead && headFactory is not null ? headName! : buildFormat!);
                var cache = weights is not null ? options.PackedCache : null;
                string tensor = tiedTable is not null ? "embed.weight" : $"{name}.weight", role = tiedTable is not null ? "tied head" : "weight";
                IPackedWeightLayout? layout = null;
                string? identity = null;
                if (cache is not null && PackedWeightLayouts.Find(format) is { } found
                    && PackedWeightLayouts.Origin(format) == (named ? PackedWeightFormats.Origin(format) : Overrides.Library)
                    && weights!.IdentityOf(tensor, tiedTable is not null ? [outputs, inputs] : shape) is { } stored)
                {
                    (layout, identity) = (found, stored);
                    if (cache.TryRead(tensor, role, identity, layout, inputs, outputs, device) is { } kept)
                    {
                        return Linear.FromPacked(kept, b);
                    }
                }

                float[]? whole = null;                                                   // the weight by outputs, from a source that reads it whole only
                var weight = Pack();
                if (layout is not null && weight is IKernelPackedWeight made && layout.Keeps(made))
                {
                    cache!.Write(tensor, role, identity!, layout, made);
                }

                return Linear.FromPacked(weight, b);

                // Outputs [first, first + count) of the weight, each one's inputs after another: read as a block where the
                // source can, else from the weight read whole once.
                void Outputs(int first, int count, Span<float> destination)
                {
                    if (whole is null && weights!.ReadColumns($"{name}.weight", shape, first, count, destination))
                    {
                        return;
                    }

                    whole ??= Transpose(Values(), inputs, outputs);
                    whole.AsSpan(first * inputs, count * inputs).CopyTo(destination);
                }

                IPackedWeight Pack()
                {
                    if (tiedTable is not null && !named && packed is PackedFormat.Int8 or PackedFormat.Int4)
                    {
                        // A tied head's column j is the table's row j: packed from blocks of the table's rows, read a block at a
                        // time where the weights can (TableRows), so neither the table nor its transpose is held as float32.
                        return packed == PackedFormat.Int4 ? Int4Weight.QuantizeColumns(inputs, outputs, device, TableRows)
                            : Int8Weight.QuantizeColumns(inputs, outputs, device, TableRows);
                    }

                    if (weights is not null && own is IStreamedFormat streamed)
                    {
                        // Encoded from blocks of the checkpoint's rows where it reads them: no float32 matrix is held.
                        return (tiedTable is not null ? weights.ReadEncoded(streamed, "embed.weight", [outputs, inputs], device, transposed: true)
                                : weights.ReadEncoded(streamed, tensor, shape, device))
                            ?? throw new InvalidDataException($"The weights have no '{tensor}' [{inputs}, {outputs}].");
                    }

                    if (options.PlacedOn is not null)
                    {
                        throw new NotSupportedException($"A deferred load reads '{tensor}' when its layer is placed, a block of rows at a time, and the packed format '{format}' takes the whole matrix at once: "
                            + $"name an element type instead ({ScaledTypes.Of(ElementType.Int4).Name}, {ScaledTypes.Of(ElementType.Int8).Name}, fp8, bfloat16, one of your own), or load the model whole (PretrainedOptions.Deferred off, IDRAK_CLUSTER_OWN_TENSORS=0).");
                    }

                    if (weights is not null && !named && packed is PackedFormat.Int8 or PackedFormat.Int4)
                    {
                        // The same of a projection the source reads by its outputs: packed from blocks of them.
                        return packed == PackedFormat.Int4 ? Int4Weight.QuantizeColumns(inputs, outputs, device, Outputs)
                            : Int8Weight.QuantizeColumns(inputs, outputs, device, Outputs);
                    }

                    if (weights is not null && own is not null)
                    {
                        // A format of the app's own, from the same blocks where it packs those, else from the matrix whole.
                        return PackedWeightFormats.Pack(own, inputs, outputs, device, tiedTable is not null ? TableRows : Outputs, Values);
                    }

                    return own is not null ? PackedWeightFormats.Pack(own, Values(), inputs, outputs, device)
                        : PackedWeightFormats.Pack(packed!.Value, Values(), inputs, outputs, device);
                }
            }

            Module Normalization(string name, int features)
            {
                var gain = Tensor($"{name}.weight", [features], () => Enumerable.Repeat(spec.Norm == DecoderNorm.Rms ? 1f - spec.NormOffset : 1f, features).ToArray());
                return spec.Norm == DecoderNorm.Rms
                    ? RMSNorm.FromWeights(gain, spec.NormEpsilon, spec.NormOffset)
                    : LayerNorm.FromWeights(gain, Tensor($"{name}.bias", [features], () => new float[features]), spec.NormEpsilon);
            }

            // A small projection kept in float32 whatever the build's format.
            Linear Exact(string name, int inputs, int outputs) => Linear.FromWeights(Tensor($"{name}.weight", [inputs, outputs],
                () => Initial(inputs * outputs, MathF.Sqrt(6f / (inputs + outputs)))));

            // A table a part reads by rows: a new model's drawn, a checkpoint's held as the options say (RowTables).
            IRowTable RowTable(string name, IReadOnlyList<int> partRows, int width)
            {
                long rows = partRows.Sum(r => (long)r);
                if (weights is null)
                {
                    return new Models.RowTableKinds.DrawnRows(Uniform(checked((int)(rows * width)), 0.02f), width);
                }

                string? type = Picked(name, checked((int)rows), width, null);
                return (options.RowTables ?? RowTables.Get(RowTables.DefaultName))
                    .Open(new RowTableRequest(weights, name, partRows, width, type is not null && TypeRules.IsFloat32(type) ? null : type));
            }

            // What a registered kind builds its part with, its weights named under `prefix`.
            PartBuilder Part(DecoderPart part, int layer, string prefix) => new(spec, part, layer, device, maxPositions, prefix)
            {
                MakeProjection = (name, inputs, outputs, exact) => exact ? Exact(name, inputs, outputs) : Projection(name, inputs, outputs, bias: false),
                MakeParameter = Tensor,
                // A lazy build made each layer's first norm already.
                MakeNormalization = (name, features) => layer >= 0 && norms[layer] is { } made && name == $"layers.{layer}.attn_norm" ? made : Normalization(name, features),
                MakeTable = RowTable,
                Draw = Uniform,
            };

            // The table's float values: drawn now for a random build (so the draws keep their order), read when first needed
            // from weights (a frozen build with a bfloat16 head or table may never need them).
            float[]? embeddingValues = weights is null
                ? (options.InitStd is { } embedStd ? Normal(spec.Vocabulary * spec.Dim, embedStd) : [.. Enumerable.Range(0, spec.Vocabulary * spec.Dim).Select(_ => (float)(random.NextDouble() * 2 - 1) * 0.02f)])
                : null;
            float[] EmbeddingValues() => embeddingValues ??= weights!.Read("embed.weight", [spec.Vocabulary, spec.Dim])
                ?? throw new InvalidDataException($"The weights have no 'embed.weight' [{spec.Vocabulary}, {spec.Dim}].");

            // Rows [first, first + count) of the table into `destination`: from its values when they are held (a random build),
            // else read as a block where the weights can (ITensorStore.ReadRows), else from the table read whole once.
            void TableRows(int first, int count, Span<float> destination)
            {
                if (embeddingValues is null && weights is not null && weights.ReadRows("embed.weight", [spec.Vocabulary, spec.Dim], first, count, destination))
                {
                    return;
                }

                EmbeddingValues().AsSpan(first * spec.Dim, count * spec.Dim).CopyTo(destination);
            }
            // Frozen-weight builds keep the table as bfloat16 (half the memory; lossless for bfloat16 checkpoints).
            bool frozen = packed is not null || factory is not null;
            // A packed tied head gets its own copy of the table: made now, so the table's float values are not kept alive
            // while every layer is read (a float tied head reads the embedding in place; see below); an int8 or int4 one is
            // packed from blocks of the table's rows (TableRows), with no float32 table or transpose. When that
            // copy is bfloat16, it is the only one: the embedding reads its columns (the same bfloat16 values the table
            // would hold, so lookups are unchanged bit for bit), which saves the table's memory once more. Heads in
            // other formats (int8, int4, one's own) keep a separate bfloat16 table, since the head's values differ from it;
            // HeadFormatName "bfloat16" keeps one table beside int8 or int4 projections. A bfloat16 head and table from
            // weights are read as bfloat16 (IWeightSource.ReadBFloat16): a bfloat16 checkpoint's table is then never held
            // as float32, whole or transposed. A head stored in an element type is the only table too, where the device looks
            // rows up in that type (WeightStorage.Gathers): a table a file stores in a format of its own (KeepPacked), a
            // named type, or the type a policy picks for either.
            string? tableType = Picked("embed", spec.Vocabulary, spec.Dim, frozen ? "bfloat16" : null);
            bool tableFloat = tableType is not null && TypeRules.IsFloat32(tableType);
            string? headType = spec.TieEmbeddings ? Picked("head", spec.Dim, spec.Vocabulary, headName ?? buildFormat) : null;
            bool headFloat = headType is not null && TypeRules.IsFloat32(headType);

            // The table stored in the element type of this name, encoded from blocks of its rows.
            StoredWeight StoredTable(string type)
            {
                var stored = TypeUses.For(ElementTypes.Find(type)
                    ?? throw new NotSupportedException($"The embedding table cannot be stored as '{type}': it is a packed format with no row lookup; name an element type ({string.Join(", ", ElementTypes.Names)})."), Embedding.Use);
                TypeUses.Check(stored, options.PlacedOn ?? device, Embedding.Use, written: false, Abstraction.Operations.Ops.StoredGather);
                if (options.PlacedOn is not null && weights is not null)
                {
                    // A deferred load: encoded from the checkpoint's rows when the table is placed.
                    return (PackedWeightFormats.For(stored) is IStreamedFormat later
                            ? weights.ReadEncoded(later, "embed.weight", [spec.Vocabulary, spec.Dim], device, transposed: true) as StoredWeight : null)
                        ?? throw new NotSupportedException($"A deferred load encodes the embedding table in {stored.Name} when it is placed, a block of rows at a time, and the format "
                            + $"registered as '{stored.Name}' takes the whole table at once: load the model whole (PretrainedOptions.Deferred off, IDRAK_CLUSTER_OWN_TENSORS=0).");
                }

                return StoredWeight.FromRows(stored, spec.Vocabulary, spec.Dim, device, (first, count, destination) =>
                {
                    TableRows(first, count, destination);
                    return true;
                }, transposed: true)!;
            }

            // The table as the file stores it, when it is in a format of its own the load keeps and nothing names another.
            StoredWeight? FileTable() => weights is null || frozen || tableType is not null || headType is not null ? null
                : weights.ReadStoredTable("embed.weight", [spec.Vocabulary, spec.Dim], device, options.KeepPacked);
            Tensor? HeadBias() => spec.HeadBias ? Tensor("head.bias", [spec.Vocabulary], () => new float[spec.Vocabulary]) : null;
            if (spec.TieEmbeddings)
            {
                if (headType is null && tableType is not null && !tableFloat)
                {
                    // The policy names the table only: the head is that table.
                    head = LibraryBFloat16(tableType) ? Projection("head", spec.Dim, spec.Vocabulary, spec.HeadBias, EmbeddingValues, isHead: true, type: tableType)
                        : Linear.FromPacked(StoredTable(tableType), HeadBias());
                }
                else if (headType is not null ? !headFloat || tableType is not null && !tableFloat : frozen)
                {
                    head = Projection("head", spec.Dim, spec.Vocabulary, spec.HeadBias, EmbeddingValues, isHead: true);
                }
                else if (FileTable() is { } kept)
                {
                    head = Linear.FromPacked(kept, HeadBias());
                }
            }

            // A stored head is the table where the table is named in its type (a table of its own would be read by the same
            // lookup, so it would only take the memory twice), or where none is named and the device looks rows up in that
            // type itself (else a bfloat16 or float32 table of its own looks rows up faster than the host would).
            bool Shared(Linear packedHead) => packedHead.BFloat16 is not null ? tableType is null || LibraryBFloat16(tableType)
                : packedHead.PackedWeight is StoredWeight one
                    && (tableType is null ? WeightStorage.Gathers((options.PlacedOn ?? device).Backend, one.Type)
                        : ElementTypes.Find(tableType) is { } named && !tableFloat && ReferenceEquals(TypeUses.For(named, Embedding.Use), one.Type));
            var embedding = head is not null && Shared(head) ? Embedding.FromHead(head)
                : tableType is not null && !tableFloat && !LibraryBFloat16(tableType) ? Embedding.FromStored(StoredTable(tableType))
                : tableType is not null ? tableFloat ? FloatTable() : BFloat16Table()
                : frozen && !headFloat ? LibraryBFloat16("bfloat16") ? BFloat16Table() : Embedding.FromStored(StoredTable("bfloat16"))   // an app's version of the type
                : !spec.TieEmbeddings && FileTable() is { } own ? Embedding.FromStored(own)
                : FloatTable();

            Embedding BFloat16Table() => Embedding.FromBFloat16(embeddingValues is not null || weights is null
                ? BFloat16Weight.FromValues(EmbeddingValues(), spec.Vocabulary, spec.Dim, device)
                : weights.ReadBFloat16("embed.weight", [spec.Vocabulary, spec.Dim], device)
                    ?? throw new InvalidDataException($"The weights have no 'embed.weight' [{spec.Vocabulary}, {spec.Dim}]."));

            Embedding FloatTable() =>
                Embedding.FromWeights(embeddingValues is null && weights is not null ? Trainable(weights, "embed.weight", [spec.Vocabulary, spec.Dim], device)
                    : Idrak.Abstraction.Tensor.Persistent(EmbeddingValues(), [spec.Vocabulary, spec.Dim], device, requiresGrad: true));
            embedding.Name = "embed";
            embedding.FeedsTokens = spec.TokenMemory is not null;
            created.Add(embedding);
            if (embedding.BFloat16 is not null)
            {
                embedding.Placement = options.LookupTables ?? ComputeResources.LookupTables;   // a deferred build's table: when it is placed
            }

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

            if (connected && connections.Enter(Part(residual, -1, "enter")) is { } enter)
            {
                enter.Name = "enter";
                created.Add(enter);
            }

            if (options.LazyLayers && weights is null)
            {
                throw new ArgumentException("A lazy build (LazyLayers) reads each layer's weights on its first use: give the weights.", nameof(options));
            }

            // Layer i made on `on`; its attention norm made already (a lazy build makes the norms at once: the block before
            // reads its successor's), else first, as before.
            DecoderLayer MakeBlock(int i, Device on)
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

            DecoderLayer MakeBlockOn(int i)
            {
                string p = $"layers.{i}";
                bool composed = Composed(i);
                var memory = spec.HasTokenMemory(i) ? TokenMemories.Get(spec.TokenMemory!.Type).Build(Part(spec.TokenMemory, i, $"{p}.memory")) : null;
                var mixing = composed ? connections.Connect(Part(residual, i, $"{p}.{(plainResidual ? "attn_norm" : "attn_mix")}")) : null;
                var attentionNorm = composed ? null : norms[i] ?? Normalization($"{p}.attn_norm", spec.Dim);
                var mixer = spec.IsMixerLayer(i) ? SequenceMixers.Get(spec.SequenceMixer!.Type).Build(Part(spec.SequenceMixer, i, $"{p}.mixer")) : null;
                var attention = mixer is not null ? null : new CausalSelfAttention(
                    Projection($"{p}.attn.q", spec.Dim, spec.Heads * spec.HeadDim, spec.QkvBias),
                    Projection($"{p}.attn.k", spec.Dim, spec.KvHeads * spec.HeadDim, spec.QkvBias),
                    Projection($"{p}.attn.v", spec.Dim, spec.KvHeads * spec.HeadDim, spec.QkvBias),
                    Projection($"{p}.attn.o", spec.Heads * spec.HeadDim, spec.Dim, spec.OutputBias),
                    spec.QkNorm ? RMSNorm.FromWeights(Tensor($"{p}.attn.q_norm.weight", [spec.HeadDim], () => Enumerable.Repeat(1f - spec.NormOffset, spec.HeadDim).ToArray()), spec.NormEpsilon, spec.NormOffset) : null,
                    spec.QkNorm ? RMSNorm.FromWeights(Tensor($"{p}.attn.k_norm.weight", [spec.HeadDim], () => Enumerable.Repeat(1f - spec.NormOffset, spec.HeadDim).ToArray()), spec.NormEpsilon, spec.NormOffset) : null,
                    spec.Heads, spec.KvHeads, spec.HeadDim, spec.IsWindowed(i) ? spec.SlidingWindowRope ?? spec.Rope : spec.Rope, maxPositions)
                {
                    SlidingWindow = spec.IsWindowed(i) ? spec.SlidingWindow : null,
                    ScoreScale = spec.AttentionScale ?? 1f / MathF.Sqrt(spec.HeadDim),
                    ScoreSoftcap = spec.AttentionSoftcap,
                    Gate = spec.AttentionGate ? Projection($"{p}.attn.g", spec.Dim, spec.Heads * spec.HeadDim, spec.QkvBias) : null,
                    Selector = spec.KeySelector is { } selector ? KeySelectors.Get(selector.Type).Build(Part(selector, i, $"{p}.attn.select")) : null,
                };
                var feeding = composed ? connections.Connect(Part(residual, i, $"{p}.{(plainResidual ? "mlp_norm" : "mlp_mix")}")) : null;
                var feedForwardNorm = composed || spec.ParallelBlocks ? null : Normalization($"{p}.mlp_norm", spec.Dim);
                FeedForward Dense(string name, int hidden) => new(
                    spec.Gated ? Projection($"{name}.gate", spec.Dim, hidden, spec.FeedForwardBias) : null,
                    Projection($"{name}.up", spec.Dim, hidden, spec.FeedForwardBias),
                    Projection($"{name}.down", hidden, spec.Dim, spec.FeedForwardBias),
                    spec.Activation);

                // The router and the shared expert's gate stay float32 in every build: they are small, and a packed
                // router's rounding could change which experts a token goes to.
                Linear Float(string name, int outputs) => Linear.FromWeights(Tensor($"{name}.weight", [spec.Dim, outputs],
                    () => Initial(spec.Dim * outputs, MathF.Sqrt(6f / (spec.Dim + outputs)))));

                // A mixture's experts: where the layer is, or (an expert placement that offloads) made on the host
                // with a cache on the device; with a lazy build, placeholders each read the first time the router picks it.
                MixtureOfExperts Mixture()
                {
                    var layerDevice = device;
                    var host = hostDevice;
                    bool apart = options.Experts is { Offload: true } && layerDevice != host;
                    bool lazyExperts = options.LazyExperts && weights is not null;
                    FeedForward Expert(int j, Device on)
                    {
                        var outer = device;
                        device = on;
                        try
                        {
                            return Dense($"{p}.mlp.experts.{j}", spec.ExpertHidden);
                        }
                        finally
                        {
                            device = outer;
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
                        mixture.LazyExperts(layerDevice, host, apart ? options.Experts!.DeviceExperts : spec.Experts, apart && options.Experts!.ColdOnCpu, Expert, options.Experts?.HostCopies);
                    }
                    else if (apart)
                    {
                        mixture.OffloadExperts(layerDevice, options.Experts!.DeviceExperts, options.Experts.ColdOnCpu, host, options.Experts.HostCopies);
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
                if (composed)
                {
                    return new ComposedDecoderBlock(mixing!, attention, mixer, feeding!, feedForward, connections.Width(spec, residual), memory) { Name = p };
                }

                return new DecoderBlock(attentionNorm!, attention!, feedForwardNorm, feedForward,
                    spec.PostNorms ? Normalization($"{p}.post_attn_norm", spec.Dim) : null,
                    spec.PostNorms ? Normalization($"{p}.post_mlp_norm", spec.Dim) : null,
                    spec.Dropout > 0f ? new Dropout(spec.Dropout, new Random(random.Next())) : null) { Name = p };
            }

            Device Target(int i) => split && i >= deviceLayers ? hostDevice : mainDevice;
            var slots = new Module[spec.Layers];
            for (int i = 0; i < spec.Layers; i++)
            {
                if (options.LazyLayers)
                {
                    var outer = device;
                    device = Target(i);
                    norms[i] = plainResidual && !spec.HasTokenMemory(i) ? Normalization($"layers.{i}.attn_norm", spec.Dim) : null;
                    device = outer;
                    slots[i] = new LazyLayer(i) { Name = $"layers.{i}" };
                }
                else
                {
                    slots[i] = MakeBlock(i, Target(i));
                }

                created.Add(slots[i]);
            }

            device = mainDevice;                                         // the final norm and the head: on the device
            string last = plainResidual ? "norm" : "leave";
            var norm = connected ? connections.Leave(Part(residual, -1, last)) : Normalization(last, spec.Dim);
            norm.Name = last;
            created.Add(norm);
            // A float tied head reads the embedding table in place; packed tied heads were made with the embedding.
            head ??= spec.TieEmbeddings
                ? Linear.Tied(embedding, HeadBias())
                : Projection("head", spec.Dim, spec.Vocabulary, spec.HeadBias, isHead: true);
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
                foreach (var block in slots.OfType<DecoderLayer>())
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
    }

    // A registered kind's view of the build: each weight under the part's prefix, made by the build's own functions.
    private sealed class PartBuilder(DecoderSpec spec, DecoderPart part, int layer, Device device, int maxPositions, string prefix) : IDecoderPartBuilder
    {
        public required Func<string, int, int, bool, Module> MakeProjection { get; init; }

        public required Func<string, int[], Func<float[]>, Tensor> MakeParameter { get; init; }

        public required Func<string, int, Module> MakeNormalization { get; init; }

        public required Func<string, IReadOnlyList<int>, int, IRowTable> MakeTable { get; init; }

        public required Func<int, float, float[]> Draw { get; init; }

        public DecoderSpec Spec => spec;

        public DecoderPart Part => part;

        public int Layer => layer;

        public Device Device => device;

        public int MaxPositions => maxPositions;

        public Module Projection(string name, int inputs, int outputs, bool exact = false) => MakeProjection(Full(name), inputs, outputs, exact);

        public Tensor Parameter(string name, int[] shape, Func<float[]> initial) => MakeParameter(Full(name), shape, initial);

        public Module Normalization(string name, int features) => MakeNormalization(Full(name), features);

        public IRowTable Table(string name, IReadOnlyList<int> partRows, int width) => MakeTable(Full(name), partRows, width);

        public float[] Uniform(int count, float bound) => Draw(count, bound);

        private string Full(string name) => string.IsNullOrEmpty(name) ? prefix : $"{prefix}.{name}";
    }

    private static float[] Transpose(float[] values, int rows, int columns) => HostParallel.Transpose(values, rows, columns);

    // The float32 weight `name` [shape] on `device`, a parameter: read straight into its memory where the source can, else a
    // piece at a time.
    private static Tensor Trainable(IWeightSource weights, string name, int[] shape, Device device) =>
        Models.StoredWeights.Filled(shape, device, requiresGrad: true, shape[0], values => weights.ReadInto(name, shape, values),
            (columns, first, count, values) => shape.Length == 2 && (columns ? weights.ReadColumns(name, shape, first, count, values) : weights.ReadRows(name, shape, first, count, values)),
            () => weights.Read(name, shape) ?? throw new InvalidDataException($"The weights have no '{name}' {Idrak.Abstraction.Tensor.FormatShape(shape)}."));
}
