// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// The weights' format <see cref="PretrainedModel.Load"/> chose (<see cref="PretrainedOptions.AutoWeights"/>), measured
/// before any weight was read: the bytes the weights take in it, the working memory beside them (the key/value caches
/// for <see cref="Context"/> tokens, a step's scores, the headroom), and what the device reported free.
/// </summary>
/// <param name="Format">The format chosen: "float32", "bfloat16", "int8" or "int4" (<see cref="AutoWeights.Formats"/>), or
/// <see cref="AutoWeights.AsStored"/>.</param>
/// <param name="WeightBytes">The bytes the weights take in it.</param>
/// <param name="WorkingBytes">The working memory kept beside them.</param>
/// <param name="AvailableBytes">The bytes the device reported free (or the budget given), or null when it reports none.</param>
/// <param name="Context">The tokens the key/value caches were counted for.</param>
public sealed record WeightsChoice(string Format, long WeightBytes, long WorkingBytes, long? AvailableBytes, int Context)
{
    /// <summary>The weights and the working memory.</summary>
    public long NeededBytes => WeightBytes + WorkingBytes;

    /// <summary>Whether it fits the memory reported free (true when the device reports none).</summary>
    public bool Fits => AvailableBytes is not { } free || NeededBytes <= free;

    /// <summary>Whether the load goes on with part of the model in system memory (nothing fits, and offload is on).</summary>
    public bool Offload { get; init; }

    /// <summary>"int8 (auto): 8.1 GB of weights and 0.6 GB of working memory for 4096 tokens, of 14.2 GB free".</summary>
    public override string ToString() =>
        $"{Format} (auto): {AutoWeights.Gigabytes(WeightBytes)} of weights and {AutoWeights.Gigabytes(WorkingBytes)} of working memory for {Context} tokens"
        + (AvailableBytes is { } free ? $", of {AutoWeights.Gigabytes(free)} free" : ", the device reports no free memory")
        + (Offload ? "; it does not fit, so part of it goes to system memory (offload)" : "");
}

/// <summary>
/// The weights "auto" choice of <see cref="PretrainedModel.Load"/> (<see cref="PretrainedOptions.AutoWeights"/>): the
/// largest of <see cref="Formats"/> whose weights and working memory fit the memory the device reports free now
/// (<c>Backend.AvailableMemory</c>: its free memory and its pool's reusable blocks, less its reserve), counted from the
/// model's spec before any weight is read. Card-agnostic: every figure is measured or read from the model.
/// </summary>
public static class AutoWeights
{
    /// <summary>The formats tried, the largest first: float32, bfloat16, int8, int4.</summary>
    public static IReadOnlyList<string> Formats { get; } = ["float32", "bfloat16", "int8", "int4"];

    /// <summary>
    /// The choice for a checkpoint most of whose weights are stored in packed types: each stays in the type the file stores it
    /// in. It is tried before every other format, and only formats that take less memory are tried after it: a packed weight
    /// written again in a larger format takes more memory and is no closer to the model it came from.
    /// </summary>
    public const string AsStored = "as stored";

    /// <summary>The variable that names the formats tried where the options name none: <c>IDRAK_AUTO_WEIGHTS_FORMATS</c>.</summary>
    public const string EnvironmentVariable = "IDRAK_AUTO_WEIGHTS_FORMATS";

    /// <summary>
    /// The formats <see cref="EnvironmentVariable"/> names, the largest first, separated by commas (any registered packed format
    /// or element type: "bfloat16,fp8,int4"), or null when it is not set: <see cref="PretrainedOptions.AutoWeightsFormats"/> wins.
    /// </summary>
    public static IReadOnlyList<string>? EnvironmentFormats =>
        Environment.GetEnvironmentVariable(EnvironmentVariable) is { Length: > 0 } text && text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) is { Length: > 0 } names
            ? names : null;

    /// <summary>The context the caches are counted for when neither the options nor the load give one: 4096 tokens (<see cref="PretrainedOptions.AutoWeightsContext"/>).</summary>
    public const int DefaultContext = 4096;

    /// <summary>The share of the weights' bytes kept free beside the working memory when the options give none: 0.1 (<see cref="PretrainedOptions.AutoWeightsHeadroom"/>).</summary>
    public const double DefaultHeadroom = 0.1;

    /// <summary>
    /// The bytes a weight takes in <paramref name="format"/>, its share of the scales counted: float32 4, bfloat16 2, int8 1
    /// and 1/16, int4 5/8; any other element type its bits a value (<see cref="Abstraction.ElementType.BitsPerValue"/>, a
    /// plain integer type in its scaled form), and a packed format of an app's own what a small matrix packed in it takes.
    /// </summary>
    /// <exception cref="ArgumentException">Neither a format nor an element type of that name is registered.</exception>
    /// <exception cref="NotSupportedException">It names a type that cannot be read or written (the message says what it lacks).</exception>
    public static double BytesPerWeight(string format)
    {
        ArgumentNullException.ThrowIfNull(format);
        switch (format)
        {
            case "float32": return 4;
            case "bfloat16": return 2;
            case "int8": return 1.0625;
            case "int4": return 0.625;
        }

        if (TypeRules.IsFloat32(format))
        {
            return 4;
        }

        var packed = PackedWeightFormats.Find(format)
            ?? throw new ArgumentException($"The weights choice counts {string.Join(", ", Formats)}, a registered packed format or any registered element type, not '{format}'.", nameof(format));
        if (BytesPerValue.TryGetValue(packed, out var counted))
        {
            return (double)counted;
        }

        // Packed small, on the CPU: what its values, scales and padding come to for a matrix of a common width.
        const int Rows = 256, Columns = 32;
        using var sample = PackedWeightFormats.Pack(packed, new float[Rows * Columns], Rows, Columns, Device.Cpu);
        double bytes = (double)sample.Bytes / (Rows * Columns);
        BytesPerValue.AddOrUpdate(packed, bytes);
        return bytes;
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<IPackedFormat, object> BytesPerValue = [];

    /// <summary>
    /// The bytes <paramref name="spec"/>'s weights take in <paramref name="format"/>: float32 4 a weight; bfloat16 2; int8 1
    /// and its scales (1/16 more); int4 about 5 bits. With int8 and int4 the projections and the head are packed and the
    /// token table stays beside them in bfloat16. Any other format or element type counts <see cref="BytesPerWeight"/>, a
    /// tied table once (the head is the table). A table read by rows (<see cref="DecoderSpec.TokenTableValues"/>) is not
    /// counted: it is not held on the device.
    /// </summary>
    /// <exception cref="ArgumentException">Neither a format nor an element type of that name is registered.</exception>
    public static long WeightBytes(DecoderSpec spec, string format)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(format);
        long parameters = DeviceParameters(spec);
        long table = (long)spec.Vocabulary * spec.Dim;
        long projections = Math.Max(0, parameters - (spec.TieEmbeddings ? table : 2 * table));
        return format switch
        {
            "float32" => parameters * 4,
            "bfloat16" => parameters * 2,
            "int8" => (long)((projections + table) * 1.0625) + table * 2,
            "int4" => (long)((projections + table) * 0.625) + table * 2,
            _ => (long)((projections + table) * BytesPerWeight(format)) + (spec.TieEmbeddings ? 0 : table * 2),
        };
    }

    // The weights a model holds on its device: all but the tables read by rows.
    private static long DeviceParameters(DecoderSpec spec) => spec.ParameterCount - spec.TokenTableValues;

    // The layers that keep a key and a value per position (the others carry a state: DecoderSpec.StateValues).
    private static int CachedLayers(DecoderSpec spec) => Enumerable.Range(0, spec.Layers).Count(i => !spec.IsMixerLayer(i));

    // The bytes of a sequence's caches: float32 keys and values of `context` positions, and the layers' states.
    private static long CacheBytes(DecoderSpec spec, int context) =>
        (2L * CachedLayers(spec) * spec.KvHeads * spec.HeadDim * Math.Max(1, context) + spec.StateValues) * sizeof(float);

    // A decoder layer's projections as its build names them, with their shapes and how many there are of each. The parts a
    // registered kind builds name their own: each counts as one projection of its weights.
    private static IEnumerable<(string Name, int Inputs, int Outputs, int Count)> Projections(DecoderSpec spec, int layer, bool expertsOnly = false)
    {
        string p = $"layers.{layer}";
        if (!expertsOnly && spec.SequenceMixer is { } mixer && spec.IsMixerLayer(layer))
        {
            yield return ($"{p}.mixer.qkv", spec.Dim, (int)(SequenceMixers.Get(mixer.Type).ParameterCount(spec, mixer) / spec.Dim), 1);
        }
        else if (!expertsOnly)
        {
            if (spec.AttentionGate)
            {
                yield return ($"{p}.attn.g", spec.Dim, spec.Heads * spec.HeadDim, 1);
            }

            if (spec.KeySelector is { } selector)
            {
                yield return ($"{p}.attn.select.qk", spec.Dim, (int)(KeySelectors.Get(selector.Type).ParameterCount(spec, selector) / spec.Dim), 1);
            }

            yield return ($"{p}.attn.q", spec.Dim, spec.Heads * spec.HeadDim, 1);
            yield return ($"{p}.attn.k", spec.Dim, spec.KvHeads * spec.HeadDim, 1);
            yield return ($"{p}.attn.v", spec.Dim, spec.KvHeads * spec.HeadDim, 1);
            yield return ($"{p}.attn.o", spec.Heads * spec.HeadDim, spec.Dim, 1);
        }

        if (!expertsOnly && spec.Residual is { } residual)
        {
            // Every layer's share of the decoder's connections.
            yield return ($"{p}.attn_mix.down", spec.Dim, (int)(ResidualConnections.Get(residual.Type).ParameterCount(spec, residual) / spec.Layers / spec.Dim), 1);
        }

        if (!expertsOnly && spec.TokenMemory is { } memory && spec.HasTokenMemory(layer))
        {
            yield return ($"{p}.memory.key", spec.Dim, (int)(TokenMemories.Get(memory.Type).ParameterCount(spec, memory, layer) / spec.Dim), 1);
        }

        bool experts = spec.IsExpertLayer(layer);
        foreach (var (name, hidden, count) in new[] { ($"{p}.mlp.experts.0", spec.ExpertHidden, experts ? spec.Experts : 0),
            ($"{p}.mlp.shared", spec.SharedExpertFfDim, experts && !expertsOnly && spec.SharedExpertFfDim > 0 ? 1 : 0), ($"{p}.mlp", spec.FfDim, experts || expertsOnly ? 0 : 1) })
        {
            if (count > 0)
            {
                if (spec.Gated)
                {
                    yield return ($"{name}.gate", spec.Dim, hidden, count);
                }

                yield return ($"{name}.up", spec.Dim, hidden, count);
                yield return ($"{name}.down", hidden, spec.Dim, count);
            }
        }
    }

    // The weights a decoder's build asks for on `device`, alike ones once with their count: the layers' projections, the token table and the head.
    internal static IEnumerable<(StoredUse Use, int Count)> Uses(DecoderSpec spec, Device device) =>
        Enumerable.Range(0, spec.Layers).SelectMany(i => Projections(spec, i))
            .Select(p => (new StoredUse(p.Name, TypeRoles.Of(p.Name), [p.Inputs, p.Outputs], device, null), p.Count))
            .Append((new StoredUse("embed", TypeRoles.Embedding, [spec.Vocabulary, spec.Dim], device, null), 1))
            .Concat(spec.TieEmbeddings ? [] : [(new StoredUse("head", TypeRoles.Head, [spec.Dim, spec.Vocabulary], device, null), 1)]);

    // The bytes of projections, each in the format a policy names for it, else the load's.
    private static long Bytes(IEnumerable<(string Name, int Inputs, int Outputs, int Count)> projections, string format, ITypePolicy types, Device device) =>
        (long)projections.Sum(p => (double)p.Inputs * p.Outputs * p.Count
            * BytesOf(new StoredUse(p.Name, TypeRoles.Of(p.Name), [p.Inputs, p.Outputs], device, format == "float32" ? null : format), format, types));

    // The bytes a weight of `use` takes: in the type the checkpoint keeps it in, the policy's, else the load's format.
    private static double BytesOf(StoredUse use, string format, ITypePolicy types) =>
        types is LoadedTypes loaded && loaded.KeptFor(use) is { } kept ? kept.BitsPerValue / 8.0 : BytesPerWeight(types.TypeFor(use) ?? format);

    // The parts beside the layers in the types they are loaded in: the token table, the head (one with it when tied and
    // stored alike) and the final norm. Null when nothing names a type for either: the format's own count stands.
    private static long? FixedBytes(DecoderSpec spec, string format, ITypePolicy types, Device device)
    {
        string? packed = format == "float32" ? null : format;
        var table = new StoredUse("embed", TypeRoles.Embedding, [spec.Vocabulary, spec.Dim], device, packed is null ? null : "bfloat16");
        var head = new StoredUse("head", TypeRoles.Head, [spec.Dim, spec.Vocabulary], device, packed);
        bool Named(StoredUse use) => types.TypeFor(use) is not null || types is LoadedTypes loaded && loaded.KeptFor(use) is not null;
        if (!Named(table) && !Named(head))
        {
            return null;
        }

        double values = (double)spec.Vocabulary * spec.Dim, rows = BytesOf(table, table.Type ?? "float32", types), columns = BytesOf(head, format, types);
        return (long)(values * (spec.TieEmbeddings && (rows == columns || !Named(head)) ? rows : rows + columns)) + spec.Dim * sizeof(float);
    }

    /// <summary>
    /// The bytes <paramref name="spec"/>'s weights take on <paramref name="device"/> loaded as <paramref name="format"/>, each part
    /// in the type <paramref name="types"/> names for it: the layers' projections, the token table and the head.
    /// </summary>
    internal static long WeightBytes(DecoderSpec spec, string format, ITypePolicy types, Device device)
    {
        long all = WeightBytes(spec, format), before = LayersBytes(spec, format, NoPolicy.Instance, device);
        return LayersBytes(spec, format, types, device) + (FixedBytes(spec, format, types, device) ?? Math.Max(0, all - before));
    }

    private static long LayersBytes(DecoderSpec spec, string format, ITypePolicy types, Device device) =>
        Enumerable.Range(0, spec.Layers).Sum(i => Bytes(Projections(spec, i), format, types, device));

    /// <summary>
    /// The working memory beside the weights: the key/value caches of <paramref name="context"/> tokens (every attention layer,
    /// float32) and the states of the layers that carry one, a step's scores over the vocabulary, and <paramref name="headroom"/> of <paramref name="weightBytes"/>.
    /// </summary>
    public static long WorkingBytes(DecoderSpec spec, int context, long weightBytes, double headroom)
    {
        ArgumentNullException.ThrowIfNull(spec);
        long scores = 2L * spec.Vocabulary * sizeof(float);
        return CacheBytes(spec, context) + scores + (long)(Math.Max(0, headroom) * weightBytes);
    }

    /// <summary>
    /// The largest of <paramref name="formats"/> (<see cref="Formats"/> when null) whose weights and working memory for
    /// <paramref name="context"/> tokens fit <paramref name="available"/> bytes (the first when the device reports none).
    /// When none fits: the smallest with <see cref="WeightsChoice.Offload"/> when <paramref name="offload"/> is on, else
    /// an <see cref="InsufficientMemoryException"/> before anything is read, naming what is needed, what is free and what
    /// would fit (a shorter context, offload, a smaller model).
    /// </summary>
    public static WeightsChoice Choose(DecoderSpec spec, int context, long? available, bool offload, double headroom = DefaultHeadroom,
        IReadOnlyList<string>? formats = null, string? model = null) => Choose(spec, context, available, offload, headroom, formats, model, asStored: null);

    // The same with the bytes of the weights as the checkpoint stores them, when most are stored in packed types: tried first,
    // and of the formats only those that take less.
    internal static WeightsChoice Choose(DecoderSpec spec, int context, long? available, bool offload, double headroom, IReadOnlyList<string>? formats, string? model, long? asStored)
    {
        ArgumentNullException.ThrowIfNull(spec);
        formats ??= Formats;
        if (formats.Count == 0)
        {
            throw new ArgumentException("The weights choice needs at least one format.", nameof(formats));
        }

        WeightsChoice Of(string format)
        {
            long weights = format == AsStored ? asStored!.Value : WeightBytes(spec, format);
            return new WeightsChoice(format, weights, WorkingBytes(spec, context, weights, headroom), available, context);
        }

        var tried = (asStored is { } packed ? formats.Where(f => WeightBytes(spec, f) < packed).Prepend(AsStored) : formats).Select(Of).ToList();
        if (tried.FirstOrDefault(c => c.Fits) is { } fits)
        {
            return fits;
        }

        if (asStored is not null && offload)
        {
            return tried[0] with { Offload = true };                    // the file's own values, part of them in system memory
        }

        var smallest = tried.MinBy(c => c.NeededBytes)!;
        if (offload)
        {
            return smallest with { Offload = true };
        }

        // What would fit: the longest context the smallest format's weights leave room for.
        long free = available!.Value;
        long perToken = 2L * CachedLayers(spec) * spec.KvHeads * spec.HeadDim * sizeof(float);
        long room = free - smallest.WeightBytes - (long)(Math.Max(0, headroom) * smallest.WeightBytes) - 2L * spec.Vocabulary * sizeof(float) - spec.StateValues * sizeof(float);
        int longest = perToken > 0 && room > 0 ? (int)Math.Min(int.MaxValue, room / perToken) : 0;
        string hint = longest >= 256
            ? $"{smallest.Format} fits with a context of up to {longest} tokens"
            : $"not even {smallest.Format}'s weights fit";
        throw new InsufficientMemoryException(
            $"{model ?? "The model"} does not fit the device: {smallest.Format}, the smallest format, needs {Gigabytes(smallest.NeededBytes)} "
            + $"({Gigabytes(smallest.WeightBytes)} of weights and {Gigabytes(smallest.WorkingBytes)} of working memory for {context} tokens) and {Gigabytes(free)} is free; "
            + $"{hint}. Give a shorter context, turn on offload (IDRAK_OFFLOAD=1, ComputeResources.OffloadToHostMemory) to keep part of it in system memory, "
            + "pick a smaller model, or free the device. Needed by format: "
            + string.Join(", ", tried.Select(c => $"{c.Format} {Gigabytes(c.NeededBytes)}")) + ".");
    }

    /// <summary>
    /// What a weight placement is asked for <paramref name="spec"/> loaded as <paramref name="format"/> on
    /// <paramref name="device"/> (<see cref="WeightPlacementRequest"/>), counted from the spec before any weight is read:
    /// one decoder layer's weights (its share of the projections in the format's bytes a weight: float32 4, bfloat16 2, int8
    /// 1 and its scales, int4 about 5 bits, any other what it stores: <see cref="BytesPerWeight"/>; each projection in the type
    /// <paramref name="types"/> names for it, when given), the weights that stay on the
    /// device (token table, head, final norm), one layer's float32 key/value cache for <paramref name="context"/> tokens, and
    /// a step's scores with <paramref name="headroom"/> of the weights; <paramref name="available"/> is the device's free
    /// memory (or a budget) and <paramref name="deviceLayers"/> the user's count, if any.
    /// </summary>
    public static WeightPlacementRequest PlacementRequest(DecoderSpec spec, string format, int context, Device device, long? available, int? deviceLayers,
        double headroom = DefaultHeadroom, ITypePolicy? types = null)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(format);
        ArgumentNullException.ThrowIfNull(device);
        double perWeight = BytesPerWeight(format);
        long table = (long)spec.Vocabulary * spec.Dim;
        long layerParameters = Math.Max(0, DeviceParameters(spec) - (spec.TieEmbeddings ? table : 2 * table) - spec.Dim) / Math.Max(1, spec.Layers);
        long layerBytes = (long)(layerParameters * perWeight);
        long weights = WeightBytes(spec, format);
        long fixedBytes = Math.Max(0, weights - layerBytes * spec.Layers);
        if (types is not null)
        {
            layerBytes = LayersBytes(spec, format, types, device) / Math.Max(1, spec.Layers);
            fixedBytes = FixedBytes(spec, format, types, device) ?? fixedBytes;
            weights = layerBytes * spec.Layers + fixedBytes;
        }

        long layerCache = CacheBytes(spec, context) / Math.Max(1, spec.Layers);   // the mean layer's, as its weights
        long working = 2L * spec.Vocabulary * sizeof(float) + (long)(Math.Max(0, headroom) * weights);
        return new WeightPlacementRequest(device, spec.Layers, layerBytes, fixedBytes, layerCache, working, available, deviceLayers, device.Backend.Offload is not null);
    }

    /// <summary>
    /// What an expert placement is asked for <paramref name="spec"/>'s experts loaded as <paramref name="format"/> on
    /// <paramref name="device"/> (<see cref="ExpertPlacementRequest"/>), counted from the spec before any weight
    /// is read:
    /// - one expert's projections in the format's bytes a weight (as <see cref="PlacementRequest"/> counts them);
    /// - everything else the run holds on the device: the other weights, every layer's float32 key/value cache for
    ///   <paramref name="context"/> tokens, a step's scores and <paramref name="headroom"/> of the weights.
    /// <paramref name="available"/> is the device's free memory (or a budget), <paramref name="cacheBytes"/> the user's
    /// limit on the experts kept there, if any.
    /// </summary>
    public static ExpertPlacementRequest ExpertRequest(DecoderSpec spec, string format, int context, Device device, long? available, long? cacheBytes, bool coldOnCpu,
        double headroom = DefaultHeadroom, ITypePolicy? types = null)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(format);
        ArgumentNullException.ThrowIfNull(device);
        int expertLayers = Enumerable.Range(0, spec.Layers).Count(spec.IsExpertLayer);
        long expertBytes = (long)((long)spec.Dim * spec.ExpertHidden * (spec.Gated ? 3 : 2) * BytesPerWeight(format));
        long weights = WeightBytes(spec, format);
        long apart = (long)expertLayers * spec.Experts * expertBytes;
        if (types is not null && expertLayers > 0)
        {
            // The policy's types for the experts, and for the projections that stay beside them.
            apart = Enumerable.Range(0, spec.Layers).Sum(i => Bytes(Projections(spec, i, expertsOnly: true), format, types, device));
            expertBytes = apart / ((long)expertLayers * spec.Experts);
            weights = WeightBytes(spec, format, types, device);
        }

        long other = Math.Max(0, weights - apart) + WorkingBytes(spec, context, weights, headroom);
        return new ExpertPlacementRequest(device, expertLayers, spec.Experts, spec.ExpertsPerToken, expertBytes, other, available, cacheBytes, coldOnCpu);
    }

    // The load's format for everything.
    private sealed class NoPolicy : ITypePolicy
    {
        public static readonly NoPolicy Instance = new();

        public string Name => "none";

        public string Summary => "one format for every weight";

        public string? TypeFor(StoredUse use) => null;
    }

    /// <summary>Bytes as gigabytes with one decimal ("8.1 GB", invariant culture).</summary>
    public static string Gigabytes(long bytes) => (bytes / 1e9).ToString("F1", CultureInfo.InvariantCulture) + " GB";
}
