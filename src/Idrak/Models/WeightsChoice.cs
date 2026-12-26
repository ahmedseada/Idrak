// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// What a weight placement and an expert placement of <see cref="PretrainedModel.Load"/> are asked, counted from the
/// model's spec before any weight is read: the float weights a part takes, the working memory beside them (the key/value
/// caches, a step's scores, the headroom). Card-agnostic: every figure is measured or read from the model.
/// </summary>
public static class AutoWeights
{
    /// <summary>The context the caches are counted for when neither the options nor the load give one: 4096 tokens.</summary>
    public const int DefaultContext = 4096;

    /// <summary>The share of the weights' bytes kept free beside the working memory when the options give none: 0.1.</summary>
    public const double DefaultHeadroom = 0.1;

    /// <summary>The bytes <paramref name="spec"/>'s float weights take.</summary>
    public static long WeightBytes(DecoderSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return spec.ParameterCount * sizeof(float);
    }

    /// <summary>
    /// The working memory beside the weights: the key/value caches of <paramref name="context"/> tokens (the layers that
    /// keep one, float32: <see cref="CacheBytes"/>), the linear layers' per-sequence state with a snapshot of it
    /// (<see cref="Idrak.Diagnostics.ModelMemory.StateBytes"/>), a step's scores over the vocabulary, a prompt's pass at its
    /// least piece (<see cref="PassBytes"/>), and <paramref name="headroom"/> of <paramref name="weightBytes"/> (the weights
    /// the device holds: an expert placement's caller passes those beside the experts).
    /// </summary>
    public static long WorkingBytes(DecoderSpec spec, int context, long weightBytes, double headroom)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return CacheBytes(spec, context) + Idrak.Diagnostics.ModelMemory.StateBytes(spec, snapshots: 1) + StepBytes(spec, weightBytes, headroom);
    }

    /// <summary>
    /// The key/value caches of <paramref name="context"/> tokens as a placement counts them: the layers that keep one (a
    /// linear-mixer layer keeps a state instead), float32, the largest a format holds them in.
    /// </summary>
    public static long CacheBytes(DecoderSpec spec, int context)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return Idrak.Diagnostics.ModelMemory.KeyValueCacheBytes(spec, Math.Max(1, context), Idrak.Abstraction.Generation.KeyValueLayouts.For(Idrak.Abstraction.Generation.KeyValueFormat.Float32));
    }

    // A step's scores over the vocabulary, a prompt's pass at its least piece and the headroom of the weights the device holds.
    private static long StepBytes(DecoderSpec spec, long weightBytes, double headroom) =>
        2L * spec.Vocabulary * sizeof(float) + PassBytes(spec, Generation.TextGenerator.LeastPiece(null)) + (long)(Math.Max(0, headroom) * Math.Max(0, weightBytes));

    /// <summary>
    /// One device layer's key/value cache of <paramref name="context"/> positions as the run is to hold it in
    /// <paramref name="layout"/> (<see cref="WeightPlacementRequest.LayerCacheBytes"/>), and how it is said: the precision
    /// gate's choice (<see cref="Idrak.Abstraction.Generation.KeyValueFormat.Auto"/>) foreseen from the request's stored types
    /// and its device, as the attention layers make it once built: float16 where every stored type of a layer's matrices
    /// (the key and value projections among them) passes the gate's float16 rounding and the device holds float16 caches of
    /// the model's head size, else float32 (a layer with float32 matrices, or one not counted from its checkpoint).
    /// </summary>
    public static (long Bytes, string Said) LayerCache(DecoderSpec spec, int context, WeightPlacementRequest request,
        Idrak.Abstraction.Generation.IKeyValueLayout layout)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(layout);
        var auto = Idrak.Abstraction.Generation.KeyValueLayouts.For(Idrak.Abstraction.Generation.KeyValueFormat.Auto);
        var held = layout;
        if (ReferenceEquals(layout, auto))
        {
            var backend = request.Device.Backend;
            var rounding = new Idrak.Abstraction.Devices.XRounding(Idrak.Abstraction.Devices.XForm.Float16, 1);
            bool gate = request.Stored is { Count: > 0 } stored && stored.All(s => s.Type.Native != NativeKind.Float32
                && Idrak.Abstraction.Devices.ProductPrecision.Passes(s.Type.Description, rounding));
            bool holds = backend.SupportsHalfKeyValues(spec.HeadDim) || backend.ChoosesStoredHalfKeyValues && spec.HeadDim % 2 == 0
                && backend.StoredKeyValueRefusal(Idrak.Abstraction.Types.F16.Type.ForRow(spec.HeadDim), spec.HeadDim, 0) is null;
            held = Idrak.Abstraction.Generation.KeyValueLayouts.For(gate && holds ? Idrak.Abstraction.Generation.KeyValueFormat.Float16
                : Idrak.Abstraction.Generation.KeyValueFormat.Float32);
        }

        long bytes = Idrak.Diagnostics.ModelMemory.KeyValueCacheBytes(spec, Math.Max(1, context), held) / Math.Max(1, spec.Layers);
        string name = Idrak.Abstraction.Generation.KeyValueLayouts.NameOf(held);
        return (bytes, ReferenceEquals(layout, auto) ? $"{name}, the gate's choice foreseen" : name);
    }

    /// <summary>
    /// What a placement of <paramref name="spec"/> was decided from, for people (<see cref="WeightPlan.Inputs"/>): the free
    /// memory of <paramref name="request"/> (the device's driver's free figure, its pool's cache, its reserve and the user's
    /// limit beside it), the weights (those every placement keeps on the device and a layer's), the key/value caches, and
    /// the working memory (a step's scores, a prompt's pass at its least piece, the linear layers' state and the headroom).
    /// </summary>
    public static string PlacementInputs(DecoderSpec spec, WeightPlacementRequest request, bool budgetGiven, string? cache = null)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        var backend = request.Device.Backend;
        var usage = backend.GetMemoryUsage();
        long scores = 2L * spec.Vocabulary * sizeof(float), pass = PassBytes(spec, Generation.TextGenerator.LeastPiece(null));
        long state = Idrak.Diagnostics.ModelMemory.StateBytes(spec, snapshots: 1);
        long headroom = Math.Max(0, request.WorkingBytes - scores - pass - state);
        string free = request.AvailableBytes is { } available ? Size(available) : "unknown";
        var beside = new List<string>();
        if (budgetGiven)
        {
            beside.Add("the budget given");
        }
        else
        {
            if (backend.FreeMemory() is { } driver)
            {
                beside.Add($"the driver's free {Size(driver)}");
            }

            beside.Add($"cached {Size(usage.Cached)}");
            if (backend.ReservedMemory() is { } reserve)
            {
                beside.Add($"less a reserve of {Size(reserve)}");
            }

            if (usage.Limit is { } limit)
            {
                beside.Add($"within a limit of {Size(limit)}, {Size(usage.InUse)} in use");
            }
        }

        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"{free} free ({string.Join(", ", beside)}); weights {Size(request.FixedBytes + (long)request.Layers * request.LayerBytes)} ({Size(request.FixedBytes)} kept on the device in every placement, {request.Layers} layers of {Size(request.LayerBytes)}); "
            + $"key/value caches {Size((long)request.Layers * request.LayerCacheBytes)}{(cache is null ? "" : $" ({cache})")}; working {Size(request.WorkingBytes)} (a prompt's pass {Size(pass)}, a step's scores {Size(scores)}, "
            + $"the linear layers' state {Size(state)}, headroom {Size(headroom)})");

        // Bytes for people at the precision a placement's edge needs: GB to two places from 1 GB, MB below.
        static string Size(long bytes) => bytes >= 1_000_000_000
            ? (bytes / 1e9).ToString("F2", CultureInfo.InvariantCulture) + " GB"
            : (bytes / 1e6).ToString("F0", CultureInfo.InvariantCulture) + " MB";
    }

    /// <summary>
    /// A weight placement's working memory (<see cref="WeightPlacementRequest.WorkingBytes"/>, the caches counted a layer
    /// apart) for <paramref name="deviceWeightBytes"/> held on the device: a step's scores, a prompt's pass at its least
    /// piece, the linear layers' state with a snapshot, and <paramref name="headroom"/> of those bytes. A placement of
    /// experts apart asks it again with the bytes the device keeps beside the experts in system memory.
    /// </summary>
    public static long PlacementWorkingBytes(DecoderSpec spec, long deviceWeightBytes, double headroom = DefaultHeadroom)
    {
        ArgumentNullException.ThrowIfNull(spec);
        return Idrak.Diagnostics.ModelMemory.StateBytes(spec, snapshots: 1) + StepBytes(spec, deviceWeightBytes, headroom);
    }

    /// <summary>
    /// The activations a prompt's pass of <paramref name="positions"/> positions holds at once in a layer of
    /// <paramref name="spec"/> (float32): each position's query, keys and values, its attention's output, its feed-forward's
    /// hidden values (gate and up; a mixture's routed and shared experts) and output, and its input twice (the residual
    /// and its normalization), as the generator measures a piece's width; a mixture's routed path also holds each
    /// position's rows gathered for its experts, their outputs and those outputs in the positions' order (three of the
    /// width a picked expert), and the router's scores and probabilities. A run whose prompt is passed in pieces holds at
    /// least one piece of the least size (<c>IDRAK_PREFILL_MIN_CHUNK</c>), so a placement leaves it room.
    /// </summary>
    public static long PassBytes(DecoderSpec spec, int positions)
    {
        ArgumentNullException.ThrowIfNull(spec);
        long hidden = spec.Experts > 0 ? (long)spec.ExpertsPerToken * spec.ExpertHidden + spec.SharedExpertFfDim : spec.FfDim;
        long width = (long)spec.Heads * spec.HeadDim + 2L * spec.KvHeads * spec.HeadDim + 2 * hidden + 4L * spec.Dim;
        if (spec.Experts > 0)
        {
            width += 3L * spec.ExpertsPerToken * spec.Dim + 2L * spec.Experts;
        }

        return Math.Max(0, positions) * width * sizeof(float);
    }

    /// <summary>
    /// What a weight placement is asked for <paramref name="spec"/> on <paramref name="device"/>
    /// (<see cref="WeightPlacementRequest"/>), counted from the spec before any weight is read: one decoder layer's float
    /// weights, the weights that stay on the device (token table, head, final norm), one layer's float32 key/value cache for
    /// <paramref name="context"/> tokens, and a step's scores with <paramref name="headroom"/> of the weights;
    /// <paramref name="available"/> is the device's free memory (or a budget) and <paramref name="deviceLayers"/> the user's
    /// count, if any.
    /// </summary>
    /// <remarks>
    /// With the checkpoint (<paramref name="stored"/>) the weights are counted as they are stored: each stored type of the
    /// layers' matrices (a tensor of two dimensions or more, none the vocabulary) with its bytes in one layer
    /// (<see cref="WeightPlacementRequest.Stored"/>), a layer's bytes their sum and its vectors' float32 values, the fixed
    /// weights the tensors of the vocabulary as stored. With <paramref name="writes"/> (<see cref="PretrainedOptions.Weights"/>)
    /// each matrix is counted as the type it is held as: that type as it gives itself for the matrix's rows where they are
    /// whole groups of its blocks (as the load writes it), else its stored type; so the device is asked about the types its
    /// layers hold.
    /// </remarks>
    public static WeightPlacementRequest PlacementRequest(DecoderSpec spec, int context, Device device, long? available, int? deviceLayers,
        double headroom = DefaultHeadroom, ITensorStore? stored = null, IElementType? writes = null) =>
        PlacementRequest(spec, context, device, available, deviceLayers, headroom, stored, HeldWeights.As(writes));

    // PlacementRequest with each matrix counted as `held` gives it (a weight mix's type for each matrix).
    internal static WeightPlacementRequest PlacementRequest(DecoderSpec spec, int context, Device device, long? available, int? deviceLayers,
        double headroom, ITensorStore? stored, HeldWeights held)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(device);
        long table = (long)spec.Vocabulary * spec.Dim;
        long layerParameters = Math.Max(0, spec.ParameterCount - (spec.TieEmbeddings ? table : 2 * table) - spec.Dim) / Math.Max(1, spec.Layers);
        long layerBytes = layerParameters * sizeof(float);
        long weights = WeightBytes(spec);
        long fixedBytes = Math.Max(0, weights - layerBytes * spec.Layers);
        long layerCache = CacheBytes(spec, context) / Math.Max(1, spec.Layers);   // a layer's share (a linear layer keeps none)
        IReadOnlyList<StoredLayerWeights>? types = null;
        if (stored is not null && Counted(spec, stored, held) is { } counted)
        {
            (types, layerBytes, fixedBytes, weights) = counted;
        }

        long working = PlacementWorkingBytes(spec, weights, headroom);
        return new WeightPlacementRequest(device, spec.Layers, layerBytes, fixedBytes, layerCache, working, available, deviceLayers, device.Backend.Offload is not null, types);
    }

    // The checkpoint's weights as stored: each type of the layers' matrices with its bytes a layer (the types walked, no
    // table by type), a layer's bytes (with its vectors as float32), the fixed weights (the vocabulary's tensors and the
    // other vectors), all of it; null when the checkpoint names no tensor.
    private static (IReadOnlyList<StoredLayerWeights> Types, long LayerBytes, long FixedBytes, long Weights)? Counted(DecoderSpec spec, ITensorStore stored,
        HeldWeights held)
    {
        var types = new List<(IElementType Type, long Bytes)>();
        long vectors = 0, fixedBytes = 0;
        foreach (string name in stored.Names)
        {
            int[] shape = stored.ShapeOf(name);
            long values = shape.Aggregate(1L, (a, d) => a * d);
            var type = held.Of(name, shape, stored.TypeOf(name));          // as the load holds it (the type it writes, or as stored)

            if (shape.Contains(spec.Vocabulary))
            {
                fixedBytes += type.ByteCount(values);                       // the token table and the head, as stored
            }
            else if (shape.Length < 2)
            {
                vectors += values * sizeof(float);                         // norms and biases: float32 values
            }
            else
            {
                int at = types.FindIndex(t => ReferenceEquals(t.Type, type));
                long bytes = type.ByteCount(values);
                if (at < 0)
                {
                    types.Add((type, bytes));
                }
                else
                {
                    types[at] = (type, types[at].Bytes + bytes);
                }
            }
        }

        if (types.Count == 0)
        {
            return null;
        }

        int layers = Math.Max(1, spec.Layers);
        var perLayer = types.Select(t => new StoredLayerWeights(t.Type, t.Bytes / layers)).ToList();
        long layerVectors = Math.Max(0, vectors - spec.Dim * sizeof(float)) / layers;  // the final norm stays with the fixed weights
        long layerBytes = perLayer.Sum(t => t.LayerBytes) + layerVectors;
        fixedBytes += vectors - layerVectors * layers;
        return (perLayer, layerBytes, fixedBytes, fixedBytes + layerBytes * layers);
    }

    /// <summary>
    /// What an expert placement is asked for <paramref name="spec"/>'s experts on <paramref name="device"/>
    /// (<see cref="ExpertPlacementRequest"/>, plan 37 R1), counted from the spec before any weight is read:
    /// - one expert's projections;
    /// - everything else the run holds on the device: the other weights, every layer's float32 key/value cache for
    ///   <paramref name="context"/> tokens, a step's scores and <paramref name="headroom"/> of the weights.
    /// <paramref name="available"/> is the device's free memory (or a budget), <paramref name="cacheBytes"/> the user's
    /// limit on the experts kept there, if any.
    /// </summary>
    /// <remarks>
    /// With the checkpoint (<paramref name="stored"/>) the weights are counted as they are held, as
    /// <see cref="PlacementRequest(DecoderSpec, int, Device, long?, int?, double, ITensorStore?, IElementType?)"/> counts them: each matrix at its stored type, or at <paramref name="writes"/>
    /// (<see cref="PretrainedOptions.Weights"/>) where its rows are whole groups of that type's blocks; the vectors as float32
    /// values. An expert's bytes are then the mean of the experts' own matrices (the store's matrices of an expert's shapes,
    /// [hidden, dim] and [dim, hidden], where it holds one for every projection of every expert), else the float32 bytes
    /// scaled by what the layers' matrices take against their float32 values. Without it: float32 values.
    /// </remarks>
    public static ExpertPlacementRequest ExpertRequest(DecoderSpec spec, int context, Device device, long? available, long? cacheBytes, bool coldOnCpu,
        double headroom = DefaultHeadroom, ITensorStore? stored = null, IElementType? writes = null) =>
        ExpertRequest(spec, context, device, available, cacheBytes, coldOnCpu, headroom, stored, HeldWeights.As(writes));

    // ExpertRequest with each matrix counted as `held` gives it (a weight mix's type for each matrix).
    internal static ExpertPlacementRequest ExpertRequest(DecoderSpec spec, int context, Device device, long? available, long? cacheBytes, bool coldOnCpu,
        double headroom, ITensorStore? stored, HeldWeights held)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(device);
        int expertLayers = Enumerable.Range(0, spec.Layers).Count(spec.IsExpertLayer);
        long expertBytes = (long)spec.Dim * spec.ExpertHidden * (spec.Gated ? 3 : 2) * sizeof(float);
        long weights = WeightBytes(spec);
        if (stored is not null && StoredExperts(spec, stored, held, expertLayers) is { } counted)
        {
            (expertBytes, weights) = counted;
        }

        // The headroom is of the weights the device holds beside the experts (the experts' cache is sized from what is left).
        long beside = Math.Max(0, weights - (long)expertLayers * spec.Experts * expertBytes);
        long other = beside + WorkingBytes(spec, context, beside, headroom);
        return new ExpertPlacementRequest(device, expertLayers, spec.Experts, spec.ExpertsPerToken, expertBytes, other, available, cacheBytes, coldOnCpu)
        {
            Headroom = headroom,
        };
    }

    // A layer's bytes on the device beside its experts' placement (PretrainedModel's layers' request): `layerBytes` (every
    // expert's, as the layers' request counts them) less those of the experts kept off the device, each at the size the
    // expert request counts it (as held, the same count).
    internal static long LayerBytesBeside(long layerBytes, ExpertPlacementRequest experts, int deviceExperts, int layers) =>
        Math.Max(0, layerBytes - (long)experts.ExpertLayers * (experts.Experts - deviceExperts) * experts.ExpertBytes / Math.Max(1, layers));

    // The checkpoint's weights as held (ExpertRequest's remarks): one expert's bytes and the weights' bytes in all; null when
    // the checkpoint names no matrix.
    private static (long ExpertBytes, long Weights)? StoredExperts(DecoderSpec spec, ITensorStore stored, HeldWeights held, int expertLayers)
    {
        long weights = 0, matrixBytes = 0, matrixValues = 0, expertMatrixBytes = 0, expertMatrices = 0;
        int dim = spec.Dim, hidden = spec.ExpertHidden;
        foreach (string name in stored.Names)
        {
            int[] shape = stored.ShapeOf(name);
            long values = shape.Aggregate(1L, (a, d) => a * d);
            if (shape.Length < 2)
            {
                weights += values * sizeof(float);                         // norms and biases: float32 values
                continue;
            }

            var type = held.Of(name, shape, stored.TypeOf(name));          // as the load holds it (the type it writes, or as stored)
            long bytes = type.ByteCount(values);
            weights += bytes;
            matrixBytes += bytes;
            matrixValues += values;
            if (shape.Length == 2 && (shape[0] == hidden && shape[1] == dim || shape[0] == dim && shape[1] == hidden))
            {
                expertMatrixBytes += bytes;
                expertMatrices++;
            }
        }

        if (matrixValues == 0)
        {
            return null;
        }

        long experts = (long)expertLayers * spec.Experts, projections = spec.Gated ? 3 : 2;
        long expertBytes = experts > 0 && expertMatrices == experts * projections
            ? expertMatrixBytes / experts                                   // the experts' own matrices, every one
            : (long)((double)dim * hidden * projections * matrixBytes / matrixValues);   // the layers' matrices' bytes a value
        return (expertBytes, weights);
    }

    // The bytes of one layer's weights (an expert's apart) and of one expert's that a load keeps on the host as copies of its
    // own: each matrix the host cannot read where the file holds it (held as another type than stored, a type the CPU's
    // products do not read in place, a store that does not map it, ComputeResources.MapWeights off), and the vectors
    // (float32 values); the vocabulary's tensors stay with the device. An expert's matrices are those of its shapes, as
    // StoredExperts counts them.
    internal static (long Layer, long Expert) HostCopies(DecoderSpec spec, ITensorStore stored, IElementType? writes, int expertLayers) =>
        HostCopies(spec, stored, HeldWeights.As(writes), expertLayers);

    // HostCopies with each matrix counted as `held` gives it (a weight mix's type for each matrix).
    internal static (long Layer, long Expert) HostCopies(DecoderSpec spec, ITensorStore stored, HeldWeights held, int expertLayers)
    {
        long layerBytes = 0, expertBytes = 0;
        int dim = spec.Dim, hidden = spec.ExpertHidden;
        foreach (string name in stored.Names)
        {
            int[] shape = stored.ShapeOf(name);
            long values = shape.Aggregate(1L, (a, d) => a * d);
            if (shape.Contains(spec.Vocabulary))
            {
                continue;                                                  // the token table and the head: the device's
            }

            if (shape.Length < 2)
            {
                layerBytes += values * sizeof(float);
                continue;
            }

            var type = stored.TypeOf(name);
            var heldAs = held.Of(name, shape, type);
            bool inPlace = ComputeResources.MapWeights && heldAs.Description == type.Description && Idrak.Abstraction.Devices.Cpu.CpuBackend.ReadsInPlace(heldAs, shape[^1])
                && stored.CanMapStored(name);
            if (inPlace)
            {
                continue;
            }

            long bytes = heldAs.ByteCount(values);
            bool expert = spec.Experts > 0 && shape.Length == 2 && (shape[0] == hidden && shape[1] == dim || shape[0] == dim && shape[1] == hidden);
            (layerBytes, expertBytes) = expert ? (layerBytes, expertBytes + bytes) : (layerBytes + bytes, expertBytes);
        }

        long experts = Math.Max(1L, (long)expertLayers * spec.Experts);
        return (layerBytes / Math.Max(1, spec.Layers), spec.Experts > 0 ? expertBytes / experts : 0);
    }

    /// <summary>
    /// The device's layers and experts a load keeps so the host's <paramref name="room"/> holds what it is charged with (the
    /// planned device bytes times <paramref name="share"/>, a platform's charge of device memory to the host's commit, and
    /// the host's own copies of the weights it keeps), from the plan's <paramref name="deviceLayers"/> and
    /// <paramref name="deviceExperts"/> (a layer's experts kept on the device): while the need is past the room, an expert of
    /// each layer goes to the host first (where <paramref name="expertsMove"/>: the least speed a step loses), then a whole
    /// layer (where <paramref name="layersMove"/>), each only where it lowers the need (a weight read in place on the host
    /// adds no copy, so the device's charge it frees is the host's). Null where nothing that moves lowers the need past the
    /// room: no placement fits both. <paramref name="deviceBytes"/> and <paramref name="hostCopies"/> count a placement of
    /// (device layers, device experts).
    /// </summary>
    internal static (int DeviceLayers, int DeviceExperts)? FitHost(long room, double share, Func<int, int, long> deviceBytes, Func<int, int, long> hostCopies,
        int deviceLayers, int deviceExperts, bool layersMove, bool expertsMove)
    {
        long Need(int layers, int experts) => (long)(share * deviceBytes(layers, experts)) + hostCopies(layers, experts);
        var (d, e) = (deviceLayers, deviceExperts);
        while (Need(d, e) > room)
        {
            long now = Need(d, e);
            if (expertsMove && e > 1 && Need(d, e - 1) < now)
            {
                e--;
            }
            else if (layersMove && d > 0 && Need(d - 1, e) < now)
            {
                d--;
            }
            else
            {
                return null;
            }
        }

        return (d, e);
    }

    /// <summary>Bytes as gigabytes with one decimal ("8.1 GB", invariant culture).</summary>
    public static string Gigabytes(long bytes) => (bytes / 1e9).ToString("F1", CultureInfo.InvariantCulture) + " GB";
}

// The type a load holds each stored matrix in (what AutoWeights counts): the type its weights are written as
// (PretrainedOptions.Weights), as a weight mix gives it for the matrix (its name in the description, found from the
// store's name through the architecture), as that type gives itself for the matrix's rows where they are whole groups of
// its blocks; else the matrix's stored type. A vector (a norm, a bias) is counted as stored.
internal sealed class HeldWeights
{
    private readonly IElementType? _writes;
    private readonly IWeightMix? _mix;
    private readonly (string Stored, string Name)[] _names;                // sorted by the store's name (ordinal)

    private HeldWeights(IElementType? writes, IWeightMix? mix, (string Stored, string Name)[] names) => (_writes, _mix, _names) = (writes, mix, names);

    // Every matrix as `writes` (no mix).
    internal static HeldWeights As(IElementType? writes) => new(writes, null, []);

    // Every matrix as `mix` gives it from `writes`: the store's names of the description's matrices (the table, the head,
    // each layer's attention, feed-forward, shared and routed experts' and linear mixer's projections) through `architecture`.
    internal static HeldWeights For(DecoderSpec spec, IPretrainedArchitecture architecture, ITensorStore store, IElementType? writes, IWeightMix? mix)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(architecture);
        ArgumentNullException.ThrowIfNull(store);
        if (writes is null || mix is null or WeightMixes.PureMix)
        {
            return As(writes);
        }

        string[] parts = ["attn.q", "attn.k", "attn.v", "attn.o", "attn.gate", "mlp.gate", "mlp.up", "mlp.down", "mlp.shared.gate", "mlp.shared.up", "mlp.shared.down",
            "mixer.in_proj", "mixer.q_proj", "mixer.k_proj", "mixer.v_proj", "mixer.out_proj", "mixer.gate_proj", "mixer.beta_proj", "mixer.z_proj"];
        string[] expertParts = ["gate", "up", "down"];
        var names = new List<(string, string)>();
        void Add(string name)
        {
            if (architecture.TensorName($"{name}.weight") is { } storedName && store.Contains(storedName))
            {
                names.Add((storedName, name));
            }
        }

        Add("embed");
        Add("head");
        for (int i = 0; i < spec.Layers; i++)
        {
            foreach (string part in parts)
            {
                Add(string.Create(CultureInfo.InvariantCulture, $"layers.{i}.{part}"));
            }

            for (int j = 0; j < spec.Experts; j++)
            {
                foreach (string part in expertParts)
                {
                    Add(string.Create(CultureInfo.InvariantCulture, $"layers.{i}.mlp.experts.{j}.{part}"));
                }
            }
        }

        var sorted = names.ToArray();
        Array.Sort(sorted, (a, b) => string.CompareOrdinal(a.Item1, b.Item1));
        return new HeldWeights(writes, mix, sorted);
    }

    // The type the stored tensor `name` [shape], stored as `stored`, is held in.
    internal IElementType Of(string name, int[] shape, IElementType stored)
    {
        if (_writes is null || shape.Length < 2)
        {
            return stored;
        }

        var asked = _writes;
        if (_mix is not null && shape.Length == 2 && NameOf(name) is { } described)
        {
            asked = _mix.TypeOf(WeightMatrix.Of(described, shape, stored), _writes) ?? _writes;
        }

        int columns = shape[^1];
        return asked.ForRow(columns) is { } fitted && fitted.ByteCount(2L * columns) == 2 * fitted.ByteCount(columns) ? fitted : stored;
    }

    // The description's name of the store's `name`, or null (a tensor the description does not name as a matrix).
    private string? NameOf(string name)
    {
        int lo = 0, hi = _names.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) / 2;
            int order = string.CompareOrdinal(_names[mid].Stored, name);
            if (order == 0)
            {
                return _names[mid].Name;
            }

            (lo, hi) = order < 0 ? (mid + 1, hi) : (lo, mid);
        }

        return null;
    }
}
