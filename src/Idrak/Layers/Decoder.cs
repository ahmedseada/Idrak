// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Layers.Abstractions;

namespace Idrak.Layers;

/// <summary>
/// RMS normalization over the last dimension: x / sqrt(mean(x²) + eps) · (gain + offset). The offset is 0 for most models
/// (1 for models that store the gain as a difference from 1).
/// </summary>
public sealed partial class RMSNorm : Module, INamedWeights, IStoredWeights, IHandingLayer
{
    /// <summary>Creates the layer with a gain of ones.</summary>
    public RMSNorm(int features, float epsilon = 1e-6f, float offset = 0f, Device? device = null)
        : this(Tensor.Persistent(Enumerable.Repeat(1f - offset, features).ToArray(), [features], device ?? Device.Default, requiresGrad: true), epsilon, offset)
    {
    }

    private RMSNorm(Tensor gain, float epsilon, float offset)
    {
        Gain = gain;
        Epsilon = epsilon;
        Offset = offset;
    }

    /// <summary>A layer around an existing gain [features]; the layer takes ownership.</summary>
    public static RMSNorm FromWeights(Tensor gain, float epsilon, float offset = 0f) => new(gain, epsilon, offset);

    // A layer around a gain kept as its checkpoint stores it with `added` in every value (a GGUF converter's 1): the
    // family's offset less what is added applied at use (Offset), so the stored gain is read as it is; Added says what a
    // save takes off to write the family's gain.
    internal static RMSNorm FromStored(Tensor gain, float epsilon, float offset, float added) => new(gain, epsilon, offset - added) { Added = added };

    /// <summary>What the gain's values hold added beyond the family's gain (kept as its checkpoint stores it, applied in <see cref="Offset"/>): 0 unless read so.</summary>
    internal float Added { get; private init; }

    /// <summary>Size of the normalized dimension.</summary>
    public int Features => Gain.Size;

    /// <summary>Added to the variance before the square root.</summary>
    public float Epsilon { get; }

    /// <summary>Added to the gain (the effective scale is gain + offset).</summary>
    public float Offset { get; }

    /// <summary>The learned scale, [features].</summary>
    public Tensor Gain { get; private set; }

    // As the layers' runner gives it (Sequential): the normalization the layer before computed ahead for this norm (a
    // decoder block's last residual addition fused with it), taken as the output where handed (the digits with it are for
    // the products after the norm: the caller's), else the norm of the input.
    HandedRun IHandingLayer.Run(Tensor input, HandedNorm? handed, bool handOn, DecodingContext? context, bool lastRow) =>
        handed is { } given && Checkpointing.Inference
            ? Forwarded(input, given.Normalized, static normalized => new HandedRun(normalized, null, Took: true), static run => run.Output)
            : new HandedRun(Forward(input), null);

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input)
    {
        if (input.Shape[^1] != Features)
        {
            throw new ArgumentException($"RMSNorm({Features}) expects [..., {Features}], got {Tensor.FormatShape(input.Shape)}.");
        }

        if (Checkpointing.Inference)
        {
            return input.RmsNormAffine(Gain, Epsilon, Offset);                // one kernel while nothing records
        }

        // A gain kept as its checkpoint stores it (a type of its own, never trained) is read through its type into float32.
        var scale = Offset == 0f && !Gain.Storage.Typed ? Gain : Gain + Offset;
        return input.RmsNormalize(Epsilon).GroupAffine(scale, null, Features, 1);
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => [Gain];

    /// <inheritdoc />
    bool IStoredWeights.HoldsStored => Gain.Storage.Typed && Gain.Type.Native != NativeKind.Float32;

    /// <inheritdoc />
    /// <remarks>The gain's float32 master from its stored values (its converter's offset stays in it, as Added says).</remarks>
    void IStoredWeights.TrainStored()
    {
        if (((IStoredWeights)this).HoldsStored)
        {
            var gain = Gain;
            Gain = Tensor.Persistent(gain.ToArray(), [.. gain.Shape], gain.Device, requiresGrad: true);
            gain.Dispose();
        }
    }

    /// <inheritdoc />
    protected override void MoveTo(Device device) => Gain = MoveTensor(Gain, device);

    /// <inheritdoc />
    /// <remarks>"weight", the gain.</remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() => [("weight", Gain)];

    /// <inheritdoc />
    public override string ToString() => $"RMSNorm({Features})";
}

/// <summary>
/// Causal self-attention for decoder-only language models: separate query, key and value projections (named "q", "k",
/// "v"; output "o"), grouped-query attention (fewer key/value heads, each shared by a group of query heads),
/// a head size independent of the model width, optional biases, optional RMS normalization of each head's queries and
/// keys, and rotary position embeddings. Works with the KV cache for incremental decoding.
/// <para>
/// Optionally (<see cref="SlidingWindow"/>, <see cref="ScoreSoftcap"/>): each position attends only to the last positions
/// up to a window (Mistral, Qwen2, Gemma 2 and 3), and the scores are soft-capped, cap · tanh(score / cap) (Gemma 2).
/// The attention kernels (tiled, decoding over every cache format, packed sequences, rows of different lengths) start
/// each query at its window and cap the scores, so such layers read only the window's keys and values; a window longer
/// than the sequence changes nothing. Where a device has no kernel for the head size, and when the environment variable
/// IDRAK_WINDOW_KERNELS=0 asks for it, they attend through basic operations every backend has instead (the scores of
/// all cached positions, masked), as before the kernels took a window.
/// </para>
/// </summary>
public sealed class CausalSelfAttention : Module, ICachedModule, IAttentionCacheInfo, IPositionLimit, ITokenMixer
{
    private Tensor _cos = null!;
    private Tensor _sin = null!;
    private readonly List<(int T, int Repeats, Tensor Mask)> _masks = [];         // the causal masks made, by size, walked in order
    private Tensor? _iota;

    // The query, key and value projections, built once: read by every forward without a new array per call.
    private readonly Linear[] _projections;

    /// <summary>Creates the layer with random projections.</summary>
    /// <param name="dim">Model width.</param>
    /// <param name="heads">Query heads.</param>
    /// <param name="kvHeads">Key/value heads (a divisor of <paramref name="heads"/>; equal to it for standard attention).</param>
    /// <param name="headDim">Size of each head.</param>
    /// <param name="rope">Rotary embedding settings, or null for none.</param>
    /// <param name="maxPositions">Longest sequence (the size of the rotary tables).</param>
    /// <param name="qkvBias">Biases on the query, key and value projections.</param>
    /// <param name="outputBias">A bias on the output projection.</param>
    /// <param name="qkNormEpsilon">RMS-normalize each head's queries and keys (with this epsilon), or null.</param>
    /// <param name="device">Device.</param>
    /// <param name="random">Initialization.</param>
    public CausalSelfAttention(int dim, int heads, int kvHeads, int headDim, RopeSettings? rope, int maxPositions, bool qkvBias = false,
        bool outputBias = false, float? qkNormEpsilon = null, Device? device = null, Random? random = null)
        : this(new Linear(dim, heads * headDim, qkvBias, device, random), new Linear(dim, kvHeads * headDim, qkvBias, device, random),
            new Linear(dim, kvHeads * headDim, qkvBias, device, random), new Linear(heads * headDim, dim, outputBias, device, random),
            qkNormEpsilon is { } eps ? new RMSNorm(headDim, eps, device: device) : null,
            qkNormEpsilon is { } eps2 ? new RMSNorm(headDim, eps2, device: device) : null,
            heads, kvHeads, headDim, rope, maxPositions)
    {
    }

    /// <summary>Creates the layer from existing projections (for example loaded weights); the layer takes ownership.</summary>
    public CausalSelfAttention(Linear query, Linear key, Linear value, Linear output, RMSNorm? queryNorm, RMSNorm? keyNorm,
        int heads, int kvHeads, int headDim, RopeSettings? rope, int maxPositions)
        : this(query, key, value, output, queryNorm, keyNorm, heads, kvHeads, headDim, rope, maxPositions, queryGate: false)
    {
    }

    /// <summary>
    /// Creates the layer from existing projections (for example loaded weights), the layer taking ownership; with
    /// <paramref name="queryGate"/>, the query projection gives each head's query and then its output gate (2 · heads ·
    /// headDim outputs, <see cref="QueryGate"/>).
    /// </summary>
    public CausalSelfAttention(Linear query, Linear key, Linear value, Linear output, RMSNorm? queryNorm, RMSNorm? keyNorm,
        int heads, int kvHeads, int headDim, RopeSettings? rope, int maxPositions, bool queryGate)
    {
        if (heads % kvHeads != 0)
        {
            throw new ArgumentException($"Query heads ({heads}) must be a multiple of key/value heads ({kvHeads}).");
        }

        if (query.OutFeatures != (queryGate ? 2 : 1) * heads * headDim || key.OutFeatures != kvHeads * headDim || value.OutFeatures != kvHeads * headDim
            || output.InFeatures != heads * headDim)
        {
            throw new ArgumentException(queryGate ? "The projection sizes do not match heads × head size (the query's twice: each head's query, then its gate)."
                : "The projection sizes do not match heads × head size.");
        }

        QueryGate = queryGate;
        (Query, Key, Value, Output, QueryNorm, KeyNorm) = (query, key, value, output, queryNorm, keyNorm);
        _projections = [query, key, value];
        query.Name = "q";
        key.Name = "k";
        value.Name = "v";
        output.Name = "o";
        if (queryNorm is not null)
        {
            queryNorm.Name = "q_norm";
        }

        if (keyNorm is not null)
        {
            keyNorm.Name = "k_norm";
        }

        Heads = heads;
        KvHeads = kvHeads;
        HeadDim = headDim;
        _scale = 1f / MathF.Sqrt(headDim);
        Rope = rope;
        MaxPositions = maxPositions;
        if (rope is not null)
        {
            (_cos, _sin) = RopeTables.Acquire(rope, headDim, maxPositions, query.Device);
        }
    }

    /// <summary>Query heads.</summary>
    public int Heads { get; }

    /// <summary>Key/value heads.</summary>
    public int KvHeads { get; }

    /// <summary>Size of each head.</summary>
    public int HeadDim { get; }

    /// <summary>Rotary embedding settings, or null.</summary>
    public RopeSettings? Rope { get; }

    /// <summary>Longest supported sequence.</summary>
    public int MaxPositions { get; }

    /// <summary>Query projection ("q").</summary>
    public Linear Query { get; }

    /// <summary>Key projection ("k").</summary>
    public Linear Key { get; }

    /// <summary>Value projection ("v").</summary>
    public Linear Value { get; }

    /// <summary>Output projection ("o").</summary>
    public Linear Output { get; }

    /// <summary>
    /// A gate on the attended heads before <see cref="Output"/>, or null: heads ⊙ sigmoid(gate(x)), x the layer's input,
    /// [batch, time, heads · headDim] (a gated attention's output gate, set before the layer is first run).
    /// </summary>
    public Linear? OutputGate { get; init; }

    /// <summary>
    /// Whether <see cref="Query"/> gives each head's output gate after its query ([.., heads, 2, headDim]): the heads are
    /// gated by sigmoid of it before <see cref="Output"/>, as <see cref="OutputGate"/> gates them, from the one product.
    /// </summary>
    public bool QueryGate { get; }

    // The output gate's values while a pass runs (ForwardCore, or the query's own gate as Project splits it: Merge and
    // HeadsCached apply them), else null.
    private Tensor? _gating;

    /// <inheritdoc />
    public int Width => Query.InFeatures;

    /// <inheritdoc />
    Tensor ITokenMixer.MixedCached(Tensor input, DecodingContext context) => HeadsCached(input, context);

    /// <inheritdoc />
    public long MoveTo(DecodingContext context, Device device) => context.MoveCache(this, device);

    /// <inheritdoc />
    public long CachedBytes(DecodingContext context) => context.FindCache(this)?.Bytes ?? 0;

    /// <summary>RMS normalization of each query head, or null.</summary>
    public RMSNorm? QueryNorm { get; }

    /// <summary>RMS normalization of each key head, or null.</summary>
    public RMSNorm? KeyNorm { get; }

    /// <summary>The factor on each query·key product before the softmax (1 / √<see cref="HeadDim"/> unless set).</summary>
    /// <exception cref="ArgumentOutOfRangeException">Not finite and positive.</exception>
    public float ScoreScale
    {
        get => _scale;
        init => _scale = float.IsFinite(value) && value > 0f ? value
            : throw new ArgumentOutOfRangeException(nameof(ScoreScale), value, "The attention setting ScoreScale is a finite positive factor (1 / \u221Ahead size by default).");
    }

    private readonly float _scale;

    /// <summary>
    /// A bias by the query's and the key's positions, [heads, queries, keys], added to the scaled scores before the causal
    /// mask and the softmax (null, the default: none). The scores are then composed (q · kᵀ over the sequence, or over the
    /// filled cache slots in decoding, each step reading its rows of the bias); packed sequences, images and rows of different
    /// lengths are refused. When it has parameters of its own (<see cref="IOwnedPositionBias"/>) they are this layer's, unless
    /// <see cref="SharesPositionBias"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The bias is for another number of heads.</exception>
    public IAttentionPositionBias? PositionBias
    {
        get => _bias;
        init => _bias = value is null || value.Heads == Heads ? value
            : throw new ArgumentException($"The attention setting PositionBias gives {value.Heads} heads a bias; the layer has {Heads}.", nameof(PositionBias));
    }

    private readonly IAttentionPositionBias? _bias;

    /// <summary>Whether <see cref="PositionBias"/> belongs to another layer (shared by every layer, owned by the first): its parameters are then not this layer's. False by default.</summary>
    public bool SharesPositionBias { get; init; }

    /// <summary>
    /// How many positions each query attends to, itself included (query position minus key position below the window),
    /// or null for every earlier position. A window of <see cref="MaxPositions"/> or more is the same as none.
    /// </summary>
    public int? SlidingWindow
    {
        get => _window;
        init => _window = value is null or > 0 ? value : throw new ArgumentOutOfRangeException(nameof(SlidingWindow), "The window must be positive.");
    }

    private readonly int? _window;

    /// <summary>Soft-caps the scaled scores before the mask and softmax, cap · tanh(score / cap), or null for none.</summary>
    public float? ScoreSoftcap
    {
        get => _softcap;
        init => _softcap = value is null or > 0f ? value : throw new ArgumentOutOfRangeException(nameof(ScoreSoftcap), "The cap must be positive.");
    }

    private readonly float? _softcap;

    // A window shorter than the longest sequence (else it never masks anything).
    private bool Windowed => _window is { } w && w < MaxPositions;

    /// <summary>Plain causal attention: no window that can mask and no soft-capping.</summary>
    internal bool PlainCausal => !Windowed && _softcap is null;

    /// <summary>The keys a row sees back on this layer when it attends by key ranges (its window when it can mask; 0: every earlier key).</summary>
    internal int SpanWindow => Windowed ? _window!.Value : 0;

    /// <summary>The window and soft-cap the attention kernels apply (the default, plain causal attention, when neither can mask).</summary>
    internal AttentionVariant Variant => new(Windowed ? _window!.Value : 0, _softcap ?? 0f);

    /// <summary>
    /// Whether windowed and soft-capped layers attend through the kernels (true unless IDRAK_WINDOW_KERNELS is 0 or false);
    /// false forces the composed path (basic operations over every cached slot, packing and rows of different lengths
    /// refused), to compare or isolate a kernel. Plain layers always use the kernels.
    /// </summary>
    internal static bool WindowKernels { get; set; } = Environment.GetEnvironmentVariable("IDRAK_WINDOW_KERNELS") is not ("0" or "false");

    // Whether this layer's cache may hold only its window (DecodingContext.SlidingWindowSteps): a window that can mask,
    // attended through the window kernels, which read the keys from the window's start in order (the composed path's
    // masked products over every slot would add them in other groupings).
    private bool SlidesIn(Backend backend) => Windowed && WindowKernels && HeadDim <= backend.Capabilities.DecodeAttentionHeadDim;

    /// <summary>Whether packed sequences and rows of different lengths can attend through <paramref name="backend"/>'s kernels for this layer.</summary>
    internal bool SupportsSegmented(Backend backend) => _bias is null && (PlainCausal || WindowKernels) && backend.SupportsSegmentedAttention(HeadDim, Variant);

    /// <summary>Whether rows of different lengths decoded together (per-row starts) can attend through <paramref name="backend"/>'s kernels for this layer.</summary>
    internal bool SupportsRows(Backend backend) => _bias is null && (PlainCausal || WindowKernels) && backend.SupportsAttentionRows(HeadDim, Variant);

    /// <inheritdoc />
    bool IAttentionCacheInfo.SupportsRows(Backend backend) => SupportsRows(backend);

    /// <inheritdoc />
    /// <remarks>
    /// The key and value projections both over weights as stored (<see cref="Linear.Stored"/>) whose types' gate admits one
    /// float16 rounding of what they make (a float32 weight's gate is the floor: no), and the key projection's device
    /// holding a float16 cache of this head size (which it attends over as stored on every path, a position bias's too):
    /// with its own float16 kernels, or as stored rows of float16 values where the device says the gate takes those
    /// (<see cref="Backend.ChoosesStoredHalfKeyValues"/>: the CPU's).
    /// </remarks>
    bool IAttentionCacheInfo.CachesHalf => HalfGate(Key) && HalfGate(Value) && HalfHeld(Key.Device.Backend);

    // Whether `backend` holds this layer's float16 cache for the gate: its own float16 kernels for the head size, or stored
    // rows of float16 values where it takes them for the gate (an even head size: two values a word).
    private bool HalfHeld(Backend backend) =>
        backend.SupportsHalfKeyValues(HeadDim)
        || backend.ChoosesStoredHalfKeyValues && HeadDim % 2 == 0 && backend.StoredKeyValueRefusal(Idrak.Abstraction.Types.F16.Type.ForRow(HeadDim), HeadDim, 0) is null;

    /// <inheritdoc />
    /// <remarks>The key projection's device asked for one cache tensor of its key/value heads (keys and values alike) at two values a word.</remarks>
    /// <remarks>
    /// Where the device has no float16 kernels for the head size, it may hold the cache as stored rows of float16 values
    /// (<see cref="Backend.StoredKeyValueRefusal"/>; the CPU's), which the float16 layout then keeps.
    /// </remarks>
    string? IAttentionCacheInfo.HalfCacheRefusal(long positions)
    {
        var backend = Key.Device.Backend;
        if (HeadDim % 2 != 0)
        {
            return $"head size {HeadDim} is odd (two values a word)";
        }

        long words = KvHeads * positions * (HeadDim / 2);
        return backend.SupportsHalfKeyValues(HeadDim) ? backend.HalfKeyValueRefusal(HeadDim, words)
            : backend.StoredKeyValueRefusal(Idrak.Abstraction.Types.F16.Type.ForRow(HeadDim), HeadDim, words * sizeof(float)) is { } why
                ? $"{backend.Name} holds no float16 key/value cache ({why})" : null;
    }

    /// <inheritdoc />
    /// <remarks>The key projection's device asked for one cache tensor of its key/value heads' rows (keys and values alike).</remarks>
    string? IAttentionCacheInfo.StoredCacheRefusal(IStoredKeyValueLayout layout, long positions) =>
        layout.StoredRow(HeadDim, Key.Device) is { } row ? Key.Device.Backend.StoredKeyValueRefusal(row, HeadDim, KvHeads * positions * row.ByteCount(HeadDim)) : null;

    // Whether one float16 rounding of what `projection` makes passes the precision gate of its stored weight's type.
    private static bool HalfGate(Linear projection) =>
        projection.Stored?.Storage.Description is { } description && ProductPrecision.Passes(description, new XRounding(XForm.Float16, 1));

    /// <inheritdoc />
    /// <remarks>Where the device's segmented attention takes the head size, and no sliding window that can mask or soft-capped scores.</remarks>
    bool IAttentionCacheInfo.SupportsPacking() => SupportsSegmented(Query.Device.Backend);

    /// <inheritdoc />
    /// <remarks>A head size the device's span kernels take (<see cref="BackendCapabilities.SpanAttentionHeadDim"/>), windows and caps through those kernels.</remarks>
    bool IAttentionCacheInfo.SupportsSpans() => (PlainCausal || WindowKernels) && HeadDim <= Query.Device.Backend.Capabilities.SpanAttentionHeadDim;

    // Whether attention over keys at positions [0, keys) for queries ending at keys - 1 needs more than plain causal
    // attention (the kernels with Variant, or the composed path): soft-capped scores, or a window some query reaches past.
    private bool Composed(int keys) => _softcap is not null || Windowed && keys > _window!.Value;

    private int Group => Heads / KvHeads;

    /// <inheritdoc />
    public override IEnumerable<Module> Children()
    {
        yield return Query;
        yield return Key;
        yield return Value;
        yield return Output;
        if (OutputGate is not null)
        {
            yield return OutputGate;
        }

        if (QueryNorm is not null)
        {
            yield return QueryNorm;
        }

        if (KeyNorm is not null)
        {
            yield return KeyNorm;
        }

        if (_bias is IOwnedPositionBias owned && !SharesPositionBias)
        {
            yield return owned.Module;
        }
    }

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input)
    {
        if (QueryGate && OutputGate is not null)
        {
            throw new InvalidOperationException("The layer's query holds its output gate (QueryGate): it takes no OutputGate projection besides.");
        }

        if (OutputGate is null && !QueryGate)
        {
            return PlainForward(input);
        }

        _gating = OutputGate?.Forward(input).Sigmoid();
        try
        {
            return PlainForward(input);
        }
        finally
        {
            _gating = null;
        }
    }

    // The plain pass (Merge applies the output gate's values, _gating, where there is one).
    private Tensor PlainForward(Tensor input)
    {
        int n = input.Shape[0], t = input.Shape[1];
        if (t > MaxPositions)
        {
            throw new ArgumentException($"{t} positions exceed the layer's maximum of {MaxPositions}.");
        }

        float scale = ScoreScale;
        var packing = PackedSequences.Current is { } current && current.Matches(n, t) ? current : null;
        bool composed = Composed(t);
        if (packing is not null && !PlainCausal && !WindowKernels)
        {
            throw new NotSupportedException("Packed sequences need the windowed attention kernels (IDRAK_WINDOW_KERNELS is off); this layer has a sliding window or soft-capped scores (pad the batches instead).");
        }

        if (_bias is not null)
        {
            if (packing is not null || ImageBlocks.Current is { } biasedImages && biasedImages.AttendsFor(n, t))
            {
                throw new NotSupportedException("An attention layer with a position bias attends over whole sequences: packed sequences and image blocks are not supported (pad the batches instead).");
            }

            return BiasedForward(input, n, t);
        }

        // Images placed on several rotary axes (M-RoPE): each token rotates by its own rows.
        var rotary = Rope is not null ? ImageBlocks.Current?.Rotary(Rope, HeadDim, n, t, input.Device) : null;
        if (ImageBlocks.Current is { } images && images.AttendsFor(n, t))
        {
            // A prompt with images (ImagePrefill): each row's range of keys, image blocks seen whole; in packed rows each
            // sequence's own ranges (positions restart per sequence, as the packing numbers them).
            if (packing is not null != images.Packed)
            {
                throw new InvalidOperationException(packing is null
                    ? "The image blocks were laid out for packed rows, but no packing is in effect for this pass."
                    : "Packed rows hold images laid out without the packing (open the image scope while the packing is in effect).");
            }

            var (iq, ik, iv) = Project(input, rotary?.Index ?? packing?.Positions ?? Positions(t), packed: packing is not null || rotary is not null, rotary: rotary);
            var attendedImages = AttendSpans(iq, ik!, iv!, images, offset: 0, rowStarts: null);
            return Merge(attendedImages, n, t);
        }

        var positions = packing?.Positions ?? Positions(t);
        var (q, keys, values) = Project(input, rotary?.Index ?? positions, packed: packing is not null || rotary is not null, rotary: rotary);
        Tensor k = keys!, v = values!;
        if (packing is not null)
        {
            // Several sequences per row: each position attends within its own sequence only.
            var segmented = PackedSequences.CausalAttentionSegmented(q, k, v, packing, KvHeads, scale, Variant)
                ?? throw new NotSupportedException($"Packed sequences need attention within each sequence, which {input.Device} does not provide for head size {HeadDim}{(PlainCausal ? "" : " with a sliding window or soft-capped scores")} (on CUDA: bfloat16 tensor cores, head size 64 or 128, plain causal attention only).");
            return Merge(segmented, n, t);
        }

        if ((!composed || WindowKernels) && HeadDim <= input.Backend.Capabilities.TiledAttentionHeadDim)
        {
            // Tiled attention, forward and backward: no [t, t] weights stored (positions[0] = 0 is the causal offset); a
            // window that masks and a cap go to the kernels with it.
            var attended = Tensor.CausalAttention(q, k, v, positions, t, scale, composed ? Variant : default);
            return Merge(attended, n, t);
        }

        var raw = q.MatMul(k, transposeB: true);                                  // [n·kv, group·t, t]
        if (_softcap is { } cap)
        {
            (raw, scale) = (Softcap(raw, scale, cap), 1f);
        }

        Tensor weights;
        if (Checkpointing.Inference)
        {
            weights = raw.ScaleMaskSoftmax(scale, CausalMask(t, 1));             // mask row = query row % t
        }
        else
        {
            weights = (raw * scale + CausalMask(t, Group)).Softmax();            // the mask repeated for each group
        }

        return Merge(weights.MatMul(v), n, t);
    }

    /// <inheritdoc />
    public Tensor ForwardCached(Tensor input, DecodingContext context) => Output.Forward(HeadsCached(input, context));

    // The queries', keys' and values' projections (Linear.ForwardMany's group), for the block before to write their input's
    // digits for them (Linear.AddRmsNormFor).
    internal Linear[] Projections => _projections;

    // ForwardCached without the output projection: the heads' results side by side, [n, t, heads·d]. `digits`: the input's
    // digits written for the projections (the caller's, who disposes of them after).
    internal Tensor HeadsCached(Tensor input, DecodingContext context, XDigits? digits = null)
    {
        if (!QueryGate)
        {
            var heads = HeadsOverCache(input, context, digits);
            return OutputGate is null ? heads : heads * OutputGate.Forward(input).Sigmoid();
        }

        try
        {
            var heads = HeadsOverCache(input, context, digits);
            var gating = _gating ?? throw new InvalidOperationException("The query's output gate was not split from its projection on this pass.");
            return heads * gating;
        }
        finally
        {
            _gating = null;
        }
    }

    // The attended heads over the cache, before the output gate.
    private Tensor HeadsOverCache(Tensor input, DecodingContext context, XDigits? digits)
    {
        int n = input.Shape[0], t = input.Shape[1];
        var positions = context.Positions ?? throw new InvalidOperationException("Call DecodingContext.BeginStep first.");
        var cache = context.CacheFor(this, n * KvHeads, HeadDim, SlidesIn(input.Backend) ? _window!.Value : 0);
        if (_bias is not null)
        {
            if (context.RowStarts is not null || ImageBlocks.Current is { } biasedImages && biasedImages.AttendsFor(n, t))
            {
                throw new NotSupportedException("An attention layer with a position bias decodes rows that start together, without image blocks.");
            }

            if (ComputeGraph.IsCapturing)
            {
                throw new NotSupportedException("A step of an attention layer with a position bias cannot be recorded as a graph (its bias rows follow the position on the host); decode it step by step.");
            }

            var (bq, bk, bv) = Project(input, context.RotaryPositions ?? context.Positions!, cache, context.PositionOf(cache));
            if (bk is not null)
            {
                cache.Layout.Write(bk, bv!, cache, context.PositionOf(cache));
            }

            return MergeHeads(AttendComposed(bq, cache, context, t, ScoreScale), n, t);
        }

        var rotary = Rope is not null ? ImageBlocks.Current?.Rotary(Rope, HeadDim, n, t, input.Device) : null;
        if (ImageBlocks.Current is { } images && images.AttendsFor(n, t))
        {
            return MergeHeads(AttendImages(input, context, cache, images, rotary), n, t);
        }

        if (context.RowStarts is not null)
        {
            // Rows of different lengths: positions per token, and each row attends from its own start.
            if (cache.RowStartsLayout is not { } rowLayout)
            {
                throw new NotSupportedException($"Rows of different lengths need a key/value cache format that attends from per-row starts (IRowStartsLayout), not {cache.Layout}.");
            }

            if (!PlainCausal && !WindowKernels)
            {
                throw new NotSupportedException("Rows of different lengths need the windowed attention kernels (IDRAK_WINDOW_KERNELS is off); this layer has a sliding window or soft-capped scores.");
            }

            var (rq, rk, rv) = Project(input, rotary?.Index ?? context.RotaryPositions ?? context.TokenPositions!, packed: true, rotary: rotary);
            cache.Layout.Write(rk!, rv!, cache, context.PositionOf(cache));
            var rows = rowLayout.AttendRows(rq, cache, context.PositionOf(cache), t, ScoreScale, context.TokenStarts!, KvHeads, Variant)
                       ?? throw new NotSupportedException($"Rows of different lengths need attention from per-row starts, which {input.Device} does not provide for head size {HeadDim}{(PlainCausal ? "" : " with a sliding window or soft-capped scores")} (Backend.SupportsAttentionRows).");
            return MergeHeads(rows, n, t);
        }

        // The rotary positions: the pass's own rows (images on several axes), the context's (after them), or the positions.
        bool perToken = rotary is not null || context.RotaryPositions is { } rp && n > 1 && rp.Size == n * t;
        var (q, k, v) = Project(input, rotary?.Index ?? context.RotaryPositions ?? positions, cache, context.PositionOf(cache), packed: perToken, rotary: rotary,
            digits: digits);
        float scale = ScoreScale;
        if (k is not null)
        {
            cache.Layout.Write(k, v!, cache, context.PositionOf(cache));
        }

        // A step being recorded is replayed at later positions, so it takes the window whenever the window can mask (the
        // kernels compute each query's window start on the device, from the position).
        if (_softcap is not null || Windowed && (ComputeGraph.IsCapturing || Composed(context.Length + t)))
        {
            if (WindowKernels && t > 1 && cache.SlidingWindowLayout is not null && cache.MergedHeadsLayout?.AttendMerged(q, cache, context, t, scale, KvHeads, Variant) is { } mergedWindow)
            {
                return mergedWindow;                // written token-major: the output projection's rows, no rearranging copy
            }

            var windowed = WindowKernels ? cache.SlidingWindowLayout?.AttendVariant(q, cache, context, t, scale, Variant) : null;
            return MergeHeads(windowed ?? AttendComposed(q, cache, context, t, scale), n, t);
        }

        // A prompt's heads written token-major where the cache's format and the device do (one step's rows already are).
        if (t > 1 && cache.MergedHeadsLayout?.AttendMerged(q, cache, context, t, scale, KvHeads, default) is { } merged)
        {
            return merged;
        }

        var context8 = cache.Layout.Attend(q, cache, context, t, scale, decoderKernels: true);
        return MergeHeads(context8, n, t);
    }

    // A prefill step with images (ImagePrefill): keys and values written to the cache as the plain prefill writes them,
    // then attention over the cached positions, each row over its own range (its image block seen whole; causal and
    // windowed elsewhere).
    private Tensor AttendImages(Tensor input, DecodingContext context, KeyValueCache cache, ImageBlocks images, (Tensor Cos, Tensor Sin, Tensor Index)? rotary)
    {
        Tensor q;
        int n = input.Shape[0], t = input.Shape[1];
        if (context.RowStarts is not null)
        {
            if (cache.RowStartsLayout is null)
            {
                throw new NotSupportedException($"Rows of different lengths need a key/value cache format that attends from per-row starts (IRowStartsLayout), not {cache.Layout}.");
            }

            var (rq, rk, rv) = Project(input, rotary?.Index ?? context.RotaryPositions ?? context.TokenPositions!, packed: true, rotary: rotary);
            cache.Layout.Write(rk!, rv!, cache, context.PositionOf(cache));
            q = rq;
        }
        else
        {
            bool perToken = rotary is not null || context.RotaryPositions is { } rp && n > 1 && rp.Size == n * t;
            var (pq, k, v) = Project(input, rotary?.Index ?? context.RotaryPositions ?? context.Positions!, cache, context.PositionOf(cache), packed: perToken,
                rotary: rotary);   // k and v null: already in the cache
            if (k is not null)
            {
                cache.Layout.Write(k, v!, cache, context.PositionOf(cache));
            }

            q = pq;
        }

        // The keys and values as the cache holds them, each row over its range of slots (the ranges stop at each row's last
        // key): the layout attends, reading its format as stored (a float32 cache in place, a float16 cache's 16-bit words).
        int offset = context.LengthOf(cache), batch = images.Batch, steps = images.Steps;
        var rowStarts = context.RowStarts;
        var (starts, ends) = images.Spans(SpanWindow, offset, rowStarts, q.Device);
        var heads = q.Reshape(batch * KvHeads * Group, steps, HeadDim);
        // A device without its own kernel for this head size would attend on the host: a format that may compose the full
        // scores gets the same ranges as a mask (Tensor.AttentionFastest; soft-capped scores keep the kernel's path).
        Func<Tensor?>? mask = _softcap is null ? () => images.Mask(SpanWindow, offset, rowStarts, cache.Capacity, q.Device) : null;
        var attended = cache.Layout.AttendSpans(heads, cache, starts, ends, ScoreScale, new AttentionVariant(0, _softcap ?? 0f), mask);
        return attended.Reshape(batch * KvHeads, Group * steps, HeadDim);
    }

    // q [n·kv, group·t, d] over keys and values [n·kv, keyRows, d], query row i of sequence b over its range of
    // ImageBlocks.Spans (one table per sequence) → [n·kv, group·t, d].
    private Tensor AttendSpans(Tensor q, Tensor keys, Tensor values, ImageBlocks images, int offset, IReadOnlyList<int>? rowStarts)
    {
        int n = images.Batch, t = images.Steps;
        var (starts, ends) = images.Spans(SpanWindow, offset, rowStarts, q.Device);
        var heads = q.Reshape(n * KvHeads * Group, t, HeadDim);

        // A device without its own kernel for this head size would attend on the host: there the same ranges go as a mask
        // to the attention composed on the device, when its scores fit (Tensor.AttentionFastest; soft-capped scores keep
        // the kernel's path).
        var attended = HeadDim > q.Backend.Capabilities.SpanAttentionHeadDim && _softcap is null
                       && images.Mask(SpanWindow, offset, rowStarts, keys.Shape[1], q.Device) is { } mask
            ? Tensor.AttentionFastest(heads, keys, values, starts, ends, ScoreScale, everyKey: false, mask)
            : Tensor.AttentionSpans(heads, keys, values, starts, ends, ScoreScale, new AttentionVariant(0, _softcap ?? 0f));
        return attended.Reshape(n * KvHeads, Group * t, HeadDim);
    }

    // Attention outside the decoding kernels (a position bias, or windows and caps with the window kernels off), the
    // cache read by its layout as its format stores it (IKeyValueLayout.AttendComposed): soft-capped, the causal mask and,
    // for a window, the positions before it masked too; with a position bias (never recorded: its rows follow the host's
    // position) its rows over the filled slots, [heads, t, filled].
    private Tensor AttendComposed(Tensor q, KeyValueCache cache, DecodingContext context, int t, float scale)
    {
        int start = context.LengthOf(cache);
        var bias = _bias?.For(t, start + t, start, q.Device);
        return cache.Layout.AttendComposed(q, cache, context, t, scale, Variant, bias);
    }

    // A whole pass with the position bias: the scores q · kᵀ [n·kv, group·t, t] composed, (soft-capped,) the bias of each
    // head [heads, t, t] and the causal mask added, then the softmax and the values. Query head h = kv · group + g sits at
    // rows (b · kv + kv') · group · t + g · t + i, so the scores read as [n, heads, t, t] take the bias as it is.
    private Tensor BiasedForward(Tensor input, int n, int t)
    {
        var (q, keys, values) = Project(input, Positions(t));
        var raw = q.MatMul(keys!, transposeB: true);                             // [n·kv, group·t, t]
        float scale = ScoreScale;
        if (_softcap is { } cap)
        {
            (raw, scale) = (Softcap(raw, scale, cap), 1f);
        }

        var bias = _bias!.For(t, t, 0, input.Device);                           // [heads, t, t]
        Tensor weights;
        if (Checkpointing.Inference)
        {
            weights = raw.ScaleMaskSoftmax(scale, bias + CausalMask(t, 1));       // mask row = query row % (heads · t)
        }
        else
        {
            var scores = (raw * scale).Reshape(n, Heads, t, t) + bias + CausalMask(t, 1);
            weights = scores.Reshape(n * KvHeads, Group * t, t).Softmax();
        }

        return Merge(weights.MatMul(values!), n, t);
    }

    // cap · tanh(scale · scores / cap): the scaled scores, soft-capped.
    private static Tensor Softcap(Tensor scores, float scale, float cap) => (scores * (scale / cap)).Tanh() * cap;

    // Projections → q [n·kv, group·t, d] (the query heads sharing a key/value head are stacked), k and v [n·kv, t, d];
    // with a float32 cache, inference writes k and v into it in the same pass and returns them null.
    // packed: positions hold one entry per token of the [n, t] batch (PackedSequences) instead of one per step.
    // rotary: the pass's own rotary rows (images on several axes; positions then index them, one per token), else the
    // layer's tables.
    // digits: the input's digits written for the projections (Linear.ForwardOnDigits reads them; the caller's).
    private (Tensor Q, Tensor? K, Tensor? V) Project(Tensor input, Tensor positions, KeyValueCache? cache = null, Tensor? position = null, bool packed = false,
        (Tensor Cos, Tensor Sin, Tensor Index)? rotary = null, XDigits? digits = null)
    {
        int n = input.Shape[0], t = input.Shape[1], d = HeadDim;
        var (cosTable, sinTable) = rotary is { } rows ? (rows.Cos, rows.Sin) : (_cos, _sin);
        var projected = digits is null ? Linear.ForwardMany(input, _projections) : Linear.ForwardOnDigits(input, digits, _projections);
        if (QueryGate)
        {
            // Each head's query, then its output gate: split once, the gate's sigmoid kept for Merge or HeadsCached.
            var both = projected[0].Reshape(n, t, Heads, 2, d);
            _gating = both.Narrow(3, 1, 1).Contiguous().Reshape(n, t, Heads * d).Sigmoid();
            projected = [both.Narrow(3, 0, 1).Contiguous().Reshape(n, t, Heads * d), projected[1], projected[2]];
        }

        if (Checkpointing.Inference && !packed && RMSNorm.NormRopeHeads(projected[0], projected[1], projected[2], Heads, KvHeads, d, QueryNorm, KeyNorm,
                Rope is null ? null : cosTable, Rope is null ? null : sinTable, positions, Rope?.Interleaved ?? false,
                cache is { FusedWriteLayout: not null } ? cache : null, cache is { FusedWriteLayout: not null } ? position : null) is { } heads)
        {
            return heads;                           // normalization, rotation and head layout (or cache writes) in one pass
        }

        var q = projected[0].Reshape(n, t, Heads, d);
        var k = projected[1].Reshape(n, t, KvHeads, d);
        var v = projected[2].Reshape(n, t, KvHeads, d);
        Tensor? normedQ = null, normedK = null;
        if (Rope is not null && QueryNorm is not null && KeyNorm is not null && Checkpointing.Inference && !packed)
        {
            // Inference: each head's normalization and rotation in one pass.
            int half = cosTable.Shape[1];
            (q, k) = Tensor.RmsNormRopePair(q, QueryNorm.Gain, QueryNorm.Epsilon, QueryNorm.Offset, k, KeyNorm.Gain, KeyNorm.Epsilon,
                KeyNorm.Offset, cosTable, sinTable, positions, half, Rope.Interleaved);
        }
        else
        {
            if (QueryNorm is not null)
            {
                q = normedQ = QueryNorm.Forward(q);
            }

            if (KeyNorm is not null)
            {
                k = normedK = KeyNorm.Forward(k);
            }

            if (Rope is not null)
            {
                int half = cosTable.Shape[1];
                if (packed)
                {
                    // One position per token: the batch as a single row of n·t steps.
                    q = q.Reshape(1, n * t, Heads, d).Rope(cosTable, sinTable, positions, half, Rope.Interleaved).Reshape(n, t, Heads, d);
                    k = k.Reshape(1, n * t, KvHeads, d).Rope(cosTable, sinTable, positions, half, Rope.Interleaved).Reshape(n, t, KvHeads, d);
                }
                else
                {
                    q = q.Rope(cosTable, sinTable, positions, half, Rope.Interleaved);
                    k = k.Rope(cosTable, sinTable, positions, half, Rope.Interleaved);
                }
            }
        }

        var queries = q.Reshape(n, t, KvHeads, Group, d).Permute(0, 2, 3, 1, 4).Reshape(n * KvHeads, Group * t, d);
        var keys = k.Permute(0, 2, 1, 3).Reshape(n * KvHeads, t, d);
        var values = v.Permute(0, 2, 1, 3).Reshape(n * KvHeads, t, d);

        // Training: the projections, their normalized and rotated forms and the pre-rearrangement layout are read by no
        // backward step (rotation, rearrangement, bias and the projections themselves read only their inputs; a norm
        // reads its own normalized values, kept inside it): released now instead of at the end of the step.
        ActivationMemory.Release([queries, keys, values], projected[0], projected[1], projected[2], normedQ, normedK, q, k, v);
        return (queries, keys, values);
    }

    // [n·kv, group·t, d] → [n, t, heads·d] → output projection (query head h = kv · group + g, as the heads were split).
    private Tensor Merge(Tensor context, int n, int t)
    {
        var merged = MergeHeads(context, n, t);
        if (_gating is { } gating)
        {
            merged = merged * gating;
        }

        var output = Output.Forward(merged);
        return output;
    }

    private Tensor MergeHeads(Tensor context, int n, int t) =>
        context.Reshape(n, KvHeads, Group, t, HeadDim).Permute(0, 3, 1, 2, 4).Reshape(n, t, Heads * HeadDim);

    private Tensor Positions(int t)
    {
        if (_iota is null || _iota.Size < t || _iota.Device != Query.Device)
        {
            _iota?.Dispose();
            _iota = Tensor.Persistent([.. Enumerable.Range(0, MaxPositions).Select(i => (float)i)], [MaxPositions], Query.Device, requiresGrad: false);
        }

        return _iota;
    }

    // A [repeats·t, t] causal mask (0 on and below the diagonal, -1e9 above; with a window, also -1e9 from the window's
    // length below the diagonal on), cached per size.
    private Tensor CausalMask(int t, int repeats)
    {
        int at = 0;
        while (at < _masks.Count && (_masks[at].T != t || _masks[at].Repeats != repeats))
        {
            at++;
        }

        Tensor? mask = at < _masks.Count ? _masks[at].Mask : null;
        if (mask is not null && mask.Device == Query.Device)
        {
            return mask;
        }

        var values = new float[repeats * t * t];
        for (int r = 0; r < repeats; r++)
        {
            for (int i = 0; i < t; i++)
            {
                for (int j = 0; j < t; j++)
                {
                    if (j > i || Windowed && i - j >= _window!.Value)
                    {
                        values[(r * t + i) * t + j] = -1e9f;
                    }
                }
            }
        }

        mask?.Dispose();
        mask = Tensor.Persistent(values, [repeats * t, t], Query.Device, requiresGrad: false);
        if (at < _masks.Count)
        {
            _masks[at] = (t, repeats, mask);
        }
        else
        {
            _masks.Add((t, repeats, mask));
        }

        return mask;
    }

    /// <inheritdoc />
    protected override void MoveTo(Device device)
    {
        base.MoveTo(device);
        if (Rope is not null && _cos.Device != device)
        {
            RopeTables.Release(Rope, HeadDim, MaxPositions, _cos.Device);
            (_cos, _sin) = RopeTables.Acquire(Rope, HeadDim, MaxPositions, device);
        }

        // The masks and positions made on the old device are made again on the new one when needed.
        foreach (var (_, _, mask) in _masks)
        {
            mask.Dispose();
        }

        _masks.Clear();
        _iota?.Dispose();
        _iota = null;
    }

    /// <inheritdoc />
    public override void Dispose()
    {
        if (Rope is not null && _cos is not null)
        {
            RopeTables.Release(Rope, HeadDim, MaxPositions, _cos.Device);
            _cos = _sin = null!;
        }

        foreach (var (_, _, mask) in _masks)
        {
            mask.Dispose();
        }

        _iota?.Dispose();
        if (_bias is IOwnedPositionBias owned && !SharesPositionBias)
        {
            owned.Module.Dispose();                                                     // its kept bias too (its parameters again: a no-op)
        }

        base.Dispose();
    }

    /// <inheritdoc />
    public override string ToString() =>
        $"CausalSelfAttention({Heads} heads{(KvHeads != Heads ? $", {KvHeads} kv heads" : "")}, head size {HeadDim}{(Rope is null ? "" : ", rope")}{(QueryNorm is null ? "" : ", qk-norm")}"
        + $"{(_window is { } w ? $", window {w}" : "")}{(_softcap is { } c ? $", softcap {c}" : "")}{(_bias is null ? "" : ", position bias")})";
}

/// <summary>
/// A transformer feed-forward block: gated, down(act(gate(x)) · up(x)) (SwiGLU / GeGLU), or plain, down(act(up(x))).
/// Projections are named "gate", "up" and "down".
/// </summary>
public sealed class FeedForward : Module
{
    /// <summary>Creates the block with random projections.</summary>
    public FeedForward(int dim, int hidden, bool gated, FeedForwardActivation activation, bool bias = false, Device? device = null, Random? random = null)
        : this(gated ? new Linear(dim, hidden, bias, device, random) : null, new Linear(dim, hidden, bias, device, random),
            new Linear(hidden, dim, bias, device, random), activation)
    {
    }

    /// <summary>Creates the block from existing projections (gate null for a plain block); the block takes ownership.</summary>
    public FeedForward(Linear? gate, Linear up, Linear down, FeedForwardActivation activation)
    {
        (Gate, Up, Down, Activation) = (gate, up, down, activation);
        _gateUp = gate is null ? [] : [gate, up];
        if (gate is not null)
        {
            gate.Name = "gate";
        }

        up.Name = "up";
        down.Name = "down";
    }

    // The gate and up projections (empty without a gate), built once: read by every forward without a new array per call.
    private readonly Linear[] _gateUp;

    /// <summary>The gate projection ("gate"), or null for a plain block.</summary>
    public Linear? Gate { get; }

    /// <summary>The up projection ("up").</summary>
    public Linear Up { get; }

    /// <summary>The down projection ("down").</summary>
    public Linear Down { get; }

    /// <summary>The activation.</summary>
    public FeedForwardActivation Activation { get; }

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => Gate is null ? [Up, Down] : [Gate, Up, Down];

    /// <summary>
    /// The gate and up projections where the step may write the block's input's digits for them (Linear.AddRmsNormFor) at
    /// <paramref name="rows"/> rows: the pair the block runs as a group (Linear.ForwardMany), not the fused pass of the
    /// products and the activation (which reads x as it is); null where neither applies.
    /// </summary>
    internal Linear[]? InputReaders(int rows) =>
        Gate is not null && Checkpointing.Inference && Gate.Stored is { Storage.Description: { } description } gate
        && gate.Device.Backend.StoredEpilogueFused(0, (int)Activation, description, rows, gate.Shape[0], gate.Shape[1]) == false ? _gateUp : null;

    /// <summary>
    /// Inference: the block's forward (as <see cref="Module.Forward"/> runs it) with its input's digits written for the gate
    /// and up projections (<paramref name="digits"/>: the caller's, disposed of by it after this call; null: none).
    /// </summary>
    internal Tensor ForwardOnDigits(Tensor input, XDigits? digits) =>
        digits is null ? Forward(input) : Forwarded(input, (Block: this, Input: input, Digits: digits), static a => a.Block.Run(a.Input, a.Digits), static output => output);

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Run(input, null);

    // The forward; `inputDigits`: the input's digits for the gate and up projections (the caller's), or null.
    private Tensor Run(Tensor input, XDigits? inputDigits)
    {
        Tensor hidden;
        if (Gate is null)
        {
            hidden = Activate(Up.Forward(input));
        }
        else
        {
            if (Linear.StoredGatedPair(input, _gateUp, Activation) is { } paired)
            {
                return Down.Forward(paired);                               // the products and act(gate) · up in one pass
            }

            var projected = inputDigits is null ? Linear.ForwardMany(input, _gateUp) : Linear.ForwardOnDigits(input, inputDigits, _gateUp);
            var (gate, up, kind) = (projected[0], projected[1], Activation);
            if (Checkpointing.Inference)
            {
                // Inference: act(gate) · up in one kernel, its digits written for the down projection where the device
                // writes them in the layout it takes (Linear.GatedFor), handed to it and disposed of after it.
                var (gated, downDigits) = Linear.GatedFor(gate, up, kind, Down);
                using (downDigits)
                {
                    return Linear.ForwardOnDigits(gated, downDigits, Down)[0];
                }
            }

            bool recompute = ActivationMemory.RecomputeFeedForward && Autograd.IsEnabled;
            hidden = Tensor.GatedActivation(gate, up, kind);               // act(gate) · up in one kernel
            if (recompute)
            {
                // Released after the down projection reads it, recomputed from gate and up when a backward step needs it.
                var down = Down.Forward(hidden);
                hidden.Evict(h => Tensor.RecomputeGatedActivation(gate, up, h, kind));
                return down;
            }

            return Down.Forward(hidden);
        }
        return Down.Forward(hidden);
    }

    // The down projection's input at inference: act(gate) · up, or act(up). `digits`: the input's digits written for the
    // gate and up projections (the caller's).
    internal Tensor DownInput(Tensor input, XDigits? digits = null)
    {
        if (Gate is null)
        {
            return Activate(Up.Forward(input));
        }

        if (Linear.StoredGatedPair(input, _gateUp, Activation) is { } paired)
        {
            return paired;
        }

        var projected = digits is null ? Linear.ForwardMany(input, _gateUp) : Linear.ForwardOnDigits(input, digits, _gateUp);
        return Tensor.GatedActivation(projected[0], projected[1], Activation);
    }

    /// <summary>
    /// Inference: residual + the block's output and its RMS norm with <paramref name="norm"/> (a decoder block's last
    /// residual addition and the next norm), the down projection's product, the addition and the norm in one device pass
    /// where the device offers it for the down projection (Linear.StoredAddRmsNorm), else the down projection then
    /// <see cref="Tensor.AddRmsNormAffine"/>; null where the device does not offer it (the caller runs the block, then the
    /// addition and the norm).
    /// </summary>
    // `digits`: the input's digits written for the gate and up projections (the caller's); `readers`: the products that read
    // the normalized output next, for its digits (the third result; the caller hands them on).
    internal (Tensor Sum, Tensor Normalized, XDigits? Digits)? DownAddNorm(Tensor input, Tensor residual, RMSNorm norm, XDigits? digits = null,
        Linear[]? readers = null)
    {
        if (!Linear.StoredAddNormOffered(Down, input.Size / Math.Max(1, input.Shape[^1]), input.Device))
        {
            return null;
        }

        var hidden = DownInput(input, digits);
        return Linear.StoredAddRmsNorm(hidden, Down, residual, norm) is { } fused ? (fused.Sum, fused.Normalized, null)
            : Linear.AddRmsNormFor(residual, Down.Forward(hidden), norm, readers);
    }

    private Tensor Activate(Tensor x) => Activation switch
    {
        FeedForwardActivation.Silu => x * x.Sigmoid(),
        FeedForwardActivation.Gelu => x.Gelu(),
        FeedForwardActivation.TanhSigmoid => throw new NotSupportedException("The tanh · sigmoid activation gates two projections; a feed-forward layer without a gate cannot use it."),
        _ => x.Relu(),
    };

    /// <inheritdoc />
    public override string ToString() => $"FeedForward({Up.InFeatures} -> {Up.OutFeatures}, {(Gate is null ? "" : "gated ")}{Activation})";
}

/// <summary>
/// One decoder layer. Sequential (the usual): x + attention(norm1(x)), then + feedForward(norm2(·)); optionally with
/// normalizations after each block too. Parallel: x + attention(norm1(x)) + feedForward(norm1(x)). The feed-forward part is
/// any module mapping [batch, time, dim] to itself: a <see cref="Layers.FeedForward"/> (whose fused inference paths the
/// block uses), a <see cref="MixtureOfExperts"/>, or one of your own.
/// </summary>
public sealed class DecoderBlock : Module, ICachedModule, IDecoderBlock, IHandingLayer
{
    /// <summary>Creates the block from its parts; the block takes ownership.</summary>
    /// <param name="attentionNorm">Normalization before attention ("attn_norm").</param>
    /// <param name="attention">The attention layer.</param>
    /// <param name="feedForwardNorm">Normalization before the feed-forward block ("mlp_norm"); null for a parallel block.</param>
    /// <param name="feedForward">The feed-forward block (a <see cref="Layers.FeedForward"/>, a <see cref="MixtureOfExperts"/>, or any module keeping the shape).</param>
    /// <param name="postAttentionNorm">Normalization of the attention output before the residual addition, or null.</param>
    /// <param name="postFeedForwardNorm">Normalization of the feed-forward output before the residual addition, or null.</param>
    /// <param name="residualDropout">Dropout on the attention and feed-forward outputs before each residual addition (training only), or null.</param>
    public DecoderBlock(Module attentionNorm, CausalSelfAttention attention, Module? feedForwardNorm, Module feedForward,
        Module? postAttentionNorm = null, Module? postFeedForwardNorm = null, Dropout? residualDropout = null)
        : this(attentionNorm, (ITokenMixer)attention, feedForwardNorm, feedForward, postAttentionNorm, postFeedForwardNorm, residualDropout)
    {
    }

    /// <summary>
    /// A block whose token mixer is <paramref name="mixer"/>: attention over a cache, or any other layer of the mixer contract
    /// (a recurrent layer over a per-sequence state, a short convolution), the mixer a <see cref="Module"/>; the rest as the
    /// attention block's.
    /// </summary>
    /// <exception cref="ArgumentException">The mixer is not a <see cref="Module"/>.</exception>
    public DecoderBlock(Module attentionNorm, ITokenMixer mixer, Module? feedForwardNorm, Module feedForward,
        Module? postAttentionNorm = null, Module? postFeedForwardNorm = null, Dropout? residualDropout = null)
    {
        ArgumentNullException.ThrowIfNull(mixer);
        if (mixer is not Module mixerModule)
        {
            throw new ArgumentException($"A block's token mixer is a Module; {mixer.GetType().Name} is not.", nameof(mixer));
        }

        (AttentionNorm, _mixer, FeedForwardNorm, FeedForward, PostAttentionNorm, PostFeedForwardNorm) =
            (attentionNorm, mixer, feedForwardNorm, feedForward, postAttentionNorm, postFeedForwardNorm);
        var attention = mixerModule;
        ResidualDropout = residualDropout;
        if (residualDropout is not null)
        {
            residualDropout.Name = "drop";
        }

        attentionNorm.Name = "attn_norm";
        attention.Name = "attn";
        feedForward.Name = "mlp";
        if (feedForwardNorm is not null)
        {
            feedForwardNorm.Name = "mlp_norm";
        }

        if (postAttentionNorm is not null)
        {
            postAttentionNorm.Name = "post_attn_norm";
        }

        if (postFeedForwardNorm is not null)
        {
            postFeedForwardNorm.Name = "post_mlp_norm";
        }
    }

    /// <summary>
    /// Creates an encoder-decoder block from its parts: as the sequential block, with a cross-attention over the encoder's
    /// output run between the self-attention and the feed-forward block, x + cross(crossNorm(x)); the block takes
    /// ownership. A block without one is unchanged.
    /// </summary>
    /// <param name="attentionNorm">Normalization before the self-attention ("attn_norm").</param>
    /// <param name="attention">The self-attention layer.</param>
    /// <param name="crossNorm">Normalization before the cross-attention ("cross_norm").</param>
    /// <param name="cross">The cross-attention layer ("cross"); its memory comes from the decoding context (<see cref="CrossAttention.SetMemory(Tensor, DecodingContext)"/>) or an <see cref="EncoderMemory"/> scope.</param>
    /// <param name="feedForwardNorm">Normalization before the feed-forward block ("mlp_norm").</param>
    /// <param name="feedForward">The feed-forward block.</param>
    /// <param name="residualDropout">Dropout on each branch's output before its residual addition (training only), or null.</param>
    public DecoderBlock(Module attentionNorm, CausalSelfAttention attention, Module crossNorm, CrossAttention cross, Module feedForwardNorm, Module feedForward,
        Dropout? residualDropout = null)
        : this(attentionNorm, attention, feedForwardNorm ?? throw new ArgumentNullException(nameof(feedForwardNorm)), feedForward, null, null, residualDropout)
    {
        ArgumentNullException.ThrowIfNull(crossNorm);
        ArgumentNullException.ThrowIfNull(cross);
        CrossNorm = crossNorm;
        Cross = cross;
        crossNorm.Name = "cross_norm";
        cross.Name = "cross";
    }

    /// <summary>Normalization before attention.</summary>
    public Module AttentionNorm { get; }

    /// <summary>The attention layer.</summary>
    /// <exception cref="InvalidOperationException">The block's mixer is not attention (read <see cref="Mixer"/>).</exception>
    public CausalSelfAttention Attention => _mixer as CausalSelfAttention
        ?? throw new InvalidOperationException($"This block mixes its tokens by {_mixer.GetType().Name}, not attention: read its Mixer.");

    /// <summary>The block's token mixer: its attention, or the mixer it was made with.</summary>
    public ITokenMixer Mixer => _mixer;

    private readonly ITokenMixer _mixer;

    /// <summary>Normalization before the cross-attention, or null for a block without one.</summary>
    public Module? CrossNorm { get; }

    /// <summary>The cross-attention over the encoder's output ("cross"), or null for a decoder-only block.</summary>
    public CrossAttention? Cross { get; }

    /// <summary>Normalization before the feed-forward block, or null for a parallel block.</summary>
    public Module? FeedForwardNorm { get; }

    /// <summary>The feed-forward block ("mlp"): a <see cref="Layers.FeedForward"/>, a <see cref="MixtureOfExperts"/>, or another module.</summary>
    public Module FeedForward { get; }

    /// <summary>Normalization after attention, or null.</summary>
    public Module? PostAttentionNorm { get; }

    /// <summary>Normalization after the feed-forward block, or null.</summary>
    public Module? PostFeedForwardNorm { get; }

    /// <summary>Dropout on each branch's output before its residual addition (active in training mode), or null.</summary>
    public Dropout? ResidualDropout { get; }

    private bool Dropping => ResidualDropout is { Probability: > 0f } d && d.IsTraining;

    /// <summary>
    /// The RMS normalization that follows this block (the next block's attention norm, or the final norm), set by
    /// <see cref="DecoderSpec"/>: when nothing records gradients and the layers' runner takes it (IHandingLayer), the
    /// block's last residual addition and that normalization run as one kernel, the result handed to the next layer.
    /// </summary>
    internal RMSNorm? NextNorm { get; set; }

    /// <summary>
    /// The products that read <see cref="NextNorm"/>'s output next (the next block's queries, keys and values), set with it:
    /// the block writes that output's digits for them where the device writes them in the layout they take
    /// (Linear.AddRmsNormFor), handed off with the normalization; null where none.
    /// </summary>
    internal Linear[]? NextReaders { get; set; }

    /// <summary>True when attention and the feed-forward block read the same normalized input and are added together.</summary>
    public bool Parallel => FeedForwardNorm is null;

    /// <inheritdoc />
    /// <remarks>The attention's query projection's input features.</remarks>
    public int Width => _mixer.Width;

    /// <inheritdoc />
    public override IEnumerable<Module> Children() =>
        new Module?[] { AttentionNorm, (Module)_mixer, CrossNorm, Cross, FeedForwardNorm, FeedForward, PostAttentionNorm, PostFeedForwardNorm, ResidualDropout }.OfType<Module>();

    /// <summary>
    /// The device this block computes on when its model is split between devices (<see cref="Models.Abstractions.WeightPlacements"/>: its
    /// weights were made there, its input is moved there first and its key/value cache is the context's counterpart there,
    /// <see cref="DecodingContext.On(Device)"/>), or null (the default): it computes where its input is.
    /// </summary>
    public Device? PlacedOn { get; internal set; }

    // Where the block's output goes when the next part of the model is on another device (the last block of a part), or null.
    internal Device? OutputTo { get; set; }

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Handing(input, null, false, null).Output;

    /// <inheritdoc />
    public Tensor ForwardCached(Tensor input, DecodingContext context) => Handing(input, null, false, context).Output;

    // As the layers' runner gives it (Sequential): the input's normalization by this block's attention norm computed by the
    // block before (`handed`, with its digits for the queries, keys and values; the runner's), and the next layer's
    // computed here when the runner takes it (`handOn`); with `lastRow` (cached), the last position's output alone. Uncached,
    // inside Forward's hooks (Module.Forwarded).
    HandedRun IHandingLayer.Run(Tensor input, HandedNorm? handed, bool handOn, DecodingContext? context, bool lastRow) =>
        context is not null ? Handing(input, handed, handOn, context, lastRow)
            : Forwarded(input, (Block: this, Input: input, Handed: handed, HandOn: handOn), static a => a.Block.Handing(a.Input, a.Handed, a.HandOn, null),
                static run => run.Output);

    private HandedRun Handing(Tensor input, HandedNorm? handed, bool handOn, DecodingContext? context, bool lastRow = false)
    {
        if (context is not null)
        {
            Layers?.Watch(context);                                      // a placement that follows the memory moves layers at its step boundaries
        }

        return PlacedOn is null ? Run(input, context, handed, handOn, lastRow) : Placed(input, context, handed, handOn, lastRow);
    }

    // The decoder's layers this block belongs to when they are placed, built lazily or moved (DecoderLayers), or null.
    internal DecoderLayers? Layers { get; set; }

    // A block of a split model: the activation crosses to its device (and on to the next part's), counted as bus traffic
    // (OffloadTraffic); the cache is the context's counterpart on its device. Inference only: a crossing is a copy that
    // records no gradient, and a recorded graph cannot read the activation back.
    private HandedRun Placed(Tensor input, DecodingContext? context, HandedNorm? handed, bool handOn, bool lastRow)
    {
        var device = PlacedOn!;
        bool crosses = input.Device != device || OutputTo is not null;
        if (crosses && ComputeGraph.IsCapturing)
        {
            throw new NotSupportedException("A decoder split between devices moves its activations between them (through the host), which a recorded graph cannot; the step runs as it is.");
        }

        if (crosses && Autograd.IsEnabled && input.RequiresGrad)
        {
            throw new NotSupportedException($"{Name} computes on {device} apart from the rest of its model (a weight placement split): a split model runs inference; train it on one device.");
        }

        // A normalization handed by the block before is on the device it was computed on: taken where the input stays there.
        var run = Run(CrossTo(input, device), context?.On(device), input.Device == device ? handed : null, handOn && OutputTo is null, lastRow);
        return OutputTo is { } next ? new HandedRun(CrossTo(run.Output, next), null) : run;
    }

    private static Tensor CrossTo(Tensor x, Device to)
    {
        if (x.Device == to)
        {
            return x;
        }

        OffloadTraffic.CountBoundary((long)x.Size * sizeof(float));
        return x.To(to);
    }

    // Attention, cached when there is a context (the context passed along rather than captured in delegates: no
    // allocation per block and step).
    private Tensor Attended(Tensor x, DecodingContext? context) => context is null ? _mixer.Forward(x) : _mixer.ForwardCached(x, context);

    // The last position of [batch, time, width] (a step's last row, LastPositionOnly's).
    private static Tensor LastRow(Tensor x) => x.Narrow(1, x.Shape[1] - 1, 1);

    // With a context, the attention's heads without its output projection, which inference then runs together with the
    // residual addition and the next normalization where the device can (few rows). `handed`: the input's normalization by
    // the attention norm, computed by the block before with its digits for the queries, keys and values (the caller's, who
    // disposes of them); `handOn`: the caller takes the next layer's normalization, computed here with the last residual
    // addition (NextNorm) and its digits for the next block's queries, keys and values (NextReaders).
    // `lastRow` (cached, a step whose context reads the last position only: the runner's last cached layer): the attention
    // runs over every position (its keys and values written for each), then its heads, the residual and everything after
    // them (the output projection, the feed-forward block and its norms) on the last position alone, [batch, 1, width]: the
    // rows the step's caller never reads are not computed. Not for a block with cross-attention (as it was: every position).
    private HandedRun Run(Tensor input, DecodingContext? context, HandedNorm? handed, bool handOn, bool lastRow = false)
    {
        lastRow &= context is not null && Cross is null && input.Rank == 3 && input.Shape[1] > 1;
        var qkvDigits = handed?.Digits;
        var normalized = handed is { } given ? given.Normalized : AttentionNorm.Forward(input);
        var residual = lastRow ? LastRow(input) : input;                  // the residual's rows: those whose outputs are read
        bool inference = Checkpointing.Inference && !Dropping;
        Tensor x, fedInput;
        XDigits? fedDigits = null;
        var feeding = FeedForward as Idrak.Layers.FeedForward;
        if (!Parallel && inference && Cross is null && FeedForwardNorm is RMSNorm norm)
        {
            // A norm after attention (a sandwich block) joins the pass: the projection, that norm, the residual addition and
            // the next norm as one launch where the device can; the normalized rows' digits written for the gate and up
            // projections where the device writes them in the layout they take.
            var readers = feeding?.InputReaders(residual.Size / Math.Max(1, residual.Shape[^1]));
            if (context is not null && PostAttentionNorm is null or RMSNorm)
            {
                var heads = _mixer is CausalSelfAttention attention ? attention.HeadsCached(normalized, context, qkvDigits) : _mixer.MixedCached(normalized, context);
                (x, fedInput, fedDigits) = AddProjected(lastRow ? LastRow(heads) : heads, _mixer.Output, residual, norm, PostAttentionNorm as RMSNorm, readers);
            }
            else
            {
                (x, fedInput, fedDigits) = Linear.AddRmsNormFor(residual, Attend(normalized, context, lastRow), norm, readers);   // one pass
            }
        }
        else
        {
            var attended = Attend(normalized, context, lastRow);
            if (Parallel)
            {
                var parallel = FeedForward.Forward(lastRow ? LastRow(normalized) : normalized);
                var partial = Dropping ? ResidualDropout!.AddTo(residual, attended) : residual + attended;
                var sum = Dropping ? ResidualDropout!.AddTo(partial, parallel) : partial + parallel;
                ActivationMemory.Release([sum, normalized], attended, parallel, partial);   // their backward reads no values
                return new HandedRun(sum, null);
            }

            x = Dropping ? ResidualDropout!.AddTo(residual, attended) : residual + attended;    // dropout fused in
            ActivationMemory.Release([x, normalized], attended);
            if (Cross is not null)
            {
                // The encoder's output attended between the self-attention and the feed-forward block (its memory held by
                // the context, projected once per sequence; in a plain pass, the EncoderMemory scope's).
                var crossInput = CrossNorm!.Forward(x);
                var crossed = context is null ? Cross.Forward(crossInput) : Cross.ForwardCached(crossInput, context);
                x = Dropping ? ResidualDropout!.AddTo(x, crossed) : x + crossed;
            }

            fedInput = FeedForwardNorm!.Forward(x);
        }

        // The feed-forward block's down projection, the residual addition and the next norm as one pass where the device
        // offers it (FeedForward.DownAddNorm); else the block, then the addition and the norm.
        if (NextNorm is { } after && handOn && inference && PostFeedForwardNorm is null && feeding is not null
            && feeding.DownAddNorm(fedInput, x, after, fedDigits, NextReaders) is { } passed)
        {
            fedDigits?.Dispose();                                               // read by the gate and up projections
            return new HandedRun(passed.Sum, new HandedNorm(passed.Normalized, passed.Digits));
        }

        Tensor fed;
        using (fedDigits)
        {
            // The block with its input's digits for the gate and up projections, disposed of after it.
            fed = feeding is not null ? feeding.ForwardOnDigits(fedInput, fedDigits) : FeedForward.Forward(fedInput);
        }

        if (PostFeedForwardNorm is not null)
        {
            var unnormed = fed;
            fed = PostFeedForwardNorm.Forward(fed);
            if (PostFeedForwardNorm is RMSNorm)
            {
                ActivationMemory.Release(unnormed);
            }
        }

        if (NextNorm is { } next && handOn && Checkpointing.Inference && !Dropping)
        {
            var (output, nextInput, nextDigits) = Linear.AddRmsNormFor(x, fed, next, NextReaders);
            return new HandedRun(output, new HandedNorm(nextInput, nextDigits));
        }

        var result = Dropping ? ResidualDropout!.AddTo(x, fed) : x + fed;
        // The residual sum is read by no backward step when its norm is an RMS norm (which keeps its own normalized values;
        // a layer norm reads its input).
        ActivationMemory.Release([result], fed, FeedForwardNorm is RMSNorm ? x : null);
        return new HandedRun(result, null);
    }

    // `lastRow`: the heads over every position (their keys and values written), the output projection on the last one.
    private Tensor Attend(Tensor normalized, DecodingContext? context, bool lastRow = false)
    {
        var attended = lastRow ? _mixer.Output.Forward(LastRow(_mixer.MixedCached(normalized, context!))) : Attended(normalized, context);
        if (PostAttentionNorm is null)
        {
            return attended;
        }

        var normed = PostAttentionNorm.Forward(attended);
        if (PostAttentionNorm is RMSNorm)
        {
            ActivationMemory.Release(attended);                       // an RMS norm keeps its own normalized values
        }

        return normed;
    }

    // residual + projection(h) and its normalization: the projection, the addition and the normalization as one pass where
    // the device offers it (Linear.StoredAddRmsNorm), else the projection followed by the fused addition and normalization.
    // With `after` (the norm after the projection in a sandwich block), residual + after(projection(h)).
    // `readers`: the products that read the normalization next, for its digits (Linear.AddRmsNormFor; the third result).
    private static (Tensor Sum, Tensor Normalized, XDigits? Digits) AddProjected(Tensor h, Linear projection, Tensor residual, RMSNorm norm, RMSNorm? after = null,
        Linear[]? readers = null) =>
        after is null && Linear.StoredAddRmsNorm(h, projection, residual, norm) is { } fused ? (fused.Sum, fused.Normalized, null)
            : Linear.AddRmsNormFor(residual, after is null ? projection.Forward(h) : after.Forward(projection.Forward(h)), norm, readers);

    /// <inheritdoc />
    public override string ToString() => $"DecoderBlock({(Parallel ? "parallel" : "sequential")}{(Cross is null ? "" : ", cross-attention")})";
}

/// <summary>
/// Adds a learned vector per position to [batch, time, dim] embeddings (GPT-2 style absolute positions, "pos.weight"
/// [maxPositions, dim]). Supports sequences up to <see cref="MaxPositions"/>.
/// </summary>
public sealed class PositionEmbedding : Module, ICachedModule, INamedWeights, IPositionLimit
{
    /// <summary>Wraps a [maxPositions, dim] table; the layer takes ownership.</summary>
    public PositionEmbedding(Tensor weight)
    {
        if (weight.Rank != 2)
        {
            throw new ArgumentException($"Position embeddings must be [maxPositions, dim], got {Tensor.FormatShape(weight.Shape)}.");
        }

        Weight = weight;
    }

    /// <summary>The [maxPositions, dim] table.</summary>
    public Tensor Weight { get; private set; }

    /// <summary>Longest supported sequence.</summary>
    public int MaxPositions => Weight.Shape[0];

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input)
    {
        int t = input.Shape[^2];
        if (t > MaxPositions)
        {
            throw new ArgumentException($"Sequence length {t} exceeds the {MaxPositions} learned positions.");
        }

        if (PackedSequences.Current is { } packing && input.Rank == 3 && packing.Matches(input.Shape[0], t))
        {
            // Packed sequences: each token's position within its own sequence.
            return input + Weight.EmbeddingLookup(packing.Positions).Reshape(input.Shape);
        }

        return input + (t == MaxPositions ? Weight : Weight.Narrow(0, 0, t));
    }

    /// <inheritdoc />
    /// <remarks>The positions in the device's index type (<see cref="DecodingContext.PositionIndices"/>): the lookup takes no conversion.</remarks>
    public Tensor ForwardCached(Tensor input, DecodingContext context) => context.TokenPositionIndices is { } positions
        ? input + Weight.EmbeddingLookup(positions).Reshape(input.Shape)                     // rows of different lengths
        : input + Weight.EmbeddingLookup(context.PositionIndices ?? throw new InvalidOperationException("Call DecodingContext.BeginStep first."));

    /// <inheritdoc />
    public override IEnumerable<Tensor> Parameters() => [Weight];

    /// <inheritdoc />
    protected override void MoveTo(Device device) => Weight = MoveTensor(Weight, device);

    /// <inheritdoc />
    public override void Dispose()
    {
        Weight.Dispose();
        base.Dispose();
    }

    /// <inheritdoc />
    /// <remarks>"weight", the [maxPositions, dim] table.</remarks>
    IEnumerable<(string Name, Tensor Tensor)> INamedWeights.NamedWeights() => [("weight", Weight)];

    /// <inheritdoc />
    public override string ToString() => $"PositionEmbedding({MaxPositions} x {Weight.Shape[1]})";
}

/// <summary>Multiplies its input by a constant (for example the √dim embedding scale of some models).</summary>
public sealed class Scale(float factor) : Module
{
    /// <summary>The factor.</summary>
    public float Factor { get; } = factor;

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => input * Factor;

    /// <inheritdoc />
    public override string ToString() => $"Scale({Factor})";
}

/// <summary>
/// The rotary cos/sin tables ([positions, half]), one per settings, head size, length and device, shared by every
/// attention layer that uses them (a model's layers all do) and freed when the last of those layers is disposed.
/// </summary>
internal static class RopeTables
{
    private sealed class Entry(RopeSettings rope, int headDim, int maxPositions, Device device, Tensor cos, Tensor sin)
    {
        public RopeSettings Rope { get; } = rope;
        public int HeadDim { get; } = headDim;
        public int MaxPositions { get; } = maxPositions;
        public Device Device { get; } = device;
        public Tensor Cos { get; } = cos;
        public Tensor Sin { get; } = sin;
        public int Users;

        public bool Is(RopeSettings rope, int headDim, int maxPositions, Device device) =>
            HeadDim == headDim && MaxPositions == maxPositions && Device.Equals(device) && Rope.Equals(rope);
    }

    // The tables in use, walked in order under the gate (a model's layers share one or two).
    private static readonly List<Entry> Tables = [];
    private static readonly Lock Gate = new();

    // The entry of these settings in Tables, or -1. Under the gate.
    private static int IndexOf(RopeSettings rope, int headDim, int maxPositions, Device device)
    {
        for (int i = 0; i < Tables.Count; i++)
        {
            if (Tables[i].Is(rope, headDim, maxPositions, device))
            {
                return i;
            }
        }

        return -1;
    }

    public static (Tensor Cos, Tensor Sin) Acquire(RopeSettings rope, int headDim, int maxPositions, Device device)
    {
        lock (Gate)
        {
            int at = IndexOf(rope, headDim, maxPositions, device);
            var entry = at >= 0 ? Tables[at] : null;
            if (entry is null)
            {
                // The scaled frequencies (per position for a scaling that depends on it), and the attention factor on both
                // tables, as transformers multiplies cos and sin by it.
                var scaled = rope.Scaled(headDim);
                int half = scaled.Frequencies.Length;
                double factor = scaled.AttentionFactor;
                var cos = new float[maxPositions * half];
                var sin = new float[maxPositions * half];
                Parallel.For(0, maxPositions, ComputeResources.ParallelOptions, p =>
                {
                    var frequencies = scaled.FrequenciesAt?.At(p) ?? scaled.Frequencies;
                    for (int i = 0; i < half; i++)
                    {
                        double angle = p * frequencies[i];
                        cos[p * half + i] = (float)(PortableMath.Cos(angle) * factor);
                        sin[p * half + i] = (float)(PortableMath.Sin(angle) * factor);
                    }
                });
                entry = new Entry(rope, headDim, maxPositions, device, Tensor.Persistent(cos, [maxPositions, half], device, requiresGrad: false),
                    Tensor.Persistent(sin, [maxPositions, half], device, requiresGrad: false));
                Tables.Add(entry);
            }

            entry.Users++;
            return (entry.Cos, entry.Sin);
        }
    }

    public static void Release(RopeSettings rope, int headDim, int maxPositions, Device device)
    {
        lock (Gate)
        {
            int at = IndexOf(rope, headDim, maxPositions, device);
            if (at >= 0 && Tables[at] is var entry && --entry.Users == 0)
            {
                Tables.RemoveAt(at);
                entry.Cos.Dispose();
                entry.Sin.Dispose();
            }
        }
    }
}
