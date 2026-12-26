// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Diagnostics;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;
using Idrak.Layers;
using Idrak.Layers.Abstractions;

namespace Idrak.Generation;

/// <summary>A piece of one prompt's continuation in <c>TextGenerator.StreamBatch</c> (text or images).</summary>
/// <param name="Index">The prompt's index in the batch.</param>
/// <param name="Text">Newly generated text (empty on the final chunk).</param>
/// <param name="Done">True for the prompt's final chunk.</param>
/// <param name="DoneReason">"stop" or "length" on the final chunk.</param>
/// <param name="Stats">Statistics, on the final chunk only.</param>
public sealed record BatchChunk(int Index, string Text, bool Done = false, string? DoneReason = null, GenerationStats? Stats = null)
{
    /// <summary>The prompt's and the continuation's ids, on the final chunk when the options asked for them (<see cref="GenerationOptions.ReturnTokens"/>); null otherwise.</summary>
    public ChatTokens? Tokens { get; init; }
}

/// <summary>
/// Autoregressive text generation for a causal language model built as a <see cref="Sequential"/> of
/// <see cref="ICachedModule"/>-capable layers (embedding, positional encoding, causal transformer blocks, norm, head).
/// Handles prompt truncation to the context window, KV-cache decoding with optional graph replay, on-device sampling
/// with every <see cref="GenerationOptions"/> filter and penalty, stop sequences and streaming.
/// </summary>
/// <example>
/// <code>
/// var generator = new TextGenerator(model, new CharTokenizer(vocabulary), contextLength: 64);
/// foreach (var chunk in generator.Stream("once upon a time", new GenerationOptions { NumPredict = 200 }))
///     Console.Write(chunk.Text);
/// </code>
/// </example>
public sealed partial class TextGenerator(Sequential model, ITokenizer tokenizer, int contextLength) : ITextModel, IDraftModel
{
    /// <summary>The language model.</summary>
    public Sequential Model { get; } = model;

    /// <summary>The tokenizer matching the model's vocabulary.</summary>
    public ITokenizer Tokenizer { get; } = tokenizer;

    /// <summary>The model's maximum context (its positional-encoding length).</summary>
    public int ContextLength { get; } = contextLength;

    /// <summary>
    /// The width of the model's logits, the ids a generation samples from: the output head's features (the model's last
    /// module, when it is a linear layer), else the tokenizer's size. A tokenizer with more ids than this (tokens added past
    /// the model's vocabulary, such as a placeholder the model never predicts) never has those ids sampled; one with fewer
    /// could not decode every id the model can choose, and a generation refuses it naming both sizes.
    /// </summary>
    public int Vocabulary => _vocabulary ??= Model.LastOrDefault() is ILinearLayer head ? head.OutFeatures : Tokenizer.VocabularySize;

    private int? _vocabulary;

    // The width a generation's sampler is made for (Vocabulary), checked against the tokenizer once per generation.
    private int SampledVocabulary()
    {
        int width = Vocabulary, tokens = Tokenizer.VocabularySize;
        return tokens >= width ? width : throw new InvalidOperationException(
            $"The model gives {width} logits a position but its tokenizer has {tokens} ids: ids {tokens} to {width - 1} could be sampled and not decoded. "
            + $"Use the model's own tokenizer, or pad this one to the model's vocabulary (IPretrainedTokenizer.PadVocabulary({width})).");
    }

    /// <summary>
    /// The sampling the model's makers recommend (a pretrained model's generation_config.json, which
    /// <c>PretrainedModel.CreateGenerator</c> passes on), or null. Generation does not apply it by itself: an app lays it
    /// under its explicit values with <see cref="SamplingSettings.Resolve"/>.
    /// </summary>
    public SamplingSettings? RecommendedSampling { get; init; }

    /// <summary>
    /// What the generator's model came with and is released with, or null: what holds more than the model's modules (the
    /// <c>PretrainedModel</c> it was created from, whose checkpoint a lazy or deferred load keeps open, or an app's own
    /// object holding a copy's other parts). The generator never disposes it itself. The inference engine disposes it, after
    /// the model, when it unloads a copy it loaded (from a package path or a load function: an explicit unload, a keep-alive
    /// expiry, a reload, the engine's dispose), and when such a copy fails to load (its warm-up, its image or part readers,
    /// or another copy of the model throwing); a generator an app hands the engine ready-made keeps its owner, as it keeps
    /// its model.
    /// </summary>
    public IDisposable? Owner { get; set; }

    /// <summary>
    /// The device the model's logits come out on: a split decoder's device (its layers' manager's: the head and the
    /// final norm are there even when every layer is the CPU's), else where its parameters live.
    /// </summary>
    public Device Device => Model.Children().Select(m => m switch { DecoderBlock b => b.Layers, LazyLayer l => l.Layers, _ => null })
        .FirstOrDefault(l => l is not null)?.Device ?? Model.Parameters().Concat(Model.Buffers()).First().Device;

    /// <summary>
    /// How the KV cache stores keys and values while generating: by default <see cref="KeyValueLayouts.DefaultFormat"/>
    /// (IDRAK_KV_CACHE_TYPE, else <see cref="KeyValueFormat.Auto"/>: float16 where the model's key and value weights'
    /// precision gate admits it and the device holds such a cache, float32 otherwise; <see cref="KeyValueFormat.Custom"/>
    /// where the variable names a stored built-in, int8 or bfloat16, cached as <see cref="KeyValueLayouts.DefaultLayout"/>).
    /// </summary>
    public KeyValueFormat CacheFormat { get; init; } = KeyValueLayouts.DefaultFormat;

    /// <summary>
    /// The KV cache's layout when set (a format of one's own, or a built-in one with <see cref="KeyValueLayouts.For"/>);
    /// it takes precedence over <see cref="CacheFormat"/>. Default null: the layout of <see cref="CacheFormat"/>.
    /// </summary>
    public IKeyValueLayout? CacheLayout { get; init; }

    // The layout caches are created with (auto: the precision gate's choice over the model's attention layers), chosen once
    // for the device the layers are on and kept: the gate reads each key and value weight's type description (every code's
    // numbers), and asked again at every generation it held each prompt on the host while it ran (the combined check run on
    // 77293186: IQ1_S pp128 2,660 tokens/s, Q8_0 8,360, against 12,742 and 11,998 before the float16 cache).
    private IKeyValueLayout Layout
    {
        get
        {
            var device = Device;
            if (_layout is not { } kept || kept.Device != device)
            {
                // A Custom format is the variable's stored built-in (int8, bfloat16): its layout is the default layout.
                var asked = CacheLayout ?? (CacheFormat == KeyValueFormat.Custom ? KeyValueLayouts.DefaultLayout : KeyValueLayouts.For(CacheFormat));
                _layout = kept = (KeyValueLayouts.ChosenAt(asked, Attention.Layers, ContextLength), device);
            }

            return kept.Layout;
        }
    }

    private (IKeyValueLayout Layout, Device Device)? _layout;

    /// <summary>
    /// The layout this generator's key/value caches are made with: <see cref="CacheLayout"/>, else the layout of
    /// <see cref="CacheFormat"/>, <see cref="KeyValueFormat.Auto"/> chosen by the precision gate over the model's attention
    /// layers (<see cref="KeyValueLayouts.ChosenAt"/>) once for the device they are on and kept: what a cache, a memory
    /// estimate or a score over the cache takes.
    /// </summary>
    public IKeyValueLayout ChosenCacheLayout => Layout;

    /// <summary>
    /// Creates the sampler each generation chooses tokens with (default <see cref="TokenSampler.Create"/>: the built-in
    /// <see cref="TokenSampler"/> with temperature, top-k, top-p, min-p and penalties on the device). Set it to plug in
    /// another <see cref="ITokenSampler"/> for this generator
    /// alone; one that is not <see cref="ITokenSampler.Recordable"/> turns off the CUDA graph of the decoding step.
    /// </summary>
    public Func<SamplerRequest, ITokenSampler> CreateSampler { get; set; } = TokenSampler.Create;

    /// <summary>
    /// Keep the KV cache after each generation, so the next prompt that starts with the same tokens (the earlier turns of
    /// a conversation, a long system prompt or tool list) only processes what follows them. The cache stays allocated
    /// between calls; <see cref="ReleaseCache"/> frees it. Default true.
    /// </summary>
    public bool KeepCache { get; set; } = true;

    /// <summary>
    /// Keep the KV cache in pages shared by this generator's generations (plan 37, K0, <see cref="KeyValuePages"/>): a
    /// prompt that starts as another's, earlier or running now (a system prompt, a tool list, an earlier turn), reads that
    /// prompt's pages instead of computing and holding its own copy, and only computes what follows; a page several
    /// generations read is copied before one of them writes to it. The replies are the same, bit for bit, as with an unpaged
    /// cache fed alike; the memory of N generations sharing a prompt is about one prompt's cache and their own tokens.
    /// With <see cref="KeepCache"/>, a model on one device and prompts without images; the decoding steps then are not
    /// recorded as a graph. Default <see cref="KeyValuePages.DefaultSharePrefix"/> (IDRAK_KV_SHARE_PREFIX; off).
    /// </summary>
    public bool SharePrefix { get; set; } = KeyValuePages.DefaultSharePrefix;

    /// <summary>
    /// The positions a page of the shared cache holds (<see cref="SharePrefix"/>): prompts share whole pages. Default
    /// <see cref="KeyValuePages.DefaultPageTokens"/> (IDRAK_KV_PAGE_TOKENS; 64).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Below 1.</exception>
    public int PageTokens
    {
        get;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            field = value;
        }
    } = KeyValuePages.DefaultPageTokens;

    /// <summary>What the shared cache holds now (<see cref="SharePrefix"/>), or null before a generation used it.</summary>
    public KeyValuePageStats? PageStats
    {
        get
        {
            lock (_keptLock)
            {
                return _pages?.Stats;
            }
        }
    }

    // The pool of the shared cache (SharePrefix), made on first use for this generator's device, format and page size.
    private KeyValuePages? _pages;

    // Whether a generation's cache can be paged: every layer on the generator's device (a split model's layers on
    // other devices keep caches of their own there).
    private bool PagesApply => _pagesApply ??= Model.Parameters().Concat(Model.Buffers()).All(t => t.Device == Device);

    private bool? _pagesApply;

    // A context paged in the shared pool, reading the pages of the longest prompt that starts as `ids` (whole pages,
    // leaving at least the last id to feed), with the ids it holds.
    private (DecodingContext Context, List<int> Ids) OpenPaged(int capacity, List<int> ids)
    {
        KeyValuePages pool;
        lock (_keptLock)
        {
            if (_pages is not { } existing || existing.PageTokens != PageTokens || existing.Layout != Layout || existing.Device != Device)
            {
                _pages?.Dispose();
                _pages = new KeyValuePages(Device, Layout, PageTokens);
            }

            pool = _pages;
        }

        pool.Stateful |= StatefulModel;                                     // its contexts open where a page kept the state
        var context = pool.Open(capacity, ids, ids.Count - 1);
        return (context, ids.GetRange(0, context.Length));
    }

    // Whether the model keeps per-sequence state (a recurrent layer: IStatefulModule), which shared pages keep beside
    // their keys and values only where a snapshot was taken at a page's end.
    private bool StatefulModel => _statefulModel ??= Model.Descendants().OfType<IStatefulModule>().Any();

    private bool? _statefulModel;

    // The modules a prompt's pieces before the last run through (ForwardPieces): up to the last cached (attention) layer,
    // the norm and head after it skipped, their logits never sampled; 0 when the model has no cached layer (one pass).
    private int CachedLayers => _cachedLayers ??= Model.ToList().FindLastIndex(m => m is ICachedModule) + 1;

    private int? _cachedLayers;

    // Floats one row's position holds at once in a prompt's pass, from the model's own dimensions: the widest module up to
    // the last cached layer, each linear output in it (a block's query, key and value, its attention output, its
    // feed-forward's hidden and output, a gated one's gate, up and their product held at once; a mixture's routed experts
    // only, with its routing's rows: IRoutedLayer.RoutingFloatsPerPosition) and its input twice (the residual and its
    // normalization). 0 when there is no linear layer to measure (one pass).
    private long PositionWidth => _positionWidth ??= Widest(Model.Take(CachedLayers));

    private long? _positionWidth;

    private static long Widest(IEnumerable<Module> modules) =>
        modules.Select(m => m is Sequential inner ? Widest(inner) : Outputs(m) + 2L * (m.Descendants().OfType<ILinearLayer>().FirstOrDefault()?.InFeatures ?? 0))
            .DefaultIfEmpty(0).Max();

    private static long Outputs(Module module) => module switch
    {
        ILinearLayer linear => linear.OutFeatures,
        IRoutedLayer routed => routed.PartsPerPosition().Sum(p => p.Times * Outputs(p.Part)) + routed.RoutingFloatsPerPosition,
        FeedForward { Gate: not null } gated => module.Children().Sum(Outputs) + gated.Up.OutFeatures,   // the gate times up, beside both
        _ => module.Children().Sum(Outputs),
    };

    // The model's attention layers and whether a layer numbers positions of its own, found once per generator.
    private (List<IAttentionCacheInfo> Layers, bool PositionAware) Attention => _attention ??= PackedSequences.AttentionLayers(Model);

    private (List<IAttentionCacheInfo> Layers, bool PositionAware)? _attention;

    // Bytes the caches of experts placed apart on the device still take as the routing fills them (each cache's room left
    // in experts): the pass's pieces are sized beside full caches, which a pass's own copies would otherwise crowd.
    private long ExpertsToCome()
    {
        long bytes = 0;
        foreach (var mixture in Model.Descendants().OfType<MixtureOfExperts>())
        {
            if (mixture.Cache is { } cache && cache.Device == Device && cache.Host != Device)
            {
                bytes += (long)Math.Max(0, cache.Capacity - cache.Resident) * cache.ExpertBytes;
            }
        }

        return bytes;
    }

    // Bytes the attention layers' key/value caches take once `decoding` makes them for a prompt's pass of `length` positions
    // (their slots for it while caches grow; none once made): what the device's free memory holds besides the prompt's pass.
    private long CachesToCome(DecodingContext decoding, int length)
    {
        if (decoding.CacheBytes > 0)
        {
            return 0;
        }

        int capacity = Math.Max(decoding.CacheSlots, decoding.SlotsFor(decoding.Length + length));

        var layout = decoding.Layout;
        long Bytes(long rows, int headDim) => rows * (2L * layout.RowWidth(headDim) + (layout is IScaledLayout ? 2 : 0)) * sizeof(float);
        long bytes = 0;
        foreach (var attention in Attention.Layers)
        {
            int slots = decoding.SlidingWindowSteps > 0 && attention.SlidingWindow is { } window
                ? Math.Min(capacity, window - 1 + decoding.SlidingWindowSteps) : capacity;
            bytes += Bytes((long)decoding.Batch * attention.KvHeads * slots, attention.HeadDim);
        }

        return bytes;
    }

    // The positions per piece of a prompt's pass of `length` positions over `decoding`'s rows (ForwardPieces): the setting
    // (GenerationOptions.PrefillChunk, else IDRAK_PREFILL_CHUNK), else measured: as many positions as the workspace share
    // (ComputeResources.WorkspaceShare) of the memory the device reports available, less the caches still to be made,
    // holds at the model's width per position (PositionWidth); `length` (one pass) on a device that reports none or a
    // model without a width to measure.
    private int PrefillPiece(GenerationOptions options, DecodingContext decoding, int length)
    {
        int set = options.PrefillChunk > 0 ? options.PrefillChunk : PrefillChunkVariable();
        if (CachedLayers == 0)
        {
            return length;
        }

        if (set > 0)
        {
            return Math.Min(set, length);
        }

        if (length <= 1 || PositionWidth <= 0 || Device.Backend.AvailableMemory() is not { } free)
        {
            return length;
        }

        var usage = Device.Backend.GetMemoryUsage();
        if (usage.Limit is { } limit)
        {
            free = Math.Min(free, limit - usage.InUse);
        }

        long room = (long)((free - CachesToCome(decoding, length) - ExpertsToCome()) * ComputeResources.WorkspaceShare);
        return PieceOf(room, decoding.Batch * PositionWidth * sizeof(float), LeastPiece(options), length);
    }

    /// <summary>
    /// The fewest positions a measured piece of a prompt's pass takes: <see cref="GenerationOptions.PrefillMinChunk"/> where
    /// <paramref name="options"/> set it, else IDRAK_PREFILL_MIN_CHUNK, else <see cref="GenerationOptions.DefaultPrefillMinChunk"/>
    /// (a placement counts a pass of this many positions beside the weights: AutoWeights.PassBytes).
    /// </summary>
    internal static int LeastPiece(GenerationOptions? options) =>
        options is { PrefillMinChunk: > 0 } ? options.PrefillMinChunk
        : PositionsVariable(GenerationOptions.PrefillMinChunkVariable) is int given and > 0 ? given
        : GenerationOptions.DefaultPrefillMinChunk;

    // A prompt's pass of `positions` positions that met a shortage of the device's memory (`error`, its `shortage`-th, from
    // 1): room made for it to run again. The layers that follow the memory (PretrainedOptions.FollowMemory) give back to
    // the host twice as many each time (1, 2, 4, ...: DecoderLayers.GiveBack, with their caches in `decoding`, their bytes
    // kept as the run's working memory);
    // once the device holds none of them, a pass whose pieces are measured at run time (`shrinks`: no PrefillChunk set,
    // no images) takes pieces half the size, down to the least (LeastPiece). Each step said to the telemetry
    // (OutOfMemoryRecovered) and added to `tried`. Bounded: each step gives back layers the device holds or halves a piece
    // above the least, so a pass fails after at most as many steps as halve the device's layers and its piece. Returns the
    // piece to run with, or null when no room is left to make (the failure is the caller's to throw).
    internal int? MakeRoom(ResourceLimitExceededException error, DecodingContext decoding, int positions, int shortage, int piece, bool shrinks, GenerationOptions options, List<string> tried)
    {
        // The order of the room made: the experts' caches (room the run takes back), then smaller pieces (a prompt's pass a
        // little slower), and only then layers to the host (every later step slower: a layer given back is read across the
        // bus each step after).
        int pieces = (positions + piece - 1) / Math.Max(1, piece);
        string need = $"a prompt's pass of {positions} positions";
        if (GiveRoom(Model, Device, error, need, positions, pieces, shortage, decoding, tried, nameof(TextGenerator), layers: false))
        {
            return piece;
        }

        int least = LeastPiece(options), current = Math.Min(piece, positions);
        if (shrinks && CachedLayers > 0 && current > least)
        {
            int half = Math.Max(least, (current + 1) / 2);
            string failure = error.Message.Split(" (")[0];
            string action = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"a prompt's pass of {positions} positions runs again in pieces of {half} (it met {failure})");
            tried.Add(action);
            Idrak.Abstraction.Training.OutOfMemoryPolicies.Report(new OutOfMemoryRecovered(nameof(TextGenerator), "smaller pieces", $"{error.GetType().Name}: {failure}",
                positions, (positions + half - 1) / half, shortage, Device.ToString(), action));
            return half;
        }

        return GiveRoom(Model, Device, error, need, positions, pieces, shortage, decoding, tried, nameof(TextGenerator), experts: false) ? piece : null;
    }

    // Room made on `device` for a pass through `model` that met a shortage of its memory (`error`, its `shortage`-th, from 1),
    // `need` naming the pass ("a prompt's pass of N positions"): the experts' caches give first, once a pass (a quarter, the
    // least used experts back to system memory: ComputeResources.ElasticExpertCaches); then the layers that follow the memory
    // (PretrainedOptions.FollowMemory) give back to the host twice as many each time (1, 2, 4, ...: DecoderLayers.GiveBack,
    // with their caches in `decoding`, their bytes kept as the run's working memory). Each step said to the telemetry as
    // `source`'s (OutOfMemoryRecovered, the pass's `pieces`) and added to `tried`. `experts` and `layers` false leave that
    // step out (a prompt's pass halves its pieces between them). False where none gave any room.
    internal static bool GiveRoom(Module model, Device device, ResourceLimitExceededException error, string need, int positions, int pieces, int shortage,
        DecodingContext? decoding, List<string> tried, string source, bool experts = true, bool layers = true)
    {
        string failure = error.Message.Split(" (")[0];
        void Said(string policy, string action)
        {
            tried.Add(action);
            Idrak.Abstraction.Training.OutOfMemoryPolicies.Report(new OutOfMemoryRecovered(source, policy, $"{error.GetType().Name}: {failure}",
                positions, pieces, shortage, device.ToString(), action));
        }

        var following = model.Descendants().OfType<DecoderBlock>().Select(b => b.Layers).FirstOrDefault(l => l is { Follows: not null });
        if (experts && ComputeResources.ElasticExpertCaches && !tried.Any(action => action.Contains(ExpertsGivenBack, StringComparison.Ordinal)))
        {
            // The experts' caches are the room that gives first, once a pass: a quarter, the least used experts back to system
            // memory (a shortage their room does not serve, such as a measurement's scratch, goes on to the layers and pieces).
            var given = following is not null ? following.GiveBackExperts()
                : DecoderLayers.GiveBackExperts(model.Descendants().OfType<MixtureOfExperts>().Select(m => m.Cache).OfType<ExpertCache>()
                    .Where(c => c.Device == device && c.Host != device));
            if (given.Experts > 0)
            {
                Said("give back experts", string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"{given.Experts}{ExpertsGivenBack} ({given.Bytes / 1e6:F0} MB of experts back to the host; the caches hold at most {given.Capacity} a layer now): {need} needed more than {failure}"));
                return true;
            }
        }

        // Layers go back 1, 2, 4, … at a time, counted over this pass's earlier give-backs of layers (not of experts).
        int givenBefore = tried.Count(action => action.Contains(LayersGivenBack, StringComparison.Ordinal));
        int giving = 1 << Math.Min(givenBefore, 30);
        if (layers && following is not null && following.GiveBack(giving, decoding) is { Layers: > 0 } back)
        {
            Said("give back layers", string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"{back.Layers}{LayersGivenBack} ({back.Bytes / 1e6:F0} MB, {following.DeviceLayers} left on {device}): {need} needed more than {failure}"));
            return true;
        }

        return false;
    }

    /// <summary>
    /// A whole pass of <paramref name="positions"/> positions through <paramref name="model"/> on <paramref name="device"/>
    /// (<paramref name="pass"/>: a scored window, its tensors in a scope of its own so a failed try gives them back) that
    /// meets a shortage of the device's memory run again with room made in a prompt's pass's order: the experts' caches,
    /// then the rows the pass scores at a time halved down to <paramref name="leastRows"/> (from
    /// <paramref name="rows"/>, handed to <paramref name="pass"/>; 0: none to halve), and only then the layers that follow
    /// the memory, 1, 2, 4, ... to the host. Each step said to the telemetry as <paramref name="source"/>'s. Bounded: each
    /// step gives back experts once, halves the rows above the least, or gives back layers the device holds. Where no room
    /// is left to make, the device's failure, with what was tried.
    /// </summary>
    internal static T WithRoom<T>(Module model, Device device, int positions, string source, Func<int, T> pass, int rows = 0, int leastRows = 0)
    {
        var tried = new List<string>();
        string need = $"a pass of {positions} positions";
        for (int shortage = 1; ; shortage++)
        {
            try
            {
                return pass(rows);
            }
            catch (ResourceLimitExceededException error)
            {
                if (GiveRoom(model, device, error, need, positions, 1, shortage, null, tried, source, layers: false))
                {
                    continue;
                }

                if (leastRows > 0 && rows > leastRows)
                {
                    int half = Math.Max(leastRows, (rows + 1) / 2);
                    string failure = error.Message.Split(" (")[0];
                    string action = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"{need} scores its rows {half} at a time (it met {failure})");
                    tried.Add(action);
                    Idrak.Abstraction.Training.OutOfMemoryPolicies.Report(new OutOfMemoryRecovered(source, "smaller pieces", $"{error.GetType().Name}: {failure}",
                        positions, (positions + half - 1) / half, shortage, device.ToString(), action));
                    rows = half;
                    continue;
                }

                if (!GiveRoom(model, device, error, need, positions, 1, shortage, null, tried, source, experts: false))
                {
                    if (tried.Count == 0)
                    {
                        throw;
                    }

                    throw new ResourceLimitExceededException($"{error.Message} A pass of {positions} positions on {device} still did not fit after: {string.Join("; ", tried)}.");
                }
            }
        }
    }

    // How MakeRoom says layers went back (after their count), which it counts its earlier give-backs of layers by.
    private const string LayersGivenBack = " layers given back to the host";

    // How MakeRoom says the experts' caches gave room (after the experts' count): once a pass.
    private const string ExpertsGivenBack = " experts of the caches' room given back";

    // The failure of a prompt's pass that no room made could save: the device's own message, with what was tried.
    internal ResourceLimitExceededException Exhausted(ResourceLimitExceededException error, int positions, List<string> tried) =>
        new($"{error.Message} A prompt's pass of {positions} positions on {Device} still did not fit after: {string.Join("; ", tried)}.");

    // The positions per piece that `room` bytes hold at `perPosition` bytes a position: never fewer than `least` (each piece
    // is a pass through every layer: a pass per few positions would make a long prompt as many passes as positions), never
    // more than the prompt's `length`.
    internal static int PieceOf(long room, long perPosition, int least, int length) =>
        (int)Math.Clamp(Math.Max(0, room) / Math.Max(1, perPosition), Math.Min(Math.Max(1, least), length), length);

    // IDRAK_PREFILL_CHUNK (GenerationOptions.PrefillChunk when that is 0): 0 when unset.
    private static int PrefillChunkVariable() => PositionsVariable(GenerationOptions.PrefillChunkVariable) ?? 0;

    // A count of positions from the environment variable `name`, null when unset.
    private static int? PositionsVariable(string name)
    {
        if (Environment.GetEnvironmentVariable(name) is not { Length: > 0 } text)
        {
            return null;
        }

        return int.TryParse(text, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int value) && value >= 0
            ? value
            : throw new InvalidOperationException($"{name} is '{text}': give 0 (the default) or a number of positions.");
    }

    // A prompt's pass through the cached model in pieces of at most `piece` positions (as equal as they can be: few
    // shapes), the rows' ids [rows, length] read from the host: each piece's keys and values are cached before the next
    // piece attends to them, so the pass holds one piece's activations at a time instead of the whole prompt's. The pieces
    // before the last stop at the last cached layer (their logits are never sampled); the last one's logits are returned
    // as one pass returns them. The caller's gradient mode applies.
    internal Tensor ForwardPieces(ReadOnlySpan<float> ids, int rows, int length, DecodingContext decoding, int piece)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(piece);
        int layers = CachedLayers;
        var (_, size) = PieceShape(length, piece);
        decoding.Reserve(decoding.Length + length);                        // caches that grow do so once for the whole prompt
        float[] buffer = ArrayPool<float>.Shared.Rent(rows * size);
        try
        {
            for (int from = 0; ; from += size)
            {
                int count = Math.Min(size, length - from);
                for (int r = 0; r < rows; r++)
                {
                    ids.Slice(r * length + from, count).CopyTo(buffer.AsSpan(r * count, count));
                }

                using var part = TokenIds.Of(buffer.AsSpan(0, rows * count), [rows, count], Device);
                if (from + count >= length)
                {
                    return Model.ForwardCached(part, decoding);
                }

                using var scope = new TensorScope();
                Model.ForwardCached(part, decoding, layers);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }
    }

    // The pieces a prompt's pass of `length` positions goes through at most `piece` at a time (ForwardPieces) and the
    // positions of each (as equal as they can be: few shapes); one pass when nothing is cached between pieces.
    private (int Pieces, int Size) PieceShape(int length, int piece)
    {
        if (CachedLayers == 0 || piece >= length)
        {
            return (1, length);
        }

        int pieces = (length + piece - 1) / piece;
        return (pieces, (length + pieces - 1) / pieces);
    }

    // Whether a decoding step can be recorded: not through a layer that goes beyond the device here (IHostRoundTrip.RoundTrips):
    // experts whose routing is read back to the host (a device that routes them itself, plan 37 R0, records them), or a
    // pipeline's boundary, which sends each step to the other stages (plan 23, C7): a recorded step would replay without them.
    private bool StepsRecordable => _stepsRecordable ??= !Model.Descendants().Any(m => m is IHostRoundTrip trip && trip.RoundTrips(Device.Backend));

    private bool? _stepsRecordable;

    /// <summary>
    /// Keep the decoding context, the sampler and the recorded decoding step between generations that keep no attention
    /// cache (<see cref="KeepCache"/> false): the next generation of the same size (cache capacity and layout) takes the
    /// context, and with the same sampling options and a set seed (<see cref="GenerationOptions.Seed"/>; greedy image reads
    /// set one) the sampler and the recorded step too, each reset first, instead of allocating and clearing a cache, making
    /// a sampler and recording the step again. Nothing of the earlier prompt is reused (every generation starts at
    /// position 0, unlike <see cref="KeepCache"/>): the old keys and values left in the cache lie past every position a
    /// step reads, so the tokens are a fresh generation's. Default false; <see cref="ReleaseCache"/> frees them.
    /// </summary>
    public bool ReuseDecoding { get; set; }

    private readonly Lock _keptLock = new();
    private DecodingContext? _kept;
    private List<int> _keptIds = [];
    private Reusable? _reusable;

    /// <summary>
    /// Frees the KV cache kept between generations (see <see cref="KeepCache"/>), what <see cref="ReuseDecoding"/> keeps,
    /// and the cache this generator keeps as another's draft (<see cref="StartDraft"/>).
    /// </summary>
    public void ReleaseCache()
    {
        lock (_keptLock)
        {
            _kept?.Dispose();
            _kept = null;
            _keptIds = [];
            _reusable?.Dispose();
            _reusable = null;
            _draftKept?.Dispose();
            _draftKept = null;
            _draftKeptIds = [];
            _pages?.ReleaseIdle();
        }
    }

    // What ReuseDecoding keeps between generations: the context, the sampler with the request it was made for (null: none
    // kept, a generation without a seed), and the decoding step recorded with both.
    private sealed class Reusable : IDisposable
    {
        public DecodingContext? Context;
        public ITokenSampler? Sampler;
        public SamplerRequest? Request;
        public ComputeGraph? Graph;

        // Frees the sampler and the step recorded with it (the context stays).
        public void DropSampler()
        {
            Graph?.Dispose();
            Sampler?.Dispose();
            (Graph, Sampler, Request) = (null, null, null);
        }

        public void Dispose()
        {
            DropSampler();
            Context?.Dispose();
            Context = null;
        }
    }

    // What ReuseDecoding holds between generations (the tests compare them across generations).
    internal (DecodingContext? Context, ITokenSampler? Sampler, ComputeGraph? Step) HeldDecoding
    {
        get
        {
            lock (_keptLock)
            {
                return (_reusable?.Context, _reusable?.Sampler, _reusable?.Graph);
            }
        }
    }

    // Takes what ReuseDecoding kept (a generation at a time holds it), or a new empty holder.
    private Reusable TakeReusable()
    {
        lock (_keptLock)
        {
            var held = _reusable ?? new Reusable();
            _reusable = null;
            return held;
        }
    }

    // Keeps what `held` holds for the next generation (moved out of it, so disposing `held` frees nothing; what another
    // generation kept meanwhile is freed).
    private void KeepReusable(Reusable held)
    {
        var moved = new Reusable { Context = held.Context, Sampler = held.Sampler, Request = held.Request, Graph = held.Graph };
        (held.Context, held.Sampler, held.Request, held.Graph) = (null, null, null, null);
        lock (_keptLock)
        {
            _reusable?.Dispose();
            _reusable = moved;
        }
    }

    // Whether a sampler made for `kept` samples as one made for `request` would: the same shape and options (the stop
    // sequences, read by the generation only, aside), with a seed (one drawn at random per generation is not repeated).
    private static bool SameSampling(SamplerRequest kept, SamplerRequest request) =>
        request.Options.Seed is not null && kept.Device == request.Device && kept.Rows == request.Rows && kept.Vocabulary == request.Vocabulary
        && kept.MaxSteps == request.MaxSteps && kept.HistoryCapacity == request.HistoryCapacity && ReferenceEquals(kept.Tokenizer, request.Tokenizer)
        && kept.Options with { Stop = NoStops } == request.Options with { Stop = NoStops };

    private static readonly string[] NoStops = [];

    // The positions a step may feed when sliding windows' caches hold their window (DecodingContext.SlidingWindowSteps):
    // the prompt's, and at least 128, so a window moves its last positions to the front at most once in 128 steps (the
    // move copies about two windows' rows, under 2% of what those steps' attention reads).
    private static int SlidingSteps(int prompt) => SlideWindows ? Math.Max(prompt, MinSlidingSteps) : 0;

    // Whether sliding windows' caches hold their window (tests compare with caches of the whole reply), and the least
    // steps between moves (tests make a small model's windows move).
    internal static bool SlideWindows { get; set; } = true;

    internal static int MinSlidingSteps { get; set; } = 128;

    /// <summary>
    /// Whether a key/value cache is kept from the last generation (<see cref="KeepCache"/>): a caller that runs out of
    /// memory can release it (<see cref="ReleaseCache"/>) and try again.
    /// </summary>
    public bool HoldsCache
    {
        get
        {
            lock (_keptLock)
            {
                return _kept is not null;
            }
        }
    }

    // Takes the kept cache when it fits this generation (same capacity and format), with the ids it holds.
    private (DecodingContext? Context, List<int> Ids) TakeCache(int capacity)
    {
        lock (_keptLock)
        {
            var (context, ids) = (_kept, _keptIds);
            (_kept, _keptIds) = (null, []);
            if (context is not null && (context.Capacity != capacity || context.Layout != Layout || context.Device != Device))
            {
                context.Dispose();
                return (null, []);
            }

            return (context, ids);
        }
    }

    private void KeepCacheFor(DecodingContext context, List<int> ids)
    {
        lock (_keptLock)
        {
            _kept?.Dispose();
            (_kept, _keptIds) = (context, ids);
        }
    }

    /// <summary>Generates the whole continuation of <paramref name="prompt"/>.</summary>
    public (string Text, string DoneReason, GenerationStats Stats) Generate(string prompt, GenerationOptions options, CancellationToken cancellationToken = default)
    {
        var text = new System.Text.StringBuilder();
        foreach (var chunk in Stream(prompt, options, cancellationToken))
        {
            text.Append(chunk.Text);
            if (chunk.Done)
            {
                return (text.ToString(), chunk.DoneReason!, chunk.Stats!);
            }
        }

        throw new InvalidOperationException("Generation ended without a final chunk.");
    }

    /// <summary>
    /// Whether <see cref="GenerateBatch"/> decodes prompts of different lengths together on this model and device
    /// (attention from per-row starts for every attention layer's head size, window and cap:
    /// <c>Backend.SupportsAttentionRows</c>); otherwise prompts of one length still decode together and the others alone.
    /// </summary>
    public bool SupportsBatches =>
        Attention is ({ Count: > 0 } attention, false) && attention.All(a => a.SupportsRows(Device.Backend));

    /// <summary>
    /// Generates the continuations of several prompts together (one batch through the model per token, so a CUDA, Vulkan or HIP device
    /// reads each weight once for all of them): the prompts are padded on the left to end at the same position, and each
    /// row numbers its positions and attends from its own start, so every row gets what it would get alone. The same
    /// options apply to every prompt; repetition penalties are not supported (use <see cref="Generate"/>). Runs the
    /// prompts one by one when the model cannot batch them (<see cref="SupportsBatches"/>).
    /// </summary>
    public IReadOnlyList<(string Text, string DoneReason, GenerationStats Stats)> GenerateBatch(IReadOnlyList<string> prompts, GenerationOptions options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prompts);
        var results = new (string Text, string DoneReason, GenerationStats Stats)[prompts.Count];
        var texts = prompts.Select(_ => new System.Text.StringBuilder()).ToArray();
        foreach (var chunk in StreamBatch(prompts, options, cancellationToken))
        {
            texts[chunk.Index].Append(chunk.Text);
            if (chunk.Done)
            {
                results[chunk.Index] = (texts[chunk.Index].ToString(), chunk.DoneReason!, chunk.Stats!);
            }
        }

        return results;
    }

    /// <summary>
    /// <see cref="GenerateBatch"/> streamed: each prompt's text as it is generated (every <see cref="GenerationOptions.ChunkSize"/>
    /// tokens, pieces tagged with the prompt's index; a possible stop sequence is held back until it is ruled out), then one
    /// final chunk per prompt (<see cref="BatchChunk.Done"/>, with its reason and statistics) once all are done. The pieces
    /// of a prompt add up to the text <see cref="GenerateBatch"/> returns for it.
    /// </summary>
    public IEnumerable<BatchChunk> StreamBatch(IReadOnlyList<string> prompts, GenerationOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prompts);
        if (prompts.Count == 0)
        {
            yield break;
        }

        bool penalties = options.RepeatPenalty != 1f || options.PresencePenalty != 0f || options.FrequencyPenalty != 0f;
        if (prompts.Count == 1 || penalties)
        {
            for (int p = 0; p < prompts.Count; p++)
            {
                foreach (var chunk in Stream(prompts[p], options, cancellationToken))
                {
                    yield return new BatchChunk(p, chunk.Text, chunk.Done, chunk.DoneReason, chunk.Stats) { Tokens = chunk.Tokens };
                }
            }

            yield break;
        }

        int context = Math.Clamp(options.NumCtx, 2, ContextLength);
        var tokens = prompts.Select(p =>
        {
            var ids = Tokenizer.Encode(p).ToList();
            if (ids.Count == 0)
            {
                ids.Add(0);
            }

            return ids.Count > context - 1 ? ids.GetRange(ids.Count - (context - 1), context - 1) : ids;
        }).ToList();

        // Rows of different lengths attend from their own starts where the model can (SupportsBatches); elsewhere rows of
        // one length still decode together (no starts needed), and a length alone runs alone.
        var groups = SupportsBatches ? [[.. Enumerable.Range(0, prompts.Count)]] : Groups(tokens);
        foreach (var group in groups)
        {
            if (group.Length == 1)
            {
                foreach (var chunk in Stream(prompts[group[0]], options, cancellationToken))
                {
                    yield return new BatchChunk(group[0], chunk.Text, chunk.Done, chunk.DoneReason, chunk.Stats) { Tokens = chunk.Tokens };
                }

                continue;
            }

            foreach (var chunk in Batch([.. group.Select(i => tokens[i])], group, null, options, cancellationToken))
            {
                yield return chunk;
            }
        }
    }

    /// <summary>
    /// The replies to several prompts with images (each prompt's image tokens taken by its own images, in order, as
    /// <see cref="Stream(string, int, IReadOnlyList{ImageFeatures}, IImageAttentionRule, GenerationOptions, CancellationToken)"/>
    /// takes them), decoded together: prompts of one length (pages read with one instruction) go through the model as one
    /// batch, one pass a token for all of them (the device reads each weight once for every row), and their decoding step
    /// is recorded once; prompts of different lengths too where every attention layer attends from per-row starts
    /// (<see cref="SupportsBatches"/>: each padded on the left, its steps not recorded), else a prompt of a length of its
    /// own runs alone. Each row stops on its own (its stop sequences, or a
    /// loop under <see cref="GenerationOptions.RepeatStop"/>) and gets what it would get alone, within the batch's rounding.
    /// Chunks as <see cref="StreamBatch(IReadOnlyList{string}, GenerationOptions, CancellationToken)"/>. Repetition
    /// penalties are not batched: such prompts run one by one.
    /// </summary>
    /// <exception cref="ArgumentException">The prompts and the image lists differ in number.</exception>
    /// <exception cref="InvalidOperationException">A prompt with its images does not fit the context window.</exception>
    public IEnumerable<BatchChunk> StreamBatch(IReadOnlyList<string> prompts, int imageToken, IReadOnlyList<IReadOnlyList<ImageFeatures>> images,
        IImageAttentionRule attention, GenerationOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prompts);
        ArgumentNullException.ThrowIfNull(images);
        ArgumentNullException.ThrowIfNull(attention);
        if (images.Count != prompts.Count)
        {
            throw new ArgumentException($"{prompts.Count} prompts and {images.Count} lists of images.", nameof(images));
        }

        if (prompts.Count == 0)
        {
            yield break;
        }

        bool penalties = options.RepeatPenalty != 1f || options.PresencePenalty != 0f || options.FrequencyPenalty != 0f;
        var tokens = prompts.Select(p => Tokenizer.Encode(p).ToList()).ToList();
        // Pages of different lengths (another instruction, pan-and-scan crops) decode together where every attention layer
        // attends from per-row starts (SupportsBatches); elsewhere pages of one length still do, and a length alone runs alone.
        var groups = penalties ? [.. Enumerable.Range(0, prompts.Count).Select(i => new[] { i })]
            : SupportsBatches ? [[.. Enumerable.Range(0, prompts.Count)]] : Groups(tokens);
        foreach (var group in groups)
        {
            if (group.Length == 1)
            {
                int r = group[0];
                foreach (var chunk in Stream(prompts[r], (imageToken, images[r], attention), options, cancellationToken))
                {
                    yield return new BatchChunk(r, chunk.Text, chunk.Done, chunk.DoneReason, chunk.Stats) { Tokens = chunk.Tokens };
                }

                continue;
            }

            foreach (var chunk in Batch([.. group.Select(i => tokens[i])], group, (imageToken, [.. group.Select(i => images[i])], attention), options, cancellationToken))
            {
                yield return chunk;
            }
        }
    }

    // The prompts' indices grouped by token count, in the order each count first appears.
    private static List<int[]> Groups(List<List<int>> tokens) =>
        [.. Enumerable.Range(0, tokens.Count).GroupBy(i => tokens[i].Count).Select(g => g.ToArray())];

    // Decodes the rows `tokens` together (their prompts' indices `index`): padded on the left to the longest, each row
    // attending from its own start, when their lengths differ (SupportsBatches); with each row's images when given. Yields
    // each row's pieces as they come, then a final chunk per row.
    private IEnumerable<BatchChunk> Batch(List<List<int>> tokens, int[] index, (int Token, IReadOnlyList<IReadOnlyList<ImageFeatures>> Features, IImageAttentionRule Attention)? imageInput,
        GenerationOptions options, CancellationToken cancellationToken)
    {
        var total = Stopwatch.StartNew();
        int rows = tokens.Count;
        int context = Math.Clamp(options.NumCtx, 2, ContextLength);
        int promptLength = tokens.Max(t => t.Count);
        bool padded = tokens.Any(t => t.Count != promptLength);
        if (imageInput is not null && promptLength >= context)
        {
            throw new InvalidOperationException($"A prompt of {promptLength} tokens with its images does not fit the context window of {context}.");
        }

        int limit = Math.Min(options.NumPredict > 0 ? options.NumPredict : int.MaxValue, context - promptLength);   // no cap but the context window
        limit = Math.Max(1, limit);
        var stops = options.Stop.Where(x => x.Length > 0).ToArray();
        int holdBack = stops.Length == 0 ? 0 : stops.Max(x => x.Length) - 1;
        var stopValues = stops.Length == 0 ? null : SearchValues.Create(stops, StringComparison.Ordinal);
        var hidden = HiddenTokens(options);
        var starts = tokens.Select(t => promptLength - t.Count).ToArray();
        var input = new float[rows * promptLength];
        for (int r = 0; r < rows; r++)
        {
            for (int i = 0; i < tokens[r].Count; i++)
            {
                input[r * promptLength + starts[r] + i] = tokens[r][i];
            }
        }

        // Each row's images, at their positions in its padded row (its prompt starts at starts[r]).
        IReadOnlyList<PromptImage> images = imageInput is { } given
            ? [.. Enumerable.Range(0, rows).SelectMany(r => ImagePrefill.Locate(tokens[r], given.Token, given.Features[r], sequence: r)
                .Select(i => i with { Position = i.Position + starts[r] }))]
            : [];
        using var sampler = CreateSampler(new SamplerRequest(Device, rows, SampledVocabulary(), limit + 1, 1, options) { Tokenizer = Tokenizer });   // no penalties here
        // Rows of different lengths need a cache whose format attends from per-row starts (IRowStartsLayout: float32);
        // another format decodes them in float32, as a batch whose caches the device would not hold in the format.
        var batchLayout = (!padded || Layout is IRowStartsLayout) && KeyValueLayouts.Holds(Layout, Attention.Layers, (long)rows * (promptLength + limit))
            ? Layout : KeyValueLayouts.For(KeyValueFormat.Float32);
        using var decoding = new DecodingContext(Device, rows, promptLength + limit, batchLayout)
        {
            LastPositionOnly = true, Cancellation = cancellationToken, SlidingWindowSteps = padded ? 0 : SlidingSteps(promptLength),
        };
        if (padded)
        {
            decoding.SetRowStarts(starts);
        }

        var generated = Enumerable.Range(0, rows).Select(_ => new List<int>()).ToList();
        // The ids asked for on the final chunks (ReturnTokens): each sampled id's log-probability, each stop's length.
        bool returnTokens = options.ReturnTokens || options.ReturnLogProbabilities;
        var logProbabilities = options.ReturnLogProbabilities ? Enumerable.Range(0, rows).Select(_ => new List<float>()).ToList() : null;
        var stopTexts = new string?[rows];
        var ends = new int?[rows];                                            // text length where a stop sequence begins
        var reasons = new string?[rows];                                      // why a row ended ("stop", "repetition")
        var emitted = new int[rows];                                          // characters handed out so far
        var searched = Enumerable.Repeat("", rows).ToArray();                // the last text searched for stop sequences
        Model.Eval();
        TensorOffloading.BeforeInference(Device, Model);                          // with offloading: room for the pass on the device
        TimeSpan promptDuration;
        // A long prompt goes through in pieces (PrefillChunk); one with images in one pass, never cut inside an image.
        int prefillPiece = images.Count == 0 ? PrefillPiece(options, decoding, promptLength) : promptLength;
        long prefillStart = Telemetry.StartStage();
        using (Autograd.NoGrad())
        using (var scope = new TensorScope())
        {
            Tensor logits;
            var backend = Device.Backend;
            backend.PassBegins(rows * promptLength);                         // a device re-timing a prompt's ties times the pass
            try
            {
                // A shortage of the device's memory makes room and runs the pass again (MakeRoom), from an empty cache.
                var tried = new List<string>();
                bool shrinks = images.Count == 0 && options.PrefillChunk == 0 && PrefillChunkVariable() == 0;
                for (int shortage = 1; ; shortage++)
                {
                    try
                    {
                        if (prefillPiece < promptLength)
                        {
                            logits = ForwardPieces(input, rows, promptLength, decoding, prefillPiece);
                        }
                        else
                        {
                            using var ids = TokenIds.Of(input, [rows, promptLength], Device);
                            logits = images.Count == 0 ? Model.ForwardCached(ids, decoding) : Model.ForwardCached(ids, images, imageInput!.Value.Attention, decoding);
                        }

                        break;
                    }
                    catch (ResourceLimitExceededException error)
                    {
                        if (MakeRoom(error, decoding, promptLength, shortage, prefillPiece, shrinks, options, tried) is not { } next)
                        {
                            if (tried.Count == 0)
                            {
                                throw;
                            }

                            throw Exhausted(error, promptLength, tried);
                        }

                        prefillPiece = next;
                        decoding.Reset();
                    }
                }
            }
            finally
            {
                backend.PassEnds();
            }

            sampler.Sample(logits);
        }

        if (prefillStart != 0)
        {
            // As the single prompt's pass, to its first tokens read back (only while someone listens: one read).
            sampler.Read(0, 1);
            var (prefillPieces, pieceSize) = PieceShape(promptLength, prefillPiece);
            Telemetry.InferenceStage(InferenceStageKind.Prefill, Device, prefillStart, (long)rows * promptLength, 0, rows, prefillPieces, pieceSize);
        }

        promptDuration = total.Elapsed;
        int produced = 1, read = 0, chunkFrom = 1;
        long chunkStart = Telemetry.StartStage();
        var pieces = new List<BatchChunk>();

        // Reads the new tokens, finds stop sequences and loops, and collects each row's new text (the tail that could still
        // become a stop sequence, or ends in an incomplete character, is held back while the row goes on).
        bool Finished(bool final)
        {
            foreach (var step in sampler.Read(read, produced))
            {
                for (int r = 0; r < rows; r++)
                {
                    if (ends[r] is null)
                    {
                        generated[r].Add(step[r].Id);
                        logProbabilities?[r].Add(PortableMathF.Log(step[r].Probability));
                    }
                }
            }

            read = produced;
            for (int r = 0; r < rows; r++)
            {
                if (ends[r] is int stopped && emitted[r] >= stopped)
                {
                    continue;                                                  // stopped and handed out: nothing more to add
                }

                var ids = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(generated[r]);
                string text = DecodeShown(ids, hidden);
                if (ends[r] is null && stopValues is not null)
                {
                    // The previous text held no stop, so a first match must end past the part it shares with this one
                    // (decoding is not always prefix-stable: bytes still to come can change the last characters).
                    int from = Math.Max(0, text.AsSpan().CommonPrefixLength(searched[r]) - holdBack);
                    int at = text.AsSpan(from).IndexOfAny(stopValues);
                    if (at >= 0)
                    {
                        (ends[r], reasons[r]) = (from + at, "stop");
                        stopTexts[r] = StopAt(text, from + at, stops);
                    }

                    searched[r] = text;
                }

                if (ends[r] is null && options.RepeatStop >= 2 && Looping(ids, options.RepeatStop, options.RepeatStopMinTokens))
                {
                    (ends[r], reasons[r]) = (text.Length, "repetition");      // the loop is kept, as the single path keeps it
                }

                int until = ends[r] ?? (final ? text.Length : Math.Max(0, text.Length - holdBack));
                if (ends[r] is null && !final && until > 0 && text[until - 1] == '\uFFFD')
                {
                    until--;                                                   // an incomplete character: wait for its other bytes
                }

                if (ends[r] is null && !final && until > emitted[r] && char.IsHighSurrogate(text[until - 1]))
                {
                    until--;                                                   // keep a character's two halves together
                }

                if (until > emitted[r])
                {
                    pieces.Add(new BatchChunk(index[r], text[emitted[r]..until]));
                    emitted[r] = until;
                }
            }

            return ends.All(e => e is not null);
        }

        // The decoding step: run as it is first (the device measures its choices for these shapes, which it cannot while
        // recording), then recorded once and replayed, rows of one length and rows with starts alike (a one-token step's
        // positions advance on the device).
        void Step() => sampler.Sample(Model.ForwardCached(sampler.Ids.Reshape(rows, 1), decoding));
        ComputeGraph? graph = null;
        bool steppedOnce = false;
        try
        {
            while (produced < limit && !cancellationToken.IsCancellationRequested)
            {
                if (produced % Math.Max(1, options.ChunkSize) == 0)
                {
                    bool done = Finished(final: false);
                    if (produced > chunkFrom)
                    {
                        Telemetry.InferenceStage(InferenceStageKind.DecodeChunk, Device, chunkStart, (long)(produced - chunkFrom) * rows, 0, rows);
                    }

                    (chunkFrom, chunkStart) = (produced, Telemetry.StartStage());
                    foreach (var piece in pieces)
                    {
                        yield return piece;
                    }

                    pieces.Clear();
                    if (done)
                    {
                        break;
                    }
                }

                // A recorded step is replayed up to the next chunk's end at once (DecodingContext.ReplaySteps: the device's
                // measured choice of a launch a step or one launch of a loop of them).
                // Caches that grew since the step was recorded are new storage: it is recorded again (log2 times a reply), as
                // where the device re-times a choice of the step in its chunks and moved it on (ComputeGraph.Stale).
                bool records = options.UseGraph && steppedOnce && sampler.Recordable && decoding.Recordable && StepsRecordable;
                int steps = 1;
                if (graph is not null || records)
                {
                    int chunk = Math.Max(1, options.ChunkSize);
                    steps = decoding.StepsAtOnce(Math.Min(chunk - produced % chunk, limit - produced));
                }

                if (graph is not null && (decoding.Reserve(decoding.Length + steps) | !decoding.IsCurrent(graph) | graph.Stale))
                {
                    graph.Dispose();
                    graph = null;
                }

                if (graph is null && records)
                {
                    decoding.Reserve(decoding.Length + steps);
                    graph = decoding.CaptureStep(Step);
                }

                steppedOnce = true;
                if (graph is not null)
                {
                    decoding.ReplaySteps(graph, steps);
                }
                else
                {
                    using (Autograd.NoGrad())
                    using (var scope = new TensorScope())
                    {
                        Step();
                    }

                    steps = 1;
                }

                produced += steps;
            }
        }
        finally
        {
            graph?.Dispose();
        }

        Finished(final: true);
        if (produced > chunkFrom)
        {
            Telemetry.InferenceStage(InferenceStageKind.DecodeChunk, Device, chunkStart, (long)(produced - chunkFrom) * rows, 0, rows);
        }

        foreach (var piece in pieces)
        {
            yield return piece;
        }

        Device.Synchronize();
        var elapsed = total.Elapsed;
        for (int r = 0; r < rows; r++)
        {
            var ids = generated[r];
            int count = ids.Count;
            if (ends[r] is int end && reasons[r] == "stop")
            {
                // The tokens up to the one that completes the stop sequence.
                count = 1;
                while (count < ids.Count && DecodeShown(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(ids)[..count], hidden).Length < end + 1)
                {
                    count++;
                }
            }

            yield return new BatchChunk(index[r], "", true, reasons[r] ?? "length",
                new GenerationStats(tokens[r].Count, promptDuration, count, elapsed - promptDuration, elapsed, 0))
            {
                Tokens = returnTokens ? Sampled([.. tokens[r]], ids, logProbabilities?[r], reasons[r] == "stop" ? stopTexts[r] : null) : null,
            };
        }
    }

    /// <summary>
    /// <see cref="Stream(string, GenerationOptions, CancellationToken)"/> on a background thread, as an <c>await foreach</c> stream: the same chunks, and the calling
    /// thread (a UI or request thread) is never blocked by the model.
    /// </summary>
    public IAsyncEnumerable<GenerationChunk> StreamAsync(string prompt, GenerationOptions options, CancellationToken cancellationToken = default) =>
        BackgroundStream.Run(token => Stream(prompt, options, token), cancellationToken);

    /// <summary><see cref="Generate"/> on a background thread.</summary>
    public Task<(string Text, string DoneReason, GenerationStats Stats)> GenerateAsync(string prompt, GenerationOptions options,
        CancellationToken cancellationToken = default) =>
        Task.Run(() => Generate(prompt, options, cancellationToken), CancellationToken.None);

    /// <summary>
    /// Streams the continuation of <paramref name="prompt"/> in chunks of about <see cref="GenerationOptions.ChunkSize"/>
    /// tokens; with a <see cref="GenerationOptions.Draft"/>, by speculative decoding (checked here: a draft of another
    /// vocabulary, or this generator with a sampler of its own, is refused with the reason).
    /// </summary>
    /// <exception cref="InvalidOperationException">The draft cannot draft for this generator (the reason says why).</exception>
    public IEnumerable<GenerationChunk> Stream(string prompt, GenerationOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Draft is { } draft && options.UseCache)
        {
            CheckDraft(draft);
            return Speculate(prompt, draft, options, cancellationToken);
        }

        return Stream(prompt, null, options, cancellationToken);
    }

    /// <summary>
    /// Streams the continuation of a prompt holding images (a vision-language model's): the image tokens
    /// (<paramref name="imageToken"/>) of the tokenized <paramref name="prompt"/> are taken in order by
    /// <paramref name="images"/> (each image's features from its family's encoder, on the model's device, read and not
    /// disposed), each its own count, whose rows replace those tokens' embeddings and attend by the family's
    /// <paramref name="attention"/> rule (<see cref="ImagePrefill"/>). The prompt is never cut inside an image: a prompt that
    /// does not fit the context window throws, a kept cache is reused only up to the first image, and a full window is
    /// re-read from after an image. Otherwise as <see cref="Stream(string, GenerationOptions, CancellationToken)"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The prompt's image tokens and the images differ in number or length.</exception>
    /// <exception cref="InvalidOperationException">The prompt with its images does not fit the context window.</exception>
    public IEnumerable<GenerationChunk> Stream(string prompt, int imageToken, IReadOnlyList<ImageFeatures> images, IImageAttentionRule attention, GenerationOptions options,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(images);
        ArgumentNullException.ThrowIfNull(attention);
        return Stream(prompt, (imageToken, images, attention), options, cancellationToken);
    }

    private IEnumerable<GenerationChunk> Stream(string prompt, (int Token, IReadOnlyList<ImageFeatures> Features, IImageAttentionRule Attention)? imageInput, GenerationOptions options,
        CancellationToken cancellationToken)
    {
        var attention = imageInput?.Attention;                              // the family's rule, read only with images
        var total = Stopwatch.StartNew();
        int context = Math.Clamp(options.NumCtx, 2, ContextLength);
        int limit = options.NumPredict > 0 ? options.NumPredict : context;                              // no cap but the context window (the window slides)
        var history = new List<int>(Tokenizer.Encode(prompt));
        if (history.Count == 0)
        {
            history.Add(0);
        }

        // The prompt's images: each run of image tokens and its features (positions in `history`).
        IReadOnlyList<PromptImage> images = imageInput is { } input ? ImagePrefill.Locate(history, input.Token, input.Features) : [];
        if (images.Count > 0 && history.Count > context - 1)
        {
            throw new InvalidOperationException($"The prompt is {history.Count} tokens with its {images.Count} image{(images.Count == 1 ? "" : "s")} "
                                                + $"({images.Sum(i => i.Tokens)} image tokens); the context window holds {context - 1}: use a larger context window or fewer images.");
        }

        if (history.Count > context - 1)
        {
            history.RemoveRange(0, history.Count - (context - 1));          // keep the most recent part of the prompt
        }

        if (!options.SlideContext)
        {
            limit = Math.Min(limit, context - history.Count);               // the reply ends where the window does
        }

        // The images whose tokens lie from `start` on, numbered from there; `start` moved past an image it would cut.
        int SafeStart(int start)
        {
            foreach (var image in images)
            {
                if (image.Position < start && start < image.Position + image.Tokens)
                {
                    start = image.Position + image.Tokens;
                }
            }

            return Math.Min(start, history.Count - 1);
        }

        IReadOnlyList<PromptImage> ImagesFrom(int start) =>
            images.Count == 0 ? images : [.. images.Where(i => i.Position >= start).Select(i => i with { Position = i.Position - start })];

        // A prefill (cached when a decoding context is given) with these images, attending by the family's rule; none: the
        // plain one.
        Tensor WithImages(Tensor ids, IReadOnlyList<PromptImage> from, DecodingContext? cached)
        {
            {
                return from.Count == 0 ? cached is null ? Model.Forward(ids) : Model.ForwardCached(ids, cached)
                    : cached is null ? Model.Forward(ids, from, attention!) : Model.ForwardCached(ids, from, attention!, cached);
            }
        }

        int promptTokens = history.Count;
        // The ids asked for on the final chunk (ReturnTokens): the prompt as fed, each sampled id's log-probability, where
        // a stop sequence begins and its length.
        int[]? promptIds = options.ReturnTokens || options.ReturnLogProbabilities ? [.. history] : null;
        var reply = new ReplyText(Tokenizer, options, HiddenTokens(options));

        // ReuseDecoding: the context, sampler and recorded step the last generation left (one generation at a time holds
        // them); `held` frees whatever this generation does not hand back. A sampler made for other options is dropped
        // with the step recorded with it.
        bool reusing = ReuseDecoding && !KeepCache && options.UseCache;
        using var held = reusing ? TakeReusable() : new Reusable();
        var request = new SamplerRequest(Device, 1, SampledVocabulary(), limit, Math.Max(1, options.RepeatLastN), options) { Tokenizer = Tokenizer };
        if (held.Request is { } keptRequest && !SameSampling(keptRequest, request))
        {
            held.DropSampler();
        }

        ITokenSampler sampler;
        if (held.Sampler is { } keptSampler)
        {
            keptSampler.Reset();
            sampler = keptSampler;
        }
        else
        {
            sampler = CreateSampler(request);
            (held.Sampler, held.Request) = (sampler, request);
        }

        sampler.SetHistory(history);

        var generated = reply.Generated;
        int read = 0, resets = 0;
        int cachedTokens = 0;                                               // prompt tokens read from the kept cache
        TimeSpan promptDuration = TimeSpan.Zero;

        // Downloads sampled ids up to `produced`, extends the text, and checks stop sequences; returns the new text to emit.
        string Collect(int produced, bool final)
        {
            if (produced > read)
            {
                foreach (var step in sampler.Read(read, produced))
                {
                    reply.Add(step[0].Id, step[0].Probability);
                    history.Add(step[0].Id);
                }

                read = produced;
                reply.CheckLoop();
            }

            return reply.Take(final);
        }

        Model.Eval();
        TensorOffloading.BeforeInference(Device, Model);                          // with offloading: room for the pass on the device
        {
            // NoGrad is entered per compute call, never held across a yield (it is thread-local state of the caller).
            // A shared, paged cache (SharePrefix) in place of the kept one: the pages of a prompt that starts alike are read.
            bool paged = options.UseCache && KeepCache && SharePrefix && images.Count == 0 && PagesApply;
            var (kept, keptIds) = paged ? OpenPaged(context, history) : options.UseCache && KeepCache ? TakeCache(context) : (null, []);
            // A cache kept for the next turn holds the whole window; otherwise it holds what this reply can reach (the
            // prompt and its most tokens, as the batched path), less memory to hold and to clear on every call. Only a
            // reply that can outgrow the window re-reads its last half, at the window's size as before.
            int capacity = options.UseCache && KeepCache ? context : Math.Min(context, history.Count + limit);

            // Sliding windows' caches hold their window, not the reply, when nothing re-reads the cache: no cache kept for
            // the next turn and a reply that cannot outgrow the window.
            int sliding = options.UseCache && !KeepCache && history.Count + limit <= context ? SlidingSteps(history.Count) : 0;

            // A kept context of this size is taken (reset by the prefill) with the step recorded on it; one of another size
            // goes, with its step. Both are this generation's until handed back.
            if (held.Context is { } keptContext && (keptContext.Capacity != capacity || keptContext.Layout != Layout || keptContext.Device != Device
                || keptContext.SlidingWindowSteps != sliding))
            {
                held.Graph?.Dispose();
                held.Context.Dispose();
                (held.Graph, held.Context) = (null, null);
            }

            var decoding = kept ?? held.Context ?? new DecodingContext(Device, 1, capacity, Layout) { SlidingWindowSteps = sliding };
            ComputeGraph? graph = options.UseGraph ? held.Graph : null;
            if (!options.UseGraph)
            {
                held.Graph?.Dispose();
            }

            (held.Context, held.Graph) = (null, null);
            decoding.LastPositionOnly = true;                                   // the sampler reads the last position only
            decoding.Cancellation = cancellationToken;                          // the prompt's pass stops between layers
            // A long prompt goes through the cache in pieces (PrefillChunk); one with images in one pass, never cut inside an image.
            int prefillPiece = options.UseCache && images.Count == 0 ? PrefillPiece(options, decoding, history.Count) : int.MaxValue;
            bool keep = false, steppedOnce = false;
            int fed = history.Count;                                            // the positions the prompt's pass fed (its pieces' telemetry)
            try
            {
                float[] WindowValues(int keep)
                {
                    var values = new float[keep];
                    var ids = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(history)[^keep..];
                    for (int i = 0; i < keep; i++)
                    {
                        values[i] = ids[i];
                    }

                    return values;
                }

                Tensor Window(int keep) => TokenIds.Of(WindowValues(keep), [1, keep], Device);

                // The cached pass over the last `keep` ids (from position `start`): in pieces when they are more than one.
                Tensor Feed(int keep, int start)
                {
                    fed = keep;
                    if (keep <= prefillPiece)
                    {
                        return WithImages(Window(keep), ImagesFrom(start), decoding);
                    }

                    {
                        return ForwardPieces(WindowValues(keep), 1, keep, decoding, prefillPiece);
                    }
                }

                void Prefill(int keep)
                {
                    using var noGrad = Autograd.NoGrad();
                    using var scope = new TensorScope();
                    int start = SafeStart(history.Count - keep);               // an image is read whole or not at all
                    keep = history.Count - start;
                    if (options.UseCache)
                    {
                        decoding.Reset();
                        sampler.Sample(Feed(keep, start));
                    }
                    else
                    {
                        fed = keep;
                        sampler.Sample(WithImages(Window(keep), ImagesFrom(start), null));
                    }
                }

                void Step() => sampler.Sample(Model.ForwardCached(sampler.Ids.Reshape(1, 1), decoding));

                void RunStep()
                {
                    using var noGrad = Autograd.NoGrad();
                    using var scope = new TensorScope();
                    Step();
                }

                // Reuse the kept cache for the prompt's shared prefix (at least one token is fed, for the next logits).
                long prefillStart = Telemetry.StartStage();
                int shared = 0;
                while (shared < keptIds.Count && shared < history.Count && keptIds[shared] == history[shared])
                {
                    shared++;
                }

                // Image tokens are the same ids whatever the image: the kept cache is reused up to the first image only.
                shared = Math.Min(Math.Min(shared, history.Count - 1), images.Count > 0 ? images.Min(i => i.Position) : int.MaxValue);
                // A model with per-sequence state rewinds only to a snapshot (DecodingContext.CanTruncate): the longest kept
                // within the shared prefix, or none (the prompt fed whole).
                if (kept is not null && shared > 0 && shared <= decoding.Length && !decoding.CanTruncate(shared))
                {
                    shared = decoding.SnapshotLengths.Where(l => l > 0 && l <= shared).DefaultIfEmpty(0).Max();
                }

                // Shared pages keep a stateful model's state only at a page's end where it was snapshotted: the prompt is fed
                // to its last whole page's end first, the state kept there, then the rest.
                int pageEnd = decoding.Pages is { } pagePool && StatefulModel ? history.Count / pagePool.PageTokens * pagePool.PageTokens : 0;
                try
                {
                    bool reused = kept is not null && (shared > 0 || pageEnd > 0) && shared <= decoding.Length;
                    var backend = Device.Backend;
                    backend.PassBegins(reused ? history.Count - shared : history.Count);  // a device re-timing a prompt's ties times it
                    try
                    {
                        // A shortage of the device's memory makes room and runs the pass again (MakeRoom): Prefill starts
                        // from an empty cache, the kept prefix's pass from the shared prefix again.
                        var tried = new List<string>();
                        bool shrinks = options.UseCache && images.Count == 0 && options.PrefillChunk == 0 && PrefillChunkVariable() == 0;
                        for (int shortage = 1; ; shortage++)
                        {
                            try
                            {
                                PromptPass();
                                break;
                            }
                            catch (ResourceLimitExceededException error)
                            {
                                if (MakeRoom(error, decoding, history.Count, shortage, prefillPiece, shrinks, options, tried) is not { } next)
                                {
                                    if (tried.Count == 0)
                                    {
                                        throw;
                                    }

                                    throw Exhausted(error, history.Count, tried);
                                }

                                prefillPiece = next;
                            }
                        }
                    }
                    finally
                    {
                        backend.PassEnds();
                    }

                    void PromptPass()
                    {
                        if (reused)
                        {
                            using var noGrad = Autograd.NoGrad();
                            using var scope = new TensorScope();
                            decoding.Truncate(shared);
                            if (pageEnd > shared && pageEnd < history.Count)
                            {
                                using (var piece = TokenIds.Of(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(history)[shared..pageEnd], [1, pageEnd - shared], Device))
                                {
                                    Model.ForwardCached(piece, decoding);
                                }

                                decoding.Snapshot();
                                sampler.Sample(Feed(history.Count - pageEnd, pageEnd));
                            }
                            else
                            {
                                sampler.Sample(Feed(history.Count - shared, shared));
                            }

                            cachedTokens = shared;
                        }
                        else
                        {
                            Prefill(history.Count);
                        }
                    }

                    sampler.Read(0, 1);

                    // The prompt's whole pages, published: a generation that starts alike, now or later, reads them.
                    decoding.Pages?.Publish(decoding, history);

                    // A kept context's state at the prompt's end: the next prompt that shares it comes back here.
                    if (KeepCache && decoding.StateBytes > 0)
                    {
                        decoding.Snapshot();
                    }

                    // A decoding step is never stopped part-way: a cancellation that comes during one ends the reply
                    // after it (the loop's check), the cache kept, instead of throwing it away with the step. Only the
                    // prompt's passes (this one, and a full window's re-read) stop between layers.
                    decoding.Cancellation = CancellationToken.None;
                }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested && options.UseCache && KeepCache && decoding.Length <= history.Count)
                {
                    // The prompt's pass stopped part-way (the next request came): the stopped pass is withdrawn, so the
                    // cache still holds history[..Length] (the shared prefix, and every piece fed whole). It is kept for
                    // the next prompt, which would otherwise feed the whole prefix again.
                    if (decoding.Pages is { } pool)
                    {
                        pool.Publish(decoding, history.GetRange(0, decoding.Length));      // its pages stay for the next prompt
                    }
                    else
                    {
                        KeepCacheFor(decoding, history.GetRange(0, decoding.Length));
                        keep = true;
                    }

                    throw;
                }

                promptDuration = total.Elapsed;
                if (prefillStart != 0)
                {
                    var (prefillPieces, pieceSize) = PieceShape(fed, prefillPiece);
                    Telemetry.InferenceStage(InferenceStageKind.Prefill, Device, prefillStart, history.Count, 0, 1, prefillPieces, pieceSize);
                }
                int produced = 1, chunkFrom = 1;
                long chunkStart = Telemetry.StartStage();
                while (reply.DoneReason is null && !cancellationToken.IsCancellationRequested)
                {
                    bool flush = produced % Math.Max(1, options.ChunkSize) == 0 || produced >= limit;
                    if (flush)
                    {
                        string piece = Collect(produced, final: false);
                        Telemetry.InferenceStage(InferenceStageKind.DecodeChunk, Device, chunkStart, produced - chunkFrom);
                        (chunkFrom, chunkStart) = (produced, Telemetry.StartStage());
                        if (piece.Length > 0)
                        {
                            yield return new GenerationChunk(piece) { Generated = generated.Count };
                        }
                    }

                    // Cancelled while the reader held the chunk: no step after it (the stop comes at the next token, not one later).
                    if (reply.DoneReason is not null || produced >= limit || cancellationToken.IsCancellationRequested)
                    {
                        break;
                    }

                    int steps = 1;                                              // positions this turn of the loop adds
                    if (!options.UseCache || decoding.Length >= decoding.Capacity)
                    {
                        // Full recompute needs every id on the host; a full window is re-read from its last half.
                        string piece = Collect(produced, final: false);
                        if (piece.Length > 0)
                        {
                            yield return new GenerationChunk(piece) { Generated = generated.Count };
                        }

                        if (reply.DoneReason is not null)
                        {
                            break;
                        }

                        if (options.UseCache)
                        {
                            decoding.Cancellation = cancellationToken;              // the re-read is a prompt's pass
                            Prefill(context / 2);
                            decoding.Cancellation = CancellationToken.None;
                            resets++;
                        }
                        else
                        {
                            Prefill(Math.Min(history.Count, context));
                        }
                    }
                    else
                    {
                        // The first step runs as it is: the device measures its card-dependent choices for these
                        // shapes (which it cannot while recording), and the graph recorded from the second step keeps them.
                        // A recorded step is replayed up to the next chunk's end at once (DecodingContext.ReplaySteps: the
                        // device's measured choice of a launch a step or one launch of a loop of them).
                        // Caches that grew since the step was recorded are new storage: it is recorded again (log2 times a reply), as
                        // where the device re-times a choice of the step in its chunks and moved it on (ComputeGraph.Stale).
                        bool records = options.UseGraph && steppedOnce && sampler.Recordable && decoding.Recordable && StepsRecordable;
                        if (graph is not null || records)
                        {
                            int chunk = Math.Max(1, options.ChunkSize);
                            steps = decoding.StepsAtOnce(Math.Min(chunk - produced % chunk, limit - produced));
                        }

                        if (graph is not null && (decoding.Reserve(decoding.Length + steps) | !decoding.IsCurrent(graph) | graph.Stale))
                        {
                            graph.Dispose();
                            graph = null;
                        }

                        if (graph is null && records)
                        {
                            decoding.Reserve(decoding.Length + steps);
                            graph = decoding.CaptureStep(Step);
                        }

                        steppedOnce = true;

                        if (graph is not null)
                        {
                            decoding.ReplaySteps(graph, steps);
                        }
                        else
                        {
                            RunStep();
                            steps = 1;
                        }
                    }

                    produced += steps;
                }

                string rest = Collect(produced, final: true);
                if (rest.Length > 0)
                {
                    yield return new GenerationChunk(rest) { Generated = generated.Count };
                }

                // The cache holds the keys and values of history[..Length] (the last sampled token was never fed).
                if (decoding.Pages is { } pages)
                {
                    // Paged: its whole pages published, then the context goes (its pages stay for the next prompt, idle).
                    if (resets == 0 && decoding.Length <= history.Count)
                    {
                        pages.Publish(decoding, history.GetRange(0, decoding.Length));
                    }
                }
                else if (options.UseCache && KeepCache && resets == 0 && decoding.Length <= history.Count)
                {
                    KeepCacheFor(decoding, history.GetRange(0, decoding.Length));
                    keep = true;
                }
                else if (reusing)
                {
                    // Handed back: the context, and the sampler with the step recorded with it while they sample alike (a
                    // seed drawn at random is not repeated, so without one the sampler and the step go).
                    (held.Context, held.Graph) = (decoding, graph);
                    (keep, graph) = (true, null);
                    if (options.Seed is null)
                    {
                        held.DropSampler();
                    }

                    KeepReusable(held);
                }
            }
            finally
            {
                graph?.Dispose();
                if (!keep)
                {
                    decoding.Dispose();
                }
            }
        }

        reply.DoneReason ??= "length";
        Device.Synchronize();
        var stats = new GenerationStats(promptTokens, promptDuration, generated.Count, total.Elapsed - promptDuration,
            total.Elapsed, resets) { CachedTokens = cachedTokens };
        yield return new GenerationChunk("", Done: true, DoneReason: reply.DoneReason, Stats: stats)
        {
            Generated = generated.Count,
            Tokens = promptIds is null ? null : Sampled(promptIds, generated, reply.LogProbabilities, reply.DoneReason == "stop" ? reply.StopText : null),
        };
    }

    /// <summary>
    /// Leave a pretrained tokenizer's special tokens (<see cref="IPretrainedTokenizer.IsSpecial"/>) out of a reply's text,
    /// as transformers' <c>decode(skip_special_tokens=True)</c>: a control token sampled mid-reply (a model's
    /// begin-of-sentence token in its code) is not printed and the reply goes on. A special token whose text is part of a
    /// stop sequence (the end-of-turn marker) stays, so the reply still ends there. The ids are kept as sampled
    /// (<see cref="GenerationOptions.ReturnTokens"/>). True by default; false writes every token.
    /// </summary>
    public bool SkipSpecialTokens { get; init; } = true;

    // Whether an id is left out of a reply's text (SkipSpecialTokens), asked once per id a generation samples; null when
    // nothing is left out (the option off, or a tokenizer that marks no special tokens).
    private Func<int, bool>? HiddenTokens(GenerationOptions options)
    {
        if (!SkipSpecialTokens || Tokenizer is not IPretrainedTokenizer pretrained)
        {
            return null;
        }

        string[] stops = [.. options.Stop.Where(s => s.Length > 0)];
        // What is known of each id by the id (0 not asked yet, 1 left out, 2 shown), grown to the largest asked; an id past
        // MemoIds is worked out each time.
        sbyte[] known = [];
        return id =>
        {
            if ((uint)id < (uint)known.Length && known[id] != 0)
            {
                return known[id] == 1;
            }

            string text = pretrained.IsSpecial(id) ? pretrained.TokenOf(id) : "";
            bool hide = text.Length > 0 && !stops.Any(s => s.Contains(text, StringComparison.Ordinal) || text.Contains(s, StringComparison.Ordinal));
            if ((uint)id < MemoIds)
            {
                if (id >= known.Length)
                {
                    Array.Resize(ref known, Math.Max(id + 1, Math.Min(MemoIds, Math.Max(256, 2 * known.Length))));
                }

                known[id] = hide ? (sbyte)1 : (sbyte)2;
            }

            return hide;
        };
    }

    // The ids whose hiding is remembered (HiddenTokens), past every vocabulary in use.
    private const int MemoIds = 1 << 22;

    // The text of `ids` without the ones `hidden` leaves out.
    private string DecodeShown(ReadOnlySpan<int> ids, Func<int, bool>? hidden)
    {
        if (hidden is null)
        {
            return Tokenizer.Decode(ids);
        }

        int first = 0;
        while (first < ids.Length && !hidden(ids[first]))
        {
            first++;
        }

        if (first == ids.Length)
        {
            return Tokenizer.Decode(ids);                       // nothing to leave out: no copy
        }

        var shown = new List<int>(ids.Length);
        foreach (int id in ids)
        {
            if (!hidden(id))
            {
                shown.Add(id);
            }
        }

        return Tokenizer.Decode(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(shown));
    }

    // A reply's text as its ids come, for one row (Stream and the speculative path): decoded a few tokens back now and then,
    // a character whose bytes are still to come held back, stop sequences and loops found.
    private sealed class ReplyText
    {
        private readonly ITokenizer _tokenizer;
        private readonly GenerationOptions _options;
        private readonly string[] _stops;
        private readonly int _holdBack;
        private readonly SearchValues<string>? _stopValues;
        private readonly ArrayBufferWriter<char> _text = new();
        private readonly Func<int, bool>? _hidden;
        // The ids the text is decoded from: Generated without the hidden ones (the same list when nothing is hidden).
        private readonly List<int> _shown;
        private int _emitted, _decoded, _decodedFrom, _taken, _lastProgress;

        public ReplyText(ITokenizer tokenizer, GenerationOptions options, Func<int, bool>? hidden = null)
        {
            (_tokenizer, _options, _hidden) = (tokenizer, options, hidden);
            _stops = [.. options.Stop.Where(s => s.Length > 0)];
            _holdBack = _stops.Length == 0 ? 0 : _stops.Max(s => s.Length) - 1;
            _stopValues = _stops.Length == 0 ? null : SearchValues.Create(_stops, StringComparison.Ordinal);
            LogProbabilities = options.ReturnLogProbabilities ? [] : null;
            _shown = hidden is null ? Generated : [];
        }

        // The ids so far, and each one's log-probability when asked for (GenerationOptions.ReturnLogProbabilities).
        public List<int> Generated { get; } = [];

        public List<float>? LogProbabilities { get; }

        // Why the reply ended ("stop", "repetition"), and the stop sequence found; null while it goes on.
        public string? DoneReason { get; set; }

        public string? StopText { get; private set; }

        public void Add(int id, float probability)
        {
            Generated.Add(id);
            if (_hidden is not null && !_hidden(id))
            {
                _shown.Add(id);
            }

            LogProbabilities?.Add(PortableMathF.Log(probability));
        }

        // After ids were added: a reply caught in a loop ends (GenerationOptions.RepeatStop).
        public void CheckLoop()
        {
            if (_options.RepeatStop >= 2 && DoneReason is null
                && Looping(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(Generated), _options.RepeatStop, _options.RepeatStopMinTokens))
            {
                DoneReason = "repetition";
            }
        }

        // Extends the text with the ids added since the last call and checks the stop sequences; returns the new text to emit.
        public string Take(bool final)
        {
            // The text is the decoding of the tokens from `_decodedFrom` on, of which the first `_taken` characters are in
            // `text` already. Byte-level tokenizers split a character's UTF-8 bytes across tokens (one token can end a
            // character and start the next), so a decoding can end in U+FFFD for bytes still to come: those characters
            // wait, unless four tokens bring nothing new (a character has at most 4 bytes: the bytes are invalid).
            // Decoding restarts a few tokens back (not at the new ones) now and then, since decoders may treat the start
            // of a text specially (SentencePiece decoders drop its leading space).
            if (_shown.Count > _decoded)
            {
                var ids = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_shown);
                string all = _tokenizer.Decode(ids[_decodedFrom..]);
                int whole = all.Length;
                while (!final && whole > _taken && all[whole - 1] == '\uFFFD')
                {
                    whole--;
                }

                if (whole == _taken && _shown.Count - _lastProgress >= 4)
                {
                    whole = all.Length;
                }

                if (whole > _taken)
                {
                    _text.Write(all.AsSpan(_taken, whole - _taken));
                    _taken = whole;
                    _lastProgress = _shown.Count;
                }

                _decoded = _shown.Count;
                if (_taken == all.Length && _decoded - _decodedFrom >= 64)
                {
                    _decodedFrom = _decoded - 4;
                    _taken = _tokenizer.Decode(ids[_decodedFrom.._decoded]).Length;
                }
            }

            var written = _text.WrittenSpan;
            int end = written.Length;
            int searchFrom = Math.Max(0, _emitted - _holdBack);
            if (_stopValues is not null && searchFrom < end && written[searchFrom..].IndexOfAny(_stopValues) >= 0)
            {
                // Some stop occurs: find the end as stop by stop (each search stops at the end found so far).
                foreach (var stop in _stops)
                {
                    // Only the text not yet searched (plus a stop's length of overlap) can hold a new match.
                    int from = Math.Max(0, _emitted - stop.Length + 1);
                    int at = from < end ? written[from..end].IndexOf(stop, StringComparison.Ordinal) : -1;
                    at = at < 0 ? -1 : at + from;
                    if (at >= 0 && at < end)
                    {
                        end = at;
                        DoneReason = "stop";
                        StopText = stop;
                    }
                }
            }

            int safe = DoneReason is not null || final ? end : Math.Max(_emitted, end - _holdBack);
            if (DoneReason is null && !final && safe > _emitted && char.IsHighSurrogate(written[safe - 1]))
            {
                safe--;                                                        // keep a character's two halves together
            }

            string piece = new(written[_emitted..safe]);
            _emitted = safe;
            return piece;
        }
    }

    // A reply's ids as sampled (GenerationOptions.ReturnTokens): up to the token that completes its stop sequence `stop`
    // (the shortest run of ids whose decoding holds it, found by bisection: a decoding that holds it keeps it as ids are
    // added, while its length alone need not grow, a character's bytes still to come decoding as replacements), else
    // every id sampled; with their log-probabilities when recorded.
    private ChatTokens Sampled(int[] prompt, List<int> generated, List<float>? logProbabilities, string? stop)
    {
        var ids = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(generated);
        int count = ids.Length;
        if (stop is { Length: > 0 } && count > 1)
        {
            int low = 1, high = count;
            while (low < high)
            {
                int middle = (low + high) / 2;
                if (Tokenizer.Decode(ids[..middle]).Contains(stop, StringComparison.Ordinal))
                {
                    high = middle;
                }
                else
                {
                    low = middle + 1;
                }
            }

            count = low;
        }

        return new ChatTokens(prompt, ids[..count].ToArray(),
            logProbabilities is null ? null : System.Runtime.InteropServices.CollectionsMarshal.AsSpan(logProbabilities)[..count].ToArray());
    }

    // The stop sequence that begins at `at` of `text` (the first of `stops`, in their order, that does).
    private static string? StopAt(string text, int at, string[] stops)
    {
        foreach (var stop in stops)
        {
            if (text.AsSpan(at).StartsWith(stop, StringComparison.Ordinal))
            {
                return stop;
            }
        }

        return null;
    }

    /// <summary>
    /// Whether <paramref name="tokens"/> end with one run of <paramref name="minimum"/> to 64 tokens repeated
    /// <paramref name="times"/> times in a row (<see cref="GenerationOptions.RepeatStop"/>).
    /// </summary>
    internal static bool Looping(ReadOnlySpan<int> tokens, int times, int minimum)
    {
        int longest = Math.Min(64, tokens.Length / Math.Max(2, times));
        for (int period = Math.Max(1, minimum); period <= longest; period++)
        {
            var tail = tokens[^(period * times)..];
            if (tail[period..].SequenceEqual(tail[..^period]) && !ShortRun(tail[..period], minimum))   // each token equals the one a period before
            {
                return true;
            }
        }

        return false;

        // A run that is itself a shorter run repeated (a row of dots, a two-token rule) is text, not a phrase.
        static bool ShortRun(ReadOnlySpan<int> run, int minimum)
        {
            for (int q = 1; q < minimum && q < run.Length; q++)
            {
                if (run.Length % q == 0 && run[q..].SequenceEqual(run[..^q]))
                {
                    return true;
                }
            }

            return false;
        }
    }
}
