// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// How a <see cref="KeyValueCache"/> stores keys and values and attends over them: the attention layers write and read a
/// cache through its layout instead of branching on the format. Chosen once when the cache is created (decoding steps
/// recorded as CUDA graphs keep the same kernels). Registered by its <see cref="IKind.Name"/> in
/// <see cref="KeyValueLayouts"/>. <see cref="KeyValueLayout"/> is a base that attends through basic operations every
/// backend has; what a format can do beyond that is an interface of its own, tested once when the cache is made
/// (<see cref="IScaledLayout"/>, <see cref="IRecordableLayout"/>, <see cref="ISlidingWindowLayout"/>,
/// <see cref="IFusedWriteLayout"/>, <see cref="IRowStartsLayout"/>).
/// </summary>
public interface IKeyValueLayout : IKind
{
    /// <summary>
    /// Elements (four bytes each) per cached row of <paramref name="headDim"/> values: <see cref="KeyValueCache.Keys"/> and
    /// <see cref="KeyValueCache.Values"/> are [rows, capacity, RowWidth(headDim)].
    /// </summary>
    int RowWidth(int headDim);

    /// <summary>
    /// <see cref="RowWidth(int)"/> of a row of <paramref name="keys"/> or of values, for a format that stores the two
    /// differently; the same for both by default.
    /// </summary>
    int RowWidth(int headDim, bool keys) => RowWidth(headDim);

    /// <summary>
    /// Writes keys and values [rows, steps, headDim] (float32) into <paramref name="cache"/> at the position held in the
    /// one-element device tensor <paramref name="position"/> (the positions already decoded).
    /// </summary>
    void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position);

    /// <summary>
    /// The cached keys (<paramref name="keys"/> true) or values as float32, [rows, capacity, headDim]. Slots not written yet
    /// may hold anything: attention masks them out. The result may be the cache's own tensor (the float32 format), so it is
    /// only read, never changed or disposed.
    /// </summary>
    Tensor Expand(KeyValueCache cache, bool keys);

    /// <summary>
    /// The cached keys (<paramref name="keys"/> true) or values of the first <paramref name="positions"/> slots as float32,
    /// [rows, at least <paramref name="positions"/>, headDim]: what attention over a prefix of the cache reads (an image
    /// prefill step, whose key ranges end at the step's last position), without a float32 copy of every slot. A format
    /// with nothing better returns <see cref="Expand"/> (every slot). Only read, never changed or disposed (it may be the
    /// cache's own tensor).
    /// </summary>
    /// <param name="cache">The cache.</param>
    /// <param name="keys">Keys (true) or values.</param>
    /// <param name="positions">How many slots from the first are read (clamped to [1, capacity]).</param>
    Tensor ExpandPrefix(KeyValueCache cache, bool keys, int positions);

    /// <summary>
    /// Attention of q [rows, queries, headDim] over the cached positions up to each query's own → [rows, queries, headDim].
    /// A decoder's query heads sharing a key/value head are stacked along the queries (queries = group ·
    /// <paramref name="steps"/>; the mask rows repeat).
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values.</param>
    /// <param name="context">The decoding state (position, mask).</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores (1 / √headDim).</param>
    /// <param name="decoderKernels">
    /// True from decoder models (<c>DecoderSpec</c>), whose built-in formats use the decoding and tiled attention
    /// kernels; false from the multi-head attention layer. A format of one's own may ignore it.
    /// </param>
    Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels);

    /// <summary>
    /// Refuses a <paramref name="device"/> the format cannot store or attend on, naming what is missing: called once when a
    /// context or a cache is made there, before any memory is taken. The default accepts every device.
    /// </summary>
    /// <exception cref="NotSupportedException">The format cannot be used on the device.</exception>
    void EnsureSupported(Device device)
    {
    }
}

/// <summary>
/// A key/value cache format whose rows each have a scale: the cache then holds <see cref="KeyValueCache.KeyScales"/> and
/// <see cref="KeyValueCache.ValueScales"/>, [rows, capacity], which the format's <see cref="IKeyValueLayout.Write"/> fills
/// and its reads use. The built-in int8 format is one.
/// </summary>
public interface IScaledLayout : IKeyValueLayout;

/// <summary>
/// A key/value cache format whose <see cref="IKeyValueLayout.Write"/> and <see cref="IKeyValueLayout.Attend"/> only queue
/// work on the device (no reads back to the host, no uploads), so a decoding step can be recorded once as a CUDA graph
/// and replayed. A format that is not runs every step as it is. The built-in formats are recordable.
/// </summary>
public interface IRecordableLayout : IKeyValueLayout, IRecordable
{
    /// <summary>
    /// Whether that holds on <paramref name="device"/>: false where the device runs one of the format's operations on the
    /// host, so steps there are run as they are. The default is true.
    /// </summary>
    bool RecordsOn(Device device) => true;
}

/// <summary>
/// A key/value cache format for decoder layers with a sliding window or soft-capped scores: a sliding window's cache may
/// hold only its window (<see cref="DecodingContext.SlidingWindowSteps"/>), since the format writes and attends from the
/// cache's own position and mask (<see cref="DecodingContext.PositionOf"/>, <see cref="DecodingContext.MaskOf"/>), which
/// differ from the context's once the window's positions have moved to its front; and it attends with its own kernels
/// (<see cref="AttendVariant"/>). A format that is not keeps every cache at the context's capacity and attends through
/// basic operations over every cached slot. The built-in formats are.
/// </summary>
public interface ISlidingWindowLayout : IKeyValueLayout
{
    /// <summary>
    /// <see cref="IKeyValueLayout.Attend"/> for a decoder layer with a sliding window or soft-capped scores
    /// (<paramref name="variant"/>), through the format's own kernels, which start each query at its window and cap the
    /// scores; null when the format has none for this head size (the layer then attends through basic operations over
    /// every cached slot).
    /// </summary>
    Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant);
}

/// <summary>
/// A key/value cache format the fused projection kernel (norms, rotary positions, head layout) may write keys and values
/// straight into. The built-in float32 and bfloat16 formats are.
/// </summary>
public interface IFusedWriteLayout : IKeyValueLayout
{
    /// <summary>Whether values are stored as bfloat16 pairs (two per element), which the kernel then writes.</summary>
    bool HalfWords { get; }
}

/// <summary>
/// A base for a key/value cache format of one's own (<see cref="IKeyValueLayout"/>): it implements
/// <see cref="RowWidth(int)"/>, <see cref="Write"/> and <see cref="Expand"/>, and attends through the default
/// <see cref="Attend"/> (keys and values expanded to float32, then masked products), which runs on every backend. The
/// built-in formats (<see cref="KeyValueFormat"/>) use their own kernels. Register a format by its name with
/// <see cref="KeyValueLayouts.Register"/>; what it can do beyond the base is the interface of that capability
/// (<see cref="IScaledLayout"/> when its rows have scales, <see cref="IRecordableLayout"/> when it only queues device work).
/// </summary>
/// <example>
/// <code>
/// KeyValueLayouts.Register(new MyLayout());                                 // its Name: "my-format"
/// using var context = new DecodingContext(device, batch: 1, capacity: 512, KeyValueLayouts.Get("my-format"));
/// var generator = new TextGenerator(model, tokenizer, 512) { CacheLayout = KeyValueLayouts.Get("my-format") };
/// </code>
/// </example>
public abstract class KeyValueLayout : IKeyValueLayout
{
    /// <summary>The format's name (the built-ins: "float32", "int8", "bfloat16").</summary>
    public abstract string Name { get; }

    /// <summary>One line for listings: the name unless the format says more.</summary>
    public virtual string Summary => Name;

    /// <inheritdoc />
    public abstract int RowWidth(int headDim);

    /// <summary>
    /// Writes keys and values [rows, steps, headDim] (float32) into <paramref name="cache"/> at the position held in the
    /// one-element device tensor <paramref name="position"/> (the positions already decoded).
    /// </summary>
    public abstract void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position);

    /// <summary>
    /// The cached keys (<paramref name="keys"/> true) or values as float32, [rows, capacity, headDim]. Slots not written yet
    /// may hold anything: attention masks them out. The result may be the cache's own tensor (the float32 format), so it is
    /// only read, never changed or disposed.
    /// </summary>
    public abstract Tensor Expand(KeyValueCache cache, bool keys);

    /// <summary>
    /// The cached keys (<paramref name="keys"/> true) or values of the first <paramref name="positions"/> slots as float32,
    /// [rows, at least <paramref name="positions"/>, headDim]: what attention over a prefix of the cache reads (an image
    /// prefill step, whose key ranges end at the step's last position), without a float32 copy of every slot. The
    /// default is <see cref="Expand"/> (every slot); the built-in float32 cache is read in place, bfloat16 and int8 caches
    /// expand only those slots. Only read, never changed or disposed (it may be the cache's own tensor).
    /// </summary>
    /// <param name="cache">The cache.</param>
    /// <param name="keys">Keys (true) or values.</param>
    /// <param name="positions">How many slots from the first are read (clamped to [1, capacity]).</param>
    public virtual Tensor ExpandPrefix(KeyValueCache cache, bool keys, int positions) => Expand(cache, keys);

    /// <summary>
    /// Attention of q [rows, queries, headDim] over the cached positions up to each query's own → [rows, queries, headDim].
    /// The default expands keys and values (<see cref="Expand"/>) and computes
    /// softmax(scale · q·Kᵀ + mask)·V with the context's causal mask (<see cref="DecodingContext.Mask"/>), from basic
    /// operations every backend has. A decoder's query heads sharing a key/value head are stacked along the queries
    /// (queries = group · <paramref name="steps"/>; the mask rows repeat).
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values.</param>
    /// <param name="context">The decoding state (position, mask).</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores (1 / √headDim).</param>
    /// <param name="decoderKernels">
    /// True from decoder models (<c>DecoderSpec</c>), whose built-in formats use the decoding and tiled attention
    /// kernels; false from the multi-head attention layer. A format of one's own may ignore it.
    /// </param>
    public virtual Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels)
    {
        var keys = Expand(cache, keys: true);
        var values = Expand(cache, keys: false);
        var weights = q.MatMul(keys, transposeB: true).ScaleMaskSoftmax(scale, context.MaskOf(cache));
        return weights.MatMul(values);
    }

    /// <summary>
    /// Copies <paramref name="rows"/> [n, steps, width] (four-byte elements: floats, or values packed into them) into
    /// <paramref name="target"/> [n, capacity, width] at the position held in the one-element device tensor
    /// <paramref name="position"/>, on the device (recordable): what a format of one's own writes its rows with in
    /// <see cref="Write"/>. Per-row scales [n, steps] go into [n, capacity] reshaped with a width of 1.
    /// </summary>
    protected static void WriteRows(Tensor rows, Tensor target, Tensor position)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(position);
        if (rows.Rank != 3 || target.Rank != 3 || rows.Shape[0] != target.Shape[0] || rows.Shape[2] != target.Shape[2]
            || rows.Shape[1] > target.Shape[1] || rows.Device != target.Device)
        {
            throw new ArgumentException($"Rows [n, steps, width] go into a target [n, capacity, width] on the same device (got {Tensor.FormatShape(rows.Shape)} on {rows.Device}, {Tensor.FormatShape(target.Shape)} on {target.Device}).");
        }

        Tensor.WriteKeyValues(rows, target, position);
    }

    /// <inheritdoc />
    public override string ToString() => Name;
}

/// <summary>
/// The contract of a key/value cache format that decodes rows of different lengths together (prompts of several lengths
/// padded on the left, <see cref="DecodingContext.RowStarts"/>): a layout implements it to take part in batched
/// generation of such rows (<see cref="KeyValueCache.RowStartsLayout"/> holds it); a layout that does not is replaced by
/// float32 for those batches. The rows' keys and values reach the cache through the layout's own
/// <see cref="IKeyValueLayout.Write"/>; this contract reads them back. The built-in float32 and bfloat16 formats
/// implement it (through <c>Backend.AttentionRows</c> and <c>Backend.AttentionRowsBFloat16</c>).
/// </summary>
public interface IRowStartsLayout : IKeyValueLayout
{
    /// <summary>
    /// Attention of q [rows·kvHeads, group·steps, headDim] for rows of different lengths decoded together: query i of
    /// cache row h sees the cached positions from its row's start, <paramref name="starts"/>[(h / <paramref name="headsPerRow"/>)·steps + i % steps],
    /// to its own, <paramref name="position"/>[0] + i % steps (a row with none, padding, gets zeros). Null when the device
    /// has no such pass for this head size or variant.
    /// </summary>
    /// <param name="q">The queries.</param>
    /// <param name="cache">The cache, already holding this step's keys and values (<see cref="IKeyValueLayout.Write"/>).</param>
    /// <param name="position">The one-element device tensor of the positions already decoded.</param>
    /// <param name="steps">New positions in this step.</param>
    /// <param name="scale">The scale of the scores (1 / √headDim).</param>
    /// <param name="starts">Each new token's row start, [rows · steps] (<see cref="DecodingContext.TokenStarts"/>).</param>
    /// <param name="headsPerRow">Cache rows per sequence (the key/value heads).</param>
    /// <param name="variant">A sliding window or soft-capped scores.</param>
    Tensor? AttendRows(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, Tensor starts, int headsPerRow, AttentionVariant variant);

    /// <summary>
    /// The same attention, given the decoding <paramref name="context"/> rather than its position: what the attention
    /// layers call. A format that reads only the filled positions finds their number here
    /// (<see cref="DecodingContext.LengthOf"/>); the default passes the cache's position on.
    /// </summary>
    Tensor? AttendRows(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, Tensor starts, int headsPerRow, AttentionVariant variant)
    {
        ArgumentNullException.ThrowIfNull(context);
        return AttendRows(q, cache, context.PositionOf(cache), steps, scale, starts, headsPerRow, variant);
    }
}

/// <summary>Which key/value cache format a run uses and how it was chosen (<see cref="KeyValueLayouts.Choose"/>).</summary>
/// <param name="Layout">The format.</param>
/// <param name="Picked">Whether "auto" picked it (from the run's element type), else the user selected it.</param>
/// <param name="Source">Where the user's choice came from ("--kv", "IDRAK_KV_CACHE_TYPE"), else null.</param>
/// <param name="How">"picked by auto: the run computes in bfloat16", or "selected by the user (--kv)".</param>
public sealed record KeyValueLayoutChoice(IKeyValueLayout Layout, bool Picked, string? Source, string How)
{
    /// <summary>"kv cache: bfloat16 (picked by auto: the run computes in bfloat16)".</summary>
    public override string ToString() => $"kv cache: {Layout.Name} ({How})";
}

/// <summary>
/// The key/value cache formats by name: "float32", "int8" and "bfloat16" (the built-in <see cref="KeyValueFormat"/>s) are
/// registered; add formats of one's own with <see cref="Register"/>, so options and tools can choose them by name. Every
/// other registered element type (<see cref="ElementTypes"/>) that can be read and written is a format too, by its own
/// name, with nothing to register here (<see cref="For(ElementType)"/>): float16, fp8, int4 with a scale per block, or a type
/// an app defines. A run's format is chosen by <see cref="Choose"/>: the user's (<c>--kv</c>, IDRAK_KV_CACHE_TYPE), else the
/// run's compute type.
/// </summary>
public static class KeyValueLayouts
{
    // The built-ins, indexed by their format.
    private static readonly IKeyValueLayout[] BuiltIn = [new Float32Layout(), new Int8Layout(), new BFloat16Layout()];

    private static readonly KindTable<IKeyValueLayout> Registry = Layouts();

    private static KindTable<IKeyValueLayout> Layouts()
    {
        var table = new KindTable<IKeyValueLayout>(nameof(KeyValueLayouts), "Key/value cache format", "add it with KeyValueLayouts.Register",
            comparer: StringComparer.OrdinalIgnoreCase, unguarded: "a layout holds a cache's rows through a whole sequence, so it cannot change half-way");
        foreach (var layout in BuiltIn)
        {
            table.RegisterDefault(layout);
        }

        return table;
    }

    /// <summary>The built-in layout storing <paramref name="format"/>.</summary>
    public static IKeyValueLayout For(KeyValueFormat format) =>
        format is >= KeyValueFormat.Float32 and <= KeyValueFormat.BFloat16 ? BuiltIn[(int)format]
            : throw new ArgumentException($"{format} is not a built-in format; pass the layout itself (or its name to KeyValueLayouts.Get).", nameof(format));

    // One layout a type (and a pair), so formats compare by reference; by type, not name, since an app may register another over a name.
    private static readonly ConditionalWeakTable<ElementType, ElementLayout> ByType = [];
    private static readonly ConditionalWeakTable<ElementType, ConditionalWeakTable<ElementType, ElementLayout>> ByPair = [];

    /// <summary>
    /// The bytes of float32 scratch an attention step may widen cached rows to at once, where a stored format has no pass of
    /// its own for them (rows of different lengths, keys and values of two types): it goes a few sequences at a time, never
    /// less than one. Null (the default, unless IDRAK_KV_SCRATCH_MB says) takes a sixteenth of the memory the device reports
    /// free at the step (<see cref="Devices.Backend.AvailableMemory"/>), or every row at once where it reports none.
    /// </summary>
    public static long? ScratchBytes { get; set; } =
        long.TryParse(Environment.GetEnvironmentVariable("IDRAK_KV_SCRATCH_MB"), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out long megabytes)
            && megabytes > 0 ? megabytes << 20 : null;

    internal static long ScratchFor(Device device) => ScratchBytes ?? (device.Backend.AvailableMemory() is { } free ? free / 16 : long.MaxValue);

    /// <summary>
    /// The format storing keys as <paramref name="keys"/> and values as <paramref name="values"/> ("fp8/int4_x32" by name),
    /// each as <see cref="For(ElementType)"/> takes it: attention is more sensitive to the keys' rounding than the values', or
    /// the other way round for some models. One type for both is that type's own format.
    /// </summary>
    /// <exception cref="NotSupportedException">A type cannot be read or written: the message names it and the missing part.</exception>
    public static IKeyValueLayout For(ElementType keys, ElementType values)
    {
        ArgumentNullException.ThrowIfNull(keys);
        ArgumentNullException.ThrowIfNull(values);
        return ReferenceEquals(keys, values) ? For(keys)
            : ByPair.GetValue(ElementLayout.Stored(keys), static _ => []).GetValue(ElementLayout.Stored(values), v => ElementLayout.Of(keys, v));
    }

    /// <summary>
    /// The format storing keys and values as <paramref name="type"/>, any registered element type or one an app holds: the
    /// format registered under its name where there is one (the built-in float32, int8 and bfloat16), else one made from
    /// the type's own encoder and decoder (a plain integer type with a scale per block: <see cref="ScaledTypes"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">The type cannot be read or written: the message names it and the missing part.</exception>
    public static IKeyValueLayout For(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        return Registered(type) ?? ByType.GetValue(ElementLayout.Stored(type), static t => ElementLayout.Of(t));
    }

    // The format registered for `type`: the library's formats store the library's types in those types' own bytes, so a type an
    // app registered under one of their names, or one a method chosen by name writes, takes the app's own format of that name, or
    // one made from the type.
    private static IKeyValueLayout? Registered(ElementType type) =>
        Registry.Find(type.Name) is { } layout
        && (Registry.Origin(type.Name) != Overrides.Library || (ElementTypes.Default(type.Name) is not { } known || ReferenceEquals(known, type)) && !type.WritingChosen) ? layout : null;

    /// <summary>
    /// The format <paramref name="name"/> (any case) names: a registered format, else an element type's
    /// (<see cref="For(ElementType)"/>; short names too: bf16, f16, fp8), or two element types' "keys/values"
    /// (<see cref="For(ElementType, ElementType)"/>). Null when it names none.
    /// </summary>
    /// <exception cref="NotSupportedException">It names a type that cannot be read or written (the message says what it lacks).</exception>
    public static IKeyValueLayout? Find(ReadOnlySpan<char> name)
    {
        name = name.Trim();
        var named = Registry.Find(name);
        return named is not null && Registry.Origin(name.ToString()) != Overrides.Library ? named     // an app's own of that very name
            : ElementTypes.Find(name) is { } type ? For(type)
            : named is null && name.IndexOf('/') is > 0 and var slash && ElementTypes.Find(name[..slash]) is { } keys && ElementTypes.Find(name[(slash + 1)..]) is { } values
                ? For(keys, values)
            : named;
    }

    /// <summary>What a name that is no format is told: the registered formats, and that any element type's name is one.</summary>
    internal static string Accepted => $"{string.Join(", ", Registry.Names)}, any registered element type that can be read and written ({nameof(ElementTypes)}: float16, fp8, int4, an app's own), or keys and values of two (fp8/int4)";

    /// <summary>The built-in format <paramref name="layout"/> stores, or <see cref="KeyValueFormat.Custom"/> for a format of one's own.</summary>
    public static KeyValueFormat FormatOf(IKeyValueLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        int index = Array.IndexOf(BuiltIn, layout);
        return index < 0 ? KeyValueFormat.Custom : (KeyValueFormat)index;
    }

    /// <summary>
    /// Registers <paramref name="layout"/> under its <see cref="IKind.Name"/> (names ignore case); under a built-in name it
    /// overrides the library's layout until <see cref="Unregister"/>. A cache keeps the layout it was made with through
    /// its sequence, so a layout does not fall back to the library's when it fails. Choosing a built-in
    /// <see cref="KeyValueFormat"/> always uses the built-in layout, whatever is registered under its name.
    /// </summary>
    /// <param name="layout">How the format stores and attends.</param>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IKeyValueLayout layout) => Registry.Register(layout, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's format <paramref name="name"/> (a built-in name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered format names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Names;

    /// <summary>The format <paramref name="name"/> (any case) names: a registered one, or an element type's (<see cref="Find"/>).</summary>
    /// <exception cref="NotRegisteredException">Neither a format nor an element type of the name is registered.</exception>
    /// <exception cref="NotSupportedException">It names a type that cannot be read or written (the message says what it lacks).</exception>
    public static IKeyValueLayout Get(ReadOnlySpan<char> name) => Find(name)
        ?? throw new NotRegisteredException(nameof(KeyValueLayouts), name.ToString(), Registry.Names,
            $"No key/value cache format '{name}' is registered ({Accepted}); add it with KeyValueLayouts.Register.");

    /// <summary>The library's layout <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IKeyValueLayout? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the layout <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>The variable naming a run's key/value cache type: "IDRAK_KV_CACHE_TYPE".</summary>
    public const string EnvironmentVariable = "IDRAK_KV_CACHE_TYPE";

    /// <summary>The cache type that keeps the run's compute type (the default): the format named as that element type, where one is registered.</summary>
    public const string Auto = "auto";

    /// <summary>
    /// The key/value cache format of a run computing in <paramref name="computeType"/>:
    /// <paramref name="asked"/> (a run's option, named <paramref name="source"/>) when given, else
    /// <see cref="EnvironmentVariable"/>, else <see cref="Auto"/>, which keeps the compute type (the format registered under
    /// its name: bfloat16 for a bfloat16 run, float32 for a float32 one; float32 where none is). A name is a registered
    /// format's or any element type's (<see cref="Find"/>; short names too: bf16, f32).
    /// </summary>
    /// <exception cref="NotRegisteredException">No format or type of the name is registered (the message names the source and the registered ones).</exception>
    /// <exception cref="NotSupportedException">It names a type that cannot be read or written (the message says what it lacks).</exception>
    public static KeyValueLayoutChoice Choose(string? asked, ElementType computeType, string source = "--kv")
    {
        ArgumentNullException.ThrowIfNull(computeType);
        string? value = asked, from = source;
        if (string.IsNullOrWhiteSpace(value))
        {
            value = Environment.GetEnvironmentVariable(EnvironmentVariable);
            from = EnvironmentVariable;
        }

        if (string.IsNullOrWhiteSpace(value) || value.Trim().Equals(Auto, StringComparison.OrdinalIgnoreCase))
        {
            return Registry.Find(computeType.Name) is not null
                ? new KeyValueLayoutChoice(For(ElementTypes.Registered(computeType)), Picked: true, Source: null, $"picked by auto: the run computes in {computeType.Name}")
                : new KeyValueLayoutChoice(BuiltIn[(int)KeyValueFormat.Float32], Picked: true, Source: null,
                    $"picked by auto: the run computes in {computeType.Name}, which has no cache format registered");
        }

        var name = value.AsSpan().Trim();
        IKeyValueLayout? layout;
        try
        {
            layout = Find(name);
        }
        catch (NotSupportedException e)
        {
            throw new NotSupportedException($"{from} '{value}': {e.Message}", e);
        }

        if (layout is null)
        {
            throw new NotRegisteredException(nameof(KeyValueLayouts), name.ToString(), Registry.Names,
                $"{from} '{value}': no key/value cache format of that name is registered ({Auto}, {Accepted}); add it with KeyValueLayouts.Register.");
        }

        return new KeyValueLayoutChoice(layout, Picked: false, Source: from, $"selected by the user ({from})");
    }

    private sealed class Float32Layout : KeyValueLayout, IRowStartsLayout, IRecordableLayout, ISlidingWindowLayout, IFusedWriteLayout
    {
        public override string Name => "float32";

        public override string Summary => "32-bit floats (exact)";

        public override int RowWidth(int headDim) => headDim;

        public bool HalfWords => false;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Tensor.WriteKeyValues(keys, cache.Keys, position);
            Tensor.WriteKeyValues(values, cache.Values, position);
        }

        public override Tensor Expand(KeyValueCache cache, bool keys) => keys ? cache.Keys : cache.Values;

        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels)
        {
            if (decoderKernels && Kernels(q, cache, context, steps, scale, default) is { } attended)
            {
                return attended;
            }

            // Every slot of the cache, the unwritten ones masked out.
            var weights = q.MatMul(cache.Keys, transposeB: true).ScaleMaskSoftmax(scale, context.MaskOf(cache));
            return weights.MatMul(cache.Values);
        }

        public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
            Kernels(q, cache, context, steps, scale, variant);

        public Tensor? AttendRows(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, Tensor starts, int headsPerRow,
            AttentionVariant variant) =>
            Tensor.AttentionRows(q, cache.Keys, cache.Values, position, steps, scale, starts, headsPerRow, variant);

        private static Tensor? Kernels(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant)
        {
            var capabilities = q.Backend.Capabilities;
            if (steps >= 8 && cache.HeadDim <= capabilities.TiledAttentionHeadDim)
            {
                return Tensor.AttentionTiled(q, cache.Keys, cache.Values, context.PositionOf(cache), steps, scale, variant);   // a prompt: tiled
            }

            return cache.HeadDim <= capabilities.DecodeAttentionHeadDim
                ? Tensor.AttentionDecode(q, cache, context.PositionOf(cache), steps, scale, variant)                        // only the filled positions
                : null;
        }
    }

    private sealed class Int8Layout : KeyValueLayout, IScaledLayout, IRecordableLayout, ISlidingWindowLayout
    {
        public override string Name => "int8";

        public override string Summary => "one signed byte per value and a float scale per cached row";

        public override int RowWidth(int headDim) => (headDim + 3) / 4;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Tensor.WriteKeyValuesInt8(keys, cache.Keys, cache.KeyScales!, position);
            Tensor.WriteKeyValuesInt8(values, cache.Values, cache.ValueScales!, position);
        }

        // The bytes as floats (each row's bytes are a weight row with unit column scales), times each row's scale.
        public override Tensor Expand(KeyValueCache cache, bool keys) =>
            Expanded(keys ? cache.Keys : cache.Values, keys ? cache.KeyScales! : cache.ValueScales!, cache.HeadDim);

        // Only the first slots: the packed rows and their scales narrowed first (a copy of the prefix's bytes).
        public override Tensor ExpandPrefix(KeyValueCache cache, bool keys, int positions)
        {
            var packed = keys ? cache.Keys : cache.Values;
            positions = Math.Clamp(positions, 1, packed.Shape[1]);
            if (positions == packed.Shape[1])
            {
                return Expand(cache, keys);
            }

            using var prefix = packed.Narrow(1, 0, positions);
            using var scales = (keys ? cache.KeyScales! : cache.ValueScales!).Narrow(1, 0, positions);
            return Expanded(prefix, scales, cache.HeadDim);
        }

        private static Tensor Expanded(Tensor packed, Tensor scales, int dim)
        {
            int rows = packed.Shape[0], capacity = packed.Shape[1];
            using var ones = Tensor.Ones([dim], packed.Device);
            using var bytes = Tensor.Empty([rows, capacity, dim], packed.Device);
            using var wide = Tensor.Empty([rows, capacity, dim], packed.Device, zeroed: true);
            packed.Backend.Int8Dequantize(packed.Storage, ones.Storage, bytes.Storage, rows * capacity, dim);
            packed.Backend.BroadcastAxis(scales.Storage, wide.Storage, rows * capacity, dim, 1, 1f);   // each row's scale along it
            return bytes * wide;
        }

        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels)
        {
            if (cache.HeadDim <= q.Backend.Capabilities.DecodeAttentionHeadDim)
            {
                return Tensor.AttentionInt8(q, cache, context.PositionOf(cache), steps, scale, tiled: steps >= 8);   // only the filled positions
            }

            var weights = Tensor.AttentionScoresInt8(q, cache).ScaleMaskSoftmax(scale, context.MaskOf(cache));
            return Tensor.AttentionContextInt8(weights, cache);
        }

        public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
            cache.HeadDim <= q.Backend.Capabilities.DecodeAttentionHeadDim
                ? Tensor.AttentionInt8(q, cache, context.PositionOf(cache), steps, scale, tiled: steps >= 8, variant)
                : null;
    }

    private sealed class BFloat16Layout : KeyValueLayout, IRowStartsLayout, IRecordableLayout, ISlidingWindowLayout, IFusedWriteLayout
    {
        public override string Name => "bfloat16";

        public override string Summary => "bfloat16 values, half the memory of float32";

        public override int RowWidth(int headDim) => (headDim + 1) / 2;

        public bool HalfWords => true;

        public override void Write(Tensor keys, Tensor values, KeyValueCache cache, Tensor position)
        {
            Tensor.WriteKeyValuesBFloat16(keys, cache.Keys, position, cache.HeadDim);
            Tensor.WriteKeyValuesBFloat16(values, cache.Values, position, cache.HeadDim);
        }

        // Each cached row is a row of bfloat16 pairs, as packed weights hold them.
        public override Tensor Expand(KeyValueCache cache, bool keys)
        {
            var packed = keys ? cache.Keys : cache.Values;
            int rows = packed.Shape[0], capacity = packed.Shape[1];
            var y = Tensor.Empty([rows, capacity, cache.HeadDim], packed.Device);
            packed.Backend.BFloat16Dequantize(packed.Storage, y.Storage, rows * capacity, cache.HeadDim);
            return y;
        }

        // Only the first slots: the packed words of the prefix copied out, then expanded.
        public override Tensor ExpandPrefix(KeyValueCache cache, bool keys, int positions)
        {
            var packed = keys ? cache.Keys : cache.Values;
            int rows = packed.Shape[0];
            positions = Math.Clamp(positions, 1, packed.Shape[1]);
            if (positions == packed.Shape[1])
            {
                return Expand(cache, keys);
            }

            using var prefix = packed.Narrow(1, 0, positions);
            var y = Tensor.Empty([rows, positions, cache.HeadDim], packed.Device);
            packed.Backend.BFloat16Dequantize(prefix.Storage, y.Storage, rows * positions, cache.HeadDim);
            return y;
        }

        // Decoder models read the halves directly. The multi-head attention layer gets the products over every slot: in one
        // pass over the halves where the device has one (no float32 copy of the cache per step), else over the expanded cache.
        public override Tensor Attend(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, bool decoderKernels) =>
            decoderKernels
                ? Tensor.AttentionBFloat16(q, cache, context.PositionOf(cache), steps, scale, tiled: steps >= 8)   // only the filled positions
                : Tensor.AttentionMaskedBFloat16(q, cache, context.MaskOf(cache), scale) ?? base.Attend(q, cache, context, steps, scale, decoderKernels);

        public Tensor? AttendVariant(Tensor q, KeyValueCache cache, DecodingContext context, int steps, float scale, AttentionVariant variant) =>
            Tensor.AttentionBFloat16(q, cache, context.PositionOf(cache), steps, scale, tiled: steps >= 8, variant);

        public Tensor? AttendRows(Tensor q, KeyValueCache cache, Tensor position, int steps, float scale, Tensor starts, int headsPerRow,
            AttentionVariant variant) =>
            Tensor.AttentionRowsBFloat16(q, cache, position, steps, scale, starts, headsPerRow, variant);
    }

}
