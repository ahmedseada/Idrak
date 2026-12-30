// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Plugins;
using Idrak.Layers.Abstractions;

namespace Idrak.Models.Abstractions;

/// <summary>
/// How to read one family of pretrained models: its configuration (a Hugging Face <c>config.json</c>) becomes a
/// <see cref="DecoderSpec"/>, and each of Idrak's weight names (see <see cref="DecoderSpec"/>) is found in the
/// checkpoint. Registered by architecture name in <see cref="PretrainedArchitectures"/>. What a family can do beyond that
/// is an interface of its own, tested once when a model is loaded or made: <see cref="INetworkBuildingArchitecture"/> (it
/// builds its own network instead of the spec's), <see cref="IConfigWritingArchitecture"/> (it writes a spec as
/// config.json, so models of the family can be made from a spec), <see cref="ICheckpointFittedArchitecture"/> (its
/// checkpoints come in several namings), <see cref="ISlicedArchitecture"/> (its checkpoints keep several weights in one tensor),
/// <see cref="IPartlyReadArchitecture"/> (its checkpoints hold parts it does not read) and <see cref="IPublishedLayoutArchitecture"/>
/// (other files keep its weights in another order). <see cref="PretrainedArchitecture"/> is a base with the default layout rule.
/// </summary>
public interface IPretrainedArchitecture
{
    /// <summary>
    /// The model described by a configuration; append anything approximated to <paramref name="notes"/>. For a family that
    /// builds its own network, the spec still gives the model's sizes (vocabulary, width, layers, heads, context length) to
    /// the tokenizer, generation and tools, and is not built.
    /// </summary>
    DecoderSpec Spec(JsonObject config, List<string> notes);

    /// <summary>The checkpoint's name for one of Idrak's weight names (null when the checkpoint does not store it).</summary>
    string? TensorName(string name);

    /// <summary>
    /// Whether the checkpoint stores this weight as [out, in] (the PyTorch Linear layout), so it is transposed to Idrak's
    /// [in, out] (<see cref="PretrainedArchitecture.TransposedProjection"/>: every projection, attention, feed-forward and
    /// head, for most families).
    /// </summary>
    bool Transposed(string name);
}

/// <summary>
/// A family that builds the network itself instead of building its spec (Idrak's <c>spec.Build(weights, options)</c>).
/// </summary>
public interface INetworkBuildingArchitecture : IPretrainedArchitecture
{
    /// <summary>
    /// The network's layers in order: together they take token ids [batch, time] and return logits [batch, time,
    /// vocabulary], and the last one is the output head (a linear layer, so the model can be fine-tuned); a network built
    /// from a spec (Idrak's <c>Sequential</c>) is taken as it is, other layers are put in one in this order. To work with
    /// the KV cache, the attention layers implement <see cref="ICachedModule"/>.
    /// </summary>
    IEnumerable<Module> Build(PretrainedBuildContext context);
}

/// <summary>A family that writes a spec as config.json in its own keys, for models made from a spec (<c>PretrainedModel.Create</c>).</summary>
public interface IConfigWritingArchitecture : IPretrainedArchitecture
{
    /// <summary>
    /// The config.json of <paramref name="spec"/> in this family's keys (the inverse of <see cref="IPretrainedArchitecture.Spec"/>):
    /// its spec must be <paramref name="spec"/> again.
    /// </summary>
    /// <exception cref="NotSupportedException">A spec the family's keys cannot say.</exception>
    JsonObject Config(DecoderSpec spec);
}

/// <summary>
/// A family whose checkpoints come in several namings (Gemma 3's vision-language model is saved three ways): loading asks
/// it for the architecture fitted to one checkpoint before reading the spec and the weights, and keeps the one it returns
/// (so adapters and exports use the checkpoint's naming).
/// </summary>
public interface ICheckpointFittedArchitecture : IPretrainedArchitecture
{
    /// <summary>The architecture fitted to a checkpoint holding the tensors <paramref name="names"/>.</summary>
    IPretrainedArchitecture ForCheckpoint(IReadOnlySet<string> names);
}

/// <summary>
/// A family whose checkpoints keep several of the model's weights in one tensor (a layer's experts stacked, two projections stored
/// as one): it says which rows of which tensor each weight is, and <see cref="IPretrainedArchitecture.TensorName"/> names the
/// weights by the names the slices give them. The library reads each from its rows alone, in whatever type the file stores the
/// tensor in (<see cref="SlicedTensorStore"/>).
/// </summary>
public interface ISlicedArchitecture : IPretrainedArchitecture
{
    /// <summary>
    /// The weights of <paramref name="spec"/> that <paramref name="checkpoint"/> (its tensors by their stored names) keeps inside
    /// larger tensors; none for a checkpoint that stores each on its own.
    /// </summary>
    /// <exception cref="InvalidDataException">A tensor's shape disagrees with the spec.</exception>
    IEnumerable<TensorSlice> Slices(DecoderSpec spec, ITensorStore checkpoint);
}

/// <summary>
/// A family that reads its checkpoints' decoder and leaves other parts of them unread: a load says so in the model's notes, with
/// the number of tensors, instead of refusing the checkpoint or listing them as unknown.
/// </summary>
public interface IPartlyReadArchitecture : IPretrainedArchitecture
{
    /// <summary>The parts left unread.</summary>
    IReadOnlyList<UnreadPart> Unread { get; }
}

/// <summary>A part of a family's checkpoints that a load leaves unread (<see cref="IPartlyReadArchitecture"/>).</summary>
/// <param name="Summary">What it is, for the model's notes ("the vision tower").</param>
/// <param name="Prefix">What the names of its tensors start with.</param>
/// <param name="Vision">
/// Whether it is the checkpoint's vision part: a checkpoint with one then loads as its text model when no vision family is
/// registered under its name (<see cref="VisionFamilies"/>); one that is registered reads it.
/// </param>
public sealed record UnreadPart(string Summary, string Prefix, bool Vision = false);

/// <summary>
/// A base for a family (<see cref="IPretrainedArchitecture"/>): it reads its spec and names its tensors; every projection
/// is transposed unless it says otherwise.
/// </summary>
public abstract class PretrainedArchitecture : IPretrainedArchitecture
{
    /// <inheritdoc />
    public abstract DecoderSpec Spec(JsonObject config, List<string> notes);

    /// <inheritdoc />
    public abstract string? TensorName(string name);

    /// <inheritdoc />
    public virtual bool Transposed(string name) => TransposedProjection(name);

    /// <summary>
    /// The usual layout rule: every projection (attention, feed-forward, head) is stored as [out, in], the PyTorch Linear
    /// layout, and transposed to Idrak's [in, out].
    /// </summary>
    public static bool TransposedProjection(string name) =>
        name.Contains(".attn.", StringComparison.Ordinal) && !name.Contains("_norm", StringComparison.Ordinal) && name.EndsWith(".weight", StringComparison.Ordinal)
        || name.Contains(".mlp.", StringComparison.Ordinal) && name.EndsWith(".weight", StringComparison.Ordinal)
        || name == "head.weight";
}

/// <summary>What <see cref="INetworkBuildingArchitecture.Build"/> receives.</summary>
/// <param name="Config">The model's config.json.</param>
/// <param name="Spec">The spec <see cref="IPretrainedArchitecture.Spec"/> read from it.</param>
/// <param name="Weights">
/// The checkpoint's tensors by Idrak's names, through <see cref="IPretrainedArchitecture.TensorName"/> and
/// <see cref="IPretrainedArchitecture.Transposed"/> (with a merged adapter's updates added), as building a spec reads them.
/// </param>
/// <param name="Checkpoint">The checkpoint's tensors by their stored names, as stored.</param>
/// <param name="Options">Device, packed weight format and context length chosen by the caller.</param>
/// <param name="Notes">Append anything approximated (shown in the loaded model's notes).</param>
public sealed record PretrainedBuildContext(JsonObject Config, DecoderSpec Spec, IWeightSource Weights, ITensorStore Checkpoint,
    DecoderBuildOptions Options, List<string> Notes);

/// <summary>
/// The model families pretrained models are loaded as, by the architecture name in <c>config.json</c>
/// ("architectures": [...]). The library registers none: the families are plug-ins (Idrak.Text.Plugins,
/// Idrak.Vision.Plugins), and a vision-language model's vision part is a <see cref="VisionFamilies"/> registration. Add
/// others with <see cref="Register"/> (its <c>PretrainedFamilies.CommonArchitecture</c> makes one for families that share
/// the common configuration keys and checkpoint names). An architecture nobody registered is refused, naming the plug-in
/// package that declares it (<see cref="IdrakPluginNamesAttribute"/>, through <see cref="PluginPackageCatalogs"/>) when the
/// program has one.
/// </summary>
public static class PretrainedArchitectures
{
    // The registry holds families by the architecture names checkpoints give (one family may be registered under several),
    // so it is a table of names, not of kinds named by themselves.
    private static readonly SlotTable<string, IPretrainedArchitecture> Registry = new(nameof(PretrainedArchitectures), comparer: StringComparer.Ordinal,
        unguarded: "a family's parts (spec, tensor names, build) must agree with one another, so the app's and the library's cannot be mixed");

    /// <summary>Registers how to read the architecture <paramref name="name"/>, until <see cref="Unregister"/>.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(string name, IPretrainedArchitecture architecture)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(architecture);
        Registry.Register(name, architecture, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the architecture <paramref name="name"/> an app or plug-in registered; false when none did.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered architecture names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The architecture registered as <paramref name="name"/>, or null.</summary>
    public static IPretrainedArchitecture? Find(string name) => Registry.Find(name);

    /// <summary>The architecture registered as <paramref name="name"/>.</summary>
    public static IPretrainedArchitecture Get(ReadOnlySpan<char> name) => Registry.Find(name) ?? throw NotRegistered(name.ToString());

    // The refusal names the plug-in package that declares the family asked for (PluginPackageCatalogs: the packages the
    // program has), or no package when none does: never one package's families for another's.
    private static NotRegisteredException NotRegistered(string name)
    {
        string registered = string.Join(", ", Registry.Keys);
        string message = PluginPackageCatalogs.PackageOf(nameof(PretrainedArchitectures), name) is { } package
            ? $"No architecture '{name}' is registered ({registered}); {package} declares it: call that package's RegisterAll() (or register its family alone), or add it with PretrainedArchitectures.Register."
            : $"No architecture '{name}' is registered ({registered}); add it with PretrainedArchitectures.Register, or reference the plug-in package that holds the family and call its RegisterAll() (no plug-in package this program has declares '{name}').";
        return new NotRegisteredException(nameof(PretrainedArchitectures), name, Registry.Keys, message);
    }

    /// <summary>The library's architecture <paramref name="name"/>, whatever an app registered over it (for an app's family to build on); null when the library has none.</summary>
    public static IPretrainedArchitecture? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the architecture <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);
}

/// <summary>Settings for building a <see cref="DecoderSpec"/> into a network (Idrak's <c>DecoderBuilder.Build</c>).</summary>
public sealed record DecoderBuildOptions
{
    /// <summary>Where the layers are created (the default device when null).</summary>
    public Device? Device { get; init; }

    /// <summary>
    /// How many decoder layers, the first ones, are made on <see cref="Device"/> (a weight placement's split,
    /// <see cref="WeightPlacements"/>): the others are made on <see cref="HostDevice"/> and computed there, their input
    /// moved there and the last one's output moved back for the final norm and head (only activations cross). Null (the
    /// default): every layer on <see cref="Device"/>.
    /// </summary>
    public int? DeviceLayers { get; init; }

    /// <summary>Where the layers past <see cref="DeviceLayers"/> are made and computed: the CPU when null.</summary>
    public Device? HostDevice { get; init; }

    /// <summary>
    /// Build each decoder layer on its first use: until then it holds no memory and its weights are not read,
    /// so the build's time does not grow with the layers. Needs weights to read from, which must stay readable until every
    /// layer is built. False (the default): every layer built now.
    /// </summary>
    public bool LazyLayers { get; init; }

    /// <summary>
    /// Where a mixture-of-experts model's experts live (<see cref="ExpertPlacements"/>). With
    /// <see cref="ExpertPlan.Offload"/> and a device other than the host, each mixture-of-experts layer keeps at most
    /// <see cref="ExpertPlan.DeviceExperts"/> experts on the device and makes the others on <see cref="HostDevice"/>
    /// (Idrak's <c>MixtureOfExperts.Cache</c>). Null (the default): every expert where its layer is.
    /// </summary>
    public ExpertPlan? Experts { get; init; }

    /// <summary>
    /// Read each expert of a mixture-of-experts layer the first time the router picks it:
    /// until then it is a placeholder holding no memory, so experts never picked are never read. Needs weights
    /// to read from, which must stay readable while the model is used. False (the default): every expert read with its layer.
    /// </summary>
    public bool LazyExperts { get; init; }

    /// <summary>
    /// Keep float projections whose weights the source stores in a format of their own (a GGUF block format, F8 or I8 with
    /// scales) in that format (<see cref="IWeightSource.ReadStored"/>, frozen <c>StoredWeight</c>s whose
    /// products equal the float32 weights' bit for bit), where the device multiplies it; off, they are expanded to float32
    /// as before. Default: <see cref="WeightStorage.DefaultKeep"/> (IDRAK_KEEP_PACKED, on).
    /// </summary>
    public bool KeepPacked { get; init; } = WeightStorage.DefaultKeep;

    /// <summary>
    /// Whether a projection's weights are read in place from the checkpoint's file mapping
    /// (<see cref="WeightMappings"/>: <see cref="IWeightSource.ReadMapped"/>, frozen <c>StoredWeight</c>s whose products
    /// equal the float32 weights' bit for bit, with no second copy in memory) or copied into memory. Null (the default) takes
    /// <see cref="WeightMappings.DefaultName"/> (IDRAK_WEIGHT_MAPPING; map: a split's CPU layers and lazily built layers
    /// read in place on the CPU).
    /// </summary>
    public IWeightMapping? WeightMapping { get; init; }

    /// <summary>
    /// Where the tables a decoder's parts read by rows are held (<see cref="Abstractions.RowTables"/>): read from the checkpoint as they are
    /// asked for, or in host memory. Null (the default) takes <see cref="Abstractions.RowTables.DefaultName"/> (IDRAK_ROW_TABLES; auto: in
    /// memory when <see cref="Types"/> names a type for the table that its file does not store it in, else from the file).
    /// </summary>
    public IRowTableKind? RowTables { get; init; }

    // The placement the layers follow the memory with at step boundaries, with its request at load (PretrainedModel.Load
    // sets it when the placement may move layers), or null: they stay where they are built.
    internal (IWeightPlacement Placement, WeightPlacementRequest Request)? FollowMemory { get; init; }

    /// <summary>
    /// Store every Linear layer (attention, feed-forward and output head) as int8: each weight is quantized on the host as
    /// it is read, so a large model never exists as float32 on the device.
    /// </summary>
    public bool Int8 { get; init; }

    /// <summary>
    /// Store the projections as bfloat16 (half the float32 memory, values to about 3 significant digits; exact for
    /// checkpoints stored in bfloat16). <see cref="Int8"/> takes precedence.
    /// </summary>
    public bool BFloat16 { get; init; }

    /// <summary>
    /// Store the projections as 4-bit weights (see <see cref="Int4Weight"/>): about 5 bits per weight, quantized on the host
    /// as they are read. <see cref="Int8"/> takes precedence; this over <see cref="BFloat16"/>.
    /// </summary>
    public bool Int4 { get; init; }

    /// <summary>
    /// Store the projections in the packed format registered under this name (see <see cref="PackedWeightFormats.Names"/>:
    /// "int8", "int4", "bfloat16", or a format of your own added with <see cref="PackedWeightFormats.Register"/>) or in the
    /// element type of this name (<see cref="ElementTypes"/>: fp8, int2, one of your own; <see cref="PackedWeightFormats.Get"/>),
    /// packed on the host as they are read. Takes precedence over <see cref="Int8"/>, <see cref="Int4"/> and <see cref="BFloat16"/>.
    /// </summary>
    public string? PackedFormatName { get; init; }

    /// <summary>
    /// Store the output head in the packed format registered under this name ("bfloat16", "int8", "int4", or one's own), or
    /// the element type of this name, instead of the projections' format; null packs it as the projections. Only for builds
    /// whose projections are packed.
    /// A tied head packed as bfloat16 (or stored in an element type) is the model's only vocabulary table (the embedding reads its columns): with int8 or
    /// int4 projections that keeps the checkpoint's own next-token scores and lookups (exact for a bfloat16 checkpoint) in
    /// less memory than a packed head beside a separate bfloat16 table, at the cost of reading twice (int8) or about three
    /// times (int4) the head's bytes per generated token.
    /// </summary>
    public string? HeadFormatName { get; init; }

    /// <summary>
    /// What picks a type per layer and per role over the build's one format (<see cref="ITypePolicy"/>: rules such as
    /// "experts=int4_x32; embed=fp8; layers.0.*=float32", <see cref="TypeRules.Parse"/>, or an app's own): asked for every
    /// projection, the head and the token table before each is made. Null (the default) keeps the build's format throughout.
    /// Weights it names a type for are fixed (LoRA adapters train over them), the others as the build makes them. The
    /// router and the shared expert's gate stay float32.
    /// </summary>
    public ITypePolicy? Types { get; init; }

    /// <summary>
    /// Where a frozen build's separate token table lives (one beside a head of another format; a bfloat16 head is the
    /// table itself and stays with the head) on a device that can keep it in system memory: null takes
    /// <see cref="ComputeResources.LookupTables"/> (IDRAK_LOOKUP_TABLES; automatic by default).
    /// </summary>
    public LookupTablePlacement? LookupTables { get; init; }

    // The device a deferred build's layers go to once built (PretrainedOptions.Deferred; Device is then the deferred one), or
    // null: what a type policy is told and what decides whether a tied table can be read from the head's weights.
    internal Device? PlacedOn { get; init; }

    // The packed weights a load keeps between loads (PretrainedOptions.PackedCache), or null: set by PretrainedModel.Load.
    internal PackedWeightCache? PackedCache { get; init; }

    /// <summary>
    /// Standard deviation of a normal initialization of every weight matrix and embedding table (biases zero, norm gains
    /// one), as GPT-2 and nanoGPT use (0.02). Null keeps the default (uniform Xavier weights, ±0.02 embeddings).
    /// Ignored when building from weights.
    /// </summary>
    public float? InitStd { get; init; }

    /// <summary>Longest sequence the model will see (the rotary tables grow up to it); the spec's <see cref="DecoderSpec.MaxPositions"/> when null.</summary>
    public int? MaxPositions { get; init; }

    /// <summary>Seed for random initialization (when no weights are given).</summary>
    public int Seed { get; init; }
}
