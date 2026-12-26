// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// A head over an encoder's output, made by a kind of <see cref="EncoderHeads"/>: a <see cref="Pooled"/> head reads one
/// vector per sequence [batch, width] (a classifier), the others the states [batch, time, width] (a masked-language-model
/// head); either gives [..., <see cref="Outputs"/>].
/// </summary>
public sealed class EncoderHead : Module
{
    /// <summary>A head of the kind <paramref name="kind"/> around <paramref name="network"/> (owned).</summary>
    /// <param name="kind">Its kind's name in <see cref="EncoderHeads"/>.</param>
    /// <param name="pooled">Whether it reads the pooled vectors (else the states).</param>
    /// <param name="outputs">Its outputs (the last dimension of its result).</param>
    /// <param name="network">Its layers.</param>
    public EncoderHead(string kind, bool pooled, int outputs, Module network)
    {
        ArgumentException.ThrowIfNullOrEmpty(kind);
        ArgumentNullException.ThrowIfNull(network);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(outputs);
        Kind = kind;
        Pooled = pooled;
        Outputs = outputs;
        Network = network;
        Name = kind;
    }

    /// <summary>Its kind's name in <see cref="EncoderHeads"/>.</summary>
    public string Kind { get; }

    /// <summary>Whether it reads the pooled vectors [batch, width] (else the states [batch, time, width]).</summary>
    public bool Pooled { get; }

    /// <summary>Its outputs: labels, or the vocabulary.</summary>
    public int Outputs { get; }

    /// <summary>Its layers.</summary>
    public Module Network { get; }

    /// <inheritdoc />
    protected override Tensor ForwardCore(Tensor input) => Network.Forward(input);

    /// <inheritdoc />
    public override IEnumerable<Module> Children() => [Network];

    /// <inheritdoc />
    public override string ToString() => $"EncoderHead({Kind}, {Outputs} outputs{(Pooled ? ", pooled" : "")})";

    /// <summary>
    /// A "sequence-classification" head: the pooled vector [batch, width] → logits [batch, outputs], an optional dense
    /// layer ("dense": true) with "activation" ("tanh", the default, "gelu", "relu"), then the output layer.
    /// </summary>
    public static EncoderHead Classification(EncoderHeadRequest request)
    {
        var (device, random) = Begin(request);
        bool dense = Flag(request, "dense", false);
        var layers = new List<Module>();
        if (dense)
        {
            layers.Add(Layer(request, "dense", request.Width, request.Width, device, random));
            layers.Add(Activation(request, "tanh"));
        }

        layers.Add(Layer(request, "out", request.Width, request.Outputs, device, random));
        return new EncoderHead(EncoderHeads.SequenceClassification, pooled: true, request.Outputs, new Sequential(layers));
    }

    /// <summary>
    /// A "masked-lm" head: the states [batch, time, width] → logits [batch, time, outputs], an optional transform
    /// ("transform": true: dense, "activation", layer norm with "norm_epsilon"), then the output layer (or the token
    /// embedding read in place, <see cref="EncoderHeadRequest.TiedTo"/>).
    /// </summary>
    public static EncoderHead MaskedLanguageModel(EncoderHeadRequest request)
    {
        var (device, random) = Begin(request);
        bool transform = Flag(request, "transform", false);
        var layers = new List<Module>();
        if (transform)
        {
            float epsilon = 1e-5f;
            if (request.Settings?["norm_epsilon"] is { } node)
            {
                epsilon = node.GetValueKind() == JsonValueKind.Number && node.GetValue<double>() is var e && e > 0 && double.IsFinite(e) ? (float)e
                    : throw new ArgumentException($"The head setting norm_epsilon is a positive number; got {node.ToJsonString()}.", nameof(request));
            }

            layers.Add(Layer(request, "dense", request.Width, request.Width, device, random));
            layers.Add(Activation(request, "gelu"));
            var gain = Read(request, "norm.weight", [request.Width]) ?? Enumerable.Repeat(1f, request.Width).ToArray();
            var shift = Read(request, "norm.bias", [request.Width]) ?? new float[request.Width];
            layers.Add(LayerNorm.FromWeights(Tensor.Persistent(gain, [request.Width], device, requiresGrad: true),
                Tensor.Persistent(shift, [request.Width], device, requiresGrad: true), epsilon));
        }

        if (request.TiedTo is { } table)
        {
            // A tied output: the token embedding read in place (transposed), its bias the checkpoint's.
            if (table.Vocabulary != request.Outputs || table.Dim != request.Width)
            {
                throw new ArgumentException($"The head setting TiedTo is a [{request.Outputs}, {request.Width}] embedding (outputs, width); got [{table.Vocabulary}, {table.Dim}].",
                    nameof(request));
            }

            var bias = Read(request, "out.bias", [request.Outputs]) ?? new float[request.Outputs];
            var tied = Linear.Tied(table, Tensor.Persistent(bias, [request.Outputs], device, requiresGrad: true));
            tied.Name = "out";
            layers.Add(tied);
        }
        else
        {
            layers.Add(Layer(request, "out", request.Width, request.Outputs, device, random));
        }

        return new EncoderHead(EncoderHeads.MaskedLanguageModel, pooled: false, request.Outputs, new Sequential(layers));
    }

    /// <summary>A "pooler" head: a dense layer and "activation" over the pooled vector (its outputs the width).</summary>
    public static EncoderHead Pooler(EncoderHeadRequest request)
    {
        var (device, random) = Begin(request);
        if (request.Outputs != request.Width)
        {
            throw new ArgumentException($"The head setting outputs of a pooler is its width ({request.Width}); got {request.Outputs}.", nameof(request));
        }

        var layers = new List<Module> { Layer(request, "dense", request.Width, request.Width, device, random), Activation(request, "tanh") };
        return new EncoderHead(EncoderHeads.Pooler, pooled: true, request.Outputs, new Sequential(layers));
    }

    private static (Device Device, Random Random) Begin(EncoderHeadRequest request)
    {
        if (request.Width <= 0)
        {
            throw new ArgumentException($"The head setting width is positive; got {request.Width}.", nameof(request));
        }

        if (request.Outputs <= 0)
        {
            throw new ArgumentException($"The head setting outputs (labels or vocabulary) is positive; got {request.Outputs}.", nameof(request));
        }

        return (request.Device ?? Device.Default, new Random(request.Seed));
    }

    private static bool Flag(EncoderHeadRequest request, string name, bool fallback) => request.Settings?[name] switch
    {
        null => fallback,
        var node when node.GetValueKind() is JsonValueKind.True or JsonValueKind.False => node.GetValue<bool>(),
        var node => throw new ArgumentException($"The head setting {name} is true or false; got {node.ToJsonString()}.", nameof(request)),
    };

    private static Module Activation(EncoderHeadRequest request, string fallback)
    {
        string name = request.Settings?["activation"] is { } node
            ? node.GetValueKind() == JsonValueKind.String ? node.GetValue<string>() : throw new ArgumentException($"The head setting activation is a name; got {node.ToJsonString()}.", nameof(request))
            : fallback;
        return name switch
        {
            "tanh" => new Tanh(),
            "gelu" => new ExactGELU(),
            "gelu-tanh" => new GELU(),
            "relu" => new ReLU(),
            _ => throw new ArgumentException($"The head setting activation is tanh, gelu, gelu-tanh or relu; got '{name}'.", nameof(request)),
        };
    }

    private static float[]? Read(EncoderHeadRequest request, string name, int[] shape)
    {
        if (request.Weights?.Invoke(name, shape) is not { } values)
        {
            return null;
        }

        long size = shape.Aggregate(1L, (a, b) => a * b);
        return values.Length == size ? values
            : throw new InvalidDataException($"The head tensor {name} has {values.Length} values; [{string.Join(", ", shape)}] is {size}.");
    }

    // A linear layer [in, out] with its bias: read when the weights hold them, else random (a missing bias: zeros).
    private static Linear Layer(EncoderHeadRequest request, string name, int inputs, int outputs, Device device, Random random)
    {
        if (Read(request, $"{name}.weight", [inputs, outputs]) is not { } weight)
        {
            return new Linear(inputs, outputs, bias: true, device, random);
        }

        var bias = Read(request, $"{name}.bias", [outputs]) ?? new float[outputs];
        var layer = Linear.FromWeights(Tensor.Persistent(weight, [inputs, outputs], device, requiresGrad: true), Tensor.Persistent(bias, [outputs], device, requiresGrad: true));
        layer.Name = name;
        return layer;
    }
}

/// <summary>
/// The library's <see cref="ISeq2SeqModel"/>: an <see cref="ISequenceEncoder"/> and a decoder of layers (token ids
/// [batch, time] → logits, its last layer the output head) whose blocks hold <see cref="CrossAttention"/>s over the
/// encoder's states (<see cref="DecoderBlock"/>s built with a cross-attention): the whole target at once through an
/// <see cref="EncoderMemory"/> scope, or step by step through the decoding context, the memory projected once per
/// sequence. A family plug-in builds one from its checkpoint; it takes ownership of the encoder and the decoder.
/// </summary>
public sealed class Seq2SeqNetwork : ISeq2SeqModel
{
    private readonly CrossAttention[] _crosses;

    /// <summary>Creates the model from its encoder and decoder.</summary>
    /// <param name="encoder">The source's encoder.</param>
    /// <param name="decoder">The decoder, ids to logits: its cached layers implement <see cref="Layers.Abstractions.ICachedModule"/> and its last one is the output head.</param>
    /// <param name="decoderStartToken">The token decoding starts from.</param>
    /// <param name="endToken">The token that ends a target.</param>
    /// <param name="maxTargetPositions">The longest target; null takes the decoder's position limit (its position embedding's or its attention's).</param>
    /// <exception cref="ArgumentException">The decoder has no cross-attention or no output head, a token is outside its vocabulary, or no limit is known.</exception>
    public Seq2SeqNetwork(ISequenceEncoder encoder, Sequential decoder, int decoderStartToken, int endToken, int? maxTargetPositions = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(decoder);
        _crosses = [.. decoder.Descendants().OfType<CrossAttention>()];
        if (_crosses.Length == 0)
        {
            throw new ArgumentException("An encoder-decoder's decoder attends to the encoder: it holds no CrossAttention (build its blocks with one).", nameof(decoder));
        }

        if (decoder.Count() == 0 || decoder.Last() is not ILinearLayer head)
        {
            throw new ArgumentException("The decoder's last layer is its output head (a linear layer, ILinearLayer, giving the logits).", nameof(decoder));
        }

        Vocabulary = head.OutFeatures;
        if ((uint)decoderStartToken >= (uint)Vocabulary || (uint)endToken >= (uint)Vocabulary)
        {
            throw new ArgumentException($"The start token {decoderStartToken} and end token {endToken} are tokens of the decoder's {Vocabulary}.");
        }

        int? limit = maxTargetPositions ?? decoder.Descendants().OfType<IPositionLimit>().Select(l => (int?)l.MaxPositions).Min();
        MaxTargetPositions = limit is > 0 ? limit.Value
            : throw new ArgumentException("The longest target is not known from the decoder's layers: pass maxTargetPositions.", nameof(maxTargetPositions));
        Encoder = encoder;
        Decoder = decoder;
        DecoderStartToken = decoderStartToken;
        EndToken = endToken;
        Network = new Parts(encoder, decoder);
    }

    /// <inheritdoc />
    public ISequenceEncoder Encoder { get; }

    /// <summary>The decoder: ids to logits, its blocks holding the cross-attentions.</summary>
    public Sequential Decoder { get; }

    /// <inheritdoc />
    public int Vocabulary { get; }

    /// <inheritdoc />
    public int DecoderStartToken { get; }

    /// <inheritdoc />
    public int EndToken { get; }

    /// <inheritdoc />
    public int MaxTargetPositions { get; }

    /// <inheritdoc />
    public Device Device => Encoder.Device;

    /// <inheritdoc />
    public Module Network { get; }

    /// <inheritdoc />
    public Tensor Decode(Tensor ids, Tensor memory, IReadOnlyList<int>? memoryLengths = null)
    {
        ArgumentNullException.ThrowIfNull(ids);
        ArgumentNullException.ThrowIfNull(memory);
        using (EncoderMemory.Use(memory, memoryLengths))
        {
            return Decoder.Forward(ids);
        }
    }

    /// <inheritdoc />
    public void SetMemory(Tensor memory, DecodingContext context, IReadOnlyList<int>? memoryLengths = null)
    {
        ArgumentNullException.ThrowIfNull(memory);
        ArgumentNullException.ThrowIfNull(context);
        foreach (var cross in _crosses)
        {
            cross.SetMemory(memory, context, memoryLengths);
        }
    }

    /// <inheritdoc />
    public Tensor DecodeCached(Tensor ids, DecodingContext context) => Decoder.ForwardCached(ids, context);

    /// <inheritdoc />
    public void Dispose() => Network.Dispose();

    /// <inheritdoc />
    public override string ToString() => $"Seq2SeqNetwork({Encoder}; decoder of {Decoder.Count()} layers, {Vocabulary} tokens)";

    // The trained layers: the encoder's, then the decoder's.
    private sealed class Parts(ISequenceEncoder encoder, Sequential decoder) : Module
    {
        public override IEnumerable<Module> Children() => [encoder.Network, decoder];

        protected override Tensor ForwardCore(Tensor input) =>
            throw new NotSupportedException("An encoder-decoder runs in two parts: Encoder.Encode, then Decode (or DecodeCached).");

        // Every layer through its own Dispose (attention layers' masks and key ranges); a tensor disposed twice is a no-op.
        public override void Dispose()
        {
            encoder.Dispose();
            foreach (var module in Enumerable.Reverse(decoder.Descendants().ToList()))
            {
                module.Dispose();
            }

            base.Dispose();
        }
    }
}

/// <summary>How <see cref="PretrainedEncoderModel.Load"/> and <see cref="PretrainedSeq2SeqModel.Load"/> read a model.</summary>
public sealed record PretrainedEncoderOptions
{
    /// <summary>Where the network is built (the default device when null).</summary>
    public Device? Device { get; init; }

    /// <summary>The architecture to read the checkpoint as, instead of config.json's first "architectures" name.</summary>
    public string? Architecture { get; init; }

    /// <summary>How the folder's tokenizer is read (the defaults when null).</summary>
    public TokenizerOptions? Tokenizer { get; init; }

    /// <summary>The pooler (a name one of <see cref="SequencePoolers.All"/> states) instead of the family's (encoders only).</summary>
    public string? Pooler { get; init; }

    /// <summary>
    /// The families a checkpoint's own name (config.json's "architectures") is matched against where it comes in: their
    /// encoder families (<see cref="IFamilyProvider.EncoderFamilies"/>) or encoder-decoder families
    /// (<see cref="IFamilyProvider.Seq2SeqFamilies"/>), walked in order, each family's own names compared (Idrak.Text.Plugins'
    /// <c>BuiltInFamilies.All</c>); null: none, and the load is refused naming the checkpoint's name.
    /// </summary>
    public IFamilyProvider? Families { get; init; }

    /// <summary>
    /// Whether a model whose weights do not fit the device's room is built on the CPU instead, wholly, said in its notes
    /// (and one that runs out of the device's memory part way through its build built again there): null (the default)
    /// unless IDRAK_WEIGHT_PLACEMENT names every weight on the device (<see cref="WeightPlacements.AllOnDevice"/>); false:
    /// built on the device asked, a model that does not fit failing as it did.
    /// </summary>
    public bool? HostWhenShort { get; init; }
}

// What both loaders read first: the folder prepared by its checkpoint format (the library's that opens it), its config.json
// and architecture name; and the family stating that name.
internal static class EncoderCheckpoints
{
    /// <summary>
    /// The network <paramref name="build"/> makes on the device it is handed: <paramref name="asked"/> where the store's
    /// weights (read as float32, as the families build them) and a headroom of them (<see cref="AutoWeights.DefaultHeadroom"/>)
    /// fit the room the device has now, else the CPU, said in <paramref name="notes"/>; a build on the device that runs out
    /// of its memory part way (each family gives back what it built) is built again on the CPU, said too. With
    /// <paramref name="hostWhenShort"/> false (or, when null, IDRAK_WEIGHT_PLACEMENT naming every weight on the device),
    /// on the device asked whatever its room.
    /// </summary>
    public static T Placed<T>(Device asked, Idrak.Abstraction.Formats.ITensorStore store, bool? hostWhenShort, List<string> notes, string what,
        Func<Device, T> build)
    {
        bool may = hostWhenShort ?? !string.Equals(Environment.GetEnvironmentVariable(WeightPlacements.PlacementVariable)?.Trim(), WeightPlacements.AllOnDevice,
            StringComparison.OrdinalIgnoreCase);
        if (!may || asked.Type == DeviceType.Cpu)
        {
            return build(asked);
        }

        long bytes = 0;
        foreach (string name in store.Names)
        {
            long count = 1;
            foreach (int dimension in store.ShapeOf(name))
            {
                count *= dimension;
            }

            bytes += count * sizeof(float);
        }

        long need = bytes + (long)(bytes * AutoWeights.DefaultHeadroom);
        // Short of room: the models already on the device may lend it (ComputeResources.LendDeviceMemory, off by default).
        if (asked.Backend.AvailableMemory() is { } free && need > free
            && Idrak.Abstraction.Devices.DeviceMemoryLenders.MakeRoom(asked, need - free, $"the {what}") is > 0 and var lent
            && asked.Backend.AvailableMemory() is { } after && need <= after)
        {
            notes.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"placement: the {what} on {asked}: the models on it lent {lent / 1e6:F0} MB (its {need / 1e6:F0} MB with their headroom, {free / 1e6:F0} MB were free; ComputeResources.LendDeviceMemory)"));
        }
        else if (asked.Backend.AvailableMemory() is { } room && need > room)
        {
            notes.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"placement: the {what} on the CPU: its {bytes / 1e6:F0} MB of weights and their headroom ({need / 1e6:F0} MB) do not fit the {room / 1e6:F0} MB {asked} has free"));
            return build(Device.Cpu);
        }

        try
        {
            return build(asked);
        }
        catch (ResourceLimitExceededException e)
        {
            asked.Backend.ReleaseCachedMemory();
            notes.Add($"placement: the {what} on the CPU: it did not fit {asked} as it was built ({e.Message})");
            return build(Device.Cpu);
        }
    }

    public static (string Folder, JsonObject Config, string Name, ICheckpointFormat Format) Read(string folder, string? architecture, IFamilyProvider? families)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        var format = PretrainedModel.FormatOf(folder, families);
        folder = format.Prepare(folder);
        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "config.json")))!.AsObject();
        string name = architecture ?? (string?)config["architectures"]?[0]
            ?? throw new InvalidDataException("config.json names no architecture; pass the options' Architecture.");
        return (folder, config, name, format);
    }

    /// <summary>
    /// The refusal where none of <paramref name="families"/> states <paramref name="name"/> (the name a checkpoint calls
    /// itself by) among its own names (<paramref name="names"/>), naming those the list holds; each loader walks the list
    /// itself where the checkpoint comes in.
    /// </summary>
    public static NotSupportedException Unstated<T>(IReadOnlyList<T> families, Func<T, IReadOnlyList<string>> names, string name, string kind) => new(families.Count == 0
        ? $"The {kind} family '{name}' is not registered: no {kind} family was handed over (give the options' Families: Idrak.Text.Plugins' BuiltInFamilies.All, or a package's own list)."
        : $"The {kind} family '{name}' is not registered: none of the {kind} families handed over states it ({string.Join(", ", families.SelectMany(names))}).");
}

/// <summary>
/// A pretrained encoder read from a model folder by its family (<see cref="IPretrainedEncoderFamily"/>): the encoder, the heads
/// its checkpoint holds, its pooler and its tokenizer. <see cref="Hidden"/> gives the states, <see cref="Pooled"/> one
/// vector per sequence, <see cref="Logits"/> a head's output; Idrak.Text's <c>TextEncoder</c> turns texts into vectors
/// with <see cref="Encoder"/>.
/// </summary>
public sealed class PretrainedEncoderModel : IDisposable
{
    private readonly ISequencePooler _pooler;

    private PretrainedEncoderModel(string folder, JsonObject config, string architecture, ISequenceEncoder encoder, IReadOnlyDictionary<string, EncoderHead> heads,
        ISequencePooler pooler, IPretrainedTokenizer? tokenizer, IReadOnlyList<string> notes)
    {
        (Folder, Config, Architecture, Encoder, Heads, _pooler, Pooler, Tokenizer, Notes) = (folder, config, architecture, encoder, heads, pooler, pooler.Name, tokenizer, notes);
    }

    /// <summary>The model folder.</summary>
    public string Folder { get; }

    /// <summary>The model's config.json.</summary>
    public JsonObject Config { get; }

    /// <summary>The architecture it was read as.</summary>
    public string Architecture { get; }

    /// <summary>The encoder.</summary>
    public ISequenceEncoder Encoder { get; }

    /// <summary>The heads the checkpoint holds, by kind.</summary>
    public IReadOnlyDictionary<string, EncoderHead> Heads { get; }

    /// <summary>The name of the pooler of <see cref="Pooled"/> (one of <see cref="SequencePoolers.All"/>, found by it at load).</summary>
    public string Pooler { get; }

    /// <summary>The folder's tokenizer, or null when it has none.</summary>
    public IPretrainedTokenizer? Tokenizer { get; }

    /// <summary>What was approximated while reading.</summary>
    public IReadOnlyList<string> Notes { get; }

    /// <summary>Where it runs.</summary>
    public Device Device => Encoder.Device;

    /// <summary>
    /// Reads the model in <paramref name="folder"/> with the encoder family of <see cref="PretrainedEncoderOptions.Families"/>
    /// that states its architecture name.
    /// </summary>
    /// <exception cref="NotSupportedException">No family handed over states the checkpoint's name.</exception>
    public static PretrainedEncoderModel Load(string folder, PretrainedEncoderOptions? options = null)
    {
        options ??= new PretrainedEncoderOptions();
        var (prepared, config, name, format) = EncoderCheckpoints.Read(folder, options.Architecture, options.Families);
        // The encoder family stating the checkpoint's name, and the pooler the options or the family name: each list walked
        // here, where the name comes in, each item's own name compared (the pooler found once and kept).
        var families = options.Families?.EncoderFamilies ?? [];
        var family = families.FirstOrDefault(f => f.Names.Contains(name, StringComparer.Ordinal)) ?? throw EncoderCheckpoints.Unstated(families, f => f.Names, name, "encoder");
        string poolerName = options.Pooler ?? family.Pooler(config);
        var pooler = SequencePoolers.All.FirstOrDefault(p => string.Equals(p.Name, poolerName, StringComparison.Ordinal))
            ?? throw new NotSupportedException($"No pooler handed over is named '{poolerName}' ({string.Join(", ", SequencePoolers.All.Select(p => p.Name))}).");
        var notes = new List<string>();
        notes.AddRange(format.Notes(prepared));
        ISequenceEncoder encoder;
        IReadOnlyList<EncoderHead> heads;
        using (var reader = format.Open(prepared))
        {
            (encoder, heads) = EncoderCheckpoints.Placed(options.Device ?? Device.Default, reader, options.HostWhenShort, notes, "encoder", device =>
            {
                var checkpoint = new PretrainedCheckpoint(name, config, reader, prepared, device, notes);
                var built = family.Build(checkpoint) ?? throw new InvalidOperationException($"The encoder family '{name}' built no encoder.");
                try
                {
                    return (built, family.Heads(checkpoint, built));
                }
                catch
                {
                    built.Dispose();
                    throw;
                }
            });
        }

        // By kind, in the checkpoint's order (a later head of a kind over an earlier one): a few, walked.
        var byKind = new OrderedNames<EncoderHead>(heads.Select(head => KeyValuePair.Create(head.Kind, head)));

        var tokenizer = PretrainedTokenizers.TryLoad(prepared, options.Tokenizer);
        return new PretrainedEncoderModel(prepared, config, name, encoder, byKind, pooler, tokenizer, notes);
    }

    /// <summary>The hidden states [batch, time, width] (see <see cref="ISequenceEncoder.Encode"/>).</summary>
    public Tensor Hidden(Tensor ids, IReadOnlyList<int>? lengths = null, Tensor? tokenTypes = null) => Encoder.Encode(ids, lengths, tokenTypes);

    /// <summary>One vector per sequence [batch, width]: the states pooled by <see cref="Pooler"/>.</summary>
    public Tensor Pooled(Tensor ids, IReadOnlyList<int>? lengths = null, Tensor? tokenTypes = null) =>
        _pooler.Pool(Hidden(ids, lengths, tokenTypes), lengths);

    /// <summary>The output of the head <paramref name="kind"/>: over the pooled vectors or the states, as the head reads.</summary>
    /// <exception cref="ArgumentException">The checkpoint holds no head of that kind (the message lists those it holds).</exception>
    public Tensor Logits(string kind, Tensor ids, IReadOnlyList<int>? lengths = null, Tensor? tokenTypes = null)
    {
        if (!Heads.TryGetValue(kind, out var head))
        {
            throw new ArgumentException($"The model holds no '{kind}' head (it holds: {(Heads.Count == 0 ? "none" : string.Join(", ", Heads.Keys))}).", nameof(kind));
        }

        return head.Forward(head.Pooled ? Pooled(ids, lengths, tokenTypes) : Hidden(ids, lengths, tokenTypes));
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (var head in Heads.Values)
        {
            head.Dispose();
        }

        Encoder.Dispose();
    }
}

/// <summary>
/// A pretrained text encoder-decoder read from a model folder by its family (<see cref="IPretrainedSeq2SeqFamily"/>): the model
/// and its tokenizer. <see cref="CreateGenerator"/> generates text with it through the library's samplers.
/// </summary>
public sealed class PretrainedSeq2SeqModel : IDisposable
{
    private PretrainedSeq2SeqModel(string folder, JsonObject config, string architecture, ISeq2SeqModel model, IPretrainedTokenizer? tokenizer, IReadOnlyList<string> notes,
        bool endsSource)
    {
        (Folder, Config, Architecture, Model, Tokenizer, Notes, EndsSource) = (folder, config, architecture, model, tokenizer, notes, endsSource);
    }

    /// <summary>Whether the family's sources end with its end token (<see cref="IPretrainedSeq2SeqFamily.EndsSource"/>; the generators' <c>EndSource</c>).</summary>
    public bool EndsSource { get; }

    /// <summary>The model folder.</summary>
    public string Folder { get; }

    /// <summary>The model's config.json.</summary>
    public JsonObject Config { get; }

    /// <summary>The architecture it was read as.</summary>
    public string Architecture { get; }

    /// <summary>The encoder-decoder.</summary>
    public ISeq2SeqModel Model { get; }

    /// <summary>The folder's tokenizer, or null when it has none.</summary>
    public IPretrainedTokenizer? Tokenizer { get; }

    /// <summary>What was approximated while reading.</summary>
    public IReadOnlyList<string> Notes { get; }

    /// <summary>Where it runs.</summary>
    public Device Device => Model.Device;

    /// <summary>Reads the model in <paramref name="folder"/> with the encoder-decoder family of <see cref="PretrainedEncoderOptions.Families"/> that states its architecture name.</summary>
    /// <exception cref="NotSupportedException">No family handed over states the checkpoint's name.</exception>
    public static PretrainedSeq2SeqModel Load(string folder, PretrainedEncoderOptions? options = null)
    {
        options ??= new PretrainedEncoderOptions();
        var (prepared, config, name, format) = EncoderCheckpoints.Read(folder, options.Architecture, options.Families);
        // The encoder-decoder family stating the checkpoint's name: the list walked here, where the name comes in.
        var families = options.Families?.Seq2SeqFamilies ?? [];
        var family = families.FirstOrDefault(f => f.Names.Contains(name, StringComparer.Ordinal)) ?? throw EncoderCheckpoints.Unstated(families, f => f.Names, name, "encoder-decoder");
        var notes = new List<string>();
        notes.AddRange(format.Notes(prepared));
        ISeq2SeqModel model;
        using (var reader = format.Open(prepared))
        {
            model = EncoderCheckpoints.Placed(options.Device ?? Device.Default, reader, options.HostWhenShort, notes, "encoder-decoder", device =>
                family.Build(new PretrainedCheckpoint(name, config, reader, prepared, device, notes))
                    ?? throw new InvalidOperationException($"The encoder-decoder family '{name}' built no model."));
        }

        var tokenizer = PretrainedTokenizers.TryLoad(prepared, options.Tokenizer);
        tokenizer?.PadVocabulary(model.Vocabulary);                           // ids past the tokenizer's (alignment rows) decode to nothing
        return new PretrainedSeq2SeqModel(prepared, config, name, model, tokenizer, notes, family.EndsSource(config));
    }

    /// <summary>
    /// A generator of text with this model, with <paramref name="tokenizer"/> or the folder's, its cache in
    /// <paramref name="cacheLayout"/> (float32 when null); the source ends with the end token when the family says so
    /// (<see cref="EndsSource"/>).
    /// </summary>
    /// <exception cref="InvalidOperationException">No tokenizer is given and the folder has none.</exception>
    public Seq2SeqGenerator CreateGenerator(ITokenizer? tokenizer = null, IKeyValueLayout? cacheLayout = null) =>
        new(Model, tokenizer ?? Tokenizer ?? throw new InvalidOperationException($"The model in {Folder} has no tokenizer: pass one."))
        {
            CacheLayout = cacheLayout,
            EndSource = EndsSource,
        };

    /// <inheritdoc />
    public void Dispose() => Model.Dispose();
}
