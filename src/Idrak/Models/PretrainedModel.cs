// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Formats;
using Idrak.Layers;
using Idrak.Layers.Abstractions;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// The files a model made from a spec carries beside its weights (<see cref="PretrainedModel.Create"/>): its tokenizer,
/// chat template and the tokens that start, end and pad text.
/// </summary>
public sealed record ModelFiles
{
    /// <summary>
    /// The template created models get when none is given: ChatML turns (<c>&lt;|im_start|&gt;role\n … &lt;|im_end|&gt;\n</c>),
    /// content as a string or a list of parts, an image part written as <c>&lt;image&gt;</c> and an audio part as <c>&lt;audio&gt;</c> (a family's
    /// marker), and the assistant's header when a generation prompt is asked for. The tokenizer needs
    /// <c>&lt;|im_start|&gt;</c> and <c>&lt;|im_end|&gt;</c> as tokens.
    /// </summary>
    public const string ChatMLWithParts =
        "{%- for message in messages -%}\n"
        + "{{- '<|im_start|>' + message['role'] + '\\n' -}}\n"
        + "{%- if message['content'] is string -%}\n"
        + "{{- message['content'] -}}\n"
        + "{%- else -%}\n"
        + "{%- for item in message['content'] -%}\n"
        + "{%- if item['type'] == 'image' -%}\n"
        + "{{- '<image>' -}}\n"
        + "{%- elif item['type'] == 'audio' -%}\n"
        + "{{- '<audio>' -}}\n"
        + "{%- elif item['type'] == 'text' -%}\n"
        + "{{- item['text'] -}}\n"
        + "{%- endif -%}\n"
        + "{%- endfor -%}\n"
        + "{%- endif -%}\n"
        + "{{- '<|im_end|>\\n' -}}\n"
        + "{%- endfor -%}\n"
        + "{%- if add_generation_prompt -%}\n"
        + "{{- '<|im_start|>assistant\\n' -}}\n"
        + "{%- endif -%}\n";

    /// <summary>The tokenizer (one <see cref="PretrainedTokenizers.Load"/> read, or one a <see cref="TokenizerTrainers">trainer</see> learned).</summary>
    public required IPretrainedTokenizer Tokenizer { get; init; }

    /// <summary>The Jinja chat template, or null for <see cref="ChatMLWithParts"/>.</summary>
    public string? ChatTemplate { get; init; }

    /// <summary>The token that begins a text (written as bos), or null for none.</summary>
    public string? BosToken { get; init; }

    /// <summary>The token that ends a turn: generation stops at it.</summary>
    public string EosToken { get; init; } = "<|im_end|>";

    /// <summary>More tokens generation stops at (a document's end, for example "&lt;/s&gt;"), when the tokenizer has them.</summary>
    public IReadOnlyList<string> StopTokens { get; init; } = [];

    /// <summary>The padding token, or null for none.</summary>
    public string? PadToken { get; init; }

    /// <summary>Whether the template's text is preceded by the bos token when encoded (tokenizer_config.json's add_bos_token).</summary>
    public bool AddBosToken { get; init; }

    /// <summary>More files to copy into the model folder, by the name they get there (preprocessor_config.json, for example).</summary>
    public IReadOnlyDictionary<string, string> Extra { get; init; } = new Dictionary<string, string>();
}

/// <summary>Settings for <see cref="PretrainedModel.Create"/>.</summary>
public sealed record CreateOptions
{
    /// <summary>Where the created model is loaded (the default device when null); its weights are drawn on the CPU and written first.</summary>
    public Device? Device { get; init; }

    /// <summary>The seed the weights are drawn from.</summary>
    public int Seed { get; init; }

    /// <summary>
    /// The standard deviation of the normal draw of every weight matrix and embedding table (biases zero, norm gains one),
    /// as GPT-2 and nanoGPT initialize; null for Xavier-uniform matrices and ±0.02 embeddings.
    /// </summary>
    public float? InitStd { get; init; } = 0.02f;

    /// <summary>How the weights are stored in model.safetensors (float32 for a model that will train, the default).</summary>
    public SafeTensorType Type { get; init; } = SafeTensorType.F32;

    /// <summary>
    /// A registered element type the matrices are stored in instead (<see cref="SafeTensorTypes"/>; it needs an encoder),
    /// the tensors it does not hold staying in <see cref="Type"/> (<see cref="SafeTensorsWriter"/> says which); null, the
    /// default, stores every tensor in <see cref="Type"/>.
    /// </summary>
    public ElementType? WeightType { get; init; }

    /// <summary>Write into a folder that already holds files (they are replaced); otherwise such a folder is refused.</summary>
    public bool Overwrite { get; init; }

    /// <summary>
    /// A vision part, for a vision-language model: the description the vision family registered under the architecture
    /// reads (<see cref="IVisionFamily.Create"/>); null for a text model.
    /// </summary>
    public JsonObject? Vision { get; init; }

    /// <summary>
    /// A model folder whose decoder weights the new model starts from instead of drawn ones (a text model pretrained
    /// first, given to a vision-language model made around it); its spec must be the new one (the context length may
    /// differ). Null draws every weight.
    /// </summary>
    public string? Decoder { get; init; }

    /// <summary>
    /// Parts stored beside the decoder, by kind ("audio"): each description read by the part registered in
    /// <see cref="ModelParts"/> (<see cref="IModelPart.Create"/>), its tensors, config keys and files written with the
    /// model's; null or empty for none.
    /// </summary>
    public IReadOnlyDictionary<string, JsonObject>? Parts { get; init; }
}

/// <summary>
/// How far <see cref="PretrainedModel.Load"/> is (Craft's status bar, 2026-11-01: a 7B load took over 100 s with no sense
/// of how far it was): the checkpoint's tensors begun of all of them, and their values (each tensor's size, so a large
/// projection counts for what it holds).
/// </summary>
/// <param name="Tensors">The tensors read (or begun) so far.</param>
/// <param name="TotalTensors">The checkpoint's tensors.</param>
/// <param name="Values">The values of the tensors read so far.</param>
/// <param name="TotalValues">The values of every tensor of the checkpoint.</param>
public sealed record PretrainedLoadProgress(int Tensors, int TotalTensors, long Values, long TotalValues)
{
    /// <summary>The share read, by values, from 0 to 1 (by tensors when the sizes are not known).</summary>
    public double Fraction => TotalValues > 0 ? Math.Clamp((double)Values / TotalValues, 0, 1) : TotalTensors > 0 ? Math.Clamp((double)Tensors / TotalTensors, 0, 1) : 1;
}

/// <summary>Settings for <see cref="PretrainedModel.Load"/>.</summary>
public sealed record PretrainedOptions
{
    /// <summary>
    /// Told how far the load is: once when the checkpoint's header is read (nothing read yet), as each tensor is read, and
    /// once at the end (every tensor); on the loading thread. Null for none (no work is done for it then).
    /// </summary>
    public IProgress<PretrainedLoadProgress>? Progress { get; init; }

    /// <summary>Where the model is created (the default device when null).</summary>
    public Device? Device { get; init; }

    /// <summary>Store the projections as int8 (quantized as they are read; about a quarter of the float32 memory).</summary>
    public bool Int8 { get; init; }

    /// <summary>Store the projections as bfloat16: half the float32 memory, exact for bfloat16 checkpoints (most are).</summary>
    public bool BFloat16 { get; init; }

    /// <summary>Store the projections as 4-bit weights (one scale per 32 rows and column; about 5 bits per weight).</summary>
    public bool Int4 { get; init; }

    /// <summary>
    /// Store the projections in the packed format registered under this name (<see cref="PackedWeightFormats.Names"/>; a
    /// format of your own is added with <see cref="PackedWeightFormats.Register"/>), or in the element type of this name, any
    /// registered one (<see cref="ElementTypes"/>: fp8, float16, int2, one of your own), encoded a block of the checkpoint's
    /// rows at a time as they are read. Takes precedence over Int8, Int4 and BFloat16.
    /// </summary>
    public string? PackedFormatName { get; init; }

    /// <summary>
    /// The type each part of the model is stored in, over the one format of the whole: rules by role or by weight name,
    /// "experts=int4_x32; embed=fp8; layers.0.*=float32" (the last that matches decides; <see cref="TypeRules"/>, roles
    /// <see cref="TypeRoles"/>), or the name of a policy an app registered (<see cref="TypePolicies"/>). Any registered packed
    /// format or element type may be named. Null takes <see cref="TypePolicies.EnvironmentVariable"/> (IDRAK_WEIGHT_TYPES),
    /// else the one format everywhere. A deferred load encodes such weights when it places their layers (element types and
    /// bfloat16; the int8 and int4 packings and other formats made from a whole matrix are refused there).
    /// </summary>
    public string? WeightTypes { get; init; }

    /// <summary>
    /// Store the output head in this registered packed format (for example "bfloat16" beside int8 or int4 projections:
    /// the checkpoint's own next-token scores, and for tied embeddings the only vocabulary table, so less memory than a
    /// packed head beside a separate table; slower per generated token). Null packs it as the projections.
    /// </summary>
    public string? HeadFormatName { get; init; }

    /// <summary>
    /// Where the separate token table of int8, int4 or packed weights lives (one beside a head of another format) on a
    /// device that can keep it in system memory, where a lookup reads its rows in place: null takes
    /// <see cref="ComputeResources.LookupTables"/> (IDRAK_LOOKUP_TABLES; automatic: on the device until it is full).
    /// </summary>
    public LookupTablePlacement? LookupTables { get; init; }

    /// <summary>
    /// Keep the int8 or int4 weights this load packs on disk and, on the next load of the same checkpoint in the same
    /// format, read them back instead of reading the checkpoint's values and quantizing again (the same bits): true or false
    /// here, or null for <see cref="ComputeResources.PackedWeightCache"/> (IDRAK_PACKED_CACHE; on). An entry is made again
    /// when its tensor's file changes (path, size, time of change), the format's packing version changes or the library's
    /// cache layout does; a tensor with a merged adapter is not kept. <see cref="PretrainedModel.PackedCache"/> says what
    /// this load read and made.
    /// </summary>
    public bool? PackedCache { get; init; }

    /// <summary>
    /// The folder of the packed-weight cache (<see cref="PackedCache"/>): null for
    /// <see cref="ComputeResources.PackedWeightCacheFolder"/> (IDRAK_PACKED_CACHE_DIR; "packed" in
    /// <see cref="ComputeResources.CacheFolder"/>).
    /// </summary>
    public string? PackedCacheFolder { get; init; }

    /// <summary>Longest sequence to support; the model's maximum when null (nothing is made for it ahead: rotary tables and caches grow with the positions used).</summary>
    public int? MaxPositions { get; init; }

    /// <summary>The architecture to use instead of the one named in config.json.</summary>
    public string? Architecture { get; init; }

    /// <summary>How the tokenizer is read (which file, its piece cache); null takes the variables, then the defaults.</summary>
    public TokenizerOptions? Tokenizer { get; init; }

    /// <summary>
    /// The share of the device's memory the settings suggested after loading leave free beyond the device's own reserve
    /// (<see cref="ComputeResources.GpuMemoryReserve"/>): 0 by default (see <see cref="SettingAdvisors"/>, published at
    /// <see cref="TelemetryLevel.Suggestions"/>).
    /// </summary>
    public double SuggestionHeadroom { get; init; }

    /// <summary>
    /// A folder holding a PEFT LoRA adapter (from <see cref="PretrainedModel.SaveAdapter"/> or peft) to merge into the
    /// weights as they are read: the model then runs as fast as the base model, and int8 / int4 / bfloat16 weights are
    /// packed with the update included. Use <see cref="PretrainedModel.LoadAdapter"/> instead to keep the adapter separate
    /// (to train it further, or export it).
    /// </summary>
    public string? MergeAdapter { get; init; }

    /// <summary>
    /// Read no weight now: the network is built on the deferred device (<see cref="DeferredTensors"/>), each
    /// weight checked against the checkpoint's header and given its tensor's place in the file, and a weight's bytes are
    /// read when its module moves to a device (<see cref="Module.To(Device)"/>), one tensor at a time. A pipeline stage
    /// (<c>PipelineStage.Place</c>) or a parameters shard (the pretrainer) so reads only its own tensors, and no process
    /// builds or holds the whole model. The weights are float32, or in the element types named for them
    /// (<see cref="PackedFormatName"/>, <see cref="WeightTypes"/>, <see cref="BFloat16"/>), encoded from the checkpoint's rows as
    /// a layer is placed; not int8 or int4 packings, nor a merged adapter, which need whole matrices. A family whose
    /// weights the checkpoint names do not cover (<see cref="PretrainedModel.StoredTensors"/>) is refused naming the tensor.
    /// Move the network to a device before running it (<see cref="PretrainedModel.Place"/>).
    /// </summary>
    public bool Deferred { get; init; }

    /// <summary>
    /// Choose the weights' format before reading any weight (<see cref="Models.AutoWeights"/>): the largest of
    /// <see cref="AutoWeightsFormats"/> (float32, bfloat16, int8, int4) whose weights, the key/value caches for
    /// <see cref="AutoWeightsContext"/> tokens and <see cref="AutoWeightsHeadroom"/> fit the memory the device reports
    /// free (<see cref="AutoWeightsBudget"/> when given). When none fits, the load is refused before anything is read
    /// (<see cref="InsufficientMemoryException"/>, naming what would fit), or, with
    /// <see cref="ComputeResources.OffloadToHostMemory"/> on, goes on with the smallest format and part of it in system
    /// memory. A format named here (<see cref="Int8"/>, <see cref="Int4"/>, <see cref="BFloat16"/>,
    /// <see cref="PackedFormatName"/>) wins, and a deferred load keeps float32. <see cref="PretrainedModel.Weights"/> says
    /// what was chosen. Off by default: float32 projections unless a format is named.
    /// </summary>
    public bool AutoWeights { get; init; }

    /// <summary>
    /// The tokens the weights choice keeps key/value room for (<see cref="AutoWeights"/>): null takes
    /// <see cref="MaxPositions"/> when given, else <see cref="Models.AutoWeights.DefaultContext"/> (both within the model's).
    /// </summary>
    public int? AutoWeightsContext { get; init; }

    /// <summary>The share of the weights' bytes the choice keeps free beside the working memory (<see cref="Models.AutoWeights.DefaultHeadroom"/>, 0.1, by default).</summary>
    public double AutoWeightsHeadroom { get; init; } = Models.AutoWeights.DefaultHeadroom;

    /// <summary>The bytes the choice may take instead of the memory the device reports free (a budget of one's own); null measures the device.</summary>
    public long? AutoWeightsBudget { get; init; }

    /// <summary>
    /// The formats the choice tries, the largest first: any registered packed format or element type; null takes
    /// <see cref="Models.AutoWeights.EnvironmentVariable"/> (IDRAK_AUTO_WEIGHTS_FORMATS), else <see cref="Models.AutoWeights.Formats"/>.
    /// </summary>
    public IReadOnlyList<string>? AutoWeightsFormats { get; init; }

    /// <summary>
    /// Where a decoder's layers go on a device other than the CPU (<see cref="WeightPlacements"/>): "device"
    /// (every layer there), "split" (the first layers there as its free memory allows, the rest computed by the CPU from
    /// system memory, as Ollama does), "stream" (every layer there, what does not fit staged from system memory each pass:
    /// offload) or "auto" (the device when the model fits, else split or stream by what the bus and the CPU measure), or a
    /// placement of one's own. Null takes <see cref="WeightPlacements.DefaultName"/> (IDRAK_WEIGHT_PLACEMENT; auto), so a
    /// model that does not fit starts split instead of failing. The free memory is <see cref="AutoWeightsBudget"/> when
    /// given, else what the device reports. <see cref="PretrainedModel.Placement"/> says what was chosen.
    /// </summary>
    public string? WeightPlacement { get; init; }

    /// <summary>
    /// How the model shares its device with the other models loaded there (<see cref="ModelShare"/>): its name, its priority, what
    /// it may keep. Null takes <see cref="ShareOptions.Default"/> (IDRAK_MODEL_SHARE; an equal among equals). A model alone on
    /// its device is not affected.
    /// </summary>
    public ShareOptions? Share { get; init; }

    /// <summary>
    /// The decoder layers on the device for a split (<see cref="WeightPlacement"/> split or auto): a count, or null for
    /// <see cref="WeightPlacements.DefaultDeviceLayers"/> (IDRAK_DEVICE_LAYERS; sized from the measured free memory when not set).
    /// </summary>
    public int? DeviceLayers { get; init; }

    /// <summary>
    /// Where a mixture-of-experts model's experts live (<see cref="ExpertPlacements"/>):
    /// - "resident": every expert on the device, as before.
    /// - "offload": the most used experts of each layer in a cache on the device, the rest in system memory, copied in
    ///   when the router picks them (or computed by the CPU, <see cref="ColdExpertsOnCpu"/>).
    /// - "auto": resident when the model fits the device's measured free memory, else offload.
    /// - or a placement of one's own.
    /// Null takes <see cref="ExpertPlacements.DefaultName"/> (IDRAK_MOE_EXPERTS; auto). On the CPU every expert stays
    /// resident. With <see cref="LazyLayers"/>, each expert is read the first time the router picks it.
    /// <see cref="PretrainedModel.ExpertPlacement"/> says what was chosen.
    /// </summary>
    public string? ExpertPlacement { get; init; }

    /// <summary>
    /// The bytes of experts an offloading <see cref="ExpertPlacement"/> keeps on the device, or null for
    /// <see cref="ExpertPlacements.DefaultCacheBytes"/> (IDRAK_MOE_DEVICE_EXPERTS_MB; sized from the measured free memory
    /// when not set).
    /// </summary>
    public long? DeviceExpertBytes { get; init; }

    /// <summary>
    /// Whether an offloaded cold expert is computed by the CPU from system memory instead of copied to the device when
    /// the router picks it; null takes <see cref="ExpertPlacements.DefaultColdOnCpu"/> (IDRAK_MOE_COLD; copy).
    /// </summary>
    public bool? ColdExpertsOnCpu { get; init; }

    /// <summary>
    /// Whether an offloaded expert copied to the device keeps its weights in system memory too, so the device makes room for
    /// another without copying it back; null takes <see cref="ExpertPlacements.DefaultHostCopies"/> (IDRAK_MOE_HOST_COPIES;
    /// auto: kept while system memory has room).
    /// </summary>
    public bool? ExpertHostCopies { get; init; }

    /// <summary>
    /// The element type the run computes in: "auto" (what the device computes natively: bfloat16,
    /// float16, else float32), "float32" (everything computed in float32), "bfloat16" or "float16" (bf16, f16 for short); null
    /// takes <see cref="ElementTypes.EnvironmentVariable"/> (IDRAK_DEFAULT_DTYPE), else auto. A 16-bit run multiplies in its
    /// type where the device computes it (float32 sums); with <see cref="AutoWeights"/> its weights' format is chosen among
    /// the 16-bit and smaller ones (float32 weights would give the same products in twice the memory). Weights a load does
    /// not choose by memory stay as named (float32 by default: a training run's trainable weights).
    /// <see cref="PretrainedModel.ElementType"/> says what was chosen and how.
    /// </summary>
    public string? ElementType { get; init; }

    /// <summary>Where <see cref="ElementType"/> came from, as the choice and a refusal name it ("--dtype"; an app's own option name).</summary>
    public string ElementTypeSource { get; init; } = "--dtype";

    /// <summary>
    /// Keep weights stored in a format of their own (a GGUF block format such as q4_k, F8 or I8 with scales) in that format
    /// in memory, where the device multiplies it: about the file's size instead of float32's, the same
    /// products bit for bit. False expands them to float32 at load, as before; null takes
    /// <see cref="WeightStorage.EnvironmentVariable"/> (IDRAK_KEEP_PACKED), on unless it says off.
    /// <see cref="PretrainedModel.KeptWeights"/> says what the load did.
    /// </summary>
    public bool? KeepPacked { get; init; }

    /// <summary>
    /// Whether a decoder's weights are read in place from the checkpoint's file mapping
    /// (<see cref="WeightMappings"/>): "map" (a split model's CPU layers and lazily built layers read their weights where the
    /// file's pages lie, on the CPU, where the file stores them as they are computed, float32, or as the load keeps them,
    /// <see cref="KeepPacked"/>: the operating system's page cache holds them once, the same products bit for bit), "copy"
    /// (every weight copied into memory, as before), or a mapping of one's own. Null takes
    /// <see cref="WeightMappings.DefaultName"/> (IDRAK_WEIGHT_MAPPING; map). What was read in place and every copy taken
    /// instead is counted in <see cref="MappedWeights"/>.
    /// </summary>
    public string? WeightMapping { get; init; }

    /// <summary>
    /// Where the tables a decoder's parts read by rows are held (<see cref="Abstractions.RowTables"/>): "file" (the rows a pass needs are
    /// read from the checkpoint, which stays open), "memory" (held in host memory, in the type <see cref="WeightTypes"/> names for
    /// the role "memory", else the file's own), "auto" (in memory when such a type is named and the file stores another, else the
    /// file), or one of one's own. Null takes <see cref="Abstractions.RowTables.DefaultName"/> (IDRAK_ROW_TABLES; auto).
    /// </summary>
    public string? RowTables { get; init; }

    /// <summary>
    /// Whether a split or auto placement moves layers between the device and the CPU at a run's step boundaries as the
    /// device's measured free memory changes (more on the device when memory frees, fewer under pressure):
    /// null takes <see cref="WeightPlacements.DefaultGrow"/> (IDRAK_WEIGHT_GROW; on).
    /// </summary>
    public bool? FollowMemory { get; init; }

    /// <summary>
    /// Build each decoder layer on its first use: the load reads the token table, the final norm, the head and
    /// each layer's attention norm, and each layer's weights are read when it first computes, so a model of any size starts
    /// at once; the checkpoint stays open until the model is disposed. Not with <see cref="Deferred"/>, a merged adapter,
    /// or a family that builds its own network (those load whole). Null takes <see cref="WeightPlacements.DefaultLazy"/>
    /// (IDRAK_LAZY_LOAD; off). <see cref="PretrainedModel.LayersBuilt"/> counts the layers built so far.
    /// </summary>
    public bool? LazyLayers { get; init; }

    /// <summary>
    /// These options with the weights stored as <paramref name="weights"/> names, one text for every choice (what a tool's
    /// weights option takes): "int8", "int4", "bfloat16" (bf16), any registered packed format or element type
    /// (<see cref="PackedFormatName"/>), rules by role or weight name or a registered policy (<see cref="WeightTypes"/>:
    /// "experts=int4_x32; embed=fp8"), or "float32" (f32) and null for plain weights.
    /// </summary>
    /// <param name="weights">The name or the rules.</param>
    /// <param name="source">Where they came from, as a refusal names it ("--weights").</param>
    /// <exception cref="NotSupportedException">A name is not registered, or names a type that cannot be read or written (the message says what it lacks).</exception>
    /// <exception cref="ArgumentException">A rule is not written as one.</exception>
    public PretrainedOptions WithWeights(string? weights, string source = "the weights")
    {
        if (string.IsNullOrWhiteSpace(weights))
        {
            return this;
        }

        string name = weights.Trim();
        if (name.Contains('=', StringComparison.Ordinal) || TypePolicies.Names.Contains(name, StringComparer.OrdinalIgnoreCase))
        {
            _ = TypePolicies.Get(name, source);
            return this with { WeightTypes = name };
        }

        if (TypeRules.IsFloat32(name))
        {
            return this;
        }

        try
        {
            // The library's own three have options of their own; an app's version of one is a format of its name like any other.
            switch (PackedWeightFormats.BuiltInOf(PackedWeightFormats.Get(name)))
            {
                case PackedFormat.Int8: return this with { Int8 = true };
                case PackedFormat.Int4: return this with { Int4 = true };
                case PackedFormat.BFloat16: return this with { BFloat16 = true };
            }
        }
        catch (NotRegisteredException e)
        {
            throw new NotRegisteredException(e.Registry, e.Name, e.Registered, $"{source} '{weights}': {e.Message}");
        }
        catch (NotSupportedException e)
        {
            throw new NotSupportedException($"{source} '{weights}': {e.Message}", e);
        }

        return this with { PackedFormatName = name };
    }

    // Whether the options name a weights' format (which wins over the choice).
    internal bool NamesFormat => Int8 || Int4 || BFloat16 || PackedFormatName is not null;
}

/// <summary>A weight of a model as its checkpoint stores it (<see cref="PretrainedModel.StoredTensors"/>).</summary>
/// <param name="Name">Its name in the checkpoint.</param>
/// <param name="Shape">Its shape in the checkpoint (the tensor's transpose when <paramref name="Transposed"/>).</param>
/// <param name="Tensor">The model's tensor.</param>
/// <param name="Transposed">Whether the checkpoint stores the tensor's transpose (a projection [in, out] stored [out, in]).</param>
public sealed record StoredTensor(string Name, int[] Shape, Tensor Tensor, bool Transposed)
{
    /// <summary>
    /// The weight when the model keeps it in its file's format: <see cref="Tensor"/> is then its stored values
    /// (<see cref="StoredWeight.StoredValues"/>, the checkpoint's rows in their type, without the scales). Null for a tensor of
    /// floats.
    /// </summary>
    public StoredWeight? Kept { get; init; }

    /// <summary>
    /// Where the weight lies when the checkpoint keeps it inside a larger tensor (<see cref="ISlicedArchitecture"/>: an expert of a
    /// stack): <see cref="TensorSlice.Stored"/> is the tensor the checkpoint has, and <see cref="Name"/> and <see cref="Shape"/> are
    /// the slice's own. Null for a weight the checkpoint stores on its own.
    /// </summary>
    public TensorSlice? Slice { get; init; }

    // The layer it belongs to, whose adapter is folded in when the model is saved.
    internal Module? Owner { get; init; }
}

/// <summary>
/// A stored part of a table a model reads by rows (<see cref="PretrainedModel.StoredTables"/>): its rows are those of
/// <paramref name="Table"/> from <paramref name="First"/> on.
/// </summary>
/// <param name="Name">Its name in the checkpoint.</param>
/// <param name="Shape">Its shape in the checkpoint, [rows, width].</param>
/// <param name="Table">The table.</param>
/// <param name="First">Its first row in the table.</param>
public sealed record StoredTable(string Name, int[] Shape, IRowTable Table, long First);

/// <summary>
/// Where the time of <see cref="PretrainedModel.Load"/> went, by stage: wall time on the loading thread (work spread over
/// the cores counts once). Measured on every load: a few clock reads per tensor.
/// </summary>
/// <param name="Open">Reading config.json and the checkpoint's headers, and opening a merged adapter.</param>
/// <param name="Read">Reading the weights' bytes from storage (zero when the store does not measure it, <c>ITensorStore.ReadTime</c>: then part of <paramref name="Convert"/>).</param>
/// <param name="Convert">Turning the bytes read into the layers' layout: widening to float32, transposing, copying bfloat16 values.</param>
/// <param name="Merge">Adding a merged adapter's updates to the weights (<see cref="PretrainedOptions.MergeAdapter"/>).</param>
/// <param name="Upload">Putting the bfloat16 weights read as their stored bits on the device: their memory and the upload.</param>
/// <param name="Build">The rest of building the network: packing from float32 values (rounding, quantizing), the other weights' memory and uploads, the layers.</param>
/// <param name="Vision">Reading the vision part of a vision-language checkpoint (its encoder is built on first use, not here).</param>
/// <param name="Tokenizer">Reading the tokenizer and the chat template.</param>
/// <param name="Total">The whole load.</param>
public sealed record PretrainedLoadTimes(TimeSpan Open, TimeSpan Read, TimeSpan Convert, TimeSpan Merge, TimeSpan Upload, TimeSpan Build,
    TimeSpan Vision, TimeSpan Tokenizer, TimeSpan Total)
{
    /// <summary>
    /// The stages in order with their names ("open", "read", "convert", "merge", "upload", "build", "vision", "tokenizer",
    /// "total"), for a log line or a profile's stages (<see cref="ProfileRun.Stage(string, TimeSpan)"/>).
    /// </summary>
    public IReadOnlyList<(string Stage, TimeSpan Elapsed)> Stages =>
        [("open", Open), ("read", Read), ("convert", Convert), ("merge", Merge), ("upload", Upload), ("build", Build), ("vision", Vision), ("tokenizer", Tokenizer), ("total", Total)];

    /// <summary>"open 0.01 s, read 1.20 s, …, total 4.90 s" (invariant culture).</summary>
    public override string ToString() =>
        string.Join(", ", Stages.Select(s => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{s.Stage} {s.Elapsed.TotalSeconds:F2} s")));
}

/// <summary>
/// A pretrained decoder-only language model read from a folder in the Hugging Face layout (config.json, safetensors
/// weights, tokenizer.json, tokenizer_config.json): the <see cref="Network"/> built from its <see cref="Spec"/>, its
/// <see cref="Tokenizer"/> and <see cref="ChatTemplate"/>. The network is an ordinary Idrak model: generate and chat with
/// it (Idrak.Text's <c>CreateGenerator</c> and <c>CreateChat</c>), fine-tune it with LoRA, quantize it, save it as a package.
/// </summary>
public sealed class PretrainedModel : IDisposable
{
    private PretrainedModel(string folder, JsonObject config, DecoderSpec spec, Sequential network, ITokenizer? tokenizer, IChatTemplate? template,
        IReadOnlyList<string> notes, int maxPositions, IPretrainedArchitecture architecture, Device device, IPretrainedVision? vision)
    {
        Architecture = architecture;
        NetworkParts = architecture as INetworkParts ?? Abstraction.Formats.NetworkParts.Decoder;   // asked once, at load
        Vision = vision;
        Device = device;
        Folder = folder;
        Config = config;
        Spec = spec;
        Network = network;
        Tokenizer = tokenizer;
        ChatTemplate = template;
        Notes = notes;
        MaxPositions = maxPositions;
    }

    /// <summary>The folder the model was read from.</summary>
    public string Folder { get; }

    /// <summary>The model's config.json.</summary>
    public JsonObject Config { get; }

    /// <summary>The architecture as Idrak describes it.</summary>
    public DecoderSpec Spec { get; }

    /// <summary>The model.</summary>
    public Sequential Network { get; }

    /// <summary>The tokenizer (from tokenizer.json), or null when the folder has none.</summary>
    public ITokenizer? Tokenizer { get; }

    /// <summary>
    /// The model's own chat template (from tokenizer_config.json, read by a reader registered with
    /// <see cref="ChatTemplates"/>: Idrak.Text's Jinja templates), or null when the model has none or no reader reads it.
    /// </summary>
    public IChatTemplate? ChatTemplate { get; }

    /// <summary>Anything approximated while reading the model (see <see cref="PretrainedFamilies.CommonSpec"/>).</summary>
    public IReadOnlyList<string> Notes { get; }

    /// <summary>
    /// The weights the last save (<see cref="SaveHuggingFace(string, ElementType, SafeTensorType, IReadOnlyDictionary{string, Tensor}, Func{StoredTensor, float[]})"/>)
    /// wrote in another type than the one asked for, because that type has no encoder: those an adapter was merged into, whose
    /// stored bytes hold the weight before it, and those stored in another type. Empty when every weight the type holds was
    /// written in it.
    /// </summary>
    public IReadOnlyList<WidenedWeight> Widened { get; private set; } = [];

    /// <summary>
    /// What the packed-weight cache did for this load (<see cref="PretrainedOptions.PackedCache"/>): the int8 or int4 weights
    /// read back from it (a warm load) and those packed and kept (a cold one); null when the load kept none (the cache off,
    /// a deferred load, or no format that is kept).
    /// </summary>
    public PackedWeightCacheUse? PackedCache { get; private init; }

    /// <summary>The longest sequence the loaded model supports.</summary>
    public int MaxPositions { get; }

    /// <summary>How the model's checkpoint names map to Idrak's (used to save adapters and weights back).</summary>
    public IPretrainedArchitecture Architecture { get; }

    /// <summary>
    /// The parts of <see cref="Network"/> training speaks of (embeddings, decoder, head) and the projections adapters go on
    /// by default: the architecture's (<see cref="INetworkParts"/>), else the library's decoders' (<see cref="Abstraction.Formats.NetworkParts.Decoder"/>).
    /// </summary>
    public INetworkParts NetworkParts { get; }

    /// <summary>Where the model lives.</summary>
    public Device Device { get; }

    /// <summary>
    /// The model's part of its device beside the other models loaded there (<see cref="PretrainedOptions.Share"/>): what it
    /// holds now (<see cref="ModelShare.State"/>), its priority, its requests. Null on the CPU and for a deferred load. It ends
    /// with the model.
    /// </summary>
    public ModelShare? Share => ModelShare.Of(Network);

    /// <summary>
    /// The vision part of a vision-language model as its family's registration read it (<see cref="VisionFamilies"/>: the
    /// encoder it builds, its prompt format and attention rule; read and checked but not built), or null for a text-only
    /// model. <see cref="Network"/> is the text decoder alone.
    /// </summary>
    public IPretrainedVision? Vision { get; }

    /// <summary>
    /// Reads the model in <paramref name="folder"/> (a model folder, a .gguf file, or any path a format registered with
    /// <see cref="CheckpointFormats"/> reads). Every weight is read from disk one tensor at a time and (with
    /// <see cref="PretrainedOptions.Int8"/>) quantized on the host, so the model is never held twice.
    /// </summary>
    /// <remarks>
    /// On a device other than the CPU the model shares it with every other model loaded there (<see cref="Share"/>): the load may
    /// count on the room the others give, and takes it only while none of their steps runs.
    /// </remarks>
    public static PretrainedModel Load(string folder, PretrainedOptions? options = null)
    {
        options ??= new PretrainedOptions();
        var share = options.Deferred ? null : ModelShare.Join(ModelShare.NameOf(folder), options.Device ?? Idrak.Abstraction.Device.Default, options.Share);
        try
        {
            return LoadShared(folder, options, share);
        }
        catch
        {
            share?.Dispose();
            throw;
        }
    }

    private static PretrainedModel LoadShared(string folder, PretrainedOptions options, ModelShare? share)
    {
        long started = Stopwatch.GetTimestamp();
        if (options.Deferred && (options.Int8 || options.Int4 || options.MergeAdapter is not null))
        {
            throw new ArgumentException("A deferred load (PretrainedOptions.Deferred) reads each weight a block of rows at a time when its layer is placed: load without Int8, Int4 "
                + $"(or name an element type, PackedFormatName \"{ScaledTypes.Of(Abstraction.ElementType.Int8).Name}\" or \"{ScaledTypes.Of(Abstraction.ElementType.Int4).Name}\") and without a merged adapter.", nameof(options));
        }

        // The types named, looked up before anything is read: a name nobody registered, or a type that lacks what weights need,
        // fails here with its name.
        var types = string.IsNullOrWhiteSpace(options.WeightTypes) ? TypePolicies.Default : TypePolicies.Get(options.WeightTypes, "WeightTypes");
        _ = options.PackedFormatName is { } namedFormat ? PackedWeightFormats.Get(namedFormat) : null;
        _ = options.HeadFormatName is { } namedHead ? PackedWeightFormats.Get(namedHead) : null;

        var format = CheckpointFormats.For(folder);
        folder = format.Prepare(folder);                            // a .gguf file: config, tokenizer and template from its metadata

        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "config.json")))!.AsObject();
        string name = options.Architecture ?? (string?)config["architectures"]?[0]
            ?? throw new InvalidDataException("config.json names no architecture; pass PretrainedOptions.Architecture.");
        var architecture = PretrainedArchitectures.Get(name);
        // A vision-language checkpoint is read by its own vision family, by the same name; none registered is an error
        // (families are applications of the contracts, registered by whoever brings them; nothing falls back to another).
        var visionFamily = VisionFamilies.For(name, config);

        using var opened = format.Open(folder);
        if (architecture is ICheckpointFittedArchitecture fitted)
        {
            architecture = fitted.ForCheckpoint(opened.Names.ToHashSet(StringComparer.Ordinal));     // the naming this checkpoint uses
        }

        var notes = new List<string>();
        var spec = architecture.Spec(config, notes);

        // The weights the checkpoint keeps inside larger tensors, each shown as a tensor of its own wherever the load reads it.
        var slices = SlicesOf(architecture, spec, opened);
        var reader = Shown(opened, slices);
        ITensorStore Reopened() => Shown(format.Open(folder), slices);
        int maxPositions = Math.Min(options.MaxPositions ?? spec.MaxPositions, spec.MaxPositions);
        WeightsChoice? weightsChoice = null;

        // The weight placement: on a device other than the CPU, where the layers go when the model may not fit.
        var placementTarget = options.Device ?? Idrak.Abstraction.Device.Default;
        // The others' room too, as they would give it. A model alone under a limit of the user's whose weights fit there (UnderLimit)
        // plans as without it: the whole context's caches and headroom may not fit beside them, but shorter runs do, a step that
        // is refused makes room for itself (ModelShare.MakesRoom), and no layer leaves the device before one is.
        bool roomy = false;
        long? Room() => options.AutoWeightsBudget ?? (share is null ? placementTarget.Backend.AvailableMemory() : roomy ? placementTarget.Backend.FreeMemory() : share.RoomToLoad());
        bool UnderLimit(long weights, int layers) => share is { HasCompany: false } && ComputeResources.DeviceMemoryLimit(placementTarget) is not null
            && options.AutoWeightsBudget is null && (options.DeviceLayers ?? WeightPlacements.DefaultDeviceLayers) is null
            && placementTarget.Backend.FreeMemory() is { } physical && share.RoomToLoad() is { } within && physical > within
            && weights + weights / Math.Max(1, layers) <= within;              // and a layer's worth to run in
        string placementName = options.WeightPlacement ?? WeightPlacements.DefaultName;
        var placement = !options.Deferred && placementTarget.Type != DeviceType.Cpu ? WeightPlacements.Get(placementName) : null;
        bool mayLeaveDevice = placement is not null && !placement.Name.Equals(WeightPlacements.AllOnDevice, StringComparison.OrdinalIgnoreCase);

        // The run's element type: chosen before any weight is read, so a value nobody accepts fails at
        // once, and the weights' format follows it. Auto picks what the device computes natively (bfloat16, float16, else
        // float32); the user's --dtype or IDRAK_DEFAULT_DTYPE wins.
        var elementType = ElementTypes.Choose(options.ElementType, options.ElementTypeSource, placementTarget);
        var kept = options.Deferred || options.MergeAdapter is not null || !(options.KeepPacked ?? WeightStorage.DefaultKeep) ? null
            : new LoadedTypes(types, new CheckpointWeights(reader, architecture), reader, architecture, slices.Select(s => s.Name).ToHashSet(StringComparer.Ordinal));
        bool sixteenBits = ReferenceEquals(elementType.Type, Abstraction.ElementType.BFloat16) || ReferenceEquals(elementType.Type, Abstraction.ElementType.Float16);
        if (options.AutoWeights && !options.NamesFormat && !options.Deferred)
        {
            // The weights' format chosen before any weight is read: the largest that fits what the device reports free (the
            // smallest, when nothing fits and part of the model may leave the device).
            var target = placementTarget;
            int context = Math.Min(options.AutoWeightsContext ?? options.MaxPositions ?? AutoWeights.DefaultContext, spec.MaxPositions);
            // A bfloat16 checkpoint's values are bfloat16 already: float32 would hold the same values in twice the memory.
            // A run computing in 16 bits rounds its products' operands to 16 bits anyway: float32 weights would be the same
            // products in twice the memory.
            IReadOnlyList<string> formats = options.AutoWeightsFormats ?? AutoWeights.EnvironmentFormats
                ?? (sixteenBits || reader.Names.Select(reader.FormatOf).OfType<WeightFormat>().GroupBy(f => f).MaxBy(g => g.Count())?.Key == WeightFormat.BFloat16
                    ? [.. AutoWeights.Formats.Where(f => f != "float32")] : AutoWeights.Formats);
            long? stored = options.AutoWeightsFormats is null && AutoWeights.EnvironmentFormats is null && kept?.KeepsMost(spec, target) == true
                ? AutoWeights.WeightBytes(spec, "float32", kept, target) : null;
            WeightsChoice Fitting(long? room) => AutoWeights.Choose(spec, context, room, ComputeResources.OffloadToHostMemory || mayLeaveDevice,
                options.AutoWeightsHeadroom, formats, $"{name} on {target}", stored);
            long? within = Room();
            try
            {
                weightsChoice = Fitting(within);
                if (mayLeaveDevice && UnderLimit(0, 1) && Fitting(placementTarget.Backend.FreeMemory()) is { } whole && UnderLimit(whole.WeightBytes, spec.Layers))
                {
                    (roomy, weightsChoice) = (true, whole);
                }
            }
            catch (InsufficientMemoryException) when (options.AutoWeightsBudget is null && placement is not null && !mayLeaveDevice
                && placementTarget.Backend.GetMemoryUsage().Limit is not null && placementTarget.Backend.FreeMemory() is { } physical && physical > within)
            {
                // Every layer on the device was asked for, and only the user's limit is in the way of a run with the whole
                // context: shorter ones may fit, and the limit still refuses what goes beyond it.
                weightsChoice = Fitting(physical);
                notes.Add($"the memory limit of {placementTarget} leaves {AutoWeights.Gigabytes(within ?? 0)}: a run of {context} tokens may be refused memory; a shorter context, or placement auto or split, needs less there.");
            }

            options = weightsChoice.Format == AutoWeights.AsStored ? options : options.WithWeights(weightsChoice.Format, "the weights chosen");
            notes.Add($"weights {weightsChoice}.");
        }

        ElementTypes.Report(elementType, placementTarget);

        // Whether layers read their weights from the file's mapping: looked up before any weight is read.
        var weightMapping = WeightMappings.Get(options.WeightMapping ?? WeightMappings.DefaultName);
        var rowTables = RowTables.Get(options.RowTables ?? RowTables.DefaultName);

        // The experts' placement: where a mixture-of-experts model's experts live, decided before the layers'
        // placement, which then counts only the experts kept on the device.
        ExpertPlan? expertPlan = null;
        var counted = kept is null ? types : kept.Counting(spec, placementTarget);
        string loadFormat = options.PackedFormatName ?? (options.Int8 ? "int8" : options.Int4 ? "int4" : options.BFloat16 ? "bfloat16" : "float32");
        int loadContext = Math.Min(options.AutoWeightsContext ?? options.MaxPositions ?? AutoWeights.DefaultContext, spec.MaxPositions);
        ExpertPlacementRequest? expertRequest = null;
        if (spec.Experts > 0 && !options.Deferred && architecture is not INetworkBuildingArchitecture)
        {
            expertRequest = AutoWeights.ExpertRequest(spec, loadFormat, loadContext, placementTarget, Room(),
                options.DeviceExpertBytes ?? ExpertPlacements.DefaultCacheBytes, options.ColdExpertsOnCpu ?? ExpertPlacements.DefaultColdOnCpu, options.AutoWeightsHeadroom, counted);
            expertPlan = ExpertPlacements.Get(options.ExpertPlacement ?? ExpertPlacements.DefaultName).Place(expertRequest);
            expertPlan = expertPlan with { HostCopies = expertPlan.HostCopies ?? options.ExpertHostCopies ?? ExpertPlacements.DefaultHostCopies };
            if (expertPlan.Offload && placementTarget.Type == DeviceType.Cpu)
            {
                expertPlan = expertPlan with { Offload = false, DeviceExperts = spec.Experts, Reason = $"every expert on {placementTarget} (the CPU's memory is the system's)" };
            }

            if (expertPlan.Offload)
            {
                notes.Add($"experts {expertPlan}.");
            }
        }

        WeightPlan? plan = null;
        WeightPlacementRequest? placedRequest = null;
        if (placement is not null)
        {
            string placedFormat = loadFormat;
            int context = loadContext;
            var request = AutoWeights.PlacementRequest(spec, placedFormat, context, placementTarget, Room(),
                options.DeviceLayers ?? WeightPlacements.DefaultDeviceLayers, options.AutoWeightsHeadroom, counted);
            if (!roomy && mayLeaveDevice && UnderLimit(request.FixedBytes + request.Layers * request.LayerBytes, request.Layers))
            {
                roomy = true;
                request = request with { AvailableBytes = Room() };
            }

            if (expertPlan is { Offload: true } && expertRequest is not null)
            {
                // A layer holds only the experts kept on the device: the others live in system memory.
                long apart = (long)expertRequest.ExpertLayers * (spec.Experts - expertPlan.DeviceExperts) * expertRequest.ExpertBytes / Math.Max(1, spec.Layers);
                request = request with { LayerBytes = Math.Max(0, request.LayerBytes - apart) };
            }

            plan = placement.Place(request);
            if (expertPlan is { Offload: true } && plan is { Split: false, Stream: false })
            {
                // Every layer is on the device, but not every expert of it: said, so the plan does not read as the whole model fitting.
                plan = plan with { Reason = $"{plan.Reason}, but only {expertPlan.DeviceExperts} of a layer's {spec.Experts} experts at a time; the others wait in system memory" };
            }

            placedRequest = request;
            if (plan.Split && architecture is INetworkBuildingArchitecture)
            {
                notes.Add($"placement {plan.Placement}: {name} builds its own network, which is not split; every layer stays on {placementTarget}.");
                plan = plan with { DeviceLayers = plan.Layers, Reason = $"every layer on {placementTarget} ({name} builds its own network)" };
            }
            else if (plan.Split || plan.Stream)
            {
                notes.Add($"placement {plan}.");
            }
        }

        // A plan that streams is this model's alone: the modules and weights made until the load ends are its own and may go to
        // system memory (IMemoryOffload), and its passes stage them; no other model and no setting changes.
        using var streaming = plan is { Stream: true } ? TensorOffloading.Stream() : default;
        using var adapter = options.MergeAdapter is not { } adapterFolder ? null : new AdapterMerge(adapterFolder)
        {
            Layout = (architecture as IPublishedLayoutArchitecture)?.LayoutOf(config, opened.Names.ToDictionary(n => n, n => (IReadOnlyList<int>)opened.ShapeOf(n), StringComparer.Ordinal)),
        };
        var later = options.Deferred ? new LaterStore() : null;
        var weights = new CheckpointWeights(reader, architecture) { Adapter = adapter, Later = later, Progress = LoadProgress.Of(reader, options.Progress), Reopen = Reopened };
        weights.Progress?.Begin();
        var buildDevice = options.Deferred ? DeferredTensors.Device : options.Device;
        var packedCache = PackedWeightCache.For(options, folder);
        // Layers built on first use (the checkpoint kept open for them), and layers following the memory at step boundaries.
        bool buildsOwnNetwork = architecture is INetworkBuildingArchitecture;
        bool lazy = (options.LazyLayers ?? WeightPlacements.DefaultLazy) && !options.Deferred && options.MergeAdapter is null && !buildsOwnNetwork;
        if ((options.LazyLayers ?? WeightPlacements.DefaultLazy) && !lazy)
        {
            notes.Add("lazy layers: this load reads every layer now (a deferred load, a merged adapter, or a family that builds its own network).");
        }

        bool follow = placement is not null && placedRequest is not null && plan is { Stream: false } && mayLeaveDevice && !buildsOwnNetwork
            && placedRequest.DeviceLayers is null && (options.FollowMemory ?? WeightPlacements.DefaultGrow);
        var lazyReader = lazy ? Reopened() : null;
        var buildWeights = lazyReader is not null ? new CheckpointWeights(lazyReader, architecture) : weights;
        var buildOptions = new DecoderBuildOptions { Device = buildDevice, DeviceLayers = plan is { Split: true } ? plan.DeviceLayers : null,
            LazyLayers = lazy, Experts = expertPlan, LazyExperts = lazy, FollowMemory = follow ? (placement!, placedRequest!) : null, Int8 = options.Int8, BFloat16 = options.BFloat16, Int4 = options.Int4, PackedFormatName = options.PackedFormatName, HeadFormatName = options.HeadFormatName, Types = types, LookupTables = options.LookupTables, MaxPositions = maxPositions, PackedCache = packedCache, KeepPacked = options.KeepPacked ?? WeightStorage.DefaultKeep,
            WeightMapping = weightMapping, RowTables = rowTables, PlacedOn = options.Deferred ? placementTarget : null };
        long building = Stopwatch.GetTimestamp();
        var fileTime = reader.ReadTime;
        Sequential Built()
        {
            // The weights live as long as the model: the device may place them together (Backend.LongLivedAllocations).
            using var together = (buildDevice ?? Idrak.Abstraction.Device.Default).Backend.LongLivedAllocations();
            using var deferred = options.Deferred ? DeferredTensors.Build() : null;
            return architecture is INetworkBuildingArchitecture ownNetwork
                ? ownNetwork.Build(new PretrainedBuildContext(config, spec, weights, reader, buildOptions, notes)) switch
                {
                    null => throw new InvalidOperationException($"The architecture '{name}' built no network."),
                    Sequential built => built,
                    var layers => new Sequential(layers) { Name = "decoder" },
                }
                : spec.Build(buildWeights, buildOptions);
        }

        Sequential network;
        if (share is null)
        {
            network = Built();
        }
        else
        {
            // Room for the weights the plan puts on the device, from the models there that run no step; its own from then on.
            long expected = plan is null || placedRequest is null || plan.Stream ? 0 : placedRequest.FixedBytes + plan.DeviceLayers * placedRequest.LayerBytes;
            network = share.Load(expected, () =>
            {
                var made = Built();
                share.Add(made);
                return made;
            });
            if (network.Select(m => m is DecoderLayer block ? block.Layers : (m as LazyLayer)?.Layers).FirstOrDefault(l => l is not null) is { Follows: not null } layers)
            {
                share.Shrink = layers.GiveUp;
            }
        }

        long buildEnded = Stopwatch.GetTimestamp();
        fileTime = reader.ReadTime - fileTime;
        foreach (var memory in network.Descendants().OfType<HashedNgramMemory>())
        {
            var table = memory.Table;
            notes.Add(string.Create(CultureInfo.InvariantCulture, $"token table: {table.Rows:N0} rows of {table.Width} values, {table.Format}{(table.HeldBytes > 0 ? $" ({AutoWeights.Gigabytes(table.HeldBytes)})" : "")}."));
        }

        PackedWeightCacheUse? cacheUse = null;
        if (packedCache?.Use is { } use && (use.Read > 0 || use.Written > 0 || use.Problem is not null))
        {
            packedCache.Prune();                                    // the entries of this model's formats the load did not use
            notes.Add(packedCache.Describe());
            cacheUse = use;
        }

        var vision = visionFamily?.Read(new VisionCheckpoint(name, config, reader, folder, () => format.Open(folder), notes));
        long visionRead = Stopwatch.GetTimestamp();
        if (vision is not null)
        {
            weights.Used.UnionWith(vision.StoredTensors);
        }

        // The parts stored beside the decoder (an audio encoder), read by the packages that registered them.
        var partTensors = new Dictionary<string, IReadOnlySet<string>>(StringComparer.Ordinal);
        foreach (var part in ModelParts.In(config))
        {
            var owned = part.StoredTensors(new ModelPartCheckpoint(name, config, reader, folder, () => format.Open(folder), notes));
            partTensors[part.Kind] = owned;
            weights.Used.UnionWith(owned);
        }

        // The parts the family says it leaves unread, each said once with its number of tensors.
        foreach (var part in (architecture as IPartlyReadArchitecture)?.Unread ?? [])
        {
            var left = reader.Names.Where(n => n.StartsWith(part.Prefix, StringComparison.Ordinal) && !weights.Used.Contains(n)).ToList();
            if (left.Count > 0)
            {
                notes.Add($"{part.Summary} is left unread ({left.Count} tensors, {part.Prefix}*).");
                weights.Used.UnionWith(left);
            }
        }

        var unused = lazy ? new List<string>() : reader.Names.Where(k => !weights.Used.Contains(k) && !k.EndsWith("rotary_emb.inv_freq", StringComparison.Ordinal)).ToList();
        if (unused.Count > 0)
        {
            notes.Add($"{unused.Count} checkpoint tensors were not used (for example {string.Join(", ", unused.Take(3))}).");
        }

        // A vision part's and the other parts' trained modules (modules_to_save) are kept beside the merged weights, for
        // CreateVisionEncoder and OpenPart.
        var partStored = partTensors.Values.SelectMany(t => t).ToHashSet(StringComparer.Ordinal);
        adapter?.CheckModulesToSave((vision?.StoredTensors ?? Enumerable.Empty<string>()).Concat(partStored).ToHashSet(StringComparer.Ordinal));
        var visionTensors = adapter?.Tensors(vision?.StoredTensors);
        var partTrained = adapter?.Tensors(partStored);
        if (adapter is not null)
        {
            notes.Add($"adapter {options.MergeAdapter} merged into {adapter.Merged} weights{(visionTensors is { Count: > 0 } ? $", {visionTensors.Count} trained vision tensors kept" : "")}.");
            if (adapter.Merged == 0)
            {
                throw new InvalidDataException($"The adapter in {options.MergeAdapter} matches none of the model's weights.");
            }

            adapter.CheckAllUsed();
        }

        notes.InsertRange(0, format.Notes(folder));                 // where the weights come from, first

        long tokenizing = Stopwatch.GetTimestamp();
        var tokenizer = PretrainedTokenizers.TryLoad(folder, options.Tokenizer);
        tokenizer?.PadVocabulary(spec.Vocabulary);
        var template = ChatTemplates.Load(folder, tokenizer);
        long tokenized = Stopwatch.GetTimestamp();
        var model = new PretrainedModel(folder, config, spec, network, tokenizer, template, notes, maxPositions, architecture,
            options.Device ?? Idrak.Abstraction.Device.Default, vision) { PackedCache = cacheUse, _slices = slices.ToDictionary(s => s.Name, StringComparer.Ordinal) };
        foreach (var (stored, value) in visionTensors ?? [])
        {
            model._vision[stored] = value;
        }

        foreach (var (kind, owned) in partTensors)
        {
            model._partTensors[kind] = owned;
        }

        foreach (var (stored, value) in partTrained ?? [])
        {
            model._parts[stored] = value;
        }

        model.CheckpointFormat = reader.Names.Select(reader.FormatOf).OfType<WeightFormat>().GroupBy(f => f).MaxBy(g => g.Count())?.Key;
        model._loadBytes = reader.BytesRead;
        model.Weights = weightsChoice;
        model.Placement = plan;
        model.ExpertPlacement = expertPlan;
        model.ElementType = elementType;
        model.DeviceElementTypes = [elementType];
        if (plan is { Split: true } && placementTarget.Type != DeviceType.Cpu)
        {
            // The layers the CPU computes in a split: its own choice, said beside the device's (auto: float32 there).
            var cpuType = ElementTypes.Choose(options.ElementType, options.ElementTypeSource, Abstraction.Device.Cpu);
            ElementTypes.Report(cpuType, Abstraction.Device.Cpu);
            model.DeviceElementTypes = [elementType, cpuType];
        }

        // The products in the run's type, unless the caller chooses (a MixedPrecision scope, IDRAK_MATMUL): bfloat16 or
        // float16 operands where the device computes them, float32 sums; a float32 run as before.
        network.Precision = ReferenceEquals(elementType.Type, Abstraction.ElementType.Float32) ? null : MixedPrecision.For(elementType.Type);
        model.KeptWeights = buildWeights.StoredSummary;                      // weights kept as stored or expanded
        model.WeightsMapped = buildWeights.MappedSummary;                    // read in place from the file, or copied and why
        if (model.KeptWeights is { } keptWeights)
        {
            WeightStorage.Report(keptWeights, options.Device ?? Abstraction.Device.Default);
        }
        model._lazyReader = lazyReader;
        model._rowReader = weights.KeptOpen as IDisposable;
        try
        {
            model.RecommendedSampling = Abstraction.Generation.SamplingSettings.Read(folder);
        }
        catch (InvalidDataException e)
        {
            notes.Add($"the recommended sampling was not read: {e.Message}");
        }
        if (options.Deferred)
        {
            try
            {
                model.BindDeferred(Reopened(), later!);             // a store of its own, kept while the model lives
            }
            catch
            {
                model.Dispose();
                throw;
            }
        }

        // The store's file time (when it measures it) apart from the rest of its reads; what the build did besides reading,
        // merging and the bfloat16 uploads is packing and the other weights' uploads.
        var read = fileTime ?? TimeSpan.Zero;
        var others = Stopwatch.GetElapsedTime(building, buildEnded) - weights.ReadTime - weights.MergeTime - weights.UploadTime;
        model.LoadTimes = new PretrainedLoadTimes(Stopwatch.GetElapsedTime(started, building), read, Max(weights.ReadTime - read), weights.MergeTime,
            weights.UploadTime, Max(others), Stopwatch.GetElapsedTime(buildEnded, visionRead), Stopwatch.GetElapsedTime(tokenizing, tokenized),
            Stopwatch.GetElapsedTime(started));
        try
        {
            SettingAdvisors.Publish(new AdviceSituation(model.Device, model, null) { Headroom = options.SuggestionHeadroom }, new HashSet<(string, string)>());
        }
        catch
        {
            model.Dispose();
            throw;
        }

        weights.Progress?.End();
        return model;

        static TimeSpan Max(TimeSpan time) => time > TimeSpan.Zero ? time : TimeSpan.Zero;
    }

    /// <summary>
    /// Makes a model that did not exist: the network of <paramref name="spec"/> with weights drawn from
    /// <see cref="CreateOptions.Seed"/>, written to <paramref name="folder"/> as a checkpoint of
    /// <paramref name="architecture"/> (config.json in the family's keys, through its
    /// <see cref="IConfigWritingArchitecture.Config"/>, with the spec kept as "idrak_spec"; model.safetensors; the tokenizer,
    /// template and special-token files of <paramref name="files"/>), then loaded from there, so it is a model like any
    /// other: it runs, chats, serves, tunes and trains.
    /// </summary>
    /// <exception cref="NotSupportedException">The architecture is not registered, cannot be written from a spec, or cannot hold this spec.</exception>
    /// <exception cref="ArgumentException">The tokenizer is larger than the vocabulary, or a named token is not in it.</exception>
    /// <exception cref="IOException">The folder holds files and <see cref="CreateOptions.Overwrite"/> is off.</exception>
    public static PretrainedModel Create(string folder, DecoderSpec spec, string architecture, ModelFiles files, CreateOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(files);
        options ??= new CreateOptions();
        var family = PretrainedArchitectures.Get(architecture);
        var write = family is IConfigWritingArchitecture writing ? writing : throw new NotSupportedException(
            $"Architecture '{architecture}' cannot be written from a spec (it reads checkpoints only); choose one that can "
            + $"({string.Join(", ", PretrainedArchitectures.Names.Where(n => PretrainedArchitectures.Get(n) is IConfigWritingArchitecture))}).");
        var tokenizer = files.Tokenizer;
        if (tokenizer.VocabularySize > spec.Vocabulary)
        {
            throw new ArgumentException($"The tokenizer has {tokenizer.VocabularySize} tokens, more than the spec's vocabulary of {spec.Vocabulary}.", nameof(files));
        }

        int Id(string token, string what) => tokenizer.IdOf(token)
            ?? throw new ArgumentException($"The tokenizer has no {what} token '{token}'.", nameof(files));
        int eos = Id(files.EosToken, "end-of-turn");
        int? bos = files.BosToken is { } b ? Id(b, "begin") : null;
        int? pad = files.PadToken is { } p ? Id(p, "padding") : null;
        var stops = new List<int> { eos };
        stops.AddRange(files.StopTokens.Select(t => Id(t, "stop")).Where(t => !stops.Contains(t)));
        string template = files.ChatTemplate ?? ModelFiles.ChatMLWithParts;
        if (files.ChatTemplate is null)
        {
            _ = Id("<|im_start|>", "ChatML");
            _ = Id("<|im_end|>", "ChatML");
        }

        var config = write.Config(spec);
        var parts = new List<CreatedModelPart>();
        foreach (var (kind, partDescription) in options.Parts ?? new Dictionary<string, JsonObject>())
        {
            var made = ModelParts.Get(kind).Create(new ModelPartRequest(architecture, partDescription, spec.Dim, tokenizer, options.Seed));
            foreach (var (key, value) in made.Config)
            {
                config[key] = value?.DeepClone();
            }

            parts.Add(made);
        }

        CreatedVision? vision = null;
        if (options.Vision is { } description)
        {
            var visionFamily = VisionFamilies.Find(architecture) ?? throw VisionFamilies.NotRegistered(architecture);
            vision = visionFamily.Create(description, spec.Dim, tokenizer, options.Seed);
            foreach (var (key, value) in vision.Config)
            {
                config[key] = value?.DeepClone();
            }
        }

        config["architectures"] = new JsonArray((JsonNode)architecture);
        if (options.WeightType is { } weightType)
        {
            SafeTensorsWriter.DTypeOf(weightType);                          // refused before anything is written
        }

        // The tensors' type: WeightType when it holds them all, else the others' (a model computes in a float type).
        config["torch_dtype"] = (options.WeightType is { } matrices ? WeightEncoding.PlainFormat(matrices) : null) switch
        {
            WeightFormat.Float32 => "float32",
            WeightFormat.Float16 => "float16",
            WeightFormat.BFloat16 => "bfloat16",
            _ => options.Type switch { SafeTensorType.F32 => "float32", SafeTensorType.F16 => "float16", _ => "bfloat16" },
        };
        config["bos_token_id"] = bos;
        config["eos_token_id"] = stops.Count == 1 ? eos : new JsonArray([.. stops.Select(i => (JsonNode)i)]);
        config["pad_token_id"] = pad;
        config["idrak_spec"] = spec.ToJson();

        if (Directory.Exists(folder) && Directory.EnumerateFileSystemEntries(folder).Any() && !options.Overwrite)
        {
            throw new IOException($"{folder} already holds files; choose an empty folder or overwrite.");
        }

        Directory.CreateDirectory(folder);
        var cpu = Idrak.Abstraction.Device.Cpu;
        Sequential network;
        if (options.Decoder is { } decoderFolder)
        {
            // The decoder of a model that exists (its spec the new one's but for the context length), read as Load reads it.
            var format = CheckpointFormats.For(decoderFolder);
            decoderFolder = format.Prepare(decoderFolder);
            var decoderConfig = JsonNode.Parse(File.ReadAllText(Path.Combine(decoderFolder, "config.json")))!.AsObject();
            var decoderFamily = PretrainedArchitectures.Get((string?)decoderConfig["architectures"]?[0] ?? throw new InvalidDataException($"{decoderFolder}/config.json names no architecture."));
            var decoderSpec = decoderFamily.Spec(decoderConfig, []);
            var mine = (spec with { MaxPositions = 0, Dropout = 0 }).ToJson();
            var theirs = (decoderSpec with { MaxPositions = 0, Dropout = 0 }).ToJson();
            if (!JsonNode.DeepEquals(mine, theirs))
            {
                throw new ArgumentException($"The decoder in {decoderFolder} is not this spec's: "
                    + string.Join(", ", mine.Select(p => p.Key).Where(k => !JsonNode.DeepEquals(mine[k], theirs[k]))) + " differ.", nameof(options));
            }

            using var reader = format.Open(decoderFolder);
            var fitted = decoderFamily is ICheckpointFittedArchitecture fit ? fit.ForCheckpoint(reader.Names.ToHashSet(StringComparer.Ordinal)) : decoderFamily;
            network = spec.Build(new CheckpointWeights(Shown(reader, SlicesOf(fitted, spec, reader)), fitted), new DecoderBuildOptions { Device = cpu });
        }
        else
        {
            network = spec.Build(options: new DecoderBuildOptions { Device = cpu, Seed = options.Seed, InitStd = options.InitStd });
        }

        using (var drawn = new PretrainedModel(folder, config, spec, network, tokenizer, null, [], spec.MaxPositions, family, cpu, null))
        {
            var extra = (vision?.Tensors ?? []).Concat(parts.SelectMany(p => p.Tensors));
            drawn.WriteTensors(folder, options.WeightType, options.Type, extra.Select(t => SavedTensor.From(t.Name, t.Shape, () => t.Values)));
        }

        foreach (var (name, text) in (vision?.Files ?? new Dictionary<string, string>()).Concat(parts.SelectMany(p => p.Files)))
        {
            File.WriteAllText(Path.Combine(folder, name), text);
        }

        var indented = new System.Text.Json.JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
        void Json(string name, JsonObject value) => File.WriteAllText(Path.Combine(folder, name), value.ToJsonString(indented) + "\n");
        Json("config.json", config);
        tokenizer.Save(Path.Combine(folder, "tokenizer.json"));
        Json("tokenizer_config.json", new JsonObject
        {
            ["add_bos_token"] = files.AddBosToken,
            ["bos_token"] = files.BosToken,
            ["eos_token"] = files.EosToken,
            ["pad_token"] = files.PadToken,
            ["chat_template"] = template,
            ["model_max_length"] = spec.MaxPositions,
            ["tokenizer_class"] = "PreTrainedTokenizerFast",
        });
        var map = new JsonObject { ["eos_token"] = files.EosToken };
        if (files.BosToken is not null)
        {
            map["bos_token"] = files.BosToken;
        }

        if (files.PadToken is not null)
        {
            map["pad_token"] = files.PadToken;
        }

        Json("special_tokens_map.json", map);
        Json("generation_config.json", new JsonObject
        {
            ["bos_token_id"] = bos,
            ["eos_token_id"] = new JsonArray([.. stops.Select(i => (JsonNode)i)]),
            ["pad_token_id"] = pad,
        });
        foreach (var (name, source) in files.Extra)
        {
            File.Copy(source, Path.Combine(folder, name), overwrite: true);
        }

        return Load(folder, new PretrainedOptions { Device = options.Device });
    }

    /// <summary>
    /// The format most of the checkpoint's tensors are stored in (float32, float16 or bfloat16), or null when its store does
    /// not say (<see cref="ITensorStore.FormatOf"/>).
    /// </summary>
    public WeightFormat? CheckpointFormat { get; private set; }

    /// <summary>
    /// The sampling the model's makers recommend (its generation_config.json: temperature, top_p, top_k, min_p,
    /// repetition_penalty, do_sample; a GGUF file's general.sampling keys, written there when the file is prepared), or
    /// null when the folder has none. The generators made from the model carry it (<c>TextGenerator.RecommendedSampling</c>);
    /// an app lays it under its explicit values with <see cref="Abstraction.Generation.SamplingSettings.Resolve"/>.
    /// </summary>
    public Abstraction.Generation.SamplingSettings? RecommendedSampling { get; private set; }

    /// <summary>
    /// The weights' format the load chose (<see cref="PretrainedOptions.AutoWeights"/>) with the bytes it counted and the
    /// memory it measured; null when the format was named or the choice was off.
    /// </summary>
    public WeightsChoice? Weights { get; private set; }

    /// <summary>
    /// Where the load placed the decoder's layers (<see cref="PretrainedOptions.WeightPlacement"/>): on the device, split with
    /// the CPU (which layers compute where) or streamed from system memory, with what was measured; null on the CPU.
    /// </summary>
    public WeightPlan? Placement { get; private set; }

    /// <summary>
    /// Where the load placed a mixture-of-experts model's experts (<see cref="PretrainedOptions.ExpertPlacement"/>):
    /// every one on the device, or the most used in a device cache and the rest in system memory, with what was
    /// measured; null for a model without experts. Each layer's cache is its <c>MixtureOfExperts.Cache</c>, and what they
    /// did is <see cref="Layers.ExpertTraffic"/>.
    /// </summary>
    public ExpertPlan? ExpertPlacement { get; private set; }

    /// <summary>
    /// The element type the load chose for the run on its device and how (<see cref="PretrainedOptions.ElementType"/>):
    /// "element type: bfloat16 on cuda:0 (picked by auto: cuda:0 computes bfloat16, float32 natively (...))",
    /// or "(selected by the user (IDRAK_DEFAULT_DTYPE))". The network's products run in it (<see cref="Sequential.Precision"/>),
    /// and a format chosen by memory (<see cref="PretrainedOptions.AutoWeights"/>) is a 16-bit or smaller one for a 16-bit
    /// run. Published to telemetry when chosen.
    /// </summary>
    public ElementTypeChoice ElementType { get; private set; } = new(Abstraction.ElementType.Float32, Picked: true, Source: null);

    /// <summary>
    /// The element type of each device the run computes on: the model's device first, then the CPU when the
    /// load split the layers with it (<see cref="Placement"/>), each chosen and said on its own.
    /// </summary>
    public IReadOnlyList<ElementTypeChoice> DeviceElementTypes { get; private set; } = [];

    /// <summary>
    /// The key/value cache format generation with the model uses unless one is named: IDRAK_KV_CACHE_TYPE,
    /// else auto, which keeps the run's compute type (<see cref="KeyValueLayouts.Choose"/>: a bfloat16 cache for a
    /// bfloat16 run, float32 for a float32 one). Pass its <see cref="KeyValueLayoutChoice.Layout"/> to <c>CreateGenerator</c>.
    /// </summary>
    public KeyValueLayoutChoice CacheChoice => _cacheChoice ??= KeyValueLayouts.Choose(null, ElementType.Type, KeyValueLayouts.EnvironmentVariable);

    private KeyValueLayoutChoice? _cacheChoice;

    /// <summary>
    /// What the load did with the weights stored in a format of their own (<see cref="PretrainedOptions.KeepPacked"/>):
    /// "weights kept packed: 14 matrices (q8_0), 1.2 MB; 0 expanded to float32 (0 MB)"; null when the checkpoint has none.
    /// Published to telemetry when the load ends.
    /// </summary>
    public StoredWeightsSummary? KeptWeights { get; private set; }

    /// <summary>
    /// What the load read in place from the checkpoint's file mapping and what it copied instead
    /// (<see cref="PretrainedOptions.WeightMapping"/>): "weights mapped: 12 matrices read in place from the file (1.2 MB); 0
    /// copied into memory (0 MB)"; null when no layer built at load asked for the mapping (a model on one device; a lazy
    /// load, whose layers count in <see cref="MappedWeights"/> as they are built).
    /// </summary>
    public string? WeightsMapped { get; private set; }

    /// <summary>Where the time of <see cref="Load"/> went, by stage (read, convert, upload, adapter merge, tokenizer, …).</summary>
    public PretrainedLoadTimes LoadTimes { get; private set; } = new(default, default, default, default, default, default, default, default, default);

    // The trained vision tensors (a vision part's fine-tuned modules), by their checkpoint names, in the checkpoint's layout.
    private readonly Dictionary<string, (int[] Shape, float[] Values)> _vision = new(StringComparer.Ordinal);

    // The parts stored beside the decoder (ModelParts), by kind: the checkpoint tensors each owns.
    private readonly Dictionary<string, IReadOnlySet<string>> _partTensors = new(StringComparer.Ordinal);

    // The parts' trained tensors (a training run's kept encoder and projector), by their checkpoint names and layout.
    private readonly Dictionary<string, (int[] Shape, float[] Values)> _parts = new(StringComparer.Ordinal);

    /// <summary>
    /// The kinds of the parts stored beside the decoder that a registered <see cref="IModelPart"/> read ("audio"): their
    /// tensors count as used, every save carries them, and <see cref="OpenPart"/> opens each as a soft-part source.
    /// </summary>
    public IReadOnlyCollection<string> Parts => _partTensors.Keys;

    /// <summary>The names (as the checkpoint stores them) of the parts' trained tensors the model carries (<see cref="KeepTrainedParts"/>).</summary>
    public IReadOnlyCollection<string> TrainedPartTensors => _parts.Keys;

    /// <summary>
    /// Keeps <paramref name="tensors"/> (a part's trained tensors, from <see cref="ITrainableSoftParts.Export"/>) as the
    /// model's, replacing those of the same names: <see cref="OpenPart"/> puts them into every source it opens and every
    /// save writes them in place of the checkpoint's. Returns how many were kept.
    /// </summary>
    /// <exception cref="ArgumentException">A tensor is not one of the model's parts' (<see cref="Parts"/>).</exception>
    public int KeepTrainedParts(IEnumerable<(string Name, int[] Shape, float[] Values)> tensors)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        int kept = 0;
        foreach (var (name, shape, values) in tensors)
        {
            if (!_partTensors.Values.Any(owned => owned.Contains(name)))
            {
                throw new ArgumentException($"'{name}' is not a tensor of the model's parts ({(_partTensors.Count == 0 ? "it has none" : string.Join(", ", _partTensors.Keys))}).", nameof(tensors));
            }

            _parts[name] = ([.. shape], values);
            kept++;
        }

        return kept;
    }

    /// <summary>
    /// The part <paramref name="kind"/> (one of <see cref="Parts"/>) as a soft-part source on <paramref name="device"/>
    /// (the model's when null), read from the model's checkpoint with its trained tensors put in
    /// (<see cref="TrainedPartTensors"/>). Dispose it when done.
    /// </summary>
    /// <exception cref="InvalidOperationException">The model has no such part.</exception>
    /// <exception cref="NotSupportedException">The part's kind is no longer registered (the message names the registry).</exception>
    public ITrainableSoftParts OpenPart(string kind, Device? device = null, IFeatureCache? cache = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(kind);
        if (!_partTensors.ContainsKey(kind))
        {
            throw new InvalidOperationException($"The model has no '{kind}' part ({(_partTensors.Count == 0 ? "none" : string.Join(", ", _partTensors.Keys))}).");
        }

        using var streaming = TensorOffloading.StreamFor(Network);
        var part = ModelParts.Get(kind);
        var format = CheckpointFormats.For(Folder);
        using var tensors = format.Open(Folder);
        string architecture = (string?)Config["architectures"]?[0] ?? throw new InvalidDataException($"{Folder}/config.json names no architecture.");
        return part.Open(new ModelPartCheckpoint(architecture, Config, tensors, Folder, () => format.Open(Folder), []),
            new ModelPartOptions { Device = device ?? Device, Trained = _parts, Cache = cache });
    }

    /// <summary>
    /// The names (as the checkpoint stores them) of the trained vision tensors the model carries: those an adapter folder
    /// brought (<see cref="LoadAdapter"/> or <see cref="PretrainedOptions.MergeAdapter"/>, PEFT's <c>modules_to_save</c>)
    /// or a fine-tune kept (<see cref="KeepTrainedVision"/>). <see cref="CreateVisionEncoder"/> puts them into each
    /// encoder it builds, and <see cref="SaveAdapter"/> writes them. Empty for most models.
    /// </summary>
    public IReadOnlyCollection<string> TrainedVisionTensors => _vision.Keys;

    /// <summary>
    /// The family's vision encoder (<see cref="PretrainedVision.CreateEncoder"/>) on <paramref name="options"/>' device
    /// (the model's when not given), with the model's trained vision tensors put in (<see cref="TrainedVisionTensors"/>,
    /// through the family's <see cref="IVisionTuningPart.Import"/>). The parts those tensors belong to
    /// (<see cref="IVisionTuningPart.PartsOf"/>) are built with float32 weights (<see cref="VisionEncoderOptions.TrainedParts"/>),
    /// the others as <paramref name="options"/> say (a bfloat16 checkpoint's tower stays bfloat16 under a trained
    /// projector); a family that cannot build them apart gets a float32 encoder (only then). Dispose it when done.
    /// </summary>
    /// <exception cref="InvalidOperationException">The model has no vision part.</exception>
    /// <exception cref="NotSupportedException">The vision family is no longer registered (the message names the registry).</exception>
    /// <exception cref="InvalidDataException">A trained vision tensor fits no part the family offers.</exception>
    public IVisionEncoder CreateVisionEncoder(VisionEncoderOptions? options = null)
    {
        var vision = Vision ?? throw new InvalidOperationException("The model has no vision part (a text-only checkpoint): it reads no images.");
        _ = VisionFamilies.Get(vision.Family);                                  // unregistered since the model was read: the registry's message
        options ??= new VisionEncoderOptions();
        if (options.Device is null)
        {
            options = options with { Device = Device };
        }

        // The parts the trained tensors belong to take float32 weights; the rest keep the checkpoint's precision (a trained
        // projector over a bfloat16 tower: the tower stays bfloat16).
        if (_vision.Count > 0 && options.Weights != EncoderWeights.Float32 && vision is IVisionTuningPart parts)
        {
            options = options with { TrainedParts = [.. options.TrainedParts.Union(parts.PartsOf(_vision.Keys), StringComparer.OrdinalIgnoreCase)] };
        }

        using var streaming = TensorOffloading.StreamFor(Network);              // the encoder of a model that streams streams too
        IVisionEncoder Made()
        {
            using var together = options.Device!.Backend.LongLivedAllocations();   // the encoder's weights live as long as it
            return vision.CreateEncoder(options);
        }

        var share = options.Device == Device ? Share : null;                    // the encoder is part of the model on its device
        var encoder = share is null ? Made() : share.Load(0, Made);

        try
        {
            if (_vision.Count == 0)
            {
                return Shared(Packed(encoder));
            }

            var tuning = vision as IVisionTuningPart
                ?? throw new InvalidDataException($"The model carries {_vision.Count} trained vision tensors, but the vision family {vision.Family} offers no trainable parts.");
            try
            {
                ImportVision(tuning, encoder);
            }
            catch (InvalidOperationException) when (options.Weights != EncoderWeights.Float32)
            {
                encoder.Dispose();
                encoder = vision.CreateEncoder(options with { Weights = EncoderWeights.Float32 });   // trained values need float32 weights
                ImportVision(tuning, encoder);
            }

            return Shared(Packed(encoder));
        }
        catch
        {
            encoder.Dispose();
            throw;
        }

        IVisionEncoder Shared(IVisionEncoder made)
        {
            if (share is not null && made as Module is { } network)
            {
                share.Add(network);
            }

            return made;
        }

        // Its projections in the type named for them, once every value is in place.
        IVisionEncoder Packed(IVisionEncoder made)
        {
            if (options.WeightType is { } type && !TypeRules.IsFloat32(type))
            {
                _ = (made as Module ?? throw new NotSupportedException($"The vision family {vision.Family}'s encoder is not a module: its weights cannot be stored as {type}.")).PackWeights(type);
            }

            return made;
        }
    }

    private void ImportVision(IVisionTuningPart tuning, IVisionEncoder encoder)
    {
        var tensors = _vision.ToDictionary(p => p.Key, p => Tensor.From(p.Value.Values, p.Value.Shape, Idrak.Abstraction.Device.Cpu), StringComparer.Ordinal);
        try
        {
            var taken = tuning.Import(encoder, tensors).ToHashSet(StringComparer.Ordinal);
            var left = _vision.Keys.Where(k => !taken.Contains(k)).Order(StringComparer.Ordinal).ToList();
            if (left.Count > 0)
            {
                throw new InvalidDataException($"{left.Count} trained vision tensors fit no part the vision family {Vision!.Family} trains (for example {string.Join(", ", left.Take(3))}).");
            }
        }
        finally
        {
            foreach (var tensor in tensors.Values)
            {
                tensor.Dispose();
            }
        }
    }

    /// <summary>
    /// Keeps the values of the vision parts <paramref name="parts"/> of <paramref name="encoder"/> (a fine-tune's trained
    /// projector) as the model's trained vision tensors (<see cref="TrainedVisionTensors"/>, copied to the host in the
    /// checkpoint's names and layout through the family's <see cref="IVisionTuningPart.Export"/>), replacing those of the
    /// same names: <see cref="SaveAdapter"/> then writes them beside the adapters. Returns how many tensors were kept.
    /// </summary>
    /// <exception cref="InvalidOperationException">The model has no vision part, or its family offers no trainable parts.</exception>
    public int KeepTrainedVision(IVisionEncoder encoder, IEnumerable<string> parts)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(parts);
        var vision = Vision ?? throw new InvalidOperationException("The model has no vision part (a text-only checkpoint).");
        var asked = parts.Select(p => p?.Trim() ?? "").Where(p => p.Length > 0).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        var tuning = VisionTuningParts.For(vision, asked);
        int kept = 0;
        foreach (string part in asked)
        {
            foreach (var (name, tensor) in tuning!.Export(encoder, part))
            {
                using (tensor)
                {
                    _vision[name] = ([.. tensor.Shape], tensor.ToArray());
                }

                kept++;
            }
        }

        return kept;
    }

    /// <summary>
    /// Adds LoRA adapters (rank <paramref name="rank"/>, scale alpha / rank), or DoRA adapters with <paramref name="dora"/>
    /// (see <see cref="DoraAdapter"/>), to the projections named in <paramref name="targets"/> (q, k, v, o, gate, up,
    /// down, head; null: the network's <see cref="INetworkParts.AdapterTargets"/>) and freezes everything else. Returns how
    /// many were added.
    /// </summary>
    public int AddAdapters(int rank, float alpha, IEnumerable<string>? targets, int seed = 0, bool dora = false)
    {
        var names = (targets ?? NetworkParts.AdapterTargets).ToHashSet(StringComparer.Ordinal);
        Func<IAdaptableLinear, bool> chosen = l => l.Name is { } name && names.Contains(name) && l is not ITiedWeights { WeightsOf: not null };
        return dora ? Network.AddDora(rank, alpha, chosen, freezeBase: true, new Random(seed))
            : Network.AddLora(rank, alpha, chosen, freezeBase: true, new Random(seed));
    }

    /// <summary>The model's modules with their Idrak paths (layers.3.attn.q, norm, …), which name their weights.</summary>
    public IEnumerable<(string Path, Module Module)> NamedModules()
    {
        IEnumerable<(string, Module)> Walk(Module module, string path)
        {
            yield return (path, module);
            foreach (var child in module.Children())
            {
                foreach (var item in Walk(child, $"{path}.{child.Name}"))
                {
                    yield return item;
                }
            }
        }

        return Network.Children().SelectMany(child => Walk(child, child.Name ?? ""));
    }

    // The store a deferred model's tensors are read from, and the bytes the load itself read.
    private ITensorStore? _source;
    private long? _loadBytes;

    /// <summary>
    /// The bytes of weight values read from the checkpoint so far: by the load, and for a deferred model
    /// (<see cref="PretrainedOptions.Deferred"/>) by each tensor read as it was placed; null when the store does not count them.
    /// </summary>
    public long? BytesRead => _loadBytes is { } loaded ? loaded + (_source?.BytesRead ?? 0) : _source?.BytesRead;

    /// <summary>Whether some of the network's tensors are still on the deferred device (not read yet, <see cref="PretrainedOptions.Deferred"/>).</summary>
    public bool IsDeferred => Network.Parameters().Concat(Network.Buffers()).Any(DeferredTensors.IsDeferred);

    /// <summary>
    /// Moves a deferred network to <see cref="Device"/>, reading every tensor still unread, one at a time (nothing when the
    /// model was loaded whole). A rank that holds only part of the model places that part itself instead.
    /// </summary>
    public void Place()
    {
        if (IsDeferred)
        {
            Network.To(Device);
        }
    }

    /// <summary>
    /// The model's weights as its checkpoint stores them, in the order a save writes them: each one's checkpoint name, its
    /// stored shape and the model's tensor (a tied head's table once, under the embedding's name). The names are the
    /// architecture's (<see cref="IPretrainedArchitecture.TensorName"/>), so this holds for any registered family.
    /// </summary>
    /// <remarks>
    /// One entry for each weight of the model: a weight the checkpoint keeps inside a larger tensor says where
    /// (<see cref="StoredTensor.Slice"/>). The tables read by rows are not tensors of the network: <see cref="StoredTables"/>.
    /// </remarks>
    public IReadOnlyList<StoredTensor> StoredTensors() => StoredTensorsOf(packed: true);

    /// <summary>
    /// The tables the model reads by rows (<see cref="IRowTable"/>), as its checkpoint stores them: each part's checkpoint name, its
    /// shape, and the table with the part's first row in it. None for a model without one.
    /// </summary>
    public IReadOnlyList<StoredTable> StoredTables() =>
        [.. from item in NamedModules()
            where item.Module is INamedTables
            from part in ((INamedTables)item.Module).NamedTables()
            select new StoredTable(CheckpointName($"{item.Path}.{part.Name}"), [part.Rows, part.Table.Width], part.Table, part.First)];

    // The weights inside larger tensors, by the names they are read under.
    private IReadOnlyDictionary<string, TensorSlice> _slices = new Dictionary<string, TensorSlice>();

    private static TensorSlice[] SlicesOf(IPretrainedArchitecture architecture, DecoderSpec spec, ITensorStore checkpoint)
    {
        TensorSlice[] slices = architecture is ISlicedArchitecture sliced ? [.. sliced.Slices(spec, checkpoint)] : [];
        // A save puts each checkpoint tensor together again from its slices, which one of several tensors is no part of.
        return slices.FirstOrDefault(s => s.Next is not null) is not { } joined ? slices
            : throw new NotSupportedException($"'{joined.Name}' is joined from several tensors: a family's weights are each rows of one (a file format joins its own, as GgufArchitecture.Slices does).");
    }

    // How the family's published checkpoints keep the weights, when the file these were read from keeps them otherwise.
    private PublishedLayout? Layout()
    {
        if (_layout is null && Architecture is IPublishedLayoutArchitecture published)
        {
            var tensors = new Dictionary<string, IReadOnlyList<int>>(StringComparer.Ordinal);
            foreach (var stored in StoredTensors())
            {
                tensors[stored.Slice?.Stored ?? stored.Name] = stored.Slice?.StoredShape ?? stored.Shape;
            }

            _layout = new(published.LayoutOf(Config, tensors));
        }

        return _layout?.Value;
    }

    private System.Runtime.CompilerServices.StrongBox<PublishedLayout?>? _layout;           // null: not asked yet

    // The checkpoint with each slice shown as a tensor of its own.
    private static ITensorStore Shown(ITensorStore checkpoint, IReadOnlyCollection<TensorSlice> slices) => slices.Count == 0 ? checkpoint : new SlicedTensorStore(checkpoint, slices);

    // `packed` off leaves out the matrices of layers holding them in another format than float32 (a save refuses those,
    // naming the layer and its format).
    private List<StoredTensor> StoredTensorsOf(bool packed)
    {
        var tensors = new List<StoredTensor>();
        void Add(string name, Tensor tensor, StoredWeight? kept, Module owner)
        {
            string stored = CheckpointName(name);
            // A weight kept as stored has the checkpoint's rows already, but for a projection in a checkpoint that stores it [in, out].
            bool transposed = tensor.Rank == 2 && (kept is null ? Architecture.Transposed(name) : owner is ILinearLayer && !Architecture.Transposed(name));
            tensors.Add(new StoredTensor(stored, transposed ? [tensor.Shape[1], tensor.Shape[0]] : [.. tensor.Shape], tensor, transposed) { Kept = kept, Owner = owner, Slice = _slices.GetValueOrDefault(stored) });
        }

        foreach (var (path, module) in NamedModules())
        {
            if (!packed && module is Linear { PackedWeight: not null } layer)
            {
                if (layer.Bias is { } bias)
                {
                    Add($"{path}.bias", bias, null, module);
                }
            }
            else if (module is INamedWeights named && (packed || module is not Embedding { Format: not "float32" }))
            {
                foreach (var (name, tensor) in named.NamedWeights())
                {
                    Add($"{path}.{name}", tensor, named.StoredWeightOf(name), module);
                }
            }
        }

        return tensors;
    }

    // A deferred build's tensors given their places in the checkpoint: every parameter must have one.
    private void BindDeferred(ITensorStore store, LaterStore later)
    {
        _source = store;
        later.Store = store;                                       // what weights in a type of their own are encoded from
        foreach (var stored in StoredTensorsOf(packed: false))
        {
            if (!DeferredTensors.IsDeferred(stored.Tensor) || DeferredTensors.SourceOf(stored.Tensor) is not null)
            {
                continue;
            }

            string name = stored.Name;
            bool transposed = stored.Transposed;
            int count = stored.Tensor.Size;
            if (!store.Contains(name) || store.ShapeOf(name).Aggregate(1L, (a, b) => a * b) != count)
            {
                throw new InvalidDataException($"A deferred load reads '{name}' for a tensor of {count} values, which the checkpoint does not hold as such; load the model whole.");
            }

            DeferredTensors.SetSource(stored.Tensor, name, values => store.ReadInto(name, transposed, values),
                (columns, first, rows, values) => store.ReadRows(name, transposed != columns, first, rows, values));
        }

        if (Network.Parameters().FirstOrDefault(p => DeferredTensors.IsDeferred(p) && DeferredTensors.SourceOf(p) is null) is { } unread)
        {
            var owner = NamedModules().FirstOrDefault(m => m.Module.Parameters().Any(q => ReferenceEquals(q, unread)));
            throw new InvalidDataException($"A deferred load cannot place the parameter {Tensor.FormatShape(unread.Shape)} of '{owner.Path}' ({owner.Module?.GetType().Name}): "
                + "the architecture names no checkpoint tensor for it (PretrainedModel.StoredTensors). Load the model whole (PretrainedOptions.Deferred off, IDRAK_CLUSTER_OWN_TENSORS=0).");
        }
    }

    // The checkpoint name of a Idrak weight name.
    private string CheckpointName(string name) =>
        Architecture.TensorName(name) ?? throw new InvalidOperationException($"The architecture has no checkpoint name for '{name}'.");

    /// <summary>
    /// Writes the LoRA adapters in the PEFT layout (adapter_model.safetensors with base_model.model.… names, A as
    /// [rank, in] and B as [out, rank]; adapter_config.json), which transformers / peft / vLLM load on top of the
    /// original checkpoint, and <see cref="LoadAdapter"/> reads back. DoRA adapters add their magnitude vectors
    /// (lora_magnitude_vector, [out]) and <c>use_dora: true</c>; a model cannot mix LoRA and DoRA adapters in one folder.
    /// The trained vision tensors (<see cref="TrainedVisionTensors"/>) are written as peft writes <c>modules_to_save</c>:
    /// base_model.model. + their checkpoint names, as the checkpoint lays them out, and the module they lie under listed.
    /// A model read from a file that keeps its weights in another order than the family's published checkpoints
    /// (<see cref="IPublishedLayoutArchitecture"/>) has its adapters written for those.
    /// </summary>
    public void SaveAdapter(string folder)
    {
        Directory.CreateDirectory(folder);
        var tensors = new List<(string, int[], float[])>();
        var modules = new SortedSet<string>(StringComparer.Ordinal);
        int rank = 0;
        float alpha = 0f;
        bool? dora = null;
        string? peftType = null;
        foreach (var (path, module) in NamedModules())
        {
            if (module is not IAdaptableLinear { Adapter: { } any } linear)
            {
                continue;
            }

            if (any is not IPeftAdapter peft)
            {
                throw new InvalidOperationException($"{linear}: a {any.GetType().Name} has no PEFT layout; only adapters in peft's layout (IPeftAdapter: LoRA, DoRA) are saved.");
            }

            var (a, b, magnitude, adapterRank, scale) = (peft.A, peft.B, peft.Magnitude, peft.Rank, peft.Scale);
            if (peftType is not null && !string.Equals(peftType, peft.PeftType, StringComparison.Ordinal))
            {
                throw new InvalidOperationException($"The model has {peftType} and {peft.PeftType} adapters; PEFT stores one type per folder.");
            }

            peftType = peft.PeftType;
            if (dora is { } kind && kind != magnitude is not null)
            {
                throw new InvalidOperationException("The model has both LoRA and DoRA adapters; PEFT stores one kind per folder.");
            }

            dora = magnitude is not null;
            string weight = CheckpointName($"{path}.weight");
            string prefix = "base_model.model." + weight[..^".weight".Length];
            modules.Add(weight.Split('.')[^2]);
            (rank, alpha) = (adapterRank, scale * adapterRank);
            var (outputs, inputs) = (Layout()?.OutputsOf(weight), Layout()?.InputsOf(weight));
            tensors.Add(($"{prefix}.lora_A.weight", [adapterRank, linear.InFeatures], PublishedLayout.Placed(HostParallel.Transpose(a.ToArray(), linear.InFeatures, adapterRank), adapterRank, inputs, 1)));
            tensors.Add(($"{prefix}.lora_B.weight", [linear.OutFeatures, adapterRank], PublishedLayout.Placed(HostParallel.Transpose(b.ToArray(), adapterRank, linear.OutFeatures), 1, outputs, adapterRank)));
            if (magnitude is not null)
            {
                tensors.Add(($"{prefix}.lora_magnitude_vector", [linear.OutFeatures], PublishedLayout.Placed(magnitude.ToArray(), 1, outputs, 1)));
            }
        }

        if (tensors.Count == 0)
        {
            throw new InvalidOperationException("The model has no LoRA adapters to save.");
        }

        // The trained vision and part tensors as PEFT writes modules_to_save: base_model.model. + the checkpoint's name, as stored.
        foreach (var (name, (shape, values)) in _vision.Concat(_parts).OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            tensors.Add(($"base_model.model.{name}", shape, values));
        }

        SafeTensorsWriter.Write(Path.Combine(folder, "adapter_model.safetensors"), tensors, SafeTensorType.F32,
            new Dictionary<string, string> { ["format"] = "pt" });
        var config = new JsonObject
        {
            ["peft_type"] = peftType, ["task_type"] = "CAUSAL_LM", ["r"] = rank, ["lora_alpha"] = alpha, ["lora_dropout"] = 0.0,
            ["bias"] = "none", ["fan_in_fan_out"] = false, ["inference_mode"] = true, ["use_dora"] = dora == true,
            ["target_modules"] = new JsonArray([.. modules.Select(m => (JsonNode)m)]),
            ["base_model_name_or_path"] = (string?)Config["_name_or_path"] ?? Path.GetFileName(Path.TrimEndingDirectorySeparator(Folder)),
        };
        if (_vision.Count > 0 || _parts.Count > 0)
        {
            var saved = (_vision.Count > 0 ? SavedModules(_vision.Keys) : []).Concat(_parts.Count > 0 ? SavedModules(_parts.Keys) : []);
            config["modules_to_save"] = new JsonArray([.. saved.Distinct(StringComparer.Ordinal).Select(m => (JsonNode)m)]);
        }

        File.WriteAllText(Path.Combine(folder, "adapter_config.json"), config.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
    }

    // The modules PEFT's modules_to_save names for these tensors: the module all of them lie under (its last name, which
    // peft matches as a suffix: "multi_modal_projector"), else each tensor's own module.
    private static IEnumerable<string> SavedModules(IEnumerable<string> names)
    {
        var paths = names.Select(n => n.Split('.')[..^1]).ToList();
        int common = 0;
        while (paths.All(p => p.Length > common) && paths.Select(p => p[common]).Distinct(StringComparer.Ordinal).Count() == 1)
        {
            common++;
        }

        return common > 0 ? [paths[0][common - 1]] : paths.Where(p => p.Length > 0).Select(p => p[^1]).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal);
    }

    /// <summary>
    /// Reads LoRA adapters in the PEFT layout (from <see cref="SaveAdapter"/>, or trained with peft on the same base
    /// model) and attaches them to the matching projections. Returns how many layers received one. The configuration is
    /// checked first: another peft_type, or an option Idrak does not apply (per-module ranks, trained biases, modules to
    /// save of the language model), is refused with an error, as is a file holding tensors for layers the model does not
    /// adapt; use_rslora sets the scale to alpha / √r; use_dora loads DoRA adapters (<see cref="DoraAdapter"/>) with their
    /// magnitude vectors. A vision part's trained modules (modules_to_save named as its checkpoint tensors) become the
    /// model's <see cref="TrainedVisionTensors"/>, which <see cref="CreateVisionEncoder"/> puts into its encoders.
    /// </summary>
    public int LoadAdapter(string folder)
    {
        using var streaming = TensorOffloading.StreamFor(Network);
        var config = PeftAdapterConfig.Read(folder);
        var partStored = _partTensors.Values.SelectMany(t => t).ToHashSet(StringComparer.Ordinal);
        config.CheckModulesToSave((Vision?.StoredTensors ?? Enumerable.Empty<string>()).Concat(partStored).ToHashSet(StringComparer.Ordinal));
        using var reader = SafeTensorsReader.Open(Path.Combine(folder, "adapter_model.safetensors"));
        var found = new List<(IAdaptableLinear Layer, string Weight, string A, string B, string? Magnitude)>();
        var used = new HashSet<string>(StringComparer.Ordinal);
        var vision = PeftAdapterConfig.VisionTensors(reader, Vision?.StoredTensors, used);
        foreach (var (name, value) in PeftAdapterConfig.VisionTensors(reader, partStored, used))
        {
            _parts[name] = value;                                             // a part's trained modules (an audio projector)
        }
        foreach (var (path, module) in NamedModules())
        {
            if (module is IAdaptableLinear linear && Architecture.TensorName($"{path}.weight") is { } weight
                && config.Names(reader, weight[..^".weight".Length]) is var (a, b, magnitude))
            {
                found.Add((linear, weight, a, b, magnitude));
                used.UnionWith(new[] { a, b, magnitude }.OfType<string>());
            }
        }

        PeftAdapterConfig.CheckAllUsed(reader, used, folder);                   // before any layer changes
        // A model that had no adapter gets its base frozen, as AddAdapters leaves it: the loaded weights come trainable, so a
        // tune going on from this adapter (a FineTuningSession, which adds none when the model has some) trained every
        // weight of the model, not the adapter (Craft's learning plug-in, its second round: the whole model's optimizer state).
        if (found.Count > 0 && !Network.Descendants().OfType<IAdaptableLinear>().Any(l => l.Adapter is not null))
        {
            Network.Freeze();
        }

        foreach (var (linear, weight, a, b, magnitude) in found)
        {
            int rank = reader.Tensors[a].Shape[0];
            // The file's values in the order this model has its weights.
            var (outputs, inputs) = (Layout()?.OutputsOf(weight), Layout()?.InputsOf(weight));
            float[] Down() => HostParallel.Transpose(PublishedLayout.Placed(reader.Read(a), rank, inputs, 1, back: true), rank, linear.InFeatures);
            float[] Up() => HostParallel.Transpose(PublishedLayout.Placed(reader.Read(b), 1, outputs, rank, back: true), linear.OutFeatures, rank);
            float[] Magnitude() => PublishedLayout.Placed(reader.Read(magnitude!), 1, outputs, 1, back: true);
            bool fits = linear.Adapter switch
            {
                null => true,
                IPeftAdapter p => (p.Magnitude is null) == (magnitude is null) && p.Rank == rank,
                _ => false,
            };
            if (!fits)
            {
                throw new InvalidDataException($"{linear} has an adapter of another kind or rank than the rank-{rank} {(magnitude is null ? "LoRA" : "DoRA")} adapter in {folder}.");
            }

            if (linear.Adapter is null)
            {
                // Made from the file's tensors: AddDora would read the whole base weight for a magnitude the file gives.
                var device = linear.Device;
                var a2 = Tensor.Persistent(Down(), [linear.InFeatures, rank], device, requiresGrad: true);
                var b2 = Tensor.Persistent(Up(), [rank, linear.OutFeatures], device, requiresGrad: true);
                linear.Adapter = magnitude is null ? new LoraAdapter(a2, b2, rank, config.Scale)
                    : new DoraAdapter(a2, b2, Tensor.Persistent(Magnitude(), [linear.OutFeatures], device, requiresGrad: true), rank, config.Scale);
                continue;
            }

            var peft = linear.Adapter as IPeftAdapter ?? throw new InvalidOperationException($"{linear} has no adapter in peft's layout (IPeftAdapter: LoRA, DoRA).");
            var (down, up) = (peft.A, peft.B);
            if (peft.Magnitude is { } stored)
            {
                stored.Load(Magnitude());
            }

            linear.Adapter = peft.WithScale(config.Scale);
            down.Load(Down());
            up.Load(Up());
        }

        foreach (var (name, value) in vision)
        {
            _vision[name] = value;
        }

        return found.Count;
    }

    /// <summary>
    /// Writes the model as a Hugging Face checkpoint (model.safetensors in <paramref name="type"/>, with config.json,
    /// the tokenizer and chat template files copied from the original folder): LoRA adapters are merged into the
    /// weights. A model read from a file that keeps it otherwise than the family's published checkpoints do (a GGUF file with
    /// rows in another order, <see cref="IPublishedLayoutArchitecture"/>) is written as those are, or refused with the reason
    /// where it cannot be. Weights kept as their file stores them (<see cref="KeptWeights"/>) and those of a deferred model
    /// (<see cref="PretrainedOptions.Deferred"/>) are read, merged and written a piece at a time, and the model stays as it is
    /// (their adapters attached), so the model is never held in float32. The model must not hold weights packed for speed
    /// (load it without Int8 / Int4 / BFloat16 to export).
    /// </summary>
    public void SaveHuggingFace(string folder, SafeTensorType type = SafeTensorType.BF16) => SaveHuggingFace(folder, type, null);

    /// <summary>
    /// <see cref="SaveHuggingFace(string, SafeTensorType)"/> with the vision part's tensors: each of
    /// <see cref="PretrainedVision.StoredTensors"/> from <paramref name="vision"/> when it holds that name (a trained
    /// part's, from <see cref="IVisionTuningPart.Export"/>), else the model's trained vision tensors
    /// (<see cref="TrainedVisionTensors"/>), else the checkpoint's own, as stored.
    /// </summary>
    public void SaveHuggingFace(string folder, SafeTensorType type, IReadOnlyDictionary<string, Tensor>? vision) => SaveHuggingFace(folder, type, vision, null);

    /// <summary>
    /// <see cref="SaveHuggingFace(string, SafeTensorType, IReadOnlyDictionary{string, Tensor})"/> with each weight's values
    /// from <paramref name="values"/> (in the model's layout, asked for one tensor at a time as it is written, in the order
    /// of <see cref="StoredTensors"/>), or from the tensor itself when null: a checkpoint streamed from the ranks holding a
    /// model's parts writes the file one process writes, holding one tensor at a time.
    /// </summary>
    public void SaveHuggingFace(string folder, SafeTensorType type, IReadOnlyDictionary<string, Tensor>? vision, Func<StoredTensor, float[]>? values) =>
        Save(folder, null, type, vision, values);

    /// <summary>
    /// <see cref="SaveHuggingFace(string, SafeTensorType, IReadOnlyDictionary{string, Tensor}, Func{StoredTensor, float[]})"/>
    /// with the matrices in <paramref name="type"/>, any element type registered in <see cref="SafeTensorTypes"/> that has an
    /// encoder, and the tensors it does not hold in <paramref name="rest"/> (<see cref="SafeTensorsWriter"/> says which): the
    /// folder loads back with the type registered, its weights kept as stored where the device multiplies them. The matrices
    /// the model keeps in <paramref name="type"/> are copied byte for byte (those an adapter changes are encoded again), and
    /// for those alone the type needs no encoder.
    /// </summary>
    /// <exception cref="NotRegisteredException">No dtype is registered for the type (<see cref="SafeTensorTypes.Register"/>).</exception>
    /// <exception cref="NotSupportedException">Nothing writes the type and the model keeps no weight in it, or it holds no weights.</exception>
    public void SaveHuggingFace(string folder, ElementType type, SafeTensorType rest = SafeTensorType.F32, IReadOnlyDictionary<string, Tensor>? vision = null,
        Func<StoredTensor, float[]>? values = null)
    {
        SafeTensorsWriter.DTypeOf(type, values is null ? SavedTensors(null) : []);   // refused before anything is written
        Save(folder, type, rest, vision, values);
    }

    private void Save(string folder, ElementType? matrices, SafeTensorType type, IReadOnlyDictionary<string, Tensor>? vision, Func<StoredTensor, float[]>? values)
    {
        if (OperatingSystem.IsWindows() && (_rowReader ?? _lazyReader) is not null && Path.GetFullPath(folder).TrimEnd('\\', '/').Equals(Path.GetFullPath(Folder).TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException($"'{folder}' is the checkpoint this model still reads from ({(_rowReader is not null ? "a table read by rows" : "layers read on first use")}), and Windows replaces no open file: "
                + "save to another folder.");
        }

        var layout = Layout();
        layout?.CheckWritten(Folder);
        var tables = StoredTables();
        using var source = !Directory.Exists(Folder) && !File.Exists(Folder) ? null : CheckpointFormats.For(Folder).Open(Folder);
        // The tables read by rows, which nothing trains: as the checkpoint stores them, never whole in memory.
        var tableTensors = tables.Select(t => source!.Contains(t.Name) ? CheckpointConversion.Unchanged(source, t.Name) ?? SavedTensor.From(t.Name, source, t.Name)
            : SavedTensor.From(t.Name, t.Shape, () => Rows(t))).ToList();
        var visionTensors = Vision is null ? [] : Vision.StoredTensors.Order(StringComparer.Ordinal).Select(name =>
            vision is not null && vision.TryGetValue(name, out var trained) ? SavedTensor.From(name, trained)
            : _vision.TryGetValue(name, out var kept) ? SavedTensor.From(name, kept.Shape, () => kept.Values)
            : SavedTensor.From(name, source!, name)).ToList();
        // The parts' tensors: the kept trained ones (KeepTrainedParts), else the checkpoint's, as stored.
        var partTensors = _partTensors.Values.SelectMany(owned => owned).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).Select(name =>
            _parts.TryGetValue(name, out var kept) ? SavedTensor.From(name, kept.Shape, () => kept.Values) : SavedTensor.From(name, source!, name)).ToList();
        WriteTensors(folder, matrices, type, [.. visionTensors, .. partTensors, .. tableTensors, .. Settings(source)], values, source, layout);
        // The config's description of quantized weights goes with them: plain floats are described by none.
        CheckpointConversion.CopyBeside(Folder, folder, plain: matrices is null || WeightEncoding.PlainFormat(matrices) is not null, layout?.Config);
    }

    // The checkpoint's whole numbers that are no weight's (a table's offsets, position ids): not read as weights, written as they were.
    private static IEnumerable<SavedTensor> Settings(ITensorStore? source) => source is not IRawTensorStore raw ? [] :
        from name in raw.RawNames
        let type = raw.RawOf(name).Type.Type
        where type is { IsFloat: false, BlockSize: 1 } && raw.RawOwner(name) is null && (source as IStoredWeightStore)?.StoredTypeOf(name) is null && type.BlockBits >= 32
        select CheckpointConversion.Unchanged(source, name)!;

    // A part of a table that was made with the model.
    private static float[] Rows(StoredTable part)
    {
        var rows = new long[part.Shape[0]];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = part.First + i;
        }

        var values = new float[checked(rows.Length * part.Shape[1])];
        part.Table.Read(rows, values);
        return values;
    }

    // The weights as the checkpoint stores them: those it keeps inside a larger tensor put together again, where the first was.
    private List<SavedTensor> SavedTensors(Func<StoredTensor, float[]>? values) => SavedTensor.Together(StoredTensors().Select(stored => (Saved(stored, values), stored.Slice)));

    // model.safetensors of the network (LoRA merged), each weight under its checkpoint name and layout.
    // `matrices`: the element type of the matrices, or null for every tensor in `type`. `layout`: how the family's published
    // checkpoints keep them, when these were read from a file that keeps them otherwise.
    private void WriteTensors(string folder, ElementType? matrices, SafeTensorType type, IEnumerable<SavedTensor>? extra = null, Func<StoredTensor, float[]>? values = null, IDisposable? source = null,
        PublishedLayout? layout = null)
    {
        if (Network.Descendants().OfType<IPackableLinear>().Any(l => l.PackedWeight is not (null or StoredWeight))
            || Network.Descendants().OfType<Embedding>().Any(e => e.BFloat16 is not null || e.Head?.PackedWeight is not (null or StoredWeight)))
        {
            throw new InvalidOperationException("Exporting needs float32 weights, or weights kept in an element type (as their file stores them, or named by WeightTypes): load the model without Int8, Int4, BFloat16 or another packed format (then LoadAdapter) to merge and save.");
        }

        // An adapter on a weight that is not in memory as floats is folded in as the weight is written (Saved); the others now.
        var apart = values is not null ? [] : StoredTensors().Where(t => t.Kept is not null || DeferredTensors.IsDeferred(t.Tensor)).Select(t => t.Owner).ToHashSet();
        foreach (var linear in Network.Descendants().OfType<IAdaptableLinear>().Where(l => l.Adapter is not null && !apart.Contains(l as Module)).ToList())
        {
            linear.MergeAdapter();
        }

        Directory.CreateDirectory(folder);
        // The header is written from the shapes; each tensor comes to the host a piece at a time as it is written.
        var network = SavedTensors(values);
        List<SavedTensor> tensors = [.. layout?.Arranged(network) ?? network, .. extra ?? []];
        var widened = new List<SavedTensor>();
        Widened = [];
        string path2 = Path.Combine(folder, "model.safetensors");
        string temporary = path2 + ".writing";
        var metadata = new Dictionary<string, string> { ["format"] = "pt" };
        // A float format is every tensor's, stacks kept in another type among them.
        var every = matrices is null ? type : WeightEncoding.PlainFormat(matrices) switch
        {
            WeightFormat.Float32 => SafeTensorType.F32,
            WeightFormat.Float16 => SafeTensorType.F16,
            WeightFormat.BFloat16 => SafeTensorType.BF16,
            _ => (SafeTensorType?)null,
        };
        if (every is { } format)
        {
            SafeTensorsWriter.Write(temporary, tensors, format, metadata);
        }
        else
        {
            SafeTensorsWriter.Write(temporary, tensors, matrices!, metadata, type, null, SafeTensorsReader.WeightBlockSize(Config), widened);
        }

        source?.Dispose();                                            // read to its end: it may be the file replaced
        File.Move(temporary, path2, overwrite: true);                 // a model saved over its own file reads it to the end first
        Widened = [.. widened.Select(t => new WidenedWeight(t.Name, matrices!.Name, type.ToString(), t.Changed) { Rearranged = t.Rearranged })];
    }

    // The checkpoint's name of a tensor a deferred model has not read (nor written over since), when its store is open.
    private string? SourceOf(Tensor tensor) => _source is not null && DeferredTensors.IsUnread(tensor) && DeferredTensors.SourceOf(tensor) is { } name && _source.Contains(name) ? name : null;

    // A weight as it is written: from `values` when given, as its file stores it when it is kept so or not read yet, else the
    // tensor's; with its layer's adapter folded in.
    private SavedTensor Saved(StoredTensor stored, Func<StoredTensor, float[]>? values)
    {
        var tensor = stored.Tensor;
        if (values is not null)
        {
            return SavedTensor.From(stored.Name, stored.Shape, () =>
            {
                var read = values(stored);
                return stored.Transposed ? HostParallel.Transpose(read, tensor.Shape[0], tensor.Shape[1]) : read;
            });
        }

        var layer = tensor.Rank == 2 ? stored.Owner as IAdaptableLinear : null;
        var adapter = layer?.Adapter;
        if (stored.Kept is not null ? !stored.Transposed : SourceOf(tensor) is { } name && _source!.ShapeOf(name).AsSpan().SequenceEqual(stored.Shape))
        {
            var saved = stored.Kept is { } kept ? SavedTensor.From(stored.Name, kept) : SavedTensor.From(stored.Name, _source!, SourceOf(tensor)!);
            return adapter is null ? saved
                : stored.Kept is not null || stored.Transposed ? SavedTensor.Merged(saved, layer!, adapter)       // the rows are the outputs, which the adapter is cut by
                : SavedTensor.MergedByInputs(saved, layer!, adapter);             // the rows are the inputs
        }

        if (stored.Kept is null && (adapter is null || !DeferredTensors.IsDeferred(tensor)))
        {
            return SavedTensor.From(stored.Name, tensor, stored.Transposed);
        }

        // A weight kept by its outputs in a checkpoint that stores it by its inputs, or an adapted one written over since the
        // load: by outputs, turned where the file has the inputs outermost.
        var outputs = stored.Kept is { } held ? SavedTensor.From(stored.Name, held) : SavedTensor.From(stored.Name, tensor, transposed: true);
        var merged = adapter is null ? outputs : SavedTensor.Merged(outputs, layer!, adapter);
        return stored.Kept is null == stored.Transposed ? merged : SavedTensor.Turned(merged);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Network.Dispose();
        _source?.Dispose();
        _source = null;
        _lazyReader?.Dispose();
        _lazyReader = null;
        _rowReader?.Dispose();
        _rowReader = null;
    }

    // The checkpoint a lazy load's layers are read from on first use (PretrainedOptions.LazyLayers), open until disposed.
    private IDisposable? _lazyReader;

    // The checkpoint the tables read by rows are read from (RowTables), open until disposed.
    private IDisposable? _rowReader;

    /// <summary>
    /// The decoder layers built so far: every layer, unless the load is lazy (<see cref="PretrainedOptions.LazyLayers"/>),
    /// where a layer is built on its first use.
    /// </summary>
    public int LayersBuilt => Network.Descendants().Count(m => m is DecoderLayer);

    /// <summary>The decoder layers on the device now (<see cref="Placement"/> at load; a placement following the memory moves them at step boundaries), or null when not placed.</summary>
    public int? DeviceLayersNow => Network.Children().Select(m => m switch { DecoderLayer b => b.Layers, LazyLayer l => l.Layers, _ => null })
        .FirstOrDefault(l => l is not null)?.DeviceLayers;
}
