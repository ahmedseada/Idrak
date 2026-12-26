// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Types;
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
    public IReadOnlyDictionary<string, string> Extra { get; init; } = OrderedNames<string>.Empty;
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

    /// <summary>Write into a folder that already holds files (they are replaced); otherwise such a folder is refused.</summary>
    public bool Overwrite { get; init; }

    /// <summary>
    /// A vision part, for a vision-language model: the description the architecture's vision family reads
    /// (<see cref="IVisionFamily.Create"/>); null for a text model.
    /// </summary>
    public JsonObject? Vision { get; init; }

    /// <summary>
    /// A model folder whose decoder weights the new model starts from instead of drawn ones (a text model pretrained
    /// first, given to a vision-language model made around it); its spec must be the new one (the context length may
    /// differ). Null draws every weight.
    /// </summary>
    public string? Decoder { get; init; }

    /// <summary>
    /// Parts stored beside the decoder, by kind ("audio"): each description read by the part of that kind among
    /// <see cref="ModelParts"/> (<see cref="IModelPart.Create"/>), its tensors, config keys and files written with the
    /// model's; null or empty for none. A kind no part handed over has is refused as not registered.
    /// </summary>
    public IReadOnlyDictionary<string, JsonObject>? Parts { get; init; }

    /// <summary>The parts <see cref="Parts"/>' kinds are made by (Idrak.Audio's audio encoder part, say), each asked by its <see cref="IModelPart.Kind"/>.</summary>
    public IReadOnlyList<IModelPart> ModelParts { get; init; } = [];

    /// <summary>
    /// The families the architecture's name (and a decoder folder's, and a vision part's) is matched against, walked in
    /// order, each family's own names compared (Idrak.Text.Plugins' <c>BuiltInFamilies.All</c>, Idrak.Vision.Plugins'
    /// <c>BuiltInVisionFamilies.All</c>); the made model is loaded through them too. Null: none, and the name is refused.
    /// </summary>
    public IFamilyProvider? Families { get; init; }

    /// <summary>The reader of the made folder's own chat template when it is loaded (<see cref="PretrainedOptions.ChatTemplateReader"/>), or null.</summary>
    public IChatTemplateReader? ChatTemplateReader { get; init; }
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

    /// <summary>Longest sequence to support (sizes the rotary tables); the model's maximum when null.</summary>
    public int? MaxPositions { get; init; }

    /// <summary>The architecture's name to use instead of the one config.json names (matched against <see cref="Families"/>' own names).</summary>
    public string? Architecture { get; init; }

    /// <summary>
    /// The architecture that reads the checkpoint (its configuration keys and tensor names), handed over directly (a
    /// family's own, such as Idrak.Text.Plugins' <c>QwenArchitectures.Qwen3()</c>); null: the family of
    /// <see cref="Families"/> whose own names (<see cref="IPretrainedArchitecture.Names"/>) hold the name the checkpoint
    /// calls itself by (config.json's "architectures").
    /// </summary>
    public IPretrainedArchitecture? Family { get; init; }

    /// <summary>
    /// The families a checkpoint's own name is matched against where it comes in, when no <see cref="Family"/> is handed
    /// over (Idrak.Text.Plugins' <c>BuiltInFamilies.All</c>, or a package's own list): walked in order, each family's own
    /// names compared; null: none (give <see cref="Family"/>).
    /// </summary>
    public IFamilyProvider? Families { get; init; }

    /// <summary>
    /// The parts stored beside the decoder the checkpoint may hold (Idrak.Audio's audio encoder part, say): each asked in
    /// turn whether the config has it (<see cref="IModelPart.In"/>); the ones it has are read with the model, counted as
    /// used, saved with it and opened by <see cref="PretrainedModel.OpenPart"/>. None by default: no part is read.
    /// </summary>
    public IReadOnlyList<IModelPart> ModelParts { get; init; } = [];

    /// <summary>
    /// The format the checkpoint is read by, handed over directly; null: the library's safetensors format
    /// (<see cref="SafeTensorsCheckpointFormat"/>) for a folder it opens. Each tensor is read as the type its format names, a
    /// projection's weight kept as stored (never widened).
    /// </summary>
    public ICheckpointFormat? Format { get; init; }

    /// <summary>
    /// The reader of the folder's own chat template, handed over directly (Idrak.Text's <c>JinjaChatTemplate.Reader</c>):
    /// it reads the checkpoint's own file (tokenizer_config.json's "chat_template", chat_template.jinja, chat_template.json;
    /// a GGUF file's <c>tokenizer.chat_template</c>, written into its prepared folder), no lookup involved. Null reads none:
    /// the model then has no <see cref="PretrainedModel.ChatTemplate"/>.
    /// </summary>
    public IChatTemplateReader? ChatTemplateReader { get; init; }

    /// <summary>
    /// The type every projection's weight and the token table are written as, by that type's encoder (a model's weights
    /// written to any type: <c>Idrak.Types.Q4_K.Type</c>, a type of one's own); null keeps each as its checkpoint stores it.
    /// A weight whose rows are not whole groups of the type's blocks keeps its stored type.
    /// </summary>
    public IElementType? Weights { get; init; }

    /// <summary>
    /// How each weight matrix takes its type from <see cref="Weights"/> (<see cref="WeightMixes"/>: every matrix the type, a
    /// mix by the matrices' roles, a plan measured on the model within the roles' bytes, the caller's types for named
    /// matrices or roles over any of them); null takes <see cref="WeightMixes.Default"/> (IDRAK_WEIGHT_MIX, default the
    /// measured plan below 4 bits a value; IDRAK_WEIGHT_TYPES).
    /// </summary>
    public IWeightMix? WeightMix { get; init; }

    // False for the measured plan's own load of the model (WeightProbe): no converted copy of it read or kept.
    internal bool KeepsConvertedCopy { get; init; } = true;

    // Where given, the converted copy of a GGUF source (Weights) is written there whatever the converted copies' cache
    // holds (PretrainedModel.ConvertGguf), and no copy in the cache is read instead of the source.
    internal string? WriteConvertedTo { get; init; }

    /// <summary>How the tokenizer is read (which file, its piece cache); null takes the variables, then the defaults.</summary>
    public TokenizerOptions? Tokenizer { get; init; }


    /// <summary>
    /// A folder holding a PEFT LoRA adapter (from <see cref="PretrainedModel.SaveAdapter"/> or peft) to merge into the
    /// weights as they are read: the model then runs as fast as the base model. Use <see cref="PretrainedModel.LoadAdapter"/> instead to keep the adapter separate
    /// (to train it further, or export it).
    /// </summary>
    public string? MergeAdapter { get; init; }

    /// <summary>
    /// Read no weight now (plan 23, C8b): the network is built on the deferred device (<see cref="DeferredTensors"/>), each
    /// weight checked against the checkpoint's header and given its tensor's place in the file, and a weight's bytes are
    /// read when its module moves to a device (<see cref="Module.To(Device)"/>), one tensor at a time. A pipeline stage
    /// (<c>PipelineStage.Place</c>) or a parameters shard (the pretrainer) so reads only its own tensors, and no process
    /// builds or holds the whole model. The weights are float32 (no merged adapter); a family whose
    /// weights the checkpoint names do not cover (<see cref="PretrainedModel.StoredTensors"/>) is refused naming the tensor.
    /// Move the network to a device before running it (<see cref="PretrainedModel.Place"/>).
    /// </summary>
    public bool Deferred { get; init; }

    /// <summary>
    /// The tokens the weight and expert placements keep key/value room for (<see cref="WeightPlacement"/>,
    /// <see cref="ExpertPlacement"/>): null takes <see cref="MaxPositions"/> when given, else
    /// <see cref="Models.AutoWeights.DefaultContext"/> (both within the model's).
    /// </summary>
    public int? AutoWeightsContext { get; init; }

    /// <summary>
    /// The key/value cache layout the weight placement counts a device layer's cache in (the layout the run is to generate
    /// with): null takes <see cref="Idrak.Abstraction.Generation.KeyValueLayouts.DefaultLayout"/> (IDRAK_KV_CACHE_TYPE, else
    /// auto: the precision gate's choice, foreseen from the layers' stored types and the device, float16 where it would
    /// take it).
    /// </summary>
    public Idrak.Abstraction.Generation.IKeyValueLayout? AutoWeightsCacheLayout { get; init; }

    /// <summary>The share of the weights' bytes the placements keep free beside the working memory (<see cref="Models.AutoWeights.DefaultHeadroom"/>, 0.1, by default).</summary>
    public double AutoWeightsHeadroom { get; init; } = Models.AutoWeights.DefaultHeadroom;

    /// <summary>The bytes the placements may take instead of the memory the device reports free (a budget of one's own); null measures the device.</summary>
    public long? AutoWeightsBudget { get; init; }

    /// <summary>
    /// Where a decoder's layers go on a device other than the CPU (<see cref="WeightPlacements"/>, plan 37 W1): the placement
    /// itself, handed over (one of <see cref="WeightPlacements.All"/>: device, split, stream, auto; or one of one's own); null
    /// takes the one IDRAK_WEIGHT_PLACEMENT names (<see cref="WeightPlacements.PlacementVariable"/>), else auto. The free memory is
    /// <see cref="AutoWeightsBudget"/> when given, else what the device reports. <see cref="PretrainedModel.Placement"/> says
    /// what was chosen.
    /// </summary>
    public IWeightPlacement? WeightPlacement { get; init; }

    /// <summary>
    /// The decoder layers on the device for a split (<see cref="WeightPlacement"/> split or auto): a count, or null for
    /// <see cref="WeightPlacements.DefaultDeviceLayers"/> (IDRAK_DEVICE_LAYERS; sized from the measured free memory when not set).
    /// </summary>
    public int? DeviceLayers { get; init; }

    /// <summary>
    /// Where a mixture-of-experts model's experts live (<see cref="ExpertPlacements"/>, plan 37 R1): the placement itself,
    /// handed over (one of <see cref="ExpertPlacements.All"/>: resident, offload, auto; or one of one's own); null takes
    /// the one IDRAK_MOE_EXPERTS names (<see cref="ExpertPlacements.PlacementVariable"/>), else auto. On the CPU every expert stays resident. With
    /// <see cref="LazyLayers"/>, each expert is read the first time the router picks it.
    /// <see cref="PretrainedModel.ExpertPlacement"/> says what was chosen.
    /// </summary>
    public IExpertPlacement? ExpertPlacement { get; init; }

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
    /// Whether a split or auto placement moves layers between the device and the CPU at a run's step boundaries as the
    /// device's measured free memory changes (more on the device when memory frees, fewer under pressure; plan 37 W2):
    /// null takes <see cref="WeightPlacements.DefaultGrow"/> (IDRAK_WEIGHT_GROW; on).
    /// </summary>
    public bool? FollowMemory { get; init; }

    /// <summary>
    /// How a streaming placement (<see cref="WeightPlacement"/> stream, or auto when it streams) reads the layers it keeps
    /// in system memory: true staged on the device before each layer computes, false read in place where they live by
    /// every pass; null takes <see cref="WeightPlacements.DefaultStaging"/> (IDRAK_WEIGHT_STAGING; unset: whichever the
    /// device's readings measure faster at load, for a decoding step and for a prompt's pass apart:
    /// <see cref="PlacementPromptRows"/>). <see cref="PretrainedModel.Placement"/> says what was chosen
    /// (<see cref="WeightPlan.Staged"/>, <see cref="WeightPlan.PromptStaged"/>).
    /// </summary>
    public bool? StageOffloadedWeights { get; init; }

    /// <summary>
    /// The rows of a prompt's pass a streaming placement measures its readings in device memory and in place at, deciding
    /// whether a pass longer than a decoding step's reads the layers it keeps in system memory in place (0: none measured,
    /// such a pass staged); null takes <see cref="WeightPlacements.DefaultPromptRows"/> (IDRAK_WEIGHT_PROMPT_ROWS; unset:
    /// <see cref="WeightPlacements.DefaultPromptRowsCount"/>).
    /// </summary>
    public int? PlacementPromptRows { get; init; }

    /// <summary>
    /// Build each decoder layer on its first use (plan 37 W2): the load reads the token table, the final norm, the head and
    /// each layer's attention norm, and each layer's weights are read when it first computes, so a model of any size starts
    /// at once; the checkpoint stays open until the model is disposed. Not with <see cref="Deferred"/>, a merged adapter,
    /// or a family that builds its own network (those load whole). Null takes <see cref="WeightPlacements.DefaultLazy"/>
    /// (IDRAK_LAZY_LOAD; off). <see cref="PretrainedModel.LayersBuilt"/> counts the layers built so far.
    /// </summary>
    public bool? LazyLayers { get; init; }
}

/// <summary>A weight of a model as its checkpoint stores it (<see cref="PretrainedModel.StoredTensors"/>).</summary>
/// <param name="Name">Its name in the checkpoint.</param>
/// <param name="Shape">Its shape in the checkpoint (the tensor's transpose when <paramref name="Transposed"/>).</param>
/// <param name="Tensor">The model's tensor.</param>
/// <param name="Transposed">Whether the checkpoint stores the tensor's transpose (a projection [in, out] stored [out, in]).</param>
/// <param name="Added">
/// What the tensor's values hold added beyond the checkpoint's (a norm's gain kept as a GGUF converter stored it, 1 + gain,
/// its layer applying the rest of its offset at use): taken off when the checkpoint is written. 0 for none.
/// </param>
public sealed record StoredTensor(string Name, int[] Shape, Tensor Tensor, bool Transposed, float Added = 0f);

/// <summary>The types a saved checkpoint writes the weights in (<see cref="PretrainedSaveOptions.Types"/>).</summary>
public enum SavedTypes
{
    /// <summary>
    /// Each weight in the type its checkpoint stores it in: a weight kept as stored written as its bytes, a float32 one
    /// (values that trained: the float32 masters of a stored checkpoint) written in the type the checkpoint it was read
    /// from stores that tensor in, rounded as the type rounds; float32 where that checkpoint stores float32 or has no such
    /// tensor. A type the written format does not hold is refused, naming the tensor.
    /// </summary>
    AsStored,

    /// <summary>
    /// Each weight in the type the model holds it in now: one kept as stored written as its bytes, a float32 one (the
    /// masters a run trains) as float32. A training checkpoint a run resumes from exactly: its masters whole, its frozen
    /// stored weights unchanged.
    /// </summary>
    AsHeld,

    /// <summary>Every weight as float32 values: one kept as stored read through its type, the masters as they trained.</summary>
    Float32,
}

/// <summary>How <see cref="PretrainedModel.SaveHuggingFace(string, PretrainedSaveOptions)"/> writes the checkpoint.</summary>
public sealed record PretrainedSaveOptions
{
    /// <summary>
    /// The types the weights are written in: <see cref="SavedTypes.AsStored"/> (the default; a bfloat16 checkpoint saved
    /// stays bfloat16, its size, its trained masters rounded back to bfloat16), <see cref="SavedTypes.AsHeld"/> (the
    /// masters whole as float32, the weights kept as stored as they are: what a run's checkpoints write) or
    /// <see cref="SavedTypes.Float32"/> (every weight as float32: a checkpoint of a type safetensors does not hold, such as
    /// a GGUF file's blocks, written at all).
    /// </summary>
    public SavedTypes Types { get; init; } = SavedTypes.AsStored;
}

/// <summary>
/// Where the time of <see cref="PretrainedModel.Load"/> went, by stage: wall time on the loading thread (work spread over
/// the cores counts once). Measured on every load: a few clock reads per tensor.
/// </summary>
/// <param name="Open">Reading config.json and the checkpoint's headers, and opening a merged adapter.</param>
/// <param name="Read">Reading the weights' bytes from storage (zero when the store does not measure it, <c>ITensorStore.ReadTime</c>: then part of <paramref name="Convert"/>).</param>
/// <param name="Convert">Turning the bytes read into the layers' layout: transposing.</param>
/// <param name="Merge">Adding a merged adapter's updates to the weights (<see cref="PretrainedOptions.MergeAdapter"/>).</param>
/// <param name="Build">The rest of building the network: the weights' memory and uploads, the layers.</param>
/// <param name="Vision">Reading the vision part of a vision-language checkpoint (its encoder is built on first use, not here).</param>
/// <param name="Tokenizer">Reading the tokenizer and the chat template.</param>
/// <param name="Total">The whole load.</param>
public sealed record PretrainedLoadTimes(TimeSpan Open, TimeSpan Read, TimeSpan Convert, TimeSpan Merge, TimeSpan Build,
    TimeSpan Vision, TimeSpan Tokenizer, TimeSpan Total)
{
    /// <summary>
    /// The stages in order with their names ("open", "read", "convert", "merge", "build", "vision", "tokenizer",
    /// "total"), for a log line or a profile's stages (<see cref="ProfileRun.Stage(string, TimeSpan)"/>).
    /// </summary>
    public IReadOnlyList<(string Stage, TimeSpan Elapsed)> Stages =>
        [("open", Open), ("read", Read), ("convert", Convert), ("merge", Merge), ("build", Build), ("vision", Vision), ("tokenizer", Tokenizer), ("total", Total)];

    /// <summary>"open 0.01 s, read 1.20 s, …, total 4.90 s" (invariant culture).</summary>
    public override string ToString() =>
        string.Join(", ", Stages.Select(s => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{s.Stage} {s.Elapsed.TotalSeconds:F2} s")));
}

/// <summary>
/// A pretrained decoder-only language model read from a folder in the Hugging Face layout (config.json, safetensors
/// weights, tokenizer.json, tokenizer_config.json): the <see cref="Network"/> built from its <see cref="Spec"/>, its
/// <see cref="Tokenizer"/> and <see cref="ChatTemplate"/>. The network is an ordinary Idrak model: generate and chat with
/// it (Idrak.Text's <c>CreateGenerator</c> and <c>CreateChat</c>), fine-tune it with LoRA, save it as a package.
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

    // The registration of this model's layers as a lender of the device's memory (DeviceMemoryLenders), while it lives.
    private IDisposable? _lender;

    /// <summary>The model's config.json.</summary>
    public JsonObject Config { get; }

    /// <summary>The architecture as Idrak describes it.</summary>
    public DecoderSpec Spec { get; }

    /// <summary>The model.</summary>
    public Sequential Network { get; }

    /// <summary>The tokenizer (from tokenizer.json), or null when the folder has none.</summary>
    public ITokenizer? Tokenizer { get; }

    /// <summary>
    /// The model's own chat template (its folder's tokenizer_config.json, chat_template.jinja or chat_template.json, read by
    /// <see cref="PretrainedOptions.ChatTemplateReader"/>), or null when the model has none or no reader was handed over.
    /// </summary>
    public IChatTemplate? ChatTemplate { get; }

    /// <summary>Anything approximated while reading the model (see <see cref="PretrainedFamilies.CommonSpec(System.Text.Json.Nodes.JsonObject, List{string})"/>).</summary>
    public IReadOnlyList<string> Notes { get; }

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
    /// The vision part of a vision-language model as its family read it (<see cref="IVisionFamily"/>: the
    /// encoder it builds, its prompt format and attention rule; read and checked but not built), or null for a text-only
    /// model. <see cref="Network"/> is the text decoder alone.
    /// </summary>
    public IPretrainedVision? Vision { get; }

    // The refusal where none of `families` states `name` (the name a checkpoint calls itself by): not registered, naming
    // the names they state.
    private static NotSupportedException Unstated(IFamilyProvider? families, string name) => new(families is null
        ? $"The family '{name}' is not registered: no family was handed over (give PretrainedOptions.Family, or PretrainedOptions.Families to match its name against)."
        : $"The family '{name}' is not registered: none of the families handed over states it ({string.Join(", ", families.Families.SelectMany(f => f.Names))}).");

    /// <summary>
    /// The library's checkpoint format that opens <paramref name="path"/>, each asked in turn (its own test of the path):
    /// a .gguf file or the folder prepared from one (read through <paramref name="families"/>' GGUF mappings), a PyTorch
    /// checkpoint or a folder holding one and no safetensors, else a model folder of safetensors. The packages that load a
    /// checkpoint by its path (audio, the app services) find its format here.
    /// </summary>
    /// <param name="path">A .gguf file, the folder prepared from one, or a model folder.</param>
    /// <param name="families">The families a .gguf file is read through (null: none, and preparing a .gguf file is refused naming that).</param>
    /// <exception cref="FileNotFoundException">The path is neither a .gguf file nor a model folder.</exception>
    public static ICheckpointFormat FormatOf(string path, IFamilyProvider? families)
    {
        foreach (var format in (ReadOnlySpan<ICheckpointFormat>)[new GgufCheckpointFormat(families), new PyTorchCheckpointFormat(), SafeTensorsCheckpointFormat.Format])
        {
            if (format.CanOpen(path))
            {
                return format;
            }
        }

        throw new FileNotFoundException($"{path} is neither a .gguf file nor a model folder.", path);
    }

    /// <summary>
    /// Writes the GGUF file <paramref name="source"/> (or the folder describing it, GgufModel.Prepare) as
    /// <paramref name="destination"/> (a GGUF file) with every projection's
    /// weight and the token table written as <paramref name="weights"/> by its type's encoder, as a load with
    /// <see cref="PretrainedOptions.Weights"/> writes them (the same bytes), every other tensor and the metadata as the
    /// source holds them, beside the copy's own keys (<c>idrak.converted.*</c>): a load of the copy, with or without the same
    /// Weights, holds the converted load's bits without converting. The model is built on the CPU to convert it; below 4
    /// bits a value the weight mix's plan is the one a load takes (<see cref="WeightMixes.Default"/>: the measured plan,
    /// its probe on <see cref="Idrak.Abstraction.Device.Default"/>, every group measured unless its time is set). Returns
    /// what was written, after what the mix did.
    /// </summary>
    /// <exception cref="InvalidOperationException">No tensor was written as the type (none whose rows are whole groups of its blocks).</exception>
    public static string ConvertGguf(string source, string destination, IElementType weights, IFamilyProvider? families = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(destination);
        ArgumentNullException.ThrowIfNull(weights);
        using var model = Load(source, new PretrainedOptions
        {
            Device = Idrak.Abstraction.Device.Cpu, Families = families, Weights = weights, LazyLayers = false, WriteConvertedTo = Path.GetFullPath(destination),
        });
        string written = model.Notes.LastOrDefault(n => n.StartsWith("converted and written", StringComparison.Ordinal))
            ?? throw new InvalidOperationException($"{source}: no tensor was written as {weights.Name} (none whose rows are whole groups of its blocks), so no converted copy was written.");
        // The weight mix's plan first (made, reused, or the roles' types and why), then the copy.
        return string.Join('\n', [.. model.Notes.Where(n => n.StartsWith("measured weight plan", StringComparison.Ordinal) || n.StartsWith("weight mix", StringComparison.Ordinal)), written]);
    }

    /// <summary>
    /// Reads the model in <paramref name="folder"/> (a model folder, a .gguf file). Every weight is read from disk one
    /// tensor at a time, so the model is never held twice. Its architecture is <see cref="PretrainedOptions.Family"/>, or
    /// the family of <see cref="PretrainedOptions.Families"/> that states the name config.json gives; a vision-language
    /// checkpoint's vision part is read by the vision family of the same list stating that name.
    /// </summary>
    public static PretrainedModel Load(string folder, PretrainedOptions? options = null)
    {
        long started = Stopwatch.GetTimestamp();
        options ??= new PretrainedOptions();
        if (options.Deferred && options.MergeAdapter is not null)
        {
            throw new ArgumentException("A deferred load (PretrainedOptions.Deferred) reads float32 weights where they are placed: load without a merged adapter.", nameof(options));
        }

        var format = options.Format ?? FormatOf(folder, options.Families);
        string requested = folder;
        folder = format.Prepare(folder);                            // a .gguf file: config, tokenizer and template from its metadata

        // A GGUF source whose weights are written as another type: its converted copy in the cache read instead where one is
        // kept and valid (ConvertedCopies: keyed by the source's identity, the type, the encoder's version and the weight mix
        // with its plan), else the copy this load makes kept there after it (ComputeResources.ConvertedCacheBytes 0: none).
        string? convertedKey = null, convertedPath = null, convertedReused = null;
        // How each matrix takes its type: a measured plan made (or read from the plans kept) before anything else is read.
        var mix = options.Weights is null ? null : options.WeightMix ?? WeightMixes.Default;
        var planNotes = new List<string>();
        if (mix is WeightMixes.IPlannedMix toPlan && options.Weights is { } asked && !options.Deferred)
        {
            mix = toPlan.Planned(measured => WeightProbe.Plan(measured, requested, folder, format, asked, options, planNotes));
        }

        if (options.Weights is { } writes && format is GgufCheckpointFormat && !options.Deferred && options.KeepsConvertedCopy
            && (options.WriteConvertedTo is not null || ComputeResources.ConvertedCacheBytes is not 0))
        {
            string source = GgufModel.SourceOf(folder);
            using (var sourceFile = GgufFile.Open(source))
            {
                convertedKey = ConvertedCopies.Key(sourceFile, writes, mix!);
            }

            convertedPath = options.WriteConvertedTo ?? ConvertedCopies.PathOf(source, writes, convertedKey);
            if (options.WriteConvertedTo is null && ConvertedCopies.Reuse(convertedPath, convertedKey) is { } reused)
            {
                folder = ((GgufCheckpointFormat)format).PrepareBeside(reused, folder);
                (convertedReused, convertedKey) = (reused, null);
            }
        }

        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(folder, "config.json")))!.AsObject();
        string name = options.Architecture ?? (string?)config["architectures"]?[0]
            ?? throw new InvalidDataException("config.json names no architecture; pass PretrainedOptions.Architecture.");
        // The family stating the checkpoint's name: the families handed over walked here, where the name comes in, each
        // family's own names compared.
        var architecture = options.Family ?? options.Families?.Families.FirstOrDefault(f => f.Names.Contains(name, StringComparer.Ordinal)) ?? throw Unstated(options.Families, name);
        // A vision-language checkpoint (one with a vision_config) is read by its own vision family, the one of the families
        // handed over that states the same name (walked the same way).
        var visionFamilies = options.Families?.VisionFamilies ?? [];
        var visionFamily = config["vision_config"] is JsonObject
            ? visionFamilies.FirstOrDefault(f => f.Names.Contains(name, StringComparer.Ordinal)) ?? throw EncoderCheckpoints.Unstated(visionFamilies, f => f.Names, name, "vision")
            : null;

        using var reader = format.Open(folder);
        if (architecture is ICheckpointFittedArchitecture fitted)
        {
            architecture = fitted.ForCheckpoint(reader.Names.ToHashSet(StringComparer.Ordinal));     // the naming this checkpoint uses
        }

        var notes = new List<string>(planNotes);
        if (convertedReused is not null)
        {
            notes.Add($"converted copy reused: {convertedReused}.");
        }

        var spec = architecture.Spec(config, notes);
        int maxPositions = Math.Min(options.MaxPositions ?? spec.MaxPositions, spec.MaxPositions);
        // Each matrix counted as the load holds it: the type its mix gives it (AutoWeights' placements).
        var held = HeldWeights.For(spec, architecture, reader, options.Weights, mix);

        // The weight placement (plan 37, W1): on a device other than the CPU, where the layers go when the model may not fit:
        // the one handed over, else the one IDRAK_WEIGHT_PLACEMENT names (the library's placements walked here, where the
        // variable's text comes in, each placement's own name compared), else auto.
        var placementTarget = options.Device ?? Idrak.Abstraction.Device.Default;
        IWeightPlacement? placement = null;
        if (!options.Deferred && placementTarget.Type != DeviceType.Cpu)
        {
            placement = options.WeightPlacement;
            if (placement is null && Environment.GetEnvironmentVariable(WeightPlacements.PlacementVariable) is { Length: > 0 } placementName)
            {
                placement = WeightPlacements.All.FirstOrDefault(p => p.Name.Equals(placementName.Trim(), StringComparison.OrdinalIgnoreCase))
                    ?? throw new ArgumentException($"{WeightPlacements.PlacementVariable} {placementName}: no weight placement has that name ({string.Join(", ", WeightPlacements.All.Select(p => p.Name))}).");
            }

            placement ??= new WeightPlacements.AutoPlacement();
        }

        bool mayLeaveDevice = placement is not null and not WeightPlacements.DevicePlacement;

        // The experts' placement (plan 37, R1): where a mixture-of-experts model's experts live, decided before the layers'
        // placement, which then counts only the experts kept on the device.
        ExpertPlan? expertPlan = null;
        int loadContext = Math.Min(options.AutoWeightsContext ?? options.MaxPositions ?? AutoWeights.DefaultContext, spec.MaxPositions);
        ExpertPlacementRequest? expertRequest = null;
        bool expertsMayMove = false;                                       // the experts' placement automatic: the host's room may trade them
        if (spec.Experts > 0 && !options.Deferred && architecture is not INetworkBuildingArchitecture)
        {
            // The experts and the rest counted as the checkpoint holds them (each matrix at its stored type, or the type the
            // weights are written as), so the device keeps as many experts as its room holds at their real size.
            expertRequest = AutoWeights.ExpertRequest(spec, loadContext, placementTarget, options.AutoWeightsBudget ?? placementTarget.Backend.AvailableMemory(),
                options.DeviceExpertBytes ?? ExpertPlacements.DefaultCacheBytes, options.ColdExpertsOnCpu ?? ExpertPlacements.DefaultColdOnCpu, options.AutoWeightsHeadroom,
                reader, held);
            // The one handed over, else the one IDRAK_MOE_EXPERTS names (the library's placements walked here, where the
            // variable's text comes in, each placement's own name compared), else auto.
            var expertPlacement = options.ExpertPlacement;
            if (expertPlacement is null && Environment.GetEnvironmentVariable(ExpertPlacements.PlacementVariable) is { Length: > 0 } expertsName)
            {
                expertPlacement = ExpertPlacements.All.FirstOrDefault(p => p.Name.Equals(expertsName.Trim(), StringComparison.OrdinalIgnoreCase))
                    ?? throw new ArgumentException($"{ExpertPlacements.PlacementVariable} {expertsName}: no expert placement has that name ({string.Join(", ", ExpertPlacements.All.Select(p => p.Name))}).");
            }

            expertPlan = (expertPlacement ?? new ExpertPlacements.AutoPlacement()).Place(expertRequest);
            expertsMayMove = expertPlacement is null or ExpertPlacements.AutoPlacement or ExpertPlacements.OffloadPlacement && expertRequest.CacheBytes is null;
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
            int context = loadContext;
            var request = AutoWeights.PlacementRequest(spec, context, placementTarget, options.AutoWeightsBudget ?? placementTarget.Backend.AvailableMemory(),
                options.DeviceLayers ?? WeightPlacements.DefaultDeviceLayers, options.AutoWeightsHeadroom, reader, held);
            // A device layer's cache as the run is to hold it (the layout it generates with; auto: the gate's choice foreseen).
            var (layerCache, cacheSaid) = AutoWeights.LayerCache(spec, context, request, options.AutoWeightsCacheLayout ?? Idrak.Abstraction.Generation.KeyValueLayouts.DefaultLayout);
            request = request with
            {
                Staging = options.StageOffloadedWeights ?? WeightPlacements.DefaultStaging,
                PromptRows = options.PlacementPromptRows ?? WeightPlacements.DefaultPromptRows,
                LayerCacheBytes = layerCache,
            };
            // Short of room for every layer: the models already on the device may lend it (ComputeResources.LendDeviceMemory,
            // off by default; a budget given is not the device's free memory, and experts placed apart size themselves).
            if (!request.Fits && options.AutoWeightsBudget is null && expertPlan is not { Offload: true } && request.AvailableBytes is { } free
                && DeviceMemoryLenders.MakeRoom(placementTarget, request.FixedBytes + request.WorkingBytes + (long)request.Layers * (request.LayerBytes + request.LayerCacheBytes) - free,
                    name) is > 0 and var lent)
            {
                request = request with { AvailableBytes = placementTarget.Backend.AvailableMemory() };
                notes.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"placement: the models on {placementTarget} lent {lent / 1e6:F0} MB for {name} ({free / 1e6:F0} MB were free; ComputeResources.LendDeviceMemory)."));
            }

            long wholeLayerBytes = request.LayerBytes;                     // every expert's, as held
            if (expertPlan is { Offload: true } && expertRequest is not null)
            {
                // A layer holds only the experts kept on the device: the others live in system memory (their bytes as the
                // layer's are counted, as held: ExpertRequest's stored count).
                request = request with { LayerBytes = AutoWeights.LayerBytesBeside(request.LayerBytes, expertRequest, expertPlan.DeviceExperts, spec.Layers) };
                // The working memory's headroom of the weights the device then holds, not of the experts left in system memory.
                request = request with
                {
                    WorkingBytes = AutoWeights.PlacementWorkingBytes(spec, request.FixedBytes + (long)spec.Layers * request.LayerBytes,
                        options.AutoWeightsHeadroom),
                };
            }

            plan = placement.Place(request);
            // What it was decided from, said on its line (the free memory then, the reserve, the weights, caches and working memory).
            plan = plan with { Inputs = AutoWeights.PlacementInputs(spec, request, options.AutoWeightsBudget is not null, cacheSaid) };
            if (expertPlan is { Offload: true })
            {
                // A layer's bytes are those beside the experts kept in system memory: said, so the weights read as the device's.
                plan = plan with { Inputs = $"{plan.Inputs}; a layer's bytes with {expertPlan.DeviceExperts} of its {spec.Experts} experts on the device, the rest in system memory" };
            }
            placedRequest = request;
            if (plan.Split && architecture is INetworkBuildingArchitecture)
            {
                notes.Add($"placement {plan.Placement}: {name} builds its own network, which is not split; every layer stays on {placementTarget}.");
                plan = plan with { DeviceLayers = plan.Layers, Reason = $"every layer on {placementTarget} ({name} builds its own network)" };
            }
            else if (!plan.Stream)
            {
                // The host's room holds what it is charged with: the device's planned bytes times the share of them the
                // platform charges the host's commit (Backend.DeviceCommitShare, measured), and the host's own copies of the
                // weights it keeps; else the device keeps fewer experts, then fewer layers (a weight read in place on the host
                // copies nothing), and where nothing fits both the load refuses before any weight is read.
                bool layersMayMove = mayLeaveDevice && request.DeviceLayers is null;
                int experts0 = expertPlan is { Offload: true } ? expertPlan.DeviceExperts : spec.Experts;
                var (layerCopy, expertCopy) = AutoWeights.HostCopies(spec, reader, held, expertRequest?.ExpertLayers ?? 0);
                long LayerAt(int deviceExperts) => expertRequest is not null && deviceExperts < spec.Experts
                    ? AutoWeights.LayerBytesBeside(wholeLayerBytes, expertRequest, deviceExperts, spec.Layers) : wholeLayerBytes;
                long DeviceBytes(int layers, int deviceExperts) => request.FixedBytes + request.WorkingBytes + layers * (LayerAt(deviceExperts) + request.LayerCacheBytes);
                long HostExperts(int layers, int deviceExperts) => expertRequest is null ? 0
                    : ((long)(spec.Layers - layers) * spec.Experts + (long)layers * (spec.Experts - deviceExperts)) * expertRequest.ExpertLayers / Math.Max(1, spec.Layers);
                long HostCopies(int layers, int deviceExperts) => (spec.Layers - layers) * layerCopy + HostExperts(layers, deviceExperts) * expertCopy;
                double share = placementTarget.Backend.DeviceCommitShare;
                long hostAvailable = Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailable(), hostReserve = Idrak.Abstraction.Devices.Cpu.CpuBackend.HostReserve(0);
                long room = Math.Max(0, hostAvailable - hostReserve);
                plan = plan with
                {
                    Inputs = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"{plan.Inputs}; the host's room {AutoWeights.Gigabytes(room)} ({AutoWeights.Gigabytes(hostAvailable)} available less a reserve of {AutoWeights.Gigabytes(hostReserve)}), charged {share:0.##} of the device's bytes"),
                };
                var fit = AutoWeights.FitHost(room, share, DeviceBytes, HostCopies, plan.DeviceLayers, experts0, layersMayMove, expertsMayMove && expertRequest is not null);
                if (fit is not { } kept)
                {
                    throw new ResourceLimitExceededException(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"{placementTarget} and the host cannot hold {name} together: the host has {AutoWeights.Gigabytes(room)} left for what it is charged with, and the weights it would keep as copies of its own take {AutoWeights.Gigabytes(HostCopies(plan.DeviceLayers, experts0))} beside {share:0.##} of the device's {AutoWeights.Gigabytes(DeviceBytes(plan.DeviceLayers, experts0))}, the share of its memory charged to the host (ComputeResources.DeviceCommitShare, IDRAK_DEVICE_COMMIT_SHARE; the host's reserve: ComputeResources.HostMemoryReserve, IDRAK_HOST_MEMORY_RESERVE_MB)."));
                }

                if (kept.DeviceExperts != experts0 && expertPlan is not null && expertRequest is not null)
                {
                    expertPlan = expertPlan with
                    {
                        Offload = true,
                        DeviceExperts = kept.DeviceExperts,
                        Reason = $"{kept.DeviceExperts} of {spec.Experts} experts a layer on {placementTarget}, the rest on the host so the device's memory charged to the host fits ({share:0.##} of its bytes; the host's room {AutoWeights.Gigabytes(room)})",
                    };
                    notes.Add($"experts {expertPlan}.");
                    request = request with { LayerBytes = LayerAt(kept.DeviceExperts) };
                    placedRequest = request;
                }

                if (kept.DeviceLayers != plan.DeviceLayers)
                {
                    plan = plan with
                    {
                        DeviceLayers = kept.DeviceLayers,
                        Reason = $"{kept.DeviceLayers} of {spec.Layers} layers on {placementTarget}, {spec.Layers - kept.DeviceLayers} kept on the host so the device's memory charged to the host fits ({share:0.##} of its bytes; the host's room {AutoWeights.Gigabytes(room)})",
                    };
                }
            }

            if (plan.Split || plan.Stream)
            {
                notes.Add($"placement {plan}.");
            }

            if (plan.Stream)
            {
                ComputeResources.OffloadToHostMemory = true;                  // today's staging (IMemoryOffload) holds what does not fit
                if (placementTarget.Backend.Offload is { } offload)
                {
                    Offloading.ReadInPlace(offload, !plan.Staged, !plan.PromptStaged);   // staged, or read in place by a decoding step and a prompt's pass, as measured
                }
            }
        }

        using var adapter = options.MergeAdapter is { } adapterFolder ? new AdapterMerge(adapterFolder) : null;
        // W2: layers built on first use (the checkpoint kept open for them), and layers following the memory at step boundaries.
        bool buildsOwnNetwork = architecture is INetworkBuildingArchitecture;
        bool lazy = (options.LazyLayers ?? WeightPlacements.DefaultLazy) && !options.Deferred && options.MergeAdapter is null && !buildsOwnNetwork;
        // A converted copy is written from the tensors this build converts (every one of them made now: not a lazy build,
        // nor a merged adapter's, whose weights are not the checkpoint's).
        bool keepConverted = convertedKey is not null && !lazy && options.MergeAdapter is null && reader is GgufModel.GgufTensors;
        if (convertedKey is not null && !keepConverted)
        {
            notes.Add($"converted copy not kept: {(lazy ? "a lazy build converts each layer at its first use" : "a merged adapter's weights are not the checkpoint's")}.");
        }

        var weights = new CheckpointWeights(reader, architecture) { Adapter = adapter, Deferred = options.Deferred, Progress = LoadProgress.Of(reader, options.Progress), Writes = options.Weights,
            Mix = mix, Converted = keepConverted ? [] : null };
        weights.Progress?.Begin();
        var buildDevice = options.Deferred ? DeferredTensors.Device : options.Device;
        if ((options.LazyLayers ?? WeightPlacements.DefaultLazy) && !lazy)
        {
            notes.Add("lazy layers: this load reads every layer now (a deferred load, a merged adapter, or a family that builds its own network).");
        }

        bool follow = placement is not null && placedRequest is not null && plan is { Stream: false } && mayLeaveDevice && !buildsOwnNetwork
            && placedRequest.DeviceLayers is null && (options.FollowMemory ?? WeightPlacements.DefaultGrow);
        var lazyReader = lazy ? format.Open(folder) : null;
        var buildWeights = lazyReader is not null ? new CheckpointWeights(lazyReader, architecture) { Writes = options.Weights, Mix = mix } : weights;
        // A layer the device cannot hold as it is built goes to the host with those after it (DecoderBuilder): the plan then
        // says the layers the device holds, and why.
        (int Layers, string Why)? fell = null;
        var buildOptions = new DecoderBuildOptions { Device = buildDevice, DeviceLayers = plan is { Split: true } ? plan.DeviceLayers : null,
            LazyLayers = lazy, Experts = expertPlan, LazyExperts = lazy, FollowMemory = follow ? (placement!, placedRequest!) : null, MaxPositions = maxPositions,
            Fell = (layers, why) => fell = (layers, why) };
        long building = Stopwatch.GetTimestamp();
        var fileTime = reader.ReadTime;
        Sequential network;
        using ((buildDevice ?? Idrak.Abstraction.Device.Default).Backend.LongLivedAllocations())
        using (options.Deferred ? DeferredTensors.Build() : null)
        {
            // The weights live as long as the model: the device may place them together (Backend.LongLivedAllocations).
            network = architecture is INetworkBuildingArchitecture ownNetwork
                ? ownNetwork.Build(new PretrainedBuildContext(config, spec, weights, reader, buildOptions, notes)) switch
                {
                    null => throw new InvalidOperationException($"The architecture '{name}' built no network."),
                    Sequential built => built,
                    var layers => new Sequential(layers) { Name = "decoder" },
                }
                : spec.Build(buildWeights, buildOptions);
        }

        // The experts' caches sized by the room measured now: the weights beside them are on the device, so what is left
        // beside the run's working memory (its caches, a prompt's pass, the headroom of what the device holds) is theirs.
        if (expertPlan is { Offload: true } && expertRequest is { CacheBytes: null } && !lazy && buildDevice is { Type: not DeviceType.Cpu } expertsDevice)
        {
            PlaceExpertCaches(network, expertsDevice, spec, loadContext, options.AutoWeightsHeadroom, notes);
        }

        long buildEnded = Stopwatch.GetTimestamp();
        fileTime = reader.ReadTime - fileTime;
        if (keepConverted && weights.Converted is { Count: > 0 } converted && reader is GgufModel.GgufTensors gguf)
        {
            // The converted copy written now, before any tensor moves (an expert's cache copies them in as it runs).
            try
            {
                notes.Add(ConvertedCopies.Keep(gguf, options.Weights!, convertedKey!, convertedPath!, converted, bounded: options.WriteConvertedTo is null));
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException && options.WriteConvertedTo is null)
            {
                notes.Add($"converted copy not kept: {e.Message}");           // the load goes on: the cache is only a saving
            }
        }

        var vision = visionFamily?.Read(new VisionCheckpoint(name, config, reader, folder, () => format.Open(folder), notes));
        long visionRead = Stopwatch.GetTimestamp();
        if (vision is not null)
        {
            weights.Used.UnionWith(vision.StoredTensors);
        }

        // The parts stored beside the decoder (an audio encoder): each part handed over asked whether the config has it.
        var partTensors = new List<(string Kind, IReadOnlySet<string> Owned)>();   // by kind (a later part of a kind over an earlier), walked
        var partsRead = new List<IModelPart>();
        foreach (var part in options.ModelParts)
        {
            if (part.In(config))
            {
                var owned = part.StoredTensors(new ModelPartCheckpoint(name, config, reader, folder, () => format.Open(folder), notes));
                PartTensorNames.Put(partTensors, part.Kind, owned);
                weights.Used.UnionWith(owned);
                partsRead.Add(part);
            }
        }

        var unused = lazy ? new List<string>() : reader.Names.Where(k => !weights.Used.Contains(k) && !k.EndsWith("rotary_emb.inv_freq", StringComparison.Ordinal)).ToList();
        if (unused.Count > 0)
        {
            notes.Add($"{unused.Count} checkpoint tensors were not used (for example {string.Join(", ", unused.Take(3))}).");
        }

        // A vision part's and the other parts' trained modules (modules_to_save) are kept beside the merged weights, for
        // CreateVisionEncoder and OpenPart.
        var partStored = PartTensorNames.Names(partTensors.Select(p => p.Owned));
        adapter?.CheckModulesToSave([.. vision?.StoredTensors ?? Enumerable.Empty<string>(), .. partStored]);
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
        var template = options.ChatTemplateReader?.Read(new ChatTemplateRequest(folder, tokenizer) { ToolCallFormats = options.Families?.ToolCallFormats ?? [] });   // the folder's own file
        long tokenized = Stopwatch.GetTimestamp();
        var model = new PretrainedModel(folder, config, spec, network, tokenizer, template, notes, maxPositions, architecture,
            options.Device ?? Idrak.Abstraction.Device.Default, vision);
        foreach (var (stored, value) in visionTensors ?? [])
        {
            model._vision[stored] = value;
        }

        foreach (var (kind, owned) in partTensors)
        {
            PartTensorNames.Put(model._partTensors, kind, owned);
        }

        model._modelParts.AddRange(partsRead);

        foreach (var (stored, value) in partTrained ?? [])
        {
            model._parts[stored] = value;
        }

        model._loadBytes = reader.BytesRead;
        model._format = format;
        if (fell is { } fallen)
        {
            var planned = plan ?? new WeightPlan(placement?.Name ?? WeightPlacements.Auto, spec.Layers, spec.Layers, false, "");
            plan = planned with { DeviceLayers = fallen.Layers, Reason = $"{fallen.Layers} of {spec.Layers} layers on {placementTarget}, {spec.Layers - fallen.Layers} computed by the CPU: {fallen.Why}" };
            notes.Add($"placement {plan}.");
        }

        model.Placement = plan;
        model.ExpertPlacement = expertPlan;
        if (ComputeResources.LendDeviceMemory && placedRequest is not null && placementTarget.Type != DeviceType.Cpu
            && model.Network.Children().Select(m => m switch { DecoderBlock b => b.Layers, LazyLayer l => l.Layers, _ => null }).FirstOrDefault(l => l is { Follows: not null }) is { } lending)
        {
            // With lending on at load, layers that follow the memory can lend the device's memory to a later load
            // (DeviceMemoryLenders, which holds them weakly), at the cost the readings measured where they did.
            model._lender = DeviceMemoryLenders.Register(new LayersLender(lending, name, placedRequest.LayerBytes + placedRequest.LayerCacheBytes, LayersLender.CostOf(placedRequest)));
        }
        model._lazyReader = lazyReader;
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
                model.BindDeferred(format.Open(folder));            // a store of its own, kept while the model lives
            }
            catch
            {
                model.Dispose();
                throw;
            }
        }

        // The store's file time (when it measures it) apart from the rest of its reads; what the build did besides reading,
        // and merging is the weights' uploads and the layers.
        var read = fileTime ?? TimeSpan.Zero;
        var others = Stopwatch.GetElapsedTime(building, buildEnded) - weights.ReadTime - weights.MergeTime;
        model.LoadTimes = new PretrainedLoadTimes(Stopwatch.GetElapsedTime(started, building), read, Max(weights.ReadTime - read), weights.MergeTime,
            Max(others), Stopwatch.GetElapsedTime(buildEnded, visionRead), Stopwatch.GetElapsedTime(tokenizing, tokenized),
            Stopwatch.GetElapsedTime(started));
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
    /// other: it runs, chats, serves, tunes and trains (plan 19).
    /// </summary>
    /// <exception cref="NotSupportedException">No family of <see cref="CreateOptions.Families"/> states the architecture's name; or it cannot be written from a spec, or cannot hold this spec.</exception>
    /// <exception cref="ArgumentException">The tokenizer is larger than the vocabulary, or a named token is not in it.</exception>
    /// <exception cref="IOException">The folder holds files and <see cref="CreateOptions.Overwrite"/> is off.</exception>
    public static PretrainedModel Create(string folder, DecoderSpec spec, string architecture, ModelFiles files, CreateOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(files);
        options ??= new CreateOptions();
        // The families handed over walked where the architecture's name comes in, each family's own names compared.
        var family = options.Families?.Families.FirstOrDefault(f => f.Names.Contains(architecture, StringComparer.Ordinal)) ?? throw Unstated(options.Families, architecture);
        var write = family is IConfigWritingArchitecture writing ? writing : throw new NotSupportedException(
            $"Architecture '{architecture}' cannot be written from a spec (it reads checkpoints only); choose one that can.");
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
        foreach (var (kind, partDescription) in options.Parts ?? OrderedNames<JsonObject>.Empty)
        {
            var made = PartOfKind(options.ModelParts, kind).Create(new ModelPartRequest(architecture, partDescription, spec.Dim, tokenizer, options.Seed));
            foreach (var (key, value) in made.Config)
            {
                config[key] = value?.DeepClone();
            }

            parts.Add(made);
        }

        CreatedVision? vision = null;
        if (options.Vision is { } description)
        {
            var visionFamilies = options.Families?.VisionFamilies ?? [];
            var visionFamily = visionFamilies.FirstOrDefault(f => f.Names.Contains(architecture, StringComparer.Ordinal))
                ?? throw EncoderCheckpoints.Unstated(visionFamilies, f => f.Names, architecture, "vision");
            vision = visionFamily.Create(description, spec.Dim, tokenizer, options.Seed);
            foreach (var (key, value) in vision.Config)
            {
                config[key] = value?.DeepClone();
            }
        }

        config["architectures"] = new JsonArray((JsonNode)architecture);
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
            var format = FormatOf(decoderFolder, options.Families);
            decoderFolder = format.Prepare(decoderFolder);
            var decoderConfig = JsonNode.Parse(File.ReadAllText(Path.Combine(decoderFolder, "config.json")))!.AsObject();
            string decoderArchitecture = (string?)decoderConfig["architectures"]?[0] ?? throw new InvalidDataException($"{decoderFolder}/config.json names no architecture.");
            var decoderFamily = options.Families?.Families.FirstOrDefault(f => f.Names.Contains(decoderArchitecture, StringComparer.Ordinal))
                ?? throw Unstated(options.Families, decoderArchitecture);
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
            network = spec.Build(new CheckpointWeights(reader, fitted), new DecoderBuildOptions { Device = cpu });
        }
        else
        {
            network = spec.Build(options: new DecoderBuildOptions { Device = cpu, Seed = options.Seed, InitStd = options.InitStd });
        }

        using (var drawn = new PretrainedModel(folder, config, spec, network, tokenizer, null, [], spec.MaxPositions, family, cpu, null))
        {
            var extra = (vision?.Tensors ?? []).Concat(parts.SelectMany(p => p.Tensors));
            drawn.WriteTensors(folder, extra.Select(t => SafeTensorsEntry.Float32(t.Name, t.Shape, () => t.Values)));
        }

        foreach (var (name, text) in (vision?.Files ?? OrderedNames<string>.Empty).Concat(parts.SelectMany(p => p.Files)))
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

        return Load(folder, new PretrainedOptions { Device = options.Device, Families = options.Families, ChatTemplateReader = options.ChatTemplateReader, ModelParts = options.ModelParts });
    }

    /// <summary>
    /// The sampling the model's makers recommend (its generation_config.json: temperature, top_p, top_k, min_p,
    /// repetition_penalty, do_sample; a GGUF file's general.sampling keys, written there when the file is prepared), or
    /// null when the folder has none. The generators made from the model carry it (<c>TextGenerator.RecommendedSampling</c>);
    /// an app lays it under its explicit values with <see cref="Abstraction.Generation.SamplingSettings.Resolve"/>.
    /// </summary>
    public Abstraction.Generation.SamplingSettings? RecommendedSampling { get; private set; }

    /// <summary>
    /// Where the load placed the decoder's layers (<see cref="PretrainedOptions.WeightPlacement"/>): on the device, split with
    /// the CPU (which layers compute where) or streamed from system memory, with what was measured; null on the CPU.
    /// </summary>
    public WeightPlan? Placement { get; private set; }

    /// <summary>
    /// Where the load placed a mixture-of-experts model's experts (<see cref="PretrainedOptions.ExpertPlacement"/>, plan 37
    /// R1): every one on the device, or the most used in a device cache and the rest in system memory, with what was
    /// measured; null for a model without experts. Each layer's cache is its <c>MixtureOfExperts.Cache</c>, and what they
    /// did is <see cref="Layers.ExpertTraffic"/>.
    /// </summary>
    public ExpertPlan? ExpertPlacement { get; private set; }

    /// <summary>Where the time of <see cref="Load"/> went, by stage (read, convert, upload, adapter merge, tokenizer, …).</summary>
    public PretrainedLoadTimes LoadTimes { get; private set; } = new(default, default, default, default, default, default, default, default);

    // The format the model was loaded by (its folder opened again through it).
    private ICheckpointFormat? _format;

    // The format the folder is opened by again: the one it was loaded by, else the library's that opens it.
    private ICheckpointFormat Format => _format ??= FormatOf(Folder, null);

    // The trained vision tensors (a vision part's fine-tuned modules), by their checkpoint names, in the checkpoint's layout.
    private readonly Dictionary<string, (int[] Shape, float[] Values)> _vision = new(StringComparer.Ordinal);

    // The parts stored beside the decoder (ModelParts), by kind in the order read: the checkpoint tensors each owns (a few, walked).
    private readonly List<(string Kind, IReadOnlySet<string> Owned)> _partTensors = [];

    // The kinds of the parts read, in their order.
    private IEnumerable<string> PartKinds => _partTensors.Select(p => p.Kind);

    // The parts the model was read with (PretrainedOptions.ModelParts that its config has), in their order.
    private readonly List<IModelPart> _modelParts = [];

    // The part of `kind` among `parts`, each asked by its own Kind.
    // The caches of the experts placed apart on `device` sized once by the room the device has now, after the build: the
    // free memory beside the run's working memory (AutoWeights.WorkingBytes of the bytes the device holds besides the
    // experts' caches), each expert with the headroom of its own bytes. The load's count from the checkpoint plans the
    // build; this measures what the build left (the device's own rounding, what it holds that the count does not know).
    private static void PlaceExpertCaches(Sequential network, Device device, DecoderSpec spec, int context, double headroom, List<string> notes)
    {
        var caches = network.Descendants().OfType<MixtureOfExperts>().Select(m => m.Cache).OfType<ExpertCache>().Where(c => c.Device == device && c.Host != device).ToList();
        if (caches.Count == 0 || caches[0].ExpertBytes <= 0 || device.Backend.AvailableMemory() is not { } free)
        {
            return;
        }

        long resident = caches.Sum(c => (long)c.Resident * c.ExpertBytes);
        long held = Math.Max(0, device.Backend.GetMemoryUsage().InUse - resident);
        long working = AutoWeights.WorkingBytes(spec, context, held, headroom);
        double each = (double)caches.Count * caches[0].ExpertBytes * (1 + Math.Max(0, headroom));
        int capacity = (int)Math.Clamp((free + resident - working) / each, 1, spec.Experts);
        foreach (var cache in caches)
        {
            cache.Place(capacity);
        }

        notes.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"experts' caches placed by the room measured after the build: {capacity} of {spec.Experts} a layer on {device} ({AutoWeights.Gigabytes(free + resident)} beside {AutoWeights.Gigabytes(held)} held and {AutoWeights.Gigabytes(working)} of working memory)."));
    }

    private static IModelPart PartOfKind(IReadOnlyList<IModelPart> parts, string kind)
    {
        foreach (var part in parts)
        {
            if (string.Equals(part.Kind, kind, StringComparison.Ordinal))
            {
                return part;
            }
        }

        throw new NotSupportedException($"The model part '{kind}' is not registered (the parts handed over: {(parts.Count == 0 ? "none" : string.Join(", ", parts.Select(p => p.Kind)))}).");
    }

    // The parts' trained tensors (a training run's kept encoder and projector), by their checkpoint names and layout.
    private readonly Dictionary<string, (int[] Shape, float[] Values)> _parts = new(StringComparer.Ordinal);

    /// <summary>
    /// The kinds of the parts stored beside the decoder that an <see cref="IModelPart"/> read ("audio"): their
    /// tensors count as used, every save carries them, and <see cref="OpenPart"/> opens each as a soft-part source.
    /// </summary>
    public IReadOnlyCollection<string> Parts => [.. PartKinds];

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
            if (!_partTensors.Any(p => p.Owned.Contains(name)))
            {
                throw new ArgumentException($"'{name}' is not a tensor of the model's parts ({(_partTensors.Count == 0 ? "it has none" : string.Join(", ", PartKinds))}).", nameof(tensors));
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
    public ITrainableSoftParts OpenPart(string kind, Device? device = null, IFeatureCache? cache = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(kind);
        if (!PartKinds.Contains(kind, StringComparer.Ordinal))
        {
            throw new InvalidOperationException($"The model has no '{kind}' part ({(_partTensors.Count == 0 ? "none" : string.Join(", ", PartKinds))}).");
        }

        var part = PartOfKind(_modelParts, kind);                          // the part the model was read with
        var format = Format;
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
    /// (<see cref="IVisionTuningPart.PartsOf"/>) are named in <see cref="VisionEncoderOptions.TrainedParts"/>. Dispose it
    /// when done.
    /// </summary>
    /// <exception cref="InvalidOperationException">The model has no vision part.</exception>

    /// <exception cref="InvalidDataException">A trained vision tensor fits no part the family offers.</exception>
    public IVisionEncoder CreateVisionEncoder(VisionEncoderOptions? options = null)
    {
        var vision = Vision ?? throw new InvalidOperationException("The model has no vision part (a text-only checkpoint): it reads no images.");
        options ??= new VisionEncoderOptions();
        if (options.Device is null)
        {
            options = options with { Device = Device };
        }

        // The parts the trained tensors belong to.
        if (_vision.Count > 0 && vision is IVisionTuningPart parts)
        {
            options = options with { TrainedParts = [.. options.TrainedParts.Union(parts.PartsOf(_vision.Keys), StringComparer.OrdinalIgnoreCase)] };
        }

        IVisionEncoder encoder;
        using (options.Device!.Backend.LongLivedAllocations())                  // the encoder's weights live as long as it
        {
            encoder = vision.CreateEncoder(options);
        }

        if (_vision.Count == 0)
        {
            return encoder;
        }

        try
        {
            var tuning = vision as IVisionTuningPart
                ?? throw new InvalidDataException($"The model carries {_vision.Count} trained vision tensors, but the vision family {vision.Family} offers no trainable parts.");
            ImportVision(tuning, encoder);
            return encoder;
        }
        catch
        {
            encoder.Dispose();
            throw;
        }
    }

    private void ImportVision(IVisionTuningPart tuning, IVisionEncoder encoder)
    {
        // The trained tensors by name in the order kept (IVisionTuningPart.Import's table), the names it took sorted once.
        var tensors = new OrderedNames<Tensor>(_vision.Select(p => KeyValuePair.Create(p.Key, Tensor.From(p.Value.Values, p.Value.Shape, Idrak.Abstraction.Device.Cpu))));
        try
        {
            string[] taken = [.. tuning.Import(encoder, tensors)];
            Array.Sort(taken, StringComparer.Ordinal);
            var left = _vision.Keys.Where(k => Array.BinarySearch(taken, k, StringComparer.Ordinal) < 0).Order(StringComparer.Ordinal).ToList();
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
        string[] names = [.. targets ?? NetworkParts.AdapterTargets];        // a few projections' names, walked
        Func<IAdaptableLinear, bool> chosen = l => l.Name is { } name && names.Contains(name, StringComparer.Ordinal) && l is not ITiedWeights { WeightsOf: not null };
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

    // The store a deferred model's tensors are read from (plan 23, C8b), and the bytes the load itself read.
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
    /// architecture's (<see cref="IPretrainedArchitecture.TensorName"/>), so this holds for any family.
    /// </summary>
    public IReadOnlyList<StoredTensor> StoredTensors()
    {
        var tensors = new List<StoredTensor>();
        // A weight kept as stored ([out, in] as its checkpoint holds it) is written in that layout; a float32 one as the family transposes it.
        void Add(string name, Tensor tensor, float added, bool asStored)
        {
            string stored = CheckpointName(name);
            bool transposed = !asStored && Architecture.Transposed(name) && tensor.Rank == 2;
            tensors.Add(new StoredTensor(stored, transposed ? [tensor.Shape[1], tensor.Shape[0]] : [.. tensor.Shape], tensor, transposed, added));
        }

        foreach (var (path, module) in NamedModules())
        {
            if (module is INamedWeights named)
            {
                // A norm's gain kept as stored with its converter's offset in it (RMSNorm.Added): written as the family's gain.
                float added = module is RMSNorm norm ? norm.Added : 0f;
                foreach (var (name, tensor) in named.NamedWeights())
                {
                    Add($"{path}.{name}", tensor, added, module is Linear { Stored: { } kept } && ReferenceEquals(kept, tensor));
                }
            }
        }

        return tensors;
    }

    // A deferred build's tensors given their places in the checkpoint: every parameter must have one.
    private void BindDeferred(ITensorStore store)
    {
        _source = store;
        foreach (var stored in StoredTensors())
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

            // Its placeholders are float32 values read where they are placed: a tensor stored in another type, or with an
            // offset its layer applies at use, is refused, never widened or folded.
            if (store.TypeOf(name).Native != NativeKind.Float32 || store.AddedOffset(name) != 0)
            {
                throw new InvalidDataException($"A deferred load places float32 values; '{name}' is stored as {store.TypeOf(name).Name}"
                    + $"{(store.AddedOffset(name) != 0 ? $" with {store.AddedOffset(name)} added" : "")}, which it never widens or folds in: load the model whole.");
            }

            DeferredTensors.SetSource(stored.Tensor, name, values => (transposed ? store.ReadTransposed(name) : store.Read(name)).AsSpan(0, values.Length).CopyTo(values));
        }

        // A weight kept as stored is a buffer, not a parameter (Linear.Buffers): every typed one still deferred must have its
        // source too, never read as zeros.
        if (Network.Parameters().Concat(Network.Buffers().Where(b => b.Storage.Typed)).FirstOrDefault(p => DeferredTensors.IsDeferred(p) && DeferredTensors.SourceOf(p) is null) is { } unread)
        {
            var owner = NamedModules().FirstOrDefault(m => m.Module.Parameters().Concat(m.Module.Buffers()).Any(q => ReferenceEquals(q, unread)));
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
    /// </summary>
    public void SaveAdapter(string folder)
    {
        Directory.CreateDirectory(folder);
        var tensors = new List<(string, int[], float[])>();
        var modules = new List<string>();                                  // sorted and made distinct once, for the config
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
            tensors.Add(($"{prefix}.lora_A.weight", [adapterRank, linear.InFeatures], HostParallel.Transpose(a.ToArray(), linear.InFeatures, adapterRank)));
            tensors.Add(($"{prefix}.lora_B.weight", [linear.OutFeatures, adapterRank], HostParallel.Transpose(b.ToArray(), adapterRank, linear.OutFeatures)));
            if (magnitude is not null)
            {
                tensors.Add(($"{prefix}.lora_magnitude_vector", [linear.OutFeatures], magnitude.ToArray()));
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

        SafeTensorsWriter.Write(Path.Combine(folder, "adapter_model.safetensors"), tensors,
            new Dictionary<string, string> { ["format"] = "pt" });
        var config = new JsonObject
        {
            ["peft_type"] = peftType, ["task_type"] = "CAUSAL_LM", ["r"] = rank, ["lora_alpha"] = alpha, ["lora_dropout"] = 0.0,
            ["bias"] = "none", ["fan_in_fan_out"] = false, ["inference_mode"] = true, ["use_dora"] = dora == true,
            ["target_modules"] = new JsonArray([.. PartTensorNames.Sorted(modules).Select(m => (JsonNode)m)]),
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
        var config = PeftAdapterConfig.Read(folder);
        var partStored = PartTensorNames.Names(_partTensors.Select(p => p.Owned));
        config.CheckModulesToSave([.. Vision?.StoredTensors ?? Enumerable.Empty<string>(), .. partStored]);
        using var reader = SafeTensorsReader.Open(Path.Combine(folder, "adapter_model.safetensors"));
        var found = new List<(Module Module, IAdaptableLinear Layer, string A, string B, string? Magnitude)>();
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
                found.Add((module, linear, a, b, magnitude));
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

        foreach (var (module, linear, a, b, magnitude) in found)
        {
            int rank = reader.Tensors[a].Shape[0];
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
                if (magnitude is null)
                {
                    module.AddLora(rank, config.Alpha, l => ReferenceEquals(l, linear), freezeBase: false);
                }
                else
                {
                    module.AddDora(rank, config.Alpha, l => ReferenceEquals(l, linear), freezeBase: false);
                }
            }

            var peft = linear.Adapter as IPeftAdapter ?? throw new InvalidOperationException($"{linear} has no adapter in peft's layout (IPeftAdapter: LoRA, DoRA).");
            var (down, up) = (peft.A, peft.B);
            if (peft.Magnitude is { } stored)
            {
                stored.Load(reader.Read(magnitude!));
            }

            linear.Adapter = peft.WithScale(config.Scale);
            down.Load(HostParallel.Transpose(reader.Read(a), rank, linear.InFeatures));
            up.Load(HostParallel.Transpose(reader.Read(b), linear.OutFeatures, rank));
        }

        foreach (var (name, value) in vision)
        {
            _vision[name] = value;
        }

        return found.Count;
    }

    /// <summary>
    /// Writes the model as a Hugging Face checkpoint (model.safetensors, each weight in the type its checkpoint stores it in,
    /// <see cref="SavedTypes.AsStored"/>; with config.json, the tokenizer and chat template files copied from the original
    /// folder): LoRA adapters are merged into the weights first.
    /// </summary>
    /// <exception cref="NotSupportedException">A weight's type is one safetensors does not hold (save as <see cref="SavedTypes.Float32"/>).</exception>
    public void SaveHuggingFace(string folder) => SaveHuggingFace(folder, null, null, null);

    /// <summary><see cref="SaveHuggingFace(string)"/> writing the weights in the types <paramref name="options"/> chooses.</summary>
    /// <exception cref="NotSupportedException">A weight's type is one safetensors does not hold, and the options keep types as stored.</exception>
    public void SaveHuggingFace(string folder, PretrainedSaveOptions options) => SaveHuggingFace(folder, null, null, options);

    /// <summary>
    /// <see cref="SaveHuggingFace(string)"/> with the vision part's tensors: each of
    /// <see cref="PretrainedVision.StoredTensors"/> from <paramref name="vision"/> when it holds that name (a trained
    /// part's, from <see cref="IVisionTuningPart.Export"/>), else the model's trained vision tensors
    /// (<see cref="TrainedVisionTensors"/>), else the checkpoint's own, as stored.
    /// </summary>
    public void SaveHuggingFace(string folder, IReadOnlyDictionary<string, Tensor>? vision) => SaveHuggingFace(folder, vision, null);

    /// <summary>
    /// <see cref="SaveHuggingFace(string, IReadOnlyDictionary{string, Tensor})"/> with each weight's values
    /// from <paramref name="values"/> (in the model's layout, asked for one tensor at a time as it is written, in the order
    /// of <see cref="StoredTensors"/>), or from the tensor itself when null: a checkpoint streamed from the ranks holding a
    /// model's parts (plan 23, C8b) writes the file one process writes, holding one tensor at a time.
    /// </summary>
    public void SaveHuggingFace(string folder, IReadOnlyDictionary<string, Tensor>? vision, Func<StoredTensor, float[]>? values) =>
        SaveHuggingFace(folder, vision, values, null);

    /// <summary>
    /// <see cref="SaveHuggingFace(string, IReadOnlyDictionary{string, Tensor}, Func{StoredTensor, float[]})"/> writing the
    /// weights in the types <paramref name="options"/> chooses (null: <see cref="SavedTypes.AsStored"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">A weight's type is one safetensors does not hold, and the options keep types as stored.</exception>
    public void SaveHuggingFace(string folder, IReadOnlyDictionary<string, Tensor>? vision, Func<StoredTensor, float[]>? values, PretrainedSaveOptions? options)
    {
        var types = (options ?? new PretrainedSaveOptions()).Types;
        using var source = Vision is null && _partTensors.Count == 0 ? null : Format.Open(Folder);
        // A trained tensor's float32 values in the type the checkpoint stores it in; an untrained one from the checkpoint as stored.
        SafeTensorsEntry Trained(string name, int[] shape, Func<float[]> read) => new(name, shape, WrittenType(source, name, types), read);
        SafeTensorsEntry FromCheckpoint(string name) => types == SavedTypes.Float32 || source!.AddedOffset(name) != 0
            ? new(name, source!.ShapeOf(name), WrittenType(source, name, types), () => source!.Read(name))
            : new(name, source!.ShapeOf(name), Holdable(name, source!.TypeOf(name)), Stored: () => source!.ReadStored(name));
        var visionTensors = Vision is null ? [] : Vision.StoredTensors.Order(StringComparer.Ordinal).Select(name =>
            vision is not null && vision.TryGetValue(name, out var trained) ? Trained(name, [.. trained.Shape], trained.ToArray)
            : _vision.TryGetValue(name, out var kept) ? Trained(name, kept.Shape, () => kept.Values)
            : FromCheckpoint(name)).ToList();
        // The parts' tensors: the kept trained ones (KeepTrainedParts), else the checkpoint's, as stored.
        var partTensors = _partTensors.SelectMany(p => p.Owned).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).Select(name =>
            _parts.TryGetValue(name, out var kept) ? Trained(name, kept.Shape, () => kept.Values) : FromCheckpoint(name)).ToList();
        WriteTensors(folder, [.. visionTensors, .. partTensors], values, types);
        string target = Path.GetFullPath(folder);
        foreach (string file in Directory.GetFiles(Folder))
        {
            string name = Path.GetFileName(file);
            bool metadata = name.EndsWith(".json", StringComparison.OrdinalIgnoreCase) && name != "model.safetensors.index.json"
                || name.EndsWith(".jinja", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".model", StringComparison.OrdinalIgnoreCase)
                || name is "merges.txt" or "vocab.txt";
            string destination = Path.Combine(target, name);
            if (metadata && !name.StartsWith("adapter_", StringComparison.Ordinal)
                && !string.Equals(Path.GetFullPath(file), destination, StringComparison.Ordinal))
            {
                File.Copy(file, destination, overwrite: true);
            }
        }
    }

    // model.safetensors of the network (LoRA merged first), each weight under its checkpoint name and layout, in the type
    // `types` chooses: a weight kept as stored as its bytes (or read through its type for float32), a float32 one in the
    // type the checkpoint it was read from stores it in (or float32).
    private void WriteTensors(string folder, IEnumerable<SafeTensorsEntry>? extra = null, Func<StoredTensor, float[]>? values = null,
        SavedTypes types = SavedTypes.AsStored)
    {
        Network.MergeLora();
        Directory.CreateDirectory(folder);
        var weights = StoredTensors();
        var written = WrittenTypes(weights, types);
        // The header is written from the shapes; each tensor is copied to the host (and transposed) only when it is written.
        var tensors = new List<SafeTensorsEntry>(weights.Count);
        for (int w = 0; w < weights.Count; w++)
        {
            var stored = weights[w];
            var tensor = stored.Tensor;
            var type = written[w];
            if (values is null && stored.Added == 0 && !stored.Transposed && tensor.Type.Native != NativeKind.Float32 && Equals(type.Description, tensor.Type.Description))
            {
                tensors.Add(new SafeTensorsEntry(stored.Name, stored.Shape, type, Stored: tensor.ToBytes));    // as stored: its bytes as they lie
                continue;
            }

            tensors.Add(new SafeTensorsEntry(stored.Name, stored.Shape, type, () =>
            {
                var read = values?.Invoke(stored) ?? tensor.ToArray();
                if (stored.Added != 0)
                {
                    for (int i = 0; i < read.Length; i++)
                    {
                        read[i] -= stored.Added;                            // the family's gain, as its checkpoint holds it
                    }
                }

                return stored.Transposed ? HostParallel.Transpose(read, tensor.Shape[0], tensor.Shape[1]) : read;
            }));
        }

        foreach (var item in extra ?? [])
        {
            tensors.Add(item);
        }

        string path2 = Path.Combine(folder, "model.safetensors");
        string temporary = path2 + ".writing";
        try
        {
            SafeTensorsWriter.Write(temporary, tensors, new Dictionary<string, string> { ["format"] = "pt" });
        }
        catch
        {
            File.Delete(temporary);                                         // a refused type leaves no partial file
            throw;
        }

        File.Move(temporary, path2, overwrite: true);                 // a model saved over its own file reads it to the end first
    }

    // The type each weight is written in: a weight kept as stored keeps its type, a float32 one takes the type its checkpoint
    // stores it in (the folder it was read from, opened for the names' types and closed before writing: a model saved over
    // its own folder replaces its file), each refused when safetensors does not hold it; every one float32 when asked.
    private IElementType[] WrittenTypes(IReadOnlyList<StoredTensor> weights, SavedTypes types)
    {
        var written = new IElementType[weights.Count];
        if (types == SavedTypes.Float32)
        {
            Array.Fill(written, F32.Type);
            return written;
        }

        ITensorStore? source = null;
        bool opened = false;
        try
        {
            for (int w = 0; w < weights.Count; w++)
            {
                var tensor = weights[w].Tensor;
                if (tensor.Type.Native != NativeKind.Float32)
                {
                    written[w] = Holdable(weights[w].Name, tensor.Type);
                    continue;
                }

                if (types == SavedTypes.AsHeld)
                {
                    written[w] = F32.Type;                                  // held as float32
                    continue;
                }

                if (!opened)
                {
                    opened = true;
                    source = OpenSource();
                }

                written[w] = WrittenType(source, weights[w].Name, types);
            }
        }
        finally
        {
            source?.Dispose();
        }

        return written;
    }

    // The type a float32 tensor `name` is written in (SavedTensors.TypeFor), and a type safetensors holds (SavedTensors.Holdable).
    private static IElementType WrittenType(ITensorStore? source, string name, SavedTypes types) => SavedTensors.TypeFor(source, name, types);

    private static IElementType Holdable(string name, IElementType type) => SavedTensors.Holdable(name, type);

    // The checkpoint the model was read from, opened again for its tensors' types; null where the folder holds none yet (a
    // model being made).
    private ITensorStore? OpenSource()
    {
        try
        {
            return Format.Open(Folder);
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException or InvalidDataException)
        {
            return null;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _lender?.Dispose();
        _lender = null;
        Network.Dispose();
        _source?.Dispose();
        _source = null;
        _lazyReader?.Dispose();
        _lazyReader = null;
        // The sizes nobody holds now (this model's weights and activations) freed from the devices' pools, and given back to
        // the system where they are many (Backend.ReleaseUnheld: the CPU's pool).
        foreach (var device in Idrak.Abstraction.Device.InUse())
        {
            device.Backend.ReleaseUnheld();
        }
    }

    // The checkpoint a lazy load's layers are read from on first use (PretrainedOptions.LazyLayers), open until disposed.
    private IDisposable? _lazyReader;

    /// <summary>
    /// The decoder layers built so far: every layer, unless the load is lazy (<see cref="PretrainedOptions.LazyLayers"/>),
    /// where a layer is built on its first use.
    /// </summary>
    public int LayersBuilt => Network.Descendants().Count(m => m is DecoderBlock);

    /// <summary>The decoder layers on the device now (<see cref="Placement"/> at load; a placement following the memory moves them at step boundaries), or null when not placed.</summary>
    public int? DeviceLayersNow => Network.Children().Select(m => m switch { DecoderBlock b => b.Layers, LazyLayer l => l.Layers, _ => null })
        .FirstOrDefault(l => l is not null)?.DeviceLayers;
}

// A model's parts' stored tensors kept by kind (a later part of a kind over an earlier one, as a table by kind keeps it), and
// their names once each: lists walked, a few parts.
internal static class PartTensorNames
{
    // `value` for `kind` in `parts`: in the place of an earlier one of that kind, else after the rest.
    public static void Put<T>(List<(string, T)> parts, string kind, T value)
    {
        for (int i = 0; i < parts.Count; i++)
        {
            if (string.Equals(parts[i].Item1, kind, StringComparison.Ordinal))
            {
                parts[i] = (kind, value);
                return;
            }
        }

        parts.Add((kind, value));
    }

    // Every name of `sets`, once each, sorted (ordinal).
    public static string[] Names(IEnumerable<IEnumerable<string>> sets) => Sorted(sets.SelectMany(s => s));

    // `names` once each, sorted (ordinal): sorted once, then each name kept where it differs from the one before.
    public static string[] Sorted(IEnumerable<string> names)
    {
        var all = names.ToArray();
        Array.Sort(all, StringComparer.Ordinal);
        int kept = 0;
        for (int i = 0; i < all.Length; i++)
        {
            if (kept == 0 || !string.Equals(all[kept - 1], all[i], StringComparison.Ordinal))
            {
                all[kept++] = all[i];
            }
        }

        return all[..kept];
    }
}
