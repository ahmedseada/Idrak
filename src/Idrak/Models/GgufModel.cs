// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Models.Abstractions;

namespace Idrak.Models;


/// <summary>
/// Models from GGUF files (the format of llama.cpp and of the local model store). <see cref="Prepare"/> writes a small folder with what the
/// file's metadata describes, in the Hugging Face layout (config.json, tokenizer.json, tokenizer_config.json with the chat
/// template, generation_config.json), and <see cref="PretrainedModel.Load"/> reads the weights from the GGUF file itself,
/// tensor by tensor in the type the file stores it (a block type kept as stored, never widened), with llama.cpp's names and layouts turned back into the Hugging Face ones (the family's
/// <see cref="GgufArchitecture.TensorName"/>, less what the converter added to their values, <see cref="GgufArchitecture.StoredOffset"/>).
/// The file's architecture (general.architecture) is the first GGUF mapping of the families handed over that states it,
/// and its tokenizer converter (tokenizer.ggml.model) the first converter that states it. Experts stored together (blk.N.ffn_gate_exps, [experts, ff, dim]) are read one expert at a
/// time. The tokenizer converters: byte-level BPE ("gpt2"), SentencePiece BPE ("llama") and Unigram ("t5"), WordPiece
/// ("bert").
/// </summary>
public static class GgufModel
{
    private const string Marker = "gguf.json";
    private const int FormatVersion = 2;                            // bump when the prepared files change (2: llama, t5 and bert tokenizers)

    /// <summary>Whether <paramref name="folder"/> was made by <see cref="Prepare"/>.</summary>
    public static bool IsPrepared(string folder) => File.Exists(Path.Combine(folder, Marker));

    /// <summary>The GGUF file a prepared folder reads its weights from.</summary>
    public static string SourceOf(string folder) =>
        (string?)JsonNode.Parse(File.ReadAllText(Path.Combine(folder, Marker)))?["file"] ?? throw new InvalidDataException($"{folder}/{Marker} names no file.");

    /// <summary>
    /// The folder describing <paramref name="gguf"/> in the Hugging Face layout, made once per file (by path, size and
    /// time) under <paramref name="cacheRoot"/>/gguf (default: the library's cache folder, <see cref="ComputeResources.CacheFolder"/>):
    /// its family the one of <paramref name="families"/>' GGUF mappings that states the file's <c>general.architecture</c>,
    /// its tokenizer the built-in converter that states its <c>tokenizer.ggml.model</c>, its split pattern the pre-tokenizer
    /// handed over that states its <c>tokenizer.ggml.pre</c>, each list walked where the file comes in. A split model's part
    /// (llama.cpp's gguf-split, <see cref="GgufFile"/>) prepares the model from its first part, whichever part is given.
    /// </summary>
    public static string Prepare(string gguf, string? cacheRoot = null, IFamilyProvider? families = null)
    {
        // A split model's part: its first part (the one holding its metadata) names it, whichever part was given.
        string path = GgufSplits.FirstPartOf(Path.GetFullPath(gguf));
        var info = new FileInfo(path);
        if (!info.Exists)
        {
            throw new FileNotFoundException($"{path} does not exist.", path);
        }

        string fingerprint = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"{FormatVersion}|{path}|{info.Length}|{info.LastWriteTimeUtc.Ticks}"))))[..12];
        string name = Path.GetFileNameWithoutExtension(path);
        name = name.StartsWith("sha256-", StringComparison.Ordinal) ? name[..Math.Min(name.Length, 19)] : name;   // blobs of the local model store
        cacheRoot ??= ComputeResources.CacheFolder;                                                     // the downloads' cache root
        string folder = Path.Combine(cacheRoot, "gguf", $"{name}-{fingerprint}");
        if (IsPrepared(folder))
        {
            return folder;
        }

        using var file = GgufFile.Open(path);
        var notes = new List<string>();
        string arch = file.Get("general.architecture", "");
        // The GGUF mappings handed over walked here, where the file's general.architecture comes in, each one's own names compared.
        var architecture = families?.GgufArchitectures.FirstOrDefault(a => a.Names.Contains(arch, StringComparer.Ordinal)) ?? throw new NotSupportedException(families is null
            ? $"The GGUF family '{arch}' is not registered: no GGUF family was handed over to read {path} (give the families, such as Idrak.Text.Plugins' BuiltInFamilies.All)."
            : $"The GGUF family '{arch}' is not registered: none of the GGUF families handed over states it ({string.Join(", ", families.GgufArchitectures.SelectMany(a => a.Names))}); {path} names it.");

        string temp = folder + ".tmp";
        if (Directory.Exists(temp))
        {
            Directory.Delete(temp, true);
        }

        Directory.CreateDirectory(temp);
        var tokens = file.Get<string[]>("tokenizer.ggml.tokens", []);
        WriteJson(Path.Combine(temp, "config.json"), Config(file, arch, architecture, tokens.Length, notes));
        WriteTokenizer(file, temp, tokens, notes, families);
        WriteJson(Path.Combine(temp, Marker), new JsonObject
        {
            ["file"] = path,
            ["architecture"] = arch,
            ["name"] = file.Get("general.name", name),
            ["notes"] = new JsonArray([.. notes.Select(n => (JsonNode?)JsonValue.Create(n))]),
        });
        if (Directory.Exists(folder))
        {
            Directory.Delete(folder, true);
        }

        Directory.Move(temp, folder);
        return folder;
    }

    /// <summary>The notes recorded while preparing (fallbacks taken), for <see cref="PretrainedModel.Notes"/>.</summary>
    internal static IEnumerable<string> NotesOf(string folder) =>
        (JsonNode.Parse(File.ReadAllText(Path.Combine(folder, Marker)))?["notes"] as JsonArray ?? []).Select(n => (string?)n ?? "");

    internal static ITensorStore OpenTensors(string folder, IFamilyProvider? families) => new GgufTensors(GgufFile.Open(SourceOf(folder)), families);

    // The Hugging Face architecture of a file: the family's, or its one with experts when the file has experts.
    private static string HuggingFaceOf(GgufFile file, string arch, IGgufArchitecture architecture) =>
        file.Get($"{arch}.expert_count", 0) > 0 ? architecture.WithExperts ?? architecture.HuggingFace : architecture.HuggingFace;

    private static JsonObject Config(GgufFile file, string arch, IGgufArchitecture architecture, int vocabulary, List<string> notes)
    {
        string hfArchitecture = HuggingFaceOf(file, arch, architecture);
        int dim = file.Get($"{arch}.embedding_length", 0), heads = file.Get($"{arch}.attention.head_count", 0);
        var config = new JsonObject
        {
            ["architectures"] = new JsonArray(hfArchitecture),
            ["model_type"] = arch,
            ["vocab_size"] = file.Get($"{arch}.vocab_size", vocabulary),
            ["hidden_size"] = dim,
            ["intermediate_size"] = file.Get($"{arch}.feed_forward_length", 0),
            ["num_hidden_layers"] = file.Get($"{arch}.block_count", 0),
            ["num_attention_heads"] = heads,
            ["num_key_value_heads"] = file.Get($"{arch}.attention.head_count_kv", heads),
            ["head_dim"] = file.Get($"{arch}.attention.key_length", heads > 0 ? dim / heads : 0),
            ["max_position_embeddings"] = file.Get($"{arch}.context_length", 4096),
            ["rms_norm_eps"] = file.Get($"{arch}.attention.layer_norm_rms_epsilon", 1e-6),
            ["rope_theta"] = file.Get($"{arch}.rope.freq_base", 10000.0),
            ["tie_word_embeddings"] = !file.Tensors.ContainsKey("output.weight"),
            ["hidden_act"] = "silu",
        };
        int experts = file.Get($"{arch}.expert_count", 0);
        if (experts > 0)
        {
            // The experts' keys as transformers names them (the family says what its expert count is called).
            config[architecture.ExpertCountKey] = experts;
            config["num_experts_per_tok"] = file.Get($"{arch}.expert_used_count", 0);
            if (file.Metadata.ContainsKey($"{arch}.expert_feed_forward_length"))
            {
                config["moe_intermediate_size"] = file.Get($"{arch}.expert_feed_forward_length", 0);
            }

            if (file.Metadata.ContainsKey($"{arch}.expert_shared_feed_forward_length"))
            {
                config["shared_expert_intermediate_size"] = file.Get($"{arch}.expert_shared_feed_forward_length", 0);
            }

            if (file.Metadata.ContainsKey($"{arch}.expert_weights_norm"))
            {
                config["norm_topk_prob"] = file.Get($"{arch}.expert_weights_norm", false);
            }
            else if (architecture.NormalizeTopK is { } normalize)
            {
                config["norm_topk_prob"] = normalize;
            }

            // Layers without a router are dense (Qwen's mlp_only_layers).
            int layers = file.Get($"{arch}.block_count", 0);
            var dense = Enumerable.Range(0, layers).Where(l => !file.Tensors.ContainsKey($"blk.{l}.ffn_gate_inp.weight")).ToList();
            if (dense.Count > 0)
            {
                config["mlp_only_layers"] = new JsonArray([.. dense.Select(l => (JsonNode)l)]);
            }
        }

        if (file.Metadata.ContainsKey("tokenizer.ggml.bos_token_id"))
        {
            config["bos_token_id"] = file.Get("tokenizer.ggml.bos_token_id", 0);
        }

        if (file.Metadata.ContainsKey("tokenizer.ggml.eos_token_id"))
        {
            config["eos_token_id"] = file.Get("tokenizer.ggml.eos_token_id", 0);
        }

        // The family's own keys (a RoPE scaling it stores its own way, …); the file's generic scaling keys only when it set none.
        architecture.Configure(file, config, notes);
        bool own = config["rope_scaling"] is not null;
        string scaling = file.Get($"{arch}.rope.scaling.type", "none");
        double factor = file.Get($"{arch}.rope.scaling.factor", 1.0);
        if (!own && scaling == "linear" && factor > 1)
        {
            config["rope_scaling"] = new JsonObject { ["rope_type"] = "linear", ["factor"] = factor };
        }
        else if (!own && scaling is "yarn" && factor > 1)
        {
            // llama.cpp's YaRN keys, as Hugging Face's rope_scaling (the "yarn" scaling reads it): the context
            // the model was trained on, and the ramp's bounds when the file sets them. The context length stays the file's.
            var yarn = new JsonObject { ["rope_type"] = "yarn", ["factor"] = factor };
            int original = file.Get($"{arch}.rope.scaling.original_context_length", 0);
            if (original > 0)
            {
                yarn["original_max_position_embeddings"] = original;
            }

            foreach (var (key, name) in new[] { ("yarn_beta_fast", "beta_fast"), ("yarn_beta_slow", "beta_slow") })
            {
                if (file.Metadata.ContainsKey($"{arch}.rope.scaling.{key}"))
                {
                    yarn[name] = file.Get($"{arch}.rope.scaling.{key}", 0.0);
                }
            }

            config["rope_scaling"] = yarn;
        }
        else if (!own && scaling is not ("none" or "linear"))
        {
            notes.Add($"the file's RoPE scaling '{scaling}' is not read; the model is used within its stored context.");
        }

        return config;
    }

    // The tokenizer.json of the file's tokenizer (by tokenizer.ggml.model), then tokenizer_config.json and
    // generation_config.json.
    internal static void WriteTokenizer(GgufFile file, string folder, string[] tokens, List<string> notes, IFamilyProvider? families)
    {
        string model = file.Get("tokenizer.ggml.model", "");
        IGgufTokenizer? converter = null;
        foreach (var candidate in GgufTokenizerFormats.All)
        {
            converter ??= candidate.Names.Contains(model, StringComparer.Ordinal) ? candidate : null;
        }

        var definition = (converter ?? throw new NotSupportedException($"{file.Path}: its tokenizer model '{model}' is none the converters state ({string.Join(", ", GgufTokenizerFormats.All.SelectMany(c => c.Names))})."))
            .Create(new GgufTokenizerRequest(file, tokens, notes, families?.GgufPreTokenizers));
        TokenizerJsonReader.Write(definition, Path.Combine(folder, "tokenizer.json"));

        string? Token(string key) => file.Metadata.TryGetValue(key, out var v) && Convert.ToInt64(v, System.Globalization.CultureInfo.InvariantCulture) is var id
                                     && id >= 0 && id < tokens.Length ? tokens[id] : null;
        string? template = file.Get<string?>("tokenizer.chat_template", null);
        if (template is null)
        {
            // A fallback for the file's tokens: the library's ChatML, then the families' own (each asked whether the
            // file's vocabulary holds the tokens it writes); with none, no template, as a model folder without one.
            var fallback = ChatMLFallback.Matches(file, tokens) ? ChatMLFallback : FallbackOf(families?.GgufChatTemplates ?? [], file, tokens);
            template = fallback?.Template;
            notes.Add(fallback is null
                ? "the file has no chat template, and no fallback (the library's ChatML, the families' handed over) is for its tokens: "
                  + "chat is not available (plain text generation and fine-tuning on text work)."
                : $"the file has no chat template; {(ReferenceEquals(fallback, ChatMLFallback) ? "the library's ChatML" : "its family's fallback")} for its tokens was used.");
        }

        var tokenizerConfig = new JsonObject { ["bos_token"] = Token("tokenizer.ggml.bos_token_id"), ["eos_token"] = Token("tokenizer.ggml.eos_token_id") };
        if (template is not null)
        {
            tokenizerConfig["chat_template"] = template;
        }

        tokenizerConfig["add_bos_token"] = file.Get("tokenizer.ggml.add_bos_token", false);
        WriteJson(Path.Combine(folder, "tokenizer_config.json"), tokenizerConfig);

        var stops = new JsonArray();
        foreach (var key in new[] { "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id" })
        {
            if (file.Metadata.ContainsKey(key) && !stops.Any(s => (long)s! == file.Get(key, -1L)))
            {
                stops.Add((JsonNode)JsonValue.Create(file.Get(key, -1L)));
            }
        }

        // The file's recommended sampling (llama.cpp's general.sampling.* keys) under generation_config.json's names, which
        // SamplingSettings.Read takes as the model's own (Idrak.Abstraction.Generation.SamplingSettings).
        var generation = new JsonObject { ["eos_token_id"] = stops };
        foreach (var (key, name) in SamplingKeys)
        {
            if (file.Metadata.ContainsKey(key))
            {
                generation[name] = name == "top_k" ? JsonValue.Create(file.Get(key, 0L)) : JsonValue.Create((float)file.Get(key, 0.0));
            }
        }

        WriteJson(Path.Combine(folder, "generation_config.json"), generation);
    }

    // GGUF's sampling keys (llama.cpp's general.sampling.*) and generation_config.json's names for them.
    private static readonly (string Key, string Name)[] SamplingKeys =
    [
        ("general.sampling.temp", "temperature"), ("general.sampling.top_k", "top_k"), ("general.sampling.top_p", "top_p"),
        ("general.sampling.min_p", "min_p"), ("general.sampling.penalty_repeat", "repetition_penalty"),
    ];

    // The library's fallback chat template's text: ChatML turns.
    internal const string ChatML = "{%- for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}{%- endfor %}"
                                   + "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}";

    // The library's fallback chat template: ChatML turns, for a file whose vocabulary holds <|im_start|> (the file's own tokens).
    private static readonly GgufChatTemplate ChatMLFallback = new() { Matches = (_, tokens) => tokens.Contains("<|im_start|>"), Template = ChatML };

    // The first of `templates` that takes the file's tokens, or null.
    private static IGgufChatTemplate? FallbackOf(IReadOnlyList<IGgufChatTemplate> templates, GgufFile file, IReadOnlyList<string> tokens)
    {
        foreach (var candidate in templates)
        {
            if (candidate.Matches(file, tokens))
            {
                return candidate;
            }
        }

        return null;
    }

    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    // The UTF-8 ToJsonString(JsonOptions) gives, written straight to the file (no string of a multi-MB tokenizer.json).
    private static void WriteJson(string path, JsonNode json)
    {
        using var stream = File.Create(path);
        using var writer = new Utf8JsonWriter(stream, new JsonWriterOptions
        {
            Encoder = JsonOptions.Encoder, Indented = JsonOptions.WriteIndented, IndentCharacter = JsonOptions.IndentCharacter,
            IndentSize = JsonOptions.IndentSize, NewLine = JsonOptions.NewLine, MaxDepth = JsonOptions.MaxDepth == 0 ? 64 : JsonOptions.MaxDepth,
        });
        json.WriteTo(writer, JsonOptions);
    }

    // The GGUF file's tensors under Hugging Face names, in Hugging Face layouts.
    internal sealed class GgufTensors : ITensorStore
    {
        // A Hugging Face tensor: the GGUF tensor holding it, which expert of a tensor of all the experts (-1 for the whole
        // tensor), its shape, and what llama.cpp added to its values (subtracted on reading).
        private sealed record Source(string Gguf, int Expert, int[] Shape, float Offset = 0);

        private readonly GgufFile _file;
        private readonly Dictionary<string, Source> _names = new(StringComparer.Ordinal);    // Hugging Face name → GGUF tensor
        private readonly string _arch;
        private readonly bool _interleavedQueryKeys;
        private readonly int _heads, _kvHeads;

        public GgufTensors(GgufFile file, IFamilyProvider? families)
        {
            _file = file;
            _arch = file.Get("general.architecture", "");
            // The GGUF mapping stating the file's general.architecture, and the Hugging Face family stating the mapping's name:
            // the lists handed over walked here, where the file's names come in, each one's own names compared.
            string arch = _arch;
            var architecture = families?.GgufArchitectures.FirstOrDefault(a => a.Names.Contains(arch, StringComparer.Ordinal));
            _interleavedQueryKeys = architecture is { InterleavedQueryKeys: true };
            _heads = file.Get($"{_arch}.attention.head_count", 0);
            _kvHeads = file.Get($"{_arch}.attention.head_count_kv", _heads);
            // Experts' tensors are named through the Hugging Face family's own names (Mixtral's and Qwen's differ).
            string? huggingFace = architecture is null ? null : HuggingFaceOf(file, _arch, architecture);
            var family = huggingFace is null ? null : families?.Families.FirstOrDefault(f => f.Names.Contains(huggingFace, StringComparer.Ordinal));
            foreach (var (name, info) in file.Tensors)
            {
                if ((architecture is null ? GgufArchitecture.CommonTensorName(name) : architecture.TensorName(name)) is { } hf)
                {
                    _names[hf] = new Source(name, -1, info.Shape);
                }
                else if (family is not null)
                {
                    AddExperts(name, info, family);
                }
            }

            if (architecture is not null)
            {
                foreach (var (hf, source) in _names.ToList())
                {
                    if (architecture.StoredOffset(hf) is var added && added != 0)
                    {
                        _names[hf] = source with { Offset = added };
                    }
                }
            }
        }

        // The experts' tensors under the family's names: the router (ffn_gate_inp), the experts stored together
        // (ffn_gate_exps, ffn_up_exps, ffn_down_exps: [experts, rows, columns], one Hugging Face tensor per expert) or one
        // by one (ffn_gate.j, older Mixtral files), and the shared expert (ffn_*_shexp) and its gate (ffn_gate_inp_shexp,
        // stored as a vector).
        private void AddExperts(string name, GgufTensorInfo info, IPretrainedArchitecture family)
        {
            void Add(string idrak, int expert, int[] shape)
            {
                if (family.TensorName(idrak) is { } hf)
                {
                    _names[hf] = new Source(name, expert, shape);
                }
            }

            string? Projection(string part) => part switch { "gate" => "gate", "up" => "up", "down" => "down", _ => null };
            var shape = info.Shape;
            switch (name.Split('.'))
            {
                case ["blk", var layer, "ffn_gate_inp", var kind]:
                    Add($"layers.{layer}.mlp.router.{kind}", -1, shape);
                    break;
                case ["blk", var layer, "ffn_gate_inp_shexp", var kind]:
                    Add($"layers.{layer}.mlp.shared_gate.{kind}", -1, shape.Length == 1 ? [1, shape[0]] : shape);
                    break;
                case ["blk", var layer, var part, var kind] when part.EndsWith("_exps", StringComparison.Ordinal) && shape.Length == 3
                                                                && Projection(part[4..^5]) is { } projection:
                    for (int j = 0; j < shape[0]; j++)
                    {
                        Add($"layers.{layer}.mlp.experts.{j}.{projection}.{kind}", j, [shape[1], shape[2]]);
                    }

                    break;
                case ["blk", var layer, var part, var kind] when part.EndsWith("_shexp", StringComparison.Ordinal) && Projection(part[4..^6]) is { } projection:
                    Add($"layers.{layer}.mlp.shared.{projection}.{kind}", -1, shape);
                    break;
                case ["blk", var layer, var part, var expert, var kind] when part.StartsWith("ffn_", StringComparison.Ordinal)
                                                                            && int.TryParse(expert, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out _)
                                                                            && Projection(part[4..]) is { } projection:
                    Add($"layers.{layer}.mlp.experts.{expert}.{projection}.{kind}", -1, shape);
                    break;
            }
        }

        public IEnumerable<string> Names => _names.Keys;

        public bool Contains(string name) => _names.ContainsKey(name);

        public int[] ShapeOf(string name) => _names[name].Shape;

        // Every tensor is read as the file stores it (TypeOf: its own type): its rows in the order the Hugging Face layout
        // has them (Llama's interleaved q / k rows moved back on their stored bytes; an expert's rows of the tensor of all the
        // experts read where they lie), what the converter added still in its values (AddedOffset: the layer applies it at use).
        public IElementType TypeOf(string name) => _file.TypeOf(_names[name].Gguf);

        // What llama.cpp's converter added to a tensor (its stored values hold it).
        public float AddedOffset(string name) => _names[name].Offset;

        // Its bytes as its type stores them: the file's (float32's words as this machine holds them, which the file holds
        // little-endian), an expert's slice, Llama's q / k rows put back in order as whole rows of bytes, nothing taken off.
        public byte[] ReadStored(string name)
        {
            var source = _names[name];
            var type = _file.TypeOf(source.Gguf);
            if (!BitConverter.IsLittleEndian && type.Native == NativeKind.Float32)
            {
                return System.Runtime.InteropServices.MemoryMarshal.AsBytes(Values(name, taken: false).AsSpan()).ToArray();
            }

            if (source.Expert >= 0)
            {
                int rows = source.Shape[0];
                var slice = GC.AllocateUninitializedArray<byte>(checked((int)(rows * type.ByteCount(source.Shape[1]))));
                return _file.ReadStoredInnerRows(source.Gguf, (long)source.Expert * rows, rows, slice) ? slice
                    : throw new InvalidDataException($"'{name}' ({type.Name}): an expert's rows are not whole groups of its type's blocks, so its slice cannot be read as stored.");
            }

            var bytes = _file.ReadStored(source.Gguf);
            if (Permuted(source.Gguf) is { } heads)
            {
                MoveRows(bytes, type, source.Shape, heads, name);
            }

            return bytes;
        }

        // A piece of a tensor's rows as its type stores them, their bytes as they lie (float32's where the machine is
        // little-endian, as the file is; an expert's rows where they lie in the tensor of all the experts; Llama's q / k rows
        // put back in order); false where they cannot be read apart (read whole then).
        public bool ReadStoredRows(string name, int first, int count, Span<byte> destination)
        {
            var source = _names[name];
            if (!BitConverter.IsLittleEndian && _file.TypeOf(source.Gguf).Native == NativeKind.Float32)
            {
                return false;
            }

            return Permuted(source.Gguf) is { } heads ? source.Shape.Length == 2 && ReadMovedRows(source, heads, first, count, destination)
                : source.Expert >= 0 ? _file.ReadStoredInnerRows(source.Gguf, (long)source.Expert * source.Shape[0] + first, count, destination)
                : _file.ReadStoredRows(source.Gguf, first, count, destination);
        }

        // Its stored bytes mapped from the file where they lie (an expert's rows where they lie in the tensor of all the
        // experts, a tensor's whole), as ReadStored gives them: null where they are not one range as they lie (Llama's q / k
        // rows moved, float32 on a big-endian machine, rows not whole groups of their type's blocks).
        public Idrak.Abstraction.Devices.FileMapping? MapStored(string name) => MappedRange(name) is { } range ? _file.MapStoredInnerRows(range.Gguf, range.First, range.Count) : null;

        // Whether MapStored maps it (its range as MappedRange finds it), asked without mapping it.
        public bool CanMapStored(string name) => MappedRange(name) is not null && _file.MapsInnerRows(_names[name].Gguf);

        // The GGUF tensor and the inner rows of it a Hugging Face tensor's stored bytes are, as they lie (MapStored), or null.
        private (string Gguf, long First, long Count)? MappedRange(string name)
        {
            var source = _names[name];
            var type = _file.TypeOf(source.Gguf);
            if (!BitConverter.IsLittleEndian && type.Native == NativeKind.Float32 || Permuted(source.Gguf) is not null || source.Shape.Length == 0)
            {
                return null;
            }

            long rows = source.Shape[0], columns = 1;
            foreach (int d in source.Shape)
            {
                columns *= d;
            }

            columns /= Math.Max(1, rows);                                   // a Hugging Face row's values
            var info = _file.Tensors[source.Gguf];
            long fileColumns = info.Dimensions.Length > 0 ? info.Dimensions[0] : 1;
            if (fileColumns == 0 || columns % fileColumns != 0)
            {
                return null;
            }

            long within = columns / fileColumns;                            // the file's rows in one of the tensor's
            return (source.Gguf, Math.Max(0, source.Expert) * rows * within, rows * within);
        }

        // The stored row Hugging Face's row r of a q / k tensor of heads lies at: llama.cpp interleaved each head's two rotary
        // halves, so row h·headDim + a·half + i is stored at h·headDim + 2i + a.
        private static int StoredRow(int r, int headDim)
        {
            int within = r % headDim, half = headDim / 2;
            return r - within + within % half * 2 + within / half;
        }

        // A q / k tensor's whole stored bytes with its rows put back in order, in place (one head's rows buffered at a time):
        // whole rows move, so each row's bytes stay as stored.
        private static void MoveRows(byte[] bytes, IElementType type, int[] shape, int heads, string name)
        {
            int rows = shape[0], headDim = rows / heads;
            long columns = shape.Length > 1 ? shape.Skip(1).Aggregate(1L, (a, b) => a * b) : 1, rowBytes = type.ByteCount(columns);
            if (type.ByteCount(2 * columns) != 2 * rowBytes)
            {
                throw new InvalidDataException($"'{name}' ({type.Name}): its rows are not whole groups of its type's blocks, so its interleaved rows cannot move as stored.");
            }

            var head = new byte[checked((int)(headDim * rowBytes))];
            for (int h = 0; h < heads; h++)
            {
                var block = bytes.AsSpan(checked((int)(h * headDim * rowBytes)), head.Length);
                block.CopyTo(head);
                for (int r = 0; r < headDim; r++)
                {
                    head.AsSpan((int)(StoredRow(r, headDim) * rowBytes), (int)rowBytes).CopyTo(block[(int)(r * rowBytes)..]);
                }
            }
        }

        // Rows [first, + count) of a q / k matrix in Hugging Face's order, their bytes as stored: the whole heads they lie in
        // read at once (one positional read into a pooled buffer), each row's bytes copied from where it is stored.
        private bool ReadMovedRows(Source source, int heads, int first, int count, Span<byte> destination)
        {
            var type = _file.TypeOf(source.Gguf);
            int rows = source.Shape[0], columns = source.Shape[1], headDim = rows / heads;
            long rowBytes = type.ByteCount(columns);
            if (count == 0 || type.ByteCount(2L * columns) != 2 * rowBytes)
            {
                return count == 0;
            }

            int h0 = first / headDim, span = ((first + count - 1) / headDim - h0 + 1) * headDim;
            byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)(span * rowBytes)));
            try
            {
                if (!_file.ReadStoredInnerRows(source.Gguf, (long)h0 * headDim, span, buffer))
                {
                    return false;
                }

                for (int r = first; r < first + count; r++)
                {
                    buffer.AsSpan((int)((StoredRow(r, headDim) - h0 * headDim) * rowBytes), (int)rowBytes).CopyTo(destination[(int)((r - first) * rowBytes)..]);
                }

                return true;
            }
            finally
            {
                System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
            }
        }

        public float[] Read(string name) => Values(name, taken: true);

        // Rows [first, + count) of the Hugging Face tensor (its outermost dimension) as float32 values, as Read gives them:
        // their bytes alone read from the file (GgufFile.ReadRows), an expert's rows where they lie in the tensor of all the
        // experts, Llama's q / k rows put back in order (the whole heads they lie in read, each row copied from where it is
        // stored), what the converter added taken off. So a weight written as another type (CheckpointWeights.Kept) is read a
        // piece of rows at a time, never whole beside the tensor it is written into. False for a vector, and where a row is
        // not whole groups of its type's blocks (read whole then).
        public bool ReadRows(string name, int first, int count, Span<float> destination)
        {
            var source = _names[name];
            var shape = source.Shape;
            if (shape.Length < 2)
            {
                return false;
            }

            int rows = shape[0];
            long rowValues = 1;
            for (int d = 1; d < shape.Length; d++)
            {
                rowValues *= shape[d];
            }

            if (first < 0 || count < 0 || (long)first + count > rows || destination.Length < rowValues * count)
            {
                throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + count}) of '{name}' [{string.Join(", ", shape)}] into {destination.Length} values.");
            }

            var type = _file.TypeOf(source.Gguf);
            long columns = shape[^1];                                       // ggml's first dimension: the file's rows
            if (columns == 0 || type.ByteCount(2 * columns) != 2 * type.ByteCount(columns))
            {
                return false;
            }

            var values = destination[..checked((int)(rowValues * count))];
            if (count == 0)
            {
                return true;
            }

            long within = rowValues / columns;                              // the file's rows in one of the tensor's
            if (source.Expert < 0 && Permuted(source.Gguf) is { } heads)
            {
                if (shape.Length != 2 || rows % heads != 0)
                {
                    return false;
                }

                int headDim = rows / heads, h0 = first / headDim, span = ((first + count - 1) / headDim - h0 + 1) * headDim;
                float[] buffer = System.Buffers.ArrayPool<float>.Shared.Rent(checked((int)(span * columns)));
                try
                {
                    _file.ReadRows(source.Gguf, (long)h0 * headDim, buffer.AsSpan(0, checked((int)(span * columns))));
                    for (int r = first; r < first + count; r++)
                    {
                        buffer.AsSpan(checked((int)((StoredRow(r, headDim) - h0 * headDim) * columns)), (int)columns).CopyTo(values[checked((int)((r - first) * columns))..]);
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(buffer);
                }
            }
            else
            {
                long start = (Math.Max(0, source.Expert) * (long)rows + first) * within;
                _file.ReadRows(source.Gguf, start, values);
            }

            Subtract(values, source.Offset);
            return true;
        }

        // The Hugging Face tensor's values, what the converter added taken off (taken) or left in them (float32's stored
        // values, for a machine whose words are not the file's little-endian ones).
        private float[] Values(string name, bool taken)
        {
            var source = _names[name];
            string gguf = source.Gguf;
            float offset = taken ? source.Offset : 0f;
            if (source.Expert >= 0)
            {
                // One expert's rows of the tensor of all the experts.
                int rows = source.Shape[0], columns = source.Shape[1];
                var slice = GC.AllocateUninitializedArray<float>(checked(rows * columns));
                _file.ReadRows(gguf, (long)source.Expert * rows, slice);
                Subtract(slice, offset);
                return slice;
            }

            var values = _file.Read(gguf);
            if (Permuted(gguf) is { } heads)
            {
                // llama.cpp stores Llama's q / k rows with each head's two rotary halves interleaved; put them back.
                var shape = ShapeOf(name);
                Unpermute(values, heads, shape[0], shape.Length > 1 ? shape[1] : 1);
            }

            Subtract(values, offset);
            return values;
        }

        // What the converter added to every value taken back off (nothing to do for 0): a vector loop, then a scalar tail.
        private static void Subtract(Span<float> values, float offset)
        {
            if (offset == 0)
            {
                return;
            }

            int i = 0;
            if (System.Numerics.Vector.IsHardwareAccelerated && values.Length >= System.Numerics.Vector<float>.Count)
            {
                var by = new System.Numerics.Vector<float>(offset);
                for (; i <= values.Length - System.Numerics.Vector<float>.Count; i += System.Numerics.Vector<float>.Count)
                {
                    (new System.Numerics.Vector<float>(values[i..]) - by).CopyTo(values[i..]);
                }
            }

            for (; i < values.Length; i++)
            {
                values[i] -= offset;
            }
        }

        public float[] ReadTransposed(string name)
        {
            var source = _names[name];
            string gguf = source.Gguf;
            var shape = source.Shape;
            if (shape.Length != 2)
            {
                throw new ArgumentException($"'{name}' is [{string.Join(", ", shape)}], not a matrix.", nameof(name));
            }

            // Chunks of stored rows are read through a pooled buffer and scattered into the transposed result (with
            // Llama's q / k rows put back in order on the way), so the stored order never exists as a full array.
            int rows = shape[0], columns = shape[1], start = Math.Max(0, source.Expert) * rows;   // an expert's first row
            int? heads = Permuted(gguf);
            int headDim = heads is { } h ? rows / h : 1, half = headDim / 2;
            var values = GC.AllocateUninitializedArray<float>(checked(rows * columns));
            int chunkRows = Math.Max(1, (1 << 22) / Math.Max(1, columns));
            float[] chunk = System.Buffers.ArrayPool<float>.Shared.Rent(chunkRows * columns);
            try
            {
                for (int r0 = 0; r0 < rows; r0 += chunkRows)
                {
                    int n = Math.Min(chunkRows, rows - r0), first = r0;
                    _file.ReadRows(gguf, start + r0, chunk.AsSpan(0, n * columns));
                    Idrak.Abstraction.Devices.HostParallel.For(columns, Math.Max(1, (1 << 14) / n), (c0, c1) =>
                    {
                        const int Tile = 64;
                        for (int t0 = 0; t0 < n; t0 += Tile)
                        {
                            int t1 = Math.Min(n, t0 + Tile);
                            for (int c = c0; c < c1; c++)
                            {
                                int column = c * rows;
                                for (int r = t0; r < t1; r++)
                                {
                                    int from = first + r;
                                    int to = heads is null ? from : from - from % headDim + (from % headDim % 2) * half + from % headDim / 2;
                                    values[column + to] = chunk[r * columns + c];
                                }
                            }
                        }
                    });
                }
            }
            finally
            {
                System.Buffers.ArrayPool<float>.Shared.Return(chunk);
            }

            Subtract(values, source.Offset);
            return values;
        }

        // The heads whose q / k rows llama.cpp interleaved in the tensor gguf (families that store them so), else null.
        private int? Permuted(string gguf) =>
            _interleavedQueryKeys && gguf.Contains(".attn_q.", StringComparison.Ordinal) ? _heads
            : _interleavedQueryKeys && gguf.Contains(".attn_k.", StringComparison.Ordinal) ? _kvHeads
            : null;

        public void Dispose() => _file.Dispose();

        // The file this store reads (ConvertedCopies writes a converted copy beside it from its tensors).
        internal GgufFile File => _file;

        // Each GGUF tensor's Hugging Face tensors, sorted by the GGUF tensor's name then by expert (made at the first ask).
        private (string Gguf, int Expert, string Hf)[]? _parts;

        /// <summary>
        /// The Hugging Face tensors the GGUF tensor <paramref name="gguf"/> holds, in the order its bytes lie: each expert's
        /// rows of a stack of experts, else the one tensor (none where the store gives it no name); and the heads whose
        /// rows Llama's file interleaves (null: its rows lie as the Hugging Face tensor has them).
        /// </summary>
        internal (string[] Parts, int? Heads) PartsOf(string gguf)
        {
            var parts = Volatile.Read(ref _parts);
            if (parts is null)
            {
                parts = [.. _names.Select(p => (p.Value.Gguf, Math.Max(0, p.Value.Expert), p.Key))];
                Array.Sort(parts, (a, b) => string.CompareOrdinal(a.Gguf, b.Gguf) is var c and not 0 ? c : a.Expert.CompareTo(b.Expert));
                Volatile.Write(ref _parts, parts);
            }

            int lo = 0, hi = parts.Length;
            while (lo < hi)
            {
                int mid = (lo + hi) / 2;
                if (string.CompareOrdinal(parts[mid].Gguf, gguf) < 0)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid;
                }
            }

            var found = new List<string>();
            for (int i = lo; i < parts.Length && parts[i].Gguf == gguf; i++)
            {
                found.Add(parts[i].Hf);
            }

            return ([.. found], Permuted(gguf));
        }

        // The stored row a Hugging Face row of a q / k tensor lies at (Llama's interleaved halves), for a writer putting
        // rows back as the file holds them.
        internal static int StoredRowOf(int r, int headDim) => StoredRow(r, headDim);

        // Row h·headDim + 2i + a moves to h·headDim + a·headDim/2 + i, in place (one head's rows are buffered at a time).
        private static void Unpermute(float[] values, int heads, int rows, int columns)
        {
            int headDim = rows / heads, half = headDim / 2;
            var head = new float[headDim * columns];
            for (int h = 0; h < heads; h++)
            {
                var block = values.AsSpan(h * headDim * columns, headDim * columns);
                block.CopyTo(head);
                for (int i = 0; i < half; i++)
                {
                    for (int a = 0; a < 2; a++)
                    {
                        head.AsSpan((i * 2 + a) * columns, columns).CopyTo(block[((a * half + i) * columns)..]);
                    }
                }
            }
        }
    }
}
