// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Cli.Shared;
using Idrak.Data;
using Idrak.Data.Abstractions;
using Idrak.Diagnostics;
using Idrak.Generation;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Text;
using Idrak.Text.Abstractions;

namespace Idrak.Cli.Commands.Train;

/// <summary>
/// The fine-tuning tool: LoRA and DoRA adapters (over a float, bfloat16, or frozen int4 or int8 base: QLoRA-style, not
/// NF4 with double quantization) on any dataset, preference losses, evaluation, chat, export,
/// downloads and model information, run by <c>idrak tune</c> (<see cref="TuneCommand"/>, which turns idrak's options
/// into these). <see cref="Parse"/> reads the arguments (an <see cref="ArgumentException"/> or
/// <see cref="FormatException"/> for a bad one) and <see cref="Execute"/> runs the command.
/// </summary>
internal sealed class TuneTool(ToolConsole console)
{
    public const string Usage = """
        Fine-tune pretrained language models (LoRA, also over a frozen int4 or int8 base: QLoRA-style, not NF4) on any
        dataset, evaluate, chat and export.

          idrak tune train <model> <data…> --out <dir>    tune adapters on the data and write them (PEFT format) with
                                                          idrak-tuning.json (base model, system prompt, max length)
          idrak tune evaluate <model> <data…>             loss and answer scores on held-out conversations (greedy answers against
                                                          the references); with --adapter DIR, the base model and the adapter side by side
          idrak tune chat <model> [message…]              chat, streamed (the messages given, else one per line typed)
          idrak tune export <model> --out <dir>           merge the adapter into the weights and write a Hugging Face checkpoint
          idrak tune download <model id…>                 download models and print their folders
          idrak tune info <model>                         what the loader made of a model

        <model>: any chat or base model the library loads (its own tokenizer and chat template): a Hugging Face id (owner/name,
        found in a cache or downloaded once; HF_TOKEN for gated models), a model folder, a .gguf file, store:name (the local model store), or an
        adapter folder written by train (its base model and the adapter).

        <data…>: files, folders, hf:, github:, kaggle:, zenodo: or URLs (JSON Lines, JSON, CSV, Parquet, text), or a recipe
        (.json with "sources"), as idrak data reads them. Conversations train the assistant's turns; text rows every token. Map
        columns into a conversation with user / assistant / system templates after "?" (joined with "&"):
          idrak tune train owner/model "data.csv?user={question}&assistant={answer}" --out adapters/qa

        Data:      --eval F|spec (evaluation data), --eval-fraction F (hold out a fraction; evaluate with the same data and
                   fraction scores that part), --system S (added to conversations without one), --kind auto|chat|text,
                   --max-rows N, --seed N, --min-chars N, --max-chars N, --no-dedup, --mix, --no-shuffle, --balance N (answers from a
                   short list, such as labels: rarer answers repeated, up to N times, towards the most common one's count)
        Training:  --rank 16, --alpha 32, --lr 2e-4, --epochs 1, --max-length 2048, --batch-tokens 4096, --accumulate 1,
                   --targets q,k,v,o,gate,up,down, --save-every N, --eval-every N, --resume-from DIR (a stopped cluster
                   run's checkpoint-STEP: its adapters, optimizer state and step), --checkpointing | --no-checkpointing
                   (default: off, turned on if a step runs out of device memory even with --recompute), --recompute (recompute the
                   feed-forward activations in the backward pass: a fifth less activation memory for one kernel per block;
                   default: turned on first when a step runs out of device memory), --bf16-activations (hold the activations
                   as bfloat16 between the passes: half their memory; default: turned on second), --activation-type TYPE (hold
                   them in another element type: fp8, int8, a plug-in's; IDRAK_ACTIVATION_TYPE), --no-activation-estimate
                   (start from these settings and step down only when a step runs out of device memory; default: each
                   batch shape starts at the rung its estimated memory fits, IDRAK_ACTIVATION_ESTIMATE), --no-packing,
                   --no-graphs, --fp8 (the frozen base's forward products in FP8, checked against bfloat16 first),
                   --adapter DIR (continue training an adapter), --time-steps (time a few steps instead of training),
                   --cpu-optimizer (the optimizer's update on the CPU, its state in system memory),
                   --optimizer adamw|adam|adamw8bit|sgd (adamw/TYPE and adam/TYPE hold their moments in an element type:
                   adamw/bf16, adamw/fp8; under 8 bits coarser), --weight-decay 0, --momentum 0.9 (sgd),
                   --schedule cosine|linear|constant|wsd, --warmup 0.03 (fraction of the steps), --min-lr 0, --decay 0.2 (wsd),
                   --loss sft|dpo|orpo|simpo (dpo, orpo, simpo: preference rows with prompt, chosen and rejected), --beta B
                   (dpo 0.1, orpo's lambda 0.1, simpo 2), --margin G (simpo 1), --adapter-type lora|dora
        Images:    a vision-language model (its family registered by a plug-in, -P) tunes on conversations with images: messages
                   or ShareGPT files (JSON or JSON Lines; LlamaFactory's "images" list and <image> placeholders), --data-format
                   auto|messages|sharegpt (default: told from the first record), --images DIR|ZIP (where relative image paths are
                   found; default: the data file's folder; a zip is read in place), --image-transform P (as run's), --vision
                   K=V[,K=V] (the family's options, as run's --vision-option), --grayscale, --train-projector or --parts projector
                   (the projector trains beside the adapters and is saved with them), --feature-cache memory|disk (the frozen
                   tower's output kept between steps and epochs; disk: under --cache). The adapter keeps tuning_images.json,
                   which run, chat and serve apply with --adapter; -v shows the images, blocks, image tokens, cache hits and memory
        Audio:     an audio-language model (its family registered by a plug-in, -P) tunes on conversations with sounds (messages
                   audio parts, ShareGPT <audio> markers with an "audios" list) or speech transcripts ({"audio", "text"} rows,
                   --data-format transcripts), --audio DIR|ZIP (where relative sound paths are found), --audio-prompt TEXT
                   (a transcript's prompt after the sound; "Transcribe."), --parts audio-projector (or audio-encoder: the
                   model's audio part trains beside the adapters and is saved with them; frozen otherwise)
        Scores:    --metric cer|wer (answers generated on the evaluation data and scored against the references; any metric a
                   plug-in registers in TuningMetrics), --metric-every N (steps; default: each epoch), --metric-samples K (the first
                   K; 0: all)
        Evaluate:  --adapter DIR, --samples 100 (0: all), --batch 8, --max-new 512, --metric auto|number|exact|contains|f1|cer|wer
                   (auto: number for "#### n" references, else f1; or any registered metric), --out F.jsonl,
                   --choices a,b,c | auto (the answer is one of these: each is scored as the model's answer, the most likely one
                   taken, nothing generated; auto: the distinct answers in the data; accuracy and recall per answer)
        Chat:      --system S, --max-new N, --temperature T (0: greedy)
        Model:     --cuda | --gpu | --cpu | --device cuda:N | vulkan:N (default: the best GPU found, else the CPU; any CUDA
                   GPU works, the faster kernels load where the GPU has them), --int8 | --int4 | --bf16 | --weights F (base
                   weights: any packed format, element type or rules such as "experts=int4;embed=fp8"), --context N,
                   --kv8 | --kv16 | --kv FORMAT (float32, int8, bfloat16 or any element type), --no-think, --offload, --gpu-memory GiB,
                   --dtype auto | float32 | bf16 | f16 (the element type the products compute in: auto, the default, what the GPU
                   computes natively, said per device; IDRAK_DEFAULT_DTYPE), --matmul fp32|bf16|fp8 (the products' precision over it),
                   --device-layers N | auto (chat and evaluate of a model larger than the GPU: N layers on it, the rest computed by
                   the CPU from system memory; training keeps every layer on the device, --offload staging what does not fit),
                   --moe-experts resident | offload | auto (chat and evaluate of a mixture-of-experts model: offload keeps the
                   most used experts on the GPU and the rest in system memory; training keeps every expert resident)
        """;

    /// <summary>The commands, the first argument.</summary>
    public static readonly string[] Commands = ["train", "evaluate", "chat", "export", "download", "info"];

    /// <summary>The options that take a value.</summary>
    public static readonly string[] ValueOptions =
    [
        "--device", "--kv", "--context", "--out", "--eval", "--adapter", "--rank", "--alpha", "--lr", "--epochs", "--max-length", "--batch-tokens",
        "--accumulate", "--save-every", "--eval-every", "--targets", "--optimizer", "--weight-decay", "--momentum", "--schedule", "--warmup",
        "--min-lr", "--decay", "--loss", "--beta", "--margin", "--adapter-type", "--gpu-memory", "--matmul", "--samples", "--batch", "--max-new",
        "--metric", "--choices", "--temperature", "--eval-fraction", "--system", "--kind", "--max-rows", "--seed", "--min-chars", "--max-chars",
        "--balance", "--data-format", "--images", "--image-transform", "--vision", "--vision-option", "--parts", "--feature-cache", "--metric-every",
        "--metric-samples", "--audio", "--audio-prompt", "--resume-from", "--device-layers", "--moe-experts", "--dtype", "--weights", "--activation-type",
    ];

    /// <summary>The flags.</summary>
    public static readonly string[] Flags =
    [
        "--cuda", "--gpu", "--cpu", "--int8", "--bf16", "--int4", "--kv8", "--kv16", "--no-think", "--no-checkpointing", "--checkpointing",
        "--recompute", "--bf16-activations", "--no-activation-estimate", "--no-packing", "--no-graphs", "--fp8", "--time-steps", "--offload", "--cpu-optimizer",
        "--no-shuffle", "--no-dedup", "--mix", "--train-projector", "--grayscale",
    ];

    /// <summary>
    /// The options of train that set up a fine-tuning session: the adapters (rank, alpha, targets, type, an adapter to go
    /// on with), the optimizer and its schedule, the lengths and the model's loading. idrak distill and idrak reinforce
    /// take them and pass them on as they are, so their parsing is this tool's (distill's own <c>--alpha</c> is its mixing
    /// weight: it takes this one as <c>--lora-alpha</c>).
    /// </summary>
    public static readonly string[] SessionValueOptions =
    [
        "--rank", "--alpha", "--lr", "--max-length", "--batch-tokens", "--accumulate", "--targets", "--optimizer", "--weight-decay", "--momentum", "--schedule",
        "--warmup", "--min-lr", "--decay", "--adapter-type", "--adapter", "--context", "--matmul", "--gpu-memory", "--dtype", "--activation-type",
    ];

    /// <summary>The flags of train that set up a fine-tuning session (the activations' memory, the packing, FP8, the optimizer's place, offloading).</summary>
    public static readonly string[] SessionFlags =
        ["--no-packing", "--checkpointing", "--no-checkpointing", "--recompute", "--bf16-activations", "--no-activation-estimate", "--no-graphs", "--fp8", "--cpu-optimizer",
            "--offload"];

    private readonly TextWriter _out = console.Out;
    private readonly TextWriter _error = console.Error;
    private readonly List<string> positional = [];
    private IKeyValueLayout? kvLayout;
    private bool int8, bf16, int4, kv8, kv16, noThink, profileTraining, offload;
    private string? weightType;                                             // --weights: any other packed format, element type or rules
    private bool shuffleRows = true, dedupRows = true, mixByWeight;
    private int context = 4096, samples = 100, maxNew = 512, evaluationBatch = 8, seed, minChars, maxChars;
    private long maxRows;
    private long? gpuMemoryLimit;
    private int balance;
    private double evalFraction;
    private string? output, evalFile, adapterFolder, systemPrompt, choices, deviceLayers, moeExperts, dtype;
    private float? temperature;
    private string metric = ChatEvaluation.Auto;

    // The library's answer metrics: with auto, what --metric names for the answers of held-out rows (ChatEvaluation).
    private static readonly string[] AnswerMetrics = [TuningMetrics.NumberMatch, TuningMetrics.ExactMatch, TuningMetrics.ContainsMatch, TuningMetrics.WordF1];
    private RowKind rowKind = RowKind.Auto;
    private MatMulPrecision? matmul;
    private FineTuningOptions tuning = new();
    private string optimizerName = "adamw", scheduleName = "cosine", lossName = "sft", adapterType = "lora";
    private float weightDecay, momentum = 0.9f, decayFraction = 0.2f;
    private float? beta, margin;
    private Device device = Device.Default;                                    // the best GPU found, else the CPU

    // Images (a vision-language model) and answer scores.
    private string? dataFormat, imagesRoot, imageTransform, featureCache, tuningMetric, audiosRoot, audioPrompt;
    private readonly List<string> visionItems = [], parts = [];
    private bool grayscale;
    private int metricEvery, metricSamples;
    private TuningImages preparation = TuningImages.None;

    // Set by Execute.
    private IKeyValueLayout cacheLayout = null!;
    private Downloader downloads = null!;
    private readonly JsonSerializerOptions readable = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private string baseModel = "";

    /// <summary>The arguments that are not options: the command, the model, the data or messages.</summary>
    public IReadOnlyList<string> Positional => positional;

    /// <summary>The <c>--out</c> value.</summary>
    public string? Output => output;

    /// <summary>The device the command runs on.</summary>
    public Device Device => device;

    /// <summary>
    /// Called by train once the model is loaded and the data tokenized, before training (idrak distill sets it): receives
    /// the model, the training and evaluation sequences and the training options, and returns the options to train with,
    /// or null when it has done the work itself and nothing is to be trained (the command then ends with exit code 0).
    /// </summary>
    public Func<PretrainedModel, IReadOnlyList<TrainingSequence>, IReadOnlyList<TrainingSequence>?, FineTuningOptions, FineTuningOptions?>? BeforeTraining { get; set; }

    /// <summary>
    /// Set by idrak reinforce and idrak distill --on-policy: train then loads the model (its adapter kept separate, to go on
    /// training it) with this tool's device, weights and process settings, and hands it with the training options to this
    /// work instead of reading data and calling the fine-tuner; the work trains through a session of its own, writes the
    /// adapter to <see cref="Output"/> and returns the exit code. On 0 the adapter folder's manifest is written as train
    /// writes it. The data given after the model is read with <see cref="ReadChats"/>; none is needed.
    /// </summary>
    public Func<PretrainedModel, FineTuningOptions, int>? Session { get; set; }

    /// <summary>The base model as named (an adapter folder's base model when the model given was one), once a command runs.</summary>
    public string BaseModel => baseModel;

    /// <summary>Whether to show the run plan in full (idrak's <c>-v</c>): images, blocks, image tokens, every batch, cache hits and memory.</summary>
    public bool Verbose { get; set; }

    /// <summary>Where the "disk" feature cache keeps image features (null: the library's default folder).</summary>
    public string? FeatureFolder { get; set; }

    /// <summary>Reads the arguments; false when they ask for the help.</summary>
    public bool Parse(IReadOnlyList<string> args)
    {
        for (int i = 0; i < args.Count; i++)
        {
            string Next() => i + 1 < args.Count ? args[++i] : throw new ArgumentException($"{args[i]} needs a value.");
            string option = args[i];
            int NextInt() => Next() is var text && int.TryParse(text, CultureInfo.InvariantCulture, out int value) ? value : throw new ArgumentException($"{option} needs a whole number, not '{text}'.");
            float NextFloat() => Next() is var text && float.TryParse(text, CultureInfo.InvariantCulture, out float value) ? value : throw new ArgumentException($"{option} needs a number, not '{text}'.");
            switch (args[i])
            {
                case "--cuda": device = Device.Cuda(); break;
                case "--gpu": device = Gpu(); break;
                case "--device":
                    device = Next() switch
                    {
                        "gpu" => Gpu(),
                        var name => ParseDevice(name),
                    };
                    break;
                case "--cpu": device = Device.Cpu; break;
                case "--int8": int8 = true; break;
                case "--bf16": bf16 = true; break;
                case "--int4": int4 = true; break;
                case "--weights": weightType = Next(); break;
                case "--kv8": kv8 = true; break;
                case "--kv16": kv16 = true; break;
                case "--kv":
                    string kvName = Next();
                    kvLayout = KeyValueLayouts.Find(kvName)
                        ?? throw new ArgumentException($"--kv {kvName}: unknown format ({string.Join(", ", KeyValueLayouts.Names)}, or any registered element type that can be read and written).");
                    break;
                case "--no-think": noThink = true; break;
                case "--context": context = NextInt(); break;
                case "--out" or "-o": output = Next(); break;
                case "--eval": evalFile = Next(); break;
                case "--adapter": adapterFolder = Next(); break;
                case "--rank": tuning = tuning with { Rank = NextInt() }; break;
                case "--alpha": tuning = tuning with { Alpha = NextFloat() }; break;
                case "--lr": tuning = tuning with { LearningRate = NextFloat() }; break;
                case "--epochs": tuning = tuning with { Epochs = NextInt() }; break;
                case "--max-length": tuning = tuning with { MaxLength = NextInt() }; break;
                case "--batch-tokens": tuning = tuning with { BatchTokens = NextInt() }; break;
                case "--accumulate": tuning = tuning with { GradientAccumulation = NextInt() }; break;
                case "--save-every": tuning = tuning with { SaveEvery = NextInt() }; break;
                case "--resume-from": tuning = tuning with { ResumeFrom = Next() }; break;
                case "--eval-every": tuning = tuning with { EvaluateEvery = NextInt() }; break;
                case "--targets": tuning = tuning with { Targets = Next().Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries) }; break;
                case "--no-checkpointing": tuning = tuning with { Checkpointing = false }; break;
                case "--checkpointing": tuning = tuning with { Checkpointing = true }; break;
                case "--recompute": tuning = tuning with { RecomputeFeedForward = true }; break;
                case "--bf16-activations": tuning = tuning with { BFloat16Activations = true }; break;
                case "--activation-type": tuning = tuning with { ActivationType = ActivationMemory.Choose(Next(), compress: true)?.Name ?? "float32" }; break;
                case "--no-activation-estimate": tuning = tuning with { EstimateActivations = false }; break;
                case "--no-packing": tuning = tuning with { Packing = false }; break;
                case "--no-graphs": tuning = tuning with { CudaGraphs = false }; break;
                case "--fp8": tuning = tuning with { Float8 = true }; break;
                case "--time-steps": profileTraining = true; break;
                case "--offload": offload = true; break;
                case "--device-layers": deviceLayers = Next(); break;
                case "--moe-experts": moeExperts = Next(); break;
                case "--dtype": dtype = Next(); break;
                case "--cpu-optimizer": tuning = tuning with { HostOptimizer = true }; break;
                case "--optimizer": optimizerName = Next().ToLowerInvariant(); break;
                case "--weight-decay": weightDecay = NextFloat(); break;
                case "--momentum": momentum = NextFloat(); break;
                case "--schedule": scheduleName = Next().ToLowerInvariant(); break;
                case "--warmup": tuning = tuning with { WarmupFraction = NextFloat() }; break;
                case "--min-lr": tuning = tuning with { MinLearningRate = NextFloat() }; break;
                case "--decay": decayFraction = NextFloat(); break;
                case "--loss": lossName = Next().ToLowerInvariant(); break;
                case "--beta": beta = NextFloat(); break;
                case "--margin": margin = NextFloat(); break;
                case "--adapter-type": adapterType = Next().ToLowerInvariant(); break;
                case "--gpu-memory": gpuMemoryLimit = (long)(double.Parse(Next(), CultureInfo.InvariantCulture) * (1L << 30)); break;
                case "--matmul":
                    matmul = Next() switch
                    {
                        "fp32" or "float32" => MatMulPrecision.Float32,
                        "bf16" or "bfloat16" => MatMulPrecision.BFloat16,
                        "fp8" or "float8" => MatMulPrecision.Float8,
                        var other => throw new ArgumentException($"--matmul {other}: use fp32, bf16 or fp8."),
                    };
                    break;
                case "--samples": samples = NextInt(); break;
                case "--batch": evaluationBatch = NextInt(); break;
                case "--max-new": maxNew = NextInt(); break;
                case "--metric":
                    // auto and the answer metrics score the answers of held-out rows (ChatEvaluation); any other registered
                    // metric scores generated text on conversation files, while training and in evaluate.
                    string metricName = Next();
                    string named = metricName.Equals(ChatEvaluation.Auto, StringComparison.OrdinalIgnoreCase) ? ChatEvaluation.Auto
                        : TuningMetrics.Find(metricName)?.Name ?? throw new ArgumentException(
                            $"--metric {metricName}: use auto or a registered metric: {string.Join(", ", TuningMetrics.Names)} ({string.Join(", ", AnswerMetrics)} "
                            + "score answers to questions, the others generated text against the reference).");
                    if (named == ChatEvaluation.Auto || AnswerMetrics.Contains(named, StringComparer.Ordinal))
                    {
                        metric = named;
                    }
                    else
                    {
                        tuningMetric = named;
                    }

                    break;
                case "--metric-every": metricEvery = NextInt(); break;
                case "--metric-samples": metricSamples = NextInt(); break;
                case "--data-format": dataFormat = Next(); break;
                case "--images": imagesRoot = Next(); break;
                case "--audio": audiosRoot = Next(); break;
                case "--audio-prompt": audioPrompt = Next(); break;
                case "--image-transform": imageTransform = imageTransform is null ? Next() : $"{imageTransform},{Next()}"; break;
                case "--vision" or "--vision-option": visionItems.AddRange(Next().Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)); break;
                case "--grayscale": grayscale = true; break;
                case "--parts": parts.AddRange(Next().Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)); break;
                case "--train-projector": parts.Add(VisionTuningParts.Projector); break;
                case "--feature-cache": featureCache = Next(); break;
                case "--choices": choices = Next(); break;
                case "--temperature": temperature = NextFloat(); break;
                case "--eval-fraction": evalFraction = double.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--system": systemPrompt = Next(); break;
                case "--kind": rowKind = Enum.Parse<RowKind>(Next(), ignoreCase: true); break;
                case "--max-rows": maxRows = long.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--seed": seed = NextInt(); tuning = tuning with { Seed = seed }; break;
                case "--min-chars": minChars = NextInt(); break;
                case "--max-chars": maxChars = NextInt(); break;
                case "--no-shuffle": shuffleRows = false; break;
                case "--no-dedup": dedupRows = false; break;
                case "--balance": balance = NextInt(); break;
                case "--mix": mixByWeight = true; break;
                case "-h" or "--help":
                    return false;
                case ['-', '-', ..]:
                    throw new ArgumentException($"Unknown option {args[i]}.");
                default: positional.Add(args[i]); break;
            }
        }

        // The optimizer, schedule and loss: built-in choices by name (the defaults are the library's own: AdamW, cosine,
        // token cross-entropy).
        tuning = tuning with
        {
            WeightDecay = weightDecay,
            Optimizer = optimizerName == "adamw" ? null : OptimizerKinds.Find(optimizerName) is not null
                ? OptimizerKinds.Factory(optimizerName, new OptimizerSettings(tuning.LearningRate, weightDecay, momentum))
                : throw new ArgumentException($"--optimizer {optimizerName}: use {string.Join(", ", OptimizerKinds.Names)}."),
            Scheduler = scheduleName == "cosine" ? null : LearningRateSchedules.Find(scheduleName) is not null
                ? LearningRateSchedules.Factory(scheduleName, new LearningRateScheduleSettings(tuning.WarmupFraction, tuning.MinLearningRate, decayFraction))
                : throw new ArgumentException($"--schedule {scheduleName}: use {string.Join(", ", LearningRateSchedules.Names)}."),
            Loss = lossName switch
            {
                "sft" => null,
                "dpo" => FineTuningLosses.Dpo(beta ?? 0.1f),
                "orpo" => FineTuningLosses.Orpo(beta ?? 0.1f),
                "simpo" => FineTuningLosses.SimPo(beta ?? 2f, margin ?? 1f),
                _ => throw new ArgumentException($"--loss {lossName}: use sft, dpo, orpo or simpo."),
            },
            Dora = adapterType switch
            {
                "lora" => false,
                "dora" => true,
                _ => throw new ArgumentException($"--adapter-type {adapterType}: use lora or dora."),
            },
        };
        if (lossName != "sft")
        {
            rowKind = RowKind.Preference;                                       // rows as prompt, chosen and rejected
        }

        // The images' preparation, the data format and the feature cache, checked by name before anything loads.
        preparation = TuningImages.Parse(imageTransform, visionItems, grayscale);
        if (dataFormat is not null && !dataFormat.Equals("auto", StringComparison.OrdinalIgnoreCase) && TuningDataFormats.Find(dataFormat) is null)
        {
            throw new ArgumentException($"--data-format {dataFormat}: use auto, {string.Join(", ", TuningDataFormats.Names)}.");
        }

        if (featureCache is not null && !FeatureCaches.Names.Contains(featureCache, StringComparer.OrdinalIgnoreCase))
        {
            throw new ArgumentException($"--feature-cache {featureCache}: use {string.Join(", ", FeatureCaches.Names)}.");
        }

        if (metricEvery < 0 || metricSamples < 0)
        {
            throw new ArgumentException("--metric-every and --metric-samples are 0 or more.");
        }

        return true;
    }

    /// <summary>What is missing from the arguments for the command to run (null when nothing is).</summary>
    public string? Problem()
    {
        string command = positional.Count > 0 ? positional[0] : "";
        return !Commands.Contains(command) ? $"Give a command: {string.Join(", ", Commands)}."
            : positional.Count < 2 ? (command == "download" ? "download needs one or more model ids." : $"{command} needs a model.")
            : (command is "evaluate" || command is "train" && Session is null) && positional.Count < 3 ? $"{command} needs data after the model."
            : command is "train" or "export" && output is null ? $"{command} needs --out DIR."
            : null;
    }

    /// <summary>Runs the parsed command; returns the exit code (1 when it fails, with the reason on the error output).</summary>
    public int Execute()
    {
        // The settings the tool changes for the whole process, put back afterwards (idrak runs it in-process). The ranks of
        // a simulated cluster run it at once in one process: the first in keeps the settings as they were and the last out
        // puts them back, so a rank never takes another rank's bfloat16 for the process's own and leaves it on.
        lock (ProcessSettingsGate)
        {
            if (s_running++ == 0)
            {
                s_saved = (MixedPrecision.Chosen, Device.Default, ComputeResources.OffloadToHostMemory, ComputeResources.GpuMemoryLimit);
            }
        }

        try
        {
            if (offload)
            {
                ComputeResources.OffloadToHostMemory = true;
            }

            if (gpuMemoryLimit is { } limit)
            {
                ComputeResources.GpuMemoryLimit = limit;
            }

            return Run();
        }
        finally
        {
            lock (ProcessSettingsGate)
            {
                if (--s_running == 0)
                {
                    (MixedPrecision.Chosen, Device.Default) = (s_saved.Precision, s_saved.Device);
                    (ComputeResources.OffloadToHostMemory, ComputeResources.GpuMemoryLimit) = (s_saved.Offload, s_saved.Limit);
                }
            }
        }
    }

    // The process-wide settings as they were before the first of the runs under way (Execute).
    private static readonly Lock ProcessSettingsGate = new();
    private static int s_running;
    private static (MatMulPrecision? Precision, Device Device, bool Offload, long? Limit) s_saved;

    private int Run()
    {
        string command = positional[0];

        // A rank of a cluster (idrak cluster sim, or tune --cluster) trains on its device with its collectives; the
        // process-wide default device stays as it is (the ranks of a simulation share the process).
        if (Cluster.ClusterSession.Current is { } rank)
        {
            device = rank.Device;
            tuning = tuning with { Cluster = rank.Collectives, ClusterOptions = rank.Context.Options };
        }

        // The products in the run's element type (--dtype, IDRAK_DEFAULT_DTYPE, else auto: bfloat16 tensor cores
        // where the device computes them, float32 sums), forward and backward, unless --matmul names a precision.
        MixedPrecision.Default = matmul ?? MixedPrecision.For(ElementTypes.Choose(dtype, "--dtype", device).Type);
        if (Cluster.ClusterSession.Current is null)
        {
            Device.Default = device;
        }
        cacheLayout = kvLayout ?? KeyValueLayouts.For(kv8 ? KeyValueFormat.Int8 : kv16 ? KeyValueFormat.BFloat16 : KeyValueFormat.Float32);
        downloads = console.CreateDownloader();

        // <model> may be an adapter folder from train: its base model, with the adapter (and its system prompt as the default).
        baseModel = positional[1];
        TuningManifest? manifest = command != "download" && Directory.Exists(baseModel) ? TuningManifest.Read(baseModel) : null;
        if (manifest is not null)
        {
            adapterFolder ??= baseModel;
            baseModel = manifest.BaseModel;
            systemPrompt ??= manifest.System;
            _out.WriteLine($"adapter {adapterFolder}: tuned from {baseModel}{(manifest.System is null ? "" : $", system prompt \"{manifest.System}\"")}");
        }

        try
        {
            switch (command)
            {
                case "train" when Session is { } work:
                    return RunSession(work);
                case "train":
                    return Train();
                case "evaluate":
                    return Evaluate();
                case "chat":
                    return Chat();
                case "export":
                {
                    if (int8 || int4 || bf16 || weightType is not null)
                    {
                        _error.WriteLine("export merges into float weights: leave out --int8, --int4, --bf16 and --weights.");
                        return 1;
                    }

                    if (adapterFolder is null)
                    {
                        _error.WriteLine("export needs an adapter: an adapter folder as <model>, or --adapter DIR.");
                        return 1;
                    }

                    using var model = Load(merge: false);
                    model.SaveHuggingFace(output!);
                    _out.WriteLine($"merged model written to {output} (bfloat16 safetensors, config and tokenizer files)");
                    return 0;
                }

                case "download":
                    foreach (var id in positional.Skip(1))
                    {
                        string folder = ModelSource.Resolve(id, downloader: downloads);
                        _out.WriteLine($"{id}: {folder}");
                        foreach (var file in Directory.GetFiles(folder).Order(StringComparer.Ordinal))
                        {
                            _out.WriteLine($"  {Downloader.Size(new FileInfo(file).Length),10}  {Path.GetFileName(file)}");
                        }
                    }

                    return 0;

                default:
                {
                    using var model = Load(merge: true);
                    _out.WriteLine(model.Spec.ToJson());
                    _out.WriteLine(model.JinjaTemplate is { } t ? $"chat template: {t.Source.Length} characters, stops [{string.Join(", ", t.StopSequences)}]" : "no chat template");
                    return 0;
                }
            }
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or ArgumentException or NotSupportedException
                                       or ResourceLimitExceededException or HttpRequestException)
        {
            console.Clear();
            bool family = ex is NotRegisteredException { Registry: nameof(Idrak.Models.Abstractions.VisionFamilies) };
            _error.WriteLine($"error: {ex.Message}{(family ? " Load its plug-in with -P (--plugin)." : "")}");
            return 1;
        }
    }

    // --max-length within the model's context.
    private void FitLength(PretrainedModel model)
    {
        if (tuning.MaxLength >= model.MaxPositions)
        {
            _out.WriteLine($"--max-length {tuning.MaxLength} is beyond the model's context of {model.MaxPositions} positions; using {model.MaxPositions - 1}");
            tuning = tuning with { MaxLength = model.MaxPositions - 1 };
        }
    }

    // train with a session's work of its own (Session): the model loaded as train loads it, the work, then the manifest.
    private int RunSession(Func<PretrainedModel, FineTuningOptions, int> work)
    {
        CheckFamily();
        var specs = positional.Skip(2).ToList();
        if (specs.Count > 0 && !HasData(specs, row => row.ContainsKey("messages")))
        {
            _error.WriteLine("error: the data has no conversation.");
            return 1;
        }

        using var model = Load(merge: false);
        FitLength(model);
        _out.WriteLine($"training on {device}…");
        int code = work(model, tuning);
        if (code == 0 && output is not null && Cluster.ClusterSession.Current is not { Rank: > 0 })
        {
            new TuningManifest { BaseModel = baseModel, System = systemPrompt, MaxLength = tuning.MaxLength }.Save(output);
        }

        return code;
    }

    /// <summary>
    /// The conversations of the data given after the model (read and normalized as train reads them: files, folders, hf:
    /// specs, column templates, --system, --max-rows), for a <see cref="Session"/>'s work; each row that is a conversation,
    /// in order. Empty when no data was given.
    /// </summary>
    public List<ChatTranscript> ReadChats()
    {
        var specs = positional.Skip(2).ToList();
        if (specs.Count == 0)
        {
            return [];
        }

        var (rows, _) = (Recipe(specs, forTraining: true) with { EvaluationFraction = 0 }).Build(downloads);
        var chats = new List<ChatTranscript>();
        foreach (var row in console.Track(rows, "data"))
        {
            if (row.ContainsKey("messages") || row.ContainsKey("conversations"))
            {
                chats.Add(ChatTranscript.FromJson(row));
            }
        }

        _out.WriteLine($"data: {chats.Count:N0} conversations from {rows.Name}");
        return chats;
    }

    // Looked at before the model is loaded, so that data that is not there or has other fields ends the run at once: whether a
    // row of the data is one the work can use, each source opened and read as far as its first. Files of conversations a
    // registered format reads (with images or sounds) count: whether they are read so is known with the model.
    private bool HasData(IReadOnlyList<string> specs, Func<JsonObject, bool> usable)
    {
        var recipe = Recipe(specs, forTraining: true) with { EvaluationFraction = 0, Deduplicate = false, Shuffle = false, MaxRows = 0 };
        bool any = false;
        foreach (var source in recipe.Sources)
        {
            any |= (recipe with { Sources = [source] }).Build(downloads).Train.Any(usable);
        }

        return any || LocalFiles(specs) && specs.Any(Detected);
    }

    // A local model whose images no registered family reads is refused before the data is looked at: its config says so.
    private void CheckFamily()
    {
        string config = Path.Combine(baseModel, "config.json");
        if (File.Exists(config) && JsonNode.Parse(File.ReadAllText(config)) is JsonObject model && Idrak.Models.Abstractions.VisionFamilies.HasVision(model) && (string?)model["architectures"]?[0] is { } architecture)
        {
            _ = Idrak.Models.Abstractions.VisionFamilies.Get(architecture);
        }
    }

    private static bool Detected(string file)
    {
        try
        {
            _ = TuningDataFormats.Detect(file);
            return true;
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or ArgumentException or JsonException)
        {
            return false;
        }
    }

    private static string NothingToTrainOn(bool preference) => preference ? "error: nothing to train on (no row with a prompt, a chosen and a rejected answer)."
        : "error: nothing to train on (no conversation with an assistant turn and no text).";

    private int Train()
    {
        CheckFamily();
        var specs = positional.Skip(2).ToList();
        bool preference = rowKind == RowKind.Preference;
        if (TranscriptsAsked(specs))
        {
            _ = DataFormat is { } format ? TuningDataFormats.Get(format) : null;
        }
        else if (!HasData(specs, row => preference || row.ContainsKey("text") || row["messages"] is JsonArray turns && turns.Any(t => (string?)t?["role"] == "assistant")))
        {
            _error.WriteLine(NothingToTrainOn(preference));
            return 1;
        }

        if (evalFile is not null)
        {
            _ = HasData([evalFile], _ => true);
        }

        // Training keeps the adapter separate (to continue training it); a new adapter is added otherwise.
        using var model = Load(merge: false);
        FitLength(model);

        if (ReadsTranscripts(model, specs))
        {
            return TrainOnTranscripts(model, specs);
        }

        var encoder = new ChatTranscriptEncoder(model.JinjaTemplate ?? throw new InvalidOperationException("The model has no chat template."),
            model.Tokenizer ?? throw new InvalidOperationException("The model has no tokenizer."));
        var recipe = Recipe(specs, forTraining: true);
        var counts = new RecipeCounts();
        var (trainRows, heldOut) = recipe.Build(downloads, counts);
        var pairs = preference ? ReadPairs(encoder, trainRows, "training") : null;
        var train = preference ? [] : ReadSequences(encoder, trainRows, "training");
        _out.WriteLine($"data: {counts.Rows:N0} rows"
                       + (recipe.Deduplicate ? $", {counts.Duplicates:N0} repeats dropped (--no-dedup keeps them: repeats weigh what is common)" : "")
                       + (counts.OutsideLengths > 0 ? $", {counts.OutsideLengths:N0} outside the length limits" : "")
                       + (heldOut is not null ? $"; prompts held out for evaluation: {recipe.EvaluationFraction:P1}" : ""));
        if ((pairs?.Count ?? train.Count) == 0)
        {
            _error.WriteLine(NothingToTrainOn(preference));
            return 1;
        }

        if (preference && (balance > 1 || profileTraining))
        {
            _error.WriteLine("error: --balance and --time-steps are for supervised fine-tuning (--loss sft).");
            return 1;
        }

        if (balance > 1)
        {
            var (balanced, answers) = FineTuner.BalanceAnswers(train, balance, seed: seed);
            if (answers.Count is > 1 and <= 64)
            {
                _out.WriteLine($"balanced {answers.Count} answers (at most {balance}×): "
                               + string.Join(", ", answers.OrderByDescending(a => a.Before).Select(a =>
                                   $"{JsonValue.Create(model.Tokenizer!.Decode(a.Answer).Replace(encoder.AssistantEnd, "", StringComparison.Ordinal).Trim()).ToJsonString(readable)} {a.Before:N0}→{a.After:N0}")));
                train = balanced;
            }
            else
            {
                _out.WriteLine($"--balance: {answers.Count:N0} distinct answers (free text, or one): the data is used as it is");
            }
        }

        if (profileTraining)
        {
            return Profile(model, train);
        }

        var evaluationRows = evalFile is not null ? (Recipe([evalFile], forTraining: true) with { EvaluationFraction = 0 }).Build(downloads).Train : heldOut;
        var evaluation = evaluationRows is null || preference ? null : ReadSequences(encoder, evaluationRows, "evaluation");
        var evaluationPairs = evaluationRows is null || !preference ? null : ReadPairs(encoder, evaluationRows, "evaluation");
        if (BeforeTraining is { } prepare)
        {
            if (preference)
            {
                _error.WriteLine("error: this training is for conversations and texts, not preference rows (--loss sft).");
                return 1;
            }

            if (prepare(model, train, evaluation, tuning) is not { } prepared)
            {
                return 0;
            }

            tuning = prepared;
        }

        _out.WriteLine($"assistant turns start with {JsonValue.Create(encoder.AssistantHeader).ToJsonString(readable)} and end with {JsonValue.Create(encoder.AssistantEnd).ToJsonString(readable)}");
        if (evaluation is { Count: > 0 })
        {
            _out.WriteLine($"evaluation loss before training: {FineTuner.Evaluate(model, evaluation, tuning.BatchTokens, tuning.LossChunkRows):F4}");
        }

        return RunTraining(model, (progress, cancel, trace) =>
        {
            if (pairs is not null)
            {
                FineTuner.Train(model, pairs, evaluationPairs, tuning, output, progress, cancel, trace);
            }
            else
            {
                FineTuner.Train(model, train, evaluation, tuning, output, progress, cancel, trace);
            }
        }, model.SaveAdapter);
    }

    // Trains (the work given), with Ctrl+C stopping after the current step and saving what was trained so far (saveSoFar),
    // progress on the console, the evaluation loss and answer scores as they come, and the adapter folder's manifest.
    private int RunTraining(PretrainedModel model, Action<IProgress<FineTuningProgress>, CancellationToken, Action<string>> work, Action<string> saveSoFar,
        TuningVision? vision = null)
    {
        // What the adapter folder records: the base model as named here, so it loads without being told again.
        var record = new TuningManifest { BaseModel = baseModel, System = systemPrompt, MaxLength = tuning.MaxLength };
        using var cancel = new CancellationTokenSource();
        ConsoleCancelEventHandler onCancel = (_, e) =>
        {
            if (cancel.IsCancellationRequested)
            {
                return;                                                           // a second Ctrl+C quits at once
            }

            e.Cancel = true;
            cancel.Cancel();
            console.Log("stopping after the current step and saving the adapter (Ctrl+C again to quit now)…");
        };
        Idrak.Cli.Shared.Terminal.AddCancelKey(onCancel);
        try
        {
            _out.WriteLine($"training on {device}…");
            ComputeResources.ResetPeakMemoryUsage(model.Device);              // the memory figures after training are the run's
            var clock = Stopwatch.StartNew();
            float? lastEvaluation = null;
            TuningAnswerReport? lastAnswers = null;
            var progress = new Reporter<FineTuningProgress>(p =>
            {
                if (p.EvaluationLoss is { } e)
                {
                    lastEvaluation = e;
                    console.Log($"  step {p.Step}: evaluation loss {e:F4}");
                }

                if (p.Answers is { } answers)
                {
                    lastAnswers = answers;
                    console.Log($"  step {p.Step}: {Score(answers)}");
                }

                console.Progress("training", p.Step, p.TotalSteps, clock.Elapsed,
                    $"epoch {p.Epoch}/{tuning.Epochs}, loss {p.Loss:F4}, lr {p.LearningRate:G3}, {p.TokensPerSecond:N0} tokens/s");
            });

            // The trace's notable lines (graph recording, FP8, checkpoints); with -v every line (each batch, its image
            // features from the cache or encoded).
            void Trace(string line)
            {
                if (!line.StartsWith("answers at step", StringComparison.Ordinal) && (Verbose || !line.StartsWith("step ", StringComparison.Ordinal) && !line.StartsWith("evaluation batch", StringComparison.Ordinal)
                    && !line.StartsWith("  forward ", StringComparison.Ordinal)))   // answers: from the progress reports
                {
                    console.Log("  " + line);
                }
            }

            bool writes = Cluster.ClusterSession.Current is not { Rank: > 0 };   // a cluster's rank 0 writes the adapter folder
            try
            {
                work(progress, cancel.Token, Trace);
                if (writes)
                {
                    record.Save(output!);
                }

                console.Finish();
                _out.WriteLine($"trained in {Elapsed(clock.Elapsed)}{(lastEvaluation is { } l ? $", evaluation loss {l:F4}" : "")}"
                               + $"{(lastAnswers is { } a ? $", {Score(a)}" : "")}; adapter written to {Path.GetFullPath(output!)}");
            }
            catch (Idrak.Abstraction.Cluster.ClusterRunStoppedException stopped) when (stopped.Agreed)
            {
                // Ctrl+C on a cluster: the ranks agreed to stop at this step boundary, the tuner wrote the last
                // finished step's checkpoint, and rank 0 writes the adapter so far, as Ctrl+C does in one process.
                if (writes)
                {
                    saveSoFar(output!);
                    record.Save(output!);
                }

                console.Clear();
                if (writes)
                {
                    string checkpoint = Path.Combine(Path.GetFullPath(output!), $"checkpoint-{stopped.Step}");
                    _out.WriteLine($"stopped after {Elapsed(clock.Elapsed)} before step {stopped.Step} (the ranks agreed); the adapter so far written to {Path.GetFullPath(output!)}"
                                   + (Directory.Exists(checkpoint) ? $"; checkpoint {checkpoint} (--resume-from it continues)" : ""));
                }
            }
            catch (Idrak.Abstraction.Cluster.ClusterRunStoppedException stopped)
            {
                // Stopped as asked (a dashboard's stop): every rank stops at this step boundary; the tuner wrote the
                // last finished step's checkpoint in the output folder.
                console.Clear();
                if (writes)
                {
                    _out.WriteLine($"stopped as asked before step {stopped.Step}; checkpoint {Path.Combine(Path.GetFullPath(output!), $"checkpoint-{stopped.Step}")} (--resume-from it continues)");
                }
            }
            catch (OperationCanceledException)
            {
                if (writes)
                {
                    saveSoFar(output!);
                    record.Save(output!);
                }

                console.Clear();
                _out.WriteLine($"stopped after {Elapsed(clock.Elapsed)}; the adapter so far written to {Path.GetFullPath(output!)}");
            }

            if (Verbose)
            {
                ShowMemory(model, vision);
            }
        }
        finally
        {
            Idrak.Cli.Shared.Terminal.RemoveCancelKey(onCancel);
        }

        return 0;
    }

    // Whether an option asks for images (a vision-language model's data and preparation).
    private bool ImageOptionsGiven => imagesRoot is not null || imageTransform is not null || visionItems.Count > 0 || grayscale || VisionPartsGiven.Count > 0 || featureCache is not null;

    // --parts split: the vision part's names (projector, tower), and the model's other parts' (audio-encoder, audio-projector).
    private List<string> VisionPartsGiven => [.. parts.Where(p => p.Equals(VisionTuningParts.Projector, StringComparison.OrdinalIgnoreCase) || p.Equals(VisionTuningParts.Tower, StringComparison.OrdinalIgnoreCase))];

    private List<string> OtherPartsGiven => [.. parts.Except(VisionPartsGiven, StringComparer.OrdinalIgnoreCase)];

    // Whether the data is read as conversation files (TuningDataFormats: messages, ShareGPT or transcripts, with images or
    // sounds) rather than as dataset rows: when an image or audio option, --data-format or a generated-text metric asks for
    // it, or when the model reads images or sounds and the data is local .json / .jsonl files (not a recipe).
    private bool ReadsTranscripts(PretrainedModel model, IReadOnlyList<string> specs) =>
        TranscriptsAsked(specs) || (model.Vision is not null || model.Parts.Count > 0) && LocalFiles(specs);   // a model that reads images or sounds

    private static bool LocalFiles(IReadOnlyList<string> specs) =>
        specs.Count > 0 && specs.All(s => File.Exists(s) && Path.GetExtension(s).ToLowerInvariant() is ".json" or ".jsonl" && !IsRecipe(s));

    // Whether the options ask for conversation files, which must be local then.
    private bool TranscriptsAsked(IReadOnlyList<string> specs)
    {
        if (ImageOptionsGiven || dataFormat is not null || tuningMetric is not null || audiosRoot is not null || audioPrompt is not null || OtherPartsGiven.Count > 0)
        {
            return LocalFiles(specs) ? true : throw new ArgumentException(
                "Conversations with images or sounds (--images, --image-transform, --vision, --train-projector, --audio, --audio-prompt, --parts, --data-format, --metric "
                + $"{string.Join("|", TuningMetrics.Names.Except(AnswerMetrics))}) are read from local .json or .jsonl files ({TuningDataFormats.Describe().Replace("\n", "; ", StringComparison.Ordinal)}); "
                + $"not {string.Join(", ", specs.Where(s => !File.Exists(s)).DefaultIfEmpty(string.Join(", ", specs)))}.");
        }

        return false;
    }

    // A recipe file (.json with "sources"), told from its first character before it is read whole.
    private static bool IsRecipe(string path)
    {
        if (!path.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        using (var reader = new StreamReader(path))
        {
            int c;
            while ((c = reader.Read()) >= 0 && char.IsWhiteSpace((char)c))
            {
            }

            if (c != '{')
            {
                return false;
            }
        }

        try
        {
            return JsonNode.Parse(File.ReadAllText(path)) is JsonObject json && json.ContainsKey("sources");
        }
        catch (JsonException)
        {
            return false;                                                         // JSON Lines named .json
        }
    }

    // The data's format: --data-format, or told from the file's first record ("auto").
    private string? DataFormat => dataFormat is null || dataFormat.Equals("auto", StringComparison.OrdinalIgnoreCase) ? null : dataFormat;

    // The image side of a vision-language model, or null for a text model (an image option for one is an error).
    private (TuningVision? Vision, IFeatureCache? Cache) CreateVision(PretrainedModel model, TuningImages images, IReadOnlyList<string> trained)
    {
        if (model.Vision is null)
        {
            return ImageOptionsGiven
                ? throw new InvalidOperationException($"{baseModel} has no vision part (a text-only checkpoint): --images, --image-transform, --vision, --grayscale, "
                                                      + "--train-projector and --feature-cache are for a vision-language model.")
                : (null, null);
        }

        var cache = FeatureCaches.Create(featureCache ?? FeatureCaches.Memory, new FeatureCacheOptions { Folder = FeatureFolder });
        try
        {
            return (TuningVision.Create(model, images, trained, cache), cache);
        }
        catch
        {
            cache.Dispose();
            throw;
        }
    }

    // Conversations from data files through their format (images as image parts; the system prompt added to those
    // without one); the first `limit` of them when it is positive, every record still read and checked, but only the
    // images of the conversations taken read.
    private List<ChatTranscript> ReadTranscripts(IEnumerable<string> files, string what, int limit = 0)
    {
        var watch = Stopwatch.StartNew();
        var transcripts = new List<ChatTranscript>();
        var options = new TuningDataOptions { Images = imagesRoot, Audios = audiosRoot, Prompt = audioPrompt };
        foreach (string file in files)
        {
            var format = DataFormat is { } name ? TuningDataFormats.Get(name) : TuningDataFormats.Detect(file);
            using var pending = format.ReadPending(file, options);
            int taking = limit > 0 ? Math.Clamp(limit - transcripts.Count, 0, pending.Count) : pending.Count;
            for (int i = 0; i < taking; i++)
            {
                var transcript = pending.Read(i);
                transcripts.Add(systemPrompt is not null && !transcript.Messages.Any(m => m.Role == "system")
                    ? transcript with { Messages = [new ChatMessage("system", systemPrompt), .. transcript.Messages] }
                    : transcript);
            }

            _out.WriteLine($"{what}: {pending.Count:N0} conversations ({format.Name}) from {file}, {pending.Images:N0} images ({watch.Elapsed.TotalSeconds:F1} s)");
        }

        return transcripts;
    }

    // The run plan's image line: images, distinct ones, blocks per image, image tokens.
    private void ShowImages(IReadOnlyList<TrainingSequence> sequences, string what)
    {
        var images = sequences.SelectMany(s => s.Images).ToList();
        if (images.Count == 0)
        {
            return;
        }

        long tokens = sequences.Sum(s => (long)s.Tokens.Length), imageTokens = images.Sum(i => (long)i.Tokens);
        var blocks = images.Select(i => i.Blocks.Count).ToList();
        var (fewest, most) = (images.Min(i => i.Tokens), images.Max(i => i.Tokens));
        int distinct = images.Select(i => i.Image.Hash).Distinct(StringComparer.Ordinal).Count();
        _out.WriteLine($"{what} images: {images.Count:N0} in {sequences.Count(s => s.Images.Count > 0):N0} of {sequences.Count:N0} sequences ({distinct:N0} distinct), "
                       + $"blocks per image {blocks.Min()}{(blocks.Max() > blocks.Min() ? $"–{blocks.Max()}" : "")}, {imageTokens:N0} image tokens "
                       + $"({imageTokens / (double)Math.Max(1, tokens):P0} of the tokens; {fewest}{(most > fewest ? $"–{most}" : "")} per image)");
    }

    // Where the device's memory went in training, as measured: the model's weights by part, the vision encoder, the
    // trained parameters, the feature cache (host memory), and the device's peak beyond them.
    private void ShowMemory(PretrainedModel model, TuningVision? vision)
    {
        var parts = ModelMemory.Decoder(model.Network).ToList();
        if (vision?.Encoder is Module encoder)
        {
            parts.Add(new MemoryPart("encoder", ModelMemory.TensorBytes(encoder)));
        }

        long trained = model.Network.TrainableParameters().Concat(vision?.Parameters ?? []).Sum(p => 4L * p.Size);
        parts.Add(new MemoryPart("trained parameters", trained, "adapters and trained vision parts, float32; the optimizer's state adds to the peak"));
        var usage = ComputeResources.GetMemoryUsage(model.Device);
        parts.Add(ModelMemory.Activations(parts, usage));
        foreach (var part in parts)
        {
            _out.WriteLine($"memory: {part.Name} {Units.Bytes(part.Bytes)}{(part.Note is null ? "" : $" ({part.Note})")}");
        }

        _out.WriteLine($"memory: device in use {Units.Bytes(usage.InUse)}, peak {Units.Bytes(usage.Peak)}, cached {Units.Bytes(usage.Cached)}"
                       + (usage.Limit is { } limit ? $", limit {Units.Bytes(limit)}" : ""));
        if (vision is not null)
        {
            _out.WriteLine($"memory: feature cache ({vision.Cache.Name}) {vision.Cache.Count:N0} entries, {Units.Bytes(vision.Cache.Bytes)}; "
                           + $"{vision.CacheHits:N0} image features from the cache, {vision.Encoded:N0} encoded");
        }
    }

    // "cer 0.1234 on 8 answers (lower is better)".
    private static string Score(TuningAnswerReport report) =>
        FormattableString.Invariant($"{report.Metric} {report.Score.Value:F4} on {report.Answers.Count} answers ({(report.LowerIsBetter ? "lower" : "higher")} is better)");

    // train on conversation files (messages or ShareGPT), with their images through the model's vision family: the
    // library's ConversationTuning prepares and trains; the command keeps its extras between the two (balancing, profiling,
    // distill's hook, the memory report).
    private int TrainOnTranscripts(PretrainedModel model, IReadOnlyList<string> files)
    {
        if (rowKind == RowKind.Preference)
        {
            _error.WriteLine("error: conversation files (with images) train with --loss sft; preference losses read rows with prompt, chosen and rejected.");
            return 1;
        }

        if (model.Vision is null && ImageOptionsGiven)
        {
            throw new InvalidOperationException($"{baseModel} has no vision part (a text-only checkpoint): --images, --image-transform, --vision, --grayscale, "
                                                + "--train-projector and --feature-cache are for a vision-language model.");
        }

        if (tuningMetric is not null && evalFile is null && evalFraction <= 0)
        {
            _error.WriteLine($"error: --metric {tuningMetric} scores answers on evaluation data: give --eval FILE or --eval-fraction F.");
            return 1;
        }

        // The adapter being continued keeps its preparation unless the command line gives one.
        var images = !preparation.IsEmpty || adapterFolder is null ? preparation : TuningImages.Read(adapterFolder) ?? preparation;
        using var run = ConversationTuning.Prepare(model, files, new ConversationTuningOptions
        {
            Evaluation = evalFile, EvaluationFraction = evalFraction, Seed = seed, DataFormat = DataFormat, Images = imagesRoot, System = systemPrompt,
            Preparation = model.Vision is null ? TuningImages.None : images, VisionParts = VisionPartsGiven, FeatureCache = featureCache ?? FeatureCaches.Memory, FeatureFolder = FeatureFolder,
            Audios = audiosRoot, Prompt = audioPrompt, TrainedParts = OtherPartsGiven,
            Metric = tuningMetric, MetricEvery = metricEvery, MetricSamples = metricSamples, MaxNewTokens = maxNew, Think = noThink ? false : null, Tuning = tuning,
        }, new Reporter<TuningStage>(stage =>
        {
            console.Progress(stage.Name, stage.Done, stage.Total, stage.Elapsed, unit: "conversations");
            if (stage.Done == stage.Total)
            {
                console.Finish();
            }
        }), _out.WriteLine);

        if (run.Vision is not null)
        {
            ShowImages(run.TrainingSequences, "training");
            ShowImages(run.EvaluationSequences ?? [], "evaluation");
        }

        if (balance > 1)
        {
            var (balanced, answers) = FineTuner.BalanceAnswers(run.TrainingSequences, balance, seed: seed);
            _out.WriteLine(answers.Count is > 1 and <= 64 ? $"balanced {answers.Count} answers (at most {balance}×)"
                : $"--balance: {answers.Count:N0} distinct answers (free text, or one): the data is used as it is");
            if (answers.Count is > 1 and <= 64)
            {
                run.TrainingSequences = balanced;
            }
        }

        tuning = run.Tuning;
        if (profileTraining)
        {
            return Profile(model, [.. run.TrainingSequences]);
        }

        if (BeforeTraining is { } prepare)
        {
            if (prepare(model, run.TrainingSequences, run.EvaluationSequences, tuning) is not { } prepared)
            {
                return 0;
            }

            run.Tuning = tuning = prepared;
        }

        _out.WriteLine($"assistant turns start with {JsonValue.Create(run.Encoder.AssistantHeader).ToJsonString(readable)} and end with {JsonValue.Create(run.Encoder.AssistantEnd).ToJsonString(readable)}");
        if (run.EvaluationLoss() is { } before)
        {
            _out.WriteLine($"evaluation loss before training: {before:F4}");
        }

        if (run.Scorer is not null)
        {
            var clock = Stopwatch.StartNew();
            var scored = run.ScoreAnswers()!;
            _out.WriteLine($"before training: {Score(scored)}, {scored.MeanTokens:F0} tokens per answer ({clock.Elapsed.TotalSeconds:F1} s)");
        }

        // Stopped: the library saved the adapter so far; RunTraining reports it.
        return RunTraining(model, (progress, cancel, trace) =>
        {
            if (run.Train(output!, baseModel, progress, cancel, trace).Stopped)
            {
                throw new OperationCanceledException(cancel);
            }
        }, _ => { }, run.Vision);
    }

    // evaluate on conversation files (with images): the loss and answers generated and scored by a metric
    // (TuningMetrics), for the base model and, with --adapter, the adapter (its trained vision parts and preparation).
    private int EvaluateTranscripts(IReadOnlyList<string> files)
    {
        string metricName = tuningMetric ?? TuningMetrics.CharacterErrorRate;
        if (!files.All(File.Exists))
        {
            _error.WriteLine($"error: conversation files are local .json or .jsonl files: {string.Join(", ", files.Where(f => !File.Exists(f)))} not found.");
            return 1;
        }

        var scored = ReadTranscripts(files, "evaluation", samples);              // the samples' images alone read

        // The adapter's preparation for both runs (the base model then reads the images as the adapter was tuned on them).
        var images = !preparation.IsEmpty || adapterFolder is null ? preparation : TuningImages.Read(adapterFolder) ?? preparation;
        var runs = adapterFolder is null ? new[] { (string?)null } : [null, adapterFolder];
        var reports = new List<(string Name, double Loss, TuningAnswerReport Report)>();
        string? adapter = adapterFolder;
        foreach (var run in runs)
        {
            adapterFolder = run;
            string name = run is null ? "base model" : $"adapter {Path.GetFileName(Path.TrimEndingDirectorySeparator(run))}";
            _out.WriteLine($"\n{name}:");
            using var model = Load(merge: true);
            images.ThrowIfOtherFamily(model.Vision?.Family, adapter is null ? "the preparation" : $"The adapter {adapter}");
            var (vision, cache) = CreateVision(model, images with { Family = null }, []);
            using var ownedCache = cache;
            using var ownedVision = vision;
            var sources = model.Parts.Select(kind => model.OpenPart(kind, model.Device)).ToList();   // an audio part, with the adapter's trained tensors
            using var ownedSources = new OwnedSources(sources);
            var encoder = new ChatTranscriptEncoder(model.JinjaTemplate ?? throw new InvalidOperationException("The model has no chat template."), model.Tokenizer!)
            {
                Vision = vision, Parts = [.. sources],
            };
            var sequences = scored.Select(t => encoder.Encode(t, Math.Min(tuning.MaxLength, model.MaxPositions - 1))).OfType<TrainingSequence>().ToList();
            double loss = sequences.Count > 0 ? FineTuner.Evaluate(model, sequences, tuning.BatchTokens, vision: vision, parts: [.. sources]) : double.NaN;
            var scorer = new TuningAnswerScorer(scored, metricName)
            {
                MaxNewTokens = maxNew, ContextLength = Math.Min(model.MaxPositions, context), Think = noThink ? false : null, Parts = [.. sources],
            };
            var clock = Stopwatch.StartNew();
            int done = 0;
            var report = scorer.Score(model, vision, new Reporter<TuningAnswer>(_ =>
            {
                done++;
                console.Progress("answering", done, scorer.Count, clock.Elapsed, unit: "answers");
            }));
            console.Finish();
            reports.Add((name, loss, report));
            _out.WriteLine($"  loss {loss:F4}, {Score(report)}, {report.MeanTokens:F0} tokens per answer ({report.Duration.TotalSeconds:F0} s)");
        }

        adapterFolder = adapter;
        if (reports.Count == 2)
        {
            _out.WriteLine($"\n{"",-22}{"loss",10}{metricName,10}{"tokens",9}");
            foreach (var (name, loss, report) in reports)
            {
                _out.WriteLine($"{name,-22}{loss,10:F4}{report.Score.Value,10:F4}{report.MeanTokens,9:F0}");
            }

            var (b, a) = (reports[0].Report, reports[1].Report);
            int better = b.Answers.Zip(a.Answers).Count(p => b.LowerIsBetter ? p.Second.Score.Value < p.First.Score.Value : p.Second.Score.Value > p.First.Score.Value);
            int worse = b.Answers.Zip(a.Answers).Count(p => b.LowerIsBetter ? p.Second.Score.Value > p.First.Score.Value : p.Second.Score.Value < p.First.Score.Value);
            _out.WriteLine($"the adapter scores better than the base model on {better} answers, and worse on {worse}");
        }

        if (output is not null)
        {
            using var writer = PackedFiles.CreateText(output);
            for (int i = 0; i < reports[0].Report.Answers.Count; i++)
            {
                var first = reports[0].Report.Answers[i];
                var line = new JsonObject { ["prompt"] = first.Prompt[^1].Content, ["reference"] = first.Reference };
                foreach (var (name, _, report) in reports)
                {
                    line[name] = new JsonObject { ["answer"] = report.Answers[i].Answer, [metricName] = Math.Round(report.Answers[i].Score.Value, 6) };
                }

                writer.WriteLine(line.ToJsonString(readable));
            }

            _out.WriteLine($"answers written to {output}");
        }

        return 0;
    }

    private int Profile(PretrainedModel model, List<TrainingSequence> train)
    {
        _out.WriteLine("profiling: 3 warm-up steps, 3 timed steps, 3 steps with every GPU kernel timed…");
        var measured = FineTuner.Profile(model, train, tuning);
        _out.Write(GpuProfiler.Format(measured.Kernels, rows: 40));
        double gpu = measured.GpuMillisecondsPerStep, wall = measured.SecondsPerStep * 1000;
        if (measured.Kernels.Count == 0)
        {
            _out.WriteLine($"per step: {measured.TokensPerStep:N0} tokens, {wall:F0} ms ({measured.TokensPerSecond:N0} tok/s); kernel times need a device that times them (--cuda)");
            return 0;
        }

        _out.WriteLine($"\nper step: {measured.TokensPerStep:N0} tokens, {wall:F0} ms wall ({measured.TokensPerSecond:N0} tok/s), "
                       + $"{gpu:F0} ms of GPU kernels, {Math.Max(0, wall - gpu):F0} ms of host overhead and waiting ({Math.Max(0, wall - gpu) / Math.Max(wall, 1e-9):P0})");
        _out.WriteLine($"{"kind of work",-32} {"ms/step",9} {"share",7} {"launches",9}");
        foreach (var (group, ms, calls) in measured.Groups)
        {
            _out.WriteLine($"{group,-32} {ms,9:F1} {ms / Math.Max(gpu, 1e-9),7:P1} {calls,9}");
        }

        _out.WriteLine($"GPU memory {ComputeResources.GetMemoryUsage(device)}");
        return 0;
    }

    private int Evaluate()
    {
        // The rows: the held-out part when --eval-fraction splits the data as train did, else the data itself.
        if (ImageOptionsGiven || dataFormat is not null || tuningMetric is not null || audiosRoot is not null || audioPrompt is not null)
        {
            return EvaluateTranscripts(positional.Skip(2).ToList());
        }

        var recipe = Recipe(positional.Skip(2).ToList(), forTraining: true) with { Kind = RowKind.Chat };
        var (allRows, heldOut) = recipe.Build(downloads);
        var rows = console.Track(heldOut ?? allRows, "reading").Take(samples > 0 ? samples : int.MaxValue).ToList();
        _out.WriteLine($"{rows.Count} conversations from {(heldOut is null ? "the data" : $"the {recipe.EvaluationFraction:P1} held out of the data")}");
        if (choices is not null)
        {
            return EvaluateChoices(rows);
        }

        var runs = adapterFolder is null ? new[] { (string?)null } : [null, adapterFolder];
        var reports = new List<(string Name, EvaluationReport Report)>();
        string? adapter = adapterFolder;
        foreach (var run in runs)
        {
            adapterFolder = run;
            string name = run is null ? "base model" : $"adapter {Path.GetFileName(Path.TrimEndingDirectorySeparator(run))}";
            _out.WriteLine($"\n{name}:");
            using var model = Load(merge: true);
            var encoder = new ChatTranscriptEncoder(model.JinjaTemplate ?? throw new InvalidOperationException("The model has no chat template."), model.Tokenizer!);
            var sequences = rows.SelectMany(r => encoder.EncodeRow((JsonObject)r.DeepClone(), Math.Min(tuning.MaxLength, model.MaxPositions - 1))).ToList();
            double loss = sequences.Count > 0 ? FineTuner.Evaluate(model, sequences, tuning.BatchTokens) : double.NaN;
            var chat = model.CreateChat(cacheLayout, context);
            int done = 0;
            double sum = 0;
            var clock = Stopwatch.StartNew();
            var report = ChatEvaluation.Run(chat, rows.Select(r => (JsonObject)r.DeepClone()), metric, maxNew, noThink ? false : null,
                new Reporter<EvaluatedAnswer>(a =>
                {
                    done++;
                    sum += a.Score;
                    console.Progress("answering", done, rows.Count, clock.Elapsed, $"score {sum / done:P1}", "answers");
                }), context, batchSize: evaluationBatch);
            console.Finish();
            report = report with { Loss = loss };
            reports.Add((name, report));
            _out.WriteLine($"  loss {report.Loss:F4}, {report.Metric} score {report.Score:P1} on {report.Answers.Count} answers, "
                           + $"{report.MeanTokens:F0} tokens per answer, {report.TokensPerSecond:F0} tok/s ({report.Duration.TotalSeconds:F0} s)");
        }

        adapterFolder = adapter;
        if (reports.Count == 2)
        {
            var (b, a) = (reports[0].Report, reports[1].Report);
            int fixedCount = b.Answers.Zip(a.Answers).Count(p => p.First.Score < 0.5 && p.Second.Score >= 0.5);
            int broken = b.Answers.Zip(a.Answers).Count(p => p.First.Score >= 0.5 && p.Second.Score < 0.5);
            _out.WriteLine($"\n{"",-22}{"loss",10}{"score",10}{"tokens",9}");
            foreach (var (name, r) in reports)
            {
                _out.WriteLine($"{name,-22}{r.Loss,10:F4}{r.Score,10:P1}{r.MeanTokens,9:F0}");
            }

            _out.WriteLine($"the adapter answers {fixedCount} questions right that the base model got wrong, and {broken} the other way round");
        }

        if (output is not null)
        {
            using var writer = PackedFiles.CreateText(output);
            for (int i = 0; i < reports[0].Report.Answers.Count; i++)
            {
                var line = new JsonObject
                {
                    ["prompt"] = reports[0].Report.Answers[i].Prompt[^1].Content,
                    ["reference"] = reports[0].Report.Answers[i].Reference,
                };
                foreach (var (name, r) in reports)
                {
                    line[name] = new JsonObject { ["answer"] = r.Answers[i].Answer, ["score"] = r.Answers[i].Score };
                }

                writer.WriteLine(line.ToJsonString(readable));
            }

            _out.WriteLine($"answers written to {output}");
        }

        return 0;
    }

    // --choices: every conversation's answer is one of a known list. Each is scored as the model's answer after the prompt
    // (AnswerScorer: the probability of its tokens), the most likely one is the prediction; accuracy and recall per answer.
    private int EvaluateChoices(List<JsonObject> rows)
    {
        var items = rows.Select(ChatTranscript.FromJson)
            .Where(t => t.Messages.Count > 1 && t.Messages[^1].Role == "assistant")
            .Select(t => (Prompt: (IReadOnlyList<ChatMessage>)[.. t.Messages.Take(t.Messages.Count - 1)], Reference: t.Messages[^1].Content.Trim()))
            .ToList();
        string[] answers = choices == "auto"
            ? [.. items.Select(i => i.Reference).Where(r => r.Length > 0).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal)]
            : [.. choices!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Distinct(StringComparer.Ordinal)];
        if (answers.Length < 2)
        {
            _error.WriteLine($"--choices needs at least two answers (got {answers.Length}).");
            return 1;
        }

        int outside = items.Count(i => !answers.Contains(i.Reference, StringComparer.Ordinal));
        _out.WriteLine($"{items.Count} answers to score among {answers.Length}: {string.Join(", ", answers)}"
                       + (outside > 0 ? $" ({outside} references are none of them and count as wrong)" : ""));
        var runs = adapterFolder is null ? new[] { (string?)null } : [null, adapterFolder];
        var results = new List<(string Name, AnswerChoice[] Choices)>();
        string? adapter = adapterFolder;
        foreach (var run in runs)
        {
            adapterFolder = run;
            string name = run is null ? "base model" : $"adapter {Path.GetFileName(Path.TrimEndingDirectorySeparator(run))}";
            using var model = Load(merge: true);
            var scorer = new AnswerScorer(model, Math.Min(tuning.MaxLength, model.MaxPositions - 1));
            var clock = Stopwatch.StartNew();
            var chosen = scorer.Choose([.. items.Select(i => i.Prompt)], answers,
                done => console.Progress($"scoring ({name})", done, items.Count, clock.Elapsed, $"{done / Math.Max(1e-9, clock.Elapsed.TotalSeconds):F1} answers/s", "answers"));
            console.Finish();
            results.Add((name, chosen));
            int right = items.Zip(chosen).Count(p => answers[p.Second.Best] == p.First.Reference);
            _out.WriteLine($"\n{name}: accuracy {right / (double)Math.Max(1, items.Count):P1} ({right} of {items.Count}) in {clock.Elapsed.TotalSeconds:F1} s"
                           + $" ({items.Count / Math.Max(1e-9, clock.Elapsed.TotalSeconds):F0} answers/s)");
            _out.WriteLine($"  {"answer",-24}{"references",12}{"predicted",11}{"recall",9}");
            foreach (string answer in answers)
            {
                int references = items.Count(i => i.Reference == answer);
                int predicted = chosen.Count(c => answers[c.Best] == answer);
                int hits = items.Zip(chosen).Count(p => p.First.Reference == answer && answers[p.Second.Best] == answer);
                _out.WriteLine($"  {answer,-24}{references,12}{predicted,11}{(references > 0 ? hits / (double)references : double.NaN),9:P1}");
            }
        }

        adapterFolder = adapter;
        if (results.Count == 2)
        {
            int fixedCount = items.Select((item, i) => (item, i)).Count(p => answers[results[0].Choices[p.i].Best] != p.item.Reference && answers[results[1].Choices[p.i].Best] == p.item.Reference);
            int broken = items.Select((item, i) => (item, i)).Count(p => answers[results[0].Choices[p.i].Best] == p.item.Reference && answers[results[1].Choices[p.i].Best] != p.item.Reference);
            _out.WriteLine($"\nthe adapter answers {fixedCount} right that the base model got wrong, and {broken} the other way round");
        }

        if (output is not null)
        {
            // One line per conversation: the prompt's last message, the reference, and each run's answer with every probability.
            using var writer = PackedFiles.CreateText(output);
            for (int i = 0; i < items.Count; i++)
            {
                var line = new JsonObject { ["prompt"] = items[i].Prompt[^1].Content, ["reference"] = items[i].Reference };
                foreach (var (name, chosen) in results)
                {
                    var probabilities = new JsonObject();
                    for (int a = 0; a < answers.Length; a++)
                    {
                        probabilities[answers[a]] = Math.Round(chosen[i].Probabilities[a], 6);
                    }

                    line[name] = new JsonObject { ["answer"] = answers[chosen[i].Best], ["probabilities"] = probabilities };
                }

                writer.WriteLine(line.ToJsonString(readable));
            }

            _out.WriteLine($"answers written to {output}");
        }

        return 0;
    }

    private int Chat()
    {
        using var model = Load(merge: true);
        var chat = model.CreateChat(cacheLayout, context);
        var messages = new List<ChatMessage>();
        if (systemPrompt is not null)
        {
            messages.Add(new ChatMessage("system", systemPrompt));
        }

        var given = positional.Skip(2).ToList();
        bool interactive = given.Count == 0;
        if (interactive)
        {
            _out.WriteLine("Type a message (empty line to quit, /system <text> to set the system prompt, /reset to start over).");
        }

        var queue = new Queue<string>(given);
        while ((interactive ? console.In.ReadLine() : queue.Count > 0 ? queue.Dequeue() : null) is { Length: > 0 } line)
        {
            if (line.StartsWith("/system ", StringComparison.Ordinal))
            {
                messages.RemoveAll(m => m.Role == "system");
                messages.Insert(0, new ChatMessage("system", line[8..]));
                continue;
            }

            if (line == "/reset")
            {
                messages.RemoveAll(m => m.Role != "system");
                continue;
            }

            if (!interactive)
            {
                _out.WriteLine($"> {line}");
                messages.RemoveAll(m => m.Role != "system");                     // each message given is its own conversation
            }

            messages.Add(new ChatMessage("user", line));
            var options = temperature is 0f
                ? new GenerationOptions { Temperature = 0f, TopK = 1, TopP = 1f, RepeatPenalty = 1f, NumPredict = maxNew, NumCtx = context, ChunkSize = 1 }
                : new GenerationOptions { Temperature = temperature ?? 0.6f, TopK = 20, TopP = 0.95f, RepeatPenalty = 1f, NumPredict = maxNew, NumCtx = context, ChunkSize = 1 };
            ChatMessage? reply = null;
            bool thinking = false;
            foreach (var chunk in chat.Stream(new ChatRequest(messages, Think: noThink ? false : null, Options: options)))
            {
                if (chunk.Delta.Thinking.Length > 0)
                {
                    if (!thinking)
                    {
                        Colour(ConsoleColor.DarkGray);
                        thinking = true;
                    }

                    _out.Write(chunk.Delta.Thinking);
                }

                if (chunk.Delta.Content.Length > 0)
                {
                    if (thinking)
                    {
                        Colour(null);
                        _out.WriteLine();
                        thinking = false;
                    }

                    _out.Write(chunk.Delta.Content);
                }

                foreach (var call in chunk.Delta.ToolCalls)
                {
                    _out.Write($"\n[tool call] {call.Name}({call.Arguments.ToJsonString()})");
                }

                if (chunk.Done)
                {
                    reply = chunk.Message;
                    Colour(null);
                    _out.WriteLine($"\n[{chunk.Stats?.GeneratedTokens} tokens, {chunk.Stats?.TokensPerSecond:F1} tok/s]");
                }
            }

            if (reply is not null)
            {
                messages.Add(reply);
            }
        }

        return 0;
    }

    // Colours only on the terminal itself.
    private void Colour(ConsoleColor? colour)
    {
        if (!console.Live)
        {
            return;
        }

        if (colour is { } c)
        {
            Console.ForegroundColor = c;
        }
        else
        {
            Console.ResetColor();
        }
    }

    // The model: the base, with the adapter merged as the weights are read (full speed) or kept separate (to train it).
    private PretrainedModel Load(bool merge)
    {
        string folder = ModelSource.Resolve(baseModel, downloader: downloads);
        var watch = Stopwatch.StartNew();
        // Training keeps every layer on the device (a split model's crossings record no gradient): --offload stages what
        // does not fit, as before. Chat and evaluate take the weight placement (a split with the CPU when it does not fit).
        bool training = positional.Count > 0 && positional[0] == "train";
        var model = PretrainedModel.Load(folder, new PretrainedOptions
        {
            Device = device, Int8 = int8, BFloat16 = bf16, Int4 = int4, MaxPositions = context, MergeAdapter = merge ? adapterFolder : null,
            WeightPlacement = training ? offload ? Idrak.Models.Abstractions.WeightPlacements.Stream : Idrak.Models.Abstractions.WeightPlacements.AllOnDevice : null,
            DeviceLayers = training ? null : Idrak.Models.Abstractions.WeightPlacements.ParseDeviceLayers(deviceLayers, "--device-layers"),
            // Training moves no expert between memories: every expert stays resident.
            ExpertPlacement = training ? Idrak.Models.Abstractions.ExpertPlacements.Resident : moeExperts,
            ElementType = dtype,
            ElementTypeSource = "--dtype",
        }.WithWeights(weightType, "--weights"));
        _out.WriteLine($"loaded {model.Config["architectures"]?[0]} from {folder} in {watch.Elapsed.TotalSeconds:F1} s on {device}{(int8 ? ", int8 weights" : int4 ? ", int4 weights" : bf16 ? ", bf16 weights" : weightType is not null ? $", {weightType} weights" : "")}");
        _out.WriteLine($"  {model.Spec.ParameterCount / 1e6:F0}M parameters, {model.Spec.Layers} layers, dim {model.Spec.Dim}, heads {model.Spec.Heads}/{model.Spec.KvHeads}, "
                       + $"vocabulary {model.Spec.Vocabulary}, context {model.MaxPositions}");
        foreach (var type in model.DeviceElementTypes)
        {
            _out.WriteLine($"  {type}");                              // the type per device and how it was chosen
        }

        foreach (var note in model.Notes)
        {
            _out.WriteLine($"  note: {note}");
        }

        try
        {
            // An adapter tuned on images belongs to its vision family (its tuning_images.json says which).
            if (adapterFolder is not null)
            {
                TuningImages.Read(adapterFolder)?.ThrowIfOtherFamily(model.Vision?.Family, $"The adapter {adapterFolder}");
            }

            if (adapterFolder is not null && !merge)
            {
                _out.WriteLine($"  adapter: {model.LoadAdapter(adapterFolder)} layers from {adapterFolder}");
            }
        }
        catch
        {
            model.Dispose();
            throw;
        }

        return model;
    }

    // The data from the command line: one recipe file, or sources with the recipe options given as flags.
    private DatasetRecipe Recipe(IReadOnlyList<string> specs, bool forTraining)
    {
        if (specs is [var single] && single.EndsWith(".json", StringComparison.OrdinalIgnoreCase) && File.Exists(single)
            && JsonNode.Parse(File.ReadAllText(single)) is JsonObject json && json.ContainsKey("sources"))
        {
            var loaded = DatasetRecipe.Load(single);
            loaded = loaded with { SkippedFolders = loaded.SkippedFolders ?? CodeFolders.Skipped };
            return evalFraction > 0 ? loaded with { EvaluationFraction = evalFraction } : loaded;
        }

        return new DatasetRecipe
        {
            Sources = [.. specs.Select(DatasetSpec.Parse)],
            Kind = rowKind,
            System = systemPrompt,
            MixByWeight = mixByWeight ? true : null,
            Seed = seed,
            Shuffle = shuffleRows && !forTraining,          // fine-tuning orders its batches itself
            Deduplicate = dedupRows,
            MinCharacters = minChars,
            MaxCharacters = maxChars,
            MaxRows = maxRows,
            EvaluationFraction = evalFraction,
            SkippedFolders = CodeFolders.Skipped,           // code folders skip the registered languages' build output, as the data commands do
        };
    }

    // Rows tokenized into training sequences, with a count of what was read, shortened and skipped.
    private List<TrainingSequence> ReadSequences(ChatTranscriptEncoder encoder, DatasetRows rows, string what)
    {
        var watch = Stopwatch.StartNew();
        var sequences = new List<TrainingSequence>();
        long read = 0, skipped = 0, chats = 0, texts = 0, tokens = 0;
        _out.WriteLine($"{what}: reading and tokenizing {rows.Name}");
        foreach (var (row, encoded) in encoder.EncodeRows(console.Track(rows, what, extra: () => $"  {Interlocked.Read(ref tokens):N0} tokens"), tuning.MaxLength))
        {
            read++;
            int before = sequences.Count;
            foreach (var sequence in encoded)
            {
                Interlocked.Add(ref tokens, sequence.Tokens.Length);
                sequences.Add(sequence);
            }

            if (sequences.Count == before)
            {
                skipped++;
            }
            else if (row.ContainsKey("messages"))
            {
                chats++;
            }
            else
            {
                texts++;
            }
        }

        _out.WriteLine($"{what}: {read:N0} rows ({chats:N0} conversations, {texts:N0} texts) → {sequences.Count:N0} sequences, "
                       + $"{sequences.Sum(q => (long)q.Tokens.Length):N0} tokens, {sequences.Sum(q => (long)q.TrainedTokens):N0} trained; "
                       + $"{skipped:N0} rows without trainable tokens skipped ({watch.Elapsed.TotalSeconds:F1} s)");
        return sequences;
    }

    // Preference rows (prompt, chosen, rejected) tokenized into pairs that train only the answers.
    private List<PreferencePair> ReadPairs(ChatTranscriptEncoder encoder, DatasetRows rows, string what)
    {
        var watch = Stopwatch.StartNew();
        var pairs = new List<PreferencePair>();
        long read = 0;
        _out.WriteLine($"{what}: reading and tokenizing preference pairs from {rows.Name}");
        foreach (var (_, pair) in encoder.EncodePreferences(console.Track(rows, what), tuning.MaxLength))
        {
            read++;
            if (pair is not null)
            {
                pairs.Add(pair);
            }
        }

        _out.WriteLine($"{what}: {read:N0} rows → {pairs.Count:N0} pairs, {pairs.Sum(p => (long)p.Chosen.TrainedTokens + p.Rejected.TrainedTokens):N0} answer tokens; "
                       + $"{read - pairs.Count:N0} rows without a trainable pair skipped ({watch.Elapsed.TotalSeconds:F1} s)");
        return pairs;
    }

    private static Device Gpu() => Device.Default.IsGpu ? Device.Default : throw new ArgumentException("--gpu: no GPU was found.");

    private static Device ParseDevice(string name)
    {
        try
        {
            return Device.Parse(name);
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException)
        {
            throw new ArgumentException($"--device {name}: {e.Message} Use cpu, gpu, cuda:N or vulkan:N.", e);
        }
    }

    private static string Elapsed(TimeSpan time) =>
        time.TotalHours >= 1 ? $"{(int)time.TotalHours}:{time.Minutes:D2}:{time.Seconds:D2}" : time.TotalMinutes >= 1 ? $"{time.TotalMinutes:F1} min" : $"{time.TotalSeconds:F1} s";

    // Reports on the calling thread (Progress<T> posts to the thread pool, so its reports can arrive late).
    private sealed class Reporter<T>(Action<T> report) : IProgress<T>
    {
        public void Report(T value) => report(value);
    }

    // Disposes the part sources a scoring opened, as one using does.
    private sealed class OwnedSources(List<ITrainableSoftParts> sources) : IDisposable
    {
        public void Dispose() => sources.ForEach(s => s.Dispose());
    }
}
