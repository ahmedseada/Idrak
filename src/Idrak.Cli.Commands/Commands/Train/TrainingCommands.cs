// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Commands.Cluster;
using Idrak.Cli.Shared;
using Idrak.Data;
using Idrak.Data.Abstractions;
using Idrak.Datasets;
using Idrak.Datasets.Abstractions;
using Idrak.Generation;
using Idrak.Imaging;
using Idrak.Inference;
using Idrak.Layers;
using Idrak.Vision.Abstractions;

namespace Idrak.Cli.Commands.Train;

/// <summary><c>idrak train SPEC.json --data FILE</c>: trains a builder network on a CSV or an image folder and writes a model package.</summary>
internal sealed class TrainCommand : Command
{
    public override string Name => "train";

    public override string Summary => "Train a builder JSON network, or fine-tune an image model, on a CSV, image folders or annotated images";

    public override string Usage => """
        SPEC.json|MODEL --data FILE|FOLDER [-t COL]... [-o OUT] [options]

        Arguments:
          SPEC.json  the network as the builder writes it (NetworkBuilder.ToJson, idrak suggest's network.json):
                     {"format": "idrak-network/1", "input": "Features", "shape": [9], "steps": [...]}
          MODEL      an image model to fine-tune, read through its family (a folder with config.json and safetensors or
                     an .onnx file; the family from a plug-in, -P PLUGIN.dll); its weights are written as .ikw

        Options:
              --data FILE        a CSV with a header (numbers; a class column may hold names), a folder with a folder of
                                 images per class (PNG, BMP, PGM, PPM, JPEG, or a --plugin's codec; fitted to the image
                                 input), a folder of images/ and masks/ (segmentation; a mask's grey level is the class,
                                 names in classes.txt), or an annotated dataset (COCO, YOLO, Pascal VOC, ...)
              --data-format F    auto (default), folder, masks, or an AnnotationFormats name (coco, yolo, voc, ...)
              --eval PATH        image models: evaluation data, read as --data (instead of holding out --validation)
                                 A photo is read upright, as its EXIF orientation asks, its boxes and masks with it
                                 (IDRAK_IMAGE_UPRIGHT=0: every image as stored)
          -t, --target COL       the target column (repeatable; default: the last column)
              --ignore A,B       columns that are not features (an id, ...)
              --task T           regression or classify; for images classify, segment, detect or line-recognition
                                 (default: from the network's output: [classes] classifies, [classes, h, w] segments,
                                 --decoder detects; a line recognizer's model says so, a builder network ending in
                                 [steps, classes] needs --task line-recognition)
              --augment P        image models: an augmentation pipeline (Augmentations), as text, run off the training
                                 thread: "flip, rotation(degrees=10), resized-crop(width=64, height=64, scale=0.5:1)"
              --loss NAME        image models: a VisionLosses name (focal, dice, giou, ...); default cross-entropy for
                                 classes and pixels, giou for a detector's boxes
              --matcher NAME     detection: a BoxMatchers name: which candidates learn each true box. task-aligned (the
                                 default: its best few in score and overlap together, small objects as many as large),
                                 top-k (its best few by overlap), hungarian (one) or iou-threshold (every one that
                                 overlaps it enough: the default before, and of a run resumed from then; small objects
                                 need a head that gives its anchors)
              --objective "K=V, ..."  detection: the matcher's and the losses' settings: match-on=auto|predicted|anchors
                                 (auto: the predictions; for iou-threshold the head's anchors when it gives them),
                                 candidates=10, score-power=0.5, overlap-power=6, center-inside=true (task-aligned:
                                 only those with their centre in the box), quality-share=0.5 (top-k), positive=0.5,
                                 negative=0.4, low-quality=true, class-loss=focal, class-alpha=0.25, class-gamma=2,
                                 box-weight=1, class-weight=1, objectness-weight=1, objectness-balance=auto|candidates|
                                 matched|separate (what its sum is divided by; separate: the objects' part by their
                                 number and the background's by the candidates, auto's choice for task-aligned: it keeps
                                 large faint objects; auto is candidates for the others), objectness-alpha=-1 (none),
                                 objectness-gamma=0
              --metric NAME      image models: scored on the evaluation data at the end: accuracy (classification), or a
                                 VisionMetrics name (miou for segmentation, coco, voc or voc07 for detection; the defaults)
              --metric-every N   image models: compute the metric every N epochs too, into the log (default 0: at the end)
              --best NAME        image models: what picks the epoch that is kept and stops the run early: loss (default), or
                                 a value of the metric (map50, map, miou, accuracy; computed every epoch unless
                                 --metric-every says otherwise; of equals, the lowest loss)
              --decoder NAME     detection: the decoder (DetectionDecoders) whose head trains the network;
                                 default the model's
              --decoder-settings JSON  detection: the decoder's settings (anchors, strides, ... its kind's keys), a JSON
                                 object or a file that holds one; kept in the package, so idrak predict reads them too
              --direction D      line recognition, a builder network: ltr (default) or rtl (lines flipped first)
              --reading-order R  line recognition, a builder network: the ReadingOrders name that turns a transcription to
                                 its column order (runs, the default for rtl, or bidi); line images train with their
                                 NAME.txt transcriptions beside them, by the CTC loss, scored by cer and wer
              --epochs N         at most N epochs (default 100); --patience N: stop after N epochs without a better
                                 validation loss (default 20, 0: never)
              --lr F, --batch N  learning rate (default 0.001) and batch size (default 32); a batch the device has no room
                                 for is split into micro-batches whose gradients add up
              --schedule NAME    image models: the learning rate over the run's steps: constant, cosine, linear or wsd
                                 (default: the rate as given); --warmup F: the share of steps it warms up over (0.03);
                                 --min-lr F: the rate at the end (0). Measured on a detector trained from the start:
                                 --lr 0.003 --schedule cosine --warmup 0.03 did better than the default rate
              --optimizer NAME   adamw (default), adam, sgd, adamw8bit, or KIND/TYPE with the moments in an element
                                 type (adamw/bfloat16, sgd/int4; under 8 bits coarser); --weight-decay F
              --validation F     the fraction held out for validation (default 0.2, 0: none); --seed N (default 1)
              --no-scale         keep the features (and a regression target) unscaled
          -o, --out FILE         the model package (default: the network's name, or SPEC's, .ikm); a fine-tuned image
                                 model's weights (.ikw, read with idrak predict MODEL --weights FILE)
              --run DIR          the run folder (default CACHE/runs/TIME-NAME): run.json, network.json, scalers, the
                                 checkpoints last.ikw and best.ikw, and log.jsonl (idrak runs, idrak resume read them)
          -C, --config FILE      a train.json (from idrak suggest): the options above without the dashes
                                 ("target", "epochs", "lr", "batch", ...); options on the command line win
              --cluster FILE     join a real cluster as one rank of the topology file (idrak cluster init writes one): its
                                 device count is the world size, and this host's node (--node) gives the rank
              --rank N           this process's rank, on a node of several workers (IDRAK_RANK)
              --node NAME        this machine's node of the file (the node named after this host; IDRAK_CLUSTER_NODE)
              --coordinator H:P  where rank 0 listens (the file's first node's address; IDRAK_COORDINATOR)
              --world-size N     the ranks of a cluster without a file, with --coordinator and --rank (IDRAK_WORLD_SIZE)

        Image runs (an image model, --augment, --loss, --metric, --eval, --decoder, annotations or a [classes, h, w]
        output) read and augment samples on worker threads, stretched to the network's input; a fine-tuned family's
        normalization is applied as its preprocessing gives it. A family, decoder or head no plug-in registered is
        refused with its registry's message.

        Examples:
          idrak train network.json --data houses.csv -t price -o houses.ikm
          idrak train cnn.json --data ./shapes --epochs 40 -d vulkan:0
          idrak train network.json --data houses.csv --config train.json
          idrak train cnn.json --data ./shapes --augment "flip, rotation(degrees=10)" --eval ./shapes-test
          idrak train unet.json --data ./scans --data-format masks --loss dice -o scans.ikm
          idrak train -P MyFamilies.dll ./detector --data ./coco/train.json --eval ./coco/val.json --metric coco -o tuned.ikw
          idrak train detector.json -P MyHeads.dll --decoder my-head --data ./train.json --eval ./val.json \
                --objective "candidates=13" --lr 0.003 --schedule cosine --warmup 0.03 --best map50
          idrak train crnn.json --task line-recognition --data ./lines --eval ./lines-test --direction rtl -o lines.ikm
          idrak train network.json --data houses.csv --run run --cluster lan.json
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } =
    [
        "--data", "--target", "--ignore", "--task", "--epochs", "--lr", "--batch", "--patience", "--validation", "--optimizer", "--weight-decay", "--out", "--run",
        "--data-format", "--eval", "--augment", "--loss", "--matcher", "--metric", "--decoder", "--direction", "--reading-order", "--rank",
        "--objective", "--decoder-settings", "--metric-every", "--best", "--schedule", "--warmup", "--min-lr", .. ClusterJoin.Options,
    ];

    public override IReadOnlyCollection<string> Flags { get; } = ["--no-scale"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-t"] = "--target", ["-o"] = "--out" };

    public override int Run(CommandContext context)
    {
        using var cluster = ClusterJoin.Join(context, ownsRank: false);   // --cluster FILE: one rank of a real cluster
        string specPath = context.Argument(0, "SPEC.json (the network, as the builder's JSON) or MODEL (an image model to fine-tune)");
        bool checkpoint = ImageModelFiles.IsCheckpoint(specPath);
        if (!checkpoint && !File.Exists(specPath))
        {
            throw new UsageException($"{specPath} not found: give the network as the builder's JSON, or an image model to fine-tune.");
        }

        var network = checkpoint ? []
            : JsonNode.Parse(File.ReadAllText(specPath), documentOptions: CliConfig.ReadOptions) as JsonObject ?? throw new UsageException($"{specPath} is not a JSON object.");
        if ((string?)network["format"] != "idrak-network/1" && network["network"] is JsonObject inner)
        {
            network = (JsonObject)inner.DeepClone();                              // a file that holds the network under "network"
        }

        var file = context.Option("--config") is { } configPath
            ? JsonNode.Parse(File.ReadAllText(configPath), documentOptions: CliConfig.ReadOptions) as JsonObject : null;
        string? Value(string option, params string[] keys)
        {
            if (context.Option(option) is { } given)
            {
                return given;
            }

            foreach (string key in keys.Prepend(option[2..]))
            {
                switch (file?[key])
                {
                    case JsonValue v:
                        return v.TryGetValue(out string? s) ? s : v.ToJsonString();
                    case JsonObject settings:                                    // "objective" or "decoder_settings" written out
                        return settings.ToJsonString();
                }
            }

            return null;
        }

        IReadOnlyList<string> List(string option, params string[] keys)
        {
            var given = context.Options(option).SelectMany(v => v.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)).ToList();
            if (given.Count > 0)
            {
                return given;
            }

            foreach (string key in keys.Prepend(option[2..]))
            {
                switch (file?[key])
                {
                    case JsonArray a:
                        return [.. a.Select(n => n?.ToString()).OfType<string>()];
                    case JsonValue v when v.TryGetValue(out string? s):
                        return s.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
                }
            }

            return [];
        }

        int Int(string option, int fallback, params string[] keys) => Value(option, keys) is not { } text ? fallback
            : int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : throw new UsageException($"{option} needs a whole number, not '{text}'.");
        double Real(string option, double fallback, params string[] keys) => Value(option, keys) is not { } text ? fallback
            : double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) ? v : throw new UsageException($"{option} needs a number, not '{text}'.");

        double Fraction(string option) => Real(option, 0) is >= 0 and <= 1 and var v ? v : throw new UsageException($"{option} needs a fraction from 0 to 1.");

        string data = Value("--data", "dataset") ?? throw new UsageException("Give --data FILE (a CSV) or --data FOLDER (a folder of class folders of images).");
        string name = (string?)network["name"] ?? (checkpoint ? Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(specPath))) : Path.GetFileNameWithoutExtension(specPath));
        double validation = Real("--validation", 0.2, "validation_fraction", "validationFraction");
        if (validation is < 0 or >= 1)
        {
            throw new UsageException("--validation needs a fraction from 0 to 1.");
        }

        // An image run: a model read through its family, the image options, a segmenter's output or annotated images.
        var image = new ImageRunOptions
        {
            Model = checkpoint ? Path.GetFullPath(specPath) : null,
            Task = Value("--task") is { } t && t is not ("regression" or "regress") && ImageRunOptions.ParseTask(t) is { } parsed ? ImagePredict.Task(parsed) : null,
            DataFormat = Value("--data-format", "data_format") ?? "auto",
            Augment = Value("--augment"),
            Loss = Value("--loss"),
            Matcher = Value("--matcher"),
            Metric = Value("--metric"),
            Eval = Value("--eval") is { } eval ? Path.GetFullPath(eval) : null,
            Decoder = Value("--decoder"),
            Direction = Value("--direction")?.ToLowerInvariant(),
            ReadingOrder = Value("--reading-order", "reading_order"),
            Objective = Value("--objective") is not { } objective ? null
                : context.Option("--objective") is null && file?["objective"] is JsonObject o ? string.Join(", ", o.Select(s => $"{s.Key}={s.Value}")) : objective,
            DecoderSettings = Settings(Value("--decoder-settings", "decoder_settings")),
            Schedule = Value("--schedule"),
            Warmup = Value("--warmup") is null ? null : (float)Fraction("--warmup"),
            MinLearningRate = Value("--min-lr", "min_lr") is null ? null : (float)Real("--min-lr", 0, "min_lr"),
            MetricEvery = Value("--metric-every", "metric_every") is null ? null : Math.Max(0, Int("--metric-every", 0, "metric_every")),
            Best = Value("--best"),
        };
        bool imageRun = checkpoint || ImageRun(network, image, Path.GetFullPath(data));
        var settings = new RunSettings
        {
            Network = network,
            Data = Path.GetFullPath(data),
            Output = Path.GetFullPath(Value("--out") ?? $"{name}{(checkpoint ? ".ikw" : ".ikm")}"),
            Image = imageRun ? image.ToJson() : null,
            Targets = List("--target", "targets"),
            Ignore = List("--ignore"),
            Task = Value("--task"),
            Epochs = Int("--epochs", 100),
            LearningRate = (float)Real("--lr", 1e-3, "learning_rate", "learningRate"),
            Batch = Int("--batch", 32, "batch_size", "batchSize"),
            Patience = Value("--patience", "early_stop", "earlyStop") is null ? null : Int("--patience", 20, "early_stop", "earlyStop"),
            Validation = validation,
            Seed = Int("--seed", 1),
            Optimizer = Value("--optimizer") ?? "adamw",
            WeightDecay = Value("--weight-decay", "weight_decay", "weightDecay") is null ? null : (float)Real("--weight-decay", 0, "weight_decay", "weightDecay"),
            Scale = !context.Flag("--no-scale") && (bool?)file?["scale"] != false,
        };
        if (settings.Epochs <= 0 || settings.Batch <= 0)
        {
            throw new UsageException("--epochs and --batch need positive numbers.");
        }

        string folder = context.Option("--run") ?? NewRunFolder(context, name);
        return imageRun ? ImageTraining.Run(context, settings, folder) : TrainSession.Run(context, settings, folder);
    }

    // Whether a builder network trains as an image model (augmentations, a vision loss or metric, evaluation data, a
    // decoder, a segmenter's [classes, h, w] output, or annotated images) rather than on a table or plain class folders.
    private static bool ImageRun(JsonObject network, ImageRunOptions image, string data)
    {
        bool options = image.Augment is not null || image.Loss is not null || image.Matcher is not null || image.Metric is not null || image.Eval is not null
                       || image.Decoder is not null || image.DataFormat != "auto" || image.Task is "segmentation" or "detection" or "line-recognition"
                       || image.Direction is not null || image.ReadingOrder is not null || image.Objective is not null || image.DecoderSettings is not null
                       || image.Schedule is not null || image.Warmup is not null || image.MinLearningRate is not null || image.MetricEvery is not null || image.Best is not null;
        var builder = Network.FromJson(network);
        if (builder.InputKind != InputKind.Image)
        {
            return options ? throw new UsageException("The image options (--augment, --loss, --matcher, --metric, --eval, --decoder, --data-format, --direction, --reading-order, --objective, --decoder-settings, --schedule, --warmup, --min-lr, --metric-every, --best) need a network with an image input.") : false;
        }

        return options || builder.CurrentShape.Count == 3
               || Directory.Exists(Path.Combine(data, "images")) && Directory.Exists(Path.Combine(data, "masks"))
               || (File.Exists(data) || Directory.Exists(data)) && AnnotationFormats.Find(data) is not null;
    }

    // The decoder's settings: a JSON object, or the file that holds one.
    private static JsonObject? Settings(string? text)
    {
        if (text is null)
        {
            return null;
        }

        try
        {
            string json = text.AsSpan().TrimStart().StartsWith("{") ? text : File.ReadAllText(text);
            return JsonNode.Parse(json, documentOptions: CliConfig.ReadOptions) as JsonObject ?? throw new UsageException($"--decoder-settings {text}: a JSON object is needed.");
        }
        catch (Exception e) when (e is System.Text.Json.JsonException or IOException or UnauthorizedAccessException)
        {
            throw new UsageException($"--decoder-settings {text}: give a JSON object or the file that holds one ({e.Message}).");
        }
    }

    private static string NewRunFolder(CommandContext context, string name)
    {
        string safe = new([.. name.Select(c => char.IsLetterOrDigit(c) || c is '-' or '_' ? c : '-')]);
        string folder = Path.Combine(RunLog.RunsFolder(context), string.Create(CultureInfo.InvariantCulture, $"{DateTime.Now:yyyyMMdd-HHmmss}-{safe}"));
        for (int i = 2; Directory.Exists(folder); i++)
        {
            folder = Path.Combine(RunLog.RunsFolder(context), string.Create(CultureInfo.InvariantCulture, $"{DateTime.Now:yyyyMMdd-HHmmss}-{safe}-{i}"));
        }

        return folder;
    }
}

/// <summary><c>idrak resume RUN</c>: continues a run from its last checkpoint.</summary>
internal sealed class ResumeCommand : Command
{
    public override string Name => "resume";

    public override string Summary => "Continue a training run from its last checkpoint (the remaining epochs, or --epochs N more)";

    public override string Usage => """
        RUN [--epochs N] [--steps N] [-o MODEL.ikm]

        Arguments:
          RUN  a run folder, its log.jsonl, or a name from idrak runs list

        Options:
              --epochs N  train N more epochs (default: what is left of the run's epochs)
              --steps N   a pretraining run: N more steps in its last stage (default: what is left of its stages)
          -o, --out FILE  the model package (default: the run's)
              --teacher MODEL, --temperature T, --alpha A, --top-k K, --teacher-device D
                          a pretraining run's teacher, given again (a checkpoint does not keep it)
              --voices DIR  a voice run (idrak voice train): the store its voice is installed in again
              --cluster FILE, --rank N, --node NAME, --coordinator H:P, --world-size N
                          continue the run as one rank of a real cluster (as idrak train and pretrain take them)

        The run's data, split, scalers and settings are reused and its log continues; its best epoch so far stays the
        best (best.ikw) until a later one is better, and a detector keeps its matcher (iou-threshold for a run that
        names none: it was the default then). The checkpoint holds the weights only: the optimizer's moments and the
        learning-rate schedule start again (an image run's --schedule goes on from where it stopped). An image run that
        fine-tunes a model needs its family's plug-in again (-P). A pretraining run (idrak pretrain) goes on from its
        latest checkpoint with its optimizer's state, data order and rate, as if it had not stopped.

        Examples:
          idrak resume 20261003-101500-houses
          idrak resume ./runs/houses --epochs 50 -d cuda:0
          idrak resume run --steps 1000
          idrak resume runs/sara --steps 500   (a voice run: trains on and installs the voice again)
          idrak resume run --cluster lan.json
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } =
        ["--epochs", "--steps", "--out", "--teacher", "--temperature", "--alpha", "--top-k", "--teacher-device", "--voices", "--rank", .. ClusterJoin.Options];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out" };

    public override int Run(CommandContext context)
    {
        using var cluster = ClusterJoin.Join(context, ownsRank: false);   // --cluster FILE: one rank of a real cluster
        var run = RunLog.Find(context, context.Argument(0, "RUN (a run folder or a name from idrak runs list)"));
        if (run.Folder is null || run.Settings is null)
        {
            context.Error($"{run.Path} is a log without its run folder (run.json); only runs written by idrak train can be resumed.");
            return ExitCodes.Failed;
        }

        if ((string?)run.Settings["format"] == PretrainCommand.RunFormat)
        {
            return PretrainCommand.Resume(context, run.Folder, run.Settings);
        }

        if ((string?)run.Settings["format"] == SpeechPretraining.RunFormat)
        {
            return SpeechPretraining.Resume(context, run.Folder, run.Settings);
        }

        if ((string?)run.Settings["format"] == Voices.VoiceTrainCommand.RunFormat)
        {
            return Voices.VoiceTrainCommand.Resume(context, run.Folder, run.Settings);
        }

        string checkpoint = Path.Combine(run.Folder, "last.ikw");

        // A cluster run a dashboard stopped: its last stop's checkpoint, newer than the last epoch's weights, goes
        // on from the step it stopped at, the run's own epochs and seed.
        var stop = Directory.GetDirectories(run.Folder, "checkpoint-*").Select(d => Path.Combine(d, "train-state.json")).Where(File.Exists)
            .OrderByDescending(File.GetLastWriteTimeUtc).FirstOrDefault();
        if (stop is not null && run.Settings is { } stoppedSettings && stoppedSettings["image"] is null
            && (!File.Exists(checkpoint) || File.GetLastWriteTimeUtc(stop) > File.GetLastWriteTimeUtc(checkpoint)))
        {
            string from = Path.GetDirectoryName(stop)!;
            context.Write($"Resuming  {run.Name} from {Path.GetFileName(from)} (a stopped run)");
            return TrainSession.Run(context, RunSettings.FromJson(stoppedSettings), run.Folder, stopped: from);
        }

        if (!File.Exists(checkpoint))
        {
            context.Error($"{run.Folder} has no checkpoint (last.ikw): the run stopped before its first epoch ended. Train it again with idrak train.");
            return ExitCodes.Failed;
        }

        var settings = RunSettings.FromJson(run.Settings);
        if (context.Option("--out") is { } output)
        {
            settings = settings with { Output = output };
        }

        int done = run.Epochs.Count == 0 ? 0 : run.Epochs.Max(e => e.Epoch);
        int? more = context.Option("--epochs") is null ? null : context.IntOption("--epochs", 0);
        if (more is <= 0)
        {
            throw new UsageException("--epochs needs a positive number.");
        }

        if (more is { } extra)
        {
            settings = settings with { Epochs = done + extra };
        }

        context.Write($"Resuming  {run.Name} after epoch {done}");
        return settings.Image is not null ? ImageTraining.Run(context, settings, run.Folder, checkpoint, done, more)
            : TrainSession.Run(context, settings, run.Folder, checkpoint, done, more);
    }
}

/// <summary><c>idrak runs list</c>: the training runs under the runs folder.</summary>
internal sealed class RunsListCommand : Command
{
    public override string Name => "runs list";

    public override IReadOnlyCollection<string> Aliases { get; } = ["runs"];

    public override string Summary => "Training runs (from their JSON Lines logs): epochs, best epoch and loss, time, status";

    public override string Usage => """
        [FOLDER]

        Arguments:
          FOLDER  where the runs are (default CACHE/runs, where idrak train writes them); any folder of run folders
                  or of JSON Lines telemetry logs

        Examples:
          idrak runs list
          idrak runs list ./experiments --json
        """;

    public override int Run(CommandContext context)
    {
        string folder = context.Positional.Count > 0 ? context.Positional[0] : RunLog.RunsFolder(context);
        var runs = RunLog.All(folder);
        if (runs.Count == 0)
        {
            context.Write($"No runs in {folder} (idrak train writes them there).");
        }
        else
        {
            context.Table(["Run", "Started", "Epochs", "Best", "Best loss", "Final loss", "Time", "Status"], runs.Select(r => (IReadOnlyList<string>)
            [
                r.Name, r.Time?.ToLocalTime().ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture) ?? "", r.Epochs.Count.ToString(CultureInfo.InvariantCulture),
                r.Best?.Epoch.ToString(CultureInfo.InvariantCulture) ?? "-", RunLog.Format(r.Best is { } b ? b.ValidationLoss ?? b.Loss : null),
                RunLog.Format(r.Epochs.Count > 0 ? r.Epochs[^1].Loss : null), string.Create(CultureInfo.InvariantCulture, $"{r.TotalSeconds:F1} s"), r.Status,
            ]));
        }

        context.WriteJson(new JsonObject { ["folder"] = folder, ["runs"] = new JsonArray([.. runs.Select(r => (JsonNode)r.ToJson(epochs: false))]) });
        return ExitCodes.Ok;
    }
}

/// <summary><c>idrak runs show RUN</c>: one run's settings, loss curves and best epoch.</summary>
internal sealed class RunsShowCommand : Command
{
    public override string Name => "runs show";

    public override string Summary => "One training run: settings, loss curves, epochs, best epoch, time, a cluster run's network share";

    public override string Usage => """
        RUN

        A run trained on a cluster (idrak cluster sim, --cluster) also charts the share of each step spent waiting on the
        network: rank 0's gradient synchronisation time after its backward pass over the step's time (a pipeline's first
        stage: its time blocked on the others).

        Arguments:
          RUN  a run folder, a JSON Lines telemetry log, or a name from idrak runs list; -v lists every epoch

        Examples:
          idrak runs show 20261003-101500-houses
          idrak runs show training.jsonl --json
        """;

    public override int Run(CommandContext context)
    {
        var run = RunLog.Find(context, context.Argument(0, "RUN (a run folder, a log file or a name from idrak runs list)"));
        var best = run.Best;
        context.Write($"Run       {run.Name} ({run.Status}){(run.Time is { } t ? $", started {t.ToLocalTime():yyyy-MM-dd HH:mm}" : "")}");
        var started = run.Started;
        if (run.Settings is { } p && (string?)p["format"] == PretrainCommand.RunFormat)
        {
            var o = p["options"];
            context.Write($"Settings  model {p["model"]} · {o?["stages"]?.AsArray().Count} stages · {o?["optimizer"]} · max length {o?["max_length"]} · batch tokens {o?["batch_tokens"]} · seed {o?["seed"]}");
        }
        else if (run.Settings is { } sp && (string?)sp["format"] == SpeechPretraining.RunFormat)
        {
            var o = sp["options"];
            context.Write($"Settings  model {sp["model"]} · {sp["trainer"]} ({sp["objective"]}) · {o?["steps"]} steps · {o?["optimizer"]} {o?["learning_rate"]} · "
                          + $"{o?["batch_seconds"]} s a batch · metric {o?["metric"]} · seed {o?["seed"]}");
        }
        else if (run.Settings is { } vp && (string?)vp["format"] == Voices.VoiceTrainCommand.RunFormat)
        {
            var o = vp["options"];
            context.Write($"Settings  voice {vp["name"]} · from {vp["base"]} · {o?["steps"]} steps · {o?["optimizer"]} {o?["learning_rate"]} · "
                          + $"{o?["batch_seconds"]} s a batch · held-out {(vp["evaluation"] is null ? "none" : "mel error")} · seed {o?["seed"]}");
        }
        else if (run.Settings is { } s)
        {
            context.Write($"Settings  data {s["data"]} · task {(string?)s["task"] ?? "auto"} · {s["optimizer"]} {s["learning_rate"]} · batch {s["batch"]} · epochs {s["epochs"]} · validation {s["validation"]} · seed {s["seed"]}");
        }

        if (started is not null)
        {
            context.Write($"Model     {started["model"]} · {started["parameters"]:N0} parameters · {started["optimizer"]} on {started["device"]} · {started["training_samples"]} training"
                          + (started["validation_samples"] is { } v ? $" / {v} validation samples" : " samples"));
        }

        if (started?["settings"] is JsonObject used)
        {
            context.Write($"Learned   {string.Join(" · ", used.Select(u => $"{u.Key} {u.Value}"))}");
        }

        string unit = run.Unit;
        context.Write($"{(unit == "step" ? "Steps     " : "Epochs    ")}{run.Epochs.Count} in {run.TotalSeconds:F1} s · best {unit} {best?.Epoch.ToString(CultureInfo.InvariantCulture) ?? "-"} "
                      + $"(loss {RunLog.Format(best?.Loss)}{(best?.ValidationLoss is { } bv ? $", val_loss {RunLog.Format(bv)}" : "")})");
        if (run.Epochs.Count > 0)
        {
            var series = new List<(string, IReadOnlyList<double?>)> { ("loss", [.. run.Epochs.Select(e => e.Loss)]) };
            if (run.Epochs.Any(e => e.ValidationLoss is not null))
            {
                series.Add(("val_loss", [.. run.Epochs.Select(e => e.ValidationLoss)]));
            }

            context.Write("");
            foreach (string line in TextPlot.Plot(series, unit: unit).TrimEnd('\n').Split('\n'))
            {
                context.Write(line);
            }

            context.Write("");
            var metrics = run.Epochs.SelectMany(e => e.ValidationMetrics.Keys.Select(k => "val_" + k).Concat(e.Metrics.Keys)).Distinct().ToList();
            // The first and last rows, and every row with a held-out score (a long step log scores at its checkpoints only).
            var shown = context.Verbose || run.Epochs.Count <= 12 ? run.Epochs
                : [.. run.Epochs.Where((e, i) => i < 5 || i >= run.Epochs.Count - 5 || e.ValidationLoss is not null)];
            context.Table([unit == "step" ? "Step" : "Epoch", "Loss", "Validation loss", .. metrics, "LR", "ms", ""], shown.Select(e => (IReadOnlyList<string>)
            [
                e.Epoch.ToString(CultureInfo.InvariantCulture), RunLog.Format(e.Loss), RunLog.Format(e.ValidationLoss),
                .. metrics.Select(m => RunLog.Format(m.StartsWith("val_", StringComparison.Ordinal) && e.ValidationMetrics.TryGetValue(m[4..], out double vm) ? vm
                    : e.Metrics.TryGetValue(m, out double tm) ? tm : null)),
                e.LearningRate.ToString("G3", CultureInfo.InvariantCulture), e.Milliseconds.ToString("F0", CultureInfo.InvariantCulture), e == best ? "best" : "",
            ]));
            if (shown.Count < run.Epochs.Count)
            {
                context.Write($"({run.Epochs.Count - shown.Count} {unit}s not shown; -v shows every one)");
            }
        }

        // A cluster run: the share of each step spent waiting on the network.
        var shares = run.Network.Where(n => n.Share is not null).ToList();
        if (shares.Count > 0)
        {
            context.Write("");
            context.Write(string.Create(CultureInfo.InvariantCulture,
                $"Network   {shares.Average(n => n.Share!.Value):P1} of a step on average waits on the network (rank 0; highest {shares.Max(n => n.Share!.Value):P1} at step {shares.MaxBy(n => n.Share!.Value)!.Step}); "
                + $"{shares.Average(n => n.NetworkMs):F2} ms of network time a step, {shares.Average(n => n.ExposedMs):F2} ms of it exposed"));
            foreach (string line in TextPlot.Plot([("network %", [.. shares.Select(n => (double?)(n.Share!.Value * 100))])], unit: "step").TrimEnd('\n').Split('\n'))
            {
                context.Write(line);
            }
        }

        var json = run.ToJson(epochs: true);
        if (run.Network.Count > 0)
        {
            json["network"] = new JsonArray([.. run.Network.Select(n => (JsonNode)new JsonObject
            {
                ["step"] = n.Step, ["share"] = n.Share, ["network_ms"] = n.NetworkMs, ["exposed_ms"] = n.ExposedMs, ["step_ms"] = n.StepMs,
            })]);
        }

        context.WriteJson(json);
        return ExitCodes.Ok;
    }
}

/// <summary><c>idrak runs compare RUN RUN...</c>: runs side by side.</summary>
internal sealed class RunsCompareCommand : Command
{
    public override string Name => "runs compare";

    public override string Summary => "Training runs side by side: settings, best epoch and loss, time, and their validation curves";

    public override string Usage => """
        RUN RUN [RUN...]

        Arguments:
          RUN  run folders, JSON Lines telemetry logs, or names from idrak runs list

        Examples:
          idrak runs compare 20261003-101500-houses 20261003-103000-houses
          idrak runs compare a.jsonl b.jsonl --json
        """;

    public override int Run(CommandContext context)
    {
        if (context.Positional.Count < 2)
        {
            throw new UsageException("Give two or more runs to compare.");
        }

        var runs = context.Positional.Select(r => RunLog.Find(context, r)).ToList();
        string unit = runs.Count > 0 && runs.All(r => r.Unit == "step") ? "step" : "epoch";   // pretraining runs count steps
        string Setting(RunLog r, string key) => r.Settings?[key]?.ToString() ?? r.Started?[key]?.ToString() ?? "-";
        context.Table(["Run", unit == "step" ? "Steps" : "Epochs", "Best", "Best loss", "Final loss", "LR", "Batch", "Optimizer", "Time"], runs.Select(r => (IReadOnlyList<string>)
        [
            r.Name, r.Epochs.Count.ToString(CultureInfo.InvariantCulture), r.Best?.Epoch.ToString(CultureInfo.InvariantCulture) ?? "-",
            RunLog.Format(r.Best is { } b ? b.ValidationLoss ?? b.Loss : null), RunLog.Format(r.Epochs.Count > 0 ? r.Epochs[^1].Loss : null),
            Setting(r, "learning_rate"), r.Settings?["batch"]?.ToString() ?? Setting(r, "batch_size"), Setting(r, "optimizer"), string.Create(CultureInfo.InvariantCulture, $"{r.TotalSeconds:F1} s"),
        ]));
        var winner = runs.Where(r => r.Best is not null).MinBy(r => r.Best!.ValidationLoss ?? r.Best.Loss);
        if (winner is not null)
        {
            context.Write($"\nLowest    {winner.Name} ({unit} {winner.Best!.Epoch}, {RunLog.Format(winner.Best.ValidationLoss ?? winner.Best.Loss)})");
        }

        var series = runs.Select(r => (r.Name, (IReadOnlyList<double?>)[.. r.Epochs.Select(e => e.ValidationLoss ?? e.Loss)])).ToList();
        if (series.Any(s => s.Item2.Count > 0))
        {
            context.Write("");
            foreach (string line in TextPlot.Plot(series, unit: unit).TrimEnd('\n').Split('\n'))
            {
                context.Write(line);
            }
        }

        context.WriteJson(new JsonObject
        {
            ["runs"] = new JsonArray([.. runs.Select(r => (JsonNode)r.ToJson(epochs: true))]),
            ["lowest"] = winner?.Name,
        });
        return ExitCodes.Ok;
    }
}

/// <summary><c>idrak predict MODEL.ikm --input FILE</c>: runs a trained package on new rows or images.</summary>
internal sealed class PredictCommand : Command
{
    public override string Name => "predict";

    public override string Summary => "Run a model package (.ikm) or an image model on new rows or images: classes, boxes, masks or features";

    public override string Usage => """
        MODEL [IMAGE|FOLDER|GLOB...] [-i FILE|FOLDER] [-o OUT] [options]

        Arguments:
          MODEL   a model package (.ikm) written by idrak train or Predictor.Save; or an image model read through its
                  family: a folder (config.json with safetensors, or one .onnx file), a .safetensors or an .onnx file.
                  The family (ImageModelFamilies) and its decoder (DetectionDecoders) come from a plug-in: -P PLUGIN.dll
          IMAGE   images, folders of images (searched with their subfolders) or patterns such as photos/*.png; a
                  document (PDF) named here or with -i gives an image model its pages drawn: a row names one
                  "report.pdf, page 3", its mask or features are saved as report.pdf.page-3

        Options:
          -i, --input FILE   rows with the training's feature columns (by name; a target column is ignored), or an image
                             or a folder of images (repeatable for image models)
          -o, --out PATH     rows with the predictions added (.csv, .jsonl, .json; one row per box for a detector); for a
                             segmenter a folder of mask PNGs (one per image, its grey level the class), for a backbone a
                             folder of .npy feature files
              --top N        classification: the N most likely classes (default 1 for a package, 5 for an image model)
              --decoder NAME detection: the decoder (a DetectionDecoders name) instead of the one the model names; a
                             line recognizer: the CTC decoder (greedy, the default, or beam)
              --threshold F  detection: the lowest score kept (default 0.25)
              --iou F        detection: a box overlapping a better one of its class by more is dropped (default 0.5)
              --max N        detection: the most boxes per image (default 100)
              --weights FILE an image model: weights idrak train wrote (.ikw), read over the checkpoint's
              --batch N      an image model: at most N images at once (default: measured on the device; images whose
                             preprocessing gives the same size run together, as many as fit in half its free memory)
        """ + "\n" + DocumentInputs.PagesHelp + DocumentInputs.SettingHelp + """

        Image models run their family's preprocessing (resize, crop, normalization) on each image. A photo is read
        upright, as its EXIF orientation asks, and its boxes and mask are of the upright picture
        (IDRAK_IMAGE_UPRIGHT=0: as stored). A family or a decoder
        no plug-in registered is refused with its registry's message. Tables follow --format (csv, md); -j gives JSON.

        Examples:
          idrak predict houses.ikm -i new-houses.csv
          idrak predict shapes.ikm -i ./unlabelled -o predictions.csv --top 3
          idrak predict -P MyFamilies.dll ./resnet-tiny photo.png ./more --top 3
          idrak predict -P MyFamilies.dll ./detector street/*.jpg --threshold 0.4 -o boxes.csv
          idrak predict -P MyFamilies.dll ./detector street.jpg --decoder boxes-scores -j
          idrak predict -P MyFamilies.dll ./segmenter ./scans -o ./masks --format md
          idrak predict -P MyFamilies.dll ./detector report.pdf --pages 1-3 --document-option dpi=200
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } =
        ["--input", "--out", "--top", "--decoder", "--threshold", "--iou", "--max", "--weights", "--batch",
            DocumentInputs.PagesOption, DocumentInputs.PasswordOption, DocumentInputs.SettingOption];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-i"] = "--input", ["-o"] = "--out" };

    public override int Run(CommandContext context)
    {
        string modelPath = context.Argument(0, "MODEL (a model package written by idrak train or Predictor.Save, or an image model)");
        if (ImageModelFiles.IsCheckpoint(modelPath))
        {
            // An image model read through its family (a plug-in's).
            List<string> images = [.. context.Positional.Skip(1), .. context.Options("--input")];
            if (images.Count == 0)
            {
                throw new UsageException("Give the images to predict: files, folders or patterns after the model (or -i).");
            }

            try
            {
                using var pages = DocumentInputs.DrawPages(context, images);          // a document's pages, drawn, in its place
                using var imageModel = ImageModelFiles.Load(context, modelPath, context.Option("--weights"), trainable: false);
                return ImagePredict.Run(context, modelPath, imageModel, pages);
            }
            catch (NotRegisteredException e)
            {
                return ImageModelFiles.Refuse(context, e);
            }
        }

        string input = context.Option("--input") ?? (context.Positional.Count > 1 ? context.Positional[1] : throw new UsageException("Give -i, --input FILE with the rows to predict."));
        int top = context.IntOption("--top", 1);
        if (!File.Exists(modelPath))
        {
            throw new UsageException($"{modelPath} not found.");
        }

        if (context.Option("--weights") is not null)
        {
            throw new UsageException("--weights is for an image model read through its family; a package holds its weights.");
        }

        using var package = ModelPackage.Open(modelPath);
        var meta = package.Contains(PackageEntryKind.Json, "training") ? package.Json("training") as JsonObject : null;
        if ((string?)meta?["task"] is "detection" or "segmentation" or "features" or "line-recognition")
        {
            // A detector, segmenter, backbone or line recognizer idrak train wrote: the image path, with the package's resize.
            try
            {
                using var pages = DocumentInputs.DrawPages(context, [.. context.Positional.Skip(1), .. context.Options("--input")]);
                using var imageModel = ImageModelFiles.FromPackage(package, meta!, context.Device);
                return ImagePredict.Run(context, modelPath, imageModel, pages);
            }
            catch (NotRegisteredException e)
            {
                return ImageModelFiles.Refuse(context, e);
            }
        }
        // A package saved by Predictor.Save has no training entry; its predictor entry names the classes (and its
        // softmax setting matches what the classification output below applies).
        var predictor = meta is null && package.Contains(PackageEntryKind.Json, "predictor") ? package.Json("predictor") as JsonObject : null;
        var builder = package.Network();
        int[] shape = [.. builder.InputShape];
        int size = shape.Aggregate(1, (a, b) => a * b);
        string task = (string?)meta?["task"] ?? (predictor?["classes"] is JsonArray ? "classification" : "regression");
        var classes = (meta?["classes"] ?? predictor?["classes"]) is JsonArray c ? c.Select(n => (string)n!).ToList() : null;
        var targets = meta?["targets"] is JsonArray t ? t.Select(n => (string)n!).ToList() : ["prediction"];

        // The inputs: rows by feature name, or images.
        List<JsonObject> rows;
        float[] features;
        bool document = DocumentInputs.IsDocument(input);                      // its pages, drawn, are the images
        using var drawn = document ? DocumentInputs.DrawPages(context, [input]) : null;
        if ((string?)meta?["input"] == "images" || document || Directory.Exists(input) || ImageFiles.IsDecoded(input))
        {
            var files = drawn is not null ? drawn.Inputs : Directory.Exists(input) ? Directory.EnumerateFiles(input, "*", SearchOption.AllDirectories).Where(ImageFiles.IsDecoded).Order(StringComparer.Ordinal).ToList() : [input];
            if (builder.InputKind != InputKind.Image)
            {
                throw new UsageException($"{modelPath} takes {builder.InputKind.ToString().ToLowerInvariant()} input, not images; give a CSV or JSON Lines file.");
            }

            rows = [.. (drawn?.NamesOf(files) ?? files).Select(f => new JsonObject { ["file"] = f })];
            features = [.. Dataset.FromSource(new ImageFolderSource(files, shape[0], shape[1], shape[2])).Features];
        }
        else
        {
            rows = [.. RowFiles.Read(input)];
            var names = meta?["features"] is JsonArray f ? f.Select(n => (string)n!).ToList() : null;
            features = new float[rows.Count * size];
            for (int r = 0; r < rows.Count; r++)
            {
                var values = names is not null
                    ? names.Select(n => RowFiles.Number(rows[r][n] ?? rows[r].FirstOrDefault(p => p.Key.Equals(n, StringComparison.OrdinalIgnoreCase)).Value)
                        ?? throw new InvalidDataException($"Row {r + 1} of {input} has no number in '{n}' (the model reads {string.Join(", ", names)}).")).ToList()
                    : rows[r].Select(p => RowFiles.Number(p.Value) ?? 0).Take(size).ToList();
                if (values.Count != size)
                {
                    throw new InvalidDataException($"Row {r + 1} of {input} has {values.Count} values; the model takes {size}.");
                }

                for (int i = 0; i < size; i++)
                {
                    features[r * size + i] = (float)values[i];
                }
            }

            if (package.Contains(PackageEntryKind.StandardScaler, "features") || package.Contains(PackageEntryKind.MinMaxScaler, "features"))
            {
                package.Scaler("features").Transform(features, size);
            }
        }

        if (rows.Count == 0)
        {
            context.Write($"{input} has no rows.");
            context.WriteJson(new JsonObject { ["model"] = modelPath, ["rows"] = 0, ["predictions"] = new JsonArray() });
            return ExitCodes.Ok;
        }

        // The network on the device, in batches.
        using var model = package.BuildNetwork(device: context.Device);
        int outputs = builder.CurrentShape.Aggregate(1, (a, b) => a * b);
        var output = new float[rows.Count * outputs];
        int batch = (int?)predictor?["batchSize"] ?? 512;
        for (int start = 0; start < rows.Count; start += batch)
        {
            int n = Math.Min(batch, rows.Count - start);
            using var x = Tensor.From(features.AsSpan(start * size, n * size).ToArray(), [n, .. shape], context.Device);
            using var y = model.Predict(x);
            y.ToArray().AsSpan(0, n * outputs).CopyTo(output.AsSpan(start * outputs));
        }

        if (task == "regression" && (package.Contains(PackageEntryKind.StandardScaler, "targets") || package.Contains(PackageEntryKind.MinMaxScaler, "targets")))
        {
            package.Scaler("targets").InverseTransform(output, outputs);
        }

        // The predictions added to each row.
        var results = new List<JsonObject>();
        for (int r = 0; r < rows.Count; r++)
        {
            var row = (JsonObject)rows[r].DeepClone();
            var values = output.AsSpan(r * outputs, outputs);
            if (task == "classification")
            {
                var probabilities = outputs == 1 ? [1 - Sigmoid(values[0]), Sigmoid(values[0])] : Softmax(values);
                var ranked = probabilities.Select((p, i) => (p, i)).OrderByDescending(p => p.p).ToList();
                string Label(int i) => classes is not null && i < classes.Count ? classes[i] : i.ToString(CultureInfo.InvariantCulture);
                row["prediction"] = Label(ranked[0].i);
                row["probability"] = Math.Round(ranked[0].p, 6);
                if (top > 1)
                {
                    row["top"] = new JsonArray([.. ranked.Take(top).Select(p => (JsonNode)new JsonObject { ["class"] = Label(p.i), ["probability"] = Math.Round(p.p, 6) })]);
                }
            }
            else
            {
                for (int k = 0; k < outputs; k++)
                {
                    row[outputs == 1 ? "prediction" : $"{(k < targets.Count ? targets[k] : $"output{k}")}_predicted"] = Math.Round(values[k], 6);
                }
            }

            results.Add(row);
        }

        if (context.Option("--out") is { } outFile)
        {
            RowFiles.Write(results, outFile);
            context.Write($"{results.Count:N0} predictions written to {outFile}");
        }
        else
        {
            var columns = results[0].Select(p => p.Key).Where(k => k != "top").ToList();
            // Image files relative to the input folder, shortened from the front, so the table shows which file is which.
            string Shown(JsonObject r, string k) => k == "file" && (string?)r[k] is { } file
                ? RowFiles.CellEnd(Directory.Exists(input) ? Path.GetRelativePath(input, file) : Path.GetFileName(file))
                : RowFiles.Cell(r[k], 16);
            context.Table(columns, results.Take(context.Verbose ? int.MaxValue : 20).Select(r => (IReadOnlyList<string>)[.. columns.Select(k => Shown(r, k))]));
            if (results.Count > 20 && !context.Verbose)
            {
                context.Write($"({results.Count - 20} more rows; -o FILE writes them all, -v shows them)");
            }
        }

        context.WriteJson(new JsonObject
        {
            ["model"] = modelPath,
            ["task"] = task,
            ["rows"] = results.Count,
            ["output"] = context.Option("--out"),
            ["predictions"] = new JsonArray([.. results.Select(r => (JsonNode)r.DeepClone())]),
        });
        return ExitCodes.Ok;
    }

    private static double Sigmoid(float x) => 1 / (1 + Math.Exp(-x));

    private static double[] Softmax(ReadOnlySpan<float> values)
    {
        float max = float.NegativeInfinity;
        foreach (float v in values)
        {
            max = Math.Max(max, v);
        }

        var result = new double[values.Length];
        double sum = 0;
        for (int i = 0; i < values.Length; i++)
        {
            sum += result[i] = Math.Exp(values[i] - max);
        }

        for (int i = 0; i < result.Length; i++)
        {
            result[i] /= sum;
        }

        return result;
    }
}

/// <summary><c>idrak package --model DIR --out MODEL.ikm</c>: bundles a network, its weights, scalers and tokenizer into one package.</summary>
internal sealed class PackageCommand : Command
{
    public override string Name => "package";

    public override string Summary => "Bundle a network, its weights, scalers and tokenizer from a folder into one model package (.ikm)";

    public override string Usage => """
        --model DIR -o MODEL.ikm [--checkpoint best|last|FILE]

        Options:
          -m, --model DIR     a folder with network.json and weights (.ikw): a run folder of idrak train, or your own;
                              also taken when present: features.txt and targets.txt (scalers), tokenizer.json (a
                              character or word tokenizer), training.json (what idrak predict reads)
              --checkpoint W  which weights: best (default when present), last, or a .ikw file
          -o, --out FILE      the package to write

        Examples:
          idrak package --model ~/.cache/idrak/runs/20261003-101500-houses -o houses-last.ikm --checkpoint last
          idrak package --model ./my-model -o my-model.ikm
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } = ["--model", "--out", "--checkpoint"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-m"] = "--model", ["-o"] = "--out" };

    public override int Run(CommandContext context)
    {
        string folder = context.Option("--model") ?? (context.Positional.Count > 0 ? context.Positional[0] : throw new UsageException("Give --model DIR, the folder to package."));
        string output = context.Option("--out") ?? throw new UsageException("Give -o, --out MODEL.ikm.");
        if (!Directory.Exists(folder))
        {
            throw new UsageException($"{folder} is not a folder.");
        }

        string networkFile = Path.Combine(folder, "network.json");
        if (!File.Exists(networkFile))
        {
            context.Error($"{folder} has no network.json (the network as the builder's JSON).");
            return ExitCodes.Failed;
        }

        string choice = context.Option("--checkpoint") ?? "best";
        string weights = choice switch
        {
            "best" when File.Exists(Path.Combine(folder, "best.ikw")) => Path.Combine(folder, "best.ikw"),
            "best" or "last" when File.Exists(Path.Combine(folder, "last.ikw")) => Path.Combine(folder, "last.ikw"),
            "best" or "last" => Directory.GetFiles(folder, "*.ikw").Order(StringComparer.Ordinal).FirstOrDefault()
                ?? throw new InvalidDataException($"{folder} has no weights (.ikw)."),
            var file => File.Exists(file) ? file : Path.Combine(folder, file) is var inside && File.Exists(inside) ? inside
                : throw new UsageException($"--checkpoint {file}: no such weights file."),
        };

        var network = JsonNode.Parse(File.ReadAllText(networkFile)) as JsonObject ?? throw new InvalidDataException($"{networkFile} is not a JSON object.");
        using var model = Network.FromJson(network).Build();
        model.Load(weights);
        var scalers = new Dictionary<string, IScaler>();
        foreach (string name in new[] { "features", "targets" })
        {
            string file = Path.Combine(folder, name + ".txt");
            if (File.Exists(file))
            {
                scalers[name] = Scaler(file);
            }
        }

        string metaFile = Path.Combine(folder, "training.json");
        var meta = File.Exists(metaFile) ? JsonNode.Parse(File.ReadAllText(metaFile)) as JsonObject : null;
        string tokenizerFile = Path.Combine(folder, "tokenizer.json");
        var tokenizer = File.Exists(tokenizerFile) ? Tokenizers.Load(tokenizerFile) : null;
        TrainSession.Package(model, network, scalers.GetValueOrDefault("features"), scalers.GetValueOrDefault("targets"), meta, output, tokenizer);
        List<string> included = ["network.json", Path.GetFileName(weights), .. scalers.Keys.Select(k => k + ".txt")];
        if (meta is not null)
        {
            included.Add("training.json");
        }

        if (tokenizer is not null)
        {
            included.Add("tokenizer.json");
        }

        context.Write($"Wrote {output}: {string.Join(", ", included)} ({model.ParameterCount:N0} parameters)");
        context.WriteJson(new JsonObject
        {
            ["package"] = Path.GetFullPath(output),
            ["weights"] = weights,
            ["included"] = new JsonArray([.. included.Select(i => (JsonNode)i)]),
            ["parameters"] = model.ParameterCount,
        });
        return ExitCodes.Ok;
    }

    private static IScaler Scaler(string file)
    {
        try
        {
            return StandardScaler.Load(file);
        }
        catch (Exception e) when (e is FormatException or InvalidDataException or IndexOutOfRangeException)
        {
            return MinMaxScaler.Load(file);
        }
    }
}
