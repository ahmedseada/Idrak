// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Data.Abstractions;
using Idrak.Imaging;
using Idrak.Models.Abstractions;
using Idrak.Vision;
using Idrak.Vision.Abstractions;

namespace Idrak.Cli.Commands.Train;

/// <summary>What <c>idrak predict</c>'s options ask of an image model, read before anything is opened (<see cref="Read"/>).</summary>
/// <param name="Top">The classes listed, or null for the task's own number.</param>
/// <param name="Threshold">The lowest score of a box.</param>
/// <param name="Overlap">The overlap with a better box that drops one.</param>
/// <param name="Most">The most boxes an image has.</param>
/// <param name="Batch">The most images at once, or null to measure.</param>
/// <param name="Decoder">The decoder's name, or null for the model's own.</param>
/// <param name="Output">Where the predictions go, or null.</param>
/// <param name="SkipDamaged">Whether an image that cannot be read is left out and named at the end, instead of ending the run.</param>
internal sealed record PredictOptions(int? Top, float Threshold, float Overlap, int Most, int? Batch, string? Decoder, string? Output, bool SkipDamaged)
{
    /// <summary>The options of <paramref name="context"/>.</summary>
    /// <exception cref="UsageException">One of them is not a number it takes.</exception>
    public static PredictOptions Read(CommandContext context)
    {
        var options = new PredictOptions(Count(context, "--top"), Share(context, "--threshold", 0.25f), Share(context, "--iou", 0.5f), Count(context, "--max") ?? 100,
            Count(context, "--batch"), context.Option("--decoder"), context.Option("--out"), context.Flag("--skip-damaged"));
        return options;
    }

    private static int? Count(CommandContext context, string option) => context.Option(option) is null ? null
        : context.IntOption(option, 1) is > 0 and var n ? n : throw new UsageException("--top, --max and --batch need positive numbers.");

    private static float Share(CommandContext context, string option, float fallback) => context.Option(option) is not { } text ? fallback
        : float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) && v is >= 0 and <= 1 ? v
        : throw new UsageException($"{option} needs a number from 0 to 1, not '{text}'.");
}

/// <summary>
/// <c>idrak predict</c> on an image model: classes with their probabilities, boxes, per-class pixel counts (and mask PNGs),
/// feature vectors (and .npy files) or a line recognizer's texts, through the model's own preprocessing. Images whose preprocessing gives the same
/// size run as one batch, as many at once as the device has room for (<see cref="MeasuredBatches"/>). Each image is read, predicted,
/// written and let go: of a mask or a feature vector only its figures stay, and rows are written in the images' order as soon as
/// those before them are (<see cref="PictureBatches"/>), so the number of images costs no memory and a run that is cut off keeps what it had.
/// </summary>
internal static class ImagePredict
{
    // How many lines are put in order of width at a time; their readings are written after each of these.
    private const int LinesAtOnce = 4096;

    // What is kept of an image: what the table and the JSON document say of it.
    private sealed class Result(string name, int width, int height)
    {
        public string Name => name;

        public int Width => width;

        public int Height => height;

        // The likeliest classes, as many as are listed.
        public (int Index, double Probability)[]? Ranked { get; set; }

        public IReadOnlyList<Detection>? Boxes { get; set; }

        // A mask's pixels of each class.
        public int[]? Pixels { get; set; }

        public int[]? FeatureShape { get; set; }

        public int Features { get; set; }

        public double Norm { get; set; }

        // The features themselves, only where the JSON document gives them.
        public float[]? Values { get; set; }

        public string? Written { get; set; }

        // Whether the image was damaged, and has no predictions.
        public bool Damaged { get; set; }
    }

    /// <summary>
    /// Checks that <paramref name="options"/> go with <paramref name="model"/> and that what it gives can be written where they say:
    /// a folder for masks and features, a file of rows for the other tasks.
    /// </summary>
    /// <exception cref="UsageException">They do not, or it cannot.</exception>
    public static void Check(string modelPath, ImageModel model, PredictOptions options)
    {
        if (model.Task == ImageTask.LineRecognition)
        {
            if (options.Decoder is { } reading && !CtcDecoders.Names.Contains(reading))
            {
                throw new UsageException($"--decoder {reading}: a line recognizer reads with a CTC decoder ({string.Join(", ", CtcDecoders.Names)}).");
            }
        }
        else if (options.Decoder is not null && model.Task != ImageTask.Detection)
        {
            throw new UsageException($"--decoder is for detectors; {modelPath} is a {Task(model.Task)} model.");
        }

        if (options.Output is { } output)
        {
            CommandOutputs.Check(Folder(model) ? new CommandOutput("--out", output, OutputKind.Folder) : RowFiles.Output("--out", output));
            if (model.Task == ImageTask.Segmentation && model.Labels is { Count: > 256 } labels)
            {
                throw Crowded(labels.Count);
            }
        }
    }

    private static bool Folder(ImageModel model) => model.Task is ImageTask.Segmentation or ImageTask.Features;

    private static NotSupportedException Crowded(int classes) => new($"{classes} classes do not fit an 8-bit mask image.");

    /// <summary>Runs <paramref name="model"/> on <paramref name="pictures"/> and prints or writes the predictions; <paramref name="options"/> were checked (<see cref="Check"/>).</summary>
    public static int Run(CommandContext context, string modelPath, ImageModel model, PictureFiles pictures, PredictOptions options, IReadOnlyList<string> inputs)
    {
        if (model.Task == ImageTask.LineRecognition)
        {
            return ReadLines(context, modelPath, model, pictures, options, inputs);
        }

        var device = context.Device;
        var labels = model.Labels;
        int top = options.Top ?? (model.Task == ImageTask.Classification ? Math.Min(5, labels?.Count ?? 5) : 1);
        string? output = options.Output;
        bool folderOut = Folder(model), values = context.WantsJson && output is null;
        ModelDetector? detector = model.Task != ImageTask.Detection ? null
            : new ModelDetector(model.Network, model.Preprocessor, options.Decoder ?? model.Decoder!, model.DecoderSettings,
                new DetectorOptions { MinScore = options.Threshold, IouThreshold = options.Overlap, MaxDetections = options.Most, Classes = labels }, device);
        ModelSegmenter? segmenter = model.Task == ImageTask.Segmentation ? new ModelSegmenter(model.Network, model.Preprocessor, device) : null;
        if (output is not null && folderOut)
        {
            Directory.CreateDirectory(output);
        }

        // The pictures in their order, each with its result to be and the name of the file it gets.
        var results = new List<Result?>();
        var files = new List<string?>();
        var used = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        IEnumerable<PictureItem> Given()
        {
            foreach (var picture in pictures.Items())
            {
                results.Add(null);
                files.Add(output is null || !folderOut ? null : Path.Combine(output, FileName(picture.Stem, model.Task == ImageTask.Segmentation ? ".png" : ".npy", used)));
                yield return picture;
            }
        }

        var measured = new MeasuredBatches(device, options.Batch);
        var batches = new PictureBatches(Given(), p => model.Preprocessor.OutputSize(p.Height, p.Width), measured);
        using var rows = output is null || folderOut ? null : new RowFiles.RowWriter(output, Columns(model, top));
        int ready = 0;                                                         // the results from the front on that are complete, and written
        try
        {
            using var progress = new ProgressLine(context, "predicting", pictures.Count);
            batches.Run(batch =>
            {
                context.Cancellation.ThrowIfCancellationRequested();
                int next = 0;
                var read = new List<PictureItem>(batch.Count);                 // those of the batch that are not damaged, as they are read
                IEnumerable<ImageData> Images()
                {
                    foreach (var picture in batch)
                    {
                        if (pictures.Decode(picture) is { } image)
                        {
                            read.Add(picture);
                            yield return image;
                        }
                        else
                        {
                            results[picture.Index] = new Result(picture.Name, 0, 0) { Damaged = true };
                        }
                    }
                }

                void Done(Action<Result> tell)
                {
                    var picture = read[next++];
                    var result = new Result(picture.Name, picture.Width, picture.Height);
                    tell(result);
                    results[picture.Index] = result;
                }

                var images = Images();                                         // each read when the network's input takes it
                switch (model.Task)
                {
                    case ImageTask.Detection:
                        foreach (var boxes in detector!.DetectEach(images))
                        {
                            Done(r => r.Boxes = boxes);
                        }

                        break;
                    case ImageTask.Segmentation:
                        foreach (var mask in segmenter!.SegmentEach(images))
                        {
                            string? path = files[read[next].Index];
                            if (path is not null)
                            {
                                Write(mask, path);
                            }

                            Done(r => (r.Pixels, r.Written) = (mask.Counts(), path));
                        }

                        break;
                    default:
                        foreach (var (vector, shape) in Outputs(model, images, batch.Count, device))
                        {
                            if (model.Task == ImageTask.Classification)
                            {
                                var ranked = Ranked(Softmax(vector)).Take(Math.Max(1, top)).ToArray();
                                Done(r => r.Ranked = ranked);
                                continue;
                            }

                            string? path = files[read[next].Index];
                            if (path is not null)
                            {
                                ImageModelFiles.WriteNpy(path, vector, shape);
                            }

                            Done(r => (r.FeatureShape, r.Features, r.Norm, r.Values, r.Written) =
                                (shape, vector.Length, Math.Sqrt(vector.Sum(v => (double)v * v)), values ? vector : null, path));
                        }

                        break;
                }

                for (; ready < results.Count && results[ready] is { } result; ready++)
                {
                    foreach (var row in rows is null || result.Damaged ? [] : Rows(model, result, top))
                    {
                        rows!.Write(row);
                    }
                }

                rows?.Flush();
                progress.Total = pictures.Count;
                progress.Advance(batch.Count);
            });
            progress.Finish();
        }
        catch when (output is not null && ready > 0)
        {
            context.Error(Messages.T("The predictions of the first {0} of {1} images are in {2}.", ready, pictures.Count, output));
            throw;
        }

        rows?.Finish();
        var all = results.OfType<Result>().Where(r => !r.Damaged).ToList();
        Print(context, model, all, top, inputs);
        if (output is not null && !folderOut)
        {
            context.Write($"{all.Count:N0} images' predictions written to {output}");
        }
        else if (output is not null)
        {
            context.Write($"{all.Count(r => r.Written is not null):N0} {(model.Task == ImageTask.Segmentation ? "masks" : ".npy files")} written to {output}");
        }

        int runs = batches.Batches;
        context.Detail($"{runs} batch{(runs == 1 ? "" : "es")}; up to {measured.Size?.ToString(CultureInfo.InvariantCulture) ?? "all the"} images at once "
                       + (options.Batch is null ? $"(measured on {device}: the first image's peak memory against half the free memory)" : $"(--batch {options.Batch})"));
        if (measured.Halvings > 0)
        {
            context.Detail($"out of device memory {measured.Halvings} time(s): batches halved to {measured.Size} images");
        }

        JsonObject? document = null;
        if (context.WantsJson)
        {
            document = new JsonObject
            {
                ["model"] = modelPath,
                ["architecture"] = model.Architecture,
                ["task"] = Task(model.Task),
                ["device"] = device.ToString(),
                ["images"] = all.Count,
                ["batches"] = runs,
                ["batch"] = measured.Size,
                ["output"] = output,
                ["predictions"] = new JsonArray([.. all.SelectMany(r => Rows(model, r, top, nested: true)).Select(r => (JsonNode)r)]),
            };
        }

        return Ended(context, pictures, all.Count, document);
    }

    // The JSON document, with what was left out, which is named on the error output too; and the exit code that says so.
    private static int Ended(CommandContext context, PictureFiles pictures, int done, JsonObject? document)
    {
        int code = pictures.Named(done, document);
        if (document is not null)
        {
            context.WriteJson(document);
        }

        return code;
    }

    /// <summary>The task's name in output: classification, detection, segmentation, features or line-recognition.</summary>
    public static string Task(ImageTask task) => ImageModelPredictors.TaskName(task);

    // A line recognizer: each picture one line, read with a CTC decoder (--decoder, greedy by default). The lines' sizes come
    // from their headers, the widest of every few thousand first, so a batch pads little; each batch is decoded and prepared when it runs.
    private static int ReadLines(CommandContext context, string modelPath, ImageModel model, PictureFiles pictures, PredictOptions options, IReadOnlyList<string> inputs)
    {
        string decoder = options.Decoder ?? CtcDecoders.Greedy;
        var device = context.Device;
        var reader = model.LineReader(decoder, device: device);
        var lines = reader.Settings;
        var names = new List<string>();
        var read = new List<(string Text, double Confidence, double LogProbability)>();
        var batches = new MeasuredBatches(device, options.Batch, LinesAtOnce);
        int runs = 0;
        string? output = options.Output;
        using var rows = output is null ? null : new RowFiles.RowWriter(output, ["file", "text", "confidence", "log_probability"]);
        JsonObject Row(int i) => new()
        {
            ["file"] = names[i],
            ["text"] = read[i].Text,
            ["confidence"] = Math.Round(read[i].Confidence, 6),
            ["log_probability"] = Math.Round(read[i].LogProbability, 6),
        };
        try
        {
            using var progress = new ProgressLine(context, "reading lines", pictures.Count);
            foreach (var window in pictures.Items().Chunk(LinesAtOnce))
            {
                int[] widths = [.. window.Select(p => Math.Max(lines.Stride, (int)Math.Round(p.Width * (double)lines.Height / p.Height)))];
                int[] order = [.. Enumerable.Range(0, window.Length).OrderByDescending(i => widths[i]).ThenBy(i => i)];
                var results = new RecognizedLine?[window.Length];
                batches.Run(order.Length, (start, count) =>
                {
                    context.Cancellation.ThrowIfCancellationRequested();
                    var prepared = new PreparedLine?[count];
                    Parallel.For(0, count, ComputeResources.ParallelOptions, k => prepared[k] = pictures.Decode(window[order[start + k]]) is { } image ? reader.Prepare(image) : null);
                    int[] good = [.. Enumerable.Range(0, count).Where(k => prepared[k] is not null)];
                    var found = good.Length == 0 ? [] : reader.Read([.. good.Select(k => prepared[k]!)]);
                    for (int k = 0; k < good.Length; k++)
                    {
                        results[order[start + good[k]]] = found[k];
                    }

                    runs++;
                    progress.Advance(count);
                });
                for (int i = 0; i < window.Length; i++)
                {
                    if (results[i] is { } line)
                    {
                        names.Add(window[i].Name);
                        read.Add((line.Text, line.Confidence, line.LogProbability));
                        rows?.Write(Row(names.Count - 1));
                    }
                }

                rows?.Flush();
                progress.Total = pictures.Count;
            }

            progress.Finish();
        }
        catch when (output is not null && names.Count > 0)
        {
            context.Error(Messages.T("The predictions of the first {0} of {1} images are in {2}.", names.Count, pictures.Count, output));
            throw;
        }

        rows?.Finish();
        context.Write($"Model     {model.Architecture} · {Task(model.Task)}, {model.Labels!.Count - 1} characters · lines {lines.Height} high"
                      + $"{(lines.RightToLeft ? ", right to left" : "")} · {decoder} · {device}");
        string[] shown = Shown(names, inputs);
        context.Table(["File", "Text", "Confidence"], shown.Select((name, i) => (IReadOnlyList<string>)
            [name, read[i].Text, Percent(read[i].Confidence)]));
        if (output is not null)
        {
            context.Write($"{names.Count:N0} lines' readings written to {output}");
        }

        context.Detail($"{runs} batch{(runs == 1 ? "" : "es")}; up to {batches.Size?.ToString(CultureInfo.InvariantCulture) ?? "all the"} lines at once "
                       + (options.Batch is null ? $"(measured on {device}: the first line's peak memory against the free memory)" : $"(--batch {options.Batch})"));
        JsonObject? document = null;
        if (context.WantsJson)
        {
            document = new JsonObject
            {
                ["model"] = modelPath,
                ["architecture"] = model.Architecture,
                ["task"] = Task(model.Task),
                ["device"] = device.ToString(),
                ["decoder"] = decoder,
                ["images"] = names.Count,
                ["batches"] = runs,
                ["batch"] = batches.Size,
                ["output"] = output,
                ["predictions"] = new JsonArray([.. names.Select((_, i) => (JsonNode)Row(i))]),
            };
        }

        return Ended(context, pictures, names.Count, document);
    }

    // Classification and features: the preprocessed pixels as one batch of at most `count`, the network's outputs image by image.
    private static IEnumerable<(float[] Values, int[] Shape)> Outputs(ImageModel model, IEnumerable<ImageData> images, int count, Device device)
    {
        float[] batch = [];
        int per = 0, channels = 0, given = 0;
        (int Height, int Width) size = default;
        foreach (var image in images)
        {
            float[] pixels = model.Preprocessor.Pixels(image);
            if (given == 0)
            {
                size = model.Preprocessor.OutputSize(image.Height, image.Width);
                (per, channels) = (pixels.Length, pixels.Length / (size.Height * size.Width));
                batch = new float[count * per];
            }

            pixels.CopyTo(batch, given++ * per);
        }

        if (given == 0)
        {
            yield break;                                                       // all of them damaged
        }

        count = given;
        float[] values;
        int[] shape;
        using (var x = Tensor.From(batch.Length == count * per ? batch : batch.AsSpan(0, count * per).ToArray(), [count, channels, size.Height, size.Width], device))
        using (var y = model.Network.Predict(x))
        {
            values = y.ToArray();
            shape = [.. y.Shape[1..]];
        }

        int length = values.Length / count;
        for (int k = 0; k < count; k++)
        {
            yield return (values.AsSpan(k * length, length).ToArray(), shape);
        }
    }

    /// <summary>The probabilities of a network's scores.</summary>
    public static double[] Softmax(ReadOnlySpan<float> values)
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

    // The name of an image's mask or feature file: its own, numbered where an image before it has it.
    private static string FileName(string stem, string extension, HashSet<string> used)
    {
        string name = stem + extension;
        for (int n = 2; !used.Add(name); n++)
        {
            name = $"{stem}-{n}{extension}";
        }

        return name;
    }

    // A mask as a PNG: the grey level is the class.
    private static void Write(SegmentationMask mask, string path)
    {
        if (mask.ClassCount > 256)
        {
            throw Crowded(mask.ClassCount);
        }

        var levels = new float[mask.Width * mask.Height];
        var labels = mask.Labels;
        for (int i = 0; i < levels.Length; i++)
        {
            levels[i] = labels[i] / 255f;
        }

        ImageEncoders.Save(path, new ImageData(levels, 1, mask.Height, mask.Width));
    }

    private static string Label(ImageModel model, int index) => model.Labels is { } labels && index < labels.Count ? labels[index] : index.ToString(CultureInfo.InvariantCulture);

    // The files as the table shows them: each relative to the folder it was found in, shortened from the front (a document's
    // page keeps its number). Which inputs are folders is asked of the disk once, not for every row.
    private static string[] Shown(IEnumerable<string> files, IReadOnlyList<string> inputs)
    {
        string[] folders = [.. inputs.Where(Directory.Exists).Select(Path.GetFullPath)];
        return [.. files.Select(file =>
        {
            string full = folders.Length == 0 ? file : Path.GetFullPath(file);
            string? folder = folders.FirstOrDefault(f => full.StartsWith(f, StringComparison.Ordinal));
            return RowFiles.CellEnd(folder is null ? Path.GetFileName(file) : Path.GetRelativePath(folder, file));
        })];
    }

    private static string Percent(double p) => (p * 100).ToString("0.0", CultureInfo.InvariantCulture) + "%";

    private static string Coordinate(float v) => v.ToString("0.0", CultureInfo.InvariantCulture);

    private static void Print(CommandContext context, ImageModel model, IReadOnlyList<Result> results, int top, IReadOnlyList<string> inputs)
    {
        string input = model.InputShape is { } shape ? $"[{string.Join(", ", shape)}]" : "sized by each image";
        string[] names = Shown(results.Select(r => r.Name), inputs);
        context.Write($"Model     {model.Architecture} · {Task(model.Task)}{(model.Labels is { } l ? $", {l.Count} classes" : "")} · input {input} · {context.Device}");
        switch (model.Task)
        {
            case ImageTask.Classification:
                context.Table(top > 1 ? ["File", "Class", "Probability", "Top"] : ["File", "Class", "Probability"], results.Select((r, i) =>
                {
                    var ranked = r.Ranked!;
                    IReadOnlyList<string> row = [names[i], Label(model, ranked[0].Index), Percent(ranked[0].Probability)];
                    return top > 1 ? [.. row, string.Join(", ", ranked.Take(top).Select(p => $"{Label(model, p.Index)} {Percent(p.Probability)}"))] : row;
                }));
                break;
            case ImageTask.Detection:
                context.Table(["File", "Label", "Score", "X", "Y", "Width", "Height"], results.SelectMany((r, i) => r.Boxes!.Select(d => (IReadOnlyList<string>)
                [
                    names[i], d.Label ?? Label(model, d.Class), d.Score.ToString("0.000", CultureInfo.InvariantCulture),
                    Coordinate(d.Box.X), Coordinate(d.Box.Y), Coordinate(d.Box.Width), Coordinate(d.Box.Height),
                ])));
                int boxes = results.Sum(r => r.Boxes!.Count);
                context.Write($"{boxes:N0} box{(boxes == 1 ? "" : "es")} in {results.Count:N0} image{(results.Count == 1 ? "" : "s")}");
                break;
            case ImageTask.Segmentation:
                context.Table(["File", "Class", "Pixels", "Share"], results.SelectMany((r, i) =>
                {
                    double all = Math.Max(1, r.Width * r.Height);
                    return r.Pixels!.Select((n, c) => (n, c)).Where(p => p.n > 0).Select(p => (IReadOnlyList<string>)
                        [names[i], Label(model, p.c), p.n.ToString(CultureInfo.InvariantCulture), Percent(p.n / all)]);
                }));
                break;
            default:
                context.Table(["File", "Shape", "Size", "Norm"], results.Select((r, i) => (IReadOnlyList<string>)
                [
                    names[i], $"[{string.Join(", ", r.FeatureShape!)}]", r.Features.ToString(CultureInfo.InvariantCulture),
                    r.Norm.ToString("0.####", CultureInfo.InvariantCulture),
                ]));
                break;
        }
    }

    private static IEnumerable<(int Index, double Probability)> Ranked(double[] probabilities) =>
        probabilities.Select((p, i) => (i, p)).OrderByDescending(p => p.p).ThenBy(p => p.i);

    // The columns of the rows -o FILE holds.
    private static IReadOnlyList<string> Columns(ImageModel model, int top) =>
        model.Task == ImageTask.Detection ? ["file", "label", "class", "score", "x", "y", "width", "height"]
        : top > 1 ? ["file", "class", "probability", "top"] : ["file", "class", "probability"];

    // An image's predictions as rows (-o FILE, one per image or per box) or, nested, one object (the JSON document).
    private static IEnumerable<JsonObject> Rows(ImageModel model, Result r, int top, bool nested = false)
    {
        var row = new JsonObject { ["file"] = r.Name };
        switch (model.Task)
        {
            case ImageTask.Classification:
                var ranked = r.Ranked!;
                row["class"] = Label(model, ranked[0].Index);
                row["probability"] = Math.Round(ranked[0].Probability, 6);
                if (top > 1 || nested)
                {
                    row["top"] = new JsonArray([.. ranked.Take(top).Select(p => (JsonNode)new JsonObject { ["class"] = Label(model, p.Index), ["probability"] = Math.Round(p.Probability, 6) })]);
                }

                yield return row;
                break;
            case ImageTask.Detection:
                var boxes = r.Boxes!.Select(d => new JsonObject
                {
                    ["label"] = d.Label ?? Label(model, d.Class), ["class"] = d.Class, ["score"] = Math.Round(d.Score, 6),
                    ["x"] = Math.Round(d.Box.X, 3), ["y"] = Math.Round(d.Box.Y, 3), ["width"] = Math.Round(d.Box.Width, 3), ["height"] = Math.Round(d.Box.Height, 3),
                }).ToList();
                if (nested)
                {
                    row["boxes"] = new JsonArray([.. boxes]);
                    yield return row;
                }
                else
                {
                    foreach (var box in boxes)
                    {
                        var flat = new JsonObject { ["file"] = r.Name };
                        foreach (var (key, value) in box)
                        {
                            flat[key] = value?.DeepClone();
                        }

                        yield return flat;
                    }
                }

                break;
            case ImageTask.Segmentation:
                row["width"] = r.Width;
                row["height"] = r.Height;
                row["classes"] = new JsonArray([.. r.Pixels!.Select((n, c) => (n, c)).Where(p => p.n > 0)
                    .Select(p => (JsonNode)new JsonObject { ["class"] = Label(model, p.c), ["index"] = p.c, ["pixels"] = p.n })]);
                row["mask"] = r.Written;
                yield return row;
                break;
            default:
                row["shape"] = new JsonArray([.. r.FeatureShape!.Select(d => (JsonNode)d)]);
                row["size"] = r.Features;
                row["npy"] = r.Written;
                if (nested && r.Values is not null)
                {
                    row["values"] = new JsonArray([.. r.Values.Select(v => (JsonNode)Math.Round(v, 6))]);
                }

                yield return row;
                break;
        }
    }
}
