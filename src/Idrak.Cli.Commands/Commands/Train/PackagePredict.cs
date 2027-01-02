// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Data;
using Idrak.Datasets.Abstractions;
using Idrak.Inference;
using Idrak.Layers;

namespace Idrak.Cli.Commands.Train;

/// <summary>
/// <c>idrak predict</c> on a model package whose network gives a class or numbers: rows by feature name, or images. Every row
/// is checked before the first is predicted; then a batch is read, predicted, written and let go at a time, in the rows' order.
/// </summary>
internal sealed class PackagePredict(CommandContext context, string modelPath, ModelPackageReader package, JsonObject? meta, PredictOptions options)
{
    // How many rows the table shows without -v.
    private const int Shown = 20;

    private readonly NetworkBuilder _builder = package.Network();

    /// <summary>Predicts <paramref name="input"/>: a data file, or an image, a folder of them or a document.</summary>
    public int Run(string input)
    {
        if (options.Output is { } output)
        {
            CommandOutputs.Check(RowFiles.Output("--out", output));
        }

        if ((string?)meta?["input"] == "images" || DocumentInputs.IsDocument(input) || Directory.Exists(input) || ImageFiles.IsDecoded(input))
        {
            if (_builder.InputKind != InputKind.Image)
            {
                throw new UsageException($"{modelPath} takes {_builder.InputKind.ToString().ToLowerInvariant()} input, not images; give a CSV or JSON Lines file.");
            }

            var pictures = PictureFiles.Open(context, [input], options.SkipDamaged);
            int[] shape = [.. _builder.InputShape];
            return Predict(input, pictures.Items().Select(p => (Picture: p, Image: pictures.Decode(p))).Where(p => p.Image is not null)
                .Select(p => (new JsonObject { ["file"] = p.Picture.Name }, p.Image!.Resize(shape[0], shape[1], shape[2]))), ["file"], scaled: false, pictures);
        }

        if (options.SkipDamaged)
        {
            throw new UsageException($"--skip-damaged leaves out images that cannot be read; {input} holds rows.");
        }

        var rows = RowFiles.Read(input);
        var names = meta?["features"] is JsonArray f ? f.Select(n => (string)n!).ToList() : null;
        int size = _builder.InputShape.Aggregate(1, (a, b) => a * b);
        IEnumerable<(JsonObject Row, float[] Features)> Read() => rows.Select((row, r) => (row, Features(input, row, r, names, size)));
        var columns = RowFiles.Columns(Read().Select(r => r.Row.Select(p => p.Key).Concat(Added())));      // read once through: a row that does not fit is found now
        return Predict(input, Read(), columns, scaled: true);
    }

    // A row's features by name (or its first columns), as many as the model takes.
    private static float[] Features(string input, JsonObject row, int index, List<string>? names, int size)
    {
        var values = names is not null
            ? names.Select(n => RowFiles.Number(row[n] ?? row.FirstOrDefault(p => p.Key.Equals(n, StringComparison.OrdinalIgnoreCase)).Value)
                ?? throw new InvalidDataException($"Row {index + 1} of {input} has no number in '{n}' (the model reads {string.Join(", ", names)}).")).ToList()
            : row.Select(p => RowFiles.Number(p.Value) ?? 0).Take(size).ToList();
        return values.Count == size ? [.. values.Select(v => (float)v)]
            : throw new InvalidDataException($"Row {index + 1} of {input} has {values.Count} values; the model takes {size}.");
    }

    // A package saved by Predictor.Save has no training entry; its predictor entry names the classes (and its
    // softmax setting matches what the classification output below applies).
    private JsonObject? Predictor { get; } = meta is null && package.Contains(PackageEntryKind.Json, "predictor") ? package.Json("predictor") as JsonObject : null;

    private string Task => (string?)meta?["task"] ?? (Predictor?["classes"] is JsonArray ? "classification" : "regression");

    private int Outputs => _builder.CurrentShape.Aggregate(1, (a, b) => a * b);

    // The columns a prediction adds to its row.
    private IEnumerable<string> Added()
    {
        if (Task == "classification")
        {
            return options.Top > 1 ? ["prediction", "probability", "top"] : ["prediction", "probability"];
        }

        var targets = meta?["targets"] is JsonArray t ? t.Select(n => (string)n!).ToList() : ["prediction"];
        return Enumerable.Range(0, Outputs).Select(k => Outputs == 1 ? "prediction" : $"{(k < targets.Count ? targets[k] : $"output{k}")}_predicted");
    }

    private int Predict(string input, IEnumerable<(JsonObject Row, float[] Features)> rows, IReadOnlyList<string> columns, bool scaled, PictureFiles? pictures = null)
    {
        var classes = (meta?["classes"] ?? Predictor?["classes"]) is JsonArray c ? c.Select(n => (string)n!).ToList() : null;
        string[] added = [.. Added()];
        string task = Task;
        int top = options.Top ?? 1, outputs = Outputs;
        int[] shape = [.. _builder.InputShape];
        int size = shape.Aggregate(1, (a, b) => a * b);
        bool all = context.WantsJson || context.Verbose;                       // else the rows the table shows are all that is kept
        var kept = new List<JsonObject>();
        long count = 0;
        using var writer = options.Output is { } output ? new RowFiles.RowWriter(output, RowFiles.Columns([columns, added])) : null;
        var (reading, writing) = (scaled ? Scaler("features") : null, task == "regression" ? Scaler("targets") : null);
        using var model = package.BuildNetwork(device: context.Device);
        foreach (var batch in rows.Chunk((int?)Predictor?["batchSize"] ?? 512))
        {
            context.Cancellation.ThrowIfCancellationRequested();
            var features = new float[batch.Length * size];
            for (int r = 0; r < batch.Length; r++)
            {
                batch[r].Features.CopyTo(features, r * size);
            }

            reading?.Transform(features, size);
            float[] values;
            using (var x = Tensor.From(features, [batch.Length, .. shape], context.Device))
            using (var y = model.Predict(x))
            {
                values = y.ToArray();
            }

            writing?.InverseTransform(values, outputs);
            for (int r = 0; r < batch.Length; r++)
            {
                var row = (JsonObject)batch[r].Row.DeepClone();
                Add(row, values.AsSpan(r * outputs, outputs), task, classes, added, top);
                writer?.Write(row);
                if (all || kept.Count < Shown)
                {
                    kept.Add(row);
                }

                count++;
            }

            writer?.Flush();
        }

        if (count == 0)
        {
            context.Write($"{input} has no rows.");
            var none = new JsonObject { ["model"] = modelPath, ["rows"] = 0, ["predictions"] = new JsonArray() };
            int empty = pictures?.Named(0, none) ?? ExitCodes.Ok;
            context.WriteJson(none);
            return empty;
        }

        if (writer is not null)
        {
            writer.Finish();
            context.Write($"{count:N0} predictions written to {options.Output}");
        }
        else
        {
            Print(input, kept, count);
        }

        var document = !context.WantsJson ? null : new JsonObject
        {
            ["model"] = modelPath,
            ["task"] = task,
            ["rows"] = count,
            ["output"] = options.Output,
            ["predictions"] = new JsonArray([.. kept.Select(r => (JsonNode)r)]),
        };
        int code = pictures?.Named(count, document) ?? ExitCodes.Ok;
        if (document is not null)
        {
            context.WriteJson(document);
        }

        return code;
    }

    private IScaler? Scaler(string name) =>
        package.Contains(PackageEntryKind.StandardScaler, name) || package.Contains(PackageEntryKind.MinMaxScaler, name) ? package.Scaler(name) : null;

    // A prediction added to its row.
    private static void Add(JsonObject row, ReadOnlySpan<float> values, string task, List<string>? classes, string[] added, int top)
    {
        if (task != "classification")
        {
            for (int k = 0; k < values.Length; k++)
            {
                row[added[k]] = Math.Round(values[k], 6);
            }

            return;
        }

        var probabilities = values.Length == 1 ? [1 - Sigmoid(values[0]), Sigmoid(values[0])] : ImagePredict.Softmax(values);
        var ranked = probabilities.Select((p, i) => (p, i)).OrderByDescending(p => p.p).ToList();
        string Label(int i) => classes is not null && i < classes.Count ? classes[i] : i.ToString(CultureInfo.InvariantCulture);
        row["prediction"] = Label(ranked[0].i);
        row["probability"] = Math.Round(ranked[0].p, 6);
        if (top > 1)
        {
            row["top"] = new JsonArray([.. ranked.Take(top).Select(p => (JsonNode)new JsonObject { ["class"] = Label(p.i), ["probability"] = Math.Round(p.p, 6) })]);
        }
    }

    private void Print(string input, List<JsonObject> rows, long count)
    {
        var columns = rows[0].Select(p => p.Key).Where(k => k != "top").ToList();
        // Image files relative to the input folder, shortened from the front, so the table shows which file is which.
        string Cell(JsonObject r, string k) => k == "file" && (string?)r[k] is { } file
            ? RowFiles.CellEnd(Directory.Exists(input) ? Path.GetRelativePath(input, file) : Path.GetFileName(file))
            : RowFiles.Cell(r[k], 16);
        context.Table(columns, rows.Take(context.Verbose ? int.MaxValue : Shown).Select(r => (IReadOnlyList<string>)[.. columns.Select(k => Cell(r, k))]));
        if (count > Shown && !context.Verbose)
        {
            context.Write($"({count - Shown} more rows; -o FILE writes them all, -v shows them)");
        }
    }

    private static double Sigmoid(float x) => 1 / (1 + Math.Exp(-x));
}
