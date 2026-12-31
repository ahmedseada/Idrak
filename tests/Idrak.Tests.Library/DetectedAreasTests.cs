// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Testing;
using Idrak.Models;
using Idrak.Imaging;
using Idrak.Vision;
using Idrak.Vision.Abstractions;

// The areas a detector the user gives names on a page (the measure "areas" of Idrak.Vision), with a family of the test whose
// network says the same boxes of every image.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DetectedAreasGroup =
    [
        ("areas measured: a detector's areas on images, scans and drawn pages: names, scores, places and sizes; score, overlap and most filter them; without a detector every page is unknown and none is drawn", DetectedAreasMeasured),
        ("areas measured: a model that is not there, is no detector or of a family nobody registered is refused before a page is measured; the suite passes", DetectedAreasRefused),
    ];

    private const string AreaFamilyName = "IdrakTestAreaDetector";

    // A family whose network answers every image with the same three boxes of its 32 x 32 input.
    private sealed class AreaFamily(ImageTask task) : IImageModelFamily
    {
        public string Name => AreaFamilyName;

        public ImageModel Read(ImageCheckpoint checkpoint) => new()
        {
            Architecture = checkpoint.Architecture, Task = task, Labels = ["title", "table"], Preprocessor = new ImagePreprocessor { Height = 32, Width = 32, Normalize = false },
            // x0, y0, x1, y1, then a score for each class: a table, a title, and a doubtful second table over the first.
            Network = new ConstantOutputs([0, 16, 32, 32, 0, 0.9f, 8, 2, 24, 6, 0.75f, 0, 0, 17, 32, 32, 0, 0.4f], [3, 6]),
            Decoder = DetectionDecoders.BoxesScores,
        };
    }

    private static string AreaModel()
    {
        string folder = TempFolder("areas");
        File.WriteAllText(Path.Combine(folder, "config.json"), $$"""{"architectures": ["{{AreaFamilyName}}"]}""");
        SafeTensorsWriter.Write(Path.Combine(folder, "model.safetensors"), SmallClassifier(Device.Cpu).Tensors, SafeTensorType.F32);   // read by nobody
        return folder;
    }

    private static void DetectedAreasMeasured(Device device)
    {
        CpuOnly(device);
        string folder = AreaModel();
        ImageModelFamilies.Register(new AreaFamily(ImageTask.Detection));
        try
        {
            var image = PageMeasurer.Page(new ImageData([.. Enumerable.Repeat(1f, 3 * 200 * 100)], 3, 200, 100));
            var given = new Dictionary<string, string> { ["model"] = folder, ["device"] = "cpu" };
            var rows = PageMeasurer.Measure(image, "areas", given);
            Check(rows.Count == 2 && rows.Value(0, "area").Word == "table" && Math.Abs(rows.Value(0, "score").Number - 0.9) < 1e-3 && rows.Value(0, "y").Number == 0.5 && rows.Value(0, "width").Number == 1 && rows.Value(0, "height").Number == 0.5,
                $"the areas of an image: {rows}");
            Check(rows.Value(1, "area").Word == "title" && rows.Value(1, "x").Number == 0.25 && Math.Abs(rows.Value(1, "y").Number - 0.0625) < 1e-3, $"the title: {rows}");
            Check(PageMeasurer.Measure(image, "areas", new Dictionary<string, string>(given) { ["score"] = "0.8" }).Count == 1 && PageMeasurer.Measure(image, "areas", new Dictionary<string, string>(given) { ["overlap"] = "1" }).Count == 3
                  && PageMeasurer.Measure(image, "areas", new Dictionary<string, string>(given) { ["most"] = "1" }).Count == 1, "the score, the overlap and the most areas filter them");

            using var stream = new MemoryStream();
            using (var builder = DocumentWriters.Create(stream, "pdf", new DocumentWriteOptions()))
            {
                builder.AddPage(300, 400).Path(DocumentPath.Rectangle(new DocumentBox(10, 10, 100, 50)));
                builder.Finish();
            }

            using var document = DocumentFormats.Open(stream.ToArray(), "drawn");
            Check(PageMeasurer.Measure(PageMeasurer.Page(document, 0), "areas", given).Count == 2, "a page drawn by software is drawn for the detector");

            bool drawn = false;
            var none = PageMeasurer.Measure(new MeasuredPage(MeasuredPageSource.Image, null, () => throw new InvalidOperationException($"drawn {drawn = true}")), "areas");
            Check(none.Why == "no detector was given" && !drawn, $"without a detector: {none}");

            // A run that names no measure has it only with a detector (or settings of its own); asked for by name it always runs.
            string file = Path.Combine(folder, "page.pdf");
            File.WriteAllBytes(file, stream.ToArray());
            PageStatistics Run(string[] measures, Dictionary<string, string>? settings) => PageMeasurer.Measure([file], new PageMeasurerOptions
            {
                Measures = measures, Settings = settings is null ? new Dictionary<string, IReadOnlyDictionary<string, string>>() : new Dictionary<string, IReadOnlyDictionary<string, string>> { ["areas"] = settings },
            }).Statistics;
            var plain = Run([], null);
            Check(plain.Measure("areas") is null && plain.Measure("page") is not null && plain.Measure("shapes") is not null, $"no measure named and no detector: {string.Join(", ", plain.Measures.Select(m => m.Name))}");
            Check(Run([], given).Measure("areas") is { Unknown.Count: 0, Weight: 2 }, "no measure named, with a detector: it runs");
            Check(Run(["areas"], null).Measure("areas") is { Unknown: [{ Word: "no detector was given" }] }, "asked for by name without a detector: it runs and says unknown");
            Check(Run([], new Dictionary<string, string> { ["score"] = "0.5" }).Measure("areas") is { Unknown.Count: 1 }, "given a setting and no detector: it runs and says what is missing");
        }
        finally
        {
            ImageModelFamilies.Unregister(AreaFamilyName);
            Directory.Delete(folder, true);
        }
    }

    private static void DetectedAreasRefused(Device device)
    {
        CpuOnly(device);
        var areas = PageMeasures.Get("areas");
        Check(PageMeasures.Origin("areas") == Overrides.Library && areas.Reads.HasFlag(PageMeasureReads.Pixels), "the library's own");
        ThrowsNaming<ArgumentException>(() => areas.Read(new Dictionary<string, string> { ["model"] = "no-such-model" }), "a model that is not there", "no-such-model", "model");
        ThrowsNaming<ArgumentException>(() => areas.Read(new Dictionary<string, string> { ["score"] = "3" }), "a score out of its range", "score");
        string folder = AreaModel();
        try
        {
            ThrowsNaming<NotSupportedException>(() => areas.Read(new Dictionary<string, string> { ["model"] = folder }), "a family nobody registered", AreaFamilyName, "ImageModelFamilies");
            ImageModelFamilies.Register(new AreaFamily(ImageTask.Features));
            ThrowsNaming<ArgumentException>(() => areas.Read(new Dictionary<string, string> { ["model"] = folder, ["device"] = "cpu" }), "a model that is no detector", "areas", "model");
            ImageModelFamilies.Unregister(AreaFamilyName);
            ImageModelFamilies.Register(new AreaFamily(ImageTask.Detection));
            Conformance.CheckPageMeasure(areas, [("an image", () => PageMeasurer.Page(new ImageData([.. Enumerable.Repeat(0.5f, 60 * 80)], 1, 80, 60)))], settings: new Dictionary<string, string> { ["model"] = folder, ["device"] = "cpu" }).ThrowIfFailed();
        }
        finally
        {
            ImageModelFamilies.Unregister(AreaFamilyName);
            Directory.Delete(folder, true);
        }
    }
}
