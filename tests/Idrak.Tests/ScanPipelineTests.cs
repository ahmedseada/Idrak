// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;
using Idrak.Imaging;
using Idrak.Text;

// The scan degradations and paper effects named by pipelines outside a scan profile: one resolver for both
// (LibraryImageTransforms.Named), as the transforms' one registry was before the wipe.
internal abstract partial class DesktopTests
{
    private static readonly (string Name, Action<Device> Run)[] ScanPipelineGroup =
    [
        ("scans: a pipeline outside a scan profile names the degradations and paper effects as it names the library's Pillow operations: a chat request's image transforms (text and JSON) and a tuning preparation's (parsed, saved and read back), each giving the pixels the scan profiles' lookup gives", ScanPipelinesOutsideProfiles),
    ];

    private static void ScanPipelinesOutsideProfiles(Device device)
    {
        _ = device;
        const string Text = "rotate=1.5,noise=4,seed=3,stain=2,seed=5,wrinkle=0.3,seed=7,jpeg=80";
        var page = Bytes8(3, 120, 160, (c, y, x) => (x / 8 + y / 8) % 2 == 0 ? (byte)(20 + c) : (byte)235);
        var expected = Planes(ImageTransformPipeline.Parse(Text, LibraryScans.Lookup()).Apply(page));
        bool Same(ImageTransformPipeline? pipeline) => pipeline is not null && Planes(pipeline.Apply(page)).Zip(expected).All(p => p.First.SequenceEqual(p.Second));

        // A chat request's transforms ("image_transforms": a pipeline's text, or the same steps as JSON), parsed as the
        // server parses them (Idrak.AspNetCore's ImageRequests.WithImageTransforms: LibraryImageTransforms.Parse and
        // FromJson) into the request's ImageTransforms.
        var request = new ChatRequest([new ChatMessage("user", "What is in this image?")]);
        var fromText = (request with { ImageTransforms = LibraryImageTransforms.Parse(Text) }).ImageTransforms;
        Check(fromText?.Steps.Select(s => s.Name).SequenceEqual(["rotate", "noise", "stain", "wrinkle", "jpeg"]) == true, $"a chat request names the degradations: {fromText}");
        Check(Same(fromText), $"the chat request's pipeline gives the scan lookup's pixels: {fromText}");
        var json = JsonNode.Parse("""[{"name": "rotate", "value": 1.5}, {"name": "noise", "value": 4, "seed": 3}, "stain=2,seed=5", {"name": "wrinkle", "value": 0.3, "seed": 7}, "jpeg=80"]""");
        var fromJson = (request with { ImageTransforms = LibraryImageTransforms.FromJson(json) }).ImageTransforms;
        Check(Same(fromJson), $"the same steps as JSON, the same pixels: {fromJson}");
        try
        {
            _ = LibraryImageTransforms.Parse("rotate=1,warpdrive=2");
            Check(false, "an unknown name is refused");
        }
        catch (ArgumentException e)
        {
            Check(e.Message.Contains("warpdrive", StringComparison.Ordinal) && e.Message.Contains("rotate", StringComparison.Ordinal) && e.Message.Contains("wrinkle", StringComparison.Ordinal),
                $"an unknown name refused, naming the degradations and effects there are: {e.Message}");
        }

        // A tuning preparation: parsed from the command line's text, saved and read back.
        var images = TuningImages.Parse(Text);
        Check(images.Transforms.Steps.Select(s => s.Name).SequenceEqual(["rotate", "noise", "stain", "wrinkle", "jpeg"]), $"a tuning preparation names the degradations: {images.Transforms}");
        Check(Same(images.Transforms), "the tuning preparation's pipeline gives the scan lookup's pixels");
        var read = TuningImages.FromJson(images.ToJson());
        Check(read.Equals(images) && Same(read.Transforms), $"saved and read back: {read.Transforms}");
    }
}
