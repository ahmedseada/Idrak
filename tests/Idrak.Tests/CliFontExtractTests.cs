// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;

// Idrak data font-extract on a PDF made here (an embedded subset with no character map, a standard font that is not
// embedded): the list, the fonts written, the licence bits respected.
internal abstract partial class DesktopTests
{
    internal static readonly (string Name, Action<Device> Run)[] CliFontExtractGroup =
    [
        ("cli: data font-extract: the list of a PDF's fonts (name, kind, embedded or not, characters), the embedded one written as a font file that reads back with the document's characters; a font whose licence bits keep it in the document is listed and not written unless --with-rights; --json; the Arabic text; usage errors", CliFontExtract),
    ];

    private static void CliFontExtract(Device device)
    {
        _ = device;
        string folder = Path.Combine(RedactFolder(), "font-extract");
        if (Directory.Exists(folder))
        {
            Directory.Delete(folder, recursive: true);
        }

        Directory.CreateDirectory(folder);
        string free = Path.Combine(folder, "letter.pdf"), kept = Path.Combine(folder, "newsletter.pdf"), fonts = Path.Combine(folder, "fonts");
        File.WriteAllBytes(free, FontListedPdf(rights: 0));
        File.WriteAllBytes(kept, FontListedPdf(rights: 2));

        var (code, output, error) = RedactCli("data", "font-extract", free);
        Check(code == 0 && output.Contains("Sample-Regular", StringComparison.Ordinal) && output.Contains("Helvetica-Bold", StringComparison.Ordinal) && output.Contains("not embedded", StringComparison.Ordinal)
              && output.Contains("9 characters", StringComparison.Ordinal) && output.Contains("-o FOLDER", StringComparison.Ordinal) && !Directory.Exists(fonts), $"the list: exit {code}: {error}{output}");

        (code, output, error) = RedactCli("data", "font-extract", free, "-o", fonts);
        string written = Path.Combine(fonts, "Sample-Regular.ttf");
        Check(code == 0 && File.Exists(written) && Directory.GetFiles(fonts).Length == 1, $"written: exit {code}: {error}{output}");
        var face = FontFormats.Read(written).Single();
        Check("Report206".All(c => face.Glyph(c) > 0 && !face.Outline(face.Glyph(c)).IsEmpty), $"{face.Family} reads back with the document's characters");

        (code, output, error) = RedactCli("data", "font-extract", kept, "-o", Path.Combine(folder, "kept"));
        Check(code == 0 && Directory.GetFiles(Path.Combine(folder, "kept")).Length == 0 && output.Contains("fsType 2", StringComparison.Ordinal) && output.Contains("--with-rights", StringComparison.Ordinal),
            $"a font its licence keeps in the document: exit {code}: {error}{output}");
        (code, output, error) = RedactCli("data", "font-extract", kept, "-o", Path.Combine(folder, "kept"), "--with-rights", "--json");
        var json = JsonNode.Parse(output)!;
        Check(code == 0 && File.Exists(Path.Combine(folder, "kept", "Sample-Regular.ttf")) && json["fonts"]!.AsArray().Count == 2 && (int)json["fonts"]![0]!["fsType"]! == 2 && (int)json["fonts"]![0]!["characters"]! == 9
              && !(bool)json["fonts"]![1]!["embedded"]!, $"with the right to it, as JSON: exit {code}: {error}{output}");

        (code, output, _) = RedactCli("data", "font-extract", free, "--lang", "ar");
        Check(code == 0 && output.Contains("غير مضمن", StringComparison.Ordinal) && output.Contains("Sample-Regular", StringComparison.Ordinal), $"in Arabic: {output}");
        foreach (var (args, says) in new (string[], string)[] { ([], "Give the PDF"), ([Path.Combine(folder, "none.pdf")], "is not there"), ([free, "--font-format", "none-such"], "truetype"), ([written], "Sample-Regular.ttf") })
        {
            (code, output, error) = RedactCli(["data", "font-extract", .. args]);
            Check(code != 0 && (error + output).Contains(says, StringComparison.Ordinal), $"font-extract {string.Join(" ", args)}: exit {code}: {error}{output}");
        }
    }
}
