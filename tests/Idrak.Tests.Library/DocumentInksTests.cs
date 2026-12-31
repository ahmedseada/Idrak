// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging;

// Colours given in ink shown as light: the library's two ways ("press", as a press lays inks on white paper, and "plain"),
// the choice between them, an app's own, and a PDF page whose colours are ink drawn by the one in use.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] DocumentInksGroup =
    [
        ("documents inks: press and plain are registered; no ink is white exactly, more of an ink is never lighter, full inks and greys are what viewers show (cyan a sky blue, black a very dark grey), 8-bit rows of any length are the same light rounded, nothing written past them", DocumentInksLight),
        ("documents inks: the way in use is a setting: a colour's light follows it, an unknown name says what is registered, an app's own takes a library name's place and falls back when it fails", DocumentInksChosen),
        ("documents inks: a pdf page's ink colours (a fill, a spot colour whose alternate is ink, a shading) and its ink images beside them (raw, of 16 bits, turned over, indexed) are drawn by the way in use, alike", DocumentInksDrawn),
    ];

    // With `name` as the way inks are shown while `run` runs.
    private static void WithInks(string name, Action run)
    {
        string before = DocumentInks.Used;
        DocumentInks.Used = name;
        try
        {
            run();
        }
        finally
        {
            DocumentInks.Used = before;
        }
    }

    private static void DocumentInksLight(Device device)
    {
        CpuOnly(device);
        Check(DocumentInks.Names.SequenceEqual([DocumentInks.Press, DocumentInks.Plain]) && DocumentInks.Origin(DocumentInks.Press) == Overrides.Library, $"registered: {string.Join(", ", DocumentInks.Names)}");
        var failures = new List<string>();
        foreach (string name in DocumentInks.Names)
        {
            var inks = DocumentInks.Get(name);
            var light = new float[3];
            inks.ToLight([0f, 0f, 0f, 0f], light);
            if (!light.SequenceEqual([1f, 1f, 1f]))
            {
                failures.Add($"{name}: no ink is {string.Join(" ", light)}, not white");
            }

            // Each ink alone, from none to full: never lighter, and 0 to 1.
            for (int ink = 0; ink < 4; ink++)
            {
                float[] before = [1f, 1f, 1f];
                for (int step = 1; step <= 1000; step++)
                {
                    var amounts = new float[4];
                    amounts[ink] = step / 1000f;
                    inks.ToLight(amounts, light);
                    if (light.Zip(before).Any(p => p.First > p.Second + 1e-6f || !(p.First >= 0f)))
                    {
                        failures.Add($"{name}: ink {ink} at {step / 1000f}: {string.Join(" ", light)} after {string.Join(" ", before)}");
                        break;
                    }

                    light.CopyTo(before, 0);
                }
            }

            // A row of bytes, longer than one block and with pixels that repeat: the floats' light rounded, each within a level.
            var random = new Random(5);
            var row = new byte[4 * 1000];
            random.NextBytes(row);
            for (int i = 0; i < 1000; i += 3)
            {
                row.AsSpan(4 * i, 4).CopyTo(row.AsSpan(4 * Math.Min(i + 1, 999), 4));
            }

            row.AsSpan(0, 8).Clear();
            var shown = new byte[3 * 1000];
            var exact = new float[3 * 1000];
            inks.ToLight(row, shown);
            inks.ToLight(row.Select(b => b / 255f).ToArray(), exact);
            int far = shown.Zip(exact).Max(p => (int)Math.Abs(p.First - MathF.Round(p.Second * 255f)));
            if (far > (name == DocumentInks.Plain ? 1 : 0))
            {
                failures.Add($"{name}: 8-bit inks up to {far} levels from the same as numbers");
            }

            foreach (var (from, to) in new[] { (5, 6), (8, 5) })
            {
                try
                {
                    inks.ToLight(new float[from], new float[to]);
                    failures.Add($"{name}: {from} values of ink into {to} of light were taken");
                }
                catch (ArgumentException)
                {
                }
            }
        }

        // Full inks, a mid grey and an overprint, as viewers show them, within 10 levels.
        foreach (var (inks, viewers) in new (float[] Inks, int[] Viewers)[]
                 {
                     ([1, 0, 0, 0], [0, 174, 239]), ([0, 1, 0, 0], [237, 2, 140]), ([0, 0, 1, 0], [255, 241, 1]), ([0, 0, 0, 1], [35, 31, 32]),
                     ([0, 1, 1, 0], [238, 29, 35]), ([1, 1, 0, 0], [46, 48, 146]), ([0, 0, 0, 0.5f], [147, 149, 152]), ([0, 0, 0, 0.25f], [199, 200, 202]),
                 })
        {
            var light = new float[3];
            DocumentInks.Get(DocumentInks.Press).ToLight(inks, light);
            if (light.Zip(viewers).Any(p => MathF.Abs(255f * p.First - p.Second) > 10f))
            {
                failures.Add($"press: {string.Join(" ", inks)} is {string.Join(" ", light.Select(v => MathF.Round(255f * v)))}, viewers show {string.Join(" ", viewers)}");
            }
        }

        // Plain is (1 - ink)(1 - black), and in bytes the rule image libraries use.
        var plain = new byte[3];
        DocumentInks.Get(DocumentInks.Plain).ToLight([(byte)51, 0, 255, 100], plain);
        if (!plain.SequenceEqual(new byte[] { 124, 155, 0 }))
        {
            failures.Add($"plain: 51 0 255 100 is {string.Join(" ", plain)}, expected 124 155 0");
        }

        // Rows of any length, some of their colours like the one or the two before them.
        var picks = new Random(3);
        for (int colours = 0; colours < 40; colours++)
        {
            var row = new byte[4 * colours];
            for (int i = 0; i < colours; i++)
            {
                int like = i >= 2 ? picks.Next(4) : 2;
                if (like < 2)
                {
                    row.AsSpan(4 * (i - 1 - like), 4).CopyTo(row.AsSpan(4 * i));
                }
                else
                {
                    picks.NextBytes(row.AsSpan(4 * i, 4));
                }
            }

            foreach (string name in DocumentInks.Names)
            {
                var light = new byte[3 * colours + 11];
                light.AsSpan().Fill(77);
                DocumentInks.Get(name).ToLight(row, light);
                var alone = new byte[3];
                for (int i = 0; i < colours; i++)
                {
                    DocumentInks.Get(name).ToLight(row.AsSpan(4 * i, 4), alone);
                    if (!light.AsSpan(3 * i, 3).SequenceEqual(alone))
                    {
                        failures.Add($"{name}: colour {i} of {colours} is {string.Join(" ", light[(3 * i)..(3 * i + 3)])}, alone {string.Join(" ", alone)}");
                        break;
                    }
                }

                if (light.AsSpan(3 * colours).ContainsAnyExcept((byte)77))
                {
                    failures.Add($"{name}: a row of {colours} colours writes past its light");
                }
            }
        }

        Check(failures.Count == 0, string.Join("; \n", failures));
    }

    // An app's way: each ink's own share of light, or an error for a colour with black in it.
    private sealed class FadedInks(string name) : IDocumentInks
    {
        public string Name => name;

        public string Summary => "half as dark as plain";

        public void ToLight(ReadOnlySpan<float> inks, Span<float> light)
        {
            for (int i = 0; i < inks.Length / 4; i++)
            {
                if (inks[4 * i + 3] > 0f)
                {
                    throw new NotSupportedException("no black here");
                }

                for (int c = 0; c < 3; c++)
                {
                    light[3 * i + c] = 1f - inks[4 * i + c] / 2;
                }
            }
        }
    }

    private static void DocumentInksChosen(Device device)
    {
        CpuOnly(device);
        var cyan = DocumentColour.Cmyk(1f, 0f, 0f, 0f);
        WithInks(DocumentInks.Plain, () => Check(cyan.Light == (0f, 1f, 1f) && cyan.Red == 0f && cyan.Blue == 1f && DocumentColour.Cmyk(0f, 0f, 0f, 1f).Luma == 0f, $"plain cyan is {cyan.Light}"));
        WithInks("PRESS", () => Check(cyan.Light is { Red: 0f, Green: > 0.6f and < 0.75f, Blue: > 0.9f and < 1f }, $"press cyan is {cyan.Light}"));
        WithInks("no such inks", () =>
        {
            Check(DocumentColour.Rgb(0.1f, 0.2f, 0.3f).Light == (0.1f, 0.2f, 0.3f) && DocumentColour.Grey(0.4f).Light == (0.4f, 0.4f, 0.4f), "colours that are not ink ask no way");
            try
            {
                _ = cyan.Light;
                Check(false, "an unknown way was taken");
            }
            catch (NotRegisteredException e)
            {
                Check(e.Message.Contains("no such inks", StringComparison.Ordinal) && e.Message.Contains("press, plain", StringComparison.Ordinal) && e.Message.Contains(DocumentInks.Variable, StringComparison.Ordinal), e.Message);
            }
        });

        DocumentInks.Register(new FadedInks(DocumentInks.Plain));
        try
        {
            WithInks(DocumentInks.Plain, () =>
            {
                Check(cyan.Light == (0.5f, 1f, 1f), $"the app's cyan is {cyan.Light}");
                DocumentInks.SetPolicy(DocumentInks.Plain, SlotPolicy.FallBack);
                Check(DocumentColour.Cmyk(0f, 0f, 0f, 1f).Light == (0f, 0f, 0f), "the app's failed and the library's did not answer");
                var bytes = new byte[3];
                DocumentInks.Current.ToLight([(byte)255, 0, 0, 0], bytes);
                Check(bytes.SequenceEqual(new byte[] { 128, 255, 255 }), $"the app's 8-bit cyan is {string.Join(" ", bytes)}");
            });
        }
        finally
        {
            DocumentInks.SetPolicy(DocumentInks.Plain, SlotPolicy.Throw);
            DocumentInks.Unregister(DocumentInks.Plain);
        }
    }

    private static void DocumentInksDrawn(Device device)
    {
        CpuOnly(device);
        const string Content = "0.2 0.8 0 0.1 k 0 0 20 20 re f /Spot cs 1 scn 20 0 20 20 re f q 40 0 20 20 re W n /Even sh Q "
            + "q 20 0 0 20 60 0 cm /Raw Do Q q 20 0 0 20 80 0 cm /Deep Do Q q 20 0 0 20 100 0 cm /Turned Do Q q 20 0 0 20 120 0 cm /Listed Do Q";
        static string Image(string space, int bits, string more, byte[] one) =>
            PdfHandMadeStream($"/Type /XObject /Subtype /Image /Width 3 /Height 3 /ColorSpace {space} /BitsPerComponent {bits} {more}", [.. Enumerable.Repeat(one, 9).SelectMany(b => b)]);
        byte[] file = PdfHandMadeFile([
            "<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 140 20] /Contents 4 0 R /Resources << /ColorSpace << /Spot [/Separation /Plum /DeviceCMYK << /FunctionType 2 /Domain [0 1] /N 1 /C0 [0 0 0 0] /C1 [0.2 0.8 0 0.1] >>] >> "
            + "/Shading << /Even << /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [40 0 60 0] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [0.2 0.8 0 0.1] /C1 [0.2 0.8 0 0.1] >> >> >> /XObject << /Raw 5 0 R /Deep 6 0 R /Turned 7 0 R /Listed 8 0 R >> >> >>",
            $"<< /Length {Content.Length} >>\nstream\n{Content}\nendstream",
            Image("/DeviceCMYK", 8, "", [51, 204, 0, 26]), Image("/DeviceCMYK", 16, "", [51, 51, 204, 204, 0, 0, 25, 154]), Image("/DeviceCMYK", 8, "/Decode [1 0 1 0 1 0 1 0]", [204, 51, 255, 229]), Image("[/Indexed /DeviceCMYK 1 <0000000033CC001A>]", 8, "", [1]),
        ]);
        foreach (string name in DocumentInks.Names)
        {
            WithInks(name, () =>
            {
                using var document = DocumentFormats.Open(file.AsMemory(), "inks.pdf");
                var drawing = DocumentPageDrawers.Draw(document.ReadPage(0, DocumentParts.All), new DocumentDrawOptions { PixelsPerPoint = 1f });
                byte[] pixels = PdfInterleaved(drawing.Image);
                var expected = new float[3];
                DocumentInks.Get(name).ToLight([0.2f, 0.8f, 0f, 0.1f], expected);
                foreach (var (what, x) in new[] { ("the fill", 10), ("the spot colour", 30), ("the shading", 50), ("a raw image", 70), ("an image of 16 bits", 90), ("an image turned over", 110), ("an indexed image", 130) })
                {
                    var at = pixels.AsSpan(3 * (10 * 140 + x), 3);
                    Check(Math.Abs(at[0] - 255f * expected[0]) <= 1f && Math.Abs(at[1] - 255f * expected[1]) <= 1f && Math.Abs(at[2] - 255f * expected[2]) <= 1f,
                        $"{name}: {what} is {at[0]} {at[1]} {at[2]}, expected {string.Join(" ", expected.Select(v => MathF.Round(255f * v)))}; issues {string.Join("; ", drawing.Issues.Select(i => i.Detail))}");
                }
            });
        }
    }
}
