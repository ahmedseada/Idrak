// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Text;

// Colour profiles: small ones made here from formulas, their colours against what Little CMS 2.19 makes of the same bytes;
// damaged ones; and a PDF page whose fills, shading, spot colour and images are given through them.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ColourProfilesGroup =
    [
        ("documents colour profiles: curves and matrix, grey, and tables (mft1, mft2 and mAB, over Lab and XYZ, ink and light): the colours Little CMS shows, in bytes and in numbers, a colour repeated or not; an sRGB profile's colours are light already", ColourProfileColours),
        ("documents colour profiles: a profile cut short, changed or not one at all is refused with a reason, never read past its end; one of a kind not read is refused as such", ColourProfileDamage),
        ("documents colour profiles: the readers are registered (icc, none), a document's reader is a setting, an unknown name fails naming it, an app's own takes a library name's place and falls back", ColourProfileReaders),
        ("documents colour profiles: a pdf page's fills, shading, spot colour and images (raw, 16 bits, inverted, indexed, blended with a /Matte, ink, grey) are shown through their space's profile, alike", ColourProfilePage),
        ("documents colour profiles: a profile that cannot be used is counted once by what has it, and its colours read as the /Alternate or by their number; with profiles off nothing is counted; a soft mask's levels take none", ColourProfileUnread),
        ("documents colour profiles: a JPEG 2000 image that leaves its colours to its data is shown through the profile in it, and by the page's space when that names one", ColourProfileInImage),
    ];

    // ---- profiles made here ------------------------------------------------------------------------------------------

    private static byte[] IccFixed(params double[] values)
    {
        var bytes = new byte[4 * values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteInt32BigEndian(bytes.AsSpan(4 * i), (int)Math.Round(values[i] * 65536));
        }

        return bytes;
    }

    private static byte[] IccWords(IEnumerable<int> values) => [.. values.SelectMany(v => new[] { (byte)(v >> 8), (byte)v })];

    private static byte[] IccLong(long value) => [(byte)(value >> 24), (byte)(value >> 16), (byte)(value >> 8), (byte)value];

    private static byte[] IccPadded(byte[] data) => [.. data, .. new byte[-data.Length & 3]];

    private static byte[] IccCurve(params int[] values) => [.. "curv\0\0\0\0"u8, .. IccLong(values.Length), .. IccWords(values)];

    private static byte[] IccFormula(int type, params double[] values) => [.. "para\0\0\0\0"u8, 0, (byte)type, 0, 0, .. IccFixed(values)];

    private static byte[] IccColour(double x, double y, double z) => [.. "XYZ \0\0\0\0"u8, .. IccFixed(x, y, z)];

    private static byte[] IccFile(int version, string kind, string space, string connection, params (string Name, byte[] Data)[] tags)
    {
        List<byte> table = [], body = [];
        int from = 132 + 12 * tags.Length;
        foreach (var (name, data) in tags)
        {
            byte[] padded = IccPadded(data);
            table.AddRange([.. Encoding.ASCII.GetBytes(name), .. IccLong(from + body.Count), .. IccLong(padded.Length)]);
            body.AddRange(padded);
        }

        byte[] header = [.. IccLong(from + body.Count), 0, 0, 0, 0, (byte)version, 0, 0, 0, .. Encoding.ASCII.GetBytes(kind + space + connection), .. new byte[12], .. "acsp"u8, .. new byte[28], .. IccFixed(0.9642, 1, 0.8249)];
        return [.. header, .. new byte[128 - header.Length], .. IccLong(tags.Length), .. table, .. body];
    }

    // A lattice's values, the last component varying fastest.
    private static byte[] IccLattice(int[] size, int bytes, Func<int[], int[]> colour)
    {
        var data = new List<byte>();
        var at = new int[size.Length];
        for (int i = 0; i < size.Aggregate(1, (a, b) => a * b); i++)
        {
            for (int c = size.Length - 1, left = i; c >= 0; c--)
            {
                (left, at[c]) = Math.DivRem(left, size[c]);
            }

            data.AddRange(bytes == 1 ? colour(at).Select(v => (byte)v) : IccWords(colour(at)));
        }

        return [.. data];
    }

    private static byte[] IccTable(int bytes, int components, int grid, Func<int[], int[]> colour, int[] first, int[] last)
    {
        byte[] Pack(int[] values) => bytes == 1 ? [.. values.Select(v => (byte)v)] : IccWords(values);
        return
        [
            .. bytes == 1 ? "mft1"u8 : "mft2"u8, 0, 0, 0, 0, (byte)components, 3, (byte)grid, 0, .. IccFixed(1, 0, 0, 0, 1, 0, 0, 0, 1),
            .. bytes == 1 ? [] : IccWords([first.Length, last.Length]),
            .. Enumerable.Repeat(Pack(first), components).SelectMany(b => b), .. IccLattice([.. Enumerable.Repeat(grid, components)], bytes, colour), .. Enumerable.Repeat(Pack(last), 3).SelectMany(b => b),
        ];
    }

    private static byte[] IccStages(byte[][] last, double[] matrix, byte[][] middle, int[] size, Func<int[], int[]> colour, byte[][] first)
    {
        byte[][] parts =
        [
            [.. last.SelectMany(IccPadded)], IccFixed(matrix), [.. middle.SelectMany(IccPadded)],
            IccPadded([.. size.Select(s => (byte)s), .. new byte[16 - size.Length], 2, 0, 0, 0, .. IccLattice(size, 2, colour)]), [.. first.SelectMany(IccPadded)],
        ];
        var offsets = new List<byte>();
        int at = 32;
        foreach (byte[] part in parts)
        {
            offsets.AddRange(IccLong(at));
            at += part.Length;
        }

        return [.. "mAB \0\0\0\0"u8, (byte)size.Length, 3, 0, 0, .. offsets, .. parts.SelectMany(p => p)];
    }

    // An RGB profile of its own colours: another matrix, a curve of each kind.
    private static byte[] IccOtherLight() => IccFile(2, "mntr", "RGB ", "XYZ ", ("rXYZ", IccColour(0.6, 0.3, 0.02)), ("gXYZ", IccColour(0.2, 0.65, 0.07)), ("bXYZ", IccColour(0.1642, 0.05, 0.7349)),
        ("rTRC", IccCurve(461)), ("gTRC", IccFormula(3, 2.4, 0.947867, 0.052133, 0.077399, 0.04045)), ("bTRC", IccCurve(0, 5000, 18000, 38000, 65535)));

    private static byte[] IccGrey() => IccFile(2, "mntr", "GRAY", "XYZ ", ("kTRC", IccCurve(563)));

    private static byte[] IccInk() => IccFile(2, "prtr", "CMYK", "Lab ", ("A2B0", IccTable(2, 4, 3,
        p => [65280 - 6000 * p[0] - 8000 * p[1] - 2000 * p[2] - 15000 * p[3], 32768 + 5000 * (p[1] - p[0]), 32768 + 3000 * (2 * p[2] - p[0] - p[1])], [0, 40000, 65535], [0, 65535])));

    private static byte[] IccSrgb()
    {
        byte[] curve = IccFormula(3, 2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045);
        return IccFile(2, "mntr", "RGB ", "XYZ ", ("rXYZ", IccColour(0.43607, 0.22249, 0.01392)), ("gXYZ", IccColour(0.38515, 0.71687, 0.09708)), ("bXYZ", IccColour(0.14307, 0.06061, 0.7141)),
            ("rTRC", curve), ("gTRC", curve), ("bTRC", curve));
    }

    private static readonly byte[][] IccLights = [[0, 0, 0], [255, 255, 255], [128, 128, 128], [255, 0, 0], [0, 255, 0], [0, 0, 255], [20, 60, 200], [200, 180, 40], [90, 10, 120]];
    private static readonly byte[][] IccInks = [[0, 0, 0, 0], [255, 255, 255, 255], [255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0], [0, 0, 0, 255], [60, 120, 30, 10], [200, 40, 180, 90], [10, 20, 30, 140]];
    private static readonly byte[][] IccGreys = [[0], [20], [64], [128], [200], [255]];

    // Each profile, colours of it, and the light Little CMS 2.19 gives them (perceptual, 8 bits).
    private static (string Name, byte[] Profile, byte[][] Colours, int[][] Shown)[] IccMade() =>
    [
        ("curves and matrix", IccOtherLight(), IccLights, [[0, 0, 0], [255, 255, 255], [154, 127, 144], [255, 0, 9], [0, 255, 0], [76, 0, 255], [56, 40, 212], [216, 183, 52], [132, 0, 139]]),
        ("grey", IccGrey(), IccGreys, [.. new[] { 0, 12, 62, 129, 201, 255 }.Select(v => new[] { v, v, v })]),
        ("a grey whose darkest is not black", IccFile(2, "prtr", "GRAY", "XYZ ", ("kTRC", IccCurve(3000, 9000, 30000, 65535))), IccGreys, [.. new[] { 0, 41, 76, 141, 208, 255 }.Select(v => new[] { v, v, v })]),
        ("ink, a table of 16 bits", IccInk(), IccInks, [[255, 255, 255], [0, 0, 0], [37, 224, 245], [240, 158, 230], [255, 236, 144], [128, 128, 128], [204, 185, 217], [87, 144, 109], [165, 159, 154]]),
        ("ink, a table of 8 bits", IccFile(2, "prtr", "CMYK", "Lab ", ("A2B0", IccTable(1, 4, 3,
                p => [255 - 23 * p[0] - 31 * p[1] - 8 * p[2] - 58 * p[3], 128 + 20 * (p[1] - p[0]), 128 + 12 * (2 * p[2] - p[0] - p[1])], [.. Enumerable.Range(0, 256)], [.. Enumerable.Range(0, 256)]))), IccInks,
            [[255, 255, 255], [0, 0, 0], [19, 225, 247], [242, 158, 232], [255, 235, 141], [129, 129, 129], [213, 197, 225], [102, 160, 126], [180, 174, 170]]),
        ("light, a table over XYZ", IccFile(2, "mntr", "RGB ", "XYZ ", ("A2B0", IccTable(2, 3, 2,
                p => [14000 * p[0] + 12000 * p[1] + 5500 * p[2], 7000 * p[0] + 23000 * p[1] + 2700 * p[2], 500 * p[0] + 3000 * p[1] + 23500 * p[2]], [.. Enumerable.Range(0, 9).Select(i => 1000 * i * i)], [0, 65535]))),
            IccLights, [[0, 0, 0], [255, 255, 255], [136, 136, 136], [251, 0, 11], [0, 251, 0], [56, 35, 253], [50, 72, 204], [200, 184, 45], [101, 21, 129]]),
        ("light, a table of version 4 with curves, a matrix and a lattice of three sizes", IccFile(4, "mntr", "RGB ", "Lab ", ("A2B0", IccStages([IccCurve(), IccCurve(), IccCurve()], [1, 0, 0, 0, 0.9, 0, 0, 0, 0.9, 0, 0.05, 0.05],
                [IccFormula(0, 1.1), IccCurve(), IccCurve()], [3, 4, 2], p => [12000 * p[0] + 9000 * p[1] + 14000 * p[2], 32896 + 8000 * p[0] - 6000 * p[1] + 1000 * p[2], 32896 + 5000 * p[0] + 4000 * p[1] - 20000 * p[2]],
                [IccFormula(0, 1.2), IccCurve(256), IccCurve(0, 20000, 65535)]))),
            IccLights, [[0, 0, 0], [255, 255, 255], [89, 95, 67], [156, 0, 21], [0, 109, 0], [0, 46, 150], [0, 59, 111], [146, 132, 36], [51, 25, 48]]),
    ];

    private static void ColourProfileColours(Device device)
    {
        CpuOnly(device);
        var icc = ColourProfiles.Get(ColourProfiles.Icc);
        var failures = new List<string>();
        foreach (var (name, data, colours, shown) in IccMade())
        {
            var profile = icc.Read(data)!;
            if (profile.Components != colours[0].Length || profile.IsLight)
            {
                failures.Add($"{name}: {profile.Components} components{(profile.IsLight ? ", light already" : "")}");
                continue;
            }

            // Each colour twice over, so that one is like the one before it and one is not.
            byte[] row = [.. colours.SelectMany(c => (byte[])[.. c, .. c])];
            var light = new byte[6 * colours.Length + 5];
            profile.ToLight(row, light);
            var numbers = new float[6 * colours.Length];
            profile.ToLight([.. row.Select(b => b / 255f)], numbers);
            for (int i = 0; i < colours.Length; i++)
            {
                int[] got = [.. light.AsSpan(6 * i, 3).ToArray().Select(b => (int)b)];
                if (got.Zip(shown[i]).Any(p => Math.Abs(p.First - p.Second) > 1) || !light.AsSpan(6 * i + 3, 3).SequenceEqual(light.AsSpan(6 * i, 3)))
                {
                    failures.Add($"{name}: {string.Join(' ', colours[i])} is {string.Join(' ', got)}, Little CMS shows {string.Join(' ', shown[i])}");
                }

                if (Enumerable.Range(0, 6).Any(k => Math.Abs(255f * numbers[6 * i + k] - light[6 * i + k]) > 0.52f))
                {
                    failures.Add($"{name}: {string.Join(' ', colours[i])} in numbers is {string.Join(' ', numbers.AsSpan(6 * i, 3).ToArray().Select(v => (255f * v).ToString("F2", CultureInfo.InvariantCulture)))}, in bytes {string.Join(' ', got)}");
                }
            }

            if (light.AsSpan(6 * colours.Length).ContainsAnyExcept((byte)0))
            {
                failures.Add($"{name}: light written past the last colour");
            }
        }

        var srgb = icc.Read(IccSrgb())!;
        if (!srgb.IsLight || srgb.Components != 3)
        {
            failures.Add("an sRGB profile's colours are not taken as light");
        }

        foreach (var (from, to) in new[] { (4, 6), (6, 5) })
        {
            try
            {
                srgb.ToLight(new byte[from], new byte[to]);
                failures.Add($"{from} values into {to} of light were taken");
            }
            catch (ArgumentException)
            {
            }
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));
    }

    private static void ColourProfileDamage(Device device)
    {
        CpuOnly(device);
        var icc = ColourProfiles.Get(ColourProfiles.Icc);
        var failures = new List<string>();
        var random = new Random(11);
        int refused = 0, read = 0;
        void Try(string what, byte[] data)
        {
            try
            {
                var profile = icc.Read(data)!;
                var light = new byte[3 * 8];
                profile.ToLight(new byte[profile.Components * 8], light);
                profile.ToLight([.. Enumerable.Repeat((byte)255, profile.Components * 8)], light);
                read++;
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException && e.Message.Length > 10)
            {
                refused++;
            }
            catch (Exception e)
            {
                failures.Add($"{what}: {e.GetType().Name}: {e.Message}");
            }
        }

        foreach (var (name, data, _, _) in IccMade())
        {
            for (int length = 0; length < data.Length; length += length < 700 ? 1 : 37)
            {
                Try($"{name} cut to {length} bytes", data[..length]);
            }

            for (int k = 0; k < 150; k++)
            {
                byte[] changed = [.. data];
                for (int n = 0; n < 3; n++)
                {
                    changed[128 + random.Next(Math.Min(300, data.Length - 128))] = (byte)random.Next(256);
                }

                Try($"{name} changed ({k})", changed);
            }
        }

        Check(failures.Count == 0, $"{failures.Count}: {string.Join("\n      ", failures.Take(10))}");
        Check(refused > 1000 && read > 100, $"{refused} refused, {read} read");
        foreach (var (what, data, supported, says) in new (string, byte[], bool, string)[]
                 {
                     ("no profile", "a letter, not a profile"u8.ToArray(), true, "not an ICC profile"),
                     ("a link", IccFile(2, "link", "RGB ", "Lab "), false, "link"), ("a colour space not read", IccFile(2, "mntr", "HSV ", "XYZ "), false, "HSV"),
                     ("a table's kind", IccFile(2, "prtr", "CMYK", "Lab ", ("A2B0", [.. "mpet"u8, .. new byte[40]])), false, "mpet"),
                     ("ink without its table", IccFile(2, "prtr", "CMYK", "Lab "), true, "A2B0"), ("light without its curves", IccFile(2, "mntr", "RGB ", "XYZ "), true, "rTRC"),
                 })
        {
            try
            {
                icc.Read(data);
                Check(false, $"{what} was read");
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException)
            {
                Check(e is InvalidDataException == supported && e.Message.Contains(says, StringComparison.Ordinal), $"{what}: {e.GetType().Name}: {e.Message}");
            }
        }
    }

    // An app's reader: every profile turns its colours over, but one of a certain length it cannot read.
    private sealed class TurningReader(string name) : IColourProfileReader
    {
        public string Name => name;

        public string Summary => "colours turned over";

        public IColourProfile? Read(ReadOnlyMemory<byte> data) => data.Length % 2 == 0 ? new Turned() : throw new NotSupportedException("not of an odd length");

        private sealed class Turned : IColourProfile
        {
            public int Components => 3;

            public bool IsLight => false;

            public void ToLight(ReadOnlySpan<float> colours, Span<float> light)
            {
                for (int i = 0; i < colours.Length; i++)
                {
                    light[i] = 1f - colours[i];
                }
            }
        }
    }

    private static void ColourProfileReaders(Device device)
    {
        CpuOnly(device);
        Check(ColourProfiles.Names.SequenceEqual([ColourProfiles.Icc, ColourProfiles.None]) && ColourProfiles.Origin("ICC") == Overrides.Library, $"registered: {string.Join(", ", ColourProfiles.Names)}");
        Check(ColourProfiles.Get(ColourProfiles.None).Read(IccGrey()) is null && ColourProfiles.Find("no such reader") is null, "none leaves a profile aside");
        WithEnvironment(new Dictionary<string, string?> { [DocumentOptions.ColourProfileVariable] = null }, () => Check(new DocumentOptions().ColourProfile == ColourProfiles.Icc, "icc unless set"));
        WithEnvironment(new Dictionary<string, string?> { [DocumentOptions.ColourProfileVariable] = "none" }, () => Check(new DocumentOptions() is { ColourProfile: "none" } o && o.ToString().Contains("ColourProfile = none", StringComparison.Ordinal), "the variable names it"));

        byte[] file = ProfiledPage("/Own cs 0.2 0.4 0.6 sc 0 0 10 10 re f", IccOtherLight());
        try
        {
            DocumentFormats.Open(file.AsMemory(), "unknown.pdf", new DocumentOptions { ColourProfile = "no such reader" }).Dispose();
            Check(false, "an unknown reader was taken");
        }
        catch (NotRegisteredException e)
        {
            Check(e.Message.Contains("no such reader", StringComparison.Ordinal) && e.Message.Contains("icc, none", StringComparison.Ordinal) && e.Message.Contains(DocumentOptions.ColourProfileVariable, StringComparison.Ordinal), e.Message);
        }

        ColourProfiles.Register(new TurningReader(ColourProfiles.Icc));
        try
        {
            using (var document = DocumentFormats.Open(file.AsMemory(), "turned.pdf"))
            {
                var (red, green, blue) = document.ReadPage(0, DocumentParts.Paths).Paths[0].FillColour.Light;
                Check(MathF.Abs(red - 0.8f) < 0.01f && MathF.Abs(green - 0.6f) < 0.01f && MathF.Abs(blue - 0.4f) < 0.01f, $"the app's reader: {red} {green} {blue}");
            }

            ColourProfiles.SetPolicy(ColourProfiles.Icc, SlotPolicy.FallBack);
            byte[] odd = [.. IccGrey(), 0];
            Check(ColourProfiles.Get(ColourProfiles.Icc).Read(odd) is { Components: 1 }, "the app's failed and the library's did not answer");
        }
        finally
        {
            ColourProfiles.SetPolicy(ColourProfiles.Icc, SlotPolicy.Throw);
            ColourProfiles.Unregister(ColourProfiles.Icc);
        }
    }

    // ---- pages -------------------------------------------------------------------------------------------------------

    // A page of 100 x 20 points whose resources name /Own (the profile given, object 5), /Ink (6) and /Grey (7); `images`
    // are /Im0 on, objects 8 on.
    private static byte[] ProfiledPage(string content, byte[] profile, params string[] images)
    {
        int components = Encoding.ASCII.GetString(profile, 16, 4) switch { "GRAY" => 1, "CMYK" => 4, _ => 3 };
        const string Function = "<< /FunctionType 2 /Domain [0 1] /N 1 /C0 [0 0 0] /C1 [0.2 0.4 0.6] >>";
        return PdfHandMadeFile([
            "<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 20] /Contents 4 0 R /Resources << /ColorSpace << /Own [/ICCBased 5 0 R] /Ink [/ICCBased 6 0 R] /Grey [/ICCBased 7 0 R] "
            + $"/Spot [/Separation /Plum [/ICCBased 5 0 R] {Function}] >> /Shading << /Even << /ShadingType 2 /ColorSpace [/ICCBased 5 0 R] /Coords [20 0 30 0] /Extend [true true] "
            + "/Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [0.2 0.4 0.6] /C1 [0.2 0.4 0.6] >> >> >> /XObject << " + string.Concat(images.Select((_, i) => $"/Im{i} {8 + i} 0 R ")) + ">> >> >>",
            PdfHandMadeStream("", Encoding.Latin1.GetBytes(content)),
            PdfHandMadeStream($"/N {components}", profile), PdfHandMadeStream("/N 4 /Alternate /DeviceCMYK", IccInk()), PdfHandMadeStream("/N 1", IccGrey()),
            .. images,
        ]);
    }

    private static void ColourProfilePage(Device device)
    {
        CpuOnly(device);
        var icc = ColourProfiles.Get(ColourProfiles.Icc);
        byte[] Through(byte[] profile, params byte[] colours)
        {
            var read = icc.Read(profile)!;
            var light = new byte[colours.Length / read.Components * 3];
            read.ToLight(colours, light);
            return light;
        }

        static string Image(string space, string more, byte[] data, int bits = 8) =>
            PdfHandMadeStream($"/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace {space} /BitsPerComponent {bits.ToString(CultureInfo.InvariantCulture)} {more}", data);

        byte[] one = [51, 102, 153], four = [51, 102, 153, 250, 250, 0, 0, 0, 0, 51, 102, 153], ink = [60, 120, 30, 10, 0, 0, 0, 0, 200, 40, 180, 90, 60, 120, 30, 10], grey = [0, 64, 128, 255];
        // Half shown over a matte of black: stored at half their light, the colours are the same once it is taken back.
        byte[] half = [.. four.Select(v => (byte)(v / 2))], halfInk = [.. ink.Select(v => (byte)(v / 2))], halfGrey = [.. grey.Select(v => (byte)(v / 2))];
        string[] images =
        [
            Image("[/ICCBased 5 0 R]", "", four), Image("[/ICCBased 5 0 R]", "", [.. four.SelectMany(v => new[] { v, v })], 16), Image("[/ICCBased 5 0 R]", "/Decode [1 0 1 0 1 0]", [.. four.Select(v => (byte)(255 - v))]),
            Image("[/Indexed [/ICCBased 5 0 R] 2 <336699 FAFA00 000000>]", "", [0, 1, 2, 0]), Image("[/ICCBased 5 0 R]", "/SMask 21 0 R", half),
            Image("[/ICCBased 6 0 R]", "", ink), Image("[/Indexed [/ICCBased 6 0 R] 2 <3C781E0A 00000000 C828B45A>]", "", [0, 1, 2, 0]), Image("[/ICCBased 6 0 R]", "/SMask 22 0 R", halfInk),
            Image("[/ICCBased 7 0 R]", "", grey), Image("[/ICCBased 7 0 R]", "", [.. grey.SelectMany(v => new[] { v, v })], 16), Image("[/ICCBased 7 0 R]", "/SMask 23 0 R", halfGrey), Image("[/ICCBased 7 0 R]", "/Decode [1 0]", [0b00011011, 0], 2),
            Image("[/Indexed [/ICCBased 7 0 R] 3 <004080FF>]", "", [0, 1, 2, 3]),
            .. new[] { "0 0 0", "0 0 0 0", "0" }.Select(m => Image("/DeviceGray", $"/Matte [{m}]", [128, 128, 128, 128])),
        ];
        string content = "/Own cs 0.2 0.4 0.6 sc 0 0 10 20 re f /Spot cs 1 scn 10 0 10 20 re f q 20 0 10 20 re W n /Even sh Q /Ink cs 0.2352941 0.4705882 0.1176471 0.0392157 sc 30 0 10 20 re f /Grey cs 0.5019608 sc 40 0 10 20 re f "
                         + string.Concat(Enumerable.Range(0, 13).Select(i => $"q 1 0 0 1 50 0 cm /Im{i} Do Q "));
        using var document = DocumentFormats.Open(ProfiledPage(content, IccOtherLight(), images).AsMemory(), "profiles.pdf");
        var page = document.ReadPage(0, DocumentParts.All);
        var failures = new List<string>();
        void Same(string what, IEnumerable<int> got, byte[] expected, int within)
        {
            int[] values = [.. got];
            if (values.Length != expected.Length || values.Zip(expected).Any(p => Math.Abs(p.First - p.Second) > within))
            {
                failures.Add($"{what}: {string.Join(' ', values)}, expected {string.Join(' ', expected)}");
            }
        }

        byte[] shownFour = Through(IccOtherLight(), four), shownInk = Through(IccInk(), ink), shownGrey = [.. Through(IccGrey(), grey).Where((_, i) => i % 3 == 0)];
        Check(shownFour[0] != four[0] && shownGrey[1] != grey[1], "the profiles leave their colours as they are: the test tells nothing");
        foreach (var (what, i, expected, within) in new[]
                 {
                     ("raw", 0, shownFour, 0), ("16 bits", 1, shownFour, 1), ("turned over by /Decode", 2, shownFour, 0), ("indexed", 3, shownFour, 0), ("under a matte", 4, shownFour, 4),
                     ("ink", 5, shownInk, 0), ("indexed ink", 6, shownInk, 0), ("ink under a matte", 7, shownInk, 4),
                     ("grey", 8, shownGrey, 0), ("grey of 16 bits", 9, shownGrey, 1), ("grey under a matte", 10, shownGrey, 4), ("indexed grey", 12, shownGrey, 0),
                 })
        {
            Same($"an image, {what}", Interleaved(page.Images[i].Decode()), expected, within);
        }

        Same("a grey image of 2 bits turned over", Interleaved(page.Images[11].Decode()), [Through(IccGrey(), 255)[0], Through(IccGrey(), 170)[0], 255, 255], 0);

        // Drawn: the fill, the spot colour, the shading, ink and grey.
        var drawing = DocumentPageDrawers.Draw(page, new DocumentDrawOptions { PixelsPerPoint = 1f });
        byte[] pixels = PdfInterleaved(drawing.Image);
        foreach (var (what, x, expected) in new[]
                 {
                     ("the fill", 5, Through(IccOtherLight(), one)), ("the spot colour", 15, Through(IccOtherLight(), one)), ("the shading", 25, Through(IccOtherLight(), one)), ("ink", 35, Through(IccInk(), 60, 120, 30, 10)), ("grey", 45, Through(IccGrey(), 128)),
                 })
        {
            Same(what, pixels.AsSpan(3 * (10 * 100 + x), 3).ToArray().Select(v => (int)v), expected, 1);
        }

        if (page.Issues.Count + drawing.Issues.Count > 0)
        {
            failures.Add($"issues: {string.Join("; ", page.Issues.Concat(drawing.Issues).Select(i => i.Detail))}");
        }

        Check(failures.Count == 0, string.Join("\n      ", failures));

        // An sRGB profile's colours stay the ones the file gives, and profiles off, every space's.
        using var plain = DocumentFormats.Open(ProfiledPage("/Own cs 0.2 0.4 0.6 sc 0 0 10 10 re f", IccSrgb()).AsMemory(), "srgb.pdf");
        Check(plain.ReadPage(0, DocumentParts.Paths).Paths[0].FillColour is { Space: DocumentColourSpace.Rgb, Red: 0.2f, Green: 0.4f, Blue: 0.6f }, "an sRGB profile's colour is the one given");
        using var off = DocumentFormats.Open(ProfiledPage(content, IccOtherLight(), images).AsMemory(), "off.pdf", new DocumentOptions { ColourProfile = ColourProfiles.None });
        var unprofiled = off.ReadPage(0, DocumentParts.All);
        Check(unprofiled.Issues.Count == 0 && unprofiled.Paths[0].FillColour is { Space: DocumentColourSpace.Rgb, Red: 0.2f } && unprofiled.Paths[2].FillColour.Space == DocumentColourSpace.Cmyk
              && Interleaved(unprofiled.Images[0].Decode()).SequenceEqual(four.Select(v => (int)v)), "with profiles off the colours are as given");

        static IEnumerable<int> Interleaved(ImageData image)
        {
            float[] values = image.Pixels;
            int size = image.Width * image.Height;
            return Enumerable.Range(0, values.Length).Select(i => (int)MathF.Round(255f * values[i % image.Channels * size + i / image.Channels]));
        }
    }

    private static void ColourProfileUnread(Device device)
    {
        CpuOnly(device);
        static string Image(string space, string more = "") => PdfHandMadeStream($"/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace {space} /BitsPerComponent 8 {more}", [51, 102, 153, 0]);
        byte[] file = PdfHandMadeFile([
            "<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 20] /Contents 4 0 R /Resources << /ColorSpace << /Bad [/ICCBased 5 0 R] /Spot [/Separation /Plum [/ICCBased 5 0 R] << /FunctionType 2 /Domain [0 1] /N 1 /C0 [0 0 0] /C1 [0.2 0.4 0.6] >>] "
            + "/Other [/ICCBased 6 0 R] /Few [/ICCBased 7 0 R] >> /XObject << /Im0 8 0 R /Im1 9 0 R /Im2 10 0 R >> >> >>",
            PdfHandMadeStream("", "/Bad cs 0.2 0.4 0.6 sc 0 0 10 20 re f /Bad cs 0.2 0.4 0.6 sc 10 0 10 20 re f /Spot cs 1 scn 20 0 10 20 re f /Other cs 50 0 0 sc 30 0 10 20 re f /Few cs 0 0 0 1 sc 40 0 10 20 re f /Im0 Do /Im0 Do /Im1 Do /Im2 Do"u8.ToArray()),
            PdfHandMadeStream("/N 3", "damaged"u8.ToArray()), PdfHandMadeStream("/N 3 /Alternate [/Lab << /WhitePoint [0.9505 1 1.089] >>]", IccFile(2, "mntr", "HSV ", "XYZ ")), PdfHandMadeStream("/N 4 /Alternate /DeviceRGB", IccOtherLight()),
            Image("[/ICCBased 5 0 R]"), Image("[/ICCBased 11 0 R]"), Image("/DeviceRGB", "/SMask 12 0 R"), PdfHandMadeStream("/N 1", IccGrey()),
            PdfHandMadeStream("/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace [/ICCBased 11 0 R] /BitsPerComponent 8", [64]),
        ]);
        using (var document = DocumentFormats.Open(file.AsMemory(), "unread.pdf"))
        {
            var page = document.ReadPage(0, DocumentParts.All);
            string shown = string.Join("\n      ", page.Issues.Select(i => $"{i.Count} {i.Kind}: {i.Detail}"));
            Check(page.Issues.Count == 5 && page.Issues.All(i => i is { Kind: DocumentIssue.ColourProfile, Count: 1 }), $"each once, five in all:\n      {shown}");
            foreach (string says in new[] { "the colour space /Bad: its ICC profile cannot be used (not an ICC profile", "the colour space /Spot: ", "read as DeviceRGB", "HSV", "read as Lab", "it is of 3 components, the space of 4", "read as DeviceCMYK", "the image /Im0 (object 8): " })
            {
                Check(shown.Contains(says, StringComparison.Ordinal), $"no \"{says}\" in\n      {shown}");
            }

            Check(page.Paths[0].FillColour is { Space: DocumentColourSpace.Rgb, Red: 0.2f, Blue: 0.6f } && page.Paths[4].FillColour is { Space: DocumentColourSpace.Cmyk } black && black[3] == 1f, "read by their number of components");
            var (red, green, blue) = page.Paths[3].FillColour.Light;
            Check(MathF.Abs(red - green) < 0.01f && MathF.Abs(red - 119 / 255f) < 0.01f && MathF.Abs(blue - green) < 0.01f, $"L* 50 of the alternate Lab: {red} {green} {blue}");
            Check(MathF.Round(255f * page.Images[3].Mask()!.Pixels[0]) == 64f, "a soft mask's level is changed by a profile");
            Check(document.DrawPage(0, new DocumentDrawOptions { PixelsPerPoint = 1f }).Issues.Count(i => i.Kind == DocumentIssue.ColourProfile) == 5, "the drawing says so, each once");
        }

        using var off = DocumentFormats.Open(file.AsMemory(), "off.pdf", new DocumentOptions { ColourProfile = ColourProfiles.None });
        Check(off.ReadPage(0, DocumentParts.All).Issues.Count == 0, "profiles off, nothing to say");
    }

    private static void ColourProfileInImage(Device device)
    {
        CpuOnly(device);
        var fixture = ScanImages("jpeg2000").Single(i => i.Name == "transform");
        var samples = ImageCodecs.Get("jpeg2000").DecodeSamples(fixture.Data, fixture.Options)!;
        int at = fixture.Data.AsSpan().IndexOf((ReadOnlySpan<byte>)[0xFF, 0x4F, 0xFF, 0x51]);
        static byte[] Box(string type, params byte[] data) => [.. IccLong(8 + data.Length), .. Encoding.ASCII.GetBytes(type), .. data];
        byte[] File(byte[] profile) =>
        [
            0, 0, 0, 12, .. "jP  "u8, 0x0D, 0x0A, 0x87, 0x0A, .. Box("ftyp", [.. "jp2 "u8, 0, 0, 0, 0, .. "jp2 "u8]),
            .. Box("jp2h", [.. Box("ihdr", [.. IccLong(samples.Height), .. IccLong(samples.Width), 0, 3, 7, 7, 1, 0]), .. Box("colr", [2, 0, 0, .. profile])]),
            .. Box("jp2c", fixture.Data[at..]),
        ];
        string Object(byte[] data, string entries) => PdfEncodedObject(samples.Width, samples.Height, $"{entries} /Filter /JPXDecode", data);
        using var document = PdfEncodedDocument([Object(File(IccOtherLight()), ""), Object(File(IccOtherLight()), "/ColorSpace /DeviceRGB"), Object(File("damaged profile here"u8.ToArray()), "")], "own.pdf");
        var images = document.ReadPage(0, DocumentParts.Images).Images;
        byte[] given = PdfInterleaved(images[1].Decode());
        var shown = new byte[given.Length];
        ColourProfiles.Get(ColourProfiles.Icc).Read(IccOtherLight())!.ToLight(given, shown);
        Check(!given.AsSpan().SequenceEqual(shown) && PdfInterleaved(images[0].Decode()).AsSpan().SequenceEqual(shown), "the profile in the data is not what its colours are shown through");
        var unread = images[2].Decode();
        Check(PdfInterleaved(unread).AsSpan().SequenceEqual(given) && unread.Damage is { } damage && damage.Contains("ICC profile", StringComparison.Ordinal), $"a damaged profile in the data: {unread.Damage}");
    }
}
