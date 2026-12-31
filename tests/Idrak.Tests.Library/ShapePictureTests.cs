// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Measures;

// Pictures, emblems, machine-read codes and filled shapes on a page: as they are asked for, read back off the page as it is
// drawn, and found again by the measure "shapes".
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ShapePictureGroup =
    [
        ("shape pictures: codes of bars and squares are the standards' own: the example a standard works out, and any digits read back off the page as it is drawn", ShapeCodes),
        ("shape pictures: a neutral picture and an emblem in the colours asked, covering as much as asked; a decoration runs out from its corner or side; the user's file or folder; text over them all; the document's page is the image's", ShapePicturesDrawn),
        ("shape pictures: closed shapes filled, with their line and without it, their corners round; bad settings refused and named", ShapesFilled),
        ("shape pictures: measured off the document and off its image: pictures, emblems, codes and filled shapes each found as drawn, and the settings written back draw what measures the same", ShapePicturesMeasured),
        ("shape pictures: a dark picture the page's words run through is drawn pale, so that none is lost on it", ShapePicturesRead),
        ("shape pictures: a round frame with a code in it is a frame, not an emblem, and the code one code; upright strokes close together are one drawing, and no lines", ShapeFramedCode),
    ];

    // The widths of the bars and spaces across a drawn page at a height, from its first bar on, in pixels.
    private static List<double> BarsAcross(float[] grey, int width, int y)
    {
        // An edge between two pixels lies where the grey between them says.
        var edges = new List<double>();
        for (int x = 1; x < width; x++)
        {
            float a = grey[y * width + x - 1], b = grey[y * width + x];
            if (a >= 0.5f != b >= 0.5f)
            {
                edges.Add(x - 0.5 + (a - 0.5) / (a - b));
            }
        }

        return [.. edges.Zip(edges.Skip(1), (a, b) => b - a)];
    }

    // A Code 128 read by its widths alone: each character's six add up to eleven modules, the stop's seven to thirteen.
    private static string ReadBars(List<double> widths)
    {
        if (widths.Count % 6 != 1)
        {
            return $"{widths.Count} bars and spaces";
        }

        double module = widths.Sum() / (11 * (widths.Count / 6) + 2);
        var symbols = new List<string>();
        for (int k = 0; k + 7 < widths.Count; k += 6)
        {
            symbols.Add(string.Concat(widths.Skip(k).Take(6).Select(w => Math.Round(w / module))));
        }

        // The characters by value, from their patterns: worked out from the standard's own first and last ones and its start codes.
        var values = symbols.ConvertAll(s => Array.IndexOf(BarPatterns, s));
        if (values.Contains(-1) || string.Concat(widths.TakeLast(7).Select(w => Math.Round(w / module))) != "2331112")
        {
            return "no such character: " + string.Join(' ', symbols);
        }

        int check = values[0] + Enumerable.Range(1, values.Count - 2).Sum(k => k * values[k]);
        if (check % 103 != values[^1])
        {
            return $"check {values[^1]}, not {check % 103}";
        }

        // 105 begins pairs of digits, 104 letters; 99 goes over to pairs.
        bool pairs = values[0] == 105;
        var said = new System.Text.StringBuilder();
        foreach (int value in values.Skip(1).SkipLast(1))
        {
            if (!pairs && value == 99)
            {
                pairs = true;
            }
            else
            {
                said.Append(pairs ? value.ToString("00", CultureInfo.InvariantCulture) : ((char)(value + 32)).ToString());
            }
        }

        return said.ToString();
    }

    // Every pattern of three bars and three spaces of one to four modules, eleven in all, whose bars take an even number: Code
    // 128 has these but three, in an order of its own. Kept here as the standard lists them, apart from the library's table.
    private static readonly string[] BarPatterns = ("212222 222122 222221 121223 121322 131222 122213 122312 132212 221213 221312 231212 112232 122132 122231 113222 123122 123221 223211 221132 221231 213212 223112 312131 311222 321122 321221 "
        + "312212 322112 322211 212123 212321 232121 111323 131123 131321 112313 132113 132311 211313 231113 231311 112133 112331 132131 113123 113321 133121 313121 211331 231131 213113 213311 213131 311123 311321 331121 312113 312311 332111 314111 "
        + "221411 431111 111224 111422 121124 121421 141122 141221 112214 112412 122114 122411 142112 142211 241211 221114 413111 241112 134111 111242 121142 121241 114212 124112 124211 411212 421112 421211 212141 214121 412121 111143 111341 131141 "
        + "114113 114311 411113 411311 113141 114131 311141 411131 211412 211214 211232").Split(' ');

    // The square code in a box of a drawn page, read as its standard says: its format, its mask taken off, its words run through
    // the columns, their error correction found clean, and the digits in them.
    private static string ReadSquare(float[] grey, int width, float x, float y, float side)
    {
        // Its size by the first finder: seven modules.
        int finder = 0;
        for (int k = 0; grey[(int)(y + 1.5) * width + (int)(x + 1.5) + k] < 0.5f; k++)
        {
            finder++;
        }

        int size = (int)Math.Round((side / ((finder + 1.5) / 7.0) - 17) / 4) * 4 + 17;
        if (size is < 21 or > 37)
        {
            return $"a square of {size}";
        }

        bool At(int row, int column) => grey[(int)(y + (row + 0.5f) * side / size) * width + (int)(x + (column + 0.5f) * side / size)] < 0.5f;
        int format = 0;
        foreach (var (row, column) in ((int, int)[])[(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8), (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8)])
        {
            format = format << 1 | (At(row, column) ? 1 : 0);
        }

        int second = 0;
        foreach (var (row, column) in Enumerable.Range(0, 7).Select(k => (size - 1 - k, 8)).Concat(Enumerable.Range(0, 8).Select(k => (8, size - 8 + k))))
        {
            second = second << 1 | (At(row, column) ? 1 : 0);
        }

        // Level L's formats, by mask, as the standard lists them.
        int mask = Array.IndexOf([0b111011111000100, 0b111001011110011, 0b111110110101010, 0b111100010011101, 0b110011000101111, 0b110001100011000, 0b110110001000001, 0b110100101110110], format);
        if (mask < 0 || second != format)
        {
            return $"format {format:b15} and {second:b15}";
        }

        bool Function(int row, int column) => row == 6 || column == 6 || row < 9 && column < 9 || row < 9 && column >= size - 8 || row >= size - 8 && column < 9 || size > 21 && Math.Abs(row - size + 7) <= 2 && Math.Abs(column - size + 7) <= 2;
        bool Masked(int i, int j) => mask switch { 0 => (i + j) % 2 == 0, 1 => i % 2 == 0, 2 => j % 3 == 0, 3 => (i + j) % 3 == 0, 4 => (i / 2 + j / 3) % 2 == 0, 5 => i * j % 2 + i * j % 3 == 0, 6 => (i * j % 2 + i * j % 3) % 2 == 0, _ => (i * j % 3 + (i + j) % 2) % 2 == 0 };
        var bits = new List<bool>();
        bool up = true;
        for (int right = size - 1; right > 0; right -= 2, up = !up)
        {
            right = right == 6 ? 5 : right;
            foreach (int row in up ? Enumerable.Range(0, size).Reverse() : Enumerable.Range(0, size))
            {
                foreach (int column in (int[])[right, right - 1])
                {
                    if (!Function(row, column))
                    {
                        bits.Add(At(row, column) ^ Masked(row, column));
                    }
                }
            }
        }

        // Its words, data then correction: a polynomial with roots 1, 2, 4, ... over GF(256).
        int[] words = [.. bits.Chunk(8).Where(c => c.Length == 8).Select(c => c.Aggregate(0, (w, b) => w << 1 | (b ? 1 : 0)))];
        int[] powers = new int[255], logs = new int[256];
        for (int k = 0, v = 1; k < 255; k++, v = v << 1 ^ (v > 127 ? 0x11D : 0))
        {
            (powers[k], logs[v]) = (v, k);
        }

        int correction = size switch { 21 => 7, 25 => 10, 29 => 15, 33 => 20, _ => 26 };
        for (int root = 0; root < correction; root++)
        {
            int sum = 0;
            foreach (int word in words)
            {
                sum = (sum == 0 ? 0 : powers[(logs[sum] + root) % 255]) ^ word;
            }

            if (sum != 0)
            {
                return $"correction {root} is not clean";
            }
        }

        int at = 0;
        int Take(int count)
        {
            int value = 0;
            for (; count > 0; count--, at++)
            {
                value = value << 1 | words[at / 8] >> (7 - at % 8) & 1;
            }

            return value;
        }

        if (Take(4) != 1)
        {
            return "no digits";
        }

        int digits = Take(10);
        var said = new System.Text.StringBuilder();
        for (; digits > 0; digits -= 3)
        {
            int few = Math.Min(3, digits);
            said.Append(Take(few switch { 3 => 10, 2 => 7, _ => 4 }).ToString("D" + few, CultureInfo.InvariantCulture));
        }

        return said.ToString();
    }

    private static void ShapeCodes(Device device)
    {
        CpuOnly(device);

        // The example of ISO/IEC 18004: "01234567" in a code of 16 words of data and 10 of correction.
        Check(Convert.ToHexString(MachineCodes.Words("01234567", 16)) == "10200C566180EC11EC11EC11EC11EC11", Convert.ToHexString(MachineCodes.Words("01234567", 16)));
        Check(Convert.ToHexString(MachineCodes.Correction(MachineCodes.Words("01234567", 16), 10)) == "A524D4C1ED36C7872C55", Convert.ToHexString(MachineCodes.Correction(MachineCodes.Words("01234567", 16), 10)));

        var random = new Random(8);
        for (int count = 1; count <= 40; count++)
        {
            string digits = string.Concat(Enumerable.Range(0, count).Select(_ => random.Next(10)));
            var page = ColourPage($"code=bars,at=0.05:0.1,size=0.9:0.05,digits={digits},code=qr,at=0.3:0.3,size=0.4:0.3,digits={digits},text,at=0:0.9,size=1:0.1");
            float[] grey = Grey(page.Image);
            string bars = ReadBars(BarsAcross(grey, page.Image.Width, (int)(0.12 * page.Image.Height)));
            var block = page.Blocks.Where(b => b.Kind == "shape").ElementAt(1);
            string square = ReadSquare(grey, page.Image.Width, block.X, block.Y, block.Width);
            Check(bars == digits && square == digits, $"{digits}: {bars}; {square}");
        }

        // Without digits asked: made up by the seed, the same for the same.
        string Made(int seed) => ReadBars(BarsAcross(Grey(ColourPage("code,at=0.05:0.1,size=0.9:0.05,text,at=0:0.9,size=1:0.1", false, seed).Image), ShapePageWidth, (int)(0.12 * ShapePageHeight)));
        Check(Made(1).Length == 12 && Made(1) == Made(1) && Made(1) != Made(2), $"{Made(1)}, {Made(2)}");
        Conformance.CheckShape("code", steps: [new ShapeStep("code"), new ShapeStep("code", "qr")]).ThrowIfFailed();
    }

    private static readonly string[] PageEdges = ["top-left", "top", "top-right", "right", "bottom-right", "bottom", "bottom-left", "left"];

    private static void ShapePicturesDrawn(Device device)
    {
        CpuOnly(device);
        InFolder("pictures", ShapePicturesDrawnIn);
    }

    private static void ShapePicturesDrawnIn(string folder)
    {
        (float, float, float)[] colours = [PageOptions.Colour("one", "1f4e79"), PageOptions.Colour("two", "c9a227")];
        Conformance.CheckPagePicture(PagePictures.Made, pictures: [.. Enumerable.Range(0, 6).Select(k => new ShapePicture(PagePictures.Made, 0, 0, 1, 1) { Seed = 77 * k, Colours = k % 2 == 0 ? colours : [] }), .. PageEdges.Select((e, k) => new ShapePicture(PagePictures.Made, 0, 0, 1, 1) { Edge = e, Seed = k, Cover = 0.4f })],
            fonts: [SubsetFace()]).ThrowIfFailed();
        Conformance.CheckPagePicture(PagePictures.Emblem, pictures: [.. Enumerable.Range(0, 9).Select(k => new ShapePicture(PagePictures.Emblem, 0, 0, 1, 1) { Seed = 31 * k, Cover = 0.1f + 0.08f * k, Colours = colours[..(k % 3)] })], fonts: [SubsetFace()]).ThrowIfFailed();

        // In the colours asked, and covering about as much.
        for (int k = 0; k < 24; k++)
        {
            float cover = 0.1f + 0.5f * k / 24;
            var emblem = PagePictures.Get(PagePictures.Emblem).Draw(new ShapePicture(PagePictures.Emblem, 0, 0, 1, 1) { Seed = 5 * k, Cover = cover, Colours = colours }, new PagePictureContext(120, 120) { Fonts = [SubsetFace()] })!;
            var tones = TonesOf(emblem);
            Check(tones is { } seen && colours.Any(c => seen.Main.Apart(new ShapeColour(c.Item1, c.Item2, c.Item3)) < 0.12f) && (cover < 0.2f ? seen.Cover < 0.45f : seen.Cover is > 0.25f and < 0.95f), $"emblem {k}, {cover:0.00}: {tones}");
            var made = PagePictures.Get(PagePictures.Made).Draw(new ShapePicture(PagePictures.Made, 0, 0, 1, 1) { Seed = 5 * k, Colours = colours }, new PagePictureContext(200, 140))!;
            Check(made.Mask is null && TonesOf(made) is { Cover: > 0.6f }, $"picture {k}: all of its box ({TonesOf(made)})");
        }

        // A large sparse one is drawn in thin lines.
        for (int k = 0; k < 8; k++)
        {
            var thin = PagePictures.Get(PagePictures.Emblem).Draw(new ShapePicture(PagePictures.Emblem, 0, 0, 1, 1) { Seed = 9 * k, Cover = 0.04f, Colours = colours[..1] }, new PagePictureContext(500, 500) { Fonts = [SubsetFace()] })!;
            double ink = thin.Mask!.Pixels.Average();
            Check(ink is > 0.005 and < 0.1, $"emblem {k} covers {ink:P1}, asked for 4 %");
        }

        // A decoration covers its corner, or its side, and leaves the far one clear.
        foreach (string edge in PageEdges)
        {
            var (_, mask) = PagePictures.Get(PagePictures.Made).Draw(new ShapePicture(PagePictures.Made, 0, 0, 1, 1) { Seed = 3, Edge = edge, Cover = 0.4f, Colours = colours }, new PagePictureContext(100, 60))!;
            float At(bool near)
            {
                int x = edge.Contains("left") == near && edge.Contains("left") ? 1 : edge.Contains("right") == near && edge.Contains("right") ? 98 : edge.Contains("left") || edge.Contains("right") ? (edge.Contains("left") ? 98 : 1) : 50;
                int y = edge.Contains("top") == near && edge.Contains("top") ? 1 : edge.Contains("bottom") == near && edge.Contains("bottom") ? 58 : edge.Contains("top") || edge.Contains("bottom") ? (edge.Contains("top") ? 58 : 1) : 30;
                return mask!.Pixels[y * 100 + x];
            }

            Check(At(true) > 0.99f && At(false) < 0.01f, $"{edge}: {At(true)} there, {At(false)} across");
        }

        // On a page: its text over them and none of it hidden, a file or a folder of the user's own, the document's page the same.
        string file = MarkFile(folder, "a.png", (200, 30, 40));
        const string Text = "text,at=0:0,size=1:1,lines=rest,valign=top";
        var plain = ColourPage(Text);
        float[] before = Grey(plain.Image);
        foreach (string step in (string[])["picture,at=0.1:0.02,size=0.8:0.3,colors=ffd9b3:b3d9ff", "picture=emblem,at=0.1:0.02,size=0.3:0.2,colors=ffd9b3", "picture,at=0.6:0,size=0.4:0.2,edge=top-right,cover=0.4,colors=ffd9b3", "picture=mark,at=0.2:0.05,size=0.6:0.3,colors=ffd9b3"])
        {
            foreach (bool given in new[] { false, true })
            {
                var page = given ? ColourPage($"{step},{Text}", false, 1, ("pictures", folder), ("emblem-pictures", file)) : ColourPage($"{step},{Text}");
                float[] after = Grey(page.Image);
                int hidden = Enumerable.Range(0, before.Length).Count(i => before[i] < 0.1f && after[i] > 0.15f), changed = Enumerable.Range(0, before.Length).Count(i => Math.Abs(after[i] - before[i]) > 0.02f);
                double share = DrawnBack(page);
                Check(hidden == 0 && changed > 0.002 * before.Length && page.Text == plain.Text && share < 0.004 && page.Blocks.Any(b => b.Name == "picture"), $"{step}{(given ? ", given" : "")}: {hidden} of the ink hidden, {changed} changed, the document's page {share:P2} off");
            }
        }

        var own = PixelAt(ColourPage("picture=emblem,at=0.2:0.2,size=0.6:0.2", false, 1, ("emblem-pictures", file)).Image, 0.36f, 0.3f);
        Check(IsNear(own, (200 / 255f, 30 / 255f, 40 / 255f), 0.02f), $"the user's emblem: {own}");

        // A letter's emblem is the user's too, or a made one in colours; its text stays where it was.
        foreach (var (key, value) in new[] { ("emblem-pictures", file), ("emblem-shapes", "picture=emblem,colors=c81e28,cover=0.5") })
        {
            RenderedPage Letter(params (string, string)[] options) => PageLayouts.Get("letter").Render(new PageContent { HeaderStart = [ShapeLatin[0]], Title = ShapeLatin[1], Body = ShapeLatin },
                ShapeStyle(false) with { Emblem = 1, Options = PageOptionsOf(options) }, 3);
            var letter = Letter((key, value));
            var emblem = letter.Blocks.Single(b => b.Kind == "emblem");
            var planes = Planes(letter.Image);
            int red = 0;
            for (int y = (int)emblem.Y; y < emblem.Y + emblem.Height; y++)
            {
                for (int x = (int)emblem.X; x < emblem.X + emblem.Width; x++)
                {
                    red += planes[0][y * letter.Image.Width + x] - planes[1][y * letter.Image.Width + x] > 100 ? 1 : 0;
                }
            }

            var plainly = Letter();
            Check(red > 0.15 * emblem.Width * emblem.Height && letter.Text == plainly.Text && plainly.Blocks.Where(b => b.Text.Length > 0).SequenceEqual(letter.Blocks.Where(b => b.Text.Length > 0)) && DrawnBack(letter) < 0.004, $"a letter's emblem by {key}: {red} red of {emblem.Width:0}x{emblem.Height:0}");
        }

        foreach (var (bad, said) in new[] { ("picture=photo", "value"), ("picture,edge=middle", "edge"), ("picture,colors=red", "colors"), ("picture,cover=2", "cover"), ("picture,source=none", "source"), ("code=ean", "value"), ("code,digits=12a", "digits") })
        {
            Check(RefusedAs(() => ShapePipeline.Parse(bad)).Contains(said, StringComparison.Ordinal), bad);
        }
    }

    // A picture's main colours on white paper.
    private static ShapeTones? TonesOf(PagePictureImage picture)
    {
        var (image, mask) = picture;
        var pixels = new ShapePixelReader(image);
        var shown = mask is null ? null : new ShapePixelReader(mask);
        return ShapeTones.Of((x, y) => shown is null ? pixels[x, y] : pixels[x, y].Over(ShapeColour.White, shown[x, y].Red), image.Width, image.Height);
    }

    private static void ShapesFilled(Device device)
    {
        CpuOnly(device);
        var orange = PageOptions.Colour("orange", "e67e22");
        foreach (string shape in (string[])["circle", "ellipse", "polygon=6", "box,radius=0.3", "star=6", "shield"])
        {
            var filled = ColourPage($"{shape},at=0.3:0.3,size=0.4:0.2,fill-color=e67e22,color=1f4e79,width=3").Image;
            var bare = ColourPage($"{shape},at=0.3:0.3,size=0.4:0.2,fill-color=e67e22,outline=off").Image;
            var toned = ColourPage($"{shape},at=0.3:0.3,size=0.4:0.2,fill-tone=0.4,color=c0392b").Image;
            bool Any(ImageData image, (float, float, float) colour)
            {
                var planes = Planes(image);
                return Enumerable.Range(0, planes[0].Length).Any(i => IsNear((planes[0][i] / 255f, planes[1][i] / 255f, planes[2][i] / 255f), colour));
            }

            var blue = PageOptions.Colour("blue", "1f4e79");
            Check(IsNear(PixelAt(filled, 0.5f, 0.4f), orange) && Any(filled, blue) && IsNear(PixelAt(bare, 0.5f, 0.4f), orange) && !Any(bare, blue), $"{shape}: {PixelAt(filled, 0.5f, 0.4f)}, {PixelAt(bare, 0.5f, 0.4f)}");
            Check(PixelAt(toned, 0.5f, 0.4f) is var red && red.Red > red.Green + 0.1f && red.Red > 0.85f && PixelAt(filled, 0.05f, 0.05f).Red > 0.95f, $"{shape}: a part of its own colour {red}");
        }

        // A round corner is paper beyond its curve.
        var box = ColourPage("box,at=0.2:0.2,size=0.6:0.2,radius=0.5,fill-color=e67e22,outline=off").Image;
        Check(PixelAt(box, 0.205f, 0.205f).Blue > 0.9f && IsNear(PixelAt(box, 0.5f, 0.205f), orange), "round corners");
        foreach (var (bad, said) in new[] { ("circle,fill-color=1", "fill-color"), ("box,fill-tone=3", "fill-tone"), ("star=5,outline=maybe", "outline") })
        {
            Check(RefusedAs(() => ShapePipeline.Parse(bad)).Contains(said, StringComparison.Ordinal), bad);
        }
    }

    private static void ShapePicturesMeasured(Device device)
    {
        CpuOnly(device);
        var kinds = new (string Step, string Expected)[]
        {
            ("picture,at=0.1:0.4,size=0.5:0.25,colors=1f4e79:c0392b", "picture"),
            ("picture=emblem,at=0.42:0.03,size=0.16:0.1,colors=2e7d32:c9a227,cover=0.35", "emblem"),
            ("picture,at=0:0,size=0.2:0.1,colors=1f4e79:7fb0d0,cover=0.4,edge=top-left", "picture"),
            ("code=bars,at=0.6:0.75,size=0.3:0.025", "bars"), ("code=qr,at=0.7:0.05,size=0.12:0.0849", "picture code"),
            ("circle,at=0.1:0.7,size=0.2:0.1414,fill-color=e67e22,outline=off", "circle yes"), ("polygon=5,at=0.4:0.7,size=0.15:0.1,fill-color=1f4e79,color=000000,width=2", "polygon yes"),
            ("box,at=0.1:0.88,size=0.35:0.06,radius=0.3,fill-color=2e7d32,outline=off", "box yes"),
        };
        string shapes = string.Join(',', kinds.Select(k => k.Step)) + ",text,at=0.05:0.15,size=0.9:0.2,lines=rest,valign=top";
        for (int seed = 0; seed < 8; seed++)
        {
            bool arabic = seed % 2 == 1;
            // (A step's place is counted from the side the text starts at: the decoration's corner is the page's.)
            var page = ColourPage(arabic ? shapes.Replace("edge=top-left", "edge=top-right", StringComparison.Ordinal) : shapes, arabic, seed);
            using var document = DocumentFormats.Open(ShapeDocument(page), "made");
            var rows = ShapeRows(PageMeasurer.Page(document, 0), "shapes");
            string Told(MeasuredRows of) => string.Join(", ", Enumerable.Range(0, of.Count).Select(r => $"{of.Value(r, "kind")}{(of.Value(r, "shows").Or("") is { Length: > 0 } shows ? " " + shows : "")}{(of.Value(r, "filled").Or("no") == "no" ? "" : " yes")}").Order(StringComparer.Ordinal));
            string expected = string.Join(", ", kinds.Select(k => k.Expected).Order(StringComparer.Ordinal));
            Check(Told(rows) == expected, $"page {seed}: {Told(rows)}, not {expected}\n{rows}");

            // Written back: nothing left out, and the same again.
            var like = new PageLikeness(new PageSample(1, [KeyValuePair.Create("shapes", rows)]), new Random(seed), 150f / 72f) { RightToLeft = arabic };
            foreach (var (key, value) in new[] { ("width", ShapePageWidth), ("height", ShapePageHeight), ("size", 26) })
            {
                like.Page(key, value);
            }

            PageMeasures.Get("shapes").Set(rows, like);
            string back = string.Join(',', like.ShapeSteps);
            Check(like.Left.Count == 0 && back.Contains($"edge=top-{(arabic ? "right" : "left")}", StringComparison.Ordinal) && back.Contains("code=qr", StringComparison.Ordinal) && back.Contains("code=bars", StringComparison.Ordinal) && back.Contains("picture=emblem", StringComparison.Ordinal), back);
            using var again = DocumentFormats.Open(ShapeDocument(ShapesDrawn(new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["shapes"] = back, ["stroke"] = like.PageSettings.Single(p => p.Key == "stroke").Value }, arabic, seed)), "again");
            var second = ShapeRows(PageMeasurer.Page(again, 0), "shapes");
            Check(Told(second) == expected, $"page {seed} drawn again: {Told(second)}\nby {back}");
            foreach (var (kind, column, by) in new[] { ("circle", "fill", 0.03), ("box", "corner", 0.05), ("box", "fill", 0.03), ("polygon", "corners", 0), ("bars", "width", 0.01), ("picture", "x", 0.02), ("emblem", "x", 0.03), ("emblem", "width", 0.04) })
            {
                int a = Enumerable.Range(0, rows.Count).First(r => rows.Value(r, "kind") == kind), b = Enumerable.Range(0, second.Count).First(r => second.Value(r, "kind") == kind);
                Check(Math.Abs(rows.Value(a, column).Number - second.Value(b, column).Number) <= by, $"page {seed}: the {kind}'s {column} {rows.Value(a, column)}, then {second.Value(b, column)}");
            }

            // Off the page's image each is told once too: a polygon is a picture there, an emblem one or the other.
            var pixels = ShapeRows(PageMeasurer.Page(page.Image), "shapes");
            string seen = Told(pixels), alike = seen.Replace("emblem", "picture", StringComparison.Ordinal);
            Check(alike.Split(", ").Order(StringComparer.Ordinal).SequenceEqual(["bars", "circle yes", "fill yes", "picture", "picture", "picture", "picture", "picture code"]), $"page {seed} as an image: {seen}\n{pixels}");
        }
    }

    // A dark picture with the page's words between what is on it is drawn pale; one with none in it, or one they lie on, as it was.
    private static void ShapePicturesRead(Device device)
    {
        CpuOnly(device);
        string Step(string kind, double cover, double ink, params double[] lines)
        {
            var shapes = RowsBy("shapes", ShapeRow(kind, 0.3, 0.3, 0.4, 0.3, ("cover", cover), ("ink", ink), ("colour", "none"), ("saturation", 0)));
            var text = RowsBy("paragraphs", [.. lines.Select(at => ParagraphRow(0.1, at, 0.8))]);
            var like = new PageLikeness(new PageSample(1, [KeyValuePair.Create("shapes", shapes), KeyValuePair.Create("paragraphs", text)]), new Random(1), 1);
            PageMeasures.Get("shapes").Set(shapes, like);
            return like.ShapeSteps.Single();
        }

        Check(Step("emblem", 0.1, 0.98, 0.4, 0.5).Contains("tone=0.3", StringComparison.Ordinal) && Step("picture", 0.3, 0.8, 0.45).Contains("tone=0.3", StringComparison.Ordinal), Step("emblem", 0.1, 0.98, 0.4, 0.5));
        foreach (string step in (string[])[Step("emblem", 0.1, 0.98, 0.2, 0.7), Step("picture", 0.9, 0.98, 0.4), Step("picture", 0.3, 0.2, 0.4)])
        {
            Check(!step.Contains("tone", StringComparison.Ordinal), step);
        }
    }

    private static void ShapeFramedCode(Device device)
    {
        CpuOnly(device);
        for (int seed = 0; seed < 4; seed++)
        {
            var page = ColourPage("box,at=0.05:0.02,size=0.34:0.11,radius=0.15,width=1.5,lines=0,code=bars,at=0.09:0.09,size=0.18:0.022,text,at=0.07:0.03,size=0.3:0.04,lines=1,text,at=0:0.2,size=1:0.6,lines=rest,valign=top", seed % 2 == 1, seed);
            var shapes = ShapesOf(PageMeasurer.Page(page.Image), ShapeSettings.Read("shapes", PageOptions.None)).Shapes;
            Check(shapes.Count(s => s.Kind == "bars") == 1 && shapes.Count(s => s.Kind == "box") == 1 && !shapes.Any(s => s.Kind is "emblem" or "stamp"), $"page {seed}: {string.Join(' ', shapes.Select(s => s.Kind))}");

            string strokes = string.Join(',', Enumerable.Range(0, 7).Select(k => FormattableString.Invariant($"line,at={0.47 + 0.009 * k:0.####}:{0.05 + 0.004 * Math.Abs(k - 3):0.####},size=0:{0.05 - 0.006 * Math.Abs(k - 3):0.####},from=0.5:0,to=0.5:1,width=2")));
            var drawing = ColourPage($"{strokes},line,at=0:0.15,size=1:0,text,at=0:0.2,size=1:0.6,lines=rest,valign=top", seed % 2 == 1, seed);
            var told = ShapesOf(PageMeasurer.Page(drawing.Image), ShapeSettings.Read("shapes", PageOptions.None)).Shapes;
            Check(told.Count(s => s.Kind == "emblem") == 1 && told.Count(s => s.Kind is "line" or "rule") == 1, $"strokes, page {seed}: {string.Join(' ', told.Select(s => $"{s.Kind} {s.X:0},{s.Y:0} {s.Width:0}x{s.Height:0}"))}");
        }
    }
}
