// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.IO.Compression;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Measures;

// What a page is drawn with besides its ink: shapes in colours of their own, filled cells, pale marks behind the text and over
// it, pictures; as an image and as a document; and the same settings found again by the measure "shapes".
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ShapeColourGroup =
    [
        ("shapes drawn: colours of their own on lines, frames, fillings and cells, light words on the dark ones, their greys on a grey page; the document's page is the image's", ShapeColoursDrawn),
        ("shapes drawn: watermarks: a picture given, clear where its file is, a neutral mark, words, turned and tiled, behind the text and over it: no word hidden, none of their words in the page's text, one page a seed", ShapeWatermarksDrawn),
        ("shapes drawn: a page's own mark by its settings, on every layout, and none without: the page then is what it was; a bad setting is refused and named", ShapeWatermarkSettings),
        ("shapes drawn: a picture with a mask on a document's page, new or edited, in either way of saving: read back with its mask, whole after part-clear ink; a mask of more channels is refused", ShapeMaskedImages),
        ("shapes drawn: the sources of pictures pass their suite; a folder's pictures by the seed, a missing one named, a source of an app's own; a PNG's transparency at every kind and depth", ShapePictureSources),
        ("shapes drawn: watermarks, coloured shapes and filled cells measured off the document: each found as it was drawn, none invented, and the settings written back draw what measures the same", ShapeColoursMeasured),
        ("shapes drawn: the same on their images: the marks found where they are, as pale and of their hue; a plain page has none", ShapeColoursSeen),
        ("shapes drawn: on an image: a frame drawn double is one frame and no table, the strokes of a mark between lines of text are no shapes, a code whose bars run together is one", ShapeScanFaults),
    ];

    // What an argument is refused with.
    private static string RefusedAs(Action action)
    {
        try
        {
            action();
        }
        catch (ArgumentException e)
        {
            return e.Message;
        }

        return "";
    }

    // Does something with a folder of its own, gone afterwards.
    private static void InFolder(string what, Action<string> use)
    {
        string folder = TempFolder(what);
        Directory.CreateDirectory(folder);
        try
        {
            use(folder);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static RenderedPage ColourPage(string shapes, bool arabic = false, int seed = 1, params (string Key, string Value)[] more) =>
        ShapesDrawn(new Dictionary<string, string>([.. PageOptionsOf(more), KeyValuePair.Create("shapes", shapes)], StringComparer.OrdinalIgnoreCase) { ["stroke"] = "0.0769" }, arabic, seed);

    private static (float Red, float Green, float Blue) PixelAt(ImageData image, float x, float y)
    {
        int at = Math.Clamp((int)(y * image.Height), 0, image.Height - 1) * image.Width + Math.Clamp((int)(x * image.Width), 0, image.Width - 1);
        var planes = Planes(image);
        return image.Channels == 1 ? (planes[0][at] / 255f, planes[0][at] / 255f, planes[0][at] / 255f) : (planes[0][at] / 255f, planes[1][at] / 255f, planes[2][at] / 255f);
    }

    private static bool IsNear((float Red, float Green, float Blue) one, (float Red, float Green, float Blue) other, float by = 0.012f) =>
        Math.Abs(one.Red - other.Red) <= by && Math.Abs(one.Green - other.Green) <= by && Math.Abs(one.Blue - other.Blue) <= by;

    private static double DrawnBack(RenderedPage page)
    {
        using var document = DocumentFormats.Open(ShapeDocument(page), "drawn");
        var back = DocumentPageDrawers.DrawPage(document, 0, new DocumentDrawOptions { Dpi = 72 / ShapeScale }).Image;
        // (Compared as floats, which ends an image's 8-bit planes: a copy of the page's.)
        return PdfDrawDifference(new ImageData(Planes(page.Image), page.Image.Height, page.Image.Width, ImageLevels.DividedLevels), back, 32).Share;
    }

    private static void ShapeColoursDrawn(Device device)
    {
        CpuOnly(device);
        const string Shapes = "fill,at=0:0,size=1:0.05,color=c0392b,box,at=0:0.1,size=0.4:0.1,color=2e7d32,width=3,grid=4x3,at=0:0.25,size=1:0.2,heights=1,widths=1,filled=R1:C3:3.1,fill-color=1f4e79,color=7a1f1f,"
            + "line,at=0:0.5,size=1:0,color=e67e22,width=4,text,at=0:0.55,size=1:0.4,lines=rest";
        var page = ColourPage(Shapes);
        var image = page.Image;
        Check(IsNear(PixelAt(image, 0.5f, 0.02f), (0xc0 / 255f, 0x39 / 255f, 0x2b / 255f)), $"the filling: {PixelAt(image, 0.5f, 0.02f)}");
        Check(IsNear(PixelAt(image, 0.02f, 0.27f), (0x1f / 255f, 0x4e / 255f, 0x79 / 255f)) && IsNear(PixelAt(image, 0.98f, 0.38f), (0x1f / 255f, 0x4e / 255f, 0x79 / 255f)) && IsNear(PixelAt(image, 0.02f, 0.38f), (0x1f / 255f, 0x4e / 255f, 0x79 / 255f)),
            "the first row, the last column and one cell are filled");
        Check(PixelAt(image, 0.5f, 0.32f) is { Red: > 0.9f, Blue: > 0.9f }, "the others are paper");

        // Light words on the dark cells and dark ones on the paper; every region's text has both the ink and the ground it stands on.
        byte[] greens = Planes(image)[1];
        foreach (var block in page.Blocks.Where(b => b.Kind == "region" && b.Text.Length > 0 && b.Y > 0.24f * image.Height && b.Y < 0.45f * image.Height))
        {
            bool dark = block.Y < 0.29f * image.Height || block.X > 0.6f * image.Width || (block.X < 0.3f * image.Width && block.Y > 0.34f * image.Height && block.Y < 0.4f * image.Height);
            float least = 1, most = 0;
            for (int y = (int)block.Y; y < (int)(block.Y + block.Height); y++)
            {
                for (int x = (int)block.X; x < (int)(block.X + block.Width); x++)
                {
                    float green = greens[y * image.Width + x] / 255f;
                    (least, most) = (Math.Min(least, green), Math.Max(most, green));
                }
            }

            Check(dark ? most > 0.9f && least is > 0.2f and < 0.4f : least < 0.1f && most > 0.9f, $"'{block.Text}' at {block.X:0},{block.Y:0}: from {least:0.00} to {most:0.00}{(dark ? " on a dark cell" : "")}");
        }

        var named = page.Blocks.Where(b => b.Name is not null).ToList();
        Check(string.Join(' ', named.Select(b => b.Name)) == "fill box grid line" && named.All(b => b.Kind == "shape"), string.Join(' ', named));
        double share = DrawnBack(page);
        Check(share < 0.004, $"the document's page is {share:P2} off");

        // The steps of one name are one drawing; a page all of ink names none.
        var one = ColourPage("fill,at=0:0,size=0.2:0.1,color=c0392b,as=badge-1,circle,at=0.5:0.5,size=0.2:0.2,color=c0392b,box,at=0.1:0.05,size=0.3:0.2,as=badge-1");
        Check(string.Join(' ', one.Blocks.Where(b => b.Name is not null && b.Kind == "shape").Select(b => $"{b.Name}:{b.Width / one.Image.Width:0.0}")) == "badge-1:0.4 circle:0.2", string.Join(' ', one.Blocks));
        Check(ColourPage("fill,at=0:0,size=0.2:0.1,circle,at=0.5:0.5,size=0.2:0.2").Blocks.All(b => b.Name is null), "a page of ink names nothing");

        // On a grey page a colour is the grey that is as light.
        var style = ShapeStyle(false) with { Color = false, Ink = (1, 1), Margin = (0, 0), Options = PageOptionsOf(("shapes", Shapes)) };
        var grey = PageLayouts.Get("shapes").Render(new PageContent { Body = [.. ShapeLatin] }, style, 1);
        float light = 0.299f * 0xc0 / 255 + 0.587f * 0x39 / 255 + 0.114f * 0x2b / 255;
        Check(grey.Image.Channels == 1 && Math.Abs(PixelAt(grey.Image, 0.5f, 0.02f).Red - light) < 0.01f && DrawnBack(grey) < 0.004, $"the grey page: {PixelAt(grey.Image, 0.5f, 0.02f)}, {light}");
        foreach (var (bad, said) in new[] { ("box,color=red", "color"), ("grid=2x2,filled=R0", "filled"), ("grid=2x2,filled=X", "filled"), ("grid=2x2,fill-color=12345", "fill-color"), ("box,as=a b", "as"), ("watermark=words,tiles=3", "tiles"), ("watermark=sign", "watermark"), ("watermark,source=none", "source") })
        {
            Check(RefusedAs(() => ShapePipeline.Parse(bad)).Contains(said, StringComparison.Ordinal), bad);
        }
    }

    // A picture of a disc and a bar on a clear ground, as a file.
    private static string MarkFile(string folder, string name, (byte Red, byte Green, byte Blue) disc)
    {
        const int Width = 60, Height = 30;
        var rows = new byte[Height * (1 + 4 * Width)];
        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                bool on = (x - 15) * (x - 15) + (y - 15) * (y - 15) < 196, bar = x is >= 35 and < 58 && y is >= 10 and < 20;
                var (red, green, blue) = on ? disc : bar ? ((byte)30, (byte)60, (byte)160) : ((byte)0, (byte)0, (byte)0);
                (byte, byte, byte, byte) pixel = (red, green, blue, (byte)(on ? 255 : bar ? 128 : 0));
                (rows[y * (1 + 4 * Width) + 1 + 4 * x], rows[y * (1 + 4 * Width) + 2 + 4 * x], rows[y * (1 + 4 * Width) + 3 + 4 * x], rows[y * (1 + 4 * Width) + 4 + 4 * x]) = pixel;
            }
        }

        string path = Path.Combine(folder, name);
        File.WriteAllBytes(path, PngOf(Width, Height, 8, 6, rows));
        return path;
    }

    // A PNG of rows as they are filtered (each with its filter's byte), and chunks of its own before its data.
    private static byte[] PngOf(int width, int height, int depth, int colour, byte[] rows, params (string Name, byte[] Data)[] chunks)
    {
        using var png = new MemoryStream();
        png.Write([0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        void Chunk(string name, byte[] data)
        {
            Span<byte> four = stackalloc byte[4];
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(four, data.Length);
            png.Write(four);
            png.Write(System.Text.Encoding.ASCII.GetBytes(name));
            png.Write(data);
            png.Write(new byte[4]);                                              // (the check sum is not looked at)
        }

        var head = new byte[13];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(head, width);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(head.AsSpan(4), height);
        (head[8], head[9]) = ((byte)depth, (byte)colour);
        Chunk("IHDR", head);
        foreach (var (name, data) in chunks)
        {
            Chunk(name, data);
        }

        using var packed = new MemoryStream();
        using (var deflate = new ZLibStream(packed, CompressionLevel.Fastest, leaveOpen: true))
        {
            deflate.Write(rows);
        }

        Chunk("IDAT", packed.ToArray());
        Chunk("IEND", []);
        return png.ToArray();
    }

    private static void ShapeWatermarksDrawn(Device device)
    {
        CpuOnly(device);
        InFolder("marks", ShapeWatermarksDrawnIn);
    }

    private static void ShapeWatermarksDrawnIn(string folder)
    {
        string file = MarkFile(folder, "mark.png", (200, 30, 40));
        const string Text = "text,at=0:0,size=1:1,lines=rest,valign=top";
        foreach (bool arabic in new[] { false, true })
        {
            var plain = ColourPage(Text, arabic);
            foreach (string mark in (string[])["watermark=picture,at=0.1:0.02,size=0.8:0.3,tone=0.15", "watermark=mark,at=0.1:0.02,size=0.8:0.3,tone=0.15,color=1f6f4e", "watermark=words,at=0.1:0.02,size=0.8:0.4,turn=35,tone=0.2",
                         "watermark=words,tiles=6x4,turn=30,tone=0.15", "watermark=picture,at=0.1:0.02,size=0.8:0.3,turn=20,tone=0.15", "watermark=mark,at=0.1:0.02,size=0.5:0.4,tiles=2x2,tone=0.1"])
            {
                foreach (bool over in new[] { false, true })
                {
                    string step = mark + (over ? ",over=on" : ""), where = $"{step}{(arabic ? ", right to left" : "")}";
                    var page = ColourPage($"{step},{Text}", arabic, 1, ("watermark-pictures", file));
                    Check(page.Text == plain.Text, $"{where}: the page's text is its own");
                    var own = page.Blocks.Where(b => b.Kind == "mark").ToList();
                    Check(own is [{ Name: "watermark", Text: "" } only] && only.Width > 0.2f * page.Image.Width && page.Blocks.Where(b => b.Kind != "mark").Select(b => b with { Name = null }).SequenceEqual(plain.Blocks), $"{where}: {string.Join(' ', own)}");

                    // Behind the text a pixel only darkens, and ink stays ink; over it ink is lighter by what the mark covers, no more.
                    float[] before = Grey(plain.Image), after = Grey(page.Image);
                    int marked = 0, lost = 0, lighter = 0;
                    for (int i = 0; i < before.Length; i++)
                    {
                        marked += before[i] > 0.9f && after[i] < before[i] - 0.02f ? 1 : 0;
                        lost += before[i] < 0.1f && after[i] > 0.4f ? 1 : 0;
                        lighter += !over && after[i] > before[i] + 0.006f ? 1 : 0;
                    }

                    Check(marked > 0.004 * before.Length && lost == 0 && lighter == 0, $"{where}: {marked} marked, {lost} of the ink lost, {lighter} lighter");
                    Check(SamePage(page, ColourPage($"{step},{Text}", arabic, 1, ("watermark-pictures", file))), $"{where}: the same page again");
                    double share = DrawnBack(page);
                    Check(share < 0.004, $"{where}: the document's page is {share:P2} off");
                }
            }
        }

        // The picture given is as it is where it shows, as much of it as makes it as dark as asked, and nothing of its clear ground.
        var given = ColourPage("watermark=picture,at=0.1:0.1,size=0.8:0.4,tone=0.2", false, 1, ("watermark-pictures", file)).Image;
        var (red, green, blue) = PixelAt(given, 0.3f, 0.3f);
        Check(red > 0.9f && green < 0.85f && Math.Abs(green - blue) < 0.06f && PixelAt(given, 0.52f, 0.12f) is { Red: > 0.99f, Green: > 0.99f }, $"the disc {(red, green, blue)}, beside it {PixelAt(given, 0.52f, 0.12f)}");
        var tinted = PixelAt(ColourPage("watermark=picture,at=0.1:0.1,size=0.8:0.4,tone=0.2,color=2040c0,tint=on", false, 1, ("watermark-pictures", file)).Image, 0.3f, 0.3f);
        Check(tinted.Blue > tinted.Red + 0.1f, $"printed in one colour: {tinted}");
        var strong = PixelAt(ColourPage("watermark=picture,at=0.1:0.1,size=0.8:0.4,tone=1", false, 1, ("watermark-pictures", file)).Image, 0.3f, 0.3f);
        Check(IsNear(strong, (200 / 255f, 30 / 255f, 40 / 255f), 0.02f), $"no darker than it is: {strong}");
    }

    private static void ShapeWatermarkSettings(Device device)
    {
        CpuOnly(device);
        foreach (string layout in (string[])["letter", "plain", "shapes"])
        {
            var style = TestPageStyle() with { Vectors = true, Options = PageOptionsOf(("shapes", "none")) };
            PageStyle With(params (string Key, string Value)[] more) => style with { Options = PageOptionsOf([("shapes", "none"), .. more]) };
            RenderedPage Page(PageStyle of, int seed) => PageLayouts.Get(layout).Render(EnglishLetter, of, seed);
            int marked = 0;
            for (int seed = 0; seed < 12; seed++)
            {
                var plain = Page(style, seed);
                Check(SamePage(plain, Page(With(("watermark", "0")), seed)) && plain.Blocks.All(b => b.Name is null), $"{layout} {seed}: no mark, the page as it was");
                var page = Page(With(("watermark", "0.5"), ("watermark-words", "NORTH OFFICE")), seed);
                bool has = page.Blocks.Any(b => b.Kind == "mark");
                marked += has ? 1 : 0;
                Check(page.Text == plain.Text && (has || SamePage(plain, page)), $"{layout} {seed}: its text is its own");
            }

            Check(marked is >= 2 and <= 10, $"{layout}: {marked} of 12 pages marked at a chance of a half");
            Check(DrawnBack(Page(With(("watermark", "1"), ("watermark-shapes", "watermark-words|watermark-tiles")), 3)) < 0.004, $"{layout}: the document's page");
        }

        Check(RefusedAs(() => PageLayouts.Get("plain").Render(EnglishLetter, TestPageStyle() with { Options = PageOptionsOf(("watermark", "often")) }, 1)).Contains("watermark", StringComparison.Ordinal), "a chance");
    }

    private static void ShapeMaskedImages(Device device)
    {
        CpuOnly(device);
        var picture = new ImageData([.. Enumerable.Repeat(0.8f, 16), .. Enumerable.Repeat(0.2f, 16), .. Enumerable.Repeat(0.2f, 16)], 3, 4, 4);
        var mask = new ImageData([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0.6f, 0.6f, 0, 0, 0.6f, 0.6f], 1, 4, 4);
        void Draw(IDocumentPageBuilder page)
        {
            page.Path(ShapeFill(0, 0, 30, 30, DocumentColour.Black.WithAlpha(0.25f)));
            page.Image(picture, mask, new DocumentBox(40, 20, 40, 40), DocumentImageEncoding.Flate);
        }

        byte[] made = ShapeDocument(builder => Draw(builder.AddPage(100, 100))), blank = ShapeDocument(builder => builder.AddPage(100, 100));
        using var source = PdfEditOpen(blank, "blank");
        foreach (var (where, bytes) in new[] { ("written", made), ("edited", PdfEditSave(source, e => Draw(e.Overlay(0)), DocumentSaveMode.Incremental)), ("written anew", PdfEditSave(source, e => Draw(e.Overlay(0)), DocumentSaveMode.Rewrite)) })
        {
            using var document = DocumentFormats.Open(bytes, where);
            var image = document.ReadPage(0, DocumentParts.All).Images.Single();
            Check(image.Mask() is { } read && read.Pixels.Zip(mask.Pixels).All(p => Math.Abs(p.First - p.Second) < 0.003f) && image.Alpha == 1, $"{where}: the mask, the picture {image.Alpha} of itself");
            var drawn = DocumentPageDrawers.DrawPage(document, 0, new DocumentDrawOptions { Dpi = 72 }).Image;
            Check(IsNear(PixelAt(drawn, 0.45f, 0.3f), (1, 1, 1)) && IsNear(PixelAt(drawn, 0.75f, 0.25f), (0.8f, 0.2f, 0.2f)) && IsNear(PixelAt(drawn, 0.75f, 0.55f), (0.88f, 0.52f, 0.52f)),
                $"{where}: {PixelAt(drawn, 0.45f, 0.3f)}, {PixelAt(drawn, 0.75f, 0.25f)}, {PixelAt(drawn, 0.75f, 0.55f)}");
        }

        Check(RefusedAs(() => ShapeDocument(builder => builder.AddPage(100, 100).Image(picture, picture, new DocumentBox(0, 0, 10, 10), DocumentImageEncoding.Auto))).Contains("one channel", StringComparison.Ordinal), "a mask of three channels");
    }

    // A source an app registers: a square of one grey.
    private sealed class SquarePicture : IPagePicture
    {
        public string Name => "test-square";

        public string Summary => "a square of one grey";

        public void Check(ShapePicture picture)
        {
        }

        public PagePictureImage? Draw(ShapePicture picture, PagePictureContext context) => new(new ImageData([.. Enumerable.Repeat(0.25f, 16)], 1, 4, 4));
    }

    private static void ShapePictureSources(Device device)
    {
        CpuOnly(device);
        InFolder("sources", ShapePictureSourcesIn);
    }

    private static void ShapePictureSourcesIn(string folder)
    {
        string first = MarkFile(folder, "a.png", (200, 30, 40)), second = MarkFile(folder, "b.png", (30, 160, 60));
        Conformance.CheckPagePicture(PagePictures.Mark, pictures: [.. Enumerable.Range(0, 6).Select(k => new ShapePicture(PagePictures.Mark, 0, 0, 1, 1) { Seed = 31 * k, Words = k % 2 == 0 ? [] : ["NORTH OFFICE"], Colours = k % 3 == 0 ? [] : [(0.1f, 0.4f, 0.6f)] })],
            fonts: [SubsetFace()]).ThrowIfFailed();
        Conformance.CheckPagePicture(PagePictures.Files, pictures: [new ShapePicture(PagePictures.Files, 0, 0, 1, 1) { Path = first }, new ShapePicture(PagePictures.Files, 0, 0, 1, 1) { Path = folder, Seed = 7 }]).ThrowIfFailed();
        var files = PagePictures.Get(PagePictures.Files);
        float Red(int seed) => files.Draw(new ShapePicture(PagePictures.Files, 0, 0, 1, 1) { Path = folder, Seed = seed }, new PagePictureContext(60, 30))!.Image.Pixels[15 * 60 + 15];
        Check(Math.Abs(Red(0) - 200 / 255f) < 0.01f && Math.Abs(Red(1) - 30 / 255f) < 0.01f && Red(2) == Red(0), $"by the seed: {Red(0)}, {Red(1)}, {Red(2)}");
        Check(RefusedAs(() => files.Check(new ShapePicture(PagePictures.Files, 0, 0, 1, 1) { Path = second + ".gone" })).Contains("b.png.gone", StringComparison.Ordinal), "a missing file is named");
        Check(RefusedAs(() => files.Check(new ShapePicture(PagePictures.Files, 0, 0, 1, 1))).Contains("names a file", StringComparison.Ordinal), "no file");

        PagePictures.Register(new SquarePicture());
        try
        {
            var drawn = PixelAt(ColourPage("watermark,source=test-square,at=0.2:0.2,size=0.6:0.6,tone=0.75").Image, 0.5f, 0.5f);
            Check(IsNear(drawn, (0.25f, 0.25f, 0.25f)), $"an app's source: {drawn}");
        }
        finally
        {
            Check(PagePictures.Unregister("test-square"), "taken back");
        }

        // How much a PNG's pixels show, by the alpha beside them, a palette's entries or one clear colour, whole pixels a byte or less.
        static string Shown(byte[] png) => ImageCodecs.DecodeAlpha(png) is { } alpha ? $"{alpha.Channels}x{alpha.Height}x{alpha.Width}: {string.Join(' ', alpha.Pixels.Select(v => v.ToString("0.##", CultureInfo.InvariantCulture)))}" : "all";
        var cases = new (byte[] Png, string Expected)[]
        {
            (PngOf(2, 2, 8, 6, [0, 1, 2, 3, 0, 1, 2, 3, 255, 0, 1, 2, 3, 51, 1, 2, 3, 102]), "1x2x2: 0 1 0.2 0.4"),
            (PngOf(2, 1, 8, 4, [0, 9, 255, 9, 0]), "1x1x2: 1 0"),
            (PngOf(1, 1, 16, 6, [0, 0, 0, 0, 0, 0, 0, 128, 0]), "1x1x1: 0.5"),
            (PngOf(4, 1, 2, 3, [0, 0b00011011], ("PLTE", [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]), ("tRNS", [0, 51])), "1x1x4: 0 0.2 1 1"),
            (PngOf(3, 1, 8, 0, [0, 7, 8, 7], ("tRNS", [0, 7])), "1x1x3: 0 1 0"),
            (PngOf(2, 1, 8, 2, [0, 1, 2, 3, 1, 2, 4], ("tRNS", [0, 1, 0, 2, 0, 3])), "1x1x2: 0 1"),
            (PngOf(2, 1, 8, 2, [0, 1, 2, 3, 1, 2, 4]), "all"),
        };
        foreach (var (png, expected) in cases)
        {
            Check(Shown(png) == expected, $"{Shown(png)}, not {expected}");
        }

        Check(ImageCodecs.Decode(cases[0].Png) is { Channels: 3 } colours && Math.Abs(colours.Pixels[0] - 1 / 255f) < 1e-6f, "the pixels as before");
    }

    // The hue a colour has at its full strength, as a watermark's is told.
    private static string HueOf(string hex)
    {
        var (red, green, blue) = PageOptions.Colour("a colour", hex);
        return new ShapeColour(red, green, blue).Named(ShapesAlone.Grey).Hue;
    }

    private static readonly string[] ShapeHues = ["c0392b", "1f4e79", "2e7d32", "8e44ad", "b8860b", "16808c"];

    // A page drawn at random of a mark, a filled table, a coloured frame, line and bar, with what the measure should say of each.
    private static (string Steps, bool Arabic, Dictionary<string, string> Expected) ColouredShapes(int seed)
    {
        var random = new Random(seed);
        bool arabic = seed % 2 == 1;
        string Hue() => ShapeHues[random.Next(ShapeHues.Length)];
        string F(double value) => value.ToString("0.###", CultureInfo.InvariantCulture);
        var expected = new Dictionary<string, string>(StringComparer.Ordinal);
        var steps = new List<string>();
        string hue = Hue(), tone = F(0.1 + 0.15 * random.NextDouble());
        bool over = random.Next(2) == 1;
        switch (seed % 4)
        {
            case 0:
                steps.Add($"watermark=mark,at=0.2:0.3,size=0.6:0.3,color={hue},tone={tone}");
                expected["watermark"] = $"picture {HueOf(hue)} 0 -x-";
                break;
            case 1:
                steps.Add($"watermark=words,at=0.1:0.2,size=0.8:0.5,turn=40,color={hue},tone={tone}");
                expected["watermark"] = $"words {HueOf(hue)} 40 -x-";
                break;
            case 2:
                steps.Add($"watermark=words,tiles=7x4,turn=30,color={hue},tone={tone}");
                expected["watermark"] = $"words {HueOf(hue)} 30 7x4";
                break;
            default:
                over = false;                                                    // this page has none
                break;
        }

        if (over)
        {
            steps[0] += ",over=on";
        }

        if (expected.Count > 0)
        {
            expected["watermark"] += over ? " over" : " behind";
        }

        // Cells from the start side, as a step says them, and from the left, as the measure does.
        string fill = Hue(), line = Hue(), filled = (string[])["R1", "R1:R3:R5", "R1:C1", "2.2", "C3"] is var kinds ? kinds[random.Next(kinds.Length)] : "";
        steps.Add($"grid=5x3,at=0:0.05,size=1:0.18,heights=1,widths=1,filled={filled},fill-color={fill},color={line}");
        expected["grid"] = $"{HueOf(line)} part {HueOf(fill)} {(arabic ? filled switch { "R1:C1" => "R1:C3", "C3" => "C1", _ => filled } : filled)}";
        string frame = Hue(), bar = Hue();
        steps.Add($"box,at=0.05:0.75,size=0.4:0.1,color={frame},width=2");
        expected["box"] = $"{HueOf(frame)} no none -";
        steps.Add($"fill,at=0:0.94,size=1:0.03,color={bar}");
        expected["fill"] = $"- yes {HueOf(bar)} -";
        steps.Add("text,at=0:0.27,size=1:0.4,lines=rest,valign=top");
        return (string.Join(',', steps), arabic, expected);
    }

    // What the measure says of the shapes a page was drawn with, by kind.
    private static Dictionary<string, string> ColoursOf(MeasuredRows rows)
    {
        var found = new Dictionary<string, string>(StringComparer.Ordinal);
        for (int r = 0; r < rows.Count; r++)
        {
            string kind = rows.Value(r, "kind").Word;
            string said = kind == "watermark"
                ? string.Create(CultureInfo.InvariantCulture, $"{rows.Value(r, "shows").Or("-")} {rows.Value(r, "colour").Or("-")} {Math.Round(rows.Value(r, "turn").Number)} {(rows.Value(r, "rows") is { IsNumber: true } down ? $"{down.Number}x{rows.Value(r, "columns").Number}" : "-x-")} {(rows.Value(r, "over").Or("") == "yes" ? "over" : "behind")}")
                : $"{rows.Value(r, "colour").Or("-")} {rows.Value(r, "filled").Or("-")} {rows.Value(r, "fill-colour").Or("none")} {rows.Value(r, "filled-cells").Or("-")}";
            found[found.ContainsKey(kind) ? $"{kind} {r}" : kind] = said;
        }

        return found;
    }

    private static string Said(Dictionary<string, string> shapes) => string.Join("; ", shapes.OrderBy(s => s.Key, StringComparer.Ordinal).Select(s => $"{s.Key}: {s.Value}"));

    private static void ShapeColoursMeasured(Device device)
    {
        CpuOnly(device);
        var problems = new List<string>();
        var gate = new Lock();
        Parallel.For(0, 24, seed =>
        {
            var (steps, arabic, expected) = ColouredShapes(seed);
            using var document = DocumentFormats.Open(ShapeDocument(ColourPage(steps, arabic, seed)), "made");
            var rows = ShapeRows(PageMeasurer.Page(document, 0), "shapes", ShapesAlone.Options);
            var found = ColoursOf(rows);

            // Written back as settings, drawn and measured again: the same shapes at the same places, as dark and as strong.
            var like = new PageLikeness(new PageSample(1, [KeyValuePair.Create("shapes", rows)]), new Random(seed), 150f / 72f) { RightToLeft = arabic };
            foreach (var (key, value) in new[] { ("width", ShapePageWidth), ("height", ShapePageHeight), ("size", 26) })
            {
                like.Page(key, value);
            }

            PageMeasures.Get("shapes").Set(rows, like);
            string back = string.Join(',', like.ShapeSteps);
            var options = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["shapes"] = back, ["stroke"] = like.PageSettings.Single(p => p.Key == "stroke").Value };
            using var again = DocumentFormats.Open(ShapeDocument(ShapesDrawn(options, arabic, seed)), "again");
            var second = ShapeRows(PageMeasurer.Page(again, 0), "shapes", ShapesAlone.Options);
            var apart = new List<string>();
            foreach (var (column, by) in new[] { ("x", 0.012), ("y", 0.012), ("width", 0.02), ("height", 0.02), ("ink", 0.03), ("saturation", 0.05), ("fill", 0.02), ("fill-saturation", 0.04) })
            {
                for (int r = 0; r < Math.Min(rows.Count, second.Count); r++)
                {
                    // (The words of a mark drawn again are others than the first's, and so is their place in its box.)
                    if (rows.Value(r, column) is { IsNumber: true } one && (rows.Value(r, "kind").Word != "watermark" || column is "ink" or "saturation") && second.Value(r, column) is var other && !(other.IsNumber && Math.Abs(other.Number - one.Number) <= by))
                    {
                        apart.Add($"{rows.Value(r, "kind")} {column} {one} then {other}");
                    }
                }
            }

            lock (gate)
            {
                if (Said(found) != Said(expected))
                {
                    problems.Add($"page {seed}: {Said(found)}\n    drawn: {Said(expected)}");
                }

                if (Said(ColoursOf(second)) != Said(expected) || apart.Count > 0 || like.Left.Count > 0)
                {
                    problems.Add($"page {seed} drawn again: {Said(ColoursOf(second))} {string.Join(", ", apart)} {string.Join(", ", like.Left)}\n    by {back}\n    not {Said(expected)}");
                }
            }
        });
        Check(problems.Count == 0, string.Join("\n  ", problems.Take(8)));

        // A mark of two hues says so, and is drawn again in two; a file that says less than this one is drawn all the same.
        InFolder("two", folder =>
        {
            string file = MarkFile(folder, "two.png", (210, 150, 20));
            using var two = DocumentFormats.Open(ShapeDocument(ColourPage("watermark=picture,at=0.1:0.2,size=0.8:0.4,tone=0.05,text,at=0:0,size=1:1,lines=rest", false, 1, ("watermark-pictures", file))), "two");
            var several = ShapeRows(PageMeasurer.Page(two, 0), "shapes", ShapesAlone.Options);
            Check(several.Count == 1 && several.Value(0, "colour").Word == "several" && Math.Abs(several.Value(0, "ink").Number - 0.05) < 0.011, several.ToString());
        });
    }

    private static void ShapeColoursSeen(Device device)
    {
        CpuOnly(device);
        int marks = 0, found = 0, hues = 0, invented = 0;
        var problems = new List<string>();
        var gate = new Lock();
        Parallel.For(0, 24, seed =>
        {
            var (steps, arabic, expected) = ColouredShapes(seed);
            if (seed % 4 is 1 or 2)
            {
                return;                                                          // words across a page are told off a document alone
            }

            var page = ColourPage(steps, arabic, seed);
            var rows = ShapeRows(PageMeasurer.Page(page.Image), "shapes", ShapesAlone.Options);
            int[] own = [.. Enumerable.Range(0, rows.Count).Where(r => rows.Value(r, "kind").Word == "watermark")];
            lock (gate)
            {
                if (seed % 4 == 3)
                {
                    invented += own.Length;
                    return;
                }

                marks++;
                var block = page.Blocks.Single(b => b.Kind == "mark");
                if (own.Length == 1 && Math.Abs(rows.Value(own[0], "x").Number + rows.Value(own[0], "width").Number / 2 - (block.X + block.Width / 2) / ShapePageWidth) < 0.05)
                {
                    found++;
                    string hue = expected["watermark"].Split(' ')[1], said = rows.Value(own[0], "colour").Or("-");
                    hues += said == hue ? 1 : 0;
                    problems.Add($"page {seed}: {said} {rows.Value(own[0], "ink")}, drawn {hue}");
                }
                else
                {
                    problems.Add($"page {seed}: {own.Length} marks");
                }
            }
        });
        string all = $"{found} of {marks} marks found, {hues} of their hue, {invented} invented\n  {string.Join("\n  ", problems)}";
        Console.WriteLine($"  on images: {all.Split('\n')[0]}");
        Check(marks == 6 && found >= 5 && hues >= found - 1 && invented == 0, all);
    }

    private static void ShapeScanFaults(Device device)
    {
        CpuOnly(device);

        // A frame of two lines a stroke apart: a box, whichever sides of the inner one are drawn, and no table of narrow columns.
        foreach (string inner in (string[])["", ",sides=top:end", ",sides=bottom:start"])
        {
            foreach (string outer in (string[])["", ",sides=top:end", ",sides=bottom:start"])
            {
                if (inner == outer && inner.Length > 0)
                {
                    continue;
                }

                var page = ColourPage($"box,at=0.05:0.02,size=0.32:0.12,width=1.7{outer},box,at=0.0535:0.0225,size=0.313:0.115,width=1.7{inner},text,at=0:0.2,size=1:0.6,lines=rest");
                var shapes = ShapesOf(PageMeasurer.Page(page.Image)).Shapes;
                Check(shapes.All(s => s.Kind == "box") && shapes.Count is 1 or 2, $"{outer}{inner}: {string.Join(' ', shapes.Select(s => $"{s.Kind} {s.Sides} {s.Columns?.Length - 1}"))}");
            }
        }

        // A broad pale mark behind close lines of text: the mark, and no small area of its strokes.
        for (int seed = 0; seed < 6; seed++)
        {
            var page = ColourPage($"watermark=words,words=NORTH,at=0.05:0.1,size=0.9:0.4,tone=0.2,text,at=0:0,size=1:0.7,lines=rest,valign=top", seed % 2 == 1, seed);
            var shapes = ShapesOf(PageMeasurer.Page(page.Image)).Shapes;
            Check(shapes.Any(s => s.Kind == "watermark") && shapes.All(s => s.Kind == "watermark"), $"page {seed}: {string.Join(' ', shapes.Select(s => $"{s.Kind} {s.X:0},{s.Y:0} {s.Width:0}x{s.Height:0}"))}");
        }

        // A code: bars of one height, some of them run together to blocks.
        const int Width = 1240, Height = 1754;
        var pixels = Enumerable.Repeat(1f, Width * Height).ToArray();
        var random = new Random(4);
        for (int x = 120, bar = 0; x < 400; bar++)
        {
            int wide = bar % 9 == 4 ? 34 : 2 + random.Next(4);
            for (int y = 200; y < 240; y++)
            {
                pixels.AsSpan(y * Width + x, wide).Clear();
            }

            x += wide + 3 + random.Next(4);
        }

        var code = ShapesOf(PageMeasurer.Page(new ImageData(pixels, 1, Height, Width))).Shapes;
        // (The few bars before the first block are too few to be told as such.)
        Check(code is [{ Kind: "bars" } one] && Math.Abs(one.X - 120) < 30 && one.Width > 240 && Math.Abs(one.Height - 40) < 5, string.Join(' ', code.Select(s => $"{s.Kind} {s.X:0},{s.Y:0} {s.Width:0}x{s.Height:0}")));
    }
}
