// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// "files": a picture the user gives (<see cref="ShapePicture.Path"/>), or one of a folder's, picked by the seed from its
/// files in the order of their names; clear where the file says it is (a PNG's transparency). The files read last are kept, so
/// that a mark on every page is read once.
/// </summary>
internal sealed class FilePictures : IPagePicture
{
    // How many pictures are kept as read.
    private const int Kept = 8;

    private readonly Lock _lock = new();
    private readonly List<(string Path, DateTime Written, PagePictureImage Image)> _read = new(Kept);

    public string Name => PagePictures.Files;

    public string Summary => "a picture given, or one of a folder's, picked by the seed; clear where the file is";

    public void Check(ShapePicture picture) => _ = File(picture);

    public PagePictureImage? Draw(ShapePicture picture, PagePictureContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        var (image, mask) = Read(File(picture));

        // A photograph far larger than its place comes at about its size there, however it lies in it.
        float share = Math.Max(context.Width / (float)image.Width, context.Height / (float)image.Height);
        if (mask is not null || share > 0.5f)
        {
            return new PagePictureImage(image, mask);
        }

        int width = Math.Max(1, (int)MathF.Ceiling(image.Width * share)), height = Math.Max(1, (int)MathF.Ceiling(image.Height * share));
        return new PagePictureImage(new ImageData(image.Resize(image.Channels, height, width), image.Channels, height, width));
    }

    private static string File(ShapePicture picture)
    {
        ArgumentNullException.ThrowIfNull(picture);
        if (string.IsNullOrWhiteSpace(picture.Path))
        {
            throw new ArgumentException("A picture of the source 'files' names a file or a folder of pictures.", nameof(picture));
        }

        if (System.IO.File.Exists(picture.Path))
        {
            return picture.Path;
        }

        if (!Directory.Exists(picture.Path))
        {
            throw new ArgumentException($"The picture, or the folder of pictures, {picture.Path} is not there.", nameof(picture));
        }

        string[] files = [.. Directory.EnumerateFiles(picture.Path).Where(f => ImageCodecs.Extensions.Contains(Path.GetExtension(f), StringComparer.OrdinalIgnoreCase)).Order(StringComparer.Ordinal)];
        return files.Length > 0 ? files[picture.Seed % files.Length] : throw new ArgumentException($"The folder {picture.Path} has no picture ({string.Join(", ", ImageCodecs.Extensions)}).", nameof(picture));
    }

    private PagePictureImage Read(string path)
    {
        string full = Path.GetFullPath(path);
        var written = System.IO.File.GetLastWriteTimeUtc(full);
        lock (_lock)
        {
            int at = _read.FindIndex(r => r.Path == full && r.Written == written);
            if (at >= 0)
            {
                var found = _read[at];
                _read.RemoveAt(at);
                _read.Add(found);                                              // the last used stays longest
                return found.Image;
            }
        }

        PagePictureImage image;
        try
        {
            byte[] bytes = System.IO.File.ReadAllBytes(full);
            image = new PagePictureImage(ImageCodecs.Decode(bytes), ImageCodecs.DecodeAlpha(bytes));
        }
        catch (InvalidDataException e)
        {
            throw new InvalidDataException($"{full}: {e.Message}", e);
        }

        // Grey with one more channel, or the like, is no picture a page takes.
        if (image.Image.Channels is not (1 or 3))
        {
            throw new InvalidDataException($"{full}: a picture of {image.Image.Channels} channels; a page's are grey or RGB.");
        }

        lock (_lock)
        {
            if (_read.Count == Kept)
            {
                _read.RemoveAt(0);
            }

            _read.Add((full, written, image));
        }

        return image;
    }
}

/// <summary>
/// "mark": a neutral mark such as pages carry behind their text, made of the library's own shapes and letters: one of its
/// emblems with a word beside or under it, between lines, in a frame or an oval, whichever fits the place; which, by the seed.
/// Its outline is in the first of the colours asked, what stands in it and its words in the second; in two inks of its own where
/// none is asked. Its words are those given, else generic ones; nobody's mark.
/// </summary>
internal sealed class MarkPicture : IPagePicture
{
    // Generic words in two directions: a mark says one the page's fonts draw, in the page's direction.
    private static readonly string[] Words = ["OFFICE", "REPORTS", "NOTES", "LIBRARY", "PLANNING", "WORKSHOP", "مكتب", "تقارير", "مذكرات", "مكتبة", "تخطيط", "ورشة"];

    // What a mark is drawn in where no colour is asked, two inks that are not alike: a blue, a gold and a green.
    private static readonly (float Red, float Green, float Blue) Blue = (0.16f, 0.33f, 0.62f), Gold = (0.62f, 0.46f, 0.12f), Green = (0.14f, 0.45f, 0.32f);
    private static readonly ((float Red, float Green, float Blue) Main, (float Red, float Green, float Blue) Other)[] Inks = [(Blue, Gold), (Green, Gold), (Gold, Blue), (Gold, Green)];

    // A place this much wider than high, or higher than wide, holds more than an emblem.
    private const float Long = 1.25f;

    private static readonly ShapeProfile Lines = new("mark-lines", "line,from=0:0.38,to=1:0.38,width=0.8,line,from=0:0.5,to=1:0.5,width=1.6,line,from=0:0.62,to=1:0.62,width=0.8");
    private static readonly ShapeProfile Frame = new("mark-frame", "box,radius=0.18,width=1.8,box,margin=0.07,radius=0.15,width=0.7,star=6,at=0.03:0.3,size=0.14:0.4,star=6,at=0.83:0.3,size=0.14:0.4");
    private static readonly ShapeProfile Oval = new("mark-oval", "ellipse,width=1.8,ellipse,margin=0.06,width=0.7,star=5,at=0.44:0.12,size=0.12:0.2,star=5,at=0.44:0.68,size=0.12:0.2");
    private static readonly ShapeProfile Word = new("mark-word", "lettering,font-size=0.9");
    private static readonly ShapeProfile Ruled = new("mark-ruled", "lettering,at=0:0,size=1:0.72,font-size=0.9,line,at=0:0.86,size=1:0,width=1.4");

    public string Name => PagePictures.Mark;

    public string Summary => "a neutral mark of the library's own shapes and letters: an emblem, with a word beside it, under it, between lines, in a frame or an oval";

    public void Check(ShapePicture picture) => ArgumentNullException.ThrowIfNull(picture);

    public PagePictureImage? Draw(ShapePicture picture, PagePictureContext context)
    {
        ArgumentNullException.ThrowIfNull(picture);
        ArgumentNullException.ThrowIfNull(context);
        int width = context.Width, height = context.Height, size = checked(width * height), seed = picture.Seed;
        var random = new Random(PageDrawing.Mix(seed, 1));
        float smaller = Math.Min(width, height), pad = Math.Max(1, 0.02f * smaller);
        var emblems = ShapeProfiles.Choices(Ornaments.Emblems);
        var emblem = emblems[random.Next(emblems.Count)];
        int design = random.Next(4);

        // The mark's parts: the shapes, where they stand, and whether they are its words.
        var parts = new List<(IShapeProfile Shapes, float X, float Y, float Width, float Height, bool Second)>();
        float w = width - 2 * pad, h = height - 2 * pad;
        if (w >= Long * h)
        {
            // What stands beside an emblem needs the room; an oval or a frame fills any.
            switch (w >= (design == 1 ? 2.4f : 1.7f) * h || design > 1 ? design : design + 2)
            {
                case 0:                                                       // an emblem between lines
                    float gap = 0.12f * h, side = (w - h) / 2 - gap;
                    parts.Add((emblem, pad + (w - h) / 2, pad, h, h, false));
                    parts.Add((Lines, pad, pad, side, h, true));
                    parts.Add((Lines, pad + w - side, pad, side, h, true));
                    break;
                case 1:                                                       // an emblem with a word beside it
                    float from = context.RightToLeft ? pad + w - h : pad, beside = w - 1.12f * h;
                    parts.Add((emblem, from, pad, h, h, false));
                    parts.Add((Ruled, context.RightToLeft ? pad : pad + 1.12f * h, pad + 0.15f * h, beside, 0.7f * h, true));
                    break;
                case 2:
                    parts.Add((Oval, pad, pad, w, h, false));
                    parts.Add((Word, pad + 0.14f * w, pad + 0.3f * h, 0.72f * w, 0.4f * h, true));
                    break;
                default:
                    parts.Add((Frame, pad, pad, w, h, false));
                    parts.Add((Word, pad + 0.2f * w, pad + 0.2f * h, 0.6f * w, 0.6f * h, true));
                    break;
            }
        }
        else if (h >= Long * w)
        {
            // An emblem over a word.
            float high = Math.Min(w, 0.8f * h);
            parts.Add((emblem, pad + (w - high) / 2, pad, high, high, false));
            parts.Add((Ruled, pad, pad + high + 0.02f * h, w, h - high - 0.02f * h, true));
        }
        else
        {
            parts.Add((emblem, pad, pad, w, h, false));
        }

        var words = picture.Words.Count > 0 ? picture.Words : Words;
        ShapeLettering? lettering = null;
        if (context.Fonts.Count > 0)
        {
            var one = new ShapeLettering(new TextStyle(context.Fonts[0], 16) { Fallbacks = [.. context.Fonts.Skip(1)] }, null, context.RightToLeft);
            string? said = ShapeDrawing.Say(new ShapeText(new float[4], 16, [.. words], random.Next()), one);
            lettering = one with { PageText = said };
        }

        // Each colour's own layer of coverage, the words' over the emblem's.
        var (main, other) = Inks[random.Next(Inks.Length)];
        var ink = picture.Colours.Count > 0 ? picture.Colours[0] : main;
        var second = picture.Colours.Count > 1 ? picture.Colours[1] : picture.Colours.Count == 1 ? ink : other;
        using var canvas = new PageCanvas(width, height);
        var pen = Pens.Get(Pens.Ideal);
        var settings = pen.Read(PageOptions.None);
        for (int k = 0; k < parts.Count; k++)
        {
            var (shapes, x, y, wide, high, own) = parts[k];
            if (!(wide >= 1) || !(high >= 1))
            {
                continue;
            }

            float stroke = Math.Max(1f, 0.016f * Math.Min(smaller, 2 * Math.Min(wide, high)));
            var box = new ShapeContext { X = x, Y = y, Width = wide, Height = high, RightToLeft = context.RightToLeft, TextSize = 0.2f * high, LineHeight = 0.24f * high, StrokeWidth = stroke };
            var (drawn, _) = ShapesLayout.Plan(shapes.Sample(PageDrawing.Mix(seed, 10 + k)), box, PageDrawing.Mix(seed, 20 + k));
            // An emblem's outline is in the first ink, what stands in it in the second, as its words are.
            for (int d = 0; d < drawn.Count; d++)
            {
                ShapeDrawing.Draw(canvas, own || d > 0 ? canvas.Blue : canvas.Ink, [drawn[d]], pen, settings, 0, stroke, null, lettering);
            }
        }

        Span<float> under = canvas.Ink, over = canvas.Blue;
        var pixels = new float[3 * size];
        var mask = new float[size];
        for (int i = 0; i < size; i++)
        {
            float a = under[i], b = over[i], shown = a + b - a * b, first = shown > 0 ? (shown - b) / shown : 1;
            mask[i] = Math.Clamp(shown, 0, 1);
            pixels[i] = second.Red + (ink.Red - second.Red) * first;
            pixels[size + i] = second.Green + (ink.Green - second.Green) * first;
            pixels[2 * size + i] = second.Blue + (ink.Blue - second.Blue) * first;
        }

        return new PagePictureImage(new ImageData(pixels, 3, height, width), new ImageData(mask, 1, height, width));
    }
}
