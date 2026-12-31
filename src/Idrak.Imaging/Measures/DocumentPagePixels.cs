// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>
/// A document's page as the measures see it: whether it is an image (a scan), drawn by software, an image with something
/// painted over it, or blank, and its pixels: a scan's as stored, any other page's drawn.
/// </summary>
internal static class DocumentPagePixels
{
    // The page is looked at in this many cells a side to say how much of it images cover.
    private const int Cells = 64;

    // A colour from this light on is the paper's.
    private const float White = 0.98f;

    // How an image is looked at for writing: at this resolution, no more pixels than this a side; fewer letters are none.
    private const float LookedAtDpi = 100, LookedAtSide = 2000;
    private const int FewestLetters = 15;

    // How far an image's edges may lie inside the page's and the page still be that image: a share of the page's side.
    private const float Margin = 0.02f;

    /// <summary>The page <paramref name="content"/>, its pixels made in <paramref name="memory"/>'s room (null: at once).</summary>
    public static MeasuredPage Page(DocumentPage content, PageMeasurerOptions options, PixelMemory.Page? memory, IDocument? document = null)
    {
        ArgumentNullException.ThrowIfNull(content);
        if (!(content.Width > 0) || !(content.Height > 0))
        {
            return new MeasuredPage(MeasuredPageSource.Blank, content) { Document = document };
        }

        var (source, over, covers) = Source(content, options, memory);
        if (source == MeasuredPageSource.Scan && content.Images.Where(i => !i.Box.IsEmpty).ToList() is [var image] && IsPage(image, content))
        {
            if (memory is not null)
            {
                memory.Size = (long)image.PixelWidth * image.PixelHeight;
            }

            return new MeasuredPage(source, content, () => memory is null ? image.Decode() : memory.Take(image.Decode))
            {
                PixelsPerPoint = image.PixelWidth / image.Box.Width, Stored = new StoredPageImage(image.Encoding, image.PixelWidth, image.PixelHeight, image.Bytes), PaintedFrom = over,
                Covers = covers, Document = document,
            };
        }

        float scale = (source is MeasuredPageSource.Scan or MeasuredPageSource.Mixed ? ImageDpi(content, options) : options.Dpi) / 72f;
        var drawing = new DocumentDrawOptions { PixelsPerPoint = scale };
        if (memory is not null)
        {
            memory.Size = (long)(content.Width * scale) * (long)(content.Height * scale);
        }

        ImageData Draw() => DocumentPageDrawers.Draw(content, drawing).Image;
        return new MeasuredPage(source, content, () => memory is null ? Draw() : memory.Take(Draw)) { PixelsPerPoint = scale, PaintedFrom = over, Covers = covers, Document = document };
    }

    // What the page's marks are, the place in its content what shows starts from, and the images that hide what is under them.
    // The page is an image where images cover enough of it and hide what is painted under them; with nothing painted at all
    // they are the page however they are stored (in strips, layers, behind a mask, as a stencil). A pale picture over a drawn
    // page (a watermark) hides nothing of it.
    private static (MeasuredPageSource Source, int From, IReadOnlyList<(DocumentBox Box, int Order)> Covers) Source(DocumentPage page, PageMeasurerOptions options, PixelMemory.Page? memory)
    {
        var images = page.Images.Where(i => Opacity(i, page) > 0).ToList();
        var marks = page.Runs.Where(r => IsPainted(r, page)).Select(r => (r.Box, r.Order)).Concat(page.Paths.Where(Marks).Select(p => (Box: p.Bounds(), p.Order))).Concat(page.Shadings.Select(s => (page.Box, s.Order))).ToList();
        bool annotated = page.Annotations.Any(a => Shows(a, page)), covered = Covered(images, page, options.ImageShare);
        if (covered && marks.Count > 0)
        {
            images = [.. images.Where(i => Hides(i, page, options.ImageCover))];
            covered = Covered(images, page, options.ImageShare);
        }

        if (!covered)
        {
            return (marks.Count > 0 || annotated || page.Images.Count > 0 ? MeasuredPageSource.Drawn : MeasuredPageSource.Blank, 0, []);
        }

        // Each mark by its own place: a caption beside a picture painted after it lies under none.
        List<(DocumentBox Box, int Order)> covers = [.. images.Select(i => (i.Box, i.Order))];
        var seen = new MeasuredPage(MeasuredPageSource.Mixed, page) { Covers = covers };
        int from = marks.Where(m => seen.Shows(m.Box, m.Order)).Select(m => m.Order).DefaultIfEmpty(-1).Min();
        bool Holds() => HoldsWriting(images, seen, options.ImageWriting);
        var source = from < 0 && !annotated ? MeasuredPageSource.Scan
            : (memory is null ? Holds() : memory.Meanwhile(images.Sum(i => (long)i.PixelWidth * i.PixelHeight), Holds)) ? MeasuredPageSource.Mixed : MeasuredPageSource.Drawn;
        return (source, from >= 0 ? from : images.Max(i => i.Order) + 1, covers);
    }

    // Whether the page's writing is in the images over it, and not painted on them: a scan with a stamp's text over it, or
    // under a layer of its own text, against a page set on a letterhead or a picture. The images are looked at alone.
    private static bool HoldsWriting(IReadOnlyList<DocumentImage> images, MeasuredPage page, double share)
    {
        var content = page.Content!;
        float scale = Math.Min(LookedAtDpi / 72f, LookedAtSide / Math.Max(content.Width, content.Height));
        var alone = new DocumentPage(content.Index, content.Width, content.Height) { Images = images, Clips = content.Clips, Groups = content.Groups, SoftMasks = content.SoftMasks };
        var picture = new MeasuredPage(MeasuredPageSource.Image, null, () => DocumentPageDrawers.Draw(alone, new DocumentDrawOptions { PixelsPerPoint = scale, Colour = DocumentDrawColour.Grey }).Image);
        var letters = PageLines.LettersIn(picture);
        double painted = 0, over = 0;
        foreach (var run in Shown(page))
        {
            int count = run.Text.Count(c => !char.IsWhiteSpace(c));
            painted += count;
            if (count > 0 && !run.Box.IsEmpty)
            {
                // Its place holds writing of the picture's too: letters standing in it, about as many as it is letters wide.
                float x0 = run.Box.X * scale, y0 = run.Box.Y * scale, x1 = run.Box.Right * scale, y1 = run.Box.Bottom * scale;
                double wide = letters.Where(l => (l.Top + l.Bottom) / 2 >= y0 && (l.Top + l.Bottom) / 2 <= y1).Sum(l => Math.Max(0, Math.Min(l.End, x1) - Math.Max(l.Left, x0)));
                over += wide >= 0.4 * (x1 - x0) ? count : 0;
            }
        }

        return letters.Count >= FewestLetters && (letters.Count >= share * painted || over >= 0.5 * painted);
    }

    /// <summary>
    /// The colour most of a drawn page has under its text: white where nothing painted over half of it says otherwise, else
    /// that of its large areas and pictures, looked at without the text; null when a picture of them cannot be read.
    /// </summary>
    public static (int Red, int Green, int Blue)? Ground(DocumentPage page)
    {
        const float Side = 64;
        const double LargeArea = 0.05, LargePicture = 0.6;
        double all = (double)page.Width * page.Height;
        double Area(DocumentBox box) => Math.Max(0, Math.Min(box.Right, page.Width) - Math.Max(box.X, 0)) * Math.Max(0, Math.Min(box.Bottom, page.Height) - Math.Max(box.Y, 0)) / Math.Max(1e-6, all);
        var paths = page.Paths.Where(p => p.Fill != DocumentFill.None && IsPainted(p) && Area(p.Bounds()) >= LargeArea).ToList();
        var images = page.Images.Where(i => Opacity(i, page) > 0 && Area(i.Box) >= LargePicture).ToList();
        if (page.Shadings.Count == 0 && images.Count == 0 && paths.Where(Marks).Sum(p => Area(p.Bounds())) < 0.5)
        {
            return (255, 255, 255);
        }

        try
        {
            var under = new DocumentPage(page.Index, page.Width, page.Height) { Paths = paths, Images = images, Shadings = page.Shadings, Clips = page.Clips, Groups = page.Groups, SoftMasks = page.SoftMasks };
            var small = DocumentPageDrawers.Draw(under, new DocumentDrawOptions { PixelsPerPoint = Side / Math.Max(1, Math.Max(page.Width, page.Height)), Colour = DocumentDrawColour.Rgb }).Image;
            int size = small.Width * small.Height;
            var pixels = small.Pixels;
            var counts = new Dictionary<int, (int Count, double Red, double Green, double Blue)>();
            for (int i = 0; i < size; i++)
            {
                float red = pixels[i], green = pixels[size + i], blue = pixels[2 * size + i];
                ref var one = ref CollectionsMarshal.GetValueRefOrAddDefault(counts, (int)(red * 15.99f) << 8 | (int)(green * 15.99f) << 4 | (int)(blue * 15.99f), out _);
                one = (one.Count + 1, one.Red + red, one.Green + green, one.Blue + blue);
            }

            var most = counts.Values.MaxBy(c => c.Count);
            return ((int)Math.Round(255 * most.Red / most.Count), (int)Math.Round(255 * most.Green / most.Count), (int)Math.Round(255 * most.Blue / most.Count));
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return null;
        }
    }

    // Whether images cover a share of the page together.
    private static bool Covered(IReadOnlyList<DocumentImage> images, DocumentPage page, double share)
    {
        var covered = new bool[Cells * Cells];
        int cells = 0;
        foreach (var box in images.Select(i => i.Box))
        {
            int left = Cell(box.X, page.Width), right = Cell(box.Right, page.Width), top = Cell(box.Y, page.Height), bottom = Cell(box.Bottom, page.Height);
            for (int y = top; y < bottom; y++)
            {
                for (int x = left; x < right; x++)
                {
                    cells += covered[y * Cells + x] ? 0 : 1;
                    covered[y * Cells + x] = true;
                }
            }
        }

        return cells >= share * covered.Length;
    }

    // An image's opacity with that of the groups it is drawn in.
    private static double Opacity(DocumentImage image, DocumentPage page)
    {
        double alpha = image.Alpha;
        foreach (var group in GroupsOf(image, page))
        {
            alpha *= group.Alpha;
        }

        return alpha;
    }

    // The groups an image is drawn in, the innermost first (no more than there are: a damaged file may turn in a circle).
    private static IEnumerable<DocumentGroup> GroupsOf(DocumentImage image, DocumentPage page)
    {
        int left = page.Groups.Count;
        for (int g = image.Group; g >= 0 && g < page.Groups.Count && left > 0; g = page.Groups[g].Parent, left--)
        {
            yield return page.Groups[g];
        }
    }

    // Whether an image hides what is painted under it: opaque enough, its groups' and its masks' opacity with its own, and
    // composed by a rule that does not keep the dark marks under it.
    private static bool Hides(DocumentImage image, DocumentPage page, double cover)
    {
        double shows = Opacity(image, page);
        if (shows < cover || !Covers(image.Blend) || GroupsOf(image, page).Any(g => !Covers(g.Blend)))
        {
            return false;
        }

        try
        {
            if (image.Mask() is { } mask)
            {
                shows *= mask.Pixels.Average();
            }

            foreach (int soft in GroupsOf(image, page).Select(g => g.SoftMask).Append(image.SoftMask))
            {
                shows *= shows >= cover && soft >= 0 && soft < page.SoftMasks.Count ? Shown(page.SoftMasks[soft]) : 1;
            }
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return false;                                                      // a damaged mask: the image is not drawn, and hides nothing
        }

        return shows >= cover;
    }

    // Whether a rule of composing puts the colours over what is under them, so that dark text there is lost. The others keep
    // it: the darker of the two or their product, or the colour alone.
    private static bool Covers(DocumentBlend blend) => blend is DocumentBlend.Normal or DocumentBlend.Screen or DocumentBlend.Lighten or DocumentBlend.HardLight or DocumentBlend.Luminosity;

    // How much a soft mask lets show on the mean: its drawing's lightness, or its opacity (what a white and a black ground
    // under it have in common).
    private static double Shown(DocumentSoftMask mask)
    {
        const float Side = 64;
        var small = new DocumentDrawOptions
        {
            Colour = DocumentDrawColour.Grey, Background = mask.Luminosity ? mask.Backdrop : DocumentColour.White, PixelsPerPoint = Side / Math.Max(1, Math.Max(mask.Content.Width, mask.Content.Height)),
        };
        double on = DocumentPageDrawers.Draw(mask.Content, small).Image.Pixels.Average();
        return mask.Luminosity ? on : Math.Clamp(1 - (on - DocumentPageDrawers.Draw(mask.Content, small with { Background = DocumentColour.Black }).Image.Pixels.Average()), 0, 1);
    }

    // Whether an annotation (a stamp, a note, a field) leaves a mark on the page as it is shown.
    private static bool Shows(DocumentAnnotation annotation, DocumentPage page) =>
        LookOf(annotation, page) is { } look && (look.Images.Count > 0 || look.Shadings.Count > 0 || look.Paths.Any(IsPainted) || look.Runs.Any(r => IsPainted(r, look)));

    // What an annotation shows, placed on the page: its appearance, or its look from its properties; null when it is not shown.
    private static DocumentPage? LookOf(DocumentAnnotation annotation, DocumentPage page) =>
        CoverageDocumentDrawer.Shown(annotation, printed: false) ? annotation.Appearance ?? DocumentAnnotationLooks.Look(annotation, page.Width, page.Height) : null;

    // The cells of the page before a coordinate: those whose middle lies before it.
    private static int Cell(float at, float side) => Math.Clamp((int)MathF.Round(at / side * Cells), 0, Cells);

    /// <summary>Whether a run of text shows: painted in a colour that is not clear, with something in it, on the page.</summary>
    public static bool IsPainted(DocumentTextRun run, DocumentPage page) =>
        !run.Hidden && (run.Mode == DocumentTextMode.Stroke ? run.StrokeColour : run.Colour).Alpha > 0 && run.FontSize > 0 && !string.IsNullOrWhiteSpace(run.Text)
        && (run.Box.IsEmpty || (run.Box.Right > 0 && run.Box.X < page.Width && run.Box.Bottom > 0 && run.Box.Y < page.Height));

    /// <summary>The runs of text a document's page shows, and those of its form fields and annotations as they are shown on it.</summary>
    public static IEnumerable<DocumentTextRun> Shown(MeasuredPage page)
    {
        var content = page.Content!;
        return content.Runs.Where(r => IsPainted(r, content) && page.Shows(r.Box, r.Order))
            .Concat(content.Annotations.Select(a => LookOf(a, content)).OfType<DocumentPage>().SelectMany(l => l.Runs.Where(r => IsPainted(r, content))));
    }

    private static bool IsPainted(DocumentPath path) =>
        !path.IsEmpty && ((path.Fill != DocumentFill.None && (path.FillPattern is not null || path.FillColour.Alpha > 0)) || (path.Stroke is not null && (path.StrokePattern is not null || path.StrokeColour.Alpha > 0)));

    // Whether a path marks the page: painted, and not in the paper's white.
    private static bool Marks(DocumentPath path) => IsPainted(path)
        && ((path.Fill != DocumentFill.None && (path.FillPattern is not null || path.FillColour.Luma < White)) || (path.Stroke is not null && (path.StrokePattern is not null || path.StrokeColour.Luma < White)));

    // Whether the image lies upright over the whole page, its own colours and nothing cut out of it.
    private static bool IsPage(DocumentImage image, DocumentPage page) =>
        image.Placement is { B: 0, C: 0, A: > 0, D: > 0 } && Opacity(image, page) >= 1 && image.Stencil is null && image.SoftMask < 0 && !HasMask(image)
        && image.Box.X <= Margin * page.Width && image.Box.Y <= Margin * page.Height && image.Box.Right >= (1 - Margin) * page.Width && image.Box.Bottom >= (1 - Margin) * page.Height
        && image.Box.X >= -Margin * page.Width && image.Box.Y >= -Margin * page.Height && image.Box.Right <= (1 + Margin) * page.Width && image.Box.Bottom <= (1 + Margin) * page.Height;

    private static bool HasMask(DocumentImage image)
    {
        try
        {
            return image.Mask() is not null;
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            return true;                                                       // a damaged one: the page is drawn, without what cannot be
        }
    }

    // The resolution of the page's largest image, at most the highest a page is drawn at.
    private static float ImageDpi(DocumentPage page, PageMeasurerOptions options)
    {
        float dpi = options.Dpi, largest = 0;
        foreach (var image in page.Images)
        {
            var place = image.Placement;
            float wide = MathF.Sqrt(place.A * place.A + place.B * place.B), high = MathF.Sqrt(place.C * place.C + place.D * place.D);
            if (wide * high > largest && image.PixelWidth > 0)
            {
                (largest, dpi) = (wide * high, image.PixelWidth / wide * 72f);
            }
        }

        return Math.Clamp(dpi, 1f, options.MostDpi);
    }
}
