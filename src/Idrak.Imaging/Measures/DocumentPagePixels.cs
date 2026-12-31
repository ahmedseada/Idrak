// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Measures;

/// <summary>
/// A document's page as the measures see it: whether it is an image (a scan), drawn by software, an image with something
/// painted over it, or blank, and its pixels: a scan's as stored, any other page's drawn.
/// </summary>
internal static class DocumentPagePixels
{
    // The page is looked at in this many cells a side to say how much of it images cover.
    private const int Cells = 64;

    // How far an image's edges may lie inside the page's and the page still be that image: a share of the page's side.
    private const float Margin = 0.02f;

    /// <summary>The page <paramref name="content"/>, its pixels made in <paramref name="memory"/>'s room (null: at once).</summary>
    public static MeasuredPage Page(DocumentPage content, PageMeasurerOptions options, PixelMemory.Page? memory)
    {
        ArgumentNullException.ThrowIfNull(content);
        if (!(content.Width > 0) || !(content.Height > 0))
        {
            return new MeasuredPage(MeasuredPageSource.Blank, content);
        }

        var (source, over) = Source(content, options.ImageShare);
        if (source == MeasuredPageSource.Scan && content.Images.Where(i => !i.Box.IsEmpty).ToList() is [var image] && IsPage(image, content))
        {
            if (memory is not null)
            {
                memory.Size = (long)image.PixelWidth * image.PixelHeight;
            }

            return new MeasuredPage(source, content, () => memory is null ? image.Decode() : memory.Take(image.Decode))
            {
                PixelsPerPoint = image.PixelWidth / image.Box.Width, Stored = new StoredPageImage(image.Encoding, image.PixelWidth, image.PixelHeight, image.Bytes), PaintedFrom = over,
            };
        }

        float scale = (source is MeasuredPageSource.Scan or MeasuredPageSource.Mixed ? ImageDpi(content, options) : options.Dpi) / 72f;
        var drawing = new DocumentDrawOptions { PixelsPerPoint = scale };
        if (memory is not null)
        {
            memory.Size = (long)(content.Width * scale) * (long)(content.Height * scale);
        }

        ImageData Draw() => DocumentPageDrawers.Draw(content, drawing).Image;
        return new MeasuredPage(source, content, () => memory is null ? Draw() : memory.Take(Draw)) { PixelsPerPoint = scale, PaintedFrom = over };
    }

    // What the page's marks are, and the place in its content what shows starts from: after the last image over the page.
    private static (MeasuredPageSource Source, int From) Source(DocumentPage page, double share)
    {
        var covered = new bool[Cells * Cells];
        int cells = 0, last = -1;
        foreach (var image in page.Images)
        {
            if (image.Alpha <= 0)
            {
                continue;
            }

            int before = cells;
            var box = image.Box;
            int left = Cell(box.X, page.Width), right = Cell(box.Right, page.Width), top = Cell(box.Y, page.Height), bottom = Cell(box.Bottom, page.Height);
            for (int y = top; y < bottom; y++)
            {
                for (int x = left; x < right; x++)
                {
                    cells += covered[y * Cells + x] ? 0 : 1;
                    covered[y * Cells + x] = true;
                }
            }

            // The strips and layers a scan is stored in lie one after another: what shows is painted after the last of them.
            last = cells > before || (right - left) * (bottom - top) >= share * covered.Length ? Math.Max(last, image.Order) : last;
        }

        bool scan = cells >= share * covered.Length;
        int from = scan ? last + 1 : 0;
        bool painted = page.Runs.Any(r => r.Order >= from && IsPainted(r, page)) || page.Paths.Any(p => p.Order >= from && IsPainted(p)) || page.Shadings.Any(s => s.Order >= from) || page.Annotations.Any(a => Shows(a, page));
        return (scan ? painted ? MeasuredPageSource.Mixed : MeasuredPageSource.Scan : painted || cells > 0 || page.Images.Count > 0 ? MeasuredPageSource.Drawn : MeasuredPageSource.Blank, from);
    }

    // Whether an annotation (a stamp, a note, a field) leaves a mark on the page as it is shown.
    private static bool Shows(DocumentAnnotation annotation, DocumentPage page) =>
        CoverageDocumentDrawer.Shown(annotation, printed: false) && (annotation.Appearance ?? DocumentAnnotationLooks.Look(annotation, page.Width, page.Height)) is { } look
        && (look.Images.Count > 0 || look.Shadings.Count > 0 || look.Paths.Any(IsPainted) || look.Runs.Any(r => IsPainted(r, look)));

    // The cells of the page before a coordinate: those whose middle lies before it.
    private static int Cell(float at, float side) => Math.Clamp((int)MathF.Round(at / side * Cells), 0, Cells);

    /// <summary>Whether a run of text shows: painted in a colour that is not clear, with something in it, on the page.</summary>
    public static bool IsPainted(DocumentTextRun run, DocumentPage page) =>
        !run.Hidden && (run.Mode == DocumentTextMode.Stroke ? run.StrokeColour : run.Colour).Alpha > 0 && run.FontSize > 0 && !string.IsNullOrWhiteSpace(run.Text)
        && (run.Box.IsEmpty || (run.Box.Right > 0 && run.Box.X < page.Width && run.Box.Bottom > 0 && run.Box.Y < page.Height));

    private static bool IsPainted(DocumentPath path) =>
        !path.IsEmpty && ((path.Fill != DocumentFill.None && (path.FillPattern is not null || path.FillColour.Alpha > 0)) || (path.Stroke is not null && (path.StrokePattern is not null || path.StrokeColour.Alpha > 0)));

    // Whether the image lies upright over the whole page, its own colours and nothing cut out of it.
    private static bool IsPage(DocumentImage image, DocumentPage page) =>
        image.Placement is { B: 0, C: 0, A: > 0, D: > 0 } && image.Alpha >= 1 && image.Stencil is null && image.SoftMask < 0
        && image.Box.X <= Margin * page.Width && image.Box.Y <= Margin * page.Height && image.Box.Right >= (1 - Margin) * page.Width && image.Box.Bottom >= (1 - Margin) * page.Height
        && image.Box.X >= -Margin * page.Width && image.Box.Y >= -Margin * page.Height && image.Box.Right <= (1 + Margin) * page.Width && image.Box.Bottom <= (1 + Margin) * page.Height;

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
