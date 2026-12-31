// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Imaging;

/// <summary>
/// "emblem": a small emblem such as stands at a page's head, in one or two colours and partly filled: rings, shields, stars,
/// six-sided shapes, of the library's own, a word beside or under one where its place is long. How much of it is filled follows
/// how much of its box is asked to be covered. Nobody's emblem.
/// </summary>
internal sealed class EmblemPicture : IPagePicture
{
    // Filled with less than this, an emblem is drawn in lines; from the second on it is a filled shape with lighter ones in it.
    private const float Lines = 0.2f, Filled = 0.42f;

    // How much of its box an emblem of lines covers when they are of the usual width.
    private const float LinesCover = 0.17f;

    // A place this much longer than high holds a word beside it; one this much longer, or higher, than its other side a word
    // under it. In any other it is drawn as wide and as high as its place.
    private const float Long = 1.7f, Uneven = 1.25f;

    // Emblems partly filled, and those filled all over: {a} the main colour, {b} the other.
    private static readonly string[] Partly =
    [
        "circle,width=1.8,color={a},circle,margin=0.1,width=0.7,color={a},star=5..8,margin=0.2,inner=0.36..0.5,fill-color={b},outline=off",
        "shield,at=0.1:0,size=0.8:1,width=1.8,color={a},shield,at=0.1:0,size=0.8:1,margin=0.09,fill-color={b},outline=off,star=5..6,at=0.25:0.12,size=0.5:0.5,fill-color=ffffff,outline=off",
        "polygon=6,width=1.8,color={a},polygon=6,margin=0.16,fill-color={b},outline=off,circle,margin=0.34,fill-color=ffffff,outline=off",
        "star=12..18,inner=0.8,fill-color={a},outline=off,circle,margin=0.2,fill-color=ffffff,outline=off,star=5..6,margin=0.27,fill-color={b},outline=off",
        "fill,at=0.08:0.72,size=0.84:0.14,color={a},fill,at=0.2:0.5,size=0.6:0.14,color={a},fill,at=0.32:0.28,size=0.36:0.14,color={a},circle,at=0.4:0.02,size=0.2:0.2,fill-color={b},outline=off",
        "circle,at=0:0.1,size=0.62:0.8,fill-color={a},outline=off,circle,at=0.38:0.1,size=0.62:0.8,fill-color={b},fill-tone=0.8,outline=off",
    ];

    private static readonly string[] Whole =
    [
        "circle,fill-color={a},outline=off,circle,margin=0.08,width=0.8,color=ffffff,star=5..8,margin=0.22,inner=0.4..0.5,fill-color=ffffff,outline=off",
        "shield,at=0.06:0,size=0.88:1,fill-color={a},outline=off,shield,at=0.06:0,size=0.88:1,margin=0.12,fill-color={b},outline=off,circle,at=0.32:0.2,size=0.36:0.36,fill-color=ffffff,outline=off",
        "box,radius=0.2,fill-color={a},outline=off,circle,margin=0.18,fill-color=ffffff,outline=off,polygon=3..6,margin=0.3,fill-color={b},outline=off",
        "polygon=6,fill-color={a},outline=off,polygon=6,margin=0.2,fill-color={b},outline=off,star=4..6,margin=0.32,fill-color=ffffff,outline=off",
    ];

    public string Name => PagePictures.Emblem;

    public string Summary => "a small emblem of the library's own shapes, in one or two colours and partly filled, a word beside or under it where its place is long";

    public void Check(ShapePicture picture) => ArgumentNullException.ThrowIfNull(picture);

    public PagePictureImage? Draw(ShapePicture picture, PagePictureContext context)
    {
        ArgumentNullException.ThrowIfNull(picture);
        ArgumentNullException.ThrowIfNull(context);
        int width = context.Width, height = context.Height;
        var random = new Random(PageDrawing.Mix(picture.Seed, 1));
        var (main, other) = ShapePainter.Colours(picture, random);
        float cover = picture.Cover ?? 0.35f;
        string design = cover < Lines ? $"{ShapeProfiles.Choices(Ornaments.Emblems)[random.Next(7)].Name}" : cover < Filled ? Partly[random.Next(Partly.Length)] : Whole[random.Next(Whole.Length)];
        design = design.Replace("{a}", PageOptions.Hex(main), StringComparison.Ordinal).Replace("{b}", PageOptions.Hex(other), StringComparison.Ordinal);

        // The emblem in its place, or in a square of it with its words in what is left.
        float square = height, x = 0, wide = width, high = height;
        var painter = new ShapePainter(width, height, ShapePainter.Lettering(picture, context, random));
        if (width >= Long * height)
        {
            bool last = context.RightToLeft != (random.Next(4) == 0);
            (x, wide) = (last ? width - square : 0, square);
            float left = last ? 0 : 1.1f * square, beside = width - 1.1f * square;
            painter.Draw(string.Create(CultureInfo.InvariantCulture, $"lettering,at=0:0.12,size=1:0.5,font-size=0.95,color={PageOptions.Hex(main)},line,at=0:0.7,size=1:0,width=1.4,color={PageOptions.Hex(other)},line,at=0:0.84,size=0.6:0,width=0.8,color={PageOptions.Hex(other)}"),
                left, 0, beside, height, PageDrawing.Mix(picture.Seed, 3));
        }
        else if (width >= Uneven * height || height >= Uneven * width)
        {
            square = Math.Min(width, 0.72f * height);
            (x, wide, high) = ((width - square) / 2f, square, square);
            painter.Draw(string.Create(CultureInfo.InvariantCulture, $"lettering,at=0:0.2,size=1:0.62,font-size=0.95,color={PageOptions.Hex(main)},line,at=0:0.94,size=1:0,color={PageOptions.Hex(other)}"),
                0, square, width, height - square, PageDrawing.Mix(picture.Seed, 3));
        }

        // Drawn in lines, they are as thin as makes them cover what is asked.
        painter.Draw(design, x, 0, wide, high, PageDrawing.Mix(picture.Seed, 2), main, cover < Lines ? Math.Clamp(cover / LinesCover, 0.1f, 1.2f) : 1);
        return painter.Picture();
    }
}

/// <summary>
/// "made": a neutral picture where a page has one and none is given: areas of colour under a gradient, blocks, or bands, in
/// the main colours asked; one that covers little of its box is an emblem's shapes; one at the page's edge runs out from there,
/// clear beyond. It shows nothing and nobody.
/// </summary>
internal sealed class MadePicture : IPagePicture
{
    // A picture that covers less than this of its box stands on the page's own ground.
    private const float Opaque = 0.8f;

    // The longer side a picture is drawn at, at most, in pixels.
    private const int Longest = 1200;

    public string Name => PagePictures.Made;

    public string Summary => "a neutral picture: areas of colour, a gradient, simple shapes, in the colours asked; at the page's edge a decoration that runs out from there";

    public void Check(ShapePicture picture) => ArgumentNullException.ThrowIfNull(picture);

    public PagePictureImage? Draw(ShapePicture picture, PagePictureContext context)
    {
        ArgumentNullException.ThrowIfNull(picture);
        ArgumentNullException.ThrowIfNull(context);
        // Areas of one colour lose nothing by being enlarged: a page's whole picture is drawn at a size of its own.
        double less = Math.Min(1, Longest / (double)Math.Max(context.Width, context.Height));
        int width = Math.Max(1, (int)Math.Round(less * context.Width)), height = Math.Max(1, (int)Math.Round(less * context.Height));
        var random = new Random(PageDrawing.Mix(picture.Seed, 1));
        var (main, other) = ShapePainter.Colours(picture, random);
        if (picture.Edge is { } edge)
        {
            return Decoration(edge, width, height, main, other, picture.Cover ?? 0.5f, random);
        }

        if (picture.Cover is { } cover && cover < Opaque)
        {
            return PagePictures.Get(PagePictures.Emblem).Draw(picture, context);
        }

        var painter = new ShapePainter(width, height, null);
        switch (random.Next(3))
        {
            case 0:
                Hills(painter, width, height, main, other, random);
                break;
            case 1:
                Blocks(painter, width, height, main, other, random);
                break;
            default:
                Bands(painter, width, height, main, other, random);
                break;
        }

        return painter.Picture();
    }

    // Rows of hills before a sky that darkens upward, with a disc in it.
    private static void Hills(ShapePainter painter, int width, int height, (float, float, float) main, (float, float, float) other, Random random)
    {
        const int Rows = 48, Steps = 40;
        for (int k = 0; k < Rows; k++)
        {
            painter.Fill([0, k * height / (float)Rows, width, k * height / (float)Rows, width, height, 0, height], ShapePainter.Lighter(other, 0.65f * k / Rows));
        }

        float radius = (0.07f + 0.08f * (float)random.NextDouble()) * Math.Min(width, height), cx = width * (0.2f + 0.6f * (float)random.NextDouble()), cy = height * (0.18f + 0.2f * (float)random.NextDouble());
        painter.Fill([.. Enumerable.Range(0, 48).SelectMany(k => new[] { cx + radius * (float)PortableMath.Cos(k * Math.PI / 24), cy + radius * (float)PortableMath.Sin(k * Math.PI / 24) })], ShapePainter.Lighter(other, 0.85f));
        int rows = 3 + random.Next(2);
        for (int k = 0; k < rows; k++)
        {
            float foot = height * (0.45f + 0.45f * k / rows), swing = height * (0.04f + 0.08f * (float)random.NextDouble());
            double often = 0.6 + 1.2 * random.NextDouble(), from = 2 * Math.PI * random.NextDouble();
            var points = new List<float>(2 * Steps + 6);
            for (int s = 0; s <= Steps; s++)
            {
                points.Add(width * s / (float)Steps);
                points.Add(foot + swing * (float)PortableMath.Sin(from + 2 * Math.PI * often * s / Steps));
            }

            points.AddRange([width, height, 0, height]);
            painter.Fill([.. points], ShapePainter.Lighter(main, 0.55f * (rows - 1 - k) / Math.Max(1, rows - 1)));
        }
    }

    // Blocks of the two colours, lighter and darker, beside and under each other.
    private static void Blocks(ShapePainter painter, int width, int height, (float, float, float) main, (float, float, float) other, Random random)
    {
        painter.Fill([0, 0, width, 0, width, height, 0, height], other);
        int across = 2 + random.Next(4), down = 2 + random.Next(3);
        for (int k = 0; k < across * down; k++)
        {
            float x = k % across * width / (float)across, y = k / across * height / (float)down, wide = width / (float)across, high = height / (float)down;
            double draw = random.NextDouble();
            painter.Fill([x, y, x + wide, y, x + wide, y + high, x, y + high], ShapePainter.Lighter(draw < 0.6 ? main : other, 0.6f * (float)random.NextDouble()));
            if (random.Next(3) == 0)
            {
                painter.Fill([x, y + high, x + wide, y, x + wide, y + high], ShapePainter.Lighter(draw < 0.6 ? other : main, 0.3f * (float)random.NextDouble()));
            }
        }
    }

    // Broad slanting bands.
    private static void Bands(ShapePainter painter, int width, int height, (float, float, float) main, (float, float, float) other, Random random)
    {
        painter.Fill([0, 0, width, 0, width, height, 0, height], main);
        int bands = 3 + random.Next(4);
        float lean = height * (0.4f + 0.8f * (float)random.NextDouble()), step = (width + lean) / bands;
        for (int k = 0; k < bands; k++)
        {
            float x = k * step;
            painter.Fill([x, 0, x + step * 0.62f, 0, x + step * 0.62f - lean, height, x - lean, height], ShapePainter.Lighter(k % 2 == 0 ? other : main, 0.15f + 0.5f * (float)random.NextDouble()));
        }
    }

    // A decoration that runs out from a corner or a side of the page, in shades of the two colours.
    private static PagePictureImage Decoration(string edge, int width, int height, (float, float, float) main, (float, float, float) other, float cover, Random random)
    {
        var painter = new ShapePainter(width, height, null);
        bool right = edge.Contains("right", StringComparison.Ordinal), bottom = edge.Contains("bottom", StringComparison.Ordinal), corner = edge.Contains('-');
        bool upright = edge is "left" or "right";

        // Drawn from the top left corner, or down from the top side, then laid where it belongs.
        float[] Placed(IEnumerable<(double U, double V)> points) => [.. points.SelectMany(p =>
        {
            var (u, v) = upright ? (p.V, p.U) : (p.U, p.V);
            return new[] { (float)((right ? 1 - u : u) * width), (float)((bottom ? 1 - v : v) * height) };
        })];
        const int Steps = 32;
        double bulge = Bulge(Math.Clamp(cover, 0.2, 0.92)), swing = Math.Clamp(1 - cover, 0, 0.5);
        for (int k = 0; k < 3; k++)
        {
            // Areas in one another, each smaller; the outer one reaches the ends of its box.
            var colour = ShapePainter.Lighter(k % 2 == 0 ? main : other, k == 0 ? 0.35f : 0);
            double far = 1 - 0.27 * k, from = 2 * Math.PI * random.NextDouble();
            painter.Fill(Placed(corner ? [(0, 0), .. Corner(bulge).Select(p => (far * p.U, far * p.V))]
                : [(0, 0), .. Enumerable.Range(0, Steps + 1).Select(s => (s / (double)Steps, far * (1 - swing * (1 + PortableMath.Sin(from + 2 * Math.PI * s / Steps))))), (1, 0)]), colour);
        }

        return painter.Picture();

        // The long side of a corner's area, from one side of the page to the other: a curve bent out, straight (1) or bent in.
        static IEnumerable<(double U, double V)> Corner(double bulge) => Enumerable.Range(0, Steps + 1).Select(s =>
            (s == Steps ? 0 : PortableMath.Pow(PortableMath.Cos(s * Math.PI / 2 / Steps), 2 / bulge), s == 0 ? 0 : PortableMath.Pow(PortableMath.Sin(s * Math.PI / 2 / Steps), 2 / bulge)));

        // How much it is bent so that the corner's area covers `cover` of its box.
        static double Bulge(double cover)
        {
            double least = 0.3, most = 12;
            for (int k = 0; k < 24; k++)
            {
                double middle = Math.Sqrt(least * most), area = 0;
                var (u, v) = (1d, 0d);
                foreach (var (x, y) in Corner(middle))
                {
                    area += (u * y - x * v) / 2;
                    (u, v) = (x, y);
                }

                (least, most) = area < cover ? (middle, most) : (least, middle);
            }

            return Math.Sqrt(least * most);
        }
    }
}

/// <summary>
/// Shapes in colours drawn one over the other on a clear ground: a picture and what shows of it. Drawn on white and on black, so
/// that how much each pixel is covered, and with what, follows exactly from the two.
/// </summary>
internal sealed class ShapePainter(int width, int height, ShapeLettering? lettering)
{
    private readonly List<Action<PageGround>> _drawn = [];

    /// <summary>A filled outline, x and y one after another.</summary>
    public void Fill(float[] points, (float R, float G, float B) colour) => _drawn.Add(ground =>
    {
        using var outline = new OutlineBuilder();
        outline.Polygon(points);
        ground.Fill(outline.ToOutline(), 1, colour);
    });

    /// <summary>A shape profile's steps in a box, by their seed; those with no colour of their own in <paramref name="ink"/>, their lines <paramref name="lines"/> times as wide as usual.</summary>
    public void Draw(string shapes, float x, float y, float wide, float high, int seed, (float, float, float)? ink = null, float lines = 1)
    {
        if (!(wide >= 1) || !(high >= 1))
        {
            return;
        }

        // The lines of what fills the box stand on its edge: half a broad one inside it.
        float stroke = Math.Max(1, lines * 0.028f * Math.Min(wide, high)), inside = Math.Min(stroke, 0.1f * Math.Min(wide, high));
        var box = new ShapeContext
        {
            X = x + inside, Y = y + inside, Width = wide - 2 * inside, Height = high - 2 * inside, TextSize = 0.2f * high, LineHeight = 0.24f * high, StrokeWidth = stroke, RightToLeft = lettering?.RightToLeft ?? false,
        };
        var (drawn, _) = ShapesLayout.Plan(ShapeProfiles.Resolve(shapes).Sample(seed), box, seed);
        var plans = drawn.ConvertAll(d => (d.Step, d.Plan.Coloured(ink)));
        var pen = Pens.Get(Pens.Ideal);
        _drawn.Add(ground => ShapeDrawing.Draw(ground, false, plans, pen, pen.Read(PageOptions.None), 0, box.StrokeWidth, null, lettering));
    }

    /// <summary>The picture, and how much of each pixel shows.</summary>
    public PagePictureImage Picture()
    {
        int size = checked(width * height);
        using var white = new PageGround(width, height, (1, 1, 1), (0, 0, 0), (0, 0, 0), color: false);     // how much is covered is the same in every colour: one plane tells it
        using var black = new PageGround(width, height, (0, 0, 0), (0, 0, 0), (0, 0, 0), color: true);
        foreach (var draw in _drawn)
        {
            draw(white);
            draw(black);
        }

        var pixels = new float[3 * size];
        var mask = new float[size];
        ReadOnlySpan<float> bright = white.Plane(0), red = black.Plane(0), green = black.Plane(1), blue = black.Plane(2);
        bool whole = true;
        for (int i = 0; i < size; i++)
        {
            mask[i] = Math.Clamp(1 - (bright[i] - PageDrawing.Luma((red[i], green[i], blue[i]))), 0, 1);
            whole &= mask[i] > 0.999f;
        }

        for (int c = 0; c < 3; c++)
        {
            var own = black.Plane(c);
            for (int i = 0; i < size; i++)
            {
                pixels[c * size + i] = mask[i] > 1e-3f ? Math.Clamp(own[i] / mask[i], 0, 1) : 1;
            }
        }

        return new PagePictureImage(new ImageData(pixels, 3, height, width), whole ? null : new ImageData(mask, 1, height, width));
    }

    /// <summary>The two colours a picture is asked in; where one is, that and a lighter one; where none is, two that go together.</summary>
    public static ((float R, float G, float B) Main, (float R, float G, float B) Other) Colours(ShapePicture picture, Random random)
    {
        ((float, float, float), (float, float, float))[] own = [((0.13f, 0.3f, 0.55f), (0.85f, 0.62f, 0.2f)), ((0.1f, 0.42f, 0.33f), (0.78f, 0.66f, 0.35f)), ((0.35f, 0.38f, 0.45f), (0.2f, 0.55f, 0.7f)), ((0.55f, 0.2f, 0.22f), (0.4f, 0.42f, 0.46f))];
        var pair = own[random.Next(own.Length)];
        return picture.Colours.Count switch { 0 => pair, 1 => (picture.Colours[0], Lighter(picture.Colours[0], 0.35f)), _ => (picture.Colours[0], picture.Colours[1]) };
    }

    /// <summary>A colour with so much white in it.</summary>
    public static (float, float, float) Lighter((float R, float G, float B) colour, float share) => (colour.R + (1 - colour.R) * share, colour.G + (1 - colour.G) * share, colour.B + (1 - colour.B) * share);

    /// <summary>What the words of a made picture are set by: one of the words asked, or of generic ones the page's fonts draw; null without fonts.</summary>
    public static ShapeLettering? Lettering(ShapePicture picture, PagePictureContext context, Random random)
    {
        if (context.Fonts.Count == 0)
        {
            return null;
        }

        var one = new ShapeLettering(new TextStyle(context.Fonts[0], 16) { Fallbacks = [.. context.Fonts.Skip(1)] }, null, context.RightToLeft);
        return one with { PageText = ShapeDrawing.Say(new ShapeText(new float[4], 16, picture.Words.Count > 0 ? [.. picture.Words] : MarkPicture.Words, random.Next()), one) };
    }
}
