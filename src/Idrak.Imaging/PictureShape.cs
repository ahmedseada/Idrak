// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// "picture": a picture in its box, as it is, on the page's ground and under its text: one the page's settings give, else a
/// neutral one the library makes (areas of colour, a gradient, simple shapes; at the page's edge a decoration), or an emblem.
/// </summary>
internal sealed class PictureShape : IShape
{
    /// <summary>The page settings a picture, and an emblem, is read from: a file, or a folder of which one is drawn.</summary>
    public const string PicturesSetting = "pictures", EmblemsSetting = "emblem-pictures";

    // The corners and the sides of a page a decoration runs out from.
    private static readonly string[] Edges = ["top-left", "top", "top-right", "right", "bottom-right", "bottom", "bottom-left", "left"];

    private static readonly OptionKeys Own = new("colors", "cover", "edge", "turn", "fit", "source", "tint");

    public string Name => "picture";

    public string Summary => "a picture in its box, under the text: picture=picture (the default: the page setting pictures' file, or one of its folder's; else a made one), emblem (the setting "
        + "emblem-pictures', else a small emblem of the library's shapes) or mark; colors (RRGGBB:RRGGBB, the main one first, of a made one; its own), cover (how much of its box a made one draws "
        + "on, 0 to 1), edge (top-left, top, top-right, right, bottom-right, bottom, bottom-left, left: a decoration of the page's edge there), turn (degrees, counterclockwise; 0), fit "
        + "(contain, cover, stretch), tint (on: a picture given is printed in color), source (a registered source of pictures), tone (how dark it looks at most; as it is)";

    public IReadOnlySet<string> Keys => Own;

    public void Check(ShapeStep step)
    {
        _ = step.Choice("", "picture", "picture", "emblem", "mark");
        _ = Colours(step);
        _ = step.Number("cover", 1, 0, 1);
        _ = step.Has("edge") ? step.Choice("edge", "top", Edges) : null;
        _ = step.Number("turn", 0, -360, 360);
        _ = WatermarkShape.Fit(step);
        _ = step.Switch("tint", false);
        if (step.Option("source") is { } source && PagePictures.Find(source) is null)
        {
            throw new ArgumentException($"picture's source is a registered source of pictures ({string.Join(", ", PagePictures.Names)}), not '{source}'.");
        }
    }

    public ShapePlan Plan(ShapeStep step, ShapeContext context)
    {
        if (!(context.Width >= 1) || !(context.Height >= 1))
        {
            return ShapePlan.Empty;
        }

        string kind = step.Choice("", "picture", "picture", "emblem", "mark");
        string? path = kind switch { "picture" => Given(context, PicturesSetting), "emblem" => Given(context, EmblemsSetting), _ => null };
        string source = step.Option("source") ?? (path is not null ? PagePictures.Files : kind switch { "emblem" => PagePictures.Emblem, "mark" => PagePictures.Mark, _ => PagePictures.Made });
        return new ShapePlan([])
        {
            Pictures =
            [
                new ShapePicture(source, context.X, context.Y, context.Width, context.Height)
                {
                    Path = path, Colours = Colours(step), Cover = step.Has("cover") ? step.Number("cover", 1, 0, 1) : null, Edge = step.Has("edge") ? step.Choice("edge", "top", Edges) : null,
                    Seed = new Random(context.Seed).Next(), Turn = step.Number("turn", 0, -360, 360), Tone = step.Has("tone") ? step.Tone() : null, Colour = step.Switch("tint", false) ? step.Colour() : null,
                    // A photograph fills its place; a logo stands whole in it.
                    Fit = step.Has("fit") || kind != "picture" ? WatermarkShape.Fit(step) : PictureFit.Cover,
                },
            ],
        };
    }

    /// <summary>The file or folder a page's setting gives, or null.</summary>
    internal static string? Given(ShapeContext context, string setting) => context.Settings.TryGetValue(setting, out string? pictures) && pictures.Length > 0 ? pictures : null;

    private static (float, float, float)[] Colours(ShapeStep step) => step.List("colors") is { } list ? [.. list.Select(c => PageOptions.Colour("picture's colors", c))] : step.Colour() is { } one ? [one] : [];
}

/// <summary>
/// "code": a machine-read code of digits made up from the page's seed, drawn as its standard says and so read back as those
/// digits: a row of bars (Code 128, two digits a character) or a square of modules (a QR code).
/// </summary>
internal sealed class CodeShape : IShape
{
    private static readonly OptionKeys Own = new("digits");

    public string Name => "code";

    public string Summary => "a machine-read code of digits: code=bars (a Code 128; the default) or qr (a QR code, in the middle of its box); digits (what it says, 1 to 40 of them; made up by the seed)";

    public IReadOnlySet<string> Keys => Own;

    public void Check(ShapeStep step)
    {
        _ = step.Choice("", "bars", "bars", "qr");
        _ = Digits(step, 0);
    }

    public ShapePlan Plan(ShapeStep step, ShapeContext context)
    {
        if (!(context.Width >= 1) || !(context.Height >= 1))
        {
            return ShapePlan.Empty;
        }

        float tone = step.Tone();
        var areas = new List<ShapeArea>();
        void Dark(float x, float y, float width, float height) => areas.Add(new ShapeArea([x, y, x + width, y, x + width, y + height, x, y + height], tone));
        string digits = Digits(step, context.Seed);
        if (step.Choice("", "bars", "bars", "qr") == "bars")
        {
            var bars = MachineCodes.Bars(digits);
            float module = context.Width / bars.Sum();
            float at = context.X;
            for (int k = 0; k < bars.Count; at += bars[k++] * module)
            {
                if (k % 2 == 0)
                {
                    Dark(at, context.Y, bars[k] * module, context.Height);
                }
            }

            return new ShapePlan([], areas);
        }

        // Its rows' dark runs, each an area.
        var modules = MachineCodes.Square(digits);
        int size = modules.GetLength(0);
        float side = Math.Min(context.Width, context.Height) / size, left = context.X + (context.Width - size * side) / 2, top = context.Y + (context.Height - size * side) / 2;
        for (int row = 0; row < size; row++)
        {
            for (int from = 0; from < size; from++)
            {
                int to = from;
                while (to < size && modules[row, to])
                {
                    to++;
                }

                if (to > from)
                {
                    Dark(left + from * side, top + row * side, (to - from) * side, side);
                    from = to;
                }
            }
        }

        return new ShapePlan([], areas);
    }

    private static string Digits(ShapeStep step, int seed)
    {
        if (step.Option("digits") is { } given)
        {
            return given.Length is >= 1 and <= 40 && given.All(char.IsAsciiDigit) ? given : throw new ArgumentException($"code's digits are 1 to 40 digits, not '{given}'.");
        }

        var random = new Random(seed);
        return string.Concat(Enumerable.Range(0, 12).Select(_ => (char)('0' + random.Next(10))));
    }
}
