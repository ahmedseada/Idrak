// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Frozen;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>
/// "watermark": a pale mark behind the page's text, or over it with the text showing through: a picture (the one the page's
/// settings give, else a neutral mark of the library's own), or words, turned, once or in rows and columns. It holds none of
/// the page's text, and what it says is no part of it.
/// </summary>
internal sealed class WatermarkShape : IShape
{
    /// <summary>The page settings a mark's words (between ':') and its picture, or folder of pictures, are read from where its step names none.</summary>
    public const string WordsSetting = "watermark-words", PicturesSetting = "watermark-pictures";

    /// <summary>How dark a mark is unless its step says: a tenth of the ink and a little more.</summary>
    public const float Tone = 0.12f;

    private static readonly OptionKeys Own = new("words", "turn", "tiles", "over", "font-size", "source", "fit", "tint");

    // The rows and columns are drawn whole by a profile.
    private static readonly FrozenSet<string> Whole = new[] { "tiles" }.ToFrozenSet(StringComparer.Ordinal);

    // Generic words in two directions, for a mark of words with none given.
    private static readonly string[] Generic = ["DRAFT", "COPY", "SAMPLE", "INTERNAL", "مسودة", "نسخة", "نموذج", "داخلي"];

    // How wide a letter is, and how high a line, in text sizes, for the size words are first set at: they are made smaller to fit.
    private const float Letter = 0.62f, High = 1.25f;

    public string Name => "watermark";

    public string Summary => "a pale mark behind the text: watermark=picture (the default: the page setting watermark-pictures' file, or one of its folder's; else a mark), mark (a neutral one "
        + "of the library's shapes and letters) or words; words (A:B:..., one drawn; else the page setting watermark-words, else generic ones), turn (degrees, counterclockwise; 0), tiles "
        + "(ROWSxCOLUMNS of it; 1x1), over (on: over the text, which shows through it; off), font-size (words: a share of the largest that fits; 1), tint (on: a picture given is printed in "
        + "color; off: in its own), fit (contain, cover, stretch), source (a registered source of pictures), and tone: how dark it looks (0.12)";

    public IReadOnlySet<string> Keys => Own;

    public IReadOnlySet<string> WholeKeys => Whole;

    public void Check(ShapeStep step)
    {
        _ = step.Choice("", "picture", "picture", "mark", "words");
        _ = step.List("words");
        _ = step.Number("turn", 0, -360, 360);
        _ = Tiles(step);
        _ = step.Switch("over", false);
        _ = step.Number("font-size", 1, 0.05f, 1);
        _ = step.Switch("tint", false);
        _ = Fit(step);
        if (step.Option("source") is { } source && PagePictures.Find(source) is null)
        {
            throw new ArgumentException($"watermark's source is a registered source of pictures ({string.Join(", ", PagePictures.Names)}), not '{source}'.");
        }
    }

    public ShapePlan Plan(ShapeStep step, ShapeContext context)
    {
        if (!(context.Width >= 1) || !(context.Height >= 1))
        {
            return ShapePlan.Empty;
        }

        string kind = step.Choice("", "picture", "picture", "mark", "words");
        var (rows, columns) = Tiles(step);
        float turn = step.Number("turn", 0, -360, 360), tone = step.Tone(Tone), width = context.Width / columns, height = context.Height / rows;
        bool over = step.Switch("over", false);
        int pick = new Random(context.Seed).Next();
        var words = step.List("words") ?? (context.Settings.TryGetValue(WordsSetting, out string? given) && given.Length > 0 ? PageOptions.List($"Page setting {WordsSetting}", given) : null);
        if (kind == "words")
        {
            var texts = new List<ShapeText>(rows * columns);
            var said = Said(words ?? Generic, context.RightToLeft, pick);
            for (int k = 0; k < rows * columns; k++)
            {
                if (Line(said[0], context.X + (k % columns + 0.5f) * width, context.Y + (k / columns + 0.5f) * height, width, height, turn, step.Number("font-size", 1, 0.05f, 1)) is { } line)
                {
                    texts.Add(new ShapeText(line.Path, line.Size, said, 0, false, tone));
                }
            }

            return new ShapePlan([]) { Texts = texts, Over = over };
        }

        string? path = kind == "picture" && context.Settings.TryGetValue(PicturesSetting, out string? pictures) && pictures.Length > 0 ? pictures : null;
        string source = step.Option("source") ?? (path is null ? PagePictures.Mark : PagePictures.Files);
        var colour = step.Colour();
        var all = new List<ShapePicture>(rows * columns);
        for (int k = 0; k < rows * columns; k++)
        {
            all.Add(new ShapePicture(source, context.X + k % columns * width, context.Y + k / columns * height, width, height)
            {
                Path = path, Words = words ?? [], Colours = colour is { } one ? [one] : [], Seed = pick, Turn = turn, Fit = Fit(step), Tone = Darkness(tone, path is null ? colour : null),
                Colour = path is not null && step.Switch("tint", false) ? colour : null,
            });
        }

        return new ShapePlan([]) { Pictures = all, Over = over };
    }

    // How dark a tone of a colour looks: a picture is as dark as asked, a mark in a colour of its own as much of that colour.
    private static float Darkness(float tone, (float Red, float Green, float Blue)? colour) => colour is { } own ? tone * (1 - PageDrawing.Luma(own)) : tone;

    // The words, the one picked first: one that reads in the page's direction, where there is one.
    private static List<string> Said(IReadOnlyList<string> words, bool rightToLeft, int pick)
    {
        var own = words.Where(w => Bidi.Resolve(w).RightToLeft == rightToLeft).ToList();
        var from = own.Count > 0 ? own : [.. words];
        string first = from[pick % from.Count];
        return [first, .. from.Where(w => w != first), .. words.Where(w => !from.Contains(w))];
    }

    // The line a word is set along through the middle of its place, turned, with the largest size whose corners stay inside it.
    private static (float[] Path, float Size)? Line(string word, float x, float y, float width, float height, float turn, float share)
    {
        double angle = turn * Math.PI / 180;
        float tx = (float)PortableMath.Cos(angle), ty = -(float)PortableMath.Sin(angle), across = Math.Abs(tx), up = Math.Abs(ty), wide = Letter * Math.Max(1, word.Length);
        float size = share * Math.Min(width / (wide * across + High * up), height / (wide * up + High * across));
        if (!(size > 0.5f))
        {
            return null;
        }

        float length = Math.Min(across > 1e-3f ? (width - High * size * up) / across : float.MaxValue, up > 1e-3f ? (height - High * size * across) / up : float.MaxValue);
        length = Math.Min(length, share < 1 ? 1.4f * wide * size : length);
        // The baseline a little under the middle, so that capitals stand about it: down is the line's right.
        float bx = x - 0.3f * size * ty, by = y + 0.3f * size * tx;
        return ([bx - length / 2 * tx, by - length / 2 * ty, bx + length / 2 * tx, by + length / 2 * ty], size);
    }

    private static PictureFit Fit(ShapeStep step) => step.Choice("fit", "contain", "contain", "cover", "stretch") switch { "cover" => PictureFit.Cover, "stretch" => PictureFit.Stretch, _ => PictureFit.Contain };

    private static (int Rows, int Columns) Tiles(ShapeStep step)
    {
        string text = step.Option("tiles", "1x1")!;
        int x = text.IndexOfAny(['x', 'X', '×']);
        return x > 0 ? (PageOptions.Integer("watermark's rows of tiles", text[..x].Trim(), 1, 200), PageOptions.Integer("watermark's columns of tiles", text[(x + 1)..].Trim(), 1, 200))
            : throw new ArgumentException($"watermark's tiles is ROWSxCOLUMNS, such as 7x4, not '{text}'.");
    }
}

/// <summary>
/// The marks a page is given by its settings, whatever its layout: with the chance <c>watermark</c> (0 unless set) one of the
/// shape profiles <c>watermark-shapes</c> names, over the whole page, behind its text or over it. Chosen from a seed of its
/// own, so that a page without one is drawn as it was.
/// </summary>
internal static class PageMarks
{
    /// <summary>The page settings: the chance of a mark, and the shape profiles it is one of.</summary>
    public const string Chance = "watermark", Choices = "watermark-shapes";

    /// <summary>The marks a page has one of unless its settings name others: most a picture, some words.</summary>
    public const string Defaults = "watermark-picture|watermark-picture|watermark-picture|watermark-words|watermark-tiles";

    // The part number of a page's mark (PageDrawing.Mix).
    private const int Seed = 14;

    /// <summary>Registers the marks as shape profiles.</summary>
    public static void Register()
    {
        ShapeProfiles.Register(new ShapeProfile("watermark-picture", "watermark=picture,at=0.15..0.25:0.25..0.35,size=0.5..0.6:0.25..0.35,tone=0.06..0.14",
            "a pale picture behind the text: the one given (watermark-pictures), else a neutral mark"));
        ShapeProfiles.Register(new ShapeProfile("watermark-words", "watermark=words,at=0.1:0.25,size=0.8:0.5,turn=30..55,tone=0.07..0.16",
            "a pale word across the page, turned: one of those given (watermark-words), else a generic one"));
        ShapeProfiles.Register(new ShapeProfile("watermark-tiles", "watermark=words,tiles=5..8x3..4,turn=25..45,tone=0.06..0.12", "a pale word in rows and columns over the whole page, turned"));
    }

    /// <summary>The mark of the page of <paramref name="seed"/>, planned over all of it; empty when it has none.</summary>
    /// <exception cref="ArgumentException">A bad setting; the message names it.</exception>
    public static List<(ShapeStep Step, ShapePlan Plan)> Of(PageStyle style, int seed, int width, int height, bool rightToLeft, float textSize)
    {
        if (!style.Options.TryGetValue(Chance, out string? chance) || chance.Length == 0)
        {
            return [];
        }

        int own = PageDrawing.Mix(seed, Seed);
        var random = new Random(PageDrawing.Mix(own, 1));
        if (!(random.NextDouble() < PageOptions.Chance($"Page setting {Chance}", chance)))
        {
            return [];
        }

        var profiles = ShapeProfiles.Choices(style.Options.TryGetValue(Choices, out string? named) && named.Length > 0 ? named : Defaults);
        var page = new ShapeContext
        {
            X = 0, Y = 0, Width = width, Height = height, RightToLeft = rightToLeft, TextSize = textSize, LineHeight = 1.2f * textSize, StrokeWidth = Math.Max(1, 0.05f * textSize), Settings = style.Options,
        };
        return ShapesLayout.Plan(profiles[random.Next(profiles.Count)].Sample(PageDrawing.Mix(own, 2)), page, PageDrawing.Mix(own, 3)).Drawn;
    }
}
