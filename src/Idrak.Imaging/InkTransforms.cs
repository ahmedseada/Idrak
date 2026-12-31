// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using static Idrak.Imaging.ScanTransforms;

namespace Idrak.Imaging;

/// <summary>
/// What happens to the letters themselves, as image transforms that work on any text image (a drawn page, a line, a real
/// scan) in any script: a face made heavier or lighter (<c>ink-weight</c>) or narrower or wider (<c>stretch</c>), letters
/// printed at uneven strength (<c>glyph-ink</c>) or off their line (<c>glyph-jitter</c>), dots and marks lost
/// (<c>dot-loss</c>) and letters lost (<c>char-loss</c>). The letters, their dots and the words are found from the ink
/// (<see cref="InkParts"/>); frames, rules and dark regions stay as they are. The first four keep all of the text;
/// <c>dot-loss</c> and <c>char-loss</c> take some of its ink away, for a reader that must learn to read what is left (a
/// page's label stays what was written).
/// </summary>
internal static class InkTransforms
{
    // The stroke width, in pixels, the amounts of ink-weight and glyph-jitter are meant for unless a step says another.
    private const double UsualStroke = 4;

    private static readonly ImageTransformParameter StrokeInput = new("stroke", "For strokes this wide, pixels (0: any)", ImageTransformInput.Number)
    {
        Min = 0, Max = 64, Step = 0.5, Optional = true, Help = "thinner text gets proportionally less; 0 takes the amount as it is",
    };

    internal static void RegisterDefaults()
    {
        foreach (var transform in (IImageTransform[])
        [
            new LibraryImageTransforms.Transform("ink-weight", "ink-weight=W: dark strokes thicker (W above 0) or thinner (below 0) by W pixels on each side (-3 to 3, parts of a pixel too): a heavier or a lighter face; "
                                                               + "W is for strokes stroke=P pixels wide (4), thinner ones get less and never lose more than half; stroke=0 takes W as it is",
                ["stroke"], s => { Check(s, -3, 3); Stroke(s); }, (i, s) => InkImageOps.Weight(i, s.Number(), Stroke(s)))
            {
                Label = "Stroke weight", Parameters = [Number("Pixels a side (below 0 thinner)", -3, 3, 0.25, "-0.5 to 1 for another weight of the same face"), StrokeInput],
            },
            new LibraryImageTransforms.Transform("stretch", "stretch=F: the width scaled by F (0.5 to 2), the height kept: a condensed (below 1) or an extended (above 1) face; resample as max_width",
                ["resample"], s => { Check(s, 0.5, 2); LibraryImageTransforms.Resampling(s); },
                (i, s) => PillowImageOps.Resize(i, Math.Max(1, (int)(i.Width * s.Number() + 0.5)), i.Height, LibraryImageTransforms.Resampling(s)))
            {
                Label = "Letter width", Parameters = [Number("Factor", 0.5, 2, 0.05, "0.85 to 1.15 for a face a little narrower or wider"), LibraryImageTransforms.ResampleInput],
            },
            new LibraryImageTransforms.Transform("glyph-ink", "glyph-ink=S: each letter, with its dots and marks, printed at its own strength, from full down to 1 - S (0 to 1): a typewriter's strike, a worn ribbon, an old press; seed=N",
                ["seed"], s => Check(s, 0, 1), (i, s) => InkImageOps.Strength(i, s.Number(), Seed(s)))
            {
                Label = "Uneven letters", Parameters = [Number("Unevenness", 0, 1, 0.05, "0.2 to 0.6"), SeedInput],
            },
            new LibraryImageTransforms.Transform("glyph-jitter", "glyph-jitter=P: each letter, with its dots and marks, moved up or down by up to P pixels and sideways by up to half of that (0 to 6): a typewriter, hand-set type; "
                                                                 + "stroke as ink-weight; seed=N",
                ["seed", "stroke"], s => { Check(s, 0, 6); Stroke(s); }, (i, s) => InkImageOps.Jitter(i, s.Number(), Stroke(s), Seed(s)))
            {
                MovesAll = (p, i, s) => InkImageOps.Jittered(p, i, s.Number(), Stroke(s), Seed(s)),
                Label = "Letters off their line", Parameters = [Number("Pixels", 0, 6, 0.5, "1 to 2 for a typewriter"), StrokeInput, SeedInput],
            },
            new LibraryImageTransforms.Transform("dot-loss", "dot-loss=P: each dot or mark (a small part over, under or beside a letter, in any script) lost with chance P (0 to 1), as a fax or a bad copy loses them; seed=N",
                ["seed"], s => Check(s, 0, 1), (i, s) => InkImageOps.DotLoss(i, s.Number(), Seed(s)))
            {
                Label = "Lost dots", Parameters = [Number("Chance a dot is lost", 0, 1, 0.05, "0.1 to 0.5"), SeedInput],
            },
            new LibraryImageTransforms.Transform("char-loss", "char-loss=S: letters damaged in up to S of the words (0 to 1; the share is drawn for each image): dots and marks gone, strokes cut, faded or erased (kind=any|marks|cut|fade|erase), "
                                                              + "over up to word=W of a word (0.6), erased over no more than keep=K of it (0.4), then cut; partial=P: the chance one word loses most of its strokes (0.05); seed=N",
                ["seed", "word", "keep", "partial", "kind"], s => { Check(s, 0, 1); Word(s); Keep(s); Partial(s); Kind(s); },
                (i, s) => InkImageOps.CharLoss(i, s.Number(), Word(s), Keep(s), Partial(s), Kind(s), Seed(s)))
            {
                Label = "Lost letters", Parameters = [Number("Words hit, at most", 0, 1, 0.05, "0.1 to 0.5"), SeedInput,
                    Share("word", "Share of a word hit, at most"), Share("keep", "Share of a word erased, at most"), Share("partial", "Chance one word is mostly lost"),
                    new ImageTransformParameter("kind", "Damage", ImageTransformInput.Choice) { Choices = ["any", "marks", "cut", "fade", "erase"], Optional = true }],
            },
        ])
        {
            ImageTransforms.Register(transform);
        }
    }

    private static ImageTransformParameter Share(string key, string label) => new(key, label, ImageTransformInput.Number) { Min = 0, Max = 1, Step = 0.05, Optional = true };

    private static double Stroke(ImageTransformStep step) => OptionNumber(step, "stroke", UsualStroke, 0, 64);

    private static double Word(ImageTransformStep step) => OptionNumber(step, "word", 0.6, 0, 1);

    private static double Keep(ImageTransformStep step) => OptionNumber(step, "keep", 0.4, 0, 1);

    private static double Partial(ImageTransformStep step) => OptionNumber(step, "partial", 0.05, 0, 1);

    private static InkImageOps.Loss Kind(ImageTransformStep step) => (step.Option("kind") ?? "any").ToLowerInvariant() switch
    {
        "any" => InkImageOps.Loss.Any,
        "marks" => InkImageOps.Loss.Marks,
        "cut" => InkImageOps.Loss.Cut,
        "fade" => InkImageOps.Loss.Fade,
        "erase" => InkImageOps.Loss.Erase,
        var other => throw new ArgumentException($"{step.Name}'s kind is any, marks, cut, fade or erase, not '{other}'."),
    };
}

/// <summary>The letters' effects on 8-bit planes; each returns a new image and leaves its input alone.</summary>
internal static class InkImageOps
{
    /// <summary>What a letter of <see cref="CharLoss"/> loses.</summary>
    internal enum Loss
    {
        /// <summary>One of the others, drawn for each letter: marks 0.3, cut 0.3, fade 0.2, erase 0.2.</summary>
        Any,

        /// <summary>Its dots and marks (cut when it has none, unless only marks are asked for).</summary>
        Marks,

        /// <summary>A piece of its strokes.</summary>
        Cut,

        /// <summary>Most of its ink, evenly.</summary>
        Fade,

        /// <summary>All of its ink.</summary>
        Erase,
    }

    // Ink is darker than this share of the paper; what is lighter within Soft pixels of it is its soft edge (a drawn
    // glyph's antialiasing, a scan's blur) and goes where the ink goes, so nothing leaves an outline behind.
    internal const double InkShare = 0.7;

    private const int Soft = 2;

    // An image's planes (its own copy), its grey, its paper and its ink's parts.
    private sealed record Page(byte[][] Planes, byte[] Grey, byte[] Paper, int Dark, InkParts Ink, int Width, int Height)
    {
        public static Page Read(ImageData image)
        {
            var planes = PillowImageOps.Bytes(image);
            int w = image.Width, h = image.Height;
            var grey = planes.Length == 1 ? planes[0] : PillowImageOps.Grey(planes);
            var paper = ScanImageOps.PaperLevels(planes, w * h);
            int dark = (int)(paper.Average(p => p) * InkShare);
            return new Page(planes, grey, paper, dark, InkParts.Find(grey, w, h, dark), w, h);
        }
    }

    // An amount in pixels meant for strokes `stroke` wide, for strokes `own` wide: as it is for thicker ones, in proportion
    // for thinner ones, never under a third (own 0: not known, stroke 0: any).
    private static double Fit(double pixels, int own, double stroke) => own == 0 || stroke == 0 ? pixels : pixels * Math.Clamp(own / stroke, 0.3, 1);

    /// <summary>Dark strokes thicker (<paramref name="pixels"/> above 0) or thinner by that many pixels on each side; see <c>ink-weight</c>.</summary>
    public static ImageData Weight(ImageData image, double pixels, double stroke)
    {
        if (pixels == 0)
        {
            return image;
        }

        int w = image.Width, h = image.Height;
        bool thicker = pixels > 0;
        double by = Math.Abs(pixels);
        byte[][] planes;
        if (stroke > 0)
        {
            var page = Page.Read(image);
            planes = page.Planes;
            int own = page.Ink.Stroke;
            by = Fit(by, own, stroke);
            by = thicker || own == 0 ? by : Math.Min(by, own / 4.0);             // a quarter from each side: half is left
        }
        else
        {
            planes = PillowImageOps.Bytes(image);
        }

        // Whole pixels by the darkest (lightest) of the square around each pixel, the rest of the way to one pixel more.
        int whole = (int)by;
        float rest = (float)(by - whole);
        if (whole == 0 && rest < 0.05f)
        {
            return image;
        }

        for (int c = 0; c < planes.Length; c++)
        {
            var plane = whole > 0 ? Extremes(planes[c], w, h, whole, thicker) : planes[c];
            if (rest >= 0.05f)
            {
                var next = Extremes(plane, w, h, 1, thicker);
                HostParallel.For(plane.Length, 1 << 15, (first, last) =>
                {
                    for (int i = first; i < last; i++)
                    {
                        plane[i] = (byte)(plane[i] + (next[i] - plane[i]) * rest + 0.5f);
                    }
                });
            }

            planes[c] = plane;
        }

        return PillowImageOps.FromBytes(planes, h, w);
    }

    // Each pixel the darkest (or the lightest) of the (2 reach + 1)-pixel square around it: along the rows, then down the
    // columns, whole rows at a time.
    private static byte[] Extremes(byte[] plane, int w, int h, int reach, bool darkest)
    {
        var across = ArrayPool<byte>.Shared.Rent(w * h);
        try
        {
            HostParallel.For(h, ScanImageOps.Grain(w), (first, last) =>
            {
                for (int y = first; y < last; y++)
                {
                    ReadOnlySpan<byte> from = plane.AsSpan(y * w, w);
                    var to = across.AsSpan(y * w, w);
                    from.CopyTo(to);
                    for (int k = 1; k <= reach && k < w; k++)
                    {
                        Extreme(to[..(w - k)], from[k..], darkest);
                        Extreme(to[k..], from[..(w - k)], darkest);
                    }
                }
            });

            var result = GC.AllocateUninitializedArray<byte>(w * h);
            HostParallel.For(h, ScanImageOps.Grain(w), (first, last) =>
            {
                for (int y = first; y < last; y++)
                {
                    var to = result.AsSpan(y * w, w);
                    across.AsSpan(y * w, w).CopyTo(to);
                    for (int k = 1; k <= reach; k++)
                    {
                        if (y >= k)
                        {
                            Extreme(to, across.AsSpan((y - k) * w, w), darkest);
                        }

                        if (y + k < h)
                        {
                            Extreme(to, across.AsSpan((y + k) * w, w), darkest);
                        }
                    }
                }
            });
            return result;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(across);
        }
    }

    private static void Extreme(Span<byte> to, ReadOnlySpan<byte> from, bool darkest)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            for (; i <= to.Length - Vector<byte>.Count; i += Vector<byte>.Count)
            {
                Vector<byte> a = new(to[i..]), b = new(from[i..]);
                (darkest ? Vector.Min(a, b) : Vector.Max(a, b)).CopyTo(to[i..]);
            }
        }

        for (; i < to.Length; i++)
        {
            to[i] = darkest ? Math.Min(to[i], from[i]) : Math.Max(to[i], from[i]);
        }
    }

    /// <summary>Each letter's ink, its marks' too, lightened to a strength of its own between full and 1 - <paramref name="amount"/>.</summary>
    public static ImageData Strength(ImageData image, double amount, int seed)
    {
        if (amount == 0)
        {
            return image;
        }

        var page = Page.Read(image);
        var owner = page.Ink.Owner;
        var random = new Random(seed);
        var keep = new float[owner.Length];
        for (int i = 0; i < keep.Length; i++)
        {
            float strength = (float)(1 - amount * random.NextDouble());
            keep[i] = page.Ink.IsText(i) ? strength : 1;
        }

        for (int i = 0; i < keep.Length; i++)
        {
            keep[i] = owner[i] >= 0 ? keep[owner[i]] : keep[i];
        }

        return Lighten(page, new ByPart(keep));
    }

    /// <summary>Each dot or mark erased with chance <paramref name="chance"/>.</summary>
    public static ImageData DotLoss(ImageData image, double chance, int seed)
    {
        if (chance == 0)
        {
            return image;
        }

        var page = Page.Read(image);
        var owner = page.Ink.Owner;
        var random = new Random(seed);
        var keep = new float[owner.Length];
        for (int i = 0; i < keep.Length; i++)
        {
            keep[i] = owner[i] >= 0 && random.NextDouble() < chance ? 0 : 1;
        }

        return Lighten(page, new ByPart(keep));
    }

    /// <summary>
    /// Letters damaged in up to <paramref name="share"/> of the words; see <c>char-loss</c>. A "letter" is a slice of its word
    /// about half as wide as the line's letters are tall, so joined scripts lose pieces of the same size.
    /// </summary>
    public static ImageData CharLoss(ImageData image, double share, double word, double keep, double partial, Loss kind, int seed)
    {
        if (share == 0)
        {
            return image;
        }

        var page = Page.Read(image);
        var (words, of) = page.Ink.Words();
        if (words.Length == 0)
        {
            return image;
        }

        var parts = page.Ink.Parts;
        var owner = page.Ink.Owner;
        var marks = new List<int>?[words.Length];                                // each word's dots and marks
        for (int i = 0; i < of.Length; i++)
        {
            if (owner[i] >= 0 && of[i] >= 0)
            {
                (marks[of[i]] ??= []).Add(i);
            }
        }

        var columns = new float[]?[words.Length];                                // a damaged word's columns: the ink each keeps
        var lost = new bool[of.Length];                                          // the marks that go
        var middles = new float[of.Length];
        for (int i = 0; i < middles.Length; i++)
        {
            middles[i] = 0.5f * (parts[i].Left + parts[i].End);
        }

        var random = new Random(seed);
        var order = new int[words.Length];
        for (int k = 0; k < order.Length; k++)
        {
            order[k] = k;
        }

        random.Shuffle(order);
        int next = 0;
        if (words.Length > 1 && random.NextDouble() < partial)
        {
            Damage(order[next++], strong: true);
        }

        int hit = Math.Min(words.Length, next + (int)Math.Round(random.NextDouble() * share * words.Length));
        while (next < hit)
        {
            Damage(order[next++], strong: false);
        }

        return Lighten(page, new ByColumn(words, of, columns, lost));

        void Damage(int w, bool strong)
        {
            int width = words[w].End - words[w].Left;
            int letters = Math.Max(1, (int)Math.Round(width / Math.Max(3, 0.5 * words[w].Height))), erased = 0;
            var ink = columns[w] = new float[width];
            Array.Fill(ink, 1);
            var which = new int[letters];
            for (int k = 0; k < letters; k++)
            {
                which[k] = k;
            }

            random.Shuffle(which);
            double part = strong ? 0.6 + 0.25 * random.NextDouble() : Math.Min(0.1, word) + random.NextDouble() * Math.Max(0, word - 0.1);
            int count = Math.Clamp((int)Math.Round(part * letters), 1, letters);
            foreach (int k in which.AsSpan(0, count))
            {
                int from = (int)((long)width * k / letters), to = (int)((long)width * (k + 1) / letters);
                var loss = kind != Loss.Any ? kind : strong ? (Loss)(1 + random.Next(3)) : random.NextDouble() switch
                {
                    < 0.3 => Loss.Marks,
                    < 0.6 => Loss.Cut,
                    < 0.8 => Loss.Fade,
                    _ => Loss.Erase,
                };
                if (loss == Loss.Erase && erased + 1 > keep * letters || loss == Loss.Marks && !LoseMarks(w, from, to) && kind == Loss.Any)
                {
                    loss = Loss.Cut;
                }

                switch (loss)
                {
                    case Loss.Erase:
                        ink.AsSpan(from, to - from).Clear();
                        erased++;
                        break;
                    case Loss.Fade:
                        ink.AsSpan(from, to - from).Fill(strong ? 0.1f : 0.2f + 0.25f * (float)random.NextDouble());
                        break;
                    case Loss.Cut:
                        int band = Math.Max(1, (int)((to - from) * ((strong ? 0.5 : 0.3) + 0.2 * random.NextDouble())));
                        ink.AsSpan(from + random.Next(to - from - band + 1), band).Clear();
                        break;
                }
            }
        }

        // The marks standing on the word's columns [from, to) go; whether there were any.
        bool LoseMarks(int w, int from, int to)
        {
            bool any = false;
            foreach (int m in marks[w] ?? [])
            {
                float x = middles[m] - words[w].Left;
                if (x >= from - Soft && x < to + Soft)
                {
                    any = lost[m] = true;
                }
            }

            return any;
        }
    }

    // How far each part of the page's ink is moved, up to `most` pixels up or down and half of that sideways: a letter by itself, its marks with it.
    private static (int X, int Y)[] Shifts(Page page, int most, int seed)
    {
        var owner = page.Ink.Owner;
        var random = new Random(seed);
        var shift = new (int X, int Y)[owner.Length];
        for (int i = 0; i < shift.Length; i++)
        {
            (int, int) drawn = (random.Next(-(most / 2), most / 2 + 1), random.Next(-most, most + 1));
            shift[i] = page.Ink.IsText(i) ? drawn : default;
        }

        for (int i = 0; i < shift.Length; i++)
        {
            shift[i] = owner[i] >= 0 ? shift[owner[i]] : shift[i];
        }

        return shift;
    }

    /// <summary>Moves <paramref name="points"/> to where <see cref="Jitter"/> puts what they show: each with the smallest part of the ink it is on, or at the edge of.</summary>
    public static void Jittered(Span<(float X, float Y)> points, ImageData image, double pixels, double stroke, int seed)
    {
        const float Beside = 1.5f;                                               // pixels: a soft edge
        if (pixels == 0 || points.Length == 0)
        {
            return;
        }

        var page = Page.Read(image);
        int most = (int)Math.Round(Fit(pixels, page.Ink.Stroke, stroke));
        if (most == 0)
        {
            return;
        }

        var shift = Shifts(page, most, seed);
        var parts = page.Ink.Parts;
        foreach (ref var point in points)
        {
            int on = -1;
            long least = long.MaxValue;
            for (int i = 0; i < parts.Length; i++)
            {
                ref readonly var part = ref parts[i];
                if (point.X >= part.Left - Beside && point.X <= part.End + Beside && point.Y >= part.Top - Beside && point.Y <= part.Bottom + Beside && (long)(part.End - part.Left) * (part.Bottom - part.Top) is var size && size < least)
                {
                    (on, least) = (i, size);
                }
            }

            point = on < 0 ? point : (point.X + shift[on].X, point.Y + shift[on].Y);
        }
    }

    /// <summary>Each letter, its marks with it, moved up to <paramref name="pixels"/> up or down and half of that sideways; see <c>glyph-jitter</c>.</summary>
    public static ImageData Jitter(ImageData image, double pixels, double stroke, int seed)
    {
        if (pixels == 0)
        {
            return image;
        }

        var page = Page.Read(image);
        int most = (int)Math.Round(Fit(pixels, page.Ink.Stroke, stroke));
        if (most == 0)
        {
            return image;
        }

        var shift = Shifts(page, most, seed);

        // Paper where a letter stood, then every letter with its soft edge where it goes: the darker where two meet. The
        // ones that stay are drawn too: a neighbour that left may have taken some of their edge.
        var planes = page.Planes;
        var output = Copy(planes);
        int w = page.Width, h = page.Height;
        foreach (ref readonly var run in page.Ink.Runs)
        {
            if (shift[run.Part] is not (0, 0))
            {
                Cover(page, run, new Clear(planes, output, page.Paper));
            }
        }

        foreach (ref readonly var run in page.Ink.Runs)
        {
            Cover(page, run, new Place(planes, output, shift[run.Part].X, shift[run.Part].Y, w, h));
        }

        return PillowImageOps.FromBytes(output, h, w);
    }

    private static byte[][] Copy(byte[][] planes)
    {
        var copy = new byte[planes.Length][];
        for (int c = 0; c < copy.Length; c++)
        {
            copy[c] = planes[c].AsSpan().ToArray();
        }

        return copy;
    }

    // What is done to a pixel of a letter, its soft edge included.
    private interface IInkPixel
    {
        void At(int x, int y, int i);
    }

    // The pixels of a run and of its soft edge: what is around it and not another letter's ink. A pixel may come more than
    // once (from the runs above and below), so what is done to it is computed from the image as it was.
    private static void Cover<T>(Page page, in InkParts.Run run, T pixel)
        where T : struct, IInkPixel
    {
        int w = page.Width, dark = page.Dark;
        var grey = page.Grey;
        int left = Math.Max(0, run.First - Soft), right = Math.Min(w, run.End + Soft);
        int top = Math.Max(0, run.Row - Soft), bottom = Math.Min(page.Height - 1, run.Row + Soft);
        for (int y = top; y <= bottom; y++)
        {
            for (int x = left, i = y * w + left; x < right; x++, i++)
            {
                if (grey[i] >= dark || (y == run.Row && x >= run.First && x < run.End))
                {
                    pixel.At(x, y, i);
                }
            }
        }
    }

    private readonly struct Clear(byte[][] from, byte[][] to, byte[] paper) : IInkPixel
    {
        public void At(int x, int y, int i)
        {
            for (int c = 0; c < from.Length; c++)
            {
                to[c][i] = Math.Max(from[c][i], paper[c]);
            }
        }
    }

    private readonly struct Place(byte[][] from, byte[][] to, int dx, int dy, int w, int h) : IInkPixel
    {
        public void At(int x, int y, int i)
        {
            if ((uint)(x + dx) >= (uint)w || (uint)(y + dy) >= (uint)h)
            {
                return;
            }

            int at = i + dy * w + dx;
            for (int c = 0; c < from.Length; c++)
            {
                to[c][at] = Math.Min(to[c][at], from[c][i]);
            }
        }
    }

    // How much of its ink a part keeps in a column (1 all of it, 0 none).
    private interface IInkKept
    {
        bool Touches(int part);

        float Kept(int part, int x);
    }

    private readonly struct ByPart(float[] keep) : IInkKept
    {
        public bool Touches(int part) => keep[part] < 1;

        public float Kept(int part, int x) => keep[part];
    }

    private readonly struct ByColumn(InkParts.Word[] words, int[] of, float[]?[] columns, bool[] lost) : IInkKept
    {
        public bool Touches(int part) => of[part] >= 0 && columns[of[part]] is not null;

        public float Kept(int part, int x)
        {
            if (lost[part])
            {
                return 0;
            }

            var ink = columns[of[part]]!;
            int at = x - words[of[part]].Left;
            return at < -Soft || at >= ink.Length + Soft ? 1 : ink[Math.Clamp(at, 0, ink.Length - 1)];
        }
    }

    // The page with each part's ink lightened toward the paper to what `kept` says it keeps.
    private static ImageData Lighten<T>(Page page, T kept)
        where T : struct, IInkKept
    {
        var output = Copy(page.Planes);
        foreach (ref readonly var run in page.Ink.Runs)
        {
            if (kept.Touches(run.Part))
            {
                Cover(page, run, new Fade<T>(page.Planes, output, page.Paper, run.Part, kept));
            }
        }

        return PillowImageOps.FromBytes(output, page.Height, page.Width);
    }

    private readonly struct Fade<T>(byte[][] from, byte[][] to, byte[] paper, int part, T kept) : IInkPixel
        where T : struct, IInkKept
    {
        public void At(int x, int y, int i)
        {
            float keep = kept.Kept(part, x);
            if (keep >= 1)
            {
                return;
            }

            for (int c = 0; c < from.Length; c++)
            {
                byte ink = from[c][i], white = paper[c];
                if (ink < white)
                {
                    to[c][i] = (byte)(white - (white - ink) * keep + 0.5f);
                }
            }
        }
    }
}
