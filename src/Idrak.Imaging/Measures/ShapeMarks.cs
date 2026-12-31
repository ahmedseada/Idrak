// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Imaging.Measures;

/// <summary>
/// What a mark on a page (a drawing, a picture, ink that is no text and no line) looks like, however it was found: what its
/// likely kind is told by.
/// </summary>
/// <param name="X">Its box's left edge.</param>
/// <param name="Y">Its top edge.</param>
/// <param name="Width">Its width.</param>
/// <param name="Height">Its height.</param>
internal readonly record struct MarkLook(float X, float Y, float Width, float Height)
{
    /// <summary>The share of its box that is ink.</summary>
    public float Density { get; init; }

    /// <summary>How thick its strokes are; 0 when it is not made of strokes.</summary>
    public float Stroke { get; init; }

    /// <summary>How long its longest stroke is, over its box's longer side: a line across it 1, a scribble several times that.</summary>
    public float Reach { get; init; }

    /// <summary>How long all its strokes are together, over its box's longer side.</summary>
    public float Way { get; init; }

    /// <summary>Whether something goes round it (a ring, a frame) with more of it inside.</summary>
    public bool Rim { get; init; }

    /// <summary>The colour of its ink, on average.</summary>
    public ShapeColour Ink { get; init; }

    /// <summary>How far its ink is of one hue: 1 all of it, or of no colour.</summary>
    public float OneHue { get; init; }

    /// <summary>How many pieces it is of: letters, strokes, a rim.</summary>
    public int Pieces { get; init; }

    /// <summary>How tall its tallest piece is, over its height: little for lines of words, much for a drawing or a rim.</summary>
    public float Tallest { get; init; }

    /// <summary>How it is turned, counterclockwise in degrees.</summary>
    public float Turn { get; init; }

    /// <summary>Whether it lies over the page's text.</summary>
    public bool OverText { get; init; }

    /// <summary>Whether text stands on its level, to its left and to its right, close by: it is part of a line.</summary>
    public bool InText { get; init; }
}

/// <summary>
/// The likely kind of a mark by its look and place, for drawings and for scans alike: a signature is thin long strokes taller
/// than wide text, below the page's head; a stamp has a rim, or is coloured or turned or lies over text, below the head too;
/// an emblem is compact, at the head, or alone in the page's middle. Anything else is a picture. No kind of document is
/// known here: only shape, ink, colour and place.
/// </summary>
internal static class ShapeMarks
{
    // A signature: its strokes no thicker than this share of its smaller side, its ink no more than this share of its box, its
    // longest stroke at least this many times its longer side, its width over its height in this range.
    private const float ThinStroke = 0.11f, SparseInk = 0.24f, LongStroke = 1.25f, NarrowestHand = 0.6f, WidestHand = 9f;

    // In one ink of a colour: all its strokes together this many times its longer side, of this many pieces at most, a little
    // denser and narrower.
    private const float LongWay = 1.6f, InkedHand = 0.26f, NarrowestInked = 0.4f;
    private const int HandPieces = 12;

    // A compact mark: its width over its height in this range.
    private const float NarrowestMark = 0.3f, WidestMark = 5f;

    // An emblem's smaller side, a share of the page's width: a lower one is a word.
    private const float SmallestEmblem = 0.023f;

    // A stamp: its width over its height, its smallest size (told by its rim; by its pieces alone) as a share of the page's
    // width, the most of its box that is ink (and where its pieces tell it), and from how many pieces on it is of words.
    private const float NarrowestStamp = 0.5f, WidestStamp = 3.6f, SmallestStamp = 0.04f, WordyStamp = 0.07f, DensestStamp = 0.6f, SparseStamp = 0.5f;
    private const int StampPieces = 8;

    // One of a stamp's pieces is at least this share of its height: a block of words alone is print.
    private const float DrawnPiece = 0.3f;

    // Ink of one hue, and ink that has a colour.
    private const float OneInk = 0.9f, Inked = 0.15f;

    // A part of a mark is a large one from this share of the mark's longer side on; a hand's ink is in large parts, at least
    // this share of it.
    private const float LargePart = 0.2f, MostlyLarge = 0.7f;

    // A hand's ink is at least this dark: a paler mark is one behind the text.
    private const float Written = 0.3f;

    // A mark is turned from this many degrees on.
    private const float Turned = 2.5f;

    // A frame's corners are round from this radius on (a share of its smaller side); a ring or a frame with words in it is an
    // emblem up to this size, a share of the page's width.
    private const float RoundCorner = 0.05f, SmallMark = 0.25f;

    // A mark in a stamp smaller than this share of it is a part of the stamp; a hand's strokes over one are larger.
    private const float InStamp = 0.3f;

    /// <summary>What comes this near to the page's edge (a share of its width) runs to it.</summary>
    internal const float AtEdge = 0.012f;

    // Below this share of the page's height stands what the foot of every page has.
    private const float LastStrip = 0.945f;

    // An emblem alone on its page: its middle no further from the page's than this share of its width, at least this large.
    private const float Middle = 0.1f, LargeMark = 0.08f;

    /// <summary>
    /// The kind of the mark <paramref name="look"/> on a page <paramref name="width"/> by <paramref name="height"/>;
    /// <paramref name="hand"/> says whether it may be a hand's writing (on an image that is told before: <see cref="ShapeHands"/>).
    /// </summary>
    public static string Kind(in MarkLook look, float width, float height, ShapeSettings settings, bool hand = true)
    {
        float size = Math.Max(look.Width, look.Height) / width, aspect = look.Width / Math.Max(look.Height, 1e-3f), top = look.Y / height, middle = (look.Y + look.Height / 2) / height;
        if (!settings.Likely || size < settings.MarkLeast || size > settings.MarkMost)
        {
            return ShapeKinds.Picture;
        }

        if (look.X <= AtEdge * width || look.Y <= AtEdge * width || look.X + look.Width >= (1 - AtEdge) * width || look.Y + look.Height >= height - AtEdge * width)
        {
            return ShapeKinds.Picture;                                           // what runs to the page's edge is its decoration
        }

        bool below = top >= settings.Foot;
        if (hand && below && !look.Rim && look.Ink.Darkness >= Written && IsHand(look, aspect))
        {
            return ShapeKinds.Signature;
        }

        // A stamp is pressed on in one ink: it has a rim, or, where its ink has a colour, it lies over text or turned, or is of
        // many pieces (words round or under a drawing).
        if (below && aspect >= NarrowestStamp && aspect <= WidestStamp && size >= SmallestStamp && !look.InText && look.Density <= DensestStamp)
        {
            bool one = look.OneHue >= OneInk, inked = one && IsInked(look.Ink);
            if (look.Rim && one || inked && (look.OverText || Math.Abs(look.Turn) >= Turned || look.Pieces >= StampPieces && look.Tallest >= DrawnPiece && size >= WordyStamp && look.Density <= SparseStamp && top <= LastStrip))
            {
                return ShapeKinds.Stamp;
            }
        }

        if (aspect >= NarrowestMark && aspect <= WidestMark && !look.InText && Math.Min(look.Width, look.Height) >= SmallestEmblem * width)
        {
            if (middle <= settings.Head && !look.OverText)
            {
                return ShapeKinds.Emblem;
            }

            if (Math.Abs((look.X + look.Width / 2) / width - 0.5f) <= Middle && size >= LargeMark && middle <= 0.6f && !look.OverText)
            {
                return ShapeKinds.Emblem;
            }
        }

        return ShapeKinds.Picture;
    }

    /// <summary>
    /// The likely kind of a ring, a frame or another closed shape that stands alone with words in it, or null when it is just
    /// that shape: an emblem when it is round (or its corners are) and stands at the page's head clear of the text; a stamp
    /// when it lies below, over the text or with its words turned, or is a ring in an ink the page is not printed in
    /// (<paramref name="ownInk"/>).
    /// </summary>
    public static string? Alone(FoundShape shape, bool words, float turn, bool overText, bool ownInk, float width, float height, ShapeSettings settings)
    {
        float size = Math.Max(shape.Width, shape.Height) / width, aspect = shape.Width / Math.Max(shape.Height, 1e-3f);
        if (!settings.Likely || !words || size < settings.MarkLeast || size > settings.MarkMost || aspect < NarrowestMark || aspect > WidestStamp)
        {
            return null;
        }

        if (shape.MiddleY <= settings.Head * height)
        {
            bool round = shape.Kind != ShapeKinds.Box || shape.Corner >= RoundCorner;
            return round && !overText && size <= SmallMark ? ShapeKinds.Emblem : null;
        }

        return shape.Y >= settings.Foot * height && (overText || ownInk && size >= WordyStamp && (shape.Kind is ShapeKinds.Circle or ShapeKinds.Ellipse) || Math.Max(Math.Abs(turn), Math.Abs(shape.Turn)) >= Turned) ? ShapeKinds.Stamp : null;
    }

    /// <summary>Whether ink has a colour, as a stamp's or a pen's has beside black print.</summary>
    public static bool IsInked(ShapeColour ink) => ink.Named(0).Saturation >= Inked;

    /// <summary>
    /// Whether a mark is drawn as a hand draws: thin strokes, little ink for its box, and either one long stroke, or, in one
    /// ink of a colour, a few that are long together.
    /// </summary>
    public static bool IsHand(in MarkLook look) => IsHand(look, look.Width / Math.Max(look.Height, 1e-3f));

    private static bool IsHand(in MarkLook look, float aspect)
    {
        if (look.Stroke <= 0 || look.Stroke > ThinStroke * Math.Min(look.Width, look.Height) || look.InText || aspect > WidestHand)
        {
            return false;
        }

        return look.Density <= SparseInk && look.Reach >= LongStroke && aspect >= NarrowestHand
               || look.OneHue >= OneInk && IsInked(look.Ink) && look.Pieces <= HandPieces && look.Way >= LongWay && look.Density <= InkedHand && aspect >= NarrowestInked;
    }

    /// <summary>Takes out of <paramref name="shapes"/> the lines, rings and areas that are parts of a mark: those that lie in one; and a small mark in a stamp, which is a part of it.</summary>
    public static void Clear(List<FoundShape> shapes)
    {
        var stamps = shapes.FindAll(s => s.Kind == ShapeKinds.Stamp);
        shapes.RemoveAll(s => s.Kind is ShapeKinds.Signature or ShapeKinds.Emblem or ShapeKinds.Stamp && stamps.Exists(m => m != s && s.Width * s.Height < InStamp * m.Width * m.Height && Holds(m, s)));
        var marks = shapes.FindAll(s => s.Kind is ShapeKinds.Emblem or ShapeKinds.Stamp or ShapeKinds.Signature || s is { Kind: ShapeKinds.Picture, Certainty: ShapeCertainty.Seen });
        shapes.RemoveAll(s => s.Kind is ShapeKinds.Line or ShapeKinds.Underline or ShapeKinds.Box or ShapeKinds.Grid or ShapeKinds.Circle or ShapeKinds.Ellipse or ShapeKinds.Polygon
                              or ShapeKinds.Curve or ShapeKinds.Fill or ShapeKinds.Picture && marks.Exists(m => m != s && m.Width * m.Height >= s.Width * s.Height && Holds(m, s)));

        static bool Holds(FoundShape mark, FoundShape shape)
        {
            // Most of it lies in the mark, a line by its length.
            float w = Math.Max(shape.Width, 1), h = Math.Max(shape.Height, 1);
            float across = Math.Min(shape.X + w, mark.Right) - Math.Max(shape.X, mark.X), down = Math.Min(shape.Y + h, mark.Bottom) - Math.Max(shape.Y, mark.Y);
            return across > 0 && down > 0 && across * down >= 0.7f * w * h;
        }
    }

    /// <summary>
    /// The look of a picture from its pixels, <paramref name="mask"/> (how much of it shows; null: all) laid on white, in a
    /// box of <paramref name="width"/> by <paramref name="height"/> at (<paramref name="x"/>, <paramref name="y"/>) of the page:
    /// its own box is that of what is on it, of no size when nothing is.
    /// </summary>
    public static MarkLook Of(ImageData image, ImageData? mask, float x, float y, float width, float height)
    {
        // Read on a grid of at most Most pixels a side: a picture's look needs no more.
        const int Most = 256;
        int step = Math.Max(1, (Math.Max(image.Width, image.Height) + Most - 1) / Most), w = Math.Max(1, image.Width / step), h = Math.Max(1, image.Height / step);
        var grey = new byte[w * h];
        var pixels = new ShapePixelReader(image);
        var masked = mask is null ? null : new ShapePixelReader(mask);
        var mix = new ShapeInkMix();
        bool inked = false;
        for (int row = 0; row < h; row++)
        {
            for (int column = 0; column < w; column++)
            {
                int px = column * step, py = row * step;
                var colour = pixels[px, py];
                if (masked is not null)
                {
                    colour = colour.Over(ShapeColour.White, masked[px * mask!.Width / image.Width, py * mask.Height / image.Height].Red);
                }

                float dark = colour.Darkness;
                grey[row * w + column] = (byte)Math.Clamp((int)((1 - dark) * 255 + 0.5f), 0, 255);
                if (dark > 0.15f)
                {
                    mix.Add(colour, dark);
                    inked = true;
                }
            }
        }

        // The box of its ink: a picture's own edge is often clear.
        var parts = InkParts.Find(grey, w, h, 200);
        var all = new InkParts.Part(w, h, 0, 0, 0);
        foreach (var part in parts.Parts)
        {
            all = new InkParts.Part(Math.Min(all.Left, part.Left), Math.Min(all.Top, part.Top), Math.Max(all.End, part.End), Math.Max(all.Bottom, part.Bottom), all.Ink + part.Ink);
        }

        if (all.Width <= 0)
        {
            return new MarkLook(x, y, 0, 0);                                     // nothing is on it
        }

        var look = Of(parts, null, all);
        look = look with { Rim = look.Rim || ShapeRims.Find(parts, null, all) is not null };
        float scale = width / w;
        return look with
        {
            X = x + all.Left * width / w, Y = y + all.Top * height / h, Width = all.Width * width / w, Height = all.Height * height / h, Stroke = look.Stroke * scale, Ink = inked ? mix.Colour : ShapeColour.White, OneHue = mix.OneHue,
        };
    }

    /// <summary>
    /// The look of the parts of <paramref name="parts"/> that <paramref name="own"/> says (null: all) within
    /// <paramref name="box"/>, in pixels, its colour left out.
    /// </summary>
    public static MarkLook Of(InkParts parts, HashSet<int>? own, InkParts.Part box)
    {
        long ink = 0, longest = 0, large = 0;
        int widest = -1, side = Math.Max(box.Width, box.Height), pieces = 0, tallest = 0;
        var all = parts.Parts;
        for (int i = 0; i < all.Length; i++)
        {
            if (own is null || own.Contains(i))
            {
                ink += all[i].Ink;
                tallest = Math.Max(tallest, all[i].Height);
                pieces += Math.Max(all[i].Width, all[i].Height) >= 0.02f * side ? 1 : 0;
                long diagonal = Math.Max(all[i].Width, all[i].Height);
                large += diagonal >= LargePart * side ? all[i].Ink : 0;
                if (diagonal > longest)
                {
                    (longest, widest) = (diagonal, i);
                }
            }
        }

        var look = new MarkLook(box.Left, box.Top, box.Width, box.Height) { Density = (float)ink / Math.Max(1, (long)box.Width * box.Height), Pieces = pieces, Tallest = (float)tallest / Math.Max(1, box.Height) };
        if (widest < 0)
        {
            return look;
        }

        // The strokes of the longest part: how thick they are, and so how long the way along the large parts is. Many small
        // parts (a drawing with words under it) are no hand's.
        float stroke = Thickness(parts, widest);
        return look with
        {
            Stroke = stroke, Way = ink / Math.Max(stroke, 1) / Math.Max(1, side), Reach = large >= MostlyLarge * ink ? large / Math.Max(stroke, 1) / Math.Max(1, side) : 0, Rim = Surrounds(parts, widest, own, box),
        };
    }

    // How thick a part's strokes are: its ink over the length of its edge on one side (half of all its edge).
    private static float Thickness(InkParts parts, int part)
    {
        long ink = 0, edge = 0;
        var runs = parts.Runs;
        int above = 0;
        for (int i = 0; i < runs.Length; i++)
        {
            ref readonly var run = ref runs[i];
            if (run.Part != part)
            {
                continue;
            }

            // Its two ends, and its top and foot: all of both, less twice what it shares with the row over it.
            int length = run.End - run.First;
            ink += length;
            edge += 2 + 2 * length;
            while (above < i && runs[above].Row < run.Row - 1)
            {
                above++;
            }

            for (int k = above; k < i && runs[k].Row < run.Row && runs[k].First < run.End; k++)
            {
                if (runs[k].Part == part)
                {
                    edge -= 2 * Math.Max(0, Math.Min(runs[k].End, run.End) - Math.Max(runs[k].First, run.First));
                }
            }
        }

        // An edge counted along rows and columns is longer than it is by about a quarter for strokes that run every way.
        return Math.Max(1, 2 * ink / Math.Max(1, edge * 0.8f));
    }

    // Whether the largest part goes round the mark: its box is nearly the mark's, its ink stays near the edge of it, and
    // others stand inside.
    private static bool Surrounds(InkParts parts, int part, HashSet<int>? own, InkParts.Part box)
    {
        var all = parts.Parts;
        var rim = all[part];
        if (rim.Width < 0.85f * box.Width || rim.Height < 0.85f * box.Height)
        {
            return false;
        }

        // The ink of the rim on every side: a run near the left end and one near the right end in most of its rows.
        int both = 0, inside = 0, row = -1, first = 0, end = 0;
        float slack = 0.32f * rim.Width;
        foreach (ref readonly var run in parts.Runs)
        {
            if (run.Part != part)
            {
                continue;
            }

            if (run.Row != row)
            {
                both += row >= 0 && IsBoth(first, end) ? 1 : 0;
                (row, first, end) = (run.Row, run.First, run.End);
            }

            end = Math.Max(end, run.End);
        }

        both += row >= 0 && IsBoth(first, end) ? 1 : 0;
        for (int i = 0; i < all.Length; i++)
        {
            var other = all[i];
            inside += i != part && (own is null || own.Contains(i)) && other.Left > rim.Left && other.End < rim.End && other.Top > rim.Top && other.Bottom < rim.Bottom ? other.Ink : 0;
        }

        bool hollow = rim.Ink < 0.5f * rim.Width * rim.Height;
        return hollow && both >= 0.75f * rim.Height && inside > 0.01f * rim.Width * rim.Height;

        bool IsBoth(int from, int to) => from - rim.Left <= slack && rim.End - to <= slack;
    }
}

/// <summary>Reads an image's colours pixel by pixel, from its bytes where it holds them.</summary>
internal sealed class ShapePixelReader
{
    private readonly ReadOnlyMemory<byte>[]? _planes;
    private readonly float[]? _levels, _pixels;
    private readonly int _width, _size, _channels;

    public ShapePixelReader(ImageData image)
    {
        (_width, _size, _channels) = (image.Width, image.Width * image.Height, image.Channels);
        if (image.TryGetPlanes(out var planes, out var levels))
        {
            (_planes, _levels) = ([.. planes], levels.ToArray());
        }
        else
        {
            _pixels = image.Pixels;
        }
    }

    /// <summary>Whether it is in colour.</summary>
    public bool IsColour => _channels >= 3;

    public ShapeColour this[int x, int y]
    {
        get
        {
            int at = y * _width + x;
            if (_channels < 3)
            {
                float level = Level(0, at);
                return new ShapeColour(level, level, level);
            }

            return new ShapeColour(Level(0, at), Level(1, at), Level(2, at));
        }
    }

    private float Level(int plane, int at) => _planes is not null ? _levels![_planes[plane].Span[at]] : _pixels![plane * _size + at];
}
