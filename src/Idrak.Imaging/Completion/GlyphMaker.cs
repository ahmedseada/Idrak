// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using Idrak.Abstraction.Text;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging.Completion;

/// <summary>How far a glyph's parts may come from: the font alone, donor fonts too, strokes too.</summary>
internal enum PartsFrom
{
    Font, Donors, Strokes,
}

/// <summary>A glyph made (or found) for a character: its shape and advance, how it came to be, and the font's own glyph it is (0 for a new one).</summary>
internal sealed record MadeShape(GlyphShape Shape, double Advance, FontCompletionWay Way, string How, int Own = 0);

/// <summary>Which ways of making a glyph are used.</summary>
internal readonly record struct MakerSteps(bool Compose, bool Donors, bool Draw);

/// <summary>
/// Makes the glyphs a font lacks, each to the font's look (<see cref="FontStyle"/>) and by the data's recipes: put
/// together from the font's own glyphs, taken from a donor and restyled, or drawn from strokes. Every answer depends on
/// the font, the donors, the data and the character alone, so characters are made on any number of threads alike.
/// </summary>
internal sealed class GlyphMaker(SourceFont font, FontStyle style, CompletionData data, IReadOnlyList<FontStyle> donors, MakerSteps steps, double gapScale)
{
    private const int Deepest = 9;

    // The characters being made, one for the sake of the other: a character is never made from itself.
    private sealed record Chain(int Character, Chain? Up)
    {
        private readonly int _length = 1 + (Up?._length ?? 0);

        public bool Closes(int character)
        {
            if (_length > Deepest)
            {
                return true;
            }

            for (var c = this; c is not null; c = c.Up)
            {
                if (c.Character == character)
                {
                    return true;
                }
            }

            return false;
        }
    }

    private readonly ConcurrentDictionary<(string Letter, string Form), SplitLetter?> _split = [];
    private readonly ConcurrentDictionary<(SkeletonForm Shape, string Form), (string Text, Attachment[] Attachments)[]> _like = [];
    private readonly ConcurrentDictionary<(Skeleton Skeleton, string Form), Extent> _drawnBoxes = [];
    private readonly ConcurrentDictionary<int, string> _pages = [];

    /// <summary>A letter's glyph taken apart: the shape shared with its like, and what is written above and below it.</summary>
    private sealed record SplitLetter(GlyphShape Body, GlyphShape Above, GlyphShape Below, double Advance);

    public FontStyle Style => style;

    /// <summary>The glyph of <paramref name="character"/> (in <paramref name="form"/>, for a letter that joins), or null when no way of making one is left.</summary>
    public MadeShape? Make(int character, string? form) => Unformed(character, form) ?? Resolve(character, form, steps.Draw ? PartsFrom.Strokes : steps.Donors ? PartsFrom.Donors : PartsFrom.Font, null);

    // A letter the font has, in a form it shows by the letter standing alone where it joins the others of the same shape: the
    // form as those have it. Null for every other.
    private MadeShape? Unformed(int character, string? form)
    {
        if (form is not ("init" or "medi") || !data.Letters.TryGetValue(character, out var letter) || !letter.Skeleton.Forms.TryGetValue(form, out var shape) || !font.Joins(character))
        {
            return null;
        }

        string text = char.ConvertFromUtf32(character);
        if (OwnLetter(text, form) is null || HasForm(text, form) || !SourceFont.Same(OwnLetter(text, form), OwnLetter(text, "isol")) || !Array.Exists(Like(shape, form), l => l.Text != text && OwnLetter(l.Text, form) is not null && HasForm(l.Text, form)))
        {
            return null;
        }

        return Joined(text, letter.Skeleton, letter.Attachments, form, steps.Draw ? PartsFrom.Strokes : steps.Donors ? PartsFrom.Donors : PartsFrom.Font, new Chain(character, null));
    }

    /// <summary>A character for a message: itself when it is plain ASCII, else its code.</summary>
    public static string Named(int character) =>
        character is > 0x20 and < 0x7F ? ((char)character).ToString() : string.Create(CultureInfo.InvariantCulture, $"U+{character:X4}");

    private MadeShape? Resolve(int character, string? form, PartsFrom from, Chain? up)
    {
        if (font.Draw(character, form) is { } own)
        {
            bool reached = font.Reached.TryGetValue(character, out var how);
            return new MadeShape(own.Shape, own.Advance, reached ? FontCompletionWay.Found : FontCompletionWay.Present, reached ? how.How : "", own.Glyphs.Length == 1 ? own.Glyphs[0] : 0);
        }

        if (up is not null && up.Closes(character))
        {
            return null;
        }

        var depth = new Chain(character, up);
        if (data.Letters.TryGetValue(character, out var letter))
        {
            return Joined(char.ConvertFromUtf32(character), letter.Skeleton, letter.Attachments, form ?? "isol", from, depth);
        }

        foreach (var ligature in data.Ligatures)
        {
            foreach (var (written, code) in ligature.Codes)
            {
                if (code == character)
                {
                    return Ligature(ligature, written, from, depth);
                }
            }
        }

        var recipes = data.Glyphs.GetValueOrDefault(character) ?? [];
        if (steps.Compose)
        {
            foreach (var recipe in recipes)
            {
                if (recipe.Same >= 0 && Resolve(recipe.Same, form, PartsFrom.Font, depth) is { } same)
                {
                    return same with { Way = same.Own > 0 ? FontCompletionWay.Found : same.Way, How = $"the same glyph as {Named(recipe.Same)}" };
                }

                if (recipe.Parts.Length > 0 && Composed(character, recipe, PartsFrom.Font, depth) is { } composed)
                {
                    return composed;
                }
            }

            if (Accented(character, PartsFrom.Font, PartsFrom.Font, depth) is { } accented)
            {
                return accented;
            }
        }

        if (from >= PartsFrom.Donors && steps.Donors)
        {
            if (steps.Compose && Accented(character, PartsFrom.Font, PartsFrom.Donors, depth) is { } accented)
            {
                return accented;
            }

            if (Taken(char.ConvertFromUtf32(character), character, form) is { } taken)
            {
                return taken;
            }
        }

        if (from < PartsFrom.Strokes || !steps.Draw)
        {
            return null;
        }

        foreach (var recipe in recipes)
        {
            if (recipe.Same >= 0 && Resolve(recipe.Same, form, from, depth) is { } same)
            {
                return same with { How = $"the same glyph as {Named(recipe.Same)}, {Spoken(same)}" };
            }

            if (recipe.IsDrawn)
            {
                return Drawn(character, recipe);
            }
        }

        // Its parts (or its letter and marks) with whatever of them the font lacks drawn.
        foreach (var recipe in recipes)
        {
            if (recipe.Parts.Length > 0 && Composed(character, recipe, from, depth) is { } composed)
            {
                return composed;
            }
        }

        return Accented(character, from, from, depth);
    }

    private static string Spoken(MadeShape shape) => shape.Way == FontCompletionWay.Present ? "the font's own" : shape.Way.ToString().ToLowerInvariant();

    private static FontCompletionWay Last(FontCompletionWay a, FontCompletionWay b) => a > b ? a : b;

    // ---- drawn ----

    private MadeShape Drawn(int character, GlyphRecipe recipe)
    {
        var page = style.Page(recipe.Grid!);
        bool mark = data.GroupOf(character) is { } group && group.Marks.Contains(character);
        if (mark)
        {
            var shape = Strokes(recipe.Items, page, recipe.Width, false, false).Leaned(page.Pen.Slope);
            return new MadeShape(PlacedMark(shape, character), 0, FontCompletionWay.Drawn, "drawn");
        }

        double room = recipe.Advance * font.Units;
        var (left, right) = recipe.Sides ?? (1, 1);
        double width = recipe.Width;
        if (room > 0)
        {
            // An advance given as a share of the em: the drawing is as wide as it leaves room for.
            var stretched = Strokes(recipe.Items, page, width, false, false);
            var box = stretched.Bounds;
            double ink = Math.Max(1, room - (left + right) * page.Bearing), scale = box.Width > page.Pen.Stem * 1.5 ? ink / box.Width : 1;
            stretched = stretched.Transformed(scale, 0, 0, 1, (room - box.Width * scale) / 2 - box.MinX * scale, 0);
            return new MadeShape(stretched, room, FontCompletionWay.Drawn, "drawn");
        }

        var drawn = Strokes(recipe.Items, page, width, false, false);
        return Spaced(character, drawn, page, left, right, FontCompletionWay.Drawn, "drawn");
    }

    // A new glyph set in the font's own spacing (or in the width its kind is written in), then leaned as the font leans.
    private MadeShape Spaced(int character, GlyphShape upright, FontPage page, double left, double right, FontCompletionWay way, string how)
    {
        var box = upright.Bounds;
        double advance = box.Width + (left + right) * page.Bearing, shift = left * page.Bearing - box.MinX;
        if (UniformWidth(character) is { } uniform)
        {
            double most = uniform * 0.94;
            if (box.Width > most)
            {
                upright = upright.Scaled(most / box.Width, 1);
                box = upright.Bounds;
            }

            (advance, shift) = (uniform, (uniform - box.Width) / 2 - box.MinX);
        }

        var shape = upright.Moved(shift, 0);
        return new MadeShape(Leaned(shape, page), Math.Max(0, Math.Round(advance)), way, how);
    }

    // Leaned about the middle of a small letter's height, so the spacing on both sides stays even.
    private GlyphShape Leaned(GlyphShape shape, FontPage page)
    {
        double slope = page.Pen.Slope;
        return slope == 0 ? shape : shape.Transformed(1, 0, slope, 1, -slope * page.Rule.UnitOf * page.Unit / 2, 0);
    }

    // The advance every character of its kind has (digits), where the font writes them equally wide or has none to say.
    private double? UniformWidth(int character)
    {
        foreach (var (characters, like, otherwise) in data.Widths)
        {
            if (!characters.Contains(character))
            {
                continue;
            }

            foreach (var range in like)
            {
                double least = double.MaxValue, most = 0;
                int count = 0;
                foreach (int c in range)
                {
                    if (font.Has(c))
                    {
                        double advance = font.Face.Advance(font.Glyph(c));
                        (least, most) = (Math.Min(least, advance), Math.Max(most, advance));
                        count++;
                    }
                }

                if (count > 1)
                {
                    return most - least <= 0.004 * font.Units ? most : null;
                }
            }

            return Math.Round(style[otherwise]);
        }

        return null;
    }

    // The strokes, dots and filled shapes of a drawing, in the font's pen, upright. A stroke that ends on a side the glyph
    // joins its neighbour at is cut upright there, a hair past the edge so the two always meet.
    private GlyphShape Strokes(DrawnItem[] items, FontPage page, double width, bool joinsLeft, bool joinsRight)
    {
        var shapes = new GlyphShape[items.Length];
        double meet = 0.004 * font.Units;
        for (int i = 0; i < items.Length; i++)
        {
            var item = items[i];
            if (item is { Dot: true, Path: { } outline })
            {
                double share = Math.Min(page.Dot.Height, Math.Sqrt(Math.Abs(page.Dot.Shape.Area) * 4 / Math.PI)) * item.Size / 100, left = page.Point(new Vec(item.At.X, 0), width, 1).X, foot = page.Y(item.At.Y);
                shapes[i] = GlyphShape.Filled(outline.Mapped(v => new Vec(left + v.X * share, foot + v.Y * share)));
                continue;
            }

            if (item.Dot)
            {
                var dot = page.Dot;
                double h = dot.Height * item.Size, x = page.Point(new Vec(item.At.X, 0), width, 1).X, y = page.Y(item.At.Y) + (item.Rest == MeasureKind.Bottom ? h / 2 : item.Rest == MeasureKind.Top ? -h / 2 : 0);
                shapes[i] = dot.Shape.Scaled(item.Size, item.Size).Moved(x, y);
                continue;
            }

            if (item.Fill)
            {
                double full = page.Width(width);
                shapes[i] = GlyphShape.Filled(item.Path!.Mapped(v => new Vec(page.Inset && width > 0 ? v.X / width * full : v.X * page.Unit * page.Wide, page.Y(v.Y))));
                continue;
            }

            var path = Cleared(item.Path!.Mapped(v => page.Point(v, width, item.Pen)), items, page, width, item.Pen);
            var usual = page.Pen.Round ? StrokeEnd.Round : StrokeEnd.Flat;
            StrokeEnd start = item.Start ?? usual, end = item.End ?? usual;
            if (!path.Closed)
            {
                (path, start) = AtEdge(path, item.Path.Start, atStart: true, start);
                (path, end) = AtEdge(path, item.Path.End, atStart: false, end);
            }

            shapes[i] = PenStroke.Draw(path, page.Pen.Stem * item.Pen, page.Pen.Bar * item.Pen, start, end, page.Pen.Round);
        }

        return GlyphShape.Of(shapes);

        // A stroke over a dot (as of ! and ?) keeps clear of it, however large the font's dots are: its foot comes up.
        static PenPath Cleared(PenPath path, DrawnItem[] items, FontPage page, double width, double pen)
        {
            var under = Array.Find(items, o => o is { Dot: true, Path: null, Rest: MeasureKind.Bottom });
            if (under is null)
            {
                return path;
            }

            var box = Extent.Empty.With(path.Start.X, path.Start.Y);
            foreach (var edge in path.Edges)
            {
                box = box.With(edge.To.X, edge.To.Y);
            }

            double dot = page.Dot.Height * under.Size, half = page.Pen.Bar * pen / 2, foot = page.Y(under.At.Y), least = foot + 1.34 * dot + half;
            double at = page.Point(new Vec(under.At.X, 0), width, 1).X, reach = (page.Dot.Width * under.Size + page.Pen.Stem * pen) / 2;
            if (box.MinY >= least || box.MinY <= foot + half || box.MaxY <= least || at + reach < box.MinX || at - reach > box.MaxX)
            {
                return path;
            }

            double scale = (box.MaxY - least) / (box.MaxY - box.MinY);
            return path.Mapped(v => new Vec(v.X, box.MaxY - (box.MaxY - v.Y) * scale));
        }

        (PenPath, StrokeEnd) AtEdge(PenPath path, Vec written, bool atStart, StrokeEnd ending)
        {
            double step = joinsLeft && Math.Abs(written.X) < 0.5 ? -meet : joinsRight && Math.Abs(written.X - width) < 0.5 ? meet : 0;
            if (step == 0)
            {
                return (path, ending);
            }

            if (atStart)
            {
                return (path with { Start = path.Start + new Vec(step, 0) }, StrokeEnd.Upright);
            }

            var edges = new List<Edge>(path.Edges);
            edges[^1] = edges[^1] with { To = edges[^1].To + new Vec(step, 0) };
            return (path with { Edges = edges }, StrokeEnd.Upright);
        }
    }

    // ---- composed ----

    private MadeShape? Composed(int character, GlyphRecipe recipe, PartsFrom from, Chain? depth)
    {
        var way = FontCompletionWay.Composed;
        var all = GlyphShape.Empty;
        double pen = 0, advance = 0, bar = 0, stem = 0;
        var named = new List<string>();
        for (int i = 0; i < recipe.Parts.Length; i++)
        {
            var part = recipe.Parts[i];
            if (part.IsDrawn)
            {
                // Strokes over the parts so far: drawn with the pen of the first part's page.
                var over = style.Page(PageOf(recipe.Parts[0].Character));
                all = GlyphShape.Of(all, Over(part, all.Bounds, over));
                named.Add(part.Items.Length == 1 ? "a stroke" : "strokes");
                continue;
            }

            if (Resolve(part.Character, part.Form, from, depth) is not { } made || made.Shape.IsEmpty)
            {
                return null;
            }

            way = Last(way, made.Way);
            var page = style.Page(PageOf(part.Character));
            var shape = made.Shape;
            double width = made.Advance;
            if (part.Body || part.Rest)
            {
                var pieces = shape.Pieces();
                var body = pieces.MaxBy(p => Math.Abs(p.Area))!;
                shape = part.Body ? body : GlyphShape.Of([.. pieces.Where(p => !ReferenceEquals(p, body))]);
                if (shape.IsEmpty)
                {
                    return null;                                                     // the two touch: neither can be told from the other
                }
            }

            // Mirrored upright, so a leaning letter's mirror image leans the way the font does.
            double lean = part.FlipX != part.FlipY ? page.Pen.Slope : 0;
            shape = lean == 0 ? shape : shape.Leaned(-lean);
            if (part.FlipX)
            {
                shape = shape.Transformed(-1, 0, 0, 1, width, 0);
            }

            if (part.FlipY)
            {
                shape = shape.Transformed(1, 0, 0, -1, 0, 2 * shape.Bounds.CenterY);
            }

            shape = lean == 0 ? shape : shape.Leaned(lean);

            if (part.Turn != 0)
            {
                double cx = part.Turn == 180 ? width / 2 : shape.Bounds.CenterX, cy = shape.Bounds.CenterY;
                shape = part.Turn switch
                {
                    90 => shape.Transformed(0, 1, -1, 0, cx + cy, cy - cx),
                    270 => shape.Transformed(0, -1, 1, 0, cx - cy, cy + cx),
                    _ => shape.Transformed(-1, 0, 0, -1, 2 * cx, 2 * cy),
                };
            }

            if (part.Size != 1)
            {
                shape = shape.Scaled(part.Size, part.Size);
                width *= part.Size;
            }

            double wanted = part.Pen > 0 ? part.Pen : 1 - (1 - part.Size) * 0.45;
            wanted = page.Pen.Times > 1 ? Math.Max(Math.Min(part.Size, wanted), wanted / page.Pen.Times) : wanted;    // heavy already: no thicker than it grew small
            if (part.Size != 1 || part.Pen > 0)
            {
                // Smaller, its strokes thinner than the font writes: brought back part of the way.
                shape = shape.Offset(Math.Max(-0.2, (wanted - part.Size) / 2) * page.Pen.Stem, Math.Max(-0.2, (wanted - part.Size) / 2) * page.Pen.Bar);
            }

            if (part.Most is var (share, high) && share * style[high] / shape.Bounds.Height is > 0 and < 1 and var fits)
            {
                shape = shape.Scaled(fits, fits);
                width *= fits;
            }

            var box = shape.Bounds;
            double dy = part.Dy * font.Units / 1000;
            if (part.Y is { } y)
            {
                double to = style[y.Measure] * y.Factor;
                dy += to - (y.Line switch { MeasureKind.Top => box.MaxY, MeasureKind.Bottom => box.MinY, _ => box.CenterY });
            }

            double dx = part.Dx * font.Units / 1000;
            var soFar = all.Bounds;
            var place = part.X == PartPlace.Stay && recipe.Row && i > 0 ? PartPlace.After : part.X;
            switch (place)
            {
                case PartPlace.After when part.Gap is var (strokes, em) && !all.IsEmpty:
                    dx += strokes * stem + em * font.Units / 1000 - Apart(all, shape.Moved(0, dy));
                    pen = dx - part.Dx * font.Units / 1000;
                    break;
                case PartPlace.After:
                    dx += pen;
                    break;
                case PartPlace.Center when !all.IsEmpty:
                    dx += soFar.CenterX - box.CenterX;
                    break;
                case PartPlace.Left when !all.IsEmpty:
                    dx += soFar.MinX - box.MinX;
                    break;
                case PartPlace.Right when !all.IsEmpty:
                    dx += soFar.MaxX - box.MaxX;
                    break;
            }

            all = GlyphShape.Of(all, shape.Moved(dx, dy));
            if (recipe.Row)
            {
                pen += width + part.Dx * font.Units / 1000;
            }

            if (i == 0)
            {
                (advance, stem, bar) = (width, page.Pen.Stem, page.Pen.Bar);
            }

            if (!named.Contains(Named(part.Character)))
            {
                named.Add(Named(part.Character));
            }
        }

        string how = "from " + string.Join(" and ", named);
        if (data.GroupOf(character) is { } group && group.Marks.Contains(character))
        {
            return new MadeShape(PlacedMark(all, character), 0, way, how);
        }

        if (recipe.Advance > 0)
        {
            double room = recipe.Advance * font.Units;
            return new MadeShape(all.Moved((room - all.Bounds.Width) / 2 - all.Bounds.MinX, 0), room, way, how);
        }

        if (recipe.Sides is { } sides)
        {
            double bearing = style.Page(PageOf(character)).Bearing;
            return new MadeShape(all.Moved(sides.Left * bearing - all.Bounds.MinX, 0), Math.Round(all.Bounds.Width + (sides.Left + sides.Right) * bearing), way, how);
        }

        return new MadeShape(all, Math.Round(recipe.Row ? pen : advance), way, how);
    }

    // The least space between one shape's ink and another's to the right of it, at any height both have ink at.
    private static double Apart(GlyphShape left, GlyphShape right)
    {
        const int Levels = 32;
        Extent a = left.Bounds, b = right.Bounds;
        double low = Math.Max(a.MinY, b.MinY), high = Math.Min(a.MaxY, b.MaxY), least = double.MaxValue;
        for (int i = 0; i < Levels && high > low; i++)
        {
            double y = low + (high - low) * (i + 0.5) / Levels;
            var before = left.Runs(y);
            var after = right.Runs(y);
            if (before.Count > 0 && after.Count > 0)
            {
                least = Math.Min(least, after[0].From - before[^1].To);
            }
        }

        return least < double.MaxValue ? least : b.MinX - a.MaxX;
    }

    // Strokes over what a box holds, their numbers thousandths of it each way (or of its height both ways, from its middle).
    private static GlyphShape Over(GlyphPart part, Extent box, FontPage page)
    {
        var shapes = new GlyphShape[part.Items.Length];
        Vec To(Vec v) => part.Tall ? new Vec(box.CenterX + v.X / 1000 * box.Height, box.MinY + v.Y / 1000 * box.Height)
            : new Vec(box.MinX + v.X / 1000 * box.Width, box.MinY + v.Y / 1000 * box.Height);
        for (int i = 0; i < shapes.Length; i++)
        {
            var item = part.Items[i];
            if (item.Dot)
            {
                var at = To(item.At);
                shapes[i] = page.Dot.Shape.Scaled(item.Size, item.Size).Moved(at.X, at.Y);
                continue;
            }

            var usual = page.Pen.Round ? StrokeEnd.Round : StrokeEnd.Flat;
            shapes[i] = item.Fill ? GlyphShape.Filled(item.Path!.Mapped(To))
                : PenStroke.Draw(item.Path!.Mapped(To), page.Pen.Stem * item.Pen, page.Pen.Bar * item.Pen, item.Start ?? usual, item.End ?? usual, page.Pen.Round);
        }

        return GlyphShape.Of(shapes);
    }

    // A letter and its marks, by its canonical decomposition (or the data's own): the marks put where the font's anchors
    // say, else measured from the ink.
    private MadeShape? Accented(int character, PartsFrom letterFrom, PartsFrom marksFrom, Chain? depth)
    {
        Span<int> parts = stackalloc int[UnicodeNormalization.MaxDecompositionLength(false)];
        int count;
        if (data.Decompositions.TryGetValue(character, out int[]? own))
        {
            own.CopyTo(parts);
            count = own.Length;
        }
        else
        {
            count = UnicodeNormalization.Decompose(character, parts, compatibility: false);
        }

        if (count < 2)
        {
            return null;
        }

        int letter = parts[0];
        bool above = false;
        for (int i = 1; i < count; i++)
        {
            above |= !data.MarksBelow.Contains(parts[i]) && !data.MarksTouching.Contains(parts[i]);
        }

        if (above && data.Undotted.TryGetValue(letter, out int undotted))
        {
            letter = undotted;
        }

        if (Resolve(letter, null, letterFrom, depth) is not { } body)
        {
            return null;
        }

        var way = Last(FontCompletionWay.Composed, body.Way);
        var shape = body.Shape;
        string how = "from " + Named(letter);
        for (int i = 1; i < count; i++)
        {
            if (Resolve(parts[i], null, marksFrom, depth) is not { } mark || mark.Shape.IsEmpty)
            {
                return null;
            }

            way = Last(way, mark.Way);
            how += " and " + Named(parts[i]);
            shape = i == 1 && body.Own > 0 && mark.Own > 0 && Anchored(letter, parts[i]) is { } step
                ? GlyphShape.Of(shape, mark.Shape.Moved(step.X, step.Y))
                : GlyphShape.Of(shape, Marked(shape, mark.Shape, parts[i]));
        }

        return new MadeShape(shape, body.Advance, way, how);
    }

    // Where the font's own anchors put a mark on a letter (the step from the letter's origin to the mark's), or null.
    private Vec? Anchored(int letter, int mark)
    {
        string text = char.ConvertFromUtf32(letter) + char.ConvertFromUtf32(mark);
        var glyphs = font.Shape(text, null);
        int letterGlyph = font.Glyph(letter), markGlyph = font.Glyph(mark);
        double pen = 0;
        Vec? letterAt = null, markAt = null;
        bool attached = false;
        foreach (var g in glyphs)
        {
            var at = new Vec(pen + g.XOffset, g.YOffset);
            if (g.Glyph == letterGlyph)
            {
                letterAt = at;
            }
            else if (g.Glyph == markGlyph)
            {
                markAt = at;
                attached = g.XOffset != 0 || g.YOffset != 0;
            }

            pen += g.XAdvance;
        }

        return attached && letterAt is { } a && markAt is { } b ? b - a : null;
    }

    // A mark put on a shape by their ink: over its middle and clear of it, under it, or on its foot for one that touches.
    private GlyphShape Marked(GlyphShape shape, GlyphShape mark, int character)
    {
        var group = data.GroupOf(character);
        double gap = style.Gap(group) * gapScale;
        Extent on = shape.Bounds, box = mark.Bounds;
        var pen = style.Page(PageOf(character)).Pen;
        double share = data.MarksAside.GetValueOrDefault(character, 0.5);
        double x = on.MinX + share * on.Width;
        double dy;
        if (data.MarksTouching.Contains(character))
        {
            // The mark's top half a stroke into the letter's nearest foot.
            var foot = shape.Foot(x, 0.01 * font.Units);
            (x, dy) = (foot.X, foot.Y + 0.45 * pen.Bar - box.MaxY);
        }
        else if (data.MarksBelow.Contains(character))
        {
            dy = on.MinY - gap - box.MaxY;
        }
        else
        {
            dy = on.MaxY + gap - box.MinY;
            x += pen.Slope * on.Height / 2;                                          // over the top of a leaning letter
        }

        return mark.Moved(x - box.CenterX, dy);
    }

    // A new combining mark where text without anchors shows it best: over (or under) the middle of a letter beside it.
    private GlyphShape PlacedMark(GlyphShape mark, int character)
    {
        if (data.GroupOf(character) is not { } group || mark.IsEmpty)
        {
            return mark;
        }

        var box = mark.Bounds;
        double gap = style.Gap(group) * gapScale;
        double x = (group.RightToLeft ? 0.25 : -0.28) * font.Units - box.CenterX;
        double y = data.MarksTouching.Contains(character) ? -box.MaxY : data.MarksBelow.Contains(character) ? -gap - box.MaxY
            : (group.Floor is { } floor ? style[floor] : 0.5 * font.Units) + gap - box.MinY;
        return mark.Moved(x, y);
    }

    // ---- taken ----

    private MadeShape? Taken(string text, int character, string? form)
    {
        foreach (var donor in donors)
        {
            if (donor.Font.Draw(text, form) is { } drawn)
            {
                var (shape, advance) = Restyled(drawn, donor, character, form);
                return new MadeShape(shape, advance, FontCompletionWay.Taken, $"from {donor.Font.Name}");
            }
        }

        return null;
    }

    // A donor's glyph brought to the font's measures: its heights where the font has them, its width by the letters' own
    // proportion, its strokes the font's pen, its lean the font's, its spacing as the font spaces.
    private (GlyphShape Shape, double Advance) Restyled(DrawnText drawn, FontStyle donor, int character, string? form)
    {
        string grid = PageOf(character);
        FontPage a = donor.Page(grid), b = style.Page(grid);
        var shape = drawn.Shape.Leaned(-a.Pen.Slope);
        var box = shape.Bounds;
        double scale = b.Unit / a.Unit, sx = scale * Math.Clamp(b.Wide / a.Wide, 0.75, 1.35);

        // The heights the glyph is drawn between: the line it stands on, the one its top is nearest, and a small letter's own.
        var rule = b.Rule;
        double fromLow = 0, toLow = 0, fromTop = 0, toTop = 0, nearest = double.MaxValue;
        bool any = false;
        foreach (var (at, measure) in rule.Heights.OrderBy(h => h.At))
        {
            if (at <= 0 || !any)
            {
                (fromLow, toLow, any) = (donor[measure], style[measure], true);
            }
        }

        var heights = rule.Heights.Where(h => h.At > 0).Select(h => h.Measure).Append(rule.Unit).Where(m => m != "em");
        foreach (string measure in heights)
        {
            double off = Math.Abs(donor[measure] - box.MaxY);
            if (donor[measure] > fromLow + 1 && off < nearest)
            {
                (fromTop, toTop, nearest) = (donor[measure], style[measure], off);
            }
        }

        // What hangs under the line, by the first height the page names under it (a tail longer or shorter than the donor's).
        double deepFrom = 0, deepTo = 0;
        foreach (var (at, measure) in rule.Heights)
        {
            if (at < 0 && donor[measure] < fromLow - 1 && style[measure] < toLow - 1)
            {
                (deepFrom, deepTo) = (donor[measure], style[measure]);
            }
        }

        double sy = nearest < double.MaxValue ? (toTop - toLow) / (fromTop - fromLow) : scale;
        double thicker = (b.Pen.Stem - a.Pen.Stem * sx) / 2, taller = (b.Pen.Bar - a.Pen.Bar * sy) / 2;
        thicker = Math.Max(thicker, -0.36 * a.Pen.Stem * sx);
        taller = Math.Max(taller, -0.36 * a.Pen.Bar * sy);
        double small = donor[rule.Unit], smallTo = style[rule.Unit];
        bool lower = Rune.IsValid(character) && Rune.IsLower(new Rune(character)) && rule.Unit != "em" && small > fromLow && small < fromTop - 1;

        // Each height is reached once the strokes have grown past it by half of what they gain.
        double Height(double y)
        {
            double low = toLow + taller, top = toTop - taller;
            if (y < fromLow && deepTo < 0 && box.MinY < fromLow - 0.4 * (fromLow - deepFrom))
            {
                return low - (fromLow - y) * Math.Max(0.1 * sy, (low - deepTo - taller) / (fromLow - deepFrom));
            }

            if (nearest == double.MaxValue)
            {
                return toLow + (y - fromLow) * sy;
            }

            if (lower)
            {
                double middle = smallTo - taller;
                return y <= small ? low + (y - fromLow) * (middle - low) / (small - fromLow) : middle + (y - small) * (top - middle) / (fromTop - small);
            }

            return low + (y - fromLow) * (top - low) / (fromTop - fromLow);
        }

        var made = shape.Mapped(v => new Vec(v.X * sx, Height(v.Y))).Offset(thicker, taller);
        bool mark = data.GroupOf(character) is { } group && group.Marks.Contains(character);
        if (mark)
        {
            return (PlacedMark(made.Leaned(b.Pen.Slope), character), 0);
        }

        var now = made.Bounds;
        bool joinsLeft = form is "init" or "medi", joinsRight = form is "medi" or "fina";
        double space = a.Bearing > 0 ? Math.Clamp(b.Bearing / (a.Bearing * sx), 0.5, 2) : 1;
        double left = box.MinX * sx * (joinsLeft ? 1 : space), right = (drawn.Advance - box.MaxX) * sx * (joinsRight ? 1 : space);
        double width = joinsLeft || joinsRight ? box.Width * sx + (joinsLeft ? 0 : thicker) + (joinsRight ? 0 : thicker) : now.Width;

        // A side that joins ends exactly where the donor's did.
        made = made.Transformed(now.Width > 0 ? width / now.Width : 1, 0, 0, 1, left - now.MinX * (now.Width > 0 ? width / now.Width : 1), 0);
        double advance = left + width + right;
        if (UniformWidth(character) is { } uniform)
        {
            made = made.Moved((uniform - advance) / 2, 0);
            advance = uniform;
        }

        return (Leaned(made, b), Math.Max(0, Math.Round(advance)));
    }

    /// <summary>The page the data draws <paramref name="character"/> (or its letter) on.</summary>
    public string PageOf(int character) => _pages.GetOrAdd(character, c => PageOf(c, 0));

    private string PageOf(int character, int depth)
    {
        if (data.Letters.TryGetValue(character, out var letter))
        {
            return letter.Skeleton.Forms.Values.First().Grid;
        }

        if (data.Glyphs.TryGetValue(character, out var recipes))
        {
            foreach (var recipe in recipes)
            {
                if (recipe.Grid is { } grid)
                {
                    return grid;
                }
            }

            if (depth < Deepest)
            {
                foreach (var recipe in recipes)
                {
                    int part = recipe.Same >= 0 ? recipe.Same : recipe.Parts.FirstOrDefault(p => !p.IsDrawn)?.Character ?? -1;
                    if (part >= 0)
                    {
                        return PageOf(part, depth + 1);
                    }
                }
            }
        }

        Span<int> parts = stackalloc int[UnicodeNormalization.MaxDecompositionLength(false)];
        return depth < Deepest && character >= 0 && UnicodeNormalization.Decompose(character, parts, compatibility: false) > 1 ? PageOf(parts[0], depth + 1) : data.Grids.Keys.First();
    }

    // ---- joined letters ----

    /// <summary>A required ligature's glyph in <paramref name="form"/>; Present (with no own glyph id) where the font writes its letters together its own way.</summary>
    public MadeShape? Ligature(RequiredLigature ligature, string form) => Ligature(ligature, form, steps.Draw ? PartsFrom.Strokes : steps.Donors ? PartsFrom.Donors : PartsFrom.Font, null);

    private MadeShape? Ligature(RequiredLigature ligature, string form, PartsFrom from, Chain? depth)
    {
        string text = string.Concat(ligature.Components.Select(char.ConvertFromUtf32));
        if (Together(font, ligature, text, form) is { } own)
        {
            return new MadeShape(own.Shape, own.Advance, FontCompletionWay.Present, "", own.Glyphs.Length == 1 ? own.Glyphs[0] : 0);
        }

        // Under the ligature's own character, where no rule of the font makes it of its letters.
        if (ligature.Codes.TryGetValue(form, out int code) && font.Draw(code, null) is { } coded)
        {
            return new MadeShape(coded.Shape, coded.Advance, FontCompletionWay.Found, $"the font's {Named(code)}", coded.Glyphs[0]);
        }

        return Joined(text, ligature.Skeleton, ligature.Attachments, form, from, depth);
    }

    // What a font draws for a ligature's letters, unless it is only their plain forms side by side.
    private static DrawnText? Together(SourceFont source, RequiredLigature ligature, string text, string form)
    {
        if (ligature.Components.Any(c => source.Glyph(c) <= 0) || !source.Joins(ligature.Components[0]) || source.Draw(text, form) is not { } drawn)
        {
            return null;
        }

        var plain = new List<int>();
        for (int i = 0; i < ligature.Components.Length; i++)
        {
            bool before = i > 0 || form is "medi" or "fina", after = i < ligature.Components.Length - 1 || form is "init" or "medi";
            if (source.Draw(ligature.Components[i], before ? after ? "medi" : "fina" : after ? "init" : "isol") is not { } one)
            {
                return drawn;
            }

            plain.InsertRange(0, one.Glyphs);                                        // the glyphs run left to right, the letters right to left
        }

        return drawn.Glyphs.Length > 1 && drawn.Glyphs.Order().SequenceEqual(plain.Order()) ? null : drawn;
    }

    // The letters (and ligatures) whose shape in a form is the same one, in the data's order.
    private (string Text, Attachment[] Attachments)[] Like(SkeletonForm shape, string form) => _like.GetOrAdd((shape, form), _ =>
        [.. Sharing(shape, form).OrderBy(l => HasForm(l.Text, form) ? 0 : 1)]);

    // Whether the font has the letter in this form: where the letter is the same glyph joined and alone, it shows how the
    // form looks only when no other letter does.
    private bool HasForm(string text, string form) => form switch
    {
        "init" => !SourceFont.Same(OwnLetter(text, form), OwnLetter(text, "isol")),
        "medi" => OwnLetter(text, form) is var own && !SourceFont.Same(own, OwnLetter(text, "fina")) && !SourceFont.Same(own, OwnLetter(text, "isol")),
        _ => true,
    };

    private IEnumerable<(string Text, Attachment[] Attachments)> Sharing(SkeletonForm shape, string form)
    {
        foreach (var letter in data.Letters.Values)
        {
            if (letter.Skeleton.Forms.TryGetValue(form, out var own) && ReferenceEquals(own, shape))
            {
                yield return (char.ConvertFromUtf32(letter.Character), Attachment.On(letter.Attachments, form));
            }
        }

        foreach (var ligature in data.Ligatures)
        {
            if (ligature.Skeleton.Forms.TryGetValue(form, out var own) && ReferenceEquals(own, shape))
            {
                yield return (string.Concat(ligature.Components.Select(char.ConvertFromUtf32)), Attachment.On(ligature.Attachments, form));
            }
        }
    }

    private DrawnText? OwnLetter(string text, string form)
    {
        int first = char.ConvertToUtf32(text, 0);
        if (text.Length > (first > 0xFFFF ? 2 : 1))
        {
            var ligature = data.Ligatures.First(l => string.Concat(l.Components.Select(char.ConvertFromUtf32)) == text);
            return Together(font, ligature, text, form);
        }

        return font.Glyph(first) > 0 ? font.Draw(first, form) : null;
    }

    // One of the font's own letters taken apart: its largest pieces are the shape it shares, the others what is written on
    // it. Null when the font lacks it, or when its dots cannot be told from it (they touch it).
    private SplitLetter? Split(string text, Skeleton skeleton, Attachment[] attachments, string form) => _split.GetOrAdd((text, form), _ =>
    {
        if (OwnLetter(text, form) is not { } drawn)
        {
            return null;
        }

        var pieces = drawn.Shape.Pieces();
        int own = skeleton.Pieces.GetValueOrDefault(form, 1);
        if (attachments.Length == 0)
        {
            return pieces.Count <= own + 1 ? new SplitLetter(drawn.Shape, GlyphShape.Empty, GlyphShape.Empty, drawn.Advance) : null;
        }

        int written = attachments.Length;
        if (pieces.Count < own + written)
        {
            return null;
        }

        // More pieces than its shape and its dots together: this font draws the shape itself in more than one.
        int dots = Array.TrueForAll(attachments, a => a.Rows.Length > 0) ? attachments.Sum(a => a.Rows.Sum()) : 0;
        own = dots > 0 ? Math.Max(own, pieces.Count - dots) : own;
        var order = pieces.OrderByDescending(p => Math.Abs(p.Area)).ToList();

        // Fewer than its dots, each no larger than one: the others touch the letter, and would stay on it. (A hand that writes
        // two or three dots as one stroke has a piece larger than a dot.)
        if (pieces.Count - own < dots && style.Page(skeleton.Forms[form].Grid).Dot is { } dot
            && order.Skip(own).All(p => p.Bounds.Width < 1.45 * dot.Width && p.Bounds.Height < 1.45 * dot.Height))
        {
            return null;
        }

        var body = GlyphShape.Of([.. order.Take(own)]);
        bool anyAbove = attachments.Any(a => !a.Below), anyBelow = attachments.Any(a => a.Below);
        var above = new List<GlyphShape>();
        var below = new List<GlyphShape>();
        foreach (var piece in order.Skip(own))
        {
            // A piece as large as half the letter is none of its dots: the letter is drawn some other way.
            if (Math.Abs(piece.Area) > 0.5 * Math.Abs(body.Area))
            {
                return null;
            }

            bool under = anyBelow && (!anyAbove || piece.Bounds.CenterY < body.Bounds.CenterY);
            (under ? below : above).Add(piece);
        }

        return new SplitLetter(body, GlyphShape.Of([.. above]), GlyphShape.Of([.. below]), drawn.Advance);
    });

    private MadeShape? Joined(string text, Skeleton skeleton, Attachment[] attachments, string form, PartsFrom from, Chain? depth)
    {
        if (!skeleton.Forms.ContainsKey(form))
        {
            return null;
        }

        attachments = Attachment.On(attachments, form);
        if (steps.Compose && OnOwnShape(skeleton, attachments, form, PartsFrom.Font, depth) is { } composed)
        {
            return composed;
        }

        int character = char.ConvertToUtf32(text, 0);
        if (from >= PartsFrom.Donors && steps.Donors)
        {
            if (steps.Compose && OnOwnShape(skeleton, attachments, form, PartsFrom.Donors, depth) is { } withTaken)
            {
                return withTaken;
            }

            if (Taken(text, character, form) is { } taken)
            {
                return taken;
            }
        }

        if (from < PartsFrom.Strokes || !steps.Draw)
        {
            return null;
        }

        return (steps.Compose ? OnOwnShape(skeleton, attachments, form, PartsFrom.Strokes, depth) : null) ?? DrawnLetter(skeleton, attachments, form, depth);
    }

    // A letter on the shape of one of the font's own letters like it: that letter's dots taken away, its own put on.
    private MadeShape? OnOwnShape(Skeleton skeleton, Attachment[] attachments, string form, PartsFrom from, Chain? depth)
    {
        SplitLetter? like = null;
        string name = "";
        int fewest = int.MaxValue;
        bool formed = true;
        foreach (var (text, written) in Like(skeleton.Forms[form], form))
        {
            bool has = HasForm(text, form);
            if (has && attachments.Length > 0 && written.Length == attachments.Length && Array.TrueForAll(written, w => Array.Exists(attachments, a => ReferenceEquals(a, w)))
                && OwnLetter(text, form) is { } same)
            {
                return new MadeShape(same.Shape, same.Advance, FontCompletionWay.Composed, "as " + Spelled(text));
            }

            if (like is not null && formed && !has)
            {
                break;
            }

            if (written.Length < fewest && Split(text, skeleton, written, form) is { } split)
            {
                (like, name, fewest, formed) = (split, text, written.Length, has);
            }
        }

        if (like is null)
        {
            return null;
        }

        var way = FontCompletionWay.Composed;
        var shape = like.Body;
        string how = "on the shape of " + Spelled(name);
        foreach (var attachment in attachments)
        {
            if (Written(attachment, skeleton, form, shape, like.Body, from, depth) is not { } on)
            {
                return null;
            }

            shape = GlyphShape.Of(shape, on.Shape);
            way = Last(way, on.Way);
            how += on.How;
        }

        return new MadeShape(shape, like.Advance, way, how);
    }

    private static string Spelled(string text) => string.Join(" and ", text.EnumerateRunes().Select(r => Named(r.Value)));

    // A letter drawn whole: its shape's strokes, and what is written on it.
    private MadeShape? DrawnLetter(Skeleton skeleton, Attachment[] attachments, string form, Chain? depth)
    {
        var rule = skeleton.Forms[form];
        var page = style.Page(rule.Grid);
        var shape = Strokes(rule.Items, page, rule.Width, rule.JoinsLeft, rule.JoinsRight);
        foreach (var attachment in attachments)
        {
            if (Written(attachment, skeleton, form, shape, shape, PartsFrom.Strokes, depth) is not { } on)
            {
                return null;
            }

            shape = GlyphShape.Of(shape, on.Shape);
        }

        // A side that joins keeps its edge; a free side gets the font's own space.
        shape = shape.Leaned(page.Pen.Slope);
        var box = shape.Bounds;
        double shift = rule.JoinsLeft ? 0 : page.Bearing - box.MinX;
        double advance = rule.JoinsRight ? rule.Width * page.Unit * page.Wide + shift : box.MaxX + shift + page.Bearing;
        return new MadeShape(shape.Moved(shift, 0), Math.Round(advance), FontCompletionWay.Drawn, "drawn");
    }

    private (GlyphShape Shape, FontCompletionWay Way, string How)? Written(Attachment attachment, Skeleton skeleton, string form, GlyphShape shape, GlyphShape body,
        PartsFrom from, Chain? depth)
    {
        double gap = style.Gap(data.Letters.Values.FirstOrDefault(v => ReferenceEquals(v.Skeleton, skeleton)) is { } likeIt ? data.GroupOf(likeIt.Character) : null) * gapScale;

        // As one of the font's own letters like it has it: the same dots in the same place.
        (Extent Box, Extent Body)? beside = null;
        foreach (var (text, written) in Like(skeleton.Forms[form], form))
        {
            if (written.Count(a => a.Below == attachment.Below) != 1 || Split(text, skeleton, written, form) is not { } other)
            {
                continue;
            }

            var on = attachment.Below ? other.Below : other.Above;
            if (on.IsEmpty)
            {
                continue;
            }

            double dx = body.Bounds.MinX - other.Body.Bounds.MinX, dy = body.Bounds.MinY - other.Body.Bounds.MinY;
            if (written.Any(a => ReferenceEquals(a, attachment)))
            {
                var there = on.Moved(dx, dy);
                return (ReferenceEquals(other.Body, body) && ReferenceEquals(shape, body) ? there : Cleared(there, shape, gap / 4, attachment.Below), FontCompletionWay.Composed, ", its dots as on " + Spelled(text));
            }

            if (attachment.Place is null)
            {
                beside ??= (on.Bounds.Moved(dx, dy), body.Bounds);
            }
        }

        if (Cluster(attachment, form, from, depth) is not { } cluster)
        {
            return null;
        }

        var box = cluster.Shape.Bounds;
        if (beside is { } near)
        {
            // Where the letter like it has other dots: the same middle, the same edge towards the letter.
            double y = attachment.Below ? near.Box.MaxY - box.MaxY : near.Box.MinY - box.MinY;
            return (Cleared(cluster.Shape.Moved(near.Box.CenterX - box.CenterX, y), shape, gap / 2, attachment.Below), cluster.Way, cluster.How);
        }

        if (attachment.Beside && Alongside(attachment, body) is { } alongside)
        {
            return (alongside, cluster.Way, cluster.How);
        }

        // Where the data puts it on this shape, carried over to the shape as the font has it, and clear of its ink.
        var rule = skeleton.Forms[form];
        var page = style.Page(rule.Grid);
        var drawn = _drawnBoxes.GetOrAdd((skeleton, form), _ => Strokes(rule.Items, page, rule.Width, rule.JoinsLeft, rule.JoinsRight).Bounds);
        var ink = body.Bounds;
        double px, py;
        bool within = false;
        if (rule.Places.TryGetValue(attachment.Place ?? (attachment.Below ? "below" : "above"), out var place))
        {
            Vec at = page.Point(place, rule.Width, 1);
            px = drawn.Width > 0 ? ink.MinX + (at.X - drawn.MinX) / drawn.Width * ink.Width : ink.CenterX;
            within = attachment.Place is not null || (attachment.Below ? at.Y > drawn.MinY + 0.1 * font.Units : at.Y < drawn.MaxY - 0.25 * drawn.Height);
            py = within && drawn.Height > 0 ? ink.MinY + (at.Y - drawn.MinY) / drawn.Height * ink.Height : at.Y;
        }
        else
        {
            (px, py) = (ink.CenterX, attachment.Below ? ink.MinY - gap : ink.MaxY + gap);
        }

        if (attachment.Place is not null)
        {
            return (cluster.Shape.Moved(px, py), cluster.Way, cluster.How);          // strokes written from their own point
        }

        double step = attachment.Below ? py - box.MaxY : py - box.MinY;
        if (!within && shape.Reach(px - box.Width / 2 - gap / 2, px + box.Width / 2 + gap / 2) is { } reach)
        {
            step = attachment.Below ? Math.Min(reach.Low - gap, drawn.MinY < ink.MinY - 1 ? double.MaxValue : py) - box.MaxY : Math.Max(reach.High + gap, 0) - box.MinY;
        }

        return (Cleared(cluster.Shape.Moved(px - box.CenterX, step), shape, gap / 2, attachment.Below), cluster.Way, cluster.How);
    }

    // An attachment's strokes laid beside the letter's own top stroke, up from it and as steep: about as long as the data
    // has them, no longer than that stroke. Null when the letter has no such stroke to follow.
    private GlyphShape? Alongside(Attachment attachment, GlyphShape body)
    {
        if (TopStroke(body) is not { } arm || attachment.Items is not [{ Path: { Closed: false } path } item])
        {
            return null;
        }

        var page = style.Page(attachment.Grid);
        Vec run = arm.Top - arm.Foot, way = run.Unit(), off = way.Left.Y >= 0 ? way.Left : way.Left * -1, own = path.End - path.Start;
        double stem = page.Pen.Stem * item.Pen, bar = page.Pen.Bar * item.Pen, thick = Math.Sqrt(off.X * off.X * stem * stem + off.Y * off.Y * bar * bar);
        double length = Math.Clamp(own.Length * page.Unit, run.Length * 0.6, run.Length * 1.1), scale = length / own.Length;
        Vec along = own.Unit(), across = along.Left;
        double space = Math.Max(0.75 * arm.Thick, 0.034 * font.Units);
        var middle = arm.Foot + run * 0.52 + off * ((arm.Thick + thick) / 2 + space);
        Vec half = (path.Start + path.End) * 0.5;
        var laid = path.Mapped(v => middle + way * ((v - half).Dot(along) * scale) + off * ((v - half).Dot(across) * scale));
        var usual = page.Pen.Round ? StrokeEnd.Round : StrokeEnd.Flat;
        var stroke = PenStroke.Draw(laid, stem, bar, item.Start ?? usual, item.End ?? usual, page.Pen.Round);
        for (double by = 0; by < 4 * space; by += space / 8)
        {
            if (stroke.Moved(off.X * by, off.Y * by) is var clear && clear.Clears(body, space * 0.6))
            {
                return clear;
            }
        }

        return stroke;
    }

    // The stroke a shape's top is the end of, followed down from there as far as it runs straight: its middle line and how
    // thick it is. Null when it is upright or short: a stem is not a stroke to write another along.
    private static (Vec Top, Vec Foot, double Thick)? TopStroke(GlyphShape shape)
    {
        const int Levels = 60;
        var box = shape.Bounds;
        double step = box.Height / Levels;
        var middles = new List<Vec>(Levels);
        var widths = new List<double>(Levels);
        (double From, double To) last = default;
        for (int i = 1; i < Levels; i++)
        {
            double y = box.MaxY - (i + 0.013) * step;
            var runs = shape.Runs(y);
            if (middles.Count > 0)
            {
                runs.RemoveAll(r => r.To < last.From - step || r.From > last.To + step);
            }

            if (runs.Count == 0)
            {
                break;
            }

            last = runs.MaxBy(r => r.To - r.From);
            middles.Add(new Vec((last.From + last.To) / 2, y));
            widths.Add(last.To - last.From);
        }

        // Down past the stroke's end, however it is cut, to where it has its full width; then on while it stays that wide
        // and straight.
        int first = 0;
        while (first + 2 < widths.Count && widths[first + 2] > widths[first] * 1.06)
        {
            first++;
        }

        int end = first;
        while (end + 1 < widths.Count && widths[end + 1] < 1.4 * widths[first] && widths[end + 1] > 0.6 * widths[first] && Straight(first, end + 1))
        {
            end++;
        }

        if (end - first < 5)
        {
            return null;
        }

        Vec foot = middles[end], run = middles[first] - foot;
        double slope = run.X / run.Y;
        return Math.Abs(slope) < 0.2 ? null : (new Vec(foot.X + (box.MaxY - foot.Y) * slope, box.MaxY), foot, widths[first] * run.Y / run.Length);

        bool Straight(int from, int to)
        {
            Vec a = middles[from], chord = middles[to] - a;
            for (int i = from + 1; i < to; i++)
            {
                if (Math.Abs(a.X + chord.X * (middles[i].Y - a.Y) / chord.Y - middles[i].X) > 0.12 * widths[from])
                {
                    return false;
                }
            }

            return true;
        }
    }

    // What is written on a letter, moved as little as it takes to stand clear of the ink: a little to any side, else on up
    // (or down) past the stroke in its way.
    private GlyphShape Cleared(GlyphShape cluster, GlyphShape ink, double space, bool below)
    {
        if (cluster.Clears(ink, space))
        {
            return cluster;
        }

        double step = Math.Max(2, font.Units / 200.0), near = Math.Min(cluster.Bounds.Width, cluster.Bounds.Height) / 2;
        double side = below ? -1 : 1, far = ink.Bounds.Height + cluster.Bounds.Height + space;
        for (double by = step; by <= far; by += step)
        {
            foreach (var to in Ways)
            {
                if (by > near && to != Ways[0])
                {
                    break;
                }

                var moved = cluster.Moved(to.X * by, to.Y * by * side);
                if (moved.Clears(ink, space))
                {
                    return moved;
                }
            }
        }

        return cluster;
    }

    // The ways a cluster may move, the way off the letter first.
    private static readonly Vec[] Ways = [new(0, 1), new(-0.7, 0.7), new(0.7, 0.7), new(-1, 0), new(1, 0), new(-0.7, -0.7), new(0.7, -0.7), new(0, -1)];

    // What is written on a letter, around (0, 0): dots as any letter of the font has them, else the font's own dot in rows,
    // a mark's glyph, or strokes.
    private (GlyphShape Shape, FontCompletionWay Way, string How)? Cluster(Attachment attachment, string form, PartsFrom from, Chain? depth)
    {
        if (attachment.Mark >= 0)
        {
            if (Resolve(attachment.Mark, null, from, depth) is not { } mark || mark.Shape.IsEmpty)
            {
                return null;
            }

            var shape = mark.Shape;
            if (attachment.Size != 1)
            {
                var pen = style.Page(PageOf(attachment.Mark)).Pen;
                double back = Math.Max(0, (0.8 - attachment.Size) / 2);
                shape = shape.Scaled(attachment.Size, attachment.Size).Offset(back * pen.Stem, back * pen.Bar);
            }

            return (shape.Moved(-shape.Bounds.CenterX, -shape.Bounds.CenterY), Last(FontCompletionWay.Composed, mark.Way), $" with {Named(attachment.Mark)}");
        }

        var page = style.Page(attachment.Grid);
        if (attachment.Items.Length > 0)
        {
            return from < PartsFrom.Strokes ? null : (Strokes(attachment.Items, page.Even, 0, false, false), FontCompletionWay.Drawn, " with drawn strokes");
        }

        if (AnyCluster(attachment, form) is { } own)
        {
            return (own, FontCompletionWay.Composed, " with the font's dots");
        }

        var dot = page.Dot;
        if (!dot.Measured && from < PartsFrom.Strokes)
        {
            return null;
        }

        // Rows from the top down; the font's own dots, spaced as the font spaces two (else a little apart). A row stands
        // nearer one it falls in the gaps of than one it is right over.
        double fill = Math.Abs(dot.Shape.Area) / Math.Max(1, dot.Width * dot.Height);
        bool over = attachment.Rows.Length > 1 && attachment.Rows[0] % 2 == attachment.Rows[1] % 2;
        double across = dot.Width * 1.2, down = dot.Height * ((fill < 0.62 ? 0.92 : 1.12) + (over ? 0.14 : 0));
        if (Pair(form) is { } pair)
        {
            across = Math.Max(dot.Width * 0.95, pair);
        }

        var dots = new List<GlyphShape>();
        for (int row = 0; row < attachment.Rows.Length; row++)
        {
            for (int i = 0; i < attachment.Rows[row]; i++)
            {
                dots.Add(dot.Shape.Moved((i - (attachment.Rows[row] - 1) / 2.0) * across, ((attachment.Rows.Length - 1) / 2.0 - row) * down));
            }
        }

        return (GlyphShape.Of([.. dots]), dot.Measured ? FontCompletionWay.Composed : FontCompletionWay.Drawn, dot.Measured ? " with the font's dots" : " with drawn dots");
    }

    // The same dots on any letter of the font, this form's first; centred.
    private GlyphShape? AnyCluster(Attachment attachment, string form)
    {
        foreach (string f in CompletionData.Forms.Prepend(form))
        {
            foreach (var letter in data.Letters.Values)
            {
                var written = Attachment.On(letter.Attachments, f);
                if (Array.Exists(written, a => ReferenceEquals(a, attachment)) && written.Count(a => a.Below == attachment.Below) == 1
                    && letter.Skeleton.Forms.ContainsKey(f) && Split(char.ConvertFromUtf32(letter.Character), letter.Skeleton, written, f) is { } split)
                {
                    var on = attachment.Below ? split.Below : split.Above;
                    if (!on.IsEmpty)
                    {
                        return on.Moved(-on.Bounds.CenterX, -on.Bounds.CenterY);
                    }
                }
            }
        }

        return null;
    }

    // How far apart the font writes two dots side by side.
    private double? Pair(string form)
    {
        foreach (var attachment in data.Attachments.Values)
        {
            if (attachment.Rows is [2] && AnyCluster(attachment, form) is { } two && two.Pieces() is [var a, var b])
            {
                return Math.Abs(a.Bounds.CenterX - b.Bounds.CenterX) is > 0 and var step ? step : null;
            }
        }

        return null;
    }
}
