// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging;

/// <summary>
/// The several copies of one letter that a page's text gives, made one. Copies cut out of running lines differ by what the
/// cutting and the page did to them: a dot taken from a neighbour, a stroke cut short, faint or spread ink. Laid over each
/// other (each moved to where it agrees best with the others), what most of them have is the letter and what few have is not.
/// Print and typing repeat one shape: its copies together give it cleaner than any of them has it, at its own weight. A hand
/// writes each one anew: there the copy the others look most like is the letter. A copy that does not look like the others
/// (another weight, a bad cut, another letter) is left out; of those that do, some are kept beside the first, with what is
/// not the letter's taken off. Where a letter joins its neighbour each copy's stroke was cut at another place: it runs on past
/// them all, and is cut at last where they were cut on average (<see cref="JoinEnds"/>), so words come out as wide as the page's.
/// Ink runs together and never comes apart: where enough copies show a letter's dots apart from it and its holes open, the
/// others, a dot touching it or a hole full of ink, are not used: laid together with them they would make another letter.
/// </summary>
internal static class GlyphCopies
{
    /// <summary>What becomes of a letter's copies: those kept, the first the letter's own glyph, and those left out, with why.</summary>
    /// <param name="Kept">The copies kept, by which one it is, each with the glyph made of it, where its strokes end and how much of its ink is the letter's (more or less than 1: the copies laid together are bolder or lighter than most).</param>
    /// <param name="LeftOut">The others, and why.</param>
    /// <param name="Together">Whether the first is all of them together and not one of them.</param>
    /// <param name="Spare">More single copies, the likest first, for where the first does not come out with what the letter has.</param>
    /// <param name="Loose">How many of its dots and strokes stand apart from it; null where that is not known.</param>
    /// <param name="Parts">How many it should have; null where that is not known.</param>
    /// <param name="Holes">How many holes it has.</param>
    /// <param name="Copies">How many copies show it with its dots and strokes apart.</param>
    internal sealed record Chosen(List<(int Index, LabelledGlyph Glyph, JoinEnds Ends, double Weight)> Kept, List<(int Index, string Why)> LeftOut, bool Together,
        List<(int Index, LabelledGlyph Glyph, JoinEnds Ends, double Weight)> Spare, int? Loose, int? Parts, int Holes, int Copies);

    /// <summary>The fewest copies that tell what is the letter's.</summary>
    public const int Fewest = 3;

    // The pixels an em copies are compared and laid together at (their own where that is more, up to the most), and how
    // many of a letter's copies are looked at, the surest first.
    private const double LeastSize = 96, MostSize = 192;
    private const int MostLooked = 96, MostTried = 12;

    // How far copies are moved to find each other, in ems: their boxes differ by what was cut off or taken in, their lines hardly.
    private const double MostAcross = 0.3, MostUp = 0.1;

    // How alike copies are (1: the same ink in the same places). Print's are over Printed on average; one under Unlike
    // against the others together is not the same letter in the same print.
    private const double Printed = 0.86, Unlike = 0.72;

    // How much less alike than the nearest quarter a copy may be: some letters have two shapes, and the two together are none.
    private const double Apart = 0.12;

    // The share of a letter's copies, the likest, that are laid together: the others hold its other weights and the page's worst.
    private const double Share = 0.6;

    // No more than so many: what differs between them softens the letter; and how much a longer outline speaks for a copy.
    private const int MostLaid = 24;
    private const double Clear = 0.25;

    // The share of the copies that must show what a letter has for the others to be faulty, the smallest hole that is one, in
    // square ems, and how many copies more are given than are kept.
    private const double Enough = 0.08, EnoughHoles = 0.15, Hole = 0.0008;

    // How much taller or lower than usual a copy that shows a hole may be, and how alike it must be to a typical one.
    private const double Usually = 0.15, Letter = 0.76;

    // How far in from a cut a neighbour's ink may reach, a share of the em, and the share of the copies that must have a place there for it to be the letter's.
    private const double Beside = 0.14, Most = 0.6;

    // How much wider or narrower than the copies that stand free one is that was cut at another place, and the smallest piece of a letter, shares of the em and of its square.
    private const double Edge = 0.06, Piece = 0.002;
    private const int MostSpare = 6;

    // The ink that is the letter's: a piece as many copies have at some place of it; one that fewer have is a neighbour's, one
    // that all have however faintly is a small dot or a hair line.
    private const float Held = 0.5f, Seen = 0.25f, Faint = 0.15f, Haze = 0.02f;

    // How far a letter's soft edge reaches from where its ink is seen, in ems.
    private const double Soft = 0.075;

    /// <summary>
    /// The size each glyph was written at, in pixels an em, told from all the lines together: a line's own few letters tell it
    /// less well than the same letters in the other lines. Glyphs given with one size stand for one line or page; where its
    /// letters are as large as the others' of their kind it has the others' size, else as much more or less as they are.
    /// </summary>
    /// <param name="found">The glyphs.</param>
    /// <param name="groups">Each letter's copies.</param>
    public static double[] Sizes(IReadOnlyList<LabelledGlyph> found, IEnumerable<IReadOnlyList<int>> groups)
    {
        var sizes = found.Select(g => (double)g.Size).ToArray();
        var ratios = new Dictionary<float, List<double>>();
        foreach (var copies in groups.Where(g => g.Count >= Fewest))
        {
            double usual = InkMeasure.Median([.. copies.Select(i => Extent(found[i]).Height)]);
            foreach (int i in copies)
            {
                if (!ratios.TryGetValue(found[i].Size, out var list))
                {
                    ratios[found[i].Size] = list = [];
                }

                list.Add(Math.Log(Extent(found[i]).Height / usual));
            }
        }

        if (ratios.Count == 0)
        {
            return sizes;
        }

        // The size in the middle of all the glyphs', then each line's by its letters.
        var ordered = ratios.OrderBy(r => r.Key).ToList();
        int half = ordered.Sum(r => r.Value.Count) / 2;
        double middle = ordered[^1].Key;
        foreach (var (size, list) in ordered)
        {
            if ((half -= list.Count) <= 0)
            {
                middle = size;
                break;
            }
        }

        var told = ratios.ToDictionary(r => r.Key, r =>
        {
            double off = InkMeasure.Median(r.Value);
            return Math.Abs(off) < 0.05 + 0.2 / Math.Sqrt(r.Value.Count) ? middle : middle * PortableMath.Exp(off);
        });
        for (int i = 0; i < sizes.Length; i++)
        {
            sizes[i] = told.TryGetValue(found[i].Size, out double size) ? size : sizes[i];
        }

        return sizes;
    }

    /// <summary>How wide and how tall a glyph's ink is, its soft edge not counted, in pixels.</summary>
    public static (double Width, double Height) Extent(LabelledGlyph glyph)
    {
        const float Counts = 0.35f;
        int x0 = glyph.Ink.Width, x1 = 0, y0 = glyph.Ink.Height, y1 = 0;
        for (int y = 0; y < glyph.Ink.Height; y++)
        {
            var row = glyph.Ink.Row(y);
            for (int x = 0; x < row.Length; x++)
            {
                if (row[x] >= Counts)
                {
                    (x0, x1, y0, y1) = (Math.Min(x0, x), Math.Max(x1, x + 1), Math.Min(y0, y), y + 1);
                }
            }
        }

        return x1 > x0 ? (x1 - x0, y1 - y0) : (glyph.Box.Width, glyph.Box.Height);
    }

    /// <summary>
    /// Where a second glyph agrees best with a first: how far it is moved to the right, by their boxes, and down, by their lines,
    /// in pixels, and how alike they are there.
    /// </summary>
    public static (double Across, double Down, double Alike) Place(LabelledGlyph first, LabelledGlyph second)
    {
        var canvas = Canvas.For([first, second], first.Size);
        var (across, down, alike) = new Laid(canvas, canvas.Lay(first, 1, 0, 0)).Place(new Laid(canvas, canvas.Lay(second, 1, 0, 0)));
        return (across + first.Box.X + Canvas.Centre(first) - second.Box.X - Canvas.Centre(second), down, alike);
    }

    /// <summary>One letter's copies made one.</summary>
    /// <param name="found">All glyphs.</param>
    /// <param name="sizes">Their sizes (<see cref="Sizes"/>).</param>
    /// <param name="copies">Which of them are the letter's, in the order found.</param>
    /// <param name="joins">The sides it joins a neighbour on.</param>
    /// <param name="joint">Where the letters join.</param>
    /// <param name="most">How many are kept at most, the letter's own among them.</param>
    /// <param name="together">Whether the first is the copies together (true), one of them (false) or whichever they look like (null).</param>
    public static Chosen Of(IReadOnlyList<LabelledGlyph> found, double[] sizes, IReadOnlyList<int> copies, (bool Left, bool Right) joins, JoinEnds.Joint joint, int most, bool? together)
    {
        // Of copies whose dots stand apart and others, the first where there are enough of them.
        var run = new List<(int, string)>();
        int? loose = copies.Any(i => found[i].Loose is null) ? null : Shown(copies.Select(i => found[i].Loose!.Value), Enough);
        if (loose > 0)
        {
            run.AddRange(copies.Where(i => found[i].Loose < loose).Select(i => (i, "a dot or stroke of it runs together with it")));
            copies = [.. copies.Where(i => found[i].Loose >= loose)];
        }

        // Those that stand free first: where a letter's ink ran together with one it does not join, its edge there is a guess.
        bool Torn(int i) => found[i].Left is { Touches: true } || found[i].Right is { Touches: true };
        var looked = copies.OrderBy(Torn).ThenByDescending(i => found[i].Confidence).ThenBy(i => i).Take(MostLooked).ToList();
        if (copies.Count < Fewest)
        {
            // Too few to tell much by: a whole one before one in pieces or with a hole full of ink, then the surest, and the other beside it.
            looked = [.. looked.OrderBy(i => Broken(found[i])).ThenBy(Torn).ThenByDescending(i => InkForm.Holes(found[i].Ink.Values.Span, found[i].Ink.Width, Hole * sizes[i] * sizes[i]))];
            var few = looked.Take(most).Select(i => (i, JoinEnds.Drawn(found[i], sizes[i], joins, joint, out var at), at, 1.0)).ToList();
            var others = looked.Skip(most).Select(i => (i, JoinEnds.Drawn(found[i], sizes[i], joins, joint, out var at), at, 1.0)).ToList();
            return new Chosen(few, [.. looked.Skip(most).Select(i => (i, Further(most))), .. run], Together: false, others, loose, found[copies[0]].Parts, 0, copies.Count);
        }

        double size = Math.Clamp(InkMeasure.Median([.. looked.Select(i => sizes[i])]), LeastSize, MostSize);
        var ends = new JoinEnds[looked.Count];
        var drawn = looked.Select((i, k) => JoinEnds.Drawn(found[i], sizes[i], joins, joint, out ends[k])).ToArray();
        var canvas = Canvas.For(drawn, size);

        // Faint and dark copies are one shape: each at the darkness usual among them.
        double[] dark = [.. looked.Select(i => ScanBlur.Darkness(found[i].Ink.Values.Span))];
        double usual = InkMeasure.Median([.. dark]);
        float[] Lay(int k, double across, double down) => canvas.Lay(drawn[k], (float)(usual / dark[k]), across, down);

        // Started from the copy the others are likest to, of a few.
        var laid = new Laid[looked.Count];
        for (int k = 0; k < laid.Length; k++)
        {
            laid[k] = new Laid(canvas, Lay(k, 0, 0));
        }

        int Typical(int[] of)
        {
            int tried = of.Length;
            var likeness = new double[tried * tried];
            for (int a = 0; a < tried; a++)
            {
                for (int b = a + 1; b < tried; b++)
                {
                    likeness[a * tried + b] = likeness[b * tried + a] = laid[of[a]].Place(laid[of[b]]).Alike;
                }
            }

            return tried < 3 ? of[0] : of[Enumerable.Range(0, tried).MaxBy(a => InkMeasure.Median([.. Enumerable.Range(0, tried).Where(b => b != a).Select(b => likeness[a * tried + b])]))];
        }

        // As with its dots, with its holes, as far as copies are as large as the others and look like them: one cut off with a
        // piece of its neighbour has a hole that is none of the letter's.
        // Whether a guessed edge is right is told by the copies that stand free, however few they are.
        int free = looked.Count(i => !Torn(i));
        var typical = laid[Typical([.. Enumerable.Range(0, Math.Min(MostTried, free > 0 ? free : looked.Count))])];
        double Wide(int k) => Extent(found[looked[k]]).Width / sizes[looked[k]];
        double broad = free > 0 ? InkMeasure.Median([.. Enumerable.Range(0, free).Select(Wide)]) : 0;
        bool[] wrong = [.. Enumerable.Range(0, looked.Count).Select(k => free > 0 && k >= free && (Math.Abs(Wide(k) - broad) > Edge || typical.Place(laid[k]).Alike < Letter))];
        double hole = Hole * size * size;
        double tall = InkMeasure.Median([.. looked.Select(i => Extent(found[i]).Height / sizes[i])]);
        bool[] usually = [.. Enumerable.Range(0, looked.Count).Select(k => !wrong[k] && Math.Abs(Extent(found[looked[k]]).Height / sizes[looked[k]] / tall - 1) < Usually && typical.Place(laid[k]).Alike >= Letter)];
        int[] held = [.. usually.Select((u, k) => u ? InkForm.Holes(laid[k].Ink, canvas.Width, hole) : -1)];
        int holes = Math.Max(0, Shown(held, EnoughHoles));

        // And with a stroke inside it that its ink ties to it in most of them: the copies where that tie is pale.
        int? strokes = found[copies[0]].Parts;
        bool tied = strokes > loose;
        int[] apart = [.. usually.Select((u, k) => u && tied && held[k] >= holes ? InkForm.Apart(laid[k].Ink, canvas.Width, Piece * size * size) is var n && n <= strokes + 1 ? n : -1 : -1)];
        int pieces = Math.Max(0, Shown(apart, EnoughHoles));
        bool Whole(int k) => !wrong[k] && (holes == 0 || held[k] >= holes) && (pieces == 0 || apart[k] >= pieces);

        var whole = laid[Typical([.. Enumerable.Range(0, looked.Count).Where(Whole).Take(MostTried)])];
        var places = new (double Across, double Down, double Alike)[looked.Count];

        // Ink that ran together shortens a letter's outline: teeth, corners and small gaps are in the copies with the longest.
        double[] outline = [.. Enumerable.Range(0, looked.Count).Select(k => InkForm.Outline(laid[k].Ink, canvas.Width))];
        double middle = Math.Max(1, InkMeasure.Median([.. outline]));
        double[] clear = [.. outline.Select(l => Math.Clamp(l / middle - 1, -0.2, 0.2))];
        int[] kept = [];
        double near = Unlike;
        float[] shown = [];                                                    // the share of the copies laid together that have ink at a place
        for (int round = 0; round < 3; round++)
        {
            for (int k = 0; k < places.Length; k++)
            {
                places[k] = whole.Place(laid[k]);
            }

            int[] ranked = [.. Enumerable.Range(0, looked.Count).Where(Whole).OrderByDescending(k => places[k].Alike + Clear * clear[k]).ThenBy(k => k)];
            int share = Math.Max(Math.Min(Fewest, ranked.Length), Math.Min(MostLaid, (int)Math.Ceiling(Share * ranked.Length)));
            near = Math.Max(Unlike, ranked.Select(k => places[k].Alike).OrderDescending().ElementAt((ranked.Length - 1) / 4) - Apart);
            kept = [.. ranked.Where((k, rank) => rank < share && places[k].Alike >= near)];
            if (kept.Length == 0)
            {
                kept = [ranked[0]];
            }

            var sum = new float[canvas.Width * canvas.Height];
            shown = new float[sum.Length];
            foreach (int k in kept)
            {
                float[] ink = Lay(k, places[k].Across, places[k].Down);
                for (int i = 0; i < sum.Length; i++)
                {
                    sum[i] += ink[i];
                    shown[i] += ink[i] >= Faint ? 1 : 0;
                }
            }

            float part = 1f / kept.Length;
            for (int i = 0; i < sum.Length; i++)
            {
                sum[i] *= part;
                shown[i] *= part;
            }

            whole = new Laid(canvas, sum);
        }

        // Where the letter stands on its line: in the middle of where its copies do.
        double line = canvas.Line + InkMeasure.Median([.. kept.Select(k => places[k].Down)]);

        // And where its strokes end: in the middle of where theirs were cut.
        double? End(Func<JoinEnds, double?> side) => side(ends[kept[0]]) is null ? null : InkMeasure.Median([.. kept.Select(k => canvas.Across(drawn[k], side(ends[k])!.Value, places[k].Across))]);
        var end = new JoinEnds(joins.Left ? End(e => e.Left) : null, joins.Right ? End(e => e.Right) : null);

        // Next to a cut, over and under the stroke, is what the cut left of the neighbours (the edge of a stem, the start of a
        // tail), each copy's another: the letter's is only what most of them have.
        if (joint.Thick > 0)
        {
            double stroke = line - joint.Middle * size, thick = joint.Thick * size, strip = Beside * size;
            for (int y = 0; y < canvas.Height; y++)
            {
                for (int x = 0; x < canvas.Width && Math.Abs(y + 0.5 - stroke) > thick; x++)
                {
                    int at = y * canvas.Width + x;
                    if (shown[at] < Most && (x < end.Left + strip || x + 1 > end.Right - strip))
                    {
                        whole.Ink[at] = 0;
                    }
                }
            }
        }

        bool blend = together ?? kept.Length >= Fewest && kept.Average(k => places[k].Alike) >= Printed;
        int soft = (int)Math.Ceiling(Soft * size);
        float[] own = Clean(whole.Ink, shown, canvas.Width, canvas.Height, soft, out var parts);
        bool[] about = Near(own, canvas.Width, canvas.Height, soft);
        var result = new List<(int, LabelledGlyph, JoinEnds, double)>();
        var left = new List<(int, string)>();
        var standing = Enumerable.Range(0, looked.Count).Where(k => places[k].Alike >= near && Whole(k)).OrderByDescending(k => places[k].Alike).ThenBy(k => k).ToList();
        if (standing.Count == 0)
        {
            standing.Add(kept[0]);
        }

        if (blend)
        {
            // Bold copies are nearer to copies laid together than light ones: the letter has no more ink than most of them have.
            double Ink(int k) => found[looked[k]].Ink.Values.ToArray().Sum() / (dark[k] * sizes[looked[k]] * sizes[looked[k]]);
            result.Add(Made(standing[0], own, Math.Min(1, InkMeasure.Median([.. standing.Select(Ink)]) / InkMeasure.Median([.. kept.Select(Ink)]))));
        }

        // One of every few, from the likest to the least: as they differ, each with what is not the letter's taken off.
        int wanted = most - result.Count;
        var further = blend ? standing.Skip(1).ToList() : standing;
        var full = further.Select(k => (k, Ink: Own(k))).Where(c => c.Ink is not null).ToList();
        if (full.Count == 0 && result.Count == 0)
        {
            full.Add((standing[0], Masked(standing[0])));
        }

        var taken = new HashSet<int>(Enumerable.Range(0, Math.Min(wanted, full.Count)).Select(n => full.Count <= wanted ? n : (int)((long)n * full.Count / wanted)));
        for (int n = 0; n < full.Count; n++)
        {
            var (k, ink) = full[n];
            if (taken.Contains(n))
            {
                result.Add(Made(k, ink!));
            }
            else
            {
                left.Add((looked[k], Further(most)));
            }
        }

        var spare = full.Where((c, n) => !taken.Contains(n)).Take(MostSpare).Select(c => Made(c.k, c.Ink!)).ToList();
        left.AddRange(run);
        var said = result.Select(r => r.Item1).Concat(left.Select(l => l.Item1)).ToHashSet();
        foreach (int i in copies.Where(i => !said.Contains(i)))
        {
            int k = looked.IndexOf(i);
            left.Add((i, k < 0 ? Further(most) : wrong[k] ? "its ink ran together with the letter beside it, and it was cut off at another place than the copies that stand free" : !Whole(k) ? "a hole of it is full of ink" : places[k].Alike < near ? "it does not look like its other copies" : "something of it is missing that its other copies have"));
        }

        return new Chosen(result, left, blend, spare, loose, found[copies[0]].Parts, holes, copies.Count);

        // A copy's ink where the letter is; null where a part of the letter is not there.
        float[]? Own(int k)
        {
            float[] ink = Masked(k);
            foreach (int[] part in parts)
            {
                double has = 0, should = 0;
                foreach (int i in part)
                {
                    (has, should) = (has + ink[i], should + own[i]);
                }

                if (has < 0.5 * should)
                {
                    return null;
                }
            }

            return ink;
        }

        float[] Masked(int k)
        {
            float[] ink = Lay(k, places[k].Across, places[k].Down);
            for (int i = 0; i < ink.Length; i++)
            {
                ink[i] = about[i] ? ink[i] : 0;
            }

            return ink;
        }

        (int, LabelledGlyph, JoinEnds, double) Made(int k, float[] ink, double weight = 1)
        {
            var glyph = canvas.Cut(found[looked[k]], ink, line, size, out int left);
            return (looked[k], glyph, new JoinEnds(end.Left - left, end.Right - left), weight);
        }
    }

    // Whether a copy is in more pieces than its letter and its dots are.
    private static bool Broken(LabelledGlyph glyph) => glyph.Parts is { } loose && InkForm.Of(glyph.Ink.Values.Span, glyph.Ink.Width, Piece * glyph.Size * glyph.Size).Pieces > loose + 1;

    // The most of something (dots apart, holes) that enough of the copies show.
    private static int Shown(IEnumerable<int> counts, double enough)
    {
        var all = counts.OrderDescending().ToList();
        return all.Count == 0 ? 0 : all[Math.Min(all.Count, Math.Max(Math.Min(Fewest, (all.Count + 1) / 2), (int)Math.Ceiling(enough * all.Count))) - 1];
    }

    /// <summary>Why a copy that is as good as those kept is not.</summary>
    public static string Further(int most) => most == 1 ? "a further fill: alternates are off, the first fill is kept" : $"a further copy of it: {most} are kept";

    // The ink that is the letter's: the faint left off, and pieces that no place of is in half of the copies. Its pieces.
    private static float[] Clean(float[] ink, float[] shown, int width, int height, int soft, out List<int[]> parts)
    {
        var own = new float[ink.Length];
        var piece = new int[ink.Length];                                       // 0: not looked at, 1: the letter's, 2: another's
        var open = new Stack<int>();
        parts = [];
        for (int start = 0; start < ink.Length; start++)
        {
            if (ink[start] < Faint || piece[start] != 0)
            {
                continue;
            }

            var members = new List<int>();
            float most = 0;
            piece[start] = 1;
            open.Push(start);
            while (open.TryPop(out int i))
            {
                members.Add(i);
                most = Math.Max(most, shown[i]);
                int x = i % width, y = i / width;
                for (int b = Math.Max(0, y - 1); b <= Math.Min(height - 1, y + 1); b++)
                {
                    for (int a = Math.Max(0, x - 1); a <= Math.Min(width - 1, x + 1); a++)
                    {
                        int next = b * width + a;
                        if (piece[next] == 0 && ink[next] >= Faint)
                        {
                            piece[next] = 1;
                            open.Push(next);
                        }
                    }
                }
            }

            if (most < Held)
            {
                members.ForEach(i => piece[i] = 2);
            }
            else
            {
                parts.Add([.. members]);
            }
        }

        // The soft edge of the letter's pieces stays; what lies by itself does not.
        bool[] near = Near(piece.Select(p => p == 1 ? 1f : 0f).ToArray(), width, height, soft);
        for (int i = 0; i < ink.Length; i++)
        {
            own[i] = near[i] && piece[i] != 2 && ink[i] >= Haze ? Math.Min(1f, ink[i]) : 0;
        }

        return own;
    }

    /// <summary>The places within <paramref name="reach"/> of ink.</summary>
    public static bool[] Near(float[] ink, int width, int height, int reach)
    {
        var across = new bool[ink.Length];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0, last = -reach - 1; x < width; x++)
            {
                last = ink[y * width + x] >= Seen ? x : last;
                across[y * width + x] = x - last <= reach;
            }

            for (int x = width - 1, last = width + reach; x >= 0; x--)
            {
                last = ink[y * width + x] >= Seen ? x : last;
                across[y * width + x] |= last - x <= reach;
            }
        }

        var near = new bool[ink.Length];
        for (int x = 0; x < width; x++)
        {
            for (int y = 0, last = -reach - 1; y < height; y++)
            {
                last = across[y * width + x] ? y : last;
                near[y * width + x] = y - last <= reach;
            }

            for (int y = height - 1, last = height + reach; y >= 0; y--)
            {
                last = across[y * width + x] ? y : last;
                near[y * width + x] |= last - y <= reach;
            }
        }

        return near;
    }

    // The sheet copies are laid on: a size, and where the middle of their ink across and their line stand on it.
    private sealed class Canvas
    {
        public required int Width { get; init; }

        public required int Height { get; init; }

        public required double Middle { get; init; }

        public required double Line { get; init; }

        public required double Size { get; init; }

        // How far a copy is looked for, in the coarsest pixels (a quarter of the sheet's).
        public int MostX => (int)Math.Ceiling(MostAcross * Size / Coarse);

        public int MostY => (int)Math.Ceiling(MostUp * Size / Coarse);

        public const int Coarse = 4;

        public static Canvas For(IEnumerable<LabelledGlyph> glyphs, double size)
        {
            double wide = 0, above = 0, below = 0;
            foreach (var glyph in glyphs)
            {
                double scale = size / glyph.Size, middle = Centre(glyph);
                wide = Math.Max(wide, Math.Max(middle, glyph.Box.Width - middle) * scale);
                above = Math.Max(above, (glyph.Baseline - glyph.Box.Y) * scale);
                below = Math.Max(below, (glyph.Box.Bottom - glyph.Baseline) * scale);
            }

            // No letter is larger than this, whatever one bad cut holds.
            (wide, above, below) = (Math.Min(wide, 1.6 * size), Math.Clamp(above, 0, 1.6 * size), Math.Clamp(below, 0, 1.2 * size));
            int aside = (int)Math.Ceiling((MostAcross + 0.05) * size) + Coarse, over = (int)Math.Ceiling((MostUp + 0.05) * size) + Coarse;
            int width = (2 * ((int)Math.Ceiling(wide) + aside) + Coarse - 1) / Coarse * Coarse, height = ((int)Math.Ceiling(above) + (int)Math.Ceiling(below) + 2 * over + Coarse - 1) / Coarse * Coarse;
            return new Canvas { Width = width, Height = height, Middle = width / 2.0, Line = Math.Ceiling(above) + over, Size = size };
        }

        // The middle of a glyph's ink across its box.
        public static double Centre(LabelledGlyph glyph)
        {
            double sum = 0, all = 0;
            for (int y = 0; y < glyph.Ink.Height; y++)
            {
                var row = glyph.Ink.Row(y);
                for (int x = 0; x < row.Length; x++)
                {
                    (sum, all) = (sum + row[x] * (x + 0.5), all + row[x]);
                }
            }

            return all > 0 ? sum / all : glyph.Ink.Width / 2.0;
        }

        // Where a place across a glyph's box lies on the sheet, the glyph moved by so many pixels to the right.
        public double Across(LabelledGlyph glyph, double x, double across) => Middle + across + (x - Centre(glyph)) * Size / glyph.Size;

        // A glyph's ink on the sheet, darker by a factor and moved by so many pixels to the right and down.
        public float[] Lay(LabelledGlyph glyph, float gain, double across, double down)
        {
            var sheet = new float[Width * Height];
            double scale = Size / glyph.Size, back = 1 / scale, left = Middle + across - Centre(glyph) * scale, top = Line + down - (glyph.Baseline - glyph.Box.Y) * scale;
            int parts = Math.Max(1, (int)Math.Ceiling(back - 0.01));           // where the sheet's pixels are larger than the glyph's
            int x0 = Math.Max(0, (int)Math.Floor(left - scale)), x1 = Math.Min(Width, (int)Math.Ceiling(left + (glyph.Ink.Width + 1) * scale));
            int y0 = Math.Max(0, (int)Math.Floor(top - scale)), y1 = Math.Min(Height, (int)Math.Ceiling(top + (glyph.Ink.Height + 1) * scale));
            var values = glyph.Ink.Values.Span;
            int width = glyph.Ink.Width, height = glyph.Ink.Height;
            for (int y = y0; y < y1; y++)
            {
                for (int x = x0; x < x1; x++)
                {
                    float sum = 0;
                    for (int v = 0; v < parts; v++)
                    {
                        double sy = (y + (v + 0.5) / parts - top) * back - 0.5;
                        int r = (int)Math.Floor(sy);
                        float fy = (float)(sy - r);
                        for (int u = 0; u < parts; u++)
                        {
                            double sx = (x + (u + 0.5) / parts - left) * back - 0.5;
                            int c = (int)Math.Floor(sx);
                            float fx = (float)(sx - c);
                            float Ink(ReadOnlySpan<float> from, int row, int column) => (uint)row < (uint)height && (uint)column < (uint)width ? from[row * width + column] : 0;
                            sum += (1 - fy) * ((1 - fx) * Ink(values, r, c) + fx * Ink(values, r, c + 1)) + fy * ((1 - fx) * Ink(values, r + 1, c) + fx * Ink(values, r + 1, c + 1));
                        }
                    }

                    sheet[y * Width + x] = Math.Min(1f, gain * sum / (parts * parts));
                }
            }

            return sheet;
        }

        // A sheet's ink as a glyph, its line at row `line`; `left` is the sheet's column its box starts at.
        public LabelledGlyph Cut(LabelledGlyph of, float[] sheet, double line, double size, out int left)
        {
            left = 0;
            int x0 = Width, x1 = 0, y0 = Height, y1 = 0;
            for (int i = 0; i < sheet.Length; i++)
            {
                if (sheet[i] > 0)
                {
                    int x = i % Width, y = i / Width;
                    (x0, x1, y0, y1) = (Math.Min(x0, x), Math.Max(x1, x + 1), Math.Min(y0, y), Math.Max(y1, y + 1));
                }
            }

            if (x1 <= x0)
            {
                return of;
            }

            left = x0;
            var box = new PixelBox(x0, y0, x1 - x0, y1 - y0);
            var ink = new float[box.Width * box.Height];
            for (int y = 0; y < box.Height; y++)
            {
                sheet.AsSpan((y0 + y) * Width + x0, box.Width).CopyTo(ink.AsSpan(y * box.Width));
            }

            for (int i = 0; i < ink.Length; i++)
            {
                ink[i] = Math.Clamp(ink[i], 0f, 1f);
            }

            return new LabelledGlyph(of.Text, of.Form, new GlyphCoverage(ink, box.Width, box.Height), box, box, (float)line, (float)size) { Confidence = of.Confidence, Doubt = of.Doubt };
        }
    }

    // Ink on the sheet, with itself at a half and a quarter of its size to find another by.
    private sealed class Laid
    {
        private readonly Canvas _canvas;
        private readonly float[][] _levels = new float[3][];
        private readonly double[] _lengths = new double[3];

        public Laid(Canvas canvas, float[] ink)
        {
            _canvas = canvas;
            _levels[0] = ink;
            for (int k = 1; k < _levels.Length; k++)
            {
                _levels[k] = Halved(_levels[k - 1], canvas.Width >> (k - 1), canvas.Height >> (k - 1));
            }

            for (int k = 0; k < _levels.Length; k++)
            {
                _lengths[k] = Math.Sqrt(Dot(_levels[k], _levels[k]));
            }
        }

        public float[] Ink => _levels[0];

        // Where another agrees best with this one: how far it goes to the right and down, in pixels, and how alike the two are there.
        public (double Across, double Down, double Alike) Place(Laid other)
        {
            int across = 0, down = 0;
            double best = -1;
            for (int k = _levels.Length - 1; k >= 0; k--)
            {
                int reachX = k == _levels.Length - 1 ? _canvas.MostX : 2, reachY = k == _levels.Length - 1 ? _canvas.MostY : 2;
                var (fromX, fromY) = (across, down);
                best = -1;
                for (int dy = fromY - reachY; dy <= fromY + reachY; dy++)
                {
                    for (int dx = fromX - reachX; dx <= fromX + reachX; dx++)
                    {
                        double alike = Alike(other, k, dx, dy);
                        if (alike > best)
                        {
                            (best, across, down) = (alike, dx, dy);
                        }
                    }
                }

                if (k > 0)
                {
                    (across, down) = (2 * across, 2 * down);
                }
            }

            // Between pixels: where a curve through the three places across, and down, is highest.
            double Peak(double before, double after) => 2 * best - before - after is > 1e-9 and var bend ? Math.Clamp((after - before) / (2 * bend), -0.5, 0.5) : 0;
            return (across + Peak(Alike(other, 0, across - 1, down), Alike(other, 0, across + 1, down)), down + Peak(Alike(other, 0, across, down - 1), Alike(other, 0, across, down + 1)), best);
        }

        private double Alike(Laid other, int level, int dx, int dy)
        {
            if (_lengths[level] == 0 || other._lengths[level] == 0)
            {
                return 0;
            }

            int width = _canvas.Width >> level, height = _canvas.Height >> level, from = Math.Max(0, dx), count = width - Math.Abs(dx);
            double sum = 0;
            for (int y = Math.Max(0, dy); y < Math.Min(height, height + dy) && count > 0; y++)
            {
                sum += Dot(_levels[level].AsSpan(y * width + from, count), other._levels[level].AsSpan((y - dy) * width + from - dx, count));
            }

            return sum / (_lengths[level] * other._lengths[level]);
        }

        private static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            var va = MemoryMarshal.Cast<float, Vector<float>>(a);
            var vb = MemoryMarshal.Cast<float, Vector<float>>(b);
            var sums = Vector<float>.Zero;
            for (int i = 0; i < va.Length; i++)
            {
                sums += va[i] * vb[i];
            }

            double sum = Vector.Sum(sums);
            for (int i = va.Length * Vector<float>.Count; i < a.Length; i++)
            {
                sum += a[i] * b[i];
            }

            return sum;
        }

        private static float[] Halved(float[] ink, int width, int height)
        {
            int w = width / 2, h = height / 2;
            var half = new float[w * h];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    int i = 2 * y * width + 2 * x;
                    half[y * w + x] = (ink[i] + ink[i + 1] + ink[i + width] + ink[i + width + 1]) / 4;
                }
            }

            return half;
        }
    }
}
