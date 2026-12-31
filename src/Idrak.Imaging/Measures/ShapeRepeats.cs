// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;

namespace Idrak.Imaging.Measures;

/// <summary>
/// What repeats on a document's pages: the headers at their top, the footers at their bottom, the numbers that count them,
/// and every shape that stands at one place on them. A page is compared with a few pages of its document, spread over all of
/// it and read once a document, so that a document of thousands of pages costs what one of ten does. A page alone (a
/// document of one page) does not say what repeats: that is unknown, not none.
/// </summary>
internal static class ShapeRepeats
{
    /// <summary>A line of text near a page's top or bottom.</summary>
    /// <param name="Text">What it says, its numbers left out: compared, never given.</param>
    /// <param name="Numbers">The numbers in it.</param>
    /// <param name="Box">Where it stands, as shares of the page.</param>
    /// <param name="Size">How large it is set, a share of the page's height.</param>
    /// <param name="Apart">Whether no line stands above it (at the top) or below it (at the bottom), and the next one the other way is far from it: a running line, and not the first of the text.</param>
    /// <param name="Number">Where its first number stands.</param>
    private sealed record BandLine(string Text, long[] Numbers, DocumentBox Box, float Size, bool Apart, DocumentBox Number)
    {
        public bool AtTop => Box.Y + Box.Height / 2 < 0.5f;
    }

    // What a page of a document has that may repeat.
    private sealed record Looked(int Index, List<BandLine> Lines, List<FoundShape> Shapes, float Width, float Height);

    private const string Alone = "a page alone does not say what repeats";

    // A running line stands this many times as far from the text as the text's lines from one another.
    private const float FarApart = 1.7f;

    // How far apart two places may lie and still be one: a share of the page's side.
    private const float Near = 0.007f;

    // The pages looked at of each open document, by the settings they were looked at with; gone with the document.
    private static readonly ConditionalWeakTable<IDocument, ConcurrentDictionary<string, Lazy<List<Looked>>>> Documents = [];

    /// <summary>Adds the header, the footer and the page number of <paramref name="page"/> to its <paramref name="shapes"/>, and says of each shape whether it repeats.</summary>
    public static void Add(MeasuredPage page, List<FoundShape> shapes, Dictionary<string, string> unknown, ShapeSettings settings)
    {
        var content = page.Content!;
        var others = page.Document is not { PageCount: > 1 } document ? [] : Pages(document, settings).Where(p => p.Index != content.Index).ToList();
        if (others.Count == 0)
        {
            string why = page.Document is { PageCount: > 1 } ? "no other page looked at is drawn" : Alone;
            (unknown[ShapeKinds.Header], unknown[ShapeKinds.Footer], unknown[ShapeKinds.PageNumber]) = (why, why, why);
            return;
        }

        var own = Look(page, shapes, settings);
        int least = Math.Max(1, (int)Math.Ceiling(settings.RepeatShare * others.Count));
        for (int i = 0; i < shapes.Count; i++)
        {
            shapes[i] = shapes[i] with { Repeats = others.Count(o => Has(o, shapes[i], own)) >= least };
        }

        bool[] repeated = [.. own.Lines.Select(l => others.Count(o => o.Lines.Exists(r => Same(l, r))) >= least)];
        foreach (bool top in (ReadOnlySpan<bool>)[true, false])
        {
            // From the page's edge inward, up to the first line of text that is this page's own.
            var box = DocumentBox.Empty;
            float end = top ? settings.Band : 1 - settings.Band;
            foreach (int i in Enumerable.Range(0, own.Lines.Count).Where(i => own.Lines[i].AtTop == top).OrderBy(i => top ? own.Lines[i].Box.Y : -own.Lines[i].Box.Bottom))
            {
                if (!repeated[i])
                {
                    end = top ? Math.Min(end, own.Lines[i].Box.Y) : Math.Max(end, own.Lines[i].Box.Bottom);
                    break;
                }

                box = box.IsEmpty ? own.Lines[i].Box : box.Union(own.Lines[i].Box);
            }

            foreach (var shape in shapes)
            {
                var place = new DocumentBox(shape.X / own.Width, shape.Y / own.Height, shape.Width / own.Width, shape.Height / own.Height);
                if (shape is { Repeats: true, Kind: not ShapeKinds.Watermark } && place.Height <= settings.Band && (top ? place.Bottom <= end + Near : place.Y >= end - Near))
                {
                    box = box.IsEmpty ? place : box.Union(place);
                }
            }

            if (!box.IsEmpty)
            {
                shapes.Add(Placed(top ? ShapeKinds.Header : ShapeKinds.Footer, box, own));
            }
        }

        if (own.Lines.Find(l => l.Numbers.Length > 0 && others.Count(o => o.Lines.Exists(r => Counts(l, r, o.Index - content.Index))) >= least) is { } number)
        {
            shapes.Add(Placed(ShapeKinds.PageNumber, number.Number, own));
        }
    }

    private static FoundShape Placed(string kind, DocumentBox box, Looked page) =>
        new(kind, ShapeCertainty.Drawn, box.X * page.Width, box.Y * page.Height, box.Width * page.Width, box.Height * page.Height) { Repeats = true };

    // The pages of a document that are compared: as many as asked, spread evenly from its first to its last.
    private static List<Looked> Pages(IDocument document, ShapeSettings settings) =>
        Documents.GetValue(document, _ => new(StringComparer.Ordinal)).GetOrAdd(settings.Key, _ => new Lazy<List<Looked>>(() =>
        {
            int all = document.PageCount, read = Math.Min(all, Math.Max(2, settings.RepeatPages));
            var pages = new List<Looked>(read);
            for (int k = 0; k < read; k++)
            {
                int index = (int)((long)k * (all - 1) / Math.Max(1, read - 1));
                try
                {
                    var page = PageMeasurer.Page(document, index);
                    if (page is { Source: MeasuredPageSource.Drawn, Content: { Width: > 0, Height: > 0 } })
                    {
                        pages.Add(Look(page, ShapeDrawn.Find(page, settings).Shapes, settings));
                    }
                }
                catch (Exception e) when (e is InvalidDataException or NotSupportedException)
                {
                    // A damaged page says nothing of the others.
                }
            }

            return pages;
        }, LazyThreadSafetyMode.ExecutionAndPublication)).Value;

    private static Looked Look(MeasuredPage measured, List<FoundShape> shapes, ShapeSettings settings)
    {
        var page = measured.Content!;
        var lines = new List<BandLine>();
        var tops = new List<float>();
        foreach (var line in page.Lines)
        {
            if (line.Box.IsEmpty || line.Runs.All(r => ShapeDrawn.TurnOf(page.Runs[r]) != 0) || !line.Runs.Any(r => DocumentPagePixels.IsPainted(page.Runs[r], page) && measured.Shows(page.Runs[r].Box, page.Runs[r].Order)))
            {
                continue;
            }

            float top = line.Box.Y / page.Height, bottom = line.Box.Bottom / page.Height;
            tops.Add(top);
            if (bottom <= settings.Band || top >= 1 - settings.Band)
            {
                var (text, numbers) = Bare(line.Text);
                var number = NumberBox(page, line);
                lines.Add(new BandLine(text, numbers, Share(line.Box, page), line.Runs.Max(r => ShapeDrawn.SizeOf(page.Runs[r])) / page.Height, false, Share(number, page)));
            }
        }

        // The lines' heights in order: how far the outermost one stands from the next, over how far apart the next two do.
        tops.Sort();
        tops = [.. tops.Where((t, i) => i == 0 || t - tops[i - 1] > 0.004f)];
        for (int i = 0; i < lines.Count; i++)
        {
            int at = lines[i].AtTop ? 0 : tops.Count - 1, next = lines[i].AtTop ? 1 : -1;
            lines[i] = lines[i] with
            {
                Apart = tops.Count >= 3 && Math.Abs(lines[i].Box.Y - tops[at]) <= 0.004f && Math.Abs(tops[at + next] - tops[at]) >= FarApart * Math.Abs(tops[at + 2 * next] - tops[at + next]),
            };
        }

        return new Looked(page.Index, lines, [.. shapes.Where(s => s.Kind is not (ShapeKinds.Header or ShapeKinds.Footer or ShapeKinds.PageNumber))], page.Width, page.Height);
    }

    private static DocumentBox Share(DocumentBox box, DocumentPage page) => new(box.X / page.Width, box.Y / page.Height, box.Width / page.Width, box.Height / page.Height);

    // Where a line's numbers stand: the runs that hold a digit when they are few of its runs, else the line.
    private static DocumentBox NumberBox(DocumentPage page, DocumentLine line)
    {
        var box = DocumentBox.Empty;
        foreach (int r in line.Runs)
        {
            var run = page.Runs[r];
            if (run.Text.Length <= 12 && run.Text.Any(char.IsDigit) && !run.Box.IsEmpty)
            {
                box = box.IsEmpty ? run.Box : box.Union(run.Box);
            }
        }

        return box.IsEmpty ? line.Box : box;
    }

    // A line's text with each of its numbers (of any script's digits) as one sign, and the numbers.
    private static (string Text, long[] Numbers) Bare(string text)
    {
        var bare = new StringBuilder(text.Length);
        var numbers = new List<long>();
        long number = -1;
        foreach (char c in text)
        {
            int digit = CharUnicodeInfo.GetDecimalDigitValue(c);
            if (digit >= 0)
            {
                number = number < 0 ? digit : number < 1_000_000_000 ? number * 10 + digit : number;
                continue;
            }

            if (number >= 0)
            {
                numbers.Add(number);
                bare.Append('#');
                number = -1;
            }

            if (!char.IsWhiteSpace(c))
            {
                bare.Append(c);
            }
        }

        if (number >= 0)
        {
            numbers.Add(number);
            bare.Append('#');
        }

        return (bare.ToString(), [.. numbers]);
    }

    // The same line on another page: the same words at the same height, or a line apart from the text of one size at one height that
    // starts, ends or is centred at one place (a header that names its chapter).
    private static bool Same(BandLine a, BandLine b)
    {
        if (Math.Abs(a.Box.Y - b.Box.Y) > Near && Math.Abs(a.Box.Bottom - b.Box.Bottom) > Near)
        {
            return false;
        }

        return a.Text == b.Text || a.Apart && b.Apart && Math.Abs(a.Size - b.Size) <= 0.05f * a.Size
            && (Math.Abs(a.Box.X - b.Box.X) <= Near || Math.Abs(a.Box.Right - b.Box.Right) <= Near || Math.Abs(a.Box.X + a.Box.Right - b.Box.X - b.Box.Right) <= 2 * Near);
    }

    // Whether a number of a line counts the pages: on the page `apart` pages on, the same line holds it that much higher.
    private static bool Counts(BandLine a, BandLine b, int apart)
    {
        if (a.Text != b.Text || a.Numbers.Length != b.Numbers.Length || !Same(a, b))
        {
            return false;
        }

        for (int i = 0; i < a.Numbers.Length; i++)
        {
            if (b.Numbers[i] - a.Numbers[i] == apart)
            {
                return true;
            }
        }

        return false;
    }

    private static bool Has(Looked page, FoundShape shape, Looked own)
    {
        foreach (var other in page.Shapes)
        {
            if (other.Kind == shape.Kind && Math.Abs(other.X / page.Width - shape.X / own.Width) <= Near && Math.Abs(other.Y / page.Height - shape.Y / own.Height) <= Near
                && Math.Abs(other.Right / page.Width - shape.Right / own.Width) <= Near && Math.Abs(other.Bottom / page.Height - shape.Bottom / own.Height) <= Near)
            {
                return true;
            }
        }

        return false;
    }
}
