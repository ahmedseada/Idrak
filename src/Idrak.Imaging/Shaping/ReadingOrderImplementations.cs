// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using System.Text;

namespace Idrak.Imaging.Shaping;

/// <summary>
/// "bidi" (<see cref="ReadingOrders.Bidi"/>): the Unicode bidirectional algorithm (<see cref="Bidi"/>, UAX #9) on one line
/// as a paragraph of the line's direction: levels resolved (rules P, X, W, N, I), the line reordered (L1, L2), the visual
/// order read in the line's direction. Characters are not mirrored. The algorithm maps some different texts to the same
/// columns (a number before a Latin word and after it, in a right-to-left line), so <see cref="FromColumns"/> returns the
/// logical text whose columns are the ones given, found from the columns' own levels and refined until its columns agree
/// (a few rounds); where several texts agree it returns one of them. A text whose every character resolves to the line's own
/// level (no character of the other direction, no number that rises, no explicit control) is its own columns: it is given
/// back as it is, nothing allocated. Any other text allocates only the string it gives back: the candidates, their
/// columns and the algorithm's working space come from the shared array pools.
/// </summary>
internal sealed class BidiReadingOrder : IReadingOrder
{
    private const int Rounds = 8;

    public string Name => ReadingOrders.Bidi;

    public bool? RightToLeft(string text) => FirstStrong.RightToLeft(text);

    // The reordering is a method of its own in each direction, so that a line the order leaves as it is (most lines) has
    // only these few lines compiled on its first call.
    public string ToColumns(string logical, bool rightToLeft)
    {
        ArgumentNullException.ThrowIfNull(logical);
        return Unchanged(logical, rightToLeft) ? logical : Reordered(logical, rightToLeft);
    }

    public string FromColumns(string columns, bool rightToLeft)
    {
        ArgumentNullException.ThrowIfNull(columns);
        return Unchanged(columns, rightToLeft) ? columns : Restored(columns, rightToLeft);   // unchanged: its own logical order, ToColumns gives it back
    }

    // ToColumns of a text that is not its own columns.
    private static string Reordered(string logical, bool rightToLeft)
    {
        // Working space for a text of n UTF-16 units: its code points' starts (n + 1), an order and the code points (n
        // each), their classes and levels (3n bytes), and the columns (n).
        int n = logical.Length;
        int[] ints = ArrayPool<int>.Shared.Rent(3 * n + 1);
        byte[] bytes = ArrayPool<byte>.Shared.Rent(3 * n);
        char[] chars = ArrayPool<char>.Shared.Rent(n);
        try
        {
            var span = ints.AsSpan();
            int length = Columns(logical, rightToLeft, span[..(n + 1)], span.Slice(n + 1, n), span.Slice(2 * n + 1, n), bytes, chars);
            return new string(chars, 0, length);
        }
        finally
        {
            ArrayPool<char>.Shared.Return(chars);
            ArrayPool<byte>.Shared.Return(bytes);
            ArrayPool<int>.Shared.Return(ints);
        }
    }

    // FromColumns of columns that are not their own logical order.
    private static string Restored(string columns, bool rightToLeft)
    {
        // Working space for texts of n UTF-16 units at most (a candidate has the columns' code points, or fewer where two
        // lone surrogates meet): the code points' starts of the columns and of a candidate (n + 1 each), an order, its
        // inverse and the code points (n each), their classes and levels (3n bytes); the candidate, the next one and the
        // next one's columns (n chars each).
        int n = columns.Length;
        int[] ints = ArrayPool<int>.Shared.Rent(5 * n + 2);
        byte[] bytes = ArrayPool<byte>.Shared.Rent(3 * n);
        char[] chars = ArrayPool<char>.Shared.Rent(3 * n);
        try
        {
            var span = ints.AsSpan();
            Span<int> units = span[..(n + 1)], textUnits = span.Slice(n + 1, n + 1), order = span.Slice(2 * n + 2, n), placed = span.Slice(3 * n + 2, n),
                points = span.Slice(4 * n + 2, n);
            Span<char> candidate = chars.AsSpan(0, n), next = chars.AsSpan(n, n), check = chars.AsSpan(2 * n, n);
            Units(columns, units);
            columns.CopyTo(candidate);
            int candidateLength = n;
            bool candidateIsColumns = true;                                       // the best so far: the columns themselves, or the candidate
            for (int round = 0; round < Rounds; round++)
            {
                // The order a candidate's levels give, undone on the columns: candidate'[order[k]] = columns[k].
                var current = candidate[..candidateLength];
                int count = Units(current, textUnits);
                Order(current, textUnits[..(count + 1)], rightToLeft, order[..count], points, bytes);
                for (int k = 0; k < count; k++)
                {
                    placed[order[k]] = k;
                }

                int nextLength = Gather(columns, units, placed[..count], next);
                var gathered = next[..nextLength];
                if (SameColumns(gathered, columns, rightToLeft, textUnits, order, points, bytes, check))
                {
                    return new string(gathered);
                }

                if (gathered.SequenceEqual(current))
                {
                    break;
                }

                var swap = candidate;
                candidate = next;
                next = swap;
                candidateLength = nextLength;
                candidateIsColumns = false;
            }

            return candidateIsColumns ? columns : new string(candidate[..candidateLength]);
        }
        finally
        {
            ArrayPool<char>.Shared.Return(chars);
            ArrayPool<byte>.Shared.Return(bytes);
            ArrayPool<int>.Shared.Return(ints);
        }
    }

    public override string ToString() => "the Unicode bidirectional algorithm (UAX #9), a paragraph of the line's direction";

    // Whether every code point of `text` (read as Units reads them) resolves to the paragraph's level, so that the visual
    // order is the logical one (read from the right, a right-to-left line's too): no explicit embedding, override or isolate
    // (X1-X10) and no Arabic number (I1, I2); in a left-to-right line no R or AL (European numbers then follow sos L, W7,
    // and neutrals and brackets the strong L around them, N0-N2); in a right-to-left line no L or European number (all the
    // rest resolves to R). Separators and trailing whitespace go to the paragraph's level anyway (L1).
    internal static bool Unchanged(ReadOnlySpan<char> text, bool rightToLeft)
    {
        for (int i = 0; i < text.Length; i++)
        {
            int point = text[i];
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                point = char.ConvertToUtf32(text[i], text[i + 1]);
                i++;
            }

            var type = Bidi.ClassOf(point);
            if (type >= BidiClass.LRE || type == BidiClass.AN || (rightToLeft ? type is BidiClass.L or BidiClass.EN : type is BidiClass.R or BidiClass.AL))
            {
                return false;
            }
        }

        return true;
    }

    // Whether `text`'s columns (ToColumns) are `columns`; the rest is working space, as ToColumns takes it.
    private static bool SameColumns(ReadOnlySpan<char> text, string columns, bool rightToLeft, Span<int> units, Span<int> order, Span<int> points, Span<byte> bytes,
        Span<char> destination)
    {
        if (Unchanged(text, rightToLeft))
        {
            return text.SequenceEqual(columns);
        }

        int length = Columns(text, rightToLeft, units, order, points, bytes, destination);
        return destination[..length].SequenceEqual(columns);
    }

    // `text`'s columns into `destination` (as long as it); returns their length. `units` (one more than the text's length),
    // `order`, `points` (the text's length each) and `bytes` (three times it) are working space.
    private static int Columns(ReadOnlySpan<char> text, bool rightToLeft, Span<int> units, Span<int> order, Span<int> points, Span<byte> bytes, Span<char> destination)
    {
        int count = Units(text, units);
        Order(text, units[..(count + 1)], rightToLeft, order[..count], points, bytes);
        return Gather(text, units, order[..count], destination);
    }

    // Each code point's start in the text (UTF-16) into `starts`, with the text's length after the last; returns the
    // number of code points.
    private static int Units(ReadOnlySpan<char> text, Span<int> starts)
    {
        int count = 0;
        for (int i = 0; i < text.Length;)
        {
            starts[count++] = i;
            i += char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]) ? 2 : 1;
        }

        starts[count] = text.Length;
        return count;
    }

    // The code points' indexes in column order into `order` (one per code point): the visual order (left to right),
    // reversed for a right-to-left line. `points` (as many as the code points) and `bytes` (three times as many) are
    // working space: the code points, their classes, and their levels as Bidi.Levels resolves them and as the line has them.
    private static void Order(ReadOnlySpan<char> text, ReadOnlySpan<int> units, bool rightToLeft, Span<int> order, Span<int> points, Span<byte> bytes)
    {
        int count = order.Length;
        if (count == 0)
        {
            return;
        }

        points = points[..count];
        var classes = MemoryMarshal.Cast<byte, BidiClass>(bytes[..count]);
        var resolved = MemoryMarshal.Cast<byte, sbyte>(bytes.Slice(count, count));
        var levels = bytes.Slice(2 * count, count);
        for (int k = 0; k < count; k++)
        {
            points[k] = units[k + 1] - units[k] == 2 ? char.ConvertToUtf32(text[units[k]], text[units[k] + 1]) : text[units[k]];
            classes[k] = Bidi.ClassOf(points[k]);
        }

        int previous = Bidi.Levels(classes, points, rightToLeft ? 1 : 0, resolved);
        for (int k = 0; k < count; k++)
        {
            previous = resolved[k] < 0 ? previous : resolved[k];                    // a character X9 removes takes the level before it
            levels[k] = (byte)previous;
        }

        Bidi.Reorder(levels, classes, 0, count, rightToLeft, order, levels);   // the line's levels after L1 in place: not needed here
        if (rightToLeft)
        {
            order.Reverse();
        }
    }

    // The code points of `text` in the order of `order` (indexes into its code points, `units` their starts) into
    // `destination`; returns the length written.
    private static int Gather(ReadOnlySpan<char> text, ReadOnlySpan<int> units, ReadOnlySpan<int> order, Span<char> destination)
    {
        int length = 0;
        foreach (int k in order)
        {
            int width = units[k + 1] - units[k];
            text.Slice(units[k], width).CopyTo(destination[length..]);
            length += width;
        }

        return length;
    }
}

/// <summary>
/// "runs" (<see cref="ReadingOrders.Runs"/>): the columns as the line's picture shows them, and the likeliest text of
/// columns read from a picture. The order is the Unicode bidirectional algorithm's (<see cref="Bidi"/>, UAX #9), with two
/// things a picture needs: a line whose letters are all of the other direction (an English line on an Arabic page) is a
/// paragraph of that direction, so its full stop or bracket stands at the end that direction puts it; and a bracket drawn
/// against the line's direction is mirrored, so a column's character has the shape the line shows there, read in the line's
/// direction. Several texts can give one picture (a number before a Latin word or after it, a name before its bracket or
/// after it), so <see cref="FromColumns"/> is not the inverse of every text: it gives the text that has the word before its
/// number and its bracket, and whose columns are the ones given; where no text has them (a picture set by hand), the text
/// with each run turned. A text with nothing drawn against the line's direction is given back as it is, nothing allocated.
/// </summary>
internal sealed class RunsReadingOrder : IReadingOrder
{
    private const int Rounds = 8;

    public string Name => ReadingOrders.Runs;

    public bool? RightToLeft(string text) => FirstStrong.RightToLeft(text);

    public string ToColumns(string logical, bool rightToLeft)
    {
        ArgumentNullException.ThrowIfNull(logical);
        if (BidiReadingOrder.Unchanged(logical, rightToLeft))
        {
            return logical;
        }

        int[] text = Points(logical);
        return Text(Arrange(text, rightToLeft, Paragraph(text, rightToLeft)).Columns);
    }

    public string FromColumns(string columns, bool rightToLeft)
    {
        ArgumentNullException.ThrowIfNull(columns);
        if (BidiReadingOrder.Unchanged(columns, rightToLeft))
        {
            return columns;
        }

        int[] met = Points(columns);
        bool paragraph = Paragraph(met, rightToLeft);
        int[] likely = Likely(met, rightToLeft, paragraph);
        return Text(Refined(likely, met, rightToLeft, paragraph) ?? Refined(met, met, rightToLeft, paragraph) ?? likely);
    }

    public override string ToString() => "the columns as the picture shows them (UAX #9; a line of the other direction's letters is its own paragraph, brackets mirrored), read back as the likeliest text";

    // A text whose columns are `met`, looked for from `text` on; null when a few rounds find none.
    private static int[]? Refined(int[] text, int[] met, bool rightToLeft, bool paragraph)
    {
        for (int round = 0; round < Rounds; round++)
        {
            var (shown, order, against) = Arrange(text, rightToLeft, paragraph);
            if (shown.AsSpan().SequenceEqual(met))
            {
                return text;
            }

            // The order this text's levels give, undone on the columns.
            var next = new int[met.Length];
            for (int k = 0; k < met.Length; k++)
            {
                next[order[k]] = against[order[k]] ? Bidi.Mirror(met[k]) : met[k];
            }

            if (next.AsSpan().SequenceEqual(text))
            {
                break;
            }

            text = next;
        }

        return null;
    }

    // The direction of the paragraph a line is: the line's own, unless all its letters are of the other direction.
    private static bool Paragraph(int[] text, bool rightToLeft)
    {
        bool own = false, other = false;
        foreach (int point in text)
        {
            var type = Bidi.ClassOf(point);
            bool left = type == BidiClass.L, right = type is BidiClass.R or BidiClass.AL;
            own |= rightToLeft ? right : left;
            other |= rightToLeft ? left : right;
        }

        return own || !other ? rightToLeft : !rightToLeft;
    }

    // A text's columns, read in the line's direction; each column's place in the text; and, by place, whether the character
    // is drawn against the line's direction.
    private static (int[] Columns, int[] Order, bool[] Against) Arrange(int[] text, bool rightToLeft, bool paragraph)
    {
        var classes = Array.ConvertAll(text, Bidi.ClassOf);
        sbyte[] resolved = Bidi.Levels(classes, text, paragraph ? 1 : 0, out int previous);
        var levels = new byte[text.Length];
        for (int i = 0; i < levels.Length; i++)
        {
            previous = resolved[i] < 0 ? previous : resolved[i];                    // a character X9 removes takes the level before it
            levels[i] = (byte)previous;
        }

        var (order, line) = Bidi.Reorder(levels, classes, 0, text.Length, paragraph);
        if (rightToLeft)
        {
            Array.Reverse(order);
        }

        bool[] against = Array.ConvertAll(line, level => (level & 1) == 1 != rightToLeft);
        return (Array.ConvertAll(order, i => against[i] ? Bidi.Mirror(text[i]) : text[i]), order, against);
    }

    // The text columns are likeliest to be: each run of the other direction's letters turned, with all that stands between
    // two of them and, as they are met before it, the numbers and the whole brackets that follow it in the text (in a
    // left-to-right line a European number only when no space parts them: else it is the word's before it); each number in
    // its own order. An Arabic number in a left-to-right line stands as a run's letter does.
    private static int[] Likely(int[] met, bool rightToLeft, bool paragraph)
    {
        var text = (int[])met.Clone();
        var classes = Array.ConvertAll(met, Bidi.ClassOf);
        bool Letter(int i) => rightToLeft ? classes[i] == BidiClass.L : classes[i] is BidiClass.R or BidiClass.AL or BidiClass.AN;
        bool Ends(int i) => rightToLeft ? classes[i] is BidiClass.R or BidiClass.AL or BidiClass.AN : classes[i] == BidiClass.L;
        bool Digit(int i) => classes[i] is BidiClass.EN or BidiClass.AN;
        void Turn(int from, int to, bool mirror)
        {
            Array.Reverse(text, from, to - from + 1);
            for (int i = from; mirror && i <= to; i++)
            {
                text[i] = Bidi.Mirror(text[i]);
            }
        }

        var run = new bool[met.Length];
        if (paragraph != rightToLeft)
        {
            Turn(0, met.Length - 1, mirror: true);
            Array.Fill(run, true);
        }

        for (int i = 0; i < met.Length && paragraph == rightToLeft; i++)
        {
            if (!Letter(i))
            {
                continue;
            }

            int from = i, to = i;
            for (int j = i + 1; j < met.Length && !Ends(j); j++)
            {
                to = Letter(j) ? j : to;
            }

            for (int j = i - 1; j >= 0 && !run[j] && !Ends(j) && (rightToLeft || classes[j] != BidiClass.EN || !Array.Exists(classes[(j + 1)..from], c => c == BidiClass.WS)); j--)
            {
                bool sign = rightToLeft && j == from - 1 && classes[j] == BidiClass.ET && (classes[from] is BidiClass.EN or BidiClass.ET);   // 12%
                from = Digit(j) || sign || Closes(met, j, from, to) ? j : from;
            }

            Turn(from, to, mirror: true);
            Array.Fill(run, true, from, to - from + 1);
            i = to;
        }

        // Numbers run left to right whatever the line does: in a right-to-left line those outside a run are turned, in a
        // left-to-right one those inside a run are turned back.
        for (int i = 0; i < text.Length; i++)
        {
            bool Number(int k) => k < text.Length && Bidi.ClassOf(text[k]) is BidiClass.EN or BidiClass.AN && run[k] != rightToLeft;
            if (!Number(i))
            {
                continue;
            }

            int to = i;
            while (Number(to + 1) || to + 2 < text.Length && Bidi.ClassOf(text[to + 1]) == BidiClass.CS && Number(to + 2))
            {
                to++;
            }

            Turn(i, to, mirror: false);
            i = to;
        }

        return text;
    }

    // Whether the character met at `at` opens a bracket that closes inside [from, to].
    private static bool Closes(int[] met, int at, int from, int to)
    {
        int open = met[at], close = Bidi.Mirror(open), depth = 0;
        if (close <= open)                                                          // no bracket, or a closing one
        {
            return false;
        }

        for (int i = at; i <= to; i++)
        {
            depth += met[i] == open ? 1 : met[i] == close ? -1 : 0;
            if (depth == 0)
            {
                return i >= from;
            }
        }

        return false;
    }

    private static int[] Points(string text)
    {
        var points = new List<int>(text.Length);
        for (int i = 0; i < text.Length; i++)
        {
            bool pair = char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]);
            points.Add(pair ? char.ConvertToUtf32(text[i], text[++i]) : text[i]);
        }

        return [.. points];
    }

    private static string Text(int[] points)
    {
        var text = new StringBuilder(points.Length);
        foreach (int point in points)
        {
            _ = point < 0x10000 ? text.Append((char)point) : text.Append(char.ConvertFromUtf32(point));
        }

        return text.ToString();
    }
}

/// <summary>
/// A text's direction by its first strong character, Unicode's rules P2 and P3 (UAX #9): the bidirectional classes of
/// <see cref="Bidi.ClassOf"/>, characters inside isolates skipped, the search ending at a paragraph separator. Both reading
/// orders answer <see cref="IReadingOrder.RightToLeft"/> with it. Nothing is allocated.
/// </summary>
internal static class FirstStrong
{
    /// <summary>True for R or AL first, false for L first, null when the text has no strong character.</summary>
    public static bool? RightToLeft(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        int isolates = 0;
        foreach (var rune in text.EnumerateRunes())
        {
            switch (UnicodeText.Bidi(rune.Value))
            {
                case BidiClass.LRI or BidiClass.RLI or BidiClass.FSI:
                    isolates++;
                    break;
                case BidiClass.PDI when isolates > 0:
                    isolates--;
                    break;
                case BidiClass.B:
                    return null;
                case BidiClass.L when isolates == 0:
                    return false;
                case BidiClass.R or BidiClass.AL when isolates == 0:
                    return true;
            }
        }

        return null;
    }
}
