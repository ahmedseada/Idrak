// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// A score as a ratio, so scores of many answers add up the way the metric means them to: an error rate is the errors of
/// every answer over the length of every reference (<see cref="Sum"/>), not the mean of each answer's rate.
/// </summary>
/// <param name="Numerator">What was counted (errors, matches).</param>
/// <param name="Denominator">What it is counted out of (the reference's characters or words).</param>
public readonly record struct TuningScore(double Numerator, double Denominator)
{
    /// <summary>
    /// <see cref="Numerator"/> over <see cref="Denominator"/>; when the denominator is 0 (an empty reference), 0 for a
    /// numerator of 0 and 1 otherwise (all wrong).
    /// </summary>
    public double Value => Denominator > 0 ? Numerator / Denominator : Numerator > 0 ? 1 : 0;

    /// <summary>The scores added term by term (the score of all their answers together).</summary>
    public static TuningScore operator +(TuningScore a, TuningScore b) => new(a.Numerator + b.Numerator, a.Denominator + b.Denominator);

    /// <summary>The scores of <paramref name="scores"/> added together.</summary>
    public static TuningScore Sum(IEnumerable<TuningScore> scores)
    {
        ArgumentNullException.ThrowIfNull(scores);
        var total = default(TuningScore);
        foreach (var score in scores)
        {
            total += score;
        }

        return total;
    }

    /// <summary>"0.0625 (2 / 32)".</summary>
    public override string ToString() => FormattableString.Invariant($"{Value:G4} ({Numerator:G6} / {Denominator:G6})");
}

/// <summary>
/// A score of generated text against its reference, for a fine-tune's evaluation set (an answer generated every few
/// steps
/// and compared with the expected one): character or word error rate, exact match, or a metric of one's own (the
/// library's are named in <see cref="TuningMetrics"/>: "cer", "wer", "f1"). Thread-safe: one metric scores many answers
/// at once.
/// </summary>
public interface ITuningMetric
{
    /// <summary>Whether a lower <see cref="TuningScore.Value"/> is better (an error rate), or a higher one (a match rate).</summary>
    bool LowerIsBetter { get; }

    /// <summary>The score of <paramref name="answer"/> against <paramref name="reference"/>.</summary>
    /// <param name="answer">The generated text.</param>
    /// <param name="reference">The expected text.</param>
    TuningScore Score(string answer, string reference);
}

/// <summary>
/// The names of the library's metrics a fine-tune's evaluation, a chat evaluation or a reward can score generated text
/// with (<see cref="Of"/> makes one by its name, case ignored), and the helpers they share. The library's error rates,
/// lower is better, are Unicode-aware (both texts NFC-normalized first, so a letter
/// written precomposed or as a base and its marks counts the same; Arabic letters and their marks are characters like
/// any other): <list type="bullet"> <item><see cref="CharacterErrorRate"/> ("cer"): the edit distance between the
/// texts' characters (Unicode scalar values, so a character outside the basic plane is one) over the reference's
/// characters.</item> <item><see cref="WordErrorRate"/> ("wer"): the same over words, the text split at white space
/// (runs of it count as one split, leading and trailing ignored).</item> </list> Both take the options
/// <c>strip_diacritics</c> (true: marks that combine with a letter, Unicode's nonspacing marks such as Arabic's harakat
/// and Latin accents, are removed from both texts first; false by default: a missing or wrong mark is an error) and
/// <c>ignore_case</c> (false by default). The library's answer metrics, higher is better, score each answer out of 1
/// and take no options.
/// </summary>
public static class TuningMetrics
{
    /// <summary>The character error rate's name: "cer".</summary>
    public const string CharacterErrorRate = "cer";

    /// <summary>The word error rate's name: "wer".</summary>
    public const string WordErrorRate = "wer";

    /// <summary>The final numbers' match: "number" (gsm8k's answers, "#### n").</summary>
    public const string NumberMatch = "number";

    /// <summary>The whole answer's match: "exact".</summary>
    public const string ExactMatch = "exact";

    /// <summary>The reference found in the answer: "contains".</summary>
    public const string ContainsMatch = "contains";

    /// <summary>The words' F1: "f1".</summary>
    public const string WordF1 = "f1";

    /// <summary>The error rates' option: marks that combine with a letter removed from both texts first ("true" or "false").</summary>
    public const string StripDiacritics = "strip_diacritics";

    /// <summary>The error rates' option: both texts lower-cased invariantly first ("true" or "false").</summary>
    public const string IgnoreCase = "ignore_case";

    /// <summary>The library's metrics' names, in this order: cer, wer, number, exact, contains, f1.</summary>
    public static IReadOnlyList<string> Names { get; } = [CharacterErrorRate, WordErrorRate, NumberMatch, ExactMatch, ContainsMatch, WordF1];

    /// <summary>
    /// The library's metric <paramref name="name"/> (case ignored), made with <paramref name="options"/>: the error rates
    /// take <see cref="StripDiacritics"/> and <see cref="IgnoreCase"/> (true or false, also 1/0, yes/no, on/off); the answer
    /// metrics take none. <paramref name="skip"/>: a key of the caller's own among the options (a reward's "metric"), passed
    /// over.
    /// </summary>
    /// <exception cref="ArgumentException">The name is not one of the library's (the message names them), or an option is
    /// not the metric's or not true or false.</exception>
    public static ITuningMetric Of(string name, IReadOnlyDictionary<string, string>? options = null, string? skip = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        foreach (string known in Names)
        {
            if (!name.Equals(known, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            if (known is CharacterErrorRate or WordErrorRate)
            {
                bool strip = false, fold = false;
                if (options is not null)
                {
                    foreach (var (key, value) in options)
                    {
                        if (key == skip)
                        {
                            continue;
                        }

                        switch (key)
                        {
                            case StripDiacritics: strip = Flag(key, value); break;
                            case IgnoreCase: fold = Flag(key, value); break;
                            default: throw new ArgumentException($"The tuning metric {known} does not take the option '{key}'; it takes: {StripDiacritics}, {IgnoreCase}.", nameof(options));
                        }
                    }
                }

                return new ErrorRateMetric(known == WordErrorRate, strip, fold);
            }

            if (options is not null && options.Keys.Any(k => k != skip))
            {
                throw new ArgumentException($"The tuning metric {known} takes no options; given: {string.Join(", ", options.Keys.Where(k => k != skip))}.", nameof(options));
            }

            return new AnswerMatchMetric(known);
        }

        throw new ArgumentException($"The tuning metric '{name}' is not registered (the library's: {string.Join(", ", Names)}).", nameof(name));
    }

    /// <summary>The score of every answer against its reference together (<see cref="TuningScore.Sum"/>), by <paramref name="metric"/>.</summary>
    public static TuningScore Score(ITuningMetric metric, IEnumerable<(string Answer, string Reference)> pairs)
    {
        ArgumentNullException.ThrowIfNull(metric);
        ArgumentNullException.ThrowIfNull(pairs);
        return TuningScore.Sum(pairs.Select(p => metric.Score(p.Answer, p.Reference)));
    }

    private static bool Flag(string key, string value) => value.Trim().ToLowerInvariant() switch
    {
        "true" or "1" or "yes" or "on" => true,
        "false" or "0" or "no" or "off" => false,
        _ => throw new ArgumentException($"The tuning metric option {key} is true or false, not '{value}'."),
    };

    /// <summary>
    /// The number <paramref name="text"/> ends with, as <see cref="NumberMatch"/> reads it: the first number after "####"
    /// when the text holds that marker (gsm8k's layout), else its last number; thousands separators (",") are dropped. Null
    /// when it holds none.
    /// </summary>
    public static decimal? FinalNumber(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return AnswerMatchMetric.FinalNumber(text);
    }

    /// <summary>Whether <paramref name="text"/> holds gsm8k's final-answer marker: "####", then the answer on its line.</summary>
    public static bool HasFinalAnswer(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return AnswerMatchMetric.HasFinalAnswer(text);
    }

    /// <summary>
    /// The edit distance (Levenshtein: insertions, deletions and substitutions, each 1) between <paramref name="a"/> and
    /// <paramref name="b"/>, exact, in memory proportional to the shorter: what they share at the start and the end is
    /// trimmed first, then the rest is compared 64 elements of the shorter at a time (Myers' bit-vector algorithm in
    /// Hyyrö's form, in blocks), in time proportional to the product of their lengths over 64; a shorter side of more than
    /// 512 distinct elements and over 64 long is compared an element at a time.
    /// </summary>
    public static int EditDistance<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b) where T : IEquatable<T>
    {
        // What the two share at the start and the end costs nothing (a vector compare for numbers).
        int prefix = a.CommonPrefixLength(b);
        a = a[prefix..];
        b = b[prefix..];
        int suffix = 0;
        var equal = EqualityComparer<T>.Default;
        while (suffix < a.Length && suffix < b.Length && equal.Equals(a[a.Length - 1 - suffix], b[b.Length - 1 - suffix]))
        {
            suffix++;
        }

        a = a[..^suffix];
        b = b[..^suffix];
        if (a.Length < b.Length)
        {
            var swap = a;
            a = b;
            b = swap;
        }

        return b.Length == 0 ? a.Length : BitVectors(a, b) ?? Rows(a, b);
    }

    // Myers' bit-vector edit distance in Hyyrö's form, in blocks of 64 (Hyyrö 2003, as rapidfuzz writes it): the table's
    // column over `pattern` (the shorter) is kept as vertical +1 and -1 bit vectors, VP and VN, one bit per row; each
    // element of `text` advances every row at once, block after block, the horizontal +1/-1 at a block's last row carried
    // into the next block's first; the score follows the last row. The match masks are one bit per row for each distinct
    // element of the pattern. Null when the pattern holds more than 512 distinct elements and more than one block (the
    // masks would outgrow the one-row table of Rows: 16 times its bytes at 512).
    private static int? BitVectors<T>(ReadOnlySpan<T> text, ReadOnlySpan<T> pattern) where T : IEquatable<T>
    {
        if (typeof(T) == typeof(int))
        {
            return IntBitVectors(Ints(text), Ints(pattern));
        }

        // Any other element: the pattern's distinct elements in a list, an element found by a walk of them (equal as the
        // sequence's elements are).
        int words = (pattern.Length + 63) >> 6;
        T[] distinct = ArrayPool<T>.Shared.Rent(pattern.Length);
        try
        {
            var symbols = new ListSymbols<T>(distinct, 0);
            foreach (var element in pattern)
            {
                if (symbols.Of(element) < 0)
                {
                    distinct[symbols.Count] = element;
                    symbols = new ListSymbols<T>(distinct, symbols.Count + 1);
                    if (symbols.Count > MostSymbols && words > 1)
                    {
                        return null;
                    }
                }
            }

            return BitDistance(text, pattern, ref symbols);
        }
        finally
        {
            ArrayPool<T>.Shared.Return(distinct, RuntimeHelpers.IsReferenceOrContainsReferences<T>());
        }
    }

    // The most distinct elements of a pattern over more than one block.
    private const int MostSymbols = 512;

    // The values of a page of the symbol table, and the most pages its page table spans (Unicode's 0x110000 values).
    private const int PageValues = 256, MostPages = 0x110000 / PageValues;

    private static ReadOnlySpan<int> Ints<T>(ReadOnlySpan<T> values) =>
        MemoryMarshal.CreateReadOnlySpan(ref Unsafe.As<T, int>(ref MemoryMarshal.GetReference(values)), values.Length);

    // Numbers (characters as scalar values, words as ids): the pattern's elements by value in a table of pages of 256
    // values, made only for the pages the pattern touches, the pages found by value in a table over the pattern's range
    // (any Unicode text: at most 4,352 pages); for numbers over a wider range, its distinct elements sorted and searched
    // by halves.
    private static int? IntBitVectors(ReadOnlySpan<int> text, ReadOnlySpan<int> pattern)
    {
        int m = pattern.Length, words = (m + 63) >> 6;
        int min = int.MaxValue, max = int.MinValue;
        foreach (int value in pattern)
        {
            min = Math.Min(min, value);
            max = Math.Max(max, value);
        }

        int firstPage = min >> 8, pageCount = (max >> 8) - firstPage + 1;
        if (pageCount <= MostPages)
        {
            int[] top = ArrayPool<int>.Shared.Rent(pageCount);
            int[]? pages = null;
            try
            {
                var offsets = top.AsSpan(0, pageCount);
                offsets.Fill(-1);
                int touched = 0;
                foreach (int value in pattern)
                {
                    ref int offset = ref offsets[(value >> 8) - firstPage];
                    if (offset < 0)
                    {
                        offset = touched++ * PageValues;
                    }
                }

                pages = ArrayPool<int>.Shared.Rent(touched * PageValues);
                pages.AsSpan(0, touched * PageValues).Fill(-1);
                int count = 0;
                foreach (int value in pattern)
                {
                    ref int symbol = ref pages[offsets[(value >> 8) - firstPage] + (value & (PageValues - 1))];
                    if (symbol < 0)
                    {
                        symbol = count++;
                        if (count > MostSymbols && words > 1)
                        {
                            return null;
                        }
                    }
                }

                var symbols = new PagedSymbols(top, pageCount, firstPage, pages, count);
                return BitDistance(text, pattern, ref symbols);
            }
            finally
            {
                if (pages is not null)
                {
                    ArrayPool<int>.Shared.Return(pages);
                }

                ArrayPool<int>.Shared.Return(top);
            }
        }

        int[] sorted = ArrayPool<int>.Shared.Rent(m);
        try
        {
            var values = sorted.AsSpan(0, m);
            pattern.CopyTo(values);
            values.Sort();
            int count = 0;
            for (int i = 0; i < m; i++)
            {
                if (count == 0 || values[i] != values[count - 1])
                {
                    values[count++] = values[i];
                }
            }

            if (count > MostSymbols && words > 1)
            {
                return null;
            }

            var symbols = new SortedSymbols(sorted, count);
            return BitDistance(text, pattern, ref symbols);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(sorted);
        }
    }

    // The bit-vector pass itself, over the pattern's symbols numbered 0 to Count - 1 (-1: an element the pattern lacks).
    private static int BitDistance<T, TSymbols>(ReadOnlySpan<T> text, ReadOnlySpan<T> pattern, ref TSymbols symbols) where TSymbols : struct, ISymbols<T>
    {
        int m = pattern.Length, words = (m + 63) >> 6;
        int masksLength = symbols.Count * words;
        ulong[] rented = ArrayPool<ulong>.Shared.Rent(masksLength + 2 * words);
        try
        {
            var masks = rented.AsSpan(0, masksLength);
            var vp = rented.AsSpan(masksLength, words);
            var vn = rented.AsSpan(masksLength + words, words);
            masks.Clear();
            for (int i = 0; i < m; i++)
            {
                masks[symbols.Of(pattern[i]) * words + (i >> 6)] |= 1UL << (i & 63);
            }

            vp.Fill(ulong.MaxValue);                                                 // the first column: 0, 1, 2, ..., m
            vn.Clear();
            ulong last = 1UL << ((m - 1) & 63);
            int score = m;
            foreach (var element in text)
            {
                int symbol = symbols.Of(element);
                int at = symbol < 0 ? -1 : symbol * words;
                ulong hpCarry = 1, hnCarry = 0;                                       // the first row: one more each step
                for (int w = 0; w < words; w++)
                {
                    ulong match = at < 0 ? 0 : masks[at + w];
                    ulong p = vp[w], n = vn[w];
                    ulong x = match | hnCarry;
                    ulong d0 = (((x & p) + p) ^ p) | x | n;
                    ulong hp = n | ~(d0 | p);
                    ulong hn = d0 & p;
                    ulong hpOut, hnOut;
                    if (w < words - 1)
                    {
                        hpOut = hp >> 63;
                        hnOut = hn >> 63;
                    }
                    else
                    {
                        hpOut = (hp & last) != 0 ? 1UL : 0UL;
                        hnOut = (hn & last) != 0 ? 1UL : 0UL;
                        score += (int)hpOut - (int)hnOut;
                    }

                    hp = (hp << 1) | hpCarry;
                    hn = (hn << 1) | hnCarry;
                    vp[w] = hn | ~(d0 | hp);
                    vn[w] = hp & d0;
                    hpCarry = hpOut;
                    hnCarry = hnOut;
                }
            }

            return score;
        }
        finally
        {
            ArrayPool<ulong>.Shared.Return(rented);
        }
    }

    // A pattern's symbols: how many, and each element's (-1 for one the pattern lacks).
    private interface ISymbols<T>
    {
        int Count { get; }

        int Of(T element);
    }

    // Numbers by page: the page's place in the pages from the page table, then the value's symbol in its page.
    private readonly struct PagedSymbols(int[] top, int pageCount, int firstPage, int[] pages, int count) : ISymbols<int>
    {
        public int Count => count;

        public int Of(int element)
        {
            int page = (element >> 8) - firstPage;
            if ((uint)page >= (uint)pageCount)
            {
                return -1;
            }

            int offset = top[page];
            return offset < 0 ? -1 : pages[offset + (element & (PageValues - 1))];
        }
    }

    // Numbers over a wide range: the symbol is the element's place among the distinct ones, sorted.
    private readonly struct SortedSymbols(int[] distinct, int count) : ISymbols<int>
    {
        public int Count => count;

        public int Of(int element)
        {
            int at = distinct.AsSpan(0, count).BinarySearch(element);
            return at < 0 ? -1 : at;
        }
    }

    // Any other element: its place among the distinct ones, in the order first met, found by a walk of them.
    private readonly struct ListSymbols<T>(T[] distinct, int count) : ISymbols<T> where T : IEquatable<T>
    {
        public int Count => count;

        public int Of(T element)
        {
            var equal = EqualityComparer<T>.Default;
            for (int i = 0; i < count; i++)
            {
                if (equal.Equals(distinct[i], element))
                {
                    return i;
                }
            }

            return -1;
        }
    }

    // The table a row at a time over the shorter sequence `b`.
    private static int Rows<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b) where T : IEquatable<T>
    {
        // One row over the shorter sequence (pooled: a metric scores every record): row[j] is the distance between a[..i]
        // and b[..j].
        int[] rented = ArrayPool<int>.Shared.Rent(b.Length + 1);
        try
        {
            var row = rented.AsSpan(0, b.Length + 1);
            for (int j = 0; j <= b.Length; j++)
            {
                row[j] = j;
            }

            for (int i = 1; i <= a.Length; i++)
            {
                int diagonal = row[0];
                row[0] = i;
                for (int j = 1; j <= b.Length; j++)
                {
                    int above = row[j];
                    int cost = a[i - 1].Equals(b[j - 1]) ? 0 : 1;
                    row[j] = Math.Min(Math.Min(above + 1, row[j - 1] + 1), diagonal + cost);
                    diagonal = above;
                }
            }

            return row[b.Length];
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rented);
        }
    }

}
