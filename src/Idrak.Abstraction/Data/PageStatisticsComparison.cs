// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Data;

/// <summary>
/// One column of two statistics held against each other. The difference is the share of its weight (its characters, its
/// pages) that has no counterpart on the other side: a number has one within the column's tolerance
/// (<see cref="MeasuredColumn.Tolerance"/>), a word only in the same word. 0: the same; 1: nothing alike.
/// </summary>
/// <param name="Measure">The measure's name.</param>
/// <param name="This">The column in the first statistics.</param>
/// <param name="Other">The column in the second.</param>
/// <param name="Difference">The share without a counterpart, 0 to 1; null when one side knows nothing of it.</param>
public sealed record ColumnComparison(string Measure, ColumnStatistics This, ColumnStatistics Other, double? Difference)
{
    /// <summary>Whether this is no column of the measure but how many rows it has a page (shapes, fonts): a measure may have a column of any name.</summary>
    public bool PerPage { get; init; }
}

/// <summary>One measure of two statistics held against each other.</summary>
/// <param name="Name">The measure's name.</param>
/// <param name="Difference">The mean of its columns' differences (those both sides know); null when there is none.</param>
/// <param name="Columns">Its columns, the most different first; what one side knows nothing of last.</param>
public sealed record MeasureComparison(string Name, double? Difference, IReadOnlyList<ColumnComparison> Columns);

/// <summary>
/// How like two sets of pages are, by their statistics: a number a column, a measure and over all, 0 the same and 1 nothing
/// alike (<see cref="Of"/>). Made to hold drawn pages against the real ones they are drawn like.
/// </summary>
/// <param name="Measures">Each measure both have, the most different first.</param>
/// <param name="Kinds">The difference between the kinds of pages (what goes together on a page: scans that lie on their side, say): the share of pages of a kind the other side has fewer of; null when a side kept no page whole.</param>
/// <param name="Overall">The mean of the measures' differences and <paramref name="Kinds"/>; null when nothing could be compared.</param>
/// <param name="OnlyThis">The measures the second statistics have not.</param>
/// <param name="OnlyOther">The measures the first have not.</param>
public sealed record PageStatisticsComparison(IReadOnlyList<MeasureComparison> Measures, double? Kinds, double? Overall, IReadOnlyList<string> OnlyThis, IReadOnlyList<string> OnlyOther)
{
    /// <summary>Every column both sides know, the most different first.</summary>
    public IReadOnlyList<ColumnComparison> Worst =>
        [.. Measures.SelectMany(m => m.Columns).Where(c => c.Difference is not null).OrderByDescending(c => c.Difference).ThenBy(c => c.Measure, StringComparer.Ordinal).ThenBy(c => c.This.Column.Name, StringComparer.Ordinal)];

    /// <summary><paramref name="one"/> held against <paramref name="other"/>.</summary>
    /// <param name="one">The first statistics (the drawn pages').</param>
    /// <param name="other">The second (the real ones').</param>
    /// <param name="tolerance">What each column's tolerance is taken times (1: as the columns say).</param>
    public static PageStatisticsComparison Of(PageStatistics one, PageStatistics other, double tolerance = 1)
    {
        ArgumentNullException.ThrowIfNull(one);
        ArgumentNullException.ThrowIfNull(other);
        ArgumentOutOfRangeException.ThrowIfNegative(tolerance);
        var measures = new List<MeasureComparison>();
        foreach (var here in one.Measures)
        {
            if (other.Measure(here.Name) is not { } there)
            {
                continue;
            }

            var columns = new List<ColumnComparison>();
            foreach (var column in here.Columns)
            {
                if (there.Column(column.Column.Name) is { } same && same.Column.Kind == column.Column.Kind)
                {
                    columns.Add(new ColumnComparison(here.Name, column, same, DifferenceOf(column, same, tolerance)));
                }
            }

            if (here.Of != "pages")
            {
                columns.Add(new ColumnComparison(here.Name, here.Rows, there.Rows, DifferenceOf(here.Rows, there.Rows, tolerance)) { PerPage = true });      // how many a page
            }

            var known = columns.Where(c => c.Difference is not null).ToList();
            measures.Add(new MeasureComparison(here.Name, known.Count == 0 ? null : known.Average(c => c.Difference!.Value),
                [.. columns.OrderByDescending(c => c.Difference ?? -1).ThenBy(c => c.This.Column.Name, StringComparer.Ordinal)]));
        }

        double? kinds = KindsOf(one, other);
        var numbers = measures.Select(m => m.Difference).Append(kinds).OfType<double>().ToList();
        return new PageStatisticsComparison([.. measures.OrderByDescending(m => m.Difference ?? -1).ThenBy(m => m.Name, StringComparer.Ordinal)], kinds, numbers.Count == 0 ? null : numbers.Average(),
            [.. one.Measures.Select(m => m.Name).Where(n => other.Measure(n) is null)], [.. other.Measures.Select(m => m.Name).Where(n => one.Measure(n) is null)]);
    }

    private static double? DifferenceOf(ColumnStatistics one, ColumnStatistics other, double tolerance)
    {
        if (!(one.Weight > 0) || !(other.Weight > 0))
        {
            return null;
        }

        if (one.Column.Kind == MeasuredValueKind.Number)
        {
            double reach = Math.Max(one.Column.Tolerance, other.Column.Tolerance) * tolerance + 0.5 * Math.Max(one.Column.Step, other.Column.Step) + 1e-9;
            return Math.Clamp(1 - Matched(one, other, reach), 0, 1);
        }

        var words = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var (word, weight) in one.Words)
        {
            words[word] = weight / one.Weight;
        }

        foreach (var (word, weight) in other.Words)
        {
            words[word] = words.GetValueOrDefault(word) - weight / other.Weight;
        }

        return Math.Clamp((words.Values.Sum(Math.Abs) + Math.Abs(one.Others / one.Weight - other.Others / other.Weight)) / 2, 0, 1);
    }

    // How much of the two sides' numbers (each side's weight one in all) finds a counterpart within reach: in order, the
    // least one left takes its counterpart from the other side's least, or has none, since any later one lies further away.
    // No other pairing finds more.
    private static double Matched(ColumnStatistics one, ColumnStatistics other, double reach)
    {
        double met = 0, a = one.Bins[0].Weight / one.Weight, b = other.Bins[0].Weight / other.Weight;
        for (int i = 0, j = 0; i < one.Bins.Count && j < other.Bins.Count;)
        {
            double away = one.Bins[i].Value - other.Bins[j].Value, both = Math.Abs(away) <= reach ? Math.Min(a, b) : 0;
            (met, a, b) = (met + both, a - both, b - both);
            bool nextOne = away < -reach || (both > 0 && a <= 1e-12), nextOther = away > reach || (both > 0 && b <= 1e-12);
            if (nextOne)
            {
                a = ++i < one.Bins.Count ? one.Bins[i].Weight / one.Weight : 0;
            }

            if (nextOther)
            {
                b = ++j < other.Bins.Count ? other.Bins[j].Weight / other.Weight : 0;
            }
        }

        return met;
    }

    // The kinds of pages, by the words of the columns that split them, of the measures both have; from the pages kept whole.
    private static double? KindsOf(PageStatistics one, PageStatistics other)
    {
        if (one.Samples.Count == 0 || other.Samples.Count == 0)
        {
            return null;
        }

        var shares = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (var (statistics, sign) in new[] { (one, 1.0), (other, -1.0) })
        {
            double all = statistics.Samples.Sum(s => s.Weight);
            foreach (var sample in statistics.Samples)
            {
                string kind = string.Join(";", sample.Rows.Where(r => one.Measure(r.Key) is not null && other.Measure(r.Key) is not null).OrderBy(r => r.Key, StringComparer.Ordinal).Select(r => KindOf(r.Key, r.Value)));
                shares[kind] = shares.GetValueOrDefault(kind) + sign * sample.Weight / all;
            }
        }

        return Math.Clamp(shares.Values.Sum(Math.Abs) / 2, 0, 1);
    }

    private static string KindOf(string measure, MeasuredRows rows)
    {
        var words = new SortedSet<string>(StringComparer.Ordinal);
        for (int c = 0; c < rows.Columns.Count; c++)
        {
            for (int r = 0; r < rows.Count && rows.Columns[c].Splits; r++)
            {
                words.Add($"{rows.Columns[c].Name}={rows[r, c].Or("?")}");
            }
        }

        return measure + ":" + string.Join(",", words);
    }
}
