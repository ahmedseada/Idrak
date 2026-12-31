// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// Two page statistics held against each other for a person (<c>idrak data measure ... --compare FILE</c>): one number a
/// measure, the worst first, what differs most in it and by how much, and one number over all.
/// </summary>
internal static class PageComparisonReport
{
    // The words of a column that are named, at most.
    private const int MostWords = 3;

    // A difference under this is none a person need be told of.
    private const double Least = 0.005;

    /// <summary>Writes the comparison with <paramref name="file"/>'s pages, its <paramref name="worst"/> most different columns told one by one.</summary>
    public static void Write(CommandContext context, PageStatisticsComparison comparison, string file, int worst)
    {
        context.Write(Messages.T("How much of these pages is not like those of {0}:", file));
        var rows = comparison.Measures.Select(m => (IReadOnlyList<string>)[m.Name, Percent(m.Difference), m.Columns is [{ Difference: >= Least } c, ..] ? $"{Named(c)}: {What(c)}" : ""]).ToList();
        if (comparison.Kinds is { } kinds)
        {
            rows.Add([Messages.T("kinds of pages"), Percent(kinds), Messages.T("what goes together on a page")]);
        }

        context.Table([Messages.T("Measure"), Messages.T("Not alike"), Messages.T("Most of all")], rows);
        context.Write("");
        var most = comparison.Worst.Where(c => c.Difference >= Least).Take(worst).ToList();
        if (most.Count > 0)
        {
            context.Write(Messages.T("The most different:"));
            foreach (var column in most)
            {
                context.Write($"  {Percent(column.Difference),4}  {column.Measure}, {Named(column)}: {What(column)}");
            }

            context.Write("");
        }

        if (comparison.OnlyOther.Count > 0)
        {
            context.Write(Messages.T("not measured here: {0}", string.Join(", ", comparison.OnlyOther)));
        }

        if (comparison.OnlyThis.Count > 0)
        {
            context.Write(Messages.T("not in {0}: {1}", file, string.Join(", ", comparison.OnlyThis)));
        }

        var unknown = comparison.Measures.SelectMany(m => m.Columns).Where(c => c.Difference is null && c.This.Total + c.Other.Total > 0).Select(c => $"{c.Measure} {Named(c)}").ToList();
        if (unknown.Count > 0)
        {
            context.Write(Messages.T("known on one side only, so not compared: {0}", string.Join(", ", unknown)));
        }

        context.Write(comparison.Overall is { } overall ? Messages.T("over all: {0} not alike (0%: the same, 100%: nothing alike)", Percent(overall)) : Messages.T("nothing could be compared"));
    }

    /// <summary>The comparison as JSON.</summary>
    public static JsonObject Json(PageStatisticsComparison comparison) => new()
    {
        ["overall"] = Rounded(comparison.Overall),
        ["kinds"] = Rounded(comparison.Kinds),
        ["measures"] = new JsonObject(comparison.Measures.Select(m => KeyValuePair.Create(m.Name, (JsonNode?)new JsonObject
        {
            ["difference"] = Rounded(m.Difference), ["columns"] = new JsonObject(m.Columns.Select(c => KeyValuePair.Create(c.PerPage ? "per page" : c.This.Column.Name, (JsonNode?)Rounded(c.Difference)))),
        }))),
        ["onlyHere"] = new JsonArray([.. comparison.OnlyThis.Select(n => (JsonNode)n)]),
        ["onlyThere"] = new JsonArray([.. comparison.OnlyOther.Select(n => (JsonNode)n)]),
    };

    private static double? Rounded(double? value) => value is { } v ? Math.Round(v, 4) : null;

    private static string Named(ColumnComparison column) => column.PerPage ? Messages.T("how many a page") : column.This.Column.Name;

    private static string Percent(double? share) => share is not { } s ? "-" : s is > 0 and < Least ? "<1%" : string.Create(CultureInfo.InvariantCulture, $"{100 * s:0}%");

    // What differs: the words whose shares lie furthest apart, or the middle number and where most lie, here and there.
    private static string What(ColumnComparison column)
    {
        var (here, there) = (column.This, column.Other);
        if (here.Column.Kind == MeasuredValueKind.Word)
        {
            var words = here.Words.Concat(there.Words).Select(w => w.Word).Distinct(StringComparer.Ordinal).Select(w => (Word: w, Here: here.Share(w), There: there.Share(w)))
                .Where(w => Math.Abs(w.Here - w.There) >= Least).OrderByDescending(w => Math.Abs(w.Here - w.There)).ThenBy(w => w.Word, StringComparer.Ordinal).Take(MostWords);
            return string.Join(", ", words.Select(w => Messages.T("{0} {1} here, {2} there", w.Word, Percent(w.Here), Percent(w.There))));
        }

        string unit = here.Column.Unit is { Length: > 0 } u and not "share" ? " " + u : "";
        string Side(ColumnStatistics side) => string.Create(CultureInfo.InvariantCulture, $"{side.Quantile(0.5):0.###}{unit} ({side.Quantile(0.1):0.###} to {side.Quantile(0.9):0.###})");
        return Messages.T("{0} here, {1} there", Side(here), Side(there));
    }
}
