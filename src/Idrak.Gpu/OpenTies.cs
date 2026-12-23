// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;

namespace Idrak.Gpu;

/// <summary>How a tie left open was being re-timed in the real pass or step (and how a later process re-opens it).</summary>
internal enum OpenTieKind
{
    /// <summary>By its uses' segments in the pass (PassRetimes).</summary>
    Segments,

    /// <summary>By its uses' segments in the decoding steps as in the passes (a step-sized product's: TieRetime.Step).</summary>
    StepSegments,

    /// <summary>In the real decoding step's chunks (StepRetimes: a replayed measurement's tie).</summary>
    Step,

    /// <summary>Over whole prompt passes (StepRetimes' pass codes), by segments where passes are not marked.</summary>
    Passes,
}

/// <summary>
/// A tie a process left open: re-timed in the real pass or step and still undecided when the process saved its choices.
/// Its <see cref="Lanes"/> (the head to head's winner first: the lane its record holds, which an older build reads), how it
/// was re-timed, one use's device time from its measurement (ms, which whole passes' share test reads; NaN: not known),
/// how many later processes re-opened it without deciding it, and how many in a row loaded the file and saved it without
/// asking the tie (<see cref="Carried"/>: a choice no later run asks, such as a measurement's inner choice).
/// </summary>
internal readonly record struct OpenTie(int[] Lanes, OpenTieKind Kind, float RunMs, int Reopened, int Carried = 0);

/// <summary>
/// The ties a process leaves open, kept beside its choices in the tuning file so a later process resumes their re-time in
/// the real pass or step (the owner's tie rule across runs) instead of trusting the head to head's winner: a short first
/// run (a few tokens) decides few of them. The tie's record keeps the winner (as before: an older build, which skips the
/// open tie's line, reads it); a process that asks the choice re-opens the tie at its first use, no new measurement, the
/// winner standing until it is decided; the decision replaces the winner and the line goes. A tie that
/// <see cref="Reopenings"/> processes re-opened without deciding (one no step reaches often enough) is dropped, its winner
/// kept; so is one that <see cref="Carryings"/> processes in a row loaded and saved without asking it (a choice asked only
/// inside another's measurement, as the few-row lanes' two-step search asks its lanes and warps). Pure: the text in and
/// out, so tests check it without a device.
/// </summary>
internal static class OpenTies
{
    /// <summary>The word an open tie's line starts with (an older build skips the line: no operation is named so).</summary>
    internal const string Word = "open";

    /// <summary>The processes that may re-open a tie without deciding it; the next one drops it, the winner kept.</summary>
    internal const int Reopenings = 3;

    /// <summary>
    /// The processes in a row that may load and save the file without asking a tie: the one that makes it this many drops it
    /// at its save, the winner kept (each counts it once, where it loads the file; a use that asks it re-opens it instead).
    /// </summary>
    internal const int Carryings = 3;

    /// <summary>A tie carried unasked by one more process: dropped at this process's save where that makes <see cref="Carryings"/>.</summary>
    internal static OpenTie CarriedOnce(OpenTie tie) => tie with { Carried = tie.Carried + 1 };

    /// <summary>Whether a tie this process carried unasked is dropped at its save (<see cref="Carryings"/> processes in a row).</summary>
    internal static bool CarriedOut(OpenTie tie) => tie.Carried >= Carryings;

    /// <summary>A kind as its line writes it.</summary>
    internal static string KindText(OpenTieKind kind) => kind switch
    {
        OpenTieKind.Segments => "segments",
        OpenTieKind.StepSegments => "step-segments",
        OpenTieKind.Step => "step",
        _ => "passes",
    };

    /// <summary>
    /// The tie's fields as its line writes them after its key: "36,20,0 passes 0.850 1 0" (lanes, kind, a use's ms or "-",
    /// re-openings, processes that carried it unasked).
    /// </summary>
    internal static string Text(OpenTie tie) => string.Join(",", tie.Lanes.Select(lane => lane.ToString(CultureInfo.InvariantCulture)))
        + " " + KindText(tie.Kind)
        + " " + (float.IsNaN(tie.RunMs) ? "-" : tie.RunMs.ToString("R", CultureInfo.InvariantCulture))
        + " " + tie.Reopened.ToString(CultureInfo.InvariantCulture)
        + " " + tie.Carried.ToString(CultureInfo.InvariantCulture);

    /// <summary>
    /// The tie of <see cref="Text"/>'s fields (<paramref name="carried"/> left out: an earlier line's four fields, carried by
    /// none); false where one does not parse (the line is then skipped).
    /// </summary>
    internal static bool TryParse(string lanes, string kind, string runMs, string reopened, out OpenTie tie, string carried = "0")
    {
        tie = default;
        var parts = lanes.Split(',', StringSplitOptions.RemoveEmptyEntries);
        var values = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out values[i]))
            {
                return false;
            }
        }

        OpenTieKind? named = kind switch
        {
            "segments" => OpenTieKind.Segments,
            "step-segments" => OpenTieKind.StepSegments,
            "step" => OpenTieKind.Step,
            "passes" => OpenTieKind.Passes,
            _ => null,
        };
        float ms = float.NaN;
        if (values.Length < 2 || named is null || runMs != "-" && !float.TryParse(runMs, NumberStyles.Float, CultureInfo.InvariantCulture, out ms)
            || !int.TryParse(reopened, NumberStyles.None, CultureInfo.InvariantCulture, out int count)
            || !int.TryParse(carried, NumberStyles.None, CultureInfo.InvariantCulture, out int carries))
        {
            return false;
        }

        tie = new OpenTie(values, named.Value, ms, count, carries);
        return true;
    }

    /// <summary>The tie of a line's fields after its key: four (an earlier line's) or five; false for any other count.</summary>
    internal static bool TryParse(ReadOnlySpan<string> fields, out OpenTie tie)
    {
        tie = default;
        return fields.Length is 4 or 5 && TryParse(fields[0], fields[1], fields[2], fields[3], out tie, fields.Length == 5 ? fields[4] : "0");
    }

    /// <summary>
    /// Whether a process that asks the tie's choice re-opens it: fewer than <see cref="Reopenings"/> processes re-opened it
    /// before, and every lane one of <paramref name="candidates"/> (empty: not checked; the caller checks the lane it runs).
    /// </summary>
    internal static bool Resumes(OpenTie tie, ReadOnlySpan<int> candidates)
    {
        if (tie.Reopened >= Reopenings || tie.Lanes.Length < 2)
        {
            return false;
        }

        foreach (int lane in tie.Lanes)
        {
            if (!candidates.IsEmpty && !candidates.Contains(lane))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>The kind of a segment set (PassRetimes): its uses in the decoding steps too where it is a step-sized product's.</summary>
    internal static OpenTieKind SegmentsKind(TieRetime set) => set.Step ? OpenTieKind.StepSegments : OpenTieKind.Segments;

    /// <summary>For IDRAK_TUNE_LOG: what a process did with a tie an earlier one left open.</summary>
    internal static string ResumedText(OpenTie tie, bool reopened) => reopened
        ? string.Create(CultureInfo.InvariantCulture,
            $"a tie an earlier process left open, re-opened at its first use ({KindText(tie.Kind)}; lanes {string.Join(" ", tie.Lanes)}, {tie.Lanes[0]} standing until it is decided; re-opened {tie.Reopened + 1} of at most {Reopenings} times)")
        : string.Create(CultureInfo.InvariantCulture,
            $"a tie {Reopenings} processes re-opened without deciding it, dropped: {tie.Lanes[0]}, the head to head's winner, kept");

    /// <summary>For IDRAK_TUNE_LOG: a tie dropped as <see cref="Carryings"/> processes in a row carried it unasked.</summary>
    internal static string CarriedOutText(OpenTie tie) => string.Create(CultureInfo.InvariantCulture,
        $"a tie left open that {Carryings} processes in a row did not ask, dropped: {tie.Lanes[0]}, the head to head's winner, kept");
}
