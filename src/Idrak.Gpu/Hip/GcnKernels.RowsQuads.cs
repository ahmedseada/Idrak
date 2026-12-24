// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// The few-row forms' reading of a periodic plan 16 bytes at a time (int8's and int16's rows under a float32 scale; a
// form's `quads`, named _q): a periodic plan reads a row in patterns of 32 values a stride apart, its factors the row's.
// As needed, each pattern's fields are loaded a word at a time (no 16-byte runs for a periodic plan: its patterns start
// past the row's factors) and each pattern's reader loads the row's factors again. With `quads`, UnitReader loads the
// pattern's fields as runs of four words from the first word a field takes (int8's 32 codes two loads, not eight), and
// RowsProduct reads each weight's factors once before its rounds and hands them to each round's reader: the same
// instructions on the same words, so every output is the same form's as needed, bit for bit. RowsProduct's every form
// takes it: the plain kernel, the groups of 2 and 3 weights, the gate/up pair, the residual and norm pass and the
// experts' kernels (HipBackend.RowsQuads.cs offers them).
internal static partial class GcnKernels
{
    /// <summary>
    /// Whether the few-row forms read <paramref name="plan"/> 16 bytes at a time (their <c>quads</c>): a periodic plan on
    /// whole words whose fields' words are whole runs of four, its factors Fixed numbers of one value each.
    /// </summary>
    internal static bool DescribedQuadsOffered(HipTypePlan plan) =>
        plan.Readable && plan.Periodic && plan.WordPatterns && FieldRuns(plan).Runs > 0
        && plan.Scales.Concat(plan.Mins).All(f => f.Fixed && f.Number.Width == 1);

    // A few-row form's name's part for its fields read 16 bytes at a time ("" as needed).
    private static string QuadsSuffix(bool quads) => quads ? "_q" : "";

    // The runs of four words a periodic plan's pattern reads its fields in: from the first word a field takes to the last
    // (the words read as needed, nothing past them), where they are a whole number of runs; (−1, 0) where they are not.
    private static (int First, int Runs) FieldRuns(HipTypePlan plan)
    {
        int first = int.MaxValue, last = -1;
        foreach (var fields in plan.Fields)
        {
            foreach (var f in fields)
            {
                int bit = f.Radix != 0 ? 8 * f.Byte : 8 * f.Byte + f.Shift, bits = f.Radix != 0 ? 8 : f.Bits;
                first = Math.Min(first, bit >> 5);
                last = Math.Max(last, (bit + bits - 1) >> 5);
            }
        }

        int words = last - first + 1;
        return last < 0 || words % 4 != 0 ? (-1, 0) : (first, words / 4);
    }

    /// <summary>Tests: the first word and the runs of four words <paramref name="plan"/>'s pattern reads its fields in (−1, 0: none).</summary>
    internal static (int First, int Runs) FieldRunsForTests(HipTypePlan plan) => FieldRuns(plan);
}
