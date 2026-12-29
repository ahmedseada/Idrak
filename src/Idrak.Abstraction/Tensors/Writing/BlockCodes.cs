// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;

namespace Idrak.Abstraction;

/// <summary>
/// One step of the general way to store values (<see cref="GeneralBlockWriter"/>), for a type that does it otherwise: picking the
/// codes for values already divided by their scale. The writer goes on doing the rest: proposing scales and offsets, rounding
/// them to what the type can hold, and placing the bits.
/// </summary>
/// <remarks>
/// It is asked for one group of one block at a time, for every scale that is tried and once more for the one that is kept, from
/// several threads at once. The same values, weights and group must always give the same codes.
/// </remarks>
/// <example>
/// <code>
/// // Rounds toward zero, for a type of single levels.
/// sealed class TowardZero : IBlockCodes
/// {
///     public void Choose(BlockCodeGroup group, ReadOnlySpan&lt;float&gt; values, ReadOnlySpan&lt;float&gt; weights, Span&lt;int&gt; codes)
///     {
///         for (int f = 0; f &lt; codes.Length; f++)
///         {
///             var field = group.Fields[f];
///             codes[f] = field.Nearest(MathF.Truncate(values[field.Positions[0]]));
///         }
///     }
/// }
/// </code>
/// </example>
public interface IBlockCodes
{
    /// <summary>Picks the codes of a group's values.</summary>
    /// <param name="group">What the group's codes are and the levels each gives.</param>
    /// <param name="values">The group's values in units of the levels, their offset taken away.</param>
    /// <param name="weights">How much each value's error counts, or empty when all count the same.</param>
    /// <param name="codes">For each of <see cref="BlockCodeGroup.Fields"/> the code chosen: every one is set.</param>
    void Choose(BlockCodeGroup group, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, Span<int> codes);
}

/// <summary>What a field of a group's codes says.</summary>
public enum BlockCodeKind
{
    /// <summary>The levels of one value, or of several together.</summary>
    Levels,

    /// <summary>Which values are turned to their opposite: bit j for value j of the field's positions.</summary>
    Signs,

    /// <summary>Which of the group's sets of levels its fields of levels give (0 where the group has one).</summary>
    Variant,
}

/// <summary>A code stored for a group of a block's values, as <see cref="IBlockCodes"/> chooses it.</summary>
public sealed class BlockCodeField
{
    private readonly float[][] _levels;

    internal BlockCodeField(BlockCodeKind kind, int[] positions, int codes, float[][] levels, bool even = false) =>
        (Kind, Positions, Codes, _levels, Even) = (kind, positions, codes, levels, even);

    /// <summary>What it says.</summary>
    public BlockCodeKind Kind { get; }

    /// <summary>The values it decides, by their places in the group.</summary>
    public IReadOnlyList<int> Positions { get; }

    /// <summary>How many codes there are: a choice is from 0 to one less.</summary>
    public int Codes { get; }

    /// <summary>For signs: whether only an even number of values can be turned.</summary>
    public bool Even { get; }

    /// <summary>
    /// The levels of a variant: for code c, entries c · <see cref="Positions"/>.Count and on, one for each value. A code that
    /// gives nothing of its own (no number, or what a lower code gives) has NaN and cannot be chosen.
    /// </summary>
    public ReadOnlySpan<float> Levels(int variant = 0) => Kind == BlockCodeKind.Levels ? _levels[variant] : default;

    /// <summary>For a field of one value: the code whose level is nearest to <paramref name="value"/>.</summary>
    /// <exception cref="InvalidOperationException">The field decides several values, or gives no levels.</exception>
    public int Nearest(float value, int variant = 0)
    {
        if (Kind != BlockCodeKind.Levels || Positions.Count != 1)
        {
            throw new InvalidOperationException($"A field of {Kind} over {Positions.Count} values has no nearest level.");
        }

        var levels = Levels(variant);
        int best = -1;
        for (int c = 0; c < levels.Length; c++)
        {
            if (!float.IsNaN(levels[c]) && (best < 0 || MathF.Abs(levels[c] - value) < MathF.Abs(levels[best] - value)))
            {
                best = c;
            }
        }

        return best;
    }
}

/// <summary>The codes a group of a block's values is stored in: the values that share a scale (<see cref="IBlockCodes"/>).</summary>
public sealed class BlockCodeGroup
{
    internal BlockCodeGroup(int values, int variants, BlockCodeField[] fields) => (Values, Variants, Fields) = (values, variants, fields);

    /// <summary>How many values the group has.</summary>
    public int Values { get; }

    /// <summary>How many sets of levels it may choose from.</summary>
    public int Variants { get; }

    /// <summary>Its codes: a <see cref="BlockCodeKind.Variant"/> first where there are several, then signs and levels.</summary>
    public IReadOnlyList<BlockCodeField> Fields { get; }
}

// A group's codes as a type's own step chooses them.
internal sealed class ChosenPlan : CodePlan
{
    public required IBlockCodes Step { get; init; }

    public required BlockCodeGroup Group { get; init; }

    // For each field its row of patterns, and what stores each choice (-1: nothing does); null where the choice is the pattern.
    public required int[] Rows { get; init; }

    public required int[]?[] Patterns { get; init; }

    public override CodeChoice<TReal, TWhole> In<TReal, TWhole>() => new ChosenCodes<TReal, TWhole>(this) { Plan = this };

    public static ChosenPlan Of(CodeGroup group, IBlockCodes step, PatternRows rows, CodeParts parts)
    {
        // The general step's own plan says how far scales are searched.
        var general = Of(group, new PatternRows(), parts);
        var fields = new List<BlockCodeField>();
        var patterns = new List<int[]?>();
        var stored = new List<int>();
        var places = new Dictionary<int, int>(group.Positions.Length);
        foreach (int p in group.Positions)
        {
            places[p] = places.Count;
        }

        // Codes of the same book share its levels.
        var levels = new Dictionary<(CodeBook Book, int Codes), float[]>();
        if (group.Variants > 1)
        {
            fields.Add(new(BlockCodeKind.Variant, [.. Enumerable.Range(0, group.Positions.Length)], group.Variants, []));
            patterns.Add(null);
            stored.Add(rows.Add(group.VariantBits));
        }

        foreach (var scope in group.Scopes)
        {
            if (scope.Signs != SignForm.None)
            {
                fields.Add(new(BlockCodeKind.Signs, Places(scope.Positions), scope.SignPatterns.Length, [], scope.Signs == SignForm.Even));
                patterns.Add(scope.SignPatterns);
                stored.Add(rows.Add(scope.SignBits));
            }

            foreach (var unit in scope.Units)
            {
                fields.Add(new(BlockCodeKind.Levels, Places(unit.Positions), 1 << unit.Bits.Length, [.. unit.Books.Select(b => Levels(b, 1 << unit.Bits.Length))]));
                patterns.Add(null);
                stored.Add(rows.Add(unit.Bits));
            }
        }

        var plan = new ChosenPlan
        {
            Step = step, Group = new(group.Positions.Length, group.Variants, [.. fields]), Rows = [.. stored], Patterns = [.. patterns],
            Size = group.Positions.Length, Order = group.Positions,
        };
        plan.TakeFrom(general);
        return plan;

        int[] Places(int[] positions) => Array.ConvertAll(positions, p => places[p]);

        float[] Levels(CodeBook book, int codes) => levels.TryGetValue((book, codes), out var known) ? known : levels[(book, codes)] = LevelsOf(book, codes);

        static float[] LevelsOf(CodeBook book, int codes)
        {
            var levels = new float[codes * book.Size];
            Array.Fill(levels, float.NaN);
            for (int e = 0; e < book.Count; e++)
            {
                book.Levels.AsSpan(e * book.Size, book.Size).CopyTo(levels.AsSpan((int)book.Patterns[e] * book.Size));
            }

            return levels;
        }
    }
}

// The step asked for each block apart: a lane's values as they lie one after another.
internal sealed class ChosenCodes<TReal, TWhole>(ChosenPlan plan) : CodeChoice<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    // Σ w x q, Σ w q², Σ w q, Σ w d², Σ w d q for each lane, d = y - q.
    private struct LaneSums
    {
        public float XQ, QQ, Q, DD, DQ;
    }

    public override void Sums(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second, bool rough)
    {
        Sums(x, w, t0, out first);
        Sums(x, w, t1, out second);
    }

    public override void Sums(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, out LevelSums<TReal> sums) =>
        Choose(x, w, t, TReal.Of(0), TReal.Of(0), default, out sums, out _);

    public override void SumsAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second)
    {
        SumsAt(x, w, t0, low0, at, out first);
        SumsAt(x, w, t1, low1, at, out second);
    }

    public override void SumsAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, out LevelSums<TReal> sums) =>
        Choose(x, w, t, low, at, default, out sums, out _);

    public override void Rests(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelRests<TReal> first, out LevelRests<TReal> second)
    {
        Choose(x, w, t0, TReal.Of(0), TReal.Of(0), default, out _, out first);
        Choose(x, w, t1, TReal.Of(0), TReal.Of(0), default, out _, out second);
    }

    public override void Codes(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, Span<TWhole> codes, Span<TWhole> spare) =>
        Choose(x, w, t, low, at, codes, out _, out _);

    private void Choose(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, Span<TWhole> codes, out LevelSums<TReal> sums, out LevelRests<TReal> rests)
    {
        const int Lanes = LaneWriter.Lanes;
        int n = plan.Size, fields = plan.Rows.Length;
        var given = MemoryMarshal.Cast<TReal, float>(x);
        var weights = MemoryMarshal.Cast<TReal, float>(w);
        var stored = MemoryMarshal.Cast<TWhole, int>(codes);
        float[] rented = ArrayPool<float>.Shared.Rent(4 * n + Lanes * n);
        int[] chosen = ArrayPool<int>.Shared.Rent(fields);
        try
        {
            Span<float> y = rented.AsSpan(0, n), g = rented.AsSpan(n, n), q = rented.AsSpan(2 * n, n), v = rented.AsSpan(3 * n, n);
            var scaled = MemoryMarshal.Cast<float, TReal>(rented.AsSpan(4 * n, Lanes * n));
            for (int i = 0; i < n; i++)
            {
                scaled[i] = (x[i] - low) * t + at;
            }

            Span<TReal> results = [default, default, default, default, default];
            var laneSums = MemoryMarshal.Cast<TReal, float>(results);
            for (int lane = 0; lane < Lanes; lane++)
            {
                for (int i = 0; i < n; i++)
                {
                    (v[i], y[i]) = (given[i * Lanes + lane], rented[4 * n + i * Lanes + lane]);
                    g[i] = w.IsEmpty ? 1 : weights[i * Lanes + lane];
                }

                var picks = chosen.AsSpan(0, fields);
                picks.Clear();
                plan.Step.Choose(plan.Group, y, w.IsEmpty ? default : g, picks);
                LevelsOf(picks, q);
                var s = default(LaneSums);
                for (int i = 0; i < n; i++)
                {
                    float d = y[i] - q[i], a = g[i];
                    s.XQ += a * v[i] * q[i];
                    s.QQ += a * q[i] * q[i];
                    s.Q += a * q[i];
                    s.DD += a * d * d;
                    s.DQ += a * d * q[i];
                }

                (laneSums[lane], laneSums[Lanes + lane], laneSums[2 * Lanes + lane], laneSums[3 * Lanes + lane], laneSums[4 * Lanes + lane]) = (s.XQ, s.QQ, s.Q, s.DD, s.DQ);
                for (int f = 0; f < fields && !stored.IsEmpty; f++)
                {
                    stored[plan.Rows[f] * Lanes + lane] = plan.Patterns[f] is { } patterns ? patterns[picks[f]] : picks[f];
                }
            }

            sums = new() { XQ = results[0], QQ = results[1], Q = results[2] };
            rests = new() { DD = results[3], DQ = results[4], QQ = results[1] };
        }
        finally
        {
            ArrayPool<int>.Shared.Return(chosen);
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    // The levels the chosen codes give, as the type itself reads them.
    private void LevelsOf(ReadOnlySpan<int> picks, Span<float> q)
    {
        var fields = plan.Group.Fields;
        int variant = plan.Group.Variants > 1 ? Checked(picks[0], fields[0]) : 0;
        for (int f = 0; f < picks.Length; f++)
        {
            var field = fields[f];
            if (field.Kind == BlockCodeKind.Levels)
            {
                var levels = field.Levels(variant).Slice(Checked(picks[f], field) * field.Positions.Count, field.Positions.Count);
                if (float.IsNaN(levels[0]))
                {
                    throw NotACode(picks[f], field);
                }

                for (int j = 0; j < levels.Length; j++)
                {
                    q[field.Positions[j]] = levels[j];
                }
            }
        }

        // Signs come before the levels they turn.
        for (int f = 0; f < picks.Length; f++)
        {
            var field = fields[f];
            if (field.Kind == BlockCodeKind.Signs)
            {
                int turned = Checked(picks[f], field);
                if (plan.Patterns[f]![turned] < 0)
                {
                    throw NotACode(turned, field);
                }

                for (int j = 0; j < field.Positions.Count; j++)
                {
                    q[field.Positions[j]] = (turned >> j & 1) != 0 ? -q[field.Positions[j]] : q[field.Positions[j]];
                }
            }
        }
    }

    private int Checked(int code, BlockCodeField field) => (uint)code < (uint)field.Codes ? code : throw NotACode(code, field);

    private InvalidOperationException NotACode(int code, BlockCodeField field) =>
        new($"{plan.Step.GetType().Name} chose {code} for a field of {field.Kind} that has {field.Codes} codes{(field.Even ? ", those that turn an even number of values" : "")}: the type cannot store it.");
}
