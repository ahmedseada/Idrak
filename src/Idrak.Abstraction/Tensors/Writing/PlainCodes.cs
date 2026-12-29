// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

// Values with a level each, whichever levels each has: the nearest one is the best at any weights.
internal sealed class PlainPlan : CodePlan
{
    // Values with the same levels, one row after another; a set for each variant.
    public required (int From, int Count, LevelSet[] Sets)[] Runs { get; init; }

    public required int Variants { get; init; }

    public required int VariantRow { get; init; }

    // The values' own rows: row i of Order's at FirstRow + i.
    public required int FirstRow { get; init; }

    // Several values stored as one number, each a digit: its row, the digits' rows and weights, and the pattern of each number.
    public readonly record struct JoinedCode(int Row, int[] Digits, int[] Weights, WriterTable Patterns);

    public required JoinedCode[] Joined { get; init; }

    // Whether a code follows from its value alone, so a value that is no number needs no care before.
    public bool Simple => Variants == 1 && Joined.Length == 0;

    public override CodeChoice<TReal, TWhole> In<TReal, TWhole>() => new PlainCodes<TReal, TWhole>(this) { Plan = this };

    public static PlainPlan Of(int[] positions, CodeScope[] scopes, int variants, int variantRow, PatternRows rows, CodeParts parts)
    {
        // Values with the same levels one after another, so one loop takes them: by the first value with those levels, then by place.
        var values = new List<(int Kind, int Position)>(positions.Length);
        var kinds = new Dictionary<LevelSet[], int>(SetsComparer.Instance);
        var sets = new List<LevelSet[]>();
        foreach (var unit in scopes.SelectMany(s => s.Units))
        {
            if (unit.Positions.Length == 1)
            {
                Add(unit.Positions[0], Array.ConvertAll(unit.Books, parts.SetOf));
                continue;
            }

            float[][] free = unit.FreeLevels()!;
            for (int j = 0; j < free.Length; j++)
            {
                var places = new uint[free[j].Length];
                for (int k = 0; k < places.Length; k++)
                {
                    places[k] = (uint)k;
                }

                Add(unit.Positions[j], [parts.SetOf(free[j], places)]);
            }
        }

        values.Sort();
        int first = rows.Free(values.Count);
        var row = new Dictionary<int, int>(values.Count);
        var runs = new List<(int From, int Count, LevelSet[] Sets)>();
        for (int i = 0; i < values.Count; i++)
        {
            var (kind, position) = values[i];
            row[position] = first + i;
            if (i == 0 || kind != values[i - 1].Kind)
            {
                runs.Add((i, 0, sets[kind]));
            }

            runs[^1] = runs[^1] with { Count = runs[^1].Count + 1 };
        }

        var joined = new List<JoinedCode>();
        foreach (var unit in scopes.SelectMany(s => s.Units))
        {
            if (unit.Positions.Length == 1)
            {
                rows.Stored.Add((row[unit.Positions[0]], unit.Bits));
                continue;
            }

            float[][] free = unit.FreeLevels()!;
            var book = unit.Books[0];
            var weights = new int[book.Size];
            int numbers = 1;
            for (int j = 0; j < book.Size; j++)
            {
                (weights[j], numbers) = (numbers, numbers * free[j].Length);
            }

            var patterns = new int[numbers];
            for (int e = 0; e < book.Count; e++)
            {
                int number = 0;
                for (int j = 0; j < book.Size; j++)
                {
                    number += weights[j] * Array.IndexOf(free[j], book.Levels[e * book.Size + j]);
                }

                patterns[number] = (int)book.Patterns[e];
            }

            joined.Add(new(rows.Add(unit.Bits), [.. unit.Positions.Select(p => row[p])], weights, WriterTable.Of((ReadOnlySpan<int>)patterns)));
        }

        LevelSet[] all = [.. sets.SelectMany(s => s).Distinct()];
        return new PlainPlan
        {
            Size = positions.Length, Order = [.. values.Select(v => v.Position)], Runs = [.. runs], Variants = variants, VariantRow = variantRow, FirstRow = first, Joined = [.. joined],
            Low = all.Min(l => l.Low), High = all.Max(l => l.High), Gap = all.Max(l => l.Gap),
            Fine = variants == 1 && AreFine(all.Min(l => l.Count)), Uneven = variants == 1 && all.Any(l => l is { Low: < 0, High: > 0 } && Turned(l)),
        };

        void Add(int position, LevelSet[] own)
        {
            if (!kinds.TryGetValue(own, out int kind))
            {
                kinds[own] = kind = sets.Count;
                sets.Add(own);
            }

            values.Add((kind, position));
        }
    }

    public override int Likeness
    {
        get
        {
            var hash = new HashCode();
            hash.Add(Size);
            hash.Add(SetsComparer.Instance.GetHashCode(Runs[0].Sets));
            return hash.ToHashCode();
        }
    }

    public override bool IsLike(CodePlan other)
    {
        if (other is not PlainPlan plain || plain.Variants != Variants || plain.Runs.Length != Runs.Length)
        {
            return false;
        }

        for (int k = 0; k < Runs.Length; k++)
        {
            if (Runs[k].Count != plain.Runs[k].Count || !SetsComparer.Instance.Equals(Runs[k].Sets, plain.Runs[k].Sets))
            {
                return false;
            }
        }

        return true;
    }

    // The very same sets, one for each variant.
    private sealed class SetsComparer : IEqualityComparer<LevelSet[]>
    {
        public static readonly SetsComparer Instance = new();

        public bool Equals(LevelSet[]? x, LevelSet[]? y) => x.AsSpan().SequenceEqual(y);

        public int GetHashCode(LevelSet[] sets)
        {
            var hash = new HashCode();
            foreach (var set in sets)
            {
                hash.Add(RuntimeHelpers.GetHashCode(set));
            }

            return hash.ToHashCode();
        }
    }

    // Whether some level's opposite lies more than a quarter of a gap from every level.
    private static bool Turned(LevelSet set)
    {
        float[] levels = set.Values;
        int k = levels.Length - 1;
        foreach (float a in levels)
        {
            if (Math.Abs(a) > Math.Min(-set.Low, set.High))
            {
                continue;
            }

            while (k > 0 && Math.Abs(levels[k - 1] + a) <= Math.Abs(levels[k] + a))
            {
                k--;
            }

            if (Math.Abs(levels[k] + a) > 0.25f * set.Gap)
            {
                return true;
            }
        }

        return false;
    }
}

internal sealed class PlainCodes<TReal, TWhole> : CodeChoice<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    private readonly PlainPlan _plan;
    private readonly Run[] _runs;

    // The loops where all values have one set of levels: most types.
    private readonly LevelLoop<TReal, TWhole>? _only;

    public PlainCodes(PlainPlan plan)
    {
        _plan = plan;
        var made = new Dictionary<LevelSet, LevelLoop<TReal, TWhole>>();
        _runs = Array.ConvertAll(plan.Runs, r => new Run(r.From, r.Count, Array.ConvertAll(r.Sets, s => made.TryGetValue(s, out var loop) ? loop : made[s] = LevelLoop<TReal, TWhole>.Of(s))));
        _only = plan.Variants == 1 && _runs.Length == 1 ? _runs[0].Variants[0] : null;
    }

    private readonly struct Run(int from, int count, LevelLoop<TReal, TWhole>[] variants)
    {
        public readonly int From = from, Count = count;
        public readonly LevelLoop<TReal, TWhole>[] Variants = variants;

        public ReadOnlySpan<TReal> Of(ReadOnlySpan<TReal> values) => values.IsEmpty ? values : values.Slice(From, Count);
    }

    public override void Sums(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second, bool rough)
    {
        if (_only is { } levels)
        {
            levels.Two(x, w, t0, t1, out first, out second);
            return;
        }

        SumsOfRuns(0, x, w, t0, t1, out first, out second);
        for (int v = 1; v < _plan.Variants; v++)
        {
            SumsOfRuns(v, x, w, t0, t1, out var other0, out var other1);
            Keep(t0, other0, ref first);
            Keep(t1, other1, ref second);
        }

        static void Keep(TReal t, in LevelSums<TReal> other, ref LevelSums<TReal> best)
        {
            var less = other.QQ - TReal.Of(2) * t * other.XQ < best.QQ - TReal.Of(2) * t * best.XQ;
            best.XQ = TReal.Pick(less, other.XQ, best.XQ);
            best.QQ = TReal.Pick(less, other.QQ, best.QQ);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void SumsOfRuns(int variant, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second)
    {
        ref readonly var run = ref _runs[0];
        run.Variants[variant].Two(run.Of(x), run.Of(w), t0, t1, out first, out second);
        for (int k = 1; k < _runs.Length; k++)
        {
            run = ref _runs[k];
            run.Variants[variant].Two(run.Of(x), run.Of(w), t0, t1, out var more0, out var more1);
            first.XQ += more0.XQ;
            first.QQ += more0.QQ;
            second.XQ += more1.XQ;
            second.QQ += more1.QQ;
        }
    }

    public override void Rests(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelRests<TReal> first, out LevelRests<TReal> second)
    {
        ref readonly var run = ref _runs[0];
        run.Variants[0].Rests(run.Of(x), run.Of(w), t0, t1, out first, out second);
        for (int k = 1; k < _runs.Length; k++)
        {
            run = ref _runs[k];
            run.Variants[0].Rests(run.Of(x), run.Of(w), t0, t1, out var more0, out var more1);
            (first.DD, first.DQ, first.QQ) = (first.DD + more0.DD, first.DQ + more0.DQ, first.QQ + more0.QQ);
            (second.DD, second.DQ, second.QQ) = (second.DD + more1.DD, second.DQ + more1.DQ, second.QQ + more1.QQ);
        }
    }

    public override void SumsAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second)
    {
        if (_only is { } levels)
        {
            levels.TwoAt(x, w, t0, low0, t1, low1, at, out first, out second);
            return;
        }

        SumsOfRunsAt(0, x, w, t0, low0, t1, low1, at, out first, out second);
        for (int v = 1; v < _plan.Variants; v++)
        {
            SumsOfRunsAt(v, x, w, t0, low0, t1, low1, at, out var other0, out var other1);
            Keep(other0, t0, low0, at, ref first);
            Keep(other1, t1, low1, at, ref second);
        }

        static void Keep(in LevelSums<TReal> other, TReal t, TReal low, TReal at, ref LevelSums<TReal> best)
        {
            var less = Loss(other, t, low, at) < Loss(best, t, low, at);
            best.XQ = TReal.Pick(less, other.XQ, best.XQ);
            best.QQ = TReal.Pick(less, other.QQ, best.QQ);
            best.Q = TReal.Pick(less, other.Q, best.Q);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void SumsOfRunsAt(int variant, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second)
    {
        ref readonly var run = ref _runs[0];
        run.Variants[variant].TwoAt(run.Of(x), run.Of(w), t0, low0, t1, low1, at, out first, out second);
        for (int k = 1; k < _runs.Length; k++)
        {
            run = ref _runs[k];
            run.Variants[variant].TwoAt(run.Of(x), run.Of(w), t0, low0, t1, low1, at, out var more0, out var more1);
            (first.XQ, first.QQ, first.Q) = (first.XQ + more0.XQ, first.QQ + more0.QQ, first.Q + more0.Q);
            (second.XQ, second.QQ, second.Q) = (second.XQ + more1.XQ, second.QQ + more1.QQ, second.Q + more1.Q);
        }
    }

    // The values themselves: one that is no number, or an infinity, gets the pattern the type has for it.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Codes(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, Span<TWhole> codes, Span<TWhole> spare)
    {
        Codes(x, w, TReal.Of(1), TReal.Of(0), TReal.Of(0), codes, spare);
        if (!_plan.Simple)
        {
            return;
        }

        TReal above = TReal.Of(float.PositiveInfinity), below = TReal.Of(float.NegativeInfinity);
        foreach (ref readonly var run in _runs.AsSpan())
        {
            var set = run.Variants[0].Set;
            for (int i = run.From; i < run.From + run.Count; i++)
            {
                var none = ~(TReal.Abs(x[i]) < above);
                if (!TWhole.Any(none))
                {
                    continue;
                }

                ref var code = ref codes[_plan.FirstRow + i];
                var other = TWhole.Pick(TWhole.Is(TReal.Bits(x[i]), TReal.Bits(above)), TWhole.Of(set.Up),
                    TWhole.Pick(TWhole.Is(TReal.Bits(x[i]), TReal.Bits(below)), TWhole.Of(set.Down), TWhole.Of(set.NaN)));
                code = TWhole.Pick(none, other, code);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Codes(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, Span<TWhole> codes, Span<TWhole> spare)
    {
        var own = codes.Slice(_plan.FirstRow, _plan.Size);
        Codes(0, x, t, low, at, own);
        if (_plan.Variants > 1)
        {
            Vary(x, w, t, low, at, own, spare[.._plan.Size], ref codes[_plan.VariantRow]);
        }

        foreach (ref readonly var joined in _plan.Joined.AsSpan())
        {
            var number = codes[joined.Digits[0]];
            for (int j = 1; j < joined.Digits.Length; j++)
            {
                number += codes[joined.Digits[j]] * TWhole.Of(joined.Weights[j]);
            }

            codes[joined.Row] = TWhole.At(joined.Patterns, number);
        }
    }

    private void Codes(int variant, ReadOnlySpan<TReal> x, TReal t, TReal low, TReal at, Span<TWhole> to)
    {
        foreach (ref readonly var run in _runs.AsSpan())
        {
            run.Variants[variant].Codes(run.Of(x), t, low, at, to.Slice(run.From, run.Count));
        }
    }

    // The variant that loses least, with its codes.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Vary(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, Span<TWhole> codes, Span<TWhole> other, ref TWhole variant)
    {
        SumsOfRunsAt(0, x, w, t, low, t, low, at, out var sums, out _);
        var best = Loss(sums, t, low, at);
        var which = TWhole.Of(0);
        for (int v = 1; v < _plan.Variants; v++)
        {
            SumsOfRunsAt(v, x, w, t, low, t, low, at, out sums, out _);
            var loss = Loss(sums, t, low, at);
            var less = loss < best;
            (best, which) = (TReal.Pick(less, loss, best), TWhole.Pick(less, TWhole.Of(v), which));
            Codes(v, x, t, low, at, other);
            for (int i = 0; i < codes.Length; i++)
            {
                codes[i] = TWhole.Pick(less, other[i], codes[i]);
            }
        }

        variant = which;
    }
}
