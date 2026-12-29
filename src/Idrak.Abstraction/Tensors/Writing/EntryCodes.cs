// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction;

// The entries of a code of several values, found by where the values lie: every cell of the values' rounded levels names the
// few entries nearest to it, nearest first.
internal sealed class EntryTable
{
    // How many of them are tried: while scales are compared from afar, while they are fitted, and for the codes that are stored.
    public const int Rough = 3, Few = 12, Most = 24;

    public const int MostValues = 8;

    private const int CellBits = 13;

    // An entry's levels are looked up by 4 bits each of one word up to this many levels, else from a table by the entry's place.
    private const int PackedLevels = 16;

    public EntryTable(CodeBook book)
    {
        float[] levels = [.. book.Levels.Distinct().Order()];
        Size = book.Size;
        Many = Math.Min(Most, book.Count);
        (Low, High, Gap) = (levels[0], levels[^1], (levels[^1] - levels[0]) / Math.Max(1, levels.Length - 1));

        // As many cells for a value as keep the table small.
        int cells = 2;
        while (Power(cells + 1, Size) <= 1 << CellBits)
        {
            cells++;
        }

        (Cells, Loose, Half) = (cells, levels.Length > PackedLevels, levels.Length <= PackedLevels / 2);
        float width = (High - Low) / (cells - 1);
        CellsPerUnit = 1 / width;
        Levels = WriterTable.Of((ReadOnlySpan<float>)(Loose ? book.Levels : [.. Enumerable.Range(0, PackedLevels).Select(k => levels[Math.Min(k, levels.Length - 1)])]));

        int total = Power(cells, Size), count = book.Count;
        var words = new int[count];
        for (int e = 0; e < count; e++)
        {
            for (int j = 0; j < Size; j++)
            {
                words[e] = Loose ? e * Size : words[e] | Array.IndexOf(levels, book.Levels[e * Size + j]) << (4 * j);
            }
        }

        // The entries' levels, a value's after another's: distances to eight entries at a time.
        var planes = new float[count * Size];
        for (int e = 0; e < count; e++)
        {
            for (int j = 0; j < Size; j++)
            {
                planes[j * count + e] = book.Levels[e * Size + j];
            }
        }

        // Entries as near are taken in their own order, so the table is one and the same everywhere.
        int[] near = new int[total * Many], patterns = new int[total * Many];
        Devices.HostParallel.For(total, 16, (first, last) => Nearest(planes, count, width, first, last, near));
        for (int k = 0; k < near.Length; k++)
        {
            (near[k], patterns[k]) = (words[near[k]], (int)book.Patterns[near[k]]);
        }

        (Entries, Patterns) = (WriterTable.Of(near), WriterTable.Of(patterns));
    }

    // The entries nearest to the middle of each cell from `first` on, nearest first.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Nearest(ReadOnlySpan<float> planes, int count, float width, int first, int last, Span<int> near)
    {
        float[] rented = ArrayPool<float>.Shared.Rent(count);
        try
        {
            var far = rented.AsSpan(0, count);
            Span<float> at = stackalloc float[MostValues], kept = stackalloc float[Most];
            for (int c = first; c < last; c++)
            {
                for (int j = Size - 1, k = c; j >= 0; j--)
                {
                    (at[j], k) = (Low + k % Cells * width, k / Cells);
                }

                Distances(planes, at[..Size], far);
                var which = near.Slice(c * Many, Many);
                int have = 0;
                for (int e = 0; e < count; e++)
                {
                    // Eight that are all further than the last one kept are passed over.
                    if (have == Many && e + 8 <= count && !Vector256.LessThanAny(Vector256.LoadUnsafe(ref far[e]), Vector256.Create(kept[have - 1])))
                    {
                        e += 7;
                        continue;
                    }

                    float d = far[e];
                    if (have == Many && !(d < kept[have - 1]))
                    {
                        continue;
                    }

                    int k = have < Many ? have++ : have - 1;
                    for (; k > 0 && d < kept[k - 1]; k--)
                    {
                        (kept[k], which[k]) = (kept[k - 1], which[k - 1]);
                    }

                    (kept[k], which[k]) = (d, e);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    public int Size { get; }

    // Cells for each value, and entries named by each cell.
    public int Cells { get; }

    public int Many { get; }

    public float Low { get; }

    public float High { get; }

    public float Gap { get; }

    public float CellsPerUnit { get; }

    // Whether levels are looked up by an entry's place in Levels, or by 3 or 4 bits of its word among 8 or 16 of them.
    public bool Loose { get; }

    public bool Half { get; }

    public WriterTable Levels { get; }

    // For each cell its entries, as words of levels (or places), and the patterns that store them.
    public WriterTable Entries { get; }

    public WriterTable Patterns { get; }

    private static int Power(int x, int by)
    {
        long power = 1;
        for (int i = 0; i < by && power <= int.MaxValue; i++)
        {
            power *= x;
        }

        return (int)Math.Min(power, int.MaxValue);
    }

    // Each entry's sum of (at - level) squared, in the order of the values.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Distances(ReadOnlySpan<float> planes, ReadOnlySpan<float> at, Span<float> far)
    {
        int count = far.Length, e = 0;
        ref float levels = ref MemoryMarshal.GetReference(planes), to = ref MemoryMarshal.GetReference(far);
        for (; e + 8 <= count; e += 8)
        {
            var sum = Vector256<float>.Zero;
            for (int j = 0; j < at.Length; j++)
            {
                var d = Vector256.Create(at[j]) - Vector256.LoadUnsafe(ref levels, (nuint)(j * count + e));
                sum += d * d;
            }

            sum.StoreUnsafe(ref to, (nuint)e);
        }

        for (; e < count; e++)
        {
            float sum = 0;
            for (int j = 0; j < at.Length; j++)
            {
                float d = at[j] - planes[j * count + e];
                sum += d * d;
            }

            far[e] = sum;
        }
    }
}

// Codes that give several values an entry of a table, with or without their signs apart.
internal sealed class EntryPlan : CodePlan
{
    // Values whose signs are stored together (or that have none), and the codes that give their levels: a table for each
    // variant, and the row of the code's pattern.
    public readonly record struct Scope(int From, int Count, SignForm Signs, int SignRow, WriterTable? SignPatterns, Unit[] Units);

    public readonly record struct Unit(int Row, EntryTable[] Tables);

    public required Scope[] Scopes { get; init; }

    public required int Variants { get; init; }

    public required int VariantRow { get; init; }

    public override CodeChoice<TReal, TWhole> In<TReal, TWhole>() => new EntryCodes<TReal, TWhole>(this) { Plan = this };

    public static EntryPlan Of(CodeScope[] scopes, int variants, int variantRow, PatternRows rows, CodeParts parts)
    {
        var made = new List<Scope>();
        int from = 0;
        foreach (var scope in scopes)
        {
            // The bit of a value in the finder's sign patterns is its place in the scope; here its place among the codes' values.
            int[] here = [.. scope.Units.SelectMany(u => u.Positions)];
            WriterTable? patterns = null;
            int row = -1;
            if (scope.Signs != SignForm.None)
            {
                (patterns, row) = (parts.SignsOf(scope.SignPatterns, Array.ConvertAll(here, i => Array.IndexOf(scope.Positions, i))), rows.Add(scope.SignBits));
            }

            made.Add(new(from, here.Length, scope.Signs, row, patterns, [.. scope.Units.Select(u => new Unit(rows.Add(u.Bits), Array.ConvertAll(u.Books, parts.TableOf)))]));
            from += here.Length;
        }

        EntryTable[] tables = [.. made.SelectMany(s => s.Units).SelectMany(u => u.Tables)];
        float high = tables.Max(t => t.High);
        return new EntryPlan
        {
            Size = from, Order = [.. scopes.SelectMany(s => s.Units).SelectMany(u => u.Positions)], Scopes = [.. made], Variants = variants, VariantRow = variantRow,
            High = high, Low = made.Any(s => s.Signs != SignForm.None) ? -high : tables.Min(t => t.Low), Gap = tables.Max(t => t.Gap), Share = 0.67f,
        };
    }

    public override int Likeness => HashCode.Combine(Size, Scopes.Length, RuntimeHelpers.GetHashCode(Scopes[0].Units[0].Tables[0]));

    public override bool IsLike(CodePlan other)
    {
        if (other is not EntryPlan entries || entries.Variants != Variants || entries.Scopes.Length != Scopes.Length)
        {
            return false;
        }

        for (int s = 0; s < Scopes.Length; s++)
        {
            Scope own = Scopes[s], its = entries.Scopes[s];
            if (own.Count != its.Count || own.Signs != its.Signs || own.SignPatterns != its.SignPatterns || own.Units.Length != its.Units.Length)
            {
                return false;
            }

            for (int u = 0; u < own.Units.Length; u++)
            {
                if (!own.Units[u].Tables.AsSpan().SequenceEqual(its.Units[u].Tables))
                {
                    return false;
                }
            }
        }

        return true;
    }
}

// The best of the few entries near the values at their weights, for each code. Where the signs must be even in number and
// are not, the value whose turning costs least is turned, with the entry chosen for that.
internal sealed class EntryCodes<TReal, TWhole>(EntryPlan plan) : CodeChoice<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    // A code's best entry at a scale, and its best with one value's sign turned: what each adds up to, what it loses, its
    // pattern, and which value is turned.
    private struct Entry
    {
        public LevelSums<TReal> Sums, Turned;
        public TReal Loss, TurnedLoss;
        public TWhole Pattern, TurnedPattern, TurnedValue;
    }

    [InlineArray(EntryTable.MostValues)]
    private struct Values
    {
        public TReal First;
    }

    // An entry's next level.
    private interface ILevels
    {
        static abstract TReal Next(ref TWhole entry, WriterTable levels, int j);
    }

    private readonly struct OfEight : ILevels
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TReal Next(ref TWhole entry, WriterTable levels, int j)
        {
            var level = TReal.AtEight(levels, entry);
            entry >>= 4;
            return level;
        }
    }

    private readonly struct OfSixteen : ILevels
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TReal Next(ref TWhole entry, WriterTable levels, int j)
        {
            var level = TReal.AtSixteen(levels, entry);
            entry >>= 4;
            return level;
        }
    }

    private readonly struct OfTable : ILevels
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static TReal Next(ref TWhole entry, WriterTable levels, int j) => TReal.At(levels, entry, j);
    }

    public override void Sums(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second, bool rough)
    {
        int among = rough ? EntryTable.Rough : EntryTable.Few;
        All(x, w, t0, TReal.Of(0), moved: false, among, out first);
        All(x, w, t1, TReal.Of(0), moved: false, among, out second);
    }

    public override void Sums(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, out LevelSums<TReal> sums) =>
        All(x, w, t, TReal.Of(0), moved: false, EntryTable.Few, out sums);

    public override void SumsAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second)
    {
        All(x, w, t0, at - low0 * t0, moved: true, EntryTable.Few, out first);
        All(x, w, t1, at - low1 * t1, moved: true, EntryTable.Few, out second);
    }

    public override void SumsAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, out LevelSums<TReal> sums) =>
        All(x, w, t, at - low * t, moved: true, EntryTable.Few, out sums);

    // The variant that loses least.
    private void All(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal move, bool moved, int among, out LevelSums<TReal> sums)
    {
        var loss = One(0, x, w, t, move, moved, among, out sums, default);
        for (int v = 1; v < plan.Variants; v++)
        {
            var its = One(v, x, w, t, move, moved, among, out var other, default);
            var less = its < loss;
            loss = TReal.Pick(less, its, loss);
            (sums.XQ, sums.QQ, sums.Q) = (TReal.Pick(less, other.XQ, sums.XQ), TReal.Pick(less, other.QQ, sums.QQ), TReal.Pick(less, other.Q, sums.Q));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Codes(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, Span<TWhole> codes, Span<TWhole> spare)
    {
        var move = at - low * t;
        var best = One(0, x, w, t, move, moved: true, EntryTable.Most, out _, codes);
        if (plan.Variants == 1)
        {
            return;
        }

        var which = TWhole.Of(0);
        for (int v = 1; v < plan.Variants; v++)
        {
            var loss = One(v, x, w, t, move, moved: true, EntryTable.Most, out _, spare);
            var less = loss < best;
            (best, which) = (TReal.Pick(less, loss, best), TWhole.Pick(less, TWhole.Of(v), which));
            foreach (ref readonly var scope in plan.Scopes.AsSpan())
            {
                if (scope.SignRow >= 0)
                {
                    codes[scope.SignRow] = TWhole.Pick(less, spare[scope.SignRow], codes[scope.SignRow]);
                }

                foreach (ref readonly var unit in scope.Units.AsSpan())
                {
                    codes[unit.Row] = TWhole.Pick(less, spare[unit.Row], codes[unit.Row]);
                }
            }
        }

        codes[plan.VariantRow] = which;
    }

    // All of the group for one variant: what its best codes add up to, and what they lose. With `codes`, their patterns too.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private TReal One(int variant, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal move, bool moved, int among, out LevelSums<TReal> sums, Span<TWhole> codes)
    {
        TReal zero = TReal.Of(0), xq = zero, qq = zero, q1 = zero, loss = zero;
        Entry best = default;
        bool stored = !codes.IsEmpty;
        foreach (ref readonly var scope in plan.Scopes.AsSpan())
        {
            var values = x.Slice(scope.From, scope.Count);
            var weights = w.IsEmpty ? w : w.Slice(scope.From, scope.Count);
            bool even = scope.Signs == SignForm.Even, signs = scope.Signs != SignForm.None;
            TWhole odd = TWhole.Never, turned = TWhole.Of(-1), turnedPattern = TWhole.Of(0), turnedUnit = TWhole.Of(-1);
            TReal least = TReal.Of(float.PositiveInfinity), moreXQ = zero, moreQQ = zero;
            if (even)
            {
                var signBits = TReal.Bits(values[0]);
                for (int i = 1; i < values.Length; i++)
                {
                    signBits ^= TReal.Bits(values[i]);
                }

                odd = TWhole.Below(signBits, TWhole.Of(0));
            }

            int at = 0;
            for (int k = 0; k < scope.Units.Length; k++)
            {
                var table = scope.Units[k].Tables[variant];
                var one = new Case
                {
                    Table = table, X = values.Slice(at, table.Size), W = weights.IsEmpty ? weights : weights.Slice(at, table.Size), T = t, Move = move, Moved = moved,
                    Signs = signs, Even = even, Among = Math.Min(among, table.Many), Stored = stored,
                };
                Best(one, ref best);
                (xq, qq, q1, loss) = (xq + best.Sums.XQ, qq + best.Sums.QQ, q1 + best.Sums.Q, loss + best.Loss);
                if (even)
                {
                    var more = best.TurnedLoss - best.Loss;
                    var less = more < least;
                    least = TReal.Pick(less, more, least);
                    (moreXQ, moreQQ) = (TReal.Pick(less, best.Turned.XQ - best.Sums.XQ, moreXQ), TReal.Pick(less, best.Turned.QQ - best.Sums.QQ, moreQQ));
                    if (stored)
                    {
                        turned = TWhole.Pick(less, best.TurnedValue + TWhole.Of(at), turned);
                        (turnedPattern, turnedUnit) = (TWhole.Pick(less, best.TurnedPattern, turnedPattern), TWhole.Pick(less, TWhole.Of(k), turnedUnit));
                    }
                }

                if (stored)
                {
                    codes[scope.Units[k].Row] = best.Pattern;
                }

                at += table.Size;
            }

            if (even)
            {
                (xq, qq, loss) = (xq + TReal.Pick(odd, moreXQ, zero), qq + TReal.Pick(odd, moreQQ, zero), loss + TReal.Pick(odd, least, zero));
            }

            if (stored && signs)
            {
                var turns = TWhole.Of(0);
                for (int i = 0; i < values.Length; i++)
                {
                    var minus = TReal.Bits(values[i]) >> 31;
                    minus = even ? minus ^ TWhole.Pick(odd & TWhole.Is(turned, TWhole.Of(i)), TWhole.Of(1), TWhole.Of(0)) : minus;
                    turns |= minus << i;
                }

                codes[scope.SignRow] = TWhole.At(scope.SignPatterns!, turns);
                for (int k = 0; k < scope.Units.Length && even; k++)
                {
                    ref var code = ref codes[scope.Units[k].Row];
                    code = TWhole.Pick(odd & TWhole.Is(turnedUnit, TWhole.Of(k)), turnedPattern, code);
                }
            }
        }

        (sums.XQ, sums.QQ, sums.Q) = (xq, qq, q1);
        return loss;
    }

    // One code at one scale: its values and weights, the scale and the offset in levels, whether they matter, how its values'
    // signs are stored, how many entries are tried, and whether their patterns are wanted.
    private readonly ref struct Case
    {
        public required EntryTable Table { get; init; }

        public required ReadOnlySpan<TReal> X { get; init; }

        public required ReadOnlySpan<TReal> W { get; init; }

        public required TReal T { get; init; }

        public required TReal Move { get; init; }

        public required bool Moved { get; init; }

        public required bool Signs { get; init; }

        public required bool Even { get; init; }

        public required int Among { get; init; }

        public required bool Stored { get; init; }
    }

    // By the loop made for the case. Codes are chosen once, sums many times: one loop does for all of the first.
    private static void Best(in Case one, ref Entry best)
    {
        if (one.Table.Loose)
        {
            Best<OfTable>(one, ref best);
        }
        else if (one.Table.Half)
        {
            Best<OfEight>(one, ref best);
        }
        else
        {
            Best<OfSixteen>(one, ref best);
        }
    }

    private static void Best<TLevels>(in Case one, ref Entry best)
        where TLevels : struct, ILevels
    {
        if (one.Stored)
        {
            Best<TLevels, Yes, Yes, Yes>(one, ref best);
        }
        else if (one.Moved)
        {
            Best<TLevels, Yes, Yes, No>(one, ref best);
        }
        else if (one.W.IsEmpty)
        {
            Best<TLevels, No, No, No>(one, ref best);
        }
        else
        {
            Best<TLevels, No, Yes, No>(one, ref best);
        }
    }

    private static void Best<TLevels, TMoved, TWeighted, TStored>(in Case one, ref Entry best)
        where TLevels : struct, ILevels
        where TMoved : struct, IFlag
        where TWeighted : struct, IFlag
        where TStored : struct, IFlag
    {
        if (one.Even)
        {
            Best<TLevels, TMoved, TWeighted, Yes, TStored>(one, ref best);
        }
        else
        {
            Best<TLevels, TMoved, TWeighted, No, TStored>(one, ref best);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Best<TLevels, TMoved, TWeighted, TEven, TStored>(in Case one, ref Entry best)
        where TLevels : struct, ILevels
        where TMoved : struct, IFlag
        where TWeighted : struct, IFlag
        where TEven : struct, IFlag
        where TStored : struct, IFlag
    {
        var table = one.Table;
        var x = one.X;
        var w = one.W;
        TReal t = one.T, move = one.Move;
        int size = table.Size, among = one.Among;
        bool signs = one.Signs;
        Unsafe.SkipInit(out Values given);
        Unsafe.SkipInit(out Values counts);
        ref TReal v = ref given.First, a = ref counts.First;                   // up to EntryTable.MostValues of them
        TReal zero = TReal.Of(0), first = TReal.Of(table.Low), perUnit = TReal.Of(table.CellsPerUnit), last = TReal.Of(table.Cells - 1f), t2 = TReal.Of(-2) * t, move2 = TReal.Of(-2) * move;
        TWhole cell = TWhole.Of(0), cells = TWhole.Of(table.Cells);
        for (int j = 0; j < size; j++)
        {
            var y = signs ? TReal.Abs(x[j]) : x[j];
            Unsafe.Add(ref v, j) = y;
            if (TWeighted.On)
            {
                Unsafe.Add(ref a, j) = w.IsEmpty ? TReal.Of(1) : w[j];
            }

            var place = TMoved.On ? y * t + move - first : y * t - first;
            cell = cell * cells + TReal.ToWhole(TReal.Min(TReal.Max(place * perUnit, zero), last));
        }

        cell *= TWhole.Of(table.Many);
        TReal far = TReal.Of(float.PositiveInfinity), e0 = far, e1 = far, b0 = zero, c0 = zero, s0 = zero, b1 = zero, c1 = zero;
        TWhole k0 = TWhole.Of(0), k1 = TWhole.Of(0), j1 = TWhole.Of(0);
        WriterTable entries = table.Entries, levels = table.Levels;
        for (int k = 0; k < among; k++)
        {
            var entry = TWhole.At(entries, cell, k);
            TReal b = zero, c = zero, s = zero, least = far;
            var at = TWhole.Of(0);
            for (int j = 0; j < size; j++)
            {
                TReal q = TLevels.Next(ref entry, levels, j), aq = TWeighted.On ? Unsafe.Add(ref a, j) * q : q, g = aq * Unsafe.Add(ref v, j);
                b += g;
                c += aq * q;
                if (TMoved.On)
                {
                    s += aq;
                }

                if (TEven.On)
                {
                    if (TStored.On)
                    {
                        at = TWhole.Pick(g < least, TWhole.Of(j), at);
                    }

                    least = TReal.Min(g, least);
                }
            }

            var loss = c + t2 * b;
            if (TMoved.On)
            {
                loss += move2 * s;
            }

            var better = loss < e0;
            (e0, b0, c0) = (TReal.Min(loss, e0), TReal.Pick(better, b, b0), TReal.Pick(better, c, c0));
            if (TMoved.On)
            {
                s0 = TReal.Pick(better, s, s0);
            }

            if (TStored.On)
            {
                k0 = TWhole.Pick(better, TWhole.Of(k), k0);
            }

            if (TEven.On)
            {
                b += TReal.Of(-2) * least;
                loss = c + t2 * b;
                better = loss < e1;
                (e1, b1, c1) = (TReal.Min(loss, e1), TReal.Pick(better, b, b1), TReal.Pick(better, c, c1));
                if (TStored.On)
                {
                    (k1, j1) = (TWhole.Pick(better, TWhole.Of(k), k1), TWhole.Pick(better, at, j1));
                }
            }
        }

        (best.Sums.XQ, best.Sums.QQ, best.Sums.Q, best.Loss) = (b0, c0, s0, e0);
        (best.Turned.XQ, best.Turned.QQ, best.TurnedLoss) = (b1, c1, e1);
        if (TStored.On)
        {
            (best.Pattern, best.TurnedPattern, best.TurnedValue) = (TWhole.At(table.Patterns, cell + k0), TWhole.At(table.Patterns, cell + k1), j1);
        }
    }
}
