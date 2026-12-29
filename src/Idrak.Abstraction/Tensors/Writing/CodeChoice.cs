// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction;

// The rows of patterns a writer fills, one for each code of a block, and the bits of the block each row's go to.
internal sealed class PatternRows
{
    public int Count { get; private set; }

    public List<(int Row, int[] Bits)> Stored { get; } = [];

    public int Add(int[] bits)
    {
        Stored.Add((Count, bits));
        return Count++;
    }

    // Rows whose bits are named later, or that only hold a step's work.
    public int Free(int count)
    {
        Count += count;
        return Count - count;
    }
}

// What a type's groups share: sets of levels, tables of entries and what is measured of them, made once each.
internal sealed class CodeParts
{
    // By the book, which the finder makes once for codes that are the same; then by what it holds.
    private readonly Dictionary<CodeBook, LevelSet> _setOf = [];
    private readonly Dictionary<int, List<LevelSet>> _sets = [];
    private readonly Dictionary<CodeBook, EntryTable> _tableOf = new(BookComparer.Levels);
    private readonly Dictionary<int[], List<(int[] Places, WriterTable Table)>> _signs = [];
    private readonly Dictionary<int, List<CodePlan>> _plans = [];

    public LevelSet SetOf(float[] levels, uint[] patterns, uint? nan = null, uint? up = null, uint? down = null)
    {
        var alike = CollectionsMarshal.GetValueRefOrAddDefault(_sets, BookComparer.HashOf(levels), out _) ??= [];
        foreach (var set in alike)
        {
            if (set.SameAs(levels, patterns) && (nan is null || set.NaN == (int)nan) && (up is null || set.Up == (int)up) && (down is null || set.Down == (int)down))
            {
                return set;
            }
        }

        var made = new LevelSet(levels, patterns, nan, up, down);
        alike.Add(made);
        return made;
    }

    public LevelSet SetOf(CodeBook book)
    {
        ref var set = ref CollectionsMarshal.GetValueRefOrAddDefault(_setOf, book, out _);
        return set ??= SetOf(book.Levels, book.Patterns, book.NaN, book.Up, book.Down);
    }

    public EntryTable TableOf(CodeBook book)
    {
        ref var table = ref CollectionsMarshal.GetValueRefOrAddDefault(_tableOf, book, out _);
        return table ??= new EntryTable(book);
    }

    /// <summary>
    /// The patterns that store signs, by the values that are turned in the order of a scope's codes: `places` says where each
    /// lies in the scope, `stored` is by the bits of those. One table for all scopes that store them the same way.
    /// </summary>
    public WriterTable SignsOf(int[] stored, int[] places)
    {
        var alike = CollectionsMarshal.GetValueRefOrAddDefault(_signs, stored, out _) ??= [];
        foreach (var (its, table) in alike)
        {
            if (its.AsSpan().SequenceEqual(places))
            {
                return table;
            }
        }

        var turned = new int[stored.Length];
        for (int m = 0; m < turned.Length; m++)
        {
            int bits = 0;
            for (int j = 0; j < places.Length; j++)
            {
                bits |= (m >> j & 1) << places[j];
            }

            turned[m] = stored[bits];
        }

        var made = WriterTable.Of(turned);
        alike.Add((places, made));
        return made;
    }

    /// <summary>A plan whose codes are chosen as <paramref name="plan"/>'s are, or itself where it is the first such.</summary>
    public CodePlan Alike(CodePlan plan)
    {
        var alike = CollectionsMarshal.GetValueRefOrAddDefault(_plans, plan.Likeness, out _) ??= [];
        foreach (var other in alike)
        {
            if (other.Size == plan.Size && other.IsLike(plan))
            {
                return other;
            }
        }

        alike.Add(plan);
        return plan;
    }
}

// Books by their levels and the patterns that store them; or, with All, by all they hold.
internal sealed class BookComparer : IEqualityComparer<CodeBook>
{
    public static readonly BookComparer Levels = new(), All = new();

    public bool Equals(CodeBook? x, CodeBook? y) => ReferenceEquals(x, y) || x is not null && y is not null && x.Size == y.Size
        && (this == Levels || (x.NaN, x.Up, x.Down) == (y.NaN, y.Up, y.Down)) && x.Levels.AsSpan().SequenceEqual(y.Levels) && x.Patterns.AsSpan().SequenceEqual(y.Patterns);

    public int GetHashCode(CodeBook book) => HashOf(book.Levels);

    /// <summary>A hash of some of the levels: all of a few.</summary>
    public static int HashOf(ReadOnlySpan<float> levels)
    {
        uint hash = (uint)levels.Length;
        for (int k = 0; k < levels.Length; k += 1 + levels.Length / 64)
        {
            hash = (BitOperations.RotateLeft(hash, 5) ^ BitConverter.SingleToUInt32Bits(levels[k] + 0f)) * 0x9E3779B1;
        }

        return (int)hash;
    }
}

// How a group's codes are chosen for a scale, worked out once for a type: all that the search for scales needs to know of
// them. The choosing itself, in one writer's arithmetic, is a CodeChoice.
internal abstract class CodePlan
{
    // From so many levels on what is left of the values must be summed itself (LevelRests).
    private const int FineLevels = 512;

    // Longer groups are measured with the same normal values again and again.
    private const int MostSample = 4096;

    // The sample made last: a type's groups, and most types, ask for the same one.
    private static float[] _sample = [];

    public required int Size { get; init; }

    // The block's values as the loops take them, a row each.
    public required int[] Order { get; init; }

    public float Low { get; protected set; }

    public float High { get; protected set; }

    // A usual gap between neighbouring levels.
    public float Gap { get; protected set; }

    public float Top => Math.Max(-Low, High);

    // Turned about zero the levels are others, by more than the one at the end that has no partner.
    public bool Uneven { get; protected set; }

    public bool Fine { get; protected set; }

    // How many of the scales a search asks for are worth trying: fewer where choosing codes is dear.
    public float Share { get; protected set; } = 1;

    // The scale that loses least on values of a normal distribution of deviation 1, and whether that scale puts a usual
    // block's largest value past the last level: with so few levels the first guess goes by the mean magnitude.
    public float Normal { get; private set; }

    public bool FewLevels { get; private set; }

    // What a plan with the general step knows, for one with another: the levels are the same.
    protected void TakeFrom(CodePlan plan) => (Low, High, Gap, Uneven, Fine, Share, Normal, FewLevels) =
        (plan.Low, plan.High, plan.Gap, plan.Uneven, plan.Fine, plan.Share, plan.Normal, plan.FewLevels);

    protected static bool AreFine(int levels) => levels >= FineLevels;

    public abstract CodeChoice<TReal, TWhole> In<TReal, TWhole>()
        where TReal : struct, IWriterReal<TReal, TWhole>
        where TWhole : struct, IWriterWhole<TReal, TWhole>;

    // A group's codes as the finder gives them: a level a value, or entries of several with or without signs apart.
    public static CodePlan Of(CodeGroup group, PatternRows rows, CodeParts parts)
    {
        int variantRow = group.Variants > 1 ? rows.Add(group.VariantBits) : -1;
        CodePlan plan = IsPlain(group) ? PlainPlan.Of(group.Positions, group.Scopes, group.Variants, variantRow, rows, parts) : EntryPlan.Of(group.Scopes, group.Variants, variantRow, rows, parts);
        if (parts.Alike(plan) is var other && other != plan)
        {
            plan.TakeFrom(other);
        }
        else
        {
            plan.Measure();
        }

        return plan;
    }

    // Whether another plan of as many values chooses codes by the same levels: what is measured of one holds for the other.
    // `Likeness` is the same for all of those.
    public virtual bool IsLike(CodePlan other) => false;

    public virtual int Likeness => Size;

    // Whether each value of the group has a level of its own.
    public static bool IsPlain(CodeGroup group) => group.Scopes.All(c => c.Signs == SignForm.None && c.Units.All(u => u.Positions.Length == 1 || u.FreeLevels() is not null));

    // `count` numbers a field multiplies, as levels of what they multiply.
    public static CodePlan OfMultipliers(LevelSet multipliers, int count)
    {
        int[] positions = [.. Enumerable.Range(0, count)];
        var book = new CodeBook { Size = 1, Count = multipliers.Count, Levels = multipliers.Values, Patterns = [.. Enumerable.Range(0, multipliers.Count).Select(k => (uint)k)] };
        var scope = new CodeScope { Positions = positions, Units = [.. positions.Select(i => new CodeUnit { Positions = [i], Bits = [], Books = [book] })] };
        var plan = PlainPlan.Of(positions, [scope], 1, -1, new PatternRows(), new CodeParts());
        plan.Measure();
        return plan;
    }

    // Measured with the group's own codes on a fixed normal sample, in arithmetic that gives every machine the same.
    protected void Measure()
    {
        const int Lanes = LaneReal<PortableLanes>.Count;
        int times = Math.Max(1, 512 / (Lanes * Size));
        float[] sample = NormalSample(Math.Min(times * Lanes * Size, MostSample));
        var x = new LaneReal<PortableLanes>[times * Size];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = new(Vector256.Create(sample, i * Lanes % sample.Length));
        }

        var choice = In<LaneReal<PortableLanes>, LaneWhole<PortableLanes>>();
        double best = -1;
        Normal = 1 / Top;
        for (double s = 0.1 / Top; s < 8 / Math.Min(1, Top); s *= 1.04)
        {
            var t = LaneReal<PortableLanes>.Of((float)(1 / s));
            double b = 0, c = 0;
            for (int k = 0; k < times; k++)
            {
                choice.Sums(x.AsSpan(k * Size, Size), default, t, out var sums);
                for (int lane = 0; lane < Lanes; lane++)
                {
                    b += sums.XQ.Vector[lane];
                    c += sums.QQ.Vector[lane];
                }
            }

            double explained = c > 0 ? s * (2 * b - s * c) : 0;
            if (explained > best)
            {
                (best, Normal) = (explained, (float)s);
            }
        }

        double reach = 0;
        for (int k = 0; k < times * Lanes; k++)
        {
            float most = 0;
            for (int i = 0; i < Size; i++)
            {
                most = Math.Max(most, Math.Abs(sample[((k / Lanes * Size + i) * Lanes + k % Lanes) % sample.Length]));
            }

            reach += most;
        }

        FewLevels = reach / (Lanes * times) / Normal > Top;
    }

    // The deviations of a normal distribution, evenly by chance, in a fixed mixed order.
    private static float[] NormalSample(int count)
    {
        float[] last = Volatile.Read(ref _sample);
        if (last.Length == count)
        {
            return last;
        }

        var x = new float[count];
        double at = -3;
        for (int i = 0; i < count; i++)
        {
            x[i] = Deviation((i + 0.5) / count, ref at);
        }

        uint seed = 12345;
        for (int i = count - 1; i > 0; i--)
        {
            seed = seed * 1664525 + 1013904223;
            int j = (int)(seed % (uint)(i + 1));
            (x[i], x[j]) = (x[j], x[i]);
        }

        Volatile.Write(ref _sample, x);
        return x;

        // What a part `chance` of all values lies below: `at`, near it, brought nearer by the slope there; by halving where the
        // float is not told that way.
        static float Deviation(double chance, ref double at)
        {
            for (int k = 0; k < 8; k++)
            {
                double by = (chance - Below(at)) * 2.5066282746310002 * ExactMath.Exp(at * at / 2);
                at += by;
                if (Math.Abs(by) < 1e-9)
                {
                    break;
                }
            }

            double low = at - 1e-11, high = at + 1e-11;
            if (Math.Abs(at) < 8 && (float)low == (float)high && Below(low) < chance && Below(high) >= chance)
            {
                return (float)low;
            }

            (low, high) = (-8, 8);
            for (int k = 0; k < 60; k++)
            {
                double middle = (low + high) / 2;
                (low, high) = Below(middle) < chance ? (middle, high) : (low, middle);
            }

            at = low;
            return (float)low;
        }

        // The chance of a normal value below x: a rational fit of the error function, good to about a ten millionth.
        static double Below(double x)
        {
            double z = Math.Abs(x) / Math.Sqrt(2), u = 1 / (1 + 0.5 * z), fit = 0;
            foreach (double a in (ReadOnlySpan<double>)[0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806, 0.09678418, 0.37409196, 1.00002368])
            {
                fit = a + u * fit;
            }

            double above = u * ExactMath.Exp(-z * z - 1.26551223 + u * fit);
            return x >= 0 ? 1 - above / 2 : above / 2;
        }
    }
}

// Choosing a group's codes at a given scale, in one writer's arithmetic: x the group's values in the plan's order, w how much
// each counts (empty: all the same), t one over the scale.
internal abstract class CodeChoice<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    public required CodePlan Plan { get; init; }

    // What the best codes add up to at two scales. `rough`: scales are still compared from afar, and a choice near the best
    // will do.
    public abstract void Sums(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelSums<TReal> first, out LevelSums<TReal> second, bool rough);

    // At one scale. Two take no longer than one where levels are rounded to: the default asks for both.
    public virtual void Sums(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, out LevelSums<TReal> sums) => Sums(x, w, t, t, out sums, out _, rough: false);

    // What they leave at two scales, for fine levels.
    public virtual void Rests(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal t1, out LevelRests<TReal> first, out LevelRests<TReal> second) =>
        throw new NotSupportedException("Only fine levels are summed by what they leave.");

    // The same as Sums for levels that lie at (x - low) t + at, with Σ w q.
    public abstract void SumsAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t0, TReal low0, TReal t1, TReal low1, TReal at, out LevelSums<TReal> first, out LevelSums<TReal> second);

    public virtual void SumsAt(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, out LevelSums<TReal> sums) => SumsAt(x, w, t, low, t, low, at, out sums, out _);

    // The patterns stored for (x - low) t + at, into the group's rows of `codes`; `spare`, as long, is this step's to use.
    public abstract void Codes(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, TReal at, Span<TWhole> codes, Span<TWhole> spare);

    // The patterns of the values themselves, for a type with no scale.
    public virtual void Codes(ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, Span<TWhole> codes, Span<TWhole> spare) =>
        Codes(x, w, TReal.Of(1), TReal.Of(0), TReal.Of(0), codes, spare);

    // What codes lose at a scale, less what does not depend on them: Σ w q² - 2 Σ w y q, y = (x - low) t + at.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    protected static TReal Loss(in LevelSums<TReal> s, TReal t, TReal low, TReal at) => s.QQ - TReal.Of(2) * (t * s.XQ + (at - t * low) * s.Q);
}
