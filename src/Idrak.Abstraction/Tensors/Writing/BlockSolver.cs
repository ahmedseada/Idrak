// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

// The numbers being worked with for as many blocks as the arithmetic has lanes: spans over one piece of memory, or over a
// program's numbers.
internal readonly ref struct BlockWork<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    // How many numbers of a group's own there are: what the groups' spans below take, and its facts.
    private const int GroupNumbers = 8;

    private const int FactNumbers = 7;

    public BlockWork(BlockPlan plan, Span<TReal> reals, Span<GroupFacts<TReal>> facts, Span<TWhole> wholes, bool weighted)
    {
        int n = plan.Values, groups = plan.Groups.Length;
        X = Next(ref reals, n);
        W = weighted ? Next(ref reals, n) : default;
        Facts = facts[..groups];
        Scale = Next(ref reals, groups);
        Offset = Next(ref reals, groups);
        Step = Next(ref reals, groups);
        Multiplier = Next(ref reals, groups);
        Bend = Next(ref reals, groups);
        Free = Next(ref reals, groups);
        BestMultiplier = Next(ref reals, groups);
        BestStep = Next(ref reals, groups);
        Codes = wholes[..plan.Rows];
        Spare = wholes.Slice(plan.Rows, plan.Rows);

        static Span<TReal> Next(scoped ref Span<TReal> left, int count)
        {
            var taken = left[..count];
            left = left[count..];
            return taken;
        }
    }

    // How many real numbers, facts among them, and whole ones a plan needs.
    public static int Reals(BlockPlan plan, bool weighted) => (weighted ? 2 : 1) * plan.Values + GroupNumbers * plan.Groups.Length;

    public static int FactReals(BlockPlan plan) => FactNumbers * plan.Groups.Length;

    public static int Wholes(BlockPlan plan) => 2 * plan.Rows;

    // The values in the groups' order, and how much each counts (empty: all the same).
    public readonly Span<TReal> X, W;

    // Of each group: what its values add up to; the scale and the offset it would have by itself (its final ones in the end);
    // the numbers stored for it; how much its loss bends with its scale; its own scale kept; the best numbers so far.
    public readonly Span<GroupFacts<TReal>> Facts;

    public readonly Span<TReal> Scale, Offset, Step, Multiplier, Bend, Free, BestMultiplier, BestStep;

    // The patterns found, by row, and as many for a step to work in.
    public readonly Span<TWhole> Codes, Spare;

    public ReadOnlySpan<TReal> Of(in GroupPlan group) => X.Slice(group.First, group.Count);

    public ReadOnlySpan<TReal> WeightsOf(in GroupPlan group) => W.IsEmpty ? default : W.Slice(group.First, group.Count);
}

// The steps from a block's values to the patterns stored for it: each group's own best scale (and offset), then the numbers
// the block stores, rounded, then the codes for them. Written once, for the CPU's lanes and for a device's program.
internal sealed partial class BlockSolver<TReal, TWhole>
    where TReal : struct, IWriterReal<TReal, TWhole>
    where TWhole : struct, IWriterWhole<TReal, TWhole>
{
    // Scales past the last level are tried this far, and offsets' neighbours where they lie coarser than this part of a scale.
    private const float OffsetPart = 1f / 16;

    private readonly BlockPlan _plan;
    private readonly CodeChoice<TReal, TWhole>[] _choices;
    private readonly Rounding<TReal, TWhole> _scale, _offset;
    private readonly Rounding<TReal, TWhole>[] _multipliers, _steps;
    private readonly CodeChoice<TReal, TWhole>? _multiplierLevels, _stepLevels;

    public BlockSolver(BlockPlan plan)
    {
        _plan = plan;
        _choices = Array.ConvertAll(plan.Groups, g => g.Codes.In<TReal, TWhole>());
        var made = new Dictionary<NumberField, Rounding<TReal, TWhole>>();
        (_scale, _offset) = (Of(plan.Scale), Of(plan.Offset));
        (_multipliers, _steps) = (Array.ConvertAll(plan.Groups, g => Of(g.Scale)), Array.ConvertAll(plan.Groups, g => Of(g.Offset)));
        (_multiplierLevels, _stepLevels) = (plan.Multipliers?.In<TReal, TWhole>(), plan.Steps?.In<TReal, TWhole>());

        Rounding<TReal, TWhole> Of(NumberField field) => made.TryGetValue(field, out var rounding) ? rounding : made[field] = new(field);
    }

    private static TReal Zero => TReal.Of(0);

    private static TReal One => TReal.Of(1);

    // a / b, or 0 where b is 0.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TReal Over(TReal a, TReal b) => TReal.Pick(TReal.IsZero(b), Zero, a / b);

    /// <summary>The patterns for the blocks in <paramref name="work"/>, into its codes. Its values are changed.</summary>
    public void Solve(in BlockWork<TReal, TWhole> work, in WriterSearch search)
    {
        var plan = _plan;
        var unit = new BlockUnit<TReal>(One, One);
        if (plan.IsScaled || plan.Groups[0].Codes is not PlainPlan)
        {
            Clean(work, out unit);
        }

        if (!plan.IsScaled)
        {
            for (int g = 0; g < _choices.Length; g++)
            {
                ref readonly var group = ref plan.Groups[g];
                _choices[g].Codes(work.Of(group), work.WeightsOf(group), work.Codes, work.Spare);
            }

            return;
        }

        Propose(work, search);
        if (plan.IsAlone && plan.IsMoved)
        {
            RoundOffset(work, unit, search);
        }
        else if (plan.IsAlone)
        {
            RoundScale(0, plan.HasScale ? _scale : _multipliers[0], plan.HasScale ? plan.ScaleRow : plan.Groups[0].ScaleRow, work, unit);
        }
        else if (!plan.HasScale && !plan.IsMoved)
        {
            for (int g = 0; g < _choices.Length; g++)
            {
                RoundScale(g, _multipliers[g], plan.Groups[g].ScaleRow, work, unit);
            }
        }
        else
        {
            RoundShared(work, unit, search);
        }

        for (int g = 0; g < _choices.Length; g++)
        {
            ref readonly var group = ref plan.Groups[g];
            _choices[g].Codes(work.Of(group), work.WeightsOf(group), Over(One, work.Scale[g]), work.Offset[g], Zero, work.Codes, work.Spare);
        }
    }

    // A value that is no number counts nothing and lies where it widens nothing (an infinity: at the largest of its sign). The
    // block is brought near 1 by a power of two, `unit`, so nothing overflows or vanishes; the weights likewise. With no scale
    // only the values that are no numbers are changed.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Clean(in BlockWork<TReal, TWhole> work, out BlockUnit<TReal> unit)
    {
        Span<TReal> x = work.X, w = work.W;
        TReal infinity = TReal.Of(float.PositiveInfinity), least = infinity, most = TReal.Of(float.NegativeInfinity), none = Zero;
        for (int i = 0; i < x.Length; i++)
        {
            var v = x[i];
            least = TReal.Min(v, least);
            most = TReal.Max(v, most);
            none += v - v;
        }

        most = TReal.Max(Zero - least, most);
        if (TWhole.Any(~TReal.IsZero(none)))
        {
            Replace(x, w, infinity, ref most);
        }

        unit = new(One, One);
        if (_plan.IsScaled && TWhole.Any(~((most > TReal.Of(1e-6f)) & (most < TReal.Of(1e6f)))))
        {
            unit = UnitOf(most);
            for (int i = 0; i < x.Length; i++)
            {
                x[i] *= unit.By;
            }
        }

        if (w.IsEmpty)
        {
            return;
        }

        most = Zero;
        for (int i = 0; i < w.Length; i++)
        {
            most = TReal.Max(w[i], most);
        }

        // Nothing counts nothing at all: codes are still chosen by it. Weights that say nothing are as if there were none.
        var some = (most > Zero) & (most < infinity);
        var by = UnitOf(TReal.Pick(some, most, One)).By;
        for (int i = 0; i < w.Length; i++)
        {
            w[i] = TReal.Pick(some, TReal.Max(w[i] * by, TReal.Of(1e-6f)), One);
        }

        static BlockUnit<TReal> UnitOf(TReal most)
        {
            // The power of two below `most`, held where its inverse is one too.
            TWhole power = TReal.Bits(most) & TWhole.Of(0x7F800000), highest = TWhole.Of(253 << 23), lowest = TWhole.Of(1 << 23);
            power = TWhole.Pick(TWhole.Below(highest, power), highest, power);
            power = TWhole.Pick(TWhole.Below(power, lowest), lowest, power);
            return new(TWhole.AsReal(power), TWhole.AsReal(TWhole.Of(254 << 23) - power));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Replace(Span<TReal> x, Span<TReal> w, TReal infinity, ref TReal most)
    {
        most = Zero;
        var stand = Zero;
        for (int i = x.Length - 1; i >= 0; i--)
        {
            var size = TReal.Abs(x[i]);
            var ok = size < infinity;
            most = TReal.Max(most, TReal.Pick(ok, size, Zero));
            stand = TReal.Pick(ok, x[i], stand);
        }

        // Where an offset may lift the values, 0 could lie far from all of them: another value of the block stands in.
        stand = _plan.IsMoved ? stand : Zero;
        most = _plan.IsScaled ? most : TReal.Of(float.MaxValue);
        for (int i = 0; i < x.Length; i++)
        {
            var v = x[i];
            var ok = TReal.Abs(v) < infinity;
            var end = TReal.Pick(v < Zero, most * TReal.Of(-1), most);
            x[i] = TReal.Pick(ok, v, TReal.Pick(TReal.Abs(v) > TReal.Of(float.MaxValue), end, stand));
            if (!w.IsEmpty)
            {
                w[i] = TReal.Pick(ok, w[i], Zero);
            }
        }
    }

    // Each group's own best scale, with its offset where there are offsets.
    private void Propose(in BlockWork<TReal, TWhole> work, in WriterSearch search)
    {
        var plan = _plan;
        bool guess = search.IsGuess && plan.IsAlone && !plan.IsMoved;         // needs the largest value only
        for (int g = 0; g < _choices.Length; g++)
        {
            ref readonly var group = ref plan.Groups[g];
            if (guess && !group.Codes.FewLevels)
            {
                GroupLoops<TReal, TWhole>.Extremes(work.Of(group), out work.Facts[g]);
            }
            else
            {
                GroupLoops<TReal, TWhole>.Facts(work.Of(group), work.WeightsOf(group), out work.Facts[g]);
            }
        }

        var sign = Zero;
        if (plan.OnlyBlockSign)
        {
            var most = Zero;
            for (int g = 0; g < _choices.Length; g++)
            {
                var extreme = work.Facts[g].Extreme;
                most = TReal.Pick(TReal.Abs(extreme) > TReal.Abs(most), extreme, most);
            }

            var codes = plan.Groups[0].Codes;
            float down = -codes.Low >= codes.High ? 1 : -1;
            sign = TReal.Pick(most < Zero, TReal.Of(down), TReal.Of(-down));
        }

        bool noCurve = plan.IsAlone || !plan.HasScale && !plan.IsMoved;
        for (int g = 0; g < _choices.Length; g++)
        {
            ref readonly var group = ref plan.Groups[g];
            if (plan.IsMoved)
            {
                var tied = plan.Tie != OffsetTie.Group ? null : plan.HasOffset ? _offset : _steps[g];
                ScaleAndOffset(_choices[g], work.Of(group), work.WeightsOf(group), search, tied, work.Facts[g], out work.Scale[g], out work.Offset[g], out var sums);
                work.Bend[g] = sums.QQ;
            }
            else
            {
                work.Offset[g] = Zero;
                ScaleOf(_choices[g], work.Of(group), work.WeightsOf(group), plan.Negative, sign, search, work.Facts[g], out work.Scale[g], out work.Bend[g], noCurve);
            }
        }
    }

    // The best so far of the scales tried for values stored as levels with no offset.
    private ref struct ScaleSearch
    {
        private readonly CodeChoice<TReal, TWhole> _choice;
        private readonly ReadOnlySpan<TReal> _x, _w;
        private readonly bool _fine, _both;

        public ScaleSearch(CodeChoice<TReal, TWhole> choice, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, bool both, TReal sign, TReal place)
        {
            _choice = choice;
            _x = x;
            _w = w;
            _fine = choice.Plan.Fine;
            _both = both;
            Sign = sign;
            Place = place;
            Way = One;
            Explained = _fine ? TReal.Of(float.NegativeInfinity) : Zero;
            Scale = Zero;
            Curve = Zero;
        }

        // The sign a scale must have where it may not be either.
        public readonly TReal Sign;

        // How much of the values the best explains (or what it leaves, less than 0), its scale, Σ w q² there, where among the
        // scales it was tried, and with which sign.
        public TReal Explained, Scale, Curve, Place, Way;

        // One over two scales, tried at places p0 and p1; `way` 0 or 1 for the sign tried, or -1 where that is settled.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Pair(TReal t0, TReal t1, TReal p0, TReal p1, int way, bool rough)
        {
            if (_fine)
            {
                _choice.Rests(_x, _w, t0, t1, out var left0, out var left1);
                Leave(left0, t0, p0, way);
                Leave(left1, t1, p1, way);
                return;
            }

            _choice.Sums(_x, _w, t0, t1, out var first, out var second, rough);
            Take(first, p0, way);
            Take(second, p1, way);
        }

        // The codes chosen again at the scale fitted to them.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Again()
        {
            var t = Over(One, Scale);
            if (_fine)
            {
                _choice.Rests(_x, _w, t, t, out var left, out _);
                Leave(left, t, Place, -1);
                return;
            }

            _choice.Sums(_x, _w, t, out var sums);
            Take(sums, Place, -1);
        }

        // The codes' own best scale is b / c and explains b b / c.
        private void Take(in LevelSums<TReal> sums, TReal place, int way)
        {
            var scale = sums.XQ / sums.QQ;
            Better(sums.XQ * scale, scale, sums.QQ, sums.XQ, place, way);
        }

        // The same from what is left: the best scale for the codes is (1 + g / c) / t, and leaves (e - g g / c) / t t.
        private void Leave(in LevelRests<TReal> left, TReal t, TReal place, int way)
        {
            var more = left.DQ / left.QQ;
            var scale = (One + more) / t;
            Better((left.DQ * more - left.DD) / (t * t), scale, left.QQ, scale, place, way);
        }

        private void Better(TReal explained, TReal scale, TReal curve, TReal direction, TReal place, int way)
        {
            var better = explained > Explained;
            better = _both ? better : better & (direction * Sign > Zero);
            Explained = TReal.Pick(better, explained, Explained);
            Scale = TReal.Pick(better, scale, Scale);
            Curve = TReal.Pick(better, curve, Curve);
            Place = TReal.Pick(better, place, Place);
            Way = way < 0 ? Way : TReal.Pick(better, TReal.Of(way == 0 ? 1 : -1), Way);
        }
    }

    // Proposes and fits a scale for values stored as levels. The scales tried run from one that leaves the largest value inside
    // the levels to one that cuts it as far as a normal distribution of these values would want; then finer ones around the
    // best; then the codes again at the fitted scale. `turn`: the scale's sign where the block has decided it (0: each group by
    // its largest value; `both`: the search may turn it). `curve`: Σ w q² there, left out where `noCurve`.
    private static void ScaleOf(CodeChoice<TReal, TWhole> choice, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, bool both, TReal turn, in WriterSearch search,
        in GroupFacts<TReal> facts, out TReal scale, out TReal curve, bool noCurve)
    {
        var levels = choice.Plan;
        TReal one = One, minusOne = TReal.Of(-1), extreme = facts.Extreme, size = TReal.Abs(extreme);
        bool longDown = -levels.Low >= levels.High;

        // The sign that puts the largest value on the longer side, and the level it may then reach.
        var sign = both ? TReal.Pick(extreme < Zero, longDown ? one : minusOne, longDown ? minusOne : one) : TReal.Pick(TReal.IsZero(turn), one, turn);
        var top = TReal.Max(TReal.Pick(extreme * sign < Zero, TReal.Of(-levels.Low), TReal.Of(levels.High)), TReal.Of(0.25f * levels.Top));
        var per = Over(sign, size);
        if (search.IsGuess && !levels.FewLevels)
        {
            var t = per * top;
            scale = Over(one, t);
            curve = Zero;
            if (!noCurve)
            {
                choice.Sums(x, w, t, out var sums);
                curve = sums.QQ;
            }

            return;
        }

        int n = levels.Size;
        var from = top * TReal.Of(1 / MathF.Sqrt(1 + 2.25f / MathF.Sqrt(n)));
        var normal = Over(size, Over(facts.Size, facts.W) * TReal.Of(1.2533f * levels.Normal));
        var to = TReal.Min(TReal.Max(top + TReal.Of(0.9f * levels.Gap), normal * TReal.Of(1.3f)), top + TReal.Of(levels.Gap * (0.6f + n * levels.Gap / (6 * levels.Top))));
        var tried = new ScaleSearch(choice, x, w, both, sign, top);
        if (search.IsGuess)
        {
            // Few levels: the largest value at the last one, and the scale a normal distribution would want; the better of the
            // two, fitted.
            var place = TReal.Min(TReal.Max(top, normal), to);
            tried.Pair(per * top, per * place, top, place, -1, rough: true);
            (scale, curve) = (tried.Scale, tried.Curve);
            return;
        }

        int scales = Even(search.Scales * levels.Share), finer = Even(search.Finer * levels.Share);
        var step = (to - from) * TReal.Of(1f / (scales - 1));
        bool turned = both && (levels.Uneven || Math.Min(-levels.Low, levels.High) < 0.6f * levels.Top);
        for (int way = 0; way < (turned ? 2 : 1); way++)
        {
            var by = way == 0 ? per : Zero - per;
            for (int j = 0; j < scales; j += 2)
            {
                TReal p0 = from + step * TReal.Of(j), p1 = from + step * TReal.Of(j + 1);
                tried.Pair(by * p0, by * p1, p0, p1, way, search.Finer > 0);
            }
        }

        if (finer > 0)
        {
            TReal middle = tried.Place, by = per * tried.Way;
            for (int j = 0; j < finer; j += 2)
            {
                TReal p0 = middle + step * TReal.Of(2f * (j + 1) / (finer + 1) - 1), p1 = middle + step * TReal.Of(2f * (j + 2) / (finer + 1) - 1);
                tried.Pair(by * p0, by * p1, p0, p1, -1, rough: false);
            }
        }

        for (int j = 0; j < search.Again; j++)
        {
            tried.Again();
        }

        (scale, curve) = (tried.Scale, tried.Curve);

        static int Even(float count) => ((int)MathF.Round(count) + 1) & ~1;
    }

    // The best so far of the scales and offsets tried together.
    private ref struct PairSearch
    {
        public TReal Explained, Scale, Offset;

        public LevelSums<TReal> Sums;

        // The codes' own best pair, from the two equations in Σ w x and Σ w x q.
        public void Take(in LevelSums<TReal> sums, in GroupFacts<TReal> facts)
        {
            TReal b = sums.XQ, c = sums.QQ, d = sums.Q, det = facts.W * c - d * d;
            TReal scale = (facts.W * b - facts.X * d) / det, offset = (c * facts.X - d * b) / det, explained = scale * b + offset * facts.X;
            Better((explained > Explained) & (det > TReal.Of(1e-6f) * facts.W * c) & (scale > Zero), explained, scale, offset, sums);
        }

        // An offset that is a number of steps of the scale: only the steps there are, and one number to fit. The levels lie at
        // (q + z) scale.
        public void Step(CodeChoice<TReal, TWhole> choice, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, TReal t, TReal low, Rounding<TReal, TWhole> tied, in GroupFacts<TReal> facts)
        {
            var z = tied.Near(low * t - TReal.Of(choice.Plan.Low));
            choice.SumsAt(x, w, t, Zero, Zero - z, out var sums);
            TReal b = sums.XQ + z * facts.X, c = sums.QQ + (z + z) * sums.Q + z * z * facts.W, scale = b / c, explained = b * scale;
            Better((explained > Explained) & (b > Zero), explained, scale, scale * z, sums);
        }

        private void Better(TWhole better, TReal explained, TReal scale, TReal offset, in LevelSums<TReal> sums)
        {
            Explained = TReal.Pick(better, explained, Explained);
            Scale = TReal.Pick(better, scale, Scale);
            Offset = TReal.Pick(better, offset, Offset);
            Sums.XQ = TReal.Pick(better, sums.XQ, Sums.XQ);
            Sums.QQ = TReal.Pick(better, sums.QQ, Sums.QQ);
            Sums.Q = TReal.Pick(better, sums.Q, Sums.Q);
        }
    }

    // The same for a scale and an offset together: for each scale the levels are laid from the smallest value, from the middle
    // and from the largest, and the two numbers fitted together. `tied`: the numbers an offset may be, in steps of the scale.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleAndOffset(CodeChoice<TReal, TWhole> choice, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, in WriterSearch search, Rounding<TReal, TWhole>? tied,
        in GroupFacts<TReal> facts, out TReal scale, out TReal offset, out LevelSums<TReal> sums)
    {
        var levels = choice.Plan;
        float reach = levels.High - levels.Low, gap = levels.Gap;
        TReal low = facts.Low, range = facts.High - low, at = TReal.Of(levels.Low), width = TReal.Of(reach);
        if (search.IsGuess)
        {
            choice.SumsAt(x, w, Over(width, range), low, at, out sums);
            scale = Over(range, width);
            offset = low - scale * at;
            return;
        }

        var mean = Over(facts.X, facts.W);
        var best = new PairSearch { Explained = tied is null ? mean * facts.X : Zero, Scale = Zero, Offset = tied is null ? mean : Zero, Sums = new() { XQ = Zero, QQ = Zero, Q = Zero } };
        var deviation = Zero;
        for (int i = 0; i < x.Length; i++)
        {
            var away = TReal.Abs(x[i] - mean);
            deviation += w.IsEmpty ? away : away * w[i];
        }

        int n = levels.Size, scales = Math.Max(2, search.Scales * 2 / 3);
        var normal = Over(range, Over(deviation, facts.W) * TReal.Of(1.2533f * levels.Normal * levels.Top / reach * 2));
        float inside = Math.Min(gap, 0.1f * reach) + reach / 64;
        var from = TReal.Of(reach - inside);
        var to = TReal.Min(TReal.Max(TReal.Of(reach + 1.3f * gap), normal * TReal.Of(1.3f)), TReal.Of(reach + gap * (1.2f + n * gap / (6 * reach))));
        var step = (to - from) * TReal.Of(1f / (scales - 1));

        // Two at a time: a pair waits for the next.
        TReal waitingT = Zero, waitingLow = Zero;
        bool waiting = false;
        for (int j = 0; j < scales; j++)
        {
            var tried = range / (from + step * TReal.Of(j));
            TReal spare = range - width * tried, t = Over(One, tried);
            for (int place = 0; place < search.Places; place++)
            {
                var start = low + spare * TReal.Of((float)place / (search.Places - 1));
                if (tied is not null)
                {
                    best.Step(choice, x, w, t, start, tied, facts);
                }
                else if (!waiting)
                {
                    (waitingT, waitingLow, waiting) = (t, start, true);
                }
                else
                {
                    choice.SumsAt(x, w, waitingT, waitingLow, t, start, at, out var first, out var second);
                    best.Take(first, facts);
                    best.Take(second, facts);
                    waiting = false;
                }
            }
        }

        if (waiting)
        {
            choice.SumsAt(x, w, waitingT, waitingLow, at, out var last);
            best.Take(last, facts);
        }

        for (int j = 0; j < search.Again; j++)
        {
            TReal t = Over(One, best.Scale), start = best.Offset + best.Scale * at;
            if (tied is not null)
            {
                best.Step(choice, x, w, t, start, tied, facts);
            }
            else
            {
                choice.SumsAt(x, w, t, start, at, out var again);
                best.Take(again, facts);
            }
        }

        (scale, offset) = (best.Scale, best.Offset);
        sums = best.Sums;
    }

    // Σ w (x - s q)² less Σ w x².
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TReal Loss(TReal scale, in LevelSums<TReal> sums) => scale * (scale * sums.QQ - (sums.XQ + sums.XQ));

    // Σ w (x - s q - o)².
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TReal Loss(TReal s, TReal o, in LevelSums<TReal> sums, in GroupFacts<TReal> facts) =>
        facts.XX - TReal.Of(2) * (s * sums.XQ + o * facts.X - s * o * sums.Q) + s * s * sums.QQ + o * o * facts.W;

    // One scale for one group, rounded. Where the numbers lie far apart both neighbours are tried, with the codes chosen again.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RoundScale(int g, Rounding<TReal, TWhole> field, int row, in BlockWork<TReal, TWhole> work, in BlockUnit<TReal> unit)
    {
        var free = work.Scale[g];
        var at = field.Round(free, unit, out var pattern);
        if (field.Field.Coarse)
        {
            ref readonly var group = ref _plan.Groups[g];
            var other = field.Beside(at, free > at, unit, out var otherPattern);
            _choices[g].Sums(work.Of(group), work.WeightsOf(group), Over(One, at), Over(One, other), out var first, out var second, rough: false);
            var better = Loss(other, second) < Loss(at, first);
            (at, pattern) = (TReal.Pick(better, other, at), TWhole.Pick(better, otherPattern, pattern));
        }

        work.Scale[g] = at;
        work.Codes[row] = pattern;
    }

    // One scale and one offset, alone: the offset is rounded first (its neighbours tried too where they lie far apart), the
    // scale fitted again at it with the codes chosen again, then rounded.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RoundOffset(in BlockWork<TReal, TWhole> work, in BlockUnit<TReal> unit, in WriterSearch search)
    {
        var plan = _plan;
        ref readonly var group = ref plan.Groups[0];
        var tried = new OffsetRounding
        {
            Choice = _choices[0], X = work.Of(group), W = work.WeightsOf(group), Free = plan.Tie == OffsetTie.None,
            Facts = work.Facts[0], Least = TReal.Of(float.PositiveInfinity), Scale = Zero, Offset = Zero, Open = TWhole.Always, ScalePattern = TWhole.Of(0),
        };
        Rounding<TReal, TWhole> scales = plan.HasScale ? _scale : _multipliers[0], offsets = plan.HasOffset ? _offset : _steps[0];
        var offsetUnit = tried.Free ? unit : new BlockUnit<TReal>(One, One);
        var free = tried.Free ? work.Offset[0] : Over(work.Offset[0], work.Scale[0]);
        var nearest = offsets.Round(free, offsetUnit, out var pattern);
        var offset = nearest;
        tried.OffsetPattern = pattern;
        for (int side = 0; ; side++)
        {
            var fit = work.Scale[0];
            for (int j = 0; j < 1 + Math.Min(1, search.Again); j++)
            {
                fit = tried.Fit(fit, offset);
            }

            var scale = scales.Round(fit, unit, out var scalePattern);
            tried.Try(scale, scalePattern, offset, pattern);
            if (scales.Field.Coarse && search.Near > 0)
            {
                var over = fit > scale;
                tried.Try(scales.Beside(scale, over, unit, out scalePattern), scalePattern, offset, pattern);
                if (search.Near > 1)
                {
                    tried.Try(scales.Beside(scale, ~over, unit, out scalePattern), scalePattern, offset, pattern);
                }
            }

            if (side >= Math.Min(2, 2 * search.Near))
            {
                break;
            }

            var above = free > nearest;
            offset = offsets.Beside(nearest, side == 0 ? above : ~above, offsetUnit, out pattern);
            if (side == 0)
            {
                tried.Open = ~(TReal.Abs(offset - nearest) < (tried.Free ? TReal.Of(OffsetPart) * tried.Scale : Zero));
            }

            if (!TWhole.Any(tried.Open))
            {
                break;
            }
        }

        (work.Scale[0], work.Offset[0]) = (tried.Scale, tried.Free ? tried.Offset : tried.Scale * tried.Offset);
        work.Codes[plan.HasScale ? plan.ScaleRow : group.ScaleRow] = tried.ScalePattern;
        work.Codes[plan.HasOffset ? plan.OffsetRow : group.OffsetRow] = tried.OffsetPattern;
    }

    private ref struct OffsetRounding
    {
        public CodeChoice<TReal, TWhole> Choice;
        public ReadOnlySpan<TReal> X, W;
        public GroupFacts<TReal> Facts;

        // Whether the offset stands by itself: else it is a number of scales.
        public bool Free;

        // The best so far, and the blocks that are still open to another.
        public TReal Least, Scale, Offset;
        public TWhole ScalePattern, OffsetPattern, Open;

        // The scale that fits best at an offset with the codes a scale near it chooses.
        public readonly TReal Fit(TReal scale, TReal offset)
        {
            At(scale, offset, out var sums);
            var fit = Free ? Over(sums.XQ - offset * sums.Q, sums.QQ) : Over(sums.XQ + offset * Facts.X, sums.QQ + (offset + offset) * sums.Q + offset * offset * Facts.W);
            return TReal.Pick(fit > Zero, fit, scale);
        }

        public void Try(TReal scale, TWhole scalePattern, TReal offset, TWhole offsetPattern)
        {
            At(scale, offset, out var sums);
            var loss = Loss(scale, Free ? offset : scale * offset, sums, Facts);
            var better = (loss < Least) & Open;
            Least = TReal.Pick(better, loss, Least);
            Scale = TReal.Pick(better, scale, Scale);
            Offset = TReal.Pick(better, offset, Offset);
            ScalePattern = TWhole.Pick(better, scalePattern, ScalePattern);
            OffsetPattern = TWhole.Pick(better, offsetPattern, OffsetPattern);
        }

        private readonly void At(TReal scale, TReal offset, out LevelSums<TReal> sums)
        {
            var t = Over(One, scale);
            Choice.SumsAt(X, W, t, Free ? offset : Zero, Free ? Zero : Zero - offset, out sums);
        }
    }
}
