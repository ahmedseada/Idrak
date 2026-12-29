// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

// Numbers the groups of a block share: the block's scale and offset, which each group's own small numbers multiply.
internal sealed partial class BlockSolver<TReal, TWhole>
{
    // From this ratio between neighbouring multipliers on (powers of two) the best block scale depends on where the groups fall
    // between them, so a few are followed.
    private const float SteepMultipliers = 1.2f;

    // How far along its multipliers a group of values that are nearly equal is tried.
    private const int FarthestMultiplier = 32;

    // The numbers of all groups in one block: the block's own, and the patterns that store them.
    private struct SharedNumbers
    {
        public TReal Scale, Offset;
        public TWhole ScalePattern, OffsetPattern;
    }

    // Offsets first (the block's and the groups'), each group's scale fitted again at its offset, then the scales the same way.
    // Then in rounds: each group's neighbouring numbers are tried with the codes chosen again, and the block's numbers fitted to
    // all the codes and rounded; the best round stays.
    private void RoundShared(in BlockWork<TReal, TWhole> work, in BlockUnit<TReal> unit, in WriterSearch search)
    {
        var plan = _plan;
        var none = new BlockUnit<TReal>(One, One);
        BlockUnit<TReal> multiplierUnit = plan.HasScale ? none : unit, stepUnit = plan.Tie != OffsetTie.None || plan.HasOffset ? none : unit;
        var shared = new SharedNumbers { Scale = One, Offset = One, ScalePattern = TWhole.Of(0), OffsetPattern = TWhole.Of(0) };
        if (plan.IsMoved)
        {
            RoundOffsets(work, unit, stepUnit, search, ref shared);
            FitScales(work, search, shared);
        }

        RoundScales(work, unit, multiplierUnit, search, ref shared);
        var best = shared;
        if (search.Near == 0 && search.Rounds == 0)
        {
            work.Multiplier.CopyTo(work.BestMultiplier);
            work.Step.CopyTo(work.BestStep);
        }
        else
        {
            Improve(work, unit, search, ref shared, ref best);
        }

        if (plan.HasScale)
        {
            work.Codes[plan.ScaleRow] = best.ScalePattern;
        }

        if (plan.HasOffset)
        {
            work.Codes[plan.OffsetRow] = best.OffsetPattern;
        }

        for (int g = 0; g < _choices.Length; g++)
        {
            ref readonly var group = ref plan.Groups[g];
            TReal multiplier = work.BestMultiplier[g], step = work.BestStep[g], scale = best.Scale * multiplier;
            work.Scale[g] = scale;
            work.Offset[g] = !plan.IsMoved ? Zero : plan.Tie switch { OffsetTie.None => best.Offset * step, OffsetTie.Group => scale * step, _ => best.Scale * step };
            if (plan.HasMultipliers)
            {
                _multipliers[g].Round(multiplier, multiplierUnit, out work.Codes[group.ScaleRow]);
            }

            if (plan.HasSteps)
            {
                _steps[g].Round(step, stepUnit, out work.Codes[group.OffsetRow]);
            }
        }
    }

    private void RoundOffsets(in BlockWork<TReal, TWhole> work, in BlockUnit<TReal> unit, in BlockUnit<TReal> stepUnit, in WriterSearch search, ref SharedNumbers shared)
    {
        var plan = _plan;
        int groups = _choices.Length;
        if (plan.Tie != OffsetTie.None)
        {
            // For a tie to the block's scale: found again when that is known.
            for (int g = 0; g < groups; g++)
            {
                work.Step[g] = _steps[g].Round(Over(work.Offset[g], work.Scale[g]), stepUnit, out _);
            }

            return;
        }

        if (plan.HasOffset && plan.HasSteps)
        {
            for (int g = 0; g < groups; g++)
            {
                work.Bend[g] = work.Facts[g].W;
            }

            shared.Offset = _offset.Round(Unit(_stepLevels!, work.Offset, work.Bend, plan.Offset.Negative, search), unit, out shared.OffsetPattern);
        }
        else if (plan.HasOffset)
        {
            TReal sum = Zero, all = Zero;
            for (int g = 0; g < groups; g++)
            {
                sum += work.Facts[g].W * work.Offset[g];
                all += work.Facts[g].W;
            }

            shared.Offset = _offset.Round(Over(sum, all), unit, out shared.OffsetPattern);
        }

        for (int g = 0; g < groups; g++)
        {
            work.Step[g] = plan.HasSteps ? _steps[g].Round(plan.HasOffset ? Over(work.Offset[g], shared.Offset) : work.Offset[g], stepUnit, out _) : One;
        }
    }

    // Each group's scale at the offset it now has, with the codes chosen again. Where that offset is far from the one its scale was
    // found with (values that are all equal have scale 0 at their own, and the block's offset may have the other sign), so that
    // the scale takes less than half of what lies between them, it starts from one that takes it all.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void FitScales(in BlockWork<TReal, TWhole> work, in WriterSearch search, in SharedNumbers shared)
    {
        for (int g = 0; g < _choices.Length; g++)
        {
            ref readonly var group = ref _plan.Groups[g];
            ref readonly var facts = ref work.Facts[g];
            var levels = _choices[g].Plan;
            TReal high = facts.High, low = facts.Low, top = TReal.Of(levels.High), bottom = TReal.Of(levels.Low);
            if (_plan.Tie == OffsetTie.None)
            {
                var from = shared.Offset * work.Step[g];
                (high, low) = (high - from, low - from);
            }
            else
            {
                (top, bottom) = (top + work.Step[g], bottom + work.Step[g]);
            }

            var reach = TReal.Max(Over(high, top), Over(low, bottom));
            work.Scale[g] = TReal.Pick(work.Scale[g] + work.Scale[g] < reach, reach, work.Scale[g]);
            for (int j = 0; j < 1 + search.Again; j++)
            {
                TReal t = Over(One, work.Scale[g]), step = work.Step[g], fit;
                if (_plan.Tie == OffsetTie.None)
                {
                    var offset = shared.Offset * step;
                    _choices[g].SumsAt(work.Of(group), work.WeightsOf(group), t, offset, Zero, out var sums);
                    fit = Over(sums.XQ - offset * sums.Q, sums.QQ);
                    work.Bend[g] = sums.QQ;
                }
                else
                {
                    _choices[g].SumsAt(work.Of(group), work.WeightsOf(group), t, Zero, Zero - step, out var sums);
                    var curve = sums.QQ + (step + step) * sums.Q + step * step * facts.W;
                    fit = Over(sums.XQ + step * facts.X, curve);
                    work.Bend[g] = curve;
                }

                work.Scale[g] = TReal.Pick(fit > Zero, fit, work.Scale[g]);
            }
        }
    }

    // The block's scale and the groups' multipliers of it, from the scales the groups would have.
    private void RoundScales(in BlockWork<TReal, TWhole> work, in BlockUnit<TReal> unit, in BlockUnit<TReal> multiplierUnit, in WriterSearch search, ref SharedNumbers shared)
    {
        var plan = _plan;
        int groups = _choices.Length;
        if (plan.HasScale)
        {
            TReal scale;
            if (plan.HasMultipliers)
            {
                scale = Unit(_multiplierLevels!, work.Scale, work.Bend, plan.Scale.Negative && (plan.Groups[0].Scale.Negative || plan.OnlyBlockSign), search);
            }
            else
            {
                TReal sum = Zero, all = Zero;
                for (int g = 0; g < groups; g++)
                {
                    sum += work.Bend[g] * work.Scale[g];
                    all += work.Bend[g];
                }

                scale = Over(sum, all);
            }

            shared.Scale = _scale.Round(scale, unit, out shared.ScalePattern);
        }

        for (int g = 0; g < groups; g++)
        {
            work.Multiplier[g] = !plan.HasMultipliers ? One : plan.HasScale ? _multipliers[g].Near(Over(work.Scale[g], shared.Scale)) : _multipliers[g].Round(work.Scale[g], multiplierUnit, out _);
            if (!plan.IsMoved)
            {
                work.Step[g] = Zero;
            }
            else if (plan.Tie == OffsetTie.Block)
            {
                work.Step[g] = _steps[g].Round(Over(work.Offset[g], shared.Scale), new BlockUnit<TReal>(One, One), out _);
            }
        }
    }

    // A block's number for the small numbers that multiply it, one a group, from the products wanted: the same search as for
    // values and their scale, a group a value, how much its loss bends the weight.
    private static TReal Unit(CodeChoice<TReal, TWhole> multipliers, ReadOnlySpan<TReal> wanted, ReadOnlySpan<TReal> bend, bool both, in WriterSearch search)
    {
        GroupLoops<TReal, TWhole>.Facts(wanted, bend, out var facts);
        ScaleOf(multipliers, wanted, bend, both, Zero, search, facts, out var unit, out _, noCurve: true);
        return unit;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Improve(in BlockWork<TReal, TWhole> work, in BlockUnit<TReal> unit, in WriterSearch search, ref SharedNumbers shared, ref SharedNumbers best)
    {
        var plan = _plan;
        int groups = _choices.Length;
        float steepness = plan.Groups[0].Scale.Steepness;
        int starts = plan.HasScale && plan.HasMultipliers && steepness > SteepMultipliers && search.Rounds > 0 ? 2 << search.Rounds : 1;
        var from = shared.Scale;
        if (starts > 1)
        {
            work.Scale.CopyTo(work.Free);
        }

        var least = TReal.Of(float.PositiveInfinity);
        (best.Scale, best.Offset, best.ScalePattern, best.OffsetPattern) = (One, One, TWhole.Of(0), TWhole.Of(0));
        work.BestMultiplier.Fill(Zero);
        work.BestStep.Fill(Zero);
        for (int start = 0; start < starts; start++)
        {
            if (start > 0)
            {
                shared.Scale = _scale.Round(from * TReal.Of(ExactMath.Root(steepness, start, starts)), unit, out shared.ScalePattern);
                for (int g = 0; g < groups; g++)
                {
                    work.Multiplier[g] = _multipliers[g].Near(Over(work.Free[g], shared.Scale));
                }
            }

            for (int round = 0; ; round++)
            {
                var sums = new SharedSums { SS = Zero, SO = Zero, OO = Zero, SX = Zero, OX = Zero };
                var total = Zero;
                for (int g = 0; g < groups; g++)
                {
                    total += Neighbours(g, work, search, shared, ref sums);
                }

                var better = total < least;
                least = TReal.Pick(better, total, least);
                (best.Scale, best.ScalePattern) = (TReal.Pick(better, shared.Scale, best.Scale), TWhole.Pick(better, shared.ScalePattern, best.ScalePattern));
                (best.Offset, best.OffsetPattern) = (TReal.Pick(better, shared.Offset, best.Offset), TWhole.Pick(better, shared.OffsetPattern, best.OffsetPattern));
                for (int g = 0; g < groups; g++)
                {
                    work.BestMultiplier[g] = TReal.Pick(better, work.Multiplier[g], work.BestMultiplier[g]);
                    work.BestStep[g] = TReal.Pick(better, work.Step[g], work.BestStep[g]);
                }

                if (round >= search.Rounds)
                {
                    break;
                }

                Fit(sums, unit, ref shared);
            }
        }
    }

    // What the groups' codes say of the block's numbers, with q a value's multiplied level and z its group's multiplied offset:
    // Σ w q², Σ w q z, Σ w z², Σ w x q, Σ w x z.
    private struct SharedSums
    {
        public TReal SS, SO, OO, SX, OX;
    }

    // The block's numbers that fit all the codes best, rounded.
    private void Fit(in SharedSums sums, in BlockUnit<TReal> unit, ref SharedNumbers shared)
    {
        TReal ss = sums.SS, so = sums.SO, oo = sums.OO, sx = sums.SX, ox = sums.OX, det = ss * oo - so * so;
        var good = det > TReal.Of(1e-6f) * ss * oo;
        bool two = _plan.IsMoved && _plan.Tie == OffsetTie.None;
        TReal scale = shared.Scale, offset = shared.Offset;
        if (_plan.HasScale)
        {
            shared.Scale = _scale.Round(two && _plan.HasOffset ? TReal.Pick(good, (oo * sx - so * ox) / det, Over(sx, ss)) : Over(two ? sx - so : sx, ss), unit, out shared.ScalePattern);
        }

        if (two && _plan.HasOffset)
        {
            shared.Offset = _offset.Round(_plan.HasScale ? TReal.Pick(good, (ss * ox - so * sx) / det, offset) : Over(ox - so, oo), unit, out shared.OffsetPattern);
        }
    }

    // The best of a group's numbers next to those it has, at the block's: stored for it, and their loss.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private TReal Neighbours(int g, in BlockWork<TReal, TWhole> work, in WriterSearch search, in SharedNumbers shared, ref SharedSums sums)
    {
        var plan = _plan;
        ref readonly var group = ref plan.Groups[g];
        ref readonly var facts = ref work.Facts[g];
        bool alongScale = plan.HasMultipliers && plan.Groups[0].Scale.Along is not null, alongOffset = plan.HasSteps && plan.Groups[0].Offset.Along is not null;
        TReal multiplier = work.Multiplier[g], step = plan.IsMoved ? work.Step[g] : Zero;
        var tried = new GroupSearch(_choices[g], work.Of(group), work.WeightsOf(group), in facts, plan.Tie, in shared, multiplier, step);
        var multipliers = _multipliers[g];
        if (!plan.IsMoved)
        {
            tried.One(multiplier);
            for (int i = 1; i <= search.Near && alongScale; i++)
            {
                tried.Two(multipliers.Along(multiplier, -i), multipliers.Along(multiplier, i));
            }

            // Values all within two steps of each other are stored as one or two products of a multiplier and a level: many more
            // of them are tried.
            if (search.Near > 0 && alongScale)
            {
                var levels = group.Codes;
                var flat = (facts.High - facts.Low) * TReal.Of(levels.Top) < TReal.Abs(facts.Extreme) * TReal.Of(Math.Min(2 * levels.Gap, 0.25f * levels.Top));
                if (TWhole.Any(flat))
                {
                    tried.Open = flat;
                    int far = Math.Min(FarthestMultiplier, multipliers.Field.Along!.Count / 2);
                    for (int i = search.Near + 1; i <= far; i++)
                    {
                        tried.Two(multipliers.Along(multiplier, -i), multipliers.Along(multiplier, i));
                    }
                }
            }

            sums.SX += tried.Multiplier * tried.Sums.XQ;
            sums.SS += tried.Multiplier * tried.Multiplier * tried.Sums.QQ;
        }
        else
        {
            var steps = _steps[g];
            tried.Pair(multiplier, step, multiplier, step);
            for (int i = 1; i <= search.Near; i++)
            {
                TReal below = alongScale ? multipliers.Along(multiplier, -i) : multiplier, above = alongScale ? multipliers.Along(multiplier, i) : multiplier;
                TReal lower = alongOffset ? steps.Along(step, -i) : step, higher = alongOffset ? steps.Along(step, i) : step;
                if (alongScale)
                {
                    tried.Pair(below, step, above, step);
                }

                if (alongOffset)
                {
                    tried.Pair(multiplier, lower, multiplier, higher);
                }

                if (alongScale && alongOffset)
                {
                    tried.Pair(below, higher, above, lower);
                    if (search.Near > 1)
                    {
                        tried.Pair(below, lower, above, higher);
                    }
                }
            }

            TReal m = tried.Multiplier, z = tried.Step, b = tried.Sums.XQ, c = tried.Sums.QQ, d = tried.Sums.Q;
            if (plan.Tie == OffsetTie.None)
            {
                sums.SS += m * m * c;
                sums.SO += m * z * d;
                sums.OO += z * z * facts.W;
                sums.SX += m * b;
                sums.OX += z * facts.X;
            }
            else
            {
                var product = plan.Tie == OffsetTie.Group ? m * z : z;
                sums.SX += m * b + product * facts.X;
                sums.SS += m * m * c + TReal.Of(2) * m * product * d + product * product * facts.W;
            }
        }

        (work.Multiplier[g], work.Step[g]) = (tried.Multiplier, tried.Step);
        return tried.Least;
    }

    // The best so far of a group's numbers at the block's.
    private ref struct GroupSearch
    {
        private readonly CodeChoice<TReal, TWhole> _choice;
        private readonly ReadOnlySpan<TReal> _x, _w;
        private readonly ref readonly GroupFacts<TReal> _facts;
        private readonly ref readonly SharedNumbers _shared;
        private readonly OffsetTie _tie;

        // The blocks that are still open to another.
        public TWhole Open;

        public TReal Least, Multiplier, Step;
        public LevelSums<TReal> Sums;

        public GroupSearch(CodeChoice<TReal, TWhole> choice, ReadOnlySpan<TReal> x, ReadOnlySpan<TReal> w, ref readonly GroupFacts<TReal> facts, OffsetTie tie, ref readonly SharedNumbers shared,
            TReal multiplier, TReal step)
        {
            _choice = choice;
            _x = x;
            _w = w;
            _facts = ref facts;
            _shared = ref shared;
            _tie = tie;
            Open = TWhole.Always;
            Least = TReal.Of(float.PositiveInfinity);
            Multiplier = multiplier;
            Step = step;
            Sums.XQ = Zero;
            Sums.QQ = Zero;
            Sums.Q = Zero;
        }

        public void One(TReal multiplier)
        {
            var scale = _shared.Scale * multiplier;
            _choice.Sums(_x, _w, Over(BlockSolver<TReal, TWhole>.One, scale), out var sums);
            Keep(multiplier, Step, Loss(scale, sums), sums);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Two(TReal first, TReal second)
        {
            TReal one = BlockSolver<TReal, TWhole>.One, s0 = _shared.Scale * first, s1 = _shared.Scale * second;
            _choice.Sums(_x, _w, Over(one, s0), Over(one, s1), out var sums0, out var sums1, rough: false);
            Keep(first, Step, Loss(s0, sums0), sums0);
            Keep(second, Step, Loss(s1, sums1), sums1);
        }

        // Two pairs of a multiplier and an offset's step.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Pair(TReal m0, TReal z0, TReal m1, TReal z1)
        {
            TReal one = BlockSolver<TReal, TWhole>.One, s0 = _shared.Scale * m0, s1 = _shared.Scale * m1, o0, o1;
            (o0, o1) = _tie switch { OffsetTie.None => (_shared.Offset * z0, _shared.Offset * z1), OffsetTie.Group => (s0 * z0, s1 * z1), _ => (_shared.Scale * z0, _shared.Scale * z1) };
            _choice.SumsAt(_x, _w, Over(one, s0), o0, Over(one, s1), o1, Zero, out var sums0, out var sums1);
            Keep(m0, z0, Loss(s0, o0, sums0, _facts), sums0);
            Keep(m1, z1, Loss(s1, o1, sums1, _facts), sums1);
        }

        private void Keep(TReal multiplier, TReal step, TReal loss, in LevelSums<TReal> sums)
        {
            var better = (loss < Least) & Open;
            Least = TReal.Pick(better, loss, Least);
            Multiplier = TReal.Pick(better, multiplier, Multiplier);
            Step = TReal.Pick(better, step, Step);
            Sums.XQ = TReal.Pick(better, sums.XQ, Sums.XQ);
            Sums.QQ = TReal.Pick(better, sums.QQ, Sums.QQ);
            Sums.Q = TReal.Pick(better, sums.Q, Sums.Q);
        }
    }
}
