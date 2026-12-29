// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction;

// The numbers a block's fields can hold: its scales and offsets, each measured at one value of its group. The groups' fields
// are set in the same blocks: what one does is not seen at another's values.
internal sealed partial class BlockStructureFinder
{
    // Fields of 16 bits known as a float format, by the format and what its numbers are times.
    private readonly Dictionary<(int Format, double Ratio), NumberSet> _formats = [];

    // --- 4. A block to measure from: every group with values that differ, bits never seen to matter 0, and offsets 0 where
    // there are any.
    private void FindRest()
    {
        const int Tries = 200;
        var used = new byte[_bytes];
        for (int t = 0; t < _bits; t++)
        {
            Set(used, t, _reach[t].Length > 0);
        }

        int rows = RowsOf(Tries);
        var blocks = new byte[rows * _bytes];
        var decoded = new float[rows * _values];
        float best = -1;
        for (int first = 0; first < Tries; first += rows)
        {
            int count = Math.Min(rows, Tries - first);
            for (int k = 0; k < count; k++)
            {
                var block = Block(blocks, k);
                Fresh(out _).CopyTo(block);
                Keep(block, used);
            }

            Decode(blocks, decoded, count);
            for (int k = 0; k < count; k++)
            {
                var values = decoded.AsSpan(k * _values, _values);
                if (Usable(values) && Spread(values) is var worst && worst > best)
                {
                    (best, _rest) = (worst, Block(blocks, k).ToArray());
                }
            }
        }
    }

    // The bits of `block` that `kept` has, the others 0.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Keep(Span<byte> block, ReadOnlySpan<byte> kept)
    {
        int i = 0;
        for (; i + 32 <= block.Length; i += 32)
        {
            (Vector256.Create(kept[i..]) & Vector256.Create((ReadOnlySpan<byte>)block[i..])).CopyTo(block[i..]);
        }

        for (; i < block.Length; i++)
        {
            block[i] &= kept[i];
        }
    }

    // How far the values of the group whose values differ least lie apart, a part of its largest.
    private float Spread(ReadOnlySpan<float> values)
    {
        float worst = float.MaxValue;
        foreach (var g in _groups)
        {
            var own = _before.AsSpan(0, g.Positions.Length);
            Among(values, g.Positions, own);
            Bounds(own, out float low, out float high);
            float most = Math.Max(Math.Abs(low), Math.Abs(high));
            worst = Math.Min(worst, most <= 0 ? 0 : g.Positions.Length > 1 ? (high - low) / most : 1);
        }

        return worst;
    }

    // Each group's probe: one value, and two settings of its codes that give it two values, for any scale and offset. `_one`
    // gives the larger magnitude.
    private void Probe()
    {
        const int Settings = 256;
        _probe = new int[_groups.Count];
        (_one, _two) = ([.. _rest], [.. _rest]);
        var codes = new BitPlaces(BitsOfAll(_groups, g => BitsOfAll(g.Inner, u => u.Bits)));
        var blocks = new byte[Settings * _bytes];
        int rows = RowsOf(Settings);
        var decoded = new float[rows * _values];

        // Each value's highest and lowest so far, and the settings that gave them.
        float[] high = new float[_values], low = new float[_values];
        int[] atHigh = new int[_values], atLow = new int[_values];
        for (int first = 0; first < Settings; first += rows)
        {
            int count = Math.Min(rows, Settings - first);
            for (int k = 0; k < count; k++)
            {
                var block = Block(blocks, first + k);
                _rest.CopyTo(block);
                _random.Into(block, codes);
            }

            _decode(blocks.AsSpan(first * _bytes, count * _bytes), decoded.AsSpan(0, count * _values));
            for (int k = 0; k < count; k++)
            {
                var values = decoded.AsSpan(k * _values, _values);
                if (first + k == 0)
                {
                    values.CopyTo(high);
                    values.CopyTo(low);
                }

                Extremes(values, first + k, high, low, atHigh, atLow);
            }
        }

        for (int g = 0; g < _groups.Count; g++)
        {
            float most = -1;
            int probe = _groups[g].Positions[0], h = 0, l = 0;
            foreach (int i in _groups[g].Positions)
            {
                if (high[i] - low[i] > most * 1.0001f)
                {
                    (most, probe, h, l) = (high[i] - low[i], i, atHigh[i], atLow[i]);
                }
            }

            _probe[g] = probe;
            if (Value(l) > Value(h))
            {
                (h, l) = (l, h);
            }

            Span<byte> one = Block(blocks, h), two = Block(blocks, l);
            foreach (var unit in _groups[g].Inner)
            {
                foreach (int t in unit.Bits)
                {
                    Set(_one, t, Get(one, t));
                    Set(_two, t, Get(two, t));
                }
            }

            // The probe's magnitude in a setting it was highest or lowest in, or in the first where it was never finite.
            float Value(int setting) => Math.Abs(setting == atHigh[probe] ? high[probe] : low[probe]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Extremes(ReadOnlySpan<float> values, int setting, Span<float> high, Span<float> low, Span<int> atHigh, Span<int> atLow)
    {
        ref float v = ref MemoryMarshal.GetReference(values), h = ref MemoryMarshal.GetReference(high), l = ref MemoryMarshal.GetReference(low);
        ref int ah = ref MemoryMarshal.GetReference(atHigh), al = ref MemoryMarshal.GetReference(atLow);
        var now = Vector256.Create(setting);
        int i = 0;
        for (; i + 8 <= values.Length; i += 8)
        {
            nuint at = (nuint)i;
            Vector256<float> x = Vector256.LoadUnsafe(ref v, at), most = Vector256.LoadUnsafe(ref h, at), least = Vector256.LoadUnsafe(ref l, at);
            var finite = Vector256.Equals(x - x, Vector256<float>.Zero);
            Vector256<float> above = Vector256.GreaterThan(x, most) & finite, below = Vector256.LessThan(x, least) & finite;
            Vector256.ConditionalSelect(above, x, most).StoreUnsafe(ref h, at);
            Vector256.ConditionalSelect(below, x, least).StoreUnsafe(ref l, at);
            Vector256.ConditionalSelect(above.AsInt32(), now, Vector256.LoadUnsafe(ref ah, at)).StoreUnsafe(ref ah, at);
            Vector256.ConditionalSelect(below.AsInt32(), now, Vector256.LoadUnsafe(ref al, at)).StoreUnsafe(ref al, at);
        }

        for (; i < values.Length; i++)
        {
            float x = values[i];
            if (float.IsFinite(x) && x > high[i])
            {
                (high[i], atHigh[i]) = (x, setting);
            }

            if (float.IsFinite(x) && x < low[i])
            {
                (low[i], atLow[i]) = (x, setting);
            }
        }
    }

    private delegate void Making(int row, Span<byte> block);

    // What each group's probe is in `rows` blocks: group g's in row k at [k * groups + g].
    private float[] Probed(int rows, Making make)
    {
        int groups = _groups.Count, chunk = RowsOf(rows);
        var probed = new float[rows * groups];
        var blocks = new byte[chunk * _bytes];
        var decoded = new float[chunk * _values];
        for (int first = 0; first < rows; first += chunk)
        {
            int count = Math.Min(chunk, rows - first);
            for (int k = 0; k < count; k++)
            {
                make(first + k, Block(blocks, k));
            }

            Decode(blocks, decoded, count);
            for (int k = 0; k < count; k++)
            {
                var values = decoded.AsSpan(k * _values, _values);
                var to = probed.AsSpan((first + k) * groups, groups);
                for (int g = 0; g < to.Length; g++)
                {
                    to[g] = values[_probe[g]];
                }
            }
        }

        return probed;
    }

    // Each group's probe in the block given.
    private double[] AtProbes(byte[] block) => Array.ConvertAll(Probed(1, (_, to) => block.CopyTo(to)), v => (double)v);

    // The effect of each of a field's patterns at its group, the groups' at once: the scale (from the two settings' difference)
    // and the offset, which is what stays when the scale changes: y = s L + m at two scales, the other made by flipping the
    // group's `scaler`. A field of no bits, or with no patterns, is not looked at.
    private (double Scale, double Offset)[][] Effects(int[][] fields, uint[][] patterns, int?[] scalers)
    {
        int groups = fields.Length, rows = patterns.Max(p => p.Length);
        bool offsets = HasOffsets;
        var effects = Array.ConvertAll(patterns, p => new (double Scale, double Offset)[p.Length]);
        float[] one = Rows(_one, []), two = offsets ? Rows(_two, []) : [];
        for (int g = 0; g < groups; g++)
        {
            for (int k = 0; k < effects[g].Length; k++)
            {
                effects[g][k] = (offsets ? (double)one[k * groups + g] - two[k * groups + g] : one[k * groups + g], 0);
            }
        }

        if (!offsets)
        {
            return effects;
        }

        // Scale bits of the groups' own are flipped together, the block's one by one.
        foreach (var same in Enumerable.Range(0, groups).Where(g => patterns[g].Length > 0 && scalers[g] is not null)
            .GroupBy(g => Array.IndexOf(_blockScale, scalers[g]!.Value)).ToArray())
        {
            int[] flipped = [.. same.Select(g => scalers[g]!.Value).Distinct()];
            float[] otherOne = Rows(_one, flipped), otherTwo = Rows(_two, flipped);
            foreach (int g in same)
            {
                for (int k = 0; k < effects[g].Length; k++)
                {
                    int at = k * groups + g;
                    double r = ((double)otherOne[at] - otherTwo[at]) / ((double)one[at] - two[at]);
                    effects[g][k].Offset = (otherOne[at] - r * one[at]) / (1 - r);
                }
            }
        }

        return effects;

        float[] Rows(byte[] from, int[] flipped) => Probed(rows, (k, block) =>
        {
            from.CopyTo(block);
            foreach (int t in flipped)
            {
                Flip(block, t);
            }

            for (int g = 0; g < fields.Length; g++)
            {
                if (k < patterns[g].Length)
                {
                    Put(block, fields[g], patterns[g][k]);
                }
            }
        });
    }

    // For each group in `of`, a bit that scales it by a factor far from 1, to take scale and offset apart by: the last such of
    // its own, else of the block's.
    private int?[] Scalers(int[] of, bool own, bool block)
    {
        var found = new int?[_groups.Count];
        double[] one = AtProbes(_one), two = AtProbes(_two);
        int left = of.Length;
        for (int step = 1; own && left > 0 && step <= of.Max(g => _groups[g].Scale.Count); step++)
        {
            Try([.. of.Where(g => found[g] is null && _groups[g].Scale.Count >= step)], g => _groups[g].Scale[^step]);
        }

        for (int step = 1; block && left > 0 && step <= _blockScale.Length; step++)
        {
            Try([.. of.Where(g => found[g] is null)], _ => _blockScale[^step]);
        }

        return found;

        void Try(int[] some, Func<int, int> bitOf)
        {
            byte[] first = [.. _one], second = [.. _two];
            foreach (int t in some.Select(bitOf).Distinct())
            {
                Flip(first, t);
                Flip(second, t);
            }

            double[] otherOne = AtProbes(first), otherTwo = AtProbes(second);
            foreach (int g in some)
            {
                double ratio = (otherOne[g] - otherTwo[g]) / (one[g] - two[g]);
                if (double.IsFinite(ratio) && Math.Abs(ratio) is > 0.2 and < 5 && Math.Abs(ratio - 1) > 0.05)
                {
                    found[g] = bitOf(g);
                    left--;
                }
            }
        }
    }

    private int?[] NeededScalers(int[] of)
    {
        var scalers = Scalers(of, own: true, block: true);
        return of.All(g => scalers[g] is not null) ? scalers : throw new CannotWriteException("nothing in it takes its scale and its offset apart");
    }

    // One field for each group: `field` for g, none for the others.
    private int[][] Only(int g, int[] field)
    {
        int[][] fields = [.. Enumerable.Repeat(Array.Empty<int>(), _groups.Count)];
        fields[g] = field;
        return fields;
    }

    private uint[][] AllPatterns(int[][] fields) => Array.ConvertAll(fields, f => f.Length is > 0 and <= 16 ? AllPatterns(f.Length) : []);

    // Offsets 0 at rest: the groups', then the block's, each at the number nearest 0 (or its bits all 0, for wide ones).
    private void RestOffsets()
    {
        int[] narrow = [.. Enumerable.Range(0, _groups.Count).Where(g => _groups[g].Offset.Count is > 0 and <= 16)];
        int first = _groups.FindIndex(g => g.Offset.Count > 0);
        for (int pass = 0; pass < 2; pass++)
        {
            Probe();
            if (_blockOffset.Length > 0 && first >= 0)
            {
                uint about = OffsetOfValuesSize(first);
                Put(_rest, _blockOffset, about);
                Put(_one, _blockOffset, about);
                Put(_two, _blockOffset, about);
            }

            if (narrow.Length > 0)
            {
                int[][] fields = [.. _groups.Select(g => g.Offset.Count <= 16 ? g.Offset.ToArray() : [])];
                var scalers = Scalers(narrow, own: true, block: true);
                int[] least = Least(fields, scalers, out _);
                foreach (int g in narrow)
                {
                    Put(_rest, fields[g], scalers[g] is not null && least[g] >= 0 ? (uint)least[g] : 0);
                }
            }

            if (_blockOffset.Length > 0 && first < 0)
            {
                uint least = 0;
                if (_blockOffset.Length <= 16 && Scalers([0], own: false, block: true) is var scalers && scalers[0] is not null)
                {
                    int found = Least(Only(0, _blockOffset), scalers, out double[] offset)[0];
                    least = (uint)Math.Max(0, found);
                    _unmoved = found >= 0 ? offset[0] : 0;
                }

                Put(_rest, _blockOffset, least);
            }

            foreach (int t in _blockScale)
            {
                if (!Usable(Decoded(_rest)))
                {
                    Flip(_rest, t);
                }
            }
        }

        // For each group the pattern whose offset is nearest 0, or -1, and that offset: 0, and the first such pattern, where it
        // is as good as 0. Patterns are looked at some at a time, until each group has one as good.
        int[] Least(int[][] fields, int?[] scalers, out double[] offset)
        {
            const int Some = 256;
            double[] one = AtProbes(_one), two = AtProbes(_two);
            uint[][] patterns = AllPatterns(fields);
            var least = new int[fields.Length];
            double[] low = new double[fields.Length], noise = new double[fields.Length];
            offset = new double[fields.Length];
            for (int g = 0; g < fields.Length; g++)
            {
                (least[g], low[g], noise[g]) = (-1, double.MaxValue, 1e-5 * ((float)Math.Abs(one[g]) + (float)Math.Abs(two[g])));
            }

            for (int first = 0; ; first += Some)
            {
                var next = new uint[fields.Length][];
                bool any = false;
                for (int g = 0; g < fields.Length; g++)
                {
                    next[g] = first < patterns[g].Length && low[g] > noise[g] ? patterns[g][first..Math.Min(patterns[g].Length, first + Some)] : [];
                    any |= next[g].Length > 0;
                }

                if (!any)
                {
                    return least;
                }

                var effects = Effects(fields, next, scalers);
                for (int g = 0; g < fields.Length; g++)
                {
                    for (int k = 0; k < effects[g].Length && low[g] > noise[g]; k++)
                    {
                        double size = Math.Abs(effects[g][k].Offset);
                        if (double.IsFinite(size) && size < low[g])
                        {
                            (low[g], least[g]) = (size, first + k);
                            offset[g] = size <= noise[g] ? 0 : effects[g][k].Offset;
                        }
                    }
                }
            }
        }
    }

    // The block's offset number that makes a step of group g's offset about as large as the values, so that the group's 0
    // stands out.
    private uint OffsetOfValuesSize(int g)
    {
        const int Some = 1024;
        int[] field = [.. _groups[g].Offset];
        var patterns = new uint[Some];
        for (int q = 0; q < Some; q++)
        {
            patterns[q] = _random.Pattern(Math.Min(31, _blockOffset.Length));
        }

        float[] values = Probed(2 * Some, (k, block) =>
        {
            _rest.CopyTo(block);
            Put(block, _blockOffset, patterns[k / 2]);
            Put(block, field, k % 2 == 0 ? 0 : (1u << field.Length) - 1);
        });
        double size = Math.Abs(AtProbes(_one)[g] - AtProbes(_two)[g]), nearest = double.MaxValue;
        uint found = 0;
        for (int q = 0; q < Some; q++)
        {
            double by = Math.Abs((double)values[(2 * q + 1) * _groups.Count + g] - values[2 * q * _groups.Count + g]), away = Math.Max(by / size, size / by);
            if (away < nearest)
            {
                (nearest, found) = (away, patterns[q]);
            }
        }

        return found;
    }

    // --- 5. The numbers of every field, and the levels of every code.

    private static NumberSet Numbers(int[] bits, float[] values, uint[] patterns)
    {
        var (sorted, codes) = Sorted(values, patterns);
        return new NumberSet { Bits = bits, Values = sorted, Patterns = codes }.Shaped();
    }

    // The finite ones of `values`, each once and with its first pattern (its place where none are given), ascending.
    private static (float[] Values, uint[] Patterns) Sorted(float[] values, uint[]? patterns = null)
    {
        // Sorted as whole numbers: a float's bits, turned so that they ascend with it, above its pattern.
        var keys = new ulong[values.Length];
        int count = 0;
        for (int k = 0; k < values.Length; k++)
        {
            if (float.IsFinite(values[k]))
            {
                keys[count++] = (ulong)Ascending(values[k] + 0f) << 32 | (patterns is null ? (uint)k : patterns[k]);
            }
        }

        Array.Sort(keys, 0, count);
        int kept = 0;
        for (int k = 0; k < count; k++)
        {
            if (k == 0 || keys[k] >> 32 != keys[kept - 1] >> 32)
            {
                keys[kept++] = keys[k];
            }
        }

        var (sorted, codes) = (new float[kept], new uint[kept]);
        for (int k = 0; k < kept; k++)
        {
            (sorted[k], codes[k]) = (FromAscending((uint)(keys[k] >> 32)), (uint)keys[k]);
        }

        return (sorted, codes);
    }

    private static uint Ascending(float value)
    {
        int bits = BitConverter.SingleToInt32Bits(value);
        return (uint)(bits ^ bits >> 31 & int.MaxValue) ^ 0x80000000;
    }

    private static float FromAscending(uint key)
    {
        int bits = (int)(key ^ 0x80000000);
        return BitConverter.Int32BitsToSingle(bits ^ bits >> 31 & int.MaxValue);
    }

    // The numbers of each group's field, in the unit given: as a known float format gives them when it is one, else as measured.
    private NumberSet[] Fields(int[][] bits, bool offset, int?[] scalers, double[] units, Func<int, string> what)
    {
        const int Some = 300;
        int groups = bits.Length;
        var found = new NumberSet[groups];
        var about = new float[groups];
        var some = new uint[groups][];
        double[] one = AtProbes(_one), two = AtProbes(_two);
        for (int g = 0; g < groups; g++)
        {
            (found[g], some[g], about[g]) = (offset ? NumberSet.Zero : NumberSet.One, [], 1);
            if (bits[g].Length is not (16 or 32))
            {
                continue;
            }

            // Offsets are measured beside the values at rest: with ones about as large.
            float beside = offset && bits[g].Length == 32 ? (float)Math.Max(Math.Abs(one[g]), Math.Abs(two[g])) : 1;
            about[g] = beside > 0 ? beside : 1;
            some[g] = new uint[Some];
            for (int k = 0; k < Some; k++)
            {
                float v = (_random.NextSingle() - 0.5f) * MathF.ScaleB(1, _random.Next(13) - 6) * about[g];
                some[g][k] = bits[g].Length == 32 ? BitConverter.SingleToUInt32Bits(v)
                    : k < 200 ? BitConverter.HalfToUInt16Bits((Half)v) : (uint)(BitConverter.SingleToInt32Bits(v) >> 16 & 0xFFFF);
            }
        }

        var other = new uint[groups][];
        var measured = some.Any(s => s.Length > 0) ? Effects(bits, some, scalers) : [];
        for (int g = 0; g < groups; g++)
        {
            other[g] = [];
            if (some[g].Length > 0 && AsFloats(bits[g], some[g], Of(measured[g], g), about[g]) is { } known)
            {
                found[g] = known;
            }
            else if (bits[g].Length > 16)
            {
                throw Unknown(what(g), bits[g].Length);
            }
            else if (bits[g].Length > 0)
            {
                other[g] = AllPatterns(bits[g].Length);
            }
        }

        if (other.Any(p => p.Length > 0))
        {
            measured = Effects(bits, other, scalers);
            for (int g = 0; g < groups; g++)
            {
                found[g] = other[g].Length > 0 ? Numbers(bits[g], Array.ConvertAll(Of(measured[g], g), v => (float)v), other[g]) : found[g];
            }
        }

        return found;

        double[] Of((double Scale, double Offset)[] effects, int g) => Array.ConvertAll(effects, e => (offset ? e.Offset : e.Scale) / units[g]);
    }

    private static CannotWriteException Unknown(string what, int bits) => new($"{what} takes {bits} bits that are not a float32");

    // The numbers of a field of 16 or 32 bits when they are a known float format's, times a ratio; null when they are not.
    private NumberSet? AsFloats(int[] bits, uint[] some, double[] measured, float about)
    {
        if (bits.Length == 32)
        {
            return Ratio(p => BitConverter.UInt32BitsToSingle(p)) is { } unit ? new NumberSet { Bits = bits, Wide = true, Unit = (float)unit } : null;
        }

        Func<uint, double>[] formats = [p => (double)BitConverter.UInt16BitsToHalf((ushort)p), p => BitConverter.Int32BitsToSingle((int)p << 16)];
        for (int f = 0; f < formats.Length; f++)
        {
            if (Ratio(formats[f]) is { } ratio)
            {
                if (!_formats.TryGetValue((f, ratio), out var numbers))
                {
                    uint[] every = AllPatterns(16);
                    _formats[(f, ratio)] = numbers = Numbers(bits, Array.ConvertAll(every, p => (float)(ratio * formats[f](p))), every);
                }

                return numbers.For(bits);
            }
        }

        return null;

        // How many times the format's numbers the field's are, or null when they are not.
        double? Ratio(Func<uint, double> format)
        {
            double ratio = double.NaN;
            for (int q = 0; q < some.Length; q++)
            {
                double number = format(some[q]), value = measured[q], part = Math.Abs(number) / about;
                if (!double.IsFinite(number) || part > 1e3 || part < (about == 1 ? 1e-3 : 0.1))
                {
                    continue;
                }

                ratio = double.IsNaN(ratio) ? value / number : ratio;
                if (!(Math.Abs(value - ratio * number) <= 2e-5 * Math.Abs(ratio * number)) || ratio == 0)
                {
                    return null;
                }
            }

            float near = MathF.Round((float)ratio * 1024) / 1024;
            return double.IsNaN(ratio) ? null : Math.Abs(near - ratio) < 1e-5 * Math.Abs(ratio) ? near : ratio;
        }
    }

    // A measured ratio as the number it stands for: whole where it may be, else the coarsest fraction of a power of two within
    // a millionth, else as it is.
    private static float Neat(double v)
    {
        for (int parts = 1; parts <= 1024; parts *= 2)
        {
            double whole = Math.Round(v * parts) / parts;
            if (Math.Abs(whole - v) <= 1e-6 * Math.Abs(v))
            {
                return (float)whole;
            }
        }

        double near = Math.Round(v * 1024) / 1024;
        return (float)(Math.Abs(near - v) < 1e-5 * Math.Abs(v) ? near : v);
    }

    private BlockStructure Measured()
    {
        int count = _groups.Count;
        var groups = Codes(out double[] units);

        // The probes at rest, and their levels, so a measured scale is a scale and not a value.
        double[] rest = AtProbes(_one), level = new double[count];
        if (HasOffsets)
        {
            double[] two = AtProbes(_two);
            for (int g = 0; g < count; g++)
            {
                rest[g] -= two[g];
            }
        }

        for (int g = 0; g < count; g++)
        {
            level[g] = rest[g] / units[g];
        }

        double restMultiplier = 1;
        if (_groups.Any(g => g.Scale.Count > 0))
        {
            var own = Fields([.. _groups.Select(g => g.Scale.ToArray())], offset: false, new int?[count], level, ScaleOf);
            var neat = new Dictionary<(float[] Values, double Step), NumberSet>();
            for (int g = 0; g < count; g++)
            {
                if (!own[g].Any)
                {
                    continue;
                }

                // Multipliers are measured in the smallest one's size; the block's scale takes the rest.
                double step = 1;
                if (_blockScale.Length > 0 && !own[g].Wide)
                {
                    step = StepOf(own[g].Values);
                    if (!neat.TryGetValue((own[g].Values, step), out var steps))
                    {
                        neat[(own[g].Values, step)] = steps = Numbers(own[g].Bits, Array.ConvertAll(own[g].Values, v => Neat(v / step)), own[g].Patterns);
                    }

                    own[g] = steps.For(own[g].Bits);
                }

                restMultiplier = g == 0 ? rest[g] / level[g] / step : restMultiplier;
                groups[g] = groups[g].With(scale: own[g]);
            }
        }

        double[] block = new double[count];
        block[0] = level[0] * restMultiplier;
        var scale = _blockScale.Length > 0 ? Fields(Only(0, _blockScale), offset: false, new int?[count], block, _ => BlockScale)[0] : NumberSet.One;
        var offset = NumberSet.Zero;
        var tie = OffsetTie.None;
        if (HasOffsets)
        {
            Offsets(groups, rest, level, restMultiplier, ref offset, ref tie);
        }

        if (tie == OffsetTie.Group && !offset.Any && groups.All(g => g.Offset.Values.Length is > 1 and <= 4 && g.VariantBits.Length == 0))
        {
            OffsetsAsLevels(groups);
            tie = OffsetTie.None;
        }

        var found = new BlockStructure { Values = _values, Bytes = _bytes, Scale = scale, Offset = offset, Groups = groups, Tie = tie };
        double off = Check(found);
        return off < 1e-4 ? found : throw new CannotWriteException("its values are not levels times a scale, with or without an offset, as its bits suggest");

        // The smallest number that is not 0, negative where none is positive.
        static double StepOf(float[] values)
        {
            float least = float.PositiveInfinity;
            bool positive = false;
            foreach (float v in values)
            {
                least = v != 0 ? Math.Min(least, Math.Abs(v)) : least;
                positive |= v > 0;
            }

            return positive ? least : -least;
        }
    }

    private const string BlockScale = "the block's scale";

    private string ScaleOf(int g) => $"the scale of {_groups[g].Positions.Length} values";

    // The offsets' numbers and what they are multiplied by: whether they follow the block's scale, and the group's multiplier.
    private void Offsets(CodeGroup[] groups, double[] rest, double[] level, double restMultiplier, ref NumberSet offset, ref OffsetTie tie)
    {
        bool ofBlock = _blockOffset.Length > 0;
        int first = ofBlock ? 0 : _groups.FindIndex(g => g.Offset.Count > 0);
        if (ofBlock && _groups[first].Offset.Count > 0)
        {
            offset = MultipliedOffsets(groups, first);
            return;
        }

        int[][] fields = ofBlock ? Only(0, _blockOffset) : [.. _groups.Select(g => g.Offset.ToArray())];
        bool byBlock = Follows(first, fields[first], ofGroup: false), byGroup = Follows(first, fields[first], ofGroup: true);
        tie = byBlock && (byGroup || _groups[first].Scale.Count == 0) || !byBlock && byGroup ? OffsetTie.Group : byBlock ? OffsetTie.Block : OffsetTie.None;
        int[] with = [.. Enumerable.Range(0, fields.Length).Where(g => fields[g].Length > 0)];
        NumberSet[] own;
        if (tie == OffsetTie.None)
        {
            double[] units = new double[fields.Length];
            Array.Fill(units, 1);
            own = Fields(fields, offset: true, NeededScalers(with), units, _ => "an offset");
        }
        else if (fields.FirstOrDefault(f => f.Length > 16) is { } wide)
        {
            throw new CannotWriteException($"an offset of {wide.Length} bits is multiplied by the scale");
        }
        else
        {
            own = new NumberSet[fields.Length];
            float[][] shifts = Shifts(fields, AllPatterns(fields), _one, out double[] before);
            foreach (int g in with)
            {
                double by = rest[g] / level[g];
                var multiplier = groups[g].Scale;
                if (tie == OffsetTie.Block && multiplier.Any)
                {
                    int at = Array.IndexOf(multiplier.Patterns, PatternIn(_one, multiplier.Bits));
                    by /= multiplier.Values[at >= 0 ? at : multiplier.Nearest((float)restMultiplier)];
                }

                double from = before[g];
                own[g] = Numbers(fields[g], Array.ConvertAll(shifts[g], v => Neat((v - from) / by)), AllPatterns(fields[g].Length));
            }
        }

        if (ofBlock)
        {
            offset = own[0];
            return;
        }

        foreach (int g in with)
        {
            groups[g] = groups[g].With(offset: own[g]);
        }
    }

    // Each group's probe with every one of its patterns, the groups' at once, and in the block the patterns are put in.
    private float[][] Shifts(int[][] fields, uint[][] patterns, byte[] from, out double[] before)
    {
        int groups = fields.Length;
        before = AtProbes(from);
        float[] probed = Probed(patterns.Max(p => p.Length), (k, block) =>
        {
            from.CopyTo(block);
            for (int g = 0; g < fields.Length; g++)
            {
                if (k < patterns[g].Length)
                {
                    Put(block, fields[g], patterns[g][k]);
                }
            }
        });
        var shifts = new float[groups][];
        for (int g = 0; g < groups; g++)
        {
            shifts[g] = new float[patterns[g].Length];
            for (int k = 0; k < shifts[g].Length; k++)
            {
                shifts[g][k] = probed[k * groups + g];
            }
        }

        return shifts;
    }

    // Whether group g's offset grows with the scale: its own, or the block's.
    private bool Follows(int g, int[] field, bool ofGroup)
    {
        if ((ofGroup ? _groups[g].Scale.Count : _blockScale.Length) == 0 || Scalers([g], own: ofGroup, block: !ofGroup)[g] is not { } scaler)
        {
            return false;
        }

        var some = new uint[40];
        for (int k = 0; k < some.Length; k++)
        {
            uint any = _random.Pattern(Math.Min(field.Length, 31));
            some[k] = field.Length == 32 ? BitConverter.SingleToUInt32Bits(_random.NextSingle() * 4 - 2)
                : field.Length == 16 ? BitConverter.HalfToUInt16Bits((Half)(_random.NextSingle() * 4 - 2)) : any;
        }

        int[][] fields = Only(g, field);
        double[] plain = Moved(_one, some);
        uint pattern = 0;
        double far = 0;
        for (int k = 0; k < some.Length; k++)
        {
            if (Math.Abs(plain[k]) > Math.Abs(far))
            {
                (far, pattern) = (plain[k], some[k]);
            }
        }

        byte[] other = [.. _one];
        Flip(other, scaler);
        double still = Moved(_one, [pattern])[0], scaled = Moved(other, [pattern])[0];
        return Math.Abs(scaled - still) > 0.02 * Math.Abs(still);

        double[] Moved(byte[] from, uint[] patterns)
        {
            var all = Array.ConvertAll(fields, f => f.Length > 0 ? patterns : []);
            float[] shifts = Shifts(fields, all, from, out double[] before)[g];
            return Array.ConvertAll(shifts, v => v - before[g]);
        }
    }

    // Two fields multiplied, the block's offset and each group's: the groups' are measured with the block's far from 0, then
    // the block's at a group's smallest step.
    private NumberSet MultipliedOffsets(CodeGroup[] groups, int first)
    {
        const int Some = 2000;
        if (_groups.FirstOrDefault(g => g.Offset.Count > 16) is { } wide)
        {
            throw new CannotWriteException($"an offset of {wide.Offset.Count} bits is multiplied by the block's");
        }

        int[] of = [.. _groups[first].Offset];
        byte[] savedOne = [.. _one], savedTwo = [.. _two];

        // Each number of the block's with a few of the group's, the first of them none.
        var steps = new List<uint>();
        for (int k = 1; k < 1 << of.Length; k += Math.Max(1, (1 << of.Length) / 5))
        {
            steps.Add((uint)k);
        }

        var some = new uint[Some];
        for (int q = 0; q < Some; q++)
        {
            some[q] = _random.Pattern(Math.Min(31, _blockOffset.Length));
        }

        int each = steps.Count + 1;
        float[] probed = Probed(Some * each, (k, block) =>
        {
            _one.CopyTo(block);
            Put(block, _blockOffset, some[k / each]);
            if (k % each > 0)
            {
                Put(block, of, steps[k % each - 1]);
            }
        });
        uint far = 0, stepPattern = 0;
        double most = 0;
        for (int q = 0; q < Some; q++)
        {
            double by = 0, before = probed[q * each * groups.Length + first];
            for (int k = 1; k < each; k++)
            {
                by = Math.Max(by, Math.Abs(probed[(q * each + k) * groups.Length + first] - before));
            }

            if (double.IsFinite(by) && by > most && by < 1e20)
            {
                (most, far) = (by, some[q]);
            }
        }

        Put(_one, _blockOffset, far);
        Put(_two, _blockOffset, far);
        int[][] fields = [.. _groups.Select(g => g.Offset.ToArray())];
        uint[][] patterns = Array.ConvertAll(fields, f => AllPatterns(f.Length));
        float[][] shifted = Shifts(fields, patterns, _one, out double[] from);
        for (int g = 0; g < groups.Length; g++)
        {
            double[] shifts = Array.ConvertAll(shifted[g], v => v - from[g]);
            double step = double.MaxValue;
            foreach (double shift in shifts)
            {
                step = Math.Abs(shift) > most * 1e-4 ? Math.Min(step, Math.Abs(shift)) : step;
            }

            int at = Array.FindIndex(shifts, a => Math.Abs(Math.Abs(a) - step) < 1e-3 * step);
            if (at < 0)
            {
                throw new CannotWriteException($"the offset of {_groups[g].Positions.Length} values does not grow with the block's");
            }

            stepPattern = g == 0 || g == first ? patterns[g][at] : stepPattern;
            groups[g] = groups[g].With(offset: Numbers(fields[g], Array.ConvertAll(shifts, a => Neat(a / shifts[at])), patterns[g]));
        }

        savedOne.CopyTo(_one, 0);
        savedTwo.CopyTo(_two, 0);
        Put(_one, of, stepPattern);
        Put(_two, of, stepPattern);
        double[] units = new double[groups.Length];
        Array.Fill(units, 1);
        var offset = Fields(Only(first, _blockOffset), offset: true, NeededScalers([first]), units, _ => "the block's offset")[first];
        savedOne.CopyTo(_one, 0);
        savedTwo.CopyTo(_two, 0);
        return offset;
    }

    // A few offsets that follow the scale are as many sets of levels: tried one by one.
    private static void OffsetsAsLevels(CodeGroup[] groups)
    {
        var moved = new Dictionary<(CodeBook, float), CodeBook>();
        for (int g = 0; g < groups.Length; g++)
        {
            var o = groups[g].Offset;
            float[] by = [.. Enumerable.Range(0, 1 << o.Bits.Length).Select(v => o.Values[Math.Max(0, Array.IndexOf(o.Patterns, (uint)v))])];
            groups[g] = new CodeGroup
            {
                Positions = groups[g].Positions, Scale = groups[g].Scale, VariantBits = o.Bits,
                Scopes = [.. groups[g].Scopes.Select(c => new CodeScope
                {
                    Positions = c.Positions, SignBits = c.SignBits, Signs = c.Signs, SignPatterns = c.SignPatterns,
                    Units = [.. c.Units.Select(u => new CodeUnit { Positions = u.Positions, Bits = u.Bits, Books = [.. by.Select(d => Moved(u.Books[0], d))] })],
                })],
            };
        }

        CodeBook Moved(CodeBook book, float by) => moved.TryGetValue((book, by), out var same) ? same
            : moved[(book, by)] = new CodeBook { Size = book.Size, Count = book.Count, Levels = [.. book.Levels.Select(x => x + by)], Patterns = book.Patterns };
    }
}
