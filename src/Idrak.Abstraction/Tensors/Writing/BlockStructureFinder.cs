// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Abstraction;

// Finds how a type's blocks are made (BlockStructure) from its decoder alone, by decoding made-up blocks: which values each bit
// changes, what the bits shared by several values do to them (scale them, shift them, or choose among sets of levels), then
// the numbers every field can hold and the levels every code gives. What was found is checked against the decoder on random
// blocks; a draw that missed something is taken again. The draws start from a fixed seed, so a type has one structure on every
// machine. A few milliseconds for most types, once for each.
internal sealed class BlockStructureFinder
{
    private const int Draws = 4;

    private const int PoolBlocks = 64;

    private readonly int _values, _bytes, _bits;
    private readonly ElementDecoder _decode;
    private readonly Random _random;

    // Random blocks, decoded some at a time.
    private readonly byte[] _pool;
    private readonly float[] _poolValues;
    private int _next = PoolBlocks;

    // For each bit: the values it changes, by how much at most (a part of the block's largest value), whether it only turns signs.
    private readonly BigInteger[] _reach;
    private readonly double[] _weight;
    private readonly bool[] _turns;

    // The block as it was taken apart: its own bits, and its groups.
    private int[] _blockScale = [], _blockOffset = [];
    private List<Part> _groups = [];

    // The block everything is measured from, and it with each group's codes at two settings that give its probe value two
    // values; the offset it has where no offset can be 0.
    private byte[] _rest = [], _one = [], _two = [];
    private int[] _probe = [];
    private double _unmoved;

    private BlockStructureFinder(int values, int bytes, ElementDecoder decode, int seed)
    {
        (_values, _bytes, _bits, _decode, _random) = (values, bytes, 8 * bytes, decode, new Random(seed));
        (_pool, _poolValues) = (new byte[PoolBlocks * bytes], new float[PoolBlocks * values]);
        (_reach, _weight, _turns) = (new BigInteger[_bits], new double[_bits], new bool[_bits]);
        Array.Fill(_turns, true);
    }

    // A part of a block: the values it decides and its bits, sorted by what they do to all of its values.
    private sealed class Part
    {
        public required BigInteger Set { get; init; }

        public required int[] Positions { get; init; }

        public List<int> Bits { get; init; } = [];

        public List<int> Scale { get; } = [];

        public List<int> Offset { get; } = [];

        public List<int> Variant { get; } = [];

        public List<Part> Inner { get; init; } = [];

        // One code (or codes with signs apart), with nothing shared to find inside.
        public bool IsUnit { get; set; }

        public Part AsUnit()
        {
            Scale.Clear();
            Offset.Clear();
            Variant.Clear();
            IsUnit = true;
            return this;
        }
    }

    private enum Effect
    {
        None,
        Scales,
        Shifts,
        Other,
    }

    /// <summary>The structure of blocks of <paramref name="values"/> values in <paramref name="bytes"/> bytes.</summary>
    /// <exception cref="CannotWriteException">Its blocks are made in a way the general method does not know: the message says which.</exception>
    public static BlockStructure Find(int values, int bytes, ElementDecoder decode)
    {
        if (values == 1 && bytes > 2)
        {
            throw new CannotWriteException($"one value of {8 * bytes} bits is stored exactly, not searched for: it needs a conversion of its own");
        }

        for (int draw = 0; ; draw++)
        {
            try
            {
                return new BlockStructureFinder(values, bytes, decode, 1 + 1000 * draw).Look();
            }
            catch (CannotWriteException) when (draw < Draws - 1)
            {
            }
        }
    }

    private BlockStructure Look()
    {
        FindReach();
        TakeApart();
        FindRest();
        if (HasOffsets)
        {
            RestOffsets();
        }

        Probe();
        return Measured();
    }

    private bool HasOffsets => _blockOffset.Length > 0 || _groups.Any(g => g.Offset.Count > 0);

    private static bool Get(ReadOnlySpan<byte> block, int bit) => (block[bit >> 3] >> (bit & 7) & 1) != 0;

    private static void Set(Span<byte> block, int bit, bool value)
    {
        if (value)
        {
            block[bit >> 3] |= (byte)(1 << (bit & 7));
        }
        else
        {
            block[bit >> 3] &= (byte)~(1 << (bit & 7));
        }
    }

    private static void Flip(Span<byte> block, int bit) => block[bit >> 3] ^= (byte)(1 << (bit & 7));

    private static void Put(Span<byte> block, IReadOnlyList<int> bits, uint pattern)
    {
        for (int i = 0; i < bits.Count; i++)
        {
            Set(block, bits[i], (pattern >> i & 1) != 0);
        }
    }

    private static uint PatternIn(ReadOnlySpan<byte> block, IReadOnlyList<int> bits)
    {
        uint pattern = 0;
        for (int i = 0; i < bits.Count; i++)
        {
            pattern |= Get(block, bits[i]) ? 1u << i : 0;
        }

        return pattern;
    }

    private static uint[] AllPatterns(int bits) => [.. Enumerable.Range(0, 1 << bits).Select(k => (uint)k)];

    private Span<byte> Block(byte[] blocks, int k) => blocks.AsSpan(k * _bytes, _bytes);

    private void Decode(byte[] blocks, float[] values, int count) => _decode(blocks.AsSpan(0, count * _bytes), values.AsSpan(0, count * _values));

    private float[] Decoded(byte[] block)
    {
        var values = new float[_values];
        _decode(block, values);
        return values;
    }

    // Values that are finite, not all 0 and of a usual size.
    private static bool Usable(ReadOnlySpan<float> values)
    {
        float most = 0;
        foreach (float v in values)
        {
            if (!float.IsFinite(v))
            {
                return false;
            }

            most = Math.Max(most, Math.Abs(v));
        }

        return most is > 1e-25f and < 1e25f;
    }

    private byte[] Fresh()
    {
        for (int tries = 0; tries < 20000; tries++, _next++)
        {
            if (_next == PoolBlocks)
            {
                _random.NextBytes(_pool);
                Decode(_pool, _poolValues, PoolBlocks);
                _next = 0;
            }

            if (Usable(_poolValues.AsSpan(_next * _values, _values)))
            {
                return Block(_pool, _next++).ToArray();
            }
        }

        throw new CannotWriteException("no random block of it decodes to values of a usual size");
    }

    private int[] Members(BigInteger set)
    {
        var members = new List<int>();
        for (int i = 0; i < _values; i++)
        {
            if (Holds(set, i))
            {
                members.Add(i);
            }
        }

        return [.. members];
    }

    private static bool Holds(BigInteger set, int value) => !((set >> value) & 1).IsZero;

    // --- 1. The values each bit changes, and whether it only ever turns their signs.
    private void FindReach()
    {
        var blocks = new byte[(_bits + 1) * _bytes];
        var decoded = new float[(_bits + 1) * _values];
        for (int round = 0; round < 16; round++)
        {
            byte[] block = Fresh();
            for (int t = 0; t <= _bits; t++)
            {
                block.CopyTo(blocks, t * _bytes);
                if (t < _bits)
                {
                    Flip(Block(blocks, t), t);
                }
            }

            Decode(blocks, decoded, _bits + 1);
            var before = decoded.AsSpan(_bits * _values, _values);
            float most = 0;
            foreach (float v in before)
            {
                most = Math.Max(most, Math.Abs(v));
            }

            for (int t = 0; t < _bits; t++)
            {
                var after = decoded.AsSpan(t * _values, _values);
                for (int i = 0; i < _values; i++)
                {
                    if (before[i] == after[i] || float.IsNaN(before[i]) && float.IsNaN(after[i]))
                    {
                        continue;
                    }

                    double by = Math.Abs((double)after[i] - before[i]) / most;
                    _reach[t] |= BigInteger.One << i;
                    _weight[t] = Math.Max(_weight[t], double.IsFinite(by) ? by : 1);
                    _turns[t] &= after[i] == -before[i];
                }
            }
        }

        // The last bits of a wide float change so little that some values, or all, were never seen to move: they go with the
        // bit above, which weighs about twice as much.
        for (int t = _bits - 2; t >= 0; t--)
        {
            if (_weight[t + 1] is > 0 and < 1e-3 && _weight[t] < _weight[t + 1] && (_values == 1 || !_reach[t + 1].IsPowerOfTwo))
            {
                _reach[t] |= _reach[t + 1];
                _weight[t] = _weight[t] == 0 ? _weight[t + 1] / 2 : _weight[t];
            }
        }
    }

    // `bits` as parts that share no value within `within`, in the order of their first values.
    private List<(BigInteger Set, List<int> Bits)> Parts(IEnumerable<int> bits, BigInteger within)
    {
        var parts = new List<(BigInteger Set, List<int> Bits)>();
        foreach (int t in bits)
        {
            var set = _reach[t] & within;
            if (set.IsZero)
            {
                continue;
            }

            var own = new List<int> { t };
            for (int k = parts.Count - 1; k >= 0; k--)
            {
                if (!(parts[k].Set & set).IsZero)
                {
                    set |= parts[k].Set;
                    own.AddRange(parts[k].Bits);
                    parts.RemoveAt(k);
                }
            }

            own.Sort();
            parts.Add((set, own));
        }

        return [.. parts.OrderBy(p => Members(p.Set)[0])];
    }

    // --- 2. What a bit does to sets of values when everything finer changes: the same line z = r y + m for all of a set, or
    // not. Sets with shared bits of their own (an offset each) get a line each, with the same r.
    private Effect EffectOf(int bit, int[][] sets, int[] finer)
    {
        const int Settings = 6, Each = 6;
        var blocks = new byte[2 * Settings * Each * _bytes];
        var decoded = new float[2 * Settings * Each * _values];
        bool scales = false, shifts = false;
        int seen = 0;
        for (int tries = 0; tries < 16 && seen < 4; tries++)
        {
            for (int s = 0; s < Settings; s++)
            {
                byte[] block = Fresh();
                for (int d = 0; d < Each; d++)
                {
                    var before = Block(blocks, 2 * (s * Each + d));
                    block.CopyTo(before);
                    if (d > 0)
                    {
                        foreach (int t in finer)
                        {
                            Set(before, t, _random.Next(2) == 1);
                        }
                    }

                    var after = Block(blocks, 2 * (s * Each + d) + 1);
                    before.CopyTo(after);
                    Flip(after, bit);
                }
            }

            Decode(blocks, decoded, 2 * Settings * Each);
            for (int s = 0; s < Settings; s++)
            {
                double ratio = double.NaN;
                bool any = false;
                foreach (int[] set in sets)
                {
                    if (!Line(s, set, out double r, out double m, out double size, out bool same))
                    {
                        if (double.IsNaN(r))
                        {
                            continue;                                        // nothing to draw a line by
                        }

                        return Effect.Other;
                    }

                    if (same)
                    {
                        any |= m != 0;
                        shifts |= m != 0;
                        continue;
                    }

                    if (!double.IsNaN(ratio) && Math.Abs(r - ratio) > 2e-4 * Math.Abs(ratio))
                    {
                        return Effect.Other;
                    }

                    ratio = r;
                    if (Math.Abs(r - 1) > 1e-4)
                    {
                        any = scales = true;
                    }
                    else if (Math.Abs(m) > 1e-5 * size)
                    {
                        any = shifts = true;
                    }
                }

                seen += any ? 1 : 0;
            }
        }

        return scales ? Effect.Scales : shifts ? Effect.Shifts : Effect.None;

        // The line through what the bit does to `set` in setting s. False with a ratio when the values are on none, false with
        // none when they say nothing. `same`: all moved by the same m, even far more than the values (0 when not at all).
        bool Line(int s, int[] set, out double r, out double m, out double size, out bool same)
        {
            float low = float.MaxValue, high = float.MinValue, atLow = 0, atHigh = 0, most = 0, mostAfter = 0;
            (r, m, size, same) = (double.NaN, 0, 0, false);
            for (int d = 0; d < Each; d++)
            {
                foreach (int i in set)
                {
                    float y = decoded[2 * (s * Each + d) * _values + i], z = decoded[(2 * (s * Each + d) + 1) * _values + i];
                    if (!float.IsFinite(y) || !float.IsFinite(z))
                    {
                        return false;
                    }

                    (low, atLow) = y < low ? (y, z) : (low, atLow);
                    (high, atHigh) = y > high ? (y, z) : (high, atHigh);
                    (most, mostAfter) = (Math.Max(most, Math.Abs(y)), Math.Max(mostAfter, Math.Abs(z)));
                }
            }

            if (Math.Max(most, mostAfter) < 1e-28f)
            {
                return false;
            }

            double by = (double)atLow - low, both = (double)most + mostAfter;
            same = high - low > 1e-4 * both && All((y, z) => Math.Abs((double)z - y - by) <= 1e-6 * both);
            if (same)
            {
                m = Math.Abs(by) > 1e-5 * both ? by : 0;
                r = 1;
                return true;
            }

            if (!(high - low > 0.02f * most) || !(Math.Abs(atHigh - atLow) > 0.02f * mostAfter))
            {
                return false;
            }

            double slope = ((double)atHigh - atLow) / ((double)high - low), from = atLow - slope * low, whole = mostAfter + Math.Abs(from) + Math.Abs(slope) * most;
            (r, m, size) = (slope, from, whole);
            return All((y, z) => !(Math.Abs(slope * y + from - z) > 3e-6 * whole));

            bool All(Func<float, float, bool> holds)
            {
                for (int d = 0; d < Each; d++)
                {
                    foreach (int i in set)
                    {
                        if (!holds(decoded[2 * (s * Each + d) * _values + i], decoded[(2 * (s * Each + d) + 1) * _values + i]))
                        {
                            return false;
                        }
                    }
                }

                return true;
            }
        }
    }

    // --- 3. The block taken apart: what all of it shares, then its parts, each the same way, down to single codes.
    private void TakeApart()
    {
        var all = (BigInteger.One << _values) - 1;
        var root = Take(all, [.. Enumerable.Range(0, _bits).Where(t => !_reach[t].IsZero)]);
        Settle(root, root);
        if (root.IsUnit)
        {
            root = new Part { Set = all, Positions = Members(all), Inner = { root } };
        }

        _groups = root.Inner.All(p => p.IsUnit) ? [new Part { Set = all, Positions = root.Positions, Inner = root.Inner }] : root.Inner;
        if (_groups.Any(g => g.Inner.Any(p => !p.IsUnit)))
        {
            throw new CannotWriteException("its scales or offsets are shared at three levels or more, or a value follows from another value's code");
        }

        for (int g = 0; g < _groups.Count; g++)
        {
            if (_groups[g].IsUnit)
            {
                _groups[g] = new Part { Set = _groups[g].Set, Positions = _groups[g].Positions, Inner = { _groups[g] } };
            }
        }

        // Values no bit changes: a code of no bits.
        var covered = _groups.Aggregate(BigInteger.Zero, (a, g) => a | g.Inner.Aggregate(BigInteger.Zero, (b, u) => b | u.Set));
        if (covered != all && _groups.Count == 1)
        {
            foreach (int i in Members(all & ~covered))
            {
                _groups[0].Inner.Add(new Part { Set = BigInteger.One << i, Positions = [i], IsUnit = true });
            }
        }

        if (root.Variant.Count > 0 && _groups.Count > 1)
        {
            throw new CannotWriteException($"{root.Variant.Count} bits shared by the whole block neither scale nor shift it");
        }

        _groups[0].Variant.AddRange(root.Variant);
        (_blockScale, _blockOffset) = ([.. root.Scale], [.. root.Offset]);
    }

    private Part Take(BigInteger set, List<int> bits)
    {
        var part = new Part { Set = set, Positions = Members(set), Bits = bits };
        if (part.Positions.Length == 1)
        {
            return part.AsUnit();
        }

        int[] whole = [.. bits.Where(t => _reach[t] == set)], finer = [.. bits.Except(whole)];
        var parts = Parts(finer, set);
        if (parts.Count == 0 || parts.Count == 1 && parts[0].Set == set)
        {
            return part.AsUnit();                                            // nothing finer than the set itself: one code for all of it
        }

        // Parts of several values with bits of their own for all their values may have an offset each: those bits rest while a
        // line is drawn.
        bool apart = parts.Count > 1 && parts.All(p => Members(p.Set).Length > 1);
        int[][] sets = apart ? [.. parts.Select(p => Members(p.Set))] : [part.Positions];
        int[] vary = apart ? [.. parts.SelectMany(p => p.Bits.Where(t => _reach[t] != p.Set))] : finer;

        // A bit too light to be told (the last ones of a wide float) belongs to the number the bit above it belongs to.
        var above = Effect.None;
        int last = -1;
        for (int j = whole.Length - 1; j >= 0; j--)
        {
            int t = whole[j];
            var effect = EffectOf(t, sets, vary);
            if (last == t + 1 && (effect == Effect.None || _weight[t] < 1e-3 && above != Effect.Other))
            {
                effect = above;
            }

            (above, last) = (effect, t);
            (effect switch { Effect.Scales => part.Scale, Effect.Shifts => part.Offset, _ => part.Variant }).Insert(0, t);
        }

        if (part.Variant.Count > 0 && (parts.Count == 1 || part.Variant.Count > 6) && bits.Count <= 24)
        {
            return part.AsUnit();
        }

        if (part.Variant.Count > 6)
        {
            throw new CannotWriteException($"{part.Variant.Count} bits shared by {part.Positions.Length} values neither scale nor shift them");
        }

        foreach (var (inner, own) in parts)
        {
            part.Inner.Add(Take(inner, own));
        }

        return part;
    }

    // A part whose own bits only select a code (no scale, no offset) is one code, whatever its inner parts look like: signs
    // over several of them join them.
    private static void Settle(Part part, Part root)
    {
        foreach (var inner in part.Inner)
        {
            Settle(inner, root);
        }

        if (part != root && !part.IsUnit && part.Scale.Count + part.Offset.Count == 0)
        {
            part.AsUnit().Inner.Clear();
        }
    }

    // --- 4. A block to measure from: every group with values that differ, bits never seen to matter 0, and offsets 0 where
    // there are any.
    private void FindRest()
    {
        float best = -1;
        for (int k = 0; k < 200; k++)
        {
            byte[] block = Fresh();
            for (int t = 0; t < _bits; t++)
            {
                if (_reach[t].IsZero)
                {
                    Set(block, t, false);
                }
            }

            float[] values = Decoded(block);
            if (!Usable(values))
            {
                continue;
            }

            float worst = float.MaxValue;
            foreach (var g in _groups)
            {
                float low = g.Positions.Min(i => values[i]), high = g.Positions.Max(i => values[i]), most = Math.Max(Math.Abs(low), Math.Abs(high));
                worst = Math.Min(worst, most <= 0 ? 0 : g.Positions.Length > 1 ? (high - low) / most : 1);
            }

            if (worst > best)
            {
                (best, _rest) = (worst, block);
            }
        }
    }

    // Each group's probe: one value, and two settings of its codes that give it two values, for any scale and offset. `_one`
    // gives the larger magnitude.
    private void Probe()
    {
        const int Settings = 256;
        _probe = new int[_groups.Count];
        (_one, _two) = ([.. _rest], [.. _rest]);
        var blocks = new byte[Settings * _bytes];
        for (int q = 0; q < Settings; q++)
        {
            var block = Block(blocks, q);
            _rest.CopyTo(block);
            foreach (int t in _groups.SelectMany(g => g.Inner).SelectMany(u => u.Bits))
            {
                Set(block, t, _random.Next(2) == 1);
            }
        }

        var values = new float[Settings * _values];
        Decode(blocks, values, Settings);
        for (int g = 0; g < _groups.Count; g++)
        {
            int high = 0, low = 0;
            float most = -1;
            _probe[g] = _groups[g].Positions[0];
            foreach (int i in _groups[g].Positions)
            {
                int h = 0, l = 0;
                for (int q = 0; q < Settings; q++)
                {
                    float v = values[q * _values + i];
                    if (float.IsFinite(v))
                    {
                        h = v > values[h * _values + i] ? q : h;
                        l = v < values[l * _values + i] ? q : l;
                    }
                }

                if (values[h * _values + i] - values[l * _values + i] > most * 1.0001f)
                {
                    (most, _probe[g], high, low) = (values[h * _values + i] - values[l * _values + i], i, h, l);
                }
            }

            if (Math.Abs(values[low * _values + _probe[g]]) > Math.Abs(values[high * _values + _probe[g]]))
            {
                (high, low) = (low, high);
            }

            foreach (int t in _groups[g].Inner.SelectMany(u => u.Bits))
            {
                Set(_one, t, Get(Block(blocks, high), t));
                Set(_two, t, Get(Block(blocks, low), t));
            }
        }
    }

    // A field's effect for each of its patterns at group g: the scale (from the two settings' difference) and the offset, which
    // is what stays when the scale changes: y = s L + m at two scales, the other made by flipping the bit `scaler`.
    private (double Scale, double Offset)[] Effects(int[] field, int g, uint[] patterns, int? scaler)
    {
        const int Chunk = 512;
        var result = new (double, double)[patterns.Length];
        var blocks = new byte[4 * Chunk * _bytes];
        var values = new float[4 * Chunk * _values];
        bool offsets = HasOffsets;
        for (int first = 0; first < patterns.Length; first += Chunk)
        {
            int count = Math.Min(Chunk, patterns.Length - first);
            for (int k = 0; k < count; k++)
            {
                for (int w = 0; w < 4; w++)
                {
                    var block = Block(blocks, 4 * k + w);
                    ((w & 1) == 0 ? _one : _two).CopyTo(block);
                    if (w >= 2 && scaler is { } bit)
                    {
                        Flip(block, bit);
                    }

                    Put(block, field, patterns[first + k]);
                }
            }

            Decode(blocks, values, 4 * count);
            for (int k = 0; k < count; k++)
            {
                double At(int w) => values[(4 * k + w) * _values + _probe[g]];
                double s = offsets ? At(0) - At(1) : At(0), m = 0;
                if (scaler is not null && offsets)
                {
                    double r = (At(2) - At(3)) / (At(0) - At(1));
                    m = (At(2) - r * At(0)) / (1 - r);
                }

                result[first + k] = (s, m);
            }
        }

        return result;
    }

    // A bit that scales group g by a factor far from 1, to take scale and offset apart by.
    private int? Scaler(int g, IEnumerable<int> bits)
    {
        foreach (int t in bits.Reverse())
        {
            int i = _probe[g];
            double before = (double)Decoded(_one)[i] - Decoded(_two)[i];
            Flip(_one, t);
            Flip(_two, t);
            double ratio = ((double)Decoded(_one)[i] - Decoded(_two)[i]) / before;
            Flip(_one, t);
            Flip(_two, t);
            if (double.IsFinite(ratio) && Math.Abs(ratio) is > 0.2 and < 5 && Math.Abs(ratio - 1) > 0.05)
            {
                return t;
            }
        }

        return null;
    }

    private int NeededScaler(int g) => Scaler(g, [.. _blockScale, .. _groups[g].Scale]) ?? throw new CannotWriteException("nothing in it takes its scale and its offset apart");

    // Offsets 0 at rest: the groups', then the block's, each at the number nearest 0 (or its bits all 0, for wide ones).
    private void RestOffsets()
    {
        for (int pass = 0; pass < 2; pass++)
        {
            Probe();
            int first = _groups.FindIndex(g => g.Offset.Count > 0);
            if (_blockOffset.Length > 0 && first >= 0)
            {
                uint about = OffsetOfValuesSize(first);
                Put(_rest, _blockOffset, about);
                Put(_one, _blockOffset, about);
                Put(_two, _blockOffset, about);
            }

            for (int g = 0; g < _groups.Count; g++)
            {
                if (_groups[g].Offset is { Count: > 0 and <= 16 } field)
                {
                    int[] bits = [.. field];
                    var scaler = Scaler(g, [.. _blockScale, .. _groups[g].Scale]);
                    int least = Least(Effects(bits, g, AllPatterns(bits.Length), scaler), g, out _);
                    Put(_rest, bits, scaler is not null && least >= 0 ? (uint)least : 0);
                }
            }

            if (_blockOffset.Length > 0 && first < 0)
            {
                uint least = 0;
                if (_blockOffset.Length <= 16 && Scaler(0, _blockScale) is { } scaler)
                {
                    var effects = Effects(_blockOffset, 0, AllPatterns(_blockOffset.Length), scaler);
                    int found = Least(effects, 0, out bool isZero);
                    least = (uint)Math.Max(0, found);
                    _unmoved = found >= 0 && !isZero ? effects[found].Offset : 0;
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

        // The pattern whose offset is nearest 0, or -1; whether that is as good as 0 (the first such is taken).
        int Least((double Scale, double Offset)[] effects, int g, out bool isZero)
        {
            int best = -1;
            double low = double.MaxValue, noise = 1e-5 * (Math.Abs(Decoded(_one)[_probe[g]]) + Math.Abs(Decoded(_two)[_probe[g]]));
            for (int k = 0; k < effects.Length && low > noise; k++)
            {
                double size = Math.Abs(effects[k].Offset);
                if (double.IsFinite(size) && size < low)
                {
                    (low, best) = (size, k);
                }
            }

            isZero = low <= noise;
            return best;
        }
    }

    // The block's offset number that makes a step of group g's offset about as large as the values, so that the group's 0
    // stands out.
    private uint OffsetOfValuesSize(int g)
    {
        const int Some = 1024;
        int[] field = [.. _groups[g].Offset];
        int at = _probe[g];
        var blocks = new byte[2 * Some * _bytes];
        var values = new float[2 * Some * _values];
        var patterns = new uint[Some];
        double size = Math.Abs((double)Decoded(_one)[at] - Decoded(_two)[at]), nearest = double.MaxValue;
        for (int q = 0; q < Some; q++)
        {
            patterns[q] = (uint)_random.NextInt64(1L << Math.Min(31, _blockOffset.Length));
            for (int w = 0; w < 2; w++)
            {
                var block = Block(blocks, 2 * q + w);
                _rest.CopyTo(block);
                Put(block, _blockOffset, patterns[q]);
                Put(block, field, w == 0 ? 0 : (1u << field.Length) - 1);
            }
        }

        Decode(blocks, values, 2 * Some);
        uint found = 0;
        for (int q = 0; q < Some; q++)
        {
            double by = Math.Abs((double)values[(2 * q + 1) * _values + at] - values[2 * q * _values + at]), away = Math.Max(by / size, size / by);
            if (away < nearest)
            {
                (nearest, found) = (away, patterns[q]);
            }
        }

        return found;
    }

    // --- 5. The numbers of every field, and the levels of every code.
    private static NumberSet Numbers(int[] bits, IEnumerable<double> values, uint[] patterns)
    {
        var kept = new List<(float Value, uint Pattern)>();
        foreach (var number in values.Select((v, k) => (Value: (float)v + 0f, Pattern: patterns[k])).Where(a => float.IsFinite(a.Value)).OrderBy(a => a.Value).ThenBy(a => a.Pattern))
        {
            if (kept.Count == 0 || number.Value != kept[^1].Value)
            {
                kept.Add(number);
            }
        }

        return new NumberSet { Bits = bits, Values = [.. kept.Select(a => a.Value)], Patterns = [.. kept.Select(a => a.Pattern)] }.Shaped();
    }

    // The numbers of the field `bits`, in the unit given: as a known float format gives them when it is one, else as measured.
    private NumberSet Field(int[] bits, int g, bool offset, int? scaler, double unit, string what)
    {
        double Of((double Scale, double Offset) effect) => (offset ? effect.Offset : effect.Scale) / unit;
        if (bits.Length is 16 or 32 && AsFloats() is { } known)
        {
            return known;
        }

        if (bits.Length > 16)
        {
            throw new CannotWriteException($"{what} takes {bits.Length} bits that are not a float32");
        }

        uint[] patterns = AllPatterns(bits.Length);
        return Numbers(bits, Effects(bits, g, patterns, scaler).Select(Of), patterns);

        NumberSet? AsFloats()
        {
            // Offsets are measured beside the values at rest: with ones about as large.
            float about = offset && bits.Length == 32 ? Math.Max(Math.Abs(Decoded(_one)[_probe[g]]), Math.Abs(Decoded(_two)[_probe[g]])) : 1;
            about = about > 0 ? about : 1;
            var some = new uint[300];
            for (int k = 0; k < some.Length; k++)
            {
                float v = (_random.NextSingle() - 0.5f) * MathF.ScaleB(1, _random.Next(-6, 7)) * about;
                some[k] = bits.Length == 32 ? BitConverter.SingleToUInt32Bits(v)
                    : k < 200 ? BitConverter.HalfToUInt16Bits((Half)v) : (uint)(BitConverter.SingleToInt32Bits(v) >> 16 & 0xFFFF);
            }

            var measured = Effects(bits, g, some, scaler);
            if (bits.Length == 32)
            {
                return Ratio(p => BitConverter.UInt32BitsToSingle(p)) is { } unitOf32 ? new NumberSet { Bits = bits, Wide = true, Unit = (float)unitOf32 } : null;
            }

            uint[] every = AllPatterns(16);
            foreach (var format in (Func<uint, double>[])[p => (double)BitConverter.UInt16BitsToHalf((ushort)p), p => BitConverter.Int32BitsToSingle((int)p << 16)])
            {
                if (Ratio(format) is { } ratio)
                {
                    return Numbers(bits, every.Select(p => ratio * format(p)), every);
                }
            }

            return null;

            // How many times the format's numbers the field's are, or null when they are not.
            double? Ratio(Func<uint, double> format)
            {
                double ratio = double.NaN;
                for (int q = 0; q < some.Length; q++)
                {
                    double number = format(some[q]), value = Of(measured[q]), part = Math.Abs(number) / about;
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

    private double AtRest(int g) => HasOffsets ? (double)Decoded(_one)[_probe[g]] - Decoded(_two)[_probe[g]] : Decoded(_one)[_probe[g]];

    private BlockStructure Measured()
    {
        int count = _groups.Count;
        var groups = new CodeGroup[count];
        var level = new double[count];                                       // the probe's, so a measured scale is a scale and not a value
        for (int g = 0; g < count; g++)
        {
            groups[g] = Codes(g, out double unit);
            level[g] = AtRest(g) / unit;
        }

        double restMultiplier = 1;
        for (int g = 0; g < count; g++)
        {
            int[] bits = [.. _groups[g].Scale];
            if (bits.Length == 0)
            {
                continue;
            }

            // Multipliers are measured in the smallest one's size; the block's scale takes the rest.
            var own = Field(bits, g, offset: false, null, level[g], $"the scale of {_groups[g].Positions.Length} values");
            double step = 1;
            if (_blockScale.Length > 0 && !own.Wide)
            {
                step = own.Values.Where(v => v != 0).Min(MathF.Abs) * (own.Values.All(v => v <= 0) ? -1.0 : 1);
                own = Numbers(own.Bits, own.Values.Select(v => (double)Neat(v / step)), own.Patterns);
            }

            restMultiplier = g == 0 ? AtRest(g) / level[g] / step : restMultiplier;
            groups[g] = groups[g].With(scale: own);
        }

        var scale = _blockScale.Length > 0 ? Field(_blockScale, 0, offset: false, null, level[0] * restMultiplier, "the block's scale") : NumberSet.One;
        var offset = NumberSet.Zero;
        var tie = OffsetTie.None;
        if (HasOffsets)
        {
            Offsets(groups, level, restMultiplier, ref offset, ref tie);
        }

        if (tie == OffsetTie.Group && !offset.Any && groups.All(g => g.Offset.Values.Length is > 1 and <= 4 && g.VariantBits.Length == 0))
        {
            OffsetsAsLevels(groups);
            tie = OffsetTie.None;
        }

        var found = new BlockStructure { Values = _values, Bytes = _bytes, Scale = scale, Offset = offset, Groups = groups, Tie = tie };
        double off = Check(found);
        return off < 1e-4 ? found : throw new CannotWriteException("its values are not levels times a scale, with or without an offset, as its bits suggest");
    }

    // Group g's codes: every pattern of every one of them, all at once, in the smallest level's size.
    private CodeGroup Codes(int g, out double unit)
    {
        var group = _groups[g];
        int[] variantBits = [.. group.Variant];
        int variants = 1 << variantBits.Length, size = group.Positions.Length;
        var scopes = group.Inner.Select(u =>
        {
            int[] signs = u.Positions.Length > 1 ? [.. u.Bits.Where(t => _turns[t])] : [];
            int[] code = [.. u.Bits.Except(signs)];
            List<(int[] Positions, int[] Bits)> parts = signs.Length == 0 ? [(u.Positions, code)] : [.. Parts(code, u.Set).Select(p => (Members(p.Set), p.Bits.ToArray()))];
            return (Part: u, Codes: parts, Signs: signs);
        }).ToList();
        int widest = scopes.SelectMany(s => s.Codes).Select(c => c.Bits.Length).DefaultIfEmpty(0).Max();
        if (widest > 16)
        {
            throw new CannotWriteException($"{widest} bits decide {scopes.First(s => s.Codes.Any(c => c.Bits.Length > 16)).Part.Positions.Length} value(s) together");
        }

        float[][] table = [.. Enumerable.Range(0, variants).Select(v => Patterns(v))];
        float smallest = float.MaxValue, up = 0, down = 0;
        foreach (float[] values in table)
        {
            foreach (float a in values)
            {
                if (float.IsFinite(a))
                {
                    smallest = a == 0 ? smallest : Math.Min(smallest, Math.Abs(a));
                    (up, down) = (Math.Max(up, a), Math.Max(down, -a));
                }
            }
        }

        // The scale at rest may be negative: levels are written so that the larger side is negative, or the only side positive.
        smallest = (up > 0 && down > 0 ? up > down * 1.0001f : down > up) ? -smallest : smallest;

        // With no scale anywhere the levels are the values themselves.
        bool plain = _blockScale.Length == 0 && _groups.All(t => t.Scale.Count == 0);
        unit = plain ? 1 : smallest;
        double by = unit;
        var place = group.Positions.Select((i, k) => (i, k)).ToDictionary(p => p.i, p => p.k);
        var books = new List<CodeBook>();
        return new CodeGroup { Positions = group.Positions, VariantBits = variantBits, Scopes = [.. scopes.Select(ScopeOf)] };

        // The group's values for each pattern written to all its codes at once, signs plain.
        float[] Patterns(int variant)
        {
            const int Chunk = 1024;
            int patterns = 1 << widest;
            var values = new float[patterns * size];
            var blocks = new byte[Chunk * _bytes];
            var decoded = new float[Chunk * _values];
            for (int first = 0; first < patterns; first += Chunk)
            {
                int count = Math.Min(Chunk, patterns - first);
                for (int c = 0; c < count; c++)
                {
                    var block = Block(blocks, c);
                    _rest.CopyTo(block);
                    Put(block, variantBits, (uint)variant);
                    foreach (var (_, codes, signs) in scopes)
                    {
                        Put(block, signs, 0);
                        foreach (var code in codes)
                        {
                            Put(block, code.Bits, (uint)(first + c));
                        }
                    }
                }

                Decode(blocks, decoded, count);
                for (int c = 0; c < count; c++)
                {
                    for (int i = 0; i < size; i++)
                    {
                        values[(first + c) * size + i] = (float)(decoded[c * _values + group.Positions[i]] - _unmoved);
                    }
                }
            }

            return values;
        }

        CodeScope ScopeOf((Part Part, List<(int[] Positions, int[] Bits)> Codes, int[] Signs) scope)
        {
            var units = scope.Codes.OrderBy(c => c.Positions[0])
                .Select(c => new CodeUnit { Positions = c.Positions, Bits = c.Bits, Books = [.. Enumerable.Range(0, variants).Select(v => BookOf(c.Positions, c.Bits, v))] }).ToList();
            foreach (int i in scope.Part.Positions.Where(i => !units.Any(u => u.Positions.Contains(i))))
            {
                float only = Neat(table[0][place[i]] / by);
                units.Add(new CodeUnit { Positions = [i], Bits = [], Books = [.. Enumerable.Repeat(new CodeBook { Size = 1, Count = 1, Levels = [only], Patterns = [0] }, variants)] });
            }

            var signs = SignsOf(scope.Part, scope.Signs, out int[] patterns);
            return new CodeScope { Positions = scope.Part.Positions, SignBits = scope.Signs, Signs = signs, SignPatterns = patterns, Units = [.. units] };
        }

        // The levels of each pattern of a code, ascending for one value; the first pattern of those that give the same.
        CodeBook BookOf(int[] positions, int[] bits, int variant)
        {
            int entry = positions.Length;
            uint? nan = null, plus = null, minus = null;
            var entries = new List<(float[] Levels, uint Pattern)>();
            var seen = new HashSet<string>();
            for (int c = 0; c < 1 << bits.Length; c++)
            {
                float At(int j) => table[variant][c * size + place[positions[j]]];
                var levels = new float[entry];
                bool finite = true;
                for (int j = 0; j < entry; j++)
                {
                    finite &= float.IsFinite(At(j));
                    levels[j] = (plain ? At(j) : Neat(At(j) / by)) + 0f;
                }

                if (finite && (entry == 1 || seen.Add(string.Join(',', levels))))
                {
                    entries.Add((levels, (uint)c));
                }
                else if (!finite && entry == 1 && plain)
                {
                    _ = float.IsNaN(At(0)) ? nan ??= (uint)c : At(0) > 0 ? plus ??= (uint)c : minus ??= (uint)c;
                }
            }

            if (entry == 1)
            {
                entries = [.. entries.OrderBy(e => e.Levels[0]).ThenBy(e => e.Pattern).DistinctBy(e => e.Levels[0])];
            }

            float[] all = [.. entries.SelectMany(e => e.Levels)];
            uint[] patterns = [.. entries.Select(e => e.Pattern)];
            var book = books.FirstOrDefault(b => b.Size == entry && b.Levels.AsSpan().SequenceEqual(all) && b.Patterns.AsSpan().SequenceEqual(patterns));
            if (book is null)
            {
                books.Add(book = new CodeBook { Size = entry, Count = patterns.Length, Levels = all, Patterns = patterns, NaN = nan, Up = plus, Down = minus });
            }

            return book;
        }
    }

    private SignForm SignsOf(Part part, int[] signs, out int[] patterns)
    {
        patterns = [];
        int values = part.Positions.Length;
        if (signs.Length == 0)
        {
            return SignForm.None;
        }

        if (values > 16 || signs.Length > 16)
        {
            throw new CannotWriteException($"{signs.Length} sign bits are shared by {values} values");
        }

        patterns = new int[1 << values];
        Array.Fill(patterns, -1);
        int count = 0, even = 0;
        for (int p = 0; p < 1 << signs.Length; p++)
        {
            int turned = 0;
            for (int k = 0; k < signs.Length; k++)
            {
                for (int j = 0; j < values && (p >> k & 1) != 0; j++)
                {
                    turned ^= Holds(_reach[signs[k]], part.Positions[j]) ? 1 << j : 0;
                }
            }

            if (patterns[turned] < 0)
            {
                patterns[turned] = p;
                count++;
                even += BitOperations.PopCount((uint)turned) % 2 == 0 ? 1 : 0;
            }
        }

        return count == 1 << values ? SignForm.Free
            : count == even && even == 1 << (values - 1) ? SignForm.Even
            : throw new CannotWriteException($"its sign bits write {count} of the {1 << values} ways {values} values can be signed");
    }

    // The offsets' numbers and what they are multiplied by: whether they follow the block's scale, and the group's multiplier.
    private void Offsets(CodeGroup[] groups, double[] level, double restMultiplier, ref NumberSet offset, ref OffsetTie tie)
    {
        int first = Enumerable.Range(0, _groups.Count).First(g => _blockOffset.Length > 0 || _groups[g].Offset.Count > 0);
        if (_blockOffset.Length > 0 && _groups[first].Offset.Count > 0)
        {
            offset = MultipliedOffsets(groups, first);
            return;
        }

        int[] field = _blockOffset.Length > 0 ? _blockOffset : [.. _groups[first].Offset];
        bool byBlock = Follows(first, field, _blockScale), byGroup = Follows(first, field, _groups[first].Scale);
        tie = byBlock && (byGroup || _groups[first].Scale.Count == 0) || !byBlock && byGroup ? OffsetTie.Group : byBlock ? OffsetTie.Block : OffsetTie.None;
        for (int g = 0; g < groups.Length; g++)
        {
            int[] bits = _blockOffset.Length > 0 ? _blockOffset : [.. _groups[g].Offset];
            if (bits.Length == 0)
            {
                continue;
            }

            NumberSet own;
            if (tie == OffsetTie.None)
            {
                own = Field(bits, g, offset: true, NeededScaler(g), 1, "an offset");
            }
            else if (bits.Length > 16)
            {
                throw new CannotWriteException($"an offset of {bits.Length} bits is multiplied by the scale");
            }
            else
            {
                double by = AtRest(g) / level[g];
                var multiplier = groups[g].Scale;
                if (tie == OffsetTie.Block && multiplier.Any)
                {
                    int at = Array.IndexOf(multiplier.Patterns, PatternIn(_one, multiplier.Bits));
                    by /= multiplier.Values[at >= 0 ? at : multiplier.Nearest((float)restMultiplier)];
                }

                uint[] patterns = AllPatterns(bits.Length);
                own = Numbers(bits, [.. patterns.Select(p => (double)Neat(Shift(g, bits, p, null) / by))], patterns);
            }

            if (_blockOffset.Length > 0)
            {
                offset = own;
                return;
            }

            groups[g] = groups[g].With(offset: own);
        }
    }

    // How far a pattern of the field moves group g's probe from where it rests, with a scale bit flipped or not.
    private double Shift(int g, int[] field, uint pattern, int? flipped)
    {
        byte[] before = [.. _one], after = [.. _one];
        if (flipped is { } bit)
        {
            Flip(before, bit);
            Flip(after, bit);
        }

        Put(after, field, pattern);
        return (double)Decoded(after)[_probe[g]] - Decoded(before)[_probe[g]];
    }

    private bool Follows(int g, int[] field, IReadOnlyList<int> scale)
    {
        if (scale.Count == 0 || Scaler(g, scale) is not { } scaler)
        {
            return false;
        }

        uint pattern = 0;
        double far = 0;
        for (int k = 0; k < 40; k++)
        {
            uint some = (uint)_random.NextInt64(1L << Math.Min(field.Length, 31));
            some = field.Length == 32 ? BitConverter.SingleToUInt32Bits(_random.NextSingle() * 4 - 2)
                : field.Length == 16 ? BitConverter.HalfToUInt16Bits((Half)(_random.NextSingle() * 4 - 2)) : some;
            double by = Shift(g, field, some, null);
            if (Math.Abs(by) > Math.Abs(far))
            {
                (far, pattern) = (by, some);
            }
        }

        double plain = Shift(g, field, pattern, null), scaled = Shift(g, field, pattern, scaler);
        return Math.Abs(scaled - plain) > 0.02 * Math.Abs(plain);
    }

    // Two fields multiplied, the block's offset and each group's: the groups' are measured with the block's far from 0, then
    // the block's at a group's smallest step.
    private NumberSet MultipliedOffsets(CodeGroup[] groups, int first)
    {
        int[] of = [.. _groups[first].Offset];
        byte[] savedOne = [.. _one], savedTwo = [.. _two];
        uint far = 0, stepPattern = 0;
        double most = 0;
        for (int q = 0; q < 2000; q++)
        {
            uint some = (uint)_random.NextInt64(1L << Math.Min(31, _blockOffset.Length));
            Put(_one, _blockOffset, some);
            double by = 0;
            for (int k = 1; k < 1 << of.Length; k += Math.Max(1, (1 << of.Length) / 5))
            {
                by = Math.Max(by, Math.Abs(Shift(first, of, (uint)k, null)));
            }

            if (double.IsFinite(by) && by > most && by < 1e20)
            {
                (most, far) = (by, some);
            }
        }

        Put(_one, _blockOffset, far);
        Put(_two, _blockOffset, far);
        for (int g = 0; g < groups.Length; g++)
        {
            int[] bits = [.. _groups[g].Offset];
            uint[] patterns = AllPatterns(bits.Length);
            double[] shifts = [.. patterns.Select(p => Shift(g, bits, p, null))];
            double step = shifts.Select(Math.Abs).Where(a => a > most * 1e-4).Min();
            int at = Array.FindIndex(shifts, a => Math.Abs(Math.Abs(a) - step) < 1e-3 * step);
            stepPattern = g == 0 || g == first ? patterns[at] : stepPattern;
            groups[g] = groups[g].With(offset: Numbers(bits, [.. shifts.Select(a => (double)Neat(a / shifts[at]))], patterns));
        }

        savedOne.CopyTo(_one, 0);
        savedTwo.CopyTo(_two, 0);
        Put(_one, of, stepPattern);
        Put(_two, of, stepPattern);
        var offset = Field(_blockOffset, first, offset: true, NeededScaler(first), 1, "the block's offset");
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

    // The structure against the decoder on random choices: the largest difference, a part of the block's largest value.
    private double Check(BlockStructure s)
    {
        const int Blocks = 256;
        var blocks = new byte[Blocks * _bytes];
        var decoded = new float[Blocks * _values];
        var expected = new double[Blocks * _values];
        var size = new double[Blocks];
        for (int k = 0; k < Blocks; k++)
        {
            var block = Block(blocks, k);
            double scale = Pick(s.Scale, 1, block), offset = Pick(s.Offset, 0, block);
            foreach (var g in s.Groups)
            {
                double multiplier = Pick(g.Scale, 1, block), by = g.Offset.Any ? Pick(g.Offset, 0, block) * (s.Offset.Any ? offset : 1) : offset;
                by *= s.Tie == OffsetTie.Block ? scale : s.Tie == OffsetTie.Group ? scale * multiplier : 1;
                int variant = _random.Next(g.Variants);
                Put(block, g.VariantBits, (uint)variant);
                foreach (var scope in g.Scopes)
                {
                    int signs = 0;
                    if (scope.Signs != SignForm.None)
                    {
                        do
                        {
                            signs = _random.Next(1 << scope.Positions.Length);
                        }
                        while (scope.SignPatterns[signs] < 0);
                        Put(block, scope.SignBits, (uint)scope.SignPatterns[signs]);
                    }

                    foreach (var unit in scope.Units)
                    {
                        var book = unit.Books[variant];
                        int entry = _random.Next(book.Count);
                        Put(block, unit.Bits, book.Patterns[entry]);
                        for (int j = 0; j < unit.Positions.Length; j++)
                        {
                            double level = book.Levels[entry * book.Size + j] * ((signs >> Array.IndexOf(scope.Positions, unit.Positions[j]) & 1) != 0 ? -1.0 : 1);
                            expected[k * _values + unit.Positions[j]] = scale * multiplier * level + by;
                            size[k] = Math.Max(size[k], Math.Max(Math.Abs(scale * multiplier * level), Math.Abs(by)));
                        }
                    }
                }
            }
        }

        Decode(blocks, decoded, Blocks);
        double worst = 0;
        for (int i = 0; i < decoded.Length; i++)
        {
            double of = size[i / _values], off = Math.Abs(decoded[i] - expected[i]) / of;
            worst = of <= 1e-30 ? worst : double.IsNaN(off) ? double.PositiveInfinity : Math.Max(worst, off);
        }

        return worst;

        double Pick(NumberSet numbers, double none, Span<byte> block)
        {
            if (!numbers.Any)
            {
                return none;
            }

            if (numbers.Wide)
            {
                float value = (_random.NextSingle() - 0.5f) * 8 / numbers.Unit;
                Put(block, numbers.Bits, BitConverter.SingleToUInt32Bits(value));
                return value * numbers.Unit;
            }

            int i = _random.Next(numbers.Values.Length);
            for (int tries = 0; Math.Abs(numbers.Values[i]) > 1e6f && tries < 1000; tries++)
            {
                i = _random.Next(numbers.Values.Length);
            }

            Put(block, numbers.Bits, numbers.Patterns[i]);
            return numbers.Values[i];
        }
    }
}
