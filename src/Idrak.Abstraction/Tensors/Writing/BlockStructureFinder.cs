// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction;

// Finds how a type's blocks are made (BlockStructure) from its decoder alone, by decoding made-up blocks: which values each bit
// changes (BlockReach), what the bits shared by several values do to them (scale them, shift them, or choose among sets of
// levels), then the numbers every field can hold and the levels every code gives. What was found is checked against the decoder
// on random blocks; a draw that missed something is taken again. The draws start from a fixed seed, so a type has one structure
// on every machine. Parts of a block that share no value are looked at in the same decoded blocks, so the work grows with the
// block and not with its square. Milliseconds for a usual type, once for each.
internal sealed partial class BlockStructureFinder
{
    /// <summary>Why a value may not follow from too many numbers of a block.</summary>
    public const string Nested = "its scales or offsets are shared at three levels or more, or a value follows from another value's code";

    private const int Draws = 4;

    private const int PoolBlocks = 64;

    // Values decoded at a time.
    private const int Together = 1 << 18;

    // Up to so many values in all, parts are taken apart one by one, and up to so many bits under them, every bit is looked at: a
    // usual type's numbers follow from its draws in their last digit, and stay what they are.
    private const int FewValues = 1 << 14, FewBits = 1 << 12;

    private readonly int _values, _bytes, _bits;
    private readonly ElementDecoder _decode;
    private readonly SeededNumbers _random;

    // Random blocks, decoded some at a time.
    private readonly byte[] _pool;
    private readonly float[] _poolValues;
    private int _next = PoolBlocks;

    // So many blocks one after another without usable values: they are rare, and are made (Mend).
    private const int Patience = 256;

    private enum Size : byte
    {
        Zero,
        Usual,
        Odd,
    }

    private readonly Size[] _size;
    private List<(int[] Reach, int First, int Count)>? _alike;
    private bool _isRare;

    // For each bit: the values it changes, by how much at most (a part of the largest of them), whether it only turns signs.
    private int[][] _reach = [];
    private double[] _weight = [];
    private bool[] _turns = [];

    private readonly uint[]?[] _patterns = new uint[17][];

    // Work of Parts: the value that stands for a value's part, and the part's place.
    private readonly int[] _owner, _place;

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
        (_values, _bytes, _bits, _decode, _random) = (values, bytes, 8 * bytes, decode, new SeededNumbers(seed));
        (_pool, _poolValues) = (new byte[PoolBlocks * bytes], new float[PoolBlocks * values]);
        _size = new Size[values];
        (_owner, _place, _before, _after) = (new int[values], new int[values], new float[Each * values], new float[Each * values]);
    }

    // A part of a block: the values it decides and its bits, sorted by what they do to all of its values.
    private sealed class Part
    {
        public required int[] Positions { get; init; }

        public List<int> Bits { get; init; } = [];

        // The part it was found in.
        public Part? Outer { get; set; }

        public List<int> Scale { get; } = [];

        public List<int> Offset { get; } = [];

        public List<int> Variant { get; } = [];

        public List<Part> Inner { get; init; } = [];

        // One code (or codes with signs apart), with nothing shared to find inside.
        public bool IsUnit { get; set; }

        public bool HasNumbers => Scale.Count + Offset.Count > 0;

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

        // A draw may miss what a bit does; two that say the same did not: in long blocks, but for how many bits they count.
        string? said = null;
        for (int draw = 0; ; draw++)
        {
            try
            {
                return new BlockStructureFinder(values, bytes, decode, 1 + 1000 * draw).Look();
            }
            catch (CannotWriteException refused) when (draw < Draws - 1 && !refused.IsCertain && !Same(said, refused.Message, 8 * bytes > FewBits))
            {
                said = refused.Message;
            }
        }

        static bool Same(string? said, string now, bool butNumbers) =>
            said is not null && (said == now || butNumbers && string.Concat(said.Where(c => !char.IsAsciiDigit(c))) == string.Concat(now.Where(c => !char.IsAsciiDigit(c))));
    }

    private BlockStructure Look()
    {
        FindReach();
        TakeApart();
        LayOut();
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

    // Writes a pattern to bits that ascend: whole bytes of it where they are.
    private static void Put(Span<byte> block, ReadOnlySpan<int> bits, uint pattern)
    {
        int i = 0;
        if (bits.Length >= 8 && (bits[0] & 7) == 0 && bits[^1] - bits[0] == bits.Length - 1)
        {
            for (; i + 8 <= bits.Length; i += 8)
            {
                block[bits[i] >> 3] = (byte)(pattern >> i);
            }
        }

        for (; i < bits.Length; i++)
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

    // Every pattern of so many bits, in order.
    private uint[] AllPatterns(int bits)
    {
        if (_patterns[bits] is { } known)
        {
            return known;
        }

        var patterns = new uint[1 << bits];
        for (int k = 0; k < patterns.Length; k++)
        {
            patterns[k] = (uint)k;
        }

        _patterns[bits] = patterns;
        return patterns;
    }

    // How many blocks to decode at a time, out of `rows`.
    private int RowsOf(int rows) => (int)Math.Min(rows, Math.Max(1, Together / _values));

    private Span<byte> Block(byte[] blocks, int k) => blocks.AsSpan(k * _bytes, _bytes);

    private void Decode(byte[] blocks, float[] values, int count) => _decode(blocks.AsSpan(0, count * _bytes), values.AsSpan(0, count * _values));

    private float[] Decoded(byte[] block)
    {
        var values = new float[_values];
        _decode(block, values);
        return values;
    }

    // Values that are finite, not all 0 and of a usual size.
    private static bool Usable(ReadOnlySpan<float> values) => Bounds(values, out float low, out float high) && Math.Max(-low, high) is > 1e-25f and < 1e25f;

    // The next random block with usable values, in the pool until another is asked for, and what it decodes to.
    private Span<byte> Fresh(out ReadOnlySpan<float> values)
    {
        for (int tries = 0; tries < 20000; tries++)
        {
            if (_next == PoolBlocks)
            {
                _random.NextBytes(_pool);
                Decode(_pool, _poolValues, PoolBlocks);
                _next = 0;
            }

            var block = Block(_pool, _next);
            var decoded = _poolValues.AsSpan(_next++ * _values, _values);
            if (_isRare ? Mend(block, decoded, ref tries) : Usable(decoded))
            {
                values = decoded;
                return block;
            }

            _isRare |= tries == Patience;
        }

        throw new CannotWriteException("no random block of it decodes to values of a usual size");
    }

    // Makes a random block's values usual. In a long block some number is almost always infinite, or none, so blocks are not
    // drawn until one has none such: the bits that decide more values out of range than of a usual size are drawn again until
    // there are none. As long as it is not known which bits those are, a block will do whose values are mostly usual. Every
    // decoded block counts as a try.
    private bool Mend(Span<byte> block, Span<float> values, ref int tries)
    {
        for (int left = 64; ; left--, tries++)
        {
            int odd = 0;
            for (int i = 0; i < values.Length; i++)
            {
                float size = Math.Abs(values[i]);
                _size[i] = size == 0 ? Size.Zero : size is > 1e-25f and < 1e25f ? Size.Usual : Size.Odd;
                odd += _size[i] == Size.Odd ? 1 : 0;
            }

            if (odd == 0 || _reach.Length == 0 || left == 0)
            {
                return odd == 0 ? Usable(values) : _reach.Length == 0 && 2 * odd <= values.Length;
            }

            foreach (var (reach, first, count) in _alike ??= Alike())
            {
                // A value of 0 says nothing of the number it is a multiple of.
                int more = 0;
                foreach (int i in reach)
                {
                    more += _size[i] == Size.Odd ? 1 : _size[i] == Size.Usual ? -1 : 0;
                }

                for (int t = first; more > 0 && t < first + count; t++)
                {
                    Set(block, t, _random.Next(2) == 1);
                }
            }

            _decode(block, values);
        }
    }

    // The bits by the values they change: runs of bits that change the same ones.
    private List<(int[] Reach, int First, int Count)> Alike()
    {
        var alike = new List<(int[] Reach, int First, int Count)>();
        for (int t = 0; t < _reach.Length; t++)
        {
            int[] reach = _reach[t];
            if (reach.Length == 0)
            {
                continue;
            }

            if (alike.Count > 0 && alike[^1] is var last && last.First + last.Count == t && last.Reach.AsSpan().SequenceEqual(reach))
            {
                alike[^1] = last with { Count = last.Count + 1 };
            }
            else
            {
                alike.Add((reach, t, 1));
            }
        }

        return alike;
    }

    // --- 1. The values each bit changes, and whether it only ever turns their signs.
    private void FindReach()
    {
        // More blocks for more values: a value must not be 0 (and so hide what its scale does) in all of them.
        int rounds = 16 + Math.Max(0, BitOperations.Log2((uint)_values) - 8);
        var blocks = new byte[rounds * _bytes];
        var decoded = new float[rounds * _values];
        for (int r = 0; r < rounds; r++)
        {
            Fresh(out var values).CopyTo(Block(blocks, r));
            values.CopyTo(decoded.AsSpan(r * _values));
        }

        var reach = new BlockReach(_values, _bytes, _decode, blocks, decoded, rounds);
        (_reach, _weight, _turns) = (reach.Values, reach.Weights, reach.Turns);

        // The last bits of a wide float change so little that some values, or all, were never seen to move: they go with the
        // bit above, which weighs about twice as much.
        for (int t = _bits - 2; t >= 0; t--)
        {
            if (_weight[t + 1] is > 0 and < 1e-3 && _weight[t] < _weight[t + 1] && (_values == 1 || _reach[t + 1].Length != 1))
            {
                _reach[t] = Both(_reach[t], _reach[t + 1]);
                _weight[t] = _weight[t] == 0 ? _weight[t + 1] / 2 : _weight[t];
            }
        }

        // Both, ascending; `more` itself where it has all of the others.
        static int[] Both(int[] some, int[] more)
        {
            if (some.Length == 0 || ReferenceEquals(some, more))
            {
                return more;
            }

            var both = new int[some.Length + more.Length];
            int count = 0;
            for (int i = 0, j = 0; i < some.Length || j < more.Length; count++)
            {
                int a = i < some.Length ? some[i] : int.MaxValue, b = j < more.Length ? more[j] : int.MaxValue;
                both[count] = Math.Min(a, b);
                i += a <= b ? 1 : 0;
                j += b <= a ? 1 : 0;
            }

            return count == more.Length ? more : both[..count];
        }
    }

    // `bits` as parts that share no value, in the order of their first values. All they change lies in `within`.
    private List<Part> Parts(int[] bits, int[] within)
    {
        foreach (int i in within)
        {
            _owner[i] = -1;
        }

        int[] last = [];
        foreach (int t in bits)
        {
            int[] reach = _reach[t];
            if (reach.Length == 0 || ReferenceEquals(reach, last))
            {
                continue;
            }

            last = reach;
            int own = Owner(reach[0]);
            foreach (int i in reach)
            {
                int other = Owner(i);
                (own, other) = (Math.Min(own, other), Math.Max(own, other));
                _owner[other] = own;
            }
        }

        // Each part by its first value, with how many values it has; then its values and its bits.
        var sizes = new List<int>();
        foreach (int i in within)
        {
            if (_owner[i] >= 0)
            {
                int own = Owner(i);
                if (own == i)
                {
                    _place[i] = sizes.Count;
                    sizes.Add(0);
                }

                sizes[_place[own]]++;
            }
        }

        var parts = new List<Part>(sizes.Count);
        foreach (int size in sizes)
        {
            parts.Add(new Part { Positions = new int[size] });
        }

        foreach (int i in within)
        {
            if (_owner[i] >= 0)
            {
                int place = _place[Owner(i)];
                int[] positions = parts[place].Positions;
                positions[^sizes[place]--] = i;
            }
        }

        foreach (int t in bits)
        {
            if (_reach[t].Length > 0)
            {
                parts[_place[Owner(_reach[t][0])]].Bits.Add(t);
            }
        }

        return parts;

        // The first value of the part i is in so far; i itself where it is in none.
        int Owner(int i)
        {
            if (_owner[i] < 0)
            {
                return _owner[i] = i;
            }

            while (_owner[i] != i)
            {
                i = _owner[i] = _owner[_owner[i]];
            }

            return i;
        }
    }

    // --- 2. What a bit does to sets of values when everything finer changes: the same line z = r y + m for all of a set, or
    // not. Sets with shared bits of their own (an offset each) get a line each, with the same r.

    // A part being taken apart: the bits that change all of it, the sets a line is drawn through, and the finer bits that vary.
    private sealed class Open(Part part, int[] whole, List<Part> parts, int[][] sets, int[] vary)
    {
        public Part Part => part;

        public int[] Whole => whole;

        public List<Part> Parts => parts;

        public int[][] Sets => sets;

        public int[] Vary => vary;

        // What the bit above did, and which that was.
        public Effect Above { get; set; }

        public int AboveBit { get; set; } = -1;

        // The bit looked at now, and what was seen of it.
        public int Bit { get; set; }

        public int Seen { get; set; }

        public bool Scales { get; set; }

        public bool Shifts { get; set; }

        public bool Other { get; set; }

        public Effect Effect => Other ? Effect.Other : Scales ? Effect.Scales : Shifts ? Effect.Shifts : Effect.None;

        public bool IsSettled => Other || Seen >= 4;
    }

    private const int Settings = 6, Each = 6;

    // A set's values in one setting's blocks.
    private readonly float[] _before, _after;

    // A bit that changes values by less is not told from none: a ratio nearer to 1 is taken for 1.
    private const double Lightest = 1e-4;

    // What each part's bit does, in the same decoded blocks: they share no value.
    private void Watch(IReadOnlyList<Open> parts, in BitPlaces vary, byte[] blocks, float[] decoded)
    {
        foreach (var part in parts)
        {
            (part.Seen, part.Scales, part.Shifts, part.Other) = (0, false, false, false);
        }

        for (int tries = 0; tries < 16 && parts.Any(p => !p.IsSettled); tries++)
        {
            for (int s = 0; s < Settings; s++)
            {
                var block = Fresh(out _);
                for (int d = 0; d < Each; d++)
                {
                    var before = Block(blocks, 2 * (s * Each + d));
                    block.CopyTo(before);
                    if (d > 0)
                    {
                        _random.Into(before, vary);
                    }

                    var after = Block(blocks, 2 * (s * Each + d) + 1);
                    before.CopyTo(after);
                    foreach (var part in parts)
                    {
                        Flip(after, part.Bit);
                    }
                }
            }

            Decode(blocks, decoded, 2 * Settings * Each);
            foreach (var part in parts)
            {
                bool settled = part.IsSettled;
                for (int s = 0; s < Settings && !settled && !part.Other; s++)
                {
                    WatchIn(part, decoded.AsSpan(2 * s * Each * _values, 2 * Each * _values));
                }
            }
        }
    }

    // One setting's blocks, before and after the bit is flipped.
    private void WatchIn(Open part, ReadOnlySpan<float> decoded)
    {
        double ratio = double.NaN;
        bool any = false;
        foreach (int[] set in part.Sets)
        {
            if (!Line(decoded, set, out double r, out double m, out double size, out bool same))
            {
                if (double.IsNaN(r))
                {
                    continue;                                                // nothing to draw a line by
                }

                part.Other = true;
                return;
            }

            if (same)
            {
                any |= m != 0;
                part.Shifts |= m != 0;
                continue;
            }

            if (!double.IsNaN(ratio) && Math.Abs(r - ratio) > 2e-4 * Math.Abs(ratio))
            {
                part.Other = true;
                return;
            }

            ratio = r;
            if (Math.Abs(r - 1) > 1e-4)
            {
                any = part.Scales = true;
            }
            else if (Math.Abs(m) > 1e-5 * size)
            {
                any = part.Shifts = true;
            }
        }

        part.Seen += any ? 1 : 0;
    }

    // The line through what a bit does to `set`. False with a ratio when the values are on none, false with none when they say
    // nothing. `same`: all moved by the same m, even far more than the values (0 when not at all).
    private bool Line(ReadOnlySpan<float> decoded, int[] set, out double r, out double m, out double size, out bool same)
    {
        (r, m, size, same) = (double.NaN, 0, 0, false);

        // The set's values in all of the setting's blocks, before and after.
        int count = set.Length;
        Span<float> before = _before.AsSpan(0, Each * count), after = _after.AsSpan(0, Each * count);
        for (int d = 0; d < 2 * Each; d++)
        {
            Among(decoded.Slice(d * _values, _values), set, (d % 2 == 0 ? before : after).Slice(d / 2 * count, count));
        }

        if (!Bounds(before, out float low, out float high) || !Bounds(after, out float lowAfter, out float highAfter))
        {
            return false;
        }

        float atLow = after[before.IndexOf(low)], atHigh = after[before.IndexOf(high)];
        float most = Math.Max(Math.Abs(low), Math.Abs(high)), mostAfter = Math.Max(Math.Abs(lowAfter), Math.Abs(highAfter));
        if (Math.Max(most, mostAfter) < 1e-28f)
        {
            return false;
        }

        double by = (double)atLow - low, both = (double)most + mostAfter;
        same = high - low > 1e-4 * both && OnLine(before, after, 1, by, 1e-6 * both);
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
        return OnLine(before, after, slope, from, 3e-6 * whole);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Among(ReadOnlySpan<float> values, int[] set, Span<float> to)
    {
        if (set[^1] - set[0] == set.Length - 1)
        {
            values.Slice(set[0], set.Length).CopyTo(to);
            return;
        }

        for (int j = 0; j < to.Length; j++)
        {
            to[j] = values[set[j]];
        }
    }

    // The least and the most of `values`; false where one is not finite.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool Bounds(ReadOnlySpan<float> values, out float low, out float high)
    {
        ref float v = ref MemoryMarshal.GetReference(values);
        (low, high) = (v, v);
        Vector256<float> least = Vector256.Create(v), most = least, odd = Vector256<float>.Zero;
        int i = 0;
        for (; i + 8 <= values.Length; i += 8)
        {
            var x = Vector256.LoadUnsafe(ref v, (nuint)i);
            (least, most, odd) = (Vector256.Min(least, x), Vector256.Max(most, x), odd + (x - x));
        }

        bool finite = Vector256.EqualsAll(odd, Vector256<float>.Zero);
        for (int k = 0; k < 8; k++)
        {
            (low, high) = (Math.Min(low, least[k]), Math.Max(high, most[k]));
        }

        for (; i < values.Length; i++)
        {
            finite &= float.IsFinite(values[i]);
            (low, high) = (Math.Min(low, values[i]), Math.Max(high, values[i]));
        }

        return finite;
    }

    // Whether every value after is within `most` of slope * before + from.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool OnLine(ReadOnlySpan<float> before, ReadOnlySpan<float> after, double slope, double from, double most)
    {
        ref float y = ref MemoryMarshal.GetReference(before), z = ref MemoryMarshal.GetReference(after);
        Vector256<double> slopes = Vector256.Create(slope), froms = Vector256.Create(from), mosts = Vector256.Create(most);
        int i = 0;
        for (; i + 8 <= before.Length; i += 8)
        {
            var (y0, y1) = Vector256.Widen(Vector256.LoadUnsafe(ref y, (nuint)i));
            var (z0, z1) = Vector256.Widen(Vector256.LoadUnsafe(ref z, (nuint)i));
            var off = Vector256.Max(Vector256.Abs(slopes * y0 + froms - z0), Vector256.Abs(slopes * y1 + froms - z1));
            if (Vector256.GreaterThanAny(off, mosts))
            {
                return false;
            }
        }

        for (; i < before.Length; i++)
        {
            if (Math.Abs(slope * before[i] + from - after[i]) > most)
            {
                return false;
            }
        }

        return true;
    }

    // --- 3. The block taken apart: what all of it shares, then its parts, each the same way, down to single codes.
    private void TakeApart()
    {
        var all = new int[_values];
        for (int i = 0; i < all.Length; i++)
        {
            all[i] = i;
        }

        var root = new Part { Positions = all };
        for (int t = 0; t < _bits; t++)
        {
            if (_reach[t].Length > 0)
            {
                root.Bits.Add(t);
            }
        }

        Take([root]);
        Settle(root, root);
        if (root.IsUnit)
        {
            root = new Part { Positions = all, Inner = { root } };
        }

        _groups = root.Inner.All(p => p.IsUnit) ? [new Part { Positions = all, Inner = root.Inner }] : root.Inner;
        if (_groups.Any(g => g.Inner.Any(p => !p.IsUnit)))
        {
            throw new CannotWriteException(Nested);
        }

        for (int g = 0; g < _groups.Count; g++)
        {
            if (_groups[g].IsUnit)
            {
                _groups[g] = new Part { Positions = _groups[g].Positions, Inner = { _groups[g] } };
            }
        }

        // Values no bit changes: a code of no bits.
        if (_groups.Count == 1)
        {
            var covered = new bool[_values];
            foreach (var unit in _groups[0].Inner)
            {
                foreach (int i in unit.Positions)
                {
                    covered[i] = true;
                }
            }

            foreach (int i in all)
            {
                if (!covered[i])
                {
                    _groups[0].Inner.Add(new Part { Positions = [i], IsUnit = true });
                }
            }
        }

        if (root.Variant.Count > 0 && _groups.Count > 1)
        {
            throw new CannotWriteException($"{root.Variant.Count} bits shared by the whole block neither scale nor shift it");
        }

        _groups[0].Variant.AddRange(root.Variant);
        (_blockScale, _blockOffset) = ([.. root.Scale], [.. root.Offset]);
    }

    // Takes parts that share no value further apart, all at once: one bit of each at a time.
    private void Take(IReadOnlyList<Part> parts)
    {
        var open = new List<Open>();
        foreach (var part in parts)
        {
            if (part.Positions.Length == 1)
            {
                part.AsUnit();
                continue;
            }

            int count = part.Positions.Length;
            int[] whole = BitsOf(part, ofAll: true), finer = BitsOf(part, ofAll: false);
            var inner = Parts(finer, part.Positions);
            if (inner.Count == 0 || inner.Count == 1 && inner[0].Positions.Length == count)
            {
                part.AsUnit();                                               // nothing finer than the set itself: one code for all of it
                continue;
            }

            // Parts of several values with bits of their own for all their values may have an offset each: those bits rest while a
            // line is drawn.
            bool apart = inner.Count > 1 && inner.TrueForAll(p => p.Positions.Length > 1);
            open.Add(new(part, whole, inner, apart ? [.. inner.Select(p => p.Positions)] : [part.Positions], apart ? BitsOfAll(inner, p => BitsOf(p, ofAll: false)) : finer));
        }

        if (open.Count == 0)
        {
            return;
        }

        Sort(open);
        foreach (var part in open)
        {
            foreach (var inner in part.Parts)
            {
                if (!part.Part.IsUnit)
                {
                    inner.Outer = part.Part;
                    part.Part.Inner.Add(inner);
                }
            }
        }

        Part[] next = [.. open.SelectMany(p => p.Part.Inner)];
        int each = (long)next.Length * _values <= FewValues ? 1 : Math.Max(1, next.Length);
        for (int first = 0; first < next.Length; first += each)
        {
            Take(next[first..(first + each)]);
        }
    }

    // The part's bits that change all of its values, or those that change some.
    private int[] BitsOf(Part part, bool ofAll)
    {
        var bits = new List<int>(part.Bits.Count);
        foreach (int t in part.Bits)
        {
            if (_reach[t].Length == part.Positions.Length == ofAll)
            {
                bits.Add(t);
            }
        }

        return [.. bits];
    }

    // The bits of each, one after another.
    private static int[] BitsOfAll<T>(List<T> parts, Func<T, IReadOnlyCollection<int>> bitsOf)
        where T : class
    {
        var all = new List<int>();
        foreach (var part in parts)
        {
            all.AddRange(bitsOf(part));
        }

        return [.. all];
    }

    // Each part's bits that change all of it, by what they do: the last first, a bit of every part at a time.
    private void Sort(List<Open> open)
    {
        if (open.Any(p => p.Whole.Length > 0))
        {
            var blocks = new byte[2 * Settings * Each * _bytes];
            var decoded = new float[2 * Settings * Each * _values];
            var vary = new BitPlaces(BitsOfAll(open, p => p.Vary));
            var light = new List<Open>();
            for (int step = 1; step <= open.Max(p => p.Whole.Length); step++)
            {
                // A bit too light to be told (the last ones of a wide float) belongs to the number the bit above it belongs to: the
                // lightest are not looked at.
                List<Open> now = [];
                foreach (var part in open)
                {
                    if (part.Whole.Length >= step)
                    {
                        part.Bit = part.Whole[^step];
                        (part.AboveBit == part.Bit + 1 && _weight[part.Bit] < Lightest && vary.Count > FewBits ? light : now).Add(part);
                    }
                }

                Watch(now, vary, blocks, decoded);
                foreach (var part in now)
                {
                    int t = part.Bit;
                    var effect = part.Effect;
                    if (part.AboveBit != t + 1 || effect != Effect.None && (_weight[t] >= 1e-3 || part.Above == Effect.Other))
                    {
                        part.Above = effect;
                    }
                }

                now.AddRange(light);
                light.Clear();
                foreach (var part in now)
                {
                    int t = part.AboveBit = part.Bit;
                    (part.Above switch { Effect.Scales => part.Part.Scale, Effect.Shifts => part.Part.Offset, _ => part.Part.Variant }).Insert(0, t);
                }
            }
        }

        foreach (var opened in open)
        {
            var part = opened.Part;
            if (part.Variant.Count > 0 && (opened.Parts.Count == 1 || part.Variant.Count > 6) && part.Bits.Count <= 24)
            {
                part.AsUnit();
            }
            else if (part.Variant.Count > 6)
            {
                throw new CannotWriteException($"{part.Variant.Count} bits shared by {part.Positions.Length} values neither scale nor shift them");
            }
            else if (part.HasNumbers && part.Outer is { HasNumbers: true, Outer: { Outer: null } })
            {
                throw new CannotWriteException(Nested);
            }
        }
    }

    // A part whose own bits only select a code (no scale, no offset) is one code, whatever its inner parts look like: signs
    // over several of them join them.
    private static void Settle(Part part, Part root)
    {
        foreach (var inner in part.Inner)
        {
            Settle(inner, root);
        }

        if (part != root && !part.IsUnit && !part.HasNumbers)
        {
            part.AsUnit().Inner.Clear();
        }
    }
}
