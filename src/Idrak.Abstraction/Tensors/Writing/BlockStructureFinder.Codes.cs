// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction;

// The levels every code gives. Each pattern is written to all the block's codes at once, and codes that have read the same so
// far are one class, whose levels are kept once: a block that repeats a code a thousand times has one book for it.
internal sealed partial class BlockStructureFinder
{
    private Layout[] _layouts = [];

    // A group's codes: their bits, those that only turn signs apart.
    private sealed class Layout
    {
        public required int[] VariantBits { get; init; }

        public required Scope[] Scopes { get; init; }

        public int Variants => 1 << VariantBits.Length;
    }

    // The values a code gives a level each, and its bits.
    private sealed record Code(int[] Positions, int[] Bits);

    // Values whose signs are stored together (or that have none), the codes that give their levels, and values no code moves.
    private sealed class Scope
    {
        public required int[] Positions { get; init; }

        public required Code[] Codes { get; init; }

        public required int[] Still { get; init; }

        public int[] SignBits { get; init; } = [];

        public SignForm Signs { get; init; }

        public int[] SignPatterns { get; init; } = [];
    }

    // The groups' codes and signs, and whether every field is one the general method knows: before anything is measured.
    private void LayOut()
    {
        _layouts = new Layout[_groups.Count];
        (ulong[] Turned, SignForm Form, int[] Patterns) last = ([], SignForm.None, []);
        for (int g = 0; g < _layouts.Length; g++)
        {
            int widest = 0, together = 0;
            var scopes = new Scope[_groups[g].Inner.Count];
            var signs = new int[scopes.Length][];
            var codes = new Code[scopes.Length][];
            for (int s = 0; s < scopes.Length; s++)
            {
                var unit = _groups[g].Inner[s];
                int[] bits = [.. unit.Bits];
                signs[s] = unit.Positions.Length > 1 ? Array.FindAll(bits, t => _turns[t]) : [];
                codes[s] = signs[s].Length == 0 ? [new(unit.Positions, bits)]
                    : [.. Parts(Array.FindAll(bits, t => !_turns[t]), unit.Positions).Select(p => new Code(p.Positions, [.. p.Bits]))];
                foreach (var code in codes[s])
                {
                    (widest, together) = (Math.Max(widest, code.Bits.Length), together == 0 && code.Bits.Length > 16 ? unit.Positions.Length : together);
                }
            }

            if (widest > 16)
            {
                throw new CannotWriteException($"{widest} bits decide {together} value(s) together");
            }

            for (int s = 0; s < scopes.Length; s++)
            {
                int[] positions = _groups[g].Inner[s].Positions;
                if (signs[s].Length > 0)
                {
                    ulong[] turned = TurnedBy(positions, signs[s]);
                    last = turned.AsSpan().SequenceEqual(last.Turned) ? last : (turned, SignsOf(turned, positions.Length, out int[] patterns), patterns);
                }

                scopes[s] = new Scope
                {
                    Positions = positions, Codes = codes[s], Still = signs[s].Length == 0 ? [] : [.. positions.Except(codes[s].SelectMany(c => c.Positions))],
                    SignBits = signs[s], Signs = signs[s].Length > 0 ? last.Form : SignForm.None, SignPatterns = signs[s].Length > 0 ? last.Patterns : [],
                };
            }

            _layouts[g] = new Layout { VariantBits = [.. _groups[g].Variant], Scopes = scopes };
        }

        for (int g = 0; g < _groups.Count; g++)
        {
            Known(_groups[g].Scale.Count, () => ScaleOf(g));
        }

        Known(_blockScale.Length, () => BlockScale);

        static void Known(int bits, Func<string> what)
        {
            if (bits is > 16 and not 32)
            {
                throw Unknown(what(), bits);
            }
        }
    }

    // The values each sign bit turns, a bit each by their places in the scope.
    private ulong[] TurnedBy(int[] positions, int[] signs)
    {
        if (positions.Length > 16 || signs.Length > 16)
        {
            throw new CannotWriteException($"{signs.Length} sign bits are shared by {positions.Length} values");
        }

        var turned = new ulong[signs.Length];
        for (int k = 0; k < signs.Length; k++)
        {
            foreach (int i in _reach[signs[k]])
            {
                int at = Array.IndexOf(positions, i);
                turned[k] |= at < 0 ? 0 : 1ul << at;
            }
        }

        return turned;
    }

    private static SignForm SignsOf(ulong[] turnedBy, int values, out int[] patterns)
    {
        patterns = new int[1 << values];
        Array.Fill(patterns, -1);
        int count = 0, even = 0;
        for (int p = 0; p < 1 << turnedBy.Length; p++)
        {
            ulong turned = 0;
            for (int k = 0; k < turnedBy.Length; k++)
            {
                turned ^= (p >> k & 1) != 0 ? turnedBy[k] : 0;
            }

            if (patterns[turned] < 0)
            {
                patterns[turned] = p;
                count++;
                even += BitOperations.PopCount(turned) % 2 == 0 ? 1 : 0;
            }
        }

        return count == 1 << values ? SignForm.Free
            : count == even && even == 1 << (values - 1) ? SignForm.Even
            : throw new CannotWriteException($"its sign bits write {count} of the {1 << values} ways {values} values can be signed");
    }

    // Codes that read the same for every pattern: what they read, `Size` values for each pattern.
    private sealed class Class
    {
        // The first of them, by its place among the block's codes.
        public required int First { get; init; }

        public required int Size { get; init; }

        public required float[] Read { get; init; }

        // Its levels by the unit they are told in.
        public Dictionary<double, CodeBook> Books { get; } = [];
    }

    // Every group's codes: each pattern of every one of them, in the group's smallest level's size.
    private CodeGroup[] Codes(out double[] units)
    {
        var all = new List<Code>();
        int variants = 1;
        foreach (var layout in _layouts)
        {
            variants = Math.Max(variants, layout.Variants);
            foreach (var scope in layout.Scopes)
            {
                all.AddRange(scope.Codes);
            }
        }

        Code[] codes = [.. all];
        var classes = new Class[variants][];
        var still = new float[variants][];
        for (int v = 0; v < variants; v++)
        {
            classes[v] = Read(codes, v, out still[v]);
        }

        // With no scale anywhere the levels are the values themselves.
        bool plain = _blockScale.Length == 0 && _groups.All(t => t.Scale.Count == 0);
        var coded = new bool[_values];
        foreach (var code in codes)
        {
            foreach (int i in code.Positions)
            {
                coded[i] = true;
            }
        }

        units = new double[_groups.Count];
        var made = new CodeGroup[_groups.Count];
        var books = new Dictionary<CodeBook, CodeBook>(BookComparer.All);
        var extent = new Dictionary<Class, Extent>();
        for (int g = 0, first = 0; g < made.Length; g++)
        {
            var layout = _layouts[g];
            int count = 0;
            foreach (var scope in layout.Scopes)
            {
                count += scope.Codes.Length;
            }

            units[g] = plain ? 1 : UnitOf(layout, _groups[g].Positions, first, count);
            double by = units[g];
            made[g] = new CodeGroup { Positions = _groups[g].Positions, VariantBits = layout.VariantBits, Scopes = Array.ConvertAll(layout.Scopes, s => ScopeOf(s, layout.Variants, by, ref first)) };
        }

        return made;

        // The smallest level's size. The scale at rest may be negative: levels are written so that the larger side is negative,
        // or the only side positive.
        double UnitOf(Layout layout, int[] positions, int first, int count)
        {
            var all = Extent.None;
            for (int v = 0; v < layout.Variants; v++)
            {
                foreach (int i in positions)
                {
                    all = coded[i] ? all : all.With(still[v][i]);
                }

                Class? last = null;
                foreach (var one in classes[v].AsSpan(first, count))
                {
                    if (one == last)
                    {
                        continue;
                    }

                    last = one;
                    if (!extent.TryGetValue(one, out var own))
                    {
                        extent[one] = own = Extent.Of(one.Read);
                    }

                    all = all.With(own);
                }
            }

            return (all.Up > 0 && all.Down > 0 ? all.Up > all.Down * 1.0001f : all.Down > all.Up) ? -all.Smallest : all.Smallest;
        }

        CodeScope ScopeOf(Scope scope, int variants, double by, ref int next)
        {
            var units = new CodeUnit[scope.Codes.Length + scope.Still.Length];
            for (int u = 0; u < scope.Codes.Length; u++, next++)
            {
                var own = new CodeBook[variants];
                for (int v = 0; v < variants; v++)
                {
                    var one = classes[v][next];
                    if (!one.Books.TryGetValue(by, out own[v]!))
                    {
                        var book = BookOf(one, by, plain);
                        one.Books[by] = own[v] = books.TryGetValue(book, out var same) ? same : books[book] = book;
                    }
                }

                units[u] = new CodeUnit { Positions = scope.Codes[u].Positions, Bits = scope.Codes[u].Bits, Books = own };
            }

            for (int u = 0; u < scope.Still.Length; u++)
            {
                var only = new CodeBook { Size = 1, Count = 1, Levels = [Neat(still[0][scope.Still[u]] / by)], Patterns = [0] };
                units[scope.Codes.Length + u] = new CodeUnit { Positions = [scope.Still[u]], Bits = [], Books = [.. Enumerable.Repeat(only, variants)] };
            }

            return new CodeScope { Positions = scope.Positions, SignBits = scope.SignBits, Signs = scope.Signs, SignPatterns = scope.SignPatterns, Units = units };
        }
    }

    // The size of the smallest value that is not 0, and the largest each way.
    private readonly record struct Extent(float Smallest, float Up, float Down)
    {
        public static readonly Extent None = new(float.MaxValue, 0, 0);

        public Extent With(float a) => !float.IsFinite(a) ? this : new(a == 0 ? Smallest : Math.Min(Smallest, Math.Abs(a)), Math.Max(Up, a), Math.Max(Down, -a));

        public Extent With(Extent other) => new(Math.Min(Smallest, other.Smallest), Math.Max(Up, other.Up), Math.Max(Down, other.Down));

        public static Extent Of(float[] values)
        {
            var all = None;
            foreach (float a in values)
            {
                all = all.With(a);
            }

            return all;
        }
    }

    // The class of each code, with every group at its variant `variant`; `still`: the block's values with every code at 0.
    private Class[] Read(Code[] codes, int variant, out float[] still)
    {
        byte[] block = [.. _rest];
        foreach (var layout in _layouts)
        {
            Put(block, layout.VariantBits, (uint)(variant & (layout.Variants - 1)));
            foreach (var scope in layout.Scopes)
            {
                Put(block, scope.SignBits, 0);
            }
        }

        // steps[k]: the bits that differ between two patterns in a row where bit k of the second is the lowest that is 1.
        int widest = 0, left = 0;
        foreach (var code in codes)
        {
            (widest, left) = (Math.Max(widest, code.Bits.Length), left + code.Positions.Length);
        }

        var steps = new byte[widest][];
        for (int k = 0; k < widest; k++)
        {
            steps[k] = k == 0 ? new byte[_bytes] : [.. steps[k - 1]];
            foreach (var code in codes)
            {
                if (k < code.Bits.Length)
                {
                    Set(steps[k], code.Bits[k], true);
                }
            }
        }

        foreach (var code in codes)
        {
            Put(block, code.Bits, 0);
        }

        var classes = new Class[codes.Length];
        var all = new List<Class>();
        var alike = new Dictionary<(int Bits, int Size), Class>();
        for (int u = 0; u < codes.Length; u++)
        {
            var kind = (codes[u].Bits.Length, codes[u].Positions.Length);
            if (!alike.TryGetValue(kind, out classes[u]!))
            {
                all.Add(alike[kind] = classes[u] = new Class { First = u, Size = kind.Item2, Read = new float[kind.Item2 << kind.Item1] });
            }
        }

        // The values still read, those they must equal, and the code each is of.
        int[] at = new int[left], like = new int[left], of = new int[left];
        left = 0;
        for (int u = 0; u < codes.Length; u++)
        {
            for (int j = 0; j < codes[u].Positions.Length; j++, left++)
            {
                (at[left], like[left], of[left]) = (codes[u].Positions[j], codes[classes[u].First].Positions[j], u);
            }
        }

        int patterns = 1 << widest, rows = RowsOf(Math.Min(patterns, 1024));
        var blocks = new byte[rows * _bytes];
        var decoded = new float[rows * _values];
        var split = new List<(Class From, Class To)>();
        still = [];
        for (int first = 0; first < patterns; first += rows)
        {
            int count = Math.Min(rows, patterns - first);
            for (int k = 0; k < count; k++)
            {
                if (first + k > 0)
                {
                    Turn(block, steps[BitOperations.TrailingZeroCount(first + k)]);
                }

                block.CopyTo(blocks, k * _bytes);
            }

            Decode(blocks, decoded, count);
            for (int k = 0; k < count; k++)
            {
                int pattern = first + k;
                var values = decoded.AsSpan(k * _values, _values);
                if (_unmoved != 0)
                {
                    foreach (ref float v in values)
                    {
                        v = (float)(v - _unmoved);
                    }
                }

                if (pattern == 0)
                {
                    still = values.ToArray();
                }
                else if (BitOperations.IsPow2(pattern))
                {
                    left = Longer(codes, pattern, at, like, of, left);
                }

                split.Clear();
                for (int p = Differs(values, at, like, 0, left); p < left; p = Differs(values, at, like, p, left))
                {
                    int u = of[p], start = p;
                    while (start > 0 && of[start - 1] == u)
                    {
                        start--;
                    }

                    classes[u] = Other(classes[u], u, pattern, values);
                    for (int j = 0; j < classes[u].Size; j++)
                    {
                        like[start + j] = codes[classes[u].First].Positions[j];
                    }

                    p = start + classes[u].Size;
                }

                foreach (var one in all)
                {
                    if ((pattern + 1) * one.Size <= one.Read.Length)
                    {
                        int[] positions = codes[one.First].Positions;
                        for (int j = 0; j < positions.Length; j++)
                        {
                            one.Read[pattern * one.Size + j] = values[positions[j]];
                        }
                    }
                }
            }
        }

        return classes;

        // The class of code u, that reads another value than its class from here on: one split off for the same values, or a new one.
        Class Other(Class from, int u, int pattern, ReadOnlySpan<float> values)
        {
            foreach (var (whole, part) in split)
            {
                if (whole == from && Same(values, codes[u].Positions, codes[part.First].Positions))
                {
                    return part;
                }
            }

            var to = new Class { First = u, Size = from.Size, Read = new float[from.Read.Length] };
            Array.Copy(from.Read, to.Read, pattern * from.Size);
            split.Add((from, to));
            all.Add(to);
            return to;
        }

        static bool Same(ReadOnlySpan<float> values, int[] some, int[] others)
        {
            for (int j = 0; j < some.Length; j++)
            {
                if (BitConverter.SingleToInt32Bits(values[some[j]]) != BitConverter.SingleToInt32Bits(values[others[j]]))
                {
                    return false;
                }
            }

            return true;
        }
    }

    // Keeps the values of codes with more patterns than `patterns`.
    private static int Longer(Code[] codes, int patterns, int[] at, int[] like, int[] of, int count)
    {
        int kept = 0;
        for (int p = 0; p < count; p++)
        {
            if (1 << codes[of[p]].Bits.Length > patterns)
            {
                (at[kept], like[kept], of[kept]) = (at[p], like[p], of[p]);
                kept++;
            }
        }

        return kept;
    }

    // The first place from `from` on whose value is not the one it must equal, or `count`.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Differs(ReadOnlySpan<float> values, int[] at, int[] like, int from, int count)
    {
        for (int p = from; p < count; p++)
        {
            if (BitConverter.SingleToInt32Bits(values[at[p]]) != BitConverter.SingleToInt32Bits(values[like[p]]))
            {
                return p;
            }
        }

        return count;
    }

    // Flips the bits of `block` that `with` has.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Turn(Span<byte> block, ReadOnlySpan<byte> with)
    {
        int i = 0;
        for (; i + 32 <= block.Length; i += 32)
        {
            (Vector256.Create((ReadOnlySpan<byte>)block[i..]) ^ Vector256.Create(with[i..])).CopyTo(block[i..]);
        }

        for (; i < block.Length; i++)
        {
            block[i] ^= with[i];
        }
    }

    // The levels of each pattern of a code, ascending for one value; the first pattern of those that give the same.
    private static CodeBook BookOf(Class one, double by, bool plain)
    {
        int size = one.Size, patterns = one.Read.Length / size;
        var levels = new float[one.Read.Length];
        for (int k = 0; k < levels.Length; k++)
        {
            levels[k] = (plain ? one.Read[k] : Neat(one.Read[k] / by)) + 0f;
        }

        if (size == 1)
        {
            uint? nan = null, up = null, down = null;
            for (int c = 0; c < patterns && plain; c++)
            {
                float v = one.Read[c];
                if (!float.IsFinite(v))
                {
                    _ = float.IsNaN(v) ? nan ??= (uint)c : v > 0 ? up ??= (uint)c : down ??= (uint)c;
                }
            }

            // As the numbers of a field are, but for levels that are finite where the value was not.
            for (int c = 0; c < patterns; c++)
            {
                levels[c] = float.IsFinite(one.Read[c]) ? levels[c] : float.NaN;
            }

            var (sorted, codes) = Sorted(levels);
            return new CodeBook { Size = 1, Count = codes.Length, Levels = sorted, Patterns = codes, NaN = nan, Up = up, Down = down };
        }

        var seen = new HashSet<int>(patterns, new EntryComparer(levels, size));
        var kept = new List<uint>(patterns);
        int count = 0;
        for (int c = 0; c < patterns; c++)
        {
            bool finite = true;
            foreach (float v in one.Read.AsSpan(c * size, size))
            {
                finite &= float.IsFinite(v);
            }

            if (finite && seen.Add(c))
            {
                kept.Add((uint)c);
            }
        }

        var entries = new float[kept.Count * size];
        foreach (uint c in kept)
        {
            levels.AsSpan((int)c * size, size).CopyTo(entries.AsSpan(size * count++));
        }

        return new CodeBook { Size = size, Count = count, Levels = entries, Patterns = [.. kept] };
    }

    // Entries of a table by their levels.
    private sealed class EntryComparer(float[] levels, int size) : IEqualityComparer<int>
    {
        public bool Equals(int x, int y) => levels.AsSpan(x * size, size).SequenceEqual(levels.AsSpan(y * size, size));

        public int GetHashCode(int entry)
        {
            var hash = new HashCode();
            foreach (float level in levels.AsSpan(entry * size, size))
            {
                hash.Add(level);
            }

            return hash.ToHashCode();
        }
    }

    // The structure against the decoder on random choices: the largest difference, a part of the block's largest value.
    private double Check(BlockStructure s)
    {
        // Every value many times, and most often in short blocks.
        int left = Math.Clamp((1 << 16) / _values, 64, 256), rows = RowsOf(left);
        var blocks = new byte[rows * _bytes];
        var decoded = new float[rows * _values];
        var expected = new double[rows * _values];
        double worst = 0;
        for (; left > 0; left -= rows)
        {
            int count = Math.Min(rows, left);
            double[] sizes = Choose(s, blocks, expected, count);
            Decode(blocks, decoded, count);
            for (int k = 0; k < count; k++)
            {
                worst = Math.Max(worst, Furthest(decoded.AsSpan(k * _values, _values), expected.AsSpan(k * _values, _values), sizes[k]));
            }
        }

        return worst;
    }

    // The largest difference, a part of `size`.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static double Furthest(ReadOnlySpan<float> values, ReadOnlySpan<double> expected, double size)
    {
        double worst = 0;
        for (int i = 0; i < values.Length && size > 1e-30; i++)
        {
            double off = Math.Abs(values[i] - expected[i]) / size;
            worst = double.IsNaN(off) ? double.PositiveInfinity : Math.Max(worst, off);
        }

        return worst;
    }

    // Writes random choices of a structure's numbers and codes to each block, a code to all of them after another: what the
    // values are to be, and the largest of each block.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private double[] Choose(BlockStructure s, byte[] blocks, double[] expected, int count)
    {
        double[] scale = new double[count], offset = new double[count], size = new double[count], times = new double[count], by = new double[count];
        int[] variant = new int[count], signs = new int[count];
        Array.Clear(expected);
        for (int k = 0; k < count; k++)
        {
            (scale[k], offset[k]) = (Pick(s.Scale, 1, Block(blocks, k)), Pick(s.Offset, 0, Block(blocks, k)));
        }

        foreach (var g in s.Groups)
        {
            for (int k = 0; k < count; k++)
            {
                var block = Block(blocks, k);
                double multiplier = Pick(g.Scale, 1, block);
                by[k] = g.Offset.Any ? Pick(g.Offset, 0, block) * (s.Offset.Any ? offset[k] : 1) : offset[k];
                by[k] *= s.Tie == OffsetTie.Block ? scale[k] : s.Tie == OffsetTie.Group ? scale[k] * multiplier : 1;
                (times[k], variant[k]) = (scale[k] * multiplier, _random.Next(g.Variants));
                size[k] = Math.Max(size[k], Math.Abs(by[k]));
                Put(block, g.VariantBits, (uint)variant[k]);
            }

            foreach (var scope in g.Scopes)
            {
                for (int k = 0; k < count && scope.Signs != SignForm.None; k++)
                {
                    do
                    {
                        signs[k] = _random.Next(1 << scope.Positions.Length);
                    }
                    while (scope.SignPatterns[signs[k]] < 0);
                    Put(Block(blocks, k), scope.SignBits, (uint)scope.SignPatterns[signs[k]]);
                }

                foreach (var unit in scope.Units)
                {
                    for (int k = 0; k < count; k++)
                    {
                        var book = unit.Books[variant[k]];
                        int entry = _random.Next(book.Count);
                        Put(Block(blocks, k), unit.Bits, book.Patterns[entry]);
                        for (int j = 0; j < unit.Positions.Length; j++)
                        {
                            bool turned = scope.Signs != SignForm.None && (signs[k] >> Array.IndexOf(scope.Positions, unit.Positions[j]) & 1) != 0;
                            double value = times[k] * book.Levels[entry * book.Size + j] * (turned ? -1.0 : 1);
                            expected[k * _values + unit.Positions[j]] = value + by[k];
                            size[k] = Math.Max(size[k], Math.Abs(value));
                        }
                    }
                }
            }
        }

        return size;
    }

    // A random number of a field's, written to the block.
    private double Pick(NumberSet numbers, double none, Span<byte> block)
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
