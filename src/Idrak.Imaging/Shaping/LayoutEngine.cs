// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;

namespace Idrak.Imaging.Shaping;

/// <summary>What one shaping pass works on: the glyphs, the font's GDEF, and where ligature ids come from.</summary>
internal sealed class LayoutContext(IFontFace font, GlyphDefinitions definitions, List<ShapingGlyph> glyphs, bool rightToLeft)
{
    public IFontFace Font { get; } = font;

    public GlyphDefinitions Definitions { get; } = definitions;

    public List<ShapingGlyph> Glyphs { get; } = glyphs;

    public bool RightToLeft { get; } = rightToLeft;

    /// <summary>The run's seed: what an alternate substitution applied with <see cref="LayoutEngine.RandomAlternate"/> picks from.</summary>
    public int Seed { get; init; }

    /// <summary>
    /// Where the run's cuts are recorded unsafe, or null when nobody asks: position c of the text at c - <see cref="CutBase"/>,
    /// true when a lookup applied over glyphs on both sides of c (the run cut at c and shaped in two would differ).
    /// </summary>
    public bool[]? UnsafeCuts { get; init; }

    /// <summary>The text position of <see cref="UnsafeCuts"/>' first entry (the run's start).</summary>
    public int CutBase { get; init; }

    private int _ligatureId;

    public int NextLigatureId() => _ligatureId = _ligatureId % 255 + 1;            // HarfBuzz's ids wrap at 3 bits; 8 here

    /// <summary>A glyph's GDEF properties after a substitution put <paramref name="glyph"/> in its place.</summary>
    public void SetGlyph(ref ShapingGlyph g, int glyph, GlyphKind fallback)
    {
        g.Glyph = glyph;
        g.Substituted = true;
        if (Definitions.HasClasses)
        {
            g.Kind = Definitions.Kind(glyph);
            g.MarkClass = Definitions.MarkClass(glyph);
        }
        else if (fallback != GlyphKind.Unclassified)
        {
            g.Kind = fallback;
        }
    }
}

/// <summary>
/// Applies GSUB and GPOS lookups to a glyph run as HarfBuzz does: lookup flags and mark filtering sets, default
/// ignorables (ZWJ, ZWNJ) skipped as its matcher skips them, contexts with nested lookups, ligature components and
/// marks between them, multiple substitutions, pair, cursive and mark attachment.
/// </summary>
internal sealed class LayoutEngine(LayoutContext context, LayoutTable table, bool positioning)
{
    /// <summary>The alternate that asks an alternate substitution to pick per glyph: itself or one of its alternates, from the run's seed, the glyph and its cluster.</summary>
    public const int RandomAlternate = -1;

    private const int MaxNesting = 64;

    private readonly LayoutContext _c = context;
    private readonly LayoutTable _table = table;
    private readonly bool _positioning = positioning;
    private Lookup _lookup;
    private uint _mask;
    private bool _autoZwj, _autoZwnj;
    private int _alternate;
    private int _nesting;

    // Each nesting level's matched positions (MatchInput), made when a level first matches and reused.
    private readonly int[]?[] _positions = new int[]?[MaxNesting + 1];

    private List<ShapingGlyph> G => _c.Glyphs;

    private ReadOnlySpan<byte> T => _table.Data.Span;

    /// <summary>
    /// Applies <paramref name="lookup"/> over the run to the glyphs carrying <paramref name="mask"/>; an alternate
    /// substitution takes the alternate <paramref name="alternate"/> (0: the first; past the last: none, as HarfBuzz).
    /// </summary>
    public void Apply(Lookup lookup, uint mask, bool autoZwj = true, bool autoZwnj = true, int alternate = 0)
    {
        (_lookup, _mask, _autoZwj, _autoZwnj, _alternate) = (lookup, mask, autoZwj, autoZwnj, alternate);
        if (!_positioning && lookup.Type == 8)
        {
            for (int i = G.Count - 1; i >= 0; i--)
            {
                var g = G[i];
                if (lookup.CanStart(g.Glyph) && (g.Mask & mask) != 0 && !Ignored(g, lookup))
                {
                    for (int k = 0; k < lookup.Subtables.Length; k++)
                    {
                        if (lookup.Types[k] == 8 && ReverseChain(lookup.Subtables[k], i))
                        {
                            break;
                        }
                    }
                }
            }

            return;
        }

        for (int i = 0; i < G.Count;)
        {
            var g = G[i];
            if (!lookup.CanStart(g.Glyph) || (g.Mask & mask) == 0 || Ignored(g, lookup))      // no subtable starts on it: none tried
            {
                i++;
                continue;
            }

            int next = ApplyAt(lookup, i);
            i = next >= 0 ? next : i + 1;
        }
    }

    // The lookup's subtables at position i, the first that applies: the position after what it handled, or -1 (at once
    // when no subtable starts on its glyph: each would turn it away at its first test).
    private int ApplyAt(Lookup lookup, int i)
    {
        if (!lookup.CanStart(G[i].Glyph))
        {
            return -1;
        }

        var saved = _lookup;
        _lookup = lookup;
        try
        {
            for (int k = 0; k < lookup.Subtables.Length; k++)
            {
                int sub = lookup.Subtables[k], type = lookup.Types[k];              // each subtable by its own type (an extension's inner one)
                int next = _positioning ? PositionAt(type, sub, i) : SubstituteAt(type, sub, i);
                if (next >= 0)
                {
                    return next;
                }
            }

            return -1;
        }
        finally
        {
            _lookup = saved;
        }
    }

    // ---------------------------------------------------------------- matching

    // A lookup applied over the glyphs from lo to hi (a match with its backtrack and lookahead, a pair, an attachment):
    // every cut inside the clusters they hold is unsafe, the text after the first one's to the last one's included.
    // Called before the glyphs change (a ligature merges their clusters).
    private void Touched(int lo, int hi)
    {
        if (_c.UnsafeCuts is not { } cuts || hi <= lo)
        {
            return;
        }

        var span = CollectionsMarshal.AsSpan(G);
        int first = int.MaxValue, last = int.MinValue;
        for (int k = lo; k <= hi; k++)
        {
            first = Math.Min(first, span[k].Cluster);
            last = Math.Max(last, span[k].Cluster);
        }

        for (int c = Math.Max(first + 1, _c.CutBase); c <= last && c - _c.CutBase < cuts.Length; c++)
        {
            cuts[c - _c.CutBase] = true;
        }
    }

    private bool Ignored(in ShapingGlyph g, Lookup lookup)
    {
        int flags = lookup.Flags;
        switch (g.Kind)
        {
            case GlyphKind.Base when (flags & Lookup.IgnoreBases) != 0:
            case GlyphKind.Ligature when (flags & Lookup.IgnoreLigatures) != 0:
                return true;
            case GlyphKind.Mark:
                if ((flags & Lookup.IgnoreMarks) != 0)
                {
                    return true;
                }

                if ((flags & Lookup.UseMarkSet) != 0)
                {
                    return !_c.Definitions.InMarkSet(lookup.MarkSet, g.Glyph);
                }

                return lookup.MarkAttachment != 0 && g.MarkClass != lookup.MarkAttachment;
            default:
                return false;
        }
    }

    // A glyph a match may step over: one the lookup ignores (always), or ZWJ / ZWNJ when this match ignores them (unless it matches).
    private enum Skip
    {
        No, Yes, Maybe,
    }

    private Skip MaySkip(in ShapingGlyph g, bool contextMatch, Lookup lookup)
    {
        if (Ignored(g, lookup))
        {
            return Skip.Yes;
        }

        if (g.Ignorable)
        {
            bool ignoreZwnj = _positioning || (contextMatch && _autoZwnj);
            bool ignoreZwj = _positioning || contextMatch || _autoZwj;
            if ((g.IsZwnj && ignoreZwnj) || (g.IsZwj && ignoreZwj) || (!g.IsZwj && !g.IsZwnj))
            {
                return Skip.Maybe;
            }
        }

        return Skip.No;
    }

    // How a match tests the glyph at index k of a sequence, read from the table and held by value (no delegate, nothing
    // made per try): the value at `values + 2 * k` is a glyph id (Glyphs), a class of the class definition at `at`
    // (Classes), or the offset from `at` of a coverage the glyph is in (Coverages); Any takes every glyph.
    private enum MatchKind : byte
    {
        Any, Glyphs, Classes, Coverages,
    }

    private readonly struct Matcher(MatchKind kind, int values, int at)
    {
        public static Matcher Any => default;

        public bool Matches(ReadOnlySpan<byte> t, int k, int glyph) => kind switch
        {
            MatchKind.Glyphs => glyph == Bytes.U16(t, values + 2 * k),
            MatchKind.Classes => Bytes.Class(t, at, glyph) == Bytes.U16(t, values + 2 * k),
            MatchKind.Coverages => Bytes.Coverage(t, at + Bytes.U16(t, values + 2 * k), glyph) >= 0,
            _ => true,
        };
    }

    // The next glyph after `from` that a match takes (forward or backward), testing it as `matcher` tests index k; -1 when none.
    private int Step(int from, bool forward, bool contextMatch, Matcher matcher, int k)
    {
        var lookup = _lookup;
        var t = T;
        for (int j = forward ? from + 1 : from - 1; forward ? j < G.Count : j >= 0; j += forward ? 1 : -1)
        {
            var g = G[j];
            var skip = MaySkip(g, contextMatch, lookup);
            if (skip == Skip.Yes)
            {
                continue;
            }

            bool maskOk = contextMatch || (g.Mask & _mask) != 0;
            bool match = maskOk && matcher.Matches(t, k, g.Glyph);
            if (match && skip != Skip.Yes)
            {
                return j;
            }

            if (skip == Skip.No)
            {
                return -1;
            }
        }

        return -1;
    }

    // The input sequence after the first glyph (at `start`), index k tested as `matcher` tests it: true with the positions
    // of each matched glyph, written to this nesting level's positions (a nested lookup's match, one level down, writes
    // its own), so a try made and rejected allocates nothing.
    private bool MatchInput(int start, int count, Matcher matcher, out Span<int> positions)
    {
        ref int[]? held = ref _positions[_nesting];
        if (held is null || held.Length < count)
        {
            held = new int[Math.Max(count, 16)];
        }

        positions = held.AsSpan(0, count);
        positions[0] = start;
        int at = start;
        for (int k = 1; k < count; k++)
        {
            at = Step(at, forward: true, contextMatch: false, matcher, k);
            if (at < 0)
            {
                return false;
            }

            positions[k] = at;
        }

        return true;
    }

    // The backtrack before `start`: the position of its farthest glyph (start itself when it has none), or -1.
    private int MatchBacktrack(int start, int count, Matcher matcher)
    {
        int at = start;
        for (int k = 0; k < count; k++)
        {
            at = Step(at, forward: false, contextMatch: true, matcher, k);
            if (at < 0)
            {
                return -1;
            }
        }

        return at;
    }

    // The lookahead after `end`: the position of its farthest glyph (end itself when it has none), or -1.
    private int MatchLookahead(int end, int count, Matcher matcher)
    {
        int at = end;
        for (int k = 0; k < count; k++)
        {
            at = Step(at, forward: true, contextMatch: true, matcher, k);
            if (at < 0)
            {
                return -1;
            }
        }

        return at;
    }

    // Nested lookups at the matched positions (sequence index, lookup index records at `records`), then the position
    // after the matched input as it stands.
    private int ApplyRecords(Span<int> positions, int records, int count)
    {
        var t = T;
        int end = positions[^1] + 1;
        if (_nesting >= MaxNesting)
        {
            return end;
        }

        for (int r = 0; r < count; r++)
        {
            int sequence = Bytes.U16(t, records + 4 * r), lookupIndex = Bytes.U16(t, records + 4 * r + 2);
            if (sequence >= positions.Length || lookupIndex >= _table.Lookups.Length)
            {
                continue;
            }

            int at = positions[sequence];
            if (at >= G.Count)
            {
                continue;
            }

            int before = G.Count;
            _nesting++;
            try
            {
                ApplyAt(_table.Lookups[lookupIndex], at);
            }
            finally
            {
                _nesting--;
            }

            int delta = G.Count - before;
            if (delta != 0)
            {
                for (int k = sequence + 1; k < positions.Length; k++)
                {
                    positions[k] = Math.Max(at + 1, positions[k] + delta);
                }

                end = Math.Max(at + 1, end + delta);
            }
        }

        return Math.Min(end, G.Count);
    }

    // ---------------------------------------------------------------- GSUB

    private int SubstituteAt(int type, int sub, int i)
    {
        var t = T;
        int glyph = G[i].Glyph;
        switch (type)
        {
            case 1:
            {
                int format = Bytes.U16(t, sub), index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph);
                if (index < 0)
                {
                    return -1;
                }

                int replacement = format == 1 ? (glyph + Bytes.I16(t, sub + 4)) & 0xFFFF : Bytes.U16(t, sub + 6 + 2 * index);
                Replace(i, replacement);
                return i + 1;
            }

            case 2:
            {
                int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph);
                if (index < 0 || index >= Bytes.U16(t, sub + 4))
                {
                    return -1;
                }

                int sequence = sub + Bytes.U16(t, sub + 6 + 2 * index);
                int count = Bytes.U16(t, sequence);
                if (count == 1)
                {
                    Replace(i, Bytes.U16(t, sequence + 2));
                    return i + 1;
                }

                // As HarfBuzz: each part is numbered from 0 (a mark later attaches to the first), unless the glyph sits in a
                // ligature, whose numbering it keeps; parts of a ligature are bases when the font gives no classes.
                var source = G[i];
                var kind = source.Kind == GlyphKind.Ligature ? GlyphKind.Base : GlyphKind.Unclassified;
                G.RemoveAt(i);
                for (int k = 0; k < count; k++)
                {
                    var part = source;
                    _c.SetGlyph(ref part, Bytes.U16(t, sequence + 2 + 2 * k), kind);
                    part.Multiplied = true;
                    if (source.LigatureId == 0)
                    {
                        part.LigatureComponent = k;
                    }

                    G.Insert(i + k, part);
                }

                return i + count;
            }

            case 3:
            {
                int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph);
                if (index < 0 || index >= Bytes.U16(t, sub + 4))
                {
                    return -1;
                }

                int set = sub + Bytes.U16(t, sub + 6 + 2 * index);
                int alternate = _alternate;
                if (alternate == RandomAlternate)
                {
                    // Itself (0) or one of its alternates, picked from the seed, the glyph and its cluster: the same each time.
                    alternate = Pick(_c.Seed, G[i].Cluster, glyph, Bytes.U16(t, set) + 1) - 1;
                    if (alternate < 0)
                    {
                        return -1;
                    }
                }

                if (alternate >= Bytes.U16(t, set))
                {
                    return -1;                                                  // no alternate that far (or none at all)
                }

                Replace(i, Bytes.U16(t, set + 2 + 2 * alternate));              // the feature's value less one: 0, the first, by default
                return i + 1;
            }

            case 4:
                return Ligate(sub, i);
            case 5:
                return Context(sub, i);
            case 6:
                return ChainContext(sub, i);
            default:
                return -1;
        }
    }

    // A number from 0 to choices - 1 from the seed, the cluster and the glyph (SplitMix64: the same on every machine).
    private static int Pick(int seed, int cluster, int glyph, int choices)
    {
        ulong z = ((ulong)(uint)seed << 32 | (uint)cluster) + (ulong)(uint)glyph * 0xD1B54A32D192ED03UL + 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return (int)((z ^ (z >> 31)) % (ulong)choices);
    }

    private void Replace(int i, int glyph)
    {
        var span = CollectionsMarshal.AsSpan(G);
        _c.SetGlyph(ref span[i], glyph, GlyphKind.Unclassified);
    }

    private int Ligate(int sub, int i)
    {
        var t = T;
        int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), G[i].Glyph);
        if (index < 0 || index >= Bytes.U16(t, sub + 4))
        {
            return -1;
        }

        int set = sub + Bytes.U16(t, sub + 6 + 2 * index);
        int ligatures = Bytes.U16(t, set);
        for (int l = 0; l < ligatures; l++)
        {
            int ligature = set + Bytes.U16(t, set + 2 + 2 * l);
            int components = Bytes.U16(t, ligature + 2);

            // The components after the first: glyph ids from ligature + 4 (index k at ligature + 2 + 2 * k).
            if (!MatchInput(i, components, new Matcher(MatchKind.Glyphs, ligature + 2, 0), out var positions))
            {
                continue;
            }

            Touched(positions[0], positions[^1]);
            MakeLigature(positions, Bytes.U16(t, ligature));
            return i + 1 + CountBetween(positions);
        }

        return -1;
    }

    private static int CountBetween(ReadOnlySpan<int> positions) => positions[^1] - positions[0] - (positions.Length - 1);

    // The first component becomes the ligature; the other components go; marks between them stay after it, each told
    // which component it sat on; every glyph of the span takes the span's first cluster.
    private void MakeLigature(ReadOnlySpan<int> positions, int ligatureGlyph)
    {
        var span = CollectionsMarshal.AsSpan(G);
        int first = positions[0], last = positions[^1];
        bool marksOnly = true;
        foreach (int p in positions)
        {
            marksOnly &= span[p].IsMark;
        }

        // The span's clusters merged, with the glyphs beside it that shared its ends' clusters (HarfBuzz's merge_clusters).
        OpenTypeShaper.MergeClusters(span, first, last + 1);
        int cluster = span[first].Cluster;

        int ligatureId = marksOnly ? 0 : _c.NextLigatureId();
        int componentsSoFar = span[first].Components;
        int lastComponents = span[first].Components;
        int lastId = span[first].LigatureId;
        ref var head = ref span[first];
        _c.SetGlyph(ref head, ligatureGlyph, marksOnly ? GlyphKind.Mark : GlyphKind.Ligature);
        int totalComponents = 0;
        foreach (int p in positions)
        {
            totalComponents += Math.Max(1, span[p].Components);
        }

        head.Components = totalComponents;
        head.LigatureId = ligatureId;
        head.LigatureComponent = 0;
        head.Cluster = cluster;

        var keep = new List<int>();
        for (int k = 1; k < positions.Length; k++)
        {
            for (int m = positions[k - 1] + 1; m < positions[k]; m++)
            {
                ref var mark = ref span[m];
                if (ligatureId != 0)
                {
                    int component = mark.LigatureComponent == 0 ? lastComponents : mark.LigatureComponent;
                    mark.LigatureComponent = componentsSoFar - lastComponents + Math.Min(component, lastComponents);
                    mark.LigatureId = ligatureId;
                }

                mark.Cluster = cluster;
                keep.Add(m);
            }

            lastId = span[positions[k]].LigatureId;
            lastComponents = Math.Max(1, span[positions[k]].Components);
            componentsSoFar += lastComponents;
        }

        // Marks right after the ligature that belonged to its last component follow it there.
        if (ligatureId != 0 && lastId != 0)
        {
            for (int m = last + 1; m < span.Length && span[m].LigatureId == lastId && span[m].LigatureComponent != 0; m++)
            {
                ref var mark = ref span[m];
                mark.LigatureComponent = componentsSoFar - lastComponents + Math.Min(mark.LigatureComponent, lastComponents);
                mark.LigatureId = ligatureId;
            }
        }

        // Remove the other components (from the end, so positions stay right).
        for (int k = positions.Length - 1; k >= 1; k--)
        {
            G.RemoveAt(positions[k]);
        }
    }

    private int Context(int sub, int i)
    {
        var t = T;
        int format = Bytes.U16(t, sub);
        int glyph = G[i].Glyph;
        switch (format)
        {
            case 1:
            {
                int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph);
                if (index < 0 || index >= Bytes.U16(t, sub + 4))
                {
                    return -1;
                }

                int set = sub + Bytes.U16(t, sub + 6 + 2 * index);
                int rules = Bytes.U16(t, set);
                for (int r = 0; r < rules; r++)
                {
                    int rule = set + Bytes.U16(t, set + 2 + 2 * r);
                    int count = Bytes.U16(t, rule), records = Bytes.U16(t, rule + 2);

                    // The input after the first glyph: glyph ids from rule + 4 (index k at rule + 2 + 2 * k).
                    if (MatchInput(i, Math.Max(1, count), new Matcher(MatchKind.Glyphs, rule + 2, 0), out var positions))
                    {
                        Touched(i, positions[^1]);
                        return ApplyRecords(positions, rule + 4 + 2 * (count - 1), records);
                    }
                }

                return -1;
            }

            case 2:
            {
                if (Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph) < 0)
                {
                    return -1;
                }

                int classes = sub + Bytes.U16(t, sub + 4);
                int first = Bytes.Class(t, classes, glyph);
                if (first >= Bytes.U16(t, sub + 6) || Bytes.U16(t, sub + 8 + 2 * first) == 0)
                {
                    return -1;
                }

                int set = sub + Bytes.U16(t, sub + 8 + 2 * first);
                int rules = Bytes.U16(t, set);
                for (int r = 0; r < rules; r++)
                {
                    int rule = set + Bytes.U16(t, set + 2 + 2 * r);
                    int count = Bytes.U16(t, rule), records = Bytes.U16(t, rule + 2);

                    // The input after the first glyph: classes from rule + 4 (index k at rule + 2 + 2 * k).
                    if (MatchInput(i, Math.Max(1, count), new Matcher(MatchKind.Classes, rule + 2, classes), out var positions))
                    {
                        Touched(i, positions[^1]);
                        return ApplyRecords(positions, rule + 4 + 2 * (count - 1), records);
                    }
                }

                return -1;
            }

            case 3:
            {
                int count = Bytes.U16(t, sub + 2), records = Bytes.U16(t, sub + 4);
                if (count == 0 || Bytes.Coverage(t, sub + Bytes.U16(t, sub + 6), glyph) < 0)
                {
                    return -1;
                }

                // Index k's coverage at the offset from the subtable at sub + 6 + 2 * k.
                if (!MatchInput(i, count, new Matcher(MatchKind.Coverages, sub + 6, sub), out var positions))
                {
                    return -1;
                }

                Touched(i, positions[^1]);
                return ApplyRecords(positions, sub + 6 + 2 * count, records);
            }

            default:
                return -1;
        }
    }

    private int ChainContext(int sub, int i)
    {
        var t = T;
        int format = Bytes.U16(t, sub);
        int glyph = G[i].Glyph;
        switch (format)
        {
            case 1:
            {
                int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph);
                if (index < 0 || index >= Bytes.U16(t, sub + 4))
                {
                    return -1;
                }

                int set = sub + Bytes.U16(t, sub + 6 + 2 * index);
                int rules = Bytes.U16(t, set);
                for (int r = 0; r < rules; r++)
                {
                    int rule = set + Bytes.U16(t, set + 2 + 2 * r);
                    int result = ChainRule(rule, i, MatchKind.Glyphs, 0, 0, 0);
                    if (result >= 0)
                    {
                        return result;
                    }
                }

                return -1;
            }

            case 2:
            {
                if (Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph) < 0)
                {
                    return -1;
                }

                int backtrackClasses = Bytes.U16(t, sub + 4) is int b and > 0 ? sub + b : 0;
                int inputClasses = Bytes.U16(t, sub + 6) is int n and > 0 ? sub + n : 0;
                int lookaheadClasses = Bytes.U16(t, sub + 8) is int a and > 0 ? sub + a : 0;
                int first = Bytes.Class(t, inputClasses, glyph);
                if (first >= Bytes.U16(t, sub + 10) || Bytes.U16(t, sub + 12 + 2 * first) == 0)
                {
                    return -1;
                }

                int set = sub + Bytes.U16(t, sub + 12 + 2 * first);
                int rules = Bytes.U16(t, set);
                for (int r = 0; r < rules; r++)
                {
                    int rule = set + Bytes.U16(t, set + 2 + 2 * r);
                    int result = ChainRule(rule, i, MatchKind.Classes, backtrackClasses, inputClasses, lookaheadClasses);
                    if (result >= 0)
                    {
                        return result;
                    }
                }

                return -1;
            }

            case 3:
            {
                int at = sub + 2;
                int backtrack = Bytes.U16(t, at), backtrackAt = at + 2;
                at = backtrackAt + 2 * backtrack;
                int input = Bytes.U16(t, at), inputAt = at + 2;
                at = inputAt + 2 * input;
                int lookahead = Bytes.U16(t, at), lookaheadAt = at + 2;
                at = lookaheadAt + 2 * lookahead;
                int records = Bytes.U16(t, at);
                if (input == 0 || Bytes.Coverage(t, sub + Bytes.U16(t, inputAt), glyph) < 0)
                {
                    return -1;
                }

                // Each list's index k: a coverage at the offset from the subtable at list + 2 * k.
                if (!MatchInput(i, input, new Matcher(MatchKind.Coverages, inputAt, sub), out var positions)
                    || MatchBacktrack(i, backtrack, new Matcher(MatchKind.Coverages, backtrackAt, sub)) is not (>= 0 and var back)
                    || MatchLookahead(positions[^1], lookahead, new Matcher(MatchKind.Coverages, lookaheadAt, sub)) is not (>= 0 and var ahead))
                {
                    return -1;
                }

                Touched(back, ahead);
                return ApplyRecords(positions, at + 2, records);
            }

            default:
                return -1;
        }
    }

    // A chain rule of format 1 or 2: its backtrack, input and lookahead values are glyph ids (Glyphs) or classes (Classes) of
    // the backtrack, input and lookahead class definitions.
    private int ChainRule(int rule, int i, MatchKind kind, int backtrackClasses, int inputClasses, int lookaheadClasses)
    {
        var t = T;
        int at = rule;
        int backtrack = Bytes.U16(t, at), backtrackAt = at + 2;
        at = backtrackAt + 2 * backtrack;
        int input = Bytes.U16(t, at), inputAt = at + 2;
        at = inputAt + 2 * Math.Max(0, input - 1);
        int lookahead = Bytes.U16(t, at), lookaheadAt = at + 2;
        at = lookaheadAt + 2 * lookahead;
        int records = Bytes.U16(t, at);
        // The input after the first glyph from inputAt (index k at inputAt - 2 + 2 * k); the backtrack and lookahead from index 0.
        if (!MatchInput(i, Math.Max(1, input), new Matcher(kind, inputAt - 2, inputClasses), out var positions)
            || MatchBacktrack(i, backtrack, new Matcher(kind, backtrackAt, backtrackClasses)) is not (>= 0 and var back)
            || MatchLookahead(positions[^1], lookahead, new Matcher(kind, lookaheadAt, lookaheadClasses)) is not (>= 0 and var ahead))
        {
            return -1;
        }

        Touched(back, ahead);
        return ApplyRecords(positions, at + 2, records);
    }

    private bool ReverseChain(int sub, int i)
    {
        var t = T;
        int glyph = G[i].Glyph;
        int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), glyph);
        if (index < 0)
        {
            return false;
        }

        int at = sub + 4;
        int backtrack = Bytes.U16(t, at), backtrackAt = at + 2;
        at = backtrackAt + 2 * backtrack;
        int lookahead = Bytes.U16(t, at), lookaheadAt = at + 2;
        at = lookaheadAt + 2 * lookahead;
        int count = Bytes.U16(t, at);
        if (index >= count)
        {
            return false;
        }

        if (MatchBacktrack(i, backtrack, new Matcher(MatchKind.Coverages, backtrackAt, sub)) is not (>= 0 and var back)
            || MatchLookahead(i, lookahead, new Matcher(MatchKind.Coverages, lookaheadAt, sub)) is not (>= 0 and var ahead))
        {
            return false;
        }

        Touched(back, ahead);
        Replace(i, Bytes.U16(t, at + 2 + 2 * index));
        return true;
    }

    // ---------------------------------------------------------------- GPOS

    private int PositionAt(int type, int sub, int i)
    {
        switch (type)
        {
            case 1:
                return Single(sub, i);
            case 2:
                return Pair(sub, i);
            case 3:
                return Cursive(sub, i);
            case 4:
                return MarkToBase(sub, i);
            case 5:
                return MarkToLigature(sub, i);
            case 6:
                return MarkToMark(sub, i);
            case 7:
                return Context(sub, i);
            case 8:
                return ChainContext(sub, i);
            default:
                return -1;
        }
    }

    private static int ValueSize(int format) => 2 * BitOperations.PopCount((uint)(format & 0xFF));

    // A value record's placements and horizontal advance (device tables and vertical advance are not used for horizontal text).
    private void AddValue(int glyphIndex, int format, int at)
    {
        var t = T;
        var span = CollectionsMarshal.AsSpan(G);
        ref var g = ref span[glyphIndex];
        if ((format & 1) != 0)
        {
            g.XOffset += Bytes.I16(t, at);
            at += 2;
        }

        if ((format & 2) != 0)
        {
            g.YOffset += Bytes.I16(t, at);
            at += 2;
        }

        if ((format & 4) != 0)
        {
            g.XAdvance += Bytes.I16(t, at);
        }
    }

    private int Single(int sub, int i)
    {
        var t = T;
        int format = Bytes.U16(t, sub), valueFormat = Bytes.U16(t, sub + 4);
        int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), G[i].Glyph);
        if (index < 0)
        {
            return -1;
        }

        AddValue(i, valueFormat, format == 1 ? sub + 6 : sub + 8 + index * ValueSize(valueFormat));
        return i + 1;
    }

    private int Pair(int sub, int i)
    {
        var t = T;
        int format = Bytes.U16(t, sub);
        int index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), G[i].Glyph);
        if (index < 0)
        {
            return -1;
        }

        int j = Step(i, forward: true, contextMatch: false, Matcher.Any, 0);
        if (j < 0)
        {
            return -1;
        }

        int format1 = Bytes.U16(t, sub + 4), format2 = Bytes.U16(t, sub + 6);
        int size1 = ValueSize(format1), size2 = ValueSize(format2);
        int second = G[j].Glyph;
        if (format == 1)
        {
            if (index >= Bytes.U16(t, sub + 8))
            {
                return -1;
            }

            int set = sub + Bytes.U16(t, sub + 10 + 2 * index);
            int count = Bytes.U16(t, set), record = 2 + size1 + size2;
            int lo = 0, hi = count - 1;
            while (lo <= hi)
            {
                int mid = (lo + hi) >>> 1, at = set + 2 + record * mid;
                int glyph = Bytes.U16(t, at);
                if (glyph == second)
                {
                    Touched(i, j);
                    AddValue(i, format1, at + 2);
                    AddValue(j, format2, at + 2 + size1);
                    return format2 != 0 ? j + 1 : j;
                }

                if (glyph < second)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid - 1;
                }
            }

            return -1;
        }

        if (format == 2)
        {
            int class1 = Bytes.Class(t, sub + Bytes.U16(t, sub + 8), G[i].Glyph), class2 = Bytes.Class(t, sub + Bytes.U16(t, sub + 10), second);
            int count1 = Bytes.U16(t, sub + 12), count2 = Bytes.U16(t, sub + 14);
            if (class1 >= count1 || class2 >= count2)
            {
                return -1;
            }

            int at = sub + 16 + (class1 * count2 + class2) * (size1 + size2);
            Touched(i, j);
            AddValue(i, format1, at);
            AddValue(j, format2, at + size1);
            return format2 != 0 ? j + 1 : j;
        }

        return -1;
    }

    private (int X, int Y)? Anchor(int at)
    {
        if (at <= 0)
        {
            return null;
        }

        var t = T;
        return (Bytes.I16(t, at + 2), Bytes.I16(t, at + 4));
    }

    private int Cursive(int sub, int i)
    {
        var t = T;
        int coverage = sub + Bytes.U16(t, sub + 2), count = Bytes.U16(t, sub + 4);
        int thisIndex = Bytes.Coverage(t, coverage, G[i].Glyph);
        if (thisIndex < 0 || thisIndex >= count)
        {
            return -1;
        }

        int entryOffset = Bytes.U16(t, sub + 6 + 4 * thisIndex);
        if (entryOffset == 0)
        {
            return -1;
        }

        int p = Step(i, forward: false, contextMatch: false, Matcher.Any, 0);
        if (p < 0)
        {
            return -1;
        }

        int prevIndex = Bytes.Coverage(t, coverage, G[p].Glyph);
        if (prevIndex < 0 || prevIndex >= count)
        {
            return -1;
        }

        int exitOffset = Bytes.U16(t, sub + 6 + 4 * prevIndex + 2);
        if (exitOffset == 0)
        {
            return -1;
        }

        var (exitX, exitY) = Anchor(sub + exitOffset)!.Value;
        var (entryX, entryY) = Anchor(sub + entryOffset)!.Value;
        Touched(p, i);
        var span = CollectionsMarshal.AsSpan(G);
        ref var prev = ref span[p];
        ref var cur = ref span[i];
        if (!_c.RightToLeft)
        {
            prev.XAdvance = exitX + prev.XOffset;
            int d = entryX + cur.XOffset;
            cur.XAdvance -= d;
            cur.XOffset -= d;
        }
        else
        {
            int d = exitX + prev.XOffset;
            prev.XAdvance -= d;
            prev.XOffset -= d;
            cur.XAdvance = entryX + cur.XOffset;
        }

        // The child hangs on its parent: the earlier glyph on the later one for a right-to-left lookup, else the reverse.
        int child = p, parent = i, yOffset = entryY - exitY;
        if ((_lookup.Flags & Lookup.RightToLeft) == 0)
        {
            (child, parent) = (parent, child);
            yOffset = -yOffset;
        }

        ReverseCursiveChain(child, parent);
        span[child].Attach = AttachKind.Cursive;
        span[child].AttachChain = parent - child;
        span[child].YOffset = yOffset;
        if (span[parent].AttachChain == -span[child].AttachChain)
        {
            span[parent].AttachChain = 0;
            if (span[parent].Attach == AttachKind.Cursive)
            {
                span[parent].YOffset = 0;
            }

            span[parent].Attach = AttachKind.None;
        }

        return i + 1;
    }

    // A child already hung on another glyph: its old chain is turned round so the whole tree hangs on the new parent.
    private void ReverseCursiveChain(int i, int newParent)
    {
        var span = CollectionsMarshal.AsSpan(G);
        int chain = span[i].AttachChain;
        if (chain == 0 || span[i].Attach != AttachKind.Cursive)
        {
            return;
        }

        span[i].AttachChain = 0;
        int j = i + chain;
        if (j == newParent)
        {
            return;
        }

        ReverseCursiveChain(j, newParent);
        span[j].YOffset = -span[i].YOffset;
        span[j].AttachChain = -chain;
        span[j].Attach = AttachKind.Cursive;
    }

    // The glyph before a mark that it may attach to: walking back over marks (and ZWJ, ZWNJ).
    private int PreviousNonMark(int i)
    {
        for (int j = i - 1; j >= 0; j--)
        {
            var g = G[j];
            if (g.IsMark || g.Ignorable)
            {
                continue;
            }

            return j;
        }

        return -1;
    }

    private int MarkToBase(int sub, int i)
    {
        var t = T;
        int markIndex = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), G[i].Glyph);
        if (markIndex < 0)
        {
            return -1;
        }

        // The base: the nearest glyph before that is not a mark, passing over the later parts of a multiple substitution
        // unless the table covers them (HarfBuzz's MarkBasePos: marks go on the first part of a sequence).
        int baseCoverage = sub + Bytes.U16(t, sub + 4);
        int b = -1;
        for (int j = i - 1; j >= 0; j--)
        {
            var g = G[j];
            if (g.IsMark || g.Ignorable)
            {
                continue;
            }

            if (!FirstOfSequence(j) && Bytes.Coverage(t, baseCoverage, g.Glyph) < 0)
            {
                continue;
            }

            b = j;
            break;
        }

        if (b < 0)
        {
            return -1;
        }

        int baseIndex = Bytes.Coverage(t, baseCoverage, G[b].Glyph);
        if (baseIndex < 0)
        {
            return -1;
        }

        int classCount = Bytes.U16(t, sub + 6), markArray = sub + Bytes.U16(t, sub + 8), baseArray = sub + Bytes.U16(t, sub + 10);
        if (baseIndex >= Bytes.U16(t, baseArray))
        {
            return -1;
        }

        return MarkWithAnchors(markArray, markIndex, baseArray, baseArray + 2 + 2 * classCount * baseIndex, classCount, b, i);
    }

    // Whether glyph j may take marks as a base: it is no part of a multiple substitution, or the first part, or a part
    // whose sequence a mark or another glyph broke (HarfBuzz's MarkBasePos accept, issues 740 and 1020).
    private bool FirstOfSequence(int j)
    {
        var g = G[j];
        if (!g.Multiplied || g.LigatureComponent == 0 || j == 0)
        {
            return true;
        }

        var p = G[j - 1];
        return p.IsMark || !p.Multiplied || g.LigatureId != p.LigatureId || g.LigatureComponent != p.LigatureComponent + 1;
    }

    private int MarkToLigature(int sub, int i)
    {
        var t = T;
        int markIndex = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), G[i].Glyph);
        if (markIndex < 0)
        {
            return -1;
        }

        int l = PreviousNonMark(i);
        if (l < 0)
        {
            return -1;
        }

        int ligatureIndex = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 4), G[l].Glyph);
        if (ligatureIndex < 0)
        {
            return -1;
        }

        int classCount = Bytes.U16(t, sub + 6), markArray = sub + Bytes.U16(t, sub + 8), ligatureArray = sub + Bytes.U16(t, sub + 10);
        if (ligatureIndex >= Bytes.U16(t, ligatureArray))
        {
            return -1;
        }

        int attach = ligatureArray + Bytes.U16(t, ligatureArray + 2 + 2 * ligatureIndex);
        int components = Bytes.U16(t, attach);
        if (components == 0)
        {
            return -1;
        }

        var lig = G[l];
        var mark = G[i];
        int component = lig.LigatureId != 0 && lig.LigatureId == mark.LigatureId && mark.LigatureComponent > 0
            ? Math.Min(components, mark.LigatureComponent) - 1 : components - 1;
        return MarkWithAnchors(markArray, markIndex, attach, attach + 2 + 2 * classCount * component, classCount, l, i);
    }

    private int MarkToMark(int sub, int i)
    {
        var t = T;
        int mark1Index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 2), G[i].Glyph);
        if (mark1Index < 0)
        {
            return -1;
        }

        // The mark before, skipping only what the lookup's mark filtering skips (not marks as such).
        var lookup = _lookup with { Flags = _lookup.Flags & ~(Lookup.IgnoreBases | Lookup.IgnoreLigatures | Lookup.IgnoreMarks) };
        int j = -1;
        for (int k = i - 1; k >= 0; k--)
        {
            var g = G[k];
            if (Ignored(g, lookup) || g.Ignorable)
            {
                continue;
            }

            j = k;
            break;
        }

        if (j < 0 || !G[j].IsMark)
        {
            return -1;
        }

        var cur = G[i];
        var prev = G[j];
        bool good = cur.LigatureId == prev.LigatureId
            ? cur.LigatureId == 0 || cur.LigatureComponent == prev.LigatureComponent
            : (cur.LigatureId > 0 && cur.LigatureComponent == 0) || (prev.LigatureId > 0 && prev.LigatureComponent == 0);
        if (!good)
        {
            return -1;
        }

        int mark2Index = Bytes.Coverage(t, sub + Bytes.U16(t, sub + 4), prev.Glyph);
        if (mark2Index < 0)
        {
            return -1;
        }

        int classCount = Bytes.U16(t, sub + 6), mark1Array = sub + Bytes.U16(t, sub + 8), mark2Array = sub + Bytes.U16(t, sub + 10);
        if (mark2Index >= Bytes.U16(t, mark2Array))
        {
            return -1;
        }

        return MarkWithAnchors(mark1Array, mark1Index, mark2Array, mark2Array + 2 + 2 * classCount * mark2Index, classCount, j, i);
    }

    // The mark's anchor from its MarkArray, the target's from its record (offsets relative to `recordBase`).
    private int MarkWithAnchors(int markArray, int markIndex, int recordBase, int record, int classCount, int target, int i)
    {
        var t = T;
        if (markIndex >= Bytes.U16(t, markArray))
        {
            return -1;
        }

        int markClass = Bytes.U16(t, markArray + 2 + 4 * markIndex);
        int markAnchorOffset = Bytes.U16(t, markArray + 2 + 4 * markIndex + 2);
        if (markClass >= classCount || markAnchorOffset == 0)
        {
            return -1;
        }

        int targetAnchorOffset = Bytes.U16(t, record + 2 * markClass);
        if (targetAnchorOffset == 0)
        {
            return -1;
        }

        var mark = Anchor(markArray + markAnchorOffset)!.Value;
        var anchor = Anchor(recordBase + targetAnchorOffset)!.Value;
        Touched(Math.Min(target, i), Math.Max(target, i));
        var span = CollectionsMarshal.AsSpan(G);
        ref var g = ref span[i];
        g.XOffset = anchor.X - mark.X;
        g.YOffset = anchor.Y - mark.Y;
        g.Attach = AttachKind.Mark;
        g.AttachChain = target - i;
        return i + 1;
    }
}
