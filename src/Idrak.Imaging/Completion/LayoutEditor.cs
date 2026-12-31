// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging.Completion;

/// <summary>
/// GSUB or GPOS of a font with rules added. Every subtable the font has stays as its bytes are (each lookup is written
/// again as an extension lookup whose subtables point into them); the script, feature and lookup lists around them are
/// written anew, with the added features in the scripts they serve and the added lookups where their order wants them.
/// Lookups that name others by index name them still.
/// </summary>
internal sealed class LayoutEditor
{
    private readonly bool _positioning;
    private readonly LayoutTable _old;
    private readonly List<ScriptRules> _scripts = [];
    private readonly List<FeatureRules> _features = [];
    private readonly List<AddedLookup> _added = [];

    private sealed class SystemRules
    {
        public int Required { get; set; } = -1;

        public List<int> Features { get; } = [];
    }

    private sealed class ScriptRules(uint tag)
    {
        public uint Tag { get; } = tag;

        public SystemRules? Default { get; set; }

        public List<(uint Tag, SystemRules Rules)> Languages { get; } = [];

        public IEnumerable<SystemRules> Systems => Languages.Select(l => l.Rules).Prepend(Default!).Where(s => s is not null);
    }

    private sealed class FeatureRules(uint tag)
    {
        public uint Tag { get; } = tag;

        public byte[] Parameters { get; init; } = [];

        // The font's own lookups by their old index, and the added ones.
        public List<int> Own { get; } = [];

        public List<AddedLookup> Added { get; } = [];
    }

    /// <summary>A lookup added: its type, flags and mark filtering set (-1: none), its subtables, and the font's lookup it runs before (its count: after all).</summary>
    public sealed record AddedLookup(int Type, int Flags, int MarkSet, IReadOnlyList<byte[]> Subtables, int Before)
    {
        /// <summary>The lookup its rules run where they match (see <see cref="Follow"/>), or null.</summary>
        public AddedLookup? Runs { get; init; }

        /// <summary>Where in each of its subtables that lookup's index goes.</summary>
        public IReadOnlyList<int> RunsAt { get; init; } = [];
    }

    public LayoutEditor(LayoutTable table, bool positioning)
    {
        _positioning = positioning;
        _old = table;
        var t = table.Data.Span;
        if (t.Length < 10)
        {
            return;
        }

        int features = Bytes.U16(t, 6);
        for (int i = 0; features != 0 && i < Bytes.U16(t, features); i++)
        {
            uint tag = table.FeatureTag(i);
            int at = features + Bytes.U16(t, features + 2 + 6 * i + 4);
            var feature = new FeatureRules(tag) { Parameters = ParametersOf(t, tag, at) };
            feature.Own.AddRange(table.FeatureLookups(i));
            _features.Add(feature);
        }

        int scripts = Bytes.U16(t, 4);
        for (int i = 0; scripts != 0 && i < Bytes.U16(t, scripts); i++)
        {
            int at = scripts + Bytes.U16(t, scripts + 2 + 6 * i + 4);
            var script = new ScriptRules(Bytes.Tag(t, scripts + 2 + 6 * i)) { Default = Bytes.U16(t, at) is > 0 and var d ? SystemAt(t, at + d) : null };
            for (int l = 0; l < Bytes.U16(t, at + 2); l++)
            {
                script.Languages.Add((Bytes.Tag(t, at + 4 + 6 * l), SystemAt(t, at + Bytes.U16(t, at + 4 + 6 * l + 4))));
            }

            _scripts.Add(script);
        }
    }

    /// <summary>How many lookups the font has.</summary>
    public int OwnLookups => _old.Lookups.Length;

    /// <summary>Whether anything was added.</summary>
    public bool Changed => _added.Count > 0;

    private SystemRules SystemAt(ReadOnlySpan<byte> t, int at)
    {
        var system = new SystemRules { Required = Bytes.U16(t, at + 2) is var r && r < _features.Count ? r : -1 };
        for (int i = 0; i < Bytes.U16(t, at + 4); i++)
        {
            int feature = Bytes.U16(t, at + 6 + 2 * i);
            if (feature < _features.Count)
            {
                system.Features.Add(feature);
            }
        }

        return system;
    }

    // A feature's parameters, by the kinds that have any: a stylistic set's name, a character variant's names and
    // characters, the optical size.
    private static byte[] ParametersOf(ReadOnlySpan<byte> t, uint tag, int feature)
    {
        int offset = Bytes.U16(t, feature);
        if (offset == 0)
        {
            return [];
        }

        int at = feature + offset;
        uint kind = tag >> 16;
        int length = tag == Bytes.Tag("size") ? 10 : kind == Bytes.Tag("ss  ") >> 16 ? 4 : kind == Bytes.Tag("cv  ") >> 16 ? 14 + 3 * Bytes.U16(t, at + 12) : 0;
        return length > 0 && at + length <= t.Length ? t.Slice(at, length).ToArray() : [];
    }

    /// <summary>The lookups (by the font's own index) the scripts of <paramref name="tags"/> run for <paramref name="feature"/>, in every language system.</summary>
    public SortedSet<int> LookupsOf(IReadOnlyList<string> tags, string feature)
    {
        var lookups = new SortedSet<int>();
        uint wanted = Bytes.Tag(feature);
        foreach (var script in Serving(tags))
        {
            foreach (var system in script.Systems)
            {
                foreach (int f in system.Features)
                {
                    if (_features[f].Tag == wanted)
                    {
                        lookups.UnionWith(_features[f].Own.Where(l => l < OwnLookups));
                    }
                }
            }
        }

        return lookups;
    }

    // The scripts text of `tags` is set by: those of them the table has, else the one that stands in for them.
    private List<ScriptRules> Serving(IReadOnlyList<string> tags)
    {
        var own = _scripts.FindAll(s => tags.Any(t => Bytes.Tag(t) == s.Tag));
        return own.Count > 0 ? own : StandIn() is { } other ? [other] : [];
    }

    private ScriptRules? StandIn() => ((string[])["DFLT", "dflt", "latn"]).Select(t => _scripts.Find(s => s.Tag == Bytes.Tag(t))).FirstOrDefault(s => s is not null);

    /// <summary>
    /// Adds <paramref name="lookup"/> to <paramref name="feature"/> of the scripts of <paramref name="tags"/>, in all their
    /// language systems. Where the table has none of the scripts they are made, with the rules of the script that stood in
    /// for them.
    /// </summary>
    public void Add(IReadOnlyList<string> tags, string feature, AddedLookup lookup)
    {
        if (!_added.Contains(lookup))
        {
            _added.Add(lookup);
        }

        var serving = _scripts.FindAll(s => tags.Any(t => Bytes.Tag(t) == s.Tag));
        if (serving.Count == 0)
        {
            var like = StandIn();
            foreach (string tag in tags)
            {
                var made = new ScriptRules(Bytes.Tag(tag)) { Default = Copy(like?.Default) ?? new SystemRules() };
                made.Languages.AddRange(like?.Languages.Select(l => (l.Tag, Copy(l.Rules)!)) ?? []);
                _scripts.Add(made);
                serving.Add(made);
            }
        }

        uint wanted = Bytes.Tag(feature);
        int added = -1;
        var done = new HashSet<int>();
        foreach (var script in serving)
        {
            script.Default ??= new SystemRules();
            foreach (var system in script.Systems)
            {
                int at = system.Features.FindIndex(f => _features[f].Tag == wanted);
                if (at < 0)
                {
                    if (added < 0)
                    {
                        added = _features.Count;
                        _features.Add(new FeatureRules(wanted));
                    }

                    system.Features.Add(added);
                }

                int index = at < 0 ? added : system.Features[at];
                if (done.Add(index) && !_features[index].Added.Contains(lookup))
                {
                    _features[index].Added.Add(lookup);                              // (scripts may share a feature)
                }
            }
        }
    }

    /// <summary>Adds a lookup only other lookups run: no feature has it.</summary>
    public void AddInner(AddedLookup lookup) => _added.Add(lookup);

    private static SystemRules? Copy(SystemRules? rules)
    {
        if (rules is null)
        {
            return null;
        }

        var copy = new SystemRules { Required = rules.Required };
        copy.Features.AddRange(rules.Features);
        return copy;
    }

    /// <summary>The table's bytes.</summary>
    /// <exception cref="OverflowException">Its lists do not fit the table's 16-bit offsets.</exception>
    public byte[] Write()
    {
        // The new order of the lookups, and where each old one went.
        var order = new List<(int Own, AddedLookup? Added)>();
        var place = new int[OwnLookups];
        for (int i = 0; i <= OwnLookups; i++)
        {
            foreach (var a in _added)
            {
                if (a.Before == i || (i == OwnLookups && a.Before > i))
                {
                    order.Add((-1, a));
                }
            }

            if (i < OwnLookups)
            {
                place[i] = order.Count;
                order.Add((i, null));
            }
        }

        // The features in the order of their tags, as the table wants them.
        int[] sorted = [.. Enumerable.Range(0, _features.Count).OrderBy(f => _features[f].Tag).ThenBy(f => f)];
        var rank = new int[sorted.Length];
        for (int i = 0; i < sorted.Length; i++)
        {
            rank[sorted[i]] = i;
        }

        var w = new TableWriter();
        w.U16(1);
        w.U16(0);
        int scriptSlot = w.Reserve(), featureSlot = w.Reserve(), lookupSlot = w.Reserve();
        Offset(w, scriptSlot, 0);
        Scripts(w, rank);
        Offset(w, featureSlot, 0);
        Features(w, sorted, place, order);
        Offset(w, lookupSlot, 0);

        // The lookups' headers, then an extension subtable for each of their subtables (after all the headers, so that a
        // font with thousands of subtables stays within the 16-bit offsets), the added subtables, and the font's own table
        // as it was.
        int list = w.Position, headers = 2 + 2 * order.Count, count = 0;
        foreach (var (own, added) in order)
        {
            int subtables = added?.Subtables.Count ?? _old.Lookups[own].Subtables.Length;
            int flags = added?.Flags ?? _old.Lookups[own].Flags;
            headers += 6 + 2 * subtables + ((flags & Lookup.UseMarkSet) != 0 ? 2 : 0);
            count += subtables;
        }

        var positions = new Dictionary<byte[], int>(ReferenceEqualityComparer.Instance);
        int end = list + headers + 8 * count;
        foreach (var a in _added)
        {
            foreach (byte[] sub in a.Subtables)
            {
                end = end + 3 & ~3;
                positions[sub] = end;
                end += sub.Length;
            }
        }

        int old = end + 3 & ~3;
        w.U16(order.Count);
        int at = list + 2 + 2 * order.Count;
        foreach (var (own, added) in order)
        {
            w.U16(at - list);
            int subtables = added?.Subtables.Count ?? _old.Lookups[own].Subtables.Length;
            int flags = added?.Flags ?? _old.Lookups[own].Flags;
            at += 6 + 2 * subtables + ((flags & Lookup.UseMarkSet) != 0 ? 2 : 0);
        }

        int extension = _positioning ? 9 : 7, record = list + headers;
        foreach (var (own, added) in order)
        {
            var lookup = added is null ? _old.Lookups[own] : default;
            int subtables = added?.Subtables.Count ?? lookup.Subtables.Length;
            int flags = added?.Flags ?? lookup.Flags;
            int header = w.Position;
            w.U16(extension);
            w.U16(flags);
            w.U16(subtables);
            for (int s = 0; s < subtables; s++)
            {
                w.U16(record + 8 * s - header);
            }

            if ((flags & Lookup.UseMarkSet) != 0)
            {
                w.U16(added?.MarkSet ?? lookup.MarkSet);
            }

            record += 8 * subtables;
        }

        foreach (var (own, added) in order)
        {
            var lookup = added is null ? _old.Lookups[own] : default;
            for (int s = 0; s < (added?.Subtables.Count ?? lookup.Subtables.Length); s++)
            {
                int from = w.Position;
                w.U16(1);
                w.U16(added?.Type ?? lookup.Types[s]);
                w.U32((uint)((added is null ? old + lookup.Subtables[s] : positions[added.Subtables[s]]) - from));
            }
        }

        var table = new byte[old + _old.Data.Length];
        w.ToArray().CopyTo(table, 0);
        foreach (var (sub, position) in positions)
        {
            sub.CopyTo(table, position);
        }

        foreach (var a in _added)
        {
            if (a.Runs is { } run)
            {
                int index = order.FindIndex(o => ReferenceEquals(o.Added, run));
                for (int s = 0; s < a.Subtables.Count; s++)
                {
                    BinaryPrimitives.WriteUInt16BigEndian(table.AsSpan(positions[a.Subtables[s]] + a.RunsAt[s]), checked((ushort)index));
                }
            }
        }

        _old.Data.Span.CopyTo(table.AsSpan(old));
        if (_positioning && place.Where((p, i) => p != i).Any())
        {
            foreach (int slot in NestedLookups())
            {
                int index = Bytes.U16(_old.Data.Span, slot);
                if (index < place.Length)
                {
                    BinaryPrimitives.WriteUInt16BigEndian(table.AsSpan(old + slot), (ushort)place[index]);
                }
            }
        }

        return table;
    }

    private static void Offset(TableWriter w, int slot, int start) => w.Patch(slot, checked((ushort)(w.Position - start)));

    // Scripts and language systems alike share their bytes, so a font with many languages stays small.
    private void Scripts(TableWriter w, int[] rank)
    {
        int start = w.Position;
        var scripts = _scripts.OrderBy(s => s.Tag).ToList();
        w.U16(scripts.Count);
        var slots = new int[scripts.Count];
        for (int i = 0; i < slots.Length; i++)
        {
            w.U32(scripts[i].Tag);
            slots[i] = w.Reserve();
        }

        var written = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < slots.Length; i++)
        {
            byte[] bytes = Script(scripts[i], rank);
            string key = Convert.ToHexString(bytes);
            if (!written.TryGetValue(key, out int position))
            {
                written[key] = position = w.Position;
                w.Raw(bytes);
            }

            w.Patch(slots[i], checked((ushort)(position - start)));
        }
    }

    private static byte[] Script(ScriptRules script, int[] rank)
    {
        var w = new TableWriter();
        int slot = w.Reserve();
        var languages = script.Languages.OrderBy(l => l.Tag).ToList();
        w.U16(languages.Count);
        var slots = new int[languages.Count];
        for (int i = 0; i < slots.Length; i++)
        {
            w.U32(languages[i].Tag);
            slots[i] = w.Reserve();
        }

        var written = new Dictionary<string, int>(StringComparer.Ordinal);
        void System(int at, SystemRules rules)
        {
            var one = new TableWriter();
            one.U16(0);
            one.U16(rules.Required >= 0 ? rank[rules.Required] : 0xFFFF);
            int[] features = [.. rules.Features.Select(f => rank[f]).Order()];
            one.U16(features.Length);
            foreach (int f in features)
            {
                one.U16(f);
            }

            byte[] bytes = one.ToArray();
            string key = Convert.ToHexString(bytes);
            if (!written.TryGetValue(key, out int position))
            {
                written[key] = position = w.Position;
                w.Raw(bytes);
            }

            w.Patch(at, checked((ushort)position));
        }

        if (script.Default is { } standard)
        {
            System(slot, standard);
        }

        for (int i = 0; i < slots.Length; i++)
        {
            System(slots[i], languages[i].Rules);
        }

        return w.ToArray();
    }

    private void Features(TableWriter w, int[] sorted, int[] place, List<(int Own, AddedLookup? Added)> order)
    {
        int start = w.Position;
        w.U16(sorted.Length);
        var slots = new int[sorted.Length];
        for (int i = 0; i < slots.Length; i++)
        {
            w.U32(_features[sorted[i]].Tag);
            slots[i] = w.Reserve();
        }

        for (int i = 0; i < slots.Length; i++)
        {
            var feature = _features[sorted[i]];
            w.Patch(slots[i], checked((ushort)(w.Position - start)));
            var lookups = feature.Own.Where(l => l < place.Length).Select(l => place[l]).ToList();
            foreach (var a in feature.Added)
            {
                lookups.Add(order.FindIndex(o => ReferenceEquals(o.Added, a)));
            }

            lookups.Sort();
            w.U16(feature.Parameters.Length > 0 ? 4 + 2 * lookups.Count : 0);
            w.U16(lookups.Count);
            foreach (int l in lookups)
            {
                w.U16(l);
            }

            w.Raw(feature.Parameters);
        }
    }

    // Where the font's contextual positioning rules name another lookup by its index, each place once.
    private HashSet<int> NestedLookups()
    {
        var slots = new HashSet<int>();
        foreach (var lookup in _old.Lookups)
        {
            for (int s = 0; s < lookup.Subtables.Length; s++)
            {
                if (lookup.Types[s] is 7 or 8)
                {
                    Context(lookup.Subtables[s], chain: lookup.Types[s] == 8, slots);
                }
            }
        }

        return slots;
    }

    private void Context(int at, bool chain, HashSet<int> slots)
    {
        var t = _old.Data.Span;
        int format = Bytes.U16(t, at);
        if (format == 3)
        {
            int p = at + 2;
            for (int k = 0; k < (chain ? 3 : 0); k++)
            {
                p += 2 + 2 * Bytes.U16(t, p);
            }

            int records = Bytes.U16(t, p);
            if (!chain)
            {
                records = Bytes.U16(t, at + 4);
                p = at + 4 + 2 * Bytes.U16(t, at + 2);                                // the records' count stands before the coverages
            }

            Records(p + 2, records);
            return;
        }

        if (format is not (1 or 2))
        {
            return;
        }

        int sets = at + (format == 1 ? 4 : chain ? 10 : 6);
        for (int i = 0; i < Bytes.U16(t, sets); i++)
        {
            int offset = Bytes.U16(t, sets + 2 + 2 * i);
            if (offset == 0)
            {
                continue;
            }

            int set = at + offset;
            for (int r = 0; r < Bytes.U16(t, set); r++)
            {
                int rule = set + Bytes.U16(t, set + 2 + 2 * r);
                if (!chain)
                {
                    Records(rule + 4 + 2 * Math.Max(0, Bytes.U16(t, rule) - 1), Bytes.U16(t, rule + 2));
                    continue;
                }

                int p = rule + 2 + 2 * Bytes.U16(t, rule);
                p += 2 + 2 * Math.Max(0, Bytes.U16(t, p) - 1);
                p += 2 + 2 * Bytes.U16(t, p);
                Records(p + 2, Bytes.U16(t, p));
            }
        }

        void Records(int first, int count)
        {
            for (int k = 0; k < count; k++)
            {
                slots.Add(first + 4 * k + 2);
            }
        }
    }

    // ---- subtables ----

    /// <summary>A coverage table of <paramref name="glyphs"/> (in order, each once).</summary>
    public static byte[] Coverage(IReadOnlyList<int> glyphs)
    {
        int ranges = 0;
        for (int i = 0; i < glyphs.Count; i++)
        {
            ranges += i == 0 || glyphs[i] != glyphs[i - 1] + 1 ? 1 : 0;
        }

        var w = new TableWriter();
        if (6 * ranges >= 2 * glyphs.Count)
        {
            w.U16(1);
            w.U16(glyphs.Count);
            foreach (int g in glyphs)
            {
                w.U16(g);
            }

            return w.ToArray();
        }

        w.U16(2);
        w.U16(ranges);
        for (int i = 0; i < glyphs.Count;)
        {
            int j = i;
            while (j + 1 < glyphs.Count && glyphs[j + 1] == glyphs[j] + 1)
            {
                j++;
            }

            w.U16(glyphs[i]);
            w.U16(glyphs[j]);
            w.U16(i);
            i = j + 1;
        }

        return w.ToArray();
    }

    /// <summary>Single substitutions: each glyph by the one it becomes.</summary>
    public static byte[] Single(SortedDictionary<int, int> substitutes)
    {
        var w = new TableWriter();
        w.U16(2);
        w.U16(6 + 2 * substitutes.Count);
        w.U16(substitutes.Count);
        foreach (int to in substitutes.Values)
        {
            w.U16(to);
        }

        w.Raw(Coverage([.. substitutes.Keys]));
        return w.ToArray();
    }

    /// <summary>Ligatures: the glyphs that become one, longest first.</summary>
    public static byte[] Ligatures(IReadOnlyList<(int[] Components, int Glyph)> ligatures)
    {
        var w = new TableWriter();
        var sets = ligatures.GroupBy(l => l.Components[0]).OrderBy(g => g.Key).ToList();
        w.U16(1);
        int coverage = w.Reserve();
        w.U16(sets.Count);
        var slots = new int[sets.Count];
        for (int i = 0; i < slots.Length; i++)
        {
            slots[i] = w.Reserve();
        }

        for (int i = 0; i < slots.Length; i++)
        {
            int set = w.Position;
            w.Patch(slots[i], checked((ushort)set));
            var each = sets[i].OrderByDescending(l => l.Components.Length).ToList();
            w.U16(each.Count);
            var offsets = new int[each.Count];
            for (int k = 0; k < offsets.Length; k++)
            {
                offsets[k] = w.Reserve();
            }

            for (int k = 0; k < offsets.Length; k++)
            {
                w.Patch(offsets[k], checked((ushort)(w.Position - set)));
                w.U16(each[k].Glyph);
                w.U16(each[k].Components.Length);
                foreach (int c in each[k].Components.Skip(1))
                {
                    w.U16(c);
                }
            }
        }

        w.Patch(coverage, checked((ushort)w.Position));
        w.Raw(Coverage([.. sets.Select(s => s.Key)]));
        return w.ToArray();
    }

    /// <summary>
    /// Marks attached to glyphs (letters, or marks) or, with <paramref name="ligatures"/>, to the parts of ligatures: each
    /// mark's class and own point, and each glyph's (each part's) point for every class, null where it has none.
    /// </summary>
    public static byte[] Attach(SortedDictionary<int, (int Class, int X, int Y)> marks, int classes, SortedDictionary<int, (int X, int Y)?[][]> targets, bool ligatures)
    {
        var w = new TableWriter();
        w.U16(1);
        int markCoverage = w.Reserve(), targetCoverage = w.Reserve();
        w.U16(classes);
        int markArray = w.Reserve(), targetArray = w.Reserve();
        w.Patch(markCoverage, checked((ushort)w.Position));
        w.Raw(Coverage([.. marks.Keys]));
        w.Patch(targetCoverage, checked((ushort)w.Position));
        w.Raw(Coverage([.. targets.Keys]));

        w.Patch(markArray, checked((ushort)w.Position));
        int start = w.Position;
        w.U16(marks.Count);
        var slots = new List<(int Slot, int Start, int X, int Y)>();
        foreach (var (c, x, y) in marks.Values)
        {
            w.U16(c);
            slots.Add((w.Reserve(), start, x, y));
        }

        Anchors(w, slots);
        w.Patch(targetArray, checked((ushort)w.Position));
        start = w.Position;
        w.U16(targets.Count);
        slots.Clear();
        if (!ligatures)
        {
            foreach (var points in targets.Values)
            {
                Points(w, points[0], start, slots);
            }

            Anchors(w, slots);
            return w.ToArray();
        }

        var attached = new int[targets.Count];
        for (int i = 0; i < attached.Length; i++)
        {
            attached[i] = w.Reserve();
        }

        int n = 0;
        foreach (var parts in targets.Values)
        {
            int from = w.Position;
            w.Patch(attached[n++], checked((ushort)(from - start)));
            w.U16(parts.Length);
            slots.Clear();
            foreach (var points in parts)
            {
                Points(w, points, from, slots);
            }

            Anchors(w, slots);
        }

        return w.ToArray();
    }

    /// <summary>
    /// A rule for one of <paramref name="glyphs"/> that follows <paramref name="last"/>, itself after one of
    /// <paramref name="first"/>: another lookup is run on it, whose index goes at <paramref name="runsAt"/>.
    /// </summary>
    public static byte[] Follow(IReadOnlyList<int> first, int last, IReadOnlyList<int> glyphs, out int runsAt)
    {
        var w = new TableWriter();
        w.U16(3);
        w.U16(2);
        int lastSlot = w.Reserve(), firstSlot = w.Reserve();                         // what stands before, the nearest first
        w.U16(1);
        int glyphSlot = w.Reserve();
        w.U16(0);
        w.U16(1);
        w.U16(0);
        runsAt = w.Position;
        w.U16(0);
        w.Patch(lastSlot, checked((ushort)w.Position));
        w.Raw(Coverage([last]));
        w.Patch(firstSlot, checked((ushort)w.Position));
        w.Raw(Coverage(first));
        w.Patch(glyphSlot, checked((ushort)w.Position));
        w.Raw(Coverage(glyphs));
        return w.ToArray();
    }

    private static void Points(TableWriter w, (int X, int Y)?[] points, int start, List<(int Slot, int Start, int X, int Y)> slots)
    {
        foreach (var point in points)
        {
            int slot = w.Reserve();
            if (point is var (x, y))
            {
                slots.Add((slot, start, x, y));
            }
        }
    }

    // The points the slots name, each written once.
    private static void Anchors(TableWriter w, List<(int Slot, int Start, int X, int Y)> slots)
    {
        var written = new Dictionary<(int, int), int>();
        foreach (var (slot, start, x, y) in slots)
        {
            if (!written.TryGetValue((x, y), out int position))
            {
                written[(x, y)] = position = w.Position;
                w.U16(1);
                w.I16(x);
                w.I16(y);
            }

            w.Patch(slot, checked((ushort)(position - start)));
        }
    }

    // ---- glyph definitions ----

    /// <summary>The glyphs of the coverage table at <paramref name="at"/>, in order.</summary>
    public static List<int> Covered(ReadOnlySpan<byte> t, int at)
    {
        var glyphs = new List<int>();
        int format = Bytes.U16(t, at), count = Bytes.U16(t, at + 2);
        for (int i = 0; i < count; i++)
        {
            if (format == 1)
            {
                glyphs.Add(Bytes.U16(t, at + 4 + 2 * i));
            }
            else if (format == 2)
            {
                for (int g = Bytes.U16(t, at + 4 + 6 * i), last = Bytes.U16(t, at + 6 + 6 * i); g <= last; g++)
                {
                    glyphs.Add(g);
                }
            }
        }

        return glyphs;
    }

    /// <summary>
    /// GDEF: the font's own (its attachment points and carets kept) with these glyph classes, mark attachment classes and
    /// mark sets in place of its own.
    /// </summary>
    /// <exception cref="OverflowException">It does not fit the table's 16-bit offsets.</exception>
    public static byte[] Definitions(ReadOnlySpan<byte> old, int[] classes, int[] markClasses, IReadOnlyList<List<int>> sets)
    {
        var w = new TableWriter();
        w.U16(1);
        w.U16(sets.Count > 0 ? 2 : 0);
        int classSlot = w.Reserve(), attachSlot = w.Reserve(), caretSlot = w.Reserve(), markSlot = w.Reserve();
        int setSlot = sets.Count > 0 ? w.Reserve() : 0;
        Offset(w, classSlot, 0);
        w.Raw(Classes(classes));
        if (Array.Exists(markClasses, c => c != 0))
        {
            Offset(w, markSlot, 0);
            w.Raw(Classes(markClasses));
        }

        if (sets.Count > 0)
        {
            Offset(w, setSlot, 0);
            int start = w.Position;
            w.U16(1);
            w.U16(sets.Count);
            byte[][] coverages = [.. sets.Select(Coverage)];
            int at = 4 + 4 * sets.Count;
            foreach (byte[] coverage in coverages)
            {
                w.U32((uint)at);
                at += coverage.Length;
            }

            foreach (byte[] coverage in coverages)
            {
                w.Raw(coverage);
            }
        }

        var (attach, carets) = old.Length >= 12 ? (Bytes.U16(old, 6), Bytes.U16(old, 8)) : (0, 0);
        if (attach != 0 || carets != 0)
        {
            int from = w.Position;
            w.Raw(old);
            w.Patch(attachSlot, attach == 0 ? (ushort)0 : checked((ushort)(from + attach)));
            w.Patch(caretSlot, carets == 0 ? (ushort)0 : checked((ushort)(from + carets)));
        }

        return w.ToArray();
    }

    private static byte[] Classes(int[] classes)
    {
        var runs = new List<(int From, int To, int Class)>();
        for (int g = 0; g < classes.Length; g++)
        {
            if (classes[g] == 0)
            {
                continue;
            }

            if (runs.Count > 0 && runs[^1].To == g - 1 && runs[^1].Class == classes[g])
            {
                runs[^1] = runs[^1] with { To = g };
            }
            else
            {
                runs.Add((g, g, classes[g]));
            }
        }

        var w = new TableWriter();
        w.U16(2);
        w.U16(runs.Count);
        foreach (var (from, to, c) in runs)
        {
            w.U16(from);
            w.U16(to);
            w.U16(c);
        }

        return w.ToArray();
    }
}
