// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Abstraction.Text;

namespace Idrak.Imaging.Shaping;

/// <summary>A font's layout tables, read once per face while the face lives.</summary>
internal sealed class FontLayout
{
    // The faces read and their layouts, the newest first: a list walked in order, each face held weakly (a face no one
    // holds any more is dropped at the next read that finds none, its layout with it), so it keeps no face alive. Read
    // without a lock; a read that finds none makes the layout and publishes a new list.
    private static (WeakReference<IFontFace> Face, FontLayout Layout)[] s_recent = [];
    private static readonly Lock s_gate = new();

    // The plans made so far (Plan), the newest last: a list walked in order, published whole when one is added.
    private PlanEntry[] _plans = [];
    private readonly Lock _plansGate = new();

    private FontLayout(IFontFace font)
    {
        Definitions = new GlyphDefinitions(font.Table("GDEF"));
        Substitutions = new LayoutTable(font.Table("GSUB"), positioning: false);
        Positions = new LayoutTable(font.Table("GPOS"), positioning: true);
        SpaceGlyph = font.Glyph(' ');
    }

    /// <summary>The layout of <paramref name="font"/>: read once while the face lives (kept with it in the faces read).</summary>
    public static FontLayout For(IFontFace font)
    {
        foreach (var (face, layout) in Volatile.Read(ref s_recent))
        {
            if (face.TryGetTarget(out var held) && ReferenceEquals(held, font))
            {
                return layout;
            }
        }

        var made = new FontLayout(font);
        lock (s_gate)
        {
            var recent = s_recent;
            var kept = new List<(WeakReference<IFontFace> Face, FontLayout Layout)>(recent.Length + 1);
            foreach (var entry in recent)
            {
                if (entry.Face.TryGetTarget(out var held) && ReferenceEquals(held, font))
                {
                    return entry.Layout;                                       // another thread read it meanwhile
                }
            }

            kept.Add((new WeakReference<IFontFace>(font), made));
            foreach (var entry in recent)
            {
                if (entry.Face.TryGetTarget(out _))
                {
                    kept.Add(entry);
                }
            }

            Volatile.Write(ref s_recent, [.. kept]);
            return made;
        }
    }

    public GlyphDefinitions Definitions { get; }

    public LayoutTable Substitutions { get; }

    public LayoutTable Positions { get; }

    public int SpaceGlyph { get; }

    // A plan and what it was made for: the run's script, language and direction, the shaper's name and the features.
    private sealed record PlanEntry(string Script, string? Language, bool RightToLeft, string Shaper, string[] Features, ShapingPlan Plan);

    /// <summary>
    /// The plan made for <paramref name="script"/>, <paramref name="language"/>, the direction, <paramref name="shaper"/>
    /// and <paramref name="features"/> (null as none; compared element by element), or null before one is (Keep).
    /// </summary>
    public ShapingPlan? Known(string script, string? language, bool rightToLeft, string shaper, IReadOnlyCollection<string>? features) =>
        Find(Volatile.Read(ref _plans), script, language, rightToLeft, shaper, features);

    /// <summary>Keeps <paramref name="plan"/>, made for what Known was asked; the plan kept (another thread's, if it kept one meanwhile).</summary>
    public ShapingPlan Keep(string script, string? language, bool rightToLeft, string shaper, IReadOnlyCollection<string>? features, ShapingPlan plan)
    {
        lock (_plansGate)
        {
            var plans = _plans;
            if (Find(plans, script, language, rightToLeft, shaper, features) is { } meanwhile)
            {
                return meanwhile;
            }

            Volatile.Write(ref _plans, [.. plans, new PlanEntry(script, language, rightToLeft, shaper, features is null ? [] : [.. features], plan)]);
            return plan;
        }
    }

    private static ShapingPlan? Find(PlanEntry[] plans, string script, string? language, bool rightToLeft, string shaper, IReadOnlyCollection<string>? features)
    {
        foreach (var entry in plans)
        {
            if (entry.RightToLeft == rightToLeft && entry.Script == script && entry.Language == language && entry.Shaper == shaper && Same(entry.Features, features))
            {
                return entry.Plan;
            }
        }

        return null;
    }

    // Whether the features are the same, one by one in order (none and an empty list alike).
    private static bool Same(string[] kept, IReadOnlyCollection<string>? asked)
    {
        if ((asked?.Count ?? 0) != kept.Length)
        {
            return false;
        }

        int i = 0;
        foreach (string feature in asked ?? [])
        {
            if (kept[i++] != feature)
            {
                return false;
            }
        }

        return true;
    }
}

/// <summary>A feature a shaper asks for: in which GSUB stage, whether every glyph gets it, and whether ZWJ / ZWNJ are matched by hand.</summary>
internal readonly record struct FeatureRequest(string Tag, int Stage, bool Global = true, bool ManualZwj = false, bool ManualZwnj = false);

/// <summary>The lookups to run for one script, language and set of features: GSUB by stage, then GPOS, each with its mask.</summary>
internal sealed class ShapingPlan
{
    // Alternate: which alternate an alternate substitution (GSUB type 3) takes, from 0 (the feature's value less one).
    public required List<List<(Lookup Lookup, uint Mask, bool AutoZwj, bool AutoZwnj, int Alternate)>> SubstitutionStages { get; init; }

    public required List<(Lookup Lookup, uint Mask)> PositionLookups { get; init; }

    public required uint GlobalMask { get; init; }

    // The positional forms' masks (isol, fina, init, medi: ArabicShaper's), 0 for a form the plan has no feature for.
    public required uint[] FormMasks { get; init; }

    public required bool HasPositioning { get; init; }

    public required bool HasMarkPositioning { get; init; }

    // Whether the font's GSUB has any of the plan's features (else the shaper's own fallback substitutes).
    public required bool HasSubstitutionFeatures { get; init; }

    /// <summary>The positional forms in FormMasks' order (0 isol, 1 fina, 2 init, 3 medi).</summary>
    public static readonly string[] Forms = ["isol", "fina", "init", "medi"];
}

/// <summary>
/// "general", and the path every shaper of the library follows (HarfBuzz's OpenType shaping), for any script:
/// normalization by what the font has, mirroring in right-to-left text, the character map, GDEF classes (or classes from
/// the characters), the shaper's masks, GSUB by stage, default advances, GPOS, mark widths zeroed late, attachment
/// offsets, default ignorables hidden, and a right-to-left run reversed. As "general" it shapes every script without a
/// shaper of its own (Latin, Greek, Cyrillic, Armenian, Georgian, Hebrew, the CJK scripts, ...) with HarfBuzz's default
/// features; a script's own shaper (Arabic) overrides its hooks.
/// </summary>
internal class OpenTypeShaper : ITextShaper
{
    public virtual string Name => "general";

    /// <summary>Whether it shapes runs of <paramref name="script"/> (ISO 15924): "general" shapes any script.</summary>
    public virtual bool Handles(string script) => true;

    // The GSUB features of the shaper in stage order; GPOS features need no stages.
    protected virtual IReadOnlyList<FeatureRequest> SubstitutionFeatures(bool rightToLeft) =>
    [
        new("rvrn", 0),
        .. rightToLeft ? (FeatureRequest[])[new("rtla", 1), new("rtlm", 1)] : [new("ltra", 1), new("ltrm", 1)],
        new("ccmp", 1), new("locl", 1), new("rlig", 1, ManualZwj: true), new("calt", 1, ManualZwj: true), new("clig", 1), new("liga", 1), new("rclt", 1, ManualZwj: true),
    ];

    protected virtual IReadOnlyList<string> PositionFeatures(bool rightToLeft) => ["abvm", "blwm", "mark", "mkmk", "curs", "dist", "kern"];

    /// <summary>Per-glyph masks the shaper sets (Arabic's positional forms); the global mask is set already.</summary>
    protected virtual void SetupMasks(ShapingPlan plan, List<ShapingGlyph> glyphs, string text, TextRun run) { }

    /// <summary>A shaper's own reordering of a run of marks (Arabic's modifier combining marks).</summary>
    protected virtual void ReorderMarks(List<ShapingGlyph> glyphs, int start, int end) { }

    /// <summary>A shaper's own substitution when the font has no GSUB for the script (Arabic's presentation forms).</summary>
    protected virtual void FallbackSubstitution(IFontFace font, ShapingPlan plan, List<ShapingGlyph> glyphs, string text, TextRun run) { }

    public ShapedGlyph[] Shape(IFontFace font, string text, TextRun run, IReadOnlyCollection<string>? features = null) => Shape(font, text, run, features, null);

    /// <summary>
    /// <see cref="Shape(IFontFace, string, TextRun, IReadOnlyCollection{string}?)"/>, and where the run may be cut: for each
    /// position c from the run's start to its end, <paramref name="cuts"/>[c - start] is the number of glyphs, in text
    /// order, of the characters before c (the run cut at c and each side shaped alone gives the same glyphs), or -1 where
    /// a cut changes them: inside a cluster, inside the glyphs a lookup applied over, or where the glyphs do not part.
    /// </summary>
    internal ShapedGlyph[] Shape(IFontFace font, string text, TextRun run, IReadOnlyCollection<string>? features, int[]? cuts)
    {
        ArgumentNullException.ThrowIfNull(font);
        ArgumentNullException.ThrowIfNull(text);
        if (run.Start < 0 || run.Length < 0 || run.Start + run.Length > text.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(run), $"The run ({run.Start}, {run.Length}) lies outside the text's {text.Length} characters.");
        }

        if (run.Length == 0)
        {
            if (cuts is not null)
            {
                cuts[0] = 0;
            }

            return [];
        }

        // A run against its script's own direction (Latin set right to left, Arabic left to right) is shaped as HarfBuzz
        // does: its grapheme clusters reversed, then in the script's direction.
        if (NativeDirection(run.Script, text, run) is bool native && native != run.RightToLeft)
        {
            string reversed = ReverseGraphemes(text.Substring(run.Start, run.Length), out int[] origins);
            var inner = Shape(font, reversed, run with { Start = 0, Length = reversed.Length, RightToLeft = native }, features, null);
            for (int i = 0; i < inner.Length; i++)
            {
                inner[i] = inner[i] with { Cluster = run.Start + origins[inner[i].Cluster] };
            }

            if (cuts is not null)
            {
                Uncut(cuts, run.Length, inner.Length);                              // shaped reversed: only whole
            }

            return inner;                                                            // already in drawing order
        }

        var layout = FontLayout.For(font);
        var plan = layout.Known(run.Script, run.Language, run.RightToLeft, Name, features)
                   ?? layout.Keep(run.Script, run.Language, run.RightToLeft, Name, features, MakePlan(layout, run, features));

        var glyphs = Characters(font, text, run, layout);
        foreach (ref var g in CollectionsMarshal.AsSpan(glyphs))
        {
            g.Mask = plan.GlobalMask;
        }

        SetupMasks(plan, glyphs, text, run);

        // Where the lookups make cuts unsafe, when the caller asks where the run may be cut (pooled, returned below).
        bool[]? unsafeCuts = cuts is null ? null : ArrayPool<bool>.Shared.Rent(run.Length + 1);
        try
        {
            if (unsafeCuts is not null)
            {
                Array.Clear(unsafeCuts, 0, run.Length + 1);
            }

            return SubstituteAndPosition(font, run, layout, plan, glyphs, text, unsafeCuts, cuts);
        }
        finally
        {
            if (unsafeCuts is not null)
            {
                ArrayPool<bool>.Shared.Return(unsafeCuts);
            }
        }
    }

    // The run's glyphs substituted and positioned, then in drawing order; with `cuts`, where the run may be cut.
    private ShapedGlyph[] SubstituteAndPosition(IFontFace font, TextRun run, FontLayout layout, ShapingPlan plan, List<ShapingGlyph> glyphs, string text, bool[]? unsafeCuts, int[]? cuts)
    {
        var context = new LayoutContext(font, layout.Definitions, glyphs, run.RightToLeft) { Seed = run.Seed, UnsafeCuts = unsafeCuts, CutBase = run.Start };
        bool fallback = !plan.HasSubstitutionFeatures;
        if (fallback)
        {
            FallbackSubstitution(font, plan, glyphs, text, run);
        }

        var substitute = new LayoutEngine(context, layout.Substitutions, positioning: false);
        foreach (var stage in plan.SubstitutionStages)
        {
            foreach (var (lookup, mask, autoZwj, autoZwnj, alternate) in stage)
            {
                substitute.Apply(lookup, mask, autoZwj, autoZwnj, alternate);
            }
        }

        // Default positions: each glyph's advance.
        foreach (ref var g in CollectionsMarshal.AsSpan(glyphs))
        {
            g.XAdvance = font.Advance(g.Glyph);
            g.YAdvance = 0;
            g.XOffset = 0;
            g.YOffset = 0;
        }

        var position = new LayoutEngine(context, layout.Positions, positioning: true);
        foreach (var (lookup, mask) in plan.PositionLookups)
        {
            position.Apply(lookup, mask);
        }

        var span = CollectionsMarshal.AsSpan(glyphs);
        foreach (ref var g in span)
        {
            if (g.IsMark)
            {
                g.XAdvance = 0;                                                     // marks take no width (by GDEF, after GPOS)
                g.YAdvance = 0;
            }

            if (g.Ignorable)
            {
                g.XAdvance = 0;
            }
        }

        for (int i = 0; i < span.Length; i++)
        {
            Propagate(span, i, run.RightToLeft, 64);
        }

        if (cuts is not null)
        {
            if (fallback)
            {
                Uncut(cuts, run.Length, span.Length);                               // the shaper's own substitution: not tracked
            }
            else
            {
                Cuts(span, run, unsafeCuts!, cuts);
            }
        }

        var result = new ShapedGlyph[span.Length];
        for (int i = 0; i < span.Length; i++)
        {
            var g = span[i];
            int glyph = g.Ignorable ? (layout.SpaceGlyph != 0 ? layout.SpaceGlyph : g.Glyph) : g.Glyph;
            result[i] = new ShapedGlyph(glyph, g.Cluster, g.XAdvance, g.YAdvance, g.Ignorable ? 0 : g.XOffset, g.Ignorable ? 0 : g.YOffset);
        }

        if (run.RightToLeft)
        {
            Array.Reverse(result);
        }

        return result;
    }

    // A run that may be cut only at its ends: before its first glyph and after its last.
    private static void Uncut(int[] cuts, int length, int glyphs)
    {
        cuts.AsSpan(0, length + 1).Fill(-1);
        cuts[0] = 0;
        cuts[length] = glyphs;
    }

    // Where a shaped run (its glyphs in text order) may be cut: at c, the glyphs before the split index k all of clusters
    // before c and those from it all of c or after, c the cluster of a glyph (a cluster's start: never inside one), and no
    // lookup applied over glyphs on both sides of c (`unsafeCuts`). Every other position -1.
    private static void Cuts(ReadOnlySpan<ShapingGlyph> glyphs, TextRun run, bool[] unsafeCuts, int[] cuts)
    {
        int n = glyphs.Length, length = run.Length;
        Uncut(cuts, length, n);
        if (n < 2)
        {
            return;
        }

        int[] least = ArrayPool<int>.Shared.Rent(n + 1);
        try
        {
            least[n] = int.MaxValue;
            for (int k = n - 1; k >= 0; k--)
            {
                least[k] = Math.Min(least[k + 1], glyphs[k].Cluster);               // the least cluster from k on
            }

            int most = int.MinValue;
            for (int k = 1; k < n; k++)
            {
                most = Math.Max(most, glyphs[k - 1].Cluster);                        // the greatest cluster before k
                int c = least[k];
                if (most < c && c > run.Start && c < run.Start + length && !unsafeCuts[c - run.Start])
                {
                    cuts[c - run.Start] = k;
                }
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(least);
        }
    }

    // Whether a script reads right to left by nature (null: no direction of its own, as digits and punctuation).
    private static bool? NativeDirection(string script, string text, TextRun run)
    {
        if (script is "Zyyy" or "Zinh" or "Zzzz" || script.Length != 4)
        {
            return null;
        }

        bool rtl = RightToLeftScript(script);
        if (rtl && !run.RightToLeft)
        {
            // Digits in a right-to-left script's run set left to right are left to right by nature.
            bool numeric = true;
            for (int i = run.Start; i < run.Start + run.Length && numeric; i++)
            {
                numeric = char.IsDigit(text[i]) || char.GetUnicodeCategory(text[i]) is System.Globalization.UnicodeCategory.DecimalDigitNumber;
            }

            if (numeric)
            {
                return false;
            }
        }

        return rtl;
    }

    // Whether an ISO 15924 script (four letters, any case) is written right to left: a fixed switch.
    private static bool RightToLeftScript(string script)
    {
        Span<char> code = stackalloc char[4];
        return script.Length == 4 && script.AsSpan().ToLowerInvariant(code) == 4 && (ReadOnlySpan<char>)code switch
        {
            "arab" or "hebr" or "syrc" or "thaa" or "cprt" or "khar" or "phnx" or "nkoo" or "lydi" or "avst" or "armi" or "phli" or "prti" or "sarb"
                or "orkh" or "samr" or "mand" or "merc" or "mero" or "mani" or "mend" or "nbat" or "narb" or "palm" or "phlp" or "hatr" or "hung"
                or "adlm" or "rohg" or "sogo" or "sogd" or "elym" or "chrs" or "yezi" or "ougr" => true,
            _ => false,
        };
    }

    // The text with its grapheme clusters (a character and the marks and joiners after it) in reverse order, and for
    // each new index the old one.
    private static string ReverseGraphemes(string text, out int[] origins)
    {
        var clusters = new List<(int Start, int Length)>();
        for (int i = 0; i < text.Length;)
        {
            int start = i;
            UnicodeText.CodePointAt(text, i, out int w);
            i += w;
            while (i < text.Length)
            {
                int cp = UnicodeText.CodePointAt(text, i, out int w2);
                if (!(UnicodeText.IsMark(cp) || cp is 0x200C or 0x200D))
                {
                    break;
                }

                i += w2;
            }

            clusters.Add((start, i - start));
        }

        var builder = new StringBuilder(text.Length);
        origins = new int[text.Length];
        for (int c = clusters.Count - 1; c >= 0; c--)
        {
            var (start, length) = clusters[c];
            for (int k = 0; k < length; k++)
            {
                origins[builder.Length] = start + k;
                builder.Append(text[start + k]);
            }
        }

        return builder.ToString();
    }

    // An attached glyph's offset adds up its parent's (marks: and the advances between them).
    private static void Propagate(Span<ShapingGlyph> g, int i, bool rightToLeft, int depth)
    {
        int chain = g[i].AttachChain;
        if (chain == 0)
        {
            return;
        }

        var kind = g[i].Attach;
        g[i].AttachChain = 0;
        int j = i + chain;
        if ((uint)j >= (uint)g.Length || depth == 0)
        {
            return;
        }

        Propagate(g, j, rightToLeft, depth - 1);
        if (kind == AttachKind.Cursive)
        {
            g[i].YOffset += g[j].YOffset;
            return;
        }

        g[i].XOffset += g[j].XOffset;
        g[i].YOffset += g[j].YOffset;
        if (!rightToLeft)
        {
            for (int k = j; k < i; k++)
            {
                g[i].XOffset -= g[k].XAdvance;
            }
        }
        else
        {
            for (int k = j + 1; k < i + 1; k++)
            {
                g[i].XOffset += g[k].XAdvance;
            }
        }
    }

    // The run's characters as glyphs: normalized by what the font has, marks reordered, mirrored when right to left,
    // mapped, and classed.
    private List<ShapingGlyph> Characters(IFontFace font, string text, TextRun run, FontLayout layout)
    {
        var chars = new List<(int CodePoint, int Cluster)>(run.Length);
        for (int i = run.Start; i < run.Start + run.Length;)
        {
            int cp = UnicodeText.CodePointAt(text, i, out int width);
            chars.Add((cp, i));
            i += width;
        }

        // A letter and what continues it (marks, ZWJ, emoji modifiers, tag characters) are one cluster, the letter's, as
        // HarfBuzz forms them before shaping (hb_form_clusters) at its default level; at character level each keeps its own.
        for (int k = 1, start = 0; run.Clusters == TextClusters.Graphemes && k < chars.Count; k++)
        {
            int c = chars[k].CodePoint;
            if (UnicodeText.IsMark(c) || c == 0x200D || c is >= 0x1F3FB and <= 0x1F3FF or 0xFF9E or 0xFF9F or >= 0xE0020 and <= 0xE007F)
            {
                chars[k] = (c, chars[start].Cluster);
            }
            else
            {
                start = k;
            }
        }

        // Decompose what the font has no glyph for, when it has the parts.
        var decomposed = new List<(int CodePoint, int Cluster)>(chars.Count);
        foreach (var (cp, cluster) in chars)
        {
            if (font.Glyph(cp) == 0 && !UnicodeText.IsDefaultIgnorable(cp) && Decompose(font, cp) is { } parts)
            {
                foreach (int part in parts)
                {
                    decomposed.Add((part, cluster));
                }
            }
            else
            {
                decomposed.Add((cp, cluster));
            }
        }

        var glyphs = new List<ShapingGlyph>(decomposed.Count);
        foreach (var (cp, cluster) in decomposed)
        {
            glyphs.Add(new ShapingGlyph
            {
                CodePoint = cp, Cluster = cluster, Combining = (byte)ModifiedCombiningClass(cp), Ignorable = UnicodeText.IsDefaultIgnorable(cp), Components = 1,
            });
        }

        // Marks in canonical order (HarfBuzz's modified classes: shadda first in Arabic), then the shaper's own order.
        var span = CollectionsMarshal.AsSpan(glyphs);
        for (int i = 0; i < span.Length;)
        {
            if (span[i].Combining == 0)
            {
                i++;
                continue;
            }

            int end = i;
            while (end < span.Length && span[end].Combining != 0)
            {
                end++;
            }

            if (end - i > 1)
            {
                SortMarks(span, i, end);
                ReorderMarks(glyphs, i, end);
                span = CollectionsMarshal.AsSpan(glyphs);
            }

            i = end;
        }

        // Compose a base and a following mark the font has a glyph for together (not across a blocking mark).
        for (int i = 0; i < glyphs.Count; i++)
        {
            if (glyphs[i].Combining != 0)
            {
                continue;
            }

            int lastClass = -1;
            for (int j = i + 1; j < glyphs.Count && glyphs[j].Combining != 0;)
            {
                int cls = glyphs[j].Combining;
                if (cls > lastClass && Compose(glyphs[i].CodePoint, glyphs[j].CodePoint) is int composite && font.Glyph(composite) != 0)
                {
                    var head = glyphs[i];
                    head.CodePoint = composite;
                    glyphs[i] = head;
                    glyphs.RemoveAt(j);
                    continue;
                }

                lastClass = Math.Max(lastClass, cls);
                j++;
            }
        }

        // Mirror brackets in right-to-left text when the font has the mirror.
        span = CollectionsMarshal.AsSpan(glyphs);
        if (run.RightToLeft)
        {
            foreach (ref var g in span)
            {
                int mirror = UnicodeText.Mirror(g.CodePoint);
                if (mirror != g.CodePoint && font.Glyph(mirror) != 0)
                {
                    g.CodePoint = mirror;
                }
            }
        }

        var definitions = layout.Definitions;
        foreach (ref var g in span)
        {
            g.Glyph = font.Glyph(g.CodePoint);
            if (definitions.HasClasses)
            {
                g.Kind = definitions.Kind(g.Glyph);
                g.MarkClass = definitions.MarkClass(g.Glyph);
            }
            else
            {
                g.Kind = !g.Ignorable && char.GetUnicodeCategory(char.ConvertFromUtf32(g.CodePoint), 0) == System.Globalization.UnicodeCategory.NonSpacingMark
                    ? GlyphKind.Mark : GlyphKind.Base;
            }
        }

        return glyphs;
    }

    // HarfBuzz's stable insertion sort by combining class; a mark that moves shares one cluster with what it passed.
    private static void SortMarks(Span<ShapingGlyph> g, int start, int end)
    {
        for (int i = start + 1; i < end; i++)
        {
            int j = i;
            while (j > start && g[j - 1].Combining > g[i].Combining)
            {
                j--;
            }

            if (j == i)
            {
                continue;
            }

            var moving = g[i];
            g[j..i].CopyTo(g[(j + 1)..(i + 1)]);
            g[j] = moving;
            MergeClusters(g, j, i + 1);
        }
    }

    /// <summary>
    /// Gives the glyphs [start, end) their smallest cluster, and the glyphs on either side that shared a cluster with
    /// the span's ends too (HarfBuzz's merge_clusters: a mark that shared its letter's cluster follows the letter).
    /// </summary>
    internal static void MergeClusters(Span<ShapingGlyph> g, int start, int end)
    {
        if (end - start < 2)
        {
            return;
        }

        int cluster = int.MaxValue;
        for (int k = start; k < end; k++)
        {
            cluster = Math.Min(cluster, g[k].Cluster);
        }

        if (cluster != g[end - 1].Cluster)
        {
            while (end < g.Length && g[end - 1].Cluster == g[end].Cluster)
            {
                end++;
            }
        }

        if (cluster != g[start].Cluster)
        {
            while (start > 0 && g[start - 1].Cluster == g[start].Cluster)
            {
                start--;
            }
        }

        for (int k = start; k < end; k++)
        {
            g[k].Cluster = cluster;
        }
    }

    private static int[]? Decompose(IFontFace font, int cp)
    {
        string s = char.ConvertFromUtf32(cp);
        string d = UnicodeNormalization.Normalize(s, NormalizationForm.FormD);
        if (d == s)
        {
            return null;
        }

        var parts = new List<int>();
        for (int i = 0; i < d.Length;)
        {
            int p = UnicodeText.CodePointAt(d, i, out int w);
            if (font.Glyph(p) == 0)
            {
                return null;
            }

            parts.Add(p);
            i += w;
        }

        return [.. parts];
    }

    private static int? Compose(int a, int b)
    {
        if (UnicodeText.IsDefaultIgnorable(b))
        {
            return null;
        }

        string s = char.ConvertFromUtf32(a) + char.ConvertFromUtf32(b);
        string c = UnicodeNormalization.Normalize(s, NormalizationForm.FormC);
        if (c.Length == 0 || c == s)
        {
            return null;
        }

        int composite = UnicodeText.CodePointAt(c, 0, out int w);
        return w == c.Length ? composite : null;
    }

    // HarfBuzz's modified combining classes: Hebrew and Arabic points in the order fonts expect (shadda first).
    internal static int ModifiedCombiningClass(int cp)
    {
        int c = UnicodeText.CombiningClass(cp);
        return c switch
        {
            10 => 22, 11 => 15, 12 => 16, 13 => 17, 14 => 23, 15 => 18, 16 => 19, 17 => 20, 18 => 21, 19 => 14, 20 => 24, 21 => 12, 22 => 25,
            23 => 13, 24 => 10, 25 => 11, 26 => 26,
            27 => 28, 28 => 29, 29 => 30, 30 => 31, 31 => 32, 32 => 33, 33 => 27, 34 => 34, 35 => 35,
            _ => c,
        };
    }

    // The language system's first feature of that tag, or -1.
    private static int FirstFeature(LayoutTable table, int[] indices, string tag)
    {
        uint wanted = Bytes.Tag(tag);
        foreach (int i in indices)
        {
            if (table.FeatureTag(i) == wanted)
            {
                return i;
            }
        }

        return -1;
    }

    private ShapingPlan MakePlan(FontLayout layout, TextRun run, IReadOnlyCollection<string>? features)
    {
        var scriptTags = OpenTypeTags.Scripts(run.Script);
        string? languageTag = OpenTypeTags.Language(run.Language);

        // Requested features merged by tag (the earliest stage, global if any asks so), then the caller's changes: lists
        // walked in order by tag (a plan's twenty or so features; made once a plan).
        var requests = new List<FeatureRequest>();
        int RequestOf(string tag) => requests.FindIndex(r => r.Tag == tag);
        foreach (var f in SubstitutionFeatures(run.RightToLeft))
        {
            int at = RequestOf(f.Tag);
            if (at >= 0)
            {
                var old = requests[at];
                requests[at] = old with { Stage = Math.Min(old.Stage, f.Stage), Global = old.Global || f.Global, ManualZwj = old.ManualZwj && f.ManualZwj };
            }
            else
            {
                requests.Add(f);
            }
        }

        int lastStage = requests.Count == 0 ? 0 : requests.Max(f => f.Stage);
        var positionTags = new List<string>(PositionFeatures(run.RightToLeft));

        // A feature's value, as HarfBuzz reads "tag=value": 0 turns it off; for an alternate substitution it chooses the
        // alternate (1, the default, the first; 2 the second; past the last, none), so "salt=2" takes a glyph's second;
        // "random" picks one per glyph (itself or an alternate) from the run's seed (LayoutEngine.RandomAlternate).
        var alternates = new List<(string Tag, int Alternate)>();
        int AlternateOf(string tag)
        {
            foreach (var (t, alternate) in alternates)
            {
                if (t == tag)
                {
                    return alternate;
                }
            }

            return 0;
        }

        void SetAlternate(string tag, int alternate)
        {
            int at = alternates.FindIndex(a => a.Tag == tag);
            if (at >= 0)
            {
                alternates[at] = (tag, alternate);
            }
            else
            {
                alternates.Add((tag, alternate));
            }
        }

        foreach (string change in features ?? [])
        {
            int equals = change.IndexOf('=', StringComparison.Ordinal);
            string tag = (equals < 0 ? change : change[..equals]).TrimStart('+', '-');
            int value = 1;
            bool random = equals >= 0 && change.AsSpan(equals + 1).SequenceEqual("random");
            if (tag.Length != 4 || equals >= 0 && (change.StartsWith('-')
                    || !random && !int.TryParse(change.AsSpan(equals + 1), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out value)))
            {
                throw new ArgumentException($"'{change}' is not an OpenType feature tag of four characters with + or -, or tag=value with a whole value (salt=2) or random (ALTS=random).", nameof(features));
            }

            if (random)
            {
                SetAlternate(tag, LayoutEngine.RandomAlternate);
            }
            else if (value > 1)
            {
                SetAlternate(tag, value - 1);
            }

            if (change.StartsWith('-') || value == 0)
            {
                if (RequestOf(tag) is var removed and >= 0)
                {
                    requests.RemoveAt(removed);
                }

                positionTags.Remove(tag);
            }
            else
            {
                if (RequestOf(tag) < 0)
                {
                    requests.Add(new FeatureRequest(tag, lastStage));
                }

                if (!positionTags.Contains(tag))
                {
                    positionTags.Add(tag);
                }
            }
        }

        // A mask bit per feature (the features in tag order): the global ones together form the mask every glyph starts
        // with. A list walked by tag (MaskOf).
        var masks = new List<(string Tag, uint Mask)>();
        uint MaskOf(string tag)
        {
            foreach (var (t, mask) in masks)
            {
                if (t == tag)
                {
                    return mask;
                }
            }

            throw new InvalidOperationException($"No mask for the feature '{tag}'.");
        }

        uint global = 1, next = 2;
        foreach (var f in requests.OrderBy(f => f.Tag, StringComparer.Ordinal))
        {
            if (f.Global)
            {
                masks.Add((f.Tag, 1));
            }
            else
            {
                masks.Add((f.Tag, next));
                next <<= 1;
            }
        }

        var stages = new List<List<(Lookup Lookup, uint Mask, bool AutoZwj, bool AutoZwnj, int Alternate)>>();
        bool hasSubstitution = false;
        var gsub = layout.Substitutions;
        if (gsub.LanguageSystem(scriptTags, languageTag) is var (indices, required))
        {
            // A stage's lookups by their index (an entry a lookup of the table, set where the stage takes it), walked in
            // index order.
            var byLookup = new (Lookup Lookup, uint Mask, bool AutoZwj, bool AutoZwnj, int Alternate)[gsub.Lookups.Length];
            var taken = new bool[gsub.Lookups.Length];
            for (int stage = 0; stage <= lastStage; stage++)
            {
                Array.Clear(taken);
                if (stage == 0 && required >= 0)
                {
                    foreach (int l in gsub.FeatureLookups(required))
                    {
                        if (l < gsub.Lookups.Length)
                        {
                            (byLookup[l], taken[l]) = ((gsub.Lookups[l], global, true, true, 0), true);
                        }
                    }
                }

                foreach (var f in requests.Where(f => f.Stage == stage))
                {
                    int feature = FirstFeature(gsub, indices, f.Tag);
                    if (feature < 0)
                    {
                        continue;
                    }

                    hasSubstitution = true;
                    uint mask = MaskOf(f.Tag);
                    int alternate = AlternateOf(f.Tag);
                    foreach (int l in gsub.FeatureLookups(feature))
                    {
                        if (l >= gsub.Lookups.Length)
                        {
                            continue;
                        }

                        var old = byLookup[l];
                        byLookup[l] = taken[l]
                            ? (old.Lookup, old.Mask | mask, old.AutoZwj && !f.ManualZwj, old.AutoZwnj && !f.ManualZwnj, Math.Max(old.Alternate, alternate))
                            : (gsub.Lookups[l], mask, !f.ManualZwj, !f.ManualZwnj, alternate);
                        taken[l] = true;
                    }
                }

                // A positioning feature the font has in GSUB too is applied there, in the last stage (HarfBuzz looks every
                // feature of its plan up in both tables).
                if (stage == lastStage)
                {
                    foreach (string tag in positionTags.Where(t => RequestOf(t) < 0))
                    {
                        int feature = FirstFeature(gsub, indices, tag);
                        foreach (int l in feature < 0 ? [] : gsub.FeatureLookups(feature))
                        {
                            if (l < gsub.Lookups.Length && !taken[l])
                            {
                                (byLookup[l], taken[l]) = ((gsub.Lookups[l], global, true, true, AlternateOf(tag)), true);
                            }
                        }
                    }
                }

                var lookups = new List<(Lookup Lookup, uint Mask, bool AutoZwj, bool AutoZwnj, int Alternate)>();
                for (int l = 0; l < byLookup.Length; l++)
                {
                    if (taken[l])
                    {
                        lookups.Add(byLookup[l]);
                    }
                }

                stages.Add(lookups);
            }
        }

        var positionLookups = new List<(Lookup, uint)>();
        bool hasMark = false;
        var gpos = layout.Positions;
        if (gpos.LanguageSystem(scriptTags, languageTag) is var (posIndices, posRequired))
        {
            // The lookups by their index (set where a feature takes it), walked in index order.
            var byLookup = new (Lookup Lookup, uint Mask)[gpos.Lookups.Length];
            var taken = new bool[gpos.Lookups.Length];
            void Add(int feature, uint mask)
            {
                foreach (int l in gpos.FeatureLookups(feature))
                {
                    if (l < gpos.Lookups.Length)
                    {
                        byLookup[l] = taken[l] ? (byLookup[l].Lookup, byLookup[l].Mask | mask) : (gpos.Lookups[l], mask);
                        taken[l] = true;
                    }
                }
            }

            if (posRequired >= 0)
            {
                Add(posRequired, global);
            }

            foreach (string tag in positionTags)
            {
                int feature = FirstFeature(gpos, posIndices, tag);
                if (feature >= 0)
                {
                    hasMark |= tag is "mark" or "mkmk";
                    Add(feature, global);
                }
            }

            // A substitution feature the font has in GPOS too (Reem Kufi's rclt kerning) is applied there, with its mask
            // (HarfBuzz looks every feature of its plan up in both tables).
            foreach (var f in requests.Where(f => !positionTags.Contains(f.Tag)))
            {
                int feature = FirstFeature(gpos, posIndices, f.Tag);
                if (feature >= 0)
                {
                    Add(feature, MaskOf(f.Tag));
                }
            }

            for (int l = 0; l < byLookup.Length; l++)
            {
                if (taken[l])
                {
                    positionLookups.Add((byLookup[l].Lookup, byLookup[l].Mask));
                }
            }
        }

        var forms = new uint[ShapingPlan.Forms.Length];
        for (int i = 0; i < forms.Length; i++)
        {
            foreach (var (tag, mask) in masks)
            {
                forms[i] = tag == ShapingPlan.Forms[i] ? mask : forms[i];
            }
        }

        return new ShapingPlan
        {
            SubstitutionStages = stages,
            PositionLookups = positionLookups, GlobalMask = global, FormMasks = forms, HasPositioning = positionLookups.Count > 0,
            HasMarkPositioning = hasMark, HasSubstitutionFeatures = hasSubstitution,
        };
    }
}

/// <summary>OpenType script and language tags for ISO 15924 scripts and BCP 47 languages.</summary>
internal static class OpenTypeTags
{
    /// <summary>
    /// The OpenType script tags to try for an ISO 15924 code (any case), the newer first: a fixed switch of the scripts
    /// whose tags differ from the code; any other four-letter code its lower-case self, anything else DFLT.
    /// </summary>
    public static IReadOnlyList<string> Scripts(string iso)
    {
        Span<char> code = stackalloc char[4];
        if (iso.Length != 4)
        {
            return ["DFLT"];
        }

        iso.AsSpan().ToLowerInvariant(code);
        return (ReadOnlySpan<char>)code switch
        {
            "beng" => ["bng2", "beng"], "deva" => ["dev2", "deva"], "gujr" => ["gjr2", "gujr"], "guru" => ["gur2", "guru"], "knda" => ["knd2", "knda"],
            "mlym" => ["mlm2", "mlym"], "orya" => ["ory2", "orya"], "taml" => ["tml2", "taml"], "telu" => ["tel2", "telu"], "mymr" => ["mym2", "mymr"],
            "hira" or "kana" or "hrkt" => ["kana"], "laoo" => ["lao "], "yiii" => ["yi  "], "nkoo" => ["nko "], "vaii" => ["vai "],
            "zyyy" or "zinh" or "zzzz" => ["DFLT"], "hang" => ["hang"], "hani" => ["hani"], "copt" => ["copt"],
            _ => [iso.ToLowerInvariant()],
        };
    }

    /// <summary>The OpenType language tag of a BCP 47 language (its primary subtag, any case), or null for the default: a fixed switch.</summary>
    public static string? Language(string? bcp47)
    {
        if (bcp47 is null)
        {
            return null;
        }

        var primary = bcp47.AsSpan();
        int end = primary.IndexOfAny('-', '_');
        primary = end < 0 ? primary : primary[..end];
        if (primary.Length != 2)
        {
            return null;
        }

        Span<char> code = stackalloc char[2];
        primary.ToLowerInvariant(code);
        return (ReadOnlySpan<char>)code switch
        {
            "ar" => "ARA ", "fa" => "FAR ", "ur" => "URD ", "ps" => "PAS ", "sd" => "SND ", "ug" => "UYG ", "ku" => "KUR ", "he" => "IWR ",
            "yi" => "JII ", "en" => "ENG ", "fr" => "FRA ", "de" => "DEU ", "es" => "ESP ", "it" => "ITA ", "pt" => "PTG ", "tr" => "TRK ",
            "ru" => "RUS ", "uk" => "UKR ", "bg" => "BGR ", "sr" => "SRB ", "el" => "ELL ", "hi" => "HIN ", "mr" => "MAR ", "ne" => "NEP ",
            "bn" => "BEN ", "ta" => "TAM ", "te" => "TEL ", "th" => "THA ", "zh" => "ZHS ", "ja" => "JAN ", "ko" => "KOR ", "vi" => "VIT ",
            "pl" => "PLK ", "nl" => "NLD ", "ro" => "ROM ", "ms" => "MLY ", "id" => "IND ",
            _ => null,
        };
    }
}
