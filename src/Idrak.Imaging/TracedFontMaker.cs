// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Idrak.Abstraction.Text;
using Idrak.Imaging.Completion;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>
/// "traced": labelled glyphs made into a font. Each glyph's ink is traced into its outline by the request's
/// tracer at the baseline and size it was written at (<see cref="LabelledGlyph.Placement"/>), the glyphs traced in
/// parallel (<see cref="ThreadsKey"/>). The face's metrics are measured from the ink of the glyphs that are not marks,
/// read as the font maps read a font's ink (<see cref="InkMeasure"/>: 256 pixels per em): the ascender and the descender
/// hold <see cref="InkShareKey"/> of the glyphs' ink tops and bottoms (the others are outliers: a stray stroke does not
/// open every line), the x-height and the cap height are the median tops of the short and the tall glyphs among those at
/// least half the median ink height (a dot, a comma or a dash is neither), split by Otsu's level of their tops, and the
/// pen is the strokes' median thickness (<see cref="Heights"/>). Each glyph is placed with a side bearing either
/// side of its ink (<see cref="SideBearingKey"/>: half the pen unless set), none for the forms that join their neighbours
/// (<see cref="JoinedFormsKey"/>) and for marks; its advance reaches the bearing past its ink. Joined forms written one by
/// one have their strokes shortened and made to meet (<see cref="JoinLengthKey"/>). A joined form's stroke runs a
/// little over its neighbour's where they meet (<see cref="JoinOverlapKey"/>), so no light shows between them. A letter whose
/// plain glyph was not among the glyphs is shown by one of its joined forms (<see cref="MadeFont.StandIns"/>). Marks written
/// together are a mark, given in place of its marks. The outlines are kept as TrueType gives them back (whole units;
/// <see cref="GlyphEncoder.Whole"/>), so the font written from the face is the face.
/// The forms, ligatures, marks (placed above or below from where their ink sat) and alternates (a character's other fills)
/// are written into a font map as data (glyphs by "#id"; the script tags and the ligatures' feature from the settings),
/// which <see cref="FontMaps.Apply(IFontFace, FontMap)"/> applies: the "opentype" mapper makes the GSUB, GDEF and GPOS
/// tables, anchors the marks from the ink and draws the digits and marks the glyphs lack, sized from the written glyphs
/// (<see cref="MeasureKey"/>). Nothing names a script: the characters, forms and tags are the labels and the settings.
/// The maker holds no state; fonts are made from several threads at once.
/// </summary>
internal sealed class TracedFontMaker : IFontMaker
{
    /// <summary>The face's units per em (16 to 16,384; 1,000 unless set).</summary>
    internal const string UnitsKey = "units-per-em";

    /// <summary>The space either side of a glyph's ink: "auto" (half the pen measured from the ink; the default) or a share of the em from 0 to 0.5.</summary>
    internal const string SideBearingKey = "side-bearing";

    /// <summary>The joining forms whose glyphs take no side bearing, their strokes meeting their neighbours' (a list between ':'; init:medi:fina unless set; none for no form).</summary>
    internal const string JoinedFormsKey = "joined-forms";

    /// <summary>
    /// How far two joined strokes run over each other where they meet, from their ends (a dot that stands further out hangs
    /// over the neighbour): "auto" (each <see cref="LeastReach"/> of the em further than its end needs to be as thick as the
    /// stroke, so a round or slanted end reaches further than a straight one; the default) or a share of the em from 0 (the
    /// ends touch) to 0.2, half of it each.
    /// </summary>
    internal const string JoinOverlapKey = "join-overlap";

    /// <summary>
    /// How far a joined form's stroke reaches from its letter's body to where it meets its neighbour's: "auto" (as written
    /// when the strokes are short and end at one height, as in a font or in written words; else, as when each form was
    /// written by itself, a little over a pen's width, meeting at the hand's own median height, slope and thickness; the
    /// default), "written" (as written, always) or a share of the em from 0.01 to 0.5. A letter's body, teeth, dots and marks
    /// are never changed (<see cref="JoinStrokes"/>).
    /// </summary>
    internal const string JoinLengthKey = "join-length";

    // How far each of two joined strokes reaches past where it is full, the most it reaches past its end, and the most a
    // letter's dots stand over its neighbour, shares of the em. The first is measured on joined words drawn at 20 to 96 pixels
    // an em: every join as dark as the strokes that meet there.
    private const double LeastReach = 0.01, MostReach = 0.1, MostOver = 0.2;

    /// <summary>The share of the glyphs' ink tops (and bottoms) the ascender (and descender) hold, the rest outliers (0.5 to 1; 0.95 unless set).</summary>
    internal const string InkShareKey = "ink-share";

    /// <summary>The gap between lines, a share of the em (0 to 2; 0.2 unless set).</summary>
    internal const string LineGapKey = "line-gap";

    /// <summary>The space character's advance: "auto" (half the median advance of the written glyphs; the default) or a share of the em from 0 to 2.</summary>
    internal const string SpaceKey = "space";

    /// <summary>The OpenType script tags the layout tables list (a list between ':'; DFLT, the default script every shaper falls back to, unless set).</summary>
    internal const string ScriptsKey = "scripts";

    /// <summary>The OpenType feature the ligatures are made under (liga unless set).</summary>
    internal const string LigatureFeatureKey = "ligature-feature";

    /// <summary>Whether a character's further fills are kept as its alternates (on) or left out (off).</summary>
    internal const string AlternatesKey = "alternates";

    /// <summary>The characters whose glyphs size the drawn digits (a list between ':' of U+XXXX or single characters; none unless set: the written letters).</summary>
    internal const string MeasureKey = "measure";

    /// <summary>The gap between a base's ink and the mark placed on it, a share of the em (0 to 1; 0.06 unless set).</summary>
    internal const string MarkGapKey = "mark-gap";

    /// <summary>Half the width around a base's middle where its ink top and bottom are read for its marks, a share of the em (0.01 to 2; 0.13 unless set).</summary>
    internal const string MarkWindowKey = "mark-window";

    /// <summary>The threads glyphs are traced on: "auto" (<see cref="ComputeResources.MaxCpuThreads"/>; the default) or 1 to 1,024 (1: one thread).</summary>
    internal const string ThreadsKey = "threads";

    /// <summary>
    /// The characters the made font is completed with where the glyphs lack them (<see cref="FontCompleters"/>; a list between
    /// ':' of character sets and U+XXXX; none unless set), with the completion settings of
    /// <see cref="FontCompletionOptions.SettingsVariable"/>.
    /// </summary>
    internal const string CompleteKey = "complete";

    // The forms a ligature's components take inside a whole of each form: the first, the middle ones, the last.
    private static readonly Dictionary<string, (string First, string Middle, string Last)> LigatureForms = new(StringComparer.Ordinal)
    {
        ["isol"] = ("init", "medi", "fina"),
        ["init"] = ("init", "medi", "medi"),
        ["medi"] = ("medi", "medi", "medi"),
        ["fina"] = ("medi", "medi", "fina"),
    };

    // The feature marks written together are given under: glyph composition, which every shaper applies first.
    private const string MarksFeature = "ccmp";

    // The most marks written together whose every order is given (a text may hold them in any).
    private const int MostOrdered = 4;

    // Which of a letter's forms shows a form that was not written, the likest first: the one that joins on the same side.
    private static readonly (string Form, string[] By)[] StandInOrder =
        [("isol", ["fina", "init", "medi"]), ("init", ["medi", "fina"]), ("medi", ["init", "fina"]), ("fina", ["medi", "init"])];

    private static readonly OptionKeys Own = new(UnitsKey, SideBearingKey, JoinedFormsKey, JoinOverlapKey, JoinLengthKey, InkShareKey, LineGapKey, SpaceKey, ScriptsKey, LigatureFeatureKey, AlternatesKey,
        MeasureKey, MarkGapKey, MarkWindowKey, ThreadsKey, CompleteKey);

    private static readonly Settings Defaults = new(PageOptions.None);

    /// <inheritdoc/>
    public string Name => FontMakers.Traced;

    /// <inheritdoc/>
    public string Summary => "each glyph traced at its baseline and size; ascender, descender, x-height and pen measured from the ink; side bearings from the pen; joining strokes made to meet; forms, ligatures, "
                             + "marks and a character's other fills (alternates) made into a font map's GSUB, GDEF and GPOS; the digits and marks the glyphs lack drawn";

    /// <inheritdoc/>
    public IReadOnlySet<string> Keys => Own;

    /// <inheritdoc/>
    public FontMakerSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return options.Count == 0 ? Defaults : new Settings(options);
    }

    /// <inheritdoc/>
    public MadeFont Make(FontMakerRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var own = request.Settings as Settings ?? (Settings)Read(request.Settings.Options);
        var found = request.Glyphs.Glyphs;
        if (found.Count == 0)
        {
            throw new ArgumentException("A font is made from glyphs; the request has none (its source found no ink, or left every character out).", nameof(request));
        }

        int upem = own.UnitsPerEm;
        double window = own.MarkWindow * upem;
        var tracer = OutlineTracers.Get(request.Tracer);
        var tracerSettings = tracer.Read(Closely(request.TracerOptions ?? PageOptions.None, tracer, found));

        // Each glyph's role: its text composed, its codes, its form (a single character's isol is its plain glyph).
        var roles = new Role[found.Count];
        for (int i = 0; i < found.Count; i++)
        {
            string text = UnicodeNormalization.Normalize(found[i].Text);         // the library's own tables: the same on every platform
            int[] codes = [.. text.EnumerateRunes().Select(r => r.Value)];
            string? form = codes.Length == 1 && found[i].Form == "isol" ? null : found[i].Form;
            roles[i] = new Role(text, codes, form, codes.All(UnicodeText.IsMark));
        }

        found = Meeting(found, roles, own);

        // Every glyph traced and its ink measured, independent of the others: on several threads (rule 79).
        var outlines = new GlyphOutline[found.Count];
        var inks = new InkStats?[found.Count];
        void Trace(int i)
        {
            var glyph = found[i];
            outlines[i] = tracer.Trace(glyph.Ink, glyph.Placement(upem), tracerSettings);
            inks[i] = InkMeasure.Of(outlines[i], upem, window);
        }

        int threads = own.Threads > 0 ? own.Threads : ComputeResources.MaxCpuThreads;
        if (threads > 1 && found.Count > 1)
        {
            Parallel.For(0, found.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, Trace);
        }
        else
        {
            for (int i = 0; i < found.Count; i++)
            {
                Trace(i);
            }
        }

        var metrics = MeasureInk(own, roles, inks);
        var leftOut = new List<GlyphLeftOut>(request.Glyphs.LeftOut);

        // Each glyph placed: a side bearing either side of its ink (none for joined forms and marks), kept as TrueType
        // gives it back; its advance reaches the bearing past its ink.
        double tolerance = new FontWriteOptions().CurveTolerance;
        var placed = new (GlyphOutline Outline, int Advance)[found.Count];
        for (int i = 0; i < found.Count; i++)
        {
            if (outlines[i].IsEmpty)
            {
                continue;
            }

            if (!roles[i].Mark && roles[i].Form is { } f && own.JoinedForms.Contains(f))
            {
                placed[i] = Joined(roles[i], outlines[i], own, metrics.Pen, tolerance);
                continue;
            }

            int bearing = roles[i].Mark ? 0 : metrics.SideBearing;
            var (minX, _, _, _) = outlines[i].Bounds();
            var outline = GlyphEncoder.Whole(Shifted(outlines[i], bearing - minX), tolerance);
            placed[i] = (outline, Math.Clamp((int)MathF.Round(outline.Bounds().MaxX + bearing), 0, MadeFontFaceBuilder.MostAdvance));
        }

        // The space: as set, else half the median advance of the plain characters written (of every glyph when none is).
        if (metrics.Space < 0)
        {
            var plain = new List<double>();
            var every = new List<double>();
            for (int i = 0; i < found.Count; i++)
            {
                if (!outlines[i].IsEmpty && !roles[i].Mark)
                {
                    (roles[i].Codes.Length == 1 && roles[i].Form is null ? plain : every).Add(placed[i].Advance);
                }
            }

            metrics = metrics with { Space = (int)Math.Round(InkMeasure.Median(plain.Count > 0 ? plain : every.Count > 0 ? every : new List<double> { own.UnitsPerEm / 2.0 }) / 2) };
        }

        // The glyphs by role, in the order their first was found: the first fill, then the others.
        var groups = new Dictionary<(string Text, string? Form), List<int>>();
        var order = new List<(string Text, string? Form)>();
        for (int i = 0; i < found.Count; i++)
        {
            if (outlines[i].IsEmpty)
            {
                leftOut.Add(new GlyphLeftOut(found[i].Text, found[i].Form, "its ink traced to no outline"));
                continue;
            }

            var key = (roles[i].Text, roles[i].Form);
            if (!groups.TryGetValue(key, out var fills))
            {
                groups[key] = fills = [];
                order.Add(key);
            }

            fills.Add(i);
        }

        // Which roles a font map can shape: plain characters and marks, a plain letter's positional forms, ligatures whose
        // letters have the forms they take.
        var usable = new Dictionary<(string Text, string? Form), string?>();       // the role and why it is not usable (null: it is)
        foreach (var key in order)
        {
            var role = roles[groups[key][0]];
            usable[key] = role.Codes.Length == 1
                ? role.Form is null ? null
                : role.Mark ? "a mark takes no joining form"
                : !FontMap.Forms.Contains(role.Form) ? $"'{role.Form}' is not a positional form a font map shapes ({string.Join(", ", FontMap.Forms)})" : null
                : null;
        }

        // A letter written joined and never by itself: its joined forms stand in for those it lacks, so no word has a gap.
        var standing = StandIns(order, groups, roles, usable);

        var components = new Dictionary<(string Text, string? Form), FontMapComponent[]>();
        var replaced = new Dictionary<string, string>(StringComparer.Ordinal);       // what a ligature replaces, and the ligature
        foreach (var key in order.Where(k => roles[groups[k][0]].Codes.Length > 1))
        {
            var role = roles[groups[key][0]];
            var (parts, why) = role.Mark ? Stacked(role, outlines[groups[key][0]], metrics, groups) : Components(role, groups, roles, standing);
            if (parts is not null)
            {
                // Two ligatures of the same glyphs (their letters' forms shown by one form) cannot be told apart: the first stays.
                string glyphs = string.Join(' ', parts.Select(p =>
                {
                    var part = (char.ConvertFromUtf32(p.CodePoint), p.Form == "isol" ? null : p.Form);
                    return $"{p.CodePoint:X4}.{(standing.TryGetValue(part, out string? by) ? by : part.Item2)}";
                }));
                if (!replaced.TryAdd(glyphs, Named(key)))
                {
                    (parts, why) = (null, $"its letters have no glyphs that tell it from {replaced[glyphs]}: the joined forms it is written with were not among the glyphs");
                }
            }

            usable[key] = why;
            if (parts is not null)
            {
                components[key] = parts;
            }
        }

        // The face: each usable role's fills added (the plain glyph of a character by its code, every other glyph by id).
        var family = request.Family;
        var builder = new MadeFontFaceBuilder(family, new FontMetrics(upem, metrics.Ascender, metrics.Descender, metrics.LineGap)).Heights(metrics.XHeight, metrics.CapHeight);
        if (request.Style is { } style)
        {
            builder.Name(FontNameKind.Style, style);
        }

        foreach (var (kind, value) in request.Names ?? new Dictionary<FontNameKind, string>())
        {
            builder.Name(kind, value);
        }

        var ids = new Dictionary<(string Text, string? Form), List<int>>();
        var made = new List<(int Index, MadeGlyph Glyph)>(found.Count);
        foreach (var key in order)
        {
            var fills = groups[key];
            if (usable[key] is { } why)
            {
                fills.ForEach(i => leftOut.Add(new GlyphLeftOut(found[i].Text, found[i].Form, why)));
                continue;
            }

            var role = roles[fills[0]];
            var glyphs = new List<int>(fills.Count);
            for (int k = 0; k < fills.Count; k++)
            {
                int i = fills[k];
                if (k > 0 && !own.Alternates)
                {
                    leftOut.Add(new GlyphLeftOut(found[i].Text, found[i].Form, "a further fill: alternates are off, the first fill is kept"));
                    continue;
                }

                int glyph = k == 0 && role.Codes.Length == 1 && role.Form is null
                    ? builder.Add(role.Codes[0], placed[i].Outline, placed[i].Advance)
                    : builder.Add(placed[i].Outline, placed[i].Advance);
                glyphs.Add(glyph);
                made.Add((i, new MadeGlyph(glyph, found[i].Text, found[i].Form, k)));
            }

            ids[key] = glyphs;
        }

        // A letter whose plain glyph was not written answers with the form that stands in for it.
        foreach (var ((letter, form), by) in standing.Where(s => s.Key.Form is null))
        {
            builder.Map(char.ConvertToUtf32(letter, 0), ids[(letter, by)][0]);
        }

        // A space when none was written: no ink, its advance measured (or set); a no-break space shares it.
        if (!ids.ContainsKey((" ", null)))
        {
            int space = builder.Add(' ', GlyphOutline.Empty, metrics.Space);
            if (!ids.ContainsKey(("\u00A0", null)))
            {
                builder.Map(0xA0, space);
            }
        }

        var face = builder.Build();
        var map = FontMap.Parse(MapJson(request, own, metrics, order, roles, groups, ids, components, standing, inks), $"{family} (made)");
        made.Sort((a, b) => a.Index.CompareTo(b.Index));
        var mapped = FontMaps.Apply(face, map);
        var completion = own.Complete is { } wanted ? FontCompleters.Complete(mapped, new FontCompletionOptions(wanted)) : null;
        return new MadeFont(completion?.Face ?? mapped, map, metrics, [.. made.Select(m => m.Glyph)], leftOut)
        {
            Completion = completion, StandIns = [.. standing.Select(s => new GlyphStandIn(s.Key.Text, s.Key.Form ?? "isol", s.Value ?? "isol"))],
        };
    }

    private static string Named((string Text, string? Form) key) =>
        $"'{key.Text}'{(key.Form is null ? "" : $" ({key.Form})")}";

    // The forms no glyph was written for, of each letter that has a joined form and no plain glyph, and the written form that
    // stands in for each: only the forms the letter takes (one that joins nothing after it has no first or middle form).
    private static Dictionary<(string Text, string? Form), string?> StandIns(List<(string Text, string? Form)> order, Dictionary<(string Text, string? Form), List<int>> groups, Role[] roles,
        Dictionary<(string Text, string? Form), string?> usable)
    {
        var standing = new Dictionary<(string Text, string? Form), string?>();
        foreach (string letter in order.Where(k => k.Form is not null && usable[k] is null && roles[groups[k][0]].Codes.Length == 1 && !groups.ContainsKey((k.Text, null))).Select(k => k.Text).Distinct())
        {
            bool Has(string form) => groups.ContainsKey((letter, form));
            var type = UnicodeText.Joining(char.ConvertToUtf32(letter, 0));
            foreach (var (form, by) in StandInOrder)
            {
                if (!Has(form) && (form == "isol" || type == JoiningType.D || (form == "fina" && type == JoiningType.R)) && by.FirstOrDefault(Has) is { } found)
                {
                    standing[(letter, form == "isol" ? null : form)] = found;
                }
            }
        }

        return standing;
    }

    // How far an outline may stray from the ink, a share of the em, where a tracer's own half a pixel is more: letters written
    // small on their page, as in a photo of it, would come out in facets.
    private const double Astray = 0.003;

    // The tracer's options, its simplification held to that unless they say what it is.
    private static IReadOnlyDictionary<string, string> Closely(IReadOnlyDictionary<string, string> options, IOutlineTracer tracer, IReadOnlyList<LabelledGlyph> found)
    {
        const string Key = ContourTracer.SimplifyKey;
        double pixels = Astray * InkMeasure.Median([.. found.Select(g => (double)g.Size)]);
        return pixels >= 0.5 || !tracer.Keys.Contains(Key) || options.Keys.Contains(Key, StringComparer.OrdinalIgnoreCase) ? options
            : new Dictionary<string, string>(options, StringComparer.OrdinalIgnoreCase) { [Key] = pixels.ToString("0.###", CultureInfo.InvariantCulture) };
    }

    // Which sides a joined form's stroke meets a neighbour on: the first and middle forms join the letter after them, the
    // middle and last the one before; which side that is follows from the way the letter's script runs.
    private static (bool Left, bool Right) Joins(Role role)
    {
        bool rightToLeft = UnicodeText.Bidi(role.Codes[0]) is BidiClass.R or BidiClass.AL;
        bool after = role.Form is "init" or "medi", before = role.Form is "medi" or "fina";
        return rightToLeft ? (after, before) : (before, after);
    }

    // The joined forms with their strokes made to meet, where the hand's need it; the others as they are.
    private static IReadOnlyList<LabelledGlyph> Meeting(IReadOnlyList<LabelledGlyph> found, Role[] roles, Settings own)
    {
        bool Joined(int i) => !roles[i].Mark && roles[i].Form is { } form && own.JoinedForms.Contains(form) && Joins(roles[i]) is not (false, false);
        int[] joined = [.. Enumerable.Range(0, found.Count).Where(Joined)];
        if (own.JoinsAsWritten || joined.Length == 0)
        {
            return found;
        }

        var pens = joined.Select(i => JoinStrokes.Pen(found[i].Ink) / found[i].Size).Where(p => p > 0).ToList();
        double pen = pens.Count > 0 ? InkMeasure.Median(pens) : 0;
        var strokes = new List<(JoinStrokes.Stroke, double)>();
        foreach (int i in joined)
        {
            var (left, right) = Joins(roles[i]);
            strokes.AddRange(JoinStrokes.Of(found[i], left, right, pen * found[i].Size).Select(s => (s, (double)found[i].Size)));
        }

        if (JoinStrokes.Measure(strokes, pen, own.JoinLength) is not { } join)
        {
            return found;
        }

        var settled = found.ToArray();
        foreach (int i in joined)
        {
            var (left, right) = Joins(roles[i]);
            settled[i] = JoinStrokes.Settled(found[i], left, right, join, pen * found[i].Size);
        }

        return settled;
    }

    // A joined form placed: where it joins, its stroke runs past the glyph's side into its neighbour's; elsewhere its ink
    // starts at the side. Measured on the ink: an outline's curves stay inside their
    // control points, and strokes placed by those would stand apart.
    private static (GlyphOutline Outline, int Advance) Joined(Role role, GlyphOutline outline, Settings own, int pen, double tolerance)
    {
        var (joinsLeft, joinsRight) = Joins(role);
        var shape = GlyphShape.Of(outline);
        var letter = shape.Pieces().MaxBy(p => p.Bounds.Width * p.Bounds.Height) ?? shape;          // apart from its dots
        Extent ink = shape.Bounds, stroke = letter.Bounds;
        double most = Math.Min(MostReach * own.UnitsPerEm, stroke.Width / 4);                       // a narrow letter keeps half its width at least
        double Side(bool joins, bool right)
        {
            if (!joins)
            {
                return right ? ink.MaxX : ink.MinX;
            }

            double reach = Math.Min(most, own.JoinOverlap is { } share ? share * own.UnitsPerEm / 2 : End(letter, right, Math.Max(1, pen)) + LeastReach * own.UnitsPerEm);
            double over = MostOver * own.UnitsPerEm;                                                // dots stand no further over the neighbour than this
            return right ? Math.Max(stroke.MaxX - reach, ink.MaxX - over) : Math.Min(stroke.MinX + reach, ink.MinX + over);
        }

        double left = Side(joinsLeft, right: false), end = Side(joinsRight, right: true);
        return (GlyphEncoder.Whole(Shifted(outline, (float)-left), tolerance), Math.Clamp((int)Math.Round(end - left), 0, MadeFontFaceBuilder.MostAdvance));
    }

    // How far in from its end a letter's stroke is as thick as it goes on to be: nothing for one cut straight, up to half the
    // pen for a round end.
    private static double End(GlyphShape letter, bool right, double pen)
    {
        const int Steps = 12;
        double inward = right ? -1 : 1, edge = right ? letter.Bounds.MaxX : letter.Bounds.MinX;

        // The stroke `depth` in from its end: of the runs of ink there, the one nearest a height.
        (double From, double To)? Stroke(double depth, double height)
        {
            var runs = letter.Runs(edge + inward * depth, down: true);
            return runs.Count == 0 ? null : runs.MinBy(r => height < r.From ? r.From - height : height > r.To ? height - r.To : 0);
        }

        double step = pen / 2 / Steps;
        if (Stroke(step / 2, 0) is not { } tip)
        {
            return 0;
        }

        double middle = (tip.From + tip.To) / 2, full = 0;
        var thick = new double[Steps];
        for (int k = 0; k < Steps; k++)
        {
            thick[k] = Stroke((k + 0.5) * step, middle) is { } run ? run.To - run.From : 0;
            full = thick[k] <= 1.5 * pen ? Math.Max(full, thick[k]) : full;
        }

        return Math.Max(0, Array.FindIndex(thick, t => t >= 0.95 * full)) * step;
    }

    // The marks of a glyph several were written in, one after the other: their letter's text gives them, and the glyph takes
    // their place. Null and why when they stand on both sides of the letter (each is placed on its own side then), or one was
    // not written by itself and is not drawn into the font either.
    private static (FontMapComponent[]? Parts, string? Why) Stacked(Role role, GlyphOutline outline, MadeFontMetrics metrics, Dictionary<(string Text, string? Form), List<int>> groups)
    {
        if (role.Form is not null)
        {
            return (null, "a mark takes no joining form");
        }

        var spans = GlyphShape.Of(outline).Pieces().Select(p => (p.Bounds.MinY, p.Bounds.MaxY)).OrderBy(s => s.MinY).ToList();
        double reached = spans.Count > 0 ? spans[0].MaxY : 0;
        foreach (var (low, high) in spans)
        {
            if (low - reached > metrics.XHeight / 2.0)
            {
                return (null, "its marks stand over and under the letter: each is placed on its own side");
            }

            reached = Math.Max(reached, high);
        }

        foreach (int code in role.Codes)
        {
            if (!groups.ContainsKey((char.ConvertFromUtf32(code), null)) && !(FontMaps.Drawing.Marks && DrawnGlyphData.Library.Sets.Any(s => s.Mark && s.Glyphs.Any(g => g.CodePoint == code))))
            {
                return (null, $"its mark U+{code:X4} was not written by itself, and is not drawn");
            }
        }

        return ([.. role.Codes.Select(c => new FontMapComponent(c, null))], null);
    }

    // The orders a text may hold a stack's marks in: every one of a few, as given of more.
    private static IEnumerable<FontMapComponent[]> Orders(FontMapComponent[] marks) =>
        marks.Length is 1 or > MostOrdered ? [marks]
        : marks.SelectMany((first, i) => Orders([.. marks[..i], .. marks[(i + 1)..]]).Select(rest => (FontMapComponent[])[first, .. rest])).DistinctBy(o => string.Join(' ', o));

    // The face's metrics from the ink of the glyphs that are not marks (all of them when every glyph is a mark).
    private static MadeFontMetrics MeasureInk(Settings own, Role[] roles, InkStats?[] inks)
    {
        var measured = new List<InkStats>();
        for (int pass = 0; pass < 2 && measured.Count == 0; pass++)
        {
            for (int i = 0; i < inks.Length; i++)
            {
                if (inks[i] is { } ink && (pass == 1 || !roles[i].Mark))
                {
                    measured.Add(ink);
                }
            }
        }

        if (measured.Count == 0)
        {
            throw new ArgumentException("A font is made from glyphs with ink; none of the glyphs given traced to an outline with ink.");
        }

        int upem = own.UnitsPerEm;
        var heights = Heights(measured, own.InkShare);
        int pen = (int)Math.Round(InkMeasure.Median([.. measured.Select(i => i.Thickness)]));
        int bearing = own.SideBearing is { } share ? (int)Math.Round(share * upem) : (int)Math.Round(pen / 2.0);
        int space = own.Space is { } spaceShare ? (int)Math.Round(spaceShare * upem) : -1;
        string described = string.Create(CultureInfo.InvariantCulture,
            $"from the ink of {measured.Count} glyphs at 256 px per em: the ascender and descender hold {own.InkShare:0.##} of their tops and bottoms; the x-height and cap height are the median tops of the {heights.Short} short and {heights.Tall} tall glyphs of at least half the median ink height (Otsu's split at {heights.Level:0.###} of the tallest); the pen is their strokes' median thickness; the side bearing {(own.SideBearing is null ? "half the pen" : "as set")}; the space {(own.Space is null ? "half the plain characters' median advance" : "as set")}");
        return new MadeFontMetrics(upem, Math.Max(1, (int)Math.Ceiling(heights.Ascender)), Math.Min(0, (int)Math.Floor(heights.Descender)), (int)Math.Round(own.LineGap * upem),
            Math.Clamp((int)Math.Round(heights.XHeight), 0, MadeFontFaceBuilder.MostCoordinate), Math.Clamp((int)Math.Round(heights.CapHeight), 0, MadeFontFaceBuilder.MostCoordinate),
            pen, bearing, space, described);
    }

    /// <summary>
    /// The heights of glyphs' ink (font units, y up): the ascender and descender holding <paramref name="share"/> of the
    /// tops and bottoms (the rest outliers); the x-height and cap height, the median tops of the short and the tall glyphs
    /// among those at least half the median ink height (a dot, a comma or a dash is neither), split by Otsu's level of their
    /// tops as a share of the tallest; how many were short and tall, and that level.
    /// </summary>
    internal static (double Ascender, double Descender, double XHeight, double CapHeight, int Short, int Tall, float Level) Heights(IReadOnlyList<InkStats> inks, double share)
    {
        var tops = inks.Select(i => i.MaxY).ToList();
        var bottoms = inks.Select(i => i.MinY).ToList();
        double half = InkMeasure.Median([.. inks.Select(i => i.Height)]) / 2;
        var above = inks.Where(i => i.MaxY > 0 && i.Height >= half).Select(i => i.MaxY).ToList();
        if (above.Count == 0)
        {
            return (Share(tops, share), Share(bottoms, 1 - share), 0, 0, 0, 0, 0);
        }

        double tallest = above.Max();
        float level = ImageThresholds.Otsu([.. above.Select(t => (float)(t / tallest))]);
        var shortTops = above.Where(t => t / tallest < level).ToList();
        var tallTops = above.Where(t => t / tallest >= level).ToList();
        return (Share(tops, share), Share(bottoms, 1 - share), InkMeasure.Median(shortTops.Count > 0 ? shortTops : [.. above]), InkMeasure.Median(tallTops.Count > 0 ? tallTops : [.. above]),
            shortTops.Count, tallTops.Count, level);
    }

    // The value at a share of the sorted values (the nearest rank).
    private static double Share(List<double> values, double share)
    {
        var sorted = values.ToArray();
        Array.Sort(sorted);
        return sorted[Math.Clamp((int)Math.Ceiling(share * sorted.Length) - 1, 0, sorted.Length - 1)];
    }

    // A ligature's components, each its letter in the form it takes inside the whole (by the ligature's form: a name the
    // rule reads, or each component's form between '+'; none: the letters' plain glyphs), as the text shows it: the plain
    // glyph of a letter that has not that form. Null and why when one of its letters has no glyph.
    private static (FontMapComponent[]? Parts, string? Why) Components(Role role, Dictionary<(string Text, string? Form), List<int>> groups, Role[] roles,
        Dictionary<(string Text, string? Form), string?> standing)
    {
        int n = role.Codes.Length;
        var forms = new string?[n];
        if (role.Form is { } form)
        {
            if (form.Contains('+', StringComparison.Ordinal))
            {
                var each = form.Split('+');
                if (each.Length != n)
                {
                    return (null, $"its form '{form}' names {each.Length} forms for {n} letters");
                }

                each.CopyTo(forms, 0);
            }
            else if (LigatureForms.TryGetValue(form, out var rule))
            {
                for (int c = 0; c < n; c++)
                {
                    forms[c] = c == 0 ? rule.First : c == n - 1 ? rule.Last : rule.Middle;
                }
            }
            else
            {
                return (null, $"'{form}' is not a positional form a font map shapes ({string.Join(", ", FontMap.Forms)})");
            }
        }

        var parts = new FontMapComponent[n];
        for (int c = 0; c < n; c++)
        {
            string letter = char.ConvertFromUtf32(role.Codes[c]);
            string? part = forms[c] == "isol" ? null : forms[c];
            if (part is not null && !FontMap.Forms.Contains(part))
            {
                return (null, $"'{forms[c]}' is not a positional form a font map shapes ({string.Join(", ", FontMap.Forms)})");
            }

            if (groups.TryGetValue((letter, null), out var plain) ? roles[plain[0]].Mark : !standing.ContainsKey((letter, null)))
            {
                return (null, $"its letter U+{role.Codes[c]:X4} was not written, by itself or joined");
            }

            bool shown = part is null || groups.ContainsKey((letter, part)) || standing.ContainsKey((letter, part));
            parts[c] = new FontMapComponent(role.Codes[c], shown ? forms[c] : null);
        }

        return (parts, null);
    }

    // The font map of the face, as JSON: the letters by their plain glyph and forms, the marks with their place, the
    // ligatures, the alternates, the anchors and the characters measured for the drawn glyphs.
    private static ReadOnlyMemory<byte> MapJson(FontMakerRequest request, Settings own, MadeFontMetrics metrics, List<(string Text, string? Form)> order, Role[] roles,
        Dictionary<(string Text, string? Form), List<int>> groups, Dictionary<(string Text, string? Form), List<int>> ids,
        Dictionary<(string Text, string? Form), FontMapComponent[]> components, Dictionary<(string Text, string? Form), string?> standing, InkStats?[] inks)
    {
        static string Id(int glyph) => "#" + glyph.ToString(CultureInfo.InvariantCulture);
        static string Code(int code) => string.Create(CultureInfo.InvariantCulture, $"U+{code:X4}");

        var buffer = new ArrayBufferWriter<byte>(4096);
        using (var w = new Utf8JsonWriter(buffer))
        {
            w.WriteStartObject();
            w.WriteString("name", $"{request.Family} {request.Style ?? "Regular"} (made)");
            w.WriteString("summary", $"the forms, ligatures, marks and alternates of a font made from glyphs: {request.Family}");
            w.WriteStartArray("scripts");
            foreach (string script in own.Scripts)
            {
                w.WriteStringValue(script);
            }

            w.WriteEndArray();

            bool IsMark((string Text, string? Form) key) => roles[groups[key][0]].Mark;
            List<int>? Shown(string letter, string? form) => ids.TryGetValue((letter, form), out var own) ? own : standing.TryGetValue((letter, form), out string? by) ? ids[(letter, by)] : null;
            string Place((string Text, string? Form) key) => inks[groups[key][0]] is { } i && (i.MinY + i.MaxY) / 2 >= metrics.XHeight / 2.0 ? "above" : "below";
            w.WriteStartObject("letters");
            int letters = 0;
            foreach (string letter in order.Where(k => k.Form is null && ids.ContainsKey(k) && roles[groups[k][0]].Codes.Length == 1 && !IsMark(k)).Select(k => k.Text)
                         .Concat(standing.Keys.Where(k => k.Form is null).Select(k => k.Text)))
            {
                w.WriteStartObject(Code(char.ConvertToUtf32(letter, 0)));
                w.WriteString("isol", Id(Shown(letter, null)![0]));
                foreach (string form in FontMap.Forms.Skip(1))
                {
                    if (Shown(letter, form) is { } formed)
                    {
                        w.WriteString(form, Id(formed[0]));
                    }
                }

                w.WriteEndObject();
                letters++;
            }

            w.WriteEndObject();
            if (letters == 0)
            {
                throw new ArgumentException("A font is made from characters: the glyphs given hold marks and nothing else (a font map shapes letters).");
            }

            var marks = order.Where(k => ids.ContainsKey(k) && IsMark(k) && roles[groups[k][0]].Codes.Length == 1).ToList();
            if (marks.Count > 0)
            {
                w.WriteStartObject("marks");
                foreach (var key in marks)
                {
                    // Above the base when its ink's middle sat over half the x-height, else below it.
                    w.WriteStartObject(Code(roles[groups[key][0]].Codes[0]));
                    w.WriteString("glyph", Id(ids[key][0]));
                    w.WriteString("place", Place(key));
                    w.WriteEndObject();
                }

                w.WriteEndObject();
            }

            var ligatures = order.Where(k => ids.ContainsKey(k) && components.ContainsKey(k)).ToList();
            if (ligatures.Count > 0)
            {
                w.WriteStartArray("ligatures");
                foreach (var key in ligatures)
                {
                    // Marks written together: a mark in place of its marks, in whichever order a text (or its shaping) has them.
                    bool stacked = IsMark(key);
                    foreach (var parts in stacked ? Orders(components[key]) : [components[key]])
                    {
                        w.WriteStartObject();
                        w.WriteString("feature", stacked ? MarksFeature : own.LigatureFeature);
                        w.WriteStartArray("components");
                        foreach (var part in parts)
                        {
                            w.WriteStringValue(part.ToString());
                        }

                        w.WriteEndArray();
                        w.WriteString("glyph", Id(ids[key][0]));
                        if (stacked)
                        {
                            w.WriteString("place", Place(key));
                            w.WriteBoolean("drawn", true);
                        }

                        w.WriteEndObject();
                    }
                }

                w.WriteEndArray();
            }

            var alternates = order.Where(k => ids.TryGetValue(k, out var g) && g.Count > 1).ToList();
            if (alternates.Count > 0)
            {
                w.WriteStartObject("alternates");
                foreach (var key in alternates)
                {
                    w.WriteStartArray(Id(ids[key][0]));
                    foreach (int glyph in ids[key].Skip(1))
                    {
                        w.WriteStringValue(Id(glyph));
                    }

                    w.WriteEndArray();
                }

                w.WriteEndObject();
            }

            w.WriteStartObject("anchors");
            w.WriteNumber("gap", (int)Math.Round(own.MarkGap * own.UnitsPerEm));
            w.WriteNumber("window", Math.Max(1, (int)Math.Round(own.MarkWindow * own.UnitsPerEm)));
            w.WriteEndObject();
            if (own.Measure.Length > 0)
            {
                w.WriteStartArray("measure");
                foreach (int code in own.Measure)
                {
                    w.WriteStringValue(Code(code));
                }

                w.WriteEndArray();
            }

            w.WriteEndObject();
        }

        return buffer.WrittenMemory.ToArray();
    }

    // The outline moved right by dx font units.
    private static GlyphOutline Shifted(GlyphOutline outline, float dx)
    {
        var points = outline.Points.ToArray();
        for (int i = 0; i < points.Length; i += 2)
        {
            points[i] += dx;
        }

        return new GlyphOutline(outline.Verbs.ToArray(), points);
    }

    // A glyph's role: its text (composed), its code points, its form (null: plain) and whether it is a combining mark (or
    // several, written together).
    private readonly record struct Role(string Text, int[] Codes, string? Form, bool Mark);

    // The settings read once from a maker's options.
    private sealed class Settings : FontMakerSettings
    {
        public Settings(IReadOnlyDictionary<string, string> options) : base(options)
        {
            foreach (var (raw, value) in options)
            {
                string key = raw.ToLowerInvariant();
                string what = $"The font maker traced's {key}";
                switch (key)
                {
                    case UnitsKey:
                        UnitsPerEm = PageOptions.Integer(what, value, 16, 16_384);
                        break;
                    case SideBearingKey:
                        SideBearing = Auto(value) ? null : PageOptions.Number($"{what} (auto, or a share of the em)", value, 0f, 0.5f);
                        break;
                    case JoinedFormsKey:
                        JoinedForms = value.Trim().Equals("none", StringComparison.OrdinalIgnoreCase) ? [] : [.. PageOptions.List($"{what} (forms between ':', or none)", value)];
                        break;
                    case JoinOverlapKey:
                        JoinOverlap = Auto(value) ? null : PageOptions.Number($"{what} (auto, or a share of the em)", value, 0f, 0.2f);
                        break;
                    case JoinLengthKey:
                        JoinsAsWritten = value.Trim().Equals("written", StringComparison.OrdinalIgnoreCase);
                        JoinLength = JoinsAsWritten || Auto(value) ? null : PageOptions.Number($"{what} (auto, written, or a share of the em)", value, 0.01f, 0.5f);
                        break;
                    case InkShareKey:
                        InkShare = PageOptions.Number(what, value, 0.5f, 1f);
                        break;
                    case LineGapKey:
                        LineGap = PageOptions.Number($"{what} (a share of the em)", value, 0f, 2f);
                        break;
                    case SpaceKey:
                        Space = Auto(value) ? null : PageOptions.Number($"{what} (auto, or a share of the em)", value, 0f, 2f);
                        break;
                    case ScriptsKey:
                        Scripts = [.. PageOptions.List($"{what} (OpenType script tags between ':')", value).Select(t => Tag(what, t))];
                        break;
                    case LigatureFeatureKey:
                        LigatureFeature = Tag(what, value.Trim());
                        break;
                    case AlternatesKey:
                        Alternates = PageOptions.Switch(what, value);
                        break;
                    case MeasureKey:
                        Measure = [.. PageOptions.List($"{what} (characters between ':', each U+XXXX or one character)", value).Select(c => Character(what, c))];
                        break;
                    case MarkGapKey:
                        MarkGap = PageOptions.Number($"{what} (a share of the em)", value, 0f, 1f);
                        break;
                    case MarkWindowKey:
                        MarkWindow = PageOptions.Number($"{what} (a share of the em)", value, 0.01f, 2f);
                        break;
                    case ThreadsKey:
                        Threads = Auto(value) ? 0 : PageOptions.Integer($"{what} (auto, or a number)", value, 1, 1024);
                        break;
                    case CompleteKey:
                        Complete = value.Trim().Equals("none", StringComparison.OrdinalIgnoreCase) ? null
                            : string.Join(',', PageOptions.List($"{what} (character sets and U+XXXX between ':', or none)", value));
                        break;
                    default:
                        throw new ArgumentException($"The font maker traced does not take '{raw}'; it takes: {Own}.", nameof(options));
                }
            }
        }

        public int UnitsPerEm { get; } = 1000;

        public float? SideBearing { get; }

        public IReadOnlyList<string> JoinedForms { get; } = ["init", "medi", "fina"];

        public float? JoinOverlap { get; }

        public float? JoinLength { get; }

        public bool JoinsAsWritten { get; }

        public float InkShare { get; } = 0.95f;

        public float LineGap { get; } = 0.2f;

        public float? Space { get; }

        public IReadOnlyList<string> Scripts { get; } = ["DFLT"];

        public string LigatureFeature { get; } = "liga";

        public bool Alternates { get; } = true;

        public int[] Measure { get; } = [];

        public float MarkGap { get; } = 0.06f;

        public float MarkWindow { get; } = 0.13f;

        public int Threads { get; }

        public string? Complete { get; }

        private static bool Auto(string value) => value.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase);

        // An OpenType tag: four printable ASCII characters.
        private static string Tag(string what, string tag) =>
            tag.Length == 4 && tag.All(c => c is >= ' ' and <= '~') ? tag : throw new ArgumentException($"{what} holds '{tag}': an OpenType tag is four printable characters (DFLT, liga).");

        // A character: U+XXXX or the character itself.
        private static int Character(string what, string text)
        {
            if (FontMap.TryCodePoint(text, out int code))
            {
                return code;
            }

            var runes = text.EnumerateRunes();
            return runes.MoveNext() && runes.Current.Utf16SequenceLength == text.Length
                ? runes.Current.Value
                : throw new ArgumentException($"{what} holds '{text}': a character is U+XXXX or one character.");
        }
    }
}
