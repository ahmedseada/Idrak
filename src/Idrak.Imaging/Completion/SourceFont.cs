// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using Idrak.Abstraction.Text;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging.Completion;

/// <summary>What a face draws for a character (in one form): its glyphs laid out as text lays them, as one shape, and the advance.</summary>
internal sealed record DrawnText(int[] Glyphs, GlyphShape Shape, double Advance);

/// <summary>
/// A face as glyphs are looked for in it: its characters, and the glyphs it has under another name (a glyph name, a
/// symbol font's code, a character the caller knows), each letter's joining forms as its own rules (or its presentation
/// forms) give them, and its shapes, each made once. Safe from any thread.
/// </summary>
internal sealed class SourceFont
{
    private const char Joiner = '\u200D';

    private readonly CompletionData _data;
    private readonly Lazy<int[]> _characters;
    private readonly Dictionary<int, (int Glyph, string How)> _reached = [];
    private readonly Dictionary<int, string> _hidden = [];
    private readonly Lazy<SortedDictionary<int, int>> _foreign;
    private int _own = int.MaxValue;                                                // the glyphs from here on are a font map's, not the font's
    private readonly ConcurrentDictionary<int, GlyphShape> _shapes = [];
    private readonly ConcurrentDictionary<(string Text, string? Form), DrawnText?> _drawn = [];
    private readonly ConcurrentDictionary<int, string> _stands = [];
    private readonly ConcurrentDictionary<string, bool> _joins = new(StringComparer.Ordinal);

    public SourceFont(IFontFace face, CompletionData data, IReadOnlyDictionary<int, int>? known, bool names, bool symbol)
    {
        Given = face;
        _data = data;
        Name = $"{face.Family} {face.Style}".Trim();
        _characters = new(() => [.. TrueTypeFont.CharacterCodes(face).Where(c => face.Glyph(c) > 0)]);
        _foreign = new(ForeignDigits);
        if (FontMaps.MappedBy(face) is { } map)
        {
            Hide(map, FontMaps.OwnGlyphs(face) ?? face.GlyphCount);
        }
        else if (face is MappedFontFace mapped)
        {
            Hide(mapped.Map, mapped.Inner.GlyphCount);
        }

        if (known is not null)
        {
            foreach (var (code, glyph) in known.OrderBy(k => k.Key))
            {
                if (glyph > 0 && glyph < face.GlyphCount && face.Glyph(code) <= 0)
                {
                    _reached.TryAdd(code, (glyph, "the glyph the caller names for it"));
                }
            }
        }

        if (symbol)
        {
            SymbolCodes();
        }

        if (names)
        {
            GlyphNames();
            PresentationForms();
        }

        Face = _reached.Count == 0 ? face : new CompletedFontFace(face, _reached.ToDictionary(r => r.Key, r => r.Value.Glyph), []);
        Units = face.Metrics.UnitsPerEm > 0 ? face.Metrics.UnitsPerEm : 1000;
    }

    /// <summary>The face as it was given.</summary>
    public IFontFace Given { get; }

    /// <summary>The face with the characters reached another way answered.</summary>
    public IFontFace Face { get; }

    public string Name { get; }

    public int Units { get; }

    /// <summary>The characters the face itself has glyphs for, in order (read once, when first asked).</summary>
    public IReadOnlyList<int> Characters => _characters.Value;

    /// <summary>The characters the face has a glyph for without saying so, and how each was found.</summary>
    public IReadOnlyDictionary<int, (int Glyph, string How)> Reached => _reached;

    public int Glyph(int character) => _hidden.ContainsKey(character) ? 0 : Face.Glyph(character);

    /// <summary>The characters a mapped font answers with a glyph that is not theirs, and what it is: a glyph the map drew in, or another letter the font keeps at the code.</summary>
    public IReadOnlyDictionary<int, string> Hidden => _hidden;

    /// <summary>The glyph a font map drew in for <paramref name="character"/>, or 0.</summary>
    public int StandIn(int character) => _hidden.ContainsKey(character) && Given.Glyph(character) is var glyph && glyph >= _own ? glyph : 0;

    /// <summary>Whether the face draws <paramref name="character"/>: a glyph, and ink in it.</summary>
    public bool Has(int character) => Glyph(character) is > 0 and var g && !Shape(g).IsEmpty;

    /// <summary>
    /// The digits 0 to 9 the font writes as another script's digits, and the character each looks like: such a glyph says
    /// nothing of how the font would write its Latin.
    /// </summary>
    public IReadOnlyDictionary<int, int> Foreign => _foreign.Value;

    private SortedDictionary<int, int> ForeignDigits()
    {
        var digits = new SortedDictionary<int, int>();
        foreach (var (c, plain) in s_unicode.Value.Digits)
        {
            if (Glyph(plain) > 0 && Glyph(c) > 0 && Has(plain) && Has(c) && (Glyph(plain) == Glyph(c) || Alike(Shape(Glyph(plain)), Shape(Glyph(c)))))
            {
                digits.TryAdd(plain, c);
            }
        }

        return digits;
    }

    /// <summary>The combining marks the face itself has glyphs for, in order.</summary>
    public IEnumerable<int> Marks => s_unicode.Value.Marks.Where(c => Given.Glyph(c) > 0);

    /// <summary>The letters that join their neighbours the face itself has glyphs for, in order.</summary>
    public IEnumerable<int> Joiners => s_unicode.Value.Joiners.Where(c => Given.Glyph(c) > 0);

    /// <summary>The code points Unicode gives characters to, by plane: none in planes 4 to 13, only private ones in 15 and 16.</summary>
    internal static readonly (int From, int To)[] Assigned = [(0x80, 0x3FFFF), (0xE0000, 0xE0FFF)];

    // What is looked for in every face, whatever characters it can say it has: the combining marks, the letters that join,
    // and the scripts' digits with the plain ones they stand for (a wide or a mathematical digit is the plain one written
    // otherwise).
    private static readonly Lazy<(int[] Marks, int[] Joiners, (int Digit, int Plain)[] Digits)> s_unicode = new(static () => Listed(Assigned));

    /// <summary>The combining marks, the letters that join and the scripts' digits (each with the plain one it stands for) of <paramref name="ranges"/>.</summary>
    internal static (int[] Marks, int[] Joiners, (int Digit, int Plain)[] Digits) Listed((int From, int To)[] ranges)
    {
        var marks = new List<int>();
        var joiners = new List<int>();
        var digits = new List<(int, int)>();
        Span<int> parts = stackalloc int[UnicodeNormalization.MaxDecompositionLength(true)];
        foreach (var (from, to) in ranges)
        {
            for (int c = from; c <= to; c++)
            {
                if (!Rune.IsValid(c))
                {
                    continue;
                }

                if (UnicodeText.IsMark(c))
                {
                    marks.Add(c);
                }
                else if (UnicodeText.Joining(c) is JoiningType.D or JoiningType.R)
                {
                    joiners.Add(c);
                }
                else if (Rune.IsDigit(new Rune(c)) && UnicodeNormalization.Decompose(c, parts, compatibility: true) == 1 && parts[0] == c)
                {
                    digits.Add((c, '0' + (int)Rune.GetNumericValue(new Rune(c))));
                }
            }
        }

        return ([.. marks], [.. joiners], [.. digits]);
    }

    // Whether two shapes are one, but for a unit here and there.
    private static bool Alike(GlyphShape a, GlyphShape b)
    {
        Extent one = a.Bounds, other = b.Bounds;
        return Math.Abs(one.MinX - other.MinX) < 1.5 && Math.Abs(one.MaxX - other.MaxX) < 1.5 && Math.Abs(one.MinY - other.MinY) < 1.5 && Math.Abs(one.MaxY - other.MaxY) < 1.5
            && Math.Abs(a.Area - b.Area) <= 0.002 * Math.Abs(a.Area);
    }

    /// <summary>A glyph's shape.</summary>
    public GlyphShape Shape(int glyph) => _shapes.GetOrAdd(glyph, g => GlyphShape.Of(Face.Outline(g)));

    /// <summary>Whether the face has rules (or presentation forms) that join the letters of <paramref name="character"/>'s script.</summary>
    public bool Joins(int character) => _joins.GetOrAdd(UnicodeText.Script(character), _ =>
    {
        var gsub = FontLayout.For(Face).Substitutions;
        return gsub.HasFeature("init") || gsub.HasFeature("medi") || gsub.HasFeature("fina");
    });

    /// <summary>
    /// What the face draws for <paramref name="character"/> in <paramref name="form"/> (null: standing alone), or null when it
    /// has none: no glyph, no ink, or (a letter that joins) no glyph of its own for a form the face joins no letter of
    /// that script in.
    /// </summary>
    public DrawnText? Draw(int character, string? form) => Glyph(character) <= 0 && Presentation(character, form ?? "isol") <= 0 ? null : Draw(char.ConvertFromUtf32(character), form);

    /// <summary>What the face draws for <paramref name="text"/> (a letter, or a ligature's letters) in <paramref name="form"/>; see <see cref="Draw(int, string)"/>.</summary>
    public DrawnText? Draw(string text, string? form) => _drawn.GetOrAdd((text, form), key => Laid(key.Text, key.Form));

    private DrawnText? Laid(string text, string? form)
    {
        int character = char.ConvertToUtf32(text, 0);
        bool one = text.Length == (character > 0xFFFF ? 2 : 1);
        if (form is null)
        {
            int glyph = one ? Glyph(character) : 0;
            return glyph <= 0 || Shape(glyph).IsEmpty ? null : new DrawnText([glyph], Shape(glyph), Face.Advance(glyph));
        }

        int plain = one ? Glyph(character) : 0;
        if (!Joins(character) && one)
        {
            // No joining rules: the letter's own glyph as the form it is, and the forms under their own characters.
            int own = plain > 0 && form == Stands(character) ? plain : Presentation(character, form);
            return own <= 0 || Shape(own).IsEmpty ? null : new DrawnText([own], Shape(own), Face.Advance(own));
        }

        var laid = Shaped(text, form);
        if (laid is null)
        {
            return null;
        }

        // A letter that joins on both sides and has one glyph for every form has no forms (a letter added without its rules).
        if (one && form != "isol" && UnicodeText.Joining(character) == JoiningType.D && Same(laid, Shaped(text, "isol"))
            && Same(Shaped(text, "init"), Shaped(text, "isol")) && Same(Shaped(text, "medi"), Shaped(text, "isol")) && Same(Shaped(text, "fina"), Shaped(text, "isol")))
        {
            int own = Presentation(character, form);
            return own <= 0 || Shape(own).IsEmpty ? null : new DrawnText([own], Shape(own), Face.Advance(own));
        }

        return laid;
    }

    /// <summary>Whether two texts are written with the same glyphs.</summary>
    public static bool Same(DrawnText? a, DrawnText? b) => a is not null && b is not null && (a.Glyphs.AsSpan().SequenceEqual(b.Glyphs) || Alike(a.Shape, b.Shape));

    /// <summary>
    /// The form a letter's glyph is, in a face with no rules that join it: "isol", or the joined form its ink says it is. (A
    /// document gives a font's glyphs for letters whichever forms its text shows: the glyph of one is no letter alone.)
    /// </summary>
    public string Stands(int character) => _stands.GetOrAdd(character, c =>
    {
        int glyph = Glyph(c);
        if (glyph <= 0 || Joins(c) || UnicodeText.Joining(c) is not (JoiningType.D or JoiningType.R) || Presentation(c, "isol") == glyph)
        {
            return "isol";
        }

        // A stroke that joins runs over the glyph's edge, on the line letters stand on; one that stands free ends before it.
        var shape = Shape(glyph);
        double edge = 0.004 * Units, advance = Face.Advance(glyph);
        bool Joined(double x) => shape.Runs(x, down: true).Exists(r => r.To > -0.04 * Units && r.From < 0.2 * Units && r.To - r.From < 0.3 * Units);
        bool after = UnicodeText.Joining(c) == JoiningType.D && Joined(edge), before = Joined(advance - edge);
        return after ? before ? "medi" : "init" : before ? "fina" : "isol";
    });

    // The text's glyphs as the face's rules lay them, joined as the form says to what stands before and after it.
    private DrawnText? Shaped(string text, string form)
    {
        var glyphs = Shape(text, form);
        var shapes = new List<GlyphShape>(glyphs.Length);
        var ids = new int[glyphs.Length];
        double pen = 0;
        for (int i = 0; i < glyphs.Length; i++)
        {
            ids[i] = glyphs[i].Glyph;
            if (ids[i] <= 0)
            {
                return null;
            }

            shapes.Add(Shape(ids[i]).Moved(pen + glyphs[i].XOffset, glyphs[i].YOffset));
            pen += glyphs[i].XAdvance;
        }

        var all = GlyphShape.Of([.. shapes]);
        return all.IsEmpty ? null : new DrawnText(ids, all, pen);
    }

    /// <summary>The glyphs the face's rules give <paramref name="text"/> in <paramref name="form"/>, left to right.</summary>
    public ShapedGlyph[] Shape(string text, string? form)
    {
        bool before = form is "medi" or "fina", after = form is "init" or "medi";
        string joined = (before ? Joiner.ToString() : "") + text + (after ? Joiner.ToString() : "");
        string script = "Zyyy";
        foreach (var rune in text.EnumerateRunes())
        {
            if (UnicodeText.Script(rune.Value) is var s and not ("Zyyy" or "Zinh" or "Zzzz"))
            {
                script = s;
                break;
            }
        }

        return TextShapers.Shape(Face, joined, new TextRun(before ? 1 : 0, text.Length, script, UnicodeText.Bidi(char.ConvertToUtf32(text, 0)) is BidiClass.R or BidiClass.AL)
        {
            Clusters = TextClusters.Characters,
        });
    }

    /// <summary>The glyph of a letter's form under the form's own character, or 0.</summary>
    public int Presentation(int character, string form)
    {
        int index = form switch { "isol" => 0, "fina" => 1, "init" => 2, _ => 3 };
        return UnicodeText.PresentationForm(character, index) is { } code ? Math.Max(0, Glyph(code)) : 0;
    }

    // A symbol font's cmap (platform 3, encoding 0) holds its codes at U+F000 and on: a character below U+0100 is read
    // there, as text shapers read such a font.
    private void SymbolCodes()
    {
        var cmap = Given.Table("cmap").Span;
        for (int i = 0, records = cmap.Length < 4 ? 0 : Bytes.U16(cmap, 2); i < records; i++)
        {
            int record = 4 + 8 * i;
            if (Bytes.U16(cmap, record) != 3 || Bytes.U16(cmap, record + 2) != 0)
            {
                continue;
            }

            int at = Bytes.U32(cmap, record + 4);
            if (Bytes.U16(cmap, at) != 4)
            {
                continue;
            }

            int count = Bytes.U16(cmap, at + 6) / 2, ends = at + 14, starts = ends + 2 * count + 2, deltas = starts + 2 * count, offsets = deltas + 2 * count;
            for (int s = 0; s < count; s++)
            {
                int start = Bytes.U16(cmap, starts + 2 * s), end = Bytes.U16(cmap, ends + 2 * s), delta = Bytes.U16(cmap, deltas + 2 * s), offset = Bytes.U16(cmap, offsets + 2 * s);
                for (int c = start; c <= end && c < 0xFFFF; c++)
                {
                    int glyph = offset == 0 ? c + delta & 0xFFFF : Bytes.U16(cmap, offsets + 2 * s + offset + 2 * (c - start)) is > 0 and var g ? g + delta & 0xFFFF : 0;
                    int character = c >= 0xF000 ? c - 0xF000 : c;
                    if (glyph > 0 && glyph < Given.GlyphCount && character is >= 0x20 and < 0x100 and not (>= 0x7F and < 0xA0) && Given.Glyph(character) <= 0)
                    {
                        _reached.TryAdd(character, (glyph, string.Create(CultureInfo.InvariantCulture, $"the font's symbol code U+{c:X4}")));
                    }
                }
            }
        }
    }

    // The characters the face's glyph names stand for: a name of the glyph list, uniXXXX or uXXXX to uXXXXXX. A name with a
    // suffix (a variant) or of several components stands for no character here.
    private void GlyphNames()
    {
        if (PostNames.Each(Given.Table("post").Span, Given.GlyphCount) is not { } names)
        {
            return;
        }

        var named = new List<(int Character, int Glyph, string Name)>();
        for (int g = 1; g < names.Length; g++)
        {
            if (names[g] is { Length: > 0 } name && Named(name) is { } character && Given.Glyph(character) <= 0)
            {
                named.Add((character, g, name));
            }
        }

        if (named.Count == 0)
        {
            return;
        }

        // An old font may name its glyphs after another font's: a name is no evidence where the font writes something else
        // with the glyph. Where a script's names are wrong time and again, none of its letters' names counts, nor a digit's,
        // nor the name of a sign whose glyph the font writes for another.
        var readings = Readings(Characters);
        bool Wrong((int Character, int Glyph, string Name) n) => readings.TryGetValue(n.Glyph, out int read) && Differs(n.Character, read);
        var untrusted = named.Where(Wrong).GroupBy(n => UnicodeText.Script(n.Character)).Where(s => s.Count() > 2).Select(s => s.Key).ToHashSet(StringComparer.Ordinal);
        bool Doubted((int Character, int Glyph, string Name) n) => untrusted.Count > 0
            && (untrusted.Contains(UnicodeText.Script(n.Character)) || Rune.IsDigit(new Rune(n.Character)) || readings.GetValueOrDefault(n.Glyph, n.Character) != n.Character);
        foreach (var n in named)
        {
            if (!Wrong(n) && !Doubted(n))
            {
                _reached.TryAdd(n.Character, (n.Glyph, $"the font's glyph named {n.Name}"));
            }
        }
    }

    // What a font map's face answers that is not the font's own glyph of the character: the glyphs the map drew in, and
    // the codes of an older encoding that hold glyphs the map reads as other letters.
    private void Hide(FontMap map, int own)
    {
        _own = own;
        foreach (int c in Characters)
        {
            if (Given.Glyph(c) >= own)
            {
                _hidden[c] = "in place of the one the font map drew in";
            }
        }

        bool Mapped(int c) => map.Letters.ContainsKey(c) || map.Marks.ContainsKey(c) || map.Characters.ContainsKey(c) || map.Aliases.ContainsKey(c);
        var others = Characters.Where(c => c is not (>= 0xE000 and < 0xF900) && !Mapped(c) && !_hidden.ContainsKey(c)).ToList();
        if (others.Count == 0)
        {
            return;
        }

        var readings = Readings(Characters.Where(Mapped));
        foreach (int c in others)
        {
            if (readings.TryGetValue(Given.Glyph(c), out int read) && Differs(c, read))
            {
                _hidden[c] = string.Create(CultureInfo.InvariantCulture, $"the font's own code for it shows U+{read:X4}");
            }
        }

        var untrusted = others.Where(_hidden.ContainsKey).GroupBy(UnicodeText.Script).Where(s => s.Key is not ("Zyyy" or "Zinh" or "Zzzz") && s.Count() > 2).Select(s => s.Key).ToHashSet(StringComparer.Ordinal);
        foreach (int c in others)
        {
            if (untrusted.Contains(UnicodeText.Script(c)))
            {
                _hidden.TryAdd(c, "the font's codes for its script hold other letters");
            }
        }
    }

    // Which character each glyph is read as: the face's codes (none of private use), and through its substitutions.
    private Dictionary<int, int> Readings(IEnumerable<int> codes)
    {
        var readings = new Dictionary<int, int>();
        foreach (int c in codes)
        {
            if (c is not (>= 0xE000 and < 0xF900) && !_hidden.ContainsKey(c))
            {
                readings.TryAdd(Given.Glyph(c), c);
            }
        }

        var steps = LayoutClosure.Steps(FontLayout.For(Given).Substitutions);
        for (int round = 0, before = -1; round < 8 && before != readings.Count; round++)
        {
            before = readings.Count;
            foreach (var (from, to) in steps)
            {
                if (from.Length > 0 && to.Length > 0 && readings.TryGetValue(from[0], out int read))
                {
                    readings.TryAdd(to[0], read);
                }
            }
        }

        return readings;
    }

    // Whether a glyph read as one character cannot also be another: a letter of another script, a digit written otherwise, or
    // a letter or digit where the font writes a sign. An operator may be the letter it is drawn after (U+2206 and U+0394).
    private static bool Differs(int character, int read)
    {
        if (character == read)
        {
            return false;
        }

        if (Rune.IsDigit(new Rune(read)))
        {
            return character < 0x80 != read < 0x80;
        }

        string script = UnicodeText.Script(character);
        if (Rune.IsLetter(new Rune(read)) || UnicodeText.IsMark(read))
        {
            return UnicodeText.Script(read) is not ("Zyyy" or "Zinh" or "Zzzz") and var other && other != script;
        }

        return read is not (>= 0x2200 and < 0x2300) && (Rune.IsDigit(new Rune(character)) || (Rune.IsLetter(new Rune(character)) && script is not ("Zyyy" or "Zinh" or "Zzzz")));
    }

    // A letter the face knows only by its forms' own characters answers with the isolated one.
    private void PresentationForms()
    {
        foreach (int letter in _data.Letters.Keys)
        {
            if (Given.Glyph(letter) <= 0 && !_reached.ContainsKey(letter) && UnicodeText.PresentationForm(letter, 0) is { } code)
            {
                int glyph = Given.Glyph(code) is > 0 and var own ? own : _reached.GetValueOrDefault(code).Glyph;
                if (glyph > 0)
                {
                    _reached.Add(letter, (glyph, string.Create(CultureInfo.InvariantCulture, $"the font's presentation form U+{code:X4}")));
                }
            }
        }
    }

    private int? Named(string name)
    {
        if (_data.Names.TryGetValue(name, out int character))
        {
            return character;
        }

        int digits = name.StartsWith("uni", StringComparison.Ordinal) && name.Length == 7 ? 3 : name[0] == 'u' && name.Length is >= 5 and <= 7 ? 1 : 0;
        return digits > 0 && int.TryParse(name.AsSpan(digits), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out int code) && Rune.IsValid(code) ? code : null;
    }
}
