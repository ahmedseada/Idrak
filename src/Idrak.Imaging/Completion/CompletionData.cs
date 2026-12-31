// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Idrak.Imaging.Completion;

/// <summary>What a measure reads of a glyph.</summary>
internal enum MeasureKind
{
    Top, Bottom, Center, Width, Height, Advance, Bearing, Edge, Gap,
}

/// <summary>
/// A measure of a font: read from the characters it has of those named (the median; stood upright first by the lean of
/// <c>Pen</c>, where one is named), else worked out from other measures, else a share of the em.
/// </summary>
internal sealed record MeasureRule(string Name, MeasureKind Kind, int[] Characters, string? Form, (string Measure, double Factor)[] Else, double Em)
{
    public string? Pen { get; init; }

    /// <summary>The least and the most a value worked out from other measures may be, as shares of the em.</summary>
    public (double Least, double Most)? Range { get; init; }

    /// <summary>
    /// Where nothing in the font says it: how much higher it is for a pen heavier than the usual one, a share of what the
    /// named pen's level strokes are thicker by, so that small letters keep their counters open.
    /// </summary>
    public (string Pen, double Share)? Grows { get; init; }
}

/// <summary>
/// Characters that say how thick a pen is where a font has none of those it is read from: how many times the pen's
/// thickness the run of ink is that stands at <paramref name="Share"/> of theirs, from the shortest (0.5: the middle one).
/// </summary>
internal readonly record struct PenCharacters(int[] Characters, double Factor, double Share);

/// <summary>
/// A font's pen for a group of characters: which characters give its upright and level strokes, its lean and its ends;
/// else another pen's share (without its contrast, of those in <paramref name="Even"/>).
/// </summary>
internal sealed record PenRule(string Name, int[] Stem, int[] Bar, string? Form, int[] Slant, int[] Ends, (string Pen, double Factor)[] Else, string[] Even, double StemEm, double BarEm)
{
    /// <summary>Where none of <see cref="Slant"/> is in the font: the characters whose lean the pen follows once it is as much as the least, no further than the most.</summary>
    public (int[] Characters, double Least, double Most)? Follow { get; init; }

    /// <summary>The characters its upright strokes are read from where the font has none of <see cref="Stem"/>: the first of these the font has any of.</summary>
    public PenCharacters[] StemElse { get; init; } = [];

    /// <summary>The thickest its strokes are drawn, shares of the em, where the font has nothing to read them from: heavier ones close the letters' counters.</summary>
    public (double Stem, double Bar) Most { get; init; } = (1, 1);

    /// <summary>The same for its level strokes.</summary>
    public PenCharacters[] BarElse { get; init; } = [];

    /// <summary>
    /// Of the pens of <see cref="Else"/>, those whose broadest stroke, whichever way they write it, is this one's upright one,
    /// and how broad its level one is then against it: they do not tell.
    /// </summary>
    public (string Pen, double Level)[] Broad { get; init; } = [];
}

/// <summary>A font's dot for a group of characters: the characters whose smallest piece is one, else another dot, else a share of a pen.</summary>
internal sealed record DotRule(string Name, int[] Characters, string? Form, string[] Else, string Pen, double Size);

/// <summary>
/// The page a glyph is drawn on in the data: heights written in its own numbers and where they lie in the font (by
/// measure, straight between), how wide a unit is, the pen and dot used, whether the numbers say where the ink ends
/// (<paramref name="Inset"/>: the pen's middle runs half a pen inside) or where the pen's middle runs, and the widths of
/// characters drawn on it (compared with the font's own to widen or narrow what is drawn).
/// </summary>
internal sealed record GridRule(string Name, (double At, string Measure)[] Heights, string Unit, double UnitOf, string Pen, string Dot, bool Inset, string Bearing,
    (int Character, double Width)[] Widths);

/// <summary>
/// Something drawn: a path with a share of the pen (or filled), or a dot; a dot with a path is that filled shape as large
/// as the dot, the path in hundredths of the dot's height from the point it stands on.
/// </summary>
internal sealed record DrawnItem(PenPath? Path, double Pen, StrokeEnd? Start, StrokeEnd? End, bool Fill, bool Dot, Vec At, MeasureKind Rest, double Size);

/// <summary>What a part of a composed glyph is lined up by.</summary>
internal enum PartPlace
{
    After, Center, Left, Right, Stay,
}

/// <summary>One part of a composed glyph: a character's glyph (scaled, turned, mirrored), or strokes drawn over the parts before it.</summary>
internal sealed record GlyphPart
{
    public int Character { get; init; } = -1;

    public string? Form { get; init; }

    public double Size { get; init; } = 1;

    /// <summary>The pen the part ends up with, a share of the font's (0: as scaling leaves it, evened half way).</summary>
    public double Pen { get; init; }

    public int Turn { get; init; }

    public bool FlipX { get; init; }

    public bool FlipY { get; init; }

    /// <summary>The largest piece alone (an i without its dot).</summary>
    public bool Body { get; init; }

    /// <summary>All but the largest piece (a letter's accent alone).</summary>
    public bool Rest { get; init; }

    public PartPlace X { get; init; } = PartPlace.Stay;

    /// <summary>Which of the part's lines goes where: its top, bottom or middle on a measure (times a factor); null: where it is.</summary>
    public (MeasureKind Line, string Measure, double Factor)? Y { get; init; }

    /// <summary>The least space between the ink before it and its own, for a part that stands after another (in strokes of the pen, and thousandths of the em); null: as their advances say.</summary>
    public (double Strokes, double Em)? Gap { get; init; }

    /// <summary>The most of a measure the part's ink may be high: a taller one is made smaller; null: as it is.</summary>
    public (double Share, string Measure)? Most { get; init; }

    public double Dx { get; init; }

    public double Dy { get; init; }

    /// <summary>Strokes drawn over the parts before, in their ink's box (0 to 1000 each way) or, <see cref="Tall"/>, by its height both ways from its middle.</summary>
    public DrawnItem[] Items { get; init; } = [];

    public bool Tall { get; init; }

    public bool IsDrawn => Character < 0;
}

/// <summary>How wide a blank glyph is: a share of the em, or as wide as a character (times a factor).</summary>
internal readonly record struct BlankWidth(double Em, int Of, double Factor);

/// <summary>One way to make a character's glyph.</summary>
internal sealed record GlyphRecipe
{
    /// <summary>A character that looks the same: its glyph answers for this one too (-1: none).</summary>
    public int Same { get; init; } = -1;

    public BlankWidth? Blank { get; init; }

    /// <summary>The page it is drawn on, for a drawn glyph (null: put together from parts).</summary>
    public string? Grid { get; init; }

    public double Width { get; init; }

    public DrawnItem[] Items { get; init; } = [];

    public GlyphPart[] Parts { get; init; } = [];

    /// <summary>Whether the parts stand one after the other.</summary>
    public bool Row { get; init; }

    /// <summary>The space left and right of the ink, in the font's own bearings (null: the page's, or the first part's advance).</summary>
    public (double Left, double Right)? Sides { get; init; }

    /// <summary>The advance as a share of the em (0: from the ink).</summary>
    public double Advance { get; init; }

    public bool IsDrawn => Grid is not null;
}

/// <summary>One joining form of a letter's shape without its dots: its strokes, and where what sits above, below or elsewhere on it goes.</summary>
internal sealed record SkeletonForm(string Grid, double Width, DrawnItem[] Items, IReadOnlyDictionary<string, Vec> Places, bool JoinsLeft, bool JoinsRight);

/// <summary>A letter's shape without its dots, shared by the letters written on it: its forms, how many pieces it has, and where marks go on a ligature's parts.</summary>
internal sealed record Skeleton(string Name, IReadOnlyDictionary<string, SkeletonForm> Forms, IReadOnlyDictionary<string, int> Pieces);

/// <summary>
/// What is written on a skeleton: dots in rows, or a mark's glyph, or strokes, on one side of it, in all its forms or in
/// some. A stroke written beside the letter's own top stroke runs along that one, as the font draws it.
/// </summary>
internal sealed record Attachment(string Name, bool Below, int[] Rows, int Mark, double Size, DrawnItem[] Items, string? Place, string Grid, string[]? Forms, bool Beside)
{
    /// <summary>Those of <paramref name="attachments"/> written on <paramref name="form"/>.</summary>
    public static Attachment[] On(Attachment[] attachments, string form) =>
        Array.TrueForAll(attachments, a => a.Forms is null) ? attachments : [.. attachments.Where(a => a.Forms is null || a.Forms.Contains(form))];
}

/// <summary>A joined letter: its skeleton and what is written on it.</summary>
internal sealed record JoinedLetter(int Character, Skeleton Skeleton, Attachment[] Attachments);

/// <summary>A ligature the text needs: its components, its shape and what is written on it, the feature that makes it and its own characters.</summary>
internal sealed record RequiredLigature(int[] Components, Skeleton Skeleton, Attachment[] Attachments, string Feature, IReadOnlyDictionary<string, int> Codes);

/// <summary>
/// A group of characters one set of layout rules serves: its OpenType script tags, the others its marks' rules go under also
/// (a mark on a character every script uses is shaped as none of them), its letters and marks, whether it reads
/// right to left, the space between a letter and a mark (a measure, else a share of the em), the least height a mark above
/// sits at, how far from a letter's middle a mark may sit to be nearer it (a share of the letter's width), the page its
/// pen is read by, and lines of text a proof sheet shows it with.
/// </summary>
internal sealed record LayoutGroup(string Name, string[] Tags, string[] Also, HashSet<int> Letters, HashSet<int> Marks, bool RightToLeft, double Gap, string? Space, string? Floor,
    double Slide, string Page, string[] Samples);

/// <summary>
/// How missing glyphs are made, as data (JSON; <see cref="Library"/> is the library's own, and a caller's file goes over
/// it, key by key): the measures read from a font, its pens and dots, the pages glyphs are drawn on, each character's
/// recipes, the joined letters by the skeletons they share, and which marks go where. Nothing in code names a script or
/// a character.
/// </summary>
internal sealed class CompletionData
{
    /// <summary>The joining forms, in the order they are kept.</summary>
    public static readonly string[] Forms = ["isol", "init", "medi", "fina"];

    private const string ResourceName = "Idrak.Imaging.completion-glyphs.json", NamesResource = "Idrak.Imaging.glyph-names.json";

    private static readonly Lazy<CompletionData> Own = new(() =>
    {
        var data = new CompletionData();
        data.Read(Resource(ResourceName), "Idrak.Imaging/completion-glyphs.json");
        data.Read(Resource(NamesResource), "Idrak.Imaging/glyph-names.json");
        data.Check("Idrak.Imaging/completion-glyphs.json");
        return data;
    });

    private string _source = "";

    public Dictionary<string, MeasureRule> Measures { get; } = new(StringComparer.Ordinal);

    public Dictionary<string, PenRule> Pens { get; } = new(StringComparer.Ordinal);

    /// <summary>How many times a pen's usual thickness the strokes of a font of a weight (100 to 1,000) are, ascending: for a font nothing is read from.</summary>
    public (double Weight, double Times)[] Weights { get; private set; } = [];

    public Dictionary<string, DotRule> Dots { get; } = new(StringComparer.Ordinal);

    public Dictionary<string, GridRule> Grids { get; } = new(StringComparer.Ordinal);

    public Dictionary<int, GlyphRecipe[]> Glyphs { get; } = [];

    public Dictionary<string, Skeleton> Skeletons { get; } = new(StringComparer.Ordinal);

    public Dictionary<string, Attachment> Attachments { get; } = new(StringComparer.Ordinal);

    public Dictionary<int, JoinedLetter> Letters { get; } = [];

    public List<RequiredLigature> Ligatures { get; } = [];

    public List<LayoutGroup> Layouts { get; } = [];

    /// <summary>The marks written below a letter, those that touch it, and those written through it.</summary>
    public HashSet<int> MarksBelow { get; } = [];

    public HashSet<int> MarksTouching { get; } = [];

    /// <summary>The marks that sit at a letter's right (their middle this share of the ink's width from its left).</summary>
    public Dictionary<int, double> MarksAside { get; } = [];

    /// <summary>What a letter takes a mark above as: an i without its dot.</summary>
    public Dictionary<int, int> Undotted { get; } = [];

    /// <summary>A character's canonical parts where the shape is not theirs (a comma for a cedilla).</summary>
    public Dictionary<int, int[]> Decompositions { get; } = [];

    /// <summary>The character whose glyph stands for a missing one in a font that has none drawn (-1: none).</summary>
    public int Missing { get; private set; } = -1;

    /// <summary>Glyph names and the character each stands for.</summary>
    public Dictionary<string, int> Names { get; } = new(StringComparer.Ordinal);

    /// <summary>Groups of characters written equally wide, each a list of ranges tried in order for the font's own width, and the measure that stands in for it.</summary>
    public List<(HashSet<int> Characters, int[][] Like, string Else)> Widths { get; } = [];

    /// <summary>The library's data.</summary>
    public static CompletionData Library => Own.Value;

    /// <summary>The library's data with the file at <paramref name="path"/> over it, key by key.</summary>
    /// <exception cref="InvalidDataException">The file is not valid: the message names it, the key and what is valid.</exception>
    public static CompletionData With(string path)
    {
        var data = new CompletionData();
        data.Read(Resource(ResourceName), "Idrak.Imaging/completion-glyphs.json");
        data.Read(Resource(NamesResource), "Idrak.Imaging/glyph-names.json");
        data.Read(File.ReadAllBytes(path), path);
        data.Check(path);
        return data;
    }

    internal static byte[] Resource(string name)
    {
        using var stream = typeof(CompletionData).Assembly.GetManifestResourceStream(name)
            ?? throw new InvalidOperationException($"Idrak.Imaging was built without its resource {name}.");
        var bytes = new byte[stream.Length];
        stream.ReadExactly(bytes);
        return bytes;
    }

    /// <summary>The layout group whose letters or marks hold <paramref name="character"/>, or null.</summary>
    public LayoutGroup? GroupOf(int character)
    {
        foreach (var group in Layouts)
        {
            if (group.Letters.Contains(character) || group.Marks.Contains(character))
            {
                return group;
            }
        }

        return null;
    }

    private InvalidDataException Bad(string key, string what) => new($"{_source}: '{key}' {what}.");

    private void Read(byte[] utf8, string source)
    {
        _source = source;
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(utf8, new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"{source}: not valid JSON ({e.Message}).", e);
        }

        using (document)
        {
            if (document.RootElement.ValueKind != JsonValueKind.Object)
            {
                throw new InvalidDataException($"{source}: must be an object.");
            }

            foreach (var part in document.RootElement.EnumerateObject())
            {
                switch (part.Name)
                {
                    case "measures": Each(part, (k, e, w) => Measures[k] = Measure(k, e, w)); break;
                    case "pens": Each(part, (k, e, w) => Pens[k] = Pen(k, e, w)); break;
                    case "weights":
                        Weights = [.. List(part.Value, "weights").Select(o => List(o, "weights") is [var weight, var times] ? (Number(weight, "weights"), Number(times, "weights")) : throw Bad("weights", "lists [weight, times]")).OrderBy(w => w.Item1)];
                        Need(Weights.All(w => w.Weight > 0 && w.Times > 0), "weights", "holds a weight or a share that is not more than 0");
                        break;
                    case "dots": Each(part, (k, e, w) => Dots[k] = Dot(k, e, w)); break;
                    case "grids": Each(part, (k, e, w) => Grids[k] = Grid(k, e, w)); break;
                    case "glyphs":
                        Each(part, (k, e, w) => Glyphs[Character(k, w)] = Recipes(e, w));
                        break;
                    case "skeletons":
                        Each(part, (k, e, w) => Skeletons[k] = ReadSkeleton(k, e, w));
                        break;
                    case "attachments": Each(part, (k, e, w) => Attachments[k] = ReadAttachment(k, e, w)); break;
                    case "letters": Each(part, (k, e, w) => { int c = Character(k, w); Letters[c] = Letter(c, Text(e, w), w); }); break;
                    case "ligatures": Each(part, ReadLigature); break;
                    case "layouts": Each(part, ReadLayout); break;
                    case "marks-below": MarksBelow.UnionWith(Characters(part.Value, part.Name)); break;
                    case "marks-touching": MarksTouching.UnionWith(Characters(part.Value, part.Name)); break;
                    case "marks-aside": Each(part, (k, e, w) => MarksAside[Character(k, w)] = Number(e, w)); break;
                    case "undotted": Each(part, (k, e, w) => Undotted[Character(k, w)] = Character(Text(e, w), w)); break;
                    case "decompositions": Each(part, (k, e, w) => Decompositions[Character(k, w)] = Characters(e, w)); break;
                    case "names": Each(part, (k, e, w) => Names[k] = Character(Text(e, w), w)); break;
                    case "missing": Missing = Character(Text(part.Value, part.Name), part.Name); break;
                    case "widths":
                        foreach (var e in List(part.Value, part.Name))
                        {
                            var like = List(Member(e, "like", part.Name), "widths.like").Select(l => Characters(l, "widths.like")).ToArray();
                            Widths.Add(([.. Characters(Member(e, "characters", part.Name), "widths.characters")], like, Text(Member(e, "else", part.Name), "widths.else")));
                        }

                        break;
                    default:
                        throw Bad(part.Name, "is not a key of glyph data (valid: measures, pens, dots, grids, glyphs, skeletons, attachments, letters, ligatures, layouts, marks-below, marks-touching, marks-aside, undotted, decompositions, names, missing, widths)");
                }
            }
        }
    }

    // Every name one part of the data gives another exists: found when the data is read, not when a font needs it.
    private void Check(string source)
    {
        _source = source;
        foreach (var m in Measures.Values)
        {
            Need(m.Pen is null || Pens.ContainsKey(m.Pen), $"measures.{m.Name}", $"names the pen {m.Pen}, which there is not");
            foreach (var (other, _) in m.Else)
            {
                NeedMeasure(other, $"measures.{m.Name}");
            }
        }

        foreach (var p in Pens.Values)
        {
            foreach (string other in p.Else.Select(o => o.Pen).Concat(p.Even).Concat(p.Broad.Select(b => b.Pen)))
            {
                Need(Pens.ContainsKey(other), $"pens.{p.Name}", $"names the pen {other}, which there is not");
            }
        }

        foreach (var d in Dots.Values)
        {
            Need(Pens.ContainsKey(d.Pen) && d.Else.All(Dots.ContainsKey), $"dots.{d.Name}", "names a pen or a dot there is not");
        }

        foreach (var g in Grids.Values)
        {
            Need(Pens.ContainsKey(g.Pen) && Dots.ContainsKey(g.Dot), $"grids.{g.Name}", "names a pen or a dot there is not");
            NeedMeasure(g.Unit, $"grids.{g.Name}");
            NeedMeasure(g.Bearing, $"grids.{g.Name}");
            foreach (var (_, measure) in g.Heights)
            {
                NeedMeasure(measure, $"grids.{g.Name}");
            }
        }

        foreach (var (c, recipes) in Glyphs)
        {
            foreach (var r in recipes)
            {
                string key = string.Create(CultureInfo.InvariantCulture, $"glyphs.U+{c:X4}");
                Need(r.Grid is null || Grids.ContainsKey(r.Grid), key, $"is drawn on the grid {r.Grid}, which there is not");
                foreach (var p in r.Parts)
                {
                    if (p.Y is { } y)
                    {
                        NeedMeasure(y.Measure, key);
                    }
                }
            }
        }

        foreach (var s in Skeletons.Values)
        {
            Need(s.Forms.Values.All(f => Grids.ContainsKey(f.Grid)), $"skeletons.{s.Name}", "is drawn on a grid there is not");
        }

        Need(Attachments.Values.All(a => Grids.ContainsKey(a.Grid)), "attachments", "are drawn on a grid there is not");
        foreach (var w in Widths)
        {
            NeedMeasure(w.Else, "widths");
        }

        foreach (var l in Layouts)
        {
            Need(Grids.ContainsKey(l.Page), $"layouts.{l.Name}", $"reads its pen on the grid {l.Page}, which there is not");
            foreach (string? measure in (string?[])[l.Floor, l.Space])
            {
                if (measure is not null)
                {
                    NeedMeasure(measure, $"layouts.{l.Name}");
                }
            }
        }
    }

    private void NeedMeasure(string name, string key) => Need(name is "baseline" or "em" || Measures.ContainsKey(name), key, $"names the measure {name}, which there is not");

    private void Need(bool ok, string key, string what)
    {
        if (!ok)
        {
            throw Bad(key, what);
        }
    }

    private void Each(JsonProperty part, Action<string, JsonElement, string> read)
    {
        if (part.Value.ValueKind != JsonValueKind.Object)
        {
            throw Bad(part.Name, "must be an object");
        }

        foreach (var item in part.Value.EnumerateObject())
        {
            read(item.Name, item.Value, $"{part.Name}.{item.Name}");
        }
    }

    private IEnumerable<JsonProperty> Members(JsonElement e, string where) => e.ValueKind == JsonValueKind.Object ? e.EnumerateObject() : throw Bad(where, $"has {e.GetRawText()} where an object belongs");

    private JsonElement Member(JsonElement e, string name, string where) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var value) ? value : throw Bad(where, $"needs {name}");

    private List<JsonElement> List(JsonElement e, string where) => e.ValueKind == JsonValueKind.Array ? [.. e.EnumerateArray()] : throw Bad(where, "must be a list");

    private string Text(JsonElement e, string where) => e.ValueKind == JsonValueKind.String ? e.GetString()! : throw Bad(where, "must be a text");

    private double Number(JsonElement e, string where) => e.ValueKind == JsonValueKind.Number ? e.GetDouble() : throw Bad(where, "must be a number");

    // Adds what an item writes: one character, U+XXXX, or a range U+XXXX..U+YYYY; false when it is none of them.
    private static bool TryCharacters(string text, List<int> into)
    {
        if (Rune.TryGetRuneAt(text, 0, out var rune) && text.Length == rune.Utf16SequenceLength)
        {
            into.Add(rune.Value);
            return true;
        }

        int dots = text.IndexOf("..", StringComparison.Ordinal);
        if (!FontMap.TryCodePoint(dots < 0 ? text : text[..dots], out int from) || !FontMap.TryCodePoint(dots < 0 ? text : text[(dots + 2)..], out int to) || to < from)
        {
            return false;
        }

        into.AddRange(Enumerable.Range(from, to - from + 1).Where(Rune.IsValid));
        return Rune.IsValid(from);
    }

    private int Character(string text, string where)
    {
        var one = new List<int>(1);
        return TryCharacters(text, one) && one.Count == 1 ? one[0] : throw Bad(where, $"needs one character (itself or U+XXXX), not '{text}'");
    }

    private int[] Characters(JsonElement e, string where)
    {
        var characters = new List<int>();
        foreach (var item in List(e, where))
        {
            if (!TryCharacters(Text(item, where), characters))
            {
                throw Bad(where, $"holds '{item.GetString()}': each item is one character, U+XXXX or a range U+XXXX..U+YYYY");
            }
        }

        return [.. characters];
    }

    private (string Name, double Factor)[] Others(JsonElement e, string where) =>
        [.. List(e, where).Select(o => List(o, where) is [var name, var factor] ? (Text(name, where), Number(factor, where)) : throw Bad(where, "lists others as [name, factor]"))];

    private MeasureKind Kind(string text, string where) => text switch
    {
        "top" => MeasureKind.Top,
        "bottom" => MeasureKind.Bottom,
        "center" => MeasureKind.Center,
        "width" => MeasureKind.Width,
        "height" => MeasureKind.Height,
        "advance" => MeasureKind.Advance,
        "bearing" => MeasureKind.Bearing,
        "edge" => MeasureKind.Edge,
        "gap" => MeasureKind.Gap,
        _ => throw Bad(where, $"measures top, bottom, center, width, height, advance, bearing, edge or gap, not '{text}'"),
    };

    private MeasureRule Measure(string name, JsonElement e, string where)
    {
        var rule = new MeasureRule(name, Kind(Text(Member(e, "of", where), where), where), [], null, [], 0);
        foreach (var p in Members(e, where))
        {
            rule = p.Name switch
            {
                "of" => rule,
                "characters" => rule with { Characters = Characters(p.Value, where) },
                "form" => rule with { Form = Text(p.Value, where) },
                "else" => rule with { Else = Others(p.Value, where) },
                "em" => rule with { Em = Number(p.Value, where) },
                "pen" => rule with { Pen = Text(p.Value, where) },
                "range" => rule with { Range = List(p.Value, where) is [var least, var most] ? (Number(least, where), Number(most, where)) : throw Bad(where, "gives a range as [least, most]") },
                "grows" => rule with { Grows = List(p.Value, where) is [var with, var share] ? (Text(with, where), Number(share, where)) : throw Bad(where, "gives grows as [pen, share]") },
                _ => throw Bad(where, $"has '{p.Name}' (valid: of, characters, form, else, em, pen, range, grows)"),
            };
        }

        return rule;
    }

    private PenRule Pen(string name, JsonElement e, string where)
    {
        var rule = new PenRule(name, [], [], null, [], [], [], [], 0.08, 0.08);
        foreach (var p in Members(e, where))
        {
            rule = p.Name switch
            {
                "stem" => rule with { Stem = Characters(p.Value, where) },
                "bar" => rule with { Bar = Characters(p.Value, where) },
                "stem-else" => rule with { StemElse = Strokes(p.Value, where) },
                "bar-else" => rule with { BarElse = Strokes(p.Value, where) },
                "form" => rule with { Form = Text(p.Value, where) },
                "slant" => rule with { Slant = Characters(p.Value, where) },
                "follow" => List(p.Value, where) is [var lean, var least, var most]
                    ? rule with { Follow = (Characters(lean, where), Number(least, where), Number(most, where)) } : throw Bad(where, "gives follow as [characters, least, most]"),
                "ends" => rule with { Ends = Characters(p.Value, where) },
                "else" => rule with { Else = Others(p.Value, where) },
                "even" => rule with { Even = [.. List(p.Value, where).Select(o => Text(o, where))] },
                "broad" => rule with { Broad = Others(p.Value, where) },
                "em" => List(p.Value, where) is [var stem, var bar] ? rule with { StemEm = Number(stem, where), BarEm = Number(bar, where) } : throw Bad(where, "gives em as [stem, bar]"),
                "most" => List(p.Value, where) is [var most1, var most2] ? rule with { Most = (Number(most1, where), Number(most2, where)) } : throw Bad(where, "gives most as [stem, bar]"),
                _ => throw Bad(where, $"has '{p.Name}' (valid: stem, bar, stem-else, bar-else, form, slant, follow, ends, else, even, broad, em, most)"),
            };
        }

        return rule;
    }

    // Characters a pen's strokes are read from, with how many times as thick theirs are, and which of their runs of ink tells.
    private PenCharacters[] Strokes(JsonElement e, string where) => [.. List(e, where).Select(o =>
    {
        var parts = List(o, where);
        double factor = parts.Count is 2 or 3 ? Number(parts[1], where) : 0, share = parts.Count == 3 ? Number(parts[2], where) : 0.5;
        return factor > 0 && share is >= 0 and < 1 ? new PenCharacters(Characters(parts[0], where), factor, share)
            : throw Bad(where, "lists the characters a stroke is read from as [characters, factor] or [characters, factor, share of their runs]");
    })];

    private DotRule Dot(string name, JsonElement e, string where)
    {
        var rule = new DotRule(name, [], null, [], "", 1);
        foreach (var p in Members(e, where))
        {
            rule = p.Name switch
            {
                "characters" => rule with { Characters = Characters(p.Value, where) },
                "form" => rule with { Form = Text(p.Value, where) },
                "else" => rule with { Else = [.. List(p.Value, where).Select(o => Text(o, where))] },
                "pen" => List(p.Value, where) is [var pen, var size] ? rule with { Pen = Text(pen, where), Size = Number(size, where) } : throw Bad(where, "gives pen as [pen, size]"),
                _ => throw Bad(where, $"has '{p.Name}' (valid: characters, form, else, pen)"),
            };
        }

        return rule;
    }

    private GridRule Grid(string name, JsonElement e, string where)
    {
        var rule = new GridRule(name, [], "em", 1000, "", "", true, "", []);
        foreach (var p in Members(e, where))
        {
            rule = p.Name switch
            {
                "y" => rule with { Heights = [.. List(p.Value, where).Select(o => List(o, where) is [var at, var m] ? (Number(at, where), Text(m, where)) : throw Bad(where, "gives y as [number, measure]"))] },
                "unit" => List(p.Value, where) is [var m, var of] ? rule with { Unit = Text(m, where), UnitOf = Number(of, where) } : throw Bad(where, "gives unit as [measure, number]"),
                "pen" => rule with { Pen = Text(p.Value, where) },
                "dot" => rule with { Dot = Text(p.Value, where) },
                "inset" => rule with { Inset = p.Value.ValueKind == JsonValueKind.True },
                "bearing" => rule with { Bearing = Text(p.Value, where) },
                "widths" => rule with { Widths = [.. Members(p.Value, where).Select(o => (Character(o.Name, where), Number(o.Value, where)))] },
                _ => throw Bad(where, $"has '{p.Name}' (valid: y, unit, pen, dot, inset, bearing, widths)"),
            };
        }

        return rule.Heights.Length > 0 ? rule : throw Bad(where, "needs y: at least one [number, measure]");
    }

    private GlyphRecipe[] Recipes(JsonElement e, string where) =>
        e.ValueKind == JsonValueKind.Array ? [.. e.EnumerateArray().Select(r => Recipe(r, where))] : [Recipe(e, where)];

    private GlyphRecipe Recipe(JsonElement e, string where)
    {
        if (e.ValueKind == JsonValueKind.String)
        {
            return new GlyphRecipe { Same = Character(e.GetString()!, where) };
        }

        if (e.ValueKind != JsonValueKind.Object)
        {
            throw Bad(where, "is a character that looks the same, or an object");
        }

        var recipe = new GlyphRecipe();
        foreach (var p in Members(e, where))
        {
            recipe = p.Name switch
            {
                "blank" => recipe with { Blank = Blank(p.Value, where) },
                "g" => recipe with { Grid = Text(p.Value, where) },
                "w" => recipe with { Width = Number(p.Value, where) },
                "d" => recipe with { Items = Items(p.Value, where) },
                "parts" => recipe with { Parts = [.. List(p.Value, where).Select(o => Part(o, where))] },
                "row" => recipe with { Row = p.Value.ValueKind == JsonValueKind.True },
                "s" => List(p.Value, where) is [var l, var r] ? recipe with { Sides = (Number(l, where), Number(r, where)) } : throw Bad(where, "gives s as [left, right]"),
                "em" => recipe with { Advance = Number(p.Value, where) },
                _ => throw Bad(where, $"has '{p.Name}' (valid: blank, g, w, d, parts, row, s, em)"),
            };
        }

        return recipe.Blank is not null || recipe.Parts.Length > 0 || (recipe.Grid is not null && recipe.Items.Length > 0) ? recipe
            : throw Bad(where, "needs blank, parts, or g and d");
    }

    private BlankWidth Blank(JsonElement e, string where)
    {
        if (e.ValueKind == JsonValueKind.Number)
        {
            return new BlankWidth(e.GetDouble(), -1, 0);
        }

        return List(e, where) is [var c, var f] ? new BlankWidth(0, Character(Text(c, where), where), Number(f, where)) : throw Bad(where, "gives blank as a share of the em, or [character, factor]");
    }

    private DrawnItem[] Items(JsonElement e, string where)
    {
        if (e.ValueKind != JsonValueKind.Array)
        {
            return [Item(e, where)];
        }

        return [.. e.EnumerateArray().Select(o => Item(o, where))];
    }

    private DrawnItem Item(JsonElement e, string where)
    {
        if (e.ValueKind == JsonValueKind.String)
        {
            return new DrawnItem(Path(e.GetString()!, where), 1, null, null, false, false, default, default, 1);
        }

        var item = new DrawnItem(null, 1, null, null, false, false, default, MeasureKind.Center, 1);
        foreach (var p in Members(e, where))
        {
            item = p.Name switch
            {
                "d" => item with { Path = Path(Text(p.Value, where), where) },
                "pen" => item with { Pen = Number(p.Value, where) },
                "ends" => item with { Start = End(p.Value, where), End = End(p.Value, where) },
                "start" => item with { Start = End(p.Value, where) },
                "end" => item with { End = End(p.Value, where) },
                "fill" => item with { Fill = p.Value.ValueKind == JsonValueKind.True },
                "dot" => List(p.Value, where) is [var x, var y] ? item with { Dot = true, At = new Vec(Number(x, where), Number(y, where)) } : throw Bad(where, "gives dot as [x, y]"),
                "at" => item with { Rest = Kind(Text(p.Value, where), where) },
                "size" => item with { Size = Number(p.Value, where) },
                _ => throw Bad(where, $"has '{p.Name}' (valid: d, pen, ends, start, end, fill, dot, at, size)"),
            };
        }

        return item.Path is not null || item.Dot ? item : throw Bad(where, "needs d (a path) or dot");
    }

    private StrokeEnd End(JsonElement e, string where) => Text(e, where) switch
    {
        "flat" => StrokeEnd.Flat, "round" => StrokeEnd.Round, "butt" => StrokeEnd.Butt, "upright" => StrokeEnd.Upright,
        var t => throw Bad(where, $"ends a stroke flat, round, butt or upright, not '{t}'"),
    };

    private GlyphPart Part(JsonElement e, string where)
    {
        if (e.ValueKind == JsonValueKind.String)
        {
            return new GlyphPart { Character = Character(e.GetString()!, where) };
        }

        var part = new GlyphPart();
        foreach (var p in Members(e, where))
        {
            part = p.Name switch
            {
                "c" => part with { Character = Character(Text(p.Value, where), where) },
                "form" => part with { Form = Text(p.Value, where) },
                "size" => part with { Size = Number(p.Value, where) },
                "pen" => part with { Pen = Number(p.Value, where) },
                "turn" => part with { Turn = (int)Number(p.Value, where) is var t && t % 90 == 0 ? (t % 360 + 360) % 360 : throw Bad(where, "turns by quarters") },
                "flip" => part with { FlipX = Text(p.Value, where).Contains('x'), FlipY = Text(p.Value, where).Contains('y') },
                "body" => part with { Body = p.Value.ValueKind == JsonValueKind.True },
                "rest" => part with { Rest = p.Value.ValueKind == JsonValueKind.True },
                "x" => part with
                {
                    X = Text(p.Value, where) switch
                    {
                        "after" => PartPlace.After, "center" => PartPlace.Center, "left" => PartPlace.Left, "right" => PartPlace.Right,
                        var t => throw Bad(where, $"lines a part up after, center, left or right, not '{t}'"),
                    },
                },
                "y" => part with
                {
                    Y = List(p.Value, where) is [var line, var measure, .. var more]
                        ? (Kind(Text(line, where), where), Text(measure, where), more.Count > 0 ? Number(more[0], where) : 1)
                        : throw Bad(where, "gives y as [top, bottom or center, measure, factor]"),
                },
                "gap" => part with { Gap = List(p.Value, where) is [var strokes, var em] ? (Number(strokes, where), Number(em, where)) : throw Bad(where, "gives a gap as [strokes, thousandths of the em]") },
                "most" => part with { Most = List(p.Value, where) is [var share, var of] ? (Number(share, where), Text(of, where)) : throw Bad(where, "gives the most as [share, measure]") },
                "dx" => part with { Dx = Number(p.Value, where) },
                "dy" => part with { Dy = Number(p.Value, where) },
                "d" => part with { Items = Items(p.Value, where) },
                "tall" => part with { Tall = p.Value.ValueKind == JsonValueKind.True },
                _ => throw Bad(where, $"has '{p.Name}' (valid: c, form, size, pen, turn, flip, body, rest, x, y, gap, most, dx, dy, d, tall)"),
            };
        }

        return part.Character >= 0 || part.Items.Length > 0 ? part : throw Bad(where, "a part needs c (a character) or d (strokes)");
    }

    private Skeleton ReadSkeleton(string name, JsonElement e, string where)
    {
        var forms = new Dictionary<string, SkeletonForm>(StringComparer.Ordinal);
        var pieces = new Dictionary<string, int>(StringComparer.Ordinal);
        string grid = "";
        if (e.ValueKind == JsonValueKind.Object && e.TryGetProperty("g", out var g))
        {
            grid = Text(g, where);
        }

        foreach (var p in Members(e, where))
        {
            if (p.Name == "g")
            {
                continue;
            }

            if (Array.IndexOf(Forms, p.Name) < 0)
            {
                throw Bad(where, $"has '{p.Name}' (valid: g, {string.Join(", ", Forms)})");
            }

            if (p.Value.ValueKind == JsonValueKind.String)
            {
                // "NAME": that skeleton's form of the same name.
                string from = p.Value.GetString()!;
                if (!Skeletons.TryGetValue(from, out var other) || !other.Forms.TryGetValue(p.Name, out var same))
                {
                    throw Bad($"{where}.{p.Name}", $"takes the form of {from}, which there is not (skeletons are read in order)");
                }

                forms[p.Name] = same;
                pieces[p.Name] = other.Pieces.GetValueOrDefault(p.Name, 1);
                continue;
            }

            var places = new Dictionary<string, Vec>(StringComparer.Ordinal);
            double width = 0;
            DrawnItem[] items = [];
            int count = 1;
            foreach (var q in Members(p.Value, where))
            {
                switch (q.Name)
                {
                    case "w": width = Number(q.Value, where); break;
                    case "d": items = Items(q.Value, where); break;
                    case "pieces": count = (int)Number(q.Value, where); break;
                    default:
                        places[q.Name] = List(q.Value, where) is [var x, var y] ? new Vec(Number(x, where), Number(y, where)) : throw Bad($"{where}.{p.Name}.{q.Name}", "gives a place as [x, y]");
                        break;
                }
            }

            forms[p.Name] = new SkeletonForm(grid, width, items, places, p.Name is "init" or "medi", p.Name is "medi" or "fina");
            pieces[p.Name] = count;
        }

        return forms.Count > 0 ? new Skeleton(name, forms, pieces) : throw Bad(where, "needs at least one form");
    }

    private Attachment ReadAttachment(string name, JsonElement e, string where)
    {
        var a = new Attachment(name, false, [], -1, 1, [], null, "", null, false);
        foreach (var p in Members(e, where))
        {
            a = p.Name switch
            {
                "below" => a with { Below = p.Value.ValueKind == JsonValueKind.True },
                "dots" => a with { Rows = [.. List(p.Value, where).Select(o => (int)Number(o, where))] },
                "mark" => a with { Mark = Character(Text(p.Value, where), where) },
                "size" => a with { Size = Number(p.Value, where) },
                "d" => a with { Items = Items(p.Value, where) },
                "place" => a with { Place = Text(p.Value, where) },
                "g" => a with { Grid = Text(p.Value, where) },
                "beside" => a with { Beside = p.Value.ValueKind == JsonValueKind.True },
                "forms" => a with { Forms = [.. List(p.Value, where).Select(o => Array.IndexOf(Forms, Text(o, where)) >= 0 ? o.GetString()! : throw Bad(where, $"names forms of {string.Join(", ", Forms)}"))] },
                _ => throw Bad(where, $"has '{p.Name}' (valid: below, dots, mark, size, d, place, g, beside, forms)"),
            };
        }

        return a.Rows.Length > 0 || a.Mark >= 0 || a.Items.Length > 0 ? a : throw Bad(where, "needs dots, mark or d");
    }

    private JoinedLetter Letter(int character, string text, string where)
    {
        var (skeleton, attachments) = Written(text, where);
        return new JoinedLetter(character, skeleton, attachments);
    }

    // "SKELETON ATTACHMENT ...".
    private (Skeleton Skeleton, Attachment[] Attachments) Written(string text, string where)
    {
        string[] words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 0 || !Skeletons.TryGetValue(words[0], out var skeleton))
        {
            throw Bad(where, $"names a skeleton first ('{text}'), one of {string.Join(", ", Skeletons.Keys)}");
        }

        var attachments = new Attachment[words.Length - 1];
        for (int i = 1; i < words.Length; i++)
        {
            attachments[i - 1] = Attachments.TryGetValue(words[i], out var a) ? a : throw Bad(where, $"names '{words[i]}', none of {string.Join(", ", Attachments.Keys)}");
        }

        return (skeleton, attachments);
    }

    private void ReadLigature(string key, JsonElement e, string where)
    {
        int[] components = [.. key.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(c => Character(c, where))];
        if (components.Length < 2)
        {
            throw Bad(where, "names its components, at least two characters");
        }

        var (skeleton, attachments) = Written(Text(Member(e, "shape", where), where), where);
        string feature = Text(Member(e, "feature", where), where);
        var codes = new Dictionary<string, int>(StringComparer.Ordinal);
        if (e.TryGetProperty("codes", out var c))
        {
            foreach (var p in Members(c, where))
            {
                codes[p.Name] = Character(Text(p.Value, where), where);
            }
        }

        Ligatures.RemoveAll(l => l.Components.AsSpan().SequenceEqual(components));
        Ligatures.Add(new RequiredLigature(components, skeleton, attachments, feature.Length == 4 ? feature : throw Bad(where, "names a feature of four characters"), codes));
    }

    private void ReadLayout(string name, JsonElement e, string where)
    {
        string[] tags = [], also = [];
        HashSet<int> letters = [], marks = [];
        bool rtl = false;
        double gap = 0.05, slide = 0;
        string? floor = null, space = null;
        string page = "";
        string[] samples = [];
        foreach (var p in Members(e, where))
        {
            switch (p.Name)
            {
                case "tags": tags = Tags(p.Value); break;
                case "also": also = Tags(p.Value); break;
                case "letters": letters = [.. Characters(p.Value, where)]; break;
                case "marks": marks = [.. Characters(p.Value, where)]; break;
                case "rtl": rtl = p.Value.ValueKind == JsonValueKind.True; break;
                case "gap": gap = Number(p.Value, where); break;
                case "space": space = Text(p.Value, where); break;
                case "floor": floor = Text(p.Value, where); break;
                case "slide": slide = Number(p.Value, where); break;
                case "g": page = Text(p.Value, where); break;
                case "samples": samples = [.. List(p.Value, where).Select(t => Text(t, where))]; break;
                default: throw Bad(where, $"has '{p.Name}' (valid: tags, also, letters, marks, rtl, gap, space, floor, slide, g, samples)");
            }
        }

        Layouts.RemoveAll(l => l.Name == name);
        Layouts.Add(new LayoutGroup(name, tags.Length > 0 ? tags : throw Bad(where, "needs tags: the OpenType scripts it serves"), also, letters, marks, rtl, gap, space, floor, slide, page, samples));

        string[] Tags(JsonElement list) => [.. List(list, where).Select(t => Text(t, where) is { Length: 4 } tag ? tag : throw Bad(where, "names OpenType script tags of four characters"))];
    }

    // A path: M x y, L x y ..., C x y x y x y ..., R x y ... (a smooth curve through the points, from the last one), Z, and
    // E cx cy rx ry (an ellipse). Numbers between spaces; a letter needs none around it.
    private PenPath Path(string text, string where)
    {
        var words = Words(text);
        var edges = new List<Edge>();
        Vec start = default, at = default;
        bool closed = false, begun = false;
        int i = 0;
        double Next()
        {
            return i < words.Count && double.TryParse(words[i], NumberStyles.Float, CultureInfo.InvariantCulture, out double v) ? Passed(v)
                : throw Bad(where, $"has a path '{text}' that wants a number at word {i + 1}");
        }

        double Passed(double v)
        {
            i++;
            return v;
        }

        Vec Point()
        {
            double x = Next();
            return new Vec(x, Next());
        }

        bool More() => i < words.Count && !char.IsAsciiLetter(words[i][0]);

        while (i < words.Count)
        {
            string op = words[i++];
            if (op == "E")
            {
                var centre = Point();
                var radii = Point();
                var ring = GlyphShape.Ellipse(centre, radii.X, radii.Y).Contours[0];
                return new PenPath(ring.Start, ring.Edges, true);
            }

            if (op == "M" || !begun)
            {
                if (op != "M" || begun)
                {
                    throw Bad(where, $"has a path '{text}': it starts with one M (or is one E)");
                }

                start = at = Point();
                begun = true;
                continue;
            }

            switch (op)
            {
                case "L":
                    while (More())
                    {
                        edges.Add(Edge.Line(at = Point()));
                    }

                    break;
                case "C":
                    while (More())
                    {
                        Vec c1 = Point(), c2 = Point();
                        edges.Add(Edge.Cubic(c1, c2, at = Point()));
                    }

                    break;
                case "R":
                {
                    var through = new List<Vec> { at };
                    while (More())
                    {
                        through.Add(Point());
                    }

                    for (int k = 0; k + 1 < through.Count; k++)
                    {
                        Vec p0 = through[Math.Max(0, k - 1)], p1 = through[k], p2 = through[k + 1], p3 = through[Math.Min(through.Count - 1, k + 2)];
                        edges.Add(Edge.Cubic(p1 + (p2 - p0) * (1.0 / 6), p2 - (p3 - p1) * (1.0 / 6), p2));
                    }

                    at = through[^1];
                    break;
                }

                case "Z":
                    closed = true;
                    break;
                default:
                    throw Bad(where, $"has a path '{text}' with '{op}' (valid: M, L, C, R, Z, or one E)");
            }
        }

        return new PenPath(start, edges, closed);
    }

    private static List<string> Words(string path)
    {
        var words = new List<string>();
        for (int i = 0; i < path.Length;)
        {
            if (path[i] is ' ' or ',')
            {
                i++;
                continue;
            }

            int end = i + 1;
            if (!char.IsAsciiLetter(path[i]))
            {
                while (end < path.Length && path[end] is not (' ' or ',') && !char.IsAsciiLetter(path[end]))
                {
                    end++;
                }
            }

            words.Add(path[i..end]);
            i = end;
        }

        return words;
    }
}
