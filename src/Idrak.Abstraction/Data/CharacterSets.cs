// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace Idrak.Abstraction.Data;

/// <summary>
/// One thing a character set holds: a character (or the letters of a ligature, or marks written together) in a joining
/// form, what a sheet prints to say what to write, and what helps to place it.
/// </summary>
/// <param name="Text">What is written, as its characters in logical order.</param>
/// <param name="Form">Its joining form as data ("isol", "init", "medi", "fina"), or null for none.</param>
public sealed record CharacterSetItem(string Text, string? Form)
{
    /// <summary>What is written, as its characters in logical order.</summary>
    public string Text { get; init; } = string.IsNullOrEmpty(Text) ? throw new ArgumentException("A character set's item needs its text.", nameof(Text)) : Text;

    /// <summary>What a sheet prints to say what to write (the character as it looks in its form); the text itself unless given.</summary>
    public string Label { get; init; } = Text;

    /// <summary>A word that tells look-alikes apart (for 0: "zero"), or null.</summary>
    public string? Note { get; init; }

    /// <summary>The sides, "left" and "right", where its stroke runs on into a neighbour (a joined form's); empty for none.</summary>
    public IReadOnlyList<string> Joins { get; init; } = [];

    /// <summary>
    /// The faint shape it is written on, as strokes in shares of the em around the middle of the baseline (x to the right,
    /// y up), so the place of a mark that stands on a letter is known; empty for none.
    /// </summary>
    public IReadOnlyList<ShapePath> Carrier { get; init; } = [];

    /// <summary>"U+0628 init": its code points and form, for messages where the character itself may not show.</summary>
    public string Codes => string.Join('+', Text.EnumerateRunes().Select(r => $"U+{r.Value:X4}")) + (Form is null ? "" : " " + Form);

    /// <summary>"'text' (form)".</summary>
    public override string ToString() => $"'{Text}'{(Form is null ? "" : $" ({Form})")}";
}

/// <summary>
/// A list of characters as data: the digits of a script, its letters in their joining forms with the ligatures they need, its
/// marks and their combinations, punctuation, signs. A glyph sheet asks a hand to write them (<see cref="Items"/>), a font
/// is completed with them and checked for them (<see cref="CodePoints"/>, <see cref="LackedBy"/>). Read from JSON
/// (<see cref="Parse"/>), an object of these keys:
/// <list type="table">
/// <item><term>name</term><description>the set's name (required).</description></item>
/// <item><term>summary</term><description>one line for listings.</description></item>
/// <item><term>code</term><description>a number from 1 to 255 that stands for the set where its name does not fit (a filled sheet's page
/// mark names its sets by it, so the sheet is read without being told which); 0, the default: none, and the reader is told the set.</description></item>
/// <item><term>rightToLeft</term><description>whether its cells run from the right (false).</description></item>
/// <item><term>forms</term><description>how each joining form is shown and joins: {"init": {"label": "{0}-", "joins": ["left"]}}: the label's
/// {0} is the text, joins the sides where the stroke runs on.</description></item>
/// <item><term>carriers</term><description>faint shapes marks are written on, by name: {"stand": {"width": 0.05, "strokes": [[[x, y], [x, y], ...], ...]}}
/// in shares of the em around the middle of the baseline, y up.</description></item>
/// <item><term>notes</term><description>words that tell look-alikes apart: {"0": "zero"}.</description></item>
/// <item><term>sets</term><description>registered sets it is made of, by name (["latin-digits", "latin-letters"]): their items first,
/// in order, each thing once.</description></item>
/// <item><term>groups</term><description>the characters in order (required, unless there are sets): [{"characters": ["U+0030..U+0039", "a", "U+0644 U+0627"], "forms": ["isol", "fina"],
/// "label": "{0}", "carrier": "stand"}]. A character is a code point U+XXXX, several between spaces for one written thing, a range
/// U+XXXX..U+XXXX of separate characters, or the characters themselves; forms: the forms each is asked in, in order
/// (none: no form).</description></item>
/// </list>
/// Unknown keys and bad values are refused, naming the source, the key and what is valid. Nothing here names a script: a
/// new one is a new file. Register one with <see cref="CharacterSets.Register"/>.
/// </summary>
public sealed class CharacterSet : IKind
{
    private static readonly string[] TopKeys = ["name", "summary", "code", "rightToLeft", "forms", "carriers", "notes", "sets", "groups"];
    private static readonly string[] FormKeys = ["label", "joins"];
    private static readonly string[] CarrierKeys = ["width", "strokes"];
    private static readonly string[] GroupKeys = ["characters", "forms", "label", "carrier"];
    private static readonly string[] Sides = ["left", "right"];

    // The most characters one range or one set may ask for.
    private const int MostItems = 65_536;

    private int[]? _codePoints;

    private CharacterSet(string source) => Source = source;

    /// <inheritdoc/>
    public string Name { get; private set; } = "";

    /// <inheritdoc/>
    public string Summary { get; private set; } = "";

    /// <summary>The number (1 to 255) that stands for the set in a sheet's page mark; 0 for none.</summary>
    public int Code { get; private set; }

    /// <summary>Whether its cells run from the right.</summary>
    public bool RightToLeft { get; private set; }

    /// <summary>What it asks to write, in order: each character in each of its forms.</summary>
    public IReadOnlyList<CharacterSetItem> Items { get; private set; } = [];

    /// <summary>Every character its items are written with (code points), each once, in code point order: what a font that has the set has.</summary>
    public IReadOnlyList<int> CodePoints => _codePoints ??= CodePointsOf(Items);

    /// <summary>Where it was read from (a file's path, or a resource's name).</summary>
    public string Source { get; }

    /// <inheritdoc/>
    public override string ToString() => $"{Name} ({Items.Count})";

    /// <summary>The characters of the set (<see cref="CodePoints"/>) <paramref name="face"/> has no glyph for, in order.</summary>
    public IReadOnlyList<int> LackedBy(IFontFace face)
    {
        ArgumentNullException.ThrowIfNull(face);
        return [.. CodePoints.Where(c => face.Glyph(c) <= 0)];
    }

    /// <summary>Reads the set file at <paramref name="path"/>: JSON as <see cref="Parse"/> reads it, or plain text as <see cref="FromText"/> does (a file whose first character is not '{').</summary>
    /// <exception cref="InvalidDataException">The file is not a valid set: the message names it, the key and what is valid.</exception>
    public static CharacterSet Read(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        byte[] bytes = File.ReadAllBytes(path);
        var text = bytes.AsSpan();
        text = text.StartsWith("\uFEFF"u8) ? text[3..] : text;
        return text.TrimStart(" \t\r\n"u8).StartsWith("{"u8) ? Parse(bytes.AsMemory(bytes.Length - text.Length), path) : FromText(Path.GetFileNameWithoutExtension(path), Encoding.UTF8.GetString(text), path);
    }

    /// <summary>
    /// Every character <paramref name="text"/> is written with (code points), each once, in code point order, its spaces among
    /// them; line ends and other control characters are not: what a font needs to set the text.
    /// </summary>
    public static IReadOnlyList<int> CodePointsOf(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return Sorted(text.EnumerateRunes().Where(r => !Rune.IsControl(r)).Select(r => r.Value));
    }

    internal static int[] CodePointsOf(IEnumerable<CharacterSetItem> items) => Sorted(items.SelectMany(i => i.Text.EnumerateRunes()).Select(r => r.Value));

    private static int[] Sorted(IEnumerable<int> codePoints)
    {
        int[] sorted = [.. codePoints.Distinct()];
        Array.Sort(sorted);
        return sorted;
    }

    // The set of a character or a range written in a list (U+XXXX, U+XXXX..U+YYYY); null when the text is neither.
    internal static CharacterSet? Written(string text)
    {
        if (!text.StartsWith("U+", StringComparison.Ordinal))
        {
            return null;
        }

        var set = new CharacterSet(text) { Name = text, Summary = text };
        set.Items = [.. set.Characters(text, "characters").Select(c => new CharacterSetItem(c, null))];
        return set;
    }

    // The set without the items `keep` refuses: itself when it keeps them all, null when it keeps none. What is left is no
    // longer the set its number stands for.
    internal CharacterSet? Where(Func<CharacterSetItem, bool> keep)
    {
        CharacterSetItem[] kept = [.. Items.Where(keep)];
        return kept.Length == Items.Count ? this : kept.Length == 0 ? null
            : new CharacterSet(Source) { Name = Name, Summary = Summary, RightToLeft = RightToLeft, Items = kept };
    }

    /// <summary>Every character <paramref name="text"/> holds, once each, in the order they first appear (white space aside): the set of what a text needs.</summary>
    /// <exception cref="InvalidDataException">The text holds no character.</exception>
    public static CharacterSet FromText(string name, string text, string source)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(text);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var items = new List<CharacterSetItem>();
        var elements = StringInfo.GetTextElementEnumerator(text);
        while (elements.MoveNext())
        {
            string element = elements.GetTextElement();
            if (!string.IsNullOrWhiteSpace(element) && !char.IsControl(element[0]) && seen.Add(element))
            {
                items.Add(new CharacterSetItem(element, null));
            }
        }

        return items.Count > 0
            ? new CharacterSet(source) { Name = name, Summary = $"the {items.Count} characters of {source}", Items = items }
            : throw new InvalidDataException($"{source}: holds no character (a character set is JSON, an object with 'groups', or plain text of the characters).");
    }

    /// <summary>Reads a set from its JSON bytes (UTF-8; comments allowed); <paramref name="source"/> names it in messages.</summary>
    /// <exception cref="InvalidDataException">The bytes are not a valid set: the message names the source, the key and what is valid.</exception>
    public static CharacterSet Parse(ReadOnlyMemory<byte> utf8, string source)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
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
            var set = new CharacterSet(source);
            set.Read(document.RootElement);
            return set;
        }
    }

    private InvalidDataException Bad(string key, string what) => new($"{Source}: '{key}' {what}.");

    private void Read(JsonElement root)
    {
        Keys(root, "", TopKeys);
        Name = root.TryGetProperty("name", out var name) ? Word(name, "name") : throw Bad("name", "is missing (every character set has a name)");
        if (Name.AsSpan().ContainsAny(",*: ") || Name.Any(char.IsControl) || Name.StartsWith('-') || Name.StartsWith("U+", StringComparison.Ordinal))
        {
            throw Bad("name", $"is '{Name}': a name holds no space, comma, colon or star and starts with neither '-' nor U+ (sets are listed SET*TIMES,U+XXXX,-SET)");
        }

        Summary = root.TryGetProperty("summary", out var summary) ? Word(summary, "summary") : Name;
        if (root.TryGetProperty("code", out var code))
        {
            Code = code.ValueKind == JsonValueKind.Number && code.TryGetInt32(out int number) && number is >= 0 and <= 255 ? number : throw Bad("code", "is a whole number from 1 to 255 (0: none)");
        }

        if (root.TryGetProperty("rightToLeft", out var rtl))
        {
            RightToLeft = rtl.ValueKind is JsonValueKind.True or JsonValueKind.False ? rtl.GetBoolean() : throw Bad("rightToLeft", "is true or false");
        }

        var forms = Forms(root);
        var carriers = Carriers(root);
        var notes = Notes(root);
        var items = new List<CharacterSetItem>();
        var seen = new HashSet<(string, string?)>();
        bool combined = root.TryGetProperty("sets", out var sets);
        if (combined)
        {
            foreach (string named in Words(sets, "sets"))
            {
                var set = CharacterSets.Find(named) ?? throw Bad("sets", $"names the set '{named}', which is not registered (registered: {string.Join(", ", CharacterSets.Names)})");
                items.AddRange(set.Items.Where(i => seen.Add((i.Text, i.Form))));
            }
        }

        int own = items.Count;
        if (!root.TryGetProperty("groups", out var groups) ? !combined : groups.ValueKind != JsonValueKind.Array)
        {
            throw Bad("groups", "is missing: a list of {\"characters\": [\"U+0030..U+0039\"], \"forms\": [...]} (or 'sets', names of the sets it is made of)");
        }

        int index = 0;
        foreach (var group in groups.ValueKind == JsonValueKind.Array ? groups.EnumerateArray() : Enumerable.Empty<JsonElement>())
        {
            string key = $"groups[{index++}]";
            Keys(group, key, GroupKeys);
            if (!group.TryGetProperty("characters", out var characters) || characters.ValueKind != JsonValueKind.Array)
            {
                throw Bad(key + ".characters", "is missing: a list of characters (\"U+0628\", \"U+0030..U+0039\", \"a\", \"U+0644 U+0627\")");
            }

            var asked = group.TryGetProperty("forms", out var formList) ? Words(formList, key + ".forms") : [];
            string? unknown = asked.FirstOrDefault(f => !forms.ContainsKey(f));
            if (unknown is not null)
            {
                throw Bad(key + ".forms", $"names the form '{unknown}', which 'forms' does not describe ({(forms.Count == 0 ? "it is empty" : string.Join(", ", forms.Keys))})");
            }

            string? label = group.TryGetProperty("label", out var labelValue) ? Label(labelValue, key + ".label") : null;
            IReadOnlyList<ShapePath> carrier = [];
            if (group.TryGetProperty("carrier", out var carrierName))
            {
                string named = Word(carrierName, key + ".carrier");
                carrier = carriers.TryGetValue(named, out var found) ? found
                    : throw Bad(key + ".carrier", $"names '{named}', which 'carriers' does not hold ({(carriers.Count == 0 ? "it is empty" : string.Join(", ", carriers.Keys))})");
            }

            foreach (var entry in characters.EnumerateArray())
            {
                foreach (string text in Characters(Word(entry, key + ".characters"), key + ".characters"))
                {
                    foreach (string? form in asked.Count == 0 ? [null] : (IEnumerable<string?>)asked)
                    {
                        if (!seen.Add((text, form)))
                        {
                            if (items.FindIndex(0, own, i => i.Text == text && i.Form == form) >= 0)
                            {
                                continue;                                      // one of its sets has it
                            }

                            throw Bad(key + ".characters", $"asks for '{text}'{(form is null ? "" : $" ({form})")} twice (how many times each is written is asked with the set, SET*TIMES)");
                        }

                        if (items.Count >= MostItems)
                        {
                            throw Bad(key + ".characters", $"asks for more than {MostItems} characters");
                        }

                        var (pattern, joins) = form is null ? ("{0}", (IReadOnlyList<string>)[]) : forms[form];
                        items.Add(new CharacterSetItem(text, form)
                        {
                            Label = (label ?? pattern).Replace("{0}", text, StringComparison.Ordinal), Joins = joins, Carrier = carrier,
                            Note = notes.GetValueOrDefault(text),
                        });
                    }
                }
            }
        }

        Items = items.Count > 0 ? items : throw Bad(combined ? "sets" : "groups", "asks for no character");
    }

    // The forms: how each is labelled, and the sides its stroke runs on.
    private Dictionary<string, (string Label, IReadOnlyList<string> Joins)> Forms(JsonElement root)
    {
        var forms = new Dictionary<string, (string, IReadOnlyList<string>)>(StringComparer.Ordinal);
        if (!root.TryGetProperty("forms", out var element))
        {
            return forms;
        }

        foreach (var form in Members(element, "forms"))
        {
            string key = "forms." + form.Name;
            if (form.Name.Length == 0 || form.Name.Any(c => char.IsWhiteSpace(c) || char.IsControl(c)))
            {
                throw Bad(key, "is not a form's name (such as isol, init, medi or fina)");
            }

            Keys(form.Value, key, FormKeys);
            var joins = form.Value.TryGetProperty("joins", out var sides) ? Words(sides, key + ".joins") : [];
            string? wrong = joins.FirstOrDefault(s => Array.IndexOf(Sides, s) < 0);
            if (wrong is not null)
            {
                throw Bad(key + ".joins", $"names the side '{wrong}' (valid: {string.Join(", ", Sides)})");
            }

            forms[form.Name] = (form.Value.TryGetProperty("label", out var label) ? Label(label, key + ".label") : "{0}", joins);
        }

        return forms;
    }

    // The carriers, each its strokes in shares of the em.
    private Dictionary<string, IReadOnlyList<ShapePath>> Carriers(JsonElement root)
    {
        var carriers = new Dictionary<string, IReadOnlyList<ShapePath>>(StringComparer.Ordinal);
        if (!root.TryGetProperty("carriers", out var element))
        {
            return carriers;
        }

        foreach (var carrier in Members(element, "carriers"))
        {
            string key = "carriers." + carrier.Name;
            Keys(carrier.Value, key, CarrierKeys);
            float width = 0.05f;
            if (carrier.Value.TryGetProperty("width", out var w))
            {
                width = Share(w, key + ".width");
                if (width <= 0)
                {
                    throw Bad(key + ".width", "is a share of the em above 0");
                }
            }

            if (!carrier.Value.TryGetProperty("strokes", out var strokes) || strokes.ValueKind != JsonValueKind.Array || strokes.GetArrayLength() == 0)
            {
                throw Bad(key + ".strokes", "is missing: a list of strokes, each a list of points [x, y]");
            }

            var paths = new List<ShapePath>();
            foreach (var stroke in strokes.EnumerateArray())
            {
                if (stroke.ValueKind != JsonValueKind.Array || stroke.GetArrayLength() < 2)
                {
                    throw Bad(key + ".strokes", "holds a stroke that is not a list of at least two points [x, y]");
                }

                var points = new float[2 * stroke.GetArrayLength()];
                int at = 0;
                foreach (var point in stroke.EnumerateArray())
                {
                    if (point.ValueKind != JsonValueKind.Array || point.GetArrayLength() != 2)
                    {
                        throw Bad(key + ".strokes", "holds a point that is not [x, y]");
                    }

                    points[at++] = Share(point[0], key + ".strokes");
                    points[at++] = Share(point[1], key + ".strokes");
                }

                paths.Add(new ShapePath(points, width: width));
            }

            carriers[carrier.Name] = paths;
        }

        return carriers;
    }

    private Dictionary<string, string> Notes(JsonElement root)
    {
        var notes = new Dictionary<string, string>(StringComparer.Ordinal);
        if (root.TryGetProperty("notes", out var element))
        {
            foreach (var note in Members(element, "notes"))
            {
                notes[Single(note.Name, "notes")] = Word(note.Value, "notes." + note.Name);
            }
        }

        return notes;
    }

    // An entry of a group's characters: one written thing, or a range of separate characters.
    private IEnumerable<string> Characters(string text, string key)
    {
        int dots = text.IndexOf("..", StringComparison.Ordinal);
        if (dots <= 0 || !text.StartsWith("U+", StringComparison.Ordinal))
        {
            return [Single(text, key)];
        }

        if (!FontMap.TryCodePoint(text[..dots], out int first) || !FontMap.TryCodePoint(text[(dots + 2)..], out int last) || last < first || last - first >= MostItems)
        {
            throw Bad(key, $"holds the range '{text}': U+XXXX..U+XXXX, its end not below its start, at most {MostItems} characters");
        }

        return Enumerable.Range(first, last - first + 1).Where(Rune.IsValid).Select(char.ConvertFromUtf32);
    }

    // One written thing: code points U+XXXX between spaces, or the characters themselves.
    private string Single(string text, string key)
    {
        if (!text.StartsWith("U+", StringComparison.Ordinal))
        {
            return text;
        }

        var all = new StringBuilder();
        foreach (string part in text.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            all.Append(FontMap.TryCodePoint(part, out int code) && Rune.IsValid(code) ? char.ConvertFromUtf32(code)
                : throw Bad(key, $"holds '{text}': a character is U+XXXX (4 to 6 hexadecimal digits), several between spaces, a range U+XXXX..U+XXXX, or the characters themselves"));
        }

        return all.ToString();
    }

    private void Keys(JsonElement element, string where, string[] valid)
    {
        foreach (var property in Members(element, where))
        {
            if (Array.IndexOf(valid, property.Name) < 0)
            {
                throw Bad(where.Length == 0 ? property.Name : $"{where}.{property.Name}", $"is not a key of a character set{(where.Length == 0 ? "" : "'s " + where)} (valid: {string.Join(", ", valid)})");
            }
        }
    }

    private IEnumerable<JsonProperty> Members(JsonElement element, string where) =>
        element.ValueKind == JsonValueKind.Object ? element.EnumerateObject() : throw Bad(where, "must be an object");

    private string Word(JsonElement element, string key) =>
        element.ValueKind == JsonValueKind.String && element.GetString() is { Length: > 0 } text ? text : throw Bad(key, "must be a text");

    private string Label(JsonElement element, string key) =>
        Word(element, key) is var text && text.Contains("{0}", StringComparison.Ordinal) ? text : throw Bad(key, "must hold {0}, where the character stands");

    private List<string> Words(JsonElement element, string key) =>
        element.ValueKind == JsonValueKind.Array ? [.. element.EnumerateArray().Select(e => Word(e, key))] : throw Bad(key, "must be a list");

    private float Share(JsonElement element, string key) =>
        element.ValueKind == JsonValueKind.Number && element.TryGetSingle(out float v) && float.IsFinite(v) && Math.Abs(v) <= 4 ? v : throw Bad(key, "holds a number that is not a share of the em from -4 to 4");
}

/// <summary>
/// The characters asked for: the items of one or more sets, in order, each as many times as asked, its copies next to each
/// other, with a number (<see cref="Hash"/>) that tells one list from another. A sheet is planned from a list and read
/// back with the same one; a font is completed with a list's <see cref="CodePoints"/>. Wherever characters are asked for by
/// a text, it is the text <see cref="Parse"/> reads.
/// </summary>
public sealed class CharacterList
{
    private readonly Entry[] _entries;

    // What the list was read from, where its sets' names alone would not give it back.
    private readonly string? _text;

    private int[]? _codePoints;

    private CharacterList(IReadOnlyList<(CharacterSet Set, int Times)> sets, string? text) : this(sets) => _text = text;

    /// <summary>The items of <paramref name="sets"/>, each set's as many times as asked.</summary>
    /// <exception cref="ArgumentException">No set, or a number of times that is not from 1 to 255.</exception>
    public CharacterList(IReadOnlyList<(CharacterSet Set, int Times)> sets)
    {
        ArgumentNullException.ThrowIfNull(sets);
        if (sets.Count == 0)
        {
            throw new ArgumentException("A character list needs at least one set.", nameof(sets));
        }

        var entries = new List<Entry>();
        foreach (var (set, times) in sets)
        {
            ArgumentNullException.ThrowIfNull(set, nameof(sets));
            if (times is < 1 or > 255)
            {
                throw new ArgumentException($"Each character of {set.Name} is written 1 to 255 times, not {times}.", nameof(sets));
            }

            foreach (var item in set.Items)
            {
                for (int copy = 0; copy < times; copy++)
                {
                    entries.Add(new Entry(item, set, copy));
                }
            }
        }

        Sets = [.. sets];
        _entries = [.. entries];
        Hash = Fingerprint(_entries);
    }

    /// <summary>One place of the list: the item, its set and which of its copies it is (from 0).</summary>
    public readonly record struct Entry(CharacterSetItem Item, CharacterSet Set, int Copy);

    /// <summary>The sets it was made from, and how many times each character of each is written.</summary>
    public IReadOnlyList<(CharacterSet Set, int Times)> Sets { get; }

    /// <summary>The places, in order.</summary>
    public IReadOnlyList<Entry> Entries => _entries;

    /// <summary>How many places there are.</summary>
    public int Count => _entries.Length;

    /// <summary>Every character of the list (code points), each once, in code point order.</summary>
    public IReadOnlyList<int> CodePoints => _codePoints ??= CharacterSet.CodePointsOf(_entries.Where(e => e.Copy == 0).Select(e => e.Item));

    /// <summary>The list without the items <paramref name="keep"/> refuses: itself when it keeps them all.</summary>
    /// <exception cref="ArgumentException">It keeps none.</exception>
    public CharacterList Where(Func<CharacterSetItem, bool> keep)
    {
        ArgumentNullException.ThrowIfNull(keep);
        var sets = Kept(Sets, keep);
        return sets.Count == 0 ? throw new ArgumentException($"Nothing is left of the characters {this}.", nameof(keep))
            : sets.Count == Sets.Count && sets.Zip(Sets).All(p => ReferenceEquals(p.First.Set, p.Second.Set)) ? this : new CharacterList(sets, ToString());
    }

    private static List<(CharacterSet Set, int Times)> Kept(IEnumerable<(CharacterSet Set, int Times)> sets, Func<CharacterSetItem, bool> keep) =>
        [.. sets.Select(s => (Set: s.Set.Where(keep), s.Times)).Where(s => s.Set is not null).Select(s => (s.Set!, s.Times))];

    /// <summary>A number made from every place's text and form, in order: two lists that ask for the same have the same.</summary>
    public uint Hash { get; }

    /// <summary>
    /// The list <paramref name="text"/> names, item by item between ',' or ':': a registered set's name, a character
    /// <c>U+XXXX</c> or a range <c>U+XXXX..U+YYYY</c>, each written <paramref name="times"/> times or as often as a number after
    /// it says ("latin-digits*3,latin-letters,U+2022"); an item after '-' is taken away from those before it, with everything
    /// written with one of its characters ("latin-1,-currency,-U+00A7"). Then <paramref name="files"/>, sets read from files
    /// (<see cref="CharacterSet.Read(string)"/>).
    /// </summary>
    /// <exception cref="ArgumentException">Neither a set nor a file, nothing left, a bad character or a bad number of times.</exception>
    /// <exception cref="NotRegisteredException">A set that is not registered.</exception>
    /// <exception cref="InvalidDataException">A file that is not a character set.</exception>
    public static CharacterList Parse(string? text, int times = 1, params ReadOnlySpan<string> files)
    {
        var sets = new List<(CharacterSet Set, int Times)>();
        var said = new List<string>();
        bool less = false;
        foreach (string raw in (text ?? "").Split([',', ':'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (raw.Length > 1 && raw[0] == '-')
            {
                string name = raw[1..].Trim();
                var away = Named(name).CodePoints.ToHashSet();
                sets = Kept(sets, item => !item.Text.EnumerateRunes().Any(r => away.Contains(r.Value)));
                said.Add("-" + name);
                less = true;
                continue;
            }

            int star = raw.LastIndexOf('*');
            int count = star < 0 ? times : PageOptions.Integer($"How many times {raw[..star].Trim()} is written", raw[(star + 1)..].Trim(), 1, 255);
            sets.Add((Named(star < 0 ? raw : raw[..star].Trim()), count));
            said.Add(Listed(sets[^1]));
        }

        foreach (string file in files)
        {
            sets.Add((CharacterSet.Read(file), times));
            said.Add(Listed(sets[^1]));
        }

        return sets.Count > 0 ? new CharacterList(sets, less ? string.Join(",", said) : null)
            : less ? throw new ArgumentException($"'{text}' leaves no character to ask for.", nameof(text))
            : throw new ArgumentException($"Name the characters: one or more of the registered sets ({string.Join(", ", CharacterSets.Names)}), characters as U+XXXX or U+XXXX..U+YYYY, or a file of them.", nameof(text));
    }

    private static CharacterSet Named(string name)
    {
        try
        {
            return CharacterSet.Written(name) ?? CharacterSets.Get(name);
        }
        catch (InvalidDataException e)
        {
            throw new ArgumentException(e.Message, nameof(name), e);
        }
    }

    private static string Listed((CharacterSet Set, int Times) set) => set.Times == 1 ? set.Set.Name : string.Create(CultureInfo.InvariantCulture, $"{set.Set.Name}*{set.Times}");

    /// <summary>"latin-digits*3,latin-letters" (as <see cref="Parse"/> reads it back when every set is registered).</summary>
    public override string ToString() => _text ?? string.Join(",", Sets.Select(Listed));

    // FNV-1a over the UTF-16 units of each text and form, with a unit after each that no text holds.
    private static uint Fingerprint(Entry[] entries)
    {
        uint hash = 2166136261;
        void Add(ReadOnlySpan<char> text, char end)
        {
            foreach (char c in text)
            {
                Mix(c);
            }

            Mix(end);
        }

        void Mix(char c)
        {
            hash = (hash ^ (byte)c) * 16777619;
            hash = (hash ^ (byte)(c >> 8)) * 16777619;
        }

        foreach (var entry in entries)
        {
            Add(entry.Item.Text, '\uFFFE');
            Add(entry.Item.Form, '\uFFFF');
        }

        return hash;
    }
}

/// <summary>
/// The character sets, by name (ignoring case). Built in (Idrak.Imaging), as data: "latin-digits", "arabic-indic-digits",
/// "extended-arabic-indic-digits", "latin-letters", "arabic-letters" (each in its joining forms, with the lam-alef
/// ligatures), "arabic-marks" (the vowel marks and their combinations with the shadda), "punctuation" and
/// "arabic-punctuation", which a glyph sheet names by their numbers; then sets of signs, spaces and further letters and marks,
/// and sets made of others up to "all" (<see cref="Describe"/> lists them). Register another with <see cref="Register"/>; one under a library name shadows the library's,
/// which <see cref="Unregister"/> brings back.
/// </summary>
public static class CharacterSets
{
    private static readonly KindTable<CharacterSet> Table = new(nameof(CharacterSets), "Character set", "add it with CharacterSets.Register(CharacterSet.Read(path)), or reference a package that registers it",
        guard: null, StringComparer.OrdinalIgnoreCase, unguarded: "a character set is data: an app's replaces the library's of its name");

    static CharacterSets() => LibraryDefaults.Ensure(typeof(CharacterSets));

    /// <summary>Registers <paramref name="set"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(CharacterSet set) => Table.Register(set, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's set <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The set registered as <paramref name="name"/>, or null.</summary>
    public static CharacterSet? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The set registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static CharacterSet Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The set whose <see cref="CharacterSet.Code"/> is <paramref name="code"/> (above 0), or null.</summary>
    public static CharacterSet? WithCode(int code) => code <= 0 ? null : Table.Kinds.FirstOrDefault(s => s.Code == code);

    /// <summary>The library's set <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static CharacterSet? Default(string name) => Table.Default(name);

    /// <summary>Who registered the set <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered set as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();
}
