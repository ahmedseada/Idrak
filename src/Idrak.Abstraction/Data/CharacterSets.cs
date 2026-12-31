// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace Idrak.Abstraction.Data;

/// <summary>
/// One thing a character set asks a hand to write: a character (or the letters of a ligature, or marks written together)
/// in a joining form, what is printed to say so, and what helps to place it.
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
/// A list of characters to write or to read, as data: the digits of a script, its letters in their joining forms with the
/// ligatures they need, its marks and their combinations, punctuation. Read from JSON (<see cref="Parse"/>), an object of
/// these keys:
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
/// <item><term>groups</term><description>the characters in order (required): [{"characters": ["U+0030..U+0039", "a", "U+0644 U+0627"], "forms": ["isol", "fina"],
/// "label": "{0}", "carrier": "stand"}]. A character is a code point U+XXXX, several between spaces for one written thing, a range
/// U+XXXX..U+XXXX of separate characters, or the characters themselves; forms: the forms each is asked in, in order
/// (none: no form).</description></item>
/// </list>
/// Unknown keys and bad values are refused, naming the source, the key and what is valid. Nothing here names a script: a
/// new one is a new file. Register one with <see cref="CharacterSets.Register"/>.
/// </summary>
public sealed class CharacterSet : IKind
{
    private static readonly string[] TopKeys = ["name", "summary", "code", "rightToLeft", "forms", "carriers", "notes", "groups"];
    private static readonly string[] FormKeys = ["label", "joins"];
    private static readonly string[] CarrierKeys = ["width", "strokes"];
    private static readonly string[] GroupKeys = ["characters", "forms", "label", "carrier"];
    private static readonly string[] Sides = ["left", "right"];

    // The most characters one range or one set may ask for.
    private const int MostItems = 65_536;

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

    /// <summary>Where it was read from (a file's path, or a resource's name).</summary>
    public string Source { get; }

    /// <inheritdoc/>
    public override string ToString() => $"{Name} ({Items.Count})";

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
        if (Name.AsSpan().ContainsAny(",*: ") || Name.Any(char.IsControl))
        {
            throw Bad("name", $"is '{Name}': a name holds no space, comma, colon or star (sets are listed SET*TIMES,...)");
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
        if (!root.TryGetProperty("groups", out var groups) || groups.ValueKind != JsonValueKind.Array)
        {
            throw Bad("groups", "is missing: a list of {\"characters\": [\"U+0030..U+0039\"], \"forms\": [...]}");
        }

        var items = new List<CharacterSetItem>();
        var seen = new HashSet<(string, string?)>();
        int index = 0;
        foreach (var group in groups.EnumerateArray())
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
                foreach (string text in Characters(entry, key + ".characters"))
                {
                    foreach (string? form in asked.Count == 0 ? [null] : (IEnumerable<string?>)asked)
                    {
                        if (!seen.Add((text, form)))
                        {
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

        Items = items.Count > 0 ? items : throw Bad("groups", "asks for no character");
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
    private IEnumerable<string> Characters(JsonElement entry, string key)
    {
        string text = Word(entry, key);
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
/// back with the same one.
/// </summary>
public sealed class CharacterList
{
    private readonly Entry[] _entries;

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

    /// <summary>A number made from every place's text and form, in order: two lists that ask for the same have the same.</summary>
    public uint Hash { get; }

    /// <summary>
    /// The list <paramref name="text"/> names: registered sets between ',' or ':', each <c>SET</c> or <c>SET*TIMES</c>
    /// ("latin-digits*3,latin-letters"), those without a number written <paramref name="times"/> times; then
    /// <paramref name="files"/>, sets read from files.
    /// </summary>
    /// <exception cref="ArgumentException">Neither a set nor a file, or a bad number of times.</exception>
    /// <exception cref="NotRegisteredException">A set that is not registered.</exception>
    /// <exception cref="InvalidDataException">A file that is not a character set.</exception>
    public static CharacterList Parse(string? text, int times = 1, params ReadOnlySpan<string> files)
    {
        var sets = new List<(CharacterSet, int)>();
        foreach (string raw in (text ?? "").Split([',', ':'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int star = raw.LastIndexOf('*');
            int count = star < 0 ? times : PageOptions.Integer($"How many times {raw[..star].Trim()} is written", raw[(star + 1)..].Trim(), 1, 255);
            sets.Add((CharacterSets.Get(star < 0 ? raw : raw[..star].Trim()), count));
        }

        foreach (string file in files)
        {
            sets.Add((CharacterSet.Read(file), times));
        }

        return sets.Count > 0 ? new CharacterList(sets)
            : throw new ArgumentException($"Name the characters: one or more of the registered sets ({string.Join(", ", CharacterSets.Names)}), or a file of them.", nameof(text));
    }

    /// <summary>"latin-digits*3,latin-letters" (as <see cref="Parse"/> reads it back when every set is registered).</summary>
    public override string ToString() => string.Join(",", Sets.Select(s => s.Times == 1 ? s.Set.Name : string.Create(CultureInfo.InvariantCulture, $"{s.Set.Name}*{s.Times}")));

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
/// "arabic-punctuation". Register another with <see cref="Register"/>; one under a library name shadows the library's,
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
