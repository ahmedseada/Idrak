// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;

namespace Idrak.PluginTests;

/// <summary>
/// A font completer of one's own, written on Idrak's public API alone: every wanted character the face lacks gets a frame
/// as tall as the font's ascender and <see cref="WidthKey"/> of an em wide (0.5 unless set); a mark is left out, saying why.
/// </summary>
/// <param name="name">The name it registers under.</param>
/// <param name="behaviour">How it misbehaves (the guards' proof): it fails, or its frames are half as wide.</param>
public sealed class ToyFontCompleter(string name = ToyFontCompleter.DefaultName, ToyBehaviour behaviour = ToyBehaviour.Plain) : IFontCompleter
{
    /// <summary>The toy's name.</summary>
    public const string DefaultName = "outside-frames";

    /// <summary>The option that sets a frame's width, a share of the em from 0.1 to 1 (0.5 unless set).</summary>
    public const string WidthKey = "toy-width";

    /// <inheritdoc />
    public string Name { get; } = name;

    /// <inheritdoc />
    public string Summary => "a frame for every character a font lacks (the outside proof's completer)";

    /// <inheritdoc />
    public IReadOnlySet<string> Keys { get; } = new OptionKeys(WidthKey);

    private sealed class Settings(IReadOnlyDictionary<string, string> options, float width) : FontCompleterSettings(options)
    {
        public float Width => width;
    }

    /// <inheritdoc />
    public FontCompleterSettings Read(IReadOnlyDictionary<string, string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        float width = 0.5f;
        foreach (var (key, value) in options)
        {
            if (!Keys.Contains(key.ToLowerInvariant()))
            {
                throw new ArgumentException($"The completer {Name} takes {WidthKey} only, not '{key}'.", nameof(options));
            }

            if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out width) || width is < 0.1f or > 1f)
            {
                throw new ArgumentException($"{WidthKey} is a share of the em from 0.1 to 1, not '{value}'.", nameof(options));
            }
        }

        return new Settings(options, width);
    }

    /// <inheritdoc />
    public FontCompletion Complete(FontCompletionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (behaviour == ToyBehaviour.Fails)
        {
            throw new InvalidOperationException("the toy completer fails");
        }

        var os2 = request.Face.Table("OS/2").Span;
        if (os2.Length >= 10 && (BinaryPrimitives.ReadUInt16BigEndian(os2[8..]) & 2) != 0)
        {
            throw new NotSupportedException($"{request.Face.Family} may not be changed: its licence bits forbid it.");
        }

        float share = ((Settings)request.Settings).Width * (behaviour == ToyBehaviour.Differs ? 0.5f : 1f);
        int advance = (int)(request.Face.Metrics.UnitsPerEm * share), first = request.Face.GlyphCount;
        var added = new Dictionary<int, int>();
        var characters = new List<CompletedCharacter>();
        foreach (int c in request.Characters.Distinct().Order())
        {
            string text = char.ConvertFromUtf32(c);
            int glyph = request.Face.Glyph(c);
            if (glyph > 0)
            {
                characters.Add(new CompletedCharacter(text, FontCompletionWay.Present, glyph, "") { Glyphs = [new CompletedGlyph(null, glyph, FontCompletionWay.Present)] });
            }
            else if (CharUnicodeInfo.GetUnicodeCategory(c) is UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark)
            {
                characters.Add(new CompletedCharacter(text, FontCompletionWay.LeftOut, 0, "a frame is no mark"));
            }
            else
            {
                added[c] = glyph = first + added.Count;
                characters.Add(new CompletedCharacter(text, FontCompletionWay.Drawn, glyph, "a frame") { Glyphs = [new CompletedGlyph(null, glyph, FontCompletionWay.Drawn)] });
            }
        }

        request.Progress?.Report(characters.Count);
        return new FontCompletion(added.Count == 0 ? request.Face : new FramedFace(request.Face, added, advance), characters);
    }

    // The face with a frame glyph after its own for every character added.
    private sealed class FramedFace(IFontFace face, Dictionary<int, int> added, int advance) : IFontFace
    {
        private readonly GlyphOutline _frame = Frame(advance, face.Metrics.Ascender, face.Metrics.UnitsPerEm / 16f);

        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount + added.Count;

        public int Glyph(int codePoint) => added.TryGetValue(codePoint, out int glyph) ? glyph : face.Glyph(codePoint);

        public int Advance(int glyph) => glyph >= face.GlyphCount ? advance : face.Advance(glyph);

        public GlyphOutline Outline(int glyph) => glyph >= face.GlyphCount ? _frame : face.Outline(glyph);

        // Its character map is the one Glyph answers: the face's own cmap no longer says all of it.
        public ReadOnlyMemory<byte> Table(string tag) => tag == "cmap" ? default : face.Table(tag);

        private static GlyphOutline Frame(float width, float height, float pen)
        {
            float l = pen, r = width - pen, b = 0, t = height;
            return new GlyphOutline(
                [OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close, OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close],
                [l, b, l, t, r, t, r, b, l + pen, b + pen, r - pen, b + pen, r - pen, t - pen, l + pen, t - pen]);
        }
    }
}

/// <summary>
/// The proofs of the font completer contract from outside: <see cref="ToyFontCompleter"/> and a character set register in
/// their registries, complete a face through the one call and pass the suite; and the policies guard a toy over a
/// library completer of its name.
/// </summary>
public static class FontCompletionPluginTests
{
    private const string ProofName = "outside-frames-proof", SetName = "outside-signs";

    private static readonly object Gate = new();

    private static bool s_defaults;

    /// <summary>The toy completer and a set of its own register, are found by name in any case, complete a face, pass the suite and unregister.</summary>
    public static void RegistersAndConforms(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var face = new BoxFace();
        var completer = new ToyFontCompleter();
        FontCompleters.Register(completer);
        CharacterSets.Register(CharacterSet.Parse(System.Text.Encoding.UTF8.GetBytes(
            $$"""{ "name": "{{SetName}}", "summary": "signs of the outside proof", "groups": [{ "characters": ["U+2460", "U+2461", "a", "U+0301"] }] }"""), SetName));
        try
        {
            string origin = typeof(FontCompletionPluginTests).Assembly.GetName().Name!;
            Check(FontCompleters.Names.Contains(ToyFontCompleter.DefaultName) && FontCompleters.Origin(ToyFontCompleter.DefaultName) == origin
                  && FontCompleters.Default(ToyFontCompleter.DefaultName) is null && ReferenceEquals(FontCompleters.Get("OUTSIDE-FRAMES"), completer)
                  && FontCompleters.Describe().Contains($"{ToyFontCompleter.DefaultName}: ", StringComparison.Ordinal) && FontCompleters.AllKeys().Contains(ToyFontCompleter.WidthKey),
                $"the completer registered from outside: {string.Join(", ", FontCompleters.Names)}");
            Check(CharacterSets.Origin(SetName) == origin && CharacterSets.Get("OUTSIDE-SIGNS").LackedBy(face).SequenceEqual([0x0301, 0x2460, 0x2461]), "the set registered from outside");

            // The one call: what the face has stays, what it lacks is made or said to be left out.
            var made = FontCompleters.Complete(face, new FontCompletionOptions($"{SetName},U+0062,-U+2461")
            {
                Completer = "Outside-Frames", Settings = FontCompletionOptions.Parse($"{ToyFontCompleter.WidthKey}=0.75"),
            });
            Check(made.Characters.Select(c => (c.CodePoint, c.Way)).SequenceEqual([('a', FontCompletionWay.Present), ('b', FontCompletionWay.Present), (0x0301, FontCompletionWay.LeftOut), (0x2460, FontCompletionWay.Drawn)])
                  && made.Face.GlyphCount == face.GlyphCount + 1 && made.Face.Advance(made.Face.Glyph(0x2460)) == 750 && made.Face.Glyph(0x2461) <= 0, made.ToString());

            Abstraction.Testing.Conformance.CheckFontCompleter(completer,
                [new Abstraction.Testing.FontCompleterSample(face, ['a', 'z', 0x0301, 0x2460, 0x2461, 0x20AC]) { Name = "a font of boxes", Options = new Dictionary<string, string> { [ToyFontCompleter.WidthKey] = "0.4" } }]).ThrowIfFailed();
        }
        finally
        {
            Check(FontCompleters.Unregister(ToyFontCompleter.DefaultName) && CharacterSets.Unregister(SetName) && FontCompleters.Find(ToyFontCompleter.DefaultName) is null
                  && CharacterSets.Find(SetName) is null, "unregistered");
        }

        Refused(nameof(FontCompleters), ToyFontCompleter.DefaultName, () => FontCompleters.Get(ToyFontCompleter.DefaultName));
        Refused(nameof(CharacterSets), SetName, () => CharacterSets.Get(SetName));
    }

    /// <summary>
    /// A toy completer over a library one of the same name (a stand-in registered as the library's for the process): the
    /// app's failure reaches the caller; under FallBack the library's answers the failing call; under Shadow the
    /// library's answers and the app's is compared; unregistered, the library's is back.
    /// </summary>
    public static void OverridesFallsBackAndShadows(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        lock (Gate)
        {
            if (!s_defaults)
            {
                // A library default stays for the process: the stand-in for a completer the library ships.
                Overrides.AsLibraryDefaults(() => FontCompleters.Register(new ToyFontCompleter(ProofName)));
                s_defaults = true;
            }
        }

        Check(FontCompleters.Origin(ProofName) == Overrides.Library, "the stand-in is a library default");
        var face = new BoxFace();
        FontCompletion Complete()
        {
            var completer = FontCompleters.Get(ProofName);
            return completer.Complete(new FontCompletionRequest(face, ['a', 0x2460], completer.Read(PageOptions.None)));
        }

        int Width(FontCompletion made) => made.Face.Advance(made.Face.Glyph(0x2460));
        try
        {
            FontCompleters.Register(new ToyFontCompleter(ProofName, ToyBehaviour.Fails));
            Check(FontCompleters.Origin(ProofName) == typeof(FontCompletionPluginTests).Assembly.GetName().Name && FontCompleters.Default(ProofName) is not null, "the app's completer over the library's");
            try
            {
                Complete();
                Check(false, "the app's completer's failure was not reported");
            }
            catch (InvalidOperationException)
            {
                // Throw, the default policy: the app's failure reaches the caller.
            }

            FontCompleters.SetPolicy(ProofName, SlotPolicy.FallBack);
            Check(Width(Complete()) == 500, "under FallBack the library's completer answers the failing call");
            Check(Row() is { Failures: >= 2, FallBacks: >= 1 }, $"the report: {Row()}");
            FontCompleters.Register(new ToyFontCompleter(ProofName, ToyBehaviour.Differs));
            FontCompleters.SetPolicy(ProofName, SlotPolicy.Shadow, shadowRate: 1);
            Check(Width(Complete()) == 500, "under Shadow the library's completer answers");
            Check(Row() is { Compared: >= 1, Differed: >= 1 }, $"the comparison: {Row()}");
        }
        finally
        {
            FontCompleters.Unregister(ProofName);
            FontCompleters.SetPolicy(ProofName, SlotPolicy.Throw);
        }

        Check(FontCompleters.Origin(ProofName) == Overrides.Library, "unregistered, the library's is back");
    }

    private static SlotOverride? Row() => Overrides.Report().FirstOrDefault(o => o.Registry == nameof(FontCompleters) && o.Name == ProofName);

    private static void Refused(string registry, string name, Action get)
    {
        try
        {
            get();
        }
        catch (NotRegisteredException e)
        {
            Check(e.Registry == registry && e.Name == name && e.Message.Contains($"{registry}.Register", StringComparison.Ordinal), $"the refusal: {e.Message}");
            return;
        }

        Check(false, $"{registry}: an unregistered name was found");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    // A font of the letters a to z, each a box as wide as its place in the alphabet, with no table of its own.
    private sealed class BoxFace : IFontFace
    {
        public string Family => "Outside Boxes";

        public string Style => "Regular";

        public string Format => "boxes";

        public FontMetrics Metrics => new(1000, 800, -200, 0);

        public int GlyphCount => 27;

        public int Glyph(int codePoint) => codePoint is >= 'a' and <= 'z' ? codePoint - 'a' + 1 : 0;

        public int Advance(int glyph) => glyph == 0 ? 500 : 300 + 10 * glyph;

        public GlyphOutline Outline(int glyph)
        {
            float right = Advance(glyph) - 40;
            return new GlyphOutline([OutlineVerb.Move, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Line, OutlineVerb.Close], [40, 0, 40, 500, right, 500, right, 0]);
        }

        public ReadOnlyMemory<byte> Table(string tag) => default;
    }
}
