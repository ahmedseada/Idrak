// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;

namespace Idrak.Abstraction.Testing;

/// <summary>A font a completer is checked on (<see cref="FontCompleterSuite"/>): the face, the characters wanted, the donors and the options the completer is read with.</summary>
/// <param name="Face">The face to complete.</param>
/// <param name="Characters">The characters wanted (at least one): some the face has and some it lacks say most.</param>
public sealed record FontCompleterSample(IFontFace Face, IReadOnlyList<int> Characters)
{
    /// <summary>The face to complete.</summary>
    public IFontFace Face { get; init; } = Face ?? throw new ArgumentNullException(nameof(Face));

    /// <summary>The characters wanted.</summary>
    public IReadOnlyList<int> Characters { get; init; } = Characters is { Count: > 0 } ? Characters
        : throw new ArgumentException("A sample wants at least one character.", nameof(Characters));

    /// <summary>A name for reports.</summary>
    public string Name { get; init; } = "a sample";

    /// <summary>The options the completer is read with (its own keys); null for its defaults.</summary>
    public IReadOnlyDictionary<string, string>? Options { get; init; }

    /// <summary>The donor fonts, or none.</summary>
    public IReadOnlyList<IFontFace> Donors { get; init; } = [];
}

/// <summary>
/// The checks of a font completer (<see cref="IFontCompleter"/>, registered in <see cref="FontCompleters"/>) on fonts of its
/// own choosing (<see cref="FontCompleterSample"/>), each with all its characters and with random parts of them:
/// <list type="bullet">
/// <item>every wanted character is reported once, in order: there already (the face's own glyph), made (the completed face
/// answers with the glyph reported, which has ink unless the character has none), or left out with a reason;</item>
/// <item>what the face has is not changed: its glyphs keep their ids, outlines and advances (its missing-character glyph
/// may be drawn when it had no ink), and characters nobody asked for answer as before;</item>
/// <item>a new glyph of a combining mark has no advance of its own;</item>
/// <item>the completed face is written as TrueType and read back with the same glyphs, advances, characters and layout
/// tables (when a "truetype" writer is registered);</item>
/// <item>the same face again and from several threads;</item>
/// <item>a face whose licence bits forbid changing it is refused;</item>
/// <item>an option it does not take is refused, naming it.</item>
/// </list>
/// </summary>
public sealed class FontCompleterSuite : ContractSuite<IFontCompleter>
{
    /// <summary>The option no font completer takes, which each must refuse naming it.</summary>
    public const string UnknownOption = "font-completer-suite-unknown-option";

    private readonly IReadOnlyList<FontCompleterSample> _samples;

    /// <summary>The checks on <paramref name="samples"/>.</summary>
    /// <param name="samples">Fonts and the characters wanted of them (at least one).</param>
    /// <exception cref="ArgumentException">No sample.</exception>
    public FontCompleterSuite(IReadOnlyList<FontCompleterSample> samples)
    {
        ArgumentNullException.ThrowIfNull(samples);
        if (samples.Count == 0)
        {
            throw new ArgumentException("A font completer is checked on fonts: give at least one sample.", nameof(samples));
        }

        foreach (var sample in samples)
        {
            ArgumentNullException.ThrowIfNull(sample, nameof(samples));
        }

        _samples = samples;
    }

    /// <inheritdoc />
    public override string Name => "font-completer";

    /// <inheritdoc />
    public override IEnumerable<ContractCase> FixedCases()
    {
        for (int i = 0; i < _samples.Count; i++)
        {
            yield return new ContractCase(_samples[i].Name, new JsonObject { ["sample"] = i, ["part"] = 0 });
        }
    }

    /// <inheritdoc />
    public override ContractCase RandomCase(Random random, bool large)
    {
        ArgumentNullException.ThrowIfNull(random);
        int i = random.Next(_samples.Count);
        return new ContractCase($"{_samples[i].Name}, some of the characters", new JsonObject { ["sample"] = i, ["part"] = random.Next(1, int.MaxValue) });
    }

    /// <inheritdoc />
    public override void Run(IFontCompleter implementation, ContractCase @case, CaseChecks checks)
    {
        ArgumentNullException.ThrowIfNull(implementation);
        ArgumentNullException.ThrowIfNull(@case);
        ArgumentNullException.ThrowIfNull(checks);
        var sample = _samples[(int)@case.Data["sample"]!];
        int[] wanted = Part(sample.Characters, (int)@case.Data["part"]!);
        CheckRefusal(implementation, checks);

        var settings = implementation.Read(sample.Options ?? PageOptions.None);
        var request = new FontCompletionRequest(sample.Face, wanted, settings) { Donors = sample.Donors };
        var made = implementation.Complete(request);
        checks.Compare("every wanted character reported once, there, made or left out with a reason", Reported(sample.Face, wanted, made));
        checks.Compare("what the face has is not changed", Kept(sample.Face, wanted, made.Face));
        checks.Compare("a new mark has no advance of its own", Marks(sample.Face, made));
        if (FontWriters.Names.Contains("truetype", StringComparer.OrdinalIgnoreCase) && FontFormats.Names.Count > 0)
        {
            checks.Compare("written as TrueType and read back the same", WrittenBack(made, wanted));
        }
        else
        {
            checks.Skip("written as TrueType and read back the same", "no truetype writer is registered");
        }

        string first = Fingerprint(made);
        string? again = Fingerprint(implementation.Complete(request)) == first ? null : "completed a second time it gave another face";
        var parallel = new string[4];
        Parallel.For(0, parallel.Length, k => parallel[k] = Fingerprint(implementation.Complete(request)));
        checks.Compare("the same face again and from several threads", again ?? (parallel.All(p => p == first) ? null : "completed on another thread it gave another face"));

        try
        {
            implementation.Complete(request with { Face = new RestrictedFace(sample.Face) });
            checks.Fail("a face whose licence bits forbid changing it is refused", "it was completed");
        }
        catch (NotSupportedException e)
        {
            checks.Check("a face whose licence bits forbid changing it is refused", e.Message.Length > 0, "the refusal says nothing");
        }
    }

    /// <inheritdoc />
    protected override string Describe(IFontCompleter implementation) => $"{implementation.Name} ({implementation.GetType().Name})";

    private static void CheckRefusal(IFontCompleter implementation, CaseChecks checks)
    {
        try
        {
            implementation.Read(new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { [UnknownOption] = "1" });
            checks.Fail("an option it does not take is refused", $"'{UnknownOption}' was taken");
        }
        catch (ArgumentException e)
        {
            checks.Check("an option it does not take is refused", e.Message.Contains(UnknownOption, StringComparison.Ordinal), $"the refusal does not name the option: {e.Message}");
        }
    }

    // All the characters (part 0), or a random part of them (the first always), in the order given.
    private static int[] Part(IReadOnlyList<int> characters, int part)
    {
        if (part == 0)
        {
            return [.. characters];
        }

        var random = new Random(part);
        return [.. characters.Where((_, i) => i == 0 || random.Next(4) == 0)];
    }

    private static string Code(int character) => string.Create(CultureInfo.InvariantCulture, $"U+{character:X4}");

    private static string? Reported(IFontFace face, int[] wanted, FontCompletion made)
    {
        if (!made.Characters.Select(c => c.CodePoint).SequenceEqual(wanted.Distinct().Order()))
        {
            return $"{made.Characters.Count} characters are reported of {wanted.Distinct().Count()} wanted, or in another order";
        }

        foreach (var c in made.Characters)
        {
            int before = face.Glyph(c.CodePoint), now = made.Face.Glyph(c.CodePoint);
            if (c.Way == FontCompletionWay.LeftOut)
            {
                if (string.IsNullOrWhiteSpace(c.How))
                {
                    return $"{Code(c.CodePoint)} is left out without a reason";
                }

                continue;
            }

            if (now != c.Glyph || now <= 0 || now >= made.Face.GlyphCount)
            {
                return $"{Code(c.CodePoint)} ({c.Way}) is reported as glyph {c.Glyph}; the completed face answers {now} of {made.Face.GlyphCount}";
            }

            if (c.Way == FontCompletionWay.Present && now != before)
            {
                return $"{Code(c.CodePoint)} is reported as there already; its glyph was {before} and is {now}";
            }

            if (c.Way == FontCompletionWay.Blank ? !made.Face.Outline(now).IsEmpty : c.Way > FontCompletionWay.Blank && made.Face.Outline(now).IsEmpty)
            {
                return $"{Code(c.CodePoint)} ({c.Way}) has {(c.Way == FontCompletionWay.Blank ? "ink" : "no ink")}";
            }
        }

        return null;
    }

    private static string? Kept(IFontFace face, int[] wanted, IFontFace made)
    {
        if (made.GlyphCount < face.GlyphCount || made.Metrics != face.Metrics)
        {
            return $"it has {made.GlyphCount} glyphs and the metrics {made.Metrics}; the face had {face.GlyphCount} and {face.Metrics}";
        }

        for (int g = 0; g < face.GlyphCount; g++)
        {
            GlyphOutline a = face.Outline(g), b = made.Outline(g);
            if (g == 0 && a.IsEmpty)
            {
                continue;                                                            // a missing-character glyph with no ink may be drawn
            }

            if (face.Advance(g) != made.Advance(g) || !a.Verbs.Span.SequenceEqual(b.Verbs.Span) || !a.Points.Span.SequenceEqual(b.Points.Span))
            {
                return $"glyph {g} of the face is another outline or advance";
            }
        }

        var asked = wanted.ToHashSet();
        for (int c = 0; c <= 0xFFFF; c++)
        {
            if (!asked.Contains(c) && Math.Max(0, face.Glyph(c)) != Math.Max(0, made.Glyph(c)))
            {
                return $"{Code(c)}, which nobody asked for, answered glyph {face.Glyph(c)} and answers {made.Glyph(c)}";
            }
        }

        return null;
    }

    private static string? Marks(IFontFace face, FontCompletion made)
    {
        foreach (var c in made.Characters)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(c.CodePoint) is UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark && c.Glyph >= face.GlyphCount && made.Face.Advance(c.Glyph) != 0)
            {
                return $"the mark {Code(c.CodePoint)} (glyph {c.Glyph}) has the advance {made.Face.Advance(c.Glyph)}";
            }
        }

        return null;
    }

    // The face written as TrueType and read back: the same glyph count, advances, outlines' bounds, wanted characters and layout tables.
    private static string? WrittenBack(FontCompletion made, int[] wanted)
    {
        var face = made.Face;
        using var stream = new MemoryStream();
        FontWriters.Write(face, stream, "truetype");
        var back = FontFormats.Read(stream.ToArray(), "suite").FirstOrDefault();
        if (back is null || back.GlyphCount != face.GlyphCount)
        {
            return $"read back {back?.GlyphCount ?? 0} glyphs of {face.GlyphCount}";
        }

        for (int g = 0; g < face.GlyphCount; g++)
        {
            var (a, b) = (face.Outline(g).Bounds(), back.Outline(g).Bounds());
            if (face.Advance(g) != back.Advance(g) || MathF.Abs(a.MinX - b.MinX) > 2f || MathF.Abs(a.MinY - b.MinY) > 2f || MathF.Abs(a.MaxX - b.MaxX) > 2f || MathF.Abs(a.MaxY - b.MaxY) > 2f)
            {
                return $"glyph {g}: advance {back.Advance(g)} and bounds {b} read back, {face.Advance(g)} and {a} written";
            }
        }

        foreach (int c in wanted)
        {
            if (Math.Max(0, face.Glyph(c)) != Math.Max(0, back.Glyph(c)))
            {
                return $"{Code(c)}: glyph {back.Glyph(c)} read back, {face.Glyph(c)} written";
            }
        }

        foreach (string tag in (string[])["GSUB", "GDEF", "GPOS"])
        {
            if (face.Table(tag).IsEmpty != back.Table(tag).IsEmpty)
            {
                return $"the {tag} table read back is not the one written ({back.Table(tag).Length} bytes, {face.Table(tag).Length} written)";
            }
        }

        return null;
    }

    // A completion as a hash: every glyph's steps, points and advance, its layout tables and the report.
    private static string Fingerprint(FontCompletion made)
    {
        var face = made.Face;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var text = new StringBuilder();
        foreach (var c in made.Characters.Concat(made.Ligatures))
        {
            text.Append(c).Append('|').Append(c.Glyph).Append(string.Join(',', c.Glyphs));
        }

        hash.AppendData(Encoding.UTF8.GetBytes(text.Append(made.Layout).ToString()));
        Span<byte> advance = stackalloc byte[4];
        for (int g = 0; g < face.GlyphCount; g++)
        {
            var outline = face.Outline(g);
            hash.AppendData(MemoryMarshal.AsBytes(outline.Verbs.Span));
            hash.AppendData(MemoryMarshal.AsBytes(outline.Points.Span));
            BinaryPrimitives.WriteInt32LittleEndian(advance, face.Advance(g));
            hash.AppendData(advance);
        }

        foreach (string tag in (string[])["GSUB", "GDEF", "GPOS"])
        {
            hash.AppendData(face.Table(tag).Span);
        }

        return Convert.ToHexString(hash.GetHashAndReset());
    }

    // A face with the licence bits of one that may not be changed without its owner's permission.
    private sealed class RestrictedFace(IFontFace face) : IFontFace
    {
        private readonly byte[] _os2 = Restricted(face.Table("OS/2").Span);

        public string Family => face.Family;

        public string Style => face.Style;

        public string Format => face.Format;

        public FontMetrics Metrics => face.Metrics;

        public int GlyphCount => face.GlyphCount;

        public int Glyph(int codePoint) => face.Glyph(codePoint);

        public IReadOnlyList<int>? Characters => face.Characters;

        public int Advance(int glyph) => face.Advance(glyph);

        public GlyphOutline Outline(int glyph) => face.Outline(glyph);

        public ReadOnlyMemory<byte> Table(string tag) => tag == "OS/2" ? _os2 : face.Table(tag);

        private static byte[] Restricted(ReadOnlySpan<byte> os2)
        {
            var bytes = new byte[Math.Max(96, os2.Length)];
            os2.CopyTo(bytes);
            BinaryPrimitives.WriteUInt16BigEndian(bytes.AsSpan(8), 2);               // fsType: restricted licence embedding
            return bytes;
        }
    }
}
