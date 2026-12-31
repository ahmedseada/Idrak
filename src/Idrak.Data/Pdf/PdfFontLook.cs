// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Data.Pdf;

/// <summary>
/// What a font dictionary says of its font besides its codes: its kind, whether the file embeds it, and its look, from its
/// descriptor (ISO 32000-2, 9.8: <c>/Flags</c>, <c>/FontFamily</c>, <c>/FontWeight</c>, <c>/ItalicAngle</c>) or, for one of
/// the standard fonts, from its name.
/// </summary>
internal sealed record PdfFontLook(string Kind, bool Embedded)
{
    // The descriptor's flags (table 121).
    private const long FixedPitchFlag = 1, SerifFlag = 1 << 1, ScriptFlag = 1 << 3, ItalicFlag = 1 << 6, ForceBoldFlag = 1 << 18;

    public static PdfFontLook None { get; } = new("", false);

    public string? Family { get; init; }

    public int Weight { get; init; }

    public bool Italic { get; init; }

    public bool? FixedPitch { get; init; }

    public bool? Serif { get; init; }

    public bool? Script { get; init; }

    public bool Symbolic { get; init; }

    /// <summary>A font of the kind <paramref name="kind"/> known by its name alone.</summary>
    public static PdfFontLook Of(string kind, string? name)
    {
        var look = new PdfFontLook(kind, false);
        int standard = PdfFontTables.StandardFontIndex(name);
        if (standard < 0)
        {
            return look;
        }

        // The standard fonts in their order: Courier, Helvetica and Times, each regular, bold, oblique and both.
        var bare = PdfFontTables.StandardFontName(standard);
        bool courier = bare.StartsWith("Courier", StringComparison.Ordinal), times = bare.StartsWith("Times", StringComparison.Ordinal);
        return look with
        {
            FixedPitch = courier, Serif = courier || times, Script = false,
            Weight = bare.Contains("Bold", StringComparison.Ordinal) ? 700 : 400,
            Italic = bare.Contains("Oblique", StringComparison.Ordinal) || bare.Contains("Italic", StringComparison.Ordinal),
        };
    }

    /// <summary>The font <paramref name="descriptor"/> describes (none: by its name).</summary>
    public static PdfFontLook Of(PdfFile file, string kind, string? name, PdfDictionary? descriptor, bool embedded)
    {
        var look = Of(kind, name) with { Embedded = embedded };
        if (descriptor is null)
        {
            return look;
        }

        if (file.Resolve(descriptor["Flags"u8]).TryInteger(out long flags))
        {
            look = look with
            {
                FixedPitch = (flags & FixedPitchFlag) != 0, Serif = (flags & SerifFlag) != 0, Script = (flags & ScriptFlag) != 0,
                Italic = look.Italic || (flags & ItalicFlag) != 0, Weight = (flags & ForceBoldFlag) != 0 ? 700 : look.Weight,
            };
        }

        if (file.Resolve(descriptor["FontWeight"u8]).TryNumber(out double weight) && weight is >= 100 and <= 1000)
        {
            look = look with { Weight = (int)weight };
        }

        if (file.Resolve(descriptor["ItalicAngle"u8]).TryNumber(out double angle) && angle != 0 && Math.Abs(angle) < 60)
        {
            look = look with { Italic = true };
        }

        var family = file.Resolve(descriptor["FontFamily"u8]);
        return family.AsString is { Bytes.Length: > 0 } text ? look with { Family = PdfText.Decode(text.Bytes) } : family.AsName is { } word ? look with { Family = word.ToString() } : look;
    }
}
