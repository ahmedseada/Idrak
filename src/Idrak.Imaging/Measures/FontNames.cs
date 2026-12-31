// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;

namespace Idrak.Imaging.Measures;

/// <summary>
/// The name of a document's font, where it has one. Documents often give a font no name of its own: the tag of a subset
/// with nothing behind it, the name of the resource it is held under, a number, or one a program made up for the copy it
/// embeds. The embedded program's own name is taken then, where it has one that is.
/// </summary>
internal static class FontNames
{
    /// <summary>Why a family is not known.</summary>
    public const string NoName = "the document gives the font no name", MadeUp = "the font's name is one a program made up, not its own";

    // Letters and digits that follow each other in turn at least this often, or this many digits, are no name.
    private const int MostTurns = 4, MostDigits = 8;

    private static readonly SearchValues<char> Capitals = SearchValues.Create("ABCDEFGHIJKLMNOPQRSTUVWXYZ");

    /// <summary>The name of <paramref name="font"/>, which its document gives as <paramref name="name"/>: that one, or its embedded program's, or the family the document names; null when none is a name, and why.</summary>
    public static (string? Name, string Why) Of(DocumentFont? font, string? name)
    {
        if (Read(name) is { } own)
        {
            return (own, "");
        }

        // (A Type 3 font is drawings of the document's own: what its face is called is no name.)
        if ((font is { Embedded: true, Kind: not "Type 3" } ? Read(font.Face?.Family) : null) is { } inside)
        {
            return (inside, "");
        }

        return Read(font?.Family) is { } family ? (family, "") : (null, string.IsNullOrWhiteSpace(Untagged(name)) ? NoName : MadeUp);
    }

    /// <summary>A name as it is written, without a subset's tags and a printer's numbering; null when it is none.</summary>
    public static string? Read(string? name)
    {
        string text = Untagged(name);

        // "*Sans-Bold-10855": a real name, starred and numbered by the program that printed the document.
        if (text.StartsWith('*'))
        {
            text = text[1..];
            int dash = text.LastIndexOf('-');
            text = dash > 0 && dash < text.Length - 1 && !text.AsSpan(dash + 1).ContainsAnyExcept(Digits) ? text[..dash] : text;
        }

        return IsName(text) ? text : null;
    }

    /// <summary>The digits 0 to 9.</summary>
    public static readonly SearchValues<char> Digits = SearchValues.Create("0123456789");

    // A name without the tags of six capitals and a plus sign before it, however many there are, and with the characters a
    // program wrote as "#20" where the document's own escapes were read already.
    private static string Untagged(string? name)
    {
        string text = name?.Trim() ?? "";
        for (int at = text.IndexOf('#'); at >= 0 && at + 2 < text.Length; at = text.IndexOf('#', at + 1))
        {
            if (byte.TryParse(text.AsSpan(at + 1, 2), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out byte c) && c is >= 0x20 and < 0x7F)
            {
                text = $"{text[..at]}{(char)c}{text[(at + 3)..]}";
            }
        }

        while (text.Length >= 7 && text[6] == '+' && !text.AsSpan(0, 6).ContainsAnyExcept(Capitals))
        {
            text = text[7..];
        }

        return text;
    }

    private static bool IsName(string text)
    {
        // A name for any font ("Font1"), which some fonts carry as their own.
        if (text.StartsWith("Font", StringComparison.OrdinalIgnoreCase) && !text.AsSpan(4).ContainsAnyExcept(Digits))
        {
            return false;
        }

        // A number with a style behind it ("12,Bold").
        var family = text.AsSpan().TrimStart("-,");
        int style = family.IndexOfAny('-', ',');
        if (style > 0 && !family[..style].ContainsAnyExcept(Digits))
        {
            return false;
        }

        int letters = 0, digits = 0, turns = 0;
        char last = '\0';
        foreach (char c in text)
        {
            if (c == '\uFFFD' || char.IsControl(c))
            {
                return false;                                                  // garbled
            }

            char kind = char.IsLetter(c) ? 'a' : char.IsDigit(c) ? '0' : last;
            (letters, digits) = (letters + (char.IsLetter(c) ? 1 : 0), digits + (char.IsDigit(c) ? 1 : 0));
            turns += last != '\0' && kind != last ? 1 : 0;
            last = kind;
        }

        // The resource it is held under ("F2", "TT5", "T1_0", "CIDFont+F2"), or a name made for the copy.
        return letters >= 2 && digits < MostDigits && digits <= letters && turns < MostTurns && !(digits > 0 && letters <= 3)
            && !text.StartsWith("CIDFont+", StringComparison.OrdinalIgnoreCase) && !text.EndsWith(".tmp", StringComparison.OrdinalIgnoreCase)
            && !text.Contains("_EMBED_SUB_", StringComparison.OrdinalIgnoreCase) && !text.StartsWith("MSTT31", StringComparison.Ordinal);
    }
}
