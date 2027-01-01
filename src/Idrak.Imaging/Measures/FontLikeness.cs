// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text;
using Idrak.Imaging.Measures;

namespace Idrak.Imaging;

/// <summary>The font chosen for one a measured page is set in.</summary>
/// <param name="Face">The font.</param>
/// <param name="Named">Whether it is the font the page names (its family), and not one like it.</param>
public sealed record FontChoice(IFontFace Face, bool Named);

/// <summary>
/// Finds, among the fonts at hand, the one a measured page is to be drawn in: the font it names, or the one most like it by
/// what was measured of it (its weight, its slant, whether it has serifs or is of fixed width, how wide its characters are).
/// </summary>
public static class FontLikeness
{
    // How much each difference counts: a step of 300 in weight, another slant, another look, and a tenth of the size in width.
    private const double WeightStep = 300, OtherSlant = 1, OtherLook = 0.8, WidthStep = 0.1;

    /// <summary>
    /// The font of <paramref name="faces"/> for <paramref name="wanted"/>: of its family when there is one (the style nearest to
    /// it), else the one most like it; null when there is no font, or nothing is known of the one wanted.
    /// </summary>
    /// <param name="wanted">The font as measured.</param>
    /// <param name="faces">The fonts at hand.</param>
    /// <param name="text">Text to be set in it, by which how wide its characters are is compared ("": not compared).</param>
    public static FontChoice? Choose(PageLikenessFont wanted, IReadOnlyList<IFontFace> faces, string text = "")
    {
        ArgumentNullException.ThrowIfNull(wanted);
        ArgumentNullException.ThrowIfNull(faces);
        ArgumentNullException.ThrowIfNull(text);
        if (faces.Count == 0 || wanted is { Family: null, Weight: null, Slanted: null, Look: null, Wide: null })
        {
            return null;
        }

        IFontFace? best = null;
        bool named = false;
        double least = double.PositiveInfinity;
        foreach (var face in faces)
        {
            bool same = wanted.Family is { } family && FontsMeasure.FamilyOf(face.Family) is { IsWord: true } own && own.Word.Equals(family, StringComparison.OrdinalIgnoreCase);
            if (named && !same)
            {
                continue;
            }

            double away = Away(wanted, face, text);
            if (same && !named || away < least)
            {
                (best, named, least) = (face, same, away);
            }
        }

        return new FontChoice(best!, named);
    }

    /// <summary>How heavy the letters of <paramref name="face"/> are (400 regular, 700 bold), as the font says of itself, or as its name does.</summary>
    /// <param name="face">The font.</param>
    public static int WeightOf(IFontFace face)
    {
        ArgumentNullException.ThrowIfNull(face);
        var os2 = face.Table("OS/2").Span;
        return os2.Length >= 6 && BinaryPrimitives.ReadUInt16BigEndian(os2[4..]) is >= 100 and <= 1000 and var says && !(says < 600 && FontNameParts.Of($"{face.Family} {face.Style}").Bold) ? says
            : FontNameParts.Of($"{face.Family} {face.Style}").Bold ? 700 : 400;
    }

    private static double Away(PageLikenessFont wanted, IFontFace face, string text)
    {
        var os2 = face.Table("OS/2").Span;
        var post = face.Table("post").Span;
        var name = FontNameParts.Of($"{face.Family} {face.Style}");
        int weight = WeightOf(face);
        bool slanted = name.Italic || (os2.Length >= 64 && (BinaryPrimitives.ReadUInt16BigEndian(os2[62..]) & 0x201) != 0);
        double away = 0;
        if (wanted.Weight is { } heavy)
        {
            away += Math.Abs(heavy - weight) / WeightStep;
        }

        if (wanted.Slanted is { } leans && leans != slanted)
        {
            away += OtherSlant;
        }

        // The look the font's file states: fixed width, handwriting, serifs or none; nothing where it says nothing.
        bool panose = os2.Length >= 42;
        string? look = post.Length >= 16 && BinaryPrimitives.ReadUInt32BigEndian(post[12..]) != 0 || (panose && os2[32] == 2 && os2[35] == 9) ? "fixed" : panose && os2[32] == 3 ? "script"
            : panose && os2[32] == 2 && os2[33] >= 2 ? os2[33] <= 10 ? "serif" : "sans" : null;
        if (wanted.Look is { } seen && look is not null && !seen.Equals(look, StringComparison.OrdinalIgnoreCase))
        {
            away += OtherLook;
        }

        if (wanted.Wide is { } wide && text.Length > 0 && WidthOf(face, text) is > 0 and var own)
        {
            away += Math.Abs(own - wide) / WidthStep;
        }

        return away;
    }

    // How wide a font's characters are in a text, kept for the last few texts: many pages are compared by one.
    private static double WidthOf(IFontFace face, string text)
    {
        var known = Widths.GetValue(face, static _ => new ConcurrentDictionary<string, double>(StringComparer.Ordinal));
        if (known.TryGetValue(text, out double width))
        {
            return width;
        }

        int characters = text.EnumerateRunes().Count(r => !UnicodeText.IsMark(r.Value) && !Rune.IsControl(r));
        width = characters == 0 ? 0 : TextLayout.Measure(text, new TextStyle(face, 1) { FontCompletion = FontCompletionOptions.Off }) / characters;
        if (known.Count >= KeptTexts)
        {
            known.Clear();
        }

        known[text] = width;
        return width;
    }

    private const int KeptTexts = 64;

    private static readonly ConditionalWeakTable<IFontFace, ConcurrentDictionary<string, double>> Widths = [];
}
