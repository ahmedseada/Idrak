// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Collections.Frozen;
using System.Runtime.CompilerServices;
using System.Text;
using Idrak.Imaging.Completion;
using Idrak.Imaging.Shaping;

namespace Idrak.Imaging;

/// <summary>
/// A font that stands in for one a document does not hold, with the characters it lacks made to look like it: in memory,
/// only those the document's pages show in it, once a document, each told (<see cref="DocumentStandIn.Made"/>). A
/// character the completer finds in an embedded font under another name is taken only when it is as wide as the document
/// says; a letter is taken from the font's family where the document embeds that, and made as wide as the document says,
/// its strokes as thick as they were. A font whose licence forbids changing it is refused, which the drawing says.
/// </summary>
internal sealed class StandInCompletion
{
    // How a font is completed: by what, how far a letter may be stretched to the document's width, and whether with letters
    // that join and marks too, whose shape their place decides: only when no font has them.
    private readonly record struct Way(string Completer, string Settings, float Least, float Most, bool Joining);

    // What each font without a program is stood in for by, completed (a document's fonts live as long as the document).
    private static readonly ConditionalWeakTable<DocumentFont, ConcurrentDictionary<(IFontFace Face, Way Way), StandInCompletion>> Known = [];

    private readonly Lock _gate = new();
    private readonly DocumentStandIn _standIn;
    private readonly IFontFace _look;                                          // the font as it is completed
    private readonly bool _own, _whole;                                        // the document's own font; a font file, whose characters are all its own
    private readonly IReadOnlyDictionary<int, float> _widths;
    private readonly Way _way;
    private HashSet<int> _asked = [];                                          // the characters it was last completed with
    private FontCompleterSettings? _settings;
    private DocumentStandIn? _made;
    private string? _refused;

    private StandInCompletion(DocumentStandIn standIn, IReadOnlyDictionary<int, float> widths, Way way)
    {
        var embedded = standIn.Face as EmbeddedFace;
        (_standIn, _look, _own, _whole) = (standIn, embedded?.Look?.Value.Face ?? standIn.Face, embedded is { Own: true }, embedded is null);
        (_widths, _way) = (widths, way);
    }

    /// <summary><paramref name="standIn"/> with the characters of <paramref name="request"/> it lacks, as it is when it lacks none; null when it has none of them even so.</summary>
    /// <exception cref="NotSupportedException">The font may not be changed: the message says why.</exception>
    public static DocumentStandIn? Of(DocumentFontRequest request, DocumentStandIn standIn)
    {
        int[] text = Wanted(request.Text, request.LastResort);
        if (text.Length == 0)
        {
            return null;
        }

        if (Array.TrueForAll(text, c => standIn.Face.Glyph(c) > 0) && standIn.Face is not EmbeddedFace { Own: true })
        {
            return standIn;
        }

        var options = request.Options;
        var way = new Way(options.FontCompleter.ToLowerInvariant(), options.FontCompletion, options.MinSubstituteStretch, options.MaxSubstituteStretch, request.LastResort);
        return Known.GetValue(request.Font, static _ => new ConcurrentDictionary<(IFontFace, Way), StandInCompletion>())
            .GetOrAdd((standIn.Face, way), _ => new StandInCompletion(standIn, EmbeddedFonts.WidthsOf(request.Font), way)).With(text, Wanted(request.PageText, request.LastResort));
    }

    // The characters of a text a font may be completed with: those of one shape wherever they stand, or all.
    private static int[] Wanted(string text, bool joining) => [.. text.EnumerateRunes().Where(r => EmbeddedFonts.Shows(r) && (joining || EmbeddedFonts.OneShape(r.Value))).Select(r => r.Value)];

    // A completion grows with the characters its pages ask for. How a character is made depends on the font alone, not on
    // what else was asked: a page is drawn the same whichever was drawn before it.
    private DocumentStandIn? With(int[] text, int[] page)
    {
        lock (_gate)
        {
            if (_refused is null && !_asked.IsSupersetOf(text))
            {
                HashSet<int> asked = [.. _asked, .. text, .. page];
                Complete(asked);
                _asked = asked;
            }

            return _refused is { } why ? throw new NotSupportedException(why) : _made is { } made && Array.Exists(text, c => made.Face.Glyph(c) > 0) ? made : null;
        }
    }

    private void Complete(HashSet<int> asked)
    {
        var completer = FontCompleters.Get(_way.Completer);
        FontCompletion done;
        try
        {
            // A letter is taken from the font's family where that has it, and made to match. A font of it that may not be
            // changed is left out with the others: the font's own licence says whether it is completed.
            _settings ??= completer.Read(FontCompletionOptions.Parse(_way.Settings));

            // An embedded font's glyph for a letter that joins is one of its forms, nobody says which: such letters are all made.
            var look = _way.Joining && !_whole ? new EmbeddedFace(_look, c => asked.Contains(c) && !EmbeddedFonts.OneShape(c) ? 0 : _look.Glyph(c), _own) : _look;
            // Letters made with no font to match have the document's places: the stroke that fills what is left between them.
            const int Tatweel = 0x640;
            var wanted = _standIn.Unmatched && asked.Any(c => UnicodeText.Joining(c) == JoiningType.D) ? asked.Append(Tatweel).Distinct() : asked;
            var request = new FontCompletionRequest(look, [.. wanted.Order()], _settings);
            var kin = (_standIn.Face as EmbeddedFace)?.Kin?.Invoke() ?? [];
            try
            {
                done = completer.Complete(request with { Donors = kin });
            }
            catch (NotSupportedException) when (kin.Count > 0)
            {
                done = completer.Complete(request);
            }
        }
        catch (NotSupportedException e)
        {
            _refused = e.Message;
            return;
        }

        // The characters it answers for: the font's own, those made, and those found under another name.
        var made = new HashSet<int>();
        var given = new Dictionary<int, int>();
        var fitted = new List<AddedGlyph>();
        foreach (var character in done.Characters)
        {
            int c = character.CodePoint;
            switch (character.Way)
            {
                case FontCompletionWay.Present when _look.Glyph(c) is > 0 and var had:
                    given[c] = had;
                    break;
                case FontCompletionWay.Found when _whole || (_own && EmbeddedFonts.AsWide(_widths, done.Face, character.Glyph, c)):
                    given[c] = character.Glyph;
                    break;
                case FontCompletionWay.Composed or FontCompletionWay.Taken or FontCompletionWay.Drawn when character.Glyph > 0:
                    given[c] = character.Glyph;
                    made.Add(c);
                    if (Fitted(done.Face, character.Glyph, c) is { } glyph)
                    {
                        given[c] = done.Face.GlyphCount + fitted.Count;
                        fitted.Add(glyph);
                    }

                    break;
            }
        }

        var face = fitted.Count == 0 ? done.Face : new CompletedFontFace(done.Face, given, fitted);
        var glyphs = given.ToFrozenDictionary();
        bool whole = _whole;
        string why = _standIn.Why.Length > 0 ? _standIn.Why : _standIn.SameFont ? "the same font" : "like it";
        _made = _standIn with
        {
            Face = new EmbeddedFace(face, c => glyphs.TryGetValue(c, out int glyph) ? glyph : whole ? face.Glyph(c) : 0, _own) { Named = _standIn.Face },
            Made = made.Count > 0 ? made.ToFrozenSet() : null, Why = made.Count > 0 && !_standIn.Unmatched ? why + ", completed" : _standIn.Why,
        };
    }

    // A made letter or digit as wide as the document says the character is: stretched as far as the options let it be, its
    // strokes as thick as they were (an I is all stroke: only its place grows), in the middle of what is left; null when it
    // is so already, or the width is not known. A sign keeps its shape: the drawer places it.
    private AddedGlyph? Fitted(IFontFace face, int glyph, int codePoint)
    {
        double advance = face.Advance(glyph), units = face.Metrics.UnitsPerEm > 0 ? face.Metrics.UnitsPerEm : 1000;
        if (!Rune.IsLetterOrDigit(new Rune(codePoint)) || !EmbeddedFonts.OneShape(codePoint) || !_widths.TryGetValue(codePoint, out float width) || !(width > 0f) || !(advance > 0) || EmbeddedFonts.AsWide(_widths, face, glyph, codePoint)
            || GlyphShape.Of(face.Outline(glyph)) is not { IsEmpty: false } shape)
        {
            return null;
        }

        double wide = Math.Round(width * units), stretch = Math.Clamp(wide / advance, _way.Least, _way.Most), stroke = FontStyle.Thickness(shape, down: false) ?? 0;
        var stretched = shape.Scaled(stretch, 1).Offset((1 - stretch) * stroke / 2, 0).Moved((wide - advance * stretch) / 2, 0);
        return new AddedGlyph(stretched.ToOutline(), (int)wide, $"u{codePoint:X4}.fitted");
    }
}
