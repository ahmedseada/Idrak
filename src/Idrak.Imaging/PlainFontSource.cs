// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// "plain" (<see cref="DocumentFontSources.Plain"/>): the characters no other place has a font for, drawn by the font
/// completer from its strokes alone (<see cref="StandInCompletion"/>), with nothing to look like but what the document says
/// of its font: its weight (stated, or by its name), its lean, which the drawer gives any upright face that stands in for a
/// leaning font, and its characters' widths. Asked when every other place has
/// been and none has them, so it takes the place of nothing; letters that join are joined, and a glyph the document gives no
/// character is not drawn.
/// </summary>
internal sealed class PlainFontSource : IDocumentFontSource
{
    public string Name => DocumentFontSources.Plain;

    public string Summary => "Idrak's own plain letters, drawn from strokes in the font's weight, lean and widths, for what no other place has";

    public bool HoldsBack => true;

    public string? Place(DocumentDrawOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (FontCompletionOptions.IsOff(options.FontCompletion))
        {
            return null;
        }

        _ = FontCompleters.Get(options.FontCompleter);                         // not registered: refused here, once a drawing
        return "Idrak's own plain letters";
    }

    public DocumentStandIn? Find(DocumentFontRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return request.LastResort && request.Text.Length > 0
            ? StandInCompletion.Of(request, new DocumentStandIn(FontCompleters.Plain(request.Font.Name, request.Font.Weight), SameFont: false) { Unmatched = true, Why = "drawn from strokes, with no font to match" }) : null;
    }
}
