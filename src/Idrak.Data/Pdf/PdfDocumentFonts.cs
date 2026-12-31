// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Data.Pdf;

/// <summary>
/// The fonts a PDF uses, each once, in the order they are met: those of its pages' resources and of what the resources
/// lead to (form XObjects, tiling patterns, graphics states and their soft masks, Type 3 fonts' own resources), of its
/// annotations' appearances, and of its form's default resources. A damaged part is passed over: its fonts are not listed.
/// </summary>
internal sealed class PdfDocumentFonts
{
    private readonly PdfFile _file;
    private readonly HashSet<int> _visited = [];                               // the objects looked through, by number
    private readonly List<DocumentFont> _fonts = [];

    private PdfDocumentFonts(PdfFile file) => _file = file;

    /// <summary>The fonts of the pages <paramref name="pages"/> (each a page's dictionary and the resources it inherits), then the form's.</summary>
    public static IReadOnlyList<DocumentFont> Read(PdfFile file, IReadOnlyList<(PdfValue Node, PdfValue Resources)> pages, IProgress<(int Pages, int Of)>? progress)
    {
        var fonts = new PdfDocumentFonts(file);
        for (int i = 0; i < pages.Count; i++)
        {
            var (node, inherited) = pages[i];
            fonts.Try(() =>
            {
                if (file.Dictionary(node) is not { } page)
                {
                    return;
                }

                fonts.Resources(page.TryGet("Resources"u8, out var own) ? own : inherited, 0);
                foreach (var annotation in file.Resolve(page["Annots"u8]).AsArray?.Items ?? [])
                {
                    fonts.Try(() => fonts.Appearances(annotation));
                }
            });
            progress?.Report((i + 1, pages.Count));
        }

        fonts.Try(() =>
        {
            if (file.Dictionary(file.Trailer["Root"u8]) is { } catalog && file.Dictionary(catalog["AcroForm"u8]) is { } form)
            {
                fonts.Resources(form["DR"u8], 0);
            }
        });
        return fonts._fonts;
    }

    // A part read, or passed over when it is damaged (a limit still fails the read).
    private void Try(Action read)
    {
        try
        {
            read();
        }
        catch (InvalidDataException e) when (!PdfLimit.Is(e))
        {
        }
    }

    // Whether an object is looked through for the first time (one that is no object of its own always is).
    private bool First(PdfValue value) => !value.IsReference || _visited.Add(value.AsReference.Number);

    private void Resources(PdfValue value, int depth)
    {
        if (depth > _file.MaxDepth || !First(value) || _file.Dictionary(value) is not { } resources)
        {
            return;
        }

        Each(resources["Font"u8], font => Font(font, depth));
        Each(resources["XObject"u8], x => Content(x, depth));
        Each(resources["Pattern"u8], pattern => Content(pattern, depth));
        Each(resources["ExtGState"u8], state => State(state, depth));
    }

    private void Each(PdfValue category, Action<PdfValue> read)
    {
        Try(() =>
        {
            var group = _file.Dictionary(category);
            for (int i = 0; i < (group?.Count ?? 0); i++)
            {
                var value = group!.ValueAt(i);
                Try(() => read(value));
            }
        });
    }

    // A form or a tiling pattern: the fonts of its own resources.
    private void Content(PdfValue value, int depth)
    {
        if (First(value) && _file.Resolve(value).AsStream is { } stream && !_file.Resolve(stream.Dictionary["Subtype"u8]).IsName("Image"u8))
        {
            Resources(stream.Dictionary["Resources"u8], depth + 1);
        }
    }

    // A graphics state: the font it sets, and the group its soft mask is made of.
    private void State(PdfValue value, int depth)
    {
        if (!First(value) || _file.Dictionary(value) is not { } state)
        {
            return;
        }

        if (_file.Resolve(state["Font"u8]).AsArray is { Count: > 0 } font)
        {
            Font(font[0], depth);
        }

        if (_file.Dictionary(state["SMask"u8]) is { } mask)
        {
            Content(mask["G"u8], depth);
        }
    }

    private void Appearances(PdfValue value)
    {
        if (First(value) && _file.Dictionary(value) is { } annotation && _file.Dictionary(annotation["AP"u8]) is { } looks)
        {
            for (int i = 0; i < looks.Count; i++)
            {
                // An appearance, or one for each of its states.
                var look = looks.ValueAt(i);
                Try(() =>
                {
                    if (_file.Resolve(look).AsStream is not null)
                    {
                        Content(look, 0);
                    }
                    else
                    {
                        Each(look, state => Content(state, 0));
                    }
                });
            }
        }
    }

    private void Font(PdfValue value, int depth)
    {
        if (!First(value) || _file.Dictionary(value) is not { } dictionary)
        {
            return;
        }

        var font = value.IsReference && _file.Part(PdfFile.FontKey(value.AsReference.Number)) is PdfFont kept ? kept : PdfFonts.Read(_file, dictionary);
        _fonts.Add(font.Info);
        if (_file.Resolve(dictionary["Subtype"u8]).IsName("Type3"u8))
        {
            Resources(dictionary["Resources"u8], depth + 1);
        }
    }
}
