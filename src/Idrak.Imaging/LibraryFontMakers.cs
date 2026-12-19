// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// The outline tracers by name, case ignored (<see cref="OutlineTracers"/>' names): <c>contour</c> (the ink's edge at a
/// level, traced in one pass, simplified into lines and quadratic curves, its corners kept). A tracer of one's own
/// implements <see cref="IOutlineTracer"/> and is handed over in a list, asked by its <see cref="IOutlineTracer.Name"/>
/// before the library's; another name is not registered.
/// </summary>
public static class LibraryOutlineTracers
{
    /// <summary>"contour": the library's tracer.</summary>
    public static IOutlineTracer Contour { get; } = new ContourTracer();

    /// <summary>The library's tracers' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [OutlineTracers.Contour];

    /// <summary>The tracer <paramref name="name"/> (case ignored): the first of <paramref name="own"/> of that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IOutlineTracer Of(string name, IReadOnlyList<IOutlineTracer>? own = null) => Find(name, own)
        ?? throw new NotSupportedException($"The outline tracer '{name}' is not registered (the library's: {string.Join(", ", Names)}; handed over: "
                                           + $"{(own is null || own.Count == 0 ? "none" : string.Join(", ", own.Select(t => t.Name)))}).");

    /// <summary>The tracer <paramref name="name"/> (see <see cref="Of"/>), or null when neither list has it.</summary>
    public static IOutlineTracer? Find(string name, IReadOnlyList<IOutlineTracer>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        string asked = name.Trim();
        if (own is not null)
        {
            foreach (var tracer in own)
            {
                if (tracer.Name.Equals(asked, StringComparison.OrdinalIgnoreCase))
                {
                    return tracer;
                }
            }
        }

        return asked.Equals(OutlineTracers.Contour, StringComparison.OrdinalIgnoreCase) ? Contour : null;
    }
}

/// <summary>
/// The font makers by name, case ignored (<see cref="FontMakers"/>' names): <c>traced</c> (each glyph traced at its
/// baseline and size, the metrics and advances measured from the ink, the forms, ligatures, marks and alternates made into
/// a font map's layout tables). A maker of one's own implements <see cref="IFontMaker"/> and is handed over in a list,
/// asked by its <see cref="IFontMaker.Name"/> before the library's; another name is not registered.
/// </summary>
public static class LibraryFontMakers
{
    /// <summary>"traced": the library's maker (its tracer the request's, <see cref="FontMakerRequest.Tracer"/>).</summary>
    public static IFontMaker Traced { get; } = new TracedFontMaker();

    /// <summary>The library's makers' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [FontMakers.Traced];

    /// <summary>The maker <paramref name="name"/> (case ignored): the first of <paramref name="own"/> of that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IFontMaker Of(string name, IReadOnlyList<IFontMaker>? own = null) => Find(name, own)
        ?? throw new NotSupportedException($"The font maker '{name}' is not registered (the library's: {string.Join(", ", Names)}; handed over: "
                                           + $"{(own is null || own.Count == 0 ? "none" : string.Join(", ", own.Select(m => m.Name)))}).");

    /// <summary>The maker <paramref name="name"/> (see <see cref="Of"/>), or null when neither list has it.</summary>
    public static IFontMaker? Find(string name, IReadOnlyList<IFontMaker>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        string asked = name.Trim();
        if (own is not null)
        {
            foreach (var maker in own)
            {
                if (maker.Name.Equals(asked, StringComparison.OrdinalIgnoreCase))
                {
                    return maker;
                }
            }
        }

        return asked.Equals(FontMakers.Traced, StringComparison.OrdinalIgnoreCase) ? Traced : null;
    }
}
