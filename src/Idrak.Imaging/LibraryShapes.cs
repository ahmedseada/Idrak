// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Idrak.Imaging's shapes and shape profiles, by name: fixed lists of its own, walked in order, each asked its name (case
/// ignored), after the shapes a caller hands over. The shapes: line, polyline, polygon, box, grid, circle, ellipse, arc,
/// arrow, fill, hatch and text, and the ornaments' pieces ring-text, lettering, star, shield and scribble. The profiles:
/// none, grid, ruled, boxed, text-grid-text, framed and circled, and the letter's emblems, stamps and signature
/// (<see cref="Ornaments"/>). Another name is not registered.
/// </summary>
public static class LibraryShapes
{
    // The library's shapes, in the order they are asked.
    private static readonly IShape[] Own =
    [
        new LineShape(), new PolylineShape(), new PolygonShape(), new BoxShape(), new GridShape(), new CircleShape(), new EllipseShape(), new ArcShape(),
        new ArrowShape(), new FillShape(), new HatchShape(), new TextShape(), new RingTextShape(), new LetteringShape(), new StarShape(), new ShieldShape(),
        new ScribbleShape(),
    ];

    // The library's profiles, made the first time one is asked for (parsed over the library's shapes, in the order they are asked).
    private static readonly Lazy<ShapeProfile[]> Made = new(MakeProfiles);

    /// <summary>The library's shapes, in the order they are asked.</summary>
    public static IReadOnlyList<IShape> All => Own;

    /// <summary>The library's profiles, in the order they are asked.</summary>
    public static IReadOnlyList<ShapeProfile> Profiles => Made.Value;

    /// <summary>The library's shapes' names, for messages.</summary>
    public static string Names => string.Join(", ", Own.Select(s => s.Name));

    /// <summary>The library's profiles' names, for messages.</summary>
    public static string ProfileNames => string.Join(", ", Made.Value.Select(p => p.Name));

    /// <summary>
    /// The shape <paramref name="name"/> names: the first of <paramref name="shapes"/> (the caller's), then of the
    /// library's, whose name it is (case ignored); null when none is.
    /// </summary>
    public static IShape? Of(string name, IReadOnlyList<IShape>? shapes = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        string asked = name.Trim();
        foreach (var shape in shapes ?? [])
        {
            if (shape.Name.Equals(asked, StringComparison.OrdinalIgnoreCase))
            {
                return shape;
            }
        }

        foreach (var shape in Own)
        {
            if (shape.Name.Equals(asked, StringComparison.OrdinalIgnoreCase))
            {
                return shape;
            }
        }

        return null;
    }

    /// <summary>The shape <paramref name="name"/> names (see <see cref="Of"/>).</summary>
    /// <exception cref="NotSupportedException">None is: not registered, naming the library's.</exception>
    public static IShape Get(string name, IReadOnlyList<IShape>? shapes = null) =>
        Of(name, shapes) ?? throw new NotSupportedException($"The shape '{name}' is not registered (Idrak.Imaging's: {Names}).");

    /// <summary>A lookup of the shapes <paramref name="shapes"/> hands over, then the library's: what a pipeline or a profile written as text names its shapes through.</summary>
    public static Func<string, IShape?> Lookup(IReadOnlyList<IShape>? shapes = null) => shapes is null ? Library : name => Of(name, shapes);

    // The library's shapes alone, one delegate for every parse.
    private static readonly Func<string, IShape?> Library = name => Of(name);

    /// <summary>The pipeline written as text (<see cref="ShapePipeline.Parse"/>) over the shapes handed over, then the library's.</summary>
    /// <exception cref="ArgumentException">An unknown shape or option, or a bad value.</exception>
    public static ShapePipeline Pipeline(string? text, IReadOnlyList<IShape>? shapes = null) => ShapePipeline.Parse(text, Lookup(shapes), () => Names);

    /// <summary>
    /// The profile <paramref name="nameOrText"/> names: the first of <paramref name="profiles"/> (the caller's), then of the
    /// library's, of that name; or, when it names none and is written as a profile (<see cref="ShapeProfile.IsWritten"/>),
    /// a profile written as that text ("custom") over the shapes handed over, then the library's.
    /// </summary>
    /// <exception cref="NotSupportedException">A name that is not registered.</exception>
    /// <exception cref="ArgumentException">A profile written as text that does not parse.</exception>
    public static IShapeProfile Profile(string nameOrText, IReadOnlyList<IShapeProfile>? profiles = null, IReadOnlyList<IShape>? shapes = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nameOrText);
        string text = nameOrText.Trim();
        foreach (var profile in profiles ?? [])
        {
            if (profile.Name.Equals(text, StringComparison.OrdinalIgnoreCase))
            {
                return profile;
            }
        }

        foreach (var profile in Made.Value)
        {
            if (profile.Name.Equals(text, StringComparison.OrdinalIgnoreCase))
            {
                return profile;
            }
        }

        var lookup = Lookup(shapes);
        return ShapeProfile.IsWritten(text, lookup) ? new ShapeProfile("custom", text, lookup, known: () => Names)
            : throw new NotSupportedException($"The shape profile '{text}' is not registered (Idrak.Imaging's: {ProfileNames}); or write one as text (such as grid=auto x 3..6,row-height=1.4..2).");
    }

    /// <summary>
    /// The profiles <paramref name="list"/> names or writes, separated by '|' (each as <see cref="Profile"/> takes it), in
    /// order: a page draws one of them, so a name given twice is drawn twice as often.
    /// </summary>
    /// <exception cref="ArgumentException">An empty list or item, or a profile written as text that does not parse.</exception>
    /// <exception cref="NotSupportedException">A name that is not registered.</exception>
    public static IReadOnlyList<IShapeProfile> Choices(string list, IReadOnlyList<IShapeProfile>? profiles = null, IReadOnlyList<IShape>? shapes = null)
    {
        ArgumentNullException.ThrowIfNull(list);
        var items = list.Split('|', StringSplitOptions.TrimEntries);
        if (items.Any(i => i.Length == 0))
        {
            throw new ArgumentException($"Shape profiles are names or profiles written as text between '|', none empty, not '{list}'.", nameof(list));
        }

        var chosen = new IShapeProfile[items.Length];
        for (int i = 0; i < items.Length; i++)
        {
            chosen[i] = Profile(items[i], profiles, shapes);
        }

        return chosen;
    }

    // Generic page looks, each written as a profile, then the letter's ornaments.
    private static ShapeProfile[] MakeProfiles()
    {
        ShapeProfile Make(string name, string text, string summary) => new(name, text, Library, summary, () => Names);
        return
        [
            Make("none", "", "no shapes: the text set in rows, nothing drawn"),
            Make("grid", "grid=auto x auto", "a grid fitted to the text: a row a line, a column a unit of its longest line"),
            Make("ruled", "grid=auto x 1,inner=rows,border=bottom", "a line under every text line: a region a line"),
            Make("boxed", "grid=auto x 1,inner=off", "a box around the text: a region a line"),
            Make("text-grid-text", "text,lines=2,flow=down,grid=auto x auto,flow=down,text,lines=1,flow=down",
                "two lines of paragraphs, a grid of the lines between (a row a line), a closing line of paragraph, stacked down the page"),
            Make("framed", "box,holds=paragraphs,flow=down,pad=0.6", "a box around every line of the text, set as wrapped paragraphs"),
            Make("circled", "circle,holds=paragraphs,flow=down,pad=0.3", "a ring with the text written inside it, its lines shortened to the ring"),
            .. Ornaments.Profiles.Select(p => Make(p.Name, p.Text, p.Summary)),
        ];
    }
}
