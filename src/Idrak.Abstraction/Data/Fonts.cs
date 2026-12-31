// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Data;

/// <summary>A font's vertical metrics, in font units (y up: the ascender is above the baseline, the descender below, negative).</summary>
/// <param name="UnitsPerEm">Font units per em.</param>
/// <param name="Ascender">Top of the tallest letters above the baseline.</param>
/// <param name="Descender">Bottom of the descenders (negative: below the baseline).</param>
/// <param name="LineGap">Extra space between lines.</param>
public readonly record struct FontMetrics(int UnitsPerEm, int Ascender, int Descender, int LineGap)
{
    /// <summary>The distance from one baseline to the next: ascender, minus descender, plus line gap.</summary>
    public int LineHeight => Ascender - Descender + LineGap;
}

/// <summary>What a step of an outline does; each takes its points from <see cref="GlyphOutline.Points"/> in order.</summary>
public enum OutlineVerb : byte
{
    /// <summary>Starts a contour at one point.</summary>
    Move,

    /// <summary>A straight line to one point.</summary>
    Line,

    /// <summary>A quadratic curve: a control point, then the end point.</summary>
    Quadratic,

    /// <summary>A cubic curve: two control points, then the end point.</summary>
    Cubic,

    /// <summary>Closes the contour (a line back to its start); no point.</summary>
    Close,
}

/// <summary>
/// A glyph's outline in font units (y up): contours of lines and curves, filled by the nonzero winding rule.
/// <see cref="Points"/> holds x, y pairs: one for a move or a line, two for a quadratic curve, three for a cubic.
/// </summary>
public sealed class GlyphOutline
{
    /// <summary>An outline with no contour (a space).</summary>
    public static readonly GlyphOutline Empty = new([], []);

    /// <summary>An outline of <paramref name="verbs"/> and their points (x, y pairs; used directly, not copied).</summary>
    /// <exception cref="ArgumentException">The points are not the verbs' count.</exception>
    public GlyphOutline(OutlineVerb[] verbs, float[] points)
    {
        ArgumentNullException.ThrowIfNull(verbs);
        ArgumentNullException.ThrowIfNull(points);
        int needed = 0;
        foreach (var verb in verbs)
        {
            needed += verb switch { OutlineVerb.Move or OutlineVerb.Line => 2, OutlineVerb.Quadratic => 4, OutlineVerb.Cubic => 6, _ => 0 };
        }

        if (needed != points.Length)
        {
            throw new ArgumentException($"The verbs take {needed / 2} points; {points.Length / 2.0} are given.", nameof(points));
        }

        Verbs = verbs;
        Points = points;
    }

    /// <summary>The steps of the contours.</summary>
    public ReadOnlyMemory<OutlineVerb> Verbs { get; }

    /// <summary>The steps' points, x then y.</summary>
    public ReadOnlyMemory<float> Points { get; }

    /// <summary>Whether there is nothing to fill.</summary>
    public bool IsEmpty => Verbs.Length == 0;

    /// <summary>The smallest box around the points (control points included), or all zero when empty.</summary>
    public (float MinX, float MinY, float MaxX, float MaxY) Bounds()
    {
        var p = Points.Span;
        if (p.Length == 0)
        {
            return default;
        }

        float minX = p[0], maxX = p[0], minY = p[1], maxY = p[1];
        for (int i = 2; i < p.Length; i += 2)
        {
            minX = MathF.Min(minX, p[i]);
            maxX = MathF.Max(maxX, p[i]);
            minY = MathF.Min(minY, p[i + 1]);
            maxY = MathF.Max(maxY, p[i + 1]);
        }

        return (minX, minY, maxX, maxY);
    }
}

/// <summary>
/// One font of a font file: its glyphs by character, their advances and outlines, and its raw tables (the shapers read the
/// layout tables, GSUB, GPOS and GDEF, from <see cref="Table"/>). Safe to use from several threads at once.
/// </summary>
public interface IFontFace
{
    /// <summary>The family name ("DejaVu Sans"), or the file's name when the font has none.</summary>
    string Family { get; }

    /// <summary>The style name ("Bold"), or "Regular".</summary>
    string Style { get; }

    /// <summary>The name of the <see cref="IFontFormat"/> that read it.</summary>
    string Format { get; }

    /// <summary>The vertical metrics.</summary>
    FontMetrics Metrics { get; }

    /// <summary>The number of glyphs (glyph ids are 0 to this minus one; 0 is the missing-character glyph).</summary>
    int GlyphCount { get; }

    /// <summary>The glyph of a Unicode code point, or 0 when the font has none.</summary>
    int Glyph(int codePoint);

    /// <summary>
    /// The code points the face has a glyph for, ascending, each once (<see cref="Glyph"/> may still answer 0 for some of
    /// them; it does for every other); null for a face that does not list them, which is then asked for every code point
    /// there is, 1.1 million of them, by whoever needs them all. A face over another adds its own to that one's list, or
    /// has none where that one has none.
    /// </summary>
    IReadOnlyList<int>? Characters => null;

    /// <summary>A glyph's advance width, in font units.</summary>
    int Advance(int glyph);

    /// <summary>A glyph's outline (<see cref="GlyphOutline.Empty"/> for a glyph with none).</summary>
    GlyphOutline Outline(int glyph);

    /// <summary>The bytes of the table <paramref name="tag"/> ("GSUB"), or empty when the font has none.</summary>
    ReadOnlyMemory<byte> Table(string tag);
}

/// <summary>Reads one kind of font file into its faces; register it with <see cref="FontFormats.Register"/>.</summary>
public interface IFontFormat
{
    /// <summary>The format's name, e.g. "opentype" (names ignore case).</summary>
    string Name { get; }

    /// <summary>The file extensions of the format, with the dot, e.g. ".ttf".</summary>
    IReadOnlyCollection<string> Extensions { get; }

    /// <summary>Whether a file starting with <paramref name="header"/> (its first bytes) is in this format.</summary>
    bool Accepts(ReadOnlySpan<byte> header);

    /// <summary>
    /// The faces of a whole file: one, or each of a collection. A damaged file is an <see cref="InvalidDataException"/>,
    /// a valid file in a variant the format does not read a <see cref="NotSupportedException"/>.
    /// </summary>
    /// <param name="file">The file's bytes (kept by the faces, not copied).</param>
    /// <param name="name">A name for messages and for a face whose font has no family name (the file's name).</param>
    IReadOnlyList<IFontFace> Read(ReadOnlyMemory<byte> file, string name);

    /// <summary>
    /// The faces of a font program a document embeds. The document itself says which glyph each of its codes shows, so
    /// such a program is often less than a font file: a subset with no character map, no names, tables missing, short or
    /// cut off. What is there is read: <see cref="IFontFace.Glyph"/> answers 0 where the program maps no character, and a
    /// damaged glyph fails alone, when its outline is asked. A format that does not implement this reads the program as a
    /// file (<see cref="Read"/>).
    /// </summary>
    /// <param name="program">The program's bytes (kept by the faces, not copied).</param>
    /// <param name="name">A name for messages and for a face whose font has no family name (the document's name for it).</param>
    /// <exception cref="InvalidDataException">Nothing in the program can be drawn (the message says why).</exception>
    /// <exception cref="NotSupportedException">A program in a variant the format does not read.</exception>
    IReadOnlyList<IFontFace> ReadEmbedded(ReadOnlyMemory<byte> program, string name) => Read(program, name);
}

/// <summary>
/// The font file formats, by name (ignoring case). Built in (Idrak.Imaging): "opentype" (.ttf, .otf, .ttc: TrueType and
/// CFF outlines, single fonts and collections), and "cff" and "type1" (bare CFF and Type 1 programs, as documents embed
/// them: read by their first bytes, no file extension). Register another with <see cref="Register"/>.
/// </summary>
public static class FontFormats
{
    /// <summary>The bytes of a file's start that <see cref="IFontFormat.Accepts"/> receives.</summary>
    public const int HeaderBytes = 16;

    private static readonly SlotTable<string, IFontFormat> Registry =
        new(nameof(FontFormats), (slot, app, library) => new GuardedFormat(slot, app, library), StringComparer.OrdinalIgnoreCase, newestFirst: true);

    static FontFormats() => LibraryDefaults.Ensure(typeof(FontFormats));

    /// <summary>Registers <paramref name="format"/> (one of a registered name takes its place; the library's stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IFontFormat format)
    {
        ArgumentNullException.ThrowIfNull(format);
        ArgumentException.ThrowIfNullOrWhiteSpace(format.Name);
        Registry.Register(format.Name, format, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's format <paramref name="name"/> (a built-in name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered format names, the first asked first.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The extensions of the registered formats (with the dot, lower case).</summary>
    public static IReadOnlyCollection<string> Extensions => [.. Registry.Values.SelectMany(f => f.Extensions).Select(e => e.ToLowerInvariant()).Distinct()];

    /// <summary>The format registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is registered under that name.</exception>
    public static IFontFormat Get(string name) => Registry.Find(name)
        ?? throw new NotRegisteredException(nameof(FontFormats), name, Names,
            $"No font format '{name}' is registered ({string.Join(", ", Names)}); add it with FontFormats.Register.");

    /// <summary>The library's format <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IFontFormat? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the format <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>What happens when the app's format <paramref name="name"/> fails.</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Registry.SetPolicy(name, policy, shadowRate);

    /// <summary>
    /// The faces of a font file, read by the format that accepts its first bytes, then mapped: by the map beside the file
    /// (FONT.map.json, <see cref="FontMaps.Sidecars"/>), else by the first registered map that fits a face
    /// (<see cref="FontMaps.Apply(IFontFace)"/>: a legacy font becomes usable directly); a face no map fits is the face read.
    /// A face a map made is converted once into a complete font and kept (<see cref="FontCache"/>), and that font is the
    /// face given back, now and on every later read.
    /// </summary>
    /// <exception cref="InvalidDataException">No registered format reads the file, it is damaged, or the map beside it is not valid.</exception>
    public static IReadOnlyList<IFontFace> Read(string path)
    {
        byte[] file = File.ReadAllBytes(path);
        string name = Path.GetFileNameWithoutExtension(path);
        var read = ReadFaces(file, name);
        return FontCache.Through(file, name, read, FontMaps.ForFile(path, read));
    }

    /// <summary>
    /// The faces of a font file held in memory (kept by the faces, not copied), each mapped by the first registered map
    /// that fits it (<see cref="FontMaps.Apply(IFontFace)"/>); a face no map fits is the face read. A face a map made is
    /// converted once into a complete font and kept (<see cref="FontCache"/>), and that font is the face given back.
    /// </summary>
    /// <exception cref="InvalidDataException">No registered format reads the bytes, or they are damaged.</exception>
    public static IReadOnlyList<IFontFace> Read(ReadOnlyMemory<byte> file, string name = "font")
    {
        var read = ReadFaces(file, name);
        return FontCache.Through(file, name, read, FontMaps.Apply(read));
    }

    /// <summary>
    /// The faces of a font program a document embeds (<see cref="IFontFormat.ReadEmbedded"/>), no map applied: read by the
    /// format that accepts its first bytes, or, when none does or that one cannot read it, by the format
    /// <paramref name="declared"/> names (what the document says the program is: some writers put other bytes before it).
    /// </summary>
    /// <param name="program">The program's bytes (kept by the faces, not copied).</param>
    /// <param name="name">A name for messages and for a face whose font has no family name (the document's name for it).</param>
    /// <param name="declared">The name of the format the document says the program is in ("opentype", "cff", "type1"), or null.</param>
    /// <exception cref="InvalidDataException">No registered format reads the program (the message says why the first asked does not).</exception>
    public static IReadOnlyList<IFontFace> ReadEmbedded(ReadOnlyMemory<byte> program, string name, string? declared = null)
    {
        if (program.IsEmpty)
        {
            throw new InvalidDataException($"{name}: an empty font program.");
        }

        var header = program.Span[..Math.Min(program.Length, HeaderBytes)];
        Exception? first = null;
        IFontFormat? tried = null;
        foreach (var format in Registry.Values)
        {
            if (format.Accepts(header))
            {
                tried = format;
                if (Embedded(format, program, name, ref first) is { } faces)
                {
                    return faces;
                }

                break;
            }
        }

        if (declared is not null && Registry.Find(declared) is { } other && (tried is null || !string.Equals(tried.Name, other.Name, StringComparison.OrdinalIgnoreCase))
            && Embedded(other, program, name, ref first) is { } read)
        {
            return read;
        }

        throw first is null
            ? new InvalidDataException($"{name}: its first bytes ({Convert.ToHexString(header[..Math.Min(header.Length, 8)])}) are no font program of the registered formats ({string.Join(", ", Names)}).")
            : new InvalidDataException(first.Message, first);
    }

    // The program's faces by one format, or null when it reads none (the first reason kept).
    private static IReadOnlyList<IFontFace>? Embedded(IFontFormat format, ReadOnlyMemory<byte> program, string name, ref Exception? first)
    {
        try
        {
            var faces = format.ReadEmbedded(program, name);
            if (faces.Count > 0)
            {
                return faces;
            }

            first ??= new InvalidDataException($"{name}: a {format.Name} program with no font.");
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException)
        {
            first ??= e;
        }
        catch (Exception e) when (e is IndexOutOfRangeException or ArgumentException or OverflowException or InvalidOperationException or KeyNotFoundException)
        {
            first ??= new InvalidDataException($"{name}: a damaged {format.Name} program ({e.Message}).", e);
        }

        return null;
    }

    // The faces as the first format that accepts the file reads them, no map applied.
    internal static IReadOnlyList<IFontFace> ReadFaces(ReadOnlyMemory<byte> file, string name)
    {
        var header = file.Span[..Math.Min(file.Length, HeaderBytes)];
        foreach (var format in Registry.Values)
        {
            if (format.Accepts(header))
            {
                try
                {
                    return format.Read(file, name);
                }
                catch (Exception e) when (e is IndexOutOfRangeException or ArgumentOutOfRangeException or ArgumentException or EndOfStreamException)
                {
                    throw new InvalidDataException($"{name}: a damaged {format.Name} file ({e.Message}).", e);
                }
            }
        }

        throw new InvalidDataException($"{name}: not a font of the registered formats ({string.Join(", ", Names)}); register one with FontFormats.Register.");
    }

    /// <summary>The faces of every font file under <paramref name="folder"/> (and its subfolders) whose extension a format lists, in path order.</summary>
    public static IReadOnlyList<IFontFace> ReadFolder(string folder)
    {
        var extensions = Extensions;
        var faces = new List<IFontFace>();
        foreach (string path in Directory.EnumerateFiles(folder, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal))
        {
            if (extensions.Contains(Path.GetExtension(path).ToLowerInvariant()))
            {
                faces.AddRange(Read(path));
            }
        }

        return faces;
    }

    // An app's format over a built-in: each read falls back on its own, or is compared with the built-in's.
    private sealed class GuardedFormat(Slot slot, IFontFormat app, IFontFormat library) : IFontFormat
    {
        public string Name => app.Name;

        public IReadOnlyCollection<string> Extensions => app.Extensions;

        public bool Accepts(ReadOnlySpan<byte> header)
        {
            try
            {
                return app.Accepts(header);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.Accepts(header);
            }
        }

        public IReadOnlyList<IFontFace> Read(ReadOnlyMemory<byte> file, string name) => Guarded(file, name, embedded: false);

        public IReadOnlyList<IFontFace> ReadEmbedded(ReadOnlyMemory<byte> program, string name) => Guarded(program, name, embedded: true);

        private static IReadOnlyList<IFontFace> Call(IFontFormat format, ReadOnlyMemory<byte> file, string name, bool embedded) =>
            embedded ? format.ReadEmbedded(file, name) : format.Read(file, name);

        private IReadOnlyList<IFontFace> Guarded(ReadOnlyMemory<byte> file, string name, bool embedded)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                var answer = Call(library, file, name, embedded);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        var other = Call(app, file, name, embedded);
                        run.Done(Comparisons.Exact(Shape(answer), Shape(other)));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return answer;
            }

            try
            {
                return Call(app, file, name, embedded);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return Call(library, file, name, embedded);
            }
        }

        private static string Shape(IReadOnlyList<IFontFace> faces) => string.Join("; ", faces.Select(f => $"{f.Family} {f.Style} {f.GlyphCount} {f.Metrics}"));
    }
}

/// <summary>How a rasterizer finds an outline's inside (<see cref="IOutlineRasterizer.Fill(GlyphOutline, float, float, float, Span{float}, int, int, OutlineFill)"/>).</summary>
public enum OutlineFill : byte
{
    /// <summary>
    /// The rasterizer's own glyph drawing, the default: a glyph's contours, which never wind against each other, filled by
    /// the nonzero rule over the outline's whole box (what every glyph and page has always been drawn with).
    /// </summary>
    Glyph,

    /// <summary>
    /// The nonzero winding rule for contours that overlap in any direction: a point is inside when the contours wind around
    /// it a nonzero number of times, either way. Only the target's rows and columns are worked (an outline may reach far
    /// past them: a band of a page).
    /// </summary>
    NonZero,

    /// <summary>The even-odd rule: a point is inside when a ray from it crosses the contours an odd number of times. Only the target is worked, as <see cref="NonZero"/>.</summary>
    EvenOdd,
}

/// <summary>
/// Fills outlines into coverage: how much of each pixel the shape covers, 0 to 1. Register one with
/// <see cref="OutlineRasterizers.Register"/>.
/// </summary>
public interface IOutlineRasterizer
{
    /// <summary>The rasterizer's name (names ignore case).</summary>
    string Name { get; }

    /// <summary>
    /// Adds <paramref name="outline"/> to <paramref name="coverage"/> (<paramref name="height"/> rows of
    /// <paramref name="width"/>, row 0 at the top): the outline is scaled by <paramref name="scale"/> pixels per font
    /// unit, flipped so y grows downwards, and its origin placed at (<paramref name="x"/>, <paramref name="y"/>) pixels
    /// (the baseline at y). A pixel's coverage combines with what is there as ink over ink: 1 - (1 - a)(1 - b).
    /// </summary>
    void Fill(GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height);

    /// <summary>
    /// <see cref="Fill(GlyphOutline, float, float, float, Span{float}, int, int)"/> by <paramref name="rule"/>:
    /// <see cref="OutlineFill.Glyph"/> is that fill itself; <see cref="OutlineFill.NonZero"/> and
    /// <see cref="OutlineFill.EvenOdd"/> find the inside of contours that overlap in any direction, working only the
    /// target's pixels. A rasterizer that does not implement this overload fills the glyph rule alone.
    /// </summary>
    /// <exception cref="NotSupportedException">The rasterizer has no such rule (the message names it).</exception>
    void Fill(GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height, OutlineFill rule)
    {
        if (rule != OutlineFill.Glyph)
        {
            throw new NotSupportedException($"The outline rasterizer '{Name}' fills glyphs by its own rule only, not by the {rule} rule; register one that implements it with OutlineRasterizers.Register.");
        }

        Fill(outline, scale, x, y, coverage, width, height);
    }

    /// <summary>
    /// <see cref="Fill(GlyphOutline, float, float, float, Span{float}, int, int, OutlineFill)"/> with each curve flattened
    /// into lines that stray at most <paramref name="flatness"/> pixels from it (a page drawer's
    /// <see cref="DocumentDrawOptions.FillFlatness"/>). A rasterizer that does not implement this overload flattens by its
    /// own measure.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="flatness"/> is not more than 0 and finite.</exception>
    /// <exception cref="NotSupportedException">The rasterizer has no such rule (the message names it).</exception>
    void Fill(GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height, OutlineFill rule, float flatness)
    {
        if (!(flatness > 0f) || !float.IsFinite(flatness))
        {
            throw new ArgumentOutOfRangeException(nameof(flatness), flatness, "A curve's flatness is more than 0 pixels and finite.");
        }

        Fill(outline, scale, x, y, coverage, width, height, rule);
    }
}

/// <summary>
/// The outline rasterizers, by name. Built in (Idrak.Imaging): "coverage" (exact area coverage per pixel, no hinting; the
/// glyph rule by default, and the nonzero and even-odd rules for contours that overlap, <see cref="OutlineFill"/>).
/// </summary>
public static class OutlineRasterizers
{
    /// <summary>The library's rasterizer.</summary>
    public const string Coverage = "coverage";

    private static readonly SlotTable<string, IOutlineRasterizer> Registry =
        new(nameof(OutlineRasterizers), (slot, app, library) => new GuardedRasterizer(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static OutlineRasterizers() => LibraryDefaults.Ensure(typeof(OutlineRasterizers));

    /// <summary>Registers <paramref name="rasterizer"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IOutlineRasterizer rasterizer)
    {
        ArgumentNullException.ThrowIfNull(rasterizer);
        ArgumentException.ThrowIfNullOrWhiteSpace(rasterizer.Name);
        Registry.Register(rasterizer.Name, rasterizer, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's rasterizer of that name (the library's, if any, answers again).</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The rasterizer of that name.</summary>
    /// <exception cref="NotSupportedException">None is registered under that name.</exception>
    public static IOutlineRasterizer Get(string name = Coverage) => Registry.Find(name)
        ?? throw new NotRegisteredException(nameof(OutlineRasterizers), name, Names,
            $"No outline rasterizer '{name}' is registered ({string.Join(", ", Names)}); add it with OutlineRasterizers.Register.");

    /// <summary>The library's rasterizer of that name, or null.</summary>
    public static IOutlineRasterizer? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the rasterizer of that name.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>What happens when the app's rasterizer of that name fails.</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Registry.SetPolicy(name, policy, shadowRate);

    // An app's rasterizer over the library's: a failed fill is redone by the library's (on a copy, so a half fill is not kept).
    private sealed class GuardedRasterizer(Slot slot, IOutlineRasterizer app, IOutlineRasterizer library) : IOutlineRasterizer
    {
        public string Name => app.Name;

        public void Fill(GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height) =>
            Fill(outline, scale, x, y, coverage, width, height, OutlineFill.Glyph);

        public void Fill(GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height, OutlineFill rule) =>
            Guarded(outline, scale, x, y, coverage, width, height, rule, null);

        public void Fill(GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height, OutlineFill rule, float flatness) =>
            Guarded(outline, scale, x, y, coverage, width, height, rule, flatness);

        // The fill by the rule, with the flatness when one was asked for (each rasterizer called the way it was).
        private void Guarded(GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height, OutlineFill rule, float? flatness)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                float[]? before = run is null ? null : coverage.ToArray();
                Call(library, outline, scale, x, y, coverage, width, height, rule, flatness);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        Call(app, outline, scale, x, y, before, width, height, rule, flatness);
                        run.Done(Comparisons.Difference(coverage.ToArray(), before!, 1e-3f));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return;
            }

            float[]? copy = slot.Policy == SlotPolicy.FallBack ? coverage.ToArray() : null;   // only a fallback needs the coverage before
            try
            {
                Call(app, outline, scale, x, y, coverage, width, height, rule, flatness);
            }
            catch (Exception e) when (slot.Failed(e))                       // true only under FallBack, which made the copy
            {
                copy?.CopyTo(coverage);
                Call(library, outline, scale, x, y, coverage, width, height, rule, flatness);
            }
        }

        private static void Call(IOutlineRasterizer rasterizer, GlyphOutline outline, float scale, float x, float y, Span<float> coverage, int width, int height, OutlineFill rule, float? flatness)
        {
            if (flatness is { } f)
            {
                rasterizer.Fill(outline, scale, x, y, coverage, width, height, rule, f);
            }
            else
            {
                rasterizer.Fill(outline, scale, x, y, coverage, width, height, rule);
            }
        }
    }
}
