// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Text;

namespace Idrak.Imaging;

/// <summary>
/// "coverage", the library's page drawer (<see cref="DocumentPageDrawers.Coverage"/>): any <see cref="DocumentPage"/>
/// drawn part by part in content order onto its pixels at <see cref="DocumentDrawOptions.PixelsPerPoint"/>. Fills by their
/// rule and strokes (the options' pen gives a stroke's points, <see cref="DocumentStroker"/> its outline: caps, joins,
/// miter limit, dashes) through the options' outline rasterizer (<see cref="OutlineRasterizers"/>, the nonzero and
/// even-odd rules); glyph runs through their faces' outlines (a run whose font the document does not embed, or whose
/// program cannot be read, with a stand-in <see cref="DocumentDrawOptions.FontMatcher"/> finds in
/// <see cref="DocumentDrawOptions.Fonts"/>, <see cref="DocumentStandIns"/>, else left out; both counted);
/// images placed by their matrix (<see cref="DocumentImageSampler"/>: each pixel the mean of the image under it, a much
/// magnified one's pixels as blocks), stencils in their colour, masks and opacity; upright edges on whole pixels
/// (<see cref="DocumentDrawOptions.WholePixels"/>); shadings (axial, radial, function-based, meshes of
/// triangles) and tilings; clips (paths, and text); soft masks, transparency groups (isolated, knockout) and the sixteen
/// blend modes; the page a group of its own when parts of it blend; then, unless <see cref="DocumentParts.Annotations"/> is left out, each annotation's appearance (or, with none, its
/// look from its properties, <see cref="DocumentAnnotationLooks"/>) over the page's content, in the page's order. The page
/// is drawn band by band (rows in order), the bands spread over the cores: a large
/// page at a high resolution holds one band of coverage and colour a core, besides its pixels. Safe from several threads.
/// </summary>
internal sealed class CoverageDocumentDrawer : IDocumentPageDrawer
{
    private static readonly float[] Levels = [.. Enumerable.Range(0, 256).Select(k => k * (1f / 255f))];

    public string Name => DocumentPageDrawers.Coverage;

    public string Summary => "a page's paths, glyph runs, images, shadings and tilings in content order, under their clips, soft masks and groups, by exact area coverage, band by band";

    public DocumentDrawing Draw(DocumentPage page, DocumentDrawOptions options)
    {
        ArgumentNullException.ThrowIfNull(page);
        ArgumentNullException.ThrowIfNull(options);
        var (width, height) = DocumentPageDrawers.PixelSize(page, options);
        var context = new DrawContext(options, page.DocumentFonts);
        var map = new Affine(options.PixelsPerPoint, 0, 0, options.PixelsPerPoint, 0, 0);
        var scene = DocumentScene.Build(page, map, width, height, context, options.Parts, options.Hidden);

        // Annotations, unless left out: each one's appearance (whole: it is the annotation's look), or its look from its
        // properties, over the page's content, in the page's order.
        var annotations = (options.Parts & DocumentParts.Annotations) != 0 ? Annotations(page, map, width, height, context, options) : [];
        bool grey = options.Colour == DocumentDrawColour.Grey;
        var planes = new byte[grey ? 1 : 3][];
        for (int c = 0; c < planes.Length; c++)
        {
            planes[c] = GC.AllocateUninitializedArray<byte>(width * height);
        }

        var paper = options.Background.Light;
        int rows = BandRows(width, options.BandPixels, options.MinBandRows, options.MaxBandRows);
        int bands = (height + rows - 1) / rows;
        HostParallel.For(bands, 1, (first, last) =>
        {
            float[] surface = ArrayPool<float>.Shared.Rent(4 * width * rows);
            try
            {
                for (int band = first; band < last; band++)
                {
                    int top = band * rows, count = Math.Min(rows, height - top);
                    var target = surface.AsSpan(0, 4 * width * count);
                    if (scene.Blends)
                    {
                        // The page is a group of its own (ISO 32000-2, 11.4.7): its parts blend with one another, and what
                        // they make is laid over the paper; drawn onto the paper they would blend with its white.
                        target.Clear();
                        scene.Render(target, top, count);
                        Under(target, paper.Red, paper.Green, paper.Blue);
                    }
                    else
                    {
                        Fill(target, paper.Red, paper.Green, paper.Blue, 1f);
                        scene.Render(target, top, count);
                    }

                    foreach (var annotation in annotations)
                    {
                        annotation.Render(target, top, count);
                    }

                    Write(target, planes, top, count, width);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(surface);
            }
        });

        context.ReportUnread();
        return new DocumentDrawing(new ImageData(planes, height, width, Levels), context.Issues());
    }

    // The page's annotations as scenes drawn over its content, in the page's order: each by its appearance, or, with none,
    // by its look from its properties (DocumentAnnotationLooks); those its flags or kind keep off the page are not drawn
    // (Shown), and one drawn from its text alone (free text with no appearance) is counted as not drawn.
    private static List<DocumentScene> Annotations(DocumentPage page, Affine map, int width, int height, DrawContext context, DocumentDrawOptions options)
    {
        var scenes = new List<DocumentScene>();
        foreach (var annotation in page.Annotations)
        {
            if (!Shown(annotation, options.Printed))
            {
                continue;
            }

            var look = annotation.Appearance ?? DocumentAnnotationLooks.Look(annotation, page.Width, page.Height);
            if (look is null)
            {
                if (annotation.Kind != DocumentAnnotationKinds.Widget)
                {
                    context.Issue(DocumentIssue.NotDrawn, $"page {page.Index + 1}: a {annotation.Kind} annotation with no appearance (its look comes from its text alone)");
                }

                continue;
            }

            scenes.Add(DocumentScene.Build(look, map, width, height, context, DocumentParts.Text | DocumentParts.Images | DocumentParts.Paths, options.Hidden));
        }

        return scenes;
    }

    // Whether an annotation is drawn (ISO 32000-2, 12.5.3): never a hidden one, a popup (a viewer's own window) or an
    // invisible one of a kind of its own with no appearance; on screen, not one with NoView; printed, only one with Print.
    internal static bool Shown(DocumentAnnotation annotation, bool printed)
    {
        var flags = annotation.Flags;
        if ((flags & DocumentAnnotationFlags.Hidden) != 0 || annotation.Kind == DocumentAnnotationKinds.Popup
            || ((flags & DocumentAnnotationFlags.Invisible) != 0 && annotation.Appearance is null && !DocumentAnnotationKinds.Known(annotation.Kind)))
        {
            return false;
        }

        return printed ? (flags & DocumentAnnotationFlags.Print) != 0 : (flags & DocumentAnnotationFlags.NoView) == 0;
    }

    // A band holds about `pixels` pixels (DocumentDrawOptions.BandPixels, 128 Ki unless set: every buffer a band needs a
    // few MiB at most), from `minRows` to `maxRows` rows (8 to 1,024 unless set); refused when the bounds cross or a band's
    // colours would pass what one array holds.
    internal static int BandRows(int width, int pixels, int minRows, int maxRows)
    {
        if (minRows > maxRows)
        {
            throw new ArgumentOutOfRangeException(nameof(minRows), minRows, $"DocumentDrawOptions.MinBandRows ({minRows}) is more than MaxBandRows ({maxRows}): a band cannot hold both.");
        }

        int rows = Math.Clamp(pixels / Math.Max(1, width), minRows, maxRows);
        return 4L * Math.Max(1, width) * rows <= Array.MaxLength ? rows
            : throw new ArgumentOutOfRangeException(nameof(pixels), rows, $"A band of {rows} rows of {width} pixels is more than one array holds: lower DocumentDrawOptions.MinBandRows or BandPixels.");
    }

    internal static void Fill(Span<float> rgba, float r, float g, float b, float a)
    {
        for (int i = 0; i < rgba.Length; i += 4)
        {
            rgba[i] = r * a;
            rgba[i + 1] = g * a;
            rgba[i + 2] = b * a;
            rgba[i + 3] = a;
        }
    }

    // An opaque colour laid under premultiplied pixels.
    private static void Under(Span<float> rgba, float r, float g, float b)
    {
        for (int i = 0; i < rgba.Length; i += 4)
        {
            float left = 1f - rgba[i + 3];
            if (left > 0f)
            {
                rgba[i] += r * left;
                rgba[i + 1] += g * left;
                rgba[i + 2] += b * left;
                rgba[i + 3] = 1f;
            }
        }
    }

    // The band's colours as bytes (grey: the luma 0.299 R + 0.587 G + 0.114 B), rounded to the nearest level.
    private static void Write(ReadOnlySpan<float> rgba, byte[][] planes, int top, int rows, int width)
    {
        int at = top * width;
        int n = rows * width;
        if (planes.Length == 1)
        {
            var plane = planes[0].AsSpan(at, n);
            for (int i = 0; i < n; i++)
            {
                float v = 0.299f * rgba[4 * i] + 0.587f * rgba[4 * i + 1] + 0.114f * rgba[4 * i + 2];
                plane[i] = Byte(v);
            }

            return;
        }

        var red = planes[0].AsSpan(at, n);
        var green = planes[1].AsSpan(at, n);
        var blue = planes[2].AsSpan(at, n);
        for (int i = 0; i < n; i++)
        {
            red[i] = Byte(rgba[4 * i]);
            green[i] = Byte(rgba[4 * i + 1]);
            blue[i] = Byte(rgba[4 * i + 2]);
        }
    }

    private static byte Byte(float v) => (byte)(Math.Clamp(v, 0f, 1f) * 255f + 0.5f);
}

/// <summary>An affine map (x, y) to (A x + C y + E, B x + D y + F), in doubles.</summary>
internal readonly record struct Affine(double A, double B, double C, double D, double E, double F)
{
    public static Affine Identity { get; } = new(1, 0, 0, 1, 0, 0);

    public static Affine Of(DocumentMatrix m) => new(m.A, m.B, m.C, m.D, m.E, m.F);

    public (double X, double Y) Apply(double x, double y) => (A * x + C * y + E, B * x + D * y + F);

    /// <summary>This map, then <paramref name="next"/>.</summary>
    public Affine Then(Affine next) => new(next.A * A + next.C * B, next.B * A + next.D * B, next.A * C + next.C * D, next.B * C + next.D * D,
        next.A * E + next.C * F + next.E, next.B * E + next.D * F + next.F);

    public double Determinant => A * D - B * C;

    /// <summary>How far it stretches lengths on average: the square root of its determinant's size.</summary>
    public double Scale => Math.Sqrt(Math.Abs(Determinant));

    public bool Invertible => Determinant != 0 && double.IsFinite(Determinant);

    public Affine Inverse()
    {
        double det = Determinant;
        return new Affine(D / det, -B / det, -C / det, A / det, (C * F - D * E) / det, (B * E - A * F) / det);
    }
}

/// <summary>
/// What one drawing uses: the options, the rasterizer, the pen and its settings, the places other fonts are looked for in
/// (the page's document's among them: `documentFonts`), and the issues met (counted, from any band).
/// </summary>
internal sealed class DrawContext(DocumentDrawOptions options, Func<IReadOnlyList<DocumentFont>>? documentFonts = null)
{
    private readonly Lock _gate = new();
    private readonly Dictionary<(string Kind, string Detail), int> _issues = [];
    private readonly List<(string Kind, string Detail)> _order = [];

    public DocumentDrawOptions Options { get; } = options;

    public IOutlineRasterizer Rasterizer { get; } = OutlineRasterizers.Get(options.Rasterizer);

    public IPen Pen { get; } = Pens.Get(options.Pen);

    public PenSettings PenSettings => _penSettings ??= Pen.Read(PageOptions.None);

    private PenSettings? _penSettings;

    public void Issue(string kind, string detail, int count = 1)
    {
        lock (_gate)
        {
            var key = (kind, detail);
            if (_issues.TryGetValue(key, out int seen))
            {
                _issues[key] = seen + count;
                return;
            }

            _issues[key] = count;
            _order.Add(key);
        }
    }

    public IReadOnlyList<DocumentIssue> Issues()
    {
        lock (_gate)
        {
            return [.. _order.Select(k => new DocumentIssue(k.Kind, k.Detail, _issues[k]))];
        }
    }

    private readonly Dictionary<(DocumentFont Font, string Text), FoundFace?> _standIns = [];
    private readonly Dictionary<string, DocumentFont> _named = new(StringComparer.Ordinal);
    private readonly Dictionary<DocumentFont, Dictionary<int, float>> _widths = [];
    private readonly Dictionary<(DocumentFont Font, IFontFace Face), bool> _agree = [];

    /// <summary>A run's font as its document describes it, or, for a format that gives a name alone, the font of that name.</summary>
    public DocumentFont FontOf(DocumentTextRun run)
    {
        if (run.FontInfo is { } font)
        {
            return font;
        }

        lock (_gate)
        {
            string name = run.Font ?? "";
            return _named.TryGetValue(name, out var known) ? known : _named[name] = new DocumentFont(run.Font);
        }
    }

    // A place fonts are looked for in, as an issue names it.
    private sealed class FontPlace(IDocumentFontSource source, string name)
    {
        public IDocumentFontSource Source => source;

        public string Name => name;

        public bool Asked { get; set; }

        public bool Failed { get; set; }
    }

    /// <summary>A face found to stand in, and which of the places asked (in the options' order) gave it.</summary>
    internal sealed record FoundFace(DocumentStandIn StandIn, int Place);

    private FontPlace[]? _places;

    // The places the options name, in their order, those with somewhere to look: found when a font without a face is first met.
    private FontPlace[] Places()
    {
        lock (_gate)
        {
            if (_places is { } known)
            {
                return known;
            }

            var places = new List<FontPlace>();
            var unregistered = new HashSet<string>(StringComparer.Ordinal);
            foreach (string name in DocumentFontSources.Listed(Options.FontSources))
            {
                if (DocumentFontSources.Find(name) is not { } source)
                {
                    Issue(DocumentIssue.NotSupported, $"\"{name}\", a place fonts are to be looked for in, is not registered and is passed over (DocumentDrawOptions.FontSources, {DocumentDrawOptions.FontSourcesVariable}; registered: {string.Join(", ", DocumentFontSources.Names)})");
                }
                else
                {
                    try
                    {
                        if (source.Place(Options) is { } place)
                        {
                            places.Add(new FontPlace(source, place));
                        }
                    }
                    catch (NotRegisteredException e) when (!unregistered.Add(e.Message))
                    {
                        // Said for another place that needs the same.
                    }
                    catch (NotRegisteredException e)
                    {
                        Issue(DocumentIssue.NotSupported, $"\"{name}\", a place fonts are to be looked for in, is passed over: {e.Message}");
                    }
                }
            }

            return _places = [.. places];
        }
    }

    /// <summary>The places looked in, as an issue names them; "" when there is none.</summary>
    public string PlacesLookedIn => string.Join(", ", Places().Select(p => p.Name).Distinct(StringComparer.Ordinal));

    /// <summary>Where <paramref name="face"/> was found to stand in for <paramref name="font"/> and why it was chosen, as an issue says it: "from this machine's fonts: made to its widths".</summary>
    public string Chosen(DocumentFont font, IFontFace face)
    {
        lock (_gate)
        {
            // Letters shaped across runs may show a face found for the next run's font.
            return _chosen.TryGetValue((font, face), out string? chosen) || _chosen.TryGetValue((null, face), out chosen) ? chosen : "";
        }
    }

    // A face may be the font itself for one font and only like another.
    private readonly Dictionary<(DocumentFont? Font, IFontFace Face), string> _chosen = [];
    private readonly Dictionary<IFontFace, IReadOnlySet<int>> _madeOf = new(ReferenceEqualityComparer.Instance);
    private readonly HashSet<IFontFace> _unmatched = new(ReferenceEqualityComparer.Instance);
    private readonly HashSet<(int Place, DocumentFont Font)> _refused = [];

    /// <summary>Whether a face that stands in draws <paramref name="codePoint"/> with a shape made to look like the font, not found.</summary>
    public bool IsMade(IFontFace face, int codePoint)
    {
        lock (_gate)
        {
            return _madeOf.Count > 0 && _madeOf.TryGetValue(face, out var made) && made.Contains(codePoint);
        }
    }

    /// <summary>Whether what was made in a face that stands in was made with no font to look like (<see cref="DocumentStandIn.Unmatched"/>).</summary>
    public bool IsUnmatched(IFontFace face)
    {
        lock (_gate)
        {
            return _unmatched.Contains(face);
        }
    }

    /// <summary>
    /// The face that stands in for <paramref name="font"/> with the characters of <paramref name="text"/>, or some of them
    /// ("": the font itself, when it is there): the first place's that has any, asked once a drawing; null when none does.
    /// </summary>
    /// <param name="font">The font without a face.</param>
    /// <param name="text">The characters to draw.</param>
    /// <param name="pageText">Every character the page shows in the font.</param>
    public FoundFace? Found(DocumentFont font, string text, string pageText)
    {
        var places = Places();
        if (places.Length == 0)
        {
            return null;
        }

        var key = (font, text);
        lock (_gate)
        {
            if (_standIns.TryGetValue(key, out var known))
            {
                return known;
            }
        }

        var request = new DocumentFontRequest(font, text, Options) { DocumentFonts = documentFonts, PageText = pageText, StandIn = () => ToComplete(places, font, pageText.Length > 0 ? pageText : text) };
        FoundFace? found = null;
        for (int i = 0; i < places.Length && found is null; i++)
        {
            found = Ask(places, i, request) is { } standIn ? new FoundFace(standIn, i) : null;
        }

        // Nowhere: what a place held back for the others.
        for (int i = 0; i < places.Length && found is null && text.Length > 0; i++)
        {
            found = places[i].Source.HoldsBack && Ask(places, i, request with { LastResort = true }) is { } made ? new FoundFace(made, i) : null;
        }

        lock (_gate)
        {
            _standIns[key] = found;
            if (found is not null)
            {
                string why = found.StandIn.Why.Length > 0 ? found.StandIn.Why : found.StandIn.SameFont ? "the same font" : "like it";
                string chosen = $"from {found.StandIn.From ?? places[found.Place].Name}: {why}";
                _chosen.TryAdd((font, found.StandIn.Face), chosen);
                _chosen.TryAdd((null, found.StandIn.Face), chosen);
                if (found.StandIn.Made is { Count: > 0 } characters)
                {
                    _madeOf.TryAdd(found.StandIn.Face, characters);
                    _ = found.StandIn.Unmatched && _unmatched.Add(found.StandIn.Face);
                }
            }
        }

        return found;
    }

    private static bool Is(FontPlace place, string name) => place.Source.Name.Equals(name, StringComparison.OrdinalIgnoreCase);

    private readonly Dictionary<(DocumentFont Font, string Text), DocumentStandIn?> _toComplete = [];

    // The font that stands in for one on the page, to be completed: the font itself where a place has it, else the first
    // place's that has half of the characters the page shows in it, else the one with the most, though that be none.
    private DocumentStandIn? ToComplete(FontPlace[] places, DocumentFont font, string text)
    {
        lock (_gate)
        {
            if (_toComplete.TryGetValue((font, text), out var known))
            {
                return known;
            }
        }

        var request = new DocumentFontRequest(font, text, Options) { DocumentFonts = documentFonts, PageText = text, ToComplete = true };
        bool own = Array.Exists(places, p => Is(p, DocumentFontSources.Completed));
        DocumentStandIn? chosen = null;
        int most = -1;
        for (int i = 0; i < places.Length; i++)
        {
            // The document's own font is completed in its own place, where the order has it.
            if (Is(places[i], DocumentFontSources.Completed) || (own && Is(places[i], DocumentFontSources.Document)) || Ask(places, i, request) is not { } standIn)
            {
                continue;
            }

            var (has, asked) = EmbeddedFonts.Count(standIn.Face, text);
            if (has > most)
            {
                (chosen, most) = (standIn with { From = standIn.From ?? places[i].Name }, has);
            }

            if (standIn.SameFont || 2 * has >= asked)
            {
                break;
            }
        }

        lock (_gate)
        {
            return _toComplete[(font, text)] = chosen;
        }
    }

    // A place asked for a face. One that cannot be looked in (a damaged document, one closed since its page was read) is
    // counted once and passed over from then on: the page is drawn with what the others give. One that may not give a face
    // for a font (a licence that forbids it) says why once, and is not asked for that font again.
    private DocumentStandIn? Ask(FontPlace[] places, int index, DocumentFontRequest request)
    {
        var place = places[index];
        lock (_gate)
        {
            if (place.Failed || _refused.Contains((index, request.Font)))
            {
                return null;
            }
        }

        place.Asked = true;
        try
        {
            return place.Source.Find(request);
        }
        catch (Exception e) when (e is InvalidDataException or ObjectDisposedException)
        {
            place.Failed = true;
            Issue(DocumentIssue.NotSupported, $"no font is looked for in {place.Name}: {e.Message}");
            return null;
        }
        catch (NotSupportedException e) when (e is not NotRegisteredException)
        {
            lock (_gate)
            {
                if (_refused.Add((index, request.Font)))
                {
                    Issue(DocumentIssue.NotSupported, $"nothing is taken from {place.Name}, for the font {request.Font.Name}: {e.Message}");
                }
            }

            return null;
        }
    }

    /// <summary>The width the document gives glyph <paramref name="glyph"/> of a font, in ems, or null.</summary>
    public float? Width(DocumentFont font, int glyph)
    {
        lock (_gate)
        {
            if (!_widths.TryGetValue(font, out var widths))
            {
                widths = [];
                foreach (var known in font.Glyphs)
                {
                    if (known.Advance > 0f)
                    {
                        widths[known.Glyph] = known.Advance;
                    }
                }

                _widths[font] = widths;
            }

            return widths.TryGetValue(glyph, out float width) ? width : null;
        }
    }

    /// <summary>
    /// Whether a face is the very font the document's glyph ids are of: the widths the document gives its glyphs are the
    /// face's (to the thousandth they are written in, all but a few), and, for a font whose glyphs are all as wide, which
    /// widths cannot tell apart, the characters it gives them are.
    /// </summary>
    public bool Agrees(DocumentFont font, IFontFace face)
    {
        var key = (font, face);
        lock (_gate)
        {
            if (_agree.TryGetValue(key, out bool known))
            {
                return known;
            }
        }

        const float Tolerance = 0.003f;
        float units = face.Metrics.UnitsPerEm > 0 ? face.Metrics.UnitsPerEm : 1000, least = float.PositiveInfinity, most = 0f;
        int same = 0, compared = 0, letters = 0, named = 0;
        foreach (var (glyph, text, advance) in font.Glyphs)
        {
            if (advance > 0f)
            {
                compared++;
                (least, most) = (Math.Min(least, advance), Math.Max(most, advance));
                same += glyph < face.GlyphCount && Math.Abs(face.Advance(glyph) / units - advance) <= Tolerance ? 1 : 0;
            }

            if (Rune.TryGetRuneAt(text.Length > 0 ? text : "\uD800", 0, out var rune) && rune.Utf16SequenceLength == text.Length)
            {
                letters++;
                named += face.Glyph(rune.Value) == glyph ? 1 : 0;
            }
        }

        bool agrees = compared > 0 && same * 20 >= compared * 19 && (most - least > Tolerance || (letters > 0 && 2 * named >= letters));
        lock (_gate)
        {
            return _agree[key] = agrees;
        }
    }

    /// <summary>What a page's issues say to do about a font that is not there: how to give a folder of fonts, or let the machine's be used.</summary>
    public string FontsAdvice
    {
        get
        {
            string folder = $"give {(Options.Fonts is { Length: > 0 } ? "another" : "a")} folder of fonts with DocumentDrawOptions.Fonts ({DocumentDrawOptions.FontsVariable})";
            string machine = Options.MachineFonts ? "" : $", or let this machine's be used with MachineFonts ({DocumentDrawOptions.MachineFontsVariable}=on)";
            var listed = DocumentFontSources.Listed(Options.FontSources);
            bool Named(string place, string like) => listed.Contains(place, StringComparer.OrdinalIgnoreCase) || listed.Contains(like, StringComparer.OrdinalIgnoreCase);
            bool both = Named(DocumentFontSources.Folders, DocumentFontSources.FoldersLike) && Named(DocumentFontSources.Machine, DocumentFontSources.MachineLike);
            return folder + machine + (both ? "" : $"; only the places FontSources names are looked in ({DocumentDrawOptions.FontSourcesVariable}: {(listed.Count == 0 ? "none" : string.Join(", ", listed))})");
        }
    }

    /// <summary>Counts the font files that cannot be read in the places looked in, once a drawing that needed a stand-in.</summary>
    public void ReportUnread()
    {
        if (_places is null || Interlocked.Exchange(ref _reported, 1) != 0)
        {
            return;
        }

        foreach (string problem in _places.Where(p => p is { Asked: true, Failed: false }).SelectMany(p => p.Source.Unread(Options)).Distinct(StringComparer.Ordinal))
        {
            Issue(DocumentIssue.NotSupported, $"a font file is passed over: {problem}");
        }
    }

    private int _reported;
}
