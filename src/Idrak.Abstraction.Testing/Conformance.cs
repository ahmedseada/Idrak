// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Data;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Operations;
using Idrak.Abstraction.Reinforcement;
using Idrak.Abstraction.Testing.Devices;

namespace Idrak.Abstraction.Testing;

/// <summary>
/// Checks an implementation against the library default on fixed and random cases, with tolerances, and reports every
/// failing case. Nothing here asserts: each method returns a <see cref="ConformanceReport"/> for any test framework (or
/// none) to check, print and save (<see cref="ConformanceReport.SaveFailures"/>).
/// </summary>
/// <example>
/// <code>
/// var report = Conformance.Check(Device.Get("mydevice"));
/// Console.WriteLine(report);
/// report.ThrowIfFailed();
/// </code>
/// </example>
public static class Conformance
{
    /// <summary>
    /// Checks a device against the CPU, operation by operation: every case of <paramref name="options"/> runs on the CPU
    /// with each operation call recorded, then each call runs on <paramref name="device"/> through its dispatcher
    /// (<c>Backend.Name(...)</c>: a registered kernel, the device's own, a composition or the host fallback) on the same
    /// values, and what it writes must agree within the operation's tolerance. Operations no case reaches, or that have
    /// no kernel on the device (<see cref="Operations.Kernels.Chain"/>), are reported as skipped.
    /// </summary>
    public static ConformanceReport Check(Device device, DeviceCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        return DeviceConformance.Check(device.Backend, $"{device} ({device.Name})", options ?? new DeviceCheckOptions());
    }

    /// <summary>The same as <see cref="Check(Device, DeviceCheckOptions?)"/> for a backend that is not registered as a device.</summary>
    public static ConformanceReport Check(Backend backend, DeviceCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return DeviceConformance.Check(backend, $"{backend.Kind} ({backend.Name})", options ?? new DeviceCheckOptions());
    }

    /// <summary>
    /// Checks the kernel a plug-in operation runs on <paramref name="device"/> (<see cref="PluginOperation{TKernel}.KernelFor"/>:
    /// a kernel registered for its kind, or the default) against the operation's default kernel on the CPU, on
    /// <paramref name="cases"/> cases. <paramref name="run"/> makes one case from its seed on the backend it is given
    /// (uploads the inputs, calls the kernel with that backend, downloads the outputs) and returns the outputs; they must
    /// agree within <paramref name="tolerance"/> (<see cref="Comparisons.Close(float, float, float)"/>).
    /// </summary>
    /// <example>
    /// <code>
    /// Conformance.Check(MyOps.ScaleRows, Device.Get("vulkan:0"), (backend, kernel, seed) =&gt;
    /// {
    ///     // inputs from new Random(seed), uploaded to backend; kernel(backend, ...); the outputs downloaded
    /// }).ThrowIfFailed();
    /// </code>
    /// </example>
    public static ConformanceReport Check<TKernel>(PluginOperation<TKernel> operation, Device device, Func<Backend, TKernel, int, float[]> run, int cases = 8, float tolerance = 1e-5f)
        where TKernel : Delegate
    {
        ArgumentNullException.ThrowIfNull(operation);
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(run);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cases);
        var backend = device.Backend;
        var source = Kernels.Chain(backend)[operation.Index].Source;
        var failures = new List<ConformanceFailure>();
        for (int seed = 0; seed < cases; seed++)
        {
            string? difference;
            try
            {
                var expected = run(Device.Cpu.Backend, operation.DefaultKernel, seed);
                var actual = run(backend, operation.KernelFor(backend), seed);
                difference = Comparisons.Difference(expected, actual, tolerance);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                difference = $"{e.GetType().Name}: {e.Message}";
            }

            if (difference is not null)
            {
                failures.Add(new ConformanceFailure(operation.Name, $"seed {seed}", difference));
            }
        }

        var entry = new CheckEntry(operation.Name, failures.Count == 0 ? CheckStatus.Passed : CheckStatus.Failed,
            $"the {source.ToString().ToLowerInvariant()} kernel against the default on the CPU, {cases} cases");
        return new ConformanceReport($"{operation.Name} on {device} ({device.Name})", [entry], failures, cases);
    }

    /// <summary>Runs a contract's suite (fixed cases, then random ones) on an implementation.</summary>
    public static ConformanceReport Check<T>(T implementation, ContractSuite<T> suite, ContractCheckOptions? options = null)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(suite);
        options ??= new ContractCheckOptions();
        return suite.Check(implementation, [.. suite.Cases(options)], "", options.MaxFailures);
    }

    /// <summary>
    /// Checks a tokenizer: ids in range, the same ids every time, decoding the same text from a list or a span, text
    /// stable through a round trip, and, given a <paramref name="reference"/> (the library tokenizer it replaces), the
    /// same ids and text as it (<see cref="TokenizerSuite"/>).
    /// </summary>
    public static ConformanceReport Check(ITokenizer tokenizer, ITokenizer? reference = null, ContractCheckOptions? options = null) =>
        Check(tokenizer, new TokenizerSuite(reference), options);

    /// <summary>
    /// Checks a pretrained tokenizer (one a tokenizer model built): every tokenizer check, ranges encoded as their text is,
    /// tokens found by name, and its tokenizer.json naming its model; given a <paramref name="reference"/> (the library's
    /// model it replaces), the same ids and text as it (<see cref="PretrainedTokenizerSuite"/>).
    /// </summary>
    public static ConformanceReport CheckPretrained(IPretrainedTokenizer tokenizer, IPretrainedTokenizer? reference = null, ContractCheckOptions? options = null) =>
        Check(tokenizer, new PretrainedTokenizerSuite(reference), options);

    /// <summary>
    /// Checks the RoPE scaling registered as <paramref name="type"/> (or <paramref name="method"/>, when given)
    /// against the library's method of that name (<see cref="RopeScalings.Default"/>): as many frequencies, finite and
    /// positive, the same frequencies and attention factor within a tolerance, the same per position, and safe to call
    /// from several threads (<see cref="RopeScalingSuite"/>).
    /// </summary>
    public static ConformanceReport CheckRopeScaling(string type, IRopeScaling? method = null, ContractCheckOptions? options = null) =>
        Check(method ?? RopeScalings.Get(type), new RopeScalingSuite(type), options);

    /// <summary>
    /// Checks the progress reporter registered as <paramref name="name"/> (or <paramref name="kind"/>, when given;
    /// <see cref="ProgressReporterSuite"/>): it starts as asked, reports and advances (from several threads too) add up,
    /// a report between showings allocates nothing and does not ask for the detail, the next stage starts afresh, and
    /// nothing is written after the end. Eight random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckProgressReporter(string name, IProgressReporterKind? kind = null, ContractCheckOptions? options = null) =>
        Check(kind ?? ProgressReporters.Get(name), new ProgressReporterSuite(), options ?? new ContractCheckOptions { RandomCases = 8 });

    /// <summary>
    /// Checks a keyword index (Idrak.Text's <c>KeywordIndexes</c>, given as <see cref="KeywordIndexUnderTest"/>;
    /// <see cref="KeywordIndexSuite"/>): hits within the count asked for, ids in range and each once, finite positive
    /// scores best first with ties by id, nothing for absent words, the same hits again and from several threads, and,
    /// given a <paramref name="reference"/> (the library's index it replaces), the same ids and scores.
    /// </summary>
    /// <example>
    /// <code>
    /// static KeywordIndexUnderTest Of(string name) => new(texts =&gt; KeywordIndexes.Create(name, texts).Search);
    /// Conformance.CheckKeywordIndex(Of("mine"), Of("bm25")).ThrowIfFailed();
    /// </code>
    /// </example>
    public static ConformanceReport CheckKeywordIndex(KeywordIndexUnderTest index, KeywordIndexUnderTest? reference = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(index);
        return Check(index, new KeywordIndexSuite(reference), options);
    }

    /// <summary>
    /// Checks a text line segmenter (Idrak.Vision's <c>TextLineSegmenters</c>, given as its cutting: a page in, its lines
    /// out; <see cref="TextLineSegmenterSuite"/>) on pages drawn by the suite: no lines on a blank page, boxes on the page
    /// top to bottom with images their size, a line per drawn line (dots joined to it), no skew on a straight page, the same
    /// lines again and from several threads, and, given a <paramref name="reference"/> (the library's segmenter it
    /// replaces), the same lines. Six random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckTextLineSegmenter(Func<Data.ImageData, SegmentedPage> segmenter, Func<Data.ImageData, SegmentedPage>? reference = null,
        ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(segmenter);
        return Check(segmenter, new TextLineSegmenterSuite(reference), options ?? new ContractCheckOptions { RandomCases = 6 });
    }

    /// <summary>
    /// Checks an approximate text matcher (Idrak.Text's <c>TextMatchers</c>, given as its search; <see cref="TextMatcherSuite"/>):
    /// nothing for nothing to match, a span within the text, the least edit distance of any span, runs of the text found
    /// exactly, spans at word boundaries (unless <paramref name="wordBoundaries"/> is false), the same span again and from
    /// several threads, and, given a <paramref name="reference"/> (the library's matcher it replaces), the same spans.
    /// </summary>
    public static ConformanceReport CheckTextMatcher(TextMatchSearch matcher, TextMatchSearch? reference = null, bool wordBoundaries = true, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(matcher);
        return Check(matcher, new TextMatcherSuite(reference, wordBoundaries), options);
    }

    /// <summary>
    /// Checks the fill-in-the-middle format registered as <paramref name="name"/> (or <paramref name="format"/>, when
    /// given; <see cref="FillInMiddleFormatSuite"/>) with <paramref name="tokenizer"/>, which has its tokens: it detects
    /// the tokenizer, the prompt holds the prefix and suffix, its ids are its text's, its stops are tokens, a longer prefix
    /// keeps the text up to the old prefix's end, the snippets it holds are in it, the same prompt again and from several
    /// threads, and, given a <paramref name="reference"/>, the same prompts.
    /// </summary>
    public static ConformanceReport CheckFillInMiddleFormat(string name, IPretrainedTokenizer tokenizer, IFillInMiddleFormat? format = null,
        IFillInMiddleFormat? reference = null, ContractCheckOptions? options = null) =>
        Check(format ?? FillInMiddleFormats.Get(name), new FillInMiddleFormatSuite(tokenizer, reference), options);

    /// <summary>
    /// Checks the text habits registered as <paramref name="name"/> (or <paramref name="habits"/>, when given;
    /// <see cref="TextHabitsSuite"/>) on <paramref name="texts"/>: nothing changes at chance 0, the same seed gives the
    /// same texts, at chance 1 the texts the habits hold for change and <paramref name="untouched"/> does not, the same
    /// from several threads, and the library's set of that name agrees when an app's is checked.
    /// </summary>
    public static ConformanceReport CheckTextHabits(string name, IReadOnlyList<string> texts, string untouched, Idrak.Abstraction.Text.ITextHabits? habits = null,
        ContractCheckOptions? options = null) =>
        Check(habits ?? Idrak.Abstraction.Text.TextHabits.Get(name), new TextHabitsSuite(texts, untouched, habits is null ? null : Idrak.Abstraction.Text.TextHabits.Default(name)), options);

    /// <summary>
    /// Checks the font mapper registered as <paramref name="name"/> (or <paramref name="mapper"/>, when given;
    /// <see cref="FontMapperSuite"/>) on <paramref name="legacy"/>, a font <paramref name="map"/> fits, and
    /// <paramref name="unicode"/>, one that answers the map's letters itself: the legacy font fits and answers each letter
    /// with the font's glyph, each form is reached through the made substitutions, a map of glyph ids answers its glyphs,
    /// the other font is not mapped and stays the same face, the same answers from several threads, and bad maps are
    /// refused naming the key.
    /// </summary>
    public static ConformanceReport CheckFontMapper(string name, IFontFace legacy, FontMap map, IFontFace unicode, IFontMapper? mapper = null,
        ContractCheckOptions? options = null) =>
        Check(mapper ?? FontMappers.Get(name), new FontMapperSuite(legacy, map, unicode), options);

    /// <summary>
    /// Checks the reading order registered as <paramref name="name"/> (or <paramref name="order"/>, when given;
    /// <see cref="ReadingOrderSuite"/>): its columns reorder the line's characters, a line of its own direction keeps its
    /// order, a reading turned back gives the same columns (and the text itself when <paramref name="invertible"/>), the
    /// same again and from several threads, and agrees with the library's order of that name when there is one.
    /// </summary>
    public static ConformanceReport CheckReadingOrder(string name, IReadingOrder? order = null, bool invertible = false, ContractCheckOptions? options = null) =>
        Check(order ?? ReadingOrders.Get(name), new ReadingOrderSuite(order is null ? null : ReadingOrders.Default(name), invertible), options);

    /// <summary>
    /// Checks a document format (<see cref="DocumentFormatSuite"/>) on files of its own: it accepts their first bytes and
    /// refuses other formats', its pages count and read with every run inside its page, the same in parallel as one by one,
    /// images decode or name their encoding, tight limits fail naming the limit, and damaged files fail with an
    /// <see cref="InvalidDataException"/>, never another exception. Twelve random (damaged) cases unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="format">The format.</param>
    /// <param name="samples">Files in its format (at least one valid one), with what they hold when known.</param>
    /// <param name="foreign">File starts it must refuse; null for <see cref="DocumentFormatSuite.DefaultForeign"/>.</param>
    /// <param name="documentOptions">The options documents are opened with; null for the defaults.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckDocumentFormat(IDocumentFormat format, IReadOnlyList<DocumentSample> samples, IReadOnlyList<byte[]>? foreign = null,
        DocumentOptions? documentOptions = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(format);
        return Check(format, new DocumentFormatSuite(samples, foreign, documentOptions), options ?? new ContractCheckOptions { RandomCases = 12 });
    }

    /// <summary>
    /// Checks a document writer (<see cref="DocumentWriterSuite"/>): pages of images, paths, text (in <paramref name="face"/>,
    /// when given), information and an attached file written twice to the same bytes and read back exactly through
    /// <paramref name="reader"/> (by default the registered format of the writer's name), and a page's memory bounded. Four
    /// random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="writer">The writer.</param>
    /// <param name="reader">The format its files are read back with; null for <see cref="DocumentFormats.Get"/> of its name.</param>
    /// <param name="face">A font for the text pages; null leaves text out.</param>
    /// <param name="writeOptions">The options documents are written with; null for the defaults.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckDocumentWriter(IDocumentWriter writer, IDocumentFormat? reader = null, IFontFace? face = null, DocumentWriteOptions? writeOptions = null,
        ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(writer);
        return Check(writer, new DocumentWriterSuite(reader ?? DocumentFormats.Get(writer.Name), face, writeOptions), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks a page drawer (<see cref="DocumentPageDrawerSuite"/>) on pages of known paths, glyph runs (in
    /// <paramref name="face"/>, when given) and images: the page's size, its background, fills and glyphs within
    /// <paramref name="tolerance"/> of the rasterizer's own coverage, both fill rules, strokes, images in their boxes, parts
    /// left out when asked, hidden text only when asked, a missing font counted and never thrown, the same pixels again and
    /// from several threads. Four random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="drawer">The drawer.</param>
    /// <param name="face">A font for the glyph runs; null leaves them out.</param>
    /// <param name="tolerance">How far, on average, a drawing may be from the rasterizer's coverage.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckDocumentPageDrawer(IDocumentPageDrawer drawer, IFontFace? face = null, float tolerance = 0.02f, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(drawer);
        return Check(drawer, new DocumentPageDrawerSuite(face, tolerance), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks a font writer (<see cref="FontWriterSuite"/>) on <paramref name="faces"/>: each written whole and as subsets to
    /// the same bytes every time, read back (through <see cref="FontFormats"/>, or <paramref name="read"/>) with the same
    /// metrics, advances, outlines (the same points when <paramref name="exact"/>), characters and shaping; a subset keeping
    /// its glyphs and their ids. Six random subsets unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="writer">The writer.</param>
    /// <param name="faces">The faces written.</param>
    /// <param name="exact">Whether outlines read back with the same points.</param>
    /// <param name="read">Reads a written file back as a face; null for <see cref="FontFormats.Read(ReadOnlyMemory{byte}, string)"/>'s first.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckFontWriter(IFontWriter writer, IReadOnlyList<IFontFace> faces, bool exact = true, Func<ReadOnlyMemory<byte>, IFontFace>? read = null,
        ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(writer);
        return Check(writer, new FontWriterSuite(faces, exact, read), options ?? new ContractCheckOptions { RandomCases = 6 });
    }

    /// <summary>
    /// Checks an outline tracer (<see cref="OutlineTracerSuite"/>) on the suite's shapes and <paramref name="outlines"/>,
    /// filled into coverage at several sizes and sub-pixel places: the promised tolerance a finite number of pixels, no ink
    /// traced to an empty outline, the traced outline filled again within the tolerance of the coverage both ways, one
    /// winding, holes kept, the same outline again and from several threads, an option it does not take refused. Twelve
    /// random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="tracer">The tracer.</param>
    /// <param name="outlines">Outlines of one's own to trace besides the suite's (a font's glyphs); null for none.</param>
    /// <param name="unitsPerEm">The em of <paramref name="outlines"/>, in font units.</param>
    /// <param name="settings">Option sets to read the tracer's settings from besides its defaults.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckOutlineTracer(IOutlineTracer tracer, IReadOnlyList<GlyphOutline>? outlines = null, int unitsPerEm = 1000,
        IReadOnlyList<IReadOnlyDictionary<string, string>>? settings = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(tracer);
        return Check(tracer, new OutlineTracerSuite(outlines, unitsPerEm, settings), options ?? new ContractCheckOptions { RandomCases = 12 });
    }

    /// <summary>
    /// Checks a glyph source (<see cref="GlyphSourceSuite"/>) on images of its own, as given, padded with paper and blank:
    /// every glyph on the image with ink and inside its cell or ink piece, labelled once, the known text's characters all
    /// accounted for or reported, the glyphs known found where they are, no glyph on a blank page, the same glyphs again
    /// and from several threads, an option it does not take refused. Six random (padded) cases unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="source">The source.</param>
    /// <param name="samples">Images in its kind (at least one), with their known text and glyphs where known.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckGlyphSource(IGlyphSource source, IReadOnlyList<GlyphSourceSample> samples, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        return Check(source, new GlyphSourceSuite(samples), options ?? new ContractCheckOptions { RandomCases = 6 });
    }

    /// <summary>
    /// Checks a font maker (<see cref="FontMakerSuite"/>) on glyphs of its own, whole and as random parts: every glyph made
    /// (each fill once) or reported, every character answering with its first fill, each glyph where its ink sat, advances
    /// holding the ink, the metrics measured, the face written as TrueType and read back the same, the same face again and
    /// from several threads, no glyphs refused, an option it does not take refused. Two random parts unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="maker">The maker.</param>
    /// <param name="samples">Glyphs in its kind (at least one sample).</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckFontMaker(IFontMaker maker, IReadOnlyList<FontMakerSample> samples, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(maker);
        return Check(maker, new FontMakerSuite(samples), options ?? new ContractCheckOptions { RandomCases = 2 });
    }

    /// <summary>
    /// Checks a font completer (<see cref="FontCompleterSuite"/>) on fonts and characters of its own choosing: every wanted
    /// character there, made or left out with a reason, what the font has not changed, marks with no advance, the face
    /// written as TrueType and read back the same, the same face again and from several threads, a restricted font and an
    /// option it does not take refused. Two random parts unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="completer">The completer.</param>
    /// <param name="samples">Fonts and the characters wanted of them (at least one sample).</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckFontCompleter(IFontCompleter completer, IReadOnlyList<FontCompleterSample> samples, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(completer);
        return Check(completer, new FontCompleterSuite(samples), options ?? new ContractCheckOptions { RandomCases = 2 });
    }

    /// <summary>
    /// Checks a page measure (<see cref="PageMeasureSuite"/>) on pages of its own choosing, a blank page and an empty image:
    /// rows of its columns or a reason, the same again and from several threads, none of the page's text among its words,
    /// through a statistics file and back, an option it does not take refused. Two pages more unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="measure">The measure.</param>
    /// <param name="pages">Pages, each made anew when asked, with a name for reports (at least one).</param>
    /// <param name="settings">The options the measure is read with; null for its defaults.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckPageMeasure(IPageMeasure measure, IReadOnlyList<(string Name, Func<MeasuredPage> Page)> pages, IReadOnlyDictionary<string, string>? settings = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(measure);
        return Check(measure, new PageMeasureSuite(pages, settings), options ?? new ContractCheckOptions { RandomCases = 2 });
    }

    /// <summary>
    /// Checks a shape (<see cref="ShapeSuite"/>): the same plan for the same step and context, regions inside the box
    /// asked for and not overlapping, widths honoured from the start side, paths inside the box give or take their
    /// stroke, and an option it does not take refused; on <paramref name="steps"/> (its name alone when none: give steps
    /// for a shape that needs options, such as a polyline's points).
    /// </summary>
    public static ConformanceReport CheckShape(string name, IShape? shape = null, IReadOnlyList<ShapeStep>? steps = null, ContractCheckOptions? options = null) =>
        Check(shape ?? Shapes.Get(name), new ShapeSuite(steps is { Count: > 0 } ? steps : [new ShapeStep(name)]), options);

    /// <summary>
    /// Checks a pen (<see cref="PenSuite"/>): the same stroke for the same seed, every point within what it declares it
    /// strays, widths above 0 and inks from 0 to 1, and with <paramref name="exact"/> the path itself; with its defaults and
    /// each of <paramref name="settings"/>.
    /// </summary>
    public static ConformanceReport CheckPen(string name, IPen? pen = null, IReadOnlyList<IReadOnlyDictionary<string, string>>? settings = null, bool exact = false,
        ContractCheckOptions? options = null) =>
        Check(pen ?? Pens.Get(name), new PenSuite(settings, exact), options);

    /// <summary>
    /// Checks a source of a page's pictures (<see cref="PagePictureSuite"/>): every value from 0 to 1, a mask of the picture's
    /// size, something showing, the same pixels asked again; on <paramref name="pictures"/> (one with nothing but its source and
    /// box when none: give them for a source that needs a file or words) in <paramref name="fonts"/>.
    /// </summary>
    public static ConformanceReport CheckPagePicture(string name, IPagePicture? picture = null, IReadOnlyList<ShapePicture>? pictures = null, IReadOnlyList<IFontFace>? fonts = null,
        ContractCheckOptions? options = null) =>
        Check(picture ?? PagePictures.Get(name), new PagePictureSuite(pictures is { Count: > 0 } ? pictures : [new ShapePicture(name, 0, 0, 1, 1)], fonts), options);

    /// <summary>
    /// Checks a glyph pose (<see cref="GlyphPoseSuite"/>): the same pose for the same input (one pose a cluster), every
    /// pose within the bounds its settings declare, neighbouring clusters changing only smoothly, and with
    /// <paramref name="identity"/> every pose the identity; with its defaults and each of <paramref name="settings"/>.
    /// </summary>
    public static ConformanceReport CheckGlyphPose(string name, IGlyphPose? pose = null, IReadOnlyList<IReadOnlyDictionary<string, string>>? settings = null, bool identity = false,
        ContractCheckOptions? options = null) =>
        Check(pose ?? GlyphPoses.Get(name), new GlyphPoseSuite(settings, identity), options);

    /// <summary>
    /// Checks a text binding (<see cref="TextBindingSuite"/>): a text per region, the same for the same seed, the texts
    /// units of the lines in order, and the label exactly the drawn text a line a group; with its defaults and each of
    /// <paramref name="settings"/>.
    /// </summary>
    public static ConformanceReport CheckTextBinding(string name, ITextBinding? binding = null, IReadOnlyList<IReadOnlyDictionary<string, string>>? settings = null,
        ContractCheckOptions? options = null) =>
        Check(binding ?? TextBindings.Get(name), new TextBindingSuite(settings), options);

    /// <summary>
    /// Checks a page layout (<see cref="PageLayoutSuite"/>) drawing <paramref name="contents"/> in <paramref name="style"/>
    /// (its fonts the caller's): the same seed draws the same page, the text is exactly the drawn text, and every part
    /// with text is inside the page and inked. Four random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckPageLayout(string name, PageStyle style, IReadOnlyList<PageContent> contents, IPageLayout? layout = null, ContractCheckOptions? options = null) =>
        Check(layout ?? PageLayouts.Get(name), new PageLayoutSuite(style, contents), options ?? new ContractCheckOptions { RandomCases = 4 });

    /// <summary>
    /// Checks a network recipe (Idrak's <c>NetworkRecipes</c>, given as <see cref="NetworkRecipeUnderTest"/>;
    /// <see cref="NetworkRecipeSuite"/>): the same seed gives the same weights and predictions, the predictions are finite
    /// and keep the batch, and, given a <paramref name="reference"/> (the library's recipe of that name), the same
    /// parameters, weights and predictions. A library recipe has samples of its own; give <paramref name="samples"/> for
    /// one of your own. Four random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckNetworkRecipe(string recipe, NetworkRecipeUnderTest builder, NetworkRecipeUnderTest? reference = null,
        IReadOnlyList<NetworkRecipeSample>? samples = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(builder);
        return Check(builder, new NetworkRecipeSuite(recipe, samples, reference), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks a vision family's encoder (<see cref="VisionEncoderSuite"/>) on images of many sizes and channels: the same
    /// features every time, one features per block it says each image becomes, as many tokens as each block's layout says
    /// (width, grid, position ids), an image the same alone and in a batch, and, given <paramref name="cpu"/> (the same
    /// family's encoder on the CPU), the same features on the encoder's device within <paramref name="tolerance"/>; every
    /// call with the family's <paramref name="visionOptions"/> when given. Six random cases unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckVisionEncoder(IVisionEncoder encoder, IVisionEncoder? cpu = null, IReadOnlyList<Data.ImageData>? samples = null,
        float tolerance = 1e-4f, ContractCheckOptions? options = null, VisionOptions? visionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        return Check(encoder, new VisionEncoderSuite(cpu, samples, tolerance, visionOptions) { On = encoder.Device }, options ?? new ContractCheckOptions { RandomCases = 6 });
    }

    /// <summary>
    /// Checks the kind of message part registered as <paramref name="name"/> (or <paramref name="kind"/>, when given): it
    /// reads parts of its kind, writes JSON that reads back to an equal part, the same every time, and agrees with the
    /// library's kind of that name when there is one (<see cref="ChatPartKindSuite"/>). A kind of your own needs
    /// <paramref name="samples"/>, parts of it as JSON.
    /// </summary>
    public static ConformanceReport CheckChatPartKind(string name, IChatPartKind? kind = null, IReadOnlyList<System.Text.Json.Nodes.JsonObject>? samples = null,
        ContractCheckOptions? options = null) =>
        Check(kind ?? ChatParts.Get(name), new ChatPartKindSuite(name, samples), options);

    /// <summary>
    /// Checks a fine-tuning data format (Idrak.Text's <c>ITuningDataFormat</c>, given as its reading: a path in, each
    /// conversation's messages out) on data files of its own (<see cref="TuningDataFormatSuite"/>): valid files read the
    /// same every time, from several threads, and stopped early; image parts carry their bytes; the expected conversations
    /// when given; invalid files refused with an error naming the file. Four random cases unless <paramref name="options"/>
    /// says otherwise.
    /// </summary>
    /// <example>
    /// <code>
    /// var format = TuningDataFormats.Get("sharegpt");
    /// Conformance.CheckTuningDataFormat(path =&gt; format.Read(path, options).Select(t =&gt; t.Messages), samples).ThrowIfFailed();
    /// </code>
    /// </example>
    public static ConformanceReport CheckTuningDataFormat(Func<string, IEnumerable<IReadOnlyList<ChatMessage>>> read, IReadOnlyList<TuningDataSample> samples,
        ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(read);
        return Check(read, new TuningDataFormatSuite(samples), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks a sound codec (Idrak.Audio's <c>IAudioCodec</c>, given as its two methods in <see cref="AudioCodecUnderTest"/>)
    /// on sound files of its own (<see cref="AudioCodecSuite"/>): the header from the first bytes, the decoded sound's rate,
    /// channels, length and range, the same samples every time and from two threads, the expected samples when given, invalid
    /// files refused saying why; then files cut at random lengths, which decode shorter or are refused as damaged. Eight
    /// random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <example>
    /// <code>
    /// var codec = AudioCodecs.Get("wav");
    /// Conformance.CheckAudioCodec(new AudioCodecUnderTest(
    ///     bytes =&gt; codec.ReadInfo(bytes.Span) is { } i ? new AudioHeader(i.SampleRate, i.Channels, i.Samples) : null,
    ///     bytes =&gt; { var a = codec.Decode(bytes.Span); return new DecodedAudio(a.SampleRate, a.Channels, a.Samples); }), samples).ThrowIfFailed();
    /// </code>
    /// </example>
    public static ConformanceReport CheckAudioCodec(AudioCodecUnderTest codec, IReadOnlyList<AudioSample> samples, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(codec);
        return Check(codec, new AudioCodecSuite(samples), options ?? new ContractCheckOptions { RandomCases = 8 });
    }

    /// <summary>
    /// Checks a short-time Fourier transform (Idrak.Audio's <c>Stft</c>, or one of your own, given as <see cref="StftUnderTest"/>)
    /// on signals the suite makes (<see cref="AudioFeatureSuite"/>): the frame count and bins, zero power on silence, a
    /// tone's bin, Parseval's identity per frame, the same spectra again. Six random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckStft(StftUnderTest stft, int sampleRate = 16000, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(stft);
        return Check(stft, new AudioFeatureSuite(sampleRate), options ?? new ContractCheckOptions { RandomCases = 6 });
    }

    /// <summary>
    /// Checks a speech recognizer (Idrak.Audio's <c>ISpeechRecognizer</c>, or one of your own, given as
    /// <see cref="SpeechRecognizerUnderTest"/>) on sounds the suite makes (<see cref="SpeechRecognizerSuite"/>): it
    /// transcribes silence, tones, noise, a sound of milliseconds and an empty one without throwing, the segments in order
    /// within the sound and in the text, the same text twice and from two threads at once, and, with
    /// <paramref name="silenceMaxChars"/>, little text for silence. Two random cases unless <paramref name="options"/>
    /// says otherwise (each transcribes four times).
    /// </summary>
    /// <example>
    /// <code>
    /// Conformance.CheckSpeechRecognizer(new SpeechRecognizerUnderTest(16000, samples =&gt;
    /// {
    ///     var t = recognizer.Transcribe(new AudioData(samples, 1, 16000));
    ///     return new RecognizedSpeech(t.Text, [.. t.Segments.Select(s =&gt; new RecognizedSegment(s.Start, s.End, s.Text))]);
    /// })).ThrowIfFailed();
    /// </code>
    /// </example>
    public static ConformanceReport CheckSpeechRecognizer(SpeechRecognizerUnderTest recognizer, int? silenceMaxChars = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        return Check(recognizer, new SpeechRecognizerSuite(silenceMaxChars), options ?? new ContractCheckOptions { RandomCases = 2 });
    }

    /// <summary>
    /// Checks a voice converter (Idrak.Audio's <c>IVoiceConverter</c>, or one of your own, given as
    /// <see cref="VoiceConverterUnderTest"/>) on tones and noise the suite makes (<see cref="VoiceConverterSuite"/>): finite
    /// embeddings of the said width, the same twice; finite conversions of the input's length (within the slack), the same
    /// twice and from two threads at once; a conversion to the source's own embedding. One random case unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    /// <example>
    /// <code>
    /// Conformance.CheckVoiceConverter(new VoiceConverterUnderTest(converter.SampleRate, converter.EmbeddingSize,
    ///     clips =&gt; converter.Embed([.. clips.Select(c =&gt; new AudioData(c, 1, converter.SampleRate))]),
    ///     (speech, target) =&gt; converter.Convert(new AudioData(speech, 1, converter.SampleRate), target).Samples, hop)).ThrowIfFailed();
    /// </code>
    /// </example>
    public static ConformanceReport CheckVoiceConverter(VoiceConverterUnderTest converter, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(converter);
        return Check(converter, new VoiceConverterSuite(), options ?? new ContractCheckOptions { RandomCases = 1 });
    }

    /// <summary>
    /// Checks a voice store (Idrak.Audio's <c>IVoiceStore</c> with an encoder, or one of your own, given as
    /// <see cref="VoiceStoreUnderTest"/>) on voices of WAV clips the suite writes into <paramref name="folder"/>
    /// (<see cref="VoiceStoreSuite"/>): listed and found ignoring case once added, refused without consent or under an
    /// installed name, the same embedding after export, removal and import. One random case unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckVoiceStore(VoiceStoreUnderTest store, string folder, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentException.ThrowIfNullOrEmpty(folder);
        return Check(store, new VoiceStoreSuite(folder), options ?? new ContractCheckOptions { RandomCases = 1 });
    }

    /// <summary>
    /// Checks an image model family (Idrak.Vision's <c>IImageModelFamily</c>, given as its loading: a checkpoint's path in, the
    /// loaded model wrapped as <see cref="ImageModelUnderTest"/> out) on checkpoints of its own
    /// (<see cref="ImageModelFamilySuite"/>): it loads, predicts finite outputs, the same every time, from several threads,
    /// alone and in a batch, and after loading again; the reference's outputs when given; invalid checkpoints refused saying
    /// why. Four random cases (random images of many sizes) unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <example>
    /// <code>
    /// Conformance.CheckImageModelFamily(path =&gt;
    /// {
    ///     var model = ImageModels.Load(path);
    ///     var outputs = model.Outputs().Build();
    ///     return new ImageModelUnderTest("classification", model.Labels, images =&gt; outputs.Predict(images), model);
    /// }, samples).ThrowIfFailed();
    /// </code>
    /// </example>
    public static ConformanceReport CheckImageModelFamily(Func<string, ImageModelUnderTest> load, IReadOnlyList<ImageFamilySample> samples, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(load);
        return Check(load, new ImageModelFamilySuite(samples), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks a feature cache (<see cref="IFeatureCache"/>) with <see cref="FeatureCacheSuite"/>: misses when empty or cleared,
    /// exact values and shapes back on the device asked for, its own copy, a miss for a key differing in any field, a put
    /// replacing the last, and many threads at once. Six random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <example>
    /// <code>
    /// using var cache = FeatureCaches.Create("disk", new FeatureCacheOptions { Folder = "cache" });
    /// Conformance.CheckFeatureCache(cache).ThrowIfFailed();
    /// </code>
    /// </example>
    /// <param name="cache">The cache.</param>
    /// <param name="device">Where values are put and hits asked for (the CPU when null).</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckFeatureCache(IFeatureCache cache, Device? device = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(cache);
        return Check(cache, new FeatureCacheSuite(device), options ?? new ContractCheckOptions { RandomCases = 6 });
    }

    /// <summary>
    /// Checks a cluster transport on groups of 2 to 8 ranks (<see cref="TransportSuite"/>): every message whole
    /// and in order under its tag, barriers, refusals and a timeout naming the silent rank. Four random cases unless
    /// <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="transport">Connects a group of ranks of the transport.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckTransport(TransportUnderTest transport, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(transport);
        return Check(transport, new TransportSuite(), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks a collective algorithm on groups of 2 to 8 ranks (<see cref="CollectivesSuite"/>): every operation
    /// against the sum, largest and smallest in rank order, identical bytes on every rank and on a rerun. Four random cases
    /// unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="collectives">Connects a group of ranks of the algorithm.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckCollectives(CollectivesUnderTest collectives, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(collectives);
        return Check(collectives, new CollectivesSuite(), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>Checks a link profile (<see cref="LinkProfileSuite"/>).</summary>
    /// <param name="profile">The profile.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckLinkProfile(Cluster.ILinkProfile profile, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return Check(profile, new LinkProfileSuite(), options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks the optimizer kind registered as <paramref name="name"/> (or <paramref name="kind"/>, when given;
    /// <see cref="OptimizerKindSuite"/>): it updates the parameters it was given at the rate asked for, its steps lower a
    /// squared loss with every value finite, a parameter the loss does not reach keeps its values, the same case gives the
    /// same values, and it agrees with the library's kind of that name when there is one (and it is not that one). Eight
    /// random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    public static ConformanceReport CheckOptimizerKind(string name, IOptimizerKind? kind = null, Device? device = null, ContractCheckOptions? options = null)
    {
        var checkedKind = kind ?? OptimizerKinds.Get(name);
        var library = OptimizerKinds.Default(name);
        return Check(checkedKind, new OptimizerKindSuite(ReferenceEquals(checkedKind, library) ? null : library, device), options ?? new ContractCheckOptions { RandomCases = 8 });
    }

    /// <summary>
    /// Checks the learning-rate schedule registered as <paramref name="name"/> (or <paramref name="schedule"/>, when given;
    /// <see cref="LearningRateScheduleSuite"/>): it works from the optimizer and its rate, every rate is finite, not
    /// negative and not above the optimizer's, the same settings give the same rates, and it agrees with the library's
    /// schedule of that name when there is one (and it is not that one).
    /// </summary>
    public static ConformanceReport CheckLearningRateSchedule(string name, ILearningRateSchedule? schedule = null, ContractCheckOptions? options = null)
    {
        var checkedSchedule = schedule ?? LearningRateSchedules.Get(name);
        var library = LearningRateSchedules.Default(name);
        return Check(checkedSchedule, new LearningRateScheduleSuite(ReferenceEquals(checkedSchedule, library) ? null : library), options);
    }

    /// <summary>Checks a cluster topology (<see cref="TopologySuite"/>).</summary>
    /// <param name="topology">The topology.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckTopology(Cluster.IClusterTopology topology, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(topology);
        return Check(topology, new TopologySuite(), options ?? new ContractCheckOptions { RandomCases = 2 });
    }

    /// <summary>
    /// Checks an environment kind and the environments it creates (<see cref="EnvironmentSuite{TObservation, TAction}"/>)
    /// on episodes played with actions from <paramref name="act"/>: the kind's types and option keys, the reset and step
    /// rules (no step before a reset or after an episode ended), observations in their space and finite rewards, a seeded
    /// replay giving the same steps (the environment reset again, a new one, two at once), and cancellation. Four random
    /// cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <example>
    /// <code>
    /// Conformance.CheckEnvironmentKind&lt;float[], int&gt;(EnvironmentKinds.Get("cartpole"), (random, _) =&gt; random.Next(2)).ThrowIfFailed();
    /// </code>
    /// </example>
    /// <param name="kind">The kind.</param>
    /// <param name="act">An action for an observation, drawn from the random source given.</param>
    /// <param name="kindOptions">The kind's options for every environment created; null for its defaults.</param>
    /// <param name="maxSteps">The steps an episode may take before the suite stops it.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckEnvironmentKind<TObservation, TAction>(IEnvironmentKind kind, Func<Random, TObservation, TAction> act,
        IReadOnlyDictionary<string, string>? kindOptions = null, int maxSteps = 64, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(kind);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSteps);
        return Check(kind, new EnvironmentSuite<TObservation, TAction>(act, kindOptions) { MaxSteps = maxSteps }, options ?? new ContractCheckOptions { RandomCases = 4 });
    }

    /// <summary>
    /// Checks a reward function on answers of its own (<see cref="RewardFunctionSuite"/>): a finite score per input, a
    /// batch scoring what its inputs score one by one, the same scores again and from two calls at once, options and
    /// cancellation, and, given a <paramref name="reference"/> (by default the library's reward of that name, when there
    /// is one and it is not the one checked), the same scores. Eight random cases unless <paramref name="options"/> says
    /// otherwise.
    /// </summary>
    /// <param name="reward">The reward function.</param>
    /// <param name="samples">The answers it is checked on.</param>
    /// <param name="rewardOptions">Its options for every call; null for its defaults.</param>
    /// <param name="reference">The reward to agree with; null for the library's of that name.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckRewardFunction(IRewardFunction reward, IReadOnlyList<RewardInput> samples, IReadOnlyDictionary<string, string>? rewardOptions = null,
        IRewardFunction? reference = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(reward);
        reference ??= RewardFunctions.Default(reward.Name) is { } library && !ReferenceEquals(library, reward) ? library : null;
        return Check(reward, new RewardFunctionSuite(samples, rewardOptions, reference), options ?? new ContractCheckOptions { RandomCases = 8 });
    }

    /// <summary>
    /// Checks an advantage estimator (<see cref="AdvantageEstimatorSuite"/>) on batches of episodes in groups, with and
    /// without values and truncated episodes: every step written and finite, the same output bit for bit again and from
    /// several threads (a fixed summation order), wrong lengths and options refused, and, given a
    /// <paramref name="reference"/> (by default the library's estimator of that name, when there is one and it is not the
    /// one checked), the same advantages and returns.
    /// </summary>
    /// <param name="estimator">The estimator.</param>
    /// <param name="estimatorOptions">Its options for every call; null for its defaults.</param>
    /// <param name="reference">The estimator to agree with; null for the library's of that name.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckAdvantageEstimator(IAdvantageEstimator estimator, IReadOnlyDictionary<string, string>? estimatorOptions = null,
        IAdvantageEstimator? reference = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(estimator);
        reference ??= AdvantageEstimators.Default(estimator.Name) is { } library && !ReferenceEquals(library, estimator) ? library : null;
        return Check(estimator, new AdvantageEstimatorSuite(estimatorOptions, reference), options);
    }

    /// <summary>
    /// Checks a preference-pair source (<see cref="PreferencePairSourceSuite"/>) on drawn episodes in groups, some with a
    /// verdict and a kept text: every choice names an episode and a step there are and two answers that differ, a group
    /// source stays in its group, the choices are added after what the list held, the same choices again and from several
    /// threads, an unknown option refused, and, given a <paramref name="reference"/> (by default the library's source of
    /// that name, when there is one and it is not the one checked), the same choices.
    /// </summary>
    /// <param name="source">The source.</param>
    /// <param name="sourceOptions">Its options for every call; null for its defaults.</param>
    /// <param name="reference">The source to agree with; null for the library's of that name.</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckPreferencePairSource(IPreferencePairSource source, IReadOnlyDictionary<string, string>? sourceOptions = null,
        IPreferencePairSource? reference = null, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        reference ??= PreferencePairSources.Default(source.Name) is { } library && !ReferenceEquals(library, source) ? library : null;
        return Check(source, new PreferencePairSourceSuite(sourceOptions, reference), options);
    }

    /// <summary>
    /// Checks a policy loss (<see cref="PolicyLossSuite"/>) on drawn mini-batches, on- and off-policy, with and without a
    /// reference and a value head: a finite one-element loss, the same every time, a gradient that reaches the
    /// log-probabilities and agrees with central differences where the loss is smooth, options refused, and, given a
    /// <paramref name="reference"/> (by default the library's loss of that name, when there is one and it is not the one
    /// checked), the same loss. Eight random cases unless <paramref name="options"/> says otherwise.
    /// </summary>
    /// <param name="loss">The loss.</param>
    /// <param name="lossOptions">Its options for every call; null for its defaults.</param>
    /// <param name="reference">The loss to agree with; null for the library's of that name.</param>
    /// <param name="needsReference">Every case gives reference log-probabilities (a loss with a KL penalty).</param>
    /// <param name="needsValues">Every case gives a value head's predictions and targets (a loss with a value term).</param>
    /// <param name="options">The cases to run.</param>
    public static ConformanceReport CheckPolicyLoss(IPolicyLoss loss, IReadOnlyDictionary<string, string>? lossOptions = null, IPolicyLoss? reference = null,
        bool needsReference = false, bool needsValues = false, ContractCheckOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(loss);
        reference ??= PolicyLosses.Default(loss.Name) is { } library && !ReferenceEquals(library, loss) ? library : null;
        return Check(loss, new PolicyLossSuite(lossOptions, reference) { NeedsReference = needsReference, NeedsValues = needsValues },
            options ?? new ContractCheckOptions { RandomCases = 8 });
    }
}
