// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Abstraction.Data;

namespace Idrak.Abstraction.Generation;

/// <summary>What a page holds, measured once from what was read of it: what an <see cref="IDocumentInputMode"/> decides by.</summary>
/// <param name="Letters">The characters of its text that say something: not white space, and not the unmapped.</param>
/// <param name="Unmapped">Its characters that stand for nothing: U+FFFD, private use, control characters.</param>
/// <param name="Pictures">Its images.</param>
/// <param name="Drawn">Whether anything is on it: text, an image or a path.</param>
/// <param name="PictureShare">The share of the page its images and paths cover, 0 to 1 (their boxes added, so overlapping ones count twice, at most 1).</param>
public readonly record struct DocumentPageContent(int Letters, int Unmapped, int Pictures, bool Drawn, float PictureShare)
{
    /// <summary>The unmapped characters' share of the text's characters, 0 to 1 (0 for a page without text).</summary>
    public float UnmappedShare => Letters + Unmapped > 0 ? (float)Unmapped / (Letters + Unmapped) : 0f;

    /// <summary>What <paramref name="page"/> holds, of the parts it was read with.</summary>
    public static DocumentPageContent Of(DocumentPage page)
    {
        ArgumentNullException.ThrowIfNull(page);
        var (letters, unmapped) = Count(page.Text);
        double area = (double)page.Width * page.Height, covered = 0;
        foreach (var image in page.Images)
        {
            covered += Covered(image.Box, page);
        }

        foreach (var path in page.Paths)
        {
            if (covered >= area)
            {
                break;                                                     // the whole page already: the rest changes nothing
            }

            covered += Covered(path.Bounds(), page);
        }

        bool drawn = letters + unmapped > 0 || page.Images.Count > 0 || page.Paths.Count > 0 || page.Shadings.Count > 0;
        return new DocumentPageContent(letters, unmapped, page.Images.Count, drawn, area > 0 ? (float)Math.Min(1, covered / area) : 0f);
    }

    // The characters that say something, and those that stand for nothing.
    private static (int Letters, int Unmapped) Count(ReadOnlySpan<char> text)
    {
        int letters = 0, unmapped = 0;
        foreach (char c in text)
        {
            if (c < 0x80)
            {
                if (c > ' ' && c != 0x7F)
                {
                    letters++;
                }
                else if (c is not (' ' or '\t' or '\n' or '\r' or '\f' or '\v'))
                {
                    unmapped++;
                }
            }
            else if (c is '\uFFFD' or >= '\uE000' and <= '\uF8FF' or >= '\uDB80' and <= '\uDBFF' or '\uFFFE' or '\uFFFF')
            {
                unmapped++;                                                // private use in the first plane, and the planes of private use by their high surrogates
            }
            else if (!char.IsLowSurrogate(c) && !char.IsWhiteSpace(c))
            {
                letters++;
            }
        }

        return (letters, unmapped);
    }

    private static double Covered(DocumentBox box, DocumentPage page)
    {
        double width = Math.Min(box.Right, page.Width) - Math.Max(box.X, 0f), height = Math.Min(box.Bottom, page.Height) - Math.Max(box.Y, 0f);
        return width > 0 && height > 0 ? width * height : 0;
    }
}

/// <summary>What is given of a page: its text, its picture, both, or neither, and why when that is not what was asked for.</summary>
/// <param name="Text">Its text layer is given.</param>
/// <param name="Picture">Its picture is given.</param>
/// <param name="Reason">Why, for the report ("no text layer: a scan"); null when nothing needs saying.</param>
public readonly record struct DocumentInputChoice(bool Text, bool Picture, string? Reason = null)
{
    /// <summary>Whether the page gives nothing: it is left out, and <see cref="Reason"/> says why.</summary>
    public bool LeftOut => !Text && !Picture;
}

/// <summary>
/// Decides what is given to a model of each page of a document: register one with <see cref="DocumentInputModes.Register"/>.
/// Safe to use from several threads at once (pages are read in parallel).
/// </summary>
public interface IDocumentInputMode : IKind
{
    /// <summary>
    /// The parts of a page the decision is made from, read before <see cref="Choose"/>: <see cref="DocumentParts.None"/> (the
    /// page's size alone) reads fastest. The text is read when the parts name it, so a mode that may give it names it.
    /// </summary>
    DocumentParts Parts { get; }

    /// <summary>
    /// What to give of a page holding <paramref name="content"/>. When <see cref="DocumentInputOptions.ReadsPictures"/> is
    /// false a picture chosen is not given: the page is then left out, saying so.
    /// </summary>
    DocumentInputChoice Choose(DocumentPageContent content, DocumentInputOptions options);
}

/// <summary>
/// The ways a document's pages become a model's input, by name (ignoring case). Built in: <see cref="Auto"/>,
/// <see cref="Text"/>, <see cref="Images"/> and <see cref="Both"/>. Register another with <see cref="Register"/>; one
/// registered under a library name takes its place, which stays behind it (see <see cref="SetPolicy"/>).
/// </summary>
public static class DocumentInputModes
{
    /// <summary>
    /// "auto": the text layer where the page has a usable one; its picture where it has none (a scan), where more of its
    /// characters than <see cref="DocumentInputOptions.MaxUnmapped"/> stand for nothing, or where a few letters lie on a
    /// page that pictures cover (<see cref="DocumentInputOptions.MinCharacters"/>, <see cref="DocumentInputOptions.PictureShare"/>).
    /// </summary>
    public const string Auto = "auto";

    /// <summary>"text": the text layer; a page without one is left out.</summary>
    public const string Text = "text";

    /// <summary>"images": the page's picture, its text not read.</summary>
    public const string Images = "images";

    /// <summary>"both": the page's picture, then its text layer when it has one.</summary>
    public const string Both = "both";

    private static readonly KindTable<IDocumentInputMode> Table = BuiltIn();

    static DocumentInputModes() => LibraryDefaults.Ensure(typeof(DocumentInputModes));

    private static KindTable<IDocumentInputMode> BuiltIn()
    {
        var table = new KindTable<IDocumentInputMode>(nameof(DocumentInputModes), "Document input mode", "add it with DocumentInputModes.Register",
            static (slot, app, library) => new GuardedMode(slot, app, library), StringComparer.OrdinalIgnoreCase);
        table.RegisterDefault(new Mode(Auto, "the text layer where a page has a usable one, else its picture", DocumentParts.Text | DocumentParts.Images | DocumentParts.Paths, ChooseAuto));
        table.RegisterDefault(new Mode(Text, "the text layer; a page without one is left out", DocumentParts.Text, static (content, _) => content.Letters > 0
            ? new DocumentInputChoice(Text: true, Picture: false, content.Unmapped > 0 ? "some of its characters stand for nothing" : null)
            : new DocumentInputChoice(Text: false, Picture: false, NoText(content))));
        // Its images are read (not decoded) for what the document says of the page: damage, a refused password. A drawing's
        // issues hold what the drawer left out alone.
        table.RegisterDefault(new Mode(Images, "the page's picture", DocumentParts.Images, static (_, _) => new DocumentInputChoice(Text: false, Picture: true)));
        table.RegisterDefault(new Mode(Both, "the page's picture, then its text layer", DocumentParts.Text, static (content, _) => new DocumentInputChoice(Text: content.Letters > 0, Picture: true,
            content.Letters > 0 ? null : NoText(content) + ": the picture alone")));
        return table;
    }

    private static string NoText(DocumentPageContent content) => content.Unmapped > 0 ? "none of its characters says what it stands for" : "no text layer";

    private static DocumentInputChoice ChooseAuto(DocumentPageContent content, DocumentInputOptions options)
    {
        if (!content.Drawn)
        {
            return new DocumentInputChoice(Text: false, Picture: false, "a blank page");
        }

        string? why = content.Letters + content.Unmapped == 0 ? "no text layer (a scan or a drawing)"
            : content.Letters == 0 || content.UnmappedShare > options.MaxUnmapped ? "its text cannot be trusted (too many characters stand for nothing)"
            : content.Letters < options.MinCharacters && content.PictureShare >= options.PictureShare ? "little text on a page a picture covers"
            : null;
        if (why is null)
        {
            return new DocumentInputChoice(Text: true, Picture: false, content.Pictures > 0 ? "its images are not in the text (both or images gives them)" : null);
        }

        // Without a reader of pictures the little text there is still says something; text that cannot be trusted does not.
        return !options.ReadsPictures && content.Letters > 0 && content.UnmappedShare <= options.MaxUnmapped
            ? new DocumentInputChoice(Text: true, Picture: false, why)
            : new DocumentInputChoice(Text: false, Picture: true, why);
    }

    /// <summary>Registers <paramref name="mode"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IDocumentInputMode mode) => Table.Register(mode, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's mode <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The mode registered as <paramref name="name"/>, or null.</summary>
    public static IDocumentInputMode? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The mode registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IDocumentInputMode Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's mode <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IDocumentInputMode? Default(string name) => Table.Default(name);

    /// <summary>Who registered the mode <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>
    /// What happens when the app's mode <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set;
    /// <see cref="SlotPolicy.FallBack"/> decides with the library's), or whether it only runs beside the library's
    /// (<see cref="SlotPolicy.Shadow"/>: the library's choice is used, the two compared).
    /// </summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered mode as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    // A built-in mode: its parts and its rule.
    private sealed class Mode(string name, string summary, DocumentParts parts, Func<DocumentPageContent, DocumentInputOptions, DocumentInputChoice> choose) : IDocumentInputMode
    {
        public string Name => name;

        public string Summary => summary;

        public DocumentParts Parts => parts;

        public DocumentInputChoice Choose(DocumentPageContent content, DocumentInputOptions options) => choose(content, options);
    }

    // An app's mode over the library's: each choice falls back on its own, or is compared with the library's (the parts
    // read are what either needs, so both decide from the same page).
    private sealed class GuardedMode(Slot slot, IDocumentInputMode app, IDocumentInputMode library) : IDocumentInputMode
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public DocumentParts Parts => app.Parts | library.Parts;

        public DocumentInputChoice Choose(DocumentPageContent content, DocumentInputOptions options) =>
            slot.Call(() => app.Choose(content, options), () => library.Choose(content, options), (a, b) => Comparisons.Exact((a.Text, a.Picture), (b.Text, b.Picture)));
    }
}
