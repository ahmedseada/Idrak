// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Data;

/// <summary>What a page gives a picture it asks for: the size it will be shown at, and the fonts its letters may be set in.</summary>
/// <param name="Width">Its width on the page, in pixels.</param>
/// <param name="Height">Its height on the page, in pixels.</param>
public sealed record PagePictureContext(int Width, int Height)
{
    /// <summary>The page's fonts, its text's first.</summary>
    public IReadOnlyList<IFontFace> Fonts { get; init; } = [];

    /// <summary>Whether the page reads right to left.</summary>
    public bool RightToLeft { get; init; }
}

/// <summary>A picture as its source drew it.</summary>
/// <param name="Image">Its pixels, grey or RGB in [0, 1], of any size: the page fits it into its box.</param>
/// <param name="Mask">How much each pixel shows (one channel of the same size, 0 clear to 1 opaque); null: all of it.</param>
public sealed record PagePictureImage(ImageData Image, ImageData? Mask = null);

/// <summary>
/// A source of the pictures a page shows (<see cref="ShapePicture"/>): made ones, or ones the user gives. The same picture
/// asked in the same context gives the same pixels; what it takes besides (a file, words, colours) stands in the picture.
/// Register one with <see cref="PagePictures.Register"/>.
/// </summary>
public interface IPagePicture : IKind
{
    /// <summary>Throws unless <paramref name="picture"/> holds what the source needs (a file that is there), saying what it lacks.</summary>
    /// <exception cref="ArgumentException">Something is missing or wrong; the message says what.</exception>
    void Check(ShapePicture picture);

    /// <summary>Draws <paramref name="picture"/> for <paramref name="context"/>; null where it has none to give.</summary>
    /// <exception cref="ArgumentException">As <see cref="Check"/>.</exception>
    /// <exception cref="InvalidDataException">A picture given is damaged or of no known format; the message names it.</exception>
    PagePictureImage? Draw(ShapePicture picture, PagePictureContext context);
}

/// <summary>
/// The sources of a page's pictures, by name (ignoring case). Built in (Idrak.Imaging): <c>mark</c> (a neutral mark made of
/// the library's own shapes and letters, in the colours asked), <c>emblem</c> (a small one, partly filled), <c>made</c> (a
/// neutral picture: areas of colour, a gradient, simple shapes; at the page's edge a decoration that runs out from there) and
/// <c>files</c> (a picture the user gives, or one of a folder's, picked by the seed). Register another with <see cref="Register"/>; one under a library name shadows the
/// library's, which <see cref="Unregister"/> brings back, guarded by its <see cref="SetPolicy">policy</see>.
/// </summary>
public static class PagePictures
{
    /// <summary>The source of neutral marks.</summary>
    public const string Mark = "mark";

    /// <summary>The source of small emblems, partly filled.</summary>
    public const string Emblem = "emblem";

    /// <summary>The source of neutral pictures.</summary>
    public const string Made = "made";

    /// <summary>The source of pictures the user gives.</summary>
    public const string Files = "files";

    private static readonly KindTable<IPagePicture> Table = new(nameof(PagePictures), "Page picture", "add it with PagePictures.Register",
        (slot, app, library) => new GuardedPicture(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static PagePictures() => LibraryDefaults.Ensure(typeof(PagePictures));

    /// <summary>Registers <paramref name="picture"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IPagePicture picture) => Table.Register(picture, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's source <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The source registered as <paramref name="name"/>, or null.</summary>
    public static IPagePicture? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The source registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names the registered ones.</exception>
    public static IPagePicture Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's source <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IPagePicture? Default(string name) => Table.Default(name);

    /// <summary>Who registered the source <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>
    /// What happens when the app's source <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set;
    /// <see cref="SlotPolicy.FallBack"/> draws with the library's; <see cref="SlotPolicy.Shadow"/> lets the library's draw and
    /// compares the app's on a sample of pictures).
    /// </summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered source as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    // An app's source over the library's: each picture falls back on its own, or is compared with the library's.
    private sealed class GuardedPicture(Slot slot, IPagePicture app, IPagePicture library) : IPagePicture
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public void Check(ShapePicture picture) => (slot.Policy == SlotPolicy.Shadow ? library : app).Check(picture);

        public PagePictureImage? Draw(ShapePicture picture, PagePictureContext context)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                var answer = library.Draw(picture, context);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        run.Done(Difference(answer, app.Draw(picture, context)));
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
                return app.Draw(picture, context);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                return library.Draw(picture, context);
            }
        }

        private static string? Difference(PagePictureImage? a, PagePictureImage? b) =>
            Comparisons.Exact((a?.Image.Channels, a?.Image.Height, a?.Image.Width, a?.Mask is null), (b?.Image.Channels, b?.Image.Height, b?.Image.Width, b?.Mask is null))
            ?? (a is null || b is null ? null : Comparisons.Difference(a.Image.Pixels, b.Image.Pixels, 1e-3f) ?? (a.Mask is null ? null : Comparisons.Difference(a.Mask.Pixels, b.Mask!.Pixels, 1e-3f)));
    }
}
