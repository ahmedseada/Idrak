// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Maui.Abstractions;

/// <summary>What a feature needs from the phone, asked for when it opens.</summary>
[Flags]
public enum PhoneNeeds
{
    /// <summary>Nothing.</summary>
    None = 0,

    /// <summary>The microphone (RECORD_AUDIO on Android), asked at first use.</summary>
    Microphone = 1,

    /// <summary>The camera (CAMERA on Android), asked at first use.</summary>
    Camera = 2,

    /// <summary>The network (a download; INTERNET on Android, granted at install).</summary>
    Network = 4,

    /// <summary>A model in the model store (pulled once, then used offline).</summary>
    Model = 8,
}

/// <summary>Where a feature stands: built, or placed in the menu ahead of the phase that builds it.</summary>
public enum FeatureState
{
    /// <summary>Built: its page does what its summary says.</summary>
    Ready = 0,

    /// <summary>
    /// Not built yet: it keeps its name, title and place in the menu, and its page (the library's placeholder) says what
    /// it will do (<see cref="IMobileFeature.Coming"/>) and need. Its phase replaces the placeholder's page and view model
    /// under the same name, so the menu does not change.
    /// </summary>
    Planned = 1,
}

/// <summary>Where a feature is listed among the labs (the All labs sheet or page): by what it works on.</summary>
public enum FeatureGroup
{
    /// <summary>The phone itself and the app: models, devices, tests, settings (the default).</summary>
    Device = 0,

    /// <summary>Language: chat, retrieval.</summary>
    Language = 1,

    /// <summary>Voice: speech into text, text into speech, sound processing.</summary>
    Voice = 2,

    /// <summary>Vision: reading a photo, image transforms.</summary>
    Vision = 3,
}

/// <summary>
/// One feature of the app: a page and its view model, listed in the app's menu by its name (<see cref="MobileFeatures"/>:
/// the library's, and the app's own handed over in <see cref="IdrakMauiOptions.Features"/>). A feature says what it needs from the phone (<see cref="Needs"/>) and from the library
/// (<see cref="Packages"/>, <see cref="ModelFamilies"/>), so the app asks for a permission or a model before it opens.
/// </summary>
public interface IMobileFeature
{
    /// <summary>Its name ("devices"): what the app's settings and links name it by.</summary>
    string Name { get; }

    /// <summary>One line on it, for listings.</summary>
    string Summary { get; }

    /// <summary>The name in the menu and the page's title ("Devices").</summary>
    string Title { get; }

    /// <summary>A character or two drawn in the system font beside the title in the menu.</summary>
    string Glyph { get; }

    /// <summary>
    /// Where it stands in the menu: lower first, then by title. A feature that sets none (<see cref="MobileFeatures.Unordered"/>)
    /// takes the place of the library's feature of its name when there is one (so a feature of a planned one's name
    /// keeps its place), and otherwise comes after every ordered one.
    /// </summary>
    int Order => MobileFeatures.Unordered;

    /// <summary>Whether it is built (<see cref="FeatureState.Ready"/>, the default) or planned (a placeholder page).</summary>
    FeatureState State => FeatureState.Ready;

    /// <summary>What it will do once built, one line for its placeholder page; "" for a ready feature (the default).</summary>
    string Coming => "";

    /// <summary>Where it is listed among the labs (<see cref="FeatureGroup.Device"/> unless it says).</summary>
    FeatureGroup Group => FeatureGroup.Device;

    /// <summary>A few words for a lab's card ("Live speech to text"); "" uses its summary (the default).</summary>
    string Tagline => "";

    /// <summary>The name of its icon among Idrak's (<c>Idrak.Maui.Theme.IdrakIcons</c>: "chat", "mic"); "" draws <see cref="Glyph"/> (the default).</summary>
    string Icon => "";

    /// <summary>What it needs from the phone.</summary>
    PhoneNeeds Needs { get; }

    /// <summary>The library's packages it uses ("Idrak.Gpu"), for listings.</summary>
    IReadOnlyList<string> Packages { get; }

    /// <summary>The model families it needs ("qwen3"); empty when none.</summary>
    IReadOnlyList<string> ModelFamilies { get; }

    /// <summary>A new view model for the page, its services taken from <paramref name="services"/>.</summary>
    object CreateViewModel(IServiceProvider services);

    /// <summary>A new page bound to <paramref name="viewModel"/> (one <see cref="CreateViewModel"/> made).</summary>
    Page CreatePage(IServiceProvider services, object viewModel);

    /// <summary>
    /// Its content as a view bound to <paramref name="viewModel"/>, for a section of the app's navigation to host (a tab of
    /// the bottom bar or the rail; <see cref="AppSections"/>); null (the default) when it has none, and the section opens its
    /// page instead.
    /// </summary>
    View? CreateView(IServiceProvider services, object viewModel) => null;
}

/// <summary>
/// The app's features. The library's: "devices" (the devices found, the Vulkan driver loaded in
/// the app's own process with its measured width, subgroup sizes and memory budget, CPU features, memory in use) and
/// "models" (pull a Hugging Face model into the app's storage with its progress, list the models with their sizes,
/// remove one, the storage's free space), "chat" (a model of the store chats, its answer streamed with its tokens per
/// second; the families are the app's to register), "transcribe" (speech into text, live), "speak" (text read aloud on the
/// speaker, played as each sentence is made), "audio-process" (a recording through a pipeline of the library's
/// processors, heard before and after), "ocr" (a photo read by a vision-language model of the store, streamed; the vision
/// families are the app's) and "image" (transforms and scan profiles on a photo, cold and warm): a fixed list
/// (<see cref="Library"/>). The app hands its own over in <see cref="IdrakMauiOptions.Features"/>: one under a library name
/// takes the library's place. A name is found by walking the app's features, then the library's, each one's own name
/// compared (ignoring case). <see cref="Enabled"/> lists them in menu order without those the settings turn off.
/// </summary>
public static class MobileFeatures
{
    /// <summary>The library's devices page.</summary>
    public const string Devices = "devices";

    /// <summary>The library's models page.</summary>
    public const string Models = "models";

    /// <summary>The <see cref="IMobileFeature.Order"/> of a feature that sets none: after every ordered one.</summary>
    public const int Unordered = int.MaxValue;

    /// <summary>The library's chat page (planned: a small model streams its answer).</summary>
    public const string Chat = "chat";

    /// <summary>The library's live transcription page (planned).</summary>
    public const string Transcribe = "transcribe";

    /// <summary>The library's speech synthesis page: text read aloud on the speaker.</summary>
    public const string Speak = "speak";

    /// <summary>The library's audio processing page: a sound through a pipeline, heard before and after.</summary>
    public const string AudioProcess = "audio-process";

    /// <summary>The library's text reading page: a photo read by a vision-language model.</summary>
    public const string Ocr = "ocr";

    /// <summary>The library's image transforms page: transforms and scan profiles on a photo.</summary>
    public const string Image = "image";

    /// <summary>Text drawn as scanned pages (the Generate lab).</summary>
    public const string Generate = "generate";

    /// <summary>The app's command runner (the Terminal page).</summary>
    public const string Terminal = "terminal";

    /// <summary>The library's retrieval page (planned).</summary>
    public const string Search = "search";

    // The library's features: the planned ones, then the built ones in menu order. A fixed list, made once.
    private static readonly IMobileFeature[] LibraryFeatures =
    [
        .. Idrak.Maui.Views.PlannedFeatures.Library,
        new Idrak.Maui.Views.DevicesFeature(),
        new Idrak.Maui.Views.ModelsFeature(),
        new Idrak.Maui.Views.ChatFeature(),
        new Idrak.Maui.Views.TranscribeFeature(),
        new Idrak.Maui.Views.SpeakFeature(),
        new Idrak.Maui.Views.AudioProcessFeature(),
        new Idrak.Maui.Views.OcrFeature(),
        new Idrak.Maui.Views.ImageFeature(),
        new Idrak.Maui.Views.GenerateFeature(),
        new Idrak.Maui.Views.TerminalFeature(),
    ];

    /// <summary>The library's features, in the order they are listed before sorting.</summary>
    public static IReadOnlyList<IMobileFeature> Library { get; } = Array.AsReadOnly(LibraryFeatures);

    /// <summary>
    /// Every feature in menu order (<see cref="Place"/>, then the title), the ready and the planned
    /// (<see cref="IMobileFeature.State"/>) alike: the app's own (<see cref="IdrakMauiOptions.Features"/>), then the
    /// library's that none of them takes the place of.
    /// </summary>
    public static IReadOnlyList<IMobileFeature> All(IdrakMauiOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return [.. Listed(options.Features).OrderBy(Place).ThenBy(f => f.Title, StringComparer.CurrentCultureIgnoreCase)];
    }

    /// <summary>
    /// Where <paramref name="feature"/> stands in the menu: its <see cref="IMobileFeature.Order"/>, or, when it sets none,
    /// the library's feature of its name's (a ready feature of a planned one's name keeps its place), else
    /// <see cref="Unordered"/>.
    /// </summary>
    public static int Place(IMobileFeature feature)
    {
        ArgumentNullException.ThrowIfNull(feature);
        int order = feature.Order;
        return order == Unordered && LibraryFeature(feature.Name) is { } library ? library.Order : order;
    }

    // The app's features, then the library's whose name none of the app's states.
    private static IEnumerable<IMobileFeature> Listed(IReadOnlyList<IMobileFeature> own)
    {
        foreach (var feature in own)
        {
            yield return feature;
        }

        foreach (var feature in LibraryFeatures)
        {
            if (Named(own, feature.Name) is null)
            {
                yield return feature;
            }
        }
    }

    // The first of `features` whose own name is `name` (ignoring case), or null.
    private static IMobileFeature? Named(IReadOnlyList<IMobileFeature> features, string name)
    {
        foreach (var feature in features)
        {
            if (feature.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return feature;
            }
        }

        return null;
    }

    // The library's feature of that name, or null.
    private static IMobileFeature? LibraryFeature(string name) => Named(LibraryFeatures, name);

    // The app's options (UseIdrak's), or the library's defaults where none were added.
    private static IdrakMauiOptions OptionsOf(IServiceProvider services) => services.GetService(typeof(IdrakMauiOptions)) as IdrakMauiOptions ?? new IdrakMauiOptions();

    /// <summary>The feature named <paramref name="name"/>: the app's own (<see cref="IdrakMauiOptions.Features"/>), else the library's; null when none states it.</summary>
    public static IMobileFeature? Find(string name, IdrakMauiOptions options)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(options);
        return Named(options.Features, name) ?? LibraryFeature(name);
    }

    /// <summary>The feature named <paramref name="name"/> (see <see cref="Find"/>).</summary>
    /// <exception cref="NotSupportedException">None states that name (the message names the features there are).</exception>
    public static IMobileFeature Get(string name, IdrakMauiOptions options) => Find(name, options)
        ?? throw new NotSupportedException($"The feature '{name}' is not registered (features: {string.Join(", ", Listed(options.Features).Select(f => f.Name))}).");

    /// <summary>The features in menu order, without those <paramref name="options"/> turn off.</summary>
    public static IReadOnlyList<IMobileFeature> Enabled(IdrakMauiOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return [.. All(options).Where(f => options.IsFeatureEnabled(f.Name))];
    }

    /// <summary>The page of feature <paramref name="name"/> (the app's options in <paramref name="services"/> say whose), bound to a new view model of it.</summary>
    /// <exception cref="NotSupportedException">No feature states that name.</exception>
    public static Page Open(string name, IServiceProvider services)
    {
        ArgumentNullException.ThrowIfNull(services);
        var feature = Get(name, OptionsOf(services));
        object viewModel = feature.CreateViewModel(services);
        var page = feature.CreatePage(services, viewModel);
        page.BindingContext ??= viewModel;
        page.Title ??= feature.Title;
        return page;
    }
}
