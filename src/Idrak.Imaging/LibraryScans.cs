// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging;

/// <summary>
/// Idrak.Imaging's scan looks by name: the image transforms a scan profile names (the ones a caller hands over first,
/// then the library's Pillow operations, <see cref="LibraryImageTransforms"/>, then its scan degradations and paper
/// effects), and its scan profiles (clean, office, old, pale, worn, fax, handled, marked, damaged, scanner, aged,
/// copied, photo, wrecked and mixed), each a fixed list walked in order, each asked its name (case ignored); profiles
/// joined with '+'. Another name is not registered.
/// </summary>
public static class LibraryScans
{
    // The library's profiles, made the first time one is asked for (parsed over the library's transforms).
    private static readonly Lazy<ScanProfile[]> Made = new(MakeProfiles);

    // The library's transforms alone, one delegate for every parse.
    private static readonly Func<string, IImageTransform?> Library = name => Transform(name);

    /// <summary>The library's scan degradations and paper effects, in the order they are asked (after the Pillow operations).</summary>
    public static IReadOnlyList<IImageTransform> Effects { get; } = Array.AsReadOnly<IImageTransform>([.. ScanTransforms.All, .. PaperTransforms.All]);

    /// <summary>The library's scan profiles, in the order they are asked.</summary>
    public static IReadOnlyList<ScanProfile> Profiles => Made.Value;

    /// <summary>The names of the transforms a profile may name (the library's), for messages.</summary>
    public static string Names => string.Join(", ", LibraryImageTransforms.All.Concat(Effects).Select(t => t.Name));

    /// <summary>The library's profiles' names, for messages.</summary>
    public static string ProfileNames => string.Join(", ", Made.Value.Select(p => p.Name));

    /// <summary>
    /// The transform <paramref name="name"/> names: the first of <paramref name="own"/> (the caller's) of that name, then
    /// the library's Pillow operation of it (<see cref="LibraryImageTransforms.Named"/>), then its scan degradation or
    /// paper effect (case ignored); null when none is.
    /// </summary>
    public static IImageTransform? Transform(string name, IReadOnlyList<IImageTransform>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (LibraryImageTransforms.Named(name, own) is { } named)
        {
            return named;
        }

        string asked = name.Trim();
        foreach (var effect in Effects)
        {
            if (effect.Name.Equals(asked, StringComparison.OrdinalIgnoreCase))
            {
                return effect;
            }
        }

        return null;
    }

    /// <summary>A lookup of the transforms <paramref name="own"/> hands over, then the library's: what a scan profile written as text names its steps through.</summary>
    public static Func<string, IImageTransform?> Lookup(IReadOnlyList<IImageTransform>? own = null) => own is null ? Library : name => Transform(name, own);

    /// <summary>
    /// The profile <paramref name="nameOrText"/> names: the first of <paramref name="profiles"/> (the caller's), then of the
    /// library's, of that name; profiles joined with '+' ("damaged+marked"), each drawing its own steps for the page, in
    /// that order, a step two of them took (a turn, the JPEG) taken once, where the later one puts it; or, when it names
    /// none and has a step in it (an '=', a ',' or a transform's name), a profile written as that text ("custom") over the
    /// transforms handed over, then the library's.
    /// </summary>
    /// <exception cref="NotSupportedException">A name that is not registered.</exception>
    /// <exception cref="ArgumentException">A profile written as text that does not parse, or a '+' with no name on one side.</exception>
    public static IScanProfile Profile(string nameOrText, IReadOnlyList<IScanProfile>? profiles = null, IReadOnlyList<IImageTransform>? own = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nameOrText);
        string text = nameOrText.Trim();
        if (Named(text, profiles) is { } named)
        {
            return named;
        }

        if (text.Contains('+') && !text.Contains('=') && !text.Contains(','))
        {
            var looks = text.Split('+', StringSplitOptions.TrimEntries);
            return looks.Any(l => l.Length == 0)
                ? throw new ArgumentException($"'{text}' joins scan profiles with '+', a name on each side.")
                : new JoinedProfile(string.Join("+", looks), [.. looks.Select(l => Named(l, profiles) ?? throw NotRegistered(l))]);
        }

        var lookup = Lookup(own);
        return text.Contains('=') || text.Contains(',') || lookup(text.Split('@')[0].Trim().ToLowerInvariant()) is not null
            ? new ScanProfile("custom", text, lookup, known: () => Names)
            : throw NotRegistered(text);
    }

    // The profile of that name: the caller's first, then the library's; null when none is.
    private static IScanProfile? Named(string name, IReadOnlyList<IScanProfile>? profiles)
    {
        foreach (var profile in profiles ?? [])
        {
            if (profile.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return profile;
            }
        }

        foreach (var profile in Made.Value)
        {
            if (profile.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return profile;
            }
        }

        return null;
    }

    private static NotSupportedException NotRegistered(string name) =>
        new($"The scan profile '{name}' is not registered (Idrak.Imaging's: {ProfileNames}); or write one as text (such as rotate=-1..1@0.8,jpeg=50..90).");

    private static ScanProfile[] MakeProfiles() =>
        [.. ScanTransforms.Profiles.Concat(PaperTransforms.Profiles).Select(p => new ScanProfile(p.Name, p.Text, Library, p.Summary, () => Names))];

    // Profiles taken together: each samples the page from its own seed. A transform a later one names too is left to
    // the later one, at its chance and place (so the capture steps, a turn or the JPEG, stay last and are not done twice);
    // for a profile that is not written as text, a transform two of them took runs once, where the later one puts it.
    private sealed class JoinedProfile : IScanProfile
    {
        private readonly IScanProfile[] _looks;
        private readonly string[][] _later;                                    // each look's: the transforms a later written look names

        public JoinedProfile(string name, IScanProfile[] looks)
        {
            Name = name;
            _looks = looks;
            _later = new string[looks.Length][];
            var named = new List<string>();
            for (int i = looks.Length - 1; i >= 0; i--)
            {
                _later[i] = [.. named];
                if (looks[i] is ScanProfile written)
                {
                    foreach (string transform in written.Transforms)
                    {
                        if (!named.Contains(transform, StringComparer.OrdinalIgnoreCase))
                        {
                            named.Add(transform);
                        }
                    }
                }
            }
        }

        public string Name { get; }

        public string Summary => string.Join("; then ", _looks.Select(l => l.Summary));

        public ImageTransformPipeline Sample(int seed)
        {
            var random = new Random(seed);
            var steps = new List<(int Index, ImageTransformStep Step, IImageTransform Transform)>();
            for (int index = 0; index < _looks.Length; index++)
            {
                var sampled = _looks[index].Sample(random.Next());
                for (int s = 0; s < sampled.Steps.Count; s++)
                {
                    if (!_later[index].Contains(sampled.Steps[s].Name, StringComparer.OrdinalIgnoreCase))
                    {
                        steps.Add((index, sampled.Steps[s], sampled.Transforms[s]));
                    }
                }
            }

            return new ImageTransformPipeline(steps.Where((s, at) => !steps.Skip(at + 1)
                .Any(t => t.Index != s.Index && t.Step.Name.Equals(s.Step.Name, StringComparison.OrdinalIgnoreCase))).Select(s => (s.Step, s.Transform)));
        }
    }
}
