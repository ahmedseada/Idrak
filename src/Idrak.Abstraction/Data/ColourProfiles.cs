// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Data;

/// <summary>
/// A colour profile read: how the amounts one device, camera or press gave its colours in are shown as light (sRGB's red,
/// green and blue). Safe to use from several threads.
/// </summary>
public interface IColourProfile
{
    /// <summary>The components a colour of it has: 1 (grey), 3 (red, green and blue) or 4 (cyan, magenta, yellow and black ink).</summary>
    int Components { get; }

    /// <summary>
    /// Whether its colours are the light already (an sRGB profile's: to within a level of 255, what 8 bits can tell): a
    /// caller may use them as they are.
    /// </summary>
    bool IsLight { get; }

    /// <summary>
    /// The light of each colour of <paramref name="colours"/> (<see cref="Components"/> values a colour, each 0 to 1, one
    /// colour after another) into <paramref name="light"/>: red, green and blue, each 0 to 1.
    /// </summary>
    /// <exception cref="ArgumentException">The colours are not whole, or the light has no room for three a colour.</exception>
    void ToLight(ReadOnlySpan<float> colours, Span<float> light);

    /// <summary>
    /// The same of 8-bit components into 8-bit red, green and blue (an image's rows): unless a profile has its own way,
    /// through <see cref="ToLight(ReadOnlySpan{float}, Span{float})"/>, rounded half to even.
    /// </summary>
    /// <exception cref="ArgumentException">The colours are not whole, or the light has no room for three a colour.</exception>
    void ToLight(ReadOnlySpan<byte> colours, Span<byte> light) => LightBytes.Convert(Components, colours, light, ToLight);
}

/// <summary>What reads the colour profiles that documents and images carry: a <see cref="ColourProfiles"/> kind. Safe to use from several threads.</summary>
public interface IColourProfileReader : IKind
{
    /// <summary>
    /// The profile <paramref name="data"/> holds, or null when this reader leaves profiles aside (its colours are then read
    /// as if none were given). The data may be let go once it returns.
    /// </summary>
    /// <exception cref="InvalidDataException">The data is not a profile, or is damaged.</exception>
    /// <exception cref="NotSupportedException">It is a profile this reader cannot apply (the message says what of it).</exception>
    IColourProfile? Read(ReadOnlyMemory<byte> data);
}

/// <summary>
/// The readers of colour profiles, by name (ignoring case). Built in: <see cref="Icc"/>, and <see cref="None"/>, which
/// leaves every profile aside. A document is read with the one <see cref="DocumentOptions.ColourProfile"/> names. Register
/// another with <see cref="Register"/>; one registered under a library name takes its place, which stays behind it (see
/// <see cref="SetPolicy"/>).
/// </summary>
public static class ColourProfiles
{
    /// <summary>
    /// "icc": ICC profiles (ICC.1, versions 2 and 4) of grey, RGB and CMYK: by their curves and matrix, or by their tables
    /// (for ink, the perceptual one where there is one), the darkest colour a profile gives shown as black.
    /// </summary>
    public const string Icc = "icc";

    /// <summary>"none": no profile is applied; colours are read by their number of components.</summary>
    public const string None = "none";

    private static readonly KindTable<IColourProfileReader> Table = new(nameof(ColourProfiles), "Colour profile reader",
        "add it with ColourProfiles.Register (DocumentOptions.ColourProfile or IDRAK_DOCUMENT_COLOUR_PROFILE names the one in use)",
        (slot, app, library) => new GuardedReader(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static ColourProfiles() => Overrides.AsLibraryDefaults(static () =>
    {
        Table.Register(new IccProfileReader());
        Table.Register(new NoProfiles());
    });

    /// <summary>Registers <paramref name="reader"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IColourProfileReader reader) => Table.Register(reader, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's reader <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The reader registered as <paramref name="name"/>, or null.</summary>
    public static IColourProfileReader? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The reader registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IColourProfileReader Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's reader <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IColourProfileReader? Default(string name) => Table.Default(name);

    /// <summary>Who registered the reader <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>What happens when the app's reader <paramref name="name"/> fails, or whether it only runs beside the library's (see <see cref="SlotPolicy"/>).</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered reader as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    // An app's reader over the library's: compared by the light its profile gives a few colours, within a level of 255.
    private sealed class GuardedReader(Slot slot, IColourProfileReader app, IColourProfileReader library) : IColourProfileReader
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public IColourProfile? Read(ReadOnlyMemory<byte> data) => slot.Call(() => app.Read(data), () => library.Read(data), Difference);

        private static string? Difference(IColourProfile? expected, IColourProfile? actual) =>
            expected?.Components != actual?.Components ? $"a profile of {actual?.Components ?? 0} components, expected {expected?.Components ?? 0}"
            : expected is null || actual is null ? null
            : Comparisons.Difference(Shown(expected), Shown(actual), 1f / 255);

        private static float[] Shown(IColourProfile profile)
        {
            const int Steps = 5;                                         // 0, a quarter, a half, three quarters and 1 of each component
            int colours = 1;
            for (int c = 0; c < profile.Components; c++)
            {
                colours *= Steps;
            }

            var from = new float[colours * profile.Components];
            for (int i = 0; i < from.Length; i++)
            {
                int place = i / profile.Components;
                for (int c = i % profile.Components; c > 0; c--)
                {
                    place /= Steps;
                }

                from[i] = place % Steps / (Steps - 1f);
            }

            var light = new float[3 * colours];
            profile.ToLight(from, light);
            return light;
        }
    }

    /// <summary>"none" (<see cref="None"/>).</summary>
    private sealed class NoProfiles : IColourProfileReader
    {
        public string Name => None;

        public string Summary => "no profile is applied: colours are read by their number of components";

        public IColourProfile? Read(ReadOnlyMemory<byte> data) => null;
    }
}

/// <summary>Colours' parts as numbers, 0 to 1, into their light.</summary>
internal delegate void PartsToLight(ReadOnlySpan<float> parts, Span<float> light);

/// <summary>8-bit rows through a conversion that works on numbers, a block at a time.</summary>
internal static class LightBytes
{
    /// <summary>The colours <paramref name="parts"/> values hold, <paramref name="components"/> each, when <paramref name="light"/> values have room for three each.</summary>
    /// <exception cref="ArgumentException">They are not whole colours, or there is no room.</exception>
    public static int Colours(int components, int parts, int light) => parts % components != 0 || light < parts / components * 3
        ? throw new ArgumentException($"Colours are {components} values each and their light three: {parts} values, room for {light} of light.")
        : parts / components;

    /// <summary><paramref name="parts"/> (0 to 255) into <paramref name="light"/> through <paramref name="convert"/>, rounded half to even.</summary>
    public static void Convert(int components, ReadOnlySpan<byte> parts, Span<byte> light, PartsToLight convert)
    {
        int colours = Colours(components, parts.Length, light.Length);
        const int Block = 256;
        int most = Math.Min(Block, colours);
        float[] rented = ArrayPool<float>.Shared.Rent(Math.Max(1, (components + 3) * most));
        try
        {
            for (int start = 0; start < colours; start += Block)
            {
                int n = Math.Min(Block, colours - start);
                Span<float> from = rented.AsSpan(0, components * n), to = rented.AsSpan(components * n, 3 * n);
                var bytes = parts.Slice(components * start, components * n);
                for (int i = 0; i < from.Length; i++)
                {
                    from[i] = bytes[i] / 255f;
                }

                convert(from, to);
                var target = light.Slice(3 * start, 3 * n);
                for (int i = 0; i < to.Length; i++)
                {
                    target[i] = (byte)Math.Clamp(MathF.Round(to[i] * 255f, MidpointRounding.ToEven), 0f, 255f);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }
}
