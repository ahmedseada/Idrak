// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Idrak.Abstraction.Data;

/// <summary>
/// How amounts of cyan, magenta, yellow and black ink are shown as light, for a colour given in ink with no profile that
/// says so (a PDF's DeviceCMYK): a <see cref="DocumentInks"/> kind. Safe to use from several threads.
/// </summary>
public interface IDocumentInks : IKind
{
    /// <summary>
    /// The light of each colour of <paramref name="inks"/> (cyan, magenta, yellow and black, each 0 for none to 1 for
    /// full, one colour after another) into <paramref name="light"/>: red, green and blue, each 0 to 1. No ink is white,
    /// 1 exactly.
    /// </summary>
    /// <exception cref="ArgumentException">The inks are not four a colour, or the light has no room for three a colour.</exception>
    void ToLight(ReadOnlySpan<float> inks, Span<float> light);

    /// <summary>
    /// The same of 8-bit inks (0 none, 255 full) into 8-bit red, green and blue (an image's rows): unless a kind has its
    /// own way, through <see cref="ToLight(ReadOnlySpan{float}, Span{float})"/>, rounded half to even.
    /// </summary>
    /// <exception cref="ArgumentException">The inks are not four a colour, or the light has no room for three a colour.</exception>
    void ToLight(ReadOnlySpan<byte> inks, Span<byte> light) => LightBytes.Convert(4, inks, light, ToLight);
}

/// <summary>
/// The ways ink is shown as light, by name (ignoring case). Built in: <see cref="Press"/> (the one used unless
/// <see cref="Used"/> or <see cref="Variable"/> names another) and <see cref="Plain"/>. Every colour a document gives in
/// ink goes through the one in use, unless a profile says what its inks are (<see cref="ColourProfiles"/>):
/// <see cref="DocumentColour.Light"/>, and the colours a reader turns into light itself (an image's pixels, tints of a spot
/// colour whose alternate is ink). Register another with <see cref="Register"/>; one registered under a
/// library name takes its place, which stays behind it (see <see cref="SetPolicy"/>).
/// </summary>
public static class DocumentInks
{
    /// <summary>"press": the inks as a printing press lays them on white paper, as the usual viewers show them: cyan a sky blue, black a very dark grey, the mid tones darker than their share.</summary>
    public const string Press = "press";

    /// <summary>"plain": light = (1 - ink)(1 - black), each ink a pure screen colour (cyan is 0 1 1), as image libraries turn CMYK pixels to RGB.</summary>
    public const string Plain = "plain";

    /// <summary>The variable that names the way in use (<see cref="Used"/>): "IDRAK_DOCUMENT_INKS".</summary>
    public const string Variable = "IDRAK_DOCUMENT_INKS";

    private static readonly KindTable<IDocumentInks> Table = new(nameof(DocumentInks), "Document ink conversion",
        "add it with DocumentInks.Register (DocumentInks.Used or IDRAK_DOCUMENT_INKS names the one in use)",
        (slot, app, library) => new GuardedInks(slot, app, library), StringComparer.OrdinalIgnoreCase);

    static DocumentInks() => Overrides.AsLibraryDefaults(static () =>
    {
        Table.Register(new PressInks());
        Table.Register(new PlainInks());
    });

    private static string s_used = DocumentSettings.Text(Variable) ?? Press;

    /// <summary>The way every colour given in ink is shown as light: a registered name (<see cref="Press"/> unless <see cref="Variable"/> names another).</summary>
    /// <exception cref="ArgumentException">Set to an empty or blank name.</exception>
    public static string Used
    {
        get => Volatile.Read(ref s_used);
        set
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(value);
            Volatile.Write(ref s_used, value);
        }
    }

    /// <summary>The conversion in use: the one registered as <see cref="Used"/>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IDocumentInks Current => Table.Get(Used);

    /// <summary>Registers <paramref name="inks"/> under its name (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IDocumentInks inks) => Table.Register(inks, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's conversion <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>The conversion registered as <paramref name="name"/>, or null.</summary>
    public static IDocumentInks? Find(ReadOnlySpan<char> name) => Table.Find(name);

    /// <summary>The conversion registered as <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names the registered ones and what to do.</exception>
    public static IDocumentInks Get(ReadOnlySpan<char> name) => Table.Get(name);

    /// <summary>The library's conversion <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IDocumentInks? Default(string name) => Table.Default(name);

    /// <summary>Who registered the conversion <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>What happens when the app's conversion <paramref name="name"/> fails, or whether it only runs beside the library's (see <see cref="SlotPolicy"/>).</summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Table.SetPolicy(name, policy, shadowRate);

    /// <summary>Each registered conversion as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    // An app's conversion over the library's: a failed row is converted again by the library's.
    private sealed class GuardedInks(Slot slot, IDocumentInks app, IDocumentInks library) : IDocumentInks
    {
        private delegate void Conversion<T>(IDocumentInks by, ReadOnlySpan<T> inks, Span<T> light);

        private static readonly Conversion<float> Floats = static (by, inks, light) => by.ToLight(inks, light);
        private static readonly Conversion<byte> Bytes = static (by, inks, light) => by.ToLight(inks, light);

        public string Name => app.Name;

        public string Summary => app.Summary;

        public void ToLight(ReadOnlySpan<float> inks, Span<float> light) => Call(inks, light, Floats, 1f / 255);

        public void ToLight(ReadOnlySpan<byte> inks, Span<byte> light) => Call(inks, light, Bytes, 1f);

        private void Call<T>(ReadOnlySpan<T> inks, Span<T> light, Conversion<T> convert, float tolerance) where T : struct, System.Numerics.INumber<T>
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                convert(library, inks, light);
                if (run is not null)
                {
                    run.Answered();
                    try
                    {
                        var other = new T[light.Length];
                        convert(app, inks, other);
                        run.Done(Comparisons.Difference(Numbers<T>(light), Numbers<T>(other), tolerance));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return;
            }

            try
            {
                convert(app, inks, light);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                convert(library, inks, light);
            }
        }

        private static float[] Numbers<T>(ReadOnlySpan<T> of) where T : struct, System.Numerics.INumber<T>
        {
            var numbers = new float[of.Length];
            for (int i = 0; i < numbers.Length; i++)
            {
                numbers[i] = float.CreateTruncating(of[i]);
            }

            return numbers;
        }
    }
}

/// <summary>"plain" (<see cref="DocumentInks.Plain"/>): (1 - ink)(1 - black); 8-bit inks in whole numbers, (255 - K) - X (255 - K) / 255 rounded, as Pillow and the library's JPEG codec do.</summary>
internal sealed class PlainInks : IDocumentInks
{
    public string Name => DocumentInks.Plain;

    public string Summary => "light = (1 - ink)(1 - black), each ink a pure screen colour, as image libraries turn CMYK pixels to RGB";

    public void ToLight(ReadOnlySpan<float> inks, Span<float> light)
    {
        int colours = LightBytes.Colours(4, inks.Length, light.Length);
        for (int i = 0; i < colours; i++)
        {
            var ink = inks.Slice(4 * i, 4);
            float left = 1f - ink[3];
            (light[3 * i], light[3 * i + 1], light[3 * i + 2]) = ((1f - ink[0]) * left, (1f - ink[1]) * left, (1f - ink[2]) * left);
        }
    }

    public void ToLight(ReadOnlySpan<byte> inks, Span<byte> light)
    {
        int colours = LightBytes.Colours(4, inks.Length, light.Length);
        for (int i = 0; i < colours; i++)
        {
            var ink = inks.Slice(4 * i, 4);
            int left = 255 - ink[3];
            light[3 * i] = (byte)(left - Share(ink[0], left));
            light[3 * i + 1] = (byte)(left - Share(ink[1], left));
            light[3 * i + 2] = (byte)(left - Share(ink[2], left));
        }

        // a b / 255, rounded.
        static int Share(int a, int b)
        {
            int t = a * b + 128;
            return ((t >> 8) + t) >> 8;
        }
    }
}

/// <summary>
/// "press" (<see cref="DocumentInks.Press"/>): what halftoned inks give (Neugebauer's equations with Yule and Nielsen's
/// spread of light in the paper): a dot of each ink covers a part of the paper that grows with the amount asked for (its
/// gain, one curve an ink and a channel), so a colour is the mean of the sixteen overprints of full inks, each by the part
/// it covers, taken on the square root of light. The overprints and gains are chosen to come close to what the usual
/// viewers show (within 5 of 255 on average over the whole range, single inks and greys within 2); an overprint no screen
/// can show (full cyan's red) lies below 0 and is cut off only at the end. Sums and products in one order: the same on
/// every processor.
/// </summary>
internal sealed class PressInks : IDocumentInks
{
    // The square root of the light of each overprint of full inks, bit 0 cyan, 1 magenta, 2 yellow, 3 black: red, green, blue.
    private static readonly Vector128<float>[] Overprints =
    [
        Light(1f, 1f, 1f), Light(-0.19f, 0.83f, 0.97f), Light(0.96f, 0.19f, 0.74f), Light(0.42f, 0.43f, 0.75f),
        Light(1f, 0.97f, 0.19f), Light(0.09f, 0.8f, 0.55f), Light(0.96f, 0.33f, 0.37f), Light(0.44f, 0.4f, 0.42f),
        Light(0.36f, 0.34f, 0.35f), Light(-0.19f, 0.18f, 0.37f), Light(0.3f, -0.15f, 0.11f), Light(0f, -0.19f, 0.2f),
        Light(0.32f, 0.32f, -0.07f), Light(-0.19f, 0.28f, -0.09f), Light(0.32f, -0.19f, -0.19f), Light(-0.03f, -0.17f, -0.12f),
    ];

    // Each ink's gain for red, green and blue: a part v covers v + v(1 - v)(g0 + g1 (1 - 2v) + g2 v(1 - v)).
    private static readonly Vector128<float>[] Gains =
    [
        Light(-0.52f, 0.23f, 0.65f), Light(0.09f, 0.02f, 0.65f), Light(-1f, 0.11f, -0.49f),
        Light(0.69f, -1.62f, 0.1f), Light(0.37f, 0.88f, 0.07f), Light(-1f, 3f, -0.3f),
        Light(0.48f, 0.71f, -1.32f), Light(-0.48f, 0.45f, 0.71f), Light(0.06f, -1.2f, 1.88f),
        Light(-0.85f, -0.98f, -0.95f), Light(0.52f, 0.59f, 0.56f), Light(1.2f, 1.49f, 1.3f),
    ];

    // The same for two colours at a time: of each two overprints that differ in cyan, the one without it and what it changes.
    private static readonly Vector256<float>[] OverprintPairs =
    [
        .. Enumerable.Range(0, 16).Select(k => k % 2 == 0 ? Overprints[k] : Overprints[k] - Overprints[k - 1]).Select(v => Vector256.Create(v, v)),
    ];

    // What each 8-bit amount of each ink covers: 256 an ink, made once when an image first asks.
    private static readonly Lazy<Vector128<float>[]> Bytes = new(static () =>
    {
        var table = new Vector128<float>[4 * 256];
        for (int i = 0; i < table.Length; i++)
        {
            table[i] = Covered(i >> 8, (i & 255) / 255f);
        }

        return table;
    });

    public string Name => DocumentInks.Press;

    public string Summary => "the inks as a printing press lays them on white paper, as the usual viewers show them (cyan a sky blue, black a very dark grey)";

    public void ToLight(ReadOnlySpan<float> inks, Span<float> light)
    {
        int colours = LightBytes.Colours(4, inks.Length, light.Length);
        for (int i = 0; i < colours; i++)
        {
            var ink = inks.Slice(4 * i, 4);
            var shown = Mixed(Covered(0, ink[0]), Covered(1, ink[1]), Covered(2, ink[2]), Covered(3, ink[3]));
            (light[3 * i], light[3 * i + 1], light[3 * i + 2]) = (shown[0], shown[1], shown[2]);
        }
    }

    public void ToLight(ReadOnlySpan<byte> inks, Span<byte> light)
    {
        int colours = LightBytes.Colours(4, inks.Length, light.Length);
        ReadOnlySpan<Vector128<float>> covered = Bytes.Value;
        int i = 0;
        if (Vector256.IsHardwareAccelerated)
        {
            // Two colours at a time, each worked out as one is; two like the two before them are those two's light.
            ReadOnlySpan<Vector256<float>> of = OverprintPairs;
            ulong last = 0, shown = ulong.MaxValue;              // no ink: white
            for (; i <= colours - 3; i += 2)                     // eight bytes are written for six
            {
                var ink = inks.Slice(4 * i, 8);
                ulong own = MemoryMarshal.Read<ulong>(ink);
                if (own != last)
                {
                    last = own;
                    var light2 = Mixed(of, Two(covered, ink[0], ink[4]), Two(covered[256..], ink[1], ink[5]), Two(covered[512..], ink[2], ink[6]), Two(covered[768..], ink[3], ink[7]));
                    var levels = Vector256.ConvertToInt32(Vector256.Round(light2 * 255f));
                    var both = (levels.GetLower() | (levels.GetUpper() << 8)).AsByte();
                    shown = Vector128.Shuffle(both, Vector128.Create((byte)0, 4, 8, 1, 5, 9, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15)).AsUInt64()[0];
                }

                MemoryMarshal.Write(light.Slice(3 * i, 8), in shown);
            }
        }

        uint before = 0;
        var level = Vector128.Create(255);
        for (; i < colours; i++)
        {
            var ink = inks.Slice(4 * i, 4);
            uint own = MemoryMarshal.Read<uint>(ink);
            if (own != before)
            {
                before = own;
                level = Vector128.ConvertToInt32(Vector128.Round(Mixed(covered[ink[0]], covered[256 + ink[1]], covered[512 + ink[2]], covered[768 + ink[3]]) * 255f));
            }

            (light[3 * i], light[3 * i + 1], light[3 * i + 2]) = ((byte)level[0], (byte)level[1], (byte)level[2]);
        }
    }

    private static Vector128<float> Light(float red, float green, float blue) => Vector128.Create(red, green, blue, 0f);

    // The part of the paper ink `ink` covers for each channel when `amount` of it is asked for.
    private static Vector128<float> Covered(int ink, float amount)
    {
        float v = float.IsFinite(amount) ? Math.Clamp(amount, 0f, 1f) : 0f, rest = v * (1f - v);
        var gain = Gains[3 * ink] + Gains[3 * ink + 1] * (1f - 2f * v) + Gains[3 * ink + 2] * rest;
        return Vector128.Min(Vector128.Max(Vector128.Create(v) + gain * rest, Vector128<float>.Zero), Vector128<float>.One);
    }

    // The mean of the sixteen overprints, each by the part it covers, as light from 0 to 1.
    private static Vector128<float> Mixed(Vector128<float> cyan, Vector128<float> magenta, Vector128<float> yellow, Vector128<float> black)
    {
        ReadOnlySpan<Vector128<float>> of = Overprints;
        var light = Between(Plate(of[..8], cyan, magenta, yellow), Plate(of[8..], cyan, magenta, yellow), black);
        light = Vector128.Min(Vector128.Max(light, Vector128<float>.Zero), Vector128<float>.One);
        return light * light;
    }

    private static Vector128<float> Plate(ReadOnlySpan<Vector128<float>> of, Vector128<float> cyan, Vector128<float> magenta, Vector128<float> yellow) =>
        Between(Between(Between(of[0], of[1], cyan), Between(of[2], of[3], cyan), magenta),
            Between(Between(of[4], of[5], cyan), Between(of[6], of[7], cyan), magenta), yellow);

    private static Vector128<float> Between(Vector128<float> without, Vector128<float> with, Vector128<float> part) => without + (with - without) * part;

    private static Vector256<float> Two(ReadOnlySpan<Vector128<float>> covered, byte first, byte second) => Vector256.Create(covered[first], covered[second]);

    // The same of two colours, step for step.
    private static Vector256<float> Mixed(ReadOnlySpan<Vector256<float>> of, Vector256<float> cyan, Vector256<float> magenta, Vector256<float> yellow, Vector256<float> black)
    {
        var light = Between(Plate(of[..8], cyan, magenta, yellow), Plate(of[8..], cyan, magenta, yellow), black);
        light = Vector256.Min(Vector256.Max(light, Vector256<float>.Zero), Vector256<float>.One);
        return light * light;
    }

    private static Vector256<float> Plate(ReadOnlySpan<Vector256<float>> of, Vector256<float> cyan, Vector256<float> magenta, Vector256<float> yellow) =>
        Between(Between(of[0] + of[1] * cyan, of[2] + of[3] * cyan, magenta), Between(of[4] + of[5] * cyan, of[6] + of[7] * cyan, magenta), yellow);

    private static Vector256<float> Between(Vector256<float> without, Vector256<float> with, Vector256<float> part) => without + (with - without) * part;
}
