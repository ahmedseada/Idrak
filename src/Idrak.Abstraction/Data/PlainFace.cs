// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Collections.Concurrent;

namespace Idrak.Abstraction.Data;

/// <summary>
/// A font with no glyph at all, only a weight and a lean: what a completer makes letters for when there is no font to match
/// (<see cref="FontCompleters.Plain"/>).
/// </summary>
internal sealed class PlainFace : IFontFace
{
    // What a font's name says of its weight at its end, a longer word before one it holds, and what may stand after it.
    private static readonly (string Word, int Weight)[] Weights =
    [
        ("extralight", 200), ("ultralight", 200), ("semilight", 350), ("semibold", 600), ("demibold", 600), ("extrabold", 800), ("ultrabold", 800), ("extrablack", 950), ("ultrablack", 950),
        ("hairline", 100), ("thin", 100), ("light", 300), ("medium", 500), ("demi", 600), ("bold", 700), ("heavy", 800), ("black", 900),
    ];

    private static readonly string[] Endings = ["italic", "oblique", "mt", "ps"];

    // One a weight and lean: what is completed is kept by the face it was made from.
    private static readonly ConcurrentDictionary<(int Weight, bool Leans), PlainFace> Known = new();

    private readonly byte[] _os2 = new byte[10];                               // an OS/2 table's first fields: the weight, and no limit on changing it

    private PlainFace(int weight, bool leans)
    {
        Leans = leans;
        Style = (weight >= 600, leans) switch { (true, true) => "Bold Italic", (true, false) => "Bold", (false, true) => "Italic", _ => "Regular" };
        BinaryPrimitives.WriteUInt16BigEndian(_os2.AsSpan(4), (ushort)weight);
        BinaryPrimitives.WriteUInt16BigEndian(_os2.AsSpan(6), 5);
    }

    /// <summary>The one of <paramref name="weight"/>, to the nearest 50 from 100 to 1000.</summary>
    public static PlainFace Of(int weight, bool leans) => Known.GetOrAdd((Math.Clamp((weight + 25) / 50 * 50, 100, 1000), leans), static k => new PlainFace(k.Weight, k.Leans));

    /// <summary>Whether its letters lean.</summary>
    public bool Leans { get; }

    public string Family => "Idrak Plain";

    public string Style { get; }

    public string Format => "made";

    public FontMetrics Metrics => new(1000, 900, -300, 0);

    public int GlyphCount => 1;

    public int Glyph(int codePoint) => 0;

    public IReadOnlyList<int>? Characters => [];

    public int Advance(int glyph) => 500;

    public GlyphOutline Outline(int glyph) => GlyphOutline.Empty;

    public ReadOnlyMemory<byte> Table(string tag) => tag == "OS/2" ? _os2 : default;

    /// <summary>How heavy a font is: <paramref name="stated"/> (0: not said), else what its name's end says; bold where the name says bold.</summary>
    internal static int WeightOf(string? name, int stated)
    {
        string bare = DocumentFont.Bare(name);
        Span<char> letters = stackalloc char[Math.Min(bare.Length, 256)];
        int n = 0;
        foreach (char c in bare.AsSpan(0, letters.Length))
        {
            if (char.IsLetterOrDigit(c))
            {
                letters[n++] = char.ToLowerInvariant(c);
            }
        }

        ReadOnlySpan<char> key = letters[..n];
        bool bold = key.Contains("bold", StringComparison.Ordinal) && !key.Contains("semibold", StringComparison.Ordinal) && !key.Contains("demibold", StringComparison.Ordinal);
        int weight = stated;
        if (weight <= 0)
        {
            for (int i = 0; i < Endings.Length; i++)
            {
                if (key.EndsWith(Endings[i], StringComparison.Ordinal))
                {
                    key = key[..^Endings[i].Length];
                    i = -1;                                                    // another may stand before it ("BoldItalicMT")
                }
            }

            weight = 400;
            foreach (var (word, its) in Weights)
            {
                if (key.Length > word.Length && key.EndsWith(word, StringComparison.Ordinal))
                {
                    weight = its;
                    break;
                }
            }
        }

        return bold && weight < 600 ? 700 : weight;
    }
}
