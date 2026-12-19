// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// The legacy font settings of the commands that read fonts (<c>data synth</c>, <c>data fonts</c>): <c>--font-map FILE</c>
/// (again for more) reads a map the command hands to Idrak.Imaging's font reads (<see cref="Maps"/>: tried before the
/// library's), and <c>--font-maps KEY=VALUE,...</c> sets <see cref="FontMaps"/> and its <see cref="FontMapDrawing"/> for
/// the command, put back when it ends.
/// </summary>
internal sealed class FontMapSettings : IDisposable
{
    /// <summary>The options' help lines.</summary>
    public const string Help = """
              --font-map FILE     a font map (JSON), again for more: tried before the library's maps
              --font-maps SET     legacy font settings, KEY=VALUE,...: builtin (on: the library's maps), sidecars (on:
                                  FONT.map.json beside FONT.ttf), digits, marks (on: drawn into mapped fonts lacking them), letters (on: composed),
                                  blank-marks (on: a mark without ink is drawn), slant (0.15), wobble (0.012), seed (7),
                                  digit-pen, digit-height, digit-width, mark-size, mark-pen (font units; measured unless set),
                                  mark-share (0.3), mark-pen-share (0.6), pairs, style2, words (the chances a page
                                  joins letter pairs, writes their second style, writes whole-word ligatures; 0.5 each),
                                  alternates (the chance a page picks a hand's alternates per glyph; 1),
                                  short-marks (auto: lower marks on bases under the height they clear; a share of the
                                  tall letters' height; off)
        """;

    private static readonly string[] Keys =
        ["builtin", "sidecars", "digits", "marks", "letters", "blank-marks", "slant", "wobble", "seed", "digit-pen", "digit-height", "digit-width", "mark-size", "mark-pen", "mark-share", "mark-pen-share",
         "pairs", "style2", "words", "alternates", "short-marks"];

    private readonly bool _builtin = FontMaps.Builtin, _sidecars = FontMaps.Sidecars;
    private readonly FontMapDrawing _drawing = FontMaps.Drawing;

    private FontMapSettings(IReadOnlyList<FontMap> maps) => Maps = maps;

    /// <summary>The maps <c>--font-map</c> gave, in order: the command hands them to its font reads (FontFiles), tried before the library's.</summary>
    public IReadOnlyList<FontMap> Maps { get; }

    /// <summary>The value options this adds to a command.</summary>
    public static IReadOnlyCollection<string> Options => ["--font-map", "--font-maps"];

    // The tool's own imaging package's font formats (Idrak.Imaging.Plugins, which the tool references): WOFF. Made when
    // asked, so its settings (IDRAK_WOFF_MAX_BYTES) are read then, a bad value refused naming the variable.
    private static IFontFormat[] ToolFormats() => [new Idrak.Imaging.Plugins.Fonts.WoffFormat()];

    // The extensions the tool's imaging package's formats read (for help, which makes no format).
    private static readonly string[] ToolExtensions = [".woff"];

    /// <summary>
    /// The font formats the font commands read with, in the order a file is offered to them: the plug-ins' (<c>-P</c>),
    /// Idrak.Imaging's (FontFiles.Formats), then the tool's imaging package's (WOFF).
    /// </summary>
    public static IReadOnlyList<IFontFormat> Formats(CommandContext context) =>
        [.. context.Plugins.OfType<IFontFormat>(), .. Idrak.Imaging.FontFiles.Formats, .. ToolFormats()];

    /// <summary>What the font commands' help and messages name: the extensions of Idrak.Imaging's font formats and the tool's imaging package's.</summary>
    public static string FontFiles() =>
        string.Join(", ", Idrak.Imaging.FontFiles.Formats.SelectMany(f => f.Extensions).Concat(ToolExtensions).Select(e => e.ToLowerInvariant()).Distinct());

    /// <summary>Applies the command's font map options; dispose the result to put the settings back.</summary>
    /// <exception cref="UsageException">A map file that is not valid, or a setting that is not known or not valid.</exception>
    public static FontMapSettings Apply(CommandContext context)
    {
        var maps = new List<FontMap>();
        foreach (string file in context.Options("--font-map"))
        {
            try
            {
                maps.Add(FontMap.Read(file));
            }
            catch (Exception e) when (e is InvalidDataException or IOException or ArgumentException)
            {
                throw new UsageException($"--font-map {file}: {e.Message}");
            }
        }

        var settings = new FontMapSettings(maps);
        try
        {
            if (context.Option("--font-maps") is { } text)
            {
                settings.Set(text);
            }
        }
        catch (Exception e) when (e is InvalidDataException or IOException or ArgumentException or FormatException)
        {
            settings.Dispose();
            throw new UsageException(e.Message);
        }

        return settings;
    }

    private void Set(string text)
    {
        var drawing = FontMaps.Drawing;
        foreach (string part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int equals = part.IndexOf('=', StringComparison.Ordinal);
            string key = equals < 0 ? part : part[..equals].Trim(), value = equals < 0 ? "" : part[(equals + 1)..].Trim();
            if (Array.IndexOf(Keys, key) < 0)
            {
                throw new ArgumentException($"--font-maps has no setting '{key}' (valid: {string.Join(", ", Keys)}).");
            }

            bool Switch() => value switch
            {
                "on" or "1" or "true" or "yes" => true,
                "off" or "0" or "false" or "no" => false,
                _ => throw new ArgumentException($"--font-maps {key}={value}: on or off."),
            };
            double Number() => double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && double.IsFinite(v) && v >= 0
                ? v : throw new ArgumentException($"--font-maps {key}={value}: a number of at least 0.");
            switch (key)
            {
                case "builtin": FontMaps.Builtin = Switch(); break;
                case "sidecars": FontMaps.Sidecars = Switch(); break;
                case "digits": drawing = drawing with { Digits = Switch() }; break;
                case "marks": drawing = drawing with { Marks = Switch() }; break;
                case "letters": drawing = drawing with { Letters = Switch() }; break;
                case "blank-marks": drawing = drawing with { ReplaceBlankMarks = Switch() }; break;
                case "slant": drawing = drawing with { Slant = double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double s) && double.IsFinite(s) ? s : throw new ArgumentException($"--font-maps slant={value}: a number.") }; break;
                case "wobble": drawing = drawing with { Wobble = Number() }; break;
                case "seed": drawing = drawing with { Seed = int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int seed) ? seed : throw new ArgumentException($"--font-maps seed={value}: a whole number.") }; break;
                case "digit-pen": drawing = drawing with { DigitPen = Number() }; break;
                case "digit-height": drawing = drawing with { DigitHeight = Number() }; break;
                case "digit-width": drawing = drawing with { DigitWidth = Number() }; break;
                case "mark-size": drawing = drawing with { MarkSize = Number() }; break;
                case "mark-pen": drawing = drawing with { MarkPen = Number() }; break;
                case "mark-share": drawing = drawing with { MarkShare = Number() }; break;
                case "pairs": drawing = drawing with { Pairs = Number() is var chance && chance <= 1 ? chance : throw new ArgumentException($"--font-maps pairs={value}: a chance from 0 to 1.") }; break;
                case "style2": drawing = drawing with { SecondStyle = Number() is var second && second <= 1 ? second : throw new ArgumentException($"--font-maps style2={value}: a chance from 0 to 1.") }; break;
                case "words": drawing = drawing with { Words = Number() is var words && words <= 1 ? words : throw new ArgumentException($"--font-maps words={value}: a chance from 0 to 1.") }; break;
                case "alternates": drawing = drawing with { Alternates = value is "off" or "false" or "no" ? 0
                    : Number() is var alternates && alternates <= 1 ? alternates : throw new ArgumentException($"--font-maps alternates={value}: a chance from 0 to 1, or off.") }; break;
                case "short-marks": drawing = drawing with { ShortMarks = value is "auto" or "on" ? null : value is "off" or "false" or "no" ? 0
                    : Number() is var share && share <= 1 ? share : throw new ArgumentException($"--font-maps short-marks={value}: auto, off or a share from 0 to 1.") }; break;
                default: drawing = drawing with { MarkPenShare = Number() }; break;
            }
        }

        FontMaps.Drawing = drawing;
    }

    /// <summary>Puts the settings back.</summary>
    public void Dispose()
    {
        FontMaps.Builtin = _builtin;
        FontMaps.Sidecars = _sidecars;
        FontMaps.Drawing = _drawing;
    }
}
