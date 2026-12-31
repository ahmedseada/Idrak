// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// The font completion options commands share (<c>data font-complete</c>, <c>data synth</c>): the characters wanted, the
/// donor fonts and the completer's settings, over the variable's
/// (<see cref="FontCompletionOptions.SettingsVariable"/>).
/// </summary>
internal static class FontCompletionSettings
{
    /// <summary>
    /// The completion a command's options ask for before its work; null when <paramref name="charactersOption"/> is not given,
    /// or is <see cref="FontCompletionOptions.Off"/>.
    /// </summary>
    /// <exception cref="UsageException">A donor that is not read, or donors with no characters asked for.</exception>
    public static FontCompletionOptions? Of(CommandContext context, string charactersOption, string donorsOption, string settingsOption)
    {
        if (context.Option(charactersOption) is not { } characters || FontCompletionOptions.IsOff(characters))
        {
            return context.Option(donorsOption) is null ? null
                : throw new UsageException(Messages.T("{0} is for completing fonts: give {1} too.", donorsOption, charactersOption));
        }

        _ = CharacterList.Parse(characters);                                      // a wrong name is found before any work
        return new FontCompletionOptions(characters) { Donors = Donors(context.Options(donorsOption)), Settings = Settings(context.Options(settingsOption)) };
    }

    /// <summary>
    /// <paramref name="style"/> with what the command says of characters made as a page needs them: none
    /// (<paramref name="charactersOption"/> <see cref="FontCompletionOptions.Off"/>), or the settings given over the
    /// variable's; itself when neither is given.
    /// </summary>
    /// <exception cref="ArgumentException">A setting the completer does not take.</exception>
    public static PageStyle OnDemand(CommandContext context, PageStyle style, string charactersOption, string settingsOption)
    {
        if (FontCompletionOptions.IsOff(context.Option(charactersOption)))
        {
            return style with { FontCompletion = FontCompletionOptions.Off };
        }

        if (context.Options(settingsOption) is not { Count: > 0 } given)
        {
            return style;
        }

        var settings = Settings(given);
        _ = FontCompleters.Get(FontCompleters.Matched).Read(settings);           // a wrong setting is found before any work
        return style with { FontCompletion = string.Join(',', settings.Select(s => $"{s.Key}={s.Value}")) };
    }

    /// <summary>The faces of the donor files and folders, in the order given.</summary>
    /// <exception cref="UsageException">One is not there, or no font.</exception>
    public static IReadOnlyList<IFontFace> Donors(IReadOnlyList<string> paths)
    {
        var faces = new List<IFontFace>();
        foreach (string path in paths)
        {
            try
            {
                var read = Directory.Exists(path) ? FontFormats.ReadFolder(path) : File.Exists(path) ? FontFormats.Read(path) : throw new UsageException(Messages.T("The donor font {0} is not there.", path));
                faces.AddRange(read.Count > 0 ? read : throw new UsageException(Messages.T("No font was read from the donor {0}.", path)));
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException)
            {
                throw new UsageException($"{path}: {e.Message}");
            }
        }

        return faces;
    }

    /// <summary>The variable's settings with those given over them, key by key.</summary>
    public static IReadOnlyDictionary<string, string> Settings(IReadOnlyList<string> given)
    {
        var settings = new Dictionary<string, string>(FontCompletionOptions.FromEnvironment(), StringComparer.OrdinalIgnoreCase);
        foreach (string text in given)
        {
            foreach (var (key, value) in FontCompletionOptions.Parse(text))
            {
                settings[key] = value;
            }
        }

        return settings;
    }
}
