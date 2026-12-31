// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;
using Idrak.Imaging;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// The characters commands are asked for (<c>data font-sheet</c>, <c>data font-from</c>, <c>data font-complete</c>):
/// --chars, a list as <see cref="CharacterList.Parse"/> reads it, --chars-file, sets of the user's own
/// (<see cref="CharacterSet.Read"/>), and --list, the registered sets.
/// </summary>
internal static class CharacterOptions
{
    /// <summary>The list --chars and --chars-file ask for.</summary>
    /// <exception cref="UsageException">Neither is given, or one names what is no set and no character, or a file that is not there or holds none.</exception>
    public static CharacterList Read(CommandContext context, int times = 1)
    {
        try
        {
            return CharacterList.Parse(string.Join(',', context.Options("--chars")), times, [.. context.Options("--chars-file")]);
        }
        catch (Exception e) when (e is ArgumentException or InvalidDataException or IOException or UnauthorizedAccessException or NotRegisteredException)
        {
            throw new UsageException(e.Message);
        }
    }

    /// <summary>--list: each registered set, its characters, the cells a sheet has for it and what it holds.</summary>
    public static void List(CommandContext context)
    {
        static string Number(int value) => value.ToString("N0", CultureInfo.InvariantCulture);
        static int Cells(CharacterSet set) => set.Items.Count(GlyphSheet.IsWritten);
        var sets = CharacterSets.Names.Select(n => CharacterSets.Get(n)).ToList();
        context.Table([Messages.T("Set"), Messages.T("Characters"), Messages.T("Cells"), Messages.T("Holds")],
            sets.Select(s => (IReadOnlyList<string>)[s.Name, Number(s.CodePoints.Count), Number(Cells(s)), s.Summary]));
        context.WriteJson(new JsonObject
        {
            ["sets"] = new JsonArray([.. sets.Select(s => (JsonNode)new JsonObject { ["name"] = s.Name, ["characters"] = s.CodePoints.Count, ["cells"] = Cells(s), ["summary"] = s.Summary })]),
        });
    }
}
