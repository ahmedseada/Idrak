// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Data.Abstractions;
using Idrak.Text.Abstractions;

namespace Idrak.Cli.Shared;

/// <summary>
/// The folders the data commands skip in code folders and archives: Idrak.Data's own (<see cref="ReadOptions.DefaultSkippedFolders"/>:
/// .git and the editors'), then the build output and dependency folders of the coding languages the tool hands over
/// (<see cref="CodingChoices.Languages"/>: their ignored and linked folders), merged in order (<see cref="CodingLanguages.Merge"/>).
/// </summary>
internal static class CodeFolders
{
    /// <summary>The folders skipped, in order.</summary>
    public static IReadOnlyList<string> Skipped { get; } = CodingLanguages.Merge(
        [ReadOptions.DefaultSkippedFolders, .. CodingChoices.Languages.Select(l => l.IgnoredDirectories), .. CodingChoices.Languages.Select(l => l.LinkedDirectories)],
        StringComparer.OrdinalIgnoreCase);

    /// <summary>The read options of a file or folder read by the data commands: the defaults, skipping <see cref="Skipped"/>.</summary>
    public static ReadOptions Read => new() { SkippedFolders = Skipped };
}
