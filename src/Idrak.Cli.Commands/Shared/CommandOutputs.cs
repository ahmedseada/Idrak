// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Formats;
using Idrak.Imaging;

namespace Idrak.Cli.Shared;

/// <summary>What a command writes at a path.</summary>
internal enum OutputKind
{
    /// <summary>A file of that name.</summary>
    File,

    /// <summary>A folder with files in it.</summary>
    Folder,

    /// <summary>A file or a folder, which the command tells from the path or from what it is given.</summary>
    Either,
}

/// <summary>Something a command will write when its work is done (<see cref="Command.Outputs"/>): checked before the work begins.</summary>
/// <param name="Option">The option (or argument) that names it, for messages.</param>
/// <param name="Path">Where it goes.</param>
/// <param name="Kind">What is written there.</param>
/// <param name="Endings">The endings a file there may have, or null where any is taken (or the command checks them itself).</param>
internal sealed record CommandOutput(string Option, string Path, OutputKind Kind = OutputKind.File, IReadOnlyCollection<string>? Endings = null)
{
    /// <summary>Whether a file of a name can be written, where its last ending does not tell (rows.jsonl.gz); by <see cref="Endings"/> unless set.</summary>
    public Func<string, bool>? Takes { get; init; }

    /// <summary>The endings of packed files (<see cref="PackedFiles.EndingOf"/>) that are written packed here; a file named with another would not be what its name says, and is refused.</summary>
    public IReadOnlyCollection<string> Packed { get; init; } = [];

    /// <summary>A picture, by the registered encoders' endings.</summary>
    public static CommandOutput Picture(string option, string path) => new(option, path, OutputKind.File, ImageEncoders.Extensions);
}

/// <summary>
/// The check every command's outputs go through before it runs (<see cref="CommandLine"/>), so that work of minutes or days
/// never ends in a file that cannot be written: an ending nothing writes, a folder where a file should be (or the other way
/// round), a place that does not take a new file. Nothing is left behind by the check. The folders a file goes into are made
/// if they are missing, and taken away again at the end where nothing was written into them.
/// </summary>
internal sealed class CommandOutputs : IDisposable
{
    private readonly List<string> _made = [];

    /// <summary>Checks <paramref name="outputs"/> and makes the folders their files go into.</summary>
    /// <exception cref="UsageException">One of them cannot be written; the message names its option, its path and why.</exception>
    public static CommandOutputs Prepare(IEnumerable<CommandOutput> outputs)
    {
        var prepared = new CommandOutputs();
        var all = outputs.ToList();
        all.ForEach(Check);                                                    // all of them before any folder is made
        try
        {
            foreach (var output in all.Where(o => o.Kind == OutputKind.File))
            {
                prepared.Make(Path.GetDirectoryName(Path.GetFullPath(output.Path)));
            }

            return prepared;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            prepared.Dispose();
            throw new UsageException(e.Message);
        }
    }

    /// <summary>Checks that <paramref name="output"/> can be written.</summary>
    /// <exception cref="UsageException">It cannot; the message names its option, its path and why.</exception>
    public static void Check(CommandOutput output)
    {
        var (option, path, kind, endings) = output;
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new UsageException(Messages.T("{0} needs a path to write to.", option));
        }

        CheckPacking(output);
        if (kind == OutputKind.File && endings is not null && !(output.Takes?.Invoke(path) ?? endings.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase)))
        {
            throw new UsageException(Messages.T("{0} {1}: unknown output format; use {2}.", option, path, string.Join(", ", endings)));
        }

        try
        {
            string whole = Path.GetFullPath(path);
            if (kind == OutputKind.File && Directory.Exists(whole))
            {
                throw new UsageException(Messages.T("{0} {1}: that is a folder; give the name of the file to write.", option, path));
            }

            if (kind == OutputKind.Folder && File.Exists(whole))
            {
                throw new UsageException(Messages.T("{0} {1}: that is a file; give a folder.", option, path));
            }

            if (File.Exists(whole))
            {
                using var open = new FileStream(whole, FileMode.Open, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);   // may it be written over? Nothing is.
                return;
            }

            // The nearest folder that is there takes a new file, or nothing under it can be made either.
            string? folder = whole;
            while (folder is not null && !Directory.Exists(folder))
            {
                folder = File.Exists(folder) ? throw new IOException(Messages.T("{0} is a file, not a folder", folder)) : Path.GetDirectoryName(folder);
            }

            if (folder is null)
            {
                throw new IOException(Messages.T("{0} is not there", Path.GetPathRoot(whole)));
            }

            using var probe = new FileStream(Path.Combine(folder, $".idrak-{Guid.NewGuid():N}.tmp"), FileMode.CreateNew, FileAccess.Write, FileShare.None, 1, FileOptions.DeleteOnClose);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException or System.Security.SecurityException)
        {
            throw new UsageException(Messages.T("{0} {1}: it cannot be written ({2}).", option, path, e.Message));
        }
    }

    /// <summary>Refuses a file named with the ending of a packed one that it is not written as.</summary>
    public static void CheckPacking(CommandOutput output)
    {
        var (option, path, kind, _) = output;
        if (kind != OutputKind.Folder && PackedFiles.EndingOf(path) is { } packed && !output.Packed.Contains(packed) && !Directory.Exists(path))
        {
            throw new UsageException(output.Packed.Count == 0 ? Messages.T("{0} {1}: it is not written packed; give a name without {2}.", option, path, packed)
                : Messages.T("{0} {1}: it is not written as {2}; use {3}, or no packing.", option, path, packed, string.Join(", ", output.Packed)));
        }
    }

    // Makes a folder and those above it that are missing, each noted.
    private void Make(string? folder)
    {
        if (folder is null || Directory.Exists(folder))
        {
            return;
        }

        Make(Path.GetDirectoryName(folder));
        Directory.CreateDirectory(folder);
        _made.Add(folder);
    }

    /// <summary>Takes away the folders made that nothing was written into.</summary>
    public void Dispose()
    {
        for (int i = _made.Count - 1; i >= 0; i--)
        {
            try
            {
                if (Directory.Exists(_made[i]) && !Directory.EnumerateFileSystemEntries(_made[i]).Any())
                {
                    Directory.Delete(_made[i]);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // Something else holds it: an empty folder stays.
            }
        }

        _made.Clear();
    }
}
