// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Security.Cryptography;
using System.Text;

namespace Idrak.Gpu.Hip;

/// <summary>
/// Answers worked out once and kept beside the assembled kernels (<see cref="HipKernelCache"/>'s folder), so that a later
/// start neither works them out nor writes a kernel's text again: whether a stored type's kernels fit the device, how its
/// values are decoded, which code object a kernel is, or that it does not fit (<see cref="GcnStoredKernels"/>). A file holds
/// those of one scope (<see cref="ScopeOf"/>: the library's build, the target, the device and its driver); another scope's
/// is another file. A line holds one: its key's hash, a hash of the line, and the answer. A line whose hash does not match
/// (cut short, or written by two processes at once) is left out: its answer is worked out again.
/// </summary>
internal sealed class HipKeptAnswers
{
    /// <summary>Bumped when a line, or what a key says, changes.</summary>
    private const int FormatVersion = 1;

    private const int KeyLength = 32, CheckLength = 8;

    private readonly Lock _gate = new();
    private Dictionary<string, string>? _answers;

    /// <summary>The answers of <paramref name="scope"/> in <paramref name="folder"/> (either null: none are kept or found).</summary>
    public HipKeptAnswers(string? folder, string architecture, string? scope) =>
        File = folder is null || scope is null ? null
            : Path.ChangeExtension(new HipKernelCache(folder).PathOf(HashOf(scope, KeyLength), architecture), ".keys");

    /// <summary>The file they are kept in (null: none kept).</summary>
    public string? File { get; }

    /// <summary>
    /// What the answers depend on beside their keys, or null where the library's build cannot be told: the builds of the two
    /// libraries that write the kernels (a rebuilt library may write another text for the same key), the target, the device and
    /// the runtime's and driver's versions.
    /// </summary>
    public static string? ScopeOf(string target, string device, string versions)
    {
        try
        {
            return $"{typeof(HipKeptAnswers).Module.ModuleVersionId:N}\n{typeof(BlockProgram).Module.ModuleVersionId:N}\n{target}\n{device}\n{versions}";
        }
        catch (Exception e) when (e is InvalidOperationException or NotSupportedException)
        {
            return null;                                                        // a library that does not name its build
        }
    }

    /// <summary>The answer kept under <paramref name="key"/>, or null.</summary>
    public string? Recall(string key)
    {
        if (File is null)
        {
            return null;
        }

        lock (_gate)
        {
            return Answers().GetValueOrDefault(HashOf(key, KeyLength));
        }
    }

    /// <summary>Keeps <paramref name="answer"/> (one line of text) under <paramref name="key"/>; a file that cannot be written is let be.</summary>
    /// <exception cref="ArgumentException">The answer is more than one line.</exception>
    public void Remember(string key, string answer)
    {
        if (answer.AsSpan().ContainsAny('\r', '\n'))
        {
            throw new ArgumentException("An answer is one line of text.", nameof(answer));
        }

        if (File is null)
        {
            return;
        }

        lock (_gate)
        {
            string name = HashOf(key, KeyLength);
            var answers = Answers();
            if (answers.TryGetValue(name, out string? kept) && kept == answer)
            {
                return;
            }

            answers[name] = answer;
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(File)!);

                // A line of its own whatever the file ends with: one cut short spoils itself alone.
                using var file = new FileStream(File, FileMode.Append, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete, bufferSize: 0);
                file.Write(Encoding.UTF8.GetBytes($"\n{name} {CheckOf(name, answer)} {answer}\n"));
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    // What the file holds, read once; the later of two lines of one key counts.
    private Dictionary<string, string> Answers()
    {
        if (_answers is { } read)
        {
            return read;
        }

        var answers = new Dictionary<string, string>(StringComparer.Ordinal);
        try
        {
            if (System.IO.File.Exists(File))
            {
                using var file = new FileStream(File, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var text = new StreamReader(file, Encoding.UTF8);
                while (text.ReadLine() is { } line)
                {
                    const int AnswerAt = KeyLength + 1 + CheckLength + 1;
                    if (line.Length > AnswerAt && line[KeyLength] == ' ' && line[AnswerAt - 1] == ' '
                        && line.AsSpan(KeyLength + 1, CheckLength).SequenceEqual(CheckOf(line[..KeyLength], line[AnswerAt..])))
                    {
                        answers[line[..KeyLength]] = line[AnswerAt..];
                    }
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }

        return _answers = answers;
    }

    private static string CheckOf(string name, string answer) => HashOf(name + answer, CheckLength);

    private static string HashOf(string text, int length) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes($"{FormatVersion}\n{text}")))[..length];
}
