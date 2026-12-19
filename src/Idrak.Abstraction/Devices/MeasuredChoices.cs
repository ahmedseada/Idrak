// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The choices a backend measured on its device at run time (which kernel variant of a product, how many splits of a
/// reduction, the workgroup width, which attention path), as one rank of a cluster hands them to another
/// (<see cref="Backend.ExportChoices"/>, <see cref="Backend.ImportChoices"/>). Some choices pick different algorithms whose
/// results differ in the last bits (an online against a two-pass softmax, a cooperative-matrix product's order), so ranks
/// that each measure their own can run different kernels; a cluster run gives every rank rank 0's
/// (<see cref="Cluster.ClusterOptions.ShareTuning"/>).
/// </summary>
/// <param name="Kind">The device kind they were measured on ("vulkan", "cuda", "hip").</param>
/// <param name="Identity">
/// What they apply to, as the backend names it: the device (its UUID), its driver and the version of its kernels. A
/// backend takes choices of its own identity only.
/// </param>
/// <param name="Device">The device's name, for messages.</param>
/// <param name="Entries">Each choice, a key and its value as the backend writes them (no tab or line break in either), in
/// the order the backend wrote them; a key appears once.</param>
public sealed record MeasuredChoices(string Kind, string Identity, string Device, IReadOnlyList<MeasuredChoice> Entries)
{
    private const string Magic = "idrak-measured-choices 1";

    /// <summary>How many choices there are.</summary>
    public int Count => Entries.Count;

    /// <summary>The value of the choice <paramref name="key"/> (the entries walked in order), or null when there is none.</summary>
    public string? ValueOf(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        foreach (var entry in Entries)
        {
            if (string.Equals(entry.Key, key, StringComparison.Ordinal))
            {
                return entry.Value;
            }
        }

        return null;
    }

    /// <summary>The choices as bytes to send to another rank (UTF-8 lines: a header, then a key and its value a line).</summary>
    /// <exception cref="ArgumentException">A field, key or value holds a tab or a line break.</exception>
    public byte[] ToBytes()
    {
        var text = new StringBuilder();
        text.Append(Magic).Append('\n');
        foreach (string field in (string[])[Kind, Identity, Device])
        {
            text.Append(Plain(field, "field")).Append('\n');
        }

        foreach (var (key, value) in Entries)
        {
            text.Append(Plain(key, "key")).Append('\t').Append(Plain(value, "value")).Append('\n');
        }

        return Encoding.UTF8.GetBytes(text.ToString());
    }

    /// <summary>The choices <see cref="ToBytes"/> wrote, in the order it wrote them.</summary>
    /// <exception cref="InvalidDataException">The bytes are not measured choices.</exception>
    public static MeasuredChoices FromBytes(ReadOnlySpan<byte> bytes)
    {
        string[] lines = Encoding.UTF8.GetString(bytes).Split('\n');
        if (lines.Length < 4 || lines[0] != Magic)
        {
            throw new InvalidDataException("not a rank's measured choices (no header)");
        }

        var entries = new MeasuredChoice[lines.Length - 4];
        int count = 0;
        for (int i = 4; i < lines.Length; i++)
        {
            if (lines[i].Length == 0)
            {
                continue;
            }

            int tab = lines[i].IndexOf('\t', StringComparison.Ordinal);
            if (tab <= 0)
            {
                throw new InvalidDataException($"line {i + 1} of a rank's measured choices has no key and value: {lines[i]}");
            }

            entries[count++] = new MeasuredChoice(lines[i][..tab], lines[i][(tab + 1)..]);
        }

        return new MeasuredChoices(lines[1], lines[2], lines[3], count == entries.Length ? entries : entries[..count]);
    }

    private static string Plain(string text, string what) =>
        text.AsSpan().IndexOfAny('\t', '\n', '\r') < 0 ? text : throw new ArgumentException($"A measured choice's {what} holds a tab or a line break: {text}");
}

/// <summary>One measured choice: its key and its value, as the backend writes them (no tab or line break in either).</summary>
/// <param name="Key">What the choice is for (an operation, its variant and its shape).</param>
/// <param name="Value">What was chosen.</param>
public readonly record struct MeasuredChoice(string Key, string Value);

/// <summary>
/// What a backend did with another rank's measured choices (<see cref="Backend.ImportChoices"/>,
/// <see cref="Backend.FollowChoices"/>).
/// </summary>
/// <param name="Taken">Whether it runs them now; false: it keeps its own (another device, driver or kind), and
/// <paramref name="Detail"/> says why.</param>
/// <param name="Choices">How many choices it took (those known when it took them; a live share adds rank 0's later
/// ones).</param>
/// <param name="Detail">What happened, or why not, for the run's report.</param>
public sealed record MeasuredChoicesResult(bool Taken, int Choices, string Detail);

