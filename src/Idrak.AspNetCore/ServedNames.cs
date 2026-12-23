// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Idrak.AspNetCore;

/// <summary>
/// What the completions API serves by name (chat models, embedders, a model's text defaults): (name, value) pairs in the
/// order each name was first given, a name given again keeping its place with the new value; a few, walked in order
/// (ordinal). Filled while the API is configured, read by every request.
/// </summary>
internal sealed class ServedNames<T>
    where T : class
{
    private readonly List<(string Name, T Value)> _entries = [];
    private readonly List<string> _names = [];                                // the names, in order, beside the entries

    public int Count => _entries.Count;

    /// <summary>The names, in order.</summary>
    public IReadOnlyList<string> Keys => _names;

    /// <summary>The value served as <paramref name="name"/>; set: a new name goes last, a known one keeps its place.</summary>
    public T this[string name]
    {
        get => TryGetValue(name, out var value) ? value : throw new KeyNotFoundException($"The given key '{name}' was not present in the dictionary.");
        set
        {
            int at = IndexOf(name);
            if (at >= 0)
            {
                _entries[at] = (name, value);
            }
            else
            {
                _entries.Add((name, value));
                _names.Add(name);
            }
        }
    }

    public bool ContainsKey(string name) => IndexOf(name) >= 0;

    public bool TryGetValue(string name, [NotNullWhen(true)] out T? value)
    {
        int at = IndexOf(name);
        value = at >= 0 ? _entries[at].Value : null;
        return at >= 0;
    }

    private int IndexOf(string name)
    {
        for (int i = 0; i < _entries.Count; i++)
        {
            if (string.Equals(_entries[i].Name, name, StringComparison.Ordinal))
            {
                return i;
            }
        }

        return -1;
    }
}
