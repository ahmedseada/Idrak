// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Diagnostics.CodeAnalysis;

namespace Idrak.Data.Abstractions;

/// <summary>
/// Options by name, ignoring case: each name once, in the order first given and as first written, a later pair of a name
/// (in any case) over an earlier one taking the new value in its place (as a case-ignoring dictionary's indexer does).
/// Found by walking the names in order (a spec's handful). Immutable.
/// </summary>
internal sealed class CaselessOptions : IReadOnlyDictionary<string, string>
{
    private readonly string[] _names;
    private readonly string[] _values;

    public CaselessOptions(IEnumerable<KeyValuePair<string, string>> pairs)
    {
        var names = new List<string>();
        var values = new List<string>();
        foreach (var (name, value) in pairs)
        {
            ArgumentNullException.ThrowIfNull(name, nameof(pairs));
            int at = IndexOf(names, name);
            if (at >= 0)
            {
                values[at] = value;
            }
            else
            {
                names.Add(name);
                values.Add(value);
            }
        }

        (_names, _values) = ([.. names], [.. values]);
    }

    public int Count => _names.Length;

    public IEnumerable<string> Keys => ((IEnumerable<string>)_names).Select(n => n);

    public IEnumerable<string> Values => ((IEnumerable<string>)_values).Select(v => v);

    public string this[string key] => TryGetValue(key, out var value) ? value : throw new KeyNotFoundException($"The given key '{key}' was not present in the dictionary.");

    public bool ContainsKey(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        return IndexOf(_names, key) >= 0;
    }

    public bool TryGetValue(string key, [MaybeNullWhen(false)] out string value)
    {
        ArgumentNullException.ThrowIfNull(key);
        int at = IndexOf(_names, key);
        value = at >= 0 ? _values[at] : null;
        return at >= 0;
    }

    public IEnumerator<KeyValuePair<string, string>> GetEnumerator()
    {
        for (int i = 0; i < _names.Length; i++)
        {
            yield return new KeyValuePair<string, string>(_names[i], _values[i]);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    private static int IndexOf(IReadOnlyList<string> names, string name)
    {
        for (int i = 0; i < names.Count; i++)
        {
            if (string.Equals(names[i], name, StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }
}
