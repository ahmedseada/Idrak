// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Idrak.Abstraction.Testing;

// One option by key, for the suites that check an implementation refuses options by key (it takes its options when it is
// made): a read-only map of a single entry, no table behind it.
internal sealed class SingleOption(string key, string value) : IReadOnlyDictionary<string, string>
{
    public string this[string name] => name == key ? value : throw new KeyNotFoundException(name);

    public IEnumerable<string> Keys => [key];

    public IEnumerable<string> Values => [value];

    public int Count => 1;

    public bool ContainsKey(string name) => name == key;

    public bool TryGetValue(string name, [MaybeNullWhen(false)] out string found)
    {
        found = name == key ? value : null;
        return found is not null;
    }

    public IEnumerator<KeyValuePair<string, string>> GetEnumerator()
    {
        yield return new KeyValuePair<string, string>(key, value);
    }

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}
