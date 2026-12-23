// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;

namespace Idrak.Maui;

/// <summary>
/// The file types a picker offers on each platform, as the dictionary MAUI's <see cref="FilePickerFileType"/> takes: a
/// few pairs walked in order (one a platform).
/// </summary>
internal sealed class PlatformFileTypes(params (DevicePlatform Platform, IEnumerable<string> Types)[] pairs) : IDictionary<DevicePlatform, IEnumerable<string>>
{
    private readonly List<KeyValuePair<DevicePlatform, IEnumerable<string>>> _pairs = [.. pairs.Select(p => KeyValuePair.Create(p.Platform, p.Types))];

    /// <summary>The audio files: the platforms' audio types, and on Windows <paramref name="extensions"/>.</summary>
    public static FilePickerFileType Audio(string[] extensions) => new(new PlatformFileTypes(
        (DevicePlatform.Android, ["audio/*"]), (DevicePlatform.iOS, ["public.audio"]), (DevicePlatform.MacCatalyst, ["public.audio"]), (DevicePlatform.WinUI, extensions)));

    public int Count => _pairs.Count;

    public bool IsReadOnly => false;

    public ICollection<DevicePlatform> Keys => [.. _pairs.Select(p => p.Key)];

    public ICollection<IEnumerable<string>> Values => [.. _pairs.Select(p => p.Value)];

    public IEnumerable<string> this[DevicePlatform key]
    {
        get => TryGetValue(key, out var value) ? value : throw new KeyNotFoundException($"The given key '{key}' was not present in the dictionary.");
        set
        {
            int at = IndexOf(key);
            if (at >= 0)
            {
                _pairs[at] = new(key, value);
            }
            else
            {
                _pairs.Add(new(key, value));
            }
        }
    }

    public void Add(DevicePlatform key, IEnumerable<string> value)
    {
        if (IndexOf(key) >= 0)
        {
            throw new ArgumentException($"An item with the same key has already been added. Key: {key}", nameof(key));
        }

        _pairs.Add(new(key, value));
    }

    public void Add(KeyValuePair<DevicePlatform, IEnumerable<string>> item) => Add(item.Key, item.Value);

    public bool ContainsKey(DevicePlatform key) => IndexOf(key) >= 0;

    public bool Contains(KeyValuePair<DevicePlatform, IEnumerable<string>> item) => IndexOf(item.Key) is int at && at >= 0 && Equals(_pairs[at].Value, item.Value);

    public bool TryGetValue(DevicePlatform key, [MaybeNullWhen(false)] out IEnumerable<string> value)
    {
        int at = IndexOf(key);
        value = at >= 0 ? _pairs[at].Value : null;
        return at >= 0;
    }

    public bool Remove(DevicePlatform key)
    {
        int at = IndexOf(key);
        if (at >= 0)
        {
            _pairs.RemoveAt(at);
        }

        return at >= 0;
    }

    public bool Remove(KeyValuePair<DevicePlatform, IEnumerable<string>> item) => Contains(item) && Remove(item.Key);

    public void Clear() => _pairs.Clear();

    public void CopyTo(KeyValuePair<DevicePlatform, IEnumerable<string>>[] array, int arrayIndex) => _pairs.CopyTo(array, arrayIndex);

    public IEnumerator<KeyValuePair<DevicePlatform, IEnumerable<string>>> GetEnumerator() => _pairs.GetEnumerator();

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();

    private int IndexOf(DevicePlatform key) => _pairs.FindIndex(p => p.Key.Equals(key));
}
