// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using System.Text;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Text;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// SentencePiece's built-in normalization rules ("nfkc", "nmt_nfkc"), built as sentencepiece 0.2.2's <c>builder.cc</c>
/// builds them (<c>BuildNFKCMap</c>, <c>MergeNmtMap</c>, <c>RemoveRedundantMap</c>), with the library's Unicode
/// normalization (<see cref="UnicodeNormalization"/>) where sentencepiece calls ICU's, then compiled into a precompiled
/// charsmap (<see cref="PrecompiledCharsMap.Build"/>). sentencepiece ships the maps its ICU made; these are the same maps
/// for the Unicode version of the library's tables, so they differ only at code points sentencepiece's version lacks.
/// Each rule is built once a process and kept (a few hundred thousand keys: every Hangul syllable spelled with jamo of
/// each width, for instance).
/// </summary>
internal static class SentencePieceRules
{
    private const int LastCodePoint = 0x10FFFF;

    // The built-in rules' maps, each built once a process (the NMT rule's from the NFKC rule's).
    private static readonly Lazy<List<(string Key, string Value)>> NfkcMap = new(BuildNfkc);
    private static readonly Lazy<List<(string Key, string Value)>> NmtMap = new(() => MergeNmt(NfkcMap.Value));

    // The charsmaps made so far, by rule and removal (a few a process), walked under the lock.
    private static readonly List<(string Key, Lazy<byte[]> Charsmap)> Charsmaps = [];
    private static readonly Lock CharsmapsGate = new();

    /// <summary>
    /// The rule's map (a key's code points → what they become; an empty value removes them), sorted by key (ordinal), as
    /// sentencepiece's builder makes it for <paramref name="name"/> (<see cref="TokenizerTrainers.Nfkc"/> or
    /// <see cref="TokenizerTrainers.NmtNfkc"/>).
    /// </summary>
    public static IReadOnlyList<(string Key, string Value)> Map(string name) => name switch
    {
        TokenizerTrainers.Nfkc => NfkcMap.Value,
        TokenizerTrainers.NmtNfkc => NmtMap.Value,
        _ => throw NoRule(name),
    };

    /// <summary>The rule's map built anew (<see cref="Map"/> keeps the one built first).</summary>
    public static List<(string Key, string Value)> BuildMap(string name) => name switch
    {
        TokenizerTrainers.Nfkc => BuildNfkc(),
        TokenizerTrainers.NmtNfkc => MergeNmt(BuildNfkc()),
        _ => throw NoRule(name),
    };

    private static ArgumentException NoRule(string name) =>
        new($"No built-in normalization rule '{name}' (rules: {TokenizerTrainers.Nfkc}, {TokenizerTrainers.NmtNfkc}).", nameof(name));

    /// <summary>
    /// The precompiled charsmap of the rule <paramref name="name"/> with the Arabic <paramref name="removal"/> folded in:
    /// the marks removed, a key that holds one dropped, and the marks removed from what the rule writes. Empty for the
    /// identity rule without removals.
    /// </summary>
    public static byte[] Charsmap(string name, ArabicMarks removal)
    {
        if (name == TokenizerTrainers.Identity)
        {
            return removal.Any ? PrecompiledCharsMap.Build([.. removal.CodePoints.Select(c => (char.ConvertFromUtf32(c), ""))]) : [];
        }

        string made = $"{name}/{removal.Key}";
        Lazy<byte[]>? charsmap = null;
        lock (CharsmapsGate)
        {
            foreach (var (key, kept) in Charsmaps)
            {
                if (key == made)
                {
                    charsmap = kept;
                    break;
                }
            }

            if (charsmap is null)
            {
                charsmap = new Lazy<byte[]>(() => Build(name, removal));
                Charsmaps.Add((made, charsmap));
            }
        }

        return charsmap.Value;
    }

    // The charsmap of the rule `name` with `removal` folded in (Charsmap keeps the one built first).
    private static byte[] Build(string name, ArabicMarks removal)
    {
        var rules = new List<(string Key, string Value)>();
        foreach (var (key, value) in Map(name))
        {
            if (removal.Any && key.AsSpan().ContainsAny(removal.Characters))
            {
                continue;
            }

            string replaced = removal.Any ? removal.Remove(value) : value;
            if (replaced != key)
            {
                rules.Add((key, replaced));
            }
        }

        foreach (int c in removal.CodePoints)
        {
            rules.Add((char.ConvertFromUtf32(c), ""));
        }

        rules.Sort((a, b) => string.CompareOrdinal(a.Key, b.Key));      // the same bytes from every run
        return PrecompiledCharsMap.Build(rules);
    }

    // builder.cc's BuildMapInternal with NFKC and NFKD: every code point's NFKC where it changes; then every sequence that
    // NFKD-decomposes to the same characters as some code point's NFKD, spelled with any character whose NFKD is each of
    // them, mapped to that NFKD's NFKC where it changes; then RemoveRedundantMap.
    private static List<(string Key, string Value)> BuildNfkc()
    {
        // Every code point on its own, in blocks of code points spread over the cores, each block's findings kept apart and
        // joined in code point order.
        const int Blocks = 256;
        var byBlock = new (List<(string Key, string Value)> Map, List<long> Others, List<string> Decomposed)[Blocks];
        HostParallel.For(Blocks, 1, (first, last) =>
        {
            Span<char> one = stackalloc char[2];
            for (int block = first; block < last; block++)
            {
                var (blockMap, blockOthers, blockDecomposed) = byBlock[block] = ([], [], []);
                int from = Math.Max(1, (int)((long)(LastCodePoint + 1) * block / Blocks)), to = (int)((long)(LastCodePoint + 1) * (block + 1) / Blocks);
                for (int cp = from; cp < to; cp++)
                {
                    if (!IsUnicodeChar(cp))
                    {
                        continue;
                    }

                    var text = one[..new Rune(cp).EncodeToUtf16(one)];
                    if (!UnicodeNormalization.IsNormalized(text, NormalizationForm.FormKC))
                    {
                        string nfkc = UnicodeNormalization.Normalize(text.ToString(), NormalizationForm.FormKC);
                        if (!nfkc.AsSpan().SequenceEqual(text))
                        {
                            blockMap.Add((text.ToString(), nfkc));
                        }
                    }

                    if (!UnicodeNormalization.IsNormalized(text, NormalizationForm.FormKD))
                    {
                        string nfkd = UnicodeNormalization.Normalize(text.ToString(), NormalizationForm.FormKD);
                        if (CodePoints(nfkd) == 1)
                        {
                            int target = char.ConvertToUtf32(nfkd, 0);
                            if (target != cp)
                            {
                                blockOthers.Add((long)target << 32 | (uint)cp);
                            }
                        }
                        else
                        {
                            blockDecomposed.Add(nfkd);
                        }
                    }
                }
            }
        });

        var map = new List<(string Key, string Value)>();                  // as written (LastOf keeps a key's last value)
        var others = new List<long>();                                      // a character << 32 | another whose NFKD it is
        var decomposed = new List<string>();                                // NFKDs of two or more code points, repeats too
        foreach (var (blockMap, blockOthers, blockDecomposed) in byBlock)
        {
            map.AddRange(blockMap);
            others.AddRange(blockOthers);
            decomposed.AddRange(blockDecomposed);
        }

        // Each character with the others whose NFKD it is, those in code point order: the pairs sorted, then grouped.
        others.Sort();
        var targets = new List<(int Target, int Start, int Count)>();
        var members = new int[others.Count];
        for (int i = 0; i < others.Count; i++)
        {
            int target = (int)(others[i] >> 32);
            members[i] = (int)(uint)others[i];
            if (targets.Count == 0 || targets[^1].Target != target)
            {
                targets.Add((target, i, 0));
            }

            targets[^1] = targets[^1] with { Count = targets[^1].Count + 1 };
        }

        decomposed.Sort(StringComparer.Ordinal);
        var key = new StringBuilder();
        for (int d = 0; d < decomposed.Count; d++)
        {
            string nfkd = decomposed[d];
            if (d > 0 && nfkd == decomposed[d - 1])
            {
                continue;                                                    // the same NFKD of another code point
            }

            string nfkc = UnicodeNormalization.Normalize(nfkd, NormalizationForm.FormKC);
            if (nfkc == nfkd)
            {
                continue;                                                    // its code point's own entry covers it
            }

            // Every spelling: each character of the NFKD, or any character whose NFKD it is (an odometer over them).
            var choices = new List<int[]>();
            for (int i = 0; i < nfkd.Length; i += char.IsSurrogatePair(nfkd, i) ? 2 : 1)
            {
                int c = char.ConvertToUtf32(nfkd, i);
                int found = Others(targets, c);
                choices.Add(found >= 0 ? [c, .. members.AsSpan(targets[found].Start, targets[found].Count)] : [c]);
            }

            var at = new int[choices.Count];
            while (true)
            {
                key.Clear();
                for (int i = 0; i < at.Length; i++)
                {
                    AppendCodePoint(key, choices[i][at[i]]);
                }

                string spelled = key.ToString();
                if (spelled != nfkc)
                {
                    map.Add((spelled, nfkc));
                }

                int digit = at.Length - 1;
                while (digit >= 0 && ++at[digit] == choices[digit].Length)
                {
                    at[digit--] = 0;
                }

                if (digit < 0)
                {
                    break;
                }
            }
        }

        return RemoveRedundant(LastOf(map));
    }

    // Where `target` is among the characters others decompose to, or -1.
    private static int Others(List<(int Target, int Start, int Count)> targets, int target)
    {
        var span = CollectionsMarshal.AsSpan(targets);
        int lo = 0, hi = span.Length - 1;
        while (lo <= hi)
        {
            int mid = (int)((uint)(lo + hi) >> 1);
            int at = span[mid].Target;
            if (at == target)
            {
                return mid;
            }

            if (at < target)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid - 1;
            }
        }

        return -1;
    }

    // The entries by key (ordinal), a key written again keeping its last value, as a map's set keeps it.
    private static List<(string Key, string Value)> LastOf(List<(string Key, string Value)> entries)
    {
        // Sorted by the keys' first four UTF-16 units packed as a number (a key never holds U+0000, so a shorter key packs
        // below a longer one it begins), then each run of the same four by the whole keys (ordinal).
        var packed = new ulong[entries.Count];
        var order = new int[entries.Count];
        for (int i = 0; i < order.Length; i++)
        {
            string key = entries[i].Key;
            ulong p = 0;
            for (int k = 0; k < 4; k++)
            {
                p = p << 16 | (k < key.Length ? key[k] : 0u);
            }

            (packed[i], order[i]) = (p, i);
        }

        Array.Sort(packed, order);
        for (int i = 0; i < packed.Length;)
        {
            int start = i;
            for (i++; i < packed.Length && packed[i] == packed[start]; i++)
            {
            }

            if (i - start > 1)
            {
                Array.Sort(order, start, i - start, Comparer<int>.Create((a, b) => string.CompareOrdinal(entries[a].Key, entries[b].Key)));
            }
        }

        var kept = new List<(string Key, string Value)>(entries.Count);
        for (int i = 0; i < order.Length;)
        {
            int last = order[i];
            string key = entries[last].Key;
            for (i++; i < order.Length && string.Equals(entries[order[i]].Key, key, StringComparison.Ordinal); i++)
            {
                last = Math.Max(last, order[i]);                               // the key's last write
            }

            kept.Add(entries[last]);
        }

        return kept;
    }

    // builder.cc's MergeNmtMap: other whitespace characters become a space, ASCII control characters go, and the
    // full-width tilde stays (Japanese uses it apart from the tilde); then RemoveRedundantMap.
    private static List<(string Key, string Value)> MergeNmt(IReadOnlyList<(string Key, string Value)> nfkc)
    {
        var map = new List<(string Key, string Value)>(nfkc);
        foreach (int c in (int[])[0x0009, 0x000A, 0x000C, 0x000D, 0x1680, 0x200B, 0x200E, 0x200F, 0x2028, 0x2029, 0x2581, 0xFEFF, 0xFFFD, 0x200C])
        {
            map.Add((char.ConvertFromUtf32(c), " "));
        }

        foreach (int c in (int[])[.. Enumerable.Range(0x01, 8), 0x0B, .. Enumerable.Range(0x0E, 0x20 - 0x0E), 0x7F, 0x8F, 0x9F])
        {
            map.Add((char.ConvertFromUtf32(c), ""));
        }

        var merged = LastOf(map);
        merged.RemoveAll(p => p.Key == "～");
        return RemoveRedundant(merged);
    }

    // builder.cc's RemoveRedundantMap: the one-character keys stay; a longer key stays only when the shorter keys kept so
    // far do not already normalize it to its value.
    // The map is sorted by key; so is what it returns. The keys are taken by their count of code points, the fewest first:
    // a key is normalized by the shorter keys kept only, so the keys of one count do not see one another.
    private static List<(string Key, string Value)> RemoveRedundant(List<(string Key, string Value)> map)
    {
        // The keys by their count of code points, each count's in key order (counted, then placed).
        var lengths = new int[map.Count];
        int longest = 0;
        for (int i = 0; i < map.Count; i++)
        {
            lengths[i] = CodePoints(map[i].Key);
            longest = Math.Max(longest, lengths[i]);
        }

        var starts = new int[longest + 2];
        foreach (int length in lengths)
        {
            starts[length + 1]++;
        }

        for (int l = 1; l < starts.Length; l++)
        {
            starts[l] += starts[l - 1];
        }

        var order = new int[map.Count];
        for (int i = 0; i < map.Count; i++)
        {
            order[starts[lengths[i]]++] = i;
        }

        var kept = new List<(string Key, string Value)>();
        var added = new List<(string Key, string Value)>();
        var output = new StringBuilder();
        var byFirst = new int[0x10001];                                    // where the kept keys of each first UTF-16 unit start
        for (int i = 0; i < order.Length;)
        {
            int length = lengths[order[i]];
            added.Clear();
            if (length > 1)
            {
                First(kept, byFirst);
            }

            for (; i < order.Length && lengths[order[i]] == length; i++)
            {
                var (k, v) = map[order[i]];
                if (length == 1)
                {
                    added.Add((k, v));
                    continue;
                }

                Normalize(kept, byFirst, k, length - 1, output);
                if (!output.Equals(v.AsSpan()))
                {
                    added.Add((k, v));
                }
            }

            kept = Merged(kept, added);
        }

        return kept;
    }

    // For each UTF-16 unit c, where the keys starting with c start in `keys` (sorted, ordinal): byFirst[c] to byFirst[c + 1].
    private static void First(List<(string Key, string Value)> keys, int[] byFirst)
    {
        Array.Clear(byFirst);
        foreach (var (key, _) in keys)
        {
            byFirst[key[0] + 1]++;
        }

        for (int c = 1; c < byFirst.Length; c++)
        {
            byFirst[c] += byFirst[c - 1];
        }
    }

    // Two lists sorted by key (ordinal), with no key in both, as one.
    private static List<(string Key, string Value)> Merged(List<(string Key, string Value)> a, List<(string Key, string Value)> b)
    {
        if (b.Count == 0)
        {
            return a;
        }

        var merged = new List<(string Key, string Value)>(a.Count + b.Count);
        int i = 0, j = 0;
        while (i < a.Count || j < b.Count)
        {
            merged.Add(j == b.Count || (i < a.Count && string.CompareOrdinal(a[i].Key, b[j].Key) < 0) ? a[i++] : b[j++]);
        }

        return merged;
    }

    // Within keys[lo..hi) (sorted, ordinal; every one starting with a shorter part of `prefix`), the range of those that
    // start with `prefix`: from the first not below it, to the first past it that does not start with it.
    private static (int Lo, int Hi) Sharing(ReadOnlySpan<(string Key, string Value)> keys, int lo, int hi, ReadOnlySpan<char> prefix)
    {
        int a = lo, b = hi;
        while (a < b)
        {
            int mid = (int)((uint)(a + b) >> 1);
            if (keys[mid].Key.AsSpan().SequenceCompareTo(prefix) < 0)
            {
                a = mid + 1;
            }
            else
            {
                b = mid;
            }
        }

        int first = a;
        b = hi;
        while (a < b)
        {
            int mid = (int)((uint)(a + b) >> 1);
            if (keys[mid].Key.AsSpan().StartsWith(prefix))
            {
                a = mid + 1;
            }
            else
            {
                b = mid;
            }
        }

        return (first, a);
    }

    // builder.cc's Normalize: the longest key of at most maxLength code points at each place, else one code point as it is.
    // The keys sharing each longer prefix lie within those sharing the shorter: once none does, no longer key can match.
    private static void Normalize(List<(string Key, string Value)> map, int[] byFirst, string text, int maxLength, StringBuilder output)
    {
        output.Clear();
        var keys = CollectionsMarshal.AsSpan(map);
        int i = 0;
        while (i < text.Length)
        {
            int end = i, found = -1, lo = byFirst[text[i]], hi = byFirst[text[i] + 1];
            string? value = null;
            for (int n = 0; n < maxLength && end < text.Length; n++)
            {
                end += char.IsSurrogatePair(text, end) ? 2 : 1;
                var prefix = text.AsSpan(i, end - i);
                (lo, hi) = Sharing(keys, lo, hi, prefix);
                if (lo == hi)
                {
                    break;
                }

                if (keys[lo].Key.AsSpan().SequenceEqual(prefix))
                {
                    (found, value) = (end, keys[lo].Value);                    // the prefix itself sorts first among them
                }
            }

            if (found < 0)
            {
                int width = char.IsSurrogatePair(text, i) ? 2 : 1;
                output.Append(text, i, width);
                i += width;
            }
            else
            {
                output.Append(value);
                i = found;
            }
        }
    }

    // ICU's U_IS_UNICODE_CHAR: not a surrogate, not a noncharacter.
    private static bool IsUnicodeChar(int c) =>
        c < 0xD800 || (c > 0xDFFF && c <= LastCodePoint && (c & 0xFFFE) != 0xFFFE && !(c >= 0xFDD0 && c <= 0xFDEF));

    private static int CodePoints(string text)
    {
        int count = text.Length;
        foreach (char c in text)
        {
            count -= char.IsLowSurrogate(c) ? 1 : 0;
        }

        return count;
    }

    private static void AppendCodePoint(StringBuilder builder, int c)
    {
        if (c < 0x10000)
        {
            builder.Append((char)c);
        }
        else
        {
            builder.Append(char.ConvertFromUtf32(c));
        }
    }
}
