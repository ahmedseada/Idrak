// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// The library's "bpe" tokenizer trainer: byte-pair encoding learned as Hugging Face's <c>BpeTrainer</c> learns it
/// (tokenizers 0.23, <c>models/bpe/trainer.rs</c>), so the same files give the same vocabulary and the same merges in the
/// same order. Words are counted from the files' bytes in blocks on every processor (each line, with its line end, one
/// sequence, as <c>train_from_files</c> reads); the alphabet is the special tokens, then every character in code-point
/// order; then the most frequent pair (ties: the smaller pair of ids) is merged until the vocabulary is full or no pair
/// is frequent enough. Its bookkeeping is kept as the original's, including a pair queued twice being merged twice
/// (the later rank is the one written).
/// </summary>
internal sealed class BpeTrainer : ITokenizerTrainer
{
    private const string Gpt2Pattern = @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    private static readonly TokenizerRegex WordRule = new(Gpt2Pattern);
    private const char MetaspaceMark = '▁';
    private const int BlockBytes = 1 << 20;

    public string Name => TokenizerTrainers.Bpe;

    public IPretrainedTokenizer Train(IReadOnlyList<string> files, TokenizerTrainingOptions options, IProgress<TokenizerTrainingProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(files);
        ArgumentNullException.ThrowIfNull(options);
        options.Validate(Name);
        bool byteLevel = options.PreTokenizer.Equals(TokenizerTrainers.ByteLevel, StringComparison.OrdinalIgnoreCase);
        TrainingFiles.Check(files);

        var counts = CountWords(files, byteLevel, options, progress, cancellationToken);
        var (vocabulary, merges) = Merge(counts, byteLevel, options, progress, cancellationToken);
        return BpeTokenizer.FromParts(Describe(byteLevel, options, vocabulary), vocabulary, merges);
    }

    // The words of every file and how often each appears, keyed by the word as the merges see it (byte level: its UTF-8
    // bytes as the byte map's characters). Each worker counts the blocks it takes into one counter of its own for the whole
    // run, with its own copy of the word rule (TokenizerRegex.Local: a Regex keeps one matcher, and workers sharing one would
    // each make a new matcher per match); the counts are then added into the largest worker's.
    private static Dictionary<string, long> CountWords(IReadOnlyList<string> files, bool byteLevel, TokenizerTrainingOptions options,
        IProgress<TokenizerTrainingProgress>? progress, CancellationToken cancellationToken)
    {
        long total = files.Sum(f => new FileInfo(f).Length);
        long read = 0;
        int workers = options.Workers > 0 ? options.Workers : ComputeResources.MaxCpuThreads;
        var counted = new Dictionary<string, long>?[workers];
        using (var blocks = new BlockQueue(files, cancellationToken))
        {
            Parallel.For(0, workers, new ParallelOptions { MaxDegreeOfParallelism = workers, CancellationToken = cancellationToken }, worker =>
            {
                using var counter = new WordCounter(WordRule.Local, byteLevel, options.AddPrefixSpace,
                    options.LineEnds == "lf");
                while (blocks.Next(out var block))
                {
                    try
                    {
                        counter.Count(block.Bytes.AsSpan(0, block.Length));
                    }
                    finally
                    {
                        ArrayPool<byte>.Shared.Return(block.Bytes);
                    }

                    progress?.Report(new TokenizerTrainingProgress("words", Interlocked.Add(ref read, block.Length), total));
                }

                counted[worker] = counter.Words;
            });
        }

        var merged = AddUp(counted);
        if (!byteLevel)
        {
            return merged;
        }

        // Byte level: each distinct word's bytes become characters once (rule 75), not each occurrence.
        var mapped = new Dictionary<string, long>(merged.Count, StringComparer.Ordinal);
        foreach (var (word, count) in merged)
        {
            mapped[BpeTokenizer.ByteLevelText(word)] = count;
        }

        return mapped;
    }

    internal readonly record struct Block(byte[] Bytes, int Length);

    // The blocks of Blocks, taken one at a time by any worker (each keeps its own counts for the whole run, rule 79).
    internal sealed class BlockQueue(IReadOnlyList<string> files, CancellationToken cancellationToken) : IDisposable
    {
        private readonly IEnumerator<Block> _blocks = Blocks(files, cancellationToken).GetEnumerator();
        private readonly Lock _gate = new();
        private bool _done;

        public bool Next(out Block block)
        {
            lock (_gate)
            {
                if (!_done && _blocks.MoveNext())
                {
                    block = _blocks.Current;
                    return true;
                }

                _done = true;
            }

            block = default;
            return false;
        }

        public void Dispose()
        {
            lock (_gate)
            {
                _done = true;
                _blocks.Dispose();
            }
        }
    }

    // The workers' counts added up, into the largest's (no new dictionary; the words keep the strings their worker made).
    internal static Dictionary<string, long> AddUp(Dictionary<string, long>?[] counted)
    {
        Dictionary<string, long>? merged = null;
        foreach (var part in counted)
        {
            if (part is not null && (merged is null || part.Count > merged.Count))
            {
                merged = part;
            }
        }

        merged ??= new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (var part in counted)
        {
            if (part is null || ReferenceEquals(part, merged))
            {
                continue;
            }

            foreach (var (word, count) in part)
            {
                System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(merged, word, out _) += count;
            }
        }

        return merged;
    }

    // The files' bytes in blocks that end on a line end (a line is never cut), rented from the shared pool; the reader
    // of a block returns it.
    internal static IEnumerable<Block> Blocks(IReadOnlyList<string> files, CancellationToken cancellationToken)
    {
        foreach (string file in files)
        {
            using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.SequentialScan);
            byte[] carry = [];
            int carried = 0;
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                byte[] buffer = ArrayPool<byte>.Shared.Rent(Math.Max(BlockBytes, carried * 2));
                carry.AsSpan(0, carried).CopyTo(buffer);
                int filled = carried;
                int n;
                while (filled < buffer.Length && (n = stream.Read(buffer, filled, buffer.Length - filled)) > 0)
                {
                    filled += n;
                }

                bool end = filled < buffer.Length;
                int cut = end ? filled : buffer.AsSpan(0, filled).LastIndexOf((byte)'\n') + 1;
                if (cut == 0)
                {
                    // One line longer than the block: keep it and read on with a larger block.
                    carry = buffer.AsSpan(0, filled).ToArray();
                    carried = filled;
                    ArrayPool<byte>.Shared.Return(buffer);
                    continue;
                }

                carried = filled - cut;
                if (carry.Length < carried)
                {
                    carry = new byte[Math.Max(carried, BlockBytes)];
                }

                buffer.AsSpan(cut, carried).CopyTo(carry);
                if (cut > 0)
                {
                    yield return new Block(buffer, cut);
                }
                else
                {
                    ArrayPool<byte>.Shared.Return(buffer);
                }

                if (end)
                {
                    break;
                }
            }
        }
    }

    // Counts one worker's words: a block's bytes become characters once, each line (with its line end) is cut into words
    // by the pre-tokenizer's rule, and each word is counted by its span (no string unless the word is new to this worker).
    private sealed class WordCounter(Regex wordRule, bool byteLevel, bool prefixSpace, bool crlfAsLf) : IDisposable
    {
        private char[] _chars = [];
        private char[] _line = [];

        public Dictionary<string, long> Words { get; } = new(StringComparer.Ordinal);

        public void Count(ReadOnlySpan<byte> bytes)
        {
            int length = Encoding.UTF8.GetMaxCharCount(bytes.Length);
            if (_chars.Length < length)
            {
                if (_chars.Length > 0)
                {
                    ArrayPool<char>.Shared.Return(_chars);
                }

                _chars = ArrayPool<char>.Shared.Rent(length);
            }

            int count = Encoding.UTF8.GetChars(bytes, _chars);
            Span<char> text = _chars.AsSpan(0, count);
            var words = Words.GetAlternateLookup<ReadOnlySpan<char>>();
            while (!text.IsEmpty)
            {
                int end = text.IndexOf('\n');
                Span<char> line = end < 0 ? text : text[..(end + 1)];
                text = end < 0 ? [] : text[(end + 1)..];
                if (crlfAsLf && line.Length >= 2 && line[^2] == '\r' && line[^1] == '\n')
                {
                    line[^2] = '\n';                                            // "\r\n" read as "\n", in the block's own characters
                    line = line[..^1];
                }

                if (byteLevel)
                {
                    if (prefixSpace && line[0] != ' ')
                    {
                        line = Prefixed(line, ' ');
                    }

                    foreach (var match in wordRule.EnumerateMatches(line))
                    {
                        Add(words, line.Slice(match.Index, match.Length));
                    }
                }
                else
                {
                    CountMetaspace(words, line);
                }
            }
        }

        // Metaspace with prepend "always" and split: spaces become ▁, a ▁ goes before the line unless it starts with one,
        // and each ▁ starts a word (merged with what follows it).
        private void CountMetaspace(Dictionary<string, long>.AlternateLookup<ReadOnlySpan<char>> words, ReadOnlySpan<char> line)
        {
            var marked = line[0] == ' ' || line[0] == MetaspaceMark ? Copy(line, 0) : Prefixed(line, MetaspaceMark);
            System.MemoryExtensions.Replace(marked, ' ', MetaspaceMark);
            int start = 0;
            for (int i = 1; i <= marked.Length; i++)
            {
                if (i == marked.Length || marked[i] == MetaspaceMark)
                {
                    Add(words, marked[start..i]);
                    start = i;
                }
            }
        }

        private Span<char> Prefixed(ReadOnlySpan<char> line, char first)
        {
            var copy = Copy(line, 1);
            copy[0] = first;
            return copy;
        }

        private Span<char> Copy(ReadOnlySpan<char> line, int offset)
        {
            if (_line.Length < line.Length + offset)
            {
                if (_line.Length > 0)
                {
                    ArrayPool<char>.Shared.Return(_line);
                }

                _line = ArrayPool<char>.Shared.Rent(line.Length + offset);
            }

            line.CopyTo(_line.AsSpan(offset));
            return _line.AsSpan(0, line.Length + offset);
        }

        private static void Add(Dictionary<string, long>.AlternateLookup<ReadOnlySpan<char>> words, ReadOnlySpan<char> word)
        {
            if (words.TryGetValue(word, out long seen))
            {
                words[word] = seen + 1;
            }
            else
            {
                words[word] = 1;
            }
        }

        public void Dispose()
        {
            if (_chars.Length > 0)
            {
                ArrayPool<char>.Shared.Return(_chars);
            }

            if (_line.Length > 0)
            {
                ArrayPool<char>.Shared.Return(_line);
            }

            (_chars, _line) = ([], []);
        }
    }

    // One queued merge: a pair (left id << 32 | right id), the words it was seen in when queued.
    private sealed class Candidate(long pair, HashSet<int> words)
    {
        public long Pair { get; } = pair;

        public HashSet<int> Words { get; } = words;
    }

    // The queue's order: the larger count first, then the smaller pair (as the original's Ord on Merge).
    private sealed class Order : IComparer<(ulong Count, long Pair)>
    {
        public static readonly Order Instance = new();

        public int Compare((ulong Count, long Pair) x, (ulong Count, long Pair) y)
            => x.Count != y.Count ? y.Count.CompareTo(x.Count) : x.Pair.CompareTo(y.Pair);
    }

    // The merges and the vocabulary they make, as Hugging Face's BpeTrainer (do_train) makes them from the words and their
    // counts (taken in the dictionary's order). With a continuing-subword prefix (WordPiece's "##"), a character after a
    // word's first is its prefixed token, and a merge drops the right part's prefix; the prefixed characters take their
    // ids after the alphabet in code-point order (Hugging Face numbers them in hash order, which changes from run to run).
    internal static (Dictionary<string, int> Vocabulary, (string Left, string Right)[] Merges) Merge(Dictionary<string, long> wordCounts, bool byteLevel,
        TokenizerTrainingOptions options, IProgress<TokenizerTrainingProgress>? progress, CancellationToken cancellationToken, string? prefix = null)
    {
        var table = Symbols(wordCounts, byteLevel, options, prefix);
        var (ids, tokens, words, lengths, counts) = (table.Ids, table.Tokens, table.Words, table.Lengths, table.Counts);
        void AddToken(string token) => table.Add(token);

        // Pair counts over every word, and the words each pair is in.
        var pairCounts = new Dictionary<long, long>();
        var where = new Dictionary<long, HashSet<int>>();
        for (int i = 0; i < words.Length; i++)
        {
            var s = words[i];
            for (int k = 0; k + 1 < lengths[i]; k++)
            {
                long pair = Pack(s[k], s[k + 1]);
                System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(pairCounts, pair, out _) += counts[i];
                if (!where.TryGetValue(pair, out var set))
                {
                    where[pair] = set = [];
                }

                set.Add(i);
            }
        }

        var queue = new PriorityQueue<Candidate, (ulong Count, long Pair)>(pairCounts.Count, Order.Instance);
        void Queue()
        {
            foreach (var (pair, set) in where)
            {
                long count = pairCounts[pair];
                if (count > 0)
                {
                    queue.Enqueue(new Candidate(pair, set), ((ulong)count, pair));
                }
            }

            where.Clear();
        }

        Queue();
        var merges = new List<(long Pair, int Merged)>();
        var changes = new List<(long Pair, int Change)>();
        while (ids.Count < options.VocabularySize)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!queue.TryDequeue(out var top, out var priority))
            {
                break;
            }

            ulong current = unchecked((ulong)pairCounts[top.Pair]);
            if (priority.Count != current)
            {
                queue.Enqueue(top, (current, top.Pair));
                continue;
            }

            if (current < 1 || (ulong)options.MinFrequency > current)
            {
                break;
            }

            int left = (int)(top.Pair >> 32), right = (int)(uint)top.Pair;
            string rightPart = tokens[right];
            if (prefix is not null && rightPart.StartsWith(prefix, StringComparison.Ordinal))
            {
                rightPart = rightPart[prefix.Length..];
            }

            string merged = tokens[left] + rightPart;
            if (!ids.TryGetValue(merged, out int mergedId))
            {
                mergedId = tokens.Count;
                AddToken(merged);
            }

            merges.Add((top.Pair, mergedId));
            foreach (int i in top.Words)
            {
                changes.Clear();
                lengths[i] = MergeWord(words[i], lengths[i], left, right, mergedId, changes);
                foreach (var (pair, change) in changes)
                {
                    System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(pairCounts, pair, out _) += change * counts[i];
                    if (change > 0)
                    {
                        if (!where.TryGetValue(pair, out var set))
                        {
                            where[pair] = set = [];
                        }

                        set.Add(i);
                    }
                }
            }

            Queue();
            progress?.Report(new TokenizerTrainingProgress("merges", ids.Count, options.VocabularySize));
        }

        // A pair merged twice keeps its later rank (the original keeps merges in a map, the last write winning): the
        // merges sorted by (pair, rank), each pair's last kept, then taken in rank order.
        var byPair = new (long Pair, int Rank)[merges.Count];
        for (int r = 0; r < merges.Count; r++)
        {
            byPair[r] = (merges[r].Pair, r);
        }

        Array.Sort(byPair, static (a, b) => a.Pair != b.Pair ? a.Pair.CompareTo(b.Pair) : a.Rank.CompareTo(b.Rank));
        var last = new bool[merges.Count];
        int kept = 0;
        for (int i = 0; i < byPair.Length; i++)
        {
            if (i + 1 == byPair.Length || byPair[i + 1].Pair != byPair[i].Pair)
            {
                last[byPair[i].Rank] = true;
                kept++;
            }
        }

        var ordered = new (string, string)[kept];
        int at = 0;
        for (int r = 0; r < merges.Count; r++)
        {
            if (last[r])
            {
                long pair = merges[r].Pair;
                ordered[at++] = (tokens[(int)(pair >> 32)], tokens[(int)(uint)pair]);
            }
        }

        return (ids, ordered);
    }

    // The symbols merging starts from: the special tokens, the alphabet (each character's count over the words, the rarest
    // dropped past LimitAlphabet, the rest in code-point order), the prefixed characters, and every word as symbol ids.
    internal static SymbolTable Symbols(Dictionary<string, long> wordCounts, bool byteLevel, TokenizerTrainingOptions options, string? prefix)
    {
        var table = new SymbolTable(Math.Min(options.VocabularySize, 1 << 20), wordCounts.Count);
        var ids = table.Ids;
        void AddToken(string token) => table.Add(token);

        foreach (string special in options.SpecialTokens)
        {
            AddToken(special);
        }

        // The alphabet: each character's count over the words (the byte map's 256 count as always seen), the rarest
        // dropped past the limit, the rest in code-point order.
        var alphabet = new Dictionary<int, ulong>();
        foreach (var (word, count) in wordCounts)
        {
            foreach (var rune in word.EnumerateRunes())
            {
                System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(alphabet, rune.Value, out _) += (ulong)count;
            }
        }

        if (byteLevel)
        {
            foreach (char c in BpeTokenizer.ByteLevelAlphabet)
            {
                alphabet[c] = ulong.MaxValue;
            }
        }

        var kept = alphabet.ToList();
        int remove = options.LimitAlphabet is int limit ? Math.Max(0, alphabet.Count - limit) : 0;
        if (remove > 0)
        {
            kept.Sort((a, b) => a.Value != b.Value ? a.Value.CompareTo(b.Value) : a.Key.CompareTo(b.Key));
            kept.RemoveRange(0, remove);
        }

        kept.Sort((a, b) => a.Key.CompareTo(b.Key));
        foreach (var (code, _) in kept)
        {
            AddToken(char.ConvertFromUtf32(code));
        }

        // Every word as symbol ids (characters outside the alphabet are left out, as the original does).
        var (words, lengths, counts) = (table.Words, table.Lengths, table.Counts);
        int w = 0;
        var symbols = new List<int>();
        var lookup = ids.GetAlternateLookup<ReadOnlySpan<char>>();
        int prefixLength = prefix?.Length ?? 0;
        Span<char> runeText = new char[prefixLength + 2];
        prefix.AsSpan().CopyTo(runeText);
        if (prefix is not null)
        {
            var continuing = new ulong[(0x10FFFF >> 6) + 1];                   // a flag for each code point, walked in order
            foreach (var (word, _) in wordCounts)
            {
                bool first = true;
                foreach (var rune in word.EnumerateRunes())
                {
                    int n = rune.EncodeToUtf16(runeText[prefixLength..]);
                    if (!first && lookup.ContainsKey(runeText.Slice(prefixLength, n)))
                    {
                        continuing[rune.Value >> 6] |= 1UL << rune.Value;
                    }

                    first = false;
                }
            }

            for (int word = 0; word < continuing.Length; word++)
            {
                for (ulong bits = continuing[word]; bits != 0; bits &= bits - 1)
                {
                    AddToken(prefix + char.ConvertFromUtf32(word << 6 | BitOperations.TrailingZeroCount(bits)));
                }
            }
        }

        foreach (var (word, count) in wordCounts)
        {
            symbols.Clear();
            bool first = true;
            foreach (var rune in word.EnumerateRunes())
            {
                int n = rune.EncodeToUtf16(runeText[prefixLength..]);
                if (lookup.TryGetValue(runeText.Slice(prefixLength, n), out int id))
                {
                    if (prefix is not null && !first)
                    {
                        id = lookup[runeText[..(prefixLength + n)]];
                    }

                    symbols.Add(id);
                }

                first = false;
            }

            words[w] = [.. symbols];
            lengths[w] = symbols.Count;
            counts[w] = count;
            w++;
        }

        return table;
    }

    // The tokens by id and the words as symbols, for the merge loops.
    internal sealed class SymbolTable(int capacity, int words)
    {
        public Dictionary<string, int> Ids { get; } = new(capacity, StringComparer.Ordinal);

        public List<string> Tokens { get; } = new(capacity);

        public int[][] Words { get; } = new int[words][];

        public int[] Lengths { get; } = new int[words];

        public long[] Counts { get; } = new long[words];

        public void Add(string token)
        {
            if (Ids.TryAdd(token, Tokens.Count))
            {
                Tokens.Add(token);
            }
        }
    }

    internal static long Pack(int left, int right) => ((long)left << 32) | (uint)right;

    // Merges every (left, right) of a word in place, left to right, recording the pairs that went (-1) and came (+1);
    // returns the new length.
    internal static int MergeWord(int[] symbols, int length, int left, int right, int merged, List<(long Pair, int Change)> changes)
    {
        int write = 0, read = 0;
        while (read < length)
        {
            if (symbols[read] == left && read + 1 < length && symbols[read + 1] == right)
            {
                if (write > 0)
                {
                    changes.Add((Pack(symbols[write - 1], left), -1));
                    changes.Add((Pack(symbols[write - 1], merged), 1));
                }

                symbols[write] = merged;
                if (read + 2 < length)
                {
                    changes.Add((Pack(right, symbols[read + 2]), -1));
                    changes.Add((Pack(merged, symbols[read + 2]), 1));
                }

                write++;
                read += 2;
            }
            else
            {
                symbols[write++] = symbols[read++];
            }
        }

        return write;
    }

    // The tokenizer.json around the vocabulary and merges: the added (special) tokens, the pre-tokenizer and decoder of
    // the rule the words were cut by, and a BPE model as Hugging Face writes one.
    private static JsonObject Describe(bool byteLevel, TokenizerTrainingOptions options, Dictionary<string, int> vocabulary)
    {
        var added = new JsonArray();
        foreach (string special in options.SpecialTokens.Distinct(StringComparer.Ordinal))
        {
            added.Add((JsonNode)new JsonObject
            {
                ["id"] = vocabulary[special],
                ["content"] = special,
                ["single_word"] = false,
                ["lstrip"] = false,
                ["rstrip"] = false,
                ["normalized"] = false,
                ["special"] = true,
            });
        }

        JsonObject Rule() => byteLevel
            ? new JsonObject { ["type"] = "ByteLevel", ["add_prefix_space"] = options.AddPrefixSpace, ["trim_offsets"] = true, ["use_regex"] = true }
            : new JsonObject { ["type"] = "Metaspace", ["replacement"] = MetaspaceMark.ToString(), ["prepend_scheme"] = "always", ["split"] = true };

        return new JsonObject
        {
            ["version"] = "1.0",
            ["truncation"] = null,
            ["padding"] = null,
            ["added_tokens"] = added,
            ["normalizer"] = null,
            ["pre_tokenizer"] = Rule(),
            ["post_processor"] = null,
            ["decoder"] = Rule(),
            ["model"] = new JsonObject
            {
                ["type"] = "BPE",
                ["dropout"] = null,
                ["unk_token"] = null,
                ["continuing_subword_prefix"] = null,
                ["end_of_word_suffix"] = null,
                ["fuse_unk"] = false,
                ["byte_fallback"] = false,
                ["ignore_merges"] = false,
            },
        };
    }
}
