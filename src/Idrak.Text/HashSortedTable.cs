// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Text;

/// <summary>
/// Entries by key in slots, found through an index of the used slots sorted by the key's hash and searched by binary
/// search, the keys of one hash then compared in turn. The index is kept in blocks of at most <see cref="BlockSize"/>
/// slots, in order, so an entry added or removed shifts one block (a full block splits in two); entries added together
/// are sorted and merged in. A slot freed is used again. Not safe from several threads: its owner locks.
/// </summary>
internal sealed class HashSortedTable<TKey, TValue>(IEqualityComparer<TKey>? comparer = null)
    where TKey : notnull
{
    /// <summary>The most slots a block of the index holds.</summary>
    public const int BlockSize = 512;

    private readonly IEqualityComparer<TKey> _comparer = comparer ?? EqualityComparer<TKey>.Default;
    private TKey[] _keys = [];
    private TValue[] _values = [];
    private int[] _hashes = [];
    private int[] _nextFree = [];
    private int[][] _blocks = [];                                              // the index: used slots by hash, then as added
    private int[][] _blockHashes = [];                                         // each block's slots' hashes, beside them
    private int[] _sizes = [];                                                 // each block's count
    private int _blockCount, _count, _used, _free = -1;                        // _used: slots ever taken

    /// <summary>How many entries it holds.</summary>
    public int Count => _count;

    /// <summary>One past the highest slot (for arrays kept beside the slots).</summary>
    public int Capacity => _keys.Length;

    /// <summary>The key in <paramref name="slot"/>.</summary>
    public TKey KeyAt(int slot) => _keys[slot];

    /// <summary>The value in <paramref name="slot"/>.</summary>
    public ref TValue ValueAt(int slot) => ref _values[slot];

    /// <summary>The slots used, in the index's order.</summary>
    public IEnumerable<int> Slots
    {
        get
        {
            for (int b = 0; b < _blockCount; b++)
            {
                for (int i = 0; i < _sizes[b]; i++)
                {
                    yield return _blocks[b][i];
                }
            }
        }
    }

    /// <summary>The slot of <paramref name="key"/>, or -1.</summary>
    public int Find(TKey key)
    {
        int hash = _comparer.GetHashCode(key);
        var (b, i) = First(hash);
        for (; b < _blockCount; b++, i = 0)
        {
            var block = _blocks[b];
            var hashes = _blockHashes[b];
            for (; i < _sizes[b]; i++)
            {
                if (hashes[i] != hash)
                {
                    return -1;
                }

                if (_comparer.Equals(_keys[block[i]], key))
                {
                    return block[i];
                }
            }
        }

        return -1;
    }

    /// <summary>Adds <paramref name="key"/> (not held) with <paramref name="value"/>: its slot.</summary>
    public int Add(TKey key, TValue value)
    {
        int slot = Take(key, value, out int hash);
        if (_blockCount == 0)
        {
            Insert(0, [slot], [hash], 1);
        }
        else
        {
            var (b, i) = First(hash + 1L);
            if (b == _blockCount)
            {
                (b, i) = (_blockCount - 1, _sizes[_blockCount - 1]);           // past every hash: the last block's end
            }

            if (_sizes[b] == BlockSize)
            {
                Split(b);
                if (i > _sizes[b])
                {
                    (b, i) = (b + 1, i - _sizes[b]);
                }
            }

            var (block, hashes) = (_blocks[b], _blockHashes[b]);
            Array.Copy(block, i, block, i + 1, _sizes[b] - i);
            Array.Copy(hashes, i, hashes, i + 1, _sizes[b] - i);
            (block[i], hashes[i]) = (slot, hash);
            _sizes[b]++;
        }

        _count++;
        return slot;
    }

    /// <summary>Adds each of <paramref name="entries"/> (none held, no key twice): their slots sorted by hash and merged with the index, which is cut into blocks again.</summary>
    public void AddRange(IReadOnlyList<(TKey Key, TValue Value)> entries)
    {
        if (entries.Count == 0)
        {
            return;
        }

        var added = new int[entries.Count];
        for (int i = 0; i < added.Length; i++)
        {
            added[i] = Take(entries[i].Key, entries[i].Value, out _);
        }

        var hashes = _hashes;
        Array.Sort(added, (a, b) => hashes[a] != hashes[b] ? hashes[a].CompareTo(hashes[b]) : a.CompareTo(b));
        var merged = new int[_count + added.Length];
        int y = 0, w = 0;
        foreach (int slot in Slots)
        {
            while (y < added.Length && hashes[added[y]] < hashes[slot])
            {
                merged[w++] = added[y++];
            }

            merged[w++] = slot;
        }

        while (y < added.Length)
        {
            merged[w++] = added[y++];
        }

        _blockCount = 0;
        for (int at = 0; at < merged.Length; at += BlockSize / 2)
        {
            int n = Math.Min(BlockSize / 2, merged.Length - at);
            var (block, blockHashes) = (new int[BlockSize], new int[BlockSize]);
            for (int k = 0; k < n; k++)
            {
                (block[k], blockHashes[k]) = (merged[at + k], hashes[merged[at + k]]);
            }

            Insert(_blockCount, block, blockHashes, n);
        }

        _count = merged.Length;
    }

    /// <summary>Removes the entry in <paramref name="slot"/>; the slot is used again.</summary>
    public void Remove(int slot)
    {
        var (b, i) = First(_hashes[slot]);
        while (_blocks[b][i] != slot)
        {
            if (++i == _sizes[b])
            {
                (b, i) = (b + 1, 0);
            }
        }

        var (block, blockHashes) = (_blocks[b], _blockHashes[b]);
        Array.Copy(block, i + 1, block, i, _sizes[b] - i - 1);
        Array.Copy(blockHashes, i + 1, blockHashes, i, _sizes[b] - i - 1);
        if (--_sizes[b] == 0)
        {
            Array.Copy(_blocks, b + 1, _blocks, b, _blockCount - b - 1);
            Array.Copy(_blockHashes, b + 1, _blockHashes, b, _blockCount - b - 1);
            Array.Copy(_sizes, b + 1, _sizes, b, _blockCount - b - 1);
            _blockCount--;
        }

        _count--;
        _keys[slot] = default!;
        _values[slot] = default!;
        _nextFree[slot] = _free;
        _free = slot;
    }

    /// <summary>Removes every entry.</summary>
    public void Clear()
    {
        Array.Clear(_keys);
        Array.Clear(_values);
        (_blockCount, _count, _used, _free) = (0, 0, 0, -1);
    }

    // The first place in the index (block, offset) whose slot's hash is not below `hash`; (block count, 0) past them all.
    private (int Block, int Offset) First(long hash)
    {
        int lo = 0, hi = _blockCount;
        while (lo < hi)
        {
            int mid = (int)((uint)(lo + hi) >> 1);
            if (_blockHashes[mid][_sizes[mid] - 1] < hash)                     // the block's last hash below it: further on
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }

        if (lo == _blockCount)
        {
            return (lo, 0);
        }

        var block = _blockHashes[lo];
        int a = 0, z = _sizes[lo];
        while (a < z)
        {
            int mid = (int)((uint)(a + z) >> 1);
            if (block[mid] < hash)
            {
                a = mid + 1;
            }
            else
            {
                z = mid;
            }
        }

        return (lo, a);
    }

    // Block `b`'s second half made a block of its own, after it.
    private void Split(int b)
    {
        int half = _sizes[b] / 2;
        var (second, secondHashes) = (new int[BlockSize], new int[BlockSize]);
        Array.Copy(_blocks[b], half, second, 0, _sizes[b] - half);
        Array.Copy(_blockHashes[b], half, secondHashes, 0, _sizes[b] - half);
        Insert(b + 1, second, secondHashes, _sizes[b] - half);
        _sizes[b] = half;
    }

    // `block` holding `size` slots (their hashes in `hashes`), put in the directory at `at`.
    private void Insert(int at, int[] block, int[] hashes, int size)
    {
        if (_blockCount == _blocks.Length)
        {
            Array.Resize(ref _blocks, Math.Max(4, _blocks.Length * 2));
            Array.Resize(ref _blockHashes, _blocks.Length);
            Array.Resize(ref _sizes, _blocks.Length);
        }

        if (block.Length < BlockSize)
        {
            Array.Resize(ref block, BlockSize);
            Array.Resize(ref hashes, BlockSize);
        }

        Array.Copy(_blocks, at, _blocks, at + 1, _blockCount - at);
        Array.Copy(_blockHashes, at, _blockHashes, at + 1, _blockCount - at);
        Array.Copy(_sizes, at, _sizes, at + 1, _blockCount - at);
        (_blocks[at], _blockHashes[at], _sizes[at]) = (block, hashes, size);
        _blockCount++;
    }

    // A slot for a new entry: a freed one, else the next, the slots grown when full.
    private int Take(TKey key, TValue value, out int hash)
    {
        int slot;
        if (_free >= 0)
        {
            slot = _free;
            _free = _nextFree[slot];
        }
        else
        {
            if (_used == _keys.Length)
            {
                int size = Math.Max(16, _keys.Length * 2);
                Array.Resize(ref _keys, size);
                Array.Resize(ref _values, size);
                Array.Resize(ref _hashes, size);
                Array.Resize(ref _nextFree, size);
            }

            slot = _used++;
        }

        hash = _comparer.GetHashCode(key);
        (_keys[slot], _values[slot], _hashes[slot]) = (key, value, hash);
        return slot;
    }
}
