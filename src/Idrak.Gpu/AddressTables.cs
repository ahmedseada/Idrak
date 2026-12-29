// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace Idrak.Gpu;

/// <summary>
/// Tables of device addresses in device memory: what a kernel over many storages (a mixture's experts) reads to find them,
/// where they are more than a launch's parameters hold. A table is kept by what it holds: the same storages at the same
/// addresses take the same table, and storages that moved take another, so a table found is always right. At most
/// <see cref="MostTables"/> are kept, the longest unused leaving first; a table a recorded graph reads stays while any
/// recorded graph of the device exists, as the addresses in it do.
/// </summary>
internal sealed class AddressTables(Backend backend)
{
    /// <summary>The most tables kept on a device: a few KB each (tests lower it).</summary>
    internal static int MostTables { get; set; } = 1024;

    private sealed class Table(Storage storage)
    {
        public readonly Storage Storage = storage;
        public long LastUse;
        public bool Recorded;
    }

    private readonly Lock _gate = new();
    private readonly Dictionary<ulong[], Table> _tables = new(Contents.Instance);
    private long _uses;

    /// <summary>The tables kept now (tests and diagnostics).</summary>
    internal int Count
    {
        get
        {
            lock (_gate)
            {
                return _tables.Count;
            }
        }
    }

    /// <summary>
    /// The storage holding <paramref name="addresses"/> (each as its low word, then its high one), with a reference the caller
    /// releases once its work is queued. <paramref name="recording"/>: a graph is being recorded on the device by this thread;
    /// <paramref name="graphs"/>: whether any recorded one exists.
    /// </summary>
    public Storage Take(ReadOnlySpan<ulong> addresses, bool recording, bool graphs)
    {
        lock (_gate)
        {
            if (Find(addresses, recording) is { } known)
            {
                return known;
            }
        }

        // Made and filled without the lock: both wait for the device's queue, which a thread that records holds while it asks here.
        Storage made;
        using (backend.LongLivedAllocations())
        {
            made = backend.Allocate(2 * addresses.Length, zeroed: false);
            backend.Upload(MemoryMarshal.Cast<ulong, float>(addresses), made);
        }

        List<Storage>? dropped = null;
        Storage taken;
        lock (_gate)
        {
            if (Find(addresses, recording) is { } other)
            {
                (taken, dropped) = (other, [made]);                         // another thread's came first
            }
            else
            {
                if (_tables.Count >= Math.Max(1, MostTables))
                {
                    dropped = Drop(recording || graphs);
                }

                _tables.Add(addresses.ToArray(), new Table(made));
                taken = Find(addresses, recording)!;
            }
        }

        foreach (var storage in dropped ?? [])
        {
            storage.Release();
        }

        return taken;
    }

    // The table holding these addresses, used now and given a reference; null when there is none. Under the lock.
    private Storage? Find(ReadOnlySpan<ulong> addresses, bool recording)
    {
        if (!_tables.GetAlternateLookup<ReadOnlySpan<ulong>>().TryGetValue(addresses, out var table))
        {
            return null;
        }

        (table.LastUse, table.Recorded) = (++_uses, table.Recorded || recording);
        table.Storage.AddRef();
        return table.Storage;
    }

    // Takes out the longest unused quarter of the tables that may leave. Under the lock.
    private List<Storage> Drop(bool graphs)
    {
        var leaving = _tables.Where(t => !graphs || !t.Value.Recorded).OrderBy(t => t.Value.LastUse).Take(Math.Max(1, _tables.Count / 4)).ToList();
        foreach (var (addresses, _) in leaving)
        {
            _tables.Remove(addresses);
        }

        return [.. leaving.Select(t => t.Value.Storage)];
    }

    private sealed class Contents : IEqualityComparer<ulong[]>, IAlternateEqualityComparer<ReadOnlySpan<ulong>, ulong[]>
    {
        public static readonly Contents Instance = new();

        public bool Equals(ulong[]? x, ulong[]? y) => x.AsSpan().SequenceEqual(y);

        public int GetHashCode([DisallowNull] ulong[] obj) => GetHashCode(obj.AsSpan());

        public bool Equals(ReadOnlySpan<ulong> alternate, ulong[] other) => alternate.SequenceEqual(other);

        public int GetHashCode(ReadOnlySpan<ulong> alternate)
        {
            var hash = new HashCode();
            hash.AddBytes(MemoryMarshal.AsBytes(alternate));
            return hash.ToHashCode();
        }

        public ulong[] Create(ReadOnlySpan<ulong> alternate) => alternate.ToArray();
    }
}
