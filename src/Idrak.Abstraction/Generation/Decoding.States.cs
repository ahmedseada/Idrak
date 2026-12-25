// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

// The per-sequence state of recurrent layers (SequenceStateSpec): held by owner as the caches are, started by its kind,
// gathered with the rows, moved with its layer, and rewound by snapshots (a state, unlike a cache, cannot be cut back by
// moving the position).
public sealed partial class DecodingContext
{
    // Each stateful layer's state, at the slot the layer took on its first step.
    private readonly OwnerTable<SequenceState> _states = new();

    // The snapshots taken (Snapshot): each context length's copy of every state, oldest first.
    private readonly List<StateSnapshot> _snapshots = [];

    private sealed record StateSnapshot(int Length, object[] Owners, SequenceState[] States);

    /// <summary>
    /// The state of <paramref name="owner"/> (a stateful layer, <see cref="IStatefulModule"/>) for this context's
    /// sequences, made on first use: a tensor [<see cref="Batch"/>, ..shape] for each of <paramref name="specs"/>, on
    /// <see cref="Device"/>, set as each spec's kind starts (<see cref="SequenceStateKinds"/>; <paramref name="provided"/>:
    /// what plug-ins provide, for their own kinds). The context owns it; it follows <see cref="Reset"/>,
    /// <see cref="Truncate"/> (through <see cref="Snapshot"/>), <see cref="ReorderRows"/>, <see cref="MoveState"/> and
    /// <see cref="Dispose"/>, and counts in <see cref="StateBytes"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The specs differ from those the owner's state was made for, two share a name, a shape is not positive, or a kind is not registered.</exception>
    /// <exception cref="NotSupportedException">A spec asks for an element type other than float32 (not kept yet).</exception>
    public SequenceState StateFor(object owner, IReadOnlyList<SequenceStateSpec> specs, IEnumerable<object>? provided = null)
    {
        ArgumentNullException.ThrowIfNull(owner);
        ArgumentNullException.ThrowIfNull(specs);
        if (_pagePool is not null)
        {
            _pagePool.Stateful = true;                                     // its contexts open only where a page kept the state
        }

        if (_states.TryGetValue(owner, out var state))
        {
            if (!SameSpecs(state.Specs, specs))
            {
                throw new ArgumentException("A layer's state is asked for with other specs than it was made with.", nameof(specs));
            }

            return state;
        }

        state = SequenceState.Create(specs, Batch, Device, provided);
        // A context opened at shared pages starts its state from the one kept with them (the snapshot at its start).
        if (_snapshots.Find(s => s.Length == Length) is { } start && Array.IndexOf(start.Owners, owner) is >= 0 and var at && SameSpecs(start.States[at].Specs, specs))
        {
            state.CopyFrom(start.States[at]);
        }

        _states.Add(owner, state);
        return state;
    }

    /// <summary>The state of <paramref name="owner"/> in this context or a counterpart on another device, or null before its first step.</summary>
    public SequenceState? FindState(object owner)
    {
        ArgumentNullException.ThrowIfNull(owner);
        if (_states.TryGetValue(owner, out var state))
        {
            return state;
        }

        if (_mirrors is { } mirrors)
        {
            foreach (var (_, mirror) in mirrors)
            {
                if (mirror._states.TryGetValue(owner, out state))
                {
                    return state;
                }
            }
        }

        return null;
    }

    /// <summary>Memory used by the layers' states made so far and the snapshots kept of them (<see cref="Snapshot"/>), in bytes.</summary>
    public long StateBytes
    {
        get
        {
            long bytes = 0;
            for (int i = 0; i < _states.Count; i++)
            {
                bytes += _states.ValueAt(i).Bytes;
            }

            foreach (var snapshot in _snapshots)
            {
                foreach (var s in snapshot.States)
                {
                    bytes += s.Bytes;
                }
            }

            return bytes;
        }
    }

    // Copies of every layer's state at `length` (now, or a snapshot's), for shared pages to keep (KeyValuePages.Publish);
    // null where there is none there, or no layer keeps state.
    internal (object[] Owners, SequenceState[] States)? StatesAt(int length)
    {
        if (_states.Count == 0)
        {
            return null;
        }

        using (Device.Backend.LongLivedAllocations())
        {
            if (length == Length && !InStep)
            {
                var owners = new object[_states.Count];
                var copies = new SequenceState[_states.Count];
                for (int i = 0; i < owners.Length; i++)
                {
                    owners[i] = _states.OwnerAt(i);
                    copies[i] = _states.ValueAt(i).CopyTo(Device);
                }

                return (owners, copies);
            }

            return _snapshots.Find(s => s.Length == length) is { } snapshot && snapshot.Owners.Length == _states.Count
                ? ([.. snapshot.Owners], [.. snapshot.States.Select(s => s.CopyTo(Device))])
                : null;
        }
    }

    /// <summary>The lengths a state may be rewound to (<see cref="Truncate"/>): those of the snapshots kept, oldest first.</summary>
    public IReadOnlyList<int> SnapshotLengths => [.. _snapshots.Select(s => s.Length)];

    /// <summary>
    /// Keeps a copy of every layer's state at the current <see cref="Length"/>, so <see cref="Truncate"/> can come back to
    /// it (a prompt kept for the next one, a draft's tokens about to be checked); one already kept at this length is
    /// replaced. How many are kept: <see cref="ComputeResources.StateSnapshots"/> (IDRAK_STATE_SNAPSHOTS), automatic by
    /// default (a copy only while the device's measured room holds it twice over: the oldest give way). Nothing when no
    /// layer keeps state. Between steps only; counterparts on other devices take theirs too.
    /// </summary>
    /// <returns>Whether the snapshot was kept (false: no room, or nothing to keep).</returns>
    /// <exception cref="InvalidOperationException">A step is open.</exception>
    public bool Snapshot()
    {
        if (InStep)
        {
            throw new InvalidOperationException("Take a state's snapshot between steps.");
        }

        bool kept = false;
        ForMirrors(m => kept |= m.Snapshot());
        if (_states.Count == 0)
        {
            return kept;
        }

        _snapshots.RemoveAll(s =>
        {
            if (s.Length != Length)
            {
                return false;
            }

            DisposeStates(s.States);
            return true;
        });
        long bytes = 0;
        for (int i = 0; i < _states.Count; i++)
        {
            bytes += _states.ValueAt(i).Bytes;
        }

        int most = ComputeResources.StateSnapshots;
        while (_snapshots.Count > 0 && (most > 0 && _snapshots.Count >= most || !RoomFor(2 * bytes)))
        {
            DisposeStates(_snapshots[0].States);
            _snapshots.RemoveAt(0);
        }

        if (!RoomFor(2 * bytes))
        {
            return false;
        }

        var owners = new object[_states.Count];
        var copies = new SequenceState[_states.Count];
        using (Device.Backend.LongLivedAllocations())
        {
            for (int i = 0; i < owners.Length; i++)
            {
                owners[i] = _states.OwnerAt(i);
                copies[i] = _states.ValueAt(i).CopyTo(Device);
            }
        }

        _snapshots.Add(new StateSnapshot(Length, owners, copies));
        return true;
    }

    /// <summary>
    /// Whether <see cref="Truncate"/> can keep <paramref name="length"/> positions: always where no layer keeps state (a
    /// cache is cut back by its position), else where it is the current length or a snapshot was kept at it.
    /// </summary>
    public bool CanTruncate(int length)
    {
        if (length < 0 || length > Length)
        {
            return false;
        }

        if (_states.Count == 0 || length == Length)
        {
            return _mirrors is not { } mirrors || mirrors.All(m => m.Context.CanTruncate(length));
        }

        return _snapshots.Any(s => s.Length == length) && (_mirrors is not { } others || others.All(m => m.Context.CanTruncate(length)));
    }

    /// <summary>
    /// Moves the state of <paramref name="owner"/> (a layer of a split model moved between devices) to this context's
    /// counterpart on <paramref name="device"/>, between steps, with its snapshots. Returns the bytes moved: 0 when no
    /// context of this run holds state for it, or it is there already.
    /// </summary>
    /// <exception cref="InvalidOperationException">A step is open.</exception>
    public long MoveState(object owner, Device device)
    {
        ArgumentNullException.ThrowIfNull(owner);
        ArgumentNullException.ThrowIfNull(device);
        DecodingContext? holder = _states.Contains(owner) ? this : null;
        if (holder is null && _mirrors is { } mirrors)
        {
            foreach (var (_, mirror) in mirrors)
            {
                if (mirror._states.Contains(owner))
                {
                    holder = mirror;
                    break;
                }
            }
        }

        if (holder is null || holder.Device == device)
        {
            return 0;
        }

        var to = device == Device ? this : On(device, join: true);
        if (holder.InStep || to.InStep)
        {
            throw new InvalidOperationException("A layer's state moves between steps.");
        }

        holder._states.Remove(owner, out var state);
        long bytes = state.Bytes;
        using (to.Device.Backend.LongLivedAllocations())
        {
            to._states.Set(owner, state.CopyTo(to.Device));
            // An index loop: each snapshot is replaced in its place as the owner's state leaves it.
            for (int s = 0; s < holder._snapshots.Count; s++)
            {
                var snapshot = holder._snapshots[s];
                int at = Array.IndexOf(snapshot.Owners, owner);
                if (at < 0)
                {
                    continue;
                }

                var mine = to._snapshots.Find(s => s.Length == snapshot.Length);
                var copy = snapshot.States[at].CopyTo(to.Device);
                bytes += snapshot.States[at].Bytes;
                snapshot.States[at].Dispose();
                var owners = snapshot.Owners.Where((_, i) => i != at).ToArray();
                var states = snapshot.States.Where((_, i) => i != at).ToArray();
                holder._snapshots[s] = snapshot with { Owners = owners, States = states };
                if (mine is null)
                {
                    to._snapshots.Add(new StateSnapshot(snapshot.Length, [owner], [copy]));
                    to._snapshots.Sort((a, b) => a.Length.CompareTo(b.Length));
                }
                else
                {
                    to._snapshots[to._snapshots.IndexOf(mine)] = mine with { Owners = [.. mine.Owners, owner], States = [.. mine.States, copy] };
                }
            }
        }

        state.Dispose();
        return bytes;
    }

    // Every state as its kind starts, the snapshots forgotten (Reset).
    private void ResetStates()
    {
        for (int i = 0; i < _states.Count; i++)
        {
            _states.ValueAt(i).Initialize();
        }

        ClearSnapshots();
    }

    // Truncate's check before it changes anything: a state rewinds only to a snapshot (here and on the counterparts).
    private void ThrowIfStatesCannotRewind(int length)
    {
        if (!CanTruncate(length))
        {
            throw new InvalidOperationException($"No snapshot of the layers' state at {length} positions (kept at: {string.Join(", ", _snapshots.Select(s => s.Length))}): "
                + "take one there (Snapshot), or Reset and feed the sequence again (CanTruncate tells which).");
        }
    }

    // The states rewound to `length` (Truncate): the snapshot kept there restored, the later ones forgotten.
    private void RewindStates(int length)
    {
        if (length == Length)
        {
            return;
        }

        if (_states.Count == 0)
        {
            // No layer made its state yet (a context opened at shared pages, cut back before its first step): the
            // snapshots past the length go, as the positions do.
            DropSnapshotsAfter(length);
            return;
        }

        var snapshot = _snapshots.Find(s => s.Length == length)!;
        for (int i = 0; i < snapshot.Owners.Length; i++)
        {
            if (_states.TryGetValue(snapshot.Owners[i], out var state))
            {
                state.CopyFrom(snapshot.States[i]);
            }
        }

        DropSnapshotsAfter(length);
    }

    private void DropSnapshotsAfter(int length) => _snapshots.RemoveAll(s =>
    {
        if (s.Length <= length)
        {
            return false;
        }

        DisposeStates(s.States);
        return true;
    });

    // The states' rows gathered to `index` (a row per row of the batch: ReorderRows), the snapshots' too.
    private void ReorderStates(IReadOnlyList<int> sources)
    {
        if (_states.Count == 0)
        {
            return;
        }

        using var indices = Tensor.Indices([.. sources], Device);
        for (int i = 0; i < _states.Count; i++)
        {
            GatherRows(_states.ValueAt(i), indices);
        }

        foreach (var snapshot in _snapshots)
        {
            foreach (var s in snapshot.States)
            {
                GatherRows(s, indices);
            }
        }

        static void GatherRows(SequenceState state, Tensor indices)
        {
            for (int t = 0; t < state.Count; t++)
            {
                var rows = state[t];
                int n = rows.Shape[0];
                using var table = rows.Reshape(n, rows.Size / n);
                using var gathered = table.EmbeddingLookup(indices);
                rows.CopyFrom(gathered);
            }
        }
    }

    private void ClearSnapshots()
    {
        foreach (var snapshot in _snapshots)
        {
            DisposeStates(snapshot.States);
        }

        _snapshots.Clear();
    }

    private void DisposeStates()
    {
        for (int i = 0; i < _states.Count; i++)
        {
            _states.ValueAt(i).Dispose();
        }

        _states.Clear();
        ClearSnapshots();
    }

    private static void DisposeStates(SequenceState[] states)
    {
        foreach (var s in states)
        {
            s.Dispose();
        }
    }

    // Whether the device's measured room holds `bytes` more (no limit reported: yes).
    private bool RoomFor(long bytes)
    {
        var usage = ComputeResources.GetMemoryUsage(Device);
        return usage.Limit is not { } limit || limit - usage.InUse >= bytes;
    }

    private static bool SameSpecs(IReadOnlyList<SequenceStateSpec> a, IReadOnlyList<SequenceStateSpec> b)
    {
        if (a.Count != b.Count)
        {
            return false;
        }

        for (int i = 0; i < a.Count; i++)
        {
            if (a[i].Name != b[i].Name || a[i].Kind != b[i].Kind || !a[i].Shape.SequenceEqual(b[i].Shape) || !Equals(a[i].Type, b[i].Type))
            {
                return false;
            }
        }

        return true;
    }
}
