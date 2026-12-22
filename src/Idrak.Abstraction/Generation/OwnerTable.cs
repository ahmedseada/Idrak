// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// Values by their owner (an attention layer: its key/value cache, its cross-attention memory, a page's block of its rows),
/// each at the slot its owner takes when its value is first set, slots in that order. An owner is found by reference
/// from the slot after the one found last (a pass's layers ask in the same order at every step: one look a layer),
/// else walked in order from there; nothing is hashed, and nothing allocated past the table's growth. One thread's
/// (a context's own); a table others read at once (a shared page's blocks) is read through <see cref="Find"/>, which
/// takes the caller's place and writes nothing.
/// </summary>
internal sealed class OwnerTable<T>
{
    private object?[] _owners = [];
    private T[] _values = [];
    private int _count;

    // The slot after the one found last: where the next owner of a pass is.
    private int _next;

    /// <summary>The owners held.</summary>
    public int Count => _count;

    /// <summary>The owner at <paramref name="slot"/> (0 to <see cref="Count"/> - 1).</summary>
    public object OwnerAt(int slot) => _owners[slot]!;

    /// <summary>The value at <paramref name="slot"/> (0 to <see cref="Count"/> - 1).</summary>
    public T ValueAt(int slot) => _values[slot];

    /// <summary>
    /// The slot of <paramref name="owner"/> looked for from <paramref name="from"/> on (wrapping round), or -1: a read that
    /// changes nothing, for a table other threads read too.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int Find(object owner, int from)
    {
        int count = _count;
        int i = (uint)from < (uint)count ? from : 0;
        if (count > 0 && ReferenceEquals(_owners[i], owner))
        {
            return i;
        }

        return Walk(owner, i, count);
    }

    /// <summary>Whether <paramref name="owner"/> holds a value, and the value.</summary>
    public bool TryGetValue(object owner, out T value)
    {
        int slot = SlotOf(owner);
        if (slot < 0)
        {
            value = default!;
            return false;
        }

        value = _values[slot];
        return true;
    }

    /// <summary>The value of <paramref name="owner"/>, or the default when it holds none.</summary>
    public T? GetValueOrDefault(object owner) => TryGetValue(owner, out var value) ? value : default;

    /// <summary>Whether <paramref name="owner"/> holds a value.</summary>
    public bool Contains(object owner) => SlotOf(owner) >= 0;

    /// <summary>Sets the value of <paramref name="owner"/>: in its slot, or a new slot after the others.</summary>
    public void Set(object owner, T value)
    {
        int slot = SlotOf(owner);
        if (slot >= 0)
        {
            _values[slot] = value;
            return;
        }

        Add(owner, value);
    }

    /// <summary>A new slot after the others for <paramref name="owner"/>, which holds none (a table being filled, a page's copy).</summary>
    public void Add(object owner, T value)
    {
        if (_count == _owners.Length)
        {
            int size = Math.Max(4, 2 * _count);
            Array.Resize(ref _owners, size);
            Array.Resize(ref _values, size);
        }

        _owners[_count] = owner;
        _values[_count] = value;
        _count++;
    }

    /// <summary>Removes <paramref name="owner"/>'s value, the slots after it moving down one (their order kept); false when it holds none.</summary>
    public bool Remove(object owner, out T value)
    {
        int slot = SlotOf(owner);
        if (slot < 0)
        {
            value = default!;
            return false;
        }

        value = _values[slot];
        _count--;
        Array.Copy(_owners, slot + 1, _owners, slot, _count - slot);
        Array.Copy(_values, slot + 1, _values, slot, _count - slot);
        _owners[_count] = null;
        _values[_count] = default!;
        _next = slot;
        return true;
    }

    /// <summary>Removes every value.</summary>
    public void Clear()
    {
        Array.Clear(_owners, 0, _count);
        Array.Clear(_values, 0, _count);
        _count = 0;
        _next = 0;
    }

    // The slot of `owner` from the one after the last found, which the next lookup then starts after.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int SlotOf(object owner)
    {
        int slot = Find(owner, _next);
        if (slot >= 0)
        {
            _next = slot + 1;
        }

        return slot;
    }

    // The rest of the table after slot `first`, in order and round to it.
    private int Walk(object owner, int first, int count)
    {
        for (int k = 1, i = first + 1; k < count; k++, i++)
        {
            if (i == count)
            {
                i = 0;
            }

            if (ReferenceEquals(_owners[i], owner))
            {
                return i;
            }
        }

        return -1;
    }
}
