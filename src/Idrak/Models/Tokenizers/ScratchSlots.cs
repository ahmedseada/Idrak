// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Models;

/// <summary>
/// A tokenizer's scratch objects of one kind for its concurrent encodes, in place of a thread's own: slots taken
/// (<see cref="Take"/>) and given back (<see cref="Give"/>) by exchange, so an encode holds one only while it runs. Each
/// slot lies on a cache line of its own, and an encode looks first at the slot its thread's id gives it (the slots a power
/// of two at least four times the cores, so the pool's threads, numbered from 1 up, each have their own), so encodes on many
/// threads each come back to their own slot without a slot's line passing between cores (all from slot 0, 24 threads
/// encoding short lines ran at half their speed; the slot of the core it runs on, Thread.GetCurrentProcessorId, cost more a
/// call than it saved). An object is kept only for the threads that encode, as a thread's own was; one that finds every
/// slot empty makes its own, and one given back while every slot is full is disposed (where it is disposable).
/// </summary>
internal sealed class ScratchSlots<T>
    where T : class
{
    // References a slot's cache line holds (64 bytes): one slot a line.
    private const int Stride = 8;

    // The slots (a power of two: a thread's first is its id under the mask).
    private readonly int _mask = (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(4, 4 * Environment.ProcessorCount)) - 1;
    private readonly T?[] _slots;

    public ScratchSlots() => _slots = new T?[(_mask + 1) * Stride];

    /// <summary>A kept object, taken from its slot (this thread's first); null where every slot is empty (the caller makes one).</summary>
    public T? Take()
    {
        var slots = _slots;
        int mask = _mask, slot = Environment.CurrentManagedThreadId & mask;
        for (int k = 0; k <= mask; k++, slot = (slot + 1) & mask)
        {
            int i = slot * Stride;
            if (Volatile.Read(ref slots[i]) is not null && Interlocked.Exchange(ref slots[i], null) is { } item)
            {
                return item;
            }
        }

        return null;
    }

    /// <summary>Gives <paramref name="item"/> back to an empty slot (this thread's first); with none empty, disposes it where it is disposable.</summary>
    public void Give(T item)
    {
        var slots = _slots;
        int mask = _mask, slot = Environment.CurrentManagedThreadId & mask;
        for (int k = 0; k <= mask; k++, slot = (slot + 1) & mask)
        {
            int i = slot * Stride;
            if (Volatile.Read(ref slots[i]) is null && Interlocked.CompareExchange(ref slots[i], item, null) is null)
            {
                return;
            }
        }

        (item as IDisposable)?.Dispose();
    }
}
