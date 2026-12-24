// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Networking.Abstractions;

/// <summary>
/// One host array of values kept for its owner's calls (rule 77) at the largest exact length a call asked for: not rounded
/// up to a power of two as the shared pool's arrays are, and not made again for each call. <see cref="Take"/> hands it to
/// one call at a time (made anew, of exactly the length asked, when it is shorter); <see cref="Give"/> takes it back. A
/// call that finds it held by another thread's call gets a pooled array for that call alone, given back to the pool.
/// <see cref="Clear"/> lets it go with its owner.
/// </summary>
internal sealed class KeptHostArray
{
    private float[]? _kept;
    private int _held;                                              // 1 while a call holds the kept array

    /// <summary>
    /// An array of at least <paramref name="length"/> values (at least one) for one call, given back by <see cref="Give"/> in
    /// its finally with <paramref name="pooled"/>: whether it came from the shared pool (the kept one was held).
    /// </summary>
    public float[] Take(int length, out bool pooled)
    {
        length = Math.Max(1, length);
        if (Interlocked.Exchange(ref _held, 1) != 0)
        {
            pooled = true;
            return ArrayPool<float>.Shared.Rent(length);           // another call holds it: a pooled one for this call
        }

        pooled = false;
        var kept = _kept;
        if (kept is null || kept.Length < length)
        {
            kept = GC.AllocateUninitializedArray<float>(length);   // the largest exact length so far; every call writes what it reads
            _kept = kept;
        }

        return kept;
    }

    /// <summary>Gives back an array <see cref="Take"/> handed out, with the <c>pooled</c> it said.</summary>
    public void Give(float[] array, bool pooled)
    {
        if (pooled)
        {
            ArrayPool<float>.Shared.Return(array);
        }
        else
        {
            Volatile.Write(ref _held, 0);
        }
    }

    /// <summary>Lets the kept array go (its owner is disposed).</summary>
    public void Clear() => _kept = null;
}
