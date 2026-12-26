// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices.Cpu;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// Weights read in place from a file's mapping (the CPU's <see cref="MappedStorage"/>) moving to another device, read from
/// the file with explicit reads (<see cref="RandomAccess"/>) instead of the mapping's page faults: a fault reads a page or
/// a few at a time on the faulting thread, so a weight copied in from a file the system's cache does not hold (a model
/// larger than the host's memory: its experts) waits on the disk a page at a time, where a read of its range, several at
/// once, takes the disk's speed. The reads go through the system's cache or past it (<see cref="ComputeResources.FileReadsUnbuffered"/>:
/// a file larger than the host's free memory by default, which its cache cannot hold anyway and whose pages would only
/// fill the host's memory), <see cref="ComputeResources.FileReadsInFlight"/> at once. A storage read ahead holds its
/// bytes until its move uploads them (<see cref="Take"/>); the mapping stays what the host reads weights in place from.
/// </summary>
internal static unsafe class MappedReads
{
    // The sector the reads past the cache start and end on, and their buffers' alignment: a page, a multiple of every
    // disk's sector.
    private const int Sector = 4096;

    /// <summary>
    /// The bytes of one storage read from its file (the read under way or done): an aligned buffer, where the storage's
    /// bytes start in it, and their count. Disposed after its upload, or with its storage.
    /// </summary>
    internal sealed class Staged : IDisposable
    {
        private nint _buffer;
        private readonly int _capacity, _start, _length;
        private Task? _read;

        internal Staged(nint buffer, int capacity, int start, int length, Task? read) =>
            (_buffer, _capacity, _start, _length, _read) = (buffer, capacity, start, length, read);

        /// <summary>The storage's bytes, once read (waits for the read); empty where it failed (the mapping then serves).</summary>
        public ReadOnlySpan<byte> Bytes
        {
            get
            {
                if (_read is { } read)
                {
                    try
                    {
                        read.Wait();
                    }
                    catch (AggregateException)
                    {
                        return default;                                     // a read that failed: the mapping serves
                    }
                }

                return _buffer == 0 ? default : new ReadOnlySpan<byte>((byte*)_buffer + _start, _length);
            }
        }

        public void Dispose()
        {
            try
            {
                _read?.Wait();
            }
            catch (AggregateException)
            {
                // A failed read leaves nothing to keep: its buffer is freed below.
            }

            _read = null;
            if (Interlocked.Exchange(ref _buffer, 0) is var buffer and not 0)
            {
                Buffers.Return(buffer, _capacity);
            }
        }
    }

    // The read buffers, kept for the next reads: aligned to the sector, in size classes of powers of two (a buffer's first
    // write costs the system a zeroed page each, a fresh one at every read), at most KeptBytes of them kept.
    private static class Buffers
    {
        private const int Classes = 32;
        private const long KeptBytes = 256L << 20;
        private static readonly Stack<nint>[] s_kept = [.. Enumerable.Range(0, Classes).Select(_ => new Stack<nint>())];
        private static readonly Lock s_lock = new();
        private static long s_keptBytes;

        // A buffer of at least `bytes` (its capacity given back with it).
        public static nint Rent(int bytes, out int capacity)
        {
            int cls = Math.Max(16, 32 - System.Numerics.BitOperations.LeadingZeroCount((uint)Math.Max(1, bytes - 1)));
            capacity = cls >= 31 ? bytes : 1 << cls;
            if (cls < Classes)
            {
                lock (s_lock)
                {
                    if (s_kept[cls].TryPop(out nint kept))
                    {
                        s_keptBytes -= capacity;
                        return kept;
                    }
                }
            }

            return (nint)NativeMemory.AlignedAlloc((nuint)capacity, Sector);
        }

        public static void Return(nint buffer, int capacity)
        {
            int cls = 32 - System.Numerics.BitOperations.LeadingZeroCount((uint)Math.Max(1, capacity - 1));
            if (cls < Classes && capacity == 1 << cls)
            {
                lock (s_lock)
                {
                    if (s_keptBytes + capacity <= KeptBytes)
                    {
                        s_kept[cls].Push(buffer);
                        s_keptBytes += capacity;
                        return;
                    }
                }
            }

            NativeMemory.AlignedFree((void*)buffer);
        }
    }

    // One read of a staged buffer: the file's handle, its offset there, and where it lands.
    // One read of a staged buffer: the file's handle, its offset there, where it lands, and whether it goes past the cache
    // (whole sectors only: a short read is the file's end).
    private readonly record struct Piece(Microsoft.Win32.SafeHandles.SafeFileHandle Handle, long Offset, nint Into, int Length, bool Unbuffered);

    // Why a mapped weight's bytes were copied out (MappedWeights): read from its file for another device.
    private static readonly CopyReason s_read = MappedWeights.Reason("read from its file (moved to another device)");

    /// <summary>
    /// Reads the bytes of <paramref name="storages"/> (those read in place from a file's mapping and not read ahead yet:
    /// any other is passed over) from their files ahead of their moves, <see cref="ComputeResources.FileReadsInFlight"/>
    /// reads at once; with <paramref name="wait"/>, returns once they are read, else at once (a move of one waits for its
    /// reads, <see cref="Take"/>).
    /// </summary>
    internal static void ReadAhead(IEnumerable<Storage> storages, bool wait)
    {
        var pieces = new List<Piece>();
        var staged = new List<(MappedStorage Storage, nint Buffer, int Capacity, int Start, int Length)>();
        long pieceBytes = Math.Max(Sector, ComputeResources.FileReadPieceBytes / Sector * Sector);
        foreach (var s in storages)
        {
            if (s is not MappedStorage { Staged: null } mapped || mapped.Mapping.Length > int.MaxValue - 2 * Sector)
            {
                continue;
            }

            var mapping = mapped.Mapping;
            bool unbuffered = Unbuffered(mapping);
            var handle = mapping.ReadHandle(unbuffered);
            if (handle is null)
            {
                unbuffered = false;                                          // the system refused a read past its cache
                handle = mapping.ReadHandle(false);
            }

            if (handle is null)
            {
                continue;
            }

            long first = unbuffered ? mapping.Offset / Sector * Sector : mapping.Offset;
            long end = unbuffered ? (mapping.Offset + mapping.Length + Sector - 1) / Sector * Sector : mapping.Offset + mapping.Length;
            int length = (int)(end - first);
            nint buffer = Buffers.Rent(length, out int capacity);
            staged.Add((mapped, buffer, capacity, (int)(mapping.Offset - first), (int)mapping.Length));
            for (long at = 0; at < length; at += pieceBytes)
            {
                pieces.Add(new Piece(handle, first + at, buffer + (nint)at, (int)Math.Min(pieceBytes, length - at), unbuffered));
            }
        }

        if (staged.Count == 0)
        {
            return;
        }

        Task? read = null;
        if (wait)
        {
            ReadAll(pieces);
        }
        else
        {
            read = Task.Run(() => ReadAll(pieces));
        }

        foreach (var (storage, buffer, capacity, start, length) in staged)
        {
            var bytes = new Staged(buffer, capacity, start, length, read);
            if (Interlocked.CompareExchange(ref storage.Staged, bytes, null) is not null)
            {
                bytes.Dispose();                                             // read ahead by another meanwhile
            }

            MappedWeights.CountCopied(length, s_read);
        }
    }

    /// <summary>
    /// The bytes of <paramref name="storage"/> read from its file for its move: those read ahead (their reads waited for),
    /// else, with <paramref name="now"/>, read now. Null where they are not (none read ahead and not <paramref name="now"/>,
    /// not read in place from a file, or its reads failed): the mapping serves. The caller disposes it after its upload.
    /// </summary>
    internal static Staged? Take(MappedStorage storage, bool now = true)
    {
        ArgumentNullException.ThrowIfNull(storage);
        if (Interlocked.Exchange(ref storage.Staged, null) is not { } staged)
        {
            if (!now)
            {
                return null;
            }

            ReadAhead([storage], wait: true);
            staged = Interlocked.Exchange(ref storage.Staged, null);
        }

        if (staged is not null && staged.Bytes.IsEmpty)
        {
            staged.Dispose();
            return null;
        }

        return staged;
    }

    /// <summary>A storage released for good gives back the bytes it holds read ahead, if any.</summary>
    internal static void Release(MappedStorage storage) => Interlocked.Exchange(ref storage.Staged, null)?.Dispose();

    // Whether a mapping's reads go past the system's cache: as set, else where the file is larger than the host's memory
    // available now (its cache cannot hold it: its pages would only push the rest of the host's memory out).
    private static bool Unbuffered(FileMapping mapping)
    {
        if (ComputeResources.FileReadsUnbuffered is { } set)
        {
            return set;
        }

        long size;
        try
        {
            size = new FileInfo(mapping.Path).Length;
        }
        catch (IOException)
        {
            return false;
        }

        return size > CpuBackend.HostAvailable();
    }

    // The pieces read, FileReadsInFlight at once (each to its end: a read may return fewer bytes than asked), the calling
    // thread among the readers.
    private static void ReadAll(List<Piece> pieces)
    {
        int inFlight = Math.Max(1, Math.Min(ComputeResources.FileReadsInFlight, pieces.Count));
        if (inFlight == 1)
        {
            foreach (var piece in pieces)
            {
                Read(piece);
            }

            return;
        }

        Parallel.ForEach(pieces, new ParallelOptions { MaxDegreeOfParallelism = inFlight }, Read);
    }

    private static void Read(Piece piece)
    {
        int done = 0;
        while (done < piece.Length)
        {
            int n = RandomAccess.Read(piece.Handle, new Span<byte>((byte*)piece.Into + done, piece.Length - done), piece.Offset + done);
            if (n > 0 && piece.Unbuffered && n < piece.Length - done)
            {
                done += n;                                                   // a read past the cache stops short only at the end
                n = 0;
            }

            if (n <= 0)
            {
                // Past the file's end (a read past the cache rounds the range up to whole sectors): the bytes the storage
                // needs lie before it, so what is left is cleared.
                new Span<byte>((byte*)piece.Into + done, piece.Length - done).Clear();
                return;
            }

            done += n;
        }
    }
}
