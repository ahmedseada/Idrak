// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Abstraction.Devices.Cpu;

// A storage over a file's mapping (plan 37, W3): a weight's stored bytes read where the file's pages lie, so the CPU's own
// memory holds no copy of them (the system's page cache holds them once, shared with every reader of the file). Not
// pooled and not counted in the CPU's memory use; released, it closes its mapping. A download or a copy out of it is
// counted (MappedWeights); a write into it is refused (the mapping is read-only: none of its pages is the process's).
internal sealed class MappedStorage(CpuBackend backend, FileMapping mapping, int words) : Storage(backend, words)
{
    public FileMapping Mapping { get; } = mapping;

    // Its product's lane choices (CpuBackend.LanesOf), held by the weight as a CPU storage holds its own.
    public ProductLanes? Lanes;

    // Its bytes read from the file ahead of a move to another device (MappedReads), until that move takes them.
    public MappedReads.Staged? Staged;
}

internal sealed partial class CpuBackend : IMappedStorageBackend
{
    public Storage MapStorage(FileMapping mapping, IElementType type, long count)
    {
        ArgumentNullException.ThrowIfNull(mapping);
        try
        {
            ArgumentNullException.ThrowIfNull(type);
            ThrowIfDisposed();
            long bytes = type.ByteCount(count), words = (bytes + sizeof(float) - 1) / sizeof(float);
            if (bytes != mapping.Length || words > int.MaxValue)
            {
                throw new ArgumentException($"{count} values of {type.Name} take {bytes} bytes; the mapping {mapping} holds {mapping.Length}.", nameof(mapping));
            }

            var storage = new MappedStorage(this, mapping, (int)words);
            storage.SetType(type, count);
            MappedWeights.CountMapped(bytes);
            return storage;
        }
        catch
        {
            mapping.Dispose();
            throw;
        }
    }

    // Why the CPU copies a mapped weight (MappedWeights' reasons).
    private static readonly CopyReason s_downloaded = MappedWeights.Reason("downloaded (read whole, moved to another device)"),
        s_cloned = MappedWeights.Reason("copied (cloned)");

    // Words [offset, offset + destination.Length) of a mapped storage copied out of its mapping (the bytes past the
    // mapping's end, in its last word, read as zero), counted as a copy for `reason`.
    private static void CopyOutOfMapping(MappedStorage source, int offset, Span<float> destination, CopyReason reason)
    {
        var target = MemoryMarshal.AsBytes(destination);
        long start = (long)offset * sizeof(float);
        int available = (int)Math.Clamp(source.Mapping.Length - start, 0, target.Length);
        source.Mapping.Bytes(start, available).CopyTo(target);
        target[available..].Clear();
        MappedWeights.CountCopied(available, reason);
    }

    // Words [offset, offset + count) of a mapped storage as they lie in its mapping, for another device to upload from
    // there (no copy out of it first), counted as a download: false for any other storage, or where the words pass the
    // mapping's end (its last word's bytes past it, which a copy out reads as zero).
    internal static bool TryMappedWords(Storage storage, int offset, int count, out ReadOnlySpan<float> words)
    {
        long start = (long)offset * sizeof(float), bytes = (long)count * sizeof(float);
        if (storage is not MappedStorage mapped || offset < 0 || count < 0 || start + bytes > mapped.Mapping.Length)
        {
            words = default;
            return false;
        }

        words = MemoryMarshal.Cast<byte, float>(mapped.Mapping.Bytes(start, (int)bytes));
        MappedWeights.CountCopied(bytes, s_downloaded);
        return true;
    }

    // A write into a mapped storage: refused, the mapping is read-only (a loaded weight is never written in place; one a
    // caller means to change is loaded into the CPU's memory: IDRAK_MAP_WEIGHTS=0).
    private static void WriteIntoMapping(ReadOnlySpan<float> source, MappedStorage destination, int offset) =>
        throw new NotSupportedException(string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"{source.Length} words written from {offset} into a weight read in place from {destination.Mapping}: the mapping is read-only (ComputeResources.MapWeights, IDRAK_MAP_WEIGHTS=0, keeps loaded weights in the CPU's memory)."));

    // Closes a mapped storage's mapping when it is released for good (it holds none of the CPU's memory).
    private static void ReleaseMapping(MappedStorage storage)
    {
        MappedReads.Release(storage);
        long bytes = storage.Mapping.Length;
        storage.Mapping.Dispose();
        MappedWeights.CountReleased(bytes);
    }
}
