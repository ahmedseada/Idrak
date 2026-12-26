// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace Idrak.Models;

/// <summary>
/// Converted copies of GGUF checkpoints (a load whose weights are written as another type: PretrainedOptions.Weights),
/// kept in the cache folder's <c>converted</c> folder so a later load of the same source as the same type reads the copy
/// instead of converting again. A copy is the source's file with every tensor the load wrote as the type in that type
/// (its bytes the load's own, so a load of the copy holds the same bits) and every other tensor as stored, the source's
/// metadata whole beside three keys of its own (<c>idrak.converted.*</c>: the key, the type, the source). Its key is the
/// source's identity (its path, size and time of change, and a hash of its header and tensor index), the type (its name
/// and its description's fields), the encoder's version (the fingerprint of its code: a changed encoder never reuses a
/// stale copy) and the weight mix (IWeightMix.Key: a measured plan's holds its plan); a copy is reused only where its own
/// key reads so and its tensors lie within its length, else it is deleted and the load converts again. Written beside its
/// path and moved over it once complete (GgufWriter), within ComputeResources.ConvertedCacheBytes (the least recently used
/// copies given back first: each copy's time of last access, set when it is written and each time it is reused).
/// </summary>
internal static class ConvertedCopies
{
    /// <summary>The folder the copies are kept in: the cache folder's <c>converted</c> (a test sets its own; null brings it back).</summary>
    [System.Diagnostics.CodeAnalysis.AllowNull]
    internal static string Folder
    {
        get => Volatile.Read(ref s_folder) ?? Path.Combine(ComputeResources.CacheFolder, "converted");
        set => Volatile.Write(ref s_folder, value);
    }

    private static string? s_folder;

    // The encoder's version: the fingerprint of the described encoder's code (CpuCode), made once a process.
    private static readonly Lazy<string> s_quantizer = new(() => Idrak.Abstraction.Devices.Cpu.CpuCode.Of(typeof(DescribedEncoder)));

    /// <summary>
    /// The key of a converted copy of the GGUF file <paramref name="source"/> as <paramref name="type"/>: its identity (its full
    /// path, size and time of change, a hash of its header and tensor index; a split model's every part, GgufFile.Identity),
    /// the type's name, the encoder's version and the weight mix's key (<paramref name="mix"/>: a measured plan's holds the
    /// plan's hash, so another plan is another copy).
    /// </summary>
    internal static string Key(GgufFile source, IElementType type, IWeightMix mix) =>
        string.Create(CultureInfo.InvariantCulture, $"{source.Identity()}|{type.Name}|{type.Description.CpuFingerprint}|{s_quantizer.Value}|{mix.Key}");

    /// <summary>Where the copy of <paramref name="key"/> is kept: the source's name, the type and the key's hash.</summary>
    internal static string PathOf(string sourcePath, IElementType type, string key) =>
        Path.Combine(Folder, string.Create(CultureInfo.InvariantCulture,
            $"{Path.GetFileNameWithoutExtension(sourcePath)}-{type.Name}-{Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(key)))[..16]}.gguf"));

    /// <summary>
    /// The kept copy of <paramref name="key"/> where it is valid (its own key the same, every tensor's data within its
    /// length), touched as used (its time of last access: the least recently used go first); null where there is none or it
    /// is not valid (deleted then).
    /// </summary>
    internal static string? Reuse(string path, string key)
    {
        if (!File.Exists(path))
        {
            return null;
        }

        bool valid = false;
        try
        {
            long length = new FileInfo(path).Length;
            using var copy = GgufFile.Open(path);
            valid = copy.Get("idrak.converted.key", "") == key
                && copy.Tensors.Values.All(t => t.ElementType is { } kind && t.Offset + kind.ByteCount(t.Count) <= length);
        }
        catch (Exception e) when (e is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException)
        {
            valid = false;
        }

        if (!valid)
        {
            TryDelete(path);
            return null;
        }

        Touch(path);
        return path;
    }

    /// <summary>
    /// Writes the converted copy of the load's source (<paramref name="store"/>: the GGUF store it read) at
    /// <paramref name="path"/>: each GGUF tensor whose Hugging Face tensors the load wrote as another type
    /// (<paramref name="converted"/>: each stored name and the tensor holding its bytes) in that type, its parts' bytes in the
    /// order they lie (an expert's rows of a stack; Llama's interleaved query and key rows put back as the file holds them),
    /// every other tensor as stored. Within the bound (ComputeResources.ConvertedCacheBytes, else half the drive's free
    /// space now), the least recently used copies given back first; a copy past the bound alone is not written. Returns
    /// what happened, for the load's notes.
    /// </summary>
    internal static string Keep(GgufModel.GgufTensors store, IElementType type, string key, string path, List<(string Stored, Tensor Kept)> converted, bool bounded = true)
    {
        long began = System.Diagnostics.Stopwatch.GetTimestamp();
        var source = store.File;
        // Sorted by name, then in the order made: a tensor made twice (a layer built again on the host after its device
        // could not hold it) is its last.
        var kept = converted.Select((c, order) => (c.Stored, c.Kept, Order: order)).ToArray();
        Array.Sort(kept, (a, b) => string.CompareOrdinal(a.Stored, b.Stored) is var c and not 0 ? c : a.Order.CompareTo(b.Order));
        Tensor? KeptOf(string stored)
        {
            int lo = 0, hi = kept.Length;
            while (lo < hi)
            {
                int mid = (lo + hi) / 2;
                if (string.CompareOrdinal(kept[mid].Stored, stored) <= 0)
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid;
                }
            }

            return lo > 0 && kept[lo - 1].Stored == stored ? kept[lo - 1].Kept : null;
        }

        var tensors = new List<GgufTensorEntry>(source.Tensors.Count);
        foreach (var info in source.Tensors.Values)
        {
            var storedType = info.ElementType ?? throw new NotSupportedException($"'{info.Name}': its GGUF type {info.Type} is not one the reader holds.");
            var (parts, heads) = store.PartsOf(info.Name);
            var made = parts.Select(KeptOf).ToArray();
            if (made.Length == 0 || made.All(t => t is null))
            {
                long at = info.Offset, bytes = storedType.ByteCount(info.Count);
                int part = info.Part;                                       // a split source's part that holds it
                tensors.Add(new GgufTensorEntry(info.Name, info.Dimensions, storedType, output => CopyRange(source, part, at, bytes, output)));
                continue;
            }

            if (made.Any(t => t is null || t.IsDisposed) || made.Any(t => t!.Type.Description != made[0]!.Type.Description))
            {
                return $"converted copy not kept: '{info.Name}' was written partly as {type.Name}, or a part of it was let go (its parts held apart).";
            }

            var parts0 = made.Select(t => t!).ToArray();
            tensors.Add(new GgufTensorEntry(info.Name, info.Dimensions, parts0[0].Type, output => WriteParts(parts0, heads, output)));
        }

        // The source's metadata (a split source's first part's) without its own copy keys or gguf-split's: the copy is one file.
        var metadata = source.Entries().Where(e => !e.Key.StartsWith("idrak.converted.", StringComparison.Ordinal) && !e.Key.StartsWith("split.", StringComparison.Ordinal)).ToList();
        metadata.Add(GgufMetadataEntry.Of("idrak.converted.key", key));
        metadata.Add(GgufMetadataEntry.Of("idrak.converted.type", type.Name));
        metadata.Add(GgufMetadataEntry.Of("idrak.converted.source", source.Path));

        if (!bounded)
        {
            GgufWriter.Write(path, metadata, tensors);                     // a copy asked for at its own path: no bound, nothing given back
            return string.Create(CultureInfo.InvariantCulture,
                $"converted and written: {path} ({AutoWeights.Gigabytes(new FileInfo(path).Length)}, written in {System.Diagnostics.Stopwatch.GetElapsedTime(began).TotalSeconds:F1} s).");
        }

        long total = source.HeaderBytes + tensors.Sum(t => t.Bytes + 64);
        Directory.CreateDirectory(Folder);
        // A copy's write a process left half done (stopped before its move): given back, where no writer holds it open.
        foreach (var left in new DirectoryInfo(Folder).GetFiles("*.gguf.writing-*"))
        {
            TryDelete(left.FullName);
        }

        long bound = ComputeResources.ConvertedCacheBytes ?? new DriveInfo(Path.GetPathRoot(Path.GetFullPath(Folder))!).AvailableFreeSpace / 2;
        if (total > bound)
        {
            return string.Create(CultureInfo.InvariantCulture,
                $"converted copy not kept: {AutoWeights.Gigabytes(total)} is past the converted copies' bound of {AutoWeights.Gigabytes(bound)} (ComputeResources.ConvertedCacheBytes, IDRAK_CONVERTED_CACHE_MB).");
        }

        // The least recently used copies given back until this one fits beside the rest.
        var others = new DirectoryInfo(Folder).GetFiles("*.gguf").Where(f => !string.Equals(f.FullName, Path.GetFullPath(path), StringComparison.OrdinalIgnoreCase))
            .OrderBy(f => f.LastAccessTimeUtc).ToList();
        long held = others.Sum(f => f.Length);
        var removed = new List<string>();
        foreach (var old in others)
        {
            if (held + total <= bound)
            {
                break;
            }

            held -= old.Length;
            removed.Add(old.Name);
            TryDelete(old.FullName);
        }

        GgufWriter.Write(path, metadata, tensors);
        Touch(path);
        double seconds = System.Diagnostics.Stopwatch.GetElapsedTime(began).TotalSeconds;
        return string.Create(CultureInfo.InvariantCulture,
            $"converted and kept: {path} ({AutoWeights.Gigabytes(new FileInfo(path).Length)}, written in {seconds:F1} s){(removed.Count > 0 ? $"; least recently used given back: {string.Join(", ", removed)}" : "")}.");
    }

    // Bytes [at, + bytes) of the source (a split source's `part`) copied to `output` a piece at a time.
    private static void CopyRange(GgufFile source, int part, long at, long bytes, Stream output)
    {
        var buffer = System.Buffers.ArrayPool<byte>.Shared.Rent((int)Math.Min(bytes, 4L << 20) is var size && size > 0 ? size : 1);
        try
        {
            for (long done = 0; done < bytes;)
            {
                int count = (int)Math.Min(buffer.Length, bytes - done);
                source.ReadRange(buffer.AsSpan(0, count), at + done, part);
                output.Write(buffer, 0, count);
                done += count;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // Each part's stored bytes in turn, a piece of rows at a time; where `heads` is given (one part: Llama's query or key),
    // its rows put back in the order the file holds them (stored row s holds the Hugging Face row r whose stored row is s).
    private static void WriteParts(Tensor[] parts, int? heads, Stream output)
    {
        foreach (var part in parts)
        {
            int rows = part.Shape[0];
            long rowBytes = part.Type.ByteCount(part.Size / Math.Max(1, rows));
            if (heads is { } h && rows % h == 0)
            {
                // A head's rows read at once (its rows stay within it), written in the order the file holds them.
                int headDim = rows / h;
                var order = new int[headDim];
                for (int r = 0; r < headDim; r++)
                {
                    order[GgufModel.GgufTensors.StoredRowOf(r, headDim)] = r;
                }

                var head = System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)(headDim * rowBytes)));
                try
                {
                    for (int first = 0; first < rows; first += headDim)
                    {
                        part.ReadStoredRows(first, headDim, head.AsSpan(0, (int)(headDim * rowBytes)));
                        foreach (int r in order)
                        {
                            output.Write(head, (int)(r * rowBytes), (int)rowBytes);
                        }
                    }
                }
                finally
                {
                    System.Buffers.ArrayPool<byte>.Shared.Return(head);
                }

                continue;
            }

            int step = (int)Math.Max(1, Math.Min(rows, (4L << 20) / Math.Max(1, rowBytes)));
            var buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(checked((int)(step * rowBytes)));
            try
            {
                for (int first = 0; first < rows; first += step)
                {
                    int count = Math.Min(step, rows - first);
                    var span = buffer.AsSpan(0, checked((int)(count * rowBytes)));
                    part.ReadStoredRows(first, count, span);
                    output.Write(span);
                }
            }
            finally
            {
                System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
            }
        }
    }

    // The copy's time of last access set to now (set by hand: a system may not keep it on reads).
    private static void Touch(string path)
    {
        try
        {
            File.SetLastAccessTimeUtc(path, DateTime.UtcNow);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // held by another process: its order among the copies left as it was
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // held by another process: left, a later load finds it again
        }
    }
}
