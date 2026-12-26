// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.IO.MemoryMappedFiles;
using Microsoft.Win32.SafeHandles;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// A range of a file mapped into the process read-only (plan 37, W3): the operating system's page cache holds the
/// file's pages once and the process reads them in place, so weights read from a checkpoint this way are not copied a
/// second time into memory, and none of its pages is charged to the process's commit (a copy-on-write view is charged whole
/// as it is mapped). Nothing writes a range: a storage over one refuses a write (the library writes no loaded weight in
/// place). A file is mapped once by its reader (<see cref="Open"/>: a checkpoint's
/// ranges each a view of it) or once for a range alone (<see cref="Map"/>); each range is a view of its own, and the file is
/// closed when its reader and its last range are disposed.
/// </summary>
public sealed unsafe class FileMapping : IDisposable
{
    // The files mapped now (MappedFiles).
    private static int s_files;

    private readonly SharedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private readonly byte* _pointer;
    private int _disposed;

    private FileMapping(SharedFile file, string path, long offset, long length)
    {
        (_file, Path, Offset, Length) = (file, path, offset, length);
        _view = file.Map.CreateViewAccessor(offset, length, MemoryMappedFileAccess.Read);
        Interlocked.Add(ref file.MappedBytes, length);
        try
        {
            byte* start = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref start);
            _pointer = start + _view.PointerOffset;                         // the view starts on the system's granularity
        }
        catch
        {
            _view.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Maps <paramref name="length"/> bytes of <paramref name="path"/> from <paramref name="offset"/> read-only.
    /// </summary>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The range is empty or reaches past the file's end.</exception>
    /// <exception cref="IOException">The system refused to map it (the message says why).</exception>
    public static FileMapping Map(string path, long offset, long length)
    {
        using var file = Open(path);
        return file.Map(offset, length);
    }

    /// <summary>
    /// Maps <paramref name="path"/> read-only for its ranges (<see cref="MappedFileReader.Map"/>), its reader's: the file is
    /// closed when the reader and every range are disposed.
    /// </summary>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="IOException">The system refused to map it (the message says why).</exception>
    public static MappedFileReader Open(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string full = System.IO.Path.GetFullPath(path);
        var info = new FileInfo(full);
        if (!info.Exists)
        {
            throw new FileNotFoundException($"{full} does not exist.", full);
        }

        return new MappedFileReader(SharedFile.Open(full), full, info.Length);
    }

    /// <summary>The files mapped now (each closed when its reader and its last range are disposed).</summary>
    public static int MappedFiles => Volatile.Read(ref s_files);

    // A range of `file` (its reference taken here, given back when the range is disposed or at once when this throws).
    internal static FileMapping MapOf(SharedFile file, string path, long fileLength, long offset, long length)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        if (offset > fileLength - length)
        {
            throw new ArgumentOutOfRangeException(nameof(length), length, $"{length} bytes from {offset} reach past the end of {path} ({fileLength} bytes).");
        }

        file.Take();
        try
        {
            return new FileMapping(file, path, offset, length);
        }
        catch
        {
            file.Release();
            throw;
        }
    }

    /// <summary>The file's full path.</summary>
    public string Path { get; }

    /// <summary>Where the range starts in the file, in bytes.</summary>
    public long Offset { get; }

    /// <summary>The range's bytes.</summary>
    public long Length { get; }

    /// <summary>
    /// <paramref name="count"/> bytes of the range from <paramref name="start"/>, read in place: valid until the mapping is
    /// disposed.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The bytes are not within the range.</exception>
    public ReadOnlySpan<byte> Bytes(long start, int count) => new(At(start, count), count);

    // The range's first byte, valid until the mapping is disposed: a kernel reading it in place (the CPU's lanes over a
    // MappedStorage, which holds the mapping).
    internal byte* Pointer
    {
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            return _pointer;
        }
    }

    // No write reaches a mapped range: it is mapped read-only, so the system charges none of its pages to the process's
    // commit (a copy-on-write view is charged whole as it is mapped: a 17 GB checkpoint's weights took 19 GB of commit, the
    // host's room a placement reads) and they stay the page cache's, given back under pressure and read again from the file.

    private byte* At(long start, int count)
    {
        if (start < 0 || count < 0 || start > Length - count)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"{count} bytes from {start} are not within a mapped range of {Length}.");
        }

        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _pointer + start;
    }

    /// <summary>Unmaps the range; the file is closed when its last range is.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        _view.SafeMemoryMappedViewHandle.ReleasePointer();
        _view.Dispose();
        Interlocked.Add(ref _file.MappedBytes, -Length);
        _file.Release();
    }

    // Whether the file is larger than the host's available physical memory, as it was when first asked (once a file:
    // every reader of its weights decides alike, MappedReads).
    internal bool LargerThanMemory => _file.Decided(Path, null).Larger;

    // MappedUploadReading.Auto's choice for the file (once a file, at the first ask: the weights' copies in to `device`,
    // whose memory still to be taken charges the host's commit its share), and why.
    internal (bool Reads, string Why) AutoChoice(Device? device) => _file.Decided(Path, device) is var d ? (d.Reads, d.Why) : default;

    // The file opened for explicit reads of its ranges (MappedReads), through the system's cache or past it (null where
    // the system refuses that), while the mapping lives: opened once a file at its first read, closed with the file.
    internal SafeFileHandle? ReadHandle(bool unbuffered)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _file.ReadHandle(Path, unbuffered);
    }

    /// <inheritdoc />
    public override string ToString() => string.Create(CultureInfo.InvariantCulture, $"{Path} [{Offset}, +{Length})");

    // A file mapped once (read-only, opened for reading and shared with other readers), with its reader and ranges
    // counted.
    internal sealed class SharedFile(MemoryMappedFile map)
    {
        public MemoryMappedFile Map => map;

        private int _references = 1;                                       // its reader's
        private SafeFileHandle? _reads, _unbuffered;                       // explicit reads' handles (opened at their first read)
        private readonly Lock _handles = new();

        // A handle for explicit reads of the file: through the system's cache, or past it (the no-buffering flag .NET opens
        // a file with: reads of whole sectors into memory aligned to them). Null for one past the cache that the system
        // refuses to open (the reads then go through the cache).
        public SafeFileHandle? ReadHandle(string path, bool unbuffered)
        {
            lock (_handles)
            {
                if (!unbuffered)
                {
                    return _reads ??= File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, FileOptions.RandomAccess);
                }

                if (_unbuffered is null && !_noUnbuffered)
                {
                    try
                    {
                        _unbuffered = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, NoBuffering);
                    }
                    catch (Exception e) when (e is ArgumentException or IOException or NotSupportedException or UnauthorizedAccessException)
                    {
                        _noUnbuffered = true;
                    }
                }

                return _unbuffered;
            }
        }

        private bool _noUnbuffered;

        // The bytes of the file's ranges mapped now (its weights read in place).
        public long MappedBytes;

        private Decision? _decided;

        // What the file's readers decide once (at the first ask): whether it is larger than the host's available physical
        // memory, and MappedUploadReading.Auto's choice: reads where it is and the host tier can expect room (the commit
        // available less its reserve and less what the device's memory still to be taken charges it: its DeviceCommitShare)
        // for HostWeightCacheLeastShare of the file's mapped bytes; with why.
        public sealed record Decision(bool Larger, bool Reads, string Why);

        public Decision Decided(string path, Device? device)
        {
            if (Volatile.Read(ref _decided) is { } known)
            {
                return known;
            }

            long size;
            try
            {
                size = new FileInfo(path).Length;
            }
            catch (IOException)
            {
                size = 0;
            }

            var (physical, commit) = Cpu.CpuBackend.HostAvailableParts();
            long reserve = ComputeResources.HostWeightCacheReserveBytes ?? Cpu.CpuBackend.HostReserve(0);
            long charged = device is { Type: not DeviceType.Cpu } d && d.Backend.AvailableMemory() is { } still ? (long)(d.Backend.DeviceCommitShare * still) : 0;
            long room = Math.Max(0, commit - reserve - charged), mapped = Math.Max(0, Interlocked.Read(ref MappedBytes));
            double share = ComputeResources.HostWeightCacheLeastShare;
            bool larger = size > physical, reads = larger && ComputeResources.HostWeightCacheBytes is not 0 && room >= share * mapped;
            string why = string.Create(CultureInfo.InvariantCulture,
                $"{(reads ? "read, the host tier keeping what is read" : "the mapping")}: the file {size / 1e9:0.0} GB against {physical / 1e9:0.0} GB of physical memory available{(larger ? $"; the tier's room {room / 1e9:0.0} GB (the commit's {commit / 1e9:0.0} GB less a {reserve / 1e9:0.0} GB reserve and {charged / 1e9:0.0} GB the device's memory still to be taken charges it) against {share:0.##} of {mapped / 1e9:0.0} GB read in place" : "")}");
            Interlocked.CompareExchange(ref _decided, new Decision(larger, reads, why), null);
            return _decided!;
        }

        // The flag that opens a file for reads past the system's cache (Windows' FILE_FLAG_NO_BUFFERING's value).
        internal const FileOptions NoBuffering = (FileOptions)0x20000000;

        public void Take() => Interlocked.Increment(ref _references);

        public static SharedFile Open(string path)
        {
            // Read access is all a read-only mapping needs; others may read the file (the checkpoint's readers) and
            // delete or replace it (the mapping keeps its pages).
            var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 1, FileOptions.RandomAccess);
            try
            {
                var file = new SharedFile(MemoryMappedFile.CreateFromFile(stream, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false));
                Interlocked.Increment(ref s_files);
                return file;
            }
            catch
            {
                stream.Dispose();
                throw;
            }
        }

        public void Release()
        {
            if (Interlocked.Decrement(ref _references) > 0)
            {
                return;
            }

            Interlocked.Decrement(ref s_files);
            map.Dispose();
            lock (_handles)
            {
                _reads?.Dispose();
                _unbuffered?.Dispose();
                (_reads, _unbuffered) = (null, null);
            }
        }
    }
}

/// <summary>
/// A file mapped read-only for its ranges (<see cref="FileMapping.Open"/>), held by its reader (a checkpoint's): each
/// range a view of the one mapping. The file is closed when this and its last range are disposed.
/// </summary>
public sealed class MappedFileReader : IDisposable
{
    private readonly FileMapping.SharedFile _file;
    private int _disposed;

    internal MappedFileReader(FileMapping.SharedFile file, string path, long length) => (_file, Path, Length) = (file, path, length);

    /// <summary>The file's full path.</summary>
    public string Path { get; }

    /// <summary>The file's bytes when it was mapped.</summary>
    public long Length { get; }

    /// <summary>Maps <paramref name="length"/> bytes from <paramref name="offset"/> read-only.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The range is empty or reaches past the file's end.</exception>
    /// <exception cref="IOException">The system refused to map it (the message says why).</exception>
    public FileMapping Map(long offset, long length)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return FileMapping.MapOf(_file, Path, Length, offset, length);
    }

    /// <summary>Gives the file up: it is closed once its last range is disposed too.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _file.Release();
        }
    }
}

/// <summary>
/// A device whose kernels read system memory in place (the CPU), so it can hold a storage over a file's mapping (plan 37,
/// W3): the storage's values are the mapped bytes, read where they lie, never copied into the device's memory nor counted
/// in its use (<see cref="Backend.GetMemoryUsage"/>). A copy out of it (a download, a move to another device) is counted in
/// <see cref="MappedWeights"/>.
/// </summary>
public interface IMappedStorageBackend
{
    /// <summary>
    /// A storage of <paramref name="count"/> values of <paramref name="type"/> whose bytes are those of
    /// <paramref name="mapping"/> (exactly the bytes of their whole groups of blocks), read in place. The storage takes the
    /// mapping: it is disposed when the storage is released for good, or at once when this throws.
    /// </summary>
    /// <exception cref="ArgumentException">The mapping's bytes are not the values' bytes.</exception>
    Storage MapStorage(FileMapping mapping, IElementType type, long count);
}

/// <summary>
/// What the file mappings of weights did (plan 37, W3), counted since the process started: the weights read in place from
/// a checkpoint's file mapping (each matrix once, when its storage is made) and those released, and every copy taken of
/// such a weight or instead of it: at load, where the file does not hold the weight as the product reads it (rows put back
/// in another order, a format the run does not compute in or keep), and after, where a layout must be materialized (a
/// download, a move to another device, an expansion to float32), each with why. Read two snapshots (<see cref="Read"/>)
/// around a run and take the difference (<see cref="MappedWeightCounts.Since"/>).
/// </summary>
public static class MappedWeights
{
    private static long s_mapped, s_mappedBytes, s_released, s_releasedBytes, s_copies, s_copiedBytes;

    // Every reason a copy is counted for (Reason), in the order made: each counts its own bytes.
    private static readonly List<CopyReason> s_reasons = [];

    /// <summary>The counts so far.</summary>
    public static MappedWeightCounts Read()
    {
        CopyReason[] reasons;
        lock (s_reasons)
        {
            reasons = [.. s_reasons];
        }

        var copied = new List<(string Name, long Bytes)>(reasons.Length);
        foreach (var reason in reasons)
        {
            if (Interlocked.Read(ref reason.Bytes) is > 0 and var bytes)
            {
                copied.Add((reason.Why, bytes));
            }
        }

        return new(Interlocked.Read(ref s_mapped), Interlocked.Read(ref s_mappedBytes), Interlocked.Read(ref s_released),
            Interlocked.Read(ref s_releasedBytes), Interlocked.Read(ref s_copies), Interlocked.Read(ref s_copiedBytes), MappedWeightCounts.ByName(copied))
        {
            KeptBytes = MappedReads.TierBytes,
            KeptServedBytes = MappedReads.ServedBytes,
            AutoChoice = MappedReads.AutoChoice,
        };
    }

    /// <summary>
    /// A reason copies are counted for (<see cref="CountCopied"/>), named <paramref name="why"/> in
    /// <see cref="MappedWeightCounts.CopiedFor"/> (reasons of one name are summed): made once by the code that copies, and
    /// held by it.
    /// </summary>
    public static CopyReason Reason(string why)
    {
        ArgumentNullException.ThrowIfNull(why);
        var reason = new CopyReason(why);
        lock (s_reasons)
        {
            s_reasons.Add(reason);
        }

        return reason;
    }

    /// <summary>A weight of <paramref name="bytes"/> is now read in place from a file's mapping.</summary>
    public static void CountMapped(long bytes)
    {
        Interlocked.Increment(ref s_mapped);
        Interlocked.Add(ref s_mappedBytes, bytes);
    }

    /// <summary>The bytes of the weights read in place now (mapped, not yet released).</summary>
    internal static long HeldBytes => Interlocked.Read(ref s_mappedBytes) - Interlocked.Read(ref s_releasedBytes);

    /// <summary>A weight of <paramref name="bytes"/> read in place was released (its mapping closed).</summary>
    public static void CountReleased(long bytes)
    {
        Interlocked.Increment(ref s_released);
        Interlocked.Add(ref s_releasedBytes, bytes);
    }

    /// <summary><paramref name="bytes"/> of a weight were copied into memory out of a file's mapping or instead of it, for <paramref name="reason"/>.</summary>
    public static void CountCopied(long bytes, CopyReason reason)
    {
        ArgumentNullException.ThrowIfNull(reason);
        Interlocked.Increment(ref s_copies);
        Interlocked.Add(ref s_copiedBytes, bytes);
        Interlocked.Add(ref reason.Bytes, bytes);
    }
}

/// <summary>A reason <see cref="MappedWeights"/> counts copies for (<see cref="MappedWeights.Reason"/>): why, and the bytes copied for it.</summary>
public sealed class CopyReason
{
    internal long Bytes;

    internal CopyReason(string why) => Why = why;

    /// <summary>Why the copies were taken, as <see cref="MappedWeightCounts.CopiedFor"/> names it.</summary>
    public string Why { get; }
}

/// <summary>A snapshot of <see cref="MappedWeights"/>, or the difference of two (<see cref="Since"/>).</summary>
/// <param name="Mapped">Weights read in place from a file's mapping.</param>
/// <param name="MappedBytes">Their bytes: what the page cache holds for them, not the process's own memory.</param>
/// <param name="Released">Weights read in place that were released.</param>
/// <param name="ReleasedBytes">Their bytes.</param>
/// <param name="Copies">Copies taken of a weight out of a mapping or instead of it.</param>
/// <param name="CopiedBytes">Their bytes, in the process's memory.</param>
/// <param name="CopiedFor">The copied bytes by why.</param>
public sealed record MappedWeightCounts(long Mapped, long MappedBytes, long Released, long ReleasedBytes, long Copies, long CopiedBytes,
    IReadOnlyDictionary<string, long> CopiedFor)
{
    /// <summary>The bytes read in place now: mapped and not released.</summary>
    public long LiveBytes => MappedBytes - ReleasedBytes;

    /// <summary>What was counted after <paramref name="before"/> (an earlier snapshot).</summary>
    public MappedWeightCounts Since(MappedWeightCounts before)
    {
        ArgumentNullException.ThrowIfNull(before);
        // Both snapshots' reasons in name order, walked side by side: each reason's bytes less the earlier's.
        var now = CopiedFor.OrderBy(p => p.Key, StringComparer.Ordinal).ToArray();
        var then = before.CopiedFor.OrderBy(p => p.Key, StringComparer.Ordinal).ToArray();
        var differences = new List<(string Name, long Bytes)>();
        for (int i = 0, j = 0; i < now.Length; i++)
        {
            while (j < then.Length && string.CompareOrdinal(then[j].Key, now[i].Key) < 0)
            {
                j++;
            }

            long delta = now[i].Value - (j < then.Length && then[j].Key == now[i].Key ? then[j].Value : 0);
            if (delta > 0)
            {
                differences.Add((now[i].Key, delta));
            }
        }

        return new MappedWeightCounts(Mapped - before.Mapped, MappedBytes - before.MappedBytes, Released - before.Released, ReleasedBytes - before.ReleasedBytes,
            Copies - before.Copies, CopiedBytes - before.CopiedBytes, ByName(differences))
        {
            KeptBytes = KeptBytes,
            KeptServedBytes = KeptServedBytes - before.KeptServedBytes,
            AutoChoice = AutoChoice,
        };
    }

    /// <summary>The last choice MappedUploadReading.Auto took for a file's copies in, and why (null before any).</summary>
    public string? AutoChoice { get; init; }

    /// <summary>The bytes of weights read from their files the host keeps now (the host tier, ComputeResources.HostWeightCacheBytes).</summary>
    public long KeptBytes { get; init; }

    /// <summary>The bytes the host tier served: copies in uploaded from bytes kept, reading nothing.</summary>
    public long KeptServedBytes { get; init; }

    // Bytes by reason, as CopiedFor holds them: the names in order, equal names' bytes summed.
    internal static OrderedNames<long> ByName(List<(string Name, long Bytes)> counted) => SortedNames.Summed(counted);

    /// <summary>"weights mapped: 14 read in place from the file (1.2 MB); 2 copies (0.1 MB: rows put back in order 0.1 MB)".</summary>
    public override string ToString()
    {
        string line = string.Create(CultureInfo.InvariantCulture, $"weights mapped: {Mapped} read in place from the file ({Megabytes(MappedBytes)}); {Copies} copies ({Megabytes(CopiedBytes)}");
        line = CopiedFor.Count == 0 ? line + ")"
            : line + ": " + string.Join(", ", CopiedFor.OrderByDescending(p => p.Value).Select(p => $"{p.Key} {Megabytes(p.Value)}")) + ")";
        if (KeptBytes != 0 || KeptServedBytes != 0)
        {
            line += string.Create(CultureInfo.InvariantCulture, $"; {Megabytes(KeptBytes)} kept on the host, {Megabytes(KeptServedBytes)} of copies in served from them");
        }

        return AutoChoice is { } choice ? $"{line}; auto: {choice}" : line;
    }

    private static string Megabytes(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e6:0.##} MB");
}
