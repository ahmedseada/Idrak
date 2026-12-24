// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using Idrak.Abstraction.Devices;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// Where long-lived storages live (Backend.LongLivedAllocations: a model's weights and a read's caches, made once and read
// by every pass). The other storages (each pass's inputs and outputs, written and read by the host every pass) stay in the
// memory chosen by what a step pays (VulkanBackend.StorageMemory.cs). Long-lived storages are read by the device on every
// pass and copied by the host once, so they go where the device reads fastest: of the candidates measured at start
// (StorageTiming.Device: an element-wise kernel's reads), the fastest; candidates within 3 % of it (TuneTiming.Margin) tie.
// A tie that holds the other storages' memory keeps long-lived storages there: moving them costs the load (their copies)
// and buys nothing measurable. Otherwise the tie is re-timed head to head on the device's reads alone, the faster winning
// by any amount, and the choice is cached with the storages' own (LongLivedKey). Not mapped where that is the staging
// candidate (an integrated device read memory it never maps faster than the same memory mapped; its copies then go
// through the staging buffer, once each). IDRAK_VULKAN_WEIGHT_STORAGE names the memory instead (staging, mapped-device,
// mapped-cached, mapped-uncached; "same": with the other storages, as before), where the device offers it; a memory a
// setting names that the device does not offer is said (Telemetry.DeviceFailed) and the measured choice is used. Where
// that memory holds no more, the rest go with the other storages and that is said too. The values are the same bits
// wherever they live: only where their bytes lie changes, and no storage is made that would not be made otherwise.
internal sealed unsafe partial class VulkanBackend : ILongLivedAllocations
{
    // The long-lived storages' memory where it is not the other storages' (null: theirs), whether it is host-coherent, and
    // whether it held no more (the rest then with the other storages).
    private StorageCandidate? _placed;
    private bool _placedCoherent, _placedFull;

    // The spread of the device-read rounds measured at start (VulkanBackend.StepSpread; 0 where the storage memory came
    // from the cache): the long-lived storages' tie band where it passes 3 %.
    private float _readSpread;

    // Free blocks of the long-lived storages' memory by size class: never handed to the other storages (nor theirs to
    // long-lived ones). Under the pool lock.
    private readonly Stack<VulkanBlock>?[] _placedPool = new Stack<VulkanBlock>?[SizeClasses.Count];

    // The threads in a long-lived scope and how deep (scopes nest), a few at a time; `_longLivedCount` their count, read
    // without the lock on every allocation.
    private readonly List<(int Thread, int Depth)> _longLivedThreads = [];
    private volatile int _longLivedCount;

    // The cached choice's name in the tuning file (after the device's TuningKey): a memory's name.
    internal const string LongLivedKey = "storage-memory/2/long-lived";

    /// <summary>
    /// The smallest long-lived storage placed in their own memory (bytes; IDRAK_VULKAN_WEIGHT_STORAGE_MIN_BYTES, default
    /// 64 KiB): smaller ones (a norm's gains, a scale) gain nothing from the device's faster reads and the host may read
    /// them, so they stay with the other storages, read in place where those are mapped.
    /// </summary>
    internal long PlacedMinBytes { get; } = BytesSetting("IDRAK_VULKAN_WEIGHT_STORAGE_MIN_BYTES") ?? 64 << 10;

    /// <summary>How the long-lived storages' memory was chosen (the device's summary).</summary>
    internal string PlacementChoice { get; private set; } = "with the other storages";

    /// <summary>What was said of a storage setting the device does not offer (null: nothing): tests and the device's facts.</summary>
    internal string? StorageNotice { get; private set; }

    IDisposable ILongLivedAllocations.BeginLongLivedAllocations()
    {
        int thread = Environment.CurrentManagedThreadId;
        lock (_longLivedThreads)
        {
            int at = LongLivedAt(thread);
            if (at >= 0)
            {
                _longLivedThreads[at] = (thread, _longLivedThreads[at].Depth + 1);
            }
            else
            {
                _longLivedThreads.Add((thread, 1));
                _longLivedCount = _longLivedThreads.Count;
            }
        }

        return new LongLivedScope(this, thread);
    }

    // A long-lived scope of one thread: its end lowers the thread's depth (the thread leaves the list at 0).
    private sealed class LongLivedScope(VulkanBackend backend, int thread) : IDisposable
    {
        private bool _done;

        public void Dispose()
        {
            if (_done)
            {
                return;
            }

            _done = true;
            lock (backend._longLivedThreads)
            {
                int at = backend.LongLivedAt(thread);
                if (at < 0)
                {
                    return;
                }

                int depth = backend._longLivedThreads[at].Depth - 1;
                if (depth > 0)
                {
                    backend._longLivedThreads[at] = (thread, depth);
                    return;
                }

                backend._longLivedThreads.RemoveAt(at);
                backend._longLivedCount = backend._longLivedThreads.Count;
            }
        }
    }

    // The place of `thread` among the long-lived scopes' threads, or −1. Under their lock.
    private int LongLivedAt(int thread)
    {
        for (int i = 0; i < _longLivedThreads.Count; i++)
        {
            if (_longLivedThreads[i].Thread == thread)
            {
                return i;
            }
        }

        return -1;
    }

    // Whether this thread's next allocation is a long-lived storage placed in its own memory.
    private bool PlacesHere()
    {
        if (_placed is null || _placedFull || _longLivedCount == 0)
        {
            return false;
        }

        lock (_longLivedThreads)
        {
            return LongLivedAt(Environment.CurrentManagedThreadId) >= 0;
        }
    }

    // A block of the long-lived storages' memory; where it holds no more, of the other storages' (said once, and the rest
    // go there too).
    private VulkanBlock CreatePlaced(int capacity)
    {
        var placed = _placed!.Value;
        int heap = _physical.Memory.TypeHeap(placed.Type);
        if (heap != _physical.Memory.TypeHeap((int)_storageType) && HeapBudget(heap) is { } budget && budget.Budget - budget.Usage < BlockBytes(capacity) + MemoryReserve)
        {
            // A heap of its own (a carve-out) the driver's budget says cannot hold the block: a driver may give more than
            // the budget and move memory behind the process's back, so the budget decides, not a failed allocation.
            _placedFull = true;
            Say("IDRAK_VULKAN_WEIGHT_STORAGE", string.Create(CultureInfo.InvariantCulture,
                $"{Name}: the long-lived storages' memory ({StorageName(placed.Kind)}, heap {heap}) has {Math.Max(0, budget.Budget - budget.Usage) >> 20:N0} MiB left of its budget, under {(BlockBytes(capacity) + MemoryReserve) >> 20:N0} MiB with the reserve; the rest go with the other storages ({StorageName(StorageKind)})."), null);
            return CreateBlock(capacity, _storageType, map: UnifiedMemory);
        }

        try
        {
            var block = CreateBlock(capacity, (uint)placed.Type, map: placed.Kind != StorageMemory.Staging);
            block.Placed = true;
            return block;
        }
        catch (ResourceLimitExceededException e)
        {
            _placedFull = true;
            Say("IDRAK_VULKAN_WEIGHT_STORAGE", $"{Name}: the long-lived storages' memory ({StorageName(placed.Kind)}) holds no more ({e.Message}); the rest go with the other storages ({StorageName(StorageKind)}).", null);
            return CreateBlock(capacity, _storageType, map: UnifiedMemory);
        }
    }

    // Whether a block's memory is host-coherent (its writes and reads by the host need no flush or invalidate).
    private bool Coherent(VulkanBlock block) => block.Placed ? _placedCoherent : _storageCoherent;

    /// <summary>
    /// The memory long-lived storages take (null: the other storages' own, <paramref name="storage"/>), and how it was
    /// chosen: <paramref name="setting"/> (IDRAK_VULKAN_WEIGHT_STORAGE) where the candidates offer it ("same": the other
    /// storages'), else the measured candidate whose device reads are fastest (by any amount); with no device reads
    /// measured, the other storages'.
    /// </summary>
    internal static StorageCandidate? DecidePlacement(IReadOnlyList<StorageCandidate> candidates, IReadOnlyList<StorageTiming> timings, StorageMemory storage,
        string? setting, out string how)
    {
        var byKind = CandidatesByKind(candidates);
        if (string.Equals(setting?.Trim(), "same", StringComparison.OrdinalIgnoreCase))
        {
            how = "IDRAK_VULKAN_WEIGHT_STORAGE=same";
            return null;
        }

        if (ParseStorage(setting) is StorageMemory named && byKind[(int)named] is { } chosen)
        {
            how = "override";
            return chosen.Kind == storage ? null : chosen;
        }

        StorageTiming? best = null;
        foreach (var timing in timings)
        {
            if (timing.Device > 0 && byKind[(int)timing.Kind] is not null && (best is not { } b || timing.Device > b.Device))
            {
                best = timing;
            }
        }

        if (best is not { } fastest)
        {
            how = "with the other storages (no device reads measured)";
            return null;
        }

        how = string.Create(CultureInfo.InvariantCulture, $"measured: device reads {fastest.Device:0.#} GB/s, the fastest");
        return fastest.Kind == storage ? null : byKind[(int)fastest.Kind];
    }

    /// <summary>
    /// The tie set of the long-lived storages' memory into <paramref name="into"/> (its count returned): the measured
    /// candidate the device reads fastest, first, and every one within 3 % (<see cref="TuneTiming.Margin"/>) of it; only
    /// candidates the device offers; 0 for none measured.
    /// </summary>
    internal static int PlacementTies(IReadOnlyList<StorageTiming> timings, IReadOnlyList<StorageCandidate> candidates, Span<int> into) =>
        PlacementTies(timings, candidates, 0f, into);

    /// <summary>
    /// The tie set as <see cref="PlacementTies(IReadOnlyList{StorageTiming}, IReadOnlyList{StorageCandidate}, Span{int})"/>,
    /// within the device-read rounds' own <paramref name="spread"/> of the fastest where it passes 3 % (reads that scatter
    /// wider than the candidates differ decide nothing).
    /// </summary>
    internal static int PlacementTies(IReadOnlyList<StorageTiming> timings, IReadOnlyList<StorageCandidate> candidates, float spread, Span<int> into)
    {
        var byKind = CandidatesByKind(candidates);
        var times = new float[timings.Count];
        bool any = false;
        for (int i = 0; i < timings.Count; i++)
        {
            bool offered = timings[i].Device > 0 && byKind[(int)timings[i].Kind] is not null;
            times[i] = offered ? (float)(1 / timings[i].Device) : float.PositiveInfinity;
            any |= offered;
        }

        return any ? TuneTiming.TieSet(times, Math.Min(TuneTiming.Margin, 1f / (1f + Math.Max(0f, spread))), into) : 0;
    }

    /// <summary>
    /// Whether the tie set of the long-lived storages' memory (<see cref="PlacementTies(IReadOnlyList{StorageTiming}, IReadOnlyList{StorageCandidate}, float, Span{int})"/>) holds the other storages' own,
    /// <paramref name="storage"/>: then long-lived storages stay with them (a move would cost the load and buy nothing
    /// measurable).
    /// </summary>
    internal static bool TieKeepsStorages(IReadOnlyList<StorageTiming> timings, IReadOnlyList<StorageCandidate> candidates, StorageMemory storage, float spread = 0f)
    {
        Span<int> tie = stackalloc int[Math.Max(1, timings.Count)];
        int members = PlacementTies(timings, candidates, spread, tie);
        for (int i = 0; i < members; i++)
        {
            if (timings[tie[i]].Kind == storage)
            {
                return true;
            }
        }

        return false;
    }

    // Chooses the long-lived storages' memory once the storages' own is kept (at start, before any long-lived storage):
    // the setting where the device offers what it names, else the cached choice, else the measured one (a tie re-timed
    // head to head on the device's reads, then cached).
    private void PlaceLongLived()
    {
        string? setting = Environment.GetEnvironmentVariable("IDRAK_VULKAN_WEIGHT_STORAGE");
        bool same = string.Equals(setting?.Trim(), "same", StringComparison.OrdinalIgnoreCase);
        if (!same)
        {
            SayNotOffered("IDRAK_VULKAN_WEIGHT_STORAGE", setting);
        }

        var byKind = CandidatesByKind(_storageCandidates);
        if (same || ParseStorage(setting) is StorageMemory named && byKind[(int)named] is not null)
        {
            UsePlacement(DecidePlacement(_storageCandidates, StorageTimings, StorageKind, setting, out string how), how);
            return;
        }

        if (ParseStorage(CachedChoices()[LongLivedSlot]) is StorageMemory cached && byKind[(int)cached] is { } kept)
        {
            UsePlacement(kept.Kind == StorageKind ? null : kept, "cached");
            return;
        }

        Span<int> tie = stackalloc int[Math.Max(1, StorageTimings.Count)];
        int members = PlacementTies(StorageTimings, _storageCandidates, _readSpread, tie);
        if (members == 0)
        {
            UsePlacement(null, "no device reads measured");
            return;
        }

        if (TieKeepsStorages(StorageTimings, _storageCandidates, StorageKind, _readSpread))
        {
            UsePlacement(null, "their memory's device reads tie the fastest: a move buys nothing measurable");
            var tieChoices = new string?[ChoiceSlots];
            tieChoices[LongLivedSlot] = StorageName(StorageKind);
            CacheChoices(tieChoices);
            return;
        }

        int chosen = tie[0];
        string reason = "measured: the fastest device reads";
        if (members > 1)
        {
            var timings = StorageTimings;
            var values = StepData().Values;
            var storages = byKind[(int)StorageKind]!.Value;
            try
            {
                chosen = tie[TuneTiming.HeadToHead(tie[..members], i => (float)DeviceReadsOnce(byKind[(int)timings[i].Kind]!.Value, values), StorageHeadToHeadRounds)];
            }
            finally
            {
                UseStorage(storages);                                      // the storages' own memory back
            }

            reason = "measured: the fastest device reads, a tie re-timed head to head";
        }

        var winner = byKind[(int)StorageTimings[chosen].Kind]!.Value;
        UsePlacement(winner.Kind == StorageKind ? null : winner, string.Create(CultureInfo.InvariantCulture, $"{reason} ({StorageTimings[chosen].Device:0.#} GB/s)"));
        var choices = new string?[ChoiceSlots];
        choices[LongLivedSlot] = StorageName(winner.Kind);
        CacheChoices(choices);
    }

    // The device's reads on `candidate`'s memory for a head to head: the probe's element-wise additions (StorageRuns of
    // them over StorageLength floats), µs; the storages made there and given back after.
    private double DeviceReadsOnce(StorageCandidate candidate, float[] values)
    {
        UseStorage(candidate);
        Storage[] s = [];
        try
        {
            s = ProbeStorages();
            Upload(values, s[0]);
            Upload(values, s[1]);
            Binary(BinaryOp.Add, s[0], s[1], s[2], StorageLength);         // untimed
            Synchronize();
            long start = Stopwatch.GetTimestamp();
            for (int d = 0; d < StorageRuns; d++)
            {
                Binary(BinaryOp.Add, s[0], s[1], s[2], StorageLength);
            }

            Synchronize();
            return Stopwatch.GetElapsedTime(start).TotalMicroseconds;
        }
        finally
        {
            ReleaseProbe(s);
        }
    }

    // Puts long-lived storages from now on in `placed` (null: with the other storages).
    private void UsePlacement(StorageCandidate? placed, string how)
    {
        _placed = placed;
        _placedFull = false;
        _placedCoherent = placed is { } p && (_physical.Memory.TypeFlags(p.Type) & MemoryHostCoherent) != 0;
        PlacementChoice = how;
    }

    // Says a storage setting that names a memory this device does not offer (or no memory at all): the measured choice is
    // used instead.
    private void SayNotOffered(string variable, string? setting)
    {
        if (string.IsNullOrWhiteSpace(setting))
        {
            return;
        }

        var named = ParseStorage(setting);
        if (named is StorageMemory kind && CandidatesByKind(_storageCandidates)[(int)kind] is not null)
        {
            return;
        }

        string offered = string.Join(", ", _storageCandidates.Select(c => StorageName(c.Kind)).Distinct());
        Say(variable, $"{Name}: {variable}={setting.Trim()} {(named is null ? "names no storage memory" : "names a memory this device does not offer")} (it offers {offered}); the measured choice is used.",
            $"{variable}: one of {offered}");
    }

    // A storage notice: kept for the device's facts and published to the hooks listening at the devices' level.
    private void Say(string variable, string message, string? hint)
    {
        StorageNotice = message;
        if (Telemetry.IsEnabled(TelemetryLevel.Devices))
        {
            Telemetry.DeviceFailed(new DeviceFailed("vulkan", variable, message, RetriedOnHost: false, Hint: hint));
        }
    }

    // The long-lived storages' memory for the device's summary ("" where it is the other storages').
    private string DescribePlacement() => _placed is { } p
        ? $"; long-lived storages (weights, caches) in {StorageName(p.Kind)}:{p.Type} ({PlacementChoice}{(_placedFull ? "; it held no more: the rest with the other storages" : "")})"
        : "";

    /// <summary>Tests: long-lived storages from now on in the candidate of <paramref name="kind"/> (null, or the other storages' own: with them); the cached blocks freed first. False where the device does not offer it.</summary>
    internal bool PlaceForTests(StorageMemory? kind)
    {
        ReleaseCachedMemory();
        if (kind is not StorageMemory k)
        {
            UsePlacement(null, "tests");
            return true;
        }

        if (CandidatesByKind(_storageCandidates)[(int)k] is not { } candidate)
        {
            return false;
        }

        UsePlacement(candidate.Kind == StorageKind ? null : candidate, "tests");
        return true;
    }

    /// <summary>Tests: what a storage setting is said to be where the device does not offer the memory it names (null: nothing said).</summary>
    internal string? NoticeForTests(string variable, string? setting)
    {
        StorageNotice = null;
        SayNotOffered(variable, setting);
        return StorageNotice;
    }

    /// <summary>Tests: whether a storage's block is in the long-lived storages' memory, and whether it is mapped.</summary>
    internal (bool Placed, bool Mapped) PlacementOfForTests(Storage storage)
    {
        var block = BlockOf(storage);
        return (block.Placed, block.Mapped != null);
    }

    /// <summary>Tests: the long-lived storages' memory (null: with the other storages) and the measured choice it came from.</summary>
    internal (StorageMemory? Placed, StorageMemory Storage, string How) PlacementForTests => (_placed?.Kind, StorageKind, PlacementChoice);
}
