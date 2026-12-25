// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

/// <summary>Where storages live and how the host reaches them (<see cref="VulkanBackend.StorageCandidates(VkPhysicalDeviceMemoryProperties, uint, uint)"/>).</summary>
internal enum StorageMemory
{
    /// <summary>Device-local memory the host does not see (or the device's only memory); copies through a staging buffer.</summary>
    Staging,

    /// <summary>Device-local, host-visible memory on a heap about as large as the device's memory, mapped once.</summary>
    MappedDevice,

    /// <summary>Host-visible, host-cached memory on the largest host-visible heap (shared-memory devices), mapped once.</summary>
    MappedCached,

    /// <summary>Host-visible memory that is not host-cached (write-combined) on the largest host-visible heap (shared-memory devices), mapped once.</summary>
    MappedUncached,
}

// Which memory storages live in is measured, not assumed. A device may report several memory types a storage could
// use, and which one its kernels read fastest is the device's own matter: an integrated device (a laptop's APU) read its
// device-local carve-out faster in an element-wise kernel than host-cached (snooped) system memory, while that cached
// memory took uploads faster. So the valid candidates (StorageCandidates) are each measured
// when the backend starts: a few-MiB element-wise kernel's bandwidth on the device, upload and download bandwidth on the
// host, and a step's cost, medians of rounds of visits after each one's step has settled (MeasureStorage). The choice
// compares what a step pays, as one measured quantity (StorageTiming.Step): the step's upload of its inputs into
// storage memory, the device reading storages (the weights a decoding step reads), and the download of its output, timed
// together from the host; a weight's upload at load is not a step's (each is uploaded once). The candidate whose step is
// fastest is kept, and candidates within 3 % of it (TuneTiming.Margin) tie and are re-timed head to head on the same
// quantity, the faster winning by any amount (the owner's tie rule: neither the earlier candidate nor a second metric
// settles a tie). The choice and the measured numbers are cached with the other runtime choices (VulkanBackend.Tuning.cs:
// per device, driver and power source).
// IDRAK_VULKAN_STORAGE=staging|mapped-device|mapped-cached|mapped-uncached overrides it (when the device has that
// candidate), as does IDRAK_VULKAN_STAGING=1 (staging).
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>A memory storages could live in: how the host reaches it, and the memory type.</summary>
    internal readonly record struct StorageCandidate(StorageMemory Kind, int Type);

    // The candidates by their kind's place in StorageMemory (each list holds a kind once: the first of it kept), placed in
    // one walk.
    internal static StorageCandidate?[] CandidatesByKind(IReadOnlyList<StorageCandidate> candidates)
    {
        var byKind = new StorageCandidate?[Enum.GetValues<StorageMemory>().Length];
        foreach (var candidate in candidates)
        {
            byKind[(int)candidate.Kind] ??= candidate;
        }

        return byKind;
    }

    /// <summary>
    /// What one candidate measured: the device's element-wise bandwidth and the host's upload and download bandwidth (GB/s),
    /// and a step's cost (µs: its inputs' upload, the device's reads and its output's download, timed together), the
    /// quantity the choice compares.
    /// </summary>
    internal readonly record struct StorageTiming(StorageMemory Kind, double Device, double Upload, double Download, double Step);

    private StorageCandidate[] _storageCandidates = [];

    /// <summary>The memory storages live in.</summary>
    public StorageMemory StorageKind { get; private set; }

    /// <summary>How <see cref="StorageKind"/> was chosen: "measured", "cached", "override" or "only candidate".</summary>
    public string StorageChoice { get; private set; } = "measured";

    /// <summary>The candidates' measured numbers (from this process or the cache; empty when not measured).</summary>
    internal IReadOnlyList<StorageTiming> StorageTimings { get; private set; } = [];

    /// <summary>The candidates the device offers, in <see cref="StorageMemory"/> order.</summary>
    internal IReadOnlyList<StorageCandidate> StorageCandidateList => _storageCandidates;

    /// <summary>The name of a storage memory (the IDRAK_VULKAN_STORAGE values).</summary>
    internal static string StorageName(StorageMemory kind) => kind switch
    {
        StorageMemory.Staging => "staging",
        StorageMemory.MappedDevice => "mapped-device",
        StorageMemory.MappedCached => "mapped-cached",
        _ => "mapped-uncached",
    };

    /// <summary>The storage memory a name (IDRAK_VULKAN_STORAGE) names, or null.</summary>
    internal static StorageMemory? ParseStorage(string? name) => name?.Trim().ToLowerInvariant() switch
    {
        "staging" => StorageMemory.Staging,
        "mapped-device" => StorageMemory.MappedDevice,
        "mapped-cached" => StorageMemory.MappedCached,
        "mapped-uncached" => StorageMemory.MappedUncached,
        _ => null,
    };

    // Whether a device shares the system's memory, by its reported type: an integrated device or a CPU driver. Only those
    // reach host memory without crossing a bus, so only they get host-memory candidates.
    private static bool SharesSystemMemory(uint deviceType) => deviceType is DeviceTypeIntegratedGpu or DeviceTypeCpu;

    /// <summary>
    /// The memories storages could live in, from the memory types and heaps the device reports (`typeBits`: the types a
    /// storage buffer allows), in <see cref="StorageMemory"/> order, without two of the same memory type among the mapped
    /// ones (staging stays: it reaches its memory another way):
    /// - staging: device-local memory the host does not see, first (else any device-local type, else any type);
    /// - mapped-device: a device-local, host-visible type on a heap at least half the size of the largest device-local
    ///   heap (the host maps about all of the device's memory, as on a discrete card with resizable BAR or an integrated
    ///   device with one heap; not a small window of it), host-cached first, then coherent;
    /// - on devices sharing the system's memory (integrated devices, CPU drivers, by reported type) also host-visible memory
    ///   on a heap at least half the size of the largest host-visible heap: mapped-cached (host-cached; device-local first)
    ///   and mapped-uncached (not host-cached: write-combined; coherent first). A discrete card would read those across
    ///   the bus.
    /// </summary>
    internal static List<StorageCandidate> StorageCandidates(VkPhysicalDeviceMemoryProperties memory, uint typeBits, uint deviceType)
    {
        var candidates = new List<StorageCandidate>();
        ulong mappedTypes = 0;                                                 // the memory types a mapped candidate took, one bit each
        void Add(StorageMemory kind, int type)
        {
            if (type >= 0 && (kind == StorageMemory.Staging || (mappedTypes & (1UL << type)) == 0))
            {
                mappedTypes |= kind == StorageMemory.Staging ? 0 : 1UL << type;
                candidates.Add(new StorageCandidate(kind, type));
            }
        }

        int local = BestType(memory, typeBits, MemoryDeviceLocal, static f => (f & MemoryHostVisible) == 0 ? 1 : 0);
        Add(StorageMemory.Staging, local >= 0 ? local : BestType(memory, typeBits, 0, static _ => 0));

        ulong largestLocal = 0;
        for (int heap = 0; heap < (int)memory.MemoryHeapCount; heap++)
        {
            if ((memory.HeapFlags(heap) & HeapDeviceLocal) != 0)
            {
                largestLocal = Math.Max(largestLocal, memory.HeapSize(heap));
            }
        }

        if (largestLocal > 0)
        {
            Add(StorageMemory.MappedDevice, BestType(memory, typeBits, MemoryDeviceLocal | MemoryHostVisible, static f =>
                ((f & MemoryHostCached) != 0 ? 2 : 0) + ((f & MemoryHostCoherent) != 0 ? 1 : 0), minHeap: largestLocal / 2));
        }

        if (SharesSystemMemory(deviceType))
        {
            ulong visible = 0;
            for (int i = 0; i < (int)memory.MemoryTypeCount; i++)
            {
                if ((typeBits & (1u << i)) != 0 && (memory.TypeFlags(i) & MemoryHostVisible) != 0)
                {
                    visible = Math.Max(visible, memory.HeapSize(memory.TypeHeap(i)));
                }
            }

            Add(StorageMemory.MappedCached, BestType(memory, typeBits, MemoryHostVisible | MemoryHostCached, static f =>
                ((f & MemoryDeviceLocal) != 0 ? 2 : 0) + ((f & MemoryHostCoherent) != 0 ? 1 : 0), minHeap: visible / 2));
            Add(StorageMemory.MappedUncached, BestType(memory, typeBits, MemoryHostVisible, static f =>
                ((f & MemoryHostCoherent) != 0 ? 2 : 0) + ((f & MemoryDeviceLocal) != 0 ? 1 : 0), minHeap: visible / 2, forbidden: MemoryHostCached));
        }

        return candidates;
    }

    /// <summary>
    /// The candidates of <paramref name="candidates"/> that put storages in system memory larger than the device's own:
    /// mapped-cached and mapped-uncached on a heap larger than the largest device-local heap (an integrated device whose
    /// carve-out is smaller than the system memory it reaches). Empty on discrete cards (no such candidates) and on devices
    /// whose one heap is all their memory. A device with any is listed a second time, its storages in them
    /// (<see cref="PhysicalDevice.SystemMemory"/>): the carve-out's device keeps the faster reads, the second one the room.
    /// </summary>
    internal static List<StorageCandidate> SystemMemoryCandidates(IReadOnlyList<StorageCandidate> candidates, VkPhysicalDeviceMemoryProperties memory)
    {
        ulong largestLocal = 0;
        for (int heap = 0; heap < (int)memory.MemoryHeapCount; heap++)
        {
            if ((memory.HeapFlags(heap) & HeapDeviceLocal) != 0)
            {
                largestLocal = Math.Max(largestLocal, memory.HeapSize(heap));
            }
        }

        return [.. candidates.Where(c => c.Kind is StorageMemory.MappedCached or StorageMemory.MappedUncached && memory.HeapSize(memory.TypeHeap(c.Type)) > largestLocal)];
    }

    /// <summary>The system-memory candidates for the memory types (flags, heap) and heaps (size, flags) given (tests).</summary>
    internal static List<StorageCandidate> SystemMemoryCandidates(ReadOnlySpan<(uint Flags, int Heap)> types, ReadOnlySpan<(ulong Size, ulong Flags)> heaps,
        uint deviceType)
    {
        var memory = MemoryReport(types, heaps);
        return SystemMemoryCandidates(StorageCandidates(memory, uint.MaxValue, deviceType), memory);
    }

    /// <summary>The candidates for the memory types (flags, heap) and heaps (size, flags) given (tests: a device's report made up).</summary>
    internal static List<StorageCandidate> StorageCandidates(ReadOnlySpan<(uint Flags, int Heap)> types, ReadOnlySpan<(ulong Size, ulong Flags)> heaps,
        uint deviceType) => StorageCandidates(MemoryReport(types, heaps), uint.MaxValue, deviceType);

    /// <summary>A memory report made of the types (flags, heap) and heaps (size, flags) given (tests).</summary>
    internal static VkPhysicalDeviceMemoryProperties MemoryReport(ReadOnlySpan<(uint Flags, int Heap)> types, ReadOnlySpan<(ulong Size, ulong Flags)> heaps)
    {
        var memory = new VkPhysicalDeviceMemoryProperties { MemoryTypeCount = (uint)types.Length, MemoryHeapCount = (uint)heaps.Length };
        for (int i = 0; i < types.Length; i++)
        {
            (memory.MemoryTypes[2 * i], memory.MemoryTypes[2 * i + 1]) = (types[i].Flags, (uint)types[i].Heap);
        }

        for (int i = 0; i < heaps.Length; i++)
        {
            (memory.MemoryHeaps[2 * i], memory.MemoryHeaps[2 * i + 1]) = (heaps[i].Size, heaps[i].Flags);
        }

        return memory;
    }

    /// <summary>
    /// The tie set of the timings into <paramref name="into"/> (its count returned): the candidate whose step
    /// (<see cref="StorageTiming.Step"/>, what a step pays) is fastest, first, and every one within 3 %
    /// (<see cref="TuneTiming.Margin"/>) of it, by step; one member: the choice; more: re-timed head to head on the same
    /// quantity. A candidate not measured (no step) is none. 0 for none.
    /// </summary>
    internal static int StorageTies(IReadOnlyList<StorageTiming> timings, Span<int> into) => StorageTies(timings, 0f, into);

    /// <summary>
    /// The tie set as <see cref="StorageTies(IReadOnlyList{StorageTiming}, Span{int})"/>, within <paramref name="spread"/> of
    /// the fastest step (the measurement's own spread where it passes 3 %: a step's rounds that scatter wider than the
    /// candidates differ decide nothing), then without the staging candidate where a mapped one ties (staging's copies wait
    /// for the whole queue each, which a fill and a load pay for; the mapped ones wait for their storage alone).
    /// </summary>
    internal static int StorageTies(IReadOnlyList<StorageTiming> timings, float spread, Span<int> into)
    {
        var steps = new float[timings.Count];
        bool any = false;
        for (int i = 0; i < timings.Count; i++)
        {
            steps[i] = timings[i].Step > 0 ? (float)timings[i].Step : float.PositiveInfinity;
            any |= timings[i].Step > 0;
        }

        int members = any ? TuneTiming.TieSet(steps, Math.Min(TuneTiming.Margin, 1f / (1f + Math.Max(0f, spread))), into) : 0;   // a factor: within 3 %, or the spread
        bool mapped = false;
        for (int i = 0; i < members; i++)
        {
            mapped |= timings[into[i]].Kind != StorageMemory.Staging;
        }

        int kept = 0;
        for (int i = 0; i < members; i++)
        {
            if (!mapped || timings[into[i]].Kind != StorageMemory.Staging)
            {
                into[kept++] = into[i];
            }
        }

        return kept;
    }

    /// <summary>The spread of a measurement's rounds: the widest of the candidates' interquartile range over its median (0 for fewer than 4 rounds).</summary>
    internal static float StepSpread(IEnumerable<IReadOnlyList<double>> rounds)
    {
        float widest = 0;
        foreach (var each in rounds)
        {
            if (each.Count < 4)
            {
                continue;
            }

            var sorted = each.Order().ToArray();
            double median = Median([.. sorted]), q1 = sorted[sorted.Length / 4], q3 = sorted[3 * sorted.Length / 4];
            widest = Math.Max(widest, median > 0 ? (float)((q3 - q1) / median) : 0);
        }

        return widest;
    }

    /// <summary>Timings as the cache keeps them: "kind=device/upload/download/step" separated by commas (GB/s, the step in µs).</summary>
    internal static string FormatTimings(IEnumerable<StorageTiming> timings) =>
        string.Join(",", timings.Select(t => string.Create(CultureInfo.InvariantCulture,
            $"{StorageName(t.Kind)}={t.Device:0.###}/{t.Upload:0.###}/{t.Download:0.###}/{t.Step:0.###}")));

    /// <summary>Timings read back from <see cref="FormatTimings"/> (what does not parse is skipped).</summary>
    internal static List<StorageTiming> ParseTimings(string? text)
    {
        var timings = new List<StorageTiming>();
        foreach (string entry in (text ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] parts = entry.Split('=');
            string[] numbers = parts.Length == 2 ? parts[1].Split('/') : [];
            if (ParseStorage(parts[0]) is StorageMemory kind && numbers.Length == 4
                && double.TryParse(numbers[0], NumberStyles.Float, CultureInfo.InvariantCulture, out double device)
                && double.TryParse(numbers[1], NumberStyles.Float, CultureInfo.InvariantCulture, out double upload)
                && double.TryParse(numbers[2], NumberStyles.Float, CultureInfo.InvariantCulture, out double download)
                && double.TryParse(numbers[3], NumberStyles.Float, CultureInfo.InvariantCulture, out double step))
            {
                timings.Add(new StorageTiming(kind, device, upload, download, step));
            }
        }

        return timings;
    }

    /// <summary>
    /// The storage memory to use before measuring and how it was decided: `forced` (IDRAK_VULKAN_STAGING, a test), else
    /// IDRAK_VULKAN_STORAGE when the device has it, else the cached choice when it is still a candidate, else a single
    /// candidate; null kind when it must be measured. Cached timings come back too.
    /// </summary>
    internal static (StorageMemory? Kind, string How, List<StorageTiming> Timings) DecideStorage(IReadOnlyList<StorageCandidate> candidates,
        StorageMemory? forced, string? setting, (string? Storage, string? Timings) cached)
    {
        var byKind = CandidatesByKind(candidates);
        bool Has(StorageMemory kind) => byKind[(int)kind] is not null;
        var timings = ParseTimings(cached.Timings);
        if (forced is StorageMemory f && Has(f))
        {
            return (f, "override", timings);
        }

        if (ParseStorage(setting) is StorageMemory s && Has(s))
        {
            return (s, "override", timings);
        }

        if (ParseStorage(cached.Storage) is StorageMemory c && Has(c))
        {
            return (c, "cached", timings);
        }

        return candidates.Count == 1 ? (candidates[0].Kind, "only candidate", []) : (null, "measured", []);
    }

    // Puts storages in `candidate`'s memory: the memory type, whether it is mapped (and read through the staging buffer
    // when not host-cached), and the page size from its heap. Only while no block is live (at start).
    private void UseStorage(StorageCandidate candidate)
    {
        var memory = _physical.Memory;
        uint flags = memory.TypeFlags(candidate.Type);
        StorageKind = candidate.Kind;
        _storageType = (uint)candidate.Type;
        _storageCoherent = (flags & MemoryHostCoherent) != 0;
        UnifiedMemory = candidate.Kind != StorageMemory.Staging;
        ReadsThroughStaging = UnifiedMemory && (flags & MemoryHostCached) == 0 && _stagingType >= 0
                              && (memory.TypeFlags(_stagingType) & MemoryHostCached) != 0;     // the host reads uncached memory slowly
        StorageHeapBytes = (long)memory.HeapSize(memory.TypeHeap(candidate.Type));
        PageBytes = PageSize((ulong)StorageHeapBytes, _physical.Facts.MaxMemoryAllocationSize, _physical.Properties.MaxMemoryAllocationCount, _pageSetting);
    }

    // The cached choice and its timings (their names follow the rule they were made by: a step's cost, a tie re-timed head
    // to head).
    internal const string StorageKey = "storage-memory/2", StorageTimingsKey = "storage-memory/2/timings";

    // Decides the storage memory once the queue runs (VulkanBackend.Tuning.cs's runtime policy first): the start-up
    // decision when there was one, else each candidate measured: the fastest step kept, a tie within 3 % re-timed head to
    // head on the step (TuneTiming.HeadToHead: a step each turn, A B B A), the faster by any amount; used and cached.
    private void TuneStorage(StorageMemory? decided)
    {
        if (decided is not null)
        {
            return;                                                        // already in use since the start
        }

        var timings = MeasureStorage(out var measured, out float spread, out _readSpread);
        Span<int> tie = stackalloc int[Math.Max(1, timings.Count)];
        int members = StorageTies(timings, spread, tie);                   // the measurement's spread its band (VulkanBackend.StorageTies)
        int chosen = members > 0 ? tie[0] : -1;
        double[]? retimed = null;
        TuneRounds? rounds = null;                                         // the head to head's rounds, for the log
        if (members > 1)
        {
            var totals = new double[timings.Count];
            var data = StepData();
            float Time(int i)
            {
                float us = (float)StepOnce(measured[i], data);
                totals[i] += us;
                return us;
            }

            rounds = TuneRounds.Settings();
            chosen = tie[TuneTiming.HeadToHead(tie[..members], Time, StorageHeadToHeadRounds, rounds)];
            retimed = totals;
        }

        var candidate = chosen >= 0 ? measured[chosen] : _storageCandidates[0];
        var pick = candidate.Kind;
        UseStorage(candidate);
        StorageTimings = timings;
        StorageChoice = "measured";
        if (LogTuning)
        {
            Console.Error.WriteLine("idrak tune storage memory (a step: its inputs' upload, the device's reads, its output's download, µs; GB/s device/upload/download): "
                + string.Join(", ", timings.Select(t => string.Create(CultureInfo.InvariantCulture, $"{StorageName(t.Kind)} {t.Step:F1} ({t.Device:0.#}/{t.Upload:0.#}/{t.Download:0.#})")))
                + (retimed is null ? "" : ", tie " + string.Join(" ", tie[..members].ToArray().Select(i => StorageName(timings[i].Kind)))
                    + string.Create(CultureInfo.InvariantCulture, $" re-timed head to head ({rounds?.Said}, totals µs: ")
                    + string.Join(", ", tie[..members].ToArray().Select(i => string.Create(CultureInfo.InvariantCulture, $"{StorageName(timings[i].Kind)} {retimed[i]:F1}"))) + ")")
                + $" -> {StorageName(pick)}");
        }

        if (chosen >= 0)
        {
            var choices = new string?[ChoiceSlots];
            (choices[StorageSlot], choices[StorageTimingsSlot]) = (StorageName(pick), FormatTimings(timings));
            CacheChoices(choices);
        }
    }

    // A step as the storage memory's choice times it: its inputs (StepInputs floats: a token's ids, its position and the
    // like) uploaded into storage memory, the device reading storages (Runs element-wise additions over three of Length
    // floats: the weights a decoding step reads), and its output (StepOutputs floats: a row of logits) downloaded.
    private const int StorageLength = 1 << 20, StorageRuns = 8, StepInputs = 1 << 10, StepOutputs = 1 << 16;

    // Rounds of a tie's head to head (each a step on every tied candidate, A B B A, after an untimed one).
    private const int StorageHeadToHeadRounds = TuneTiming.Rounds / 2;

    // The probe's rounds on each candidate (odd: a median), and the host time its step runs in a loop before them, at
    // least and at most (ms).
    private const int StorageRounds = 31;
    private const float StorageWarmMs = 300f, StorageWarmMaxMs = 2000f;

    // The data the probe uploads: the storages' values, a step's inputs and room for its output.
    private static (float[] Values, float[] Inputs, float[] Outputs) StepData()
    {
        var values = new float[StorageLength];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = i % 1000 * 1e-3f;
        }

        return (values, new float[StepInputs], new float[StepOutputs]);
    }

    // One step on storages `s` (three of StorageLength floats, then a step's input and output storages): µs from the host,
    // the device drained before.
    private double TimeStep(Storage[] s, (float[] Values, float[] Inputs, float[] Outputs) data)
    {
        Synchronize();
        long start = Stopwatch.GetTimestamp();
        Upload(data.Inputs, s[3]);
        for (int d = 0; d < StorageRuns; d++)
        {
            Binary(BinaryOp.Add, s[0], s[1], s[2], StorageLength);
        }

        Download(s[4], data.Outputs);
        return Stopwatch.GetElapsedTime(start).TotalMicroseconds;
    }

    // A step on `candidate`'s memory for a head to head (StepOnce: the storages made there and given back after, untimed).
    private double StepOnce(StorageCandidate candidate, (float[] Values, float[] Inputs, float[] Outputs) data)
    {
        UseStorage(candidate);
        Storage[] s = [];
        try
        {
            s = ProbeStorages();
            Upload(data.Values, s[0]);
            Upload(data.Values, s[1]);
            TimeStep(s, data);                                             // untimed
            return TimeStep(s, data);
        }
        finally
        {
            ReleaseProbe(s);
        }
    }

    // The probe's storages in the memory in use: three of StorageLength floats, a step's input and its output.
    private Storage[] ProbeStorages() =>
        [Allocate(StorageLength, zeroed: false), Allocate(StorageLength, zeroed: false), Allocate(StorageLength, zeroed: false),
            Allocate(StepInputs, zeroed: false), Allocate(StepOutputs, zeroed: false)];

    // Gives the probe's storages back with every page and the staging buffer, and resets the dispatch counters.
    private void ReleaseProbe(Storage[] s)
    {
        foreach (var storage in s)
        {
            storage.Release();
        }

        ReleaseCachedMemory();
        lock (_gate)
        {
            if (_staging is not null)
            {
                DestroyBlock(_staging);
                _staging = null;
                _stagingFilled = 0;
            }

            (Dispatches, Submissions, Barriers) = (0, 0, 0);
        }
    }

    // Measures every candidate in turn (each in use while measured, its storages made there and given back after): first
    // its step runs in a loop until its times settle (TuneTiming.Warm over the step's host time, at least StorageWarmMs: a
    // process measures as it opens its first device, its upload, dispatch and download paths' code as first compiled,
    // each memory's own path apart; timed so after one warm-up round, a candidate's step came out in two levels across
    // processes), then StorageRounds rounds back to back, each an upload and a download of a few-MiB storage, StorageRuns
    // element-wise additions over three such storages (two read, one written) and a step (TimeStep: its inputs' upload,
    // those additions, its output's download) after an untimed one, timed from the host with the device drained before
    // and after; medians count, each candidate's numbers its own. The candidates are not visited in turns: a storage
    // memory is in use only while no block lives, so each visit would make its storages again, and measured so, whole
    // processes' steps came out slower. A tie within the margin is re-timed head to head (TuneStorage: the candidates'
    // steps in turns A B B A). A candidate whose memory runs out is left out. Leaves no storage, page or staging buffer
    // behind, and resets the dispatch counters. `measured`: the candidate of each timing, in its order (StorageMemory
    // order).
    private List<StorageTiming> MeasureStorage(out List<StorageCandidate> measured, out float spread, out float readSpread)
    {
        using var quiet = DeviceException.Handled();                // a candidate that fails is left out
        var data = StepData();
        var order = _storageCandidates.Where(c => c.Kind != StorageMemory.Staging).Concat(_storageCandidates.Where(c => c.Kind == StorageMemory.Staging)).ToList();
        int n = order.Count;
        var failed = new bool[n];
        var device = new List<double>[n];
        var upload = new List<double>[n];
        var download = new List<double>[n];
        var step = new List<double>[n];
        for (int c = 0; c < n; c++)
        {
            UseStorage(order[c]);
            (device[c], upload[c], download[c], step[c]) = ([], [], [], []);
            Storage[] s = [];
            try
            {
                s = ProbeStorages();
                Upload(data.Values, s[0]);
                Upload(data.Values, s[1]);
                TuneTiming.Warm(() => (float)(TimeStep(s, data) / 1000), StorageWarmMs, StorageWarmMaxMs, windowMs: 10f, tolerance: 0.02f);
                for (int round = 0; round < StorageRounds; round++)
                {
                    Synchronize();
                    long start = Stopwatch.GetTimestamp();
                    Upload(data.Values, s[0]);
                    Synchronize();
                    upload[c].Add(Stopwatch.GetElapsedTime(start).TotalSeconds);
                    Synchronize();
                    start = Stopwatch.GetTimestamp();
                    for (int d = 0; d < StorageRuns; d++)
                    {
                        Binary(BinaryOp.Add, s[0], s[1], s[2], StorageLength);
                    }

                    Synchronize();
                    device[c].Add(Stopwatch.GetElapsedTime(start).TotalSeconds);
                    start = Stopwatch.GetTimestamp();
                    Download(s[2], data.Values);
                    download[c].Add(Stopwatch.GetElapsedTime(start).TotalSeconds);
                    TimeStep(s, data);                                     // untimed
                    step[c].Add(TimeStep(s, data));
                }
            }
            catch (Exception ex) when (ex is ResourceLimitExceededException or VulkanException)
            {
                failed[c] = true;
            }
            finally
            {
                ReleaseProbe(s);
            }
        }

        const double Bytes = (double)StorageLength * sizeof(float), Giga = 1e9;
        var found = new List<(StorageTiming Timing, StorageCandidate Candidate)>();
        for (int c = 0; c < n; c++)
        {
            if (failed[c] || step[c].Count == 0)
            {
                continue;
            }

            double deviceRate = 3 * Bytes * StorageRuns / Math.Max(Median(device[c]), 1e-9) / Giga;
            found.Add((new StorageTiming(order[c].Kind, Math.Round(deviceRate, 2), Math.Round(Bytes / Math.Max(Median(upload[c]), 1e-9) / Giga, 2),
                Math.Round(Bytes / Math.Max(Median(download[c]), 1e-9) / Giga, 2), Math.Round(Median(step[c]), 1)), order[c]));
        }

        // In candidate order.
        found.Sort((a, b) => a.Timing.Kind.CompareTo(b.Timing.Kind));
        measured = [.. found.Select(f => f.Candidate)];
        spread = StepSpread(Enumerable.Range(0, n).Where(c => !failed[c] && step[c].Count > 0).Select(c => (IReadOnlyList<double>)step[c]));
        readSpread = StepSpread(Enumerable.Range(0, n).Where(c => !failed[c] && device[c].Count > 0).Select(c => (IReadOnlyList<double>)device[c]));
        return [.. found.Select(f => f.Timing)];
    }

    /// <summary>The storage memory and how it was chosen, with the measured numbers (benchmark headers).</summary>
    internal string DescribeStorage()
    {
        string numbers = StorageTimings.Count == 0 ? "" : "; a step µs (GB/s device/upload/download): " +
            string.Join(", ", StorageTimings.Select(t => string.Create(CultureInfo.InvariantCulture,
                $"{StorageName(t.Kind)}{(t.Kind == StorageKind ? "*" : "")} {t.Step:0.#} ({t.Device:0.#}/{t.Upload:0.#}/{t.Download:0.#})")));
        return $"{StorageName(StorageKind)} ({StorageChoice} among {string.Join(", ", _storageCandidates.Select(c => $"{StorageName(c.Kind)}:{c.Type}"))}{numbers}){DescribePlacement()}";
    }
}
