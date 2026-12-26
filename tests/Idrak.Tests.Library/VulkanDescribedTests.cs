// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Abstraction.Diagnostics;
using Idrak.Gpu.Vulkan;

// The described lanes' parts on Vulkan (VulkanKernels.Described.cs, VulkanKernels.Digits.cs): x's int8 digits bit for bit
// against the host's rounding (the format the integer lanes, P2's tiles and P4's writers share).
internal abstract partial class Tests
{
    // The host's room on a device whose storages are mapped (VulkanBackend.UnifiedMemory): a stored Q8_0 product of a
    // prompt's rows measured fresh twice, once with the host reported as holding the reserve and a mebibyte more (no split's
    // partial sums fit), once with its own reading; the measurement's candidates counted (TuningCompleted).
    private static void PromptSplitsWithinHostRoom(Device device)
    {
        if (device.Backend is not VulkanBackend backend)
        {
            Skip($"a Vulkan device's prompt measurement (not on {device})");
            return;
        }

        if (!backend.UnifiedMemory)
        {
            Skip($"{device}'s storages are not mapped into the process (staging): the host's room does not bound them");
        }

        var type = Idrak.Types.Q8_0.Type;
        const int M = 512, N = 2048, K = 4096;
        var random = new Random(41);
        var bytes = new byte[type.ByteCount((long)N * K)];
        type.Write([.. Enumerable.Range(0, N * K).Select(_ => random.NextSingle() * 2 - 1)], bytes);
        float[] xs = [.. Enumerable.Range(0, M * K).Select(_ => random.NextSingle() * 2 - 1)];
        float[] Product(Device on)
        {
            using var weight = Tensor.Stored(type, bytes, [N, K], on);
            using var x = Tensor.From(xs, [M, K], on);
            using var y = Tensor.Empty([M, N], on);
            on.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, M, N, K);
            return y.ToArray();
        }

        var counts = new CandidateCounts();
        bool autotune = VulkanBackend.Autotune;
        string? cacheFile = VulkanBackend.TuningCacheFile;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-host-room-{Environment.ProcessId}.tsv");
        try
        {
            VulkanBackend.Autotune = true;
            VulkanBackend.TuningCacheFile = cache;
            using (Telemetry.Subscribe(counts))
            {
                backend.ForgetTuning();
                Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = () => backend.MemoryReserve + (1L << 20);
                var shortHost = Product(device);
                int shortCandidates = counts.Largest("ProductRoute");
                Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = null;
                counts.Clear();
                backend.ForgetTuning();
                var ownHost = Product(device);
                int ownCandidates = counts.Largest("ProductRoute");
                if (ownCandidates == 0)
                {
                    Skip($"the product measured nothing on {device} (one lane offered)");
                }

                Check(shortCandidates < ownCandidates, $"with the host short the splits are left out: {shortCandidates} candidates timed, {ownCandidates} with the host's own reading");
                var cpu = Product(Device.Cpu);
                float bound = 4e-2f * Math.Max(1f, cpu.Max(Math.Abs));
                AssertClose(shortHost, cpu, bound, "the product measured with the host short, against the CPU");
                AssertClose(ownHost, cpu, bound, "the product measured with the host's own reading, against the CPU");
            }
        }
        finally
        {
            Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = null;
            VulkanBackend.Autotune = autotune;
            VulkanBackend.TuningCacheFile = cacheFile;
            backend.ForgetTuning();
            File.Delete(cache);
        }
    }

    // A large prompt product (512 rows, k 2048, 32768 outputs: a split of k in 8 takes 512 MiB of partial sums, in 4 half
    // that) measured fresh on a host reported as holding its reserve, the measurement's own holdings and the split in 4's
    // partial sums: the split in 8 is left out, and the device memory the measurement takes past what was in use before it
    // stays within the room (MemoryUsage.Peak).
    private static void PromptMeasurementWithinHostRoom(Device device)
    {
        if (device.Backend is not VulkanBackend backend)
        {
            Skip($"a Vulkan device's prompt measurement (not on {device})");
            return;
        }

        if (!backend.UnifiedMemory)
        {
            Skip($"{device}'s storages are not mapped into the process (staging): the host's room does not bound them");
        }

        var type = Idrak.Types.Q4_K.Type;
        const int M = 512, N = 32768, K = 2048;
        var random = new Random(43);
        var bytes = new byte[type.ByteCount((long)N * K)];
        type.Write([.. Enumerable.Range(0, N * K).Select(_ => random.NextSingle() * 2 - 1)], bytes);
        float[] xs = [.. Enumerable.Range(0, M * K).Select(_ => random.NextSingle() * 2 - 1)];
        long split4 = 4L * 4 * M * N, holdings = backend.MeasurementHoldings(M, N, K);
        long reserve = Idrak.Abstraction.Devices.Cpu.CpuBackend.HostReserve(backend.MemoryReserve);
        long room = holdings + split4 + (16L << 20);
        var counts = new CandidateCounts();
        bool autotune = VulkanBackend.Autotune;
        string? cacheFile = VulkanBackend.TuningCacheFile;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-host-room-large-{Environment.ProcessId}.tsv");
        try
        {
            VulkanBackend.Autotune = true;
            VulkanBackend.TuningCacheFile = cache;
            using var weight = Tensor.Stored(type, bytes, [N, K], device);
            using var x = Tensor.From(xs, [M, K], device);
            using var y = Tensor.Empty([M, N], device);
            int Measured(Func<long>? host, out long took)
            {
                counts.Clear();
                backend.ForgetTuning();
                backend.ReleaseCachedMemory();
                Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = host;
                long before = backend.GetMemoryUsage().InUse;
                backend.ResetPeakMemoryUsage();
                using (Telemetry.Subscribe(counts))
                {
                    backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, M, N, K);
                    backend.Synchronize();
                }

                took = backend.GetMemoryUsage().Peak - before;
                Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = null;
                return counts.Largest("ProductRoute");
            }

            int own = Measured(null, out long ownTook);
            if (own == 0)
            {
                Skip($"the product measured nothing on {device} (one lane offered)");
            }

            int small = Measured(() => reserve + room, out long smallTook);
            Check(small < own, $"on a host of {room >> 20} MiB of room the splits in 8 are left out: {small} candidates timed, {own} with the host's own reading");
            Check(smallTook <= room, $"the measurement took {smallTook >> 20} MiB past what was in use, within the room of {room >> 20} MiB ({ownTook >> 20} MiB with the host's own)");
            Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"    {device}: room {room >> 20} MiB (holdings {holdings >> 20} MiB, a split in 4's partial sums {split4 >> 20} MiB): {small} of {own} candidates timed, {smallTook >> 20} MiB taken ({ownTook >> 20} MiB with every candidate)"));
        }
        finally
        {
            Idrak.Abstraction.Devices.Cpu.CpuBackend.HostAvailableForTests = null;
            VulkanBackend.Autotune = autotune;
            VulkanBackend.TuningCacheFile = cacheFile;
            backend.ForgetTuning();
            File.Delete(cache);
        }
    }

    // The most candidates a measurement of each operation timed (TuningCompleted), outermost ones.
    private sealed class CandidateCounts : ITelemetryHook
    {
        private readonly Dictionary<string, int> _largest = new(StringComparer.Ordinal);

        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public int Largest(string operation) => _largest.GetValueOrDefault(operation);

        public void Clear() => _largest.Clear();

        public void OnTuning(in TuningCompleted e)
        {
            if (!e.Nested)
            {
                _largest[e.Operation] = Math.Max(Largest(e.Operation), e.Candidates);
            }
        }
    }

    // A prompt measurement's room (VulkanBackend.KeepWithinRoom): candidate 1 first (its own bytes past any room), 2 to 5
    // over splits whose partial sums take 300, 600, 1200 and 2400 units, 6 none; a room of 1000 keeps 1, 2, 3 and 6 in order
    // and leaves 4 and 5 out; with the measurement's own 500 on top, 3 is left out too; a room of 0 keeps the first and
    // those of no partial sums.
    private static void PromptSplitsWithinRoom()
    {
        long[] sums = [0, 0, 300, 600, 1200, 2400, 0];
        long Bytes(int c) => sums[c] + (c == 1 ? 5000 : 0);
        var (kept, left) = VulkanBackend.KeepWithinRoom([1, 2, 3, 4, 5, 6], Bytes, 0, 1000);
        Check(kept.SequenceEqual([1, 2, 3, 6]) && left.SequenceEqual([4, 5]), $"a room of 1000: kept {string.Join(" ", kept)}, left out {string.Join(" ", left)}");
        var (held, past) = VulkanBackend.KeepWithinRoom([1, 2, 3, 4, 6], Bytes, 500, 1000);
        Check(held.SequenceEqual([1, 2, 6]) && past.SequenceEqual([3, 4]), $"the measurement's 500 on top: 3's 600 no longer fits: kept {string.Join(" ", held)}, left out {string.Join(" ", past)}");
        var (none, all) = VulkanBackend.KeepWithinRoom([1, 2, 6, 3], Bytes, 0, 0);
        Check(none.SequenceEqual([1, 6]) && all.SequenceEqual([2, 3]), $"a room of 0: the first and those of no partial sums kept: {string.Join(" ", none)}, left out {string.Join(" ", all)}");
    }

    internal static readonly (string Name, Action<Device> Run)[] VulkanDescribedGroup =
    [
        ("vulkan linear attention: the device's fused kernels (rule additive and delta, gate none, per-head and per-key-channel; a prompt in chunks with its state carried, a token alone by the recurrence) and its short causal convolution with the carry against the float64 reference over the random configurations and a Gated DeltaNet head of 16 heads of 128, within the float32 bound, the device's own kernels seen to run; the fused time against the composed path's", VulkanLinearAttention),
        ("vulkan described: a prompt lane whose pipeline the driver refuses (the wide int8 lane, refused by injection: IDRAK_VULKAN_REFUSE_KERNELS) is left out of the prompt measurement, which chooses among the other lanes, and a stored choice of it is withdrawn and chosen again among the rest under the same key; each product's rows within the gate of the forms its lanes take x as (one int8 digit a block for a scaled integer block type, by default) of float64's, nothing thrown, the refusal named", VulkanRefusedWideLane),
        ("vulkan described: a stored product's prompt measurement builds its candidates' pipelines side by side before their first runs, only for kernels its runs dispatch (as built inside the runs, one after another, with IDRAK_VULKAN_HIDE=tune.prebuild), the product within float32's rounding of float64's either way", VulkanPrebuiltCandidates),
        ("vulkan described: a stored weight placed on the device (Backend.StoredPlaced) builds its type's prompt candidates' kernels ahead, only kernels its prompt measurement's runs then dispatch, none built again by the measurement; nothing ahead inside a span that holds the measurements or with IDRAK_VULKAN_HIDE=prebuild.load; the product within float32's rounding of float64's", VulkanPromptAhead),
        ("vulkan described: a prompt measurement leaves out the splits of k whose partial sums pass the room the device has (VulkanBackend.KeepWithinRoom: a split's partial sums with what the measurement holds, against the memory budget less the reserve): those that fit kept in order, the first (the whole of k) always", d => { CpuOnly(d); PromptSplitsWithinRoom(); }),
        ("vulkan described: on a device whose storages are mapped into the process, a prompt measurement bounds its room by the host's too (CpuBackend.HostAvailable less the reserve): with the host short its splits of k are left out (fewer candidates timed), with the host's own reading they are timed; the results agree with the CPU either way", PromptSplitsWithinHostRoom),
        ("vulkan described: on a host of little room (a small machine's, CpuBackend.HostAvailableForTests), a large prompt product's measurement leaves out the splits whose partial sums with the measurement's own holdings pass the room, and the device memory it takes stays within it", PromptMeasurementWithinHostRoom),
        ("vulkan described: x's int8 digits (1, 2 and 3 a value; chunk sums of 32, of 16, none) equal the host's rounding bit for bit (each block's scale and inverse by exact division, a zero block, values from 1e-6 to 1e3)", VulkanXDigits),
        ("vulkan described: the rows lane reads a type's small int8 tables from workgroup memory only where they are its reader's only tables (IQ4_NL and IQ4_XS so; IQ1_S, whose codebook's places are a workgroup table, as its other lanes, as every type without register tables), the numbers the same either way", VulkanRowsReaders),
        ("vulkan described: every built-in type's rows (a table stored as the type, gathered through the described reader: rows of whole words and of any byte) equal the CPU's read of them", VulkanDescribedRows),
        ("vulkan described: every built-in type the device reads gives float64's stored product over the CPU's read of its rows (4 rows of x by 16 rows of the type, 256 values each or a whole pattern: each place of the rows lane and of its factored form (each chunk's factors once) within float32's rounding of the terms' magnitudes, the measured product within the proof's 0.04 of the outputs' rms; integer codes of 8 bits and more over values past ±1, so a 64-bit integer's high word and a code's every field count)", VulkanDescribedProducts),
        ("vulkan described: the reader's reads at a run-time position (Int8At, Int8InRun over runs of 32 or 16 values, ScaleProductAt, MinProductAt: fields placed by the description's arithmetic, listed places through their narrow table) equal its reads at each compile-time position bit for bit, every built-in type, blocks of whole words and of any byte", VulkanDescribedAt),
        ("vulkan described: an experts' lane whose pipeline the driver refuses (cooperative_matrix2's int8 lane over one expert's rows, refused by injection: IDRAK_VULKAN_REFUSE_KERNELS) is left out of the experts' measurement, which chooses among the other lanes, and a stored choice of it is withdrawn and chosen again among the rest under the same key; each row within the type's gate of the float64 product, nothing thrown, the refusal named", VulkanRefusedExpertLane),
        ("vulkan described: every lane of the stored experts' products (each prompt lane over one expert's rows: the tiles, the term lane, the integer-dot tile, int8 matrices, cooperative_matrix2's int8 lane) is within the type's gate of the float64 product of the decoded weights (each row by its expert's), an expert of no rows among them, every built-in type the device reads (the gate of the forms its lanes take x as: one int8 digit a block for a scaled integer block type, by default)", VulkanExpertLanes),
        ("vulkan described: the cooperative_matrix2 float16 prompt lane (k whole and in splits) of every built-in type with a float16 reading is within 1e-5 of the terms' magnitudes of the float64 product of x as the lane rounds it (float16 terms in each row's power of two) and within the type's gate of x as it is; rows and columns past whole tiles, an outlier row and a tiny row", VulkanCoop2HalfLane),
        ("vulkan described: the cooperative_matrix2 int8 and float16 prompt lanes staged ahead (the int8 lane over one and two tiles of x's rows, the float16 lane; k whole and in splits) give the bits of the lanes they stage, every built-in type they read (codes that are their own int8s as stored among them where coop2bytes is enabled), the int8 lane staged ahead by 16-byte loads too (coop2quads) its covering form (coop2cover: W's blocks that are not whole 16-byte words by the 16-byte words that cover them) and its wide form (coop2wide: two tiles of W's rows over two of x's, x in one stage); patterns of one and of several steps, rows and columns past whole tiles (W of 72 rows and of 73, whose rows' bytes may end inside a 16-byte word), an outlier row and a tiny row", VulkanCoop2PipedLanes),
    ];

    // The cooperative_matrix2 lanes staged ahead (VulkanKernels.Coop2Piped.cs) against the lanes they stage: each staged way
    // and the unstaged way of its form and splits (the int8 lane over the other tile where its own is not offered: an int8
    // product's sums are the same integers whatever its tile) over the same x and W, every output the same bits. Where the
    // int8 lanes run here and coop2bytes is enabled, a type whose codes are their own int8s as stored takes them too; where
    // coop2quads is enabled, the int8 lane staged ahead by 16-byte loads is offered for a type of several steps a pattern block and
    // for one of one step; where coop2cover is too, its covering form for a type whose pattern block is not whole 16-byte words.
    internal static void VulkanCoop2PipedLanes(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        var random = new Random(41);
        var ran = new List<string>();
        int int8Types = 0, byteTypes = 0, quadsSeveral = 0, quadsOne = 0, covering = 0;
        // W of 72 rows and of 73: every type's rows' bytes end on a 16-byte word at 72 (the covering form's own kernel runs),
        // some end inside one at 73 (the lane by 16-byte loads runs in its place, its last 16-byte word past the storage).
        const int M = 67;
        foreach (int N in (ReadOnlySpan<int>)[72, 73])
        {
            foreach (var type in BuiltInTypes.All.Types)
            {
                if (backend.ReaderOf(type.Description) is not { } reader)
                {
                    continue;
                }

                int k = (768 + reader.PatternValues - 1) / reader.PatternValues * reader.PatternValues;
                var lanes = backend.Coop2LanesForTests(type.Description, k);
                if (!lanes.Any(l => l.Piped))
                {
                    continue;
                }

                if (lanes.Any(l => l.Piped && l.Form < 3))
                {
                    int8Types++;
                    byteTypes += reader.CodeBytes is not null ? 1 : 0;
                }

                if (lanes.Any(l => l.Quads))
                {
                    quadsSeveral += reader.PatternValues > XDigitFormat.Block ? 1 : 0;
                    quadsOne += reader.PatternValues == XDigitFormat.Block ? 1 : 0;
                }

                if (lanes.Any(l => l.Cover))
                {
                    Check(reader.PatternBytes % 16 != 0, $"{type.Name}: the covering form offered for a pattern block of whole 16-byte words ({reader.PatternBytes} bytes)");
                    covering++;
                }

                var xs = new float[M * k];
                for (int i = 0; i < xs.Length; i++)
                {
                    int row = i / k;
                    xs[i] = (float)(random.NextDouble() * 2 - 1) * (row == 1 && i % k % 70 == 7 ? 1000f : row == 2 ? 1e-6f : 1f);
                }

                long bytes = type.ByteCount((long)N * k);
                var stored = new byte[(bytes + 3) / 4 * 4];
                if (type.Unwritable is null)
                {
                    var values = new float[N * k];
                    for (int i = 0; i < values.Length; i++)
                    {
                        values[i] = (float)(random.NextDouble() * 2 - 1);
                    }

                    type.Write(values, stored.AsSpan(0, (int)bytes));
                }
                else
                {
                    random.NextBytes(stored.AsSpan(0, (int)bytes));
                }

                var made = new List<Storage>();
                try
                {
                    var xV = backend.Allocate(xs.Length, zeroed: false);
                    made.Add(xV);
                    backend.Upload(xs, xV);
                    var wV = backend.Allocate(type, (long)N * k, zeroed: false);
                    made.Add(wV);
                    backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), wV);
                    var yV = backend.Allocate(M * N, zeroed: true);
                    made.Add(yV);
                    float[] Run(int way, string what)
                    {
                        backend.Upload(new float[M * N], yV);
                        Check(backend.StoredProductWay(way, xV, wV, yV, M, N, k) is not null, $"{type.Name}: {what} ran");
                        var got = new float[M * N];
                        backend.Download(yV, got);
                        return got;
                    }

                    int pairs = 0;
                    foreach (var (way, form, piped, quads, cover, wide, splits) in lanes)
                    {
                        if (!piped)
                        {
                            continue;
                        }

                        string what = $"the {(form == 3 ? "float16 lane" : $"int8 lane over {form} tile{(form == 1 ? "" : "s")} of x's rows")} staged ahead{(quads ? " by 16-byte loads" : "")}{(cover ? ", W's blocks by the 16-byte words that cover them" : "")}{(wide ? ", two tiles of W's rows, x in one stage" : "")}, k in {splits}";
                        var unstaged = lanes.Where(l => !l.Piped && l.Splits == splits && (l.Form == form || form < 3 && l.Form < 3)).OrderBy(l => l.Form == form ? 0 : 1).ToArray();
                        Check(unstaged.Length > 0, $"{type.Name}: {what}: no unstaged lane of its form and splits offered");
                        if (unstaged.Length == 0)
                        {
                            continue;
                        }

                        var want = Run(unstaged[0].Way, $"the lane {what} stages");
                        var got = Run(way, what);
                        int differ = 0;
                        for (int i = 0; i < got.Length; i++)
                        {
                            differ += BitConverter.SingleToInt32Bits(got[i]) != BitConverter.SingleToInt32Bits(want[i]) ? 1 : 0;
                        }

                        Check(differ == 0, $"{type.Name}: {what} differs from the unstaged lane in {differ} of {got.Length} outputs");
                        pairs++;
                    }

                    ran.Add($"{type.Name}/{N} ({pairs})");
                }
                finally
                {
                    foreach (var s in made)
                    {
                        s.Release();
                    }
                }
            }
        }

        if (ran.Count == 0)
        {
            Skip($"{device}: no cooperative_matrix2 lane staged ahead here (no workgroup-scope int8 or float16 shape, or IDRAK_VULKAN_HIDE coop2 or coop2piped)");
        }

        if (int8Types > 0 && backend.Has(VulkanFeatures.Coop2Bytes))
        {
            Check(byteTypes > 0, $"{device}: the int8 lanes staged ahead ran for {int8Types} types, none of them one whose codes are their own int8s as stored (coop2bytes enabled)");
        }

        if (int8Types > 0 && backend.Has(VulkanFeatures.Coop2Quads))
        {
            Check(quadsSeveral > 0 && quadsOne > 0, $"{device}: the int8 lane staged ahead by 16-byte loads ran for {quadsSeveral} types of several steps a pattern block and {quadsOne} of one (coop2quads enabled; both expected)");
        }

        if (int8Types > 0 && backend.Has(VulkanFeatures.Coop2Quads | VulkanFeatures.Coop2Cover))
        {
            Check(covering > 0, $"{device}: the covering form of the int8 lane staged ahead by 16-byte loads ran for no type (coop2cover enabled; Q8_0's 34-byte blocks, Q4_0's 18 expected)");
        }

        Console.WriteLine($"    {device}: the staged lanes gave their lanes' bits for {ran.Count} types (staged ways each): {string.Join(", ", ran)}");
    }

    // A fresh backend of the device measures a prompt shape of a stored type from nothing (no choice known, no file): its
    // candidates' pipelines built side by side before their first runs (counted), every pipeline the measurement built one
    // of a kernel its runs dispatched (no other built), the product within float32's rounding of float64's over the CPU's
    // read of the weight; with IDRAK_VULKAN_HIDE=tune.prebuild (BuildsInFirstRuns) another type's measurement builds none
    // side by side, its pipelines again only its runs' kernels.
    // A fresh backend whose wide int8 prompt lane's pipeline is refused (VulkanBackend.RefuseKernels, read as a backend
    // starts) measures a Q4_K prompt shape from nothing: no error out of the product, each of whose rows is float64's within
    // the gate of the forms its lanes take x as (LaneGate: one int8 digit a block by default), the refusal among the
    // backend's, the measured choice another lane. Then the wide lane stored as the shape's choice (as a process where it
    // built leaves it): the product withdraws it, measures the rest under the same key and stores another lane, again
    // within that gate of float64's and nothing thrown.
    internal static void VulkanRefusedWideLane(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            Skip($"Vulkan's own refusals (not on {device})");
            return;
        }

        var type = Idrak.Types.Q4_K.Type;
        const int M = 128, N = 256, K = 512;
        var shared = (VulkanBackend)device.Backend;
        if (shared.Coop2WideNameForTests(type.Description) is not { } wide || !shared.PromptLanesForTests(type.Description, K).Contains(VulkanBackend.Coop2WideLaneForTests))
        {
            Skip($"{device}: no wide int8 prompt lane at {M}x{K}->{N} (no cooperative_matrix2 int8 lane here, or its workgroup memory with the device's reserve passes the device's)");
            return;
        }

        var injected = VulkanBackend.RefuseKernels;
        VulkanBackend.RefuseKernels = [wide];
        var backend = VulkanBackend.CreateSeparate(device.Ordinal, preferMapped: true);
        var random = new Random(59);
        var made = new List<Storage>();
        try
        {
            VulkanBackend.TuningCacheFile = null;                              // no choice read or written
            backend.ForgetTuning();
            var values = Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            long bytes = type.ByteCount((long)N * K);
            var stored = new byte[(bytes + 3) / 4 * 4];
            type.Write(values, stored.AsSpan(0, (int)bytes));
            var x = Enumerable.Range(0, M * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            var w = new double[(long)N * K];
            type.Read(stored.AsSpan(0, (int)bytes), w);
            var weight = backend.Allocate(type, (long)N * K, zeroed: false);
            var xs = backend.Allocate(M * K, zeroed: false);
            var y = backend.Allocate(M * N, zeroed: true);
            made.AddRange([weight, xs, y]);
            backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), weight);
            backend.Upload(x, xs);
            var want = new double[M * N];
            for (int r = 0; r < M; r++)
            {
                for (int c = 0; c < N; c++)
                {
                    for (int j = 0; j < K; j++)
                    {
                        want[r * N + c] += (double)x[r * K + j] * w[(long)c * K + j];
                    }
                }
            }

            // The product run once (y cleared first): what it threw, if anything, and its worst row's relative error against
            // float64's, against the gate of the forms its lanes may take x as (LaneGate).
            double gate = LaneGate(type.Description);
            (Exception? Thrown, double Worst) Run()
            {
                backend.Upload(new float[M * N], y);
                Exception? thrown = null;
                try
                {
                    backend.StoredMatMul(xs, weight, y, M, N, K);
                }
                catch (Exception e)
                {
                    thrown = e;
                }

                var got = new float[M * N];
                backend.Download(y, got);
                double worst = 0;
                for (int r = 0; r < M; r++)
                {
                    double err2 = 0, exact2 = 0;
                    for (int c = 0; c < N; c++)
                    {
                        double e = want[r * N + c];
                        err2 += (got[r * N + c] - e) * (got[r * N + c] - e);
                        exact2 += e * e;
                    }

                    worst = Math.Max(worst, exact2 > 0 ? Math.Sqrt(err2 / exact2) : err2 > 0 ? double.PositiveInfinity : 0);
                }

                return (thrown, worst);
            }

            var (thrown, worst) = Run();
            Check(thrown is null, $"{device}: the product with the wide lane refused threw {thrown?.GetType().Name}: {thrown?.Message}");
            Check(worst <= gate, $"{device}: the measured product's rows within the lanes' gate of float64's ({worst:E2}, the gate {gate:E2})");
            Check(backend.RefusedKernels.Any(refusal => refusal.Kernel == wide), $"{device}: {wide} among the refused kernels ({string.Join(", ", backend.RefusedKernels.Select(refusal => refusal.Kernel))})");
            var choice = backend.PromptChoiceForTests(type.Description, M, N, K);
            Check(choice is int chosen && (chosen & 0xFF) != VulkanBackend.Coop2WideLaneForTests, $"{device}: the measured choice ({choice?.ToString() ?? "none"}) a lane other than the refused wide one");

            // The wide lane as the stored choice: withdrawn at its run, the rest measured under the same key.
            Check(backend.StorePromptChoiceForTests(type.Description, M, N, K, VulkanBackend.Coop2WideLaneForTests), $"{device}: the wide lane stored as the shape's choice");
            long measured = backend.Measurements;
            (thrown, worst) = Run();
            Check(thrown is null, $"{device}: the product with the refused wide lane as its stored choice threw {thrown?.GetType().Name}: {thrown?.Message}");
            Check(worst <= gate, $"{device}: the product's rows after the stored lane's withdrawal within the lanes' gate of float64's ({worst:E2}, the gate {gate:E2})");
            var again = backend.PromptChoiceForTests(type.Description, M, N, K);
            Check(again is int rechosen && (rechosen & 0xFF) != VulkanBackend.Coop2WideLaneForTests && backend.Measurements > measured,
                $"{device}: the stored wide choice withdrawn and the shape measured again among the rest (choice {again?.ToString() ?? "none"}, {backend.Measurements - measured} measurements)");
            Console.WriteLine($"    {device}: {wide} refused; the prompt measured among the others (choice {choice}), the stored wide choice withdrawn and measured again (choice {again}); each product as float64's");
        }
        finally
        {
            foreach (var storage in made)
            {
                storage.Release();
            }

            VulkanBackend.RefuseKernels = injected;
            VulkanBackend.UseDefaultTuningCacheFile();
            backend.Dispose();
        }
    }

    internal static void VulkanPrebuiltCandidates(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            Skip($"Vulkan's own measurement (not on {device})");
            return;
        }

        bool inRuns = VulkanBackend.BuildsInFirstRuns;
        var backend = VulkanBackend.CreateSeparate(device.Ordinal, preferMapped: true);
        var random = new Random(53);
        int measuredTypes = 0;
        try
        {
            VulkanBackend.TuningCacheFile = null;                              // no choice read or written
            foreach (var (type, sideBySide) in new[] { (Idrak.Types.Q4_K.Type, true), (Idrak.Types.Q8_0.Type, false) })
            {
                if (backend.ReaderOf(type.Description) is null)
                {
                    continue;
                }

                const int M = 16, N = 64, K = 512;                             // more rows than a decoding step's: every candidate's first run whole
                var values = Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
                long bytes = type.ByteCount((long)N * K);
                var stored = new byte[(bytes + 3) / 4 * 4];
                type.Write(values, stored.AsSpan(0, (int)bytes));
                var x = Enumerable.Range(0, M * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
                var w = new double[(long)N * K];
                type.Read(stored.AsSpan(0, (int)bytes), w);
                var (want, magnitude) = (new double[M * N], new double[M * N]);
                for (int r = 0; r < M; r++)
                {
                    for (int c = 0; c < N; c++)
                    {
                        for (int j = 0; j < K; j++)
                        {
                            double term = (double)x[r * K + j] * w[(long)c * K + j];
                            want[r * N + c] += term;
                            magnitude[r * N + c] += Math.Abs(term);
                        }
                    }
                }

                VulkanBackend.BuildsInFirstRuns = !sideBySide;
                backend.ForgetTuning();                                        // nothing known: the shape is measured
                var weight = backend.Allocate(type, (long)N * K, zeroed: false);
                var xs = backend.Allocate(M * K, zeroed: false);
                var y = backend.Allocate(M * N, zeroed: true);
                try
                {
                    backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), weight);
                    backend.Upload(x, xs);
                    int builtBefore = backend.BuiltKernelsForTests.Count;
                    long prebuilt = backend.PrebuiltPipelines, measured = backend.Measurements;
                    var dispatched = new List<string>();
                    backend.DispatchedKernel = name =>
                    {
                        lock (dispatched)
                        {
                            dispatched.Add(name);
                        }
                    };
                    backend.StoredMatMul(xs, weight, y, M, N, K);
                    backend.DispatchedKernel = null;
                    var got = new float[M * N];
                    backend.Download(y, got);
                    string[] built = [.. backend.BuiltKernelsForTests.Skip(builtBefore)];
                    string[] extra = [.. built.Where(name => !dispatched.Contains(name)).Distinct()];
                    long sideBySideBuilt = backend.PrebuiltPipelines - prebuilt;
                    if (backend.Measurements == measured)
                    {
                        continue;                                              // one lane here: nothing measured
                    }

                    measuredTypes++;
                    Check(extra.Length == 0, $"{device} {type.Name}: every pipeline built for a kernel the runs dispatched ({string.Join(", ", extra)} not dispatched)");
                    Check(sideBySide ? sideBySideBuilt >= 2 : sideBySideBuilt == 0,
                        $"{device} {type.Name}: {sideBySideBuilt} of {built.Length} pipelines built side by side ({(sideBySide ? "side by side" : "tune.prebuild hidden")})");
                    double worst = 0;
                    for (int i = 0; i < got.Length; i++)
                    {
                        worst = Math.Max(worst, Math.Abs(got[i] - want[i]) / (magnitude[i] + 1e-30));
                    }

                    Check(worst <= 1e-3, $"{device} {type.Name}: the product within float32's rounding of float64's ({worst:E2} of the terms' magnitude)");
                    Console.WriteLine($"    {device} {type.Name}: {built.Length} pipelines built by the measurement, {sideBySideBuilt} side by side{(sideBySide ? "" : " (tune.prebuild hidden)")}");
                }
                finally
                {
                    weight.Release();
                    xs.Release();
                    y.Release();
                }
            }

            Check(measuredTypes > 0, $"{device}: a prompt shape was measured");
        }
        finally
        {
            VulkanBackend.BuildsInFirstRuns = inRuns;
            VulkanBackend.UseDefaultTuningCacheFile();
            backend.Dispose();
        }
    }

    // A fresh backend of the device: a stored Q4_K weight placed (StoredPlaced, as Tensor.Stored calls it) builds nothing
    // ahead with prebuild.load hidden or inside a span holding the measurements, then, placed again, its type's prompt
    // candidates' kernels ahead (counted); the prompt measurement that follows dispatches every kernel built ahead and builds
    // none of them again, the product within float32's rounding of float64's over the CPU's read of the weight.
    internal static void VulkanPromptAhead(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            Skip($"Vulkan's own builds (not on {device})");
            return;
        }

        bool ahead = VulkanBackend.BuildsAhead;
        var backend = VulkanBackend.CreateSeparate(device.Ordinal, preferMapped: true);
        var random = new Random(59);
        try
        {
            VulkanBackend.TuningCacheFile = null;                              // no choice read or written
            var type = Idrak.Types.Q4_K.Type;
            if (backend.ReaderOf(type.Description) is null)
            {
                Skip($"{device}: no Q4_K reader here");
                return;
            }

            const int M = 16, N = 64, K = 512;
            var values = Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            long bytes = type.ByteCount((long)N * K);
            var stored = new byte[(bytes + 3) / 4 * 4];
            type.Write(values, stored.AsSpan(0, (int)bytes));
            var x = Enumerable.Range(0, M * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            var w = new double[(long)N * K];
            type.Read(stored.AsSpan(0, (int)bytes), w);
            var (want, magnitude) = (new double[M * N], new double[M * N]);
            for (int r = 0; r < M; r++)
            {
                for (int c = 0; c < N; c++)
                {
                    for (int j = 0; j < K; j++)
                    {
                        double term = (double)x[r * K + j] * w[(long)c * K + j];
                        want[r * N + c] += term;
                        magnitude[r * N + c] += Math.Abs(term);
                    }
                }
            }

            backend.ForgetTuning();
            var weight = backend.Allocate(type, (long)N * K, zeroed: false);
            var xs = backend.Allocate(M * K, zeroed: false);
            var y = backend.Allocate(M * N, zeroed: true);
            try
            {
                backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), weight);
                backend.Upload(x, xs);
                VulkanBackend.BuildsAhead = false;
                backend.StoredPlaced(weight, [N, K]);
                using (backend.HoldMeasurements())
                {
                    VulkanBackend.BuildsAhead = true;
                    backend.StoredPlaced(weight, [N, K]);
                }

                backend.WaitBuildsAheadForTests();
                Check(backend.PipelinesBuiltAhead == 0, $"{device}: nothing built ahead with prebuild.load hidden or inside a hold ({backend.PipelinesBuiltAhead})");

                int before = backend.BuiltKernelsForTests.Count;
                backend.StoredPlaced(weight, [N, K]);
                backend.WaitBuildsAheadForTests();
                string[] builtAhead = [.. backend.BuiltKernelsForTests.Skip(before)];
                Check(backend.PipelinesBuiltAhead >= 2 && builtAhead.Length == backend.PipelinesBuiltAhead,
                    $"{device}: the prompt candidates' kernels built ahead ({backend.PipelinesBuiltAhead}: {string.Join(", ", builtAhead)})");

                int afterAhead = backend.BuiltKernelsForTests.Count;
                long measured = backend.Measurements;
                var dispatched = new List<string>();
                backend.DispatchedKernel = name =>
                {
                    lock (dispatched)
                    {
                        dispatched.Add(name);
                    }
                };
                backend.StoredMatMul(xs, weight, y, M, N, K);
                backend.DispatchedKernel = null;
                var got = new float[M * N];
                backend.Download(y, got);
                string[] builtAfter = [.. backend.BuiltKernelsForTests.Skip(afterAhead)];
                Check(backend.Measurements > measured, $"{device}: the prompt shape was measured");
                Check(builtAhead.All(dispatched.Contains), $"{device}: every kernel built ahead dispatched by the measurement's runs ({string.Join(", ", builtAhead.Where(n => !dispatched.Contains(n)))} not)");
                Check(!builtAfter.Any(builtAhead.Contains), $"{device}: none built again by the measurement ({string.Join(", ", builtAfter.Where(builtAhead.Contains))})");
                double worst = 0;
                for (int i = 0; i < got.Length; i++)
                {
                    worst = Math.Max(worst, Math.Abs(got[i] - want[i]) / (magnitude[i] + 1e-30));
                }

                Check(worst <= 1e-3, $"{device}: the product within float32's rounding of float64's ({worst:E2} of the terms' magnitude)");
                Console.WriteLine($"    {device} {type.Name}: {builtAhead.Length} pipelines built ahead, {builtAfter.Length} by the measurement");
            }
            finally
            {
                weight.Release();
                xs.Release();
                y.Release();
            }
        }
        finally
        {
            VulkanBackend.BuildsAhead = ahead;
            VulkanBackend.UseDefaultTuningCacheFile();
            backend.Dispose();
        }
    }

    internal static void VulkanCoop2HalfLane(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        var random = new Random(37);
        var ran = new List<string>();
        const int M = 67, N = 72;
        foreach (var type in BuiltInTypes.All.Types)
        {
            if (backend.ReaderOf(type.Description) is not { Half: { } half } reader)
            {
                continue;
            }

            int k = (768 + reader.PatternValues - 1) / reader.PatternValues * reader.PatternValues;
            var ways = backend.Coop2HalfWaysForTests(type.Description, k);
            if (ways.Length == 0)
            {
                continue;
            }

            var xs = new float[M * k];
            for (int i = 0; i < xs.Length; i++)
            {
                int row = i / k;
                xs[i] = (float)(random.NextDouble() * 2 - 1) * (row == 1 && i % k % 70 == 7 ? 1000f : row == 2 ? 1e-6f : 1f);
            }

            // x as the lane takes it: each row in the power of two that puts its largest magnitude in [2^14, 2^15), its
            // float16 terms (each the rest rounded to nearest even), scaled back.
            var taken = new double[xs.Length];
            for (int r = 0; r < M; r++)
            {
                float most = 0f;
                for (int j = 0; j < k; j++)
                {
                    most = MathF.Max(most, MathF.Abs(xs[r * k + j]));
                }

                int exponent = (int)((BitConverter.SingleToUInt32Bits(most) >> 23) & 0xFF);
                float scale = exponent is 0 or 255 ? 1f : BitConverter.UInt32BitsToSingle((uint)Math.Clamp(268 - Math.Max(exponent, 1), 1, 254) << 23);
                for (int j = 0; j < k; j++)
                {
                    float rest = xs[r * k + j] * scale;
                    double value = 0;
                    for (int t = 0; t < half.XTerms; t++)
                    {
                        float term = (float)(System.Half)rest;
                        value += term;
                        rest -= term;
                    }

                    taken[r * k + j] = value / scale;
                }
            }

            long bytes = type.ByteCount((long)N * k);
            var stored = new byte[(bytes + 3) / 4 * 4];
            if (type.Unwritable is null)
            {
                var values = new float[N * k];
                for (int i = 0; i < values.Length; i++)
                {
                    values[i] = (float)(random.NextDouble() * 2 - 1);
                }

                type.Write(values, stored.AsSpan(0, (int)bytes));
            }
            else
            {
                random.NextBytes(stored.AsSpan(0, (int)bytes));
            }

            var w = new double[(long)N * k];
            type.Read(stored.AsSpan(0, (int)bytes), w);
            var (rounded, magnitude, exact) = (new double[M * N], new double[M * N], new double[M * N]);
            for (int r = 0; r < M; r++)
            {
                for (int c = 0; c < N; c++)
                {
                    double sum = 0, size = 0, whole = 0;
                    for (int j = 0; j < k; j++)
                    {
                        double weight = w[(long)c * k + j];
                        sum += taken[r * k + j] * weight;
                        size += Math.Abs(taken[r * k + j] * weight);
                        whole += xs[r * k + j] * weight;
                    }

                    (rounded[r * N + c], magnitude[r * N + c], exact[r * N + c]) = (sum, size, whole);
                }
            }

            var made = new List<Storage>();
            try
            {
                var xV = backend.Allocate(xs.Length, zeroed: false);
                made.Add(xV);
                backend.Upload(xs, xV);
                var wV = backend.Allocate(type, (long)N * k, zeroed: false);
                made.Add(wV);
                backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), wV);
                var yV = backend.Allocate(M * N, zeroed: true);
                made.Add(yV);
                double gate = ProductPrecision.Gate(type.Description);
                var got = new float[M * N];
                foreach (var (way, splits) in ways)
                {
                    backend.Upload(new float[M * N], yV);
                    string what = $"{type.Name}: the float16 lane, k in {splits}";
                    Check(backend.StoredProductWay(way, xV, wV, yV, M, N, k) is not null, $"{what}: it ran");
                    backend.Download(yV, got);
                    double agree = 0, worst = 0;
                    for (int r = 0; r < M; r++)
                    {
                        double err2 = 0, exact2 = 0;
                        for (int c = 0; c < N; c++)
                        {
                            int i = r * N + c;
                            agree = Math.Max(agree, float.IsFinite(got[i]) ? Math.Abs(got[i] - rounded[i]) / Math.Max(magnitude[i], double.Epsilon) : double.PositiveInfinity);
                            err2 += (got[i] - exact[i]) * (got[i] - exact[i]);
                            exact2 += exact[i] * exact[i];
                        }

                        worst = Math.Max(worst, exact2 > 0 ? Math.Sqrt(err2 / exact2) : err2 > 0 ? double.PositiveInfinity : 0);
                    }

                    Check(agree <= 1e-5, $"{what}: {agree:E2} of the terms' magnitudes off the float64 product of x as the lane rounds it");
                    Check(worst <= gate, $"{what}: a row's relative error {worst:E2} against the float64 product of x as it is (the gate {gate:E2})");
                }

                ran.Add($"{type.Name} ({ways.Length})");
            }
            finally
            {
                foreach (var s in made)
                {
                    s.Release();
                }
            }
        }

        if (ran.Count == 0)
        {
            Skip($"{device}: no cooperative_matrix2 float16 lane here (no workgroup-scope float16 shape, or IDRAK_VULKAN_HIDE coop2, float16 or coop2half)");
        }

        Console.WriteLine($"    {device}: the float16 lane ran for {ran.Count} types (ways each): {string.Join(", ", ran)}");
    }

    // A fresh backend whose experts' cooperative_matrix2 int8 lane is refused (VulkanBackend.RefuseKernels, read as a
    // backend starts) measures Q4_K experts' products from nothing: nothing thrown, every row within the type's gate of the
    // float64 product, the refusal among the backend's, the measured choice another lane. Then that lane stored as the
    // shape's choice (as a process where it built leaves it): the products withdraw it, measure the rest under the same
    // key and store another lane, again within the gate and nothing thrown.
    internal static void VulkanRefusedExpertLane(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            Skip($"Vulkan's own refusals (not on {device})");
            return;
        }

        var type = Idrak.Types.Q4_K.Type;
        const int Experts = 3, Rows = 40, Most = 27, N = 72, K = 512;
        int[] offsets = [0, 13, 13, 40];
        var shared = (VulkanBackend)device.Backend;
        int[] lanes = shared.ExpertLanesForTests(type.Description, K);
        if (shared.ExpertCoop2NameForTests(type.Description) is not { } refusedName || lanes.Length < 2 || !lanes.Contains(VulkanBackend.Coop2LaneForTests))
        {
            Skip($"{device}: no cooperative_matrix2 int8 lane among the experts' lanes at depth {K} ({lanes.Length} lanes)");
            return;
        }

        var injected = VulkanBackend.RefuseKernels;
        VulkanBackend.RefuseKernels = [refusedName];
        var backend = VulkanBackend.CreateSeparate(device.Ordinal, preferMapped: true);
        var random = new Random(61);
        var made = new List<Storage>();
        try
        {
            VulkanBackend.TuningCacheFile = null;                              // no choice read or written
            backend.ForgetTuning();
            var xs = Enumerable.Range(0, Rows * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            var xV = backend.Allocate(xs.Length, zeroed: false);
            made.Add(xV);
            backend.Upload(xs, xV);
            var offV = backend.Allocate(Idrak.Abstraction.Types.I32.Type, offsets.Length, zeroed: false);
            made.Add(offV);
            backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(offsets.AsSpan()), offV);
            var weightsV = new Storage[Experts];
            var exact = new double[Rows * N];
            for (int e = 0; e < Experts; e++)
            {
                long bytes = type.ByteCount((long)N * K);
                var stored = new byte[(bytes + 3) / 4 * 4];
                type.Write(Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray(), stored.AsSpan(0, (int)bytes));
                weightsV[e] = backend.Allocate(type, (long)N * K, zeroed: false);
                made.Add(weightsV[e]);
                backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), weightsV[e]);
                var w = new double[(long)N * K];
                type.Read(stored.AsSpan(0, (int)bytes), w);
                for (int r = offsets[e]; r < offsets[e + 1]; r++)
                {
                    for (int c = 0; c < N; c++)
                    {
                        double sum = 0;
                        for (int j = 0; j < K; j++)
                        {
                            sum += xs[r * K + j] * w[(long)c * K + j];
                        }

                        exact[r * N + c] = sum;
                    }
                }
            }

            var yV = backend.Allocate(Rows * N, zeroed: true);
            made.Add(yV);
            double gate = ProductPrecision.Gate(type.Description);

            // The experts' products run once (y cleared first): what they threw, if anything, and the worst row's relative
            // error against the float64 product.
            (Exception? Thrown, double Worst) Run()
            {
                backend.Upload(new float[Rows * N], yV);
                Exception? thrown = null;
                try
                {
                    backend.ExpertStoredMatMul(xV, offV, weightsV, yV, Rows, Most, K, N);
                }
                catch (Exception e)
                {
                    thrown = e;
                }

                var got = new float[Rows * N];
                backend.Download(yV, got);
                double worst = 0;
                for (int r = 0; r < Rows; r++)
                {
                    double err2 = 0, exact2 = 0;
                    for (int c = 0; c < N; c++)
                    {
                        double d = got[r * N + c] - exact[r * N + c];
                        (err2, exact2) = (err2 + d * d, exact2 + exact[r * N + c] * exact[r * N + c]);
                    }

                    worst = Math.Max(worst, exact2 > 0 ? Math.Sqrt(err2 / exact2) : err2 > 0 ? double.PositiveInfinity : 0);
                }

                return (thrown, worst);
            }

            var (thrown, worst) = Run();
            Check(thrown is null, $"{device}: the experts' products with {refusedName} refused threw {thrown?.GetType().Name}: {thrown?.Message}");
            Check(worst <= gate, $"{device}: the measured experts' products: a row's relative error {worst:E2} against the float64 product (the gate {gate:E2})");
            Check(backend.RefusedKernels.Any(refusal => refusal.Kernel == refusedName), $"{device}: {refusedName} among the refused kernels ({string.Join(", ", backend.RefusedKernels.Select(refusal => refusal.Kernel))})");
            var choice = backend.ExpertsChoiceForTests(type.Description, Most, N, K, Experts);
            Check(choice is int chosen && (chosen & 0xFF) != VulkanBackend.Coop2LaneForTests, $"{device}: the measured choice ({choice?.ToString() ?? "none"}) a lane other than the refused one");

            // The refused lane as the stored choice: withdrawn at its run, the rest measured under the same key.
            Check(backend.StoreExpertsChoiceForTests(type.Description, Most, N, K, Experts, VulkanBackend.Coop2LaneForTests), $"{device}: the refused lane stored as the shape's choice");
            long measured = backend.Measurements;
            (thrown, worst) = Run();
            Check(thrown is null, $"{device}: the experts' products with the refused lane as their stored choice threw {thrown?.GetType().Name}: {thrown?.Message}");
            Check(worst <= gate, $"{device}: the experts' products after the stored lane's withdrawal: a row's relative error {worst:E2} against the float64 product (the gate {gate:E2})");
            var again = backend.ExpertsChoiceForTests(type.Description, Most, N, K, Experts);
            Check(again is int rechosen && (rechosen & 0xFF) != VulkanBackend.Coop2LaneForTests && backend.Measurements > measured,
                $"{device}: the stored choice withdrawn and the shape measured again among the rest (choice {again?.ToString() ?? "none"}, {backend.Measurements - measured} measurements)");
            Console.WriteLine($"    {device}: {refusedName} refused; the experts measured among the others (choice {choice}), the stored choice withdrawn and measured again (choice {again}); each row within the gate");
        }
        finally
        {
            foreach (var storage in made)
            {
                storage.Release();
            }

            VulkanBackend.RefuseKernels = injected;
            VulkanBackend.UseDefaultTuningCacheFile();
            backend.Dispose();
        }
    }

    // The gate of the forms a type's lanes may take x as: its int8 digits' (ProductPrecision.Gate with XForm.Int8Blocks: one
    // digit a block by default) where it is a scaled integer block type, beside the share's every other form takes.
    private static double LaneGate(TypeDescription description) =>
        Math.Max(ProductPrecision.Gate(description), ProductPrecision.IntegerBlocks(description) ? ProductPrecision.Gate(description, XForm.Int8Blocks) : 0);

    internal static void VulkanExpertLanes(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        
        var random = new Random(31);
        var ran = new List<string>();
        const int Experts = 3, Rows = 40, Most = 27, N = 72;
        int[] offsets = [0, 13, 13, 40];
        foreach (var type in BuiltInTypes.All.Types)
        {
            if (backend.ReaderOf(type.Description) is not { } reader)
            {
                continue;
            }

            int k = (512 + reader.PatternValues - 1) / reader.PatternValues * reader.PatternValues;
            int ways = backend.ExpertWays(type.Description, k);
            if (ways == 0)
            {
                continue;
            }

            var xs = new float[Rows * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            var made = new List<Storage>();
            Storage Made(Storage s)
            {
                made.Add(s);
                return s;
            }

            try
            {
                var xV = Made(backend.Allocate(xs.Length, zeroed: false));
                backend.Upload(xs, xV);
                var offsetWords = System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(offsets.AsSpan());
                var offV = Made(backend.Allocate(Idrak.Abstraction.Types.I32.Type, offsets.Length, zeroed: false));
                backend.Upload(offsetWords, offV);
                var weightsV = new Storage[Experts];
                var exact = new double[Rows * N];
                for (int e = 0; e < Experts; e++)
                {
                    long bytes = type.ByteCount((long)N * k);
                    var stored = new byte[(bytes + 3) / 4 * 4];
                    if (type.Unwritable is null)
                    {
                        var values = new float[N * k];
                        for (int i = 0; i < values.Length; i++)
                        {
                            values[i] = (float)(random.NextDouble() * 2 - 1);
                        }

                        type.Write(values, stored.AsSpan(0, (int)bytes));
                    }
                    else
                    {
                        random.NextBytes(stored.AsSpan(0, (int)bytes));
                    }

                    var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan());
                    weightsV[e] = Made(backend.Allocate(type, (long)N * k, zeroed: false));
                    backend.Upload(words, weightsV[e]);
                    var w = new double[(long)N * k];
                    type.Read(stored.AsSpan(0, (int)bytes), w);
                    for (int r = offsets[e]; r < offsets[e + 1]; r++)
                    {
                        for (int c = 0; c < N; c++)
                        {
                            double sum = 0;
                            for (int j = 0; j < k; j++)
                            {
                                sum += xs[r * k + j] * w[(long)c * k + j];
                            }

                            exact[r * N + c] = sum;
                        }
                    }
                }

                var yV = Made(backend.Allocate(Rows * N, zeroed: true));
                double gate = LaneGate(type.Description);
                var got = new float[Rows * N];
                for (int way = 0; way < ways; way++)
                {
                    backend.Upload(new float[Rows * N], yV);
                    string? name = backend.ExpertWay(way, xV, offV, weightsV, yV, Rows, Most, k, N);
                    Check(name is not null, $"{type.Name}: expert lane {way} of {ways} ran");
                    backend.Download(yV, got);
                    double worst = 0;
                    for (int r = 0; r < Rows; r++)
                    {
                        double err2 = 0, exact2 = 0;
                        for (int c = 0; c < N; c++)
                        {
                            double e = exact[r * N + c];
                            if (!double.IsFinite(e) || Math.Abs(e) > 1e30)
                            {
                                continue;
                            }

                            err2 += (got[r * N + c] - e) * (got[r * N + c] - e);
                            exact2 += e * e;
                        }

                        worst = Math.Max(worst, exact2 > 0 ? Math.Sqrt(err2 / exact2) : err2 > 0 ? double.PositiveInfinity : 0);
                    }

                    Check(worst <= gate, $"{type.Name}: expert lane {way} ({name}): a row's relative error {worst:E2} against the float64 product (the gate {gate:E2})");
                }

                ran.Add($"{type.Name} ({ways})");
            }
            finally
            {
                foreach (var s in made)
                {
                    s.Release();
                }
            }
        }

        Console.WriteLine($"    {device}: experts' lanes run for {ran.Count} types (lanes each): {string.Join(", ", ran)}");
    }

    internal static void VulkanDescribedAt(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        var random = new Random(29);
        var compared = new List<string>();
        foreach (var type in BuiltInTypes.All.Types)
        {
            if (type.Native == NativeKind.Float32 || backend.ReaderOf(type.Description) is not { } reader)
            {
                continue;
            }

            bool int8 = reader.Narrow is not null, scales = !reader.Wide && reader.ScaleStep > 0, mins = !reader.Wide && reader.MinStep > 0;
            if (!int8 && !scales && !mins)
            {
                continue;
            }

            // Blocks of a row starting a byte past a word where the pattern block is not whole words (every byte offset met).
            const int Blocks = 12;
            int values = reader.PatternValues;
            int shift = reader.PatternBytes % 4 == 0 ? 0 : 1;
            var k = new KernelBuilder($"described_at_{type.Description.KeyNumber:x8}", 64);
            var (w, exact, got) = (k.Buffer("w"), k.Buffer("exact"), k.Buffer("got"));
            var tables = reader.Tables(k, k.LocalX, 64);
            var places = reader.PlaceTables(k, k.LocalX, 64);
            k.For(k.GlobalX, k.Int(Blocks), b =>
            {
                var start = (b * reader.PatternBytes + shift).AsUInt();
                DescribedWords Words() => new(k, i => w.UInt(i), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(reader.PatternBytes - 1))) >> 2).AsInt());
                var block = new DescribedBlock(reader, Words(), tables, places);
                for (int u = 0; u < values; u++)
                {
                    var at = (b * values + u) * 4;
                    if (int8)
                    {
                        exact[at] = block.Int8(u)!.Value.Code.AsFloat();
                        exact[at + 3] = block.Int8(u)!.Value.Code.AsFloat();
                    }

                    if (scales)
                    {
                        exact[at + 1] = block.ScaleProduct(u)!.Value;
                    }

                    if (mins)
                    {
                        exact[at + 2] = block.MinProduct(u)!.Value;
                    }
                }

                k.For(k.Int(0), k.Int(values), 1, u =>
                {
                    var runtime = new DescribedBlock(reader, Words(), tables, places);
                    var at = (b * values + u) * 4;
                    if (int8)
                    {
                        got[at] = runtime.Int8At(u)!.Value.Code.AsFloat();
                    }

                    if (scales)
                    {
                        got[at + 1] = runtime.ScaleProductAt(u)!.Value;
                    }

                    if (mins)
                    {
                        got[at + 2] = runtime.MinProductAt(u)!.Value;
                    }
                });

                // The int8s a run at a time (its first known as the kernel is made, its value at run time).
                int run = values % 32 == 0 ? 32 : 16;
                for (int first = 0; int8 && first < values; first += run)
                {
                    int from = first;
                    k.For(k.Int(0), k.Int(run), 1, r =>
                    {
                        var runtime = new DescribedBlock(reader, Words(), tables, places);
                        got[(b * values + from + r) * 4 + 3] = runtime.Int8InRun(r, from, run)!.Value.Code.AsFloat();
                    });
                }
            }, k.GridStrideX);
            var built = k.Build();
            var kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes) { DefaultSubgroupSize = true };

            long bytes = (long)Blocks * reader.PatternBytes + shift;
            var stored = new byte[(bytes + 3) / 4 * 4];
            random.NextBytes(stored);
            var outputs = new float[Blocks * values * 4];
            Storage[] made = [backend.Allocate(stored.Length / 4, zeroed: false), backend.Allocate(outputs.Length, zeroed: true), backend.Allocate(outputs.Length, zeroed: true)];
            try
            {
                backend.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan()), made[0]);
                kernel.Dispatch(backend, 1, 1, 1, made, []);
                var (expected, read) = (new float[outputs.Length], new float[outputs.Length]);
                backend.Download(made[1], expected);
                backend.Download(made[2], read);
                int differs = 0, first = -1;
                for (int i = 0; i < read.Length; i++)
                {
                    if (BitConverter.SingleToUInt32Bits(read[i]) != BitConverter.SingleToUInt32Bits(expected[i]) && differs++ == 0)
                    {
                        first = i;
                    }
                }

                Check(differs == 0, differs == 0 ? "" : $"{type.Name}: {differs} reads differ, the first value {first / 4 % values} of block {first / 4 / values} ({(first % 4) switch { 0 => "int8", 1 => "scales' product", 2 => "minimums' product", _ => "int8 of a run" }}): {BitConverter.SingleToUInt32Bits(read[first]):x8} against {BitConverter.SingleToUInt32Bits(expected[first]):x8}");
            }
            finally
            {
                foreach (var s in made)
                {
                    s.Release();
                }
            }

            compared.Add($"{type.Name} ({string.Join("+", new[] { int8 ? "int8" : null, scales ? "scales" : null, mins ? "mins" : null }.Where(s => s is not null))})");
        }

        Console.WriteLine($"    {device}: {compared.Count} types' run-time reads compared: {string.Join(", ", compared)}");
    }

    internal static void VulkanRowsReaders(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // the plans are the host's: once
        }

        var shared = new List<string>();
        var kept = new List<string>();                                       // register tables beside a workgroup table of their own
        foreach (var type in BuiltInTypes.All.Types)
        {
            var plan = VulkanTypePlan.Of(type.Description);
            if (plan.Reader is not { } reader)
            {
                continue;
            }

            var rows = plan.RowsReader!;
            bool shares = reader.RegisterTables && reader.TableWords.Length == 0;
            Check(VulkanTypePlan.SharesTables(reader) == shares, $"{type.Name}: SharesTables");
            if (shares)
            {
                shared.Add(type.Name);
                Check(!rows.RegisterTables && rows.TableWords.Length > 0 && !ReferenceEquals(rows, reader), $"{type.Name}: its small tables among the rows lane's workgroup tables");
            }
            else
            {
                Check(ReferenceEquals(rows, reader), $"{type.Name}: the rows lane reads as the other lanes ({reader.TableWords.Length} table words, register tables {reader.RegisterTables})");
                if (reader.RegisterTables)
                {
                    kept.Add(type.Name);
                }
            }
        }

        Console.WriteLine($"    the rows lane shares its small tables: {string.Join(", ", shared)}; keeps them in registers beside a workgroup table: {string.Join(", ", kept)}");
        Check(shared.Contains("iq4_nl") && shared.Contains("iq4_xs") && !shared.Contains("iq1_s") && kept.Contains("iq1_s"),
            $"the types whose rows lane shares its small tables: {string.Join(", ", shared)}; keeps them beside a workgroup table: {string.Join(", ", kept)}");
        var iq1 = VulkanTypePlan.Of(BuiltInTypes.All.Types.Single(t => t.Name == "iq1_s").Description);
        Check(iq1.Reader is { RegisterTables: true, TableWords.Length: > 0 }, "iq1_s: a workgroup table (the codebook's places) and register tables");
    }

    // VulkanDescribedProducts: every built-in type the device reads, its stored product of the proof's shape against
    // float64's product over the CPU's read of the same stored bytes. The rows lane reads x exactly at each place (bound: float32's rounding of the terms'
    // magnitudes, Σ|x·w| over the CPU's read of the weight); the measured product may round x (bound: the proof's 0.04 of the
    // outputs' rms). One driver read float8_e5m2's mantissa wrong and turned int64's two words into wrong numbers, which
    // only the device proof caught before.
    internal static void VulkanDescribedProducts(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            Skip($"Vulkan's own lanes (not on {device})");
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        var cpu = Device.Cpu.Backend;
        var random = new Random(29);
        int types = 0, places = 0;
        var failures = new List<string>();
        foreach (var type in BuiltInTypes.All.Types)
        {
            var reader = backend.ReaderOf(type.Description);
            if (type.Native == NativeKind.Float32 || reader is null)
            {
                continue;
            }

            const int M = 4, N = 16;
            int k = reader.PatternValues * Math.Max(1, (256 + reader.PatternValues - 1) / reader.PatternValues);
            var d = type.Description;
            bool integers = d is { Values: 1, Scales: null or [], Mins: null or [] } && d.Code.Kind == NumberKind.Integer && d.Code.Bits >= 8;
            long bytes = type.ByteCount((long)N * k);
            var stored = new byte[(bytes + 3) / 4 * 4];
            if (type.Unwritable is null)
            {
                var values = new float[N * k];
                for (int i = 0; i < values.Length; i++)
                {
                    values[i] = !integers ? (float)(random.NextDouble() * 2 - 1)
                        : d.Code.Signed ? random.Next(-50, 51) : random.Next(0, 101);
                }

                type.Write(values, stored.AsSpan(0, (int)bytes));
            }
            else
            {
                random.NextBytes(stored.AsSpan(0, (int)bytes));
            }

            var x = Enumerable.Range(0, M * k).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan());
            var rows = Enumerable.Range(0, N).ToArray();
            Storage[] made = [backend.Allocate(type, (long)N * k, zeroed: false), backend.Allocate(M * k, zeroed: false), backend.Allocate(M * N, zeroed: true),
                cpu.Allocate(type, (long)N * k, zeroed: false), cpu.Allocate(M * k, zeroed: false), cpu.Allocate(M * N, zeroed: true),
                cpu.Allocate(Idrak.Abstraction.Types.I32.Type, N, zeroed: false), cpu.Allocate(N * k, zeroed: true)];
            try
            {
                backend.Upload(words, made[0]);
                backend.Upload(x, made[1]);
                cpu.Upload(words, made[3]);
                cpu.Upload(x, made[4]);
                cpu.Upload(System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(rows.AsSpan()), made[6]);
                cpu.Gather(made[3], made[6], made[7], N, k, N);                // the weight's values as the CPU reads them
                var w = new float[N * k];
                cpu.Download(made[7], w);
                // The reference: float64's Σ x·w over the CPU's read of the weight (the CPU's own product may round x).
                var want = new float[M * N];
                var magnitude = new double[M * N];
                for (int r = 0; r < M; r++)
                {
                    for (int c = 0; c < N; c++)
                    {
                        double sum = 0, size = 0;
                        for (int j = 0; j < k; j++)
                        {
                            double term = (double)x[r * k + j] * w[c * k + j];
                            sum += term;
                            size += Math.Abs(term);
                        }

                        (want[r * N + c], magnitude[r * N + c]) = ((float)sum, size);
                    }
                }

                double rms = Math.Sqrt(want.Where(float.IsFinite).Select(v => (double)v * v).DefaultIfEmpty(0).Average());
                string? Wrong(float[] values, Func<int, double> bound)
                {
                    for (int i = 0; i < values.Length; i++)
                    {
                        bool same = !float.IsFinite(want[i]) ? float.IsNaN(want[i]) ? float.IsNaN(values[i]) : values[i] == want[i]
                            : Math.Abs((double)values[i] - want[i]) <= bound(i);
                        if (!same)
                        {
                            return string.Create(System.Globalization.CultureInfo.InvariantCulture, $"element {i} is {values[i]:R}, the CPU's {want[i]:R} (bound {bound(i):G3})");
                        }
                    }

                    return null;
                }

                var got = new float[M * N];
                for (int g = 0; g < VulkanBackend.GroupedPlaces; g++)              // the rows lane's places, then its factored form's
                {
                    if (!backend.StoredRowsLane(g, made[1], made[0], made[2], M, N, k))
                    {
                        continue;
                    }

                    backend.Download(made[2], got);
                    places++;
                    if (Wrong(got, i => 3e-5 * magnitude[i] + 1e-30) is { } why)
                    {
                        failures.Add($"{type.Name} at place {g}: {why}");
                    }
                }

                backend.StoredMatMul(made[1], made[0], made[2], M, N, k);
                backend.Download(made[2], got);
                if (Wrong(got, _ => 0.04 * rms) is { } measured)
                {
                    failures.Add($"{type.Name} measured: {measured}");
                }

                types++;
            }
            finally
            {
                foreach (var st in made)
                {
                    st.Release();
                }
            }
        }

        Check(failures.Count == 0, $"{failures.Count} stored products differ from float64's: {string.Join("; ", failures.Take(8))}");
        Console.WriteLine($"    {device}: {types} types' stored products, {places} rows lane places, as float64's");
    }

    internal static void VulkanDescribedRows(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        var cpu = Device.Cpu.Backend;
        var random = new Random(23);
        var read = new List<string>();
        foreach (var type in BuiltInTypes.All.Types)
        {
            var reader = backend.ReaderOf(type.Description);
            if (type.Native == NativeKind.Float32 || reader is null)
            {
                if (type.Native != NativeKind.Float32)
                {
                    Console.WriteLine($"    {device}: {type.Name} not read: {VulkanTypePlan.Of(type.Description).ReaderReason ?? $"its reader takes {VulkanTypePlan.Of(type.Description).Reader!.TableWords.Length} table words, needs {VulkanTypePlan.Of(type.Description).Reader!.Needs}; the device's shared memory {backend.Limits.SharedBytes} bytes"}");
                }

                continue;
            }

            foreach (int dim in (int[])[reader.PatternValues * 2, Math.Max(256, reader.PatternValues)])
            {
                const int Vocabulary = 13, Count = 9;
                long bytes = type.ByteCount((long)Vocabulary * dim);
                var stored = new byte[(bytes + 3) / 4 * 4];
                if (type.Unwritable is null)
                {
                    var values = new float[Vocabulary * dim];
                    for (int i = 0; i < values.Length; i++)
                    {
                        values[i] = (float)(random.NextDouble() * 2 - 1);
                    }

                    type.Write(values, stored.AsSpan(0, (int)bytes));
                }
                else
                {
                    random.NextBytes(stored.AsSpan(0, (int)bytes));
                }

                var ids = Enumerable.Range(0, Count).Select(_ => random.Next(Vocabulary)).ToArray();
                var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(stored.AsSpan());
                var idWords = System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(ids.AsSpan());
                Storage[] made = [backend.Allocate(type, Vocabulary * dim, zeroed: false), backend.Allocate(Idrak.Abstraction.Types.I32.Type, Count, zeroed: false), backend.Allocate(Count * dim, zeroed: true),
                    cpu.Allocate(type, Vocabulary * dim, zeroed: false), cpu.Allocate(Idrak.Abstraction.Types.I32.Type, Count, zeroed: false), cpu.Allocate(Count * dim, zeroed: true)];
                try
                {
                    backend.Upload(words, made[0]);
                    backend.Upload(idWords, made[1]);
                    cpu.Upload(words, made[3]);
                    cpu.Upload(idWords, made[4]);
                    long hostCalls = backend.HostCalls;
                    backend.Gather(made[0], made[1], made[2], Count, dim, Vocabulary);
                    cpu.Gather(made[3], made[4], made[5], Count, dim, Vocabulary);
                    var got = new float[Count * dim];
                    var expected = new float[Count * dim];
                    backend.Download(made[2], got);
                    cpu.Download(made[5], expected);
                    Check(backend.HostCalls == hostCalls, $"{type.Name} {dim}: gathered on the device");
                    double rms = Math.Sqrt(expected.Where(float.IsFinite).Select(v => (double)v * v).DefaultIfEmpty(0).Average());
                    int differs = 0, first = -1;
                    for (int i = 0; i < got.Length; i++)
                    {
                        bool same = float.IsNaN(expected[i]) ? float.IsNaN(got[i]) : float.IsInfinity(expected[i]) ? got[i] == expected[i]
                            : Math.Abs(got[i] - expected[i]) <= 1e-6 * Math.Max(rms, Math.Abs(expected[i]));
                        if (!same && differs++ == 0)
                        {
                            first = i;
                        }
                    }

                    Check(differs == 0, differs == 0 ? "" : $"{type.Name} {dim}: {differs} values differ, the first at {first}: {got[first]} against {expected[first]}");
                }
                finally
                {
                    foreach (var s in made)
                    {
                        s.Release();
                    }
                }
            }

            read.Add(reader.Narrow is { Lanes: true } narrow && backend.Has(VulkanFeatures.Dot) ? $"{type.Name} (integer lanes from {narrow.Digits} digit{(narrow.Digits == 1 ? "" : "s")})" : type.Name);
        }

        Console.WriteLine($"    {device}: {read.Count} types read: {string.Join(", ", read)}");
    }

    internal static void VulkanXDigits(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        const int Rows = 5, Cols = 256;
        var random = new Random(17);
        var x = new float[Rows * Cols];
        for (int i = 0; i < x.Length; i++)
        {
            int row = i / Cols, j = i % Cols;
            float scale = row switch { 0 => 1f, 1 => 1e-6f, 2 => 1000f, 3 => j < 64 ? 0f : 0.37f, _ => MathF.Pow(10f, (float)random.NextDouble() * 6 - 3) };
            x[i] = (float)(random.NextDouble() * 2 - 1) * scale;
        }

        x[2 * Cols + 5] = 127f;                                             // a block whose largest is 127 exactly (scale 1)
        var input = backend.Allocate(x.Length, zeroed: false);
        try
        {
            backend.Upload(x, input);
            foreach (int digits in (int[])[1, 2, 3])
            {
                foreach (int chunk in (int[])[32, 16, 0])
                {
                    var format = new XDigitFormat(digits, chunk);
                    var codes = backend.Allocate((int)format.DigitWords(Rows, Cols), zeroed: true);
                    var scales = backend.Allocate((int)format.ScaleCount(Rows, Cols), zeroed: true);
                    var sums = chunk > 0 ? backend.Allocate((int)format.SumCount(Rows, Cols), zeroed: true) : null;
                    try
                    {
                        Check(backend.XDigits(input, codes, scales, sums, Rows, Cols, format), $"{format}: the kernel runs");
                        var gotCodes = new float[codes.Length];
                        var gotScales = new float[scales.Length];
                        var gotSums = new float[sums?.Length ?? 0];
                        backend.Download(codes, gotCodes);
                        backend.Download(scales, gotScales);
                        if (sums is not null)
                        {
                            backend.Download(sums, gotSums);
                        }

                        var (hostCodes, hostScales, hostSums) = HostDigits(x, Rows, Cols, digits, chunk);
                        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(gotCodes.AsSpan()).ToArray();
                        int codeDiffers = Enumerable.Range(0, hostCodes.Length).Count(i => (sbyte)bytes[i] != hostCodes[i]);
                        int scaleDiffers = Enumerable.Range(0, hostScales.Length).Count(i => BitConverter.SingleToUInt32Bits(gotScales[i]) != BitConverter.SingleToUInt32Bits(hostScales[i]));
                        int sumDiffers = Enumerable.Range(0, hostSums.Length).Count(i => BitConverter.SingleToUInt32Bits(gotSums[i]) != BitConverter.SingleToUInt32Bits(hostSums[i]));
                        Check(codeDiffers == 0 && scaleDiffers == 0 && sumDiffers == 0,
                            $"{format}: {codeDiffers} digits, {scaleDiffers} scales, {sumDiffers} sums differ from the host's");
                    }
                    finally
                    {
                        codes.Release();
                        scales.Release();
                        sums?.Release();
                    }
                }
            }
        }
        finally
        {
            input.Release();
        }
    }

    // The host's rounding of x into int8 digits (the proof's own, DeviceProof.RoundedOnHost): each block of 32 its scale
    // largest / 127 and inverse 127 / largest, each digit rint within ±127, each next the rest times 254; chunk sums from the
    // last digit's down, d + sum / 254.
    private static (sbyte[] Codes, float[] Scales, float[] Sums) HostDigits(float[] x, int rows, int cols, int digits, int chunk)
    {
        int values = rows * cols, blocks = cols / 32, chunks = chunk > 0 ? cols / chunk : 0;
        var codes = new sbyte[digits * values];
        var scales = new float[rows * blocks];
        var sums = new float[rows * chunks];
        var digitSums = new int[digits];
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocks; b++)
            {
                float most = 0f;
                for (int j = 32 * b; j < 32 * b + 32; j++)
                {
                    most = MathF.Max(most, MathF.Abs(x[r * cols + j]));
                }

                float inverse = most == 0f ? 0f : 127f / most;
                scales[r * blocks + b] = most / 127f;
                for (int j = 32 * b; j < 32 * b + 32; j++)
                {
                    float rest = x[r * cols + j] * inverse;
                    for (int d = 0; d < digits; d++)
                    {
                        float digit = Math.Clamp(MathF.Round(rest, MidpointRounding.ToEven), -127f, 127f);
                        codes[d * values + r * cols + j] = (sbyte)digit;
                        rest = (rest - digit) * 254f;
                    }
                }
            }

            for (int c = 0; c < chunks; c++)
            {
                Array.Clear(digitSums);
                for (int j = c * chunk; j < (c + 1) * chunk; j++)
                {
                    for (int d = 0; d < digits; d++)
                    {
                        digitSums[d] += codes[d * values + r * cols + j];
                    }
                }

                float sum = digitSums[digits - 1];
                for (int d = digits - 2; d >= 0; d--)
                {
                    sum = digitSums[d] + sum / 254f;
                }

                sums[r * chunks + c] = sum;
            }
        }

        return (codes, scales, sums);
    }
}
