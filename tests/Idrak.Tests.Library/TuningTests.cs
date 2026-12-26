// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Abstraction.Diagnostics;
using Idrak.Gpu;
using Idrak.Gpu.Cuda;
using Idrak.Layers;

// Card-dependent choices (k splits, kernel, tile) are measured on the device in use, not taken from one card's benchmarks.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] TuningGroup =
    [
        ("tuning: candidates are compared by their median time, so a lucky timing does not win and a close one ties (re-timed head to head); a single winner is timed again and kept only if it wins twice (noisy short prompt products)", TuneMedians),
        ("tuning: every candidate within 3% of the fastest is a tie, whatever its launches, re-timed head to head (A B B A) and the faster wins, neither the formula's choice, the earliest nor the fewest launches; a single pick that comes within 3% of the formula's choice when timed again ties with it, re-timed so too; a choice refused as made on a busy device is measured again (IDRAK_TUNE_BUSY), at most three attempts; a lane's own L1/shared split is given to its launches and restored after", TuneTies),
        ("tuning: a tie set that leaves out the formula's choice is confirmed head to head against it where the formula's median comes within TuneTiming.FormulaBand (10%) of the set's winner: the faster kept, the formula's choice joining the set handed back for the real pass; past the band, without confirmation or without a formula's choice, the set alone as before", TuneFormulaBand),
        ("tuning: a measurement's rounds stop once settled within their own spread (TuneRounds: each median's interval from its samples' order statistics at ComputeResources.TuningConfidence, every candidate inside or outside the 3 % tie band whatever the others' within theirs; a head to head once every other lane is slower than its leader so) or once the timed rounds pass ComputeResources.TuningRoundsShare of the budget, at an even round, never a fixed count: quiet candidates apart settle at the fewest rounds the confidence allows, ones within the noise of the band take every round, a confidence of 1 takes every round, the settings checked", TuneRoundsSettle),
        ("tuning: a prompt's tie is re-timed inside the real pass: its lanes take the uses in turns A B B A, each use timed as the pass's segment it starts, segments the device did not run queued taken again, and the faster wins; a set the pass does not repeat, or whose segments never count, keeps the winner of the head to head where it was measured", TuneTiesInPass),
        ("tuning: the CPU's tie (CpuChoices.Pick: within 3 %, re-timed head to head over the candidates' own runs) is re-timed again inside the real pass on the host's clock (CpuRetimes): its lanes take the uses in turns, each use timed as the pass's segment it starts, a measurement inside a segment takes it again, and the lane faster in the pass wins by any amount; IDRAK_CPU_HIDE=retime.pass keeps the head to head's winner; a product's tie, its code in the record, is taken in turns by every weight of its shape and each reads the decision; the thread of a pass whose ties were forgotten undecided holds nothing after; a decided tie keeps marking the pass until every tie is decided, so a tie used at one place a pass goes unused while the others are used and takes the head to head's winner in the first pass (not a sample a pass over every run), and a prompt pass's end closes the latest segment (a sample holds none of the work after the pass); two ties asked at one point (CpuRetimes.GroupPoint: a grouped pass's choices) each take samples that hold the group's whole work, one set sampling while the other runs its standing lane, and each decides by its own lane's cost", CpuTiesInPass),
        ("tuning: a decoding step's tie is re-timed inside the real decoding step: one set at a time, its lanes take whole chunks in turns A B B A, each chunk a recording made with that lane (the epoch moving where the lane changes), two halves a chunk, and the lane of the least median step time wins by any amount, after every lane's chunks (no look before the chunks backwards); each set's chunks, time and ending kept for the log; a set the latest recording did not ask keeps what it has; a prompt's tie is re-timed so over whole prompt passes (a pass a sample, each lane's passes forwards then backwards, twice)", TuneTiesInStep),
        ("tuning: a decoding step's set whose step time jumps inside it (a device leaving a low clock state after an idle gap) starts its chunks over: StepRetimes.Drift (each chunk its faster half, the most one lane's two chunks lie apart) past ComputeResources.StepDrift restarts the set, at most ComputeResources.StepRestarts times, and the lanes are decided on chunks of one speed (the composition that won on the jump loses to the faster fused pass); with no restarts the jump decides; an even drift and a chunk's slow half restart nothing; the settings refuse values out of range", TuneStepDrift),
        ("tuning: the kernel generators' digest in the CUDA and HIP tuning identities (TuningCache.GeneratorDigest): the same in every call and every run of a build, made from the generators' code (CpuCode: each reached method's IL with its tokens taken as what they name: no token value, address or time stamp), another for another set of generators, and LibraryBuild names it beside the main kernels' hash, so an uncommitted build whose per-type kernels changed reads no choice measured with the others", TuneGeneratorDigest),
        ("tuning: the Vulkan kernel generators' digest in the kernel choices' prefix (VulkanBackend.GeneratorDigest: 16 hex digits, the same in every call, another set of generators another), and the shared cache file keeps a device's kernel choices for IDRAK_VULKAN_TUNING_KEEP builds (the running build's and the newest others by their latest line; lines from before fingerprints count as one build), other devices' lines and the runtime's choices as they are", TuneVulkanBuilds),
        ("tuning: CUDA's decoding attention split counts (CudaBackend.DecodeSplitCounts): the powers of two and their halves up to the limit, then the counts whose blocks give every SM one block and two (8 heads' blocks a split on 70 SMs: 9 and 18) where within the limit and not among them, placed after the others; none added where they are there already (30 SMs: 4 and 8) or past the limit", TuneDecodeSplitCounts),
        ("tuning: a few rows' wide form against its route's other lanes (CudaBackend.WideAgainst): the wide lane at the winner's split where the winner is a rows, direct or generation lane and that lane is offered, none for another lane or a split not offered; IDRAK_CUDA_HIDE's sizes.wide read by its name alone", TuneWideAgainst),
        ("tuning: on CUDA a candidate whose memory does not fit the device is skipped (said to the telemetry), the others measured and their choice kept in this process only; none fitting, the formula's choice unmeasured, never an error for the caller", TuneCandidatesThatFit),
        ("tuning: on CUDA a candidate whose memory fits its first run but not as a replayed measurement times it (beside the operands' rotated copies) is skipped as it is timed (said to the telemetry), the others measured and their choice kept in this process only; none fitting, the formula's choice unmeasured, never an error for the caller", TuneReplayedCandidatesThatFit),
        ("tuning: on CUDA a prompt's measurement keeps none of its candidates' split partials: a candidate's larger block is the measurement's alone, given back when it ends; a decoding step's and a run's partials are kept as before", TunePartialsNotKept),
        ("tuning: a few rows' stored product takes a measured neighbour's choice (CudaBackend.FewRowsWithin: the counts of 2 to 8 rows within ComputeResources.TuningNeighbourOctaves, the nearest first, one row neither lending nor borrowing, none at a reach of 0); IDRAK_CUDA_HIDE's rows.lend read by its name alone", TuneFewRowsLend),
        ("tuning: CUDA's replayed measurements settle the clocks once (CudaBackend.ReplayWarm): one after a pause past the busy window settles them over TuneTiming.WarmMinMs and windows that agree, one right after another replays each graph once; IDRAK_CUDA_HIDE's settle.each, read by its name alone, settles one right after another over the short warm-up as before", TuneReplayWarm),
        ("tuning: a tie the pass or step cannot tell apart or cannot time ends in bounded time: lanes equal by construction decided over their samples; a set whose samples are all taken but never timed decided with what it has (TieRetime.Exhausted), not held for good; one no pass can time (the CPU's, used only on threads whose pass is not timed) closed on its measurement's winner at the pass's end, its choice kept and no fill held open; a pass's or a decoding step's tie undecided past ComputeResources.RetimeLimit (IDRAK_RETIME_LIMIT_S) closed on its first lane", TuneTiesBounded),
        ("tuning: inner choices first in the decoding step (StepRetimes): a choice the step asks only on one lane of the active set (a composition's group and products' route, opened before the fused pass's tie) takes the chunks first, the active set held on that lane; then the held set's chunks start over: a composition that loses to the fused pass with the replay's misranked inner winners wins once they are decided in the step; a set opened as no inner choice (a lane's own setting, CUDA's IsLaneKey) waits its turn; and a decoding step's tie widened by ComputeResources.StepTieBand (every lane within it of the replay's winner)", TuneInnerFirst),
        ("tuning: whole prompt passes re-time a tie only where they can tell its lanes apart (paired rounds: each round's lanes over its mean, so a drift of the passes cancels; a lane 10 % faster in every round under a ±20 % drift wins, rounds that straddle within the 3 % give up): a set whose share of a pass (its use's time from the measurement, its uses in the pass it opened in) puts the 3 % a tie may differ by below the clean passes' spread goes to its uses' segments at that pass's end, and one whose first round's lanes are closer than each lane's own passes gives up for segments; one the passes can tell apart goes on", WholePassesTellApart),
        ("tuning: candidates are timed in pairs with the formula's choice, so a drifting clock does not move the choice (the 151936-column head kept 2-4% slower splits under a rising clock); decoding-sized products are timed with a cold L2 cache", TuneDrift),
        ("tuning: a clock that rises part way through a measurement does not move the choice (ratios of pairs with the formula's choice), and the warm-up stops soon on a settled GPU, waits out a clock ramp and is bounded", GemvSelection),
        ("tuning: a device's warm-up (TuneTiming.DeviceWarm: windows of 50 ms agreeing within 2 %, at least two, at most 2 s) waits out a clock that holds part way up its ramp and then rises (an APU's after idling), which a measurement's own settle (25 ms of 5 ms windows within 3 %) takes for settled; it stops after two windows on a steady clock and at its cap on one that never settles", TuningDeviceWarm),
        ("tuning: the cache file of measured choices round-trips and is ignored when the GPU, driver, library build or format differs; drivers and builds run in turn each keep their own section (the most recently used first, the least recently used left out past ComputeResources.TuningBuildsKept), and a file of the older format is read and written again", TuningCacheFile),
        ("tuning: a tie a process left open in the cache file (OpenTies) is re-opened by CUDA and Vulkan at its choice's first use, no new measurement, its winner standing, each re-opening counted in the file at once; after OpenTies.Reopenings processes that re-opened it without deciding it is dropped, its winner kept; a tie no process asks is carried once a process and dropped at the save of the OpenTies.Carryings-th in a row, its winner kept", OpenTiesResumed),
        ("tuning: CUDA's prompt gate/up pair is keyed by its products' lane without the launch bit, so a tie on the products' launch (the 6001 key: dependent or launched after the kernel before it), whichever way it stands or is re-timed, keeps the pair's key and a later process measures nothing for the pair inside its passes", PromptPairKeyedWithoutLaunch),
        ("tuning: a prompt's tie re-timed by its uses' segments that no use asks through a whole prompt pass after it was opened or last asked is settled on its standing winner (saved, no open line left for a later process), one asked outside a prompt pass is not; a prompt pass is the first at its count of positions after a pass of another count (PassSpread.FirstAt: not clean, no sample of the passes' spread)", PromptTieSettledUnasked),
        ("tuning: the line a bench prints for a stored product's shape names its decided lane, never a tie's turn: said with its lane where measured, said open with the tie's lanes where re-opened from the cache file in a prompt pass, and said with the decided lane at its first use once settled (CUDA)", CudaSaidDecided),
        ("tuning: the line a bench prints for a stored product's shape names its decided lane on Vulkan, by a real re-time: said with its lane where measured, said open with the tie's lanes where re-opened from the cache file in a prompt pass, and said with the lane its uses decide through prompt passes (Vulkan)", VulkanSaidDecided),
        ("tuning: the pass-end rule CUDA's, HIP's and Vulkan's PassEnds ask (PassSpread.Ended): a slow first pass at its count of positions is no sample, the spread the clean passes' after it alone; a measured pass, an untimed one and the first after another count no sample either", PassEndRule),
        ("tuning: decoding attention reads at least a measured number of positions per block (short caches on fewer blocks): every least chunk and split count gives the one-block result; lengths 64 ... capacity and chunk candidates", DecodeMinChunks),
        ("tuning: the power source is read as the system reports it (mains or battery)", PowerSourceKeys),
        ("tuning: sizes that follow the data are keyed by size class (exact up to 32, then four classes a doubling, each within a quarter), so convolutions over batches of every width share a few measured choices", TuneSizeClasses),
        ("tuning: attention over rows of different lengths and decoding attention key the cache's size and the rows by size class: caches of 1000 and 1010 positions (float32, decode and prompt steps) share one measured choice, the second measures nothing and matches the CPU", RowsTuneSizeClasses),
        ("tuning: a convolution or a float32 product at a size class none measured takes the choice of the nearest measured class of its shape within ComputeResources.TuningNeighbourOctaves (IDRAK_TUNE_NEIGHBOUR_OCTAVES) instead of measuring, a class farther away is measured, 0 measures every class, and the lent choice gives the CPU's result; each measured tuning is a TuningCompleted telemetry event", ConvNeighbourClasses),
        ("tuning: a measurement on a CUDA or Vulkan device gives back what it left in the device's pool (ComputeResources.TuningGivesBack): a float32 product measured fresh leaves no more cached than the same product with its choice known, the results unchanged", TuneGivesBackPool),
        ("tuning: a hold on measuring (Backend.HoldMeasurements, over a device's proof) measures nothing: a stored product at a shape no choice holds runs under it with no measurement and keeps no choice (a second run under it measures nothing either), and asked once the hold has ended it is measured; the held run gives the CPU's result", HeldMeasurements),
        ("tuning: a very large stored product (its weight past four times the last cache, the cache here taken as 256 KiB) is measured on a slice of its weight's rows and its choices kept for the whole product (asked again, nothing measured); a rows class nobody measured takes the nearest measured class's choice within four times the neighbour reach (nothing measured), a few rows' class measures its own, and with a reach of 0 every class is measured; each result the CPU's", SlicedLending),
        ("tuning: a stored product past a few rows whose weight is small (as a mixture's experts each run their own count of rows) at a rows class nobody measured takes the nearest measured class's choice within the neighbour reach (nothing measured), one past the reach measures its own, a few rows' class its own, and with a reach of 0 every class is measured; each result the CPU's", SmallRowsLending),
        ("tuning: a measurement's budget only bounds how many clearly slower candidates get full rounds: all are measured where all fit; past the budget every candidate within the margin of the quickest single run is measured in full whatever the budget, the clearly slower ones only while the rounds still fit (quickest first), the candidates' order kept; before a Vulkan replay the clearly slower ones left out whatever the budget (IDRAK_VULKAN_HIDE=tune.screen: only past it)", TuneBudgetPrunes),
        ("tuning: what is kept by size is at places its numbers compute (no table): a size's class holds it within an eighth of its power of two (a pool's blocks reused within their class); a lane site's widths and a weight's lanes are settled at their classes under one setting and generation, a class past the arrays answered by the record; TuneSizes' class places are one a class, in order", ComputedPlaces),
        ("tuning: a few rows' rows product keys its first two size places by the rows its kernel holds (3 rows with 4, 5 to 7 with 8), its lanes and warps and every prompt by their own; IDRAK_CUDA_HIDE's sizes.each keeps every count's own, and each tuner's way is read by its own name", SizeRowsKeys),
        ("tuning: a rows product's lanes a row and warps a block are measured in two steps where more than one of each is offered: the lanes at the middle of the warps offered (the lower of two middles, 8 of 4 to 32), then the warps at the lanes chosen; weights past the device's last cache and IDRAK_CUDA_HIDE's sizes.joint time every pair", SizesInTwoSteps),
    ];

    // SizeClasses, a lane site's and a weight's settled lanes, TuneSizes.ClassIndex (no device).
    internal static void ComputedPlaces(Device device)
    {
        _ = device;
        // Size classes: up to 15 exact, then 8 a doubling, a size rounded up by at most 12.5 %, every class's size its own.
        bool classes = true;
        int previous = -1;
        for (long size = 0; size < 1 << 17; size++)
        {
            int cls = Idrak.Abstraction.Devices.SizeClasses.Of(size);
            long rounded = Idrak.Abstraction.Devices.SizeClasses.Size(cls);
            classes &= rounded >= size && (size <= 15 || rounded * 8 <= size * 9) && cls >= previous && Idrak.Abstraction.Devices.SizeClasses.Of(rounded) == cls
                && Idrak.Abstraction.Devices.SizeClasses.Below(rounded) == cls && (rounded == size || Idrak.Abstraction.Devices.SizeClasses.Below(size) == cls - 1);
            previous = cls;
        }

        Check(classes, "a size's class holds it within an eighth of its power of two, the classes in order, a block pooled at the largest class it holds");
        Check(Idrak.Abstraction.Devices.SizeClasses.Of((1L << 43) - 1) < Idrak.Abstraction.Devices.SizeClasses.Count
            && Idrak.Abstraction.Devices.SizeClasses.Of(int.MaxValue) < Idrak.Abstraction.Devices.SizeClasses.Count, "every size up to 2^43 has a place");

        // A lane site's widths: settled at the shape's classes under one setting and generation; another asks the record.
        var site = new Idrak.Abstraction.Devices.Cpu.CpuLaneSite("test", seconds: 4096);
        var vectors = ComputeResources.CpuVectors;
        Check(!site.TryGet(12, 4095, vectors, 4, 0, out _), "nothing settled yet");
        site.Keep(12, 4095, vectors, 4, 0, -7);
        Check(site.TryGet(12, 4095, vectors, 4, 0, out int kept) && kept == -7 && !site.TryGet(12, 4095, vectors, 4, 1, out _)
            && !site.TryGet(12, 4095, vectors, 8, 0, out _) && !site.TryGet(12, 4094, vectors, 4, 0, out _), "a width (a tie's code) for its classes, threads and generation only");
        site.Keep(64, 0, vectors, 4, 0, 1);
        Check(!site.TryGet(64, 0, vectors, 4, 0, out _), "a class past the arrays is not settled: the record answers");

        // A weight's lanes: at the rows' class; a lane goes with a decided tie (read again), a tie's code stays.
        var lanes = new Idrak.Abstraction.Devices.Cpu.ProductLanes();
        lanes.Keep(3, 0, 0, 5);
        Check(lanes.TryGet(3, 0, 0, out int lane) && lane == 5 && !lanes.TryGet(3, 0, 1, out _) && !lanes.TryGet(4, 0, 0, out _), "a lane at its rows' class until a tie decides");

        // TuneSizes' class places: exact up to 32, then four a doubling, in order.
        bool places = true;
        int last = -1;
        for (int size = 0; size < 1 << 16; size++)
        {
            int place = TuneSizes.ClassIndex(size);
            places &= place >= last && place < TuneSizes.ClassPlaces && (place == last) == (size > 0 && TuneSizes.Class(size) == TuneSizes.Class(size - 1));
            last = place;
        }

        Check(places && TuneSizes.ClassIndex(int.MaxValue) < TuneSizes.ClassPlaces, "a size class's place: one a class, in order");
    }

    // TuneTiming.Survivors: the budget prunes only clearly slower candidates (no device).
    internal static void TuneBudgetPrunes(Device device)
    {
        _ = device;
        double[] once = [1.0, 0.5, 3.0, 0.55, 1.2, 9.0];
        var into = new int[once.Length];

        // Everything fits (cost 2 a run: 30.5 ms of rounds): all measured.
        Check(TuneTiming.Survivors(once, 2, 31, 2.0, into) == 6 && into.AsSpan(0, 6).SequenceEqual([0, 1, 2, 3, 4, 5]), "all fit: all measured");

        // Over the budget: within 2 × the quickest (0.5 → 1.0) always kept, even past the budget; 1.2, 3 and 9 clearly slower.
        int n = TuneTiming.Survivors(once, 2, 1, 2.0, into);
        Check(n == 3 && into.AsSpan(0, n).SequenceEqual([0, 1, 3]), $"a budget smaller than the close ones' rounds still measures them: {string.Join(" ", into.AsSpan(0, n).ToArray())}");

        // Room for some clearly slower ones: the quickest of them first (1.2, then 3), never past the budget.
        n = TuneTiming.Survivors(once, 2, 2 * (1.0 + 0.5 + 0.55 + 1.2 + 3.0), 2.0, into);
        Check(n == 5 && into.AsSpan(0, n).SequenceEqual([0, 1, 2, 3, 4]), $"the quickest clearly slower ones while they fit: {string.Join(" ", into.AsSpan(0, n).ToArray())}");
        n = TuneTiming.Survivors(once, 2, 2 * (1.0 + 0.5 + 0.55 + 1.2) + 1, 2.0, into);
        Check(n == 4 && into.AsSpan(0, n).SequenceEqual([0, 1, 3, 4]), $"no clearly slower one past the budget: {string.Join(" ", into.AsSpan(0, n).ToArray())}");

        // A wider margin keeps more whatever the budget; a single candidate is kept.
        n = TuneTiming.Survivors(once, 2, 0.001, 7.0, into);
        Check(n == 5 && !into.AsSpan(0, n).Contains(5), $"margin 7: all but the 18x one: {string.Join(" ", into.AsSpan(0, n).ToArray())}");
        Check(TuneTiming.Survivors([4.0], 2, 0.001, 2.0, into) == 1 && into[0] == 0, "one candidate");

        // Before a Vulkan replay the clearly slower ones are left out whatever the budget (TuneTimed: a budget of nothing;
        // IDRAK_VULKAN_HIDE=tune.screen: only past it).
        n = TuneTiming.Survivors(once, 2, 0, 2.5, into);
        Check(n == 4 && into.AsSpan(0, n).SequenceEqual([0, 1, 3, 4]), $"a replay's screen: within 2.5 x the quickest: {string.Join(" ", into.AsSpan(0, n).ToArray())}");
    }

    // A measurement's blocks given back (ComputeResources.TuningGivesBack): a float32 product's first run at a new shape
    // measures its candidates (their outputs and scratch freed into the pool as they go); once it ends, the pool holds no
    // more than the same product leaves with its choice known (a product: no other work runs on the measured path, as a
    // convolution's lanes over a product would). With the give-back off the measurement's blocks stay cached (printed).
    internal static void TuneGivesBackPool(Device device)
    {
        if (device.Backend is not (CudaBackend or Idrak.Gpu.Vulkan.VulkanBackend))
        {
            return;                                                              // the CPU measures nothing in a device pool
        }

        var r = new Random(29);
        const int Rows = 3000, Inner = 320, Columns = 96;                     // a shape class no other test measures
        float[] values = [.. Enumerable.Range(0, Rows * Inner + Inner * Columns).Select(_ => r.NextSingle() * 2 - 1)];
        float[] Run()
        {
            using var a = Tensor.From(values.AsSpan(0, Rows * Inner), [Rows, Inner], device);
            using var b = Tensor.From(values.AsSpan(Rows * Inner, Inner * Columns), [Inner, Columns], device);
            using var y = a.MatMul(b);
            return y.ToArray();
        }

        var backend = device.Backend;
        var tunings = new TuningCounter();
        var cuda = device.Backend as CudaBackend;
        var vulkan = device.Backend as Idrak.Gpu.Vulkan.VulkanBackend;
        void Forget()
        {
            cuda?.ForgetTuning();
            vulkan?.ForgetTuning();
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning, vulkanAutotune = Idrak.Gpu.Vulkan.VulkanBackend.Autotune;
        bool givesBack = ComputeResources.TuningGivesBack;
        string? vulkanCache = Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-give-back-tuning-{Environment.ProcessId}.tsv");
        try
        {
            CudaBackend.PersistTuning = false;                                   // measure here, whatever an earlier run kept
            CudaBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = cache;
            using (Telemetry.Subscribe(tunings))
            {
                // A run from an empty pool: what it leaves cached, its result and the tunings it measured.
                (long Left, float[] Result, int Measured) Measured(bool forget)
                {
                    if (forget)
                    {
                        Forget();
                    }

                    backend.ReleaseCachedMemory();
                    long start = backend.GetMemoryUsage().Cached;
                    int before = tunings.Total;
                    var result = Run();
                    return (backend.GetMemoryUsage().Cached - start, result, tunings.Total - before);
                }

                ComputeResources.TuningGivesBack = true;
                var on = Measured(forget: true);
                if (on.Measured == 0)
                {
                    Skip($"the float32 product offers one candidate on {device}: nothing measured");
                }

                var known = Measured(forget: false);                             // its choices known: nothing measured
                ComputeResources.TuningGivesBack = false;
                var off = Measured(forget: true);
                Check(known.Measured == 0 && on.Left <= known.Left,
                    $"a measured run leaves no more cached than the run with its choice known: {on.Left:N0} bytes after {on.Measured} measurements, {known.Left:N0} known ({off.Left:N0} with the give-back off)");
                Check(on.Result.AsSpan().SequenceEqual(known.Result), "the known run gives the measured run's result bit for bit");
                AssertClose(off.Result, known.Result, 1e-3f * Math.Max(1f, known.Result.Max(Math.Abs)), "the run measured with the give-back off");
                Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"    {device}: cached after the measured run {on.Left:N0} bytes, known {known.Left:N0}, give-back off {off.Left:N0}"));
            }
        }
        finally
        {
            CudaBackend.Autotune = autotune;
            CudaBackend.PersistTuning = persist;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = vulkanAutotune;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = vulkanCache;
            ComputeResources.TuningGivesBack = givesBack;
            Forget();
            File.Delete(cache);
        }
    }

    internal static void ConvNeighbourClasses(Device device)
    {
        if (device.Backend is not (CudaBackend or Idrak.Gpu.Vulkan.VulkanBackend))
        {
            return;                                                              // the CPU measures nothing
        }

        var r = new Random(23);
        float[] values = [.. Enumerable.Range(0, 64 * 25000).Select(_ => r.NextSingle() * 2 - 1)];
        float[] Run(Device on, int width)
        {
            using var layer = new Conv1d(64, 64, 5, padding: 2, device: on, random: new Random(5));
            using var x = Tensor.From(values.AsSpan(0, 64 * width), [1, 64, width], on);
            using var y = layer.Forward(x);
            return y.ToArray();
        }

        float[] Product(Device on, int rows)
        {
            using var a = Tensor.From(values.AsSpan(0, rows * 256), [rows, 256], on);
            using var b = Tensor.From(values.AsSpan(1000, 256 * 256), [256, 256], on);
            using var y = a.MatMul(b);
            return y.ToArray();
        }

        float[] Scores(Device on, int n)                                         // attention scores: the length in n, exact in the key
        {
            using var a = Tensor.From(values.AsSpan(0, 256 * 256), [256, 256], on);
            using var b = Tensor.From(values.AsSpan(1000, 256 * n), [256, n], on);
            using var y = a.MatMul(b);
            return y.ToArray();
        }

        var tunings = new TuningCounter();
        var cuda = device.Backend as CudaBackend;
        var vulkan = device.Backend as Idrak.Gpu.Vulkan.VulkanBackend;
        void Forget()
        {
            cuda?.ForgetTuning();
            vulkan?.ForgetTuning();
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning, vulkanAutotune = Idrak.Gpu.Vulkan.VulkanBackend.Autotune;
        string? vulkanCache = Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile;
        double reach = ComputeResources.TuningNeighbourOctaves;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-neighbour-tuning-{Environment.ProcessId}.tsv");
        try
        {
            CudaBackend.PersistTuning = false;                                   // measure here, whatever an earlier run kept
            CudaBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = cache;
            ComputeResources.TuningNeighbourOctaves = 1;
            Forget();
            using (Telemetry.Subscribe(tunings))
            {
                Run(device, 4000);                                               // width class 4096: measured
                int first = tunings.Convolutions;
                if (first == 0)
                {
                    Skip($"the shape offers one candidate on {device}: nothing to measure");
                }

                var near = Run(device, 5000);                                    // class 5120, a quarter octave away: lent
                Check(tunings.Convolutions == first, $"a class within an octave borrows the choice: {tunings.Convolutions - first} convolution tunings measured for it");
                var cpu = Run(Device.Cpu, 5000);
                AssertClose(near, cpu, 1e-3f * Math.Max(1f, cpu.Max(Math.Abs)), "the lent choice against the CPU");
                Run(device, 20000);                                              // class 20480, 2.3 octaves away: measured
                Check(tunings.Convolutions > first, "a class farther than the reach is measured");

                Product(device, 1000);                                           // rows class 1024
                int tiles = tunings.Count("FloatTile");
                if (tiles > 0)
                {
                    var lent = Product(device, 1200);                            // class 1280: lent
                    Check(tunings.Count("FloatTile") == tiles, $"a product's rows class within an octave borrows the tile: {tunings.Count("FloatTile") - tiles} measured for it");
                    var cpuProduct = Product(Device.Cpu, 1200);
                    AssertClose(lent, cpuProduct, 1e-3f * Math.Max(1f, cpuProduct.Max(Math.Abs)), "the lent tile against the CPU");
                    Product(device, 6000);                                       // class 6144, 2.5 octaves away: measured
                    Check(tunings.Count("FloatTile") > tiles, "a product's rows class farther than the reach is measured");

                    Scores(device, 1000);
                    tiles = tunings.Count("FloatTile");
                    // A float32 product's n and k are its own: the lending reaches its rows and count classes alone, so a
                    // product whose n follows the data (attention scores) is measured at each n.
                    var ownScores = Scores(device, 1300);                        // n a third longer: measured
                    Check(tunings.Count("FloatTile") > tiles, $"a product whose n follows the data is measured at its own n: {tunings.Count("FloatTile") - tiles} measured");
                    var cpuScores = Scores(Device.Cpu, 1300);
                    AssertClose(ownScores, cpuScores, 1e-3f * Math.Max(1f, cpuScores.Max(Math.Abs)), "the measured tile of the scores against the CPU");
                    tiles = tunings.Count("FloatTile");
                    Scores(device, 3000);                                        // n three times longer: measured
                    Check(tunings.Count("FloatTile") > tiles, "a product whose n is farther than the reach is measured");
                }
                else
                {
                    Console.WriteLine($"    (the float32 product offers one tile on {device}: its lending not exercised)");
                }

                ComputeResources.TuningNeighbourOctaves = 0;
                Forget();
                int before = tunings.Convolutions;
                Run(device, 4000);
                int measured = tunings.Convolutions;
                Run(device, 5000);
                Check(measured > before && tunings.Convolutions > measured, "with a reach of 0 every class is measured");
            }
        }
        finally
        {
            CudaBackend.Autotune = autotune;
            CudaBackend.PersistTuning = persist;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = vulkanAutotune;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = vulkanCache;
            ComputeResources.TuningNeighbourOctaves = reach;
            Forget();
            File.Delete(cache);
        }
    }

    // A very large stored product measured on a slice and its rows classes lent (CudaBackend.MeasuredSlice, RowsLending), with
    // the last cache taken as 256 KiB so a weight of a few MB is very large.
    internal static void SlicedLending(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            return;                                                              // CUDA's slice and lending
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning;
        double reach = ComputeResources.TuningNeighbourOctaves;
        var tunings = new TuningCounter();
        try
        {
            CudaBackend.PersistTuning = false;                                   // measure here, whatever an earlier run kept
            CudaBackend.Autotune = true;
            CudaBackend.LastCacheForTests = 256 * 1024;
            ComputeResources.TuningNeighbourOctaves = 1;
            cuda.ForgetTuning();
            var type = Idrak.Abstraction.Types.BF16.Type;
            const int N = 4096, K = 1024;
            var random = new Random(31);
            var bytes = new byte[type.ByteCount((long)N * K)];
            type.Write([.. Enumerable.Range(0, N * K).Select(_ => random.NextSingle() * 2 - 1)], bytes);
            using var weight = Tensor.Stored(type, bytes, [N, K], device);
            using var cpuWeight = Tensor.Stored(type, bytes, [N, K], Device.Cpu);
            int Routes() => tunings.Count("ProductRoute");
            void Product(int m, string what)
            {
                float[] xs = [.. Enumerable.Range(0, m * K).Select(_ => random.NextSingle() * 2 - 1)];
                using var x = Tensor.From(xs, [m, K], device);
                using var y = Tensor.Empty([m, N], device);
                device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, m, N, K);
                using var cx = Tensor.From(xs, [m, K], Device.Cpu);
                using var cy = Tensor.Empty([m, N], Device.Cpu);
                Device.Cpu.Backend.StoredMatMul(cx.Storage, cpuWeight.Storage, cy.Storage, m, N, K);
                var (got, want) = (y.ToArray(), cy.ToArray());
                AssertClose(got, want, 4e-2f * Math.Max(1f, want.Max(Math.Abs)), $"{what}: {m} rows against the CPU");
            }

            using (Telemetry.Subscribe(tunings))
            {
                Product(200, "measured on a slice");
                int measured = Routes();
                if (measured == 0)
                {
                    Skip($"the shape offers one lane on {device}: nothing to measure");
                }

                Product(200, "asked again");
                Check(Routes() == measured, $"the slice's choices are the whole product's: asked again, {Routes() - measured} measured");
                Product(100, "lent");
                Check(Routes() == measured, $"a rows class an octave away takes the measured class's choice: {Routes() - measured} measured");
                Product(30, "lent from farther");
                Check(Routes() == measured, $"a rows class past the neighbour reach but within four times it takes the nearest's: {Routes() - measured} measured");
                Product(4, "a few rows");
                Check(Routes() > measured, "a few rows' class measures its own");
                measured = Routes();
                ComputeResources.TuningNeighbourOctaves = 0;
                Product(60, "reach 0");
                Check(Routes() > measured, "with a reach of 0 every class is measured");
            }
        }
        finally
        {
            CudaBackend.Autotune = autotune;
            CudaBackend.PersistTuning = persist;
            CudaBackend.LastCacheForTests = null;
            ComputeResources.TuningNeighbourOctaves = reach;
            cuda.ForgetTuning();
        }
    }

    internal static void SmallRowsLending(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            return;                                                              // CUDA's lending
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning;
        double reach = ComputeResources.TuningNeighbourOctaves;
        var tunings = new TuningCounter();
        try
        {
            CudaBackend.PersistTuning = false;                                   // measure here, whatever an earlier run kept
            CudaBackend.Autotune = true;
            CudaBackend.LastCacheForTests = 64 << 20;                            // the weight far inside it: not a very large product
            ComputeResources.TuningNeighbourOctaves = 1;
            cuda.ForgetTuning();
            var type = Idrak.Abstraction.Types.BF16.Type;
            const int N = 512, K = 2048;
            var random = new Random(37);
            var bytes = new byte[type.ByteCount((long)N * K)];
            type.Write([.. Enumerable.Range(0, N * K).Select(_ => random.NextSingle() * 2 - 1)], bytes);
            using var weight = Tensor.Stored(type, bytes, [N, K], device);
            using var cpuWeight = Tensor.Stored(type, bytes, [N, K], Device.Cpu);
            int Routes() => tunings.Count("ProductRoute");
            void Product(int m, string what)
            {
                float[] xs = [.. Enumerable.Range(0, m * K).Select(_ => random.NextSingle() * 2 - 1)];
                using var x = Tensor.From(xs, [m, K], device);
                using var y = Tensor.Empty([m, N], device);
                device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, m, N, K);
                using var cx = Tensor.From(xs, [m, K], Device.Cpu);
                using var cy = Tensor.Empty([m, N], Device.Cpu);
                Device.Cpu.Backend.StoredMatMul(cx.Storage, cpuWeight.Storage, cy.Storage, m, N, K);
                var (got, want) = (y.ToArray(), cy.ToArray());
                AssertClose(got, want, 4e-2f * Math.Max(1f, want.Max(Math.Abs)), $"{what}: {m} rows against the CPU");
            }

            using (Telemetry.Subscribe(tunings))
            {
                Product(40, "measured");
                int measured = Routes();
                if (measured == 0)
                {
                    Skip($"the shape offers one lane on {device}: nothing to measure");
                }

                Product(30, "lent");
                Check(Routes() == measured, $"a rows class within an octave takes the measured class's choice: {Routes() - measured} measured");
                Product(17, "past the reach");
                Check(Routes() > measured, "a rows class past the neighbour reach measures its own");
                measured = Routes();
                Product(4, "a few rows");
                Check(Routes() > measured, "a few rows' class measures its own");
                measured = Routes();
                ComputeResources.TuningNeighbourOctaves = 0;
                Product(24, "reach 0");
                Check(Routes() > measured, "with a reach of 0 every class is measured");
            }
        }
        finally
        {
            CudaBackend.Autotune = autotune;
            CudaBackend.PersistTuning = persist;
            CudaBackend.LastCacheForTests = null;
            ComputeResources.TuningNeighbourOctaves = reach;
            cuda.ForgetTuning();
        }
    }

    // A product measured nothing under a hold (DeviceProof's), and measured once the hold ends.
    internal static void HeldMeasurements(Device device)
    {
        if (device.Backend is not (CudaBackend or Idrak.Gpu.Vulkan.VulkanBackend))
        {
            return;                                                              // the CPU's choices are held by no proof
        }

        var cuda = device.Backend as CudaBackend;
        var vulkan = device.Backend as Idrak.Gpu.Vulkan.VulkanBackend;
        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning, vulkanAutotune = Idrak.Gpu.Vulkan.VulkanBackend.Autotune;
        string? vulkanCache = Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-held-tuning-{Environment.ProcessId}.tsv");
        var tunings = new TuningCounter();
        try
        {
            CudaBackend.PersistTuning = false;                                   // measure here, whatever an earlier run kept
            CudaBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = cache;
            cuda?.ForgetTuning();
            vulkan?.ForgetTuning();
            var type = Idrak.Types.Q8_0.Type;
            const int M = 3, N = 512, K = 1024;
            var random = new Random(29);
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

            using (Telemetry.Subscribe(tunings))
            {
                float[] held;
                using (device.Backend.HoldMeasurements())
                {
                    held = Product(device);
                    Product(device);
                }

                Check(tunings.Total == 0, $"under the hold nothing is measured: {tunings.Total} tunings");
                var cpu = Product(Device.Cpu);
                AssertClose(held, cpu, 4e-2f * Math.Max(1f, cpu.Max(Math.Abs)), "the held product against the CPU");
                Product(device);
                Check(tunings.Total > 0 || !device.Backend.Reads(type.Description), $"once the hold ends the shape is measured: {tunings.Total} tunings");
            }
        }
        finally
        {
            CudaBackend.Autotune = autotune;
            CudaBackend.PersistTuning = persist;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = vulkanAutotune;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = vulkanCache;
            cuda?.ForgetTuning();
            vulkan?.ForgetTuning();
            File.Delete(cache);
        }
    }

    // Attention over rows of different lengths (each row from its own start) on a float32 cache of `capacity` positions
    // filled to all but the step's own, with seeded data (the same on every device for one shape).
    internal static float[] RowsAttention(Device on, int capacity, int steps)
    {
        const int heads = 8, dim = 64;
        var random = new Random(capacity * 31 + steps);
        float[] Values(int n) => [.. Enumerable.Range(0, n).Select(_ => (float)(random.NextDouble() * 2 - 1))];
        var backend = on.Backend;
        using var q = Tensor.From(Values(heads * steps * dim), [heads, steps, dim], on);
        using var k = Tensor.From(Values(heads * capacity * dim), [heads, capacity, dim], on);
        using var v = Tensor.From(Values(heads * capacity * dim), [heads, capacity, dim], on);
        using var position = Tensor.From([(float)(capacity - steps)], [1], on);
        using var starts = Tensor.From([.. Enumerable.Range(0, heads * steps).Select(i => (float)(i / steps % 3 * 7))], [heads * steps], on);
        using var y = Tensor.From(new float[heads * steps * dim], [heads, steps, dim], on);
        Check(backend.AttentionRows(q.Storage, k.Storage, v.Storage, position.Storage, y.Storage, starts.Storage, heads, 1, steps, steps, capacity, dim, 0.125f),
            $"float32 rows run on {on}");
        return y.ToArray();
    }

    internal static void RowsTuneSizeClasses(Device device)
    {
        var cuda = device.Backend as CudaBackend;
        var vulkan = device.Backend as Idrak.Gpu.Vulkan.VulkanBackend;
        if (cuda is null && vulkan is null)
        {
            return;                                                              // the CPU measures nothing
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning, vulkanAutotune = Idrak.Gpu.Vulkan.VulkanBackend.Autotune;
        string? vulkanCache = Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-rows-tuning-{Environment.ProcessId}.tsv");
        var tunings = new TuningCounter();
        try
        {
            CudaBackend.PersistTuning = false;                                   // measure here, whatever an earlier run kept
            CudaBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = cache;
            cuda?.ForgetTuning();
            vulkan?.ForgetTuning();
            using (Telemetry.Subscribe(tunings))
            {
                foreach (int steps in new[] { 1, 9 })
                {
                    string what = $"float32 rows, {(steps == 1 ? "a decoding step" : $"{steps} prompt steps")}";
                    RowsAttention(device, 1000, steps);                          // class 1024: measured where the shape offers choices
                    int first = tunings.Total;
                    var near = RowsAttention(device, 1010, steps);
                    Check(tunings.Total == first, $"{what}: a cache of 1010 positions (class 1024) after 1000 measured {tunings.Total - first} choices again");
                    var cpu = RowsAttention(Device.Cpu, 1010, steps);
                    AssertClose(near, cpu, 1e-2f * Math.Max(1f, cpu.Max(Math.Abs)), $"{what}: the class-mate's choice against the CPU");
                }
            }
        }
        finally
        {
            CudaBackend.Autotune = autotune;
            CudaBackend.PersistTuning = persist;
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = vulkanAutotune;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = vulkanCache;
            cuda?.ForgetTuning();
            vulkan?.ForgetTuning();
            if (File.Exists(cache))
            {
                File.Delete(cache);
            }
        }
    }

    internal sealed class TuningCounter : ITelemetryHook
    {
        private readonly Dictionary<string, int> _counts = new(StringComparer.Ordinal);

        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public int Convolutions => Count("Convolution");

        public int Total => _counts.Values.Sum();

        public int Count(string operation) => _counts.GetValueOrDefault(operation);

        public void OnTuning(in TuningCompleted e) => _counts[e.Operation] = Count(e.Operation) + 1;
    }

    // Pure (no device): the comparison with an injected timer.
    internal static void TuneMedians(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // device-independent: once is enough
        }

        // Timings shaped like what --bench-gemv showed on "o + add + norm": 16 splits the fastest, 8 next, but three
        // timings of 16 came out high and one of 4 low. The best time of each picked 4; the ratios' median picks 16.
        int[] candidates = [1, 2, 4, 8, 16];
        float[] steady = [20f, 12f, 9f, 7.7f, 6.6f];
        var outliers = new Dictionary<(int C, int Nth), float> { [(4, 1)] = 11f, [(4, 3)] = 12f, [(4, 5)] = 11.5f, [(2, 2)] = 5f };
        var timed = new int[candidates.Length];
        var order = new List<int>();
        float Time(int c)
        {
            order.Add(c);
            return outliers.TryGetValue((c, timed[c]++), out float t) ? t : steady[c];
        }

        int chosen = TuneTiming.Choose(candidates, 3, Time, stop: TuneRounds.Every());
        Check(candidates[chosen] == 16, $"the median picks 16 splits (picked {candidates[chosen]})");
        Check(timed.Select((n, c) => c switch { 3 => n == TuneTiming.Rounds * 5, 4 => n == TuneTiming.Rounds * 2, _ => n == TuneTiming.Rounds }).All(x => x),
            $"every candidate timed once per round, the formula's choice once with each, the winner again in as many new pairs ({string.Join(",", timed)})");
        Check(order.Take(8).SequenceEqual([3, 0, 3, 1, 3, 2, 3, 4]) && order.Skip(8).Take(8).SequenceEqual([4, 3, 2, 3, 1, 3, 0, 3]),
            "in pairs with the formula's choice: first, forwards, then second, backwards");

        // Within the margin of the formula's choice: a tie, re-timed head to head; the faster wins.
        int close = TuneTiming.Choose([8, 16], 0, c => c == 0 ? 7.7f : 7.6f);
        Check(close == 1, "a candidate less than 3% faster ties with the formula's choice: re-timed head to head, the faster wins");
        int clear = TuneTiming.Choose([8, 16], 0, c => c == 0 ? 7.7f : 6.6f);
        Check(clear == 1, "a clearly faster candidate replaces it");
        int noFormula = TuneTiming.Choose([2, 4], -1, c => c == 0 ? 5f : 4.9f);
        Check(noFormula == 1, "a tie without the formula's choice among the candidates: re-timed, the faster (not the earliest)");
        int noFormulaClear = TuneTiming.Choose([2, 4], -1, c => c == 0 ? 5f : 4.5f);
        Check(noFormulaClear == 1, "the fastest median wins when nothing is within 3% of it and the formula's choice is not a candidate");

        Check(TuneTiming.Median([3f, 1f, 2f]) == 2f && TuneTiming.Median([4f, 1f, 3f, 2f]) == 2.5f, "median of odd and even counts");
        var medians = new float[candidates.Length];
        TuneTiming.Choose(candidates, 3, c => steady[c], medians: medians);
        Check(MathF.Abs(medians[4] - 6.6f / 7.7f) < 1e-5f && medians[3] == 1f, "the medians reported for the log: time over the formula's choice's");
        var confirmation = new float[1];
        TuneTiming.Choose(candidates, 3, c => steady[c], confirmation: confirmation);
        Check(MathF.Abs(confirmation[0] - 6.6f / 7.7f) < 1e-5f, "the winner's median when timed again, for the log");
        TuneTiming.Choose([8, 16], 0, c => c == 0 ? 7.7f : 7.6f, confirmation: confirmation);
        Check(float.IsNaN(confirmation[0]), "nothing timed again against the formula's choice for a tie (re-timed head to head instead)");

        // Noisy timings, shaped like the prompt splits --bench-gemv logged (180 rows, 1024 -> 1024, 64-row tiles,
        // warm): the formula's 4 splits, 6 splits a little faster, the others as fast or slower (`truth`), and each
        // timing off either way by the noise below. Processes timed once kept 2 or 3 splits, an earlier one 1, far
        // slower.
        int[] prompt = [1, 2, 3, 4, 6, 8];
        float[] truth = [1.6f, 1.02f, 1.0f, 1f, 0.94f, 1.06f];
        int slowerOnce = 0, slowerConfirmed = 0, gainOnce = 0, gainConfirmed = 0;
        const int trials = 400;
        for (int seed = 0; seed < trials; seed++)
        {
            foreach (bool confirm in new[] { false, true })
            {
                var noise = new Random(seed);
                int pick = TuneTiming.Choose(prompt, 3, c => truth[c] * (0.8f + 0.4f * noise.NextSingle()), confirm: confirm);
                bool slower = truth[pick] > 1f, gain = truth[pick] < 1f;
                (slowerOnce, slowerConfirmed) = confirm ? (slowerOnce, slowerConfirmed + (slower ? 1 : 0)) : (slowerOnce + (slower ? 1 : 0), slowerConfirmed);
                (gainOnce, gainConfirmed) = confirm ? (gainOnce, gainConfirmed + (gain ? 1 : 0)) : (gainOnce + (gain ? 1 : 0), gainConfirmed);
            }
        }

        Console.WriteLine($"    noisy prompt splits ({trials} measurements): slower than the formula's choice {slowerOnce} once, {slowerConfirmed} confirmed; the 6% gain {gainOnce} once, {gainConfirmed} confirmed");
        Check(slowerConfirmed <= slowerOnce && slowerConfirmed <= trials / 20,
            $"timed again (a single pick against the formula's choice, a tie head to head), a candidate slower than the formula's choice is rarely kept ({slowerConfirmed} of {trials}, {slowerOnce} without)");
        Check(gainConfirmed * 2 >= gainOnce, $"and most real gains still are ({gainConfirmed}, {gainOnce} without)");
    }

    // Pure (no device): the tie set, the busy device's retries and a lane's split around its launches.
    internal static void SizesInTwoSteps(Device device)
    {
        _ = device;
        int[] all = [4004, 4008, 4016, 4032, 8004, 8008, 8016, 8032, 16004, 16008, 16016, 16032, 32004, 32008, 32016, 32032];
        Check(CudaBackend.TwoSteps(all, out int start) && start == 8, $"every pair offered: two steps from 8 warps, not {start}");
        Check(CudaBackend.TwoSteps([4004, 4008, 4016, 8004, 8008, 8016], out start) && start == 8, $"4 to 16 warps (a device's threads a block bound them): from 8, not {start}");
        Check(CudaBackend.TwoSteps([4004, 4008, 8004, 8008], out start) && start == 4, $"4 and 8 warps: from 4 (the lower middle), not {start}");
        Check(!CudaBackend.TwoSteps([4004, 4008, 4016], out _), "one lanes value: the warps alone, every pair (one step)");
        Check(!CudaBackend.TwoSteps([4008, 8008, 16008], out _), "one warps value: the lanes alone (one step)");
        Check(!CudaBackend.TwoSteps([4008], out _), "one pair: nothing to measure in two steps");

        // A weight past the device's last cache (read from memory every decoding step) keeps every pair: a vocabulary's head
        // of 151936 rows at 1152 bytes a row past a last cache of 48 MiB, a 6144-row projection not; no cache reported, two steps.
        Check(CudaBackend.StreamedPast(151936L * 1152, 48L << 20) && !CudaBackend.StreamedPast(6144L * 1152, 48L << 20), "past the last cache: every pair; within it: two steps");
        Check(!CudaBackend.StreamedPast(151936L * 1152, 0) && !CudaBackend.StreamedPast(48L << 20, 48L << 20), "no last cache reported, or a weight just filling it: two steps");

        var limits = CudaLimitFixtures.Documented(8, 6, 30);
        var joint = limits.Lower("sizes.joint");
        Check(joint.SizesJoint && !joint.SizesEachRows && !joint.SizeTiesAlone && joint.Lowered == "no sizes.joint", $"sizes.joint read by its name alone: {joint.Lowered}");
        Check(!limits.SizesJoint && !limits.Lower("sizes.each").SizesJoint, "no sizes.joint: two steps");
    }

    internal static void SizeRowsKeys(Device device)
    {
        _ = device;
        foreach (int place in new[] { 0, 1 })
        {
            Check(CudaBackend.SizeRows(3, 4, place, each: false) == 4 && CudaBackend.SizeRows(4, 4, place, each: false) == 4, $"place {place}: 3 rows keyed with 4 (one kernel)");
            Check(new[] { 5, 6, 7, 8 }.All(m => CudaBackend.SizeRows(m, 8, place, each: false) == 8), $"place {place}: 5 to 8 rows keyed with 8");
            Check(CudaBackend.SizeRows(1, 1, place, each: false) == 1 && CudaBackend.SizeRows(2, 2, place, each: false) == 2, $"place {place}: a kernel's own count as it is");
            Check(CudaBackend.SizeRows(12, 16, place, each: false) == 12, $"place {place}: a prompt's class as it is");
            Check(CudaBackend.SizeRows(3, 4, place, each: true) == 3 && CudaBackend.SizeRows(7, 8, place, each: true) == 7, $"place {place}: sizes.each keeps every count's own");
        }

        Check(CudaBackend.SizeRows(3, 4, 2, each: false) == 3 && CudaBackend.SizeRows(7, 8, 2, each: false) == 7, "place 2 (the lanes and warps): every count its own");

        var limits = CudaLimitFixtures.Documented(8, 6, 30);
        var each = limits.Lower("sizes.each");
        Check(each.SizesEachRows && !each.SizeTiesAlone && !each.GroupRefusesMixed && each.Lowered == "no sizes.each", $"sizes.each read by its name alone: {each.Lowered}");
        var whole = limits.Lower("Sizes.Whole");
        Check(whole.SizeTiesAlone && !whole.SizesEachRows, "sizes.whole read by its name alone, any case");
        var group = limits.Lower("group.each, retime.passes");
        Check(group.GroupRefusesMixed && group.PassTiesInSegments && !group.SizesEachRows && !group.SizeTiesAlone && !group.ReplayTiesAlone,
            "group.each and retime.passes, nothing else");
        Check(!limits.SizesEachRows, "no name: the counts sharing a kernel share their first two places");
    }

    internal static void TuneFormulaBand(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // device-independent: once is enough
        }

        Check(TuneTiming.FormulaBand == 0.90f && TuneTiming.Margin == 0.97f, "the formula's band 10%, beside the 3% tie margin");

        // The formula's choice (0) at 1, two others at 0.95 and 0.96: they tie with each other (within 3%), the formula's choice
        // just outside the set, within 10% of its winner. Its 24 pairs (2 x 24 x 2 timings), the set's head to head (2 x 24),
        // then the formula's choice against the set's winner (2 x 24).
        const int Pairs = 2 * TuneTiming.Rounds * 2, SetRounds = 2 * TuneTiming.Rounds, Confirm = 2 * TuneTiming.Rounds;
        float[] near = [1f, 0.95f, 0.96f];
        var tied = new List<int>();
        int calls = 0;
        Check(TuneTiming.Choose([1, 2, 3], 0, c => { calls++; return near[c]; }, tied: tied, stop: TuneRounds.Every()) == 1 && tied.SequenceEqual([1, 2, 0]) && calls == Pairs + SetRounds + Confirm,
            $"within the band: confirmed against the formula's choice, the set's winner kept, the formula's choice joining the set ({string.Join(" ", tied)}; {calls} timings)");

        // The same medians, but the formula's choice runs faster from the set's head to head on (a state the pairs did not see):
        // the confirmation keeps it, first in the set handed back.
        int timings = 0;
        float Turned(int c) => timings++ < Pairs + SetRounds ? near[c] : c == 0 ? 0.90f : near[c];
        Check(TuneTiming.Choose([1, 2, 3], 0, Turned, tied: tied, stop: TuneRounds.Every()) == 0 && tied.SequenceEqual([0, 1, 2]),
            $"the formula's choice faster when confirmed: kept, first in the set ({string.Join(" ", tied)})");

        // Past the band (the set at 0.85 and 0.86): no confirmation, the set alone; without confirmation or a formula's choice: the set alone.
        float[] far = [1f, 0.85f, 0.86f];
        calls = 0;
        Check(TuneTiming.Choose([1, 2, 3], 0, c => { calls++; return far[c]; }, tied: tied, stop: TuneRounds.Every()) == 1 && tied.SequenceEqual([1, 2]) && calls == Pairs + SetRounds,
            $"past the band: the set alone, nothing confirmed ({string.Join(" ", tied)}; {calls} timings)");
        calls = 0;
        Check(TuneTiming.Choose([1, 2, 3], 0, c => { calls++; return near[c]; }, confirm: false, tied: tied, stop: TuneRounds.Every()) == 1 && tied.SequenceEqual([1, 2]) && calls == Pairs + SetRounds,
            "without confirmation: the set alone");
        Check(TuneTiming.Choose([1, 2, 3], -1, c => near[c], tied: tied) == 1 && tied.SequenceEqual([1, 2]), "no formula's choice: the set alone");

        // The formula's choice inside the set: re-timed with it as before (no second head to head).
        float[] inside = [1f, 0.98f, 0.975f];
        calls = 0;
        Check(TuneTiming.Choose([1, 2, 3], 0, c => { calls++; return inside[c]; }, tied: tied, stop: TuneRounds.Every()) == 2 && tied.Count == 3 && calls == Pairs + 3 * TuneTiming.Rounds,
            $"the formula's choice in the set: one head to head of all three ({calls} timings)");
    }

    internal static void TuneRoundsSettle(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // device-independent: once is enough
        }

        // The median's interval: the j-th smallest to the j-th largest of n samples, j the largest that holds the median
        // at the confidence (1 - 2 P(Binomial(n, 1/2) <= j - 1)); none with too few samples or a confidence of 1.
        Check(TuneRounds.Rank(4, 0.9) == 0 && TuneRounds.Rank(5, 0.9) == 1 && TuneRounds.Rank(6, 0.9) == 1 && TuneRounds.Rank(8, 0.9) == 2
              && TuneRounds.Rank(12, 0.9) == 3 && TuneRounds.Rank(24, 0.9) == 8 && TuneRounds.Rank(24, 1) == 0 && TuneRounds.Rank(6, 0.99) == 0,
            $"the order statistics of a median's interval ({TuneRounds.Rank(24, 0.9)} of 24 at 0.9)");
        Check(TuneRounds.Settled([1, 0.8], [1, 0.82], 0.97) && !TuneRounds.Settled([1, 0.95], [1, 1.0], 0.97) && TuneRounds.Settled([1, 0.985], [1, 0.99], 0.97),
            "settled: clearly out of the tie, or clearly in it; an interval across the band is not");

        // Quiet candidates clearly apart: the pairs stop at the fewest rounds the confidence allows (six at 0.9: two
        // candidates' pairs, four timings a round), then the single pick's confirmation the same (two timings a round).
        int calls = 0;
        var quiet = new TuneRounds(0.9, 0);
        float[] apart = [1f, 0.8f, 0.6f];
        Check(TuneTiming.Choose([1, 2, 3], 0, c => { calls++; return apart[c]; }, stop: quiet) == 2 && calls == 6 * 4 + 6 * 2,
            $"quiet and apart: 6 rounds of pairs, 6 of confirmation ({calls} timings; {quiet.Said})");

        // A candidate within the noise of the band (ratio 0.97, off by up to 2 % either way) never settles: every round.
        var noise = new Random(5);
        var noisy = new TuneRounds(0.9, 0);
        TuneTiming.Choose([1, 2], 0, c => c == 0 ? 1f : 0.97f * (0.98f + 0.04f * noise.NextSingle()), stop: noisy);
        Check(noisy.Said.StartsWith("rounds: pairs 24 of 24", StringComparison.Ordinal), $"within the noise of the band: every round ({noisy.Said})");

        // A confidence of 1: every round, quiet or not.
        calls = 0;
        TuneTiming.Choose([1, 2, 3], 0, c => { calls++; return apart[c]; }, stop: new TuneRounds(1, 0));
        Check(calls == 2 * 2 * TuneTiming.Rounds + 2 * TuneTiming.Rounds, $"confidence 1: every round of pairs and of confirmation ({calls} timings)");

        // The cap: a clock a millisecond a timing, 10 ms of rounds; the noisy pairs stop at the first even round past it
        // (two timings a round: 12 ms after six), and each later phase at its first even round.
        double elapsed = 0;
        noise = new Random(5);
        var capped = new TuneRounds(0.9, 10, () => elapsed);
        TuneTiming.Choose([1, 2], 0, c => { elapsed++; return c == 0 ? 1f : 0.97f * (0.98f + 0.04f * noise.NextSingle()); }, stop: capped);
        Check(capped.Said.StartsWith("rounds: pairs 6 of 24 (the rounds' share of the budget", StringComparison.Ordinal) && !capped.Said.Contains(" 4 of ", StringComparison.Ordinal),
            $"capped: the pairs at the first even round past the cap, the next phase at two rounds ({capped.Said})");

        // A head to head: a lane 10 % faster in every round settles after five pairs of rounds (ten rounds); equal lanes
        // take every round.
        calls = 0;
        var lead = new TuneRounds(0.9, 0);
        Check(TuneTiming.HeadToHead([0, 1], c => { calls++; return c == 0 ? 1f : 0.9f; }, stop: lead) == 1 && calls == 2 * 10,
            $"a clear leader: ten rounds ({calls} timings; {lead.Said})");
        calls = 0;
        TuneTiming.HeadToHead([0, 1], _ => { calls++; return 1f; }, stop: new TuneRounds(0.9, 0));
        Check(calls == 2 * TuneTiming.Rounds, $"equal lanes: every round ({calls} timings)");

        // The settings: 0.9 and four budgets by default; out of range refused.
        Check(ComputeResources.TuningConfidence is > 0 and <= 1 && ComputeResources.TuningRoundsShare >= 0, "the settings in range");
        var (confidence, share) = (ComputeResources.TuningConfidence, ComputeResources.TuningRoundsShare);
        try
        {
            ComputeResources.TuningConfidence = 0.95;
            ComputeResources.TuningRoundsShare = 2;
            var set = TuneRounds.Settings();
            calls = 0;
            TuneTiming.Choose([1, 2, 3], 0, c => { calls++; return apart[c]; }, stop: set);
            Check(calls == 6 * 4 + 6 * 2 && set.Said.Contains("settled at 0.95", StringComparison.Ordinal), $"the library's settings taken ({set.Said})");
            Check(Throws(() => ComputeResources.TuningConfidence = 0) && Throws(() => ComputeResources.TuningConfidence = 1.5)
                  && Throws(() => ComputeResources.TuningRoundsShare = -1) && Throws(() => ComputeResources.TuningRoundsShare = double.NaN),
                "a confidence outside (0, 1] or a negative share refused");
        }
        finally
        {
            (ComputeResources.TuningConfidence, ComputeResources.TuningRoundsShare) = (confidence, share);
        }

        static bool Throws(Action set)
        {
            try
            {
                set();
                return false;
            }
            catch (ArgumentOutOfRangeException)
            {
                return true;
            }
        }
    }

    internal static void TuneTies(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        // The tie set: every candidate within 3% of the fastest (median · 0.97 at most the fastest's), whatever its launches;
        // the tied lanes are re-timed head to head and the faster wins (the owner's tie rule, 2026-12-07, extended
        // 2026-12-11): neither the formula's choice, the earliest nor the fewest launches settles a tie.
        float[] set = [1f, 0.90f, 0.885f, 0.88f];
        Check(TuneTiming.Choose([1, 2, 3, 4], 0, c => set[c], confirm: false) == 3, "0.90, 0.885 and 0.88 tie: re-timed head to head, the fastest wins (not the earliest)");
        float[] near = [1f, 0.98f, 0.975f];
        Check(TuneTiming.Choose([1, 2, 3], 0, c => near[c]) == 2, "the formula's choice in the tie set does not stay for being the formula's: re-timed, the faster wins");
        var into = new int[3];
        Check(TuneTiming.TieSet([1f, 0.9f, 0.89f], 0.97f, into) == 2 && into[0] == 2 && into[1] == 1, "the tie set, the fastest median first");
        Check(TuneTiming.TieSet([1f, 0.99f, 0.98f], 0.97f, into) == 3 && into[0] == 2 && into[1] == 1 && into[2] == 0,
            "every candidate within 3% is in the set, the formula's choice too, whatever their launches");

        // A tie re-timed head to head whose winner is not the fastest median (the medians' order is the first timing's; the
        // head to head times the tied lanes again): the timer gives lane 3 the faster median, then lane 2 the faster runs.
        int timings = 0;
        float Turned(int c) => timings++ < 2 * 3 * TuneTiming.Rounds ? set[c] : c == 2 ? 0.87f : set[c];
        var tiedOut = new List<int>();
        Check(TuneTiming.Choose([1, 2, 3, 4], 0, Turned, confirm: false, tied: tiedOut, stop: TuneRounds.Every()) == 2 && tiedOut.SequenceEqual([2, 3, 1]),
            $"the head to head decides, not the median: its winner first in the set handed back for the real pass ({string.Join(" ", tiedOut)})");
        Check(TuneTiming.Choose([1, 2, 3, 4], 0, c => set[c], confirm: false, tied: tiedOut) == 3 && tiedOut.SequenceEqual([3, 2, 1]),
            "a tie a step re-times again in the real pass: the head to head's winner until it decides, the set handed back winner first");

        // A single pick (more than 3% faster than all in the first timing) timed again against the formula's choice: kept
        // when 3% faster again, the formula's choice when that is 3% faster, and within 3% of each other they tie, re-timed
        // head to head, the faster winning by any amount (where the formula's choice is 0.5% faster: the formula's choice;
        // 0.5% slower: the pick).
        float[] lead2 = [1f, 0.90f];
        int Pick(float again, float formulaRuns)
        {
            int n = 0;
            return TuneTiming.Choose([1, 2], 0, c => n++ < 2 * TuneTiming.Rounds ? lead2[c] : c == 1 ? again : formulaRuns, stop: TuneRounds.Every());
        }

        Check(Pick(0.90f, 1f) == 1 && Pick(1.10f, 1f) == 0, "confirmed 3% faster: the pick; 3% slower: the formula's choice");
        Check(Pick(0.995f, 1f) == 1 && Pick(1.005f, 1f) == 0, "within 3% when timed again: a tie re-timed head to head, the faster by half a percent wins either way");
        var pair = new List<int>();
        var timedAgain = new float[1];
        int m = 0;
        Check(TuneTiming.Choose([1, 2], 0, c => m++ < 2 * TuneTiming.Rounds ? lead2[c] : c == 1 ? 1.005f : 1f, confirmation: timedAgain, tied: pair, stop: TuneRounds.Every()) == 0
              && pair.SequenceEqual([0, 1]) && MathF.Abs(timedAgain[0] - 1.005f) < 1e-5f,
            $"the pick and the formula's choice handed back as a tie, its winner first ({string.Join(" ", pair)}; timed again {timedAgain[0]:F3})");
        float[] lead = [1f, 0.85f, 0.70f];
        Check(TuneTiming.Choose([10, 20, 30], 0, c => lead[c], tied: tiedOut) == 2 && tiedOut.Count == 0, "a clear lead keeps the fastest; no tie set");
        int calls = 0;
        TuneTiming.Choose([1, 2, 3], 0, _ => { calls++; return 1f; }, stop: TuneRounds.Every());
        Check(calls == 2 * 2 * TuneTiming.Rounds + 3 * TuneTiming.Rounds && TuneTiming.Rounds == 24, $"24 rounds of pairs, then the three-way tie 24 rounds head to head ({calls} timings)");

        // Head to head: every tied lane once a round, forwards then backwards (A B B A), the least total wins by any amount,
        // and a clock drifting through the rounds slows each alike.
        var turns = new List<int>();
        TuneTiming.HeadToHead([5, 7], c => { turns.Add(c); return 1f; }, rounds: 4);
        Check(turns.SequenceEqual([5, 7, 7, 5, 5, 7, 7, 5]), "head to head in the order A B B A");
        Check(TuneTiming.HeadToHead([0, 1], c => c == 0 ? 1f : 0.995f) == 1, "the faster by half a percent wins");
        float clock = 1f;
        Check(TuneTiming.HeadToHead([0, 1], c => (c == 0 ? 1f : 0.995f) * (clock *= 0.99f)) == 1, "under a rising clock as well");
        clock = 1f;
        Check(TuneTiming.HeadToHead([0, 1], c => (c == 0 ? 0.995f : 1f) * (clock *= 1.01f)) == 0, "and a falling one");

        // A busy device: past the limit at the start or the end; an idle fill's refusal is measured again until kept.
        Check(TuneTiming.Busy(265.5f, 268.1f, 152.4f, 0.039f) && TuneTiming.Busy(159.4f, 155.7f, 152.4f, 0.039f), "busy past the limit at the start or the end");
        Check(!TuneTiming.Busy(154.0f, 155.0f, 152.4f, 0.039f) && !TuneTiming.Busy(float.NaN, 155.0f, 152.4f, 0.039f), "not busy within it (no start: the end alone)");
        int refusals = 2;
        Check(TuneTiming.Retried(_ => refusals-- <= 0) == 3 && refusals < 0, "two refusals, then kept: three attempts");
        Check(TuneTiming.Retried(_ => true) == 1, "kept at once: one attempt");
        var seen = new List<int>();
        Check(TuneTiming.Retried(n => { seen.Add(n); return false; }) == TuneTiming.BusyAttempts && seen.SequenceEqual([0, 1, 2]), "busy throughout: three attempts, then left");
        Check(TuneTiming.Retried(_ => false, 1) == 1, "one attempt without IDRAK_TUNE_BUSY");

        // A lane's split as its launches take it (LaneCarve, handed to each launch): none by default; each of the splits
        // (both ends and the driver's own) kept as given; a lane inside another's takes its own, the list kept, and keeps
        // the enclosing one's where its own is unknown.
        var none = default(CudaBackend.LaneCarve);
        Check(!none.Given && none.Carveout == CudaBackend.NoCarveout && none.Functions is null, "no split by default: each kernel launched as it is");
        Check(!new CudaBackend.LaneCarve(CudaBackend.NoCarveout).Given, "NoCarveout gives none");
        foreach (int carveout in new[] { -1, 0, 100 })
        {
            var given = new CudaBackend.LaneCarve(carveout);
            Check(given.Given && given.Carveout == carveout, $"the split {carveout} given and kept as it is");
        }

        var list = new List<CudaFunction>();
        var measured = new CudaBackend.LaneCarve(100, list);
        Check(measured.With(0) is { Given: true, Carveout: 0 } inner && inner.Functions == list, "a lane inside another's: its own split, the list kept");
        Check(measured.With(CudaBackend.NoCarveout) is { Given: false } bare && bare.Functions == list, "its own split none: none, the list kept");
        Check(measured.Within(CudaBackend.NoCarveout) is { Given: true, Carveout: 100 } kept && kept.Functions == list, "its own split unknown: the enclosing one's");
        Check(measured.Within(-1) is { Carveout: -1 } own && own.Functions == list, "its own split known: it, the list kept");
        Check(none.Within(CudaBackend.NoCarveout) is { Given: false }, "no enclosing split, none of its own: none");
    }

    // A device whose points are never passed (the host always ahead): every segment counts, none is ever timed.
    private sealed class NeverPassedClock : IPassClock
    {
        public void Mark(int slot)
        {
        }

        public bool Reached(int slot) => false;

        public float Between(int from, int to) => 0f;

        public void Await(int slot)
        {
        }
    }

    // Pure (no device): every way a tie's re-time could stay open ends in bounded time (PassRetimes, CpuRetimes, StepRetimes).
    internal static void TuneTiesBounded(Device device)
    {
        CpuOnly(device);

        // Lanes equal by construction, every segment timed: decided over its samples, within its samples' uses and the
        // uses that learn its places.
        var equal = new PassRetimes();
        var clock = new FakePassClock();
        int e = equal.Open([3, 7]);
        int uses = 0;
        long launches = 0;
        while (uses < 1000 && equal.Ready() < 0)
        {
            equal.Use(e, ++launches, clock);
            clock.Now += 1.0;
            equal.Drain(clock);
            uses++;
        }

        int bound = equal[e].Samples + 16 + PassRetimes.InFlight;
        Check(equal.Ready() == e && equal[e].Complete && uses <= bound, $"equal lanes: decided over every sample in {uses} uses (at most {bound})");
        equal[e].Decide(new float[2]);
        Check(equal[e].Decided >= 0 && !equal.Pending, "decided, nothing pending");

        // Every sample taken, none ever timed: the set's further uses count (TieRetime.Exhausted), then it is decided with
        // what it has: no group, its first lane.
        var untimed = new PassRetimes();
        var never = new NeverPassedClock();
        int u = untimed.Open([4, 9]);
        uses = 0;
        launches = 0;
        while (uses < 5000 && untimed.Ready() < 0)
        {
            untimed.Use(u, ++launches, never);
            untimed.Drain(never);
            uses++;
        }

        int heldBound = untimed[u].Samples + 16 + PassRetimes.InFlight + PassRetimes.Stale + 2;
        Check(untimed.Ready() == u && untimed[u].Exhausted && !untimed[u].Complete && uses <= heldBound,
            $"samples taken and never timed: spent after {uses} uses (at most {heldBound}), not held for good");
        Check(untimed[u].Decide(new float[2]) == 0 && untimed[u].Value == 4, "decided with what it had: no group, the head to head's winner");

        // A set no pass can time (CpuRetimes.PassEnds marks it): not pending, ready, closed on its first lane.
        var orphan = new PassRetimes();
        int o = orphan.Open([2, 5]);
        orphan.Use(o, 1, clock);
        Check(orphan.Pending, "reached: pending");
        orphan[o].Untimeable = true;
        Check(!orphan.Pending && orphan.Ready() == o, "one no pass can time: not pending, ready");
        Check(orphan[o].Decide(new float[2]) == 0 && orphan[o].Value == 2 && orphan[o].ClosedText.Contains("threads whose pass is not timed", StringComparison.Ordinal),
            $"closed on its measurement's winner, saying why ({orphan[o].ClosedText})");

        var limit = ComputeResources.RetimeLimit;
        var hidden = CpuRetimes.Hidden;
        try
        {
            // Past the re-time's limit: a pass's set from its opening, a decoding step's from its first chunk.
            ComputeResources.RetimeLimit = TimeSpan.FromMilliseconds(200);
            var late = new PassRetimes();
            int l = late.Open([6, 8]);
            late.Use(l, 1, clock);
            Check(!late[l].Overdue && late.Pending, "within the limit: pending");
            Thread.Sleep(300);
            Check(late[l].Overdue && !late.Pending && late.Ready() == l, "past the limit: not pending, ready");
            Check(late[l].Decide(new float[2]) == 0 && late[l].Value == 6 && late[l].ClosedText.Contains("IDRAK_RETIME_LIMIT_S", StringComparison.Ordinal),
                $"closed on its first lane, naming the limit ({late[l].ClosedText})");

            var steps = new StepRetimes();
            int s1 = steps.Open([3, 4]);
            steps.Asked(s1, 1);
            Check(steps.Next(1, out int none) == s1 && none < 0 && steps.Pending(1), "a step's set takes the chunks: pending");
            Thread.Sleep(300);
            Check(!steps.Pending(1), "past the limit since its first chunk: not pending");
            int again = steps.Next(1, out int settled);
            Check(settled == s1 && steps.Decided(s1) && steps.Value(s1) == 3 && again < 0 && steps.CostText(s1).Contains("IDRAK_RETIME_LIMIT_S", StringComparison.Ordinal),
                $"closed on its first lane at the next recording ({steps.CostText(s1)})");
            ComputeResources.RetimeLimit = TimeSpan.Zero;
            var unbounded = new PassRetimes();
            int z = unbounded.Open([1, 2]);
            unbounded.Use(z, 1, clock);
            Thread.Sleep(5);
            Check(!unbounded[z].Overdue && unbounded.Pending, "a limit of 0: none");
            ComputeResources.RetimeLimit = limit;

            // The CPU's tie used only on a thread whose pass is not timed: closed on its measurement's winner at the pass's
            // end, its choice kept, nothing left pending.
            CpuRetimes.Hidden = false;
            CpuRetimes.Forget();
            int kept = -1;
            string how = "";
            int code = CpuRetimes.Open([5, 6], (lane, way) => (kept, how) = (lane, way), "a test's read");
            Check(CpuRetimes.IsCode(code), "the tie opened: its code");
            var owner = new Thread(() =>
            {
                CpuRetimes.Use(code);                                        // the thread whose pass is timed
                CpuRetimes.PassEnds();
            });
            owner.Start();
            owner.Join();
            for (int i = 0; i < 10; i++)
            {
                CpuRetimes.Use(code);                                        // this thread's: not the timed pass's
            }

            Check(CpuRetimes.OpenSites.Count == 1 && CpuRetimes.OpenSites[0].Contains("a test's read", StringComparison.Ordinal)
                  && CpuRetimes.OpenSites[0].Contains("uses on other threads", StringComparison.Ordinal), $"the open tie named, its other threads' uses counted ({string.Join("; ", CpuRetimes.OpenSites)})");
            CpuRetimes.PassEnds();
            Check(kept == 5 && how.Contains("threads whose pass is not timed", StringComparison.Ordinal) && !CpuRetimes.Pending && CpuRetimes.OpenSites.Count == 0,
                $"closed on its measurement's winner at the pass's end and kept ({kept}: {how})");
        }
        finally
        {
            ComputeResources.RetimeLimit = limit;
            CpuRetimes.Hidden = hidden;
            CpuRetimes.Forget();
        }
    }

    // A device's points as a test plays them: each mark takes the device time the test has reached, and a point counts as
    // passed once `Lag` later points are marked (the host that far ahead); Lag 0: the device idle, every point passed at once.
    private sealed class FakePassClock : IPassClock
    {
        private readonly double[] _at = new double[PassRetimes.Points];
        private readonly long[] _order = new long[PassRetimes.Points];
        private long _marks;

        public double Now { get; set; }

        public int Lag { get; set; } = 3;

        public void Mark(int slot) => (_at[slot], _order[slot]) = (Now, _marks++);

        public bool Reached(int slot) => _order[slot] < _marks - Lag;

        public float Between(int from, int to) => (float)(_at[to] - _at[from]);

        public void Await(int slot) => _marks += Lag + 1;
    }

    // The CPU's in-pass re-time (CpuRetimes) on a played pass: each use's segment spins for its lane's cost.
    internal static void CpuTiesInPass(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var hidden = CpuRetimes.Hidden;
        var groupHidden = CpuRetimes.GroupHidden;
        try
        {
            CpuRetimes.Hidden = false;
            CpuRetimes.GroupHidden = false;                                // the grouped play's points (IDRAK_CPU_HIDE=retime.group may be set)
            CpuRetimes.Forget();
            static void Spin(double us)
            {
                long end = System.Diagnostics.Stopwatch.GetTimestamp() + (long)(us * System.Diagnostics.Stopwatch.Frequency / 1e6);
                while (System.Diagnostics.Stopwatch.GetTimestamp() < end)
                {
                }
            }

            // A pass timed on another thread, its tie forgotten undecided (as a test before this one, or ForgetChoices, leaves
            // it): that thread holds nothing after, so this thread's pass below is timed.
            int elsewhere = CpuRetimes.Open([3, 4], (_, _) => { });
            Task.Run(() => CpuRetimes.Use(elsewhere)).Wait();
            CpuRetimes.Forget();

            // Lanes 7 (the head to head's winner) and 9: 9 a third slower in the pass; another set (lanes 2, 1: 1 an eighth
            // slower) used after it, each use of x followed by y's. Played twice: the first warms the code the uses run.
            int decidedX = -1, decidedY = -1, uses = 0, upset = 0;
            string howX = "", howY = "";
            bool ran7 = false, ran9 = false;
            for (int round = 0; round < 2; round++)
            {
                CpuRetimes.Forget();
                (decidedX, decidedY, uses, upset, ran7, ran9) = (-1, -1, 0, 0, false, false);
                int x = CpuRetimes.Open([7, 9], (lane, way) => (decidedX, howX) = (lane, way));
                int y = CpuRetimes.Open([2, 1], (lane, way) => (decidedY, howY) = (lane, way));
                Check(CpuRetimes.IsCode(x) && CpuRetimes.IsCode(y) && !CpuRetimes.Pending,
                    "an open tie is kept as its code; none pending before the pass uses it");
                for (; uses < 4000 && (decidedX < 0 || decidedY < 0); uses++)
                {
                    int lx = decidedX >= 0 ? decidedX : CpuRetimes.Use(x);
                    (ran7, ran9) = (ran7 | lx == 7, ran9 | lx == 9);
                    Spin(lx == 9 ? 120 : 90);
                    if (uses == 6)
                    {
                        CpuRetimes.Measured();                             // a measurement inside the segment: taken again
                        Spin(400);
                        upset++;
                    }

                    int ly = decidedY >= 0 ? decidedY : CpuRetimes.Use(y);
                    Spin(ly == 1 ? 90 : 80);
                }
            }

            Check(decidedX == 7 && decidedY == 2 && ran7 && ran9 && !CpuRetimes.Pending,
                $"the lane faster in the pass wins ({decidedX}, {decidedY} after {uses} uses, {upset} segment upset: x {howX}; y {howY})");

            // Two weights of one shape: the tie's code kept in this process's record (TieEntry, KeepHere) as the measurement
            // that opened it keeps it; each weight's use reads it there (then from its own settled slot) and takes the set's
            // turn, so the samples cover both places; once decided, both read the decision from the record. The machine's file
            // (here a folder of the test's own) gets the decision alone, never a tie's code.
            string? cache = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
            _ = Idrak.Abstraction.Devices.Cpu.CpuChoices.TryGet("test", "load", out _);   // the machine's file read as it is set
            string folder = Path.Combine(Path.GetTempPath(), "idrak-cpu-tie-" + Guid.NewGuid().ToString("N"));
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
            static bool CodeSaved() => Idrak.Abstraction.Devices.Cpu.CpuChoices.FilePath is { } file && File.Exists(file)
                && File.ReadAllLines(file).Any(line => line.Contains("\tretime ", StringComparison.Ordinal));
            try
            {
                for (int round = 0; round < 2; round++)
                {
                    CpuRetimes.Forget();
                    string group = "test tie of two weights", variant = "c-test";
                    int decided = -1;
                    int code = CpuRetimes.Open([7, 9], (lane, _) =>
                    {
                        Idrak.Abstraction.Devices.Cpu.CpuChoices.Keep(group, variant, lane.ToString(System.Globalization.CultureInfo.InvariantCulture));
                        decided = lane;
                    });
                    Idrak.Abstraction.Devices.Cpu.CpuChoices.KeepHere(group, variant, Idrak.Abstraction.Devices.Cpu.CpuBackend.TieEntry(code));
                    bool savedOpen = CodeSaved();
                    var weights = new[] { new Idrak.Abstraction.Devices.Cpu.ProductLanes(), new Idrak.Abstraction.Devices.Cpu.ProductLanes() };
                    var ran = new bool[2, 10];
                    int turns = 0;
                    for (; turns < 4000 && decided < 0; turns++)
                    {
                        for (int w = 0; w < 2; w++)
                        {
                            int lane = Idrak.Abstraction.Devices.Cpu.CpuBackend.WeightTurn(weights[w], 1, group, variant, [7, 9]) ?? -1;
                            ran[w, Math.Max(0, lane)] = true;
                            Spin(lane == 9 ? 120 : 90);
                        }
                    }

                    int after0 = Idrak.Abstraction.Devices.Cpu.CpuBackend.WeightTurn(weights[0], 1, group, variant, [7, 9]) ?? -1;
                    int after1 = Idrak.Abstraction.Devices.Cpu.CpuBackend.WeightTurn(weights[1], 1, group, variant, [7, 9]) ?? -1;
                    bool savedDecided = Idrak.Abstraction.Devices.Cpu.CpuChoices.FilePath is { } saved && File.Exists(saved)
                        && File.ReadAllLines(saved).Any(line => line.StartsWith(group + " " + variant + "\t7\t", StringComparison.Ordinal));
                    Check(!savedOpen && !CodeSaved() && savedDecided, $"the machine's file gets the decision alone, never the open tie's code (open: {savedOpen}, decided saved: {savedDecided})");
                    if (round == 1)
                    {
                        Check(decided == 7 && ran[0, 7] && ran[0, 9] && ran[1, 7] && ran[1, 9] && after0 == 7 && after1 == 7,
                            $"two weights of one shape both take the tie's turns from the record and read its decision ({decided} after {turns} uses; after: {after0}, {after1})");
                    }
                }
            }
            finally
            {
                Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", cache);
                if (Directory.Exists(folder))
                {
                    Directory.Delete(folder, recursive: true);
                }
            }

            // A tie used at one place a pass (`one`: a prompt's first norm) beside one used at 70 (`many`), each pass followed by
            // work no tie uses (the decoding steps): `many`, decided first, keeps its code and marks the pass until `one` is
            // decided, and `one`, unused for PassRetimes.Stale points while `many` is used, takes the head to head's winner in
            // the first pass. A use reads the decision only once it is kept (the record holds the tie's code until then).
            CpuRetimes.Forget();
            {
                int decidedOne = -1, decidedMany = -1, passes = 0;
                string howOne = "";
                int many = CpuRetimes.Open([7, 9], (lane, _) => decidedMany = lane);
                int one = CpuRetimes.Open([2, 1], (lane, way) => (decidedOne, howOne) = (lane, way));
                for (; passes < 20 && (decidedOne < 0 || decidedMany < 0); passes++)
                {
                    int lo = decidedOne >= 0 ? decidedOne : CpuRetimes.Use(one);
                    Spin(lo == 1 ? 60 : 50);
                    for (int place = 0; place < 70; place++)
                    {
                        int lm = decidedMany >= 0 ? decidedMany : CpuRetimes.Use(many);
                        Spin(lm == 9 ? 30 : 20);
                    }

                    CpuRetimes.PassEnds();
                    Spin(1000);                                            // the decoding steps: no tie used
                }

                Check(decidedOne == 2 && decidedMany is 7 or 9 && passes == 1 && howOne.Contains("the pass no longer reaching it", StringComparison.Ordinal) && !CpuRetimes.Pending,
                    $"a tie used at one place a pass beside a tie used at 70 is decided in the first pass by the head to head's winner ({decidedOne}, {decidedMany} after {passes} passes: {howOne})");
            }

            // A tie the pass uses at one place, alone: each sample is its use's segment to the pass's end (CpuRetimes.PassEnds),
            // none of the 2 ms of work after it.
            CpuRetimes.Forget();
            {
                int decided = -1, passes = 0;
                string how = "";
                int alone = CpuRetimes.Open([2, 1], (lane, way) => (decided, how) = (lane, way));
                for (; passes < 40 && decided < 0; passes++)
                {
                    int lane = CpuRetimes.Use(alone);
                    Spin(lane == 1 ? 300 : 200);
                    CpuRetimes.PassEnds();
                    Spin(2000);
                }

                var samples = how.Split(", relative ")[0].Split('=').Skip(1).Select(part => double.Parse(part.Split(' ')[0], System.Globalization.CultureInfo.InvariantCulture)).ToList();
                Check(decided == 2 && samples.Count == 2 && samples.All(us => us < 1500) && !CpuRetimes.Pending,
                    $"a tie alone at one place a pass is timed to the pass's end, not over the work after it ({decided} after {passes} passes: {how})");
            }

            // Two ties asked at one point (CpuRetimes.GroupPoint, as a grouped pass asks its parts' lanes), the group's work after
            // both: each sample is the whole group's work (not the moment between two choices), one set sampling while the
            // other runs the lane it stands for, and each decides by its own lane's cost.
            CpuRetimes.Forget();
            {
                int decidedA = -1, decidedB = -1, groups = 0;
                string howA = "", howB = "";
                int a = CpuRetimes.Open([7, 9], (lane, way) => (decidedA, howA) = (lane, way));
                int b = CpuRetimes.Open([2, 1], (lane, way) => (decidedB, howB) = (lane, way));
                for (; groups < 4000 && (decidedA < 0 || decidedB < 0); groups++)
                {
                    long point = CpuRetimes.GroupPoint();
                    int la = decidedA >= 0 ? decidedA : CpuRetimes.Use(a, point);
                    int lb = decidedB >= 0 ? decidedB : CpuRetimes.Use(b, point);

                    Spin(60 + (la == 9 ? 40 : 0) + (lb == 1 ? 40 : 0));
                }

                static List<double> Samples(string how) =>
                    [.. how.Split(", relative ")[0].Split('=').Skip(1).Select(part => double.Parse(part.Split(' ')[0], System.Globalization.CultureInfo.InvariantCulture))];
                Check(decidedA == 7 && decidedB == 2 && Samples(howA) is { Count: 2 } sa && sa.All(us => us >= 50) && Samples(howB) is { Count: 2 } sb && sb.All(us => us >= 50)
                      && !CpuRetimes.Pending,
                    $"two ties at one point each decide by the group's work ({decidedA}, {decidedB} after {groups} groups: {howA}; {howB})");
                CpuRetimes.GroupHidden = true;
                Check(CpuRetimes.GroupPoint() == 0 && CpuRetimes.GroupPoint() == 0, "IDRAK_CPU_HIDE=retime.group: no group's point (a point a choice, as before)");
                CpuRetimes.GroupHidden = false;
            }

            // On another thread (a parallel loop's worker) while the sets are timed: the standing lane, untimed.
            CpuRetimes.Forget();
            int z = CpuRetimes.Open([4, 5], (_, _) => { });
            _ = CpuRetimes.Use(z);
            int other = -2;
            var worker = new Thread(() => other = CpuRetimes.Use(z));
            worker.Start();
            worker.Join();
            Check(other == 4, $"another thread's use runs the standing lane ({other})");

            CpuRetimes.Forget();
            CpuRetimes.Hidden = true;
            Check(CpuRetimes.Open([7, 9], (_, _) => { }) == 7, "IDRAK_CPU_HIDE=retime.pass: the head to head's winner, no re-time");
        }
        finally
        {
            CpuRetimes.Hidden = hidden;
            CpuRetimes.GroupHidden = groupHidden;
            CpuRetimes.Forget();
        }
    }

    // Pure (no device): StepRetimes with a played decode, as CudaBackend.Retime.cs and VulkanBackend.Retime.cs drive it: each
    // chunk replays the latest recording, recorded again where the epoch moved.
    // A gate/up pair's step played: the fused pass E (12, the replay's winner) against its composition (0), whose group G (16
    // the replay's winner, 0 each product by its own lane) and the products' route R (62 the replay's winner, 76) are choices
    // inside it, opened before E (measured in its first runs). A step's time by the lanes it runs: fused 8668; composed with
    // G 16 8699, with G 0 and R 62 8670, with G 0 and R 76 8490. E timed with the replay's inner winners loses to the fused
    // pass; with G and R decided first in the step, the composition wins.
    internal static void TuneInnerFirst(Device device)
    {
        CpuOnly(device);
        var steps = new StepRetimes();
        int r = steps.Open([62, 76]), g = steps.Open([16, 0]), e = steps.Open([12, 0]);
        float Time() => steps.Value(e) == 12 ? 8668f : steps.Value(g) == 16 ? 8699f : steps.Value(r) == 62 ? 8670f : 8490f;
        var order = new List<string>();
        long capture = 0;
        for (int chunk = 0; chunk < 200 && !(steps.Decided(e) && steps.Decided(g) && steps.Decided(r)); chunk++)
        {
            // A recording of the step: E always; its composition asks G; G's composition asks R.
            long epoch = steps.Epoch;
            capture++;
            steps.Asked(e, capture);
            if (steps.Value(e) == 0)
            {
                steps.Asked(g, capture);
                if (steps.Value(g) == 0)
                {
                    steps.Asked(r, capture);
                }
            }

            if (steps.Next(capture, out _) < 0)
            {
                break;
            }

            if (steps.Epoch != epoch)
            {
                continue;                                                    // a value moved: the step is recorded again first
            }

            int decided = steps.Sample(Time(), Time());
            if (decided >= 0)
            {
                order.Add(decided == r ? "route" : decided == g ? "group" : "pair");
            }
        }

        Check(steps.Decided(e) && steps.Value(e) == 0 && steps.Value(g) == 0 && steps.Value(r) == 76 && order.SequenceEqual(["route", "group", "pair"]),
            $"inner choices first: the route decided 76, the group 0, then the pair's composition 0 over the fused pass ({string.Join(" ", order)}; "
            + $"pair {(steps.Decided(e) ? steps.Value(e) : -1)}, group {(steps.Decided(g) ? steps.Value(g) : -1)}, route {(steps.Decided(r) ? steps.Value(r) : -1)})");

        // A set opened as no inner choice (a lane's own setting the backend keeps out of inner first) is never taken first:
        // the outer set, asked with it on its second lane, takes its chunks undisturbed and decides first.
        var kept = new StepRetimes();
        int setting = kept.Open([5, 6], inner: false), outer = kept.Open([1, 2]);
        var keptOrder = new List<int>();
        for (long at = 1; at < 40 && !kept.Decided(outer); at++)
        {
            kept.Asked(outer, at);
            if (kept.Value(outer) == 2)
            {
                kept.Asked(setting, at);
            }

            int active = kept.Next(at, out _);
            keptOrder.Add(active);
            kept.Sample(1f, 1f);
        }

        Check(kept.Decided(outer) && !kept.Decided(setting) && !kept.Held(outer) && keptOrder.All(a => a == outer),
            $"a set opened as no inner choice waits its turn: the outer set decides first, never held ({string.Join(" ", keptOrder)})");

        // CUDA keeps a lane's own settings (its split, rows and warps: the lane key's variant · 100000 + a code) out of inner
        // first unless ComputeResources.StepInnerLanes is set; the choices among compositions and kernels count.
        var route = new TuneKey(TuneOp.ProductRoute, 6000, 1, 6144, 2048, 16, 0, 1);
        Check(!CudaBackend.IsLaneKey(route) && !CudaBackend.IsLaneKey(route with { Variant = 7000 }) && !CudaBackend.IsLaneKey(route with { Variant = 4000 })
              && CudaBackend.IsLaneKey(route with { Variant = 6000 * 100000 + 90000 + 76 }) && CudaBackend.IsLaneKey(route with { Variant = 6000 * 100000 + 6051 }),
            "a lane's own settings' keys are told apart from the route's, the group's and the fused pair's");

        // The step's band: every candidate within it of the winner joins the tie, fastest first; none past it.
        var tied = new List<int> { 2, 0 };
        TuneTiming.WidenForStep(tied, 2, [1.00f, 1.20f, 0.95f, 1.04f, 1.06f], 0.10);
        var single = new List<int>();
        TuneTiming.WidenForStep(single, 0, [0.90f, 1.20f, 0.97f], 0.10);
        var none = new List<int>();
        TuneTiming.WidenForStep(none, 0, [0.90f, 1.20f], 0.10);
        var off = new List<int> { 1, 0 };
        TuneTiming.WidenForStep(off, 1, [1.00f, 0.95f, 1.00f], 0);
        Check(tied.SequenceEqual([2, 0, 3]) && single.SequenceEqual([0, 2]) && none.Count == 0 && off.SequenceEqual([1, 0]),
            $"the step's band: 3 (4 % behind) joins, 4 (11.6 %) does not; a single winner becomes a tie; none within: none; band 0: unchanged ({string.Join(" ", tied)} | {string.Join(" ", single)} | {string.Join(" ", none)} | {string.Join(" ", off)})");
    }

    internal static void TuneTiesInStep(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        // Two sets the step holds: s (lanes 7, the replay's winner, and 8: a step 2 % faster by 8) and t (lanes 1 and 2, 2's
        // step 10 % slower), t opened last (a lane's own choice is measured before its lane's tie opens: the newest first).
        var steps = new StepRetimes();
        int s = steps.Open([7, 8]), t = steps.Open([1, 2]);
        Check(StepRetimes.IsCode(StepRetimes.Code(s), out int place) && place == s && !PassRetimes.IsCode(StepRetimes.Code(s), out _)
            && !StepRetimes.IsCode(PassRetimes.Code(0), out _), "a step set's code stands for its place, apart from the pass sets' codes");
        long capture = 0, recorded = -1, epochAt = -1;
        int sValue = 0, tValue = 0, chunks = 0, stale = 0;
        var turns = new List<int>();
        void Record()
        {
            capture++;
            steps.Asked(s, capture);
            steps.Asked(t, capture);
            (sValue, tValue, recorded, epochAt) = (steps.Value(s), steps.Value(t), capture, steps.Epoch);
        }

        Record();
        while (steps.Pending(recorded) && chunks < 64)
        {
            if (steps.Epoch != epochAt)
            {
                Record();                                                  // the generator records the step again
            }

            int active = steps.Next(recorded, out _);
            if (steps.Epoch != epochAt)
            {
                stale++;
                continue;                                                  // a stale recording is not timed
            }

            float step = (sValue == 8 ? 0.98f : 1f) * (tValue == 2 ? 1.1f : 1f);
            turns.Add(active == t ? tValue : sValue);
            steps.Sample(step, step);
            chunks++;
        }

        Check(steps.Decided(s) && steps.Value(s) == 8 && steps.Decided(t) && steps.Value(t) == 1,
            $"the lane faster in the step wins, by any amount ({steps.Value(s)}, {steps.Value(t)})");
        Check(turns.Take(4).SequenceEqual([1, 2, 2, 1]) && turns.Skip(4).Take(4).SequenceEqual([7, 8, 8, 7]) && chunks == 8,
            $"one set at a time, the newest first, its lanes in whole chunks A B B A ({string.Join(" ", turns)}; {stale} stale chunks)");
        Check(!steps.GaveUp(s) && !steps.GaveUp(t) && steps.Cost(s) is { Chunks: 4, Ending: "decided over every lane's chunks" } && steps.CostText(t).StartsWith("4 chunks timed in ", StringComparison.Ordinal),
            $"every lane's chunks run, forwards then backwards, the cost logged ({steps.CostText(s)}; {steps.CostText(t)})");

        // Lanes closer than a chunk's halves do still run every chunk: a step set takes no look after its chunks forwards,
        // which carry the step's drift the chunks backwards cancel (a 7-lane head set misread so kept a lane 2 % slower).
        var close = new StepRetimes();
        int c = close.Open([11, 12]);
        close.Asked(c, 1);
        int taken = 0;
        while (close.Pending(1) && taken < 8)
        {
            close.Next(1, out _);
            float mid = close.Value(c) == 12 ? 0.99f : 1f;                   // lane 12 1 % quicker, a chunk's halves 3 % apart
            close.Sample(mid * 0.985f, mid * 1.015f);
            taken++;
        }

        Check(close.Decided(c) && !close.GaveUp(c) && close.Value(c) == 12 && taken == 4 && close.Cost(c) is { Chunks: 4, Ending: "decided over every lane's chunks" },
            $"lanes closer than a chunk's halves: every chunk run, the faster lane winning ({close.Value(c)}, {taken} chunks; {close.CostText(c)})");

        // A decoding step's segment set (HIP's ties of a step's size) is marked so a fill decodes for it
        // (Backend.StepChoicesOpen); the mark changes nothing in its re-time, and no set is pending before its first use.
        var segments = new PassRetimes();
        int plainSet = segments.Open([1, 2]), stepSet = segments.Open([3, 4], step: true);
        Check(!segments[plainSet].Step && segments[stepSet].Step && !segments.StepPending && !segments.Pending,
            "a step's segment set is marked as one; none pending before its first use");

        // A set the latest recording did not ask (its choice left the step): decided with what it has when the chunks move on.
        var gone = new StepRetimes();
        int u = gone.Open([3, 4]), w = gone.Open([5, 6]);
        gone.Asked(u, 1);
        gone.Asked(w, 1);
        int first = gone.Next(1, out int none);
        gone.Sample(1f, 1f);                                               // one chunk of its first lane
        gone.Asked(u, 2);                                                  // the next recording asks u alone
        int next = gone.Next(2, out int settled);
        Check(first == w && none < 0 && settled == w && gone.Decided(w) && gone.Value(w) == 5 && next == u && !gone.Pending(3),
            "a set the step no longer asks keeps the replay's winner; the next asked set takes the chunks; a recording that asks none has none pending");

        // A prompt's tie over whole passes (the backends' PassBegins and PassEnds): lanes 3 (the head to head's winner) and
        // 4, a pass 3 % faster by 4; each pass asks the set, the next pass runs the turn's lane, one sample a pass.
        var passes = new StepRetimes(StepRetimes.PassChunks);
        int p = passes.Open([3, 4]);
        Check(StepRetimes.IsPassCode(StepRetimes.PassCode(p), out int passPlace) && passPlace == p && !StepRetimes.IsCode(StepRetimes.PassCode(p), out _)
            && !PassRetimes.IsCode(StepRetimes.PassCode(p), out _) && !StepRetimes.IsPassCode(StepRetimes.Code(p), out _),
            "a whole-pass set's code stands for its place, apart from the step sets' and the pass sets' codes");
        var passLanes = new List<int>();
        long pass = 0;
        int passValue = passes.Value(p);
        passes.Asked(p, ++pass);                                           // the first pass (it measured: not timed)
        for (int guard = 0; guard < 32 && !passes.Decided(p); guard++)
        {
            int active = passes.Next(pass, out _);
            passValue = passes.Value(p);
            passes.Asked(p, ++pass);
            passLanes.Add(passValue);
            if (active == p)
            {
                passes.Sample(passValue == 4 ? 9.7f : 10f);
            }
        }

        Check(passes.Decided(p) && passes.Value(p) == 4 && passLanes.SequenceEqual([3, 4, 4, 3, 3, 4, 4, 3]),
            $"one lane a pass, forwards then backwards, twice; the faster pass wins ({string.Join(" ", passLanes)} -> {passes.Value(p)})");
    }

    // Pure (no device): the wide form's lane a few rows' route measures against its other lanes' winner (CudaBackend.WideAgainst).
    internal static void TuneWideAgainst(Device device)
    {
        CpuOnly(device);
        var (rows, direct, words, wide) = CudaBackend.WideLanesForTests;
        int[] offered = [rows + 2, direct + 1, words + 3, words, wide + 3, wide + 2, wide + 1, wide];
        Check(CudaBackend.WideAgainst(words + 3, offered) == wide + 3, "the words direct lane's split 3: the wide form's split 3");
        Check(CudaBackend.WideAgainst(rows + 2, offered) == wide + 2 && CudaBackend.WideAgainst(direct + 1, offered) == wide + 1,
            "the rows and direct lanes: the wide form at their split");
        Check(CudaBackend.WideAgainst(rows + 2, [rows + 2, wide]) == -1, "the winner's split not offered: no head to head");
        Check(CudaBackend.WideAgainst(wide + 1, offered) == -1 && CudaBackend.WideAgainst(100, offered) == -1, "the wide form itself, or a lane of no rows split: none");

        var limits = CudaLimitFixtures.Documented(8, 6, 30);
        var own = limits.Lower("sizes.wide");
        Check(own.WideOwnSizes && !own.SizesJoint && !own.SizesEachRows && own.Lowered == "no sizes.wide", $"sizes.wide read by its name alone: {own.Lowered}");
        Check(!limits.WideOwnSizes && !limits.Lower("sizes.joint").WideOwnSizes, "no sizes.wide: the wide form measured once at the winner's split");
    }

    // Pure (no device): the counts of rows a few rows' stored product may take a measured choice from (CudaBackend.FewRowsWithin).
    // The telemetry's out-of-memory recoveries, kept as they come (a measurement's skipped candidate, a generator's prompt pass, a trainer's step).
    private sealed class Recoveries : Idrak.Abstraction.Diagnostics.ITelemetryHook
    {
        public List<Idrak.Abstraction.Diagnostics.OutOfMemoryRecovered> Seen { get; } = [];

        public Idrak.Abstraction.Diagnostics.TelemetryLevel Levels => Idrak.Abstraction.Diagnostics.TelemetryLevel.Devices;

        public void OnOutOfMemoryRecovered(in Idrak.Abstraction.Diagnostics.OutOfMemoryRecovered e)
        {
            lock (Seen)
            {
                Seen.Add(e);
            }
        }
    }

    // A measurement on a device whose memory limit leaves no room for one candidate's scratch (a block far past the room):
    // that candidate skipped and named, the others measured, their choice lent (this process only); with no candidate
    // fitting, the formula's choice, unmeasured and lent; neither an error for the caller.
    internal static void TuneCandidatesThatFit(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            Skip($"{device}: CUDA's measurements (the candidates' first runs)");
            return;
        }

        bool autotune = CudaBackend.Autotune;
        long? limit = ComputeResources.GpuMemoryLimit;
        var seen = new Recoveries();
        try
        {
            using var subscription = Idrak.Abstraction.Diagnostics.Telemetry.Subscribe(seen);
            CudaBackend.Autotune = true;
            cuda.ReleaseCachedMemory();
            ComputeResources.GpuMemoryLimit = cuda.GetMemoryUsage().InUse + (64L << 20);
            int far = 128 << 20;                                           // 512 MiB of floats: past the 64 MiB of room
            void Run(int candidate)
            {
                using var scratch = Tensor.Zeros([candidate == 3 || candidate >= 40 ? far : 1 << 10], device);
            }

            var key = new TuneKey(TuneOp.ProductRoute, 99993, 7, 11, 13);
            int lane = cuda.TuneForTests(key, [1, 2, 3], 0, Run);
            var skipped = seen.Seen.Where(e => e.Where == "tuning" && e.Policy == "skip candidate").ToList();
            Check(lane is 1 or 2 && skipped.Count == 1 && skipped[0].Action.Contains("candidate 3 skipped", StringComparison.Ordinal) && cuda.LentForTests(key),
                $"the candidate past the room skipped ({string.Join(" | ", skipped.Select(e => e.Action))}), {lane} chosen of the others, kept in this process only ({cuda.LentForTests(key)})");

            seen.Seen.Clear();
            var none = key with { A = 8 };
            int fallback = cuda.TuneForTests(none, [40, 50], 1, Run);
            Check(fallback == 50 && seen.Seen.Count(e => e.Policy == "skip candidate") == 2 && cuda.LentForTests(none),
                $"no candidate fitting: the formula's choice ({fallback}), unmeasured, kept in this process only");
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            CudaBackend.Autotune = autotune;
        }
    }

    // A replayed measurement (as a decoding step's lanes are measured: graphs over the operands rotated past the L2) in
    // which one candidate's run asks a block far past the room only as it is timed (its first run small): that candidate
    // skipped and named, the others measured, their choice lent; with every candidate's timed runs past the room, the
    // formula's choice, unmeasured and lent; neither an error for the caller.
    internal static void TuneReplayedCandidatesThatFit(Device device)
    {
        if (device.Backend is not CudaBackend cuda || !cuda.GraphsRecorded)
        {
            Skip($"{device}: CUDA's replayed measurements (graphs recorded)");
            return;
        }

        bool autotune = CudaBackend.Autotune;
        long? limit = ComputeResources.GpuMemoryLimit;
        var seen = new Recoveries();
        using var operand = Tensor.Zeros([1 << 16], device);
        try
        {
            using var subscription = Idrak.Abstraction.Diagnostics.Telemetry.Subscribe(seen);
            CudaBackend.Autotune = true;
            cuda.ReleaseCachedMemory();
            long room = 2L * cuda.Limits.L2Bytes + (128L << 20);                // the replay's rotated copies (twice the L2) and a margin
            ComputeResources.GpuMemoryLimit = cuda.GetMemoryUsage().InUse + room;
            int far = (int)Math.Min(int.MaxValue, (room + (512L << 20)) / sizeof(float));   // a block past the room
            void First(int candidate)
            {
                using var scratch = Tensor.Zeros([1 << 10], device);
            }

            void Timed(int candidate, Storage[] operands)
            {
                using var scratch = Tensor.Zeros([candidate == 3 || candidate >= 40 ? far : 1 << 10], device);
            }

            var key = new TuneKey(TuneOp.ProductRoute, 99994, 7, 11, 13);
            int lane = cuda.TuneReplayedForTests(key, [1, 2, 3], 0, First, [operand.Storage], Timed);
            var skipped = seen.Seen.Where(e => e.Where == "tuning" && e.Policy == "skip candidate").ToList();
            Check(lane is 1 or 2 && skipped.Count == 1 && skipped[0].Action.Contains("candidate 3 skipped as it was timed", StringComparison.Ordinal) && cuda.LentForTests(key),
                $"the candidate past the room as it is timed skipped ({string.Join(" | ", skipped.Select(e => e.Action))}), {lane} chosen of the others, kept in this process only ({cuda.LentForTests(key)})");

            seen.Seen.Clear();
            var none = key with { A = 8 };
            int fallback = cuda.TuneReplayedForTests(none, [40, 50], 1, First, [operand.Storage], Timed);
            Check(fallback == 50 && seen.Seen.Count(e => e.Policy == "skip candidate") == 2 && cuda.LentForTests(none),
                $"no candidate's timed runs fitting: the formula's choice ({fallback}), unmeasured, kept in this process only");
        }
        finally
        {
            ComputeResources.GpuMemoryLimit = limit;
            CudaBackend.Autotune = autotune;
        }
    }

    // A prompt's product measured (more rows than a decoding step's) whose candidates ask split partials of their own sizes:
    // the kept block grows by none of them, the measurement's block goes back when it ends (the memory in use as before);
    // a run outside a measurement, and a decoding step's product inside one, grow the kept block as before.
    internal static void TunePartialsNotKept(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            Skip($"{device}: CUDA's split partials");
            return;
        }

        bool autotune = CudaBackend.Autotune;
        try
        {
            CudaBackend.Autotune = true;
            int kept = cuda.KeptPartialsForTests, rows = 64;
            int larger = Math.Max(kept, 1 << 20) + (16 << 20);           // past the kept block: 64 MiB more
            cuda.ReleaseCachedMemory();
            long inUse = cuda.GetMemoryUsage().InUse;
            var key = new TuneKey(TuneOp.ProductRoute, 99994, 3, 5, 7);
            int lane = cuda.TuneForTests(key, [1, 2], 0, c => _ = cuda.PartialsForTests(c == 2 ? larger : 1 << 10, rows));
            long after = cuda.GetMemoryUsage().InUse;
            Check(lane is 1 or 2 && cuda.KeptPartialsForTests == kept && after - inUse < 4L * larger / 2,
                $"the measurement's {4L * larger >> 20} MiB of partials not kept (the kept block {cuda.KeptPartialsForTests} floats, was {kept}; in use {(after - inUse) >> 20} MiB more after it)");

            var step = key with { B = 6 };                                  // (another shape: no neighbour's choice lent to it)
            _ = cuda.TuneForTests(step, [1, 2], 0, c => _ = cuda.PartialsForTests(c == 2 ? larger : 1 << 10, 1));
            Check(cuda.KeptPartialsForTests >= larger, $"a decoding step's product measured keeps its partials, as a recorded step may read them ({cuda.KeptPartialsForTests} floats)");
            _ = cuda.PartialsForTests(larger + 1, rows);
            Check(cuda.KeptPartialsForTests >= larger + 1, "a run outside a measurement grows the kept block");
        }
        finally
        {
            CudaBackend.Autotune = autotune;
        }
    }

    internal static void TuneFewRowsLend(Device device)
    {
        CpuOnly(device);
        static int[] Within(int rows, double reach)
        {
            var into = new int[8];
            return into[..CudaBackend.FewRowsWithin(rows, reach, into)];
        }

        Check(Within(3, 1).SequenceEqual([4, 2, 5, 6]), $"3 rows within an octave, the nearest first: {string.Join(" ", Within(3, 1))}");
        Check(Within(8, 1).SequenceEqual([7, 6, 5, 4]) && Within(2, 1).SequenceEqual([3, 4]), $"8 rows: {string.Join(" ", Within(8, 1))}; 2 rows: {string.Join(" ", Within(2, 1))}");
        Check(Within(1, 1).Length == 0 && Within(4, 0).Length == 0 && !Within(2, 1).Contains(1), "one row neither lends nor borrows; a reach of 0 lends none");

        var limits = CudaLimitFixtures.Documented(8, 6, 30);
        var own = limits.Lower("rows.lend");
        Check(own.FewRowsOwn && !own.SizesEachRows && !own.WideOwnSizes && own.Lowered == "no rows.lend", $"rows.lend read by its name alone: {own.Lowered}");
        Check(!limits.FewRowsOwn && limits.Lower("ROWS.LEND").FewRowsOwn, "no rows.lend: a count no measurement reached takes its neighbour's; the name in any case");
    }

    // Pure (no device): the warm-up a CUDA replayed measurement takes before its timings (CudaBackend.ReplayWarm).
    internal static void TuneReplayWarm(Device device)
    {
        CpuOnly(device);
        Check(CudaBackend.ReplayWarm(double.MaxValue, settleEach: false) == TuneTiming.WarmMinMs && CudaBackend.ReplayWarm(200, settleEach: false) == TuneTiming.WarmMinMs,
            "after a pause (the first, or past the busy window): the clocks settled over the least warm-up");
        Check(CudaBackend.ReplayWarm(0, settleEach: false) is null && CudaBackend.ReplayWarm(199.9, settleEach: false) is null,
            "right after another: each graph replayed once, no settling");
        Check(CudaBackend.ReplayWarm(10, settleEach: true) is { } each && each > 0 && each < TuneTiming.WarmMinMs && CudaBackend.ReplayWarm(1000, settleEach: true) == TuneTiming.WarmMinMs,
            "settle.each: right after another the short warm-up, after a pause the least");

        var limits = CudaLimitFixtures.Documented(8, 6, 30);
        var settles = limits.Lower("settle.each");
        Check(settles.SettleEach && !settles.ReplayTiesAlone && !settles.WideOwnSizes && settles.Lowered == "no settle.each", $"settle.each read by its name alone: {settles.Lowered}");
        Check(!limits.SettleEach && !limits.Lower("retime.replay").SettleEach && limits.Lower("SETTLE.EACH").SettleEach, "no settle.each: settled once; the name in any case");
    }

    // Pure (no device): the split counts CUDA's decoding attention lanes offer (CudaBackend.DecodeSplitCounts).
    internal static void TuneDecodeSplitCounts(Device device)
    {
        CpuOnly(device);
        int[] Of(int limit, int blocks, int sms)
        {
            Span<int> values = stackalloc int[CudaBackend.SplitCountsLength];
            return values[..CudaBackend.DecodeSplitCounts(limit, blocks, sms, values)].ToArray();
        }

        string Text(int[] counts) => string.Join(" ", counts);
        Check(Of(10, 8, 70).SequenceEqual([1, 2, 3, 4, 6, 8, 9]), $"limit 10, 8 blocks a split, 70 SMs: one block an SM (9) after the others ({Text(Of(10, 8, 70))})");
        Check(Of(34, 8, 70).SequenceEqual([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 9, 18]), $"limit 34: one block an SM and two (9, 18) ({Text(Of(34, 8, 70))})");
        Check(Of(34, 8, 30).SequenceEqual([1, 2, 3, 4, 6, 8, 12, 16, 24, 32]), $"30 SMs: 4 and 8 are there already ({Text(Of(34, 8, 30))})");
        Check(Of(8, 8, 70).SequenceEqual([1, 2, 3, 4, 6, 8]), $"limit 8: 9 is past it ({Text(Of(8, 8, 70))})");
        Check(Of(64, 8, 70).Length <= CudaBackend.SplitCountsLength, "the counts fit the room the callers give them");
    }

    // Pure (no device): the kernel generators' digest (TuningCache.GeneratorDigest) the CUDA and HIP tuning identities hold.
    // Pure (no device): the Vulkan kernel generators' digest (VulkanBackend.GeneratorDigest) in the kernel choices' prefix,
    // and the shared file's builds of one device pruned to the newest few (VulkanBackend.PruneBuilds) on made-up lines.
    internal static void TuneVulkanBuilds(Device device)
    {
        CpuOnly(device);
        string digest = Idrak.Gpu.Vulkan.VulkanBackend.GeneratorDigest;
        string builder = Idrak.Abstraction.Devices.Cpu.CpuCode.Of(typeof(Idrak.Gpu.Vulkan.KernelBuilder));
        Console.WriteLine($"    Vulkan's generators {digest} (the SPIR-V builder's alone {builder})");
        Check(digest.Length == 16 && digest.All(char.IsAsciiHexDigit) && Idrak.Gpu.Vulkan.VulkanBackend.GeneratorDigest == digest && builder != digest,
            $"the generators' digest: 16 hex digits, the same in every call, another set's another ({digest}, {builder})");

        const string Key = "dev1/driver/1/ac", Shape = "/w512/subgroups/v7/MatMul 0 1 2 3 0 0 0\t1\tA";
        string a = new('a', 16), c = new('c', 16), d = new('d', 16), e = new('e', 16);
        string[] lines =
        [
            Key + "/storage-memory/2\tmapped-cached\tA",                      // the runtime's: never pruned
            "kernels/" + Key + Shape,                                          // stored before fingerprints were named
            "kernels/" + Key + "/g" + a + Shape,
            "kernels/dev2/driver/1/ac/g" + c + Shape,                           // another device's
            "kernels/" + Key + "/g" + c + Shape,
            "kernels/" + Key + "/g" + d + Shape,
            "kernels/" + Key + "/g" + a + "/w512/subgroups/v7/open MatMul 0 1 2 3 0 0 0\t1,2 step - 0 0\tA",
        ];
        var builds = Idrak.Gpu.Vulkan.VulkanBackend.StoredBuilds(lines, Key);
        Check(builds.SequenceEqual([a, d, c, ""]), $"the device's builds newest first by their latest line: {string.Join(" ", builds.Select(x => x.Length == 0 ? "(none)" : x[..1]))}");
        var three = Idrak.Gpu.Vulkan.VulkanBackend.PruneBuilds(lines, Key, e, 3, out int dropped);
        Check(dropped == 2 && three.Count == 5 && three[0] == lines[0] && three.Contains(lines[3]) && three.Contains(lines[2]) && three.Contains(lines[5]) && three.Contains(lines[6])
              && !three.Contains(lines[1]) && !three.Contains(lines[4]),
            $"three builds kept, the running one's (new, no line yet) and the newest two: {dropped} lines out ({string.Join(" | ", three)})");
        var two = Idrak.Gpu.Vulkan.VulkanBackend.PruneBuilds(lines, Key, c, 2, out dropped);
        Check(dropped == 2 && two.Contains(lines[4]) && two.Contains(lines[2]) && two.Contains(lines[6]) && !two.Contains(lines[5]) && !two.Contains(lines[1]),
            $"two builds kept, the running one's (an older line's) and the newest other: {dropped} lines out");
        var one = Idrak.Gpu.Vulkan.VulkanBackend.PruneBuilds(lines, Key, d, 0, out dropped);
        Check(dropped == 4 && one.SequenceEqual([lines[0], lines[3], lines[5]]), $"at least the running build's kept, other devices' and the runtime's lines as they are: {dropped} lines out");
    }

    internal static void TuneGeneratorDigest(Device device)
    {
        CpuOnly(device);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        string cuda = TuningCache.GeneratorDigest(typeof(Idrak.Gpu.Cuda.PtxKernels), typeof(Idrak.Gpu.Cuda.DescribedPlan));
        double firstMs = clock.Elapsed.TotalMilliseconds;
        string again = TuningCache.GeneratorDigest(typeof(Idrak.Gpu.Cuda.PtxKernels), typeof(Idrak.Gpu.Cuda.DescribedPlan));
        string ptxAlone = TuningCache.GeneratorDigest(typeof(Idrak.Gpu.Cuda.PtxKernels));
        string hip = TuningCache.GeneratorDigest(typeof(Idrak.Gpu.Hip.GcnKernels));
        Console.WriteLine($"    CUDA's generators {cuda} (made in {firstMs:F0} ms), PTX's alone {ptxAlone}, HIP's {hip}");
        Check(cuda.Length == 16 && cuda.All(char.IsAsciiHexDigit) && again == cuda, $"one set's digest is the same in every call ({cuda}, {again})");
        Check(ptxAlone != cuda && hip != cuda && hip != ptxAlone, $"another set of generators has another digest ({cuda}, {ptxAlone}, {hip})");
        string build = TuningCache.LibraryBuild("kernels' text", typeof(Idrak.Gpu.Cuda.PtxKernels), typeof(Idrak.Gpu.Cuda.DescribedPlan));
        string plain = TuningCache.LibraryBuild("kernels' text");
        Check(build.EndsWith($"; generators {cuda}", StringComparison.Ordinal) && build.StartsWith(plain + "; ", StringComparison.Ordinal) && !plain.Contains("generators", StringComparison.Ordinal),
            $"the library build names the generators' digest beside the main kernels' hash ({build} | {plain})");
    }

    // Pure (no device): a decoding step's set whose step time jumps inside it (seen on CUDA: a re-opened tie's first chunks
    // far slower after the CPU tuner left the device idle, the step's own speed back from one chunk to the next): played
    // as CudaBackend.Retime.cs and VulkanBackend.Retime.cs drive it, on made-up chunks: lanes 0 (the composition,
    // standing) and 12 (the fused pass, the faster), the device slower by a factor for the first three chunks.
    internal static void TuneStepDrift(Device device)
    {
        CpuOnly(device);
        Check(StepRetimes.Drift([3.0f, 3.0f, 1.9f, 1.9f, 3.0f, 3.0f, 3.0f, 3.0f], 2, 4) is > 0.57f and < 0.59f,
            "a lane whose chunks lie 3.0 and 1.9 apart drifted by their difference over the faster");
        Check(StepRetimes.Drift([1.99f, 1.85f, 1.86f, 1.85f, 1.9f, 1.9f, 1.9f, 1.9f], 2, 4) < 0.01f,
            "a chunk's slow half (the first replays after a recording) is no drift: each chunk counts as its faster half");

        double drift = ComputeResources.StepDrift;
        int restarts = ComputeResources.StepRestarts;
        try
        {
            Check(drift == 0.03 && restarts == 2 || Environment.GetEnvironmentVariable("IDRAK_TUNE_STEP_DRIFT") is not null
                  || Environment.GetEnvironmentVariable("IDRAK_TUNE_STEP_RESTARTS") is not null, $"defaults: 3 % and 2 restarts ({drift}, {restarts})");
            (ComputeResources.StepDrift, ComputeResources.StepRestarts) = (0.03, 2);
            var (chosen, chunks, restarted, ending) = PlayJump(slowChunks: 3);
            Check(chosen == 12 && chunks == 8 && restarted == 1 && ending.Contains("after starting them over 1 time", StringComparison.Ordinal),
                $"the jump restarts the set once; on chunks of one speed the fused pass wins ({chosen}, {chunks} chunks, {restarted} restarts; {ending})");
            var (even, evenChunks, evenRestarts, _) = PlayJump(slowChunks: 0, rampPerChunk: 0.005f);
            Check(even == 12 && evenChunks == 4 && evenRestarts == 0, $"an even drift (0.5 % a chunk) restarts nothing: A B B A cancels it ({even}, {evenChunks} chunks)");
            var (always, alwaysChunks, alwaysRestarts, _) = PlayJump(slowChunks: 3, everyPass: true);
            Check(always == 0 && alwaysChunks == 12 && alwaysRestarts == 2,
                $"a jump in every pass: the restarts capped at 2, the set decided on its last chunks ({always}, {alwaysChunks} chunks, {alwaysRestarts} restarts)");
            ComputeResources.StepRestarts = 0;
            var (unguarded, unguardedChunks, _, _) = PlayJump(slowChunks: 3);
            Check(unguarded == 0 && unguardedChunks == 4, $"with no restarts the jump decides: the composition ({unguarded}, {unguardedChunks} chunks)");
        }
        finally
        {
            (ComputeResources.StepDrift, ComputeResources.StepRestarts) = (drift, restarts);
        }

        bool refusedDrift = false, refusedRestarts = false;
        try { ComputeResources.StepDrift = 0; } catch (ArgumentOutOfRangeException) { refusedDrift = true; }
        try { ComputeResources.StepRestarts = -1; } catch (ArgumentOutOfRangeException) { refusedRestarts = true; }
        Check(refusedDrift && refusedRestarts && ComputeResources.StepDrift == drift && ComputeResources.StepRestarts == restarts,
            "a drift bound of 0 and a negative restart count are refused");

        // One set of lanes 0 and 12 decided on made-up chunks: the step's time a chunk, 1.63 times the lane's for the first
        // `slowChunks` (of each pass of four chunks, `everyPass`), times 1 + rampPerChunk for each chunk before; the lane
        // chosen, the chunks taken, the restarts and the set's ending.
        static (int Chosen, int Chunks, int Restarts, string Ending) PlayJump(int slowChunks, float rampPerChunk = 0, bool everyPass = false)
        {
            var steps = new StepRetimes();
            int set = steps.Open([0, 12]);
            steps.Asked(set, 1);
            int taken = 0;
            while (steps.Pending(1) && taken < 64)
            {
                steps.Next(1, out _);
                float lane = steps.Value(set) == 12 ? 1.85f : 1.89f;
                float time = lane * ((everyPass ? taken % 4 : taken) < slowChunks ? 1.63f : 1f) * (1 + rampPerChunk * taken);
                steps.Sample(time, time);
                taken++;
            }

            var (_, _, ending) = steps.Cost(set);
            return (steps.Value(set), taken, ending.Contains("over 1 time", StringComparison.Ordinal) ? 1 : ending.Contains("over 2 times", StringComparison.Ordinal) ? 2 : 0, ending);
        }
    }

    // Pure (no device): the share test and the first round's give-up of a prompt's whole-pass sets (PassSpread,
    // StepRetimes.GaveUp), and HipRetimes' passes on made-up times (as HIP's, CUDA's and Vulkan's PassBegins and PassEnds).
    internal static void WholePassesTellApart(Device device)
    {
        CpuOnly(device);

        // Whole passes decided by paired rounds: a set played over made-up passes, `time` a pass's time for the lane its
        // turn runs and the pass's number (its drift); the set decided after every lane's passes (two rounds, A B B A each).
        (int Decided, bool GaveUp, int Value, string Paired) Play(int[] lanes, Func<int, int, float> time)
        {
            var sets = new StepRetimes(StepRetimes.PassChunks);
            int at = sets.Open(lanes), done = -1, k = 0;
            string paired = "";
            for (long pass = 1; pass <= 64 && done < 0; pass++)
            {
                sets.Asked(at, pass);
                if (sets.Next(pass, out _) == at)
                {
                    float ms = time(sets.Value(at), k++);
                    paired = sets.Holds(at) ? sets.PairedText(at) : paired;
                    done = sets.Sample(ms);
                    paired = done >= 0 ? sets.PairedText(at) : paired;
                }
            }

            return (done, done >= 0 && sets.GaveUp(done), sets.Value(at), paired);
        }

        // A lane 10 % faster in every round under a drift of the passes' times of ±20 %: a ramp from 0.8 to 1.2 over the
        // passes (its own passes a round apart 17 % apart, more than the lanes' 10 %), and a slow wave of ±20 %: it wins.
        foreach (var (name, drift) in new (string, Func<int, float>)[] { ("a ramp of ±20 %", k => 0.8f + 0.4f * k / 7f), ("a wave of ±20 %", k => 1f + 0.2f * MathF.Sin(2 * MathF.PI * k / 16f)) })
        {
            var ramp = Play([5, 6], (lane, k) => (lane == 5 ? 100f : 90f) * drift(k));
            Check(ramp.Decided >= 0 && !ramp.GaveUp && ramp.Value == 6, $"{name}: the lane 10 % faster in every round wins ({ramp.Value}, gave up {ramp.GaveUp}; {ramp.Paired})");
        }

        // The laptop's Q8_0 down product over four fills (856, the head to head's winner, 2496 ms a pass, 855 2431, the plain
        // tile 16 2247), the passes drifting 20 %: the plain tile wins, as the passes said in every fill.
        var down = Play([856, 855, 16], (lane, k) => (lane == 856 ? 2496f : lane == 855 ? 2431f : 2247f) * (0.9f + 0.2f * k / 11f));
        Check(down.Decided >= 0 && !down.GaveUp && down.Value == 16, $"three lanes under a 20 % drift: the one 9 % faster wins ({down.Value}; {down.Paired})");

        // A lane 2 % faster in every round (within the 3 % a tie may differ by): every round agrees, it wins by any amount.
        var near = Play([3, 4], (lane, k) => (lane == 3 ? 102f : 100f) * (0.9f + 0.2f * k / 7f));
        Check(near.Decided >= 0 && !near.GaveUp && near.Value == 4, $"2 % faster in every round: it wins ({near.Value}; {near.Paired})");

        // A true tie: lanes 3 and 4 whose rounds disagree on the faster (4 by 0.5 % in the first, 3 by 2 % in the second),
        // their medians within the 3 %: the passes cannot tell them, the head to head's winner, 3, stands and the backend
        // re-times it by segments.
        float[] noisyTimes = [10.0f, 10.2f, 10.1f, 10.4f, 10.1f, 10.3f, 10.2f, 10.0f];   // the rounds' order: 3 4 4 3, 3 4 4 3
        var tie = Play([3, 4], (_, k) => noisyTimes[k]);
        Check(tie.Decided >= 0 && tie.GaveUp && tie.Value == 3, $"rounds that straddle within the 3 %: given up, the head to head's winner standing ({tie.Value}, gave up {tie.GaveUp}; {tie.Paired})");
        Span<float> ratios = stackalloc float[2];
        Check(StepRetimes.Paired([10.0f, 10.4f, 10.1f, 10.0f, 0, 0, 0, 0, 10.2f, 10.1f, 10.3f, 10.2f], 2, 2, 8, ratios, out bool straddles) == 0 && straddles
              && StepRetimes.Paired([100f, 120f, 105f, 125f, 0, 0, 0, 0, 99f, 110f, 104f, 115f], 2, 2, 8, ratios, out bool apart) == 1 && !apart,
            "Paired: rounds that disagree within the 3 % straddle; a lane faster in both rounds, its passes far apart, does not");

        // The share test: clean passes of 512 positions at 1000, 1004 and 1000 ms (the middle 4 ms off its neighbours'
        // midpoint: a spread of 0.34 % as a set's paired rounds see it); a set opened in pass 5.
        float noise = 1.4826f / MathF.Sqrt(1.5f) / MathF.Sqrt(StepRetimes.PassChunks / 2f);
        var spread = new PassSpread();
        Check(float.IsNaN(spread.Spread(512)) && !spread.TooSmall(0, 5, 512, out _, out _), "no clean pass yet: no spread, no test");
        spread.Passed(512, 1000f);
        spread.Passed(512, 1004f);
        Check(float.IsNaN(spread.Spread(512)), "two clean passes: no spread yet (a pass against its neighbours' midpoint)");
        spread.Passed(512, 1000f);
        Check(Math.Abs(spread.Spread(512) - noise * 4f / 1000f) < 1e-5f && float.IsNaN(spread.Spread(256)), $"three clean passes: their spread {spread.Spread(512)}; none at other positions");
        spread.Opened(0, 5, 2f);                                             // a one-row head: 2 ms a use, once a pass
        spread.Opened(1, 5, 2f);                                             // a layer's product: 2 ms a use, 28 uses a pass
        spread.Opened(2, 5, 10f);                                            // a large product: 10 ms a use, 28 uses
        spread.Opened(3, 5, float.NaN);                                      // no use time known
        for (int i = 0; i < 27; i++)
        {
            spread.Used(1, 5);
            spread.Used(2, 5);
            spread.Used(2, 6);                                               // a later pass's uses count for none
        }

        bool headSmall = spread.TooSmall(0, 5, 512, out float headShare, out _), layerSmall = spread.TooSmall(1, 5, 512, out float layerShare, out _);
        bool largeSmall = spread.TooSmall(2, 5, 512, out float largeShare, out _);
        Check(headSmall && layerSmall && !largeSmall && !spread.TooSmall(3, 5, 512, out _, out _) && !spread.TooSmall(2, 6, 512, out _, out _),
            $"shares {headShare:P3} and {layerShare:P3} too small for a {spread.Spread(512):P2} spread, {largeShare:P3} not; no use time or another pass: no test");

        // The spread is the passes' noise, not their drift: a slow drift of ±20 % (a wave over 64 passes) with no noise
        // leaves a set with a 25 % share of a pass on whole passes (the passes' range, 0.8 to 1.2, would not); with ±1 %
        // pass noise it keeps it in nearly every fill; real ±10 % pass-to-pass noise hands it off.
        PassSpread Drifting(int seed, float amplitude)
        {
            var random = new Random(seed);
            var drifted = new PassSpread();
            drifted.Opened(0, 1, 250f);                                          // one use of 250 ms in a pass of about 1000
            for (int k = 0; k < PassSpread.Kept; k++)
            {
                float drift = 1f + 0.2f * MathF.Sin(2 * MathF.PI * (k + seed) / 64f);
                drifted.Passed(512, 1000f * drift * (1f + amplitude * (2 * random.NextSingle() - 1)));
            }

            return drifted;
        }

        var still = Drifting(5, 0f);
        Check(!still.TooSmallNow(0, 512, out float driftShare, out float driftSpread) && driftSpread < 0.002f,
            $"a ±20 % drift without noise: a {driftShare:P1} share stays on whole passes (spread {driftSpread:P3})");
        int keptAt1 = Enumerable.Range(0, 100).Count(seed => !Drifting(seed, 0.01f).TooSmallNow(0, 512, out _, out _));
        int handedAt10 = Enumerable.Range(0, 100).Count(seed => Drifting(seed, 0.10f).TooSmallNow(0, 512, out _, out _));
        Check(keptAt1 >= 90 && handedAt10 >= 99,
            $"a ±20 % drift with ±1 % pass noise keeps a 25 % share on whole passes ({keptAt1} of 100 fills); ±10 % pass noise hands it off ({handedAt10} of 100)");

        // HipRetimes over made-up passes: the first at its count of positions (five times a warm one: its kernels loaded,
        // its code compiled) gives no sample (PassSpread.FirstAt); the three clean passes after it give the spread; the
        // fifth measures two ties inside it.
        var retimes = new Idrak.Gpu.Hip.HipRetimes();
        var decided = new List<Idrak.Gpu.Hip.HipRetimes.Decided>();
        foreach (float ms in new[] { 5000f, 1000f, 1002f, 1000f })
        {
            retimes.PassBegins(512, decided);
            retimes.PassEnds(ms, decided);
        }

        Check(Math.Abs(retimes.SpreadForTests(512) - noise * 2f / 1000f) < 1e-5f,
            $"the first pass at 512 positions kept out of the spread: {retimes.SpreadForTests(512)} (the three after it alone: {noise * 2f / 1000f})");

        var head = new TuneKey(TuneOp.ProductRoute, 7000, 1, 151936, 2048);
        var large = new TuneKey(TuneOp.ProductRoute, 7000, 520, 2048, 2048);
        retimes.PassBegins(512, decided);
        int headCode = retimes.Open(head, [216, 233, 232], wholePasses: true, runMs: 2f);
        int largeCode = retimes.Open(large, [16, 12], wholePasses: true, runMs: 100f);
        retimes.Measured();                                                  // they were measured inside this pass: not clean
        retimes.PassEnds(1300f, decided);
        Check(StepRetimes.IsPassCode(headCode, out _) && StepRetimes.IsPassCode(largeCode, out _), "both opened over whole passes");
        Check(decided.Count == 1 && decided[0].Key == head && PassRetimes.IsCode(decided[0].Value, out _) && retimes.Standing(decided[0].Value) == 216
              && decided[0].How.Contains("whole passes could not tell its lanes apart", StringComparison.Ordinal)
              && decided[0].How.Contains("segments from here", StringComparison.Ordinal),
            $"the head's set goes to its uses' segments at its pass's end, the head to head's winner standing: {string.Join("; ", decided.Select(d => $"{d.Key.B} -> {d.Value}: {d.How}"))}");
        Check(retimes.Undecided == 2, $"the large product's whole-pass set goes on, the head's segment set open ({retimes.Undecided} undecided)");
    }

    // Pure (no device): PassRetimes with a played device, as CudaBackend.Retime.cs drives it.
    internal static void TuneTiesInPass(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        // A pass of layers, each using choice X once (lanes 10 and 20, 10 the head to head's winner where measured) and Y
        // twice (lanes 1 and 2): a segment's time is its lane's cost plus the work after it; 20 is 5 % faster in the pass, 1
        // and 2 alike but for 2's 2 % more.
        var passes = new PassRetimes();
        var clock = new FakePassClock();
        int x = passes.Open([10, 20]), y = passes.Open([1, 2]);
        Check(PassRetimes.IsCode(PassRetimes.Code(x), out int place) && place == x && !PassRetimes.IsCode(-1, out _) && !PassRetimes.IsCode(244, out _),
            "a set's code stands for its place; lanes are not codes");
        Check(passes[x].Value == 10, "until decided, the winner of the head to head where it was measured");
        var xLanes = new List<int>();
        long launches = 0;
        int Use(int set)
        {
            int lane = passes.Use(set, ++launches, clock);
            clock.Now += Cost(lane);
            passes.Drain(clock);
            for (int ready; (ready = passes.Ready()) >= 0;)
            {
                passes[ready].Decide(new float[passes[ready].Lanes.Length]);
            }

            return lane;
        }

        static double Cost(int lane) => lane switch { 10 => 1.0, 20 => 0.95, 1 => 0.5, 2 => 0.51, _ => 0 } + 0.2;

        for (int layer = 0; layer < 40 && !passes.AllDecided; layer++)
        {
            xLanes.Add(Use(x));
            Use(y);
            Use(y);
        }

        // (Its first two uses learn its places, TieRetime.Period: one a layer; y's two.)
        Check(passes[x].Period == 1 && passes[y].Period == 2, $"the places learned: x one a layer, y two ({passes[x].Period}, {passes[y].Period})");
        Check(xLanes.Take(2).All(l => l == 10) && xLanes.Skip(2).Take(4).SequenceEqual([10, 20, 20, 10]),
            $"while learning its places the set runs its standing lane, then the uses take the lanes in turns A B B A ({string.Join(" ", xLanes.Take(6))})");
        Check(passes[x].Decided >= 0 && passes[x].Value == 20, $"the lane faster in the pass wins ({passes[x].Value})");
        Check(passes[y].Decided >= 0 && passes[y].Value == 1, $"by any amount ({passes[y].Value})");
        int after = passes.Use(x, ++launches, clock);
        Check(after == 20 && passes.AllDecided, "decided, the set runs its winner (marking its uses until every set is decided)");
        passes.Release(x);
        passes.Release(y);
        Check(!passes.Any, "released");

        // Two choices made at one place (a product's lane and the lane's own choices): one point. One set re-timed at a point
        // (the default): the first used there takes its sample, the other runs the lane it stands for; with retime.alone
        // hidden, a sample each.
        int a = passes.Open([3, 4]), b = passes.Open([5, 6]);
        bool same = true;
        for (int layer = 0; layer < 6; layer++)
        {
            ++launches;
            int la = passes.Use(a, launches, clock), lb = passes.Use(b, launches, clock);
            same &= passes.Use(a, launches, clock) == la && passes.Use(b, launches, clock) == lb;
            clock.Now += 1;
        }

        Check(same && passes[a].Attempts > 0 && passes[b].Attempts == 0,
            $"no launch between: the same point, the first set's sample alone there, and a use again there runs the same lane ({passes[a].Attempts}, {passes[b].Attempts})");
        passes.Clear();
        passes.Alone = false;
        a = passes.Open([3, 4]);
        b = passes.Open([5, 6]);
        int ta = passes.Use(a, ++launches, clock), tb = passes.Use(b, launches, clock);
        Check(ta == 3 && tb == 5 && passes[a].Attempts == 1 && passes[b].Attempts == 1, "every set at a point takes a sample (retime.alone hidden)");
        passes.Clear();
        passes.Alone = true;

        // A set used at two places a layer (x: queries' and output's), at the first after another set (y) used there first
        // and at the second alone: its lane 20 faster at the second place and slower at the first, 10 the faster over both.
        // Its samples run one lane at both places and wait for y's decision at the first; timed at the second alone it
        // kept 20.
        int xs = passes.Open([10, 20]), ys = passes.Open([5, 6]);
        for (int layer = 0; layer < 600 && !(passes[xs].Decided >= 0 && passes[ys].Decided >= 0); layer++)
        {
            ++launches;
            int yl = passes.Use(ys, launches, clock), xl = passes.Use(xs, launches, clock);
            clock.Now += 0.5 + (xl == 10 ? 1.0 : 1.3);                    // the first place: y's product, then x's
            passes.Drain(clock);
            int xl2 = passes.Use(xs, ++launches, clock);
            clock.Now += xl2 == 10 ? 1.0 : 0.9;                            // the second place: x's alone
            launches += 2;                                                 // the layer's other launches
            passes.Drain(clock);
            for (int ready; (ready = passes.Ready()) >= 0;)
            {
                passes[ready].Decide(new float[passes[ready].Lanes.Length]);
            }

            _ = yl;
        }

        Check(passes[xs].Period == 2 && passes[xs].Decided >= 0 && passes[xs].Value == 10,
            $"a set used at two places is timed at both, one lane a sample: the lane faster over both kept ({passes[xs].Period} places, {passes[xs].Value})");
        passes.Clear();

        // A lane's own choice (c, its lane 2 far slower, the head to head's winner 1) made at its product's point, used only
        // where the product's set (p) runs lane 10; p's lane 10 the faster in the pass by 2 % with c's lane 1. Alone: p is
        // re-timed with c at the lane it stands for and keeps 10, then c is re-timed under it and keeps 1. Together, c's
        // turns under p's lane 10 slowed its samples and p kept its slower lane 20 (VK3L: the cause of a fill's lane that
        // ran clearly slower in the pass).
        foreach (bool alone in (bool[])[true, false])
        {
            passes.Alone = alone;
            int p = passes.Open([10, 20]), c = passes.Open([1, 2]);
            for (int layer = 0; layer < 400 && !(passes[p].Decided >= 0 && passes[c].Decided >= 0); layer++)
            {
                int lane = passes.Use(p, ++launches, clock);
                double cost = lane == 10 ? 1.0 : 1.02;
                if (lane == 10 && passes.Use(c, launches, clock) == 2)
                {
                    cost += 0.3;
                }

                clock.Now += cost + 0.2;
                passes.Drain(clock);
                for (int ready; (ready = passes.Ready()) >= 0;)
                {
                    passes[ready].Decide(new float[passes[ready].Lanes.Length]);
                }
            }

            Check(alone ? passes[p].Value == 10 && passes[c].Value == 1 && passes[c].Attempts > 0 : passes[p].Value == 20,
                $"{(alone ? "one set at a point: the product's faster lane, then its own choice's" : "every set at a point: the product's slower lane (retime.alone hidden)")} ({passes[p].Value}, {passes[c].Value})");
            passes.Clear();
        }

        passes.Alone = true;

        // The device idle (each point passed before the next is marked): no segment counts, the uses run out and the set
        // keeps the winner of the head to head where it was measured (its first lane).
        clock.Lag = 0;
        int idle = passes.Open([7, 8]);
        int uses = 0;
        while (passes.Ready() < 0 && uses < 1000)
        {
            passes.Use(idle, ++launches, clock);
            clock.Now += 1;
            passes.Drain(clock);
            uses++;
        }

        var means = new float[2];
        Check(passes.Ready() == idle && passes[idle].Exhausted && passes[idle].Decide(means) == 0 && passes[idle].Value == 7 && float.IsNaN(means[0]),
            $"no segment run queued: spent after {uses} uses, the head to head's winner where it was measured kept");
        passes.Clear();

        // A set the pass does not use again while others are: stale after PassRetimes.Stale points, the winner of the head to
        // head where it was measured.
        clock.Lag = 3;
        int once = passes.Open([30, 31]), busy = passes.Open([40, 41]);
        passes.Use(once, ++launches, clock);
        int points = 0;
        while (passes.Ready() != once && points < 4 * PassRetimes.Stale)
        {
            passes.Use(busy, ++launches, clock);
            clock.Now += 1;
            passes.Drain(clock);
            points++;
        }

        Check(passes.Ready() == once && points >= PassRetimes.Stale - 2 && passes[once].Decide(means) == 0 && passes[once].Value == 30,
            $"not used again: stale after {points} points, the head to head's winner where it was measured kept");
        passes.Clear();

        // Groups: three a set whatever its lanes (TieRetime.Groups: the median of three groups' ratios leaves out a group the
        // pass upset; one group, which a tie of four or more lanes took, decided on a single A B B A): every lane re-timed.
        int pair = passes.Open([1, 2]), four = passes.Open([1, 2, 3, 4]);
        Check(passes[pair].Samples == 12 && passes[four].Samples == 24, $"three groups a set: two lanes {passes[pair].Samples} samples, four {passes[four].Samples}");
        int wide = passes.Open([1, 2, 3, 4, 5, 6, 7, 8]);
        Check(passes[wide].Lanes.Length == 8 && passes[wide].Samples == 48, "a wide tie: every lane re-timed, three groups");
        passes.Clear();

        // A four-lane tie (the decoding gate/up pair's: 100 the fused pass, 0 the composition, 99, 164) whose first group
        // reads the composition 6 % faster, the pass upset there, while it runs 5 % slower in the others: not decided on that
        // group, and the median of three groups chooses the fused pass.
        var gate = new PassRetimes();
        var gateClock = new FakePassClock();
        int g = gate.Open([100, 0, 99, 164]);
        long gateLaunches = 0;
        bool afterOne = false;
        for (int use = 0; use < 400 && gate[g].Decided < 0; use++)
        {
            int lane = gate.Use(g, ++gateLaunches, gateClock);
            int sample = gate[g].Attempts - 1;
            double cost = lane switch { 100 => 1.0, 0 => 1.05, 99 => 1.10, _ => 1.03 };
            gateClock.Now += lane == 0 && sample < 8 ? 0.94 : cost;
            gate.Drain(gateClock);
            afterOne |= sample == 10 && gate[g].Decided < 0;
            for (int ready; (ready = gate.Ready()) >= 0;)
            {
                gate[ready].Decide(new float[gate[ready].Lanes.Length]);
            }
        }

        Check(afterOne && gate[g].Value == 100 && gate[g].Complete, $"a four-lane tie waits for three groups and the median chooses the fused pass ({gate[g].Value}, past its first group undecided {afterOne})");
    }

    // Pure (no device): a clock that drifts through the whole measurement (a device still raising its clocks, or one
    // lowering them under a power limit) does not move the choice. Shaped like the 151936-column head where the
    // formula's choice is 1 split: --bench-gemv found 1 split fastest, yet the measured choice, timed under a drifting
    // clock, ran slower.
    internal static void TuneDrift(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        int[] list = [1, 2, 3, 4, 6, 8, 12, 16];                                // the head's split counts (k 1024)
        int formula = 1;                                                        // the formula's choice here: 1 split
        var head = new Dictionary<int, float> { [1] = 657f, [2] = 765f, [3] = 700f, [4] = 690f, [6] = 684f, [8] = 680f, [12] = 676f, [16] = 672f };

        // The comparison before (each candidate once per round against the reference's timing of that round, forwards
        // then backwards, seven rounds), kept here to show what the pairs fix.
        static int Before(int[] candidates, int fallback, Func<int, float> time)
        {
            const int rounds = 7;
            var samples = new float[candidates.Length, rounds];
            for (int round = 0; round < rounds; round++)
            {
                for (int i = 0; i < candidates.Length; i++)
                {
                    int c = round % 2 == 0 ? i : candidates.Length - 1 - i;
                    samples[c, round] = time(c);
                }
            }

            int reference = Math.Max(Array.IndexOf(candidates, fallback), 0);
            var medians = Enumerable.Range(0, candidates.Length).Select(c => c == reference ? 1f
                : TuneTiming.Median([.. Enumerable.Range(0, rounds).Select(r => samples[c, r] / samples[reference, r])])).ToArray();
            int fastest = Array.IndexOf(medians, medians.Min());
            return medians[fastest] >= medians[reference] * TuneTiming.Margin ? reference : fastest;
        }

        foreach (float drift in new[] { 0.99f, 0.995f, 1.005f, 1.01f })                // per timing: rising or falling clocks
        {
            float clock = 1f;
            float Timer(int c) => head[list[c]] * (clock *= drift);
            int pick = list[TuneTiming.Choose(list, Array.IndexOf(list, formula), Timer)];
            Check(pick == 1, $"clock x{drift} per timing: 1 split kept (chose {pick})");
            clock = 1f;
            int before = list[Before(list, formula, Timer)];
            if (drift == 0.99f)
            {
                Check(before != 1, $"the comparison before kept {before} splits under a rising clock, 1-4% slower than 1");
            }
        }

        // And a candidate clearly faster still wins under the drift.
        var faster = new Dictionary<int, float>(head) { [3] = 600f };
        float rising = 1f;
        Check(list[TuneTiming.Choose(list, Array.IndexOf(list, formula), c => faster[list[c]] * (rising *= 0.99f))] == 3, "a candidate 9% faster wins under a rising clock");

        // Cold timings (decoding-sized products): the L2 read before each run is twice the size the device reports, and
        // the runs per timing are fewer, since each then costs that read as well.
        Check(CudaBackend.L2FlushFloats(3 << 20) == 2L * (3 << 20) / 4 && CudaBackend.L2FlushFloats(48 << 20) == 2L * (48 << 20) / 4, "flush: twice the L2 size");
        Check(CudaBackend.L2FlushFloats(0) == 0, "no L2 size reported: warm timings");
        Check(CudaBackend.TimingRepeats(0.66f, cold: true) == 1 && CudaBackend.TimingRepeats(0.66f, cold: false) == 1, "a 0.66 ms head: one run per timing");
        Check(CudaBackend.TimingRepeats(0.007f, cold: false) == 16 && CudaBackend.TimingRepeats(0.007f, cold: true) == 4, "7 µs: 16 back to back, 4 cold");
    }

    // Pure (no device): TuneTiming's choice under a clock step and its warm-up, with fake timers shaped like --bench-gemv's
    // results.
    internal static void GemvSelection(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        // Times shaped like a measured decoding product's: 6 splits the fastest, the formula's 8 slower.
        var addNorm30 = new Dictionary<int, float> { [1] = 40f, [2] = 26f, [3] = 19f, [4] = 17f, [6] = 15f, [8] = 20f, [12] = 19f, [16] = 21f, [24] = 25f, [32] = 29f };

        // A clock that rises 3x part way through the measurement (an idle laptop card): with ratios of pairs the choice
        // is 6 wherever the step falls; medians of the times themselves chose differently by where it fell.
        int[] list = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32];                         // the split counts of k 2048
        int total = 2 * (list.Length - 1) * TuneTiming.Rounds;                 // the first pass's timings: pairs with the formula's choice
        int rawWrong = 0;
        for (int step = 0; step <= total; step++)
        {
            int calls = 0;
            var times = new List<(int C, float T)>();
            float Timer(int c)
            {
                float t = addNorm30[list[c]] * (calls < step ? 3f : 1f);
                if (calls++ < total)
                {
                    times.Add((c, t));                                          // the first pass (not the winner's timings again)
                }

                return t;
            }

            int pick = list[TuneTiming.Choose(list, Array.IndexOf(list, 8), Timer, stop: TuneRounds.Every())];
            Check(pick == 6, $"clock step after {step} of {total} timings: 6 chosen (chose {pick})");
            int stepped = 0;
            int settled = list[TuneTiming.Choose(list, Array.IndexOf(list, 8), c => addNorm30[list[c]] * (stepped++ < step ? 3f : 1f))];
            Check(settled == 6, $"clock step after {step} timings, the rounds settled within their spread: 6 chosen (chose {settled})");
            var raw = Enumerable.Range(0, list.Length).Select(c => TuneTiming.Median([.. times.Where(x => x.C == c).Select(x => x.T)])).ToArray();
            int fastest = Array.IndexOf(raw, raw.Min()), formula = Array.IndexOf(list, 8);
            rawWrong += list[raw[fastest] >= raw[formula] * TuneTiming.Margin ? formula : fastest] != 6 ? 1 : 0;
        }

        Check(rawWrong > 0, $"medians of the raw times are thrown off by some step positions ({rawWrong} of {total + 1})");

        // The warm-up: stops soon on a settled device, waits out a clock ramp, and is bounded.
        float steady = TuneTiming.Warm(() => 1f);
        Check(steady >= TuneTiming.WarmMinMs && steady <= TuneTiming.WarmMinMs + 10f, $"settled GPU: about the minimum ({steady} ms)");
        float spent = 0f;
        float ramped = TuneTiming.Warm(() =>
        {
            float t = 1f + 3f * Math.Max(0f, 1f - spent / 60f);                 // 4x slower at first, settled after 60 ms
            spent += t;
            return t;
        });
        Check(ramped >= 60f && ramped <= 100f, $"a ramp of 60 ms is waited out ({ramped} ms)");
        int n = 0;
        float noisy = TuneTiming.Warm(() => n++ / 5 % 2 == 0 ? 1f : 2f);
        Check(noisy >= TuneTiming.WarmMaxMs && noisy < TuneTiming.WarmMaxMs + 3f, $"never settling: stops at the bound ({noisy} ms)");
    }

    // Pure: the device warm-up against a made-up clock. A pass is 1 ms of work at full speed; the clock (its speed against
    // the device time spent so far) climbs from 40 % to 60 % over 10 ms, holds at 60 % until 60 ms, then rises to full speed
    // by 160 ms.
    internal static void TuningDeviceWarm(Device device)
    {
        _ = device;
        static float Speed(float t) => t < 10f ? 0.4f + 0.02f * t : t < 60f ? 0.6f : t < 160f ? 0.6f + 0.004f * (t - 60f) : 1f;
        float spent = 0f;
        float Pass()
        {
            float t = 1f / Speed(spent);
            spent += t;
            return t;
        }

        // A measurement's own settle stops on the plateau: its next pass runs at 60 %.
        float shortMs = TuneTiming.Warm(Pass), afterShort = 1f / Speed(spent);
        Check(shortMs < 60f && afterShort > 1.5f, $"the measurement's settle takes the plateau for settled ({shortMs:F0} ms, then {afterShort:F2} ms a pass)");

        // The device warm-up waits it out: it stops at full speed, past the ramp's end, within its cap.
        spent = 0f;
        float longMs = TuneTiming.DeviceWarm(Pass), afterLong = 1f / Speed(spent);
        Check(longMs >= 160f && longMs < TuneTiming.DeviceWarmMaxMs && afterLong <= 1.001f,
            $"the device warm-up waits out the plateau and the rise ({longMs:F0} ms, then {afterLong:F3} ms a pass)");

        // A steady clock: two windows. A clock that never settles: the cap.
        float steady = TuneTiming.DeviceWarm(() => 1f);
        Check(steady >= 2f * TuneTiming.DeviceWarmWindowMs && steady <= 2f * TuneTiming.DeviceWarmWindowMs + 2f, $"a steady clock: two windows ({steady:F0} ms)");
        float rising = 0f;
        float unsettled = TuneTiming.DeviceWarm(() =>
        {
            float t = 1f + rising / 200f;                                       // a quarter slower every window: never two alike
            rising += t;
            return t;
        });
        Check(unsettled >= TuneTiming.DeviceWarmMaxMs && unsettled < TuneTiming.DeviceWarmMaxMs + 20f, $"a clock that never settles: the cap ({unsettled:F0} ms)");
    }

    // Pure (no device apart from the backend-free helpers): the file format, identity checks, saving and loading.
    // A tie left open in the cache file (OpenTies), re-opened by CUDA's and Vulkan's first use of its choice: each "process"
    // the backend's choices forgotten and its file read again, a choice of its own key (nothing else asks it) asked.
    internal static void OpenTiesResumed(Device device)
    {
        if (device.Backend is CudaBackend cuda)
        {
            bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning, inline = CudaBackend.SaveInlineForTests;
            string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
            string folder = Path.Combine(Path.GetTempPath(), $"idrak-open-ties-cuda-{Environment.ProcessId}-{Guid.NewGuid():N}");
            try
            {
                (CudaBackend.Autotune, CudaBackend.PersistTuning, CudaBackend.SaveInlineForTests) = (true, true, true);
                Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
                cuda.ForgetTuning();
                string path = cuda.TuningFile!;
                var key = new TuneKey(TuneOp.ProductRoute, 99991, 1, 2, 3);
                int[] lanes = [5, 7];
                // Beside it a tie no later process asks (as a measurement's inner choice): carried once a process, dropped
                // at the save of the one that makes OpenTies.Carryings, its winner kept.
                var unasked = key with { B = 4 };
                TuningCache.Save(path, cuda.TuningIdentity, new Dictionary<TuneKey, int> { [key] = 5, [unasked] = 7 },
                    [(key, new OpenTie(lanes, OpenTieKind.Segments, float.NaN, 0)), (unasked, new OpenTie([7, 5], OpenTieKind.Step, float.NaN, 0))]);
                List<(TuneKey Key, OpenTie Tie)> Open()
                {
                    var open = new List<(TuneKey Key, OpenTie Tie)>();
                    _ = TuningCache.Load(path, cuda.TuningIdentity, open);
                    return open;
                }

                string Text(List<(TuneKey Key, OpenTie Tie)> open) => string.Join(" | ", open.Select(o => $"{o.Key.B}: {OpenTies.Text(o.Tie)}"));
                for (int process = 1; process <= OpenTies.Reopenings; process++)
                {
                    cuda.ForgetTuning();
                    int lane = cuda.AskForTests(key, lanes);
                    var open = Open();
                    var asked = open.FirstOrDefault(o => o.Key == key);
                    var carried = open.FirstOrDefault(o => o.Key == unasked);
                    Check(lanes.Contains(lane) && cuda.ChoicesOpen && asked.Tie.Reopened == process && asked.Tie.Carried == 0,
                        $"process {process + 1} re-opens the tie at its first use, counted (lane {lane}, open {cuda.ChoicesOpen}; {Text(open)})");
                    Check(process < OpenTies.Carryings ? carried.Tie.Carried == process : carried.Tie.Lanes is null && TuningCache.Load(path, cuda.TuningIdentity)[unasked] == 7,
                        $"process {process + 1} carries the tie it does not ask once more, the one that makes {OpenTies.Carryings} drops it, its winner kept ({Text(open)})");
                }

                cuda.ForgetTuning();
                int[] kept = [.. Enumerable.Range(0, 4).Select(_ => cuda.AskForTests(key, lanes))];
                Check(kept.All(lane => lane == 5) && Open().Count == 0 && TuningCache.Load(path, cuda.TuningIdentity)[key] == 5,
                    $"re-opened {OpenTies.Reopenings} times without a decision: dropped, its winner kept at every use ({string.Join(" ", kept)})");
            }
            finally
            {
                (CudaBackend.Autotune, CudaBackend.PersistTuning, CudaBackend.SaveInlineForTests) = (autotune, persist, inline);
                Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", setting);
                cuda.ForgetTuning();
                try
                {
                    Directory.Delete(folder, recursive: true);
                }
                catch (IOException)
                {
                }
            }
        }
        else if (device.Backend is Idrak.Gpu.Vulkan.VulkanBackend vulkan)
        {
            bool autotune = Idrak.Gpu.Vulkan.VulkanBackend.Autotune;
            string? file = Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile;
            string cache = Path.Combine(Path.GetTempPath(), $"idrak-open-ties-vulkan-{Environment.ProcessId}-{Guid.NewGuid():N}.tsv");
            try
            {
                Idrak.Gpu.Vulkan.VulkanBackend.Autotune = true;
                Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = cache;
                var key = new Idrak.Gpu.Vulkan.VulkanTuneKey(Idrak.Gpu.Vulkan.VulkanTuneOp.MatMul, 99991, 1, 2, 3);
                vulkan.ForgetTuning(readAgain: true);
                vulkan.StoreOpenTieForTests(key, new OpenTie([5, 7], OpenTieKind.Segments, float.NaN, 0));
                var unasked = key with { B = 4 };                                // a tie no later process asks
                vulkan.StoreOpenTieForTests(unasked, new OpenTie([7, 5], OpenTieKind.Step, float.NaN, 0));
                string Mark(Idrak.Gpu.Vulkan.VulkanTuneKey k) => $"{k.Op} {k.Variant} {k.A} {k.B} {k.C} {k.D} {k.E} {k.F}\t";
                string mark = Mark(key);
                string[] Lines() => [.. File.ReadAllLines(cache).Where(l => l.Contains(mark, StringComparison.Ordinal))];
                string LastOf(Idrak.Gpu.Vulkan.VulkanTuneKey k) => File.ReadAllLines(cache).Last(l => l.Contains(Mark(k), StringComparison.Ordinal));
                var stored = Lines();
                string keyField = stored[^1].Split('\t')[0];
                string[] words = keyField[(keyField.LastIndexOf('/') + 1)..].Split(' ');    // after the kernels' prefix, as LoadTuning reads it
                Check(stored.Length == 2 && words.Length == 9 && words[0] == OpenTies.Word && !Enum.TryParse<Idrak.Gpu.Vulkan.VulkanTuneOp>(OpenTies.Word, out _)
                      && Idrak.Gpu.Vulkan.VulkanBackend.TryOpenLine(words, stored[1].Split('\t')[1], out var readKey, out var readTie) && readKey == key && readTie.Reopened == 0,
                    $"stored as a measurement stores it: the winner's line, then the open tie's, which an older build skips (its key nine words, no operation) ({string.Join(" | ", stored)})");
                for (int process = 1; process <= OpenTies.Reopenings; process++)
                {
                    vulkan.ForgetTuning(readAgain: true);
                    int lane = vulkan.AskForTests(key);
                    if (process == 1 && lane == 5 && !vulkan.ChoicesOpen)
                    {
                        Skip($"no timestamps on {device}: a tie is not re-timed in the pass, the winner stands");
                    }

                    var lines = Lines();
                    Check(lane is 5 or 7 && vulkan.ChoicesOpen && lines[^1].Split('\t')[1] == OpenTies.Text(new OpenTie([5, 7], OpenTieKind.Segments, float.NaN, process)),
                        $"process {process + 1} re-opens the tie at its first use, its line written again, counted (lane {lane}; {lines[^1]})");
                    string carried = LastOf(unasked);
                    Check(process < OpenTies.Carryings
                            ? carried.Split('\t')[1] == OpenTies.Text(new OpenTie([7, 5], OpenTieKind.Step, float.NaN, 0, process))
                            : !carried.Contains(OpenTies.Word + " ", StringComparison.Ordinal) && carried.Split('\t')[1] == "7",
                        $"process {process + 1} carries the tie it does not ask once more (with its first line), the one that makes {OpenTies.Carryings} closes it with its winner ({carried})");
                }

                vulkan.ForgetTuning(readAgain: true);
                int kept = vulkan.AskForTests(key);
                var closed = Lines();
                vulkan.ForgetTuning(readAgain: true);
                int again = vulkan.AskForTests(key);
                Check(kept == 5 && again == 5 && !closed[^1].Contains(OpenTies.Word + " ", StringComparison.Ordinal) && Lines().Length == closed.Length,
                    $"re-opened {OpenTies.Reopenings} times without a decision: dropped, its winner's line closing it ({kept}, then {again}; {closed[^1]})");
            }
            finally
            {
                Idrak.Gpu.Vulkan.VulkanBackend.Autotune = autotune;
                Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = file;
                vulkan.ForgetTuning();
                File.Delete(cache);
            }
        }
    }

    internal static void TuningCacheFile(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        var identity = new TuningIdentity("NVIDIA Test GPU; compute 8.6; 30 SMs; 6144 MiB", "CUDA 13000; 580.82.07", "0.1.7+abc; kernels 0123456789abcdef");
        var entries = new Dictionary<TuneKey, int>
        {
            [new TuneKey(TuneOp.Convolution, 9, 256, 256, 4096, 256, -1, 7)] = 6,
            [new TuneKey(TuneOp.DecodeSplits, 2, 16, 4096, 128)] = 24,
        };

        string text = TuningCache.Serialize(identity, entries);
        Check(text.StartsWith($"idrak-tuning {TuningCache.FormatVersion}\n", StringComparison.Ordinal), "the file starts with its format version");
        var parsed = TuningCache.Parse(text, identity);
        Check(parsed is not null && parsed.Count == entries.Count && entries.All(e => parsed.TryGetValue(e.Key, out int v) && v == e.Value), "round trip");
        Check(TuningCache.Serialize(identity, parsed!) == text, "the same text again (stable order)");
        Check(text.Replace("\n", "\r\n", StringComparison.Ordinal) is var crlf && TuningCache.Parse(crlf, identity)?.Count == entries.Count, "Windows line ends");

        Check(TuningCache.Parse(text, identity with { Device = "NVIDIA Test GPU; compute 8.6; 20 SMs; 6144 MiB" }) is null, "another GPU: ignored");
        Check(TuningCache.Parse(text, identity with { Driver = "CUDA 13000; 580.95.05" }) is null, "another driver release: ignored");
        Check(TuningCache.Parse(text, identity with { Driver = "CUDA 12090; 580.82.07" }) is null, "another CUDA version: ignored");
        Check(TuningCache.Parse(text, identity with { Library = "0.1.7+abc; kernels fedcba9876543210" }) is null, "other kernels: ignored");
        Check(TuningCache.Parse(text.Replace($"idrak-tuning {TuningCache.FormatVersion}", "idrak-tuning 999", StringComparison.Ordinal), identity) is null, "another format version: ignored");
        Check(TuningCache.Parse("", identity) is null && TuningCache.Parse("garbage", identity) is null, "not a cache file: ignored");
        var unknown = TuningCache.Parse(text + "NoSuchOp 0 1 2 3 0 0 0 = 4\nDecodeSplits 0 1 x 3 0 0 0 = 4\nDecodeSplits 1 1 2 3 0 0 0 = 8\n", identity);
        Check(unknown?.Count == entries.Count + 1, "lines that do not parse are skipped, the rest kept");

        // A tie left open (OpenTies): an "open" line beside its choice's own (the winner), read back whole; an older build's
        // read (no open list) skips it and takes the winner; the format's version stays; one without its choice is ignored.
        var tieKey = new TuneKey(TuneOp.ProductRoute, 7000, 9, 2048, 2048);
        var withTie = new Dictionary<TuneKey, int>(entries) { [tieKey] = 36 };
        List<(TuneKey Key, OpenTie Tie)> leftOpen = [(tieKey, new OpenTie([36, 20, 0], OpenTieKind.Passes, 0.85f, 1)), (tieKey with { B = 1 }, new OpenTie([1, 2], OpenTieKind.Segments, float.NaN, 0))];
        string openText = TuningCache.Serialize(identity, withTie, leftOpen);
        var readOpen = new List<(TuneKey Key, OpenTie Tie)>();
        var readBack = TuningCache.Parse(openText, identity, readOpen);
        Check(readBack is not null && readBack[tieKey] == 36 && readOpen.Count == 1 && readOpen[0].Key == tieKey && readOpen[0].Tie.Lanes.SequenceEqual([36, 20, 0])
              && readOpen[0].Tie.Kind == OpenTieKind.Passes && readOpen[0].Tie.RunMs == 0.85f && readOpen[0].Tie.Reopened == 1,
            $"an open tie read back: its lanes, kind, use's time and re-openings; one without its choice's line ignored ({openText.Split('\n').Count(l => l.StartsWith(OpenTies.Word, StringComparison.Ordinal))} open lines)");
        Check(TuningCache.Parse(openText, identity) is { } olderRead && olderRead.Count == withTie.Count && olderRead[tieKey] == 36
              && openText.Split('\n').Where(l => l.StartsWith(OpenTies.Word + " ", StringComparison.Ordinal)).All(l => l.Split(' ').Length != 10)
              && !Enum.TryParse<TuneOp>(OpenTies.Word, out _) && openText.StartsWith($"idrak-tuning {TuningCache.FormatVersion}\n", StringComparison.Ordinal),
            "an older build reads the winner: the open line is no choice's (its word no operation, its fields not a choice's), the format's version the same");
        var noneOpen = new List<(TuneKey Key, OpenTie Tie)>();
        Check(TuningCache.Parse(text, identity, noneOpen)?.Count == entries.Count && noneOpen.Count == 0, "an older file: its choices, no tie open");
        Check(OpenTies.TryParse("5,7", "step-segments", "-", "2", out var parsedTie) && parsedTie.Lanes.SequenceEqual([5, 7]) && parsedTie.Kind == OpenTieKind.StepSegments
              && float.IsNaN(parsedTie.RunMs) && parsedTie.Reopened == 2 && parsedTie.Carried == 0 && OpenTies.Text(parsedTie) == "5,7 step-segments - 2 0"
              && OpenTies.TryParse(["5,7", "passes", "1.5", "0", "2"], out var carriedTie) && carriedTie.Carried == 2 && carriedTie.RunMs == 1.5f
              && !OpenTies.TryParse(["5,7", "passes", "1.5"], out _)
              && !OpenTies.TryParse("5", "segments", "-", "0", out _) && !OpenTies.TryParse("5,7", "other", "-", "0", out _),
            "an open tie's fields round trip (no use's time: -; the processes that carried it unasked last, an earlier line's four fields carried by none); one lane or an unknown kind does not parse");
        var fourFields = new List<(TuneKey Key, OpenTie Tie)>();
        Check(TuningCache.Parse(text + "DecodeSplits 9 1 2 3 0 0 0 = 4\nopen DecodeSplits 9 1 2 3 0 0 0 = 4,8 segments - 1\n", identity, fourFields) is not null
              && fourFields.Count == 1 && fourFields[0].Tie.Reopened == 1 && fourFields[0].Tie.Carried == 0,
            "an earlier open line of four fields is read, carried by none");
        Check(OpenTies.Resumes(parsedTie, [5, 7, 9]) && !OpenTies.Resumes(parsedTie, [5, 9]) && !OpenTies.Resumes(parsedTie with { Reopened = OpenTies.Reopenings }, [5, 7]),
            $"re-opened where every lane is a candidate and fewer than {OpenTies.Reopenings} processes re-opened it");

        string name = TuningCache.FileName("Vendor GPU 1 Laptop; compute 8.6; 30 SMs; 6144 MiB");
        Check(name == "Vendor_GPU_1_Laptop_compute_8.6_30_SMs_6144_MiB.txt", $"file name ({name})");
        Check(TuningCache.FileName("a/b\\c:d*e?f\"g<h>i|j") == "a_b_c_d_e_f_g_h_i_j.txt", "characters a file system rejects are replaced");

        Check(TuningCache.Folder(v => v == "IDRAK_TUNING_CACHE" ? "0" : null) is null, "IDRAK_TUNING_CACHE=0 turns the cache off");
        Check(TuningCache.Folder(v => v == "IDRAK_TUNING_CACHE" ? "false" : null) is null, "IDRAK_TUNING_CACHE=false turns the cache off");
        Check(TuningCache.Folder(v => v == "IDRAK_TUNING_CACHE" ? "/some/folder" : null) == "/some/folder", "IDRAK_TUNING_CACHE=<folder> chooses the folder");
        Check(TuningCache.Folder(v => v == "IDRAK_CACHE" ? "/cache" : null) == Path.Combine("/cache", "tuning", "cuda"), "under IDRAK_CACHE by default");
        Check(TuningCache.Folder(v => v == "IDRAK_TUNING_CACHE" ? "1" : v == "IDRAK_CACHE" ? "/cache" : null) == Path.Combine("/cache", "tuning", "cuda"), "IDRAK_TUNING_CACHE=1: the default folder");

        string folder = Path.Combine(Path.GetTempPath(), $"idrak-tuning-test-{Environment.ProcessId}-{Guid.NewGuid():N}");
        try
        {
            string path = Path.Combine(folder, "nested", TuningCache.FileName(identity.Device));
            Check(TuningCache.Load(path, identity).Count == 0, "no file yet: nothing kept");
            Check(TuningCache.Save(path, identity, entries), "saved (the folder is created)");
            var loaded = TuningCache.Load(path, identity);
            Check(loaded.Count == entries.Count && entries.All(e => loaded[e.Key] == e.Value), "loaded back");

            // Another process of the same identity adds a choice: both kept, ours win where both measured.
            var more = new Dictionary<TuneKey, int> { [new TuneKey(TuneOp.FloatTile, 0, 256, 256, 4096, 1)] = 128, [new TuneKey(TuneOp.DecodeSplits, 2, 16, 4096, 128)] = 8 };
            Check(TuningCache.Save(path, identity, more), "saved again");
            loaded = TuningCache.Load(path, identity);
            Check(loaded.Count == entries.Count + 1 && loaded[new TuneKey(TuneOp.DecodeSplits, 2, 16, 4096, 128)] == 8, "merged with what the file held");

            // A tie left open stays where a process neither holds it open nor has its choice (another process's save), and
            // goes where one has its choice and holds it open no more (decided there).
            Check(TuningCache.Save(path, identity, new Dictionary<TuneKey, int> { [tieKey] = 36 }, [leftOpen[0]]), "a tie left open saved");
            Check(TuningCache.Save(path, identity, more), "another process's choices saved");
            var stillOpen = new List<(TuneKey Key, OpenTie Tie)>();
            Check(TuningCache.Load(path, identity, stillOpen)[tieKey] == 36 && stillOpen.Count == 1 && stillOpen[0].Key == tieKey, "kept by a process that does not speak for it");
            Check(TuningCache.Save(path, identity, new Dictionary<TuneKey, int> { [tieKey] = 20 }), "its decision saved");
            stillOpen.Clear();
            Check(TuningCache.Load(path, identity, stillOpen)[tieKey] == 20 && stillOpen.Count == 0, "decided: its choice the decision, its open line gone");
            Check(TuningCache.Save(path, identity, new Dictionary<TuneKey, int> { [tieKey] = 36 }, [leftOpen[0]]), "open again");
            Check(TuningCache.Save(path, identity, more, closed: [tieKey]), "carried out by a process that does not have its choice");
            stillOpen.Clear();
            Check(TuningCache.Load(path, identity, stillOpen)[tieKey] == 36 && stillOpen.Count == 0, "a tie carried out: its open line gone, its winner kept");

            // A driver update: another identity, which reads none of the old driver's choices and keeps its own section beside
            // them, each read by its own identity.
            int first = TuningCache.Load(path, identity).Count;
            var updated = identity with { Driver = "CUDA 13010; 590.10" };
            Check(TuningCache.Load(path, updated).Count == 0, "after a driver update none of the old driver's choices are read");
            Check(TuningCache.Save(path, updated, new Dictionary<TuneKey, int> { [new TuneKey(TuneOp.FloatTile, 0, 180, 1024, 1024)] = 64 }), "saved beside them");
            Check(TuningCache.Load(path, updated).Count == 1 && TuningCache.Load(path, identity).Count == first, "each identity keeps its own choices");

            // Builds run in turn: each saves into its own section and keeps its choices; past ComputeResources.TuningBuildsKept
            // the least recently used (a load counts as a use) is left out.
            var builds = Enumerable.Range(0, 3).Select(i => identity with { Library = $"0.1.{8 + i}+build{i}; kernels {i:x16}" }).ToArray();
            var a = new TuneKey(TuneOp.DecodeSplits, 2, 16, 2048, 128);
            Check(TuningCache.Save(path, builds[0], new Dictionary<TuneKey, int> { [a] = 4 }) && TuningCache.Save(path, builds[1], new Dictionary<TuneKey, int> { [a] = 8 })
                  && TuningCache.Save(path, builds[0], new Dictionary<TuneKey, int> { [tieKey] = 20 })
                  && TuningCache.Load(path, builds[0]) is { Count: 2 } zero && zero[a] == 4 && TuningCache.Load(path, builds[1]) is { Count: 1 } one && one[a] == 8,
                "two builds saving in turn each keep their choices");
            int bound = ComputeResources.TuningBuildsKept;
            try
            {
                ComputeResources.TuningBuildsKept = 2;
                Check(TuningCache.Load(path, updated).Count == 1 && TuningCache.Save(path, builds[2], new Dictionary<TuneKey, int> { [a] = 16 })
                      && TuningCache.Load(path, builds[2]).Count == 1 && TuningCache.Load(path, updated).Count == 1
                      && TuningCache.Load(path, builds[0]).Count == 0 && TuningCache.Load(path, builds[1]).Count == 0 && TuningCache.Load(path, identity).Count == 0,
                    "past the bound the least recently used are left out, the two used last kept");
                string text2 = File.ReadAllText(path);
                Check(text2.Split('\n').Count(l => l.StartsWith("idrak-tuning ", StringComparison.Ordinal)) == 2
                      && text2.IndexOf("CUDA 13010", StringComparison.Ordinal) < text2.IndexOf("build2", StringComparison.Ordinal),
                    "two sections, the one used last first");
            }
            finally
            {
                ComputeResources.TuningBuildsKept = bound;
            }

            // A file of the older format (one identity alone) is read, and written again as this format's beside another.
            string older = Path.Combine(folder, "older", TuningCache.FileName(identity.Device));
            Directory.CreateDirectory(Path.GetDirectoryName(older)!);
            File.WriteAllText(older, TuningCache.Serialize(identity, entries).Replace($"idrak-tuning {TuningCache.FormatVersion}", "idrak-tuning 5", StringComparison.Ordinal));
            Check(TuningCache.Load(older, identity) is { } fromOlder && fromOlder.Count == entries.Count && entries.All(e => fromOlder[e.Key] == e.Value),
                "a file of the older format is read");
            Check(TuningCache.Save(older, updated, new Dictionary<TuneKey, int> { [a] = 2 }) && !File.ReadAllText(older).Contains("idrak-tuning 5", StringComparison.Ordinal)
                  && TuningCache.Load(older, identity).Count == entries.Count && TuningCache.Load(older, updated).Count == 1,
                "written again as this format's, its choices kept beside the new identity's");
            Check(!Directory.EnumerateFiles(Path.GetDirectoryName(path)!, "*.tmp").Any(), "no temporary file left");
        }
        finally
        {
            try
            {
                Directory.Delete(folder, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    internal static void TuneSizeClasses(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // nothing device-specific: once
        }

        for (int size = 0; size <= Idrak.Gpu.TuneSizes.Exact; size++)
        {
            Check(Idrak.Gpu.TuneSizes.Class(size) == size, $"{size} is its own class");
        }

        int[] expected = [40, 40, 48, 56, 64, 80, 1024, 1280, 1280, 1536];
        int[] sizes = [33, 40, 41, 50, 64, 65, 1000, 1025, 1280, 1281];
        for (int i = 0; i < sizes.Length; i++)
        {
            Check(Idrak.Gpu.TuneSizes.Class(sizes[i]) == expected[i], $"class of {sizes[i]}: {Idrak.Gpu.TuneSizes.Class(sizes[i])}, expected {expected[i]}");
        }

        int classes = 0, previous = -1;
        for (int size = 1; size <= 1 << 20; size++)
        {
            int c = Idrak.Gpu.TuneSizes.Class(size);
            Check(c >= size && c <= size + Math.Max(0, size / 4), $"class of {size} ({c}) within a quarter above it");
            Check(c >= previous, "classes never decrease");
            Check(Idrak.Gpu.TuneSizes.Class(c) == c, $"a class ({c}) is its own class");
            classes += c != previous ? 1 : 0;
            previous = c;
        }

        Check(classes == Idrak.Gpu.TuneSizes.Exact + 4 * 15, $"{classes} classes up to 2^20: the exact sizes and four a doubling above them");

        // Lines of text at height 48: batches 830 and 890 pixels wide (class 896) share a convolution's key (one
        // measurement); 1100 pixels and a batch of 14 lines (small batches are exact) do not; a model's sizes (channels,
        // filters, the window) stay exact.
        var narrow = new ConvGeometry(16, 32, 48, 830, 3, 3, 1, 1, 1, 1);
        Check(Idrak.Gpu.ConvolutionShapes.Key(in narrow, 64, 1, out var a), "a key");
        Check(Idrak.Gpu.ConvolutionShapes.Key(narrow with { W = 890 }, 64, 1, out var b) && a == b, "830 and 890 wide: one key");
        Check(Idrak.Gpu.ConvolutionShapes.Key(narrow with { N = 14 }, 64, 1, out var c0) && c0 != a, "14 lines: another key");
        Check(Idrak.Gpu.ConvolutionShapes.Key(narrow with { W = 1100 }, 64, 1, out var c1) && c1 != a, "1100 wide: another key");
        Check(Idrak.Gpu.ConvolutionShapes.Key(narrow with { C = 33 }, 64, 1, out var c2) && c2 != a, "another channel count: another key");
        Check(Idrak.Gpu.ConvolutionShapes.Key(in narrow, 65, 1, out var c3) && c3 != a, "another filter count: another key");
    }

    internal static void PowerSourceKeys(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                              // nothing device-specific: once
        }

        // The Linux report: a discharging battery and no supply online is battery power; anything else is mains.
        string root = Path.Combine(Path.GetTempPath(), "idrak-power-" + Guid.NewGuid().ToString("N"));
        void Supply(string name, string type, string file, string value)
        {
            Directory.CreateDirectory(Path.Combine(root, name));
            File.WriteAllText(Path.Combine(root, name, "type"), type + "\n");
            File.WriteAllText(Path.Combine(root, name, file), value + "\n");
        }

        try
        {
            Check(Idrak.Abstraction.Devices.PowerSource.Linux(Path.Combine(root, "missing")) == "ac", "no report: mains");
            Supply("BAT0", "Battery", "status", "Discharging");
            Check(Idrak.Abstraction.Devices.PowerSource.Linux(root) == "battery", "a discharging battery, no supply online: battery");
            Supply("AC", "Mains", "online", "1");
            Check(Idrak.Abstraction.Devices.PowerSource.Linux(root) == "ac", "mains online: mains");
            File.WriteAllText(Path.Combine(root, "AC", "online"), "0\n");
            Supply("ucsi", "USB_C", "online", "1");
            Check(Idrak.Abstraction.Devices.PowerSource.Linux(root) == "ac", "USB-C supply online: mains");
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    // The least positions per block of decoding attention (CudaBackend.DecodeSplit): any least chunk with any split count
    // gives the result of one block reading every position (the blocks past the filled length add empty parts), for the
    // float32 cache and filled lengths from one position to most of the capacity.
    internal static void DecodeMinChunks(Device device)
    {
        if (device.Type == DeviceType.Cpu)
        {
            Check(CudaBackend.DecodeTuneLengths(4096).SequenceEqual([64, 128, 256, 512, 1024, 2048, 4096]), "lengths: 64 ... 4096");
            Check(CudaBackend.DecodeTuneLengths(1000).SequenceEqual([64, 128, 256, 512, 1000]), "a capacity that is no power of two comes last");
            Check(CudaBackend.DecodeTuneLengths(32).SequenceEqual([32]), "a small capacity: itself");
            Check(CudaBackend.DecodeMinChunks(4096, 24).SequenceEqual([1, 8, 16, 32, 64, 128]), "4096 positions, 24 splits: 1, then 8 ... 128 (a full cache keeps all 24 blocks busy)");
            Check(CudaBackend.DecodeMinChunks(1024, 16).SequenceEqual([1, 8, 16, 32]), "1024 positions, 16 splits: up to 32");
            Check(CudaBackend.DecodeMinChunks(64, 8).SequenceEqual([1]), "64 positions, 8 splits: plain chunks only");
            return;
        }

        if (device.Backend is not CudaBackend)
        {
            return;
        }

        const int rows = 8, capacity = 1024, dim = 64;
        var r = new Random(5);
        float[] Words(int n) => [.. Enumerable.Range(0, n).Select(_ => r.NextSingle() * 2 - 1)];
        int? splits = CudaBackend.DecodeSplits, chunk = CudaBackend.DecodeMinChunk;
        try
        {
            {
                using var cache = new KeyValueCache(rows, capacity, dim, device, KeyValueFormat.Float32);
                device.Backend.Upload(Words(cache.Keys.Size), cache.Keys.Storage);
                device.Backend.Upload(Words(cache.Values.Size), cache.Values.Storage);

                using var q = Tensor.From([.. Enumerable.Range(0, rows * 2 * dim).Select(_ => r.NextSingle() - 0.5f)], [rows, 2, dim], device);
                float[] Attend(int length)
                {
                    using var position = Tensor.From([length - 1f], [1], device);
                    using var y = Tensor.AttentionDecode(q, cache, position, 1, 0.125f);
                    return y.ToArray();
                }

                foreach (int length in new[] { 1, 5, 70, 700 })
                {
                    (CudaBackend.DecodeSplits, CudaBackend.DecodeMinChunk) = (1, 1);
                    var one = Attend(length);
                    foreach (int s in new[] { 4, 16 })
                    {
                        foreach (int least in new[] { 1, 8, 64, 512 })
                        {
                            (CudaBackend.DecodeSplits, CudaBackend.DecodeMinChunk) = (s, least);
                            AssertClose(one, Attend(length), 1e-4f * Math.Max(1f, one.Max(Math.Abs)), $"{length} positions, {s} splits, at least {least} per block");
                        }
                    }
                }
            }
        }
        finally
        {
            (CudaBackend.DecodeSplits, CudaBackend.DecodeMinChunk) = (splits, chunk);
        }
    }
}
