// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;

// HIP's measured choices without a device (C2 of the HIP inventory): a class none measured lent by the nearest measured
// class of its shape (HipTuningTable), a tie re-timed in the real pass by its uses' segments and over whole prompt passes
// (HipRetimes, played on made-up clocks), a prompt's lanes offered, what the kernels run as (KernelPaths' lines) and
// IDRAK_HIP_HIDE's names.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] HipTuningGroup =
    [
        ("hip tuning: a size class none measured takes the nearest measured class's choice of its shape within ComputeResources.TuningNeighbourOctaves (a float32 product's rows, a described stored product's rows exact up to 8, attention's rows and key rows, a convolution's images): lent, never saved, exported, counted or lent on; none past the reach, none not among the candidates, none at 0 octaves", HipLending),
        ("hip tuning: decoding's split keys by the capacity's class (HipBackend.SplitKey, as CUDA's and Vulkan's: a cache growing from 513 to 2,048 positions asks 8 keys; 640 its own class, 644 768's); where nothing can be measured (a profile, a recording) a class none measured takes the nearest measured capacity class's count within ComputeResources.TuningNeighbourOctaves (a profile at 644 positions 640's deep count, not the formula's), lent, never counted or exported, dropped where a step can measure its own; its own over a lend; none past the reach, for another head size or at 0 octaves; a file's records of exact capacities read as their classes' (the larger capacity's of two), and lend on", HipDecodeSplitClasses),
        ("hip tuning: a very large stored product (its weight past 4 times the device's last cache, HipBackend.MeasuredRows and RowsLending) is measured on its weight's first rows, whole groups of 256 and at least 4 caches' bytes, a weight within that, 256 rows or fewer or no cache reported measured whole; its rows classes past 8 nobody measured take the nearest measured class's lane past 8 within 4 times ComputeResources.TuningNeighbourOctaves, the classes of 8 rows or fewer within the reach alone (lending and asking), a product measured whole within the reach, a reach of 0 lending none", HipSliceLending),
        ("hip tuning: a stored product's tie re-timed in the real pass: by its uses' segments on the device's points (the record holds the set's code, saved and exported as its winner, each use its turn's lane, the faster wins and replaces the code) and over whole prompt passes between PassBegins and PassEnds (one lane a pass, the least median pass wins, a pass a measurement ran inside is no sample); the measured tie handed back with its winner first; IDRAK_HIP_HIDE names retime.pass and retime.passes, an unknown name refused", HipPassRetimes),
        ("hip tuning: a grouped product's choice (the split against one launch of the group) and the asks its split's products make as it runs share one point of the pass (HipBackend.GroupPoint: one launch for them all): the group's samples hold its whole work whichever candidate runs, a part's tie sampling there only while the group's holds, and each decides by its own cost; the group's launch on its thread alone (HipBackend.PointOf); IDRAK_HIP_HIDE names retime.group", HipGroupRetimes),
        ("hip attention lanes: a prompt's lanes offered (HipBackend.PromptLanes): the decoding kernel where it takes the shape, then the tiled kernel at 2, 4 and 8 rows a block where it fits (rows of a head, the device's LDS, head sizes up to 256 and even over a float16 cache, 32-bit offsets in the cache's words), alike over float32 and float16 caches and rows of bfloat16 and int8 codes (their head sizes a multiple of 4); then over a float16 cache with a head up to 128 the split-rows kernel at each of those rows a block (lanes 102, 104 and 108); IDRAK_HIP_HIDE's attention.tiled.h and attention.tiled.stored (read from the process's setting) leave the float16 cache's and the stored rows' tiled lanes out, each alone and never the float32 cache's, attention.tiled.hs the split-rows lanes alone; each form's lanes keyed apart (PromptLaneKey's flags 8, 16, 24, and 32 where the split-rows lanes are offered)", HipPromptLanesOffered),
        ("hip tuning: a fused pass's tie against its composition (the gate/up pair's 7200, its head to head's winner the composition) is re-timed in the real step: the step's routing reads the choice as not known while the tie is open (HipBackend.EpilogueFused: null), so the step asks the fused pass and every arm runs and is timed there, where read as the lane it stood for the step composed, never asked the pair and the tie was decided on no use; a choice inside the composition (the pair's group 7102, the products' own lane 7000) is decided first by its own samples, the outer one holding on the composition meanwhile (HipBackend.SplitArmOpen, PassRetimes.Hold); a choice the step never asks keeps its head to head's winner, its log saying so", HipFusedRetimes),
        ("hip tuning: a prompt's gate/up pair (more than 8 rows) is offered the composition and the fused gate/up tiles (wide and narrow) for every readable built-in type the tiles read with rows of whole steps, the composition alone for rows not whole steps or with IDRAK_HIP_HIDE's tile.gated (read from the process's setting); IDRAK_HIP_HIDE names tile.gated", HipPromptGatedOffered),
        ("hip tuning: a prompt's product is measured as CUDA's and Vulkan's are: cold (a read of twice the device's L2, CudaBackend.L2FlushFloats, before each run; each run alone, at most 4 a timing), its tie re-timed in the real pass only where it was timed cold, a choice warm by design (a decoding step's) as before; IDRAK_TUNE_BUSY read as CUDA's and Vulkan's; the device warmed up before a process's first measurement and the first after TuneTiming.DeviceIdleMs with no launch, by the measurement's candidates with the device warm-up's windows where no calibration read can run, its device time given back", HipColdTimings),
        ("hip tuning: a measurement whose full rounds would outlast ComputeResources.TuningBudget screens its candidates as Vulkan's does (TuneTiming.Survivors): one run each, the lesser of two, and those past HipBackend.PruneMargin (2.5) times the quickest left out of the rounds, every other one and the formula's choice always timed in full, the choice and medians the full rounds'; within the budget every candidate in full", HipScreening),
        ("hip tuning: a prompt's whole-pass tie opened in a pass that held its measurement (no spread to test it there) is tested again at each clean pass's end while it waits for its passes (PassSpread.TooSmallNow): too small a share of a pass goes to its uses' segments then, not after the passes; the open and the give-up say its share and the passes' spread", HipPassShareRetest),
        ("hip tuning: a tie a process leaves open (OpenTies: a short run decides few) is saved as its winner beside an open line (its lanes, how it was re-timed, a use's time, its re-openings); the next process re-opens it at its first use, no new measurement, the winner standing, decides it over its passes and saves the decision (the line gone); a tie no use asks is carried, counted once a process, and the save of the third process in a row that does not ask it drops it, its winner kept (an asked one carried by none); one 3 processes re-opened without deciding is dropped, its winner kept; an older file reads as before and an older reader takes the winner", HipOpenTies),
        ("hip tuning: a decoding step's tie used once a step (a model's head, TieRetime.Step) takes its samples among the step's other ties: unused for PassRetimes.StepStale points before its own gap between uses is known, then four times that gap (at least Stale), so the step's other ties' points between two of its uses do not settle it with no sample; one the steps stop reaching is settled after that and its log says so", HipStepTieOnceAStep),
        ("hip tuning: a decoding step's tie measured in a step is pending from its measuring ask (no recording takes the steps before its first use), a set the steps stop reaching goes unused by the device's launches (PassRetimes.StepStaleLaunches, then four of its gaps) so it never holds recording off for good, and a step refused recording is stale once the recording epoch moves; played end to end: measured in the first step, its uses taken in the steps run as they are, decided, then recorded within the same generation", HipStepTieRecordedAfter),
        ("hip tuning: a decoding step's tie's launch bound counts the steps' own launches (StepLaunchClock: a measurement's left out): a head opened at its measuring ask stays pending through 20000 launches of the step's other measurements and takes its next use, which the raw count would have settled with none; real step launches past the bound still settle it", HipStepTieMeasuredLaunches),
        ("hip kernels: KernelPaths' lines name the GCN target, the code object's format and origin and its kernels, each format refused first, each kernel left out with its reason and IDRAK_HIP_HIDE's setting; with no kernels, why", HipKernelPaths),
    ];

    internal static void HipLending(Device device)
    {
        if (!FirstRun(nameof(HipLending)))
        {
            return;
        }

        _ = device;
        double octaves = ComputeResources.TuningNeighbourOctaves;
        string folder = Directory.CreateTempSubdirectory("idrak-hip-lend-").FullName;
        try
        {
            ComputeResources.TuningNeighbourOctaves = 1;
            var identity = new TuningIdentity("test device", "test runtime", "test build");
            var table = new HipTuningTable(identity, folder);

            // A float32 product measured at 32 rows lends to 48 (0.58 octaves), not to 128 (2 octaves); a lent choice lends on
            // to none (80 is 1.3 octaves from 32 and 0.7 from 48), and none that its shape does not offer.
            var at32 = new TuneKey(TuneOp.FloatTile, 0, TuneSizes.Class(32), 4096, 4096, 1);
            table.Record(at32, 7);
            string file = table.File!, alone = Path.Combine(folder, "alone.txt");
            Check(TuningCache.Save(alone, identity, new Dictionary<TuneKey, int> { [at32] = 7 }) && File.ReadAllBytes(file).SequenceEqual(File.ReadAllBytes(alone)),
                "the table's file is the one TuningCache.Save writes of its measured choice, byte for byte");
            byte[] before = File.ReadAllBytes(file);
            Check(table.TryKnown(at32 with { A = TuneSizes.Class(48) }, [5, 7], out int lent) && lent == 7, $"48 rows: lent 32's choice ({lent})");
            Check(!table.TryKnown(at32 with { A = TuneSizes.Class(128) }, [5, 7], out _), "128 rows: past the reach, measured");
            Check(!table.TryKnown(at32 with { A = TuneSizes.Class(80) }, [5, 7], out _), "80 rows: only the lent 48 within reach, which lends on to none");
            Check(!table.TryKnown(at32 with { A = TuneSizes.Class(40) }, [5, 6], out _), "40 rows: 32's choice is not among its candidates");
            Check(!table.TryKnown(at32 with { B = 2048 }, [5, 7], out _), "another n: another shape, nothing lent");
            Check(table.Count == 1, $"the lent choices are not counted ({table.Count})");
            table.Record(at32, 7);                                         // saved again with a lent choice held
            Check(File.ReadAllBytes(file).SequenceEqual(before), "saved again with a lent choice held: the same file, byte for byte");
            Check(table.Export().Count(e => e.Key.StartsWith("t ", StringComparison.Ordinal)) == 1, "exported: the measured choice alone");
            var reread = new HipTuningTable(identity, folder);
            ComputeResources.TuningNeighbourOctaves = 0;
            Check(reread.TryKnown(at32, [5, 7], out int saved) && saved == 7 && !reread.TryKnown(at32 with { A = TuneSizes.Class(48) }, [5, 7], out _),
                "saved: the measured choice, never the lent one");
            ComputeResources.TuningNeighbourOctaves = 1;

            // A described stored product's rows, exact up to 8 (8 past their class beyond): 4 rows lend to 6, not to 16.
            var route4 = new TuneKey(TuneOp.ProductRoute, 7000, 4, 2048, 2048, 0, 0, 3);
            table.Record(route4, 2);
            Check(table.TryKnown(route4 with { A = 6 }, [1, 2], out int route) && route == 2, $"6 rows: lent 4's lane ({route})");
            Check(!table.TryKnown(route4 with { A = 8 + TuneSizes.Class(16) }, [1, 2], out _), "16 rows: two octaves away");

            // Attention's rows and key rows (B, C), a convolution's images (A).
            var attention = new TuneKey(TuneOp.AttentionPath, 0, 16, TuneSizes.Class(256), TuneSizes.Class(512), 128, 0);
            table.Record(attention, 1);
            Check(table.TryKnown(attention with { B = TuneSizes.Class(320) }, [0, 1], out int path) && path == 1, "attention: 320 rows lent 256's path");
            var convolution = new TuneKey(TuneOp.Convolution, 1, 8, 64, 64, 32 << 16 | 32, 3, 3);
            table.Record(convolution, 4);
            Check(table.TryKnown(convolution with { A = 10 }, [3, 4], out int conv) && conv == 4, "convolution: 10 images lent 8's choice");

            // At 0 octaves: nothing lent.
            ComputeResources.TuningNeighbourOctaves = 0;
            Check(!new HipTuningTable(identity, null).TryKnown(at32 with { A = 33 }, [5, 7], out _), "0 octaves: nothing lent");
        }
        finally
        {
            ComputeResources.TuningNeighbourOctaves = octaves;
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void HipSliceLending(Device device)
    {
        if (!FirstRun(nameof(HipSliceLending)))
        {
            return;
        }

        _ = device;

        // A last cache of 256 KiB and rows of 864 bytes (q4_k's of 1,536 values): 4 caches' bytes are 1,214 rows, 1,280 in
        // whole groups of 256.
        const long Cache = 256 << 10;
        Check(HipBackend.MeasuredRows(Cache, 151_936, 864) == 1280, $"151,936 rows measured on 1,280 ({HipBackend.MeasuredRows(Cache, 151_936, 864)})");
        Check(HipBackend.MeasuredRows(Cache, 1280, 864) == 1280 && HipBackend.MeasuredRows(Cache, 1200, 864) == 1200, "a weight within the slice: measured whole");
        Check(HipBackend.MeasuredRows(Cache, 256, 1 << 20) == 256 && HipBackend.MeasuredRows(0, 151_936, 864) == 151_936,
            "256 rows or fewer, or no cache reported: measured whole");
        Check(HipBackend.RowsLending(Cache, 512, 151_936, 864) == 4 && HipBackend.RowsLending(Cache, 8, 151_936, 864) == 0
              && HipBackend.RowsLending(Cache, 512, 1000, 864) == 0 && HipBackend.RowsLending(0, 512, 151_936, 864) == 0,
            "lent over 4 reaches: a very large weight's products of more than 8 rows alone");

        double octaves = ComputeResources.TuningNeighbourOctaves;
        try
        {
            ComputeResources.TuningNeighbourOctaves = 1;
            var identity = new TuningIdentity("test device", "test runtime", "test build");
            var table = new HipTuningTable(identity, null);
            static int Rows(int m) => m <= 8 ? m : 8 + TuneSizes.Class(m);
            var at512 = new TuneKey(TuneOp.ProductRoute, 7000, Rows(512), 151_936, 1536, 0, 0, 3);
            table.Record(at512, 9);
            Check(table.TryKnown(at512 with { A = Rows(64) }, [5, 9], out int lent, widen: 4) && lent == 9, $"64 rows, 3 octaves: lent 512's lane ({lent})");
            Check(!table.TryKnown(at512 with { A = Rows(16) }, [5, 9], out _, widen: 4), "16 rows, 5 octaves: past 4 reaches, measured");
            Check(!table.TryKnown(at512 with { A = Rows(128) }, [5, 9], out _), "128 rows of a product measured whole, 2 octaves: past the reach, measured");

            // 8 rows' class lends within the reach alone, and a decoding step's class asks within it alone.
            table.Record(at512 with { A = 8 }, 5);
            Check(table.TryKnown(at512 with { A = Rows(12) }, [5, 9], out int near, widen: 4) && near == 5, $"12 rows: 8 rows' lane, 0.6 octaves ({near})");
            Check(table.TryKnown(at512 with { A = Rows(48) }, [5, 9], out int far, widen: 4) && far == 9,
                $"48 rows: 512's lane, 3.4 octaves, not 8 rows' 2.6 octaves away ({far})");
            Check(!table.TryKnown(at512 with { A = 2 }, [5, 9], out _, widen: 4), "2 rows: 8 rows' class 2 octaves away, past the reach");

            ComputeResources.TuningNeighbourOctaves = 0;
            var none = new HipTuningTable(identity, null);
            none.Record(at512, 9);
            Check(!none.TryKnown(at512 with { A = Rows(384) }, [5, 9], out _, widen: 4), "0 octaves: nothing lent");
        }
        finally
        {
            ComputeResources.TuningNeighbourOctaves = octaves;
        }
    }

    internal static void HipPassRetimes(Device device)
    {
        if (!FirstRun(nameof(HipPassRetimes)))
        {
            return;
        }

        _ = device;
        var identity = new TuningIdentity("test device", "test runtime", "test build");
        string folder = Directory.CreateTempSubdirectory("idrak-hip-retime-").FullName;
        try
        {
            // By segments: lanes 7 (the head to head's winner) and 9, 9 a fifth slower where the pass runs it; another tie's
            // use after each (its own lanes alike), so each use's segment ends at the next.
            var table = new HipTuningTable(identity, folder);
            var retimes = table.Retimes;
            var clock = new FakePassClock();
            var decided = new List<HipRetimes.Decided>();
            var key = new TuneKey(TuneOp.ProductRoute, 7000, 16, 1024, 1024, 0, 0, 1);
            var other = key with { B = 2048 };
            int code = retimes.Open(key, [7, 9], wholePasses: false), otherCode = retimes.Open(other, [3, 4], wholePasses: false);
            Check(HipRetimes.IsCode(code) && HipRetimes.IsCode(otherCode) && retimes.Undecided == 2, "two segment sets open, their codes held");
            table.Record(key, code);
            table.Record(other, otherCode);
            Check(table.Export().Any(e => e.Key.EndsWith(" 16 1024 1024 0 0 1", StringComparison.Ordinal) && e.Value == "7"), "exported as its winner while open");
            long launches = 0;
            int Turn(int c)
            {
                int lane = retimes.Use(c, ++launches, clock, decided);
                foreach (var (k, v, _) in decided)
                {
                    table.Keep(k, v);
                }

                decided.Clear();
                return lane;
            }

            bool ran7 = false, ran9 = false;
            int uses = 0;
            for (; uses < 2000 && retimes.Undecided > 0; uses++)
            {
                Check(table.TryKnown(key, [7, 9], out int lane, Turn), "the record's code gives its turn's lane");
                (ran7, ran9) = (ran7 | lane == 7, ran9 | lane == 9);
                clock.Now += lane == 9 ? 1.2 : 1.0;
                Check(table.TryKnown(other, [3, 4], out int second, Turn), "the other set's turn");
                clock.Now += 0.5;
            }

            bool known = table.TryKnown(key, [7, 9], out int kept);
            Check(ran7 && ran9 && known && kept == 7 && !retimes.Pending, $"the faster in the pass wins after {uses} uses ({kept})");
            Check(new HipTuningTable(identity, folder).TryKnown(key, [7, 9], out int file) && file == 7, "saved as the decided lane, never a code");

            // Over whole prompt passes: a tie measured inside a marked pass, its lanes a pass each; lane 2's passes take 10 ms,
            // lane 5's 12 ms, and a pass a measurement ran inside (timed 1 ms) is no sample.
            var passes = new HipTuningTable(identity, null);
            var whole = passes.Retimes;
            Check(!whole.PassBegins(64, decided), "no set yet: the first pass is not timed");
            var prompt = new TuneKey(TuneOp.FloatTile, 0, TuneSizes.Class(64), 1024, 1024, 1);
            int passCode = whole.Open(prompt, [2, 5], wholePasses: true);
            passes.Record(prompt, passCode);
            Check(passes.TryKnown(prompt, [2, 5], out int first, c => whole.Use(c, 0, null, decided)) && first == 2, "the pass's next use asks the set: its winner until timed");
            whole.PassEnds(float.NaN, decided);
            Check(StepRetimes.IsPassCode(passCode, out _) && whole.Pending, "measured inside a marked pass: a whole-pass set, pending");
            int timedPasses = 0;
            bool measuredOnce = false;
            for (int p = 0; p < 64 && whole.Undecided > 0; p++)
            {
                bool timed = whole.PassBegins(64, decided);
                Check(passes.TryKnown(prompt, [2, 5], out int lane, c => whole.Use(c, 0, null, decided)), "the pass asks the set");
                float ms = lane == 2 ? 10f : 12f;
                if (!measuredOnce && lane == 5)
                {
                    whole.Measured();                                      // a measurement inside this pass
                    (measuredOnce, ms) = (true, 1f);
                }

                timedPasses += timed ? 1 : 0;
                whole.PassEnds(timed ? ms : float.NaN, decided);
                foreach (var (k, v, _) in decided)
                {
                    passes.Keep(k, v);
                }

                decided.Clear();
            }

            Check(passes.TryKnown(prompt, [2, 5], out int byPasses) && byPasses == 2 && !whole.Pending && measuredOnce,
                $"the lane of the least median pass wins ({byPasses} after {timedPasses} timed passes), the measured pass no sample");

            // A tie measured outside a prompt's pass: by segments.
            int outside = whole.Open(prompt with { B = 512 }, [2, 5], wholePasses: true);
            Check(Idrak.Abstraction.Devices.PassRetimes.IsCode(outside, out _) && whole.Undecided == 1, "measured outside a pass: a segment set");

            // The measurement hands its tie back, the winner first (made-up timings: 5 and 6 a hair apart, 4 far slower).
            var tied = new List<int>();
            int chosen = HipBackend.MeasureChoice([4, 5, 6], 0, (c, runs) => runs * (c == 4 ? 2f : c == 5 ? 1f : 1.001f), tied);
            Check(chosen is 5 or 6 && tied.Count == 2 && new[] { 4, 5, 6 }[tied[0]] == chosen, $"the tie handed back, its winner first ({chosen}: {string.Join(",", tied)})");

            // IDRAK_HIP_HIDE's names.
            Check(HipBackend.HideNames("retime.pass, retime.passes", "retime.passes") && !HipBackend.HideNames("retime.pass", "retime.passes") && !HipBackend.HideNames(null, "retime.pass"),
                "IDRAK_HIP_HIDE names retime.pass and retime.passes");
            bool refused = false;
            try
            {
                HipBackend.HideNames("retime.nothing", "retime.pass");
            }
            catch (ArgumentException e)
            {
                refused = e.Message.Contains("retime.nothing", StringComparison.Ordinal);
            }

            Check(refused, "an unknown name refused, named");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    internal static void HipGroupRetimes(Device device)
    {
        if (!FirstRun(nameof(HipGroupRetimes)))
        {
            return;
        }

        _ = device;
        // A decoding step's group: its choice between the split (0: each part by its own lane) and one launch (1), the split
        // asking the two parts' own choices (lanes 2 and 3, 3 slower) as it runs. One launch a step for all of their asks;
        // the group's whole work follows: the split 1.1 plus each part's cost, one launch 1.4; then the step's other work.
        var table = new HipTuningTable(new TuningIdentity("test device", "test runtime", "test build"), null);
        var retimes = table.Retimes;
        var clock = new FakePassClock();
        var decided = new List<HipRetimes.Decided>();
        var group = new TuneKey(TuneOp.ProductRoute, 7102, 1, 1024, 1024, 1024, 0, 1);
        var first = new TuneKey(TuneOp.ProductRoute, 7000, 1, 1024, 1024, 0, 0, 1);
        var second = first with { B = 2048 };
        table.Record(group, retimes.Open(group, [0, 1], wholePasses: false));
        table.Record(first, retimes.Open(first, [2, 3], wholePasses: false));
        table.Record(second, retimes.Open(second, [2, 3], wholePasses: false));
        long launches = 0, point = 0;
        int Turn(int code)
        {
            int lane = retimes.Use(code, point, clock, decided);
            foreach (var (k, v, _) in decided)
            {
                table.Keep(k, v);
            }

            decided.Clear();
            return lane;
        }

        var groupSamples = new List<double>();
        int steps = 0;
        for (; steps < 4000 && retimes.Undecided > 0; steps++)
        {
            point = launches += 10;                                       // the group's own launch (GroupPoint), its asks all at it
            Check(table.TryKnown(group, [0, 1], out int way, Turn), "the group's turn");
            double work = 0.1;
            if (way == 0)
            {
                bool parts = table.TryKnown(first, [2, 3], out int a, Turn) & table.TryKnown(second, [2, 3], out int b, Turn);
                Check(parts, "the split's parts' turns");
                work += 1.1 + (a == 3 ? 0.3 : 0.2) + (b == 3 ? 0.3 : 0.2);
            }
            else
            {
                work += 1.4;
            }

            clock.Now += work;
            point = launches += 10;                                       // the step's other work: a point of its own
            clock.Now += 0.5;
        }

        bool known = table.TryKnown(group, [0, 1], out int chosen) & table.TryKnown(first, [2, 3], out int firstLane) & table.TryKnown(second, [2, 3], out int secondLane);
        Check(known && chosen == 1 && firstLane == 2 && secondLane == 2 && !retimes.Pending,
            $"one launch wins (1.4 against the split's 1.5 at the least), each part its faster lane ({chosen}, {firstLane}, {secondLane} after {steps} steps)");

        // The group's launch is its own thread's alone.
        Check(HipBackend.PointOf(500, 40, 7, 7) == 40 && HipBackend.PointOf(500, 40, 7, 8) == 500 && HipBackend.PointOf(500, 40, 0, 0) == 500,
            "a use on the group's thread takes the group's launch; another thread's, and any with no group open, the launches so far");
        Check(HipBackend.HideNames("retime.group", "retime.group") && !HipBackend.HideNames("retime.pass", "retime.group"), "IDRAK_HIP_HIDE names retime.group");
        Check(HipBackend.HideNames("retime.pass, offload", "offload") && !HipBackend.HideNames("retime.group", "offload"), "IDRAK_HIP_HIDE names offload");
        Check(HipBackend.HideNames("stage, prefetch", "stage") && HipBackend.HideNames("stage, prefetch", "prefetch") && !HipBackend.HideNames("offload", "stage"),
            "IDRAK_HIP_HIDE names stage and prefetch");
    }

    internal static void HipPromptLanesOffered(Device device)
    {
        if (!FirstRun(nameof(HipPromptLanesOffered)))
        {
            return;
        }

        _ = device;
        string? setting = Environment.GetEnvironmentVariable(HipBackend.HideVariable);
        bool halfHidden = HipBackend.TiledHalfHidden, storedHidden = HipBackend.TiledStoredHidden, splitHidden = HipBackend.TiledHalfSplitHidden;
        Check(halfHidden == HipBackend.HideNames(setting, "attention.tiled.h") && storedHidden == HipBackend.HideNames(setting, "attention.tiled.stored")
              && splitHidden == HipBackend.HideNames(setting, "attention.tiled.hs"),
            $"attention.tiled.h, attention.tiled.stored and attention.tiled.hs follow IDRAK_HIP_HIDE ('{setting}'): {halfHidden}, {storedHidden}, {splitHidden}");
        Console.WriteLine($"    IDRAK_HIP_HIDE '{setting}': the float16 cache's tiled lanes {(halfHidden ? "hidden" : "offered")}, its split-rows lanes {(splitHidden ? "hidden" : "offered")}, the stored rows' {(storedHidden ? "hidden" : "offered")}");
        Check(HipBackend.HideNames("attention.tiled.h", "attention.tiled.h") && HipBackend.HideNames("tile.piped, attention.tiled.h", "attention.tiled.h")
              && !HipBackend.HideNames("tile.piped", "attention.tiled.h") && !HipBackend.HideNames("attention.tiled.h", "tile.piped")
              && HipBackend.HideNames("attention.tiled.stored", "attention.tiled.stored") && !HipBackend.HideNames("attention.tiled.h", "attention.tiled.stored")
              && !HipBackend.HideNames("attention.tiled.stored", "attention.tiled.h")
              && HipBackend.HideNames("attention.tiled.hs", "attention.tiled.hs") && !HipBackend.HideNames("attention.tiled.hs", "attention.tiled.h")
              && !HipBackend.HideNames("attention.tiled.h", "attention.tiled.hs"),
            "IDRAK_HIP_HIDE names attention.tiled.h, attention.tiled.hs and attention.tiled.stored");

        // 8 cache heads of 1,024 query rows (two query heads of 512 steps each) over 1,024 positions, head 128, 64 KiB of LDS a block.
        const int Heads = 8, Steps = 512, Capacity = 1024, Lds = 65536;
        static string Offered(GcnKernels.AttentionCache cache, bool decodes, int rowsPerHead = 1024, int capacity = Capacity, int dim = 128, int lds = Lds)
        {
            var lanes = new int[7];
            return string.Join(",", lanes[..HipBackend.PromptLanes(cache, decodes, Heads, rowsPerHead, Steps, capacity, dim, lds, lanes)]);
        }

        // `offered` with, over a float16 cache with a head up to 128 and the split-rows lanes not hidden, the split-rows lane of
        // each tiled lane after it (SplitLaneBase + R).
        static string With(GcnKernels.AttentionCache cache, string offered, int dim = 128)
        {
            if (cache != GcnKernels.AttentionCache.Half16 || dim > GcnKernels.AttentionTiledSplitMaxDim || HipBackend.TiledHalfSplitHidden)
            {
                return offered;
            }

            var split = offered.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).Where(lane => lane >= 2).Select(lane => HipBackend.SplitLaneBase + lane);
            return string.Join(",", offered.Split(',', StringSplitOptions.RemoveEmptyEntries).Concat(split.Select(lane => lane.ToString(CultureInfo.InvariantCulture))));
        }

        var forms = Enum.GetValues<GcnKernels.AttentionCache>();
        foreach (var cache in forms)
        {
            bool hidden = cache == GcnKernels.AttentionCache.Half16 ? halfHidden : cache != GcnKernels.AttentionCache.Float32 && storedHidden;
            Check(Offered(cache, decodes: true) == (hidden ? "1" : With(cache, "1,2,4,8")), $"{cache} as the process is set: {Offered(cache, true)}");
        }

        try
        {
            (HipBackend.TiledHalfHidden, HipBackend.TiledStoredHidden, HipBackend.TiledHalfSplitHidden) = (false, false, false);
            foreach (var cache in forms)
            {
                bool f32 = cache == GcnKernels.AttentionCache.Float32, codes = cache == GcnKernels.AttentionCache.Codes8;
                Check(Offered(cache, decodes: true) == With(cache, "1,2,4,8") && Offered(cache, decodes: false) == With(cache, "2,4,8"),
                    $"{cache}: the decoding kernel and every tiled lane ({Offered(cache, true)})");
                Check(Offered(cache, true, rowsPerHead: 3) == With(cache, "1,2") && Offered(cache, true, rowsPerHead: 1) == "1", $"{cache}: rows a block within a head's rows");
                Check(Offered(cache, true, lds: GcnKernels.AttentionTiledLdsBytes(4)) == With(cache, "1,2,4") && Offered(cache, true, lds: 1024) == "1",
                    $"{cache}: within the device's LDS a block");
                Check(Offered(cache, true, dim: 256) == "1,2,4,8" && Offered(cache, true, dim: 258) == "1", $"{cache}: heads up to 256 (the split-rows lanes up to 128)");
                Check(Offered(cache, true, dim: 37) == (f32 ? "1,2,4,8" : "1") && Offered(cache, true, dim: 38) == (codes ? "1" : With(cache, "1,2,4,8", 38)),
                    $"{cache}: an odd head ({Offered(cache, true, dim: 37)}), one of 38 ({Offered(cache, true, dim: 38)})");
                Check(Offered(cache, true, dim: 128) == With(cache, "1,2,4,8") && Offered(cache, true, dim: 132) == "1,2,4,8",
                    $"{cache}: a head of 128 ({Offered(cache, true, dim: 128)}), one of 132 ({Offered(cache, true, dim: 132)})");

                // A cached head of 4 Mi positions of 256: 4 GiB of float32 (past the 32-bit offsets), 2 GiB of 16-bit words, 1,040 MiB of int8 rows.
                Check(Offered(cache, true, capacity: 1 << 22, dim: 256) == (f32 ? "1" : "1,2,4,8"), $"{cache}: a cached head's bytes within 32-bit offsets");
            }

            (HipBackend.TiledHalfHidden, HipBackend.TiledStoredHidden, HipBackend.TiledHalfSplitHidden) = (false, false, true);
            Check(Offered(GcnKernels.AttentionCache.Half16, true) == "1,2,4,8" && Offered(GcnKernels.AttentionCache.Float32, true) == "1,2,4,8",
                "attention.tiled.hs hidden: the float16 cache's split-rows lanes left out, its other tiled lanes and the others kept");
            (HipBackend.TiledHalfHidden, HipBackend.TiledStoredHidden, HipBackend.TiledHalfSplitHidden) = (true, false, false);
            Check(Offered(GcnKernels.AttentionCache.Half16, true) == "1" && Offered(GcnKernels.AttentionCache.Half16, false) == ""
                  && Offered(GcnKernels.AttentionCache.Float32, true) == "1,2,4,8" && Offered(GcnKernels.AttentionCache.Brain16, true) == "1,2,4,8",
                "attention.tiled.h hidden: the float16 cache's tiled lanes left out (its prompt decodes, as before), the others kept");
            (HipBackend.TiledHalfHidden, HipBackend.TiledStoredHidden, HipBackend.TiledHalfSplitHidden) = (false, true, false);
            Check(Offered(GcnKernels.AttentionCache.Brain16, true) == "1" && Offered(GcnKernels.AttentionCache.Codes8, true) == "1"
                  && Offered(GcnKernels.AttentionCache.Half16, true) == "1,2,4,8,102,104,108" && Offered(GcnKernels.AttentionCache.Float32, true) == "1,2,4,8",
                "attention.tiled.stored hidden: the stored rows' tiled lanes left out (their span kernel, as before), the others kept");
        }
        finally
        {
            (HipBackend.TiledHalfHidden, HipBackend.TiledStoredHidden, HipBackend.TiledHalfSplitHidden) = (halfHidden, storedHidden, splitHidden);
        }

        var plain = HipBackend.PromptLaneKey(Heads, 1024, Capacity, 128, false, default);
        Check(plain == new TuneKey(TuneOp.AttentionPath, 200, Heads, TuneSizes.Class(1024), TuneSizes.Class(Capacity), 128, 0)
              && HipBackend.PromptLaneKey(Heads, 1024, Capacity, 128, false, default, GcnKernels.AttentionCache.Half16) == plain with { E = 8 }
              && HipBackend.PromptLaneKey(Heads, 1024, Capacity, 128, false, default, GcnKernels.AttentionCache.Brain16) == plain with { E = 16 }
              && HipBackend.PromptLaneKey(Heads, 1024, Capacity, 128, false, default, GcnKernels.AttentionCache.Codes8) == plain with { E = 24 }
              && HipBackend.PromptLaneKey(Heads, 1024, Capacity, 128, true, new AttentionVariant(100, 2f), GcnKernels.AttentionCache.Half16).E == 1 + 2 + 4 + 8
              && HipBackend.PromptLaneKey(Heads, 1024, Capacity, 128, false, default, GcnKernels.AttentionCache.Half16, split: true) == plain with { E = 8 + 32 },
            "a prompt lane's key: the float32 cache's as before, the others apart by their rows (8 float16, 16 bfloat16, 24 int8), the split-rows lanes' offer apart (32)");
    }

    internal static void HipFusedRetimes(Device device)
    {
        if (!FirstRun(nameof(HipFusedRetimes)))
        {
            return;
        }

        _ = device;
        // A decoding step's feed-forward (one row): the gate/up pair (7200: 0 the composition, 36 and 20 its fused lanes),
        // the pair's group (7102: 20 and 36 one launch, 0 each product by its own lane) and the products' own lane (7000, one
        // key for gate and up: 2 and 3), each tied as measured, the head to head's winner first: the pair's the composition.
        // In the step a product takes 0.30 by lane 2 and 0.36 by lane 3, the group's one launch 0.50 by 20 and 0.55 by 36,
        // the activation 0.10, the fused pass 0.52 by 36 and 0.58 by 20; the step's other work 0.5 after each feed-forward.
        var pair = new TuneKey(TuneOp.ProductRoute, 7200, 1, 6144, 2048, 6144, 0, 9);
        var many = new TuneKey(TuneOp.ProductRoute, 7102, 1, 6144, 2048, 6144, 0, 9);
        var product = new TuneKey(TuneOp.ProductRoute, 7000, 1, 6144, 2048, 0, 0, 9);
        int[] pairLanes = [0, 36, 20], manyLanes = [0, 20, 36], productLanes = [2, 3];
        TuneKey[] parts = [product, product];

        // Plays feed-forwards until every tie is decided. `standing`: the routing as it was, the choice read as the lane its
        // tie stands for (no hold either); else as now (EpilogueFused, SplitArmOpen). Each feed-forward one point of the pass
        // (its group's), its asks all at it.
        (HipTuningTable Table, List<(TuneKey Key, int Value, string How)> Log, List<int> PairArms, bool Ordered, int Steps) Play(int[] manyTie, bool standing)
        {
            var table = new HipTuningTable(new TuningIdentity("test device", "test runtime", "test build"), null);
            var retimes = table.Retimes;
            var clock = new FakePassClock();
            var decided = new List<HipRetimes.Decided>();
            var log = new List<(TuneKey Key, int Value, string How)>();
            table.Record(product, retimes.Open(product, [2, 3], wholePasses: false, stepSized: true));
            table.Record(many, retimes.Open(many, manyTie, wholePasses: false, stepSized: true));
            table.Record(pair, retimes.Open(pair, [0, 36, 20], wholePasses: false, stepSized: true));
            Check(HipBackend.EpilogueFused(table, pair, pairLanes) is null && table.TryKnown(pair, pairLanes, out int stood) && stood == 0,
                "the tie open: the routing reads the pair as not known yet (null), where it stands for the composition");
            long launches = 0, point = 0;
            int Take(int code, int hold)
            {
                int lane = retimes.Use(code, point, clock, decided, hold);
                foreach (var (k, v, how) in decided)
                {
                    if (table.Keep(k, v))
                    {
                        log.Add((k, v, how));
                    }
                }

                decided.Clear();
                return lane;
            }

            Func<int, int> turn = c => Take(c, HipRetimes.NoHold), held = c => Take(c, 0);
            var arms = new List<int>();
            bool ordered = true;
            int steps = 0;
            for (; steps < 4000 && retimes.Undecided > 0; steps++)
            {
                point = launches += 10;                                   // the feed-forward's group point
                bool? fused = standing ? table.TryKnown(pair, pairLanes, out int stands) ? (bool?)(stands != 0) : null : HipBackend.EpilogueFused(table, pair, pairLanes);
                int arm = 0;
                if (fused != false)
                {
                    // The fused pass asked: its turn, held on the composition while a choice inside it is still re-timed.
                    Check(table.TryKnown(pair, pairLanes, out arm, HipBackend.SplitArmOpen(table, many, manyLanes, parts) ? held : turn), "the pair's turn");
                    arms.Add(arm);
                    ordered &= arm == 0 || !table.Undecided(many);
                }

                double work;
                if (arm == 0)
                {
                    // The composition: the pair by its group's route, then the activation.
                    bool hold = !standing && HipBackend.SplitArmOpen(table, null, [], parts);
                    Check(table.TryKnown(many, manyLanes, out int route, hold ? held : turn), "the group's turn");
                    ordered &= route == 0 || !table.Undecided(product);
                    if (route == 0)
                    {
                        bool asked = table.TryKnown(product, productLanes, out int gate, turn) & table.TryKnown(product, productLanes, out int up, turn);
                        Check(asked && gate == up, "the products' own lane: one turn at the point for both");
                        work = 2 * (gate == 2 ? 0.30 : 0.36);
                    }
                    else
                    {
                        work = route == 20 ? 0.50 : 0.55;
                    }

                    work += 0.10;
                }
                else
                {
                    work = arm == 36 ? 0.52 : 0.58;
                }

                clock.Now += work;
                point = launches += 10;                                   // the step's other work
                clock.Now += 0.5;
            }

            return (table, log, arms, ordered, steps);
        }

        string Hows(List<(TuneKey Key, int Value, string How)> log) => string.Join(" | ", log.Select(e => $"{e.Key.Variant} -> {e.Value}: {e.How}"));
        (int Value, string How) Of(List<(TuneKey Key, int Value, string How)> log, TuneKey key) =>
            log.FirstOrDefault(entry => entry.Key == key) is var found && found.How is not null ? (found.Value, found.How) : (-1, "");

        // As it was: the composition the head to head's winner, the step composed and never asked the pair, whose tie was
        // decided on no use.
        var before = Play([20, 36, 0], standing: true);
        var pairBefore = Of(before.Log, pair);
        Check(before.PairArms.Count == 0 && pairBefore.Value == 0 && pairBefore.How.Contains("never asked", StringComparison.Ordinal),
            $"read as the lane its tie stood for, the pair was never asked and kept the composition on no use ({Hows(before.Log)})");

        // Now: every arm of the pair runs in the step; the products' lane decided first, then the group, then the pair, each
        // over its groups of uses; the fused pass wins as the step runs it, and the routing then reads it.
        var now = Play([20, 36, 0], standing: false);
        var (pairNow, manyNow, productNow) = (Of(now.Log, pair), Of(now.Log, many), Of(now.Log, product));
        Check(now.PairArms.Contains(0) && now.PairArms.Contains(36) && now.PairArms.Contains(20), $"every arm of the pair ran in the step ({string.Join(" ", now.PairArms.Distinct())})");
        Check(pairNow.Value == 36 && manyNow.Value == 20 && productNow.Value == 2
              && new[] { pairNow.How, manyNow.How, productNow.How }.All(h => h.Contains("groups of its uses A B B A", StringComparison.Ordinal)),
            $"each decided over its groups of uses, the faster in the step winning ({Hows(now.Log)})");

        // The line gives the scores the decision compared beside the device times: the chosen lane's the least.
        bool LeastRelative((int Value, string How) entry)
        {
            int at = entry.How.IndexOf("relative ", StringComparison.Ordinal);
            if (at < 0)
            {
                return false;
            }

            var scores = entry.How[(at + "relative ".Length)..].Split(';')[0].Split(", ")
                .Select(part => part.Split('=')).Select(kv => (Lane: int.Parse(kv[0], System.Globalization.CultureInfo.InvariantCulture), Score: float.Parse(kv[1], System.Globalization.CultureInfo.InvariantCulture)))
                .ToArray();
            return scores.Length > 1 && scores.Any(s => s.Lane == entry.Value)
                   && scores.All(s => s.Score >= scores.First(c => c.Lane == entry.Value).Score);
        }

        Check(LeastRelative(pairNow) && LeastRelative(manyNow) && LeastRelative(productNow),
            $"each line gives the relative scores the decision compared, the chosen lane's the least ({Hows(now.Log)})");
        Check(now.Ordered, "a choice inside a composition decided before its outer one took a sample of another arm");
        Check(HipBackend.EpilogueFused(now.Table, pair, pairLanes) == true, "decided: the routing reads the fused pass");
        Check(now.Steps <= 80, $"the three ties one after another in {now.Steps} feed-forwards");

        // A group's tie without the composition among its lanes never asks the products' own lane: that choice keeps its
        // head to head's winner, nothing the step runs reading it, and its log says so.
        var apart = Play([20, 36], standing: false);
        var productApart = Of(apart.Log, product);
        Check(productApart.Value == 2 && productApart.How.Contains("never asked", StringComparison.Ordinal) && Of(apart.Log, many).How.Contains("groups of its uses", StringComparison.Ordinal),
            $"a choice the step never asks: its head to head's winner, so logged ({Hows(apart.Log)})");
    }

    internal static void HipPromptGatedOffered(Device device)
    {
        if (!FirstRun(nameof(HipPromptGatedOffered)))
        {
            return;
        }

        _ = device;
        string? setting = Environment.GetEnvironmentVariable(HipBackend.HideVariable);
        bool hidden = HipBackend.TileGatedHidden;
        Check(hidden == HipBackend.HideNames(setting, "tile.gated"), $"tile.gated follows IDRAK_HIP_HIDE ('{setting}'): {(hidden ? "hidden" : "offered")}");
        Console.WriteLine($"    IDRAK_HIP_HIDE '{setting}': the fused gate/up tiles {(hidden ? "hidden" : "offered")}");
        Check(HipBackend.HideNames("tile.gated", "tile.gated") && HipBackend.HideNames("tile.piped, tile.gated", "tile.gated") && !HipBackend.HideNames("tile.piped", "tile.gated")
              && !HipBackend.HideNames("tile.gated", "tile.piped") && HipBackend.TileGatedWide == 1 && HipBackend.TileGatedNarrow == 2,
            "IDRAK_HIP_HIDE names tile.gated; the pair's lanes: 0 the composition, 1 the wide tile, 2 the narrow");

        // Every readable built-in type at rows of three patterns: the tiles where they read it and a row is whole steps.
        static string Offered(HipTypePlan plan, int k) => string.Join(",", HipBackend.PromptGatedCandidates(plan, k));
        IElementType[] types = [.. Idrak.BuiltInTypes.All.Types, Idrak.Abstraction.Types.I8.Type.ForRow(256)];
        try
        {
            int fused = 0, composed = 0;
            foreach (bool hide in new[] { false, true })
            {
                HipBackend.TileGatedHidden = hide;
                foreach (var type in types)
                {
                    var plan = HipTypePlan.Of(type.Description);
                    if (type.Native == NativeKind.Float32 || !plan.Readable)
                    {
                        continue;
                    }

                    int k = 3 * plan.PatternValues;
                    bool tiles = GcnKernels.DescribedTileGates(plan);
                    string expected = !hide && tiles && k % GcnKernels.DescribedDepth == 0 ? "0,1,2" : "0";
                    Check(Offered(plan, k) == expected, $"{type.Name} (tiles {tiles}, rows of {k}){(hide ? ", tile.gated hidden" : "")}: {Offered(plan, k)}, not {expected}");
                    if (!hide)
                    {
                        (fused, composed) = (fused + (expected.Length > 1 ? 1 : 0), composed + (expected.Length > 1 ? 0 : 1));
                    }
                }
            }

            var int8 = HipTypePlan.Of(Idrak.Abstraction.Types.I8.Type.ForRow(256).Description);
            HipBackend.TileGatedHidden = false;
            Check(Offered(int8, 768) == "0,1,2" && Offered(int8, 784) == "0", $"int8 rows of 256: rows of 768 the tiles ({Offered(int8, 768)}), of 784 the composition ({Offered(int8, 784)})");
            Check(fused >= 10, $"the fused tiles offered for {fused} built-in types ({composed} the composition alone)");
            Console.WriteLine($"    the fused tiles offered for {fused} types, the composition alone for {composed}");
        }
        finally
        {
            HipBackend.TileGatedHidden = hidden;
        }
    }

    internal static void HipScreening(Device device)
    {
        if (!FirstRun(nameof(HipScreening)))
        {
            return;
        }

        _ = device;
        Check(HipBackend.PruneMargin == 2.5, "HIP's prune margin, beside Vulkan's");

        // Four candidates on a made-up clock: the formula's choice (10) at 2 ms a run, 11 the quickest at 1 ms, 12 at 2.4 ms
        // (within 2.5 times the quickest) and 13 at 5 ms (5 times: clearly slower). Their full rounds, 2 x 24 runs each, would
        // take 499 ms: past a budget of 100 ms.
        static float Ms(int c) => c switch { 10 => 2f, 11 => 1f, 12 => 2.4f, _ => 5f };
        var runs = new int[5];
        float Time(int c, int n)
        {
            runs[c - 10] += n;
            return n * Ms(c);
        }

        // Every round taken (a confidence of 1: TuneRounds), so the screening's runs are counted against the full rounds.
        double confidence = ComputeResources.TuningConfidence;
        ComputeResources.TuningConfidence = 1;
        try
        {
            Screened();
        }
        finally
        {
            ComputeResources.TuningConfidence = confidence;
        }

        void Screened()
        {
            var phases = new HipBackend.MeasurePhases();
            var medians = new float[4];
            int chosen = HipBackend.MeasureChoice([10, 11, 12, 13], 0, Time, medians: medians, budgetMs: 100, phases: phases);
            Check(chosen == 11 && phases.OverBudget && phases.Kept.SequenceEqual([0, 1, 2]),
                $"past the budget: the quickest kept and chosen, the one within 2.5 times it and the formula's choice timed in full, the one 5 times it left out ({chosen}; kept {string.Join(" ", phases.Kept)})");
            Check(runs[3] == 2 && runs[1] > TuneTiming.Rounds && runs[2] > TuneTiming.Rounds,
                $"the clearly slower candidate ran its two screening runs alone, the others their full rounds ({string.Join(" ", runs.Take(4))})");
            Check(float.IsNaN(medians[3]) && medians[0] == 1f && Math.Abs(medians[1] - 0.5f) < 1e-3f && Math.Abs(medians[2] - 1.2f) < 1e-3f,
                $"the medians of those timed in full, against the formula's; none for the one left out ({string.Join(" ", medians)})");

            // The formula's choice itself clearly slower (13 at 5 ms, the reference): timed in full all the same, 14 at 6 ms left out.
            Array.Clear(runs);
            static float Slow(int c) => c switch { 10 => 2f, 11 => 1f, 12 => 2.4f, 13 => 5f, _ => 6f };
            float TimeSlow(int c, int n)
            {
                runs[c - 10] += n;
                return n * Slow(c);
            }

            chosen = HipBackend.MeasureChoice([10, 11, 12, 13, 14], 3, TimeSlow, budgetMs: 100, phases: phases);
            Check(chosen == 11 && phases.Kept.SequenceEqual([0, 1, 2, 3]) && runs[3] > TuneTiming.Rounds && runs[4] == 2,
                $"the formula's choice always timed in full, the clearly slower other left out (kept {string.Join(" ", phases.Kept)}; runs {string.Join(" ", runs)})");

            // Within the budget (the same candidates, 1,000 ms): every one timed in full, nothing screened.
            Array.Clear(runs);
            chosen = HipBackend.MeasureChoice([10, 11, 12, 13], 0, Time, budgetMs: 1000, phases: phases);
            Check(chosen == 11 && !phases.OverBudget && phases.Kept.Length == 4 && runs[3] > TuneTiming.Rounds,
                $"within the budget every candidate in full ({string.Join(" ", runs.Take(4))})");
        }
    }

    internal static void HipPassShareRetest(Device device)
    {
        if (!FirstRun(nameof(HipPassShareRetest)))
        {
            return;
        }

        _ = device;
        var table = new HipTuningTable(new TuningIdentity("test device", "test runtime", "test build"), null);
        var retimes = table.Retimes;
        var decided = new List<HipRetimes.Decided>();
        var notes = new List<(TuneKey Key, string Note)>();
        void Kept()
        {
            foreach (var (k, v, _) in decided)
            {
                table.Keep(k, v);
            }
        }

        // A prompt's pass of 64 positions measures two ties inside it (no sample, no spread): b a small share of a pass (one
        // use of 0.1 ms a pass), a a large one (one use of 50 ms), b opened first so a takes the passes first.
        var a = new TuneKey(TuneOp.ProductRoute, 7000, 8 + TuneSizes.Class(64), 2048, 2048, 0, 0, 1);
        var b = a with { B = 1024 };
        retimes.PassBegins(64, decided);
        int codeB = retimes.Open(b, [3, 6], wholePasses: true, runMs: 0.1f), codeA = retimes.Open(a, [2, 5], wholePasses: true, runMs: 50f);
        Check(StepRetimes.IsPassCode(codeA, out _) && StepRetimes.IsPassCode(codeB, out _), "both over whole prompt passes");
        table.Record(b, codeB);
        table.Record(a, codeA);
        retimes.Use(codeB, 0, null, decided);
        retimes.Use(codeA, 0, null, decided);
        retimes.Measured();
        retimes.PassEnds(100f, decided, notes);
        Check(decided.Count == 0 && notes.Count == 2 && notes.All(n => n.Note.Contains("spread not known yet", StringComparison.Ordinal)
                  && n.Note.Contains("tested again at each clean pass's end", StringComparison.Ordinal)),
            $"opened in a pass that held its measurement: no spread to test them, said so ({string.Join(" | ", notes.Select(n => n.Note))})");

        // Clean passes: a's lane 2 runs a pass in 100 ms, its lane 5 in 110 ms. After the third clean pass gives a spread, b
        // (still waiting: a takes the passes) is tested again, its share far below the spread: its uses' segments then.
        int bAt = -1, passes = 0;
        for (; passes < 16 && retimes.Undecided > 0 && table.TryKnown(a, [2, 5], out _) && StepRetimes.IsPassCode(codeA, out _); passes++)
        {
            decided.Clear();
            retimes.PassBegins(64, decided);
            Kept();
            decided.Clear();
            int lane = retimes.Use(codeA, 0, null, decided);
            if (bAt < 0)
            {
                retimes.Use(codeB, 0, null, decided);
            }

            retimes.PassEnds(lane == 2 ? 100f : 110f, decided, notes);
            if (bAt < 0 && decided.FirstOrDefault(d => d.Key == b) is { How: { } how } && how.Contains("tested again at a clean pass's end", StringComparison.Ordinal))
            {
                bAt = passes;
            }

            Kept();
            if (decided.Any(d => d.Key == a))
            {
                break;
            }
        }

        Check(bAt == 2, $"b to its uses' segments at the third clean pass's end (the first a spread is known at), not after a's passes (pass {bAt})");
        Check(table.TryKnown(a, [2, 5], out int aLane) && aLane == 2, $"a decided over its whole passes, the 100 ms lane ({aLane} after {passes + 1} passes)");

        // A tie whose lanes' passes the passes cannot tell apart (a table of its own: no spread when it opens) gives up after
        // its rounds, saying its share and the spread: its lanes 7 and 8 take the passes 7 8 8 7 twice, 8 the faster in the
        // first round and 7 in the second, within the 3 % a tie may differ by.
        var other = new HipTuningTable(new TuningIdentity("test device", "test runtime", "test build"), null).Retimes;
        var c = a with { B = 6144 };
        decided.Clear();
        other.PassBegins(64, decided);
        int codeC = other.Open(c, [7, 8], wholePasses: true, runMs: 60f);
        other.Use(codeC, 0, null, decided);
        other.Measured();
        other.PassEnds(100f, decided, notes);
        float[] close = [100f, 100.6f, 100.2f, 101f, 100.4f, 100.9f, 100.7f, 100.2f];
        string gave = "";
        for (int p = 0; p < close.Length && gave.Length == 0; p++)
        {
            decided.Clear();
            other.PassBegins(64, decided);
            other.Use(codeC, 0, null, decided);
            other.PassEnds(close[p], decided, notes);
            gave = decided.FirstOrDefault(d => d.Key == c).How ?? "";
        }

        Check(gave.Contains("paired rounds straddle", StringComparison.Ordinal) && gave.Contains("relative 7=", StringComparison.Ordinal)
              && gave.Contains("its share of a pass", StringComparison.Ordinal) && gave.Contains("the passes' spread", StringComparison.Ordinal),
            $"the give-up says its paired rounds, its share and the spread ({gave})");

        // PassSpread.TooSmallNow: the test at any pass; TooSmall only at the end of the pass it opened in.
        var spread = new PassSpread();
        spread.Opened(0, 1, 1f);
        spread.Passed(64, 100f);
        spread.Passed(64, 104f);
        spread.Passed(64, 100f);
        float noise = 1.4826f / MathF.Sqrt(1.5f) / MathF.Sqrt(StepRetimes.PassChunks / 2f);
        Check(!spread.TooSmall(0, 2, 64, out _, out _) && spread.TooSmallNow(0, 64, out float share, out float spreadNow) && Math.Abs(share - 1f / 100f) < 1e-4f
              && Math.Abs(spreadNow - noise * 4f / 100f) < 1e-4f && !spread.TooSmallNow(0, 32, out _, out _),
            "TooSmallNow tests at any pass of the set's positions, TooSmall only in the pass it opened in");
    }

    // A tie left open across processes (OpenTies), on HipTuningTable's file in a folder of its own: each "process" a new
    // table reading the file, its ties re-opened as HipBackend.ResumeTie re-opens them (over whole passes where the pass is
    // open), its saves inline; the passes made up (lane 2 runs a pass in 100 ms, lane 5 in 102 ms).
    internal static void HipOpenTies(Device device)
    {
        if (!FirstRun(nameof(HipOpenTies)))
        {
            return;
        }

        _ = device;
        var identity = new TuningIdentity("test device", "test runtime", "test build");
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-open-ties-{Environment.ProcessId}-{Guid.NewGuid():N}");
        string path = Path.Combine(folder, TuningCache.FileName(identity.Device));
        var decided = new List<HipRetimes.Decided>();
        HipTuningTable Process()
        {
            HipTuningTable? made = null;
            made = new HipTuningTable(identity, folder)
            {
                Resume = (key, tie) => made!.Retimes.Open(key, tie.Lanes, wholePasses: tie.Kind == OpenTieKind.Passes, tie.RunMs, stepSized: tie.Kind == OpenTieKind.StepSegments),
                SaveInline = true,
            };
            return made;
        }

        void Keep(HipTuningTable table)
        {
            foreach (var (k, v, _) in decided)
            {
                table.Keep(k, v);
            }

            decided.Clear();
        }

        (Dictionary<TuneKey, int> Values, List<(TuneKey Key, OpenTie Tie)> Open) Read()
        {
            var open = new List<(TuneKey Key, OpenTie Tie)>();
            return (TuningCache.Load(path, identity, open), open);
        }

        string Lines(List<(TuneKey Key, OpenTie Tie)> open) => string.Join(" | ", open.Select(o => $"{o.Key.B}: {OpenTies.Text(o.Tie)}"));

        var a = new TuneKey(TuneOp.ProductRoute, 7000, 8 + TuneSizes.Class(64), 2048, 2048, 0, 0, 1);
        var c = a with { B = 1024 };
        var d = a with { B = 512 };                                         // a tie no later process asks
        OpenTie Of(List<(TuneKey Key, OpenTie Tie)> open, TuneKey key) => open.FirstOrDefault(o => o.Key == key).Tie;
        try
        {
            // Process 1: a short run measures a's tie (lanes 2 and 5, 2 the head to head's winner) and c's (3 and 6) inside a
            // prompt's pass and ends before the passes decide them: each saved as its winner, beside its open line.
            var first = Process();
            first.Retimes.PassBegins(64, decided);
            int codeA = first.Retimes.Open(a, [2, 5], wholePasses: true, runMs: 90f), codeC = first.Retimes.Open(c, [3, 6], wholePasses: true, runMs: 80f);
            int codeD = first.Retimes.Open(d, [4, 7], wholePasses: true, runMs: 70f);
            first.Record(a, codeA);
            first.Record(c, codeC);
            first.Record(d, codeD);
            first.Retimes.Measured();
            first.Retimes.PassEnds(100f, decided);
            var (values, open) = Read();
            Check(values.TryGetValue(a, out int winnerA) && winnerA == 2 && values.TryGetValue(c, out int winnerC) && winnerC == 3 && open.Count == 3
                  && open.Any(o => o.Key == a && o.Tie.Lanes.SequenceEqual([2, 5]) && o.Tie.Kind == OpenTieKind.Passes && o.Tie.RunMs == 90f && o.Tie.Reopened == 0)
                  && open.Any(o => o.Key == c && o.Tie.Lanes.SequenceEqual([3, 6]) && o.Tie.Reopened == 0),
                $"process 1 ends with its ties open: each saved as its winner beside its open line ({Lines(open)})");
            var older = TuningCache.Parse(File.ReadAllText(path), identity);
            Check(older is { Count: 3 } && older[a] == 2 && older[c] == 3 && older[d] == 4, "an older build's read of the file: the open lines skipped, the winners read");

            // Process 2: a's first use re-opens it in the pass (no measurement), the winner standing; the clean passes then
            // take its lanes and decide it (lane 2); its decision saved, its line gone. c, never asked, is carried as it was.
            var second = Process();
            int passes = 0, resumedLine = -1;
            bool decidedA = false;
            for (; passes < 24 && !decidedA; passes++)
            {
                second.Retimes.PassBegins(64, decided);
                Keep(second);
                int lane = second.TryKnown(a, [2, 5], out int ran, code => second.Retimes.Use(code, 0, null, decided)) ? ran : -1;
                if (passes == 0)
                {
                    var (_, reopened) = Read();
                    resumedLine = reopened.FirstOrDefault(o => o.Key == a).Tie.Reopened;
                    Check(lane == 2 && second.Retimes.Undecided == 1 && resumedLine == 1,
                        $"process 2: a re-opened at its first use, its winner 2 standing, its re-opening counted in the file at once (lane {lane}, {second.Retimes.Undecided} open; {Lines(reopened)})");
                }

                second.Retimes.PassEnds(lane == 2 ? 100f : lane == 5 ? 102f : float.NaN, decided);
                decidedA = decided.Any(d => d.Key == a && !HipRetimes.IsCode(d.Value));
                Keep(second);
            }

            (values, open) = Read();
            Check(decidedA && second.TryKnown(a, [2, 5], out int decidedLane) && decidedLane == 2 && values[a] == 2 && open.Count == 2
                  && Of(open, c).Reopened == 0 && Of(open, c).Carried == 1 && Of(open, d).Carried == 1,
                $"process 2 decides a over its passes ({passes} passes) and saves it, the line gone; c and d, not asked, carried once (whatever its saves) ({Lines(open)})");

            // Processes 3 to 5 re-open c and end undecided, each counting; process 6 drops it, the winner kept.
            for (int process = 1; process <= OpenTies.Reopenings; process++)
            {
                var later = Process();
                later.Retimes.PassBegins(64, decided);
                bool asked = later.TryKnown(c, [3, 6], out int lane, code => later.Retimes.Use(code, 0, null, decided));
                later.Retimes.PassEnds(100f, decided);
                (values, open) = Read();
                Check(asked && lane == 3 && later.Retimes.Undecided == 1 && Of(open, c).Reopened == process && Of(open, c).Carried == 0,
                    $"process {process + 2} re-opens c and ends undecided: re-opened {process} times, asked so carried by none ({Lines(open)})");
                Check(process + 2 < OpenTies.Carryings + 1 ? Of(open, d).Carried == process + 1 : Of(open, d).Lanes is null && values[d] == 4,
                    $"process {process + 2} carries d, never asked, once more; the one that makes {OpenTies.Carryings} drops it at its save, its winner kept ({Lines(open)})");
            }

            var last = Process();
            last.Retimes.PassBegins(64, decided);
            bool kept = last.TryKnown(c, [3, 6], out int keptLane, code => last.Retimes.Use(code, 0, null, decided));
            (values, open) = Read();
            Check(kept && keptLane == 3 && last.Retimes.Undecided == 0 && open.Count == 0 && values[c] == 3 && values[a] == 2 && values[d] == 4,
                $"process {OpenTies.Reopenings + 3}: c re-opened {OpenTies.Reopenings} times without a decision, dropped, its winner kept ({Lines(open)})");

            // An older file (no open lines): read as before, nothing re-opened.
            File.Delete(path);
            TuningCache.Save(path, identity, new Dictionary<TuneKey, int> { [a] = 5 });
            var plain = Process();
            plain.Retimes.PassBegins(64, decided);
            Check(plain.TryKnown(a, [2, 5], out int plainLane, code => plain.Retimes.Use(code, 0, null, decided)) && plainLane == 5 && plain.Retimes.Undecided == 0,
                "an older file's choice is read as it is, nothing re-opened");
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

    // PassRetimes on a played decoding step (FakePassClock): four ties used once a layer (28 layers), then the head once.
    internal static void HipStepTieOnceAStep(Device device)
    {
        if (!FirstRun(nameof(HipStepTieOnceAStep)))
        {
            return;
        }

        _ = device;
        var passes = new Idrak.Abstraction.Devices.PassRetimes();
        var clock = new FakePassClock();
        int head = passes.Open([216, 233, 232], step: true);
        int gone = passes.Open([7, 8], step: true);                       // asked in the first two steps, then never
        int[] layers = [.. Enumerable.Range(0, 4).Select(i => passes.Open([10 + i, 20 + i], step: true))];
        long launches = 0;
        var heads = new List<int>();
        int steps = 0;
        for (; steps < 128 && passes[head].Decided < 0; steps++)
        {
            for (int layer = 0; layer < 28; layer++)
            {
                foreach (int set in layers)
                {
                    passes.Use(set, ++launches, clock);
                    clock.Now += 1;
                }
            }

            if (steps < 2)
            {
                passes.Use(gone, ++launches, clock);
                clock.Now += 1;
            }

            int lane = passes.Use(head, ++launches, clock);
            heads.Add(lane);
            clock.Now += lane == 233 ? 1.8 : 2.0;                         // 233 the faster lane in the step
            passes.Drain(clock);
            for (int ready; (ready = passes.Ready()) >= 0;)
            {
                passes[ready].Decide(new float[passes[ready].Lanes.Length]);
            }
        }

        var headSet = passes[head];
        Check(headSet.Decided >= 0 && headSet.Value == 233 && headSet.Complete && headSet.Attempts > 0,
            $"the head, used once a step among 113 points a step, takes its samples and decides the faster lane ({headSet.Value} after {steps} steps, {headSet.Attempts} uses, complete {headSet.Complete}; lanes {string.Join(" ", heads.Take(24))})");
        Check(headSet.Gap >= 100 && headSet.Uses >= 12,
            $"its own gap between uses counted ({headSet.Gap} points)");
        var goneSet = passes[gone];
        Check(goneSet.Decided >= 0 && goneSet.Attempts == 0 && goneSet.Uses == 2,
            $"a tie the steps stop reaching is settled after four of its own gaps, with no sample ({goneSet.Uses} uses, {goneSet.Attempts} sampled, decided {goneSet.Decided})");
    }

    // A device's recording epochs as a test plays them (ComputeGraph.Refused's staleness): nothing is recorded.
    private sealed class PlayedEpochs(Func<long> epoch) : IGraphCaptureBackend
    {
        public bool CaptureEnabled => false;

        public long RecordingEpoch => epoch();

        public void BeginCapture() => throw new NotSupportedException();

        public (IntPtr Executable, IntPtr Graph, List<Storage> Owned) EndCapture() => throw new NotSupportedException();

        public List<Storage> AbortCapture() => [];

        public void ReplayGraph(IntPtr executable) => throw new NotSupportedException();

        public void DestroyGraph(IntPtr executable, IntPtr graph)
        {
        }
    }

    internal static void HipStepTieRecordedAfter(Device device)
    {
        if (!FirstRun(nameof(HipStepTieRecordedAfter)))
        {
            return;
        }

        _ = device;

        // Opened at the ask that measured it (inside a running step): pending at once; opened otherwise, not until its first use.
        var sets = new Idrak.Abstraction.Devices.PassRetimes();
        int asked = sets.Open([1, 2], step: true, askedAt: 500);
        Check(sets.StepPending && sets.PendingAt(600, steps: true), "a step's set opened at its measuring ask is pending at once");
        var others = new Idrak.Abstraction.Devices.PassRetimes();
        _ = others.Open([1, 2], step: true);
        Check(!others.StepPending, "one opened outside a step is pending only from its first use");

        // Never asked again, no other tie marking a point: unused once the device ran PassRetimes.StepStaleLaunches launches
        // past its ask; with uses 200 launches apart, four of those gaps.
        long bound = Idrak.Abstraction.Devices.PassRetimes.StepStaleLaunches;
        Check(sets.PendingAt(500 + bound, steps: true) && !sets.PendingAt(500 + bound + 1, steps: true),
            $"unused by launches: pending to {bound} launches past its ask, then not (the steps no longer holding recording off)");
        var clock = new FakePassClock();
        sets.Use(asked, 700, clock);
        sets.Use(asked, 900, clock);
        Check(sets[asked].LaunchGap == 200 && sets.PendingAt(900 + 800, steps: true) && !sets.PendingAt(900 + 801, steps: true),
            $"with uses 200 launches apart: unused past four of them ({sets[asked].LaunchGap})");

        // A step refused recording: stale once the epoch moves, so it is recorded once the device allows it.
        long epoch = 7;
        var refused = ComputeGraph.Refused(Device.Cpu, () => { }, new PlayedEpochs(() => epoch));
        bool before = refused.Stale;
        epoch++;
        Check(!before && refused.Stale, "a step refused recording is stale once the recording epoch moves");
        refused.Dispose();

        // End to end, as the decoding loop runs it (TextGenerator: the first step as it is, then recorded where the device
        // allows, a stale step recorded again): the head measured in the first step (lanes 216 233 232, 233 the faster),
        // the steps run as they are while its tie is pending, a use each, until it is decided; then recorded.
        var table = new HipTuningTable(new TuningIdentity("test device", "test runtime", "test build"), null);
        var retimes = table.Retimes;
        var decided = new List<HipRetimes.Decided>();
        var head = new TuneKey(TuneOp.ProductRoute, 7000, 1, 151936, 2048);
        int[] lanes = [216, 233, 232];
        var played = new FakePassClock();
        long launches = 200;
        int code = retimes.Open(head, lanes, wholePasses: false, stepSized: true, launches: launches);
        table.Record(head, code);
        bool Recordable() => !retimes.PendingAt(launches, steps: true);       // HipBackend.CaptureEnabled
        ComputeGraph? graph = null;
        int recordedAt = -1, asLanes = 0;
        string how = "";
        for (int step = 2; step <= 128 && recordedAt < 0; step++)
        {
            if (graph is not null && graph.Stale)
            {
                graph.Dispose();
                graph = null;
            }

            if (graph is null && Recordable())
            {
                recordedAt = step;
                break;
            }

            graph ??= ComputeGraph.Refused(Device.Cpu, () => { }, new PlayedEpochs(() => table.Changes));
            launches += 200;
            decided.Clear();
            Check(table.TryKnown(head, lanes, out int lane, c => retimes.Use(c, launches, played, decided)), "the step asks the head");
            asLanes++;
            played.Now += lane == 233 ? 1.8 : 2.0;
            foreach (var (k, v, h) in decided)
            {
                how = table.Keep(k, v) ? h : how;
            }
        }

        graph?.Dispose();
        Check(recordedAt > 0 && table.TryKnown(head, lanes, out int kept) && kept == 233 && how.Contains("groups of its uses A B B A", StringComparison.Ordinal),
            $"measured in the first step, its uses taken in {asLanes} steps run as they are, decided ({how}), then recorded at step {recordedAt} of the same generation");
    }

    // HipRetimes over a played device: the head opened at the end of the prompt pass (its measurement's ask), then decoding
    // step 1 measures its other choices (each a span of timed launches) and opens a layer product's tie, used at a later layer.
    internal static void HipStepTieMeasuredLaunches(Device device)
    {
        if (!FirstRun(nameof(HipStepTieMeasuredLaunches)))
        {
            return;
        }

        _ = device;
        var identity = new TuningIdentity("test device", "test runtime", "test build");
        var head = new TuneKey(TuneOp.ProductRoute, 7000, 1, 151936, 2048);
        var layer = head with { B = 6144 };
        int[] lanes = [216, 902, 1717];
        long bound = Idrak.Abstraction.Devices.PassRetimes.StepStaleLaunches;

        // Plays one run: `measured` launches of the step's other measurements (or, with `measuredSpan` false, the step's own
        // launches) between the head's ask and its next use; `clocked` the step clock HIP passes, else the raw count.
        (bool Pending, bool Undecided, bool Used) Play(long between, bool measuredSpan, bool clocked)
        {
            var retimes = new HipTuningTable(identity, null).Retimes;
            var clock = new StepLaunchClock();
            var played = new FakePassClock();
            var decided = new List<HipRetimes.Decided>();
            long raw = 1000;
            long Step() => clocked ? clock.At(raw) : raw;

            clock.Began(raw);                                                // the head's own measurement
            raw += 3000;
            int headCode = retimes.Open(head, lanes, wholePasses: false, stepSized: true, launches: Step());
            clock.Ended(raw);

            if (measuredSpan)
            {
                clock.Began(raw);                                            // step 1's other choices measured
            }

            raw += between;                                                  // (or, unmeasured, the step's own work)
            int layerCode = retimes.Open(layer, [3, 4], wholePasses: false, stepSized: true);   // a layer product's tie, asked from its first use
            if (measuredSpan)
            {
                clock.Ended(raw);
            }

            bool pending = retimes.PendingAt(Step(), steps: true);          // the head's alone: the layer's is not reached yet
            raw += 50;
            retimes.Use(layerCode, raw, played, decided, stepLaunches: Step()); // a later layer's use: the sets ready decided
            bool undecided = retimes.IsUndecided(headCode);
            raw += 50;
            int lane = retimes.Use(headCode, raw, played, decided, stepLaunches: Step());
            return (pending, undecided, undecided && lanes.Contains(lane) && retimes.IsUndecided(headCode));
        }

        var kept = Play(20000, measuredSpan: true, clocked: true);
        Check(kept.Pending && kept.Undecided && kept.Used,
            $"20000 measurement launches between the head's ask and its next use: still pending ({kept.Pending}), undecided ({kept.Undecided}), the use taken ({kept.Used})");
        var unclocked = Play(20000, measuredSpan: true, clocked: false);
        Check(!unclocked.Undecided, "on the raw launch count the same play settles it before its use (as the laptop's fresh run did)");
        var reached = Play(bound + 1000, measuredSpan: false, clocked: true);
        Check(!reached.Undecided && !reached.Pending,
            $"{bound + 1000} of the steps' own launches past its ask with no use: settled, no longer pending (the steps no longer reaching it)");
    }

    internal static void HipColdTimings(Device device)
    {
        if (!FirstRun(nameof(HipColdTimings)))
        {
            return;
        }

        _ = device;

        // The flushing read: twice the L2 as the device reports it (CUDA's and Vulkan's), none where none is reported.
        Check(HipBackend.FlushFloats(1 << 20) == CudaBackend.L2FlushFloats(1 << 20) && HipBackend.FlushFloats(4 << 20) == 2L * (4 << 20) / sizeof(float),
            "the read: twice the reported L2, in floats");
        Check(HipBackend.FlushFloats(0) == 0 && HipBackend.FlushFloats(-1) == 0, "no L2 reported: warm timings");

        // A tie re-timed in the pass: a cold choice only where it was timed cold (CUDA's and Vulkan's inPass = pass && flush != 0),
        // a choice warm by design as before, none outside a pass.
        Check(HipBackend.RetimedInPass(pass: true, cold: true, flushed: true) && !HipBackend.RetimedInPass(pass: true, cold: true, flushed: false)
              && HipBackend.RetimedInPass(pass: true, cold: false, flushed: false) && !HipBackend.RetimedInPass(pass: false, cold: true, flushed: true)
              && !HipBackend.RetimedInPass(pass: false, cold: false, flushed: false),
            "re-timed in the pass: a cold choice where it ran cold, a warm one as before, nothing outside a pass");

        // Runs a timing: about 0.2 ms, at most 16 warm, at most 4 cold (each run alone after the read).
        int most = 0;
        float Timer(int candidate, int runs)
        {
            most = Math.Max(most, runs);
            return 0.01f * runs * (candidate == 2 ? 0.8f : 1f);
        }

        Check(HipBackend.MeasureChoice([1, 2], 0, Timer) == 2 && most == 16, $"warm: up to 16 runs a timing ({most})");
        most = 0;
        Check(HipBackend.MeasureChoice([1, 2], 0, Timer, cold: true) == 2 && most == 4, $"cold: up to 4 runs a timing ({most})");

        // The device's warm-up: due at the first measurement and after DeviceIdleMs with no launch, not after a recent one.
        Check(HipBackend.DeviceWarmDue(false, 1000, 999) && !HipBackend.DeviceWarmDue(true, 1000, 900) && HipBackend.DeviceWarmDue(true, 1000, 800)
              && HipBackend.DeviceWarmDue(true, 10_000, 0),
            "the device's warm-up: the first measurement, then after 200 ms with no launch, not after a recent launch");

        // Where no calibration read can run, the candidates warm the device with the warm-up's windows, their time given
        // back: on a clock that holds at 60 % before it rises, past the ramp; without, the measurement's own settle.
        float clock = 0f;
        float Ramped(int candidate, int runs)
        {
            float speed = clock < 60f ? 0.6f : clock < 160f ? 0.6f + 0.004f * (clock - 60f) : 1f, t = runs * 0.5f * (candidate == 2 ? 0.8f : 1f) / speed;
            clock += t;
            return t;
        }

        var warmed = new float[1];
        Check(HipBackend.MeasureChoice([1, 2], 0, Ramped, deviceWarm: true, warmed: warmed) == 2 && warmed[0] >= 160f && warmed[0] < TuneTiming.DeviceWarmMaxMs,
            $"the candidates' device warm-up: past the ramp ({warmed[0]:F0} ms)");
        clock = 0f;
        Check(HipBackend.MeasureChoice([1, 2], 0, Ramped, warmed: warmed) == 2 && warmed[0] < 60f, $"the measurement's own settle: on the plateau ({warmed[0]:F0} ms)");

        // IDRAK_TUNE_BUSY: the same variable, read the same way, as CUDA's and Vulkan's.
        Check(HipBackend.BusyCheck == CudaBackend.BusyCheck && HipBackend.BusyCheck == Idrak.Gpu.Vulkan.VulkanBackend.BusyCheck,
            $"IDRAK_TUNE_BUSY read alike ({HipBackend.BusyCheck})");
    }

    internal static void HipKernelPaths(Device device)
    {
        if (!FirstRun(nameof(HipKernelPaths)))
        {
            return;
        }

        _ = device;
        var lines = HipBackend.PathLines(("gfx1030", 5, true, 120, "format 6: refused", "attention_tiled: 4160 argument bytes past 4096; ctc_loss: a block of 2048 past 1024"),
            null, "retime.pass");
        Check(lines.Count == 5 && lines[0] == "GCN gfx1030, code object v5 (from the kernel cache), 120 kernels" && lines[1] == "refused before it: format 6: refused"
              && lines[2] == "left out (its operation through the host fallback): attention_tiled: 4160 argument bytes past 4096"
              && lines[3] == "left out (its operation through the host fallback): ctc_loss: a block of 2048 past 1024" && lines[4] == "IDRAK_HIP_HIDE: retime.pass",
            $"a loaded set's lines: {string.Join(" | ", lines)}");
        var assembled = HipBackend.PathLines(("gfx906", 4, false, 118, "", ""), null, null);
        Check(assembled.Count == 1 && assembled[0] == "GCN gfx906, code object v4 (assembled), 118 kernels", $"every kernel kept, the first format taken: {string.Join(" | ", assembled)}");
        var none = HipBackend.PathLines(null, "turned off by IDRAK_HIP_KERNELS=0", null);
        Check(none.Count == 1 && none[0] == "no GCN kernels: turned off by IDRAK_HIP_KERNELS=0", $"no kernels: why ({string.Join(" | ", none)})");
    }
}
