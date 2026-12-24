// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu;
using Idrak.Gpu.Cuda;

// A prompt's tie that a later process re-opens costs its timed passes nothing: CUDA's gate/up pair keeps one key whichever
// way its products' launch tie stands (the pair measured once, in the fill, never again inside a timed pass), a set the
// pass reads only without a turn is settled on its standing winner after a whole pass with no use, and a count's first
// prompt pass (its kernels loaded, its code compiled) gives the passes' spread no sample.
internal abstract partial class Tests
{
    // The pair's key (CudaBackend.PairKey): the products' lane without its launch bit, so 224 and 224 launched after the
    // kernel before it (the 6001 key's two ways) key one pair, another lane its own.
    internal static void PromptPairKeyedWithoutLaunch(Device device)
    {
        if (device.Backend is not CudaBackend)
        {
            Console.WriteLine($"  {device.Backend.Name}: CUDA's pair key only");
            return;
        }

        const int Independent = 1 << 12;                                    // CudaBackend.IndependentLane
        var description = Idrak.Types.Q8_0.Type.Description;
        var dependent = CudaBackend.PairKey(description, 0, 512, 6144, 2048, 224);
        var independent = CudaBackend.PairKey(description, 0, 512, 6144, 2048, 224 | Independent);
        var other = CudaBackend.PairKey(description, 0, 512, 6144, 2048, 232);
        Check(dependent == independent && dependent != other && dependent.E == 224,
            $"the pair's key the same for its products' lane launched either way ({dependent} / {independent}), another lane's its own ({other})");
    }

    // The pass-end rule CUDA's, HIP's and Vulkan's PassEnds ask (PassSpread.Ended), as HipRetimes' pure test of the spread
    // (TuningTests) drives HIP's: a slow first pass at its count of positions (its kernels loaded, its code compiled) is no
    // sample, the three clean passes after it give the spread alone; a pass a measurement ran inside, an untimed one and the
    // first after a pass of another count are no sample either, and leave the spread as it was.
    internal static void PassEndRule(Device device)
    {
        _ = device;
        float noise = 1.4826f / MathF.Sqrt(1.5f) / MathF.Sqrt(StepRetimes.PassChunks / 2f);
        var spread = new PassSpread();
        bool[] clean = [spread.Ended(512, 5000f, false), spread.Ended(512, 1000f, false), spread.Ended(512, 1002f, false), spread.Ended(512, 1000f, false)];
        Check(clean.SequenceEqual([false, true, true, true]), $"the slow first pass no sample, the three after it clean ({string.Join(" ", clean)})");
        float alone = noise * 2f / 1000f;
        Check(Math.Abs(spread.Spread(512) - alone) < 1e-5f && Math.Abs(spread.MedianMs(512) - 1000f) < 1e-3f,
            $"the spread the three clean passes' alone: {spread.Spread(512)} (expected {alone}), median {spread.MedianMs(512)}");
        Check(!spread.Ended(512, 1300f, measured: true) && !spread.Ended(512, float.NaN, false) && Math.Abs(spread.Spread(512) - alone) < 1e-5f,
            "a pass a measurement ran inside, and an untimed one: no sample, the spread as it was");
        Check(!spread.Ended(256, 900f, false) && spread.Ended(256, 400f, false) && !spread.Ended(512, 1000f, false) && spread.Ended(512, 1000f, false),
            "the first pass after a pass of another count: no sample, the next one clean");
    }

    // On CUDA: a tie re-timed by its uses' segments (re-opened from the cache file at its first use, inside a prompt pass)
    // that no use asks through the next whole pass is settled on its standing winner there (its record that lane, saved,
    // no open line left for a later process); one asked outside a prompt pass is not; and PassSpread.FirstAt: a pass is
    // the first at its count of positions after a pass of another count (or the first of all).
    internal static void PromptTieSettledUnasked(Device device)
    {
        var spread = new PassSpread();
        Check(spread.FirstAt(512) && !spread.FirstAt(512) && !spread.FirstAt(512) && spread.FirstAt(256) && spread.FirstAt(512) && !spread.FirstAt(512),
            "FirstAt: the first pass at a count of positions, again after another count");
        if (device.Backend is not CudaBackend cuda)
        {
            Console.WriteLine($"  {device.Backend.Name}: CUDA's prompt passes only");
            return;
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning, inline = CudaBackend.SaveInlineForTests;
        string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-prompt-tie-cuda-{Environment.ProcessId}-{Guid.NewGuid():N}");
        try
        {
            (CudaBackend.Autotune, CudaBackend.PersistTuning, CudaBackend.SaveInlineForTests) = (true, true, true);
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
            cuda.ForgetTuning();
            string path = cuda.TuningFile!;
            var inPass = new TuneKey(TuneOp.ProductRoute, 99993, 1, 2, 3);
            var outside = inPass with { B = 5 };
            int[] lanes = [5, 7];
            TuningCache.Save(path, cuda.TuningIdentity, new Dictionary<TuneKey, int> { [inPass] = 5, [outside] = 5 },
                [(inPass, new OpenTie(lanes, OpenTieKind.Segments, float.NaN, 0)), (outside, new OpenTie(lanes, OpenTieKind.Segments, float.NaN, 0))]);
            cuda.ForgetTuning();
            int askedOutside = cuda.AskForTests(outside, lanes);              // re-opened outside a prompt pass
            cuda.PassBegins(64);
            int asked = cuda.AskForTests(inPass, lanes);                       // re-opened at its first use, in the pass
            cuda.PassEnds();
            var afterUse = OpenKeys(path, cuda);
            Check(lanes.Contains(asked) && lanes.Contains(askedOutside) && afterUse.Contains(inPass) && afterUse.Contains(outside),
                $"re-opened at their first uses (lanes {asked} and {askedOutside}), both still open at the end of the pass one was asked in");

            // A whole pass no use asks it: settled on its standing winner, saved, no open line left.
            cuda.PassBegins(64);
            cuda.PassEnds();
            var left = OpenKeys(path, cuda);
            int kept = TuningCache.Load(path, cuda.TuningIdentity).TryGetValue(inPass, out int saved) ? saved : -1;
            int[] after = [.. Enumerable.Range(0, 3).Select(_ => cuda.AskForTests(inPass, lanes))];
            Check(!left.Contains(inPass) && kept == 5 && after.All(lane => lane == 5),
                $"a whole pass with no use: settled on its standing winner 5 (saved {kept}, asked {string.Join(" ", after)}; open {string.Join(", ", left.Select(k => k.B))})");
            Check(left.Contains(outside), $"the tie asked outside a prompt pass is not settled by the pass (open {string.Join(", ", left.Select(k => k.B))})");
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

        // The keys the cache file holds open ties for (each re-opening and each decision saved as it is made: SaveInlineForTests).
        static List<TuneKey> OpenKeys(string path, CudaBackend cuda)
        {
            var open = new List<(TuneKey Key, OpenTie Tie)>();
            _ = TuningCache.Load(path, cuda.TuningIdentity, open);
            return [.. open.Select(o => o.Key)];
        }
    }
}
