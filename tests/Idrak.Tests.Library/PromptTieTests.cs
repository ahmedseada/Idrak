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

    // On CUDA: the line a bench prints for a stored product's shape (ProductRoutes.Choices) names its decided lane, never a
    // tie's turn: a prompt product measured outside a pass is said with its lane; its choice then left open in the cache
    // file as a tie of that lane and another of its candidates (re-opened at the first use of a new weight, inside a prompt
    // pass) is said open, naming the tie's lanes; settled after a whole pass no use asks it (on its standing winner, the
    // measured lane), the next use says the decided lane, the measured line again.
    internal static void CudaSaidDecided(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            Console.WriteLine($"  {device.Backend.Name}: CUDA's stored products' lines");
            return;
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning, inline = CudaBackend.SaveInlineForTests;
        string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        string folder = Path.Combine(Path.GetTempPath(), $"idrak-said-cuda-{Environment.ProcessId}-{Guid.NewGuid():N}");
        try
        {
            (CudaBackend.Autotune, CudaBackend.PersistTuning, CudaBackend.SaveInlineForTests) = (true, true, true);
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
            cuda.ForgetTuning();
            string path = cuda.TuningFile!;
            var type = Idrak.Types.Q4_K.Type;
            const int M = 64, N = 256, K = 1024;
            var random = new Random(0x5a1d);
            float[] values = [.. Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1))];
            float[] xs = [.. Enumerable.Range(0, M * K).Select(_ => (float)(random.NextDouble() * 2 - 1))];
            string product = $"cuda: described ({type.Description.Values} values in {type.Description.Bytes} bytes) {M}x{K}->{N}";
            string? Line() => ProductRoutes.Choices.TryGetValue(product, out var line) ? line : null;
            void Run(Tensor weight)
            {
                using var x = Tensor.From(xs, [M, K], device);
                using var y = Tensor.Empty([M, N], device);
                device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, M, N, K);
                _ = y.ToArray();
            }

            ProductRoutes.ForgetChoices();
            using (var first = Tensor.Stored(type, values, [N, K], device))
            {
                Run(first);                                                     // measured, outside a pass
            }

            string? measured = Line();
            var saved = TuningCache.Load(path, cuda.TuningIdentity);
            var routes = saved.Where(p => p.Key.Op == TuneOp.ProductRoute && p.Key.Variant == 6000 && p.Key.B == N && p.Key.C == K).ToList();
            Check(measured is not null && !measured.Contains("still re-timed", StringComparison.Ordinal) && routes.Count == 1,
                $"measured: said with its lane ({measured ?? "nothing said"}), its choice kept ({routes.Count} keys)");
            var (key, lane) = (routes[0].Key, routes[0].Value);
            using var weight = Tensor.Stored(type, values, [N, K], device);   // (a new weight: its shapes not said yet)
            int other = cuda.RouteCandidatesForTests(weight.Storage, M, K).First(c => c != lane);
            int[] lanes = [lane, other];
            TuningCache.Save(path, cuda.TuningIdentity, saved, [(key, new OpenTie(lanes, OpenTieKind.Segments, float.NaN, 0))]);
            cuda.ForgetTuning();
            ProductRoutes.ForgetChoices();
            cuda.PassBegins(M);
            Run(weight);                                                        // re-opened at its first use, in the pass
            cuda.PassEnds();
            string? open = Line();
            Console.WriteLine($"  measured: {measured}{Environment.NewLine}  open: {open}");
            Check(open is not null && open.Contains($"a tie still re-timed among lanes {lane}, {other}", StringComparison.Ordinal),
                $"re-opened: said open with the tie's lanes {lane} and {other} ({open ?? "nothing said"})");

            cuda.PassBegins(M);                                                 // a whole pass no use asks: settled
            cuda.PassEnds();
            Run(weight);
            string? decided = Line();
            Console.WriteLine($"  decided: {decided}");
            Check(decided == measured, $"settled on its standing winner {lane}: said with the decided lane, as measured ({decided ?? "nothing said"})");
        }
        finally
        {
            (CudaBackend.Autotune, CudaBackend.PersistTuning, CudaBackend.SaveInlineForTests) = (autotune, persist, inline);
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", setting);
            cuda.ForgetTuning();
            ProductRoutes.ForgetChoices();
            try
            {
                Directory.Delete(folder, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    // On Vulkan, as CudaSaidDecided on CUDA, by a real re-time: a prompt product measured outside a pass is said with its
    // lane, or, where the measurement left a tie, said open with the tie's lanes; a choice it decided is then left open in
    // the cache file as a tie of that lane and another of its candidates (re-opened at the first use of a new weight, inside
    // a prompt pass) and said open, naming the tie's lanes; re-timed by its uses through prompt passes until it is decided,
    // the next use says the decided lane's line.
    internal static void VulkanSaidDecided(Device device)
    {
        if (device.Backend is not Idrak.Gpu.Vulkan.VulkanBackend vulkan)
        {
            Console.WriteLine($"  {device.Backend.Name}: Vulkan's stored products' lines");
            return;
        }

        bool autotune = Idrak.Gpu.Vulkan.VulkanBackend.Autotune;
        string? file = Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile;
        string cache = Path.Combine(Path.GetTempPath(), $"idrak-said-vulkan-{Environment.ProcessId}-{Guid.NewGuid():N}.tsv");
        try
        {
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = true;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = cache;
            vulkan.ForgetTuning(readAgain: true);
            var type = Idrak.Types.Q4_K.Type;
            const int M = 64, N = 256, K = 1024;
            var random = new Random(0x5a1e);
            float[] values = [.. Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1))];
            float[] xs = [.. Enumerable.Range(0, M * K).Select(_ => (float)(random.NextDouble() * 2 - 1))];
            string product = $"vulkan: described ({type.Description.Values} values in {type.Description.Bytes} bytes) {M}x{K}->{N}";
            string? Line() => ProductRoutes.Choices.TryGetValue(product, out var line) ? line : null;
            void Run(Tensor weight)
            {
                using var x = Tensor.From(xs, [M, K], device);
                using var y = Tensor.Empty([M, N], device);
                device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, M, N, K);
                _ = y.ToArray();
            }

            ProductRoutes.ForgetChoices();
            using var first = Tensor.Stored(type, values, [N, K], device);
            if (vulkan.PromptChoiceForTests(first.Storage, M, N, K) is not { Lanes.Length: > 1 } choice)
            {
                Skip($"{device} has no choice of prompt lanes for {type.Name} at {M}x{K}->{N}");
                return;
            }

            Run(first);                                                         // measured, outside a pass
            string? measured = Line();
            int lane = vulkan.AskForTests(choice.Key);
            var weight = first;
            using var later = Tensor.Stored(type, values, [N, K], device);    // (a new weight: its shapes not said yet)
            if (measured is not null && measured.StartsWith("a tie still re-timed among lanes ", StringComparison.Ordinal))
            {
                // The measurement's own tie, re-timed in this process: said open, its lanes the shape's candidates.
                Console.WriteLine($"  measured, a tie: {measured}");
                string listed = measured["a tie still re-timed among lanes ".Length..measured.IndexOf(", decided", StringComparison.Ordinal)];
                Check(listed.Split(", ").All(l => int.TryParse(l, out int at) && choice.Lanes.Contains(at)) && listed.Contains(", ", StringComparison.Ordinal),
                    $"measured as a tie: said open with its lanes, the shape's candidates ({measured})");
            }
            else
            {
                int at = Array.IndexOf(choice.Lanes, lane);
                Check(at >= 0 && measured == choice.Lines[at], $"measured: said with its lane {lane} ({measured ?? "nothing said"})");
                int other = choice.Lanes.First(c => c != lane);
                vulkan.StoreOpenTieForTests(choice.Key, new OpenTie([lane, other], OpenTieKind.Segments, float.NaN, 0));
                vulkan.ForgetTuning(readAgain: true);
                ProductRoutes.ForgetChoices();
                weight = later;
                vulkan.PassBegins(M);
                Run(weight);                                                    // re-opened at its first use, in the pass
                vulkan.PassEnds();
                if (!vulkan.ChoicesOpen)
                {
                    Skip($"no timestamps on {device}: a tie is not re-timed in the pass, the winner stands");
                }

                string? open = Line();
                Console.WriteLine($"  measured: {measured}{Environment.NewLine}  open: {open}");
                Check(open is not null && open.Contains($"a tie still re-timed among lanes {lane}, {other}", StringComparison.Ordinal),
                    $"re-opened: said open with the tie's lanes {lane} and {other} ({open ?? "nothing said"})");
            }

            int passes = 0;
            for (; passes < 256 && vulkan.ChoicesOpen; passes++)
            {
                vulkan.PassBegins(M);                                           // re-timed by its uses, a pass each
                Run(weight);
                vulkan.PassEnds();
            }

            Run(weight);
            int decided = vulkan.AskForTests(choice.Key);
            string? said = Line();
            Console.WriteLine($"  decided after {passes} passes: {decided}: {said}");
            Check(!vulkan.ChoicesOpen && choice.Lanes.Contains(decided) && said == choice.Lines[Array.IndexOf(choice.Lanes, decided)],
                $"decided on {decided} after {passes} passes: said with the decided lane ({said ?? "nothing said"})");
        }
        finally
        {
            Idrak.Gpu.Vulkan.VulkanBackend.Autotune = autotune;
            Idrak.Gpu.Vulkan.VulkanBackend.TuningCacheFile = file;
            vulkan.ForgetTuning();
            ProductRoutes.ForgetChoices();
            File.Delete(cache);
        }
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
