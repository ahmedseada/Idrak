// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using Idrak;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Diagnostics;
using Idrak.Layers;

// The CPU's tiling, blocking and threading choices come from what the machine reports (cores, vector width and
// registers, caches) or are measured on it; none of them may change a result, since the CPU is the reference.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CpuTuningGroup =
    [
        ("cpu tuning: a decoding product's last round of tiles at half their width (CpuBackend.TailCut; IDRAK_CPU_HIDE's tiles.tail keeps them whole) gives the whole tiles' bits: every described lane over one row of x (q4_k, q6_k, q8_0, q4_0, iq2_xxs, bfloat16; widths of a few tiles and of many), a grouped product of three and a gate/up pair", CpuTailTileBits),
        ("cpu tuning: the formulas (the element-wise cut-over, the transpose tile) give the former constants on a 32 KiB L1 / 1 MiB L2 / 8-wide machine and scale with the reported caches", CpuTuningFormulas),
        ("cpu tuning: cut-overs, every vector path setting and one thread give the results of the fallback formulas, bit for bit", CpuTunedChoicesMatch),
        ("cpu tuning: a few rows of x by float32 rows as stored: the float32 product's lanes over [n, k] rows (its tiles, and its few-row kernel where it runs) and MatMul with B transposed give MatMul's bits over the weight transposed, and every other lane offered (the described lane's, and StoredMatMul's measured choice) the float64 sum within float32's rounding, for 1 to 9 rows, k and n off the kernels' steps, under every vector path setting and every width that runs, on one thread and with IDRAK_CPU_HIDE=rows.stream", CpuFloatRowsAsMatMul),
        ("cpu tuning: while the CPU holds more than its caches do (CpuTuning.CacheBytes, from the machine), a stored weight's product candidates are timed over the weight's copies rotated past twice that (cold, as a step reading every weight once reads it); with IDRAK_CPU_HIDE=tune.cold on the weight itself", CpuColdMeasurement),
        ("cpu tuning: the machine's report parses", CpuTuningCache),
        ("cpu tuning: what the host can still give a process (CpuBackend.HostAvailable: on Windows the lesser of the physical memory available and the commit left, on Linux and Android the system's or the control group's) is a positive count within the machine's memory and the commit", d => { CpuOnly(d); CpuHostAvailable(); }),
        ("cpu tuning: the CPU's memory is the system's (/proc/meminfo, the lowest cgroup v1 or v2 limit above the process with its usage less inactive file cache) where the runtime's figure is its heap budget (Mono), held to the runtime's heap limit where it has one (CoreCLR: unchanged), the runtime's where the system reports none; both listed, labelled", CpuSystemMemory),
        ("cpu tuning: the cores are named by their groups from /proc/cpuinfo and cpufreq (part numbers and highest frequencies, raw; the system's name where given; x86's model name as before)", CpuCoreGroups),
        ("cpu tuning: the measured choices are timed alike (every candidate settled in turns, then the same rounds forwards and backwards; a tie within 3 % re-timed head to head, the faster winning) and kept per machine (a file of its own, its identity the processor, threads and instruction sets) under the vector paths setting: a scalar choice never taken under auto, nor auto's under scalar; IDRAK_TUNING_CACHE=0 keeps none", CpuChoicesKept),
        ("cpu tuning: a kept choice names what its candidates are (their code, CpuCode's fingerprint of the IL they reach with every token named, and their names): read under the same, measured again under any other, each shape keeping its four most recently measured; the described lane's code reaches every instruction set's kernels and the float32 product, and no attention", CpuChoicesNamed),
        ("cpu tuning: a hold on the CPU's measurements (CpuTuning.HoldMeasurements, over a device's proof) measures nothing and keeps nothing: an operation at a shape none measured runs under it unmeasured, twice, nothing in the machine's file; once the hold ends the same shape is measured and kept; the results equal bit for bit", CpuHeldMeasurements),
        ("cpu tuning: the vector paths (IDRAK_CPU_VECTORS auto, native, portable, scalar) parse; portable 128-bit vectors where the runtime reports no NEON; the description says what runs", CpuVectorPathsChosen),
        ("cpu tuning: one result on every CPU (plan 37, P0 and P0b): exp, log, the sigmoids, GELU, softmax, log-softmax, sin, cos and pow with their gradients, layer norm, batch statistics over short runs in chunks, the gated activations, few-row products, the sums past one chunk, the sampler's weights and the host's double functions (PortableMath) hash to the pinned bits (the same with DOTNET_EnableAVX512=0, DOTNET_EnableAVX2=0, DOTNET_EnableHWIntrinsic=0 and IDRAK_CPU_VECTORS=scalar, portable or native)", CpuOneResult),
        ("cpu tuning: the portable math (plan 37, P0b): the CPU's float sin and cos lanes give their scalar form's bits and are within an ulp of MathF's over [-1e4, 1e4]; PortableMath's sin, cos, tan, atan, atan2, tanh, pow, log2 and log10 are within a few ulp of Math's, with its special cases; integer powers, log2 of powers of two and log10 of powers of ten exact", CpuPortableMath),
    ];

    // A hold on the CPU's measurements (a device's proof runs its CPU references under it): an element-wise operation at a
    // shape no choice holds (a fresh folder, the process's choices forgotten) measures no width and keeps none under it; the
    // same shape asked once the hold ends is measured and kept in the machine's file; the widths split the work alone.
    private static void CpuHeldMeasurements(Device device)
    {
        CpuOnly(device);
        if (!System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated)
        {
            Skip("no vectors accelerated: one width, nothing measured either way");
        }

        string folder = Path.Combine(Path.GetTempPath(), "idrak-cpu-held-" + Guid.NewGuid().ToString("N"));
        string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        bool autotune = CpuTuning.Autotune;
        var tunings = new TuningCounter();
        try
        {
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
            CpuTuning.Autotune = true;
            CpuBackend.ForgetChoices();
            string file = CpuChoices.FilePath ?? throw new Exception("no file under a folder setting");
            float[] Run()
            {
                using var x = Tensor.From([.. Enumerable.Range(0, 3001).Select(i => i * 0.001f)], [3001], device);
                using var y = x.Exp();
                return y.ToArray();
            }

            bool Kept() => File.Exists(file) && File.ReadAllLines(file).Any(l => l.StartsWith("lanes Unary Exp 2^12x2^0 ", StringComparison.Ordinal));
            using (Telemetry.Subscribe(tunings))
            {
                float[] held;
                using (CpuTuning.HoldMeasurements())
                {
                    held = Run();
                    Run();
                }

                int underHold = tunings.Total;
                bool keptUnderHold = Kept();
                var measured = Run();
                Check(underHold == 0 && !keptUnderHold, $"under the hold nothing is measured or kept: {underHold} tunings, kept {keptUnderHold}");
                Check(tunings.Total > 0 && Kept(), $"once the hold ends the shape is measured and kept: {tunings.Total} tunings, kept {Kept()}");
                Check(held.AsSpan().SequenceEqual(measured), "the held run gives the measured run's result bit for bit");
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", setting);
            CpuTuning.Autotune = autotune;
            CpuBackend.ForgetChoices();
            try
            {
                Directory.Delete(folder, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    // The host's room (CpuBackend.HostAvailable): positive, and no more than the machine's memory where the system reports
    // its total (Linux, Android) or the runtime's total memory plus its paging file (Windows: the commit's limit).
    private static void CpuHostAvailable()
    {
        long available = CpuBackend.HostAvailable();
        long total = SystemMemory.Read().Total ?? CpuBackend.Memory.Total;
        Check(available > 0, $"the host's available memory is positive: {available:N0} bytes");
        if (!OperatingSystem.IsWindows())
        {
            Check(available <= total, $"within the machine's memory: {available:N0} of {total:N0} bytes");
        }

        Console.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"    the host can still give {available / 1048576.0:F0} MiB (the machine's memory {total / 1048576.0:F0} MiB)"));
    }

    // RoundTimes' runs counted per candidate.
    private struct CountedRuns : CpuChoices.ICandidates
    {
        public int[] Runs;

        public readonly void Run(int index) => Runs[index]++;
    }

    internal static void CpuChoicesKept(Device device)
    {
        if (device.Backend is not CpuBackend || !FirstRun(nameof(CpuChoicesKept)))
        {
            return;
        }

        var counted = new CountedRuns { Runs = new int[3] };
        bool unsettled = false;
        var times = CpuChoices.RoundTimes(ref counted, 3, ref unsettled);
        Check(times.Length == 3 && counted.Runs[0] == counted.Runs[1] && counted.Runs[1] == counted.Runs[2] && counted.Runs[0] >= 10,
            $"every candidate run alike: {string.Join(", ", counted.Runs)} runs");

        // An owner whose candidates settled quiet before (its field set) times them alike too, and its field stays set.
        var known = new CountedRuns { Runs = new int[3] };
        bool settled = true;
        times = CpuChoices.RoundTimes(ref known, 3, ref settled);
        Check(times.Length == 3 && settled && known.Runs[0] == known.Runs[1] && known.Runs[1] == known.Runs[2] && known.Runs[0] >= 10,
            $"settled before: every candidate run alike, the owner's field kept: {string.Join(", ", known.Runs)} runs");
        var picked = new CountedRuns { Runs = new int[3] };
        Check(CpuChoices.Pick(ref picked, [3.0, 1.0, 2.0]) == 1 && picked.Runs.Sum() == 0, "no tie: the fastest kept, nothing re-timed");
        int tie = CpuChoices.Pick(ref picked, [1.0, 1.02, 5.0]);
        Check(tie is 0 or 1 && picked.Runs[0] == picked.Runs[1] && picked.Runs[0] > 0 && picked.Runs[2] == 0,
            $"a tie within 3 %: the tied re-timed head to head alike (whichever is faster wins), the rest not: {string.Join(", ", picked.Runs)} runs");

        string folder = Path.Combine(Path.GetTempPath(), "idrak-cpu-choices-" + Guid.NewGuid().ToString("N"));
        string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        var vectors = ComputeResources.CpuVectors;
        bool autotune = CpuTuning.Autotune;
        try
        {
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
            CpuTuning.Autotune = true;
            string file = CpuChoices.FilePath ?? throw new Exception("no file under a folder setting");
            Check(file.StartsWith(Path.Combine(folder, "cpu"), StringComparison.Ordinal), $"the machine's file {file} lies in the folder set");
            string[] Lines() => File.Exists(file) ? File.ReadAllLines(file) : [];
            void Measure(CpuVectorPaths paths)
            {
                ComputeResources.CpuVectors = paths;
                CpuBackend.ForgetChoices();
                using var x = Tensor.From([.. Enumerable.Range(0, 3001).Select(i => i * 0.001f)], [3001], device);
                using var y = x.Exp();
                GC.KeepAlive(y.ToArray());
            }

            // Where the runtime accelerates no vectors (DOTNET_EnableHWIntrinsic=0, or a CPU without them) one float at a time
            // is the only width under auto as under scalar: nothing measured, nothing kept.
            bool widths = System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated;
            string autoKey = $"lanes Unary Exp 2^12x2^0 Automatic t{ComputeResources.MaxCpuThreads} c";
            Measure(CpuVectorPaths.Automatic);
            var lines = Lines();
            Check(lines.Length >= 3 && lines[1] == CpuChoices.Identity, $"the file names the machine ({CpuChoices.Identity}): {string.Join(" | ", lines.Take(2))}");
            Check(ProductRoutes.Choices.TryGetValue("cpu: Unary Exp 2^12x2^0", out var chosenAuto)
                && (widths ? lines.Any(l => l.StartsWith(autoKey, StringComparison.Ordinal)) : chosenAuto.StartsWith("one float at a time (the only candidate)", StringComparison.Ordinal) && !lines.Any(l => l.StartsWith(autoKey, StringComparison.Ordinal))),
                widths ? "auto's choice kept under auto" : $"no vectors: one float at a time the only candidate under auto, nothing kept: {chosenAuto}");
            Measure(CpuVectorPaths.Scalar);
            lines = Lines();
            Check(ProductRoutes.Choices.TryGetValue("cpu: Unary Exp 2^12x2^0", out var chosen) && chosen.StartsWith("one float at a time (the only candidate)", StringComparison.Ordinal),
                $"under scalar one float at a time, the only candidate (nothing measured): {chosen}");
            Check(!lines.Any(l => l.Contains(" Scalar ", StringComparison.Ordinal) && l.Contains("Exp", StringComparison.Ordinal)), "nothing measured under scalar is kept");
            Check(lines.Any(l => l.StartsWith(autoKey, StringComparison.Ordinal)) == widths, widths ? "auto's choice still there" : "no vectors: still nothing kept under auto");

            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", "0");
            Check(CpuChoices.FilePath is null, "IDRAK_TUNING_CACHE=0 keeps no file");
        }
        finally
        {
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", setting);
            ComputeResources.CpuVectors = vectors;
            CpuTuning.Autotune = autotune;
            CpuBackend.ForgetChoices();
            try
            {
                Directory.Delete(folder, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    internal static void CpuChoicesNamed(Device device)
    {
        if (device.Backend is not CpuBackend || !FirstRun(nameof(CpuChoicesNamed)))
        {
            return;
        }

        // The described lane's code: every lane's kernels by every instruction set, the float32 product, nothing of attention.
        var candidates = typeof(CpuBackend).GetNestedType("LaneCandidates", System.Reflection.BindingFlags.NonPublic) ?? throw new Exception("no LaneCandidates");
        var walked = CpuCode.Walked(candidates);
        foreach (string reached in (string[])["CpuBackend+VnniInstructions::", "CpuBackend+Avx2Instructions::", "CpuBackend+NeonInstructions::", "CpuBackend+PortableInstructions::",
                     "CpuBackend+DescribedKernels::", "CpuBackend+DescribedPlan::", "::Void ProductOverRows(", "CpuBackend+CpuRanges::"])
        {
            Check(walked.Any(w => w.Contains(reached, StringComparison.Ordinal)), $"the described lane's code reaches {reached} ({walked.Count} methods)");
        }

        Check(!walked.Any(w => w.Contains("Attention", StringComparison.Ordinal) || w.Contains("Attend", StringComparison.Ordinal)), "the described lane's code reaches no attention");
        string code = CpuCode.Of(candidates);
        Check(code.Length == 16 && code.All(Uri.IsHexDigit) && CpuCode.Of(candidates) == code, $"one fingerprint of 16 hex digits: {code}");

        string folder = Path.Combine(Path.GetTempPath(), "idrak-cpu-named-" + Guid.NewGuid().ToString("N"));
        string? setting = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        var vectors = ComputeResources.CpuVectors;
        bool autotune = CpuTuning.Autotune;
        try
        {
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
            CpuTuning.Autotune = true;
            ComputeResources.CpuVectors = CpuVectorPaths.Automatic;
            CpuBackend.ForgetChoices();
            string file = CpuChoices.FilePath ?? throw new Exception("no file under a folder setting");

            // Variants of a group: each read under its own name alone; the four most recently measured kept; a key of the
            // group's words alone (an earlier build's) left as it is.
            CpuChoices.Keep("test shape", "cA", "1");
            Check(CpuChoices.TryGet("test shape", "cA", out var one) && one == "1" && !CpuChoices.TryGet("test shape", "cB", out _), "a variant read under its own name alone");
            File.AppendAllText(file, "test shape\tolder\n");
            foreach (string variant in (string[])["cB", "cC", "cD", "cE"])
            {
                Thread.Sleep(2);
                CpuChoices.Keep("test shape", variant, variant[1..]);
            }

            var group = File.ReadAllLines(file).Where(l => l.StartsWith("test shape ", StringComparison.Ordinal)).ToArray();
            Check(group.Length == CpuChoices.MostVariants && !group.Any(l => l.StartsWith("test shape cA\t", StringComparison.Ordinal))
                && group.Any(l => l.StartsWith("test shape cE\tE\t", StringComparison.Ordinal)), $"the four most recent kept: {string.Join(" | ", group)}");
            Check(File.ReadAllLines(file).Contains("test shape\tolder"), "an earlier build's key left as it is");

            // A width kept under other code (its fingerprint changed) is measured again, its new choice kept beside it.
            using (var x = Tensor.From([.. Enumerable.Range(0, 3001).Select(i => i * 0.001f)], [3001], device))
            using (var y = x.Exp())
            {
                GC.KeepAlive(y.ToArray());
            }

            string prefix = $"lanes Unary Exp 2^12x2^0 Automatic t{ComputeResources.MaxCpuThreads} c";
            string? kept = File.ReadAllLines(file).FirstOrDefault(l => l.StartsWith(prefix, StringComparison.Ordinal));
            if (!System.Runtime.Intrinsics.Vector128.IsHardwareAccelerated)
            {
                // No vectors accelerated (DOTNET_EnableHWIntrinsic=0, or a CPU without them): one float at a time is the only
                // width, so nothing is measured or kept to name.
                Check(kept is null, $"no vectors: no width measured, none kept: {kept}");
                return;
            }

            Check(kept is not null && kept.Length > prefix.Length + 17 && kept[prefix.Length..(prefix.Length + 16)].All(Uri.IsHexDigit) && kept[prefix.Length + 16] == '/',
                $"the key names the code and the candidates: {kept}");
            string other = prefix + "0000000000000000" + kept![(prefix.Length + 16)..];
            File.WriteAllLines(file, [.. File.ReadAllLines(file).Select(l => l == kept ? other : l)]);
            CpuBackend.ForgetChoices();
            using (var x = Tensor.From([.. Enumerable.Range(0, 3001).Select(i => i * 0.001f)], [3001], device))
            using (var y = x.Exp())
            {
                GC.KeepAlive(y.ToArray());
            }

            var both = File.ReadAllLines(file).Where(l => l.StartsWith(prefix, StringComparison.Ordinal)).ToArray();
            Check(both.Length == 2 && both.Contains(other), $"measured again under its own code, the other kept beside it: {string.Join(" | ", both)}");
        }
        finally
        {
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", setting);
            ComputeResources.CpuVectors = vectors;
            CpuTuning.Autotune = autotune;
            CpuBackend.ForgetChoices();
            try
            {
                Directory.Delete(folder, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    internal static void CpuPortableMath(Device device)
    {
        if (device.Backend is not CpuBackend || !FirstRun(nameof(CpuPortableMath)))
        {
            return;
        }

        // Float sin and cos: lanes against the scalar form (bits) and MathF (an ulp of the result or 1e-7 absolute near zeros).
        int width = Vector<float>.Count;
        var inputs = new List<float> { 0f, -0f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, 1e-30f, MathF.PI / 2, MathF.PI, 1e6f };
        for (float v = -1e4f; v <= 1e4f; v += 0.7319f)
        {
            inputs.Add(v);
        }

        for (float v = -7f; v <= 7f; v += 1e-3f)
        {
            inputs.Add(v);
        }

        while (inputs.Count % 16 != 0)
        {
            inputs.Add(0.25f);
        }

        float[] values = [.. inputs], sines = new float[values.Length], cosines = new float[values.Length];
        for (int i = 0; i < values.Length; i += width)
        {
            CpuMath.Sin(new Vector<float>(values.AsSpan(i, width))).CopyTo(sines.AsSpan(i, width));
            CpuMath.Cos(new Vector<float>(values.AsSpan(i, width))).CopyTo(cosines.AsSpan(i, width));
        }

        int differ = 0;
        double worst = 0;
        float worstAt = 0;
        for (int i = 0; i < values.Length; i++)
        {
            float x = values[i];
            differ += BitConverter.SingleToInt32Bits(CpuMath.Sin(x)) != BitConverter.SingleToInt32Bits(sines[i]) ? 1 : 0;
            differ += BitConverter.SingleToInt32Bits(CpuMath.Cos(x)) != BitConverter.SingleToInt32Bits(cosines[i]) ? 1 : 0;
            if (!float.IsFinite(x))
            {
                Check(float.IsNaN(sines[i]) && float.IsNaN(cosines[i]), $"sin and cos of {x} are NaN, got {sines[i]}, {cosines[i]}");
                continue;
            }

            foreach (var (got, expected) in new[] { (sines[i], Math.Sin(x)), (cosines[i], Math.Cos(x)) })
            {
                float magnitude = MathF.Abs((float)expected);
                double ulps = Math.Abs(got - expected) / Math.Max(MathF.BitIncrement(magnitude) - magnitude, float.Epsilon);   // in the result's ulps
                if (ulps > worst)
                {
                    (worst, worstAt) = (ulps, x);
                }
            }
        }

        Check(differ == 0, $"the float sin and cos lanes give their scalar form's bits: {differ} of {2 * values.Length} differ");
        Check(worst <= 1.0, $"the float sin and cos are within an ulp of the true value: {worst:F2} ulp at x = {worstAt}");

        // The double functions against the runtime's (a few ulp), and their special cases.
        double sinWorst = 0, tanWorst = 0, atanWorst = 0, tanhWorst = 0, powWorst = 0, logWorst = 0;
        static double Relative(double got, double expected) => expected == got ? 0 : Math.Abs(got - expected) / Math.Max(Math.Abs(expected), 1e-300);
        for (double v = -1e5; v <= 1e5; v += 13.37)
        {
            sinWorst = Math.Max(sinWorst, Math.Max(Math.Abs(PortableMath.Sin(v) - Math.Sin(v)), Math.Abs(PortableMath.Cos(v) - Math.Cos(v))));
        }

        for (double v = -1.5; v <= 1.5; v += 1e-4)
        {
            tanWorst = Math.Max(tanWorst, Relative(PortableMath.Tan(v), Math.Tan(v)));
            atanWorst = Math.Max(atanWorst, Math.Max(Relative(PortableMath.Atan(v * 40), Math.Atan(v * 40)), Relative(PortableMath.Atan2(v, 1 - v), Math.Atan2(v, 1 - v))));
            tanhWorst = Math.Max(tanhWorst, Relative(PortableMath.Tanh(v * 9), Math.Tanh(v * 9)));
            powWorst = Math.Max(powWorst, Relative(PortableMath.Pow(Math.Abs(v) * 7 + 0.01, v * 20), Math.Pow(Math.Abs(v) * 7 + 0.01, v * 20)));
            logWorst = Math.Max(logWorst, Math.Max(Relative(PortableMath.Log2(Math.Abs(v) * 1e3 + 1e-9), Math.Log2(Math.Abs(v) * 1e3 + 1e-9)),
                Relative(PortableMath.Log10(Math.Abs(v) * 1e3 + 1e-9), Math.Log10(Math.Abs(v) * 1e3 + 1e-9))));
        }

        Check(sinWorst <= 3e-16 && tanWorst <= 1e-15 && atanWorst <= 1e-15 && tanhWorst <= 1e-14 && powWorst <= 2e-13 && logWorst <= 1e-15,
            $"the double functions are close to the runtime's: sin and cos {sinWorst:E2} absolute, tan {tanWorst:E2}, atan and atan2 {atanWorst:E2}, tanh {tanhWorst:E2}, pow {powWorst:E2}, log2 and log10 {logWorst:E2}");
        bool exact = Enumerable.Range(-1074, 2098).All(e => PortableMath.Log2(Math.ScaleB(1, e)) == e)
                     && Enumerable.Range(0, 23).All(e => PortableMath.Log10(Math.Pow(10, e)) == e && PortableMath.Pow(10, e) == Math.Pow(10, e))
                     && PortableMath.Pow(1024, 3) == 1073741824 && PortableMath.Pow(2, -3) == 0.125 && PortableMath.Pow(-2, 3) == -8;
        Check(exact, "log2 of every power of two, log10 and pow of the powers of ten a double holds, and integer powers are exact");
        Check(PortableMath.Pow(0, -1) == double.PositiveInfinity && PortableMath.Pow(-0.0, -1) == double.NegativeInfinity && double.IsNaN(PortableMath.Pow(-2, 0.5))
              && PortableMath.Pow(double.NaN, 0) == 1 && PortableMath.Pow(1, double.NaN) == 1 && PortableMath.Pow(0.5, double.PositiveInfinity) == 0
              && PortableMath.Pow(double.NegativeInfinity, 3) == double.NegativeInfinity && PortableMath.Atan2(0, -1) == Math.PI && PortableMath.Atan2(-0.0, 1) == 0
              && double.IsNegative(PortableMath.Atan2(-0.0, 1)) && PortableMath.Atan2(1, 0) == Math.PI / 2 && PortableMath.Atan(double.PositiveInfinity) == Math.PI / 2
              && PortableMath.Tanh(-30) == -1 && double.IsNaN(PortableMath.Sin(double.PositiveInfinity)) && PortableMath.Sin(-0.0) == 0 && double.IsNegative(PortableMath.Sin(-0.0))
              && PortableMath.Cos(0) == 1 && PortableMathF.Pow(2f, 10f) == 1024f && PortableMathF.Pow(-8f, 1f / 3) is float.NaN,
            "the special cases are Math's: pow at 0, ±∞ and NaN, atan2's quadrants and signed zeros, atan and tanh at the ends, sin and cos at ∞ and ±0");
    }

    // The pinned bits of CpuOneResult's outputs (see there): any change to the CPU's arithmetic changes them, on purpose only.
    private const string CpuOneResultBits = "21953D092DF51A40";

    internal static void CpuOneResult(Device device)
    {
        if (device.Backend is not CpuBackend || !FirstRun(nameof(CpuOneResult)))
        {
            return;
        }

        var random = new Random(23);
        float[] Values(int count, float low, float high) => [.. Enumerable.Range(0, count).Select(_ => low + random.NextSingle() * (high - low))];
        var outputs = new List<(string What, float[] Values)>();
        const int Rows = 3, Cols = 1037;                                    // a tail past every vector width and the 16 lanes
        using (var scope = new TensorScope())
        {
            float[] xs = Values(Rows * Cols, -9f, 9f), gs = Values(Rows * Cols, -1f, 1f);
            var g = Tensor.From(gs, [Rows, Cols], device);
            foreach (var (name, op) in new (string, Func<Tensor, Tensor>)[]
                     {
                         ("exp", t => t.Exp()), ("log", t => (t.Square() + 1e-3f).Log()), ("sigmoid", t => t.Sigmoid()), ("silu", t => t.Silu()),
                         ("gelu", t => t.Gelu()), ("gelu erf", t => t.GeluErf()), ("tanh", t => t.Tanh()), ("softmax", t => t.Softmax()),
                         ("log-softmax", t => t.LogSoftmax()), ("sin", t => t.Sin()), ("cos", t => t.Cos()), ("pow 2.5", t => (t.Square() + 0.5f).Pow(2.5f)),
                     })
            {
                var x = Tensor.From(xs, [Rows, Cols], device, requiresGrad: true);
                var y = op(x);
                outputs.Add((name, y.ToArray()));
                (y * g).Sum().Backward();
                outputs.Add((name + "'s gradient", x.Grad!.ToArray()));
            }

            var gamma = Tensor.From(Values(Cols, 0.5f, 1.5f), [Cols], device, requiresGrad: true);
            var beta = Tensor.From(Values(Cols, -0.5f, 0.5f), [Cols], device, requiresGrad: true);
            var normed = Tensor.From(xs, [Rows, Cols], device, requiresGrad: true);
            var norm = normed.LayerNormTrain(gamma, beta, 1e-5f);
            outputs.Add(("layer norm", norm.ToArray()));
            (norm * g).Sum().Backward();
            outputs.Add(("layer norm's input gradient", normed.Grad!.ToArray()));
            outputs.Add(("layer norm's gamma gradient", gamma.Grad!.ToArray()));

            var gate = Tensor.From(xs, [Rows, Cols], device);
            foreach (var activation in new[] { Idrak.Abstraction.Generation.FeedForwardActivation.Silu, Idrak.Abstraction.Generation.FeedForwardActivation.Gelu })
            {
                outputs.Add(($"gated {activation}", Tensor.GatedActivation(gate, g, activation).ToArray()));
            }

            // Few rows against B stored [n, k] (the lane sums).
            var a = Tensor.From(Values(2 * Cols, -1f, 1f), [2, Cols], device);
            var b = Tensor.From(Values(67 * Cols, -1f, 1f), [67, Cols], device);
            outputs.Add(("few-row product", a.MatMul(b, transposeB: true).ToArray()));

            float[] big = Values(70_001, -1f, 1f);                            // past one reduction chunk
            outputs.Add(("sum past one chunk", [Tensor.From(big, [big.Length], device).Sum().Item()]));

            // Batch statistics over short runs (inner 2 < 16): three chunks of rows, their sums added in chunk order.
            const int Outer = 12_000, Groups = 7, Inner = 2;
            var batch = Tensor.From(Values(Outer * Groups * Inner, -3f, 3f), [Outer, Groups, Inner], device, requiresGrad: true);
            var normalized = batch.Normalize(Outer, Groups, Inner, 1e-5f, out var batchMean, out var batchVariance);
            outputs.Add(("batch norm", normalized.ToArray()));
            outputs.Add(("batch norm's mean and variance", [.. batchMean.ToArray(), .. batchVariance.ToArray()]));
            (normalized * Tensor.From(Values(Outer * Groups * Inner, -1f, 1f), [Outer, Groups, Inner], device)).Sum().Backward();
            outputs.Add(("batch norm's gradient", batch.Grad!.ToArray()));
        }

        // The host's double functions (PortableMath), as two floats a double.
        double[] arguments = [.. Enumerable.Range(0, 300).Select(i => -40.0 + i * 0.2771)];
        double[] portable = [.. arguments.Select(PortableMath.Sin), .. arguments.Select(PortableMath.Cos), .. arguments.Select(PortableMath.Tan),
            .. arguments.Select(PortableMath.Atan), .. arguments.Select(v => PortableMath.Atan2(v, 3.5 - v)), .. arguments.Select(v => PortableMath.Tanh(v / 8)),
            .. arguments.Select(v => PortableMath.Pow(Math.Abs(v) + 0.1, v / 7)), .. arguments.Select(v => PortableMath.Log2(Math.Abs(v) + 1e-3)),
            .. arguments.Select(v => PortableMath.Log10(Math.Abs(v) + 1e-3)), .. arguments.Select(v => PortableMath.Exp(v)), .. arguments.Select(v => PortableMath.Log(Math.Abs(v) + 1e-3))];
        outputs.Add(("portable double math", System.Runtime.InteropServices.MemoryMarshal.Cast<double, float>(portable.AsSpan()).ToArray()));

        float[] p = Values(Cols, -2f, 2f);
        double[] doubles = [.. Enumerable.Range(0, 400).Select(i => -700.0 + i * 3.5123)];
        outputs.Add(("double exp and log", [.. doubles.Select(v => (float)CpuMath.ExpDouble(v / 4)), .. doubles.Select(v => (float)CpuMath.LogDouble(Math.Abs(v) + 1e-3))]));

        var weights = new float[Cols];
        float[]? candidateScores = null, candidateWeights = null;
        try
        {
            float total = Idrak.Abstraction.Generation.SamplingWeights.Compute(p, weights, 0.7f, 40, 0.9f, 0.05f, new float[40], ref candidateScores, ref candidateWeights);
            outputs.Add(("sampler weights", [.. weights, total]));
        }
        finally
        {
            foreach (var rented in new[] { candidateScores, candidateWeights })
            {
                if (rented is not null)
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(rented);
                }
            }
        }

        using var hash = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        foreach (var (what, values) in outputs)
        {
            var bits = System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan());
            hash.AppendData(bits);
            Console.WriteLine($"    {what}: bits {Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bits))[..16]}");
        }

        string all = Convert.ToHexString(hash.GetHashAndReset())[..16];
        Console.WriteLine($"    all: bits {all} ({System.Numerics.Vector<float>.Count}-wide Vector<float>, accelerated {System.Numerics.Vector.IsHardwareAccelerated}, " +
                          $"512-bit {System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated}, IDRAK_CPU_VECTORS {ComputeResources.CpuVectors})");
        Check(all == CpuOneResultBits, $"the CPU's outputs hash to {all}, pinned {CpuOneResultBits}: the same bits are expected on every CPU and vector path");
    }

    internal static void CpuTuningFormulas(Device device)
    {
        if (device.Backend is not CpuBackend)
        {
            return;
        }

        var reference = CpuInfo.With(32 << 10, 1 << 20) with { VectorFloats = 8, VectorRegisters = 16, CacheLine = 64 };
        Check(CpuTuning.ParallelElementsFormula(reference) == 1 << 16, "element-wise cut-over 65,536 (the former ParallelThreshold)");
        Check(CpuTuning.TransposeTile(reference) == 32, "transpose tile 32 (the former constant)");

        // Other machines: the values follow the reported caches.
        var smallL2 = reference with { L2 = 512 << 10 };
        Check(CpuTuning.ParallelElementsFormula(smallL2) == 1 << 15, "512 KiB L2: half the cut-over");
        var bigL1 = reference with { L1 = 128 << 10, L2 = 4 << 20 };
        Check(CpuTuning.TransposeTile(bigL1) == 64, "128 KiB L1 / 4 MiB L2: transpose tile 64");
        Console.WriteLine($"    {CpuTuning.Describe().Replace("\n", "\n    ")}");
    }

    // The products of a float32 weight kept as its checkpoint stores it (rows [n, k]: a CPU load's, StoredMatMul by the
    // float32 product alone) and of B given transposed (MatMul's transposeB) against MatMul over the weight as a float32
    // master ([k, n]): one order, each output's terms fused in k's order, so the same bits whatever path, width or row count
    // runs (a few rows by the rows' own kernel, more by the tiles).
    // A float32 weight's product measured fresh (a shape of its own, a tuning folder of the test's own) while the CPU holds
    // more than its caches: its route names the cold copies; with tune.cold hidden, none.
    internal static void CpuColdMeasurement(Device device)
    {
        if (device.Backend is not CpuBackend backend)
        {
            return;
        }

        long caches = CpuTuning.CacheBytes;
        Check(caches > 0, $"the caches hold {caches} bytes");
        using var held = Tensor.Zeros([(int)Math.Min(int.MaxValue / 2, caches / sizeof(float) + (1 << 20))], device);
        var r = new Random(17);
        string Measured(int k, int n)
        {
            float[] w = [.. Enumerable.Range(0, n * k).Select(_ => r.NextSingle() * 2 - 1)];
            float[] x = [.. Enumerable.Range(0, k).Select(_ => r.NextSingle() * 2 - 1)];
            using var xs = Tensor.From(x, [1, k], device);
            using var stored = Tensor.Stored(Idrak.Abstraction.Types.F32.Type, System.Runtime.InteropServices.MemoryMarshal.AsBytes(w.AsSpan()), [n, k], device);
            using var y = Tensor.Zeros([1, n], device);
            backend.StoredMatMul(xs.Storage, stored.Storage, y.Storage, 1, n, k);
            return ProductRoutes.Choices.TryGetValue($"cpu: described (1 values in 4 bytes) 1x{k}->{n}", out var chosen) ? chosen : "";
        }

        string? cache = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");
        _ = CpuChoices.TryGet("test", "load", out _);                     // the machine's file read as it is set
        string folder = Path.Combine(Path.GetTempPath(), "idrak-cpu-cold-" + Guid.NewGuid().ToString("N"));
        Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", folder);
        bool hidden = CpuRetimes.ColdHidden;
        try
        {
            CpuRetimes.ColdHidden = false;
            string cold = Measured(1031, 257);
            Check(cold.Contains("cold, over ", StringComparison.Ordinal), $"held past the caches: the candidates timed cold ({cold})");
            CpuRetimes.ColdHidden = true;
            string warm = Measured(1033, 259);
            Check(warm.Length > 0 && !warm.Contains("cold", StringComparison.Ordinal), $"IDRAK_CPU_HIDE=tune.cold: on the weight itself ({warm})");
        }
        finally
        {
            CpuRetimes.ColdHidden = hidden;
            Environment.SetEnvironmentVariable("IDRAK_TUNING_CACHE", cache);
            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, recursive: true);
            }
        }

        Console.WriteLine($"    the caches hold {caches >> 20} MiB: a weight's candidates timed cold past twice that");
    }

    internal static void CpuFloatRowsAsMatMul(Device device)
    {
        if (device.Backend is not CpuBackend backend)
        {
            return;
        }

        var r = new Random(41);
        var shapes = new List<(int M, int K, int N, float[] X, float[] W, float[] Expected)>();
        foreach (int k in new[] { 4, 37, 1037 })
        {
            foreach (int n in new[] { 1, 8, 37, 129 })
            {
                float[] w = [.. Enumerable.Range(0, n * k).Select(_ => r.NextSingle() * 2 - 1)];
                var transposed = new float[k * n];
                for (int j = 0; j < n; j++)
                {
                    for (int p = 0; p < k; p++)
                    {
                        transposed[p * n + j] = w[j * k + p];
                    }
                }

                foreach (int m in new[] { 1, 2, 3, 4, 5, 8, 9 })
                {
                    float[] x = [.. Enumerable.Range(0, m * k).Select(_ => r.NextSingle() * 2 - 1)];
                    using var xs = Tensor.From(x, [m, k], device);
                    using var ws = Tensor.From(transposed, [k, n], device);
                    using var expected = xs.MatMul(ws);
                    shapes.Add((m, k, n, x, w, expected.ToArray()));
                }
            }
        }

        var d = Idrak.Abstraction.Types.F32.Type.Description!;
        void Same(string what)
        {
            foreach (var (m, k, n, x, w, expected) in shapes)
            {
                var lanes = CpuBackend.DescribedLanesOf(d, k);
                bool rowsRun = k >= 4 && (System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
                    && ComputeResources.CpuVectors is not (CpuVectorPaths.Portable or CpuVectorPaths.Scalar) && !CpuRetimes.RowsStreamHidden;
                Check(lanes.Count > 1 && lanes.Contains("the float32 product (W's rows packed as it reads them)")
                      && lanes.Any(name => name.StartsWith("the float32 product's few rows", StringComparison.Ordinal)) == rowsRun,
                    $"{what}: float32 rows of {k} values offer the float32 product's tiles beside the described lane, and its few rows where the kernel runs ({rowsRun}): {string.Join(", ", lanes)}");
                using var xs = Tensor.From(x, [m, k], device);
                using var stored = Tensor.Stored(Idrak.Abstraction.Types.F32.Type, System.Runtime.InteropServices.MemoryMarshal.AsBytes(w.AsSpan()), [n, k], device);
                using var y = Tensor.Zeros([m, n], device);
                backend.StoredMatMul(xs.Storage, stored.Storage, y.Storage, m, n, k);
                using var rows = Tensor.From(w, [n, k], device);
                using var byRows = xs.MatMul(rows, transposeB: true);
                var byLanes = new List<(string Name, float[] Values, bool Bits)>
                {
                    ("MatMul with B transposed", byRows.ToArray(), true), ("StoredMatMul (its measured lane)", y.ToArray(), false),
                };
                for (int lane = 0; lane < lanes.Count; lane++)
                {
                    var values = new float[m * n];
                    Check(CpuBackend.DescribedRowLane(lane, d, w, w.Length, x, values, m, n, k), $"{what}: the lane {lanes[lane]} runs");
                    byLanes.Add((lanes[lane], values, lanes[lane].StartsWith("the float32 product", StringComparison.Ordinal)));
                }

                foreach (var (name, values, bits) in byLanes)
                {
                    for (int i = 0; i < expected.Length; i++)
                    {
                        if (bits && BitConverter.SingleToInt32Bits(values[i]) != BitConverter.SingleToInt32Bits(expected[i]))
                        {
                            throw new Exception($"{what}: {name}, {m} x {k} by {n}: element {i} is {values[i]}, MatMul over the weight transposed {expected[i]}");
                        }

                        // Every lane: the float64 sum of the terms within float32's rounding of their size.
                        int row = i / n, column = i % n;
                        double sum = 0, size = 0;
                        for (int p = 0; p < k; p++)
                        {
                            double term = (double)x[row * k + p] * w[column * k + p];
                            (sum, size) = (sum + term, size + Math.Abs(term));
                        }

                        if (!(Math.Abs(values[i] - sum) <= 1e-5 * size + 1e-30))
                        {
                            throw new Exception($"{what}: {name}, {m} x {k} by {n}: element {i} is {values[i]:R}, the float64 sum {sum:R} (terms' size {size:R})");
                        }
                    }
                }
            }
        }

        var vectors = ComputeResources.CpuVectors;
        int threads = ComputeResources.MaxCpuThreads;
        bool rowsHidden = CpuRetimes.RowsStreamHidden;
        try
        {
            foreach (var paths in Enum.GetValues<CpuVectorPaths>())
            {
                ComputeResources.CpuVectors = paths;
                Same($"vector paths {paths}");
                foreach (var lanes in Enum.GetValues<CpuBackend.Lanes>().Where(CpuBackend.LanesRun))
                {
                    CpuBackend.ForcedLanes = lanes;
                    try
                    {
                        Same($"vector paths {paths}, {CpuBackend.LanesName(lanes)}");
                    }
                    finally
                    {
                        CpuBackend.ForcedLanes = null;
                    }
                }
            }

            ComputeResources.CpuVectors = vectors;
            ComputeResources.MaxCpuThreads = 1;
            Same("one thread");
            ComputeResources.MaxCpuThreads = threads;
            CpuRetimes.RowsStreamHidden = true;                                   // IDRAK_CPU_HIDE=rows.stream: the tiles
            Same("rows.stream hidden");
        }
        finally
        {
            ComputeResources.CpuVectors = vectors;
            ComputeResources.MaxCpuThreads = threads;
            CpuRetimes.RowsStreamHidden = rowsHidden;
        }

        Console.WriteLine($"    {shapes.Count} shapes: the float32 product's lanes and B transposed give MatMul's bits, every lane the float64 sum within float32's rounding, on every path, width, one thread and with rows.stream hidden");
    }

    internal static void CpuTunedChoicesMatch(Device device)
    {
        if (device.Backend is not CpuBackend)
        {
            return;
        }

        var r = new Random(12);
        float[] Values(int n, bool zeros = false) => [.. Enumerable.Range(0, n).Select(i => zeros && i % 7 == 3 ? 0f : r.NextSingle() * 2 - 1)];
        var elements = Values(300_001);
        var other = Values(300_001);

        float[][] Run()
        {
            var results = new List<float[]>();
            using (Autograd.NoGrad())
            {
                using var a = Tensor.From(elements, [elements.Length], device);
                using var b = Tensor.From(other, [other.Length], device);
                using var sum = a + b;
                using var product = sum * a;
                using var total = product.Sum();
                results.Add(product.ToArray());
                results.Add(total.ToArray());
            }

            return [.. results];
        }

        int totalIndex = 1;                                                   // the Sum: chunks follow the thread count (as before)
        void Same(float[][] expected, float[][] actual, string what, bool sameThreads = true)
        {
            Check(expected.Length == actual.Length, $"{what}: {actual.Length} results, expected {expected.Length}");
            for (int i = 0; i < expected.Length; i++)
            {
                if (!sameThreads && i == totalIndex)
                {
                    // Other chunks add the 300,001 terms in another order: rounding differs by up to about √n float32
                    // steps (on a 6-core ARM64 phone 2.7e-6 of the total; on x64 machines it stayed below 1e-6).
                    AssertClose(expected[i], actual[i], MathF.Sqrt(elements.Length) * MathF.Pow(2, -23), $"{what}: the sum (summed in chunks per thread count, as before)");
                    continue;
                }

                for (int j = 0; j < expected[i].Length; j++)
                {
                    if (BitConverter.SingleToInt32Bits(expected[i][j]) != BitConverter.SingleToInt32Bits(actual[i][j]))
                    {
                        throw new Exception($"{what}: result {i}, element {j} is {actual[i][j]}, the fallback gives {expected[i][j]}");
                    }
                }
            }
        }

        bool autotune = CpuTuning.Autotune;
        var elementsOverride = CpuTuning.ParallelElementsOverride;
        try
        {
            CpuTuning.Autotune = false;                                         // the fallback: formulas only
            CpuTuning.ParallelElementsOverride = null;
            var fallback = Run();

            CpuTuning.Autotune = true;
            Same(fallback, Run(), "measured cut-overs");

            foreach (int e in new[] { 1, int.MaxValue, 4096 })
            {
                CpuTuning.ParallelElementsOverride = e;
                Same(fallback, Run(), $"cut-over {e}");
            }

            CpuTuning.ParallelElementsOverride = 1;
            var vectors = ComputeResources.CpuVectors;
            try
            {
                foreach (var paths in Enum.GetValues<CpuVectorPaths>())
                {
                    ComputeResources.CpuVectors = paths;
                    Same(fallback, Run(), $"vector paths {paths}");
                }
            }
            finally
            {
                ComputeResources.CpuVectors = vectors;
            }

            int threads = ComputeResources.MaxCpuThreads;
            CpuTuning.ParallelElementsOverride = null;
            try
            {
                ComputeResources.MaxCpuThreads = 1;
                Same(fallback, Run(), "one thread", sameThreads: false);
            }
            finally
            {
                ComputeResources.MaxCpuThreads = threads;
            }
        }
        finally
        {
            CpuTuning.Autotune = autotune;
            CpuTuning.ParallelElementsOverride = elementsOverride;
        }
    }

    internal static void CpuTuningCache(Device device)
    {
        if (device.Backend is not CpuBackend)
        {
            return;
        }

        Check(CpuInfo.ParseSize("32K") == 32 << 10 && CpuInfo.ParseSize("1024K") == 1 << 20 && CpuInfo.ParseSize("33 MiB") == 33L << 20
            && CpuInfo.ParseSize("") == 0 && CpuInfo.ParseSize("12Q") == 0, "cache sizes as Linux reports them");
        Check(CpuInfo.CountList("0-3,8,10-11") == 7 && CpuInfo.CountList("5") == 1, "processor lists as Linux reports them");
        var machine = CpuInfo.Current;
        Check(machine.LogicalProcessors == Environment.ProcessorCount && machine.PhysicalCores >= 1 && machine.PhysicalCores <= machine.LogicalProcessors
            && machine.VectorFloats == Vector<float>.Count && machine.L1 > 0 && machine.L2 > 0 && machine.CacheLine > 0, $"the machine's report: {machine}");
    }

    // The half-width last round against whole tiles to the end (TailTilesHidden), bit for bit: each lane of the described
    // lane by DescribedRowLane, then the grouped pass (Linear.ForwardMany) and the gate/up pair (FeedForward) on the CPU.
    internal static void CpuTailTileBits(Device device)
    {
        CpuOnly(device);
        bool hidden = CpuRetimes.TailTilesHidden;
        var random = new Random(53);
        int runs = 0;
        static bool Same(float[] a, float[] b) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.AsBytes(b.AsSpan()));
        float[] Run(Func<float[]> make, bool whole)
        {
            CpuRetimes.TailTilesHidden = whole;
            return make();
        }

        try
        {
            var types = new (string Name, Idrak.Abstraction.IElementType Type, int K)[]
            {
                ("q4_k", Idrak.Types.Q4_K.Type, 512), ("q6_k", Idrak.Types.Q6_K.Type, 768), ("q8_0", Idrak.Types.Q8_0.Type, 512), ("q4_0", Idrak.Types.Q4_0.Type, 320),
                ("iq2_xxs", Idrak.Types.IQ2_XXS.Type, 512), ("bfloat16", Idrak.Abstraction.Types.BF16.Type, 520),
            };
            foreach (var (name, type, k) in types)
            {
                var d = type.Description!;
                var lanes = CpuBackend.DescribedLanesOf(d, k);
                foreach (int n in new[] { 37, 600 })
                {
                    var bytes = LaneBitsBytes(d, k, n, random);
                    var words = new float[(bytes.Length + 3) / 4];
                    Buffer.BlockCopy(bytes, 0, words, 0, bytes.Length);
                    var x = LaneBitsValues(random, k);
                    for (int lane = 0; lane < lanes.Count; lane++)
                    {
                        int at = lane;
                        float[] Product()
                        {
                            var y = new float[n];
                            CpuBackend.DescribedRowLane(at, d, words, words.Length, x, y, 1, n, k);
                            return y;
                        }

                        Check(Same(Run(Product, true), Run(Product, false)), $"{name} [{k}, {n}], lane {lanes[lane]}: half-width last tiles change the bits");
                        runs++;
                    }
                }
            }

            foreach (var type in new Idrak.Abstraction.IElementType[] { Idrak.Types.Q4_K.Type, Idrak.Types.Q8_0.Type })
            {
                const int Dim = 256, Hidden = 1040;
                float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
                using var q = StoredLinear(type, Values(600 * Dim), 600, Dim, device);
                using var kk = StoredLinear(type, Values(304 * Dim), 304, Dim, device);
                using var v = StoredLinear(type, Values(304 * Dim), 304, Dim, device);
                using var block = new FeedForward(StoredLinear(type, Values(Hidden * Dim), Hidden, Dim, device), StoredLinear(type, Values(Hidden * Dim), Hidden, Dim, device),
                    StoredLinear(type, Values(Dim * Hidden), Dim, Hidden, device), FeedForwardActivation.Silu);
                var input = Values(Dim);
                float[] Grouped()
                {
                    using var noGrad = Autograd.NoGrad();
                    using var scope = new TensorScope();
                    var outputs = Linear.ForwardMany(Tensor.From(input, [1, 1, Dim], device), q, kk, v);
                    return [.. outputs.SelectMany(o => o.ToArray())];
                }

                float[] Gated()
                {
                    using var noGrad = Autograd.NoGrad();
                    using var scope = new TensorScope();
                    return block.Forward(Tensor.From(input, [1, 1, Dim], device)).ToArray();
                }

                foreach (var (what, make) in new (string, Func<float[]>)[] { ("grouped q, k, v", Grouped), ("gate/up and down", Gated) })
                {
                    Check(Same(Run(make, true), Run(make, false)), $"{type.Name}, {what}: half-width last tiles change the bits");
                    runs++;
                }
            }
        }
        finally
        {
            CpuRetimes.TailTilesHidden = hidden;
        }

        Console.WriteLine($"    {runs} products, each the whole tiles' bits");
    }
}
