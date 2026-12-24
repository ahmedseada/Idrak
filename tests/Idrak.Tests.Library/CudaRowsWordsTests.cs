// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak;
using Idrak.Abstraction.Diagnostics;
using Idrak.Gpu.Cuda;

// CUDA's words lanes (PtxKernels.RowsForm.Words): a few rows' products over the integer lane's int8s, four values a word
// made float32 by byte permutes, against x as it is. Their order is not the rows lane's (each chunk's lane values times x
// summed, then scaled), so they are held to the bound every lane that takes x as it is is held to: DeviceProof's
// StoredReference, each output within float32's rounding of the float64 product of the decoded weights.
internal abstract partial class Tests
{
    internal static void CudaRowsWordsHide(Device device)
    {
        _ = device;
        if (!FirstRun(nameof(CudaRowsWordsHide)))
        {
            return;
        }

        var limits = CudaLimitFixtures.Documented(8, 6, 30);
        Check((limits.Features & CudaFeatures.RowsWords) != 0, "every device's features hold the words lanes");
        var hidden = limits.Lower("Rows.Words");
        Check((hidden.Features & CudaFeatures.RowsWords) == 0 && hidden.Features == (limits.Features & ~CudaFeatures.RowsWords) && hidden.Lowered == "no rows.words",
            $"rows.words hides the words lanes alone: {hidden.Lowered} ({CudaDeviceLimits.NamesOf(hidden.Features)})");
        Check(CudaDeviceLimits.FeatureNames.Count(f => f.Name == "rows.words") == 1, "rows.words is one of IDRAK_CUDA_HIDE's names");
        Check((limits.Features & CudaFeatures.RowsWide) != 0, "every device's features hold the wide lanes");
        var noWide = limits.Lower("Rows.Wide");
        Check((noWide.Features & CudaFeatures.RowsWide) == 0 && noWide.Features == (limits.Features & ~CudaFeatures.RowsWide) && noWide.Lowered == "no rows.wide",
            $"rows.wide hides the wide lanes alone: {noWide.Lowered} ({CudaDeviceLimits.NamesOf(noWide.Features)})");
        Check(CudaDeviceLimits.FeatureNames.Count(f => f.Name == "rows.wide") == 1, "rows.wide is one of IDRAK_CUDA_HIDE's names");
        Check((limits.Features & CudaFeatures.RowsXShared) != 0, "every device's features hold the x-staged wide lanes");
        var noStaged = limits.Lower("Rows.XShared");
        Check((noStaged.Features & CudaFeatures.RowsXShared) == 0 && noStaged.Features == (limits.Features & ~CudaFeatures.RowsXShared) && noStaged.Lowered == "no rows.xshared",
            $"rows.xshared hides the x-staged wide lanes alone: {noStaged.Lowered} ({CudaDeviceLimits.NamesOf(noStaged.Features)})");
        Check(CudaDeviceLimits.FeatureNames.Count(f => f.Name == "rows.xshared") == 1, "rows.xshared is one of IDRAK_CUDA_HIDE's names");
    }

    // On a CUDA device: the words lanes are among a few rows' ways for each type the integer lane reads (4 rows: the
    // generation lanes', staged and direct), and the type's StoredReference case, every way judged, agrees.
    internal static void CudaRowsWordsOnDevice(Device device)
    {
        if (device.Type != DeviceType.Cuda)
        {
            return;
        }

        var cuda = (CudaBackend)device.Backend;
        int seed = 0x3057;
        foreach (string name in (string[])["q4_k", "q8_0", "q5_0", "q4_1", "iq4_nl", "q6_k"])
        {
            var type = BuiltInTypes.All.Types.First(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase));
            if (!cuda.Reads(type.Description) || cuda.DescribedOf(type.Description) is not { } plan || plan.WordsReason is not null)
            {
                Console.WriteLine($"  {name}: no words lanes ({(cuda.DescribedOf(type.Description) is { } p ? p.WordsReason : "not read")})");
                continue;
            }

            const int M = 4, N = 37, K = 1024;
            var random = new Random(seed);
            using var weight = Tensor.Stored(type, [.. Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1))], [N, K], device);
            using var x = Tensor.From([.. Enumerable.Range(0, M * K).Select(_ => (float)(random.NextDouble() * 2 - 1))], [M, K], device);
            using var y = Tensor.Zeros([M, N], device);
            int ways = cuda.StoredProductWays(type.Description, M, K), words = 0, wide = 0, staged = 0, sameBits = 0;
            var wideOut = new float[4][];
            var stagedOut = new float[4][];
            for (int way = 0; way < ways; way++)
            {
                string? named = cuda.StoredProductWay(way, x.Storage, weight.Storage, y.Storage, M, N, K);
                words += named is not null && named.Contains("a word at a time", StringComparison.Ordinal) ? 1 : 0;
                bool wideWay = named is not null && named.Contains("8 contiguous values a thread", StringComparison.Ordinal);
                bool stagedWay = wideWay && named!.Contains("x staged in shared memory", StringComparison.Ordinal);
                wide += wideWay && !stagedWay ? 1 : 0;
                staged += stagedWay ? 1 : 0;
                if (wideWay)
                {
                    // The split from the way's name ("N warps a group of 8 rows"), its output kept by it.
                    string text = named!, tail = text[(text.LastIndexOf("; ", StringComparison.Ordinal) + 2)..];
                    int split = System.Numerics.BitOperations.Log2(uint.Parse(tail[..tail.IndexOf(' ')], CultureInfo.InvariantCulture));
                    (stagedWay ? stagedOut : wideOut)[split] = y.ToArray();
                }
            }

            for (int split = 0; split < 4; split++)
            {
                sameBits += wideOut[split] is { } a && stagedOut[split] is { } b && a.AsSpan().SequenceEqual(b) ? 1 : 0;
            }

            var proved = ProofCases.StoredReference.Run(cuda, type, seed++, ProofDepth.Full);
            Console.WriteLine($"  {name}: {words} words ways, {wide} wide ways and {staged} x-staged wide ways of {ways} (wide: {plan.WideReason ?? "read"}); StoredReference {proved.Outcome}{(proved.Difference is { } d ? ": " + d : "")}");
            Check(words == 8, $"{name}: the words lanes among {M} rows' ways, staged and direct by split: {words} of {ways}");
            Check(wide == (plan.WideReason is null ? 4 : 0), $"{name}: the wide lanes among {M} rows' ways, direct by split, where the wide reading holds ({plan.WideReason ?? "it does"}): {wide} of {ways}");
            Check(staged == (plan.WideReason is null ? 4 : 0), $"{name}: the x-staged wide lanes among {M} rows' ways (x's {M} rows of {K} fit a block), direct by split: {staged} of {ways}");
            Check(sameBits == staged, $"{name}: each x-staged wide lane gives its wide lane's bits, split by split ({sameBits} of {staged} the same)");
            Check(proved.Outcome == ProofOutcome.Agrees, $"{name}: StoredReference {proved.Outcome}: {proved.Difference}");
        }
    }

    // A decoding step's measured route over a type the wide form reads (CudaBackend.MeasureRouted, few rows).
    internal static void CudaRowsWideRoute(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            return;                                                              // CUDA's few rows' route
        }

        if ((cuda.Limits.Features & CudaFeatures.RowsWide) == 0 || cuda.Limits.WideOwnSizes)
        {
            Skip($"the wide form is hidden or measured at its own sizes here ({cuda.Limits.Lowered})");
        }

        bool autotune = CudaBackend.Autotune, persist = CudaBackend.PersistTuning;
        try
        {
            CudaBackend.PersistTuning = false;                                   // measure here, whatever an earlier run kept
            CudaBackend.Autotune = true;
            int seed = 0x3058, checkedTypes = 0;
            foreach (string name in (string[])["q4_k", "q8_0"])
            {
                var type = BuiltInTypes.All.Types.First(t => string.Equals(t.Name, name, StringComparison.OrdinalIgnoreCase));
                if (!cuda.Reads(type.Description) || cuda.DescribedOf(type.Description) is not { } plan || plan.WideReason is not null)
                {
                    Console.WriteLine($"  {name}: no wide form ({(cuda.DescribedOf(type.Description) is { } p ? p.WideReason : "not read")})");
                    continue;
                }

                cuda.ForgetTuning();
                const int N = 512, K = 2048;
                var random = new Random(seed++);
                float[] values = [.. Enumerable.Range(0, N * K).Select(_ => (float)(random.NextDouble() * 2 - 1))];
                float[] xs = [.. Enumerable.Range(0, K).Select(_ => (float)(random.NextDouble() * 2 - 1))];
                using var weight = Tensor.Stored(type, values, [N, K], device);
                using var cpuWeight = Tensor.Stored(type, values, [N, K], Device.Cpu);
                using var cx = Tensor.From(xs, [1, K], Device.Cpu);
                using var cy = Tensor.Empty([1, N], Device.Cpu);
                Device.Cpu.Backend.StoredMatMul(cx.Storage, cpuWeight.Storage, cy.Storage, 1, N, K);
                float[] want = cy.ToArray();
                var routes = new RouteMeasurements();
                void Product(string what)
                {
                    using var x = Tensor.From(xs, [1, K], device);
                    using var y = Tensor.Empty([1, N], device);
                    device.Backend.StoredMatMul(x.Storage, weight.Storage, y.Storage, 1, N, K);
                    AssertClose(want, y.ToArray(), 4e-2f * Math.Max(1f, want.Max(Math.Abs)), $"{name}: {what}: one row against the CPU");
                }

                using (Telemetry.Subscribe(routes))
                {
                    Product("measured");
                    int measured = routes.All;
                    var outer = routes.Outer;
                    Console.WriteLine($"  {name}: the route's measurements {string.Join(", ", outer)} lanes ({measured} with the sizes)");
                    Check(outer.Count >= 2 && outer[1] >= 2 && outer.Skip(1).All(c => c <= outer[0] + 1),
                        $"{name}: the other lanes first ({(outer.Count > 0 ? outer[0] : 0)}), then their winner and tie against the wide form: {string.Join(", ", outer)}");
                    Product("asked again");
                    Check(routes.All == measured, $"{name}: asked again, {routes.All - measured} measured");
                }

                checkedTypes++;
            }

            if (checkedTypes == 0)
            {
                Skip($"no type here takes the wide form on {device}");
            }
        }
        finally
        {
            CudaBackend.Autotune = autotune;
            CudaBackend.PersistTuning = persist;
            cuda.ForgetTuning();
        }
    }

    // The stored products' route measurements a hook sees: every one, and the candidates of those not inside another.
    private sealed class RouteMeasurements : ITelemetryHook
    {
        public TelemetryLevel Levels => TelemetryLevel.Devices;

        public int All { get; private set; }

        public List<int> Outer { get; } = [];

        public void OnTuning(in TuningCompleted e)
        {
            if (e.Operation != "ProductRoute")
            {
                return;
            }

            All++;
            if (!e.Nested)
            {
                Outer.Add(e.Candidates);
            }
        }
    }
}
