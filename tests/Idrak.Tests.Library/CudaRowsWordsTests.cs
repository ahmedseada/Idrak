// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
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
            int ways = cuda.StoredProductWays(type.Description, M, K), words = 0, wide = 0;
            for (int way = 0; way < ways; way++)
            {
                string? named = cuda.StoredProductWay(way, x.Storage, weight.Storage, y.Storage, M, N, K);
                words += named is not null && named.Contains("a word at a time", StringComparison.Ordinal) ? 1 : 0;
                wide += named is not null && named.Contains("8 contiguous values a thread", StringComparison.Ordinal) ? 1 : 0;
            }

            var proved = ProofCases.StoredReference.Run(cuda, type, seed++, ProofDepth.Full);
            Console.WriteLine($"  {name}: {words} words ways and {wide} wide ways of {ways} (wide: {plan.WideReason ?? "read"}); StoredReference {proved.Outcome}{(proved.Difference is { } d ? ": " + d : "")}");
            Check(words == 8, $"{name}: the words lanes among {M} rows' ways, staged and direct by split: {words} of {ways}");
            Check(wide == (plan.WideReason is null ? 4 : 0), $"{name}: the wide lanes among {M} rows' ways, direct by split, where the wide reading holds ({plan.WideReason ?? "it does"}): {wide} of {ways}");
            Check(proved.Outcome == ProofOutcome.Agrees, $"{name}: StoredReference {proved.Outcome}: {proved.Difference}");
        }
    }
}
