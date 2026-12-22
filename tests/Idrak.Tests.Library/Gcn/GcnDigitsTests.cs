// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak;
using Idrak.Abstraction.Devices;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's digits lane (GcnKernels.Digits.cs) on the GCN interpreter: which built-in types its plan reads (HipTypePlan.
// DigitsReason), x's rounding to int8 digits against the rounding computed here bit for bit, and the lane's products
// after it within 1e-5 of the float64 product of the rounded x and the decoded weights, on the families whose processors
// have the dot products of four bytes.
internal abstract partial class Tests
{
    // The processors the digits lane is proven on: one of each family whose versions have the dot products.
    private static readonly string[] DigitsTargets = ["gfx906", "gfx1030", "gfx1100", "gfx1201"];

    internal static void GcnDigitsPlans(Device device)
    {
        _ = device;
        var read = new List<string>();
        var refused = new List<string>();
        foreach (var type in BuiltInTypes.All.Types)
        {
            var plan = HipTypePlan.Of(type.Description);
            if (plan.DigitsReadable)
            {
                read.Add(string.Create(CultureInfo.InvariantCulture, $"{type.Name} (chunks of {plan.DigitsChunk}, {plan.XDigits} digit{(plan.XDigits == 1 ? "" : "s")})"));
                Check(plan.DigitsChunk is 16 or 32 && plan.XDigits is 1 or 2 && plan.XDigits == ProductPrecision.Terms(type.Description, XForm.Int8Blocks),
                    $"{type.Name}: chunks of {plan.DigitsChunk}, {plan.XDigits} digits (the type's gate's {ProductPrecision.Terms(type.Description, XForm.Int8Blocks)})");
            }
            else
            {
                refused.Add($"{type.Name}: {plan.DigitsReason}");
            }
        }

        foreach (string name in (ReadOnlySpan<string>)["q4_0", "q8_0", "q4_k", "q6_k"])
        {
            Check(read.Any(r => r.StartsWith(name + " ", StringComparison.Ordinal)), $"{name} read by the digits lane: {string.Join(", ", read)}");
        }

        foreach (string name in (ReadOnlySpan<string>)["bfloat16", "iq4_nl"])
        {
            Check(refused.Any(r => r.StartsWith(name + ":", StringComparison.Ordinal)), $"{name} not read by the digits lane, with why: {string.Join(" | ", refused)}");
        }

        Console.WriteLine($"    read: {string.Join(", ", read)}");
        Console.WriteLine($"    not read: {string.Join(" | ", refused)}");
    }

    // x [m, k] rounded as the digits lane takes it (XForm.Int8Blocks; the kernel's arithmetic, each float32 operation rounded
    // on its own): the digits [digits, m, k], the block scales [m, k / 32], the chunk sums [m, k / chunk] (empty for none).
    private static (sbyte[] Digits, float[] Scales, float[] Sums) DigitsRounded(float[] xs, int m, int k, int digits, int chunk)
    {
        var codes = new sbyte[digits * m * k];
        var scales = new float[m * k / 32];
        var sums = new float[chunk > 0 ? m * k / chunk : 0];
        for (int r = 0; r < m; r++)
        {
            for (int b = 0; b < k / 32; b++)
            {
                float most = 0f;
                bool nan = false;
                for (int j = 32 * b; j < 32 * b + 32; j++)
                {
                    float x = xs[r * k + j];
                    nan |= float.IsNaN(x);
                    most = float.IsNaN(x) ? most : MathF.Max(most, MathF.Abs(x));
                }

                float inverse = most == 0f ? 0f : 127f / most;
                scales[r * k / 32 + b] = nan ? float.NaN : most / 127f;
                var chunkSums = new int[digits, chunk > 0 ? 32 / chunk : 0];
                for (int j = 32 * b; j < 32 * b + 32; j++)
                {
                    float rest = xs[r * k + j] * inverse;
                    for (int d = 0; d < digits; d++)
                    {
                        float digit = Math.Clamp(MathF.Round(rest, MidpointRounding.ToEven), -127f, 127f);
                        int integer = (int)digit;
                        codes[(d * m + r) * k + j] = (sbyte)integer;
                        if (chunk > 0)
                        {
                            chunkSums[d, (j - 32 * b) / chunk] += integer;
                        }

                        rest = (rest - digit) * 254f;
                    }
                }

                for (int c = 0; chunk > 0 && c < 32 / chunk; c++)
                {
                    float joined = chunkSums[digits - 1, c];
                    for (int d = digits - 2; d >= 0; d--)
                    {
                        joined = chunkSums[d, c] + joined / 254f;
                    }

                    sums[(r * k + 32 * b) / chunk + c] = joined;
                }
            }
        }

        return (codes, scales, sums);
    }

    // A kernel assembled for `isa`, its printed text reading back to its bytes, and its image.
    private static (GcnKernelCode Code, GcnKernelImage Image) DigitsBuilt(GcnKernelSource source, GcnIsaVersion isa)
    {
        var target = KernelTarget(isa);
        GcnKernelCode code;
        using (var asm = new GcnAssembler(target, isa))
        {
            code = asm.AssembleKernel(source.Text);
            Check(AssembleGcn(target, isa, asm.PrintedText).AsSpan().SequenceEqual(code.Code.Span), $"{source.Name} ({isa}): its printed text reads back to other bytes");
        }

        return (code, GcnCodeObjectReader.Read(GcnCodeObject.Write(target, isa, 5, [code]), source.Name));
    }

    // Runs the x digits kernel over `xs` [m, k] in `memory` (mapping its outputs); the digits', scales' and sums' addresses.
    private static (ulong Digits, ulong Scales, ulong Sums) DigitsRun(GcnMemory memory, (GcnKernelCode Code, GcnKernelImage Image) kernel, float[] xs, int m, int k,
        int digits, int chunk, ulong seed)
    {
        ulong x = memory.Map<float>("x", xs), codes = memory.Map("digits", digits * m * k), scales = memory.Map("scales", 4 * (m * k / 32));
        ulong sums = memory.Map("sums", Math.Max(4, chunk > 0 ? 4 * (m * k / chunk) : 4));
        var arguments = new byte[GcnCodeObject.KernargBytes(kernel.Code)];
        GcnKernels.PackArguments(kernel.Code.Arguments, arguments, x, codes, scales, sums, (uint)m, (uint)k);
        GcnInterpreter.Run(kernel.Image, memory, new GcnDispatch { Workgroups = (m, 1, 1), WorkgroupSize = (256, 1, 1), Arguments = arguments, Seed = seed });
        return (codes, scales, sums);
    }

    internal static void GcnXDigits(Device device)
    {
        _ = device;
        var random = new Random(41);
        const int M = 3, K = 160;
        var xs = new float[M * K];
        for (int i = 0; i < xs.Length; i++)
        {
            // Blocks of magnitudes apart (a block's scale its own), one of zeros, one holding a NaN.
            int block = i % K / 32;
            xs[i] = block == 3 ? 0f : (float)((random.NextDouble() * 2 - 1) * Math.Pow(10, block - 2));
        }

        xs[K + 70] = float.NaN;
        int target = 0;
        foreach (var (digits, chunk) in (ReadOnlySpan<(int, int)>)[(1, 32), (2, 16), (2, 0), (1, 0)])
        {
            var isa = GcnIsaVersion.Parse(DigitsTargets[target++ % DigitsTargets.Length]);
            var kernel = DigitsBuilt(GcnKernels.XDigitsKernel(digits, chunk), isa);
            var (want, wantScales, wantSums) = DigitsRounded(xs, M, K, digits, chunk);
            var memory = new GcnMemory();
            var (codes, scales, sums) = DigitsRun(memory, kernel, xs, M, K, digits, chunk, 1);
            var got = memory.Read<sbyte>(codes, want.Length);
            var gotScales = memory.Read<float>(scales, wantScales.Length);
            string what = $"x_digits d{digits} c{chunk} ({isa})";
            for (int i = 0; i < wantScales.Length; i++)
            {
                Check(BitConverter.SingleToInt32Bits(gotScales[i]) == BitConverter.SingleToInt32Bits(wantScales[i]) || float.IsNaN(gotScales[i]) && float.IsNaN(wantScales[i]),
                    $"{what}: block {i}'s scale {gotScales[i]:R}, {wantScales[i]:R} here");
            }

            // The digits of every block but the one holding the NaN (its products are NaN by its scale).
            int bad = 0;
            for (int i = 0; i < want.Length; i++)
            {
                int r = i / K % M, j = i % K;
                bad += float.IsNaN(wantScales[(r * K + j) / 32]) || got[i] == want[i] ? 0 : 1;
            }

            Check(bad == 0, $"{what}: {bad} of {want.Length} digits differ");
            if (chunk > 0)
            {
                var gotSums = memory.Read<float>(sums, wantSums.Length);
                for (int i = 0; i < wantSums.Length; i++)
                {
                    bool nanBlock = float.IsNaN(wantScales[i * chunk / 32]);
                    Check(nanBlock || BitConverter.SingleToInt32Bits(gotSums[i]) == BitConverter.SingleToInt32Bits(wantSums[i]),
                        $"{what}: chunk {i}'s sum {gotSums[i]:R}, {wantSums[i]:R} here");
                }
            }
        }
    }

    internal static void GcnDigitsProducts(Device device)
    {
        _ = device;
        var random = new Random(43);
        const int N = 37;
        int target = 0;
        var done = new List<string>();
        foreach (string name in (ReadOnlySpan<string>)["q4_0", "q4_1", "q5_0", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k"])
        {
            var type = BuiltInTypes.All.Types.First(t => t.Name == name);
            var plan = HipTypePlan.Of(type.Description);
            if (!plan.DigitsReadable)
            {
                Check(name is not ("q4_0" or "q8_0" or "q4_k" or "q6_k"), $"{name}: not read by the digits lane ({plan.DigitsReason})");
                continue;
            }

            int k = 2 * Math.Max(plan.PatternValues, 256);
            var (stored, weights) = DescribedWeights(type, N, k, random);
            var isa = GcnIsaVersion.Parse(DigitsTargets[target++ % DigitsTargets.Length]);
            var rounding = DigitsBuilt(GcnKernels.XDigitsKernel(plan.XDigits, plan.Mins.Length > 0 ? plan.DigitsChunk : 0), isa);
            double worst = 0;
            foreach (var (lanes, m, rows) in ((int, int, int)[])[(8, 1, 1), (64, 3, 4), (16, 8, 8)])
            {
                var kernel = DigitsBuilt(GcnKernels.DescribedDigitsKernel(plan, rows, lanes), isa);
                worst = Math.Max(worst, DigitsCase(name, plan, kernel, rounding, isa, stored, weights, random, m, N, k, rows, lanes));
            }

            done.Add(string.Create(CultureInfo.InvariantCulture, $"{name} ({isa}, up to {worst:E1})"));
        }

        Console.WriteLine($"    products: {string.Join(", ", done)}");

        // Every row class assembles within the processor's registers on each family: the 8-row launch's pointers (each
        // digit's row, each row's scales and sums) and its sums held through its loop, for the types of most of them.
        foreach (string name in (ReadOnlySpan<string>)["q4_k", "q8_0"])
        {
            var plan = HipTypePlan.Of(BuiltInTypes.All.Types.First(t => t.Name == name).Description);
            foreach (string cpu in DigitsTargets)
            {
                foreach (int rows in GcnKernels.DescribedRows)
                {
                    foreach (int lanes in GcnKernels.DescribedLanes)
                    {
                        _ = DigitsBuilt(GcnKernels.DescribedDigitsKernel(plan, rows, lanes), GcnIsaVersion.Parse(cpu));
                    }
                }
            }
        }

        // The processors without the dot products of four bytes refuse the lane's kernel, naming them.
        var q8 = HipTypePlan.Of(BuiltInTypes.All.Types.First(t => t.Name == "q8_0").Description);
        foreach (string cpu in (ReadOnlySpan<string>)["gfx90c:xnack-", "gfx1010"])
        {
            var isa = GcnIsaVersion.Parse(cpu);
            ThrowsNaming<GcnSyntaxException>(() =>
            {
                using var asm = new GcnAssembler(KernelTarget(isa), isa);
                asm.AssembleKernel(GcnKernels.DescribedDigitsKernel(q8, 1, 8).Text);
            }, $"the digits kernel on {cpu}", "packed dot products");
        }
    }

    // The digits lane over x [m, k] (random) and W [n, k] as stored: x rounded by its kernel, then the lane's kernel; each
    // output within 1e-5 of its terms' magnitudes of the float64 product of the rounded x and the decoded weights, the same
    // bits under two wave orders. The worst error.
    private static double DigitsCase(string name, HipTypePlan plan, (GcnKernelCode Code, GcnKernelImage Image) kernel, (GcnKernelCode Code, GcnKernelImage Image) rounding,
        GcnIsaVersion isa, byte[] stored, double[] weights, Random random, int m, int n, int k, int rows, int lanes)
    {
        var xs = new float[m * k];
        for (int i = 0; i < xs.Length; i++)
        {
            xs[i] = (float)(random.NextDouble() * 2 - 1);
        }

        int digits = plan.XDigits, chunk = plan.Mins.Length > 0 ? plan.DigitsChunk : 0;
        int units = k / plan.PatternValues, rowBytes = (int)plan.RowBytes(k), perBlock = GcnKernels.DescribedRowsPerBlock(lanes);
        float[] Run(ulong seed)
        {
            var memory = new GcnMemory();
            var (codes, scales, sums) = DigitsRun(memory, rounding, xs, m, k, digits, chunk, seed);
            ulong w = memory.Map<byte>("w", stored), y = memory.Map<float>("y", new float[m * n]);
            ulong tables = memory.Map<float>("tables", plan.Tables.Length == 0 ? [0f] : plan.Tables);
            var arguments = new byte[GcnCodeObject.KernargBytes(kernel.Code)];
            GcnKernels.PackArguments(kernel.Code.Arguments, arguments, codes, scales, sums, w, y, tables, (uint)m, (uint)n, (uint)k, (uint)units, (uint)rowBytes);
            GcnInterpreter.Run(kernel.Image, memory, new GcnDispatch
            {
                Workgroups = ((n + perBlock - 1) / perBlock, (m + rows - 1) / rows, 1), WorkgroupSize = (GcnKernels.DescribedThreads, 1, 1), Arguments = arguments, Seed = seed,
            });
            return memory.Read<float>(y, m * n);
        }

        float[] first = Run(1), second = Run(7);
        string what = $"{name}: {GcnKernels.DescribedDigitsName(plan, rows, lanes)} ({isa}), {m}x{n}x{k}";
        Check(MemoryMarshal.AsBytes(first.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(second.AsSpan())), $"{what}: the outputs differ between two wave orders");

        // x as the lane takes it: each value its digits joined at its block's scale.
        var (codesHere, scalesHere, _) = DigitsRounded(xs, m, k, digits, 0);
        var taken = new double[m * k];
        for (int r = 0; r < m; r++)
        {
            for (int j = 0; j < k; j++)
            {
                double value = 0, place = 1;
                for (int d = 0; d < digits; d++)
                {
                    value += codesHere[(d * m + r) * k + j] * place;
                    place /= 254;
                }

                taken[r * k + j] = value * scalesHere[(r * k + j) / 32];
            }
        }

        double worst = 0;
        for (int r = 0; r < m; r++)
        {
            for (int c = 0; c < n; c++)
            {
                double sum = 0, magnitude = 0;
                for (int j = 0; j < k; j++)
                {
                    double term = taken[r * k + j] * weights[(long)c * k + j];
                    sum += term;
                    magnitude += Math.Abs(term);
                }

                float got = first[r * n + c];
                double error = float.IsFinite(got) ? Math.Abs(got - sum) / Math.Max(magnitude, double.Epsilon) : double.PositiveInfinity;
                Check(error <= 1e-5, $"{what}: y[{r}, {c}] is {got:R}, the float64 product of the rounded x {sum:R} (off by {error:E2} of its terms' magnitudes {magnitude:E3})");
                worst = Math.Max(worst, error);
            }
        }

        return worst;
    }
}
