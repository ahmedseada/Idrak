// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Gpu.Cuda;

// CUDA's fused linear attention and short causal convolution (CudaBackend.LinearAttention.cs) against the float64
// reference of LinearAttentionTests.cs, as Vulkan's (VulkanLinearAttentionTests.cs): the same random configurations
// through both forms (a prompt at once in chunks, then a prompt and its tokens one by one by the recurrence) at the
// measured plans and at every plan CUDA offers (the recurrence at each lane count, the chunked form at each capacity),
// CUDA's own kernels seen to run (no operation taken by the host); a Gated DeltaNet head of a small hybrid model's shape (16 heads,
// key and value dims of 128) and a prompt of 4096 tokens with slow decays too, and its fused time against the composed path's; the short convolution's time over that
// head's q, k and v channels.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CudaLinearAttentionGroup =
    [
        ("cuda linear attention: the device's fused kernels (rule additive and delta, gate none, per-head and per-key-channel; a prompt in chunks with its state carried, a token alone by the recurrence; at the measured plans and at every plan offered: the recurrence on 8, 16 and 32 lanes a column, chunks of 8, 16 and 32) and its short causal convolution with the carry against the float64 reference over the random configurations and a Gated DeltaNet head of 16 heads of 128 and a prompt of 4096 tokens with slow decays, within the float32 bound, CUDA's own kernels seen to run (no host call); the fused time against the composed path's", CudaLinearAttention),
    ];

    internal static void CudaLinearAttention(Device device)
    {
        if (device.Backend is not CudaBackend cuda)
        {
            Skip($"CUDA's own kernels (not on {device})");
            return;
        }

        var random = new Random(20261227);
        int runs = 0, plans = 0;
        double worst = 0;
        long before = Idrak.Abstraction.Operations.Kernels.HostCalls(cuda);
        foreach (string rule in (ReadOnlySpan<string>)["additive", "delta"])
        {
            foreach (string gate in (ReadOnlySpan<string>)["none", "per-head", "per-key-channel"])
            {
                for (int trial = 0; trial < 6; trial++)
                {
                    var c = RandomLinearCase(random, rule, gate);
                    c = trial == 0 ? c with { Chunk = 0 } : c;                       // the device's measured chunk length
                    worst = Math.Max(worst, LinearCaseWithin(c, device, $"{rule}/{gate}"));
                    worst = Math.Max(worst, LinearPlansWithin(cuda, c, device, $"{rule}/{gate}", ref plans));
                    runs += 2;
                }
            }
        }

        // A Gated DeltaNet head of a small hybrid model's shape: 16 heads, key and value dims of 128, L2-normalized q and k.
        var shape = new LinearAttentionShape(16, 16, 16, 128, 128, "delta", "per-head", LinearQueryKeyNorm.L2, 1e-6f, 1f / MathF.Sqrt(128));
        var hybrid = LinearCaseOf(random, shape, 1, 80, 0);
        worst = Math.Max(worst, LinearCaseWithin(hybrid, device, "delta/per-head, 16 heads of 128"));
        worst = Math.Max(worst, LinearPlansWithin(cuda, hybrid, device, "delta/per-head, 16 heads of 128", ref plans));
        runs += 2;
        // A long prompt with slow decays (the state's error carried over thousands of tokens): 4 heads of 128, delta/per-head.
        var longShape = new LinearAttentionShape(4, 4, 4, 128, 128, "delta", "per-head", LinearQueryKeyNorm.L2, 1e-6f, 1f / MathF.Sqrt(128));
        var longCase = LinearCaseOf(random, longShape, 1, 4096, 0);
        longCase = longCase with { Gate = [.. longCase.Gate!.Select(g => g * 0.02f)] };
        int longPlans = 0;
        double longWorst = Math.Max(LinearCaseWithin(longCase, device, "delta/per-head, 4096 tokens"), LinearPlansWithin(cuda, longCase, device, "delta/per-head, 4096 tokens", ref longPlans));
        worst = Math.Max(worst, longWorst);
        runs += 2;
        plans += longPlans;
        string growth = LongErrorGrowth(longCase, device);
        long hosted = Idrak.Abstraction.Operations.Kernels.HostCalls(cuda) - before;
        string Why() => string.Join(" | ", cuda.KernelFailures.Concat(cuda.KernelPaths).Where(l => l.Contains("linear", StringComparison.Ordinal) || l.Contains("causal", StringComparison.Ordinal)));
        Check(hosted == 0, $"{device}: CUDA's own linear-attention kernels ran ({hosted} operations taken by the host; {Why()})");

        before = Idrak.Abstraction.Operations.Kernels.HostCalls(cuda);
        CausalConvAgainstReference(device);
        hosted = Idrak.Abstraction.Operations.Kernels.HostCalls(cuda) - before;
        Check(hosted == 0, $"{device}: CUDA's own causal convolution kernels ran ({hosted} operations taken by the host; {Why()})");
        Console.WriteLine($"    {device}: {runs} fused runs at the measured plans and {plans} at each plan offered within their float32 bounds (the largest error {worst:P1} of its bound; "
            + $"a prompt of 4096 tokens with slow decays {longWorst:P1}: {growth})");
        LinearAttentionSpeed(device, shape);
        CausalConvSpeed(device, 2 * shape.KeyHeads * shape.KeyDim + shape.ValueHeads * shape.ValueDim, 4);
    }

    // The long case's error growth at the measured plan: the largest error over its first and its last 256 tokens, beside
    // the outputs' root mean square.
    private static string LongErrorGrowth(LinearCase c, Device device)
    {
        var (yRef, _, _) = LinearReference(c, LinearAttentionRules.Of(c.Shape.Rule), LinearAttentionGates.Of(c.Shape.Gate), 128);
        var (y, _) = LinearOnDevice(c, device, 0, null);
        int perToken = c.Shape.Heads * c.Shape.ValueDim;
        double Largest(int from, int to)
        {
            double most = 0;
            for (int i = from * perToken; i < to * perToken; i++)
            {
                most = Math.Max(most, Math.Abs(y[i] - yRef[i]));
            }

            return most;
        }

        double rms = Math.Sqrt(yRef.Sum(v => v * v) / yRef.Length);
        return $"the largest error {Largest(0, 256):G3} over its first 256 tokens, {Largest(c.Tokens - 256, c.Tokens):G3} over its last 256 (the outputs' RMS {rms:G3})";
    }

    // Every plan CUDA offers the case (the recurrence at each lane count, the chunked form at each capacity), the prompt at
    // once through CudaBackend.LinearAttentionPlannedForTests, against the float64 reference within the float32 bound: the
    // largest error's share of its bound.
    private static double LinearPlansWithin(CudaBackend cuda, LinearCase c, Device device, string what, ref int count)
    {
        var s = c.Shape;
        var offered = cuda.LinearPlansForTests(s, c.Sequences, c.Tokens);
        Check(offered.Any(p => p > 100) && (c.Tokens == 1 || s.KeyDim > 256 || offered.Any(p => p < 100)),
            $"{what}: {Describe(c)}: CUDA offers the recurrence and the chunked form ({string.Join(", ", offered)})");
        var (yRef, stateRef, bound) = LinearReference(c, LinearAttentionRules.Of(s.Rule), LinearAttentionGates.Of(s.Gate), 128);
        double worst = 0;
        foreach (int plan in offered)
        {
            using var scope = new TensorScope();
            int S = c.Sequences, T = c.Tokens;
            var q = Tensor.From(c.Q, [S, T, s.KeyHeads, s.KeyDim], device);
            var k = Tensor.From(c.K, [S, T, s.KeyHeads, s.KeyDim], device);
            var v = Tensor.From(c.V, [S, T, s.ValueHeads, s.ValueDim], device);
            var g = c.Gate is null ? null : Tensor.From(c.Gate, s.Gate == "per-key-channel" ? [S, T, s.Heads, s.KeyDim] : [S, T, s.Heads], device);
            var beta = c.Beta is null ? null : Tensor.From(c.Beta, [S, T, s.Heads], device);
            var state = Tensor.From(c.State, [S, s.Heads, s.KeyDim, s.ValueDim], device);
            var y = Tensor.Zeros([S, T, s.Heads, s.ValueDim], device);
            string at = plan > 100 ? $"the recurrence on {plan - 100} lanes a column" : $"chunks of {plan}";
            Check(cuda.LinearAttentionPlannedForTests(plan, q.Storage, k.Storage, v.Storage, g?.Storage, beta?.Storage, state.Storage, y.Storage, s, S, T, c.Starts),
                $"{what}: {Describe(c)}: {at} runs");
            var (ys, states) = (y.ToArray(), state.ToArray());
            int bad = 0;
            for (int i = 0; i < ys.Length; i++)
            {
                double error = Math.Abs(ys[i] - yRef[i]);
                worst = bound[i] > 0 && double.IsFinite(bound[i]) ? Math.Max(worst, error / bound[i]) : worst;
                if (!(error <= bound[i]) && bad++ == 0)
                {
                    Check(false, $"{what}, {at}: {Describe(c)}: output {i} is {ys[i]}, the reference {yRef[i]:R} (error {error:G3}, bound {bound[i]:G3})");
                }
            }

            for (int i = 0; i < states.Length; i++)
            {
                double stateBound = BoundOf(s.KeyDim + s.ValueDim + 128 + c.Tokens, Math.Abs(stateRef[i]) + 4);
                if (!(Math.Abs(states[i] - stateRef[i]) <= stateBound) && bad++ == 0)
                {
                    Check(false, $"{what}, {at}: {Describe(c)}: state {i} is {states[i]}, the reference {stateRef[i]:R} (bound {stateBound:G3})");
                }
            }

            count++;
        }

        return worst;
    }

    // The short causal convolution's time over q, k and v's channels of the head above (silu, the window of 4): a prompt of
    // 256 tokens and a token alone, a call each after a warm-up.
    private static void CausalConvSpeed(Device device, int channels, int width)
    {
        var random = new Random(5);
        float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
        using var weight = Tensor.From(Values(channels * width), [channels, width], device);
        using var carry = Tensor.From(Values((width - 1) * channels), [1, width - 1, channels], device);
        string Time(int tokens, int calls)
        {
            using var scope = new TensorScope();
            var x = Tensor.From(Values(tokens * channels), [1, tokens, channels], device);
            Tensor.CausalConv(x, weight, null, carry, ConvActivation.Silu, null).Dispose();
            device.Backend.Synchronize();
            var watch = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < calls; i++)
            {
                Tensor.CausalConv(x, weight, null, carry, ConvActivation.Silu, null).Dispose();
            }

            device.Backend.Synchronize();
            return $"{watch.Elapsed.TotalMilliseconds / calls:F3} ms";
        }

        Console.WriteLine($"    {device}: the short causal convolution over {channels} channels, a window of {width} (silu): a prompt of 256 tokens {Time(256, 16)}, a token {Time(1, 64)}");
    }
}
