// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Gpu.Vulkan;

// Vulkan's fused linear attention and short causal convolution (VulkanBackend.LinearAttention.cs) against the float64
// reference of LinearAttentionTests.cs: the same random configurations through both forms (a prompt at once in chunks,
// then a prompt and its tokens one by one by the recurrence), the device's own kernels seen to run; a Gated DeltaNet
// head of a small hybrid model's shape (16 heads, key and value dims of 128) too, and its fused time against the
// composed path's.
internal abstract partial class Tests
{
    internal static void VulkanLinearAttention(Device device)
    {
        if (device.Type != DeviceType.Vulkan)
        {
            Skip($"Vulkan's own kernels (not on {device})");
            return;
        }

        var backend = (VulkanBackend)device.Backend;
        var dispatched = new List<string>();
        backend.DispatchedKernel = name =>
        {
            lock (dispatched)
            {
                dispatched.Add(name);
            }
        };
        try
        {
            var random = new Random(20261226);
            int runs = 0;
            double worst = 0;
            foreach (string rule in (ReadOnlySpan<string>)["additive", "delta"])
            {
                foreach (string gate in (ReadOnlySpan<string>)["none", "per-head", "per-key-channel"])
                {
                    for (int trial = 0; trial < 6; trial++)
                    {
                        var c = RandomLinearCase(random, rule, gate);
                        c = trial == 0 ? c with { Chunk = 0 } : c;                   // the device's measured chunk length
                        worst = Math.Max(worst, LinearCaseWithin(c, device, $"{rule}/{gate}"));
                        runs += 2;
                    }
                }
            }

            // A Gated DeltaNet head of a small hybrid model's shape: 16 heads, key and value dims of 128, L2-normalized q and k.
            var shape = new LinearAttentionShape(16, 16, 16, 128, 128, "delta", "per-head", LinearQueryKeyNorm.L2, 1e-6f, 1f / MathF.Sqrt(128));
            var hybrid = LinearCaseOf(random, shape, 1, 80, 0);
            worst = Math.Max(worst, LinearCaseWithin(hybrid, device, "delta/per-head, 16 heads of 128"));
            runs += 2;
            lock (dispatched)
            {
                Check(dispatched.Any(n => n.StartsWith("linear_attention_", StringComparison.Ordinal)), $"{device}: the device's linear-attention kernels ran (dispatched: {string.Join(", ", dispatched.Distinct().Take(8))})");
                dispatched.Clear();
            }

            CausalConvAgainstReference(device);
            lock (dispatched)
            {
                Check(dispatched.Any(n => n.StartsWith("causal_conv_", StringComparison.Ordinal)), $"{device}: the device's causal convolution kernels ran");
            }

            Console.WriteLine($"    {device}: {runs} fused runs within their float32 bounds (the largest error {worst:P1} of its bound)");
            LinearAttentionSpeed(device, shape);
        }
        finally
        {
            backend.DispatchedKernel = null;
        }
    }

    // A case of the given shape with random operands (decays in (-1.5, 0], β in [0, 1], a state in ±0.5).
    private static LinearCase LinearCaseOf(Random random, LinearAttentionShape shape, int sequences, int tokens, int chunk)
    {
        float[] Values(int count, float lo, float hi) => [.. Enumerable.Range(0, count).Select(_ => lo + (hi - lo) * random.NextSingle())];
        int dk = shape.KeyDim, dv = shape.ValueDim, heads = shape.Heads;
        var gate = shape.Gate switch
        {
            "per-head" => Values(sequences * tokens * heads, -1.5f, 0f),
            "per-key-channel" => Values(sequences * tokens * heads * dk, -1.5f, 0f),
            _ => null,
        };
        return new LinearCase(shape, sequences, tokens, Values(sequences * tokens * shape.KeyHeads * dk, -1, 1), Values(sequences * tokens * shape.KeyHeads * dk, -1, 1),
            Values(sequences * tokens * shape.ValueHeads * dv, -1, 1), gate, Values(sequences * tokens * heads, 0f, 1f), Values(sequences * heads * dk * dv, -0.5f, 0.5f), null, chunk);
    }

    // A case on the device's fused kernels, the prompt at once and then a prompt and its tokens one by one, against the
    // float64 reference within the float32 bound (LinearAttentionTests.cs): the largest error's share of its bound.
    private static double LinearCaseWithin(LinearCase c, Device device, string what)
    {
        var (yRef, stateRef, bound) = LinearReference(c, LinearAttentionRules.Of(c.Shape.Rule), LinearAttentionGates.Of(c.Shape.Gate), c.Chunk > 0 ? c.Chunk : 128);
        double worst = 0;
        foreach (var (way, split) in new (string, int)[] { ("the prompt at once", 0), ("a prompt then token by token", Math.Max(1, c.Tokens / 2)) })
        {
            var (y, state) = LinearOnDevice(c, device, split, null);
            int bad = 0;
            for (int i = 0; i < y.Length; i++)
            {
                double error = Math.Abs(y[i] - yRef[i]);
                worst = bound[i] > 0 && double.IsFinite(bound[i]) ? Math.Max(worst, error / bound[i]) : worst;   // (no bound before a start: those outputs are zeros)
                if (!(error <= bound[i]) && bad++ == 0)
                {
                    Check(false, $"{what}, {way}: {Describe(c)}: output {i} is {y[i]}, the reference {yRef[i]:R} (error {error:G3}, bound {bound[i]:G3})");
                }
            }

            for (int i = 0; i < state.Length; i++)
            {
                double stateBound = BoundOf(c.Shape.KeyDim + c.Shape.ValueDim + (c.Chunk > 0 ? c.Chunk : 128) + c.Tokens, Math.Abs(stateRef[i]) + 4);
                if (!(Math.Abs(state[i] - stateRef[i]) <= stateBound) && bad++ == 0)
                {
                    Check(false, $"{what}, {way}: {Describe(c)}: state {i} is {state[i]}, the reference {stateRef[i]:R} (bound {stateBound:G3})");
                }
            }
        }

        return worst;
    }

    // The fused kernels' time against the composed path's at the shape: a prompt of 256 tokens, and 32 tokens one by one.
    private static void LinearAttentionSpeed(Device device, LinearAttentionShape shape)
    {
        var random = new Random(7);
        var rule = LinearAttentionRules.Of(shape.Rule);
        var gate = LinearAttentionGates.Of(shape.Gate);
        object[] composed = [new RenamedRule(rule), new RenamedGate(gate)];
        var composedShape = shape with { Rule = "composed-" + shape.Rule, Gate = "composed-" + shape.Gate };
        string Time(int tokens, int calls, LinearAttentionShape s, object[]? provided)
        {
            var c = LinearCaseOf(random, shape, 1, tokens, 0);
            using var scope = new TensorScope();
            using var state = Tensor.From(c.State, [1, shape.Heads, shape.KeyDim, shape.ValueDim], device);
            var q = Tensor.From(c.Q, [1, tokens, shape.KeyHeads, shape.KeyDim], device);
            var k = Tensor.From(c.K, [1, tokens, shape.KeyHeads, shape.KeyDim], device);
            var v = Tensor.From(c.V, [1, tokens, shape.ValueHeads, shape.ValueDim], device);
            var g = Tensor.From(c.Gate!, [1, tokens, shape.Heads], device);
            var beta = Tensor.From(c.Beta!, [1, tokens, shape.Heads], device);
            Tensor.LinearAttention(q, k, v, g, [beta], state, s, null, provided).Dispose();          // a warm-up (and the chunk's measurement)
            device.Backend.Synchronize();
            var watch = Stopwatch.StartNew();
            for (int i = 0; i < calls; i++)
            {
                Tensor.LinearAttention(q, k, v, g, [beta], state, s, null, provided).Dispose();
            }

            device.Backend.Synchronize();
            return $"{watch.Elapsed.TotalMilliseconds / calls:F3} ms";
        }

        Console.WriteLine($"    {device}: {shape.Heads} heads of {shape.KeyDim}x{shape.ValueDim}, {shape.Rule}/{shape.Gate}: a prompt of 256 tokens fused {Time(256, 8, shape, null)}, composed {Time(256, 1, composedShape, composed)}; "
            + $"a token fused {Time(1, 64, shape, null)}, composed {Time(1, 16, composedShape, composed)}");
    }
}
