// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;

// HIP's kernels of recurrent layers over a per-sequence state (GcnKernels.Linear.cs) run by the GCN interpreter on the
// CPU: linear_attention_f32 over the same random configurations the CPU's fused kernels meet (LinearAttentionTests),
// against the same float64 reference and bound, and causal_conv_f32 against its reference, for each family's ISA.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] GcnLinearGroup =
    [
        ("gcn kernels: linear attention: linear_attention_f32 and causal_conv_f32 assemble for gfx90c, gfx906, gfx1030, gfx1100 and gfx1201 with their block of 256 declared, their printed text reading back to its bytes, with their profile cost; GcnKernels.All lists each once", GcnLinearAssembled),
        ("gcn kernels: linear attention: linear_attention_f32 (rule additive and delta, gate none, per-head and per-key-channel, beta or none, L2 norm or none, heads grouped either way, fewer key heads read grouped or tiled, sequences with their own starts, a prompt at once on a full grid and then token by token on one block's stride, head dims of 128 too) against the float64 reference within float32 arithmetic's bound, the state too, on gfx906, gfx1030, gfx1100 and gfx1201", GcnLinearAttention),
        ("gcn kernels: linear attention: causal_conv_f32 (widths 1 to 5, bias or none, every activation, starts) against the float64 reference, the carry exact, at once and in pieces, on gfx906, gfx1030, gfx1100 and gfx1201", GcnCausalConv),
    ];

    private static readonly GcnIsaVersion[] LinearIsas = [GcnIsaVersion.Parse("gfx906"), GcnIsaVersion.Parse("gfx1030"), GcnIsaVersion.Parse("gfx1100"), GcnIsaVersion.Parse("gfx1201")];

    internal static void GcnLinearAssembled(Device device)
    {
        _ = device;
        var names = GcnKernels.Linear.Select(k => k.Name).ToArray();
        Check(names.SequenceEqual(["linear_attention_f32", "causal_conv_f32"]), $"the linear kernels: {string.Join(", ", names)}");
        foreach (string name in names)
        {
            Check(GcnKernels.All.Count(k => k.Name == name) == 1, $"GcnKernels.All lists {name} once");
            Check(HipBackend.Cost(name).Bytes > 0, $"{name} has its profile cost (HipBackend.LinearCost)");
            foreach (var isa in TrainingIsas)
            {
                var (code, _) = TrainingKernel(name, isa);
                Check(code is { WaveSize: 64 } && code.RequiredWorkgroupSize == (GcnKernels.RowThreads, 1, 1) && code.MaxFlatWorkgroupSize == GcnKernels.RowThreads,
                    $"{name} ({isa}): declares the block of {GcnKernels.RowThreads} (required {code.RequiredWorkgroupSize}, max flat {code.MaxFlatWorkgroupSize})");
                if (isa == TrainingIsas[0])
                {
                    Console.WriteLine($"    {name}: {code.Code.Length} bytes of code, {code.Vgprs} VGPRs, {code.Sgprs} SGPRs");
                }
            }
        }
    }

    internal static void GcnLinearAttention(Device device)
    {
        CpuOnly(device);
        var random = new Random(20261226);
        int runs = 0;
        foreach (var isa in LinearIsas)
        {
            foreach (string rule in new[] { "additive", "delta" })
            {
                foreach (string gate in new[] { "none", "per-head", "per-key-channel" })
                {
                    for (int trial = 0; trial < (isa == LinearIsas[^1] ? 3 : 2); trial++)
                    {
                        // Small dims and few tokens for the interpreter's time; on the last ISA a trial at head dims of 128 too.
                        var c = (trial < 2 ? RandomLinearCase(random, rule, gate, 1, 12, 9) : RandomLinearCase(random, rule, gate, 128, 128, 3)) with { Chunk = 1 };
                        var (yRef, stateRef, bound) = LinearReference(c, LinearAttentionRules.Of(rule), LinearAttentionGates.Of(gate), 1);
                        foreach (int split in new[] { 0, Math.Max(1, c.Tokens / 2) })
                        {
                            var (y, state) = LinearOnGcn(c, isa, split);
                            for (int i = 0; i < y.Length; i++)
                            {
                                Check(Math.Abs(y[i] - yRef[i]) <= bound[i],
                                    $"{isa} {rule}/{gate} (split {split}): {Describe(c)}: output {i} is {y[i]}, the reference {yRef[i]:R} (bound {bound[i]:G3})");
                            }

                            for (int i = 0; i < state.Length; i++)
                            {
                                double b = BoundOf(c.Shape.KeyDim + c.Shape.ValueDim + 1 + c.Tokens, Math.Abs(stateRef[i]) + 4);
                                Check(Math.Abs(state[i] - stateRef[i]) <= b, $"{isa} {rule}/{gate} (split {split}): {Describe(c)}: state {i} is {state[i]}, the reference {stateRef[i]:R}");
                            }

                            runs++;
                        }
                    }
                }
            }
        }

        Console.WriteLine($"    {runs} runs on the interpreter within their bounds");
    }

    // A case on the interpreter: the prompt at once (`split` 0), or its first `split` tokens and then token by token, the
    // state carried in its buffer between the dispatches.
    private static (float[] Y, float[] State) LinearOnGcn(LinearCase c, GcnIsaVersion isa, int split)
    {
        var s = c.Shape;
        int heads = s.Heads, n = c.Tokens;
        var state = (float[])c.State.Clone();
        var y = new float[c.Sequences * n * heads * s.ValueDim];
        int done = 0;
        while (done < n)
        {
            int count = split > 0 && done == 0 ? Math.Min(split, n) : split > 0 ? 1 : n;
            float[] Part(float[] all, int perToken) => Slice(all, c.Sequences, n, perToken, done, count);
            var q = Part(c.Q, s.KeyHeads * s.KeyDim);
            var k = Part(c.K, s.KeyHeads * s.KeyDim);
            var v = Part(c.V, s.ValueHeads * s.ValueDim);
            var g = c.Gate is null ? [0f] : Part(c.Gate, heads * (c.Shape.Gate == "per-key-channel" ? s.KeyDim : 1));
            var beta = c.Beta is null ? [0f] : Part(c.Beta, heads);
            var starts = c.Starts is null ? [0f] : c.Starts.Select(st => BitConverter.Int32BitsToSingle(Math.Clamp(st - done, 0, count))).ToArray();
            int flags = (s.Rule == "delta" ? 1 : 0) | (s.Gate == "per-head" ? 2 : s.Gate == "per-key-channel" ? 4 : 0) | (c.Beta is null ? 0 : 8)
                | (s.QueryKeyNorm == LinearQueryKeyNorm.L2 ? 16 : 0) | (c.Starts is null ? 0 : 32) | (s.KeySharing == LinearHeadSharing.Tiled ? 64 : 0);
            int items = c.Sequences * heads * s.ValueDim;
            int blocks = split > 0 ? 1 : Math.Max(1, (items + GcnKernels.RowThreads - 1) / GcnKernels.RowThreads);
            var outputs = RowsOnGcn([q, k, v, g, beta, state, new float[c.Sequences * count * heads * s.ValueDim], starts], (memory, a) =>
                TrainingDispatch("linear_attention_f32", isa, memory, (blocks, 1), 1,
                    a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], (uint)count, (uint)heads, (uint)s.KeyHeads, (uint)s.ValueHeads, (uint)s.KeyDim, (uint)s.ValueDim,
                    (uint)flags, BitConverter.SingleToUInt32Bits(s.NormEps), BitConverter.SingleToUInt32Bits(s.Scale), (uint)items));
            state = outputs[5];
            Place(outputs[6], y, c.Sequences, n, heads * s.ValueDim, done, count);
            done += count;
        }

        return (y, state);
    }

    internal static void GcnCausalConv(Device device)
    {
        CpuOnly(device);
        var random = new Random(31);
        int runs = 0;
        foreach (var isa in LinearIsas)
        {
            foreach (var activation in Enum.GetValues<ConvActivation>())
            {
                int width = random.Next(1, 6), channels = random.Next(1, 23), sequences = random.Next(1, 4), tokens = random.Next(1, 20);
                float[] Values(int count) => [.. Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1)];
                var x = Values(sequences * tokens * channels);
                var w = Values(channels * width);
                var bias = random.Next(2) == 0 ? null : Values(channels);
                var carry = Values(sequences * Math.Max(1, width - 1) * channels);
                int[]? starts = random.Next(3) == 0 ? [.. Enumerable.Range(0, sequences).Select(_ => random.Next(0, tokens))] : null;
                var (yRef, carryRef) = ConvReference(x, w, bias, carry, sequences, tokens, channels, width, activation, starts);
                foreach (int split in new[] { 0, Math.Max(1, tokens / 2) })
                {
                    var carried = (float[])carry.Clone();
                    var y = new float[x.Length];
                    int done = 0;
                    while (done < tokens)
                    {
                        int count = split == 0 ? tokens : done == 0 ? split : Math.Min(split, tokens - done);
                        var part = Slice(x, sequences, tokens, channels, done, count);
                        var startValues = starts is null ? [0f] : starts.Select(st => BitConverter.Int32BitsToSingle(Math.Clamp(st - done, 0, count))).ToArray();
                        int flags = (bias is null ? 0 : 1) | (starts is null ? 0 : 2), items = sequences * channels;
                        int blocks = split > 0 ? 1 : Math.Max(1, (items + GcnKernels.RowThreads - 1) / GcnKernels.RowThreads);
                        var outputs = RowsOnGcn([part, w, bias ?? [0f], carried, new float[sequences * count * channels], startValues], (memory, a) =>
                            TrainingDispatch("causal_conv_f32", isa, memory, (blocks, 1), 1,
                                a[0], a[1], a[2], a[3], a[4], a[5], (uint)count, (uint)channels, (uint)width, (uint)flags, (uint)(int)activation, (uint)items));
                        carried = outputs[3];
                        Place(outputs[4], y, sequences, tokens, channels, done, count);
                        done += count;
                    }

                    for (int i = 0; i < y.Length; i++)
                    {
                        double b = BoundOf(width + 8, Math.Abs(yRef[i]) + width + 1);
                        Check(Math.Abs(y[i] - yRef[i]) <= b, $"{isa} causal conv ({activation}, width {width}, {channels} channels, pieces of {split}): output {i} is {y[i]}, the reference {yRef[i]:R}");
                    }

                    if (width > 1)
                    {
                        for (int i = 0; i < carried.Length; i++)
                        {
                            Check(carried[i] == (float)carryRef[i], $"{isa} causal conv (width {width}, pieces of {split}): carry {i} is {carried[i]}, the reference {carryRef[i]}");
                        }
                    }

                    runs++;
                }
            }
        }

        Console.WriteLine($"    {runs} runs on the interpreter within their bounds, the carries exact");
    }
}
