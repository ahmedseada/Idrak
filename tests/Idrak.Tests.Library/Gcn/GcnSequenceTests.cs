// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using Idrak.Abstraction.Devices;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Hip;
using Idrak.Tests.Gcn;

// HIP's kernels for the operations over a state carried along a sequence (GcnKernels.Sequences.cs), each run by the GCN
// interpreter for gfx90c, gfx906, gfx1030 and gfx1100 and proven against the CPU: the recurrence of a gated linear attention
// (a kernel written for each key size, its columns in registers or in memory) bit for bit, in whole runs, in one step at a
// time with its state kept, and in launches of a part of the units; the causal convolution of each channel, whole runs and
// single steps, with the history it keeps. Every run is made twice, on another grid and in another wave order, the
// interpreter reporting any missing wait, race or access out of range, and once more with its loads landing as a device's.
internal abstract partial class Tests
{
    private static readonly Dictionary<(string, bool, GcnIsaVersion), (GcnKernelCode Code, GcnKernelImage Image)> deltaKernels = [];

    // The recurrence's kernel for a key size, assembled for isa, its printed text read back (once a process).
    private static (GcnKernelCode Code, GcnKernelImage Image) DeltaKernel(int keyDim, bool held, GcnIsaVersion isa)
    {
        lock (deltaKernels)
        {
            string name = GcnKernels.GatedDeltaName(keyDim);
            if (deltaKernels.TryGetValue((name, held, isa), out var known))
            {
                return known;
            }

            var source = GcnKernels.GatedDelta(keyDim, held);
            Check(source.Name == name && Encoding.UTF8.GetString(source.Text).StartsWith($".kernel {name}\n", StringComparison.Ordinal), $"{name}'s text starts with its .kernel line");
            var target = KernelTarget(isa);
            using var asm = new GcnAssembler(target, isa);
            var code = asm.AssembleKernel(source.Text);
            Check(code is { RequiredWorkgroupSize: (GcnKernels.RowThreads, 1, 1), WaveSize: GcnKernels.DeltaColumns, LdsBytes: 0 }, $"{name} ({isa}): declares its block of {GcnKernels.RowThreads}");
            string printed = asm.PrintedText;
            Check(AssembleGcn(target, isa, printed).AsSpan().SequenceEqual(code.Code.Span), $"{name} ({isa}): its printed text reads back to other bytes:\n{printed}");
            byte[] image = GcnCodeObject.Write(target, isa, 5, [code]);
            string? problem = HipBackend.PluginLayout(image, new GcnKernel(Encoding.UTF8.GetString(source.Text), name), out _);
            Check(problem is null, $"{name} ({isa}), as the backend loads it: {problem}");
            return deltaKernels[(name, held, isa)] = (code, GcnCodeObjectReader.Read(image, name));
        }
    }

    // A recurrence's sizes.
    private readonly record struct DeltaShape(int Batch, int Steps, int KeyHeads, int Heads, int KeyDim, int ValueDim, int KeyRun)
    {
        public int Units => Batch * Heads * ((ValueDim + GcnKernels.DeltaColumns - 1) / GcnKernels.DeltaColumns);

        public override string ToString() => $"{Batch} x {Steps} steps, {Heads} heads over {KeyHeads} ({KeyRun} in turn), memories of {KeyDim} x {ValueDim}";
    }

    private static float[][] DeltaInputs(Random random, DeltaShape s)
    {
        float scale = 1f / MathF.Sqrt(s.KeyDim);
        int rows = s.Batch * s.Steps, vectors = rows * s.KeyHeads * s.KeyDim, values = rows * s.Heads * s.ValueDim;
        return
        [
            TrainingRandom(random, vectors, -scale, scale), TrainingRandom(random, vectors, -scale, scale), TrainingRandom(random, values, -2, 2),
            TrainingRandom(random, rows * s.Heads, 0.2f, 1f), TrainingRandom(random, rows * s.Heads, 0.2f, 1f),
            TrainingRandom(random, s.Batch * s.Heads * s.KeyDim * s.ValueDim, -1, 1), new float[values],
        ];
    }

    // The units [first, end) of a recurrence of `steps` steps from the buffers at `a` (storages in the operation's order).
    private static void DeltaDispatch(GcnIsaVersion isa, bool held, GcnMemory memory, DeltaShape s, int steps, int first, int end, int extraBlocks, ulong seed, bool asDevice, params ulong[] a)
    {
        var (code, image) = DeltaKernel(s.KeyDim, held, isa);
        var arguments = new byte[GcnCodeObject.KernargBytes(code)];
        GcnKernels.PackArguments(code.Arguments, arguments,
            [.. a, (ulong)steps, (ulong)s.KeyHeads, (ulong)s.Heads, (ulong)s.ValueDim, (ulong)s.KeyRun, (ulong)first, (ulong)end]);
        const int Waves = GcnKernels.RowThreads / GcnKernels.DeltaColumns;
        GcnInterpreter.Run(image, memory, new GcnDispatch
        {
            Workgroups = ((end - first + Waves - 1) / Waves + extraBlocks, 1, 1), WorkgroupSize = (GcnKernels.RowThreads, 1, 1), Arguments = arguments, Seed = seed, AsDevice = asDevice,
        });
    }

    private static void DeltaCase(Random random, GcnIsaVersion isa, bool held, DeltaShape s, int pad)
    {
        string what = $"{GcnKernels.GatedDeltaName(s.KeyDim)} ({isa}, columns in {(held ? "registers" : "memory")}): {s}{(pad > 0 ? ", misaligned" : "")}";
        float[][] inputs = DeltaInputs(random, s);
        void Cpu(Backend b, Storage[] x) => b.GatedDeltaKernel(x[0], x[1], x[2], x[3], x[4], x[5], x[6], s.Batch, s.Steps, s.KeyHeads, s.Heads, s.KeyDim, s.ValueDim, s.KeyRun);
        TrainingCase(what, inputs, [5, 6], Cpu,
            (m, a, grid, seed) =>
            {
                if (grid == 1)
                {
                    DeltaDispatch(isa, held, m, s, s.Steps, 0, s.Units, 0, seed, false, a);
                    return;
                }

                int half = s.Units / 2;                                                // two launches, as past a device's grid, and idle blocks
                if (half > 0)
                {
                    DeltaDispatch(isa, held, m, s, s.Steps, 0, half, 0, seed, false, a);
                }

                DeltaDispatch(isa, held, m, s, s.Steps, half, s.Units, 2, seed + 1, false, a);
            }, (1, 2), [], what, exact: true, pad: pad);
        if (pad > 0)
        {
            return;
        }

        float[][] whole = RowsOnGcn(inputs, (m, a) => DeltaDispatch(isa, held, m, s, s.Steps, 0, s.Units, 0, 3, true, a));
        RowsSameBits(RowsOnCpu(inputs, Cpu), whole, $"{what}: its loads landing as a device's, against the CPU");
        if (s.Batch != 1 || s.Steps == 1)
        {
            return;
        }

        // A step at a time, the state kept between them: the run's bits.
        float[][] steps = RowsOnGcn(inputs, (m, a) =>
        {
            for (int t = 0; t < s.Steps; t++)
            {
                ulong vector = (ulong)(4 * t * s.KeyHeads * s.KeyDim), value = (ulong)(4 * t * s.Heads * s.ValueDim), head = (ulong)(4 * t * s.Heads);
                DeltaDispatch(isa, held, m, s, 1, 0, s.Units, 0, (ulong)(11 + t), false, a[0] + vector, a[1] + vector, a[2] + value, a[3] + head, a[4] + head, a[5], a[6] + value);
            }
        });
        RowsSameBits(whole, steps, $"{what}: one step at a time");
    }

    internal static void GcnSequenceDelta(Device device)
    {
        _ = device;
        var random = new Random(71);
        foreach (var isa in TrainingIsas)
        {
            foreach (var shape in new DeltaShape[]
                     {
                         new(1, 1, 1, 1, 1, 1, 1), new(2, 7, 2, 4, 5, 9, 2), new(2, 7, 2, 4, 5, 9, 1), new(1, 3, 1, 3, 16, 64, 3), new(2, 1, 3, 6, 17, 65, 2),
                         new(1, 4, 2, 2, 33, 70, 1), new(1, 3, 1, 2, 40, 130, 2), new(1, 2, 2, 4, 128, 128, 2), new(1, 3, 1, 1, GcnKernels.DeltaKeysHeld, 3, 1),
                     })
            {
                DeltaCase(random, isa, held: true, shape, pad: 0);
            }

            DeltaCase(random, isa, held: true, new(2, 3, 2, 4, 20, 9, 1), pad: 1);

            // In memory: walks without a loop, with one pass of it, with several, and what is left after them.
            foreach (var shape in new DeltaShape[]
                     {
                         new(2, 1, 1, 2, 1, 1, 1), new(2, 4, 2, 4, 5, 9, 1), new(1, 3, 1, 2, 24, 70, 2), new(1, 3, 2, 2, 55, 3, 1), new(1, 3, 1, 2, 56, 65, 1),
                         new(1, 3, 1, 1, 100, 5, 1), new(1, 2, 1, 2, GcnKernels.DeltaKeysHeld + 1, 66, 2), new(1, 3, 1, 1, 300, 5, 1),
                     })
            {
                DeltaCase(random, isa, held: false, shape, pad: 0);
            }

            DeltaCase(random, isa, held: false, new(2, 3, 2, 4, 60, 9, 1), pad: 1);
        }

        // Every key size up to three passes of the walks, both ways.
        for (int keyDim = 1; keyDim <= 100; keyDim++)
        {
            foreach (bool held in (bool[])[true, false])
            {
                DeltaCase(random, TrainingIsas[keyDim % TrainingIsas.Length], held, new(1, 3, 1, 2, keyDim, 3, 1), pad: 0);
            }
        }

        foreach (var isa in TrainingIsas)
        {
            foreach (int keyDim in (int[])[64, 128, GcnKernels.DeltaKeysHeld, GcnKernels.DeltaKeysHeld + 1, 4096])
            {
                bool held = keyDim <= GcnKernels.DeltaKeysHeld;
                var (code, _) = DeltaKernel(keyDim, held, isa);
                Console.WriteLine($"    {GcnKernels.GatedDeltaName(keyDim)} ({isa}, columns in {(held ? "registers" : "memory")}): {code.Code.Length} bytes of code, {code.Vgprs} VGPRs, {code.Sgprs} SGPRs");
            }
        }
    }

    internal static void GcnSequenceConvolution(Device device)
    {
        _ = device;
        var worst = new Dictionary<string, float>();
        var random = new Random(72);
        foreach (var isa in TrainingIsas)
        {
            foreach (var (batch, steps, channels, taps, dilation) in new[]
                     {
                         (2, 7, 11, 4, 1), (2, 7, 11, 3, 2), (1, 300, 17, 4, 1), (2, 3, 20, 9, 1), (1, 40, 30, 6, 2), (2, 5, 1, 1, 1), (1, 6, 9, 2, 7),
                         (1, 1, 1, 1, 1), (3, 1, 5, 1, 1), (3, 1, 350, 4, 1), (2, 1, 33, 3, 3), (1, 1, 70, 11, 1),
                     })
            {
                int n = batch * steps * channels, before = (taps - 1) * dilation, columns = batch * channels, blocks = Math.Max(1, (n + 1023) / 1024);
                foreach (bool silu in (bool[])[false, true])
                {
                    foreach (int pad in (int[])[0, 1])
                    {
                        string shape = $"({isa}), {batch} x {steps} x {channels}, {taps} taps {dilation} apart{(silu ? " through SiLU" : "")}{(pad > 0 ? ", misaligned" : "")}";
                        float[][] inputs =
                        [
                            TrainingRandom(random, n, -3, 3), TrainingRandom(random, batch * before * channels, -3, 3), TrainingRandom(random, taps * channels, -1, 1), new float[n],
                        ];
                        void Cpu(Backend b, Storage[] s) => b.CausalDepthwiseKernel(s[0], s[1], s[2], s[3], batch, steps, channels, taps, dilation, silu);
                        void Run(GcnMemory m, ulong[] a, int grid, ulong seed)
                        {
                            TrainingDispatch("causal_depthwise_f32", isa, m, (grid, 1), seed, a[0], a[1], a[2], a[3], (ulong)steps, (ulong)channels, (ulong)taps, (ulong)dilation, silu ? 1UL : 0UL, (ulong)n);
                            if (before > 0)
                            {
                                TrainingDispatch("causal_history_f32", isa, m, (grid, 1), seed, a[0], a[1], (ulong)steps, (ulong)channels, (ulong)before, (ulong)columns);
                            }
                        }

                        // Without SiLU every value is the CPU's; with it the output is within tolerance.
                        TrainingCase($"causal_depthwise_f32 {shape}", inputs, [1, 3], Cpu, Run, (1, blocks + 2), worst, silu ? "causal_depthwise_f32 (silu)" : "causal_depthwise_f32", exact: !silu, pad: pad);
                        if (steps > 1)
                        {
                            continue;
                        }

                        void Step(GcnMemory m, ulong[] a, int grid, ulong seed) =>
                            TrainingDispatch("causal_step_f32", isa, m, (grid, 1), seed, a[0], a[1], a[2], a[3], (ulong)channels, (ulong)taps, (ulong)dilation, silu ? 1UL : 0UL, (ulong)n);
                        TrainingCase($"causal_step_f32 {shape}", inputs, [1, 3], Cpu, Step, (1, blocks + 2), worst, silu ? "causal_step_f32 (silu)" : "causal_step_f32", exact: !silu, pad: pad);
                        RowsSameBits(RowsOnGcn(inputs, (m, a) => Run(m, a, 1, 5)), RowsOnGcn(inputs, (m, a) => Step(m, a, 1, 5)), $"causal_step_f32 {shape}: the two kernels it stands for");
                    }
                }
            }
        }

        TrainingReport(worst);
    }
}
