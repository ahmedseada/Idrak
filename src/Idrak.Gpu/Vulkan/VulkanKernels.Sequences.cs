// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.


namespace Idrak.Gpu.Vulkan;

// The operations over a state carried along a sequence (Backend.Sequences.cs) as kernels, in the CPU's order and
// arithmetic (CpuBackend.Sequences.cs): one fused multiply-add chain a sum, in order from zero. A head's memory changes
// column by column under the gated delta rule, so an invocation takes one column of one head through every step of the run,
// in one dispatch and with no barrier.
internal static partial class VulkanKernels
{
    /// <summary>
    /// The largest key size whose memory column an invocation keeps in its own memory through a run; the column of a larger
    /// one stays in the buffer, read and written each step.
    /// </summary>
    public const int DeltaKeysHeld = 192;

    // Values of a column loaded before the first is used, so they are in flight together (rule 80).
    private const int DeltaLoads = 8;

    /// <summary>
    /// The gated delta rule for keys of <paramref name="keyDim"/> values (0: any size, given as the last push constant): the
    /// column held by the invocation when <paramref name="held"/>.
    /// </summary>
    public static SpirvKernel GatedDelta(int width, int keyDim, bool held)
    {
        var k = new KernelBuilder(held ? $"gated_delta_{keyDim}" : "gated_delta", width);
        var (queries, keys, values) = (k.Buffer("queries"), k.Buffer("keys"), k.Buffer("values"));
        var (decay, rate, state, output) = (k.Buffer("decay"), k.Buffer("rate"), k.Buffer("state", reread: !held), k.Buffer("output"));
        var (n, steps, keyHeads, heads, valueDim, keyRun) = (k.PushInt("n"), k.PushInt("steps"), k.PushInt("keyHeads"), k.PushInt("heads"), k.PushInt("valueDim"), k.PushInt("keyRun"));
        var size = held ? k.Int(keyDim) : k.PushInt("keyDim");
        Grid(k, n, i =>
        {
            var u = i / valueDim;
            var column = i % valueDim;
            var b = u / heads;
            var h = u % heads;
            var keyHead = h / keyRun % keyHeads;
            var first = u * size * valueDim + column;
            var memory = held ? Enumerable.Range(0, keyDim).Select(_ => k.Local(ScalarKind.Float)).ToArray() : [];
            if (held)
            {
                InFlight(keyDim, j => [state[first + j * valueDim]], (j, loaded) => memory[j].V = loaded[0]);
            }

            k.For(k.Int(0), steps, t =>
            {
                var step = b * steps + t;
                var vector = (step * keyHeads + keyHead) * size;
                var at = step * heads + h;
                var read = k.Local(0f);
                var sum = k.Local(0f);
                var correction = k.Local(0f);
                var a = k.Local(decay[at]);

                void Correct() => correction.V = rate[at] * k.Fma(-a.V, read.V, values[at * valueDim + column]);

                if (held)
                {
                    InFlight(keyDim, j => [keys[vector + j]], (j, loaded) => read.V = k.Fma(loaded[0], memory[j].V, read.V));
                    Correct();
                    InFlight(keyDim, j => [keys[vector + j], queries[vector + j]], (j, loaded) =>
                    {
                        memory[j].V = k.Fma(loaded[0], correction.V, a.V * memory[j].V);
                        sum.V = k.Fma(loaded[1], memory[j].V, sum.V);
                    });
                }
                else
                {
                    k.For(k.Int(0), size, j => read.V = k.Fma(keys[vector + j], state[first + j * valueDim], read.V));
                    Correct();
                    k.For(k.Int(0), size, j =>
                    {
                        var place = first + j * valueDim;
                        var next = k.Local(k.Fma(keys[vector + j], correction.V, a.V * state[place]));
                        state[place] = next.V;
                        sum.V = k.Fma(queries[vector + j], next.V, sum.V);
                    });
                }

                output[at * valueDim + column] = sum.V;
            });

            if (held)
            {
                for (int j = 0; j < keyDim; j++)
                {
                    state[first + j * valueDim] = memory[j].V;
                }
            }
        });
        return k.Build();

        // The values `load` reads for each of [0, count), DeltaLoads at a time, before `use` takes them in order.
        static void InFlight(int count, Func<int, Val[]> load, Action<int, Val[]> use)
        {
            for (int from = 0; from < count; from += DeltaLoads)
            {
                int to = Math.Min(from + DeltaLoads, count);
                var loaded = new Val[to - from][];
                for (int j = from; j < to; j++)
                {
                    loaded[j - from] = load(j);
                }

                for (int j = from; j < to; j++)
                {
                    use(j, loaded[j - from]);
                }
            }
        }
    }

    private static IEnumerable<(string Name, Func<SpirvKernel> Build)> SequenceKernels()
    {
        yield return ("gated_delta", () => GatedDelta(Block, 0, held: false));
        // The built form of one key size, so the kernel list covers it (the device builds one for each size it meets).
        yield return ("gated_delta_128", () => GatedDelta(Block, 128, held: true));

        // One invocation per output value, the taps from the oldest position on; a position before the input's first is the
        // history's.
        yield return ("causal_depthwise", () =>
        {
            var k = new KernelBuilder("causal_depthwise", Block);
            var (input, history, taps, output) = (k.Buffer("input"), k.Buffer("history"), k.Buffer("taps"), k.Buffer("output"));
            var (n, steps, channels, kernel, dilation, silu) = (k.PushInt("n"), k.PushInt("steps"), k.PushInt("channels"), k.PushInt("kernel"), k.PushInt("dilation"), k.PushInt("silu"));
            Grid(k, n, i =>
            {
                var row = i / channels;
                var c = i % channels;
                var b = row / steps;
                var t = row % steps;
                var before = (kernel - 1) * dilation;
                var sum = k.Local(0f);
                k.For(k.Int(0), kernel, j =>
                {
                    var at = t - (kernel - 1 - j) * dilation;
                    var x = k.Local(0f);
                    k.If(at < 0, () => x.V = history[((b + 1) * before + at) * channels + c], () => x.V = input[(b * steps + at) * channels + c]);
                    sum.V = k.Fma(taps[j * channels + c], x.V, sum.V);
                });
                k.If(silu.Ne(0), () => sum.V = sum.V * Sigmoid(k, sum.V));
                output[i] = sum.V;
            });
            return k.Build();
        });

        // The element-wise kernels' sigmoid, log and exp in one invocation, every operation between them rounded on its own (the
        // builder's), so the bits are those kernels' one after another.
        yield return ("softplus_decay", () =>
        {
            var k = new KernelBuilder("softplus_decay", Block);
            var (input, shift, logRate, output) = (k.Buffer("input"), k.Buffer("shift"), k.Buffer("logRate"), k.Buffer("output"));
            var (n, columns) = (k.PushInt("n"), k.PushInt("columns"));
            Grid(k, n, i =>
            {
                var c = i % columns;
                var x = input[i] + shift[c];
                var softplus = k.Max(x, k.Float(0f)) - k.Log(Sigmoid(k, k.Abs(x)));
                output[i] = k.Exp(softplus * -k.Exp(logRate[c]));
            });
            return k.Build();
        });

        // The history's positions, oldest first, each from the position `steps` later (its own while there is one, then the
        // input's), so an invocation reads a position before it writes it.
        yield return ("causal_history", () =>
        {
            var k = new KernelBuilder("causal_history", Block);
            var (input, history) = (k.Buffer("input"), k.Buffer("history", reread: true));
            var (n, steps, channels, before) = (k.PushInt("n"), k.PushInt("steps"), k.PushInt("channels"), k.PushInt("before"));
            Grid(k, n, i =>
            {
                var b = i / channels;
                var c = i % channels;
                k.For(k.Int(0), before, p =>
                {
                    var from = p + steps;
                    var x = k.Local(0f);
                    k.If(from < before, () => x.V = history[(b * before + from) * channels + c], () => x.V = input[(b * steps + from - before) * channels + c]);
                    history[(b * before + p) * channels + c] = x.V;
                });
            });
            return k.Build();
        });
    }
}
