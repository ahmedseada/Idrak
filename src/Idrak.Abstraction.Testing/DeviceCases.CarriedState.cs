// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Testing;

// The cases of layers that carry a state along a sequence: the recurrence of a gated linear attention and the causal
// convolution of each channel, one step and runs of them, and the share of a state each step keeps, against plain loops in
// double.
public static partial class DeviceCases
{
    private static void CarriedStates(DeviceCaseContext c)
    {
        int batch = c.Size(1, 3), keyHeads = c.Size(1, 3), heads = keyHeads * c.Size(1, 3), keyDim = c.Size(1, 40), valueDim = c.Size(1, 70);
        foreach (int steps in new[] { 1, c.Size(2, 9), c.Size(10, 40) })
        {
            foreach (int keyRun in new[] { heads / keyHeads, 1 })           // each key head's heads together, then in turns
            {
                GatedDeltaRun(c, batch, steps, keyHeads, heads, keyDim, valueDim, keyRun);
            }

            foreach (bool silu in new[] { false, true })
            {
                CausalDepthwiseRun(c, batch, steps, c.Size(1, 200), c.Size(1, 5), c.Size(1, 4), silu);
            }

            SoftplusDecayRun(c, batch * steps, c.Size(1, 70));
        }
    }

    // A head at a time: r = v - a·Σ k_i S_i, S_i = a·S_i + k_i·b·r, o = Σ q_i S_i.
    private static void GatedDeltaRun(DeviceCaseContext c, int batch, int steps, int keyHeads, int heads, int keyDim, int valueDim, int keyRun)
    {
        float scale = 1f / MathF.Sqrt(keyDim);
        float[] queries = c.Values(batch * steps * keyHeads * keyDim, scale), keys = c.Values(queries.Length, scale), values = c.Values(batch * steps * heads * valueDim);
        float[] decay = [.. c.Values(batch * steps * heads).Select(v => 0.5f + 0.5f * v)], rate = [.. c.Values(decay.Length).Select(v => 0.5f + 0.5f * v)];
        float[] start = c.Values(batch * heads * keyDim * valueDim);
        Storage state = c.Storage(start), output = Random(c, values.Length);
        c.Backend.GatedDelta(c.Storage(queries), c.Storage(keys), c.Storage(values), c.Storage(decay), c.Storage(rate), state, output, batch, steps, keyHeads, heads, keyDim, valueDim,
            keyRun);
        double[] memory = [.. start.Select(v => (double)v)];
        var expected = new float[values.Length];
        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < heads; h++)
            {
                int held = (b * heads + h) * keyDim * valueDim, shared = h / keyRun % keyHeads;
                for (int t = 0; t < steps; t++)
                {
                    int at = (b * steps + t) * heads + h, vector = ((b * steps + t) * keyHeads + shared) * keyDim;
                    for (int j = 0; j < valueDim; j++)
                    {
                        double read = 0, sum = 0;
                        for (int i = 0; i < keyDim; i++)
                        {
                            read += keys[vector + i] * memory[held + i * valueDim + j];
                        }

                        double correction = rate[at] * (values[at * valueDim + j] - decay[at] * read);
                        for (int i = 0; i < keyDim; i++)
                        {
                            ref double s = ref memory[held + i * valueDim + j];
                            s = decay[at] * s + keys[vector + i] * correction;
                            sum += queries[vector + i] * s;
                        }

                        expected[at * valueDim + j] = (float)sum;
                    }
                }
            }
        }

        string what = $"gated delta: {batch} x {steps} steps, {heads} heads over {keyHeads}, {keyRun} to each in turn, memories of {keyDim} x {valueDim}";
        c.ExpectClose(expected, Read(output), 1e-4f, what);
        c.ExpectClose([.. memory.Select(v => (float)v)], Read(state), 1e-4f, $"{what}: the memories afterwards");
    }

    // exp(-e^rate · log(1 + e^(x + shift))), a few of the inputs far enough out that e^x overflows or vanishes.
    private static void SoftplusDecayRun(DeviceCaseContext c, int rows, int columns)
    {
        float[] input = c.Values(rows * columns, 6f), shift = c.Values(columns, 2f), logRate = c.Values(columns, 2f);
        for (int i = 0; i < input.Length; i += 11)
        {
            input[i] *= 20f;
        }

        var output = Random(c, input.Length);
        c.Backend.SoftplusDecay(c.Storage(input), c.Storage(shift), c.Storage(logRate), output, rows, columns);
        var expected = new float[input.Length];
        for (int i = 0; i < expected.Length; i++)
        {
            double x = (double)input[i] + shift[i % columns];
            expected[i] = (float)Math.Exp(-Math.Exp(logRate[i % columns]) * (Math.Max(x, 0) + Math.Log(1 + Math.Exp(-Math.Abs(x)))));
        }

        c.ExpectClose(expected, Read(output), 1e-5f, $"softplus decay: {rows} x {columns}");
    }

    private static void CausalDepthwiseRun(DeviceCaseContext c, int batch, int steps, int channels, int kernel, int dilation, bool silu)
    {
        int before = (kernel - 1) * dilation;
        float[] input = c.Values(batch * steps * channels), taps = c.Values(kernel * channels), past = c.Values(Math.Max(1, batch * before * channels));
        Storage history = c.Storage(past), output = Random(c, input.Length);
        c.Backend.CausalDepthwise(c.Storage(input), history, c.Storage(taps), output, batch, steps, channels, kernel, dilation, silu);

        // Position p of row b, counted from the first of the history.
        float At(int b, int p, int channel) => p < before ? past[(b * before + p) * channels + channel] : input[(b * steps + p - before) * channels + channel];
        var expected = new float[input.Length];
        for (int i = 0; i < expected.Length; i++)
        {
            int channel = i % channels, t = i / channels % steps, b = i / channels / steps;
            double sum = 0;
            for (int j = 0; j < kernel; j++)
            {
                sum += taps[j * channels + channel] * At(b, before + t - (kernel - 1 - j) * dilation, channel);
            }

            expected[i] = (float)(silu ? sum * SigmoidOf(sum) : sum);
        }

        string what = $"causal depthwise: {batch} x {steps} x {channels}, {kernel} taps {dilation} apart{(silu ? " through SiLU" : "")}";
        c.ExpectClose(expected, Read(output), 1e-5f, what);
        if (before > 0)
        {
            c.ExpectClose([.. Enumerable.Range(0, batch * before * channels).Select(i => At(i / channels / before, steps + i / channels % before, i % channels))], Read(history), 0f,
                $"{what}: the last positions kept");
        }
    }
}
