// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Testing;

// The functions made of an exponential, and powers, at values whose exponential or power is past the largest float32: their
// results are still ordinary numbers (or the infinity a power has), and one NaN here makes every score of a model NaN.
public static partial class DeviceCases
{
    // Both signs of 80 to 140 (e^x is infinite from 88.73) and a few far past: close together, so the rounding error of
    // x · log2 e, which a kernel may correct for, is above zero, below it and zero.
    private static float[] LargeInputs() =>
        [.. Enumerable.Range(0, 400).Select(i => 80f + 0.15f * i).Concat([366.9f, 1e3f, 1e5f, 1e10f]).SelectMany(v => new[] { v, -v })];

    private static void LargeValues(DeviceCaseContext c)
    {
        var b = c.Backend;
        float[] xs = LargeInputs(), other = c.Values(xs.Length), dys = c.Values(xs.Length);
        int n = xs.Length;
        Storage x = c.Storage(xs), up = c.Storage(other), dy = c.Storage(dys), y = c.Zeros(n);
        foreach (var op in new[] { UnaryOp.Exp, UnaryOp.Sigmoid, UnaryOp.Tanh, UnaryOp.Gelu, UnaryOp.GeluErf, UnaryOp.Silu })
        {
            b.Unary(op, x, y, n);
            c.ExpectClose([.. xs.Select(Reference(op)!)], Read(y), 1e-4f, $"{op} of large values");
            b.UnaryBackward(op, x, y, dy, Random(c, n), n);
        }

        // dx += dy · s · (1 + x · (1 - s)), s = sigmoid(x): dy above, 0 below.
        var dx = c.Zeros(n);
        b.UnaryBackward(UnaryOp.Silu, x, y, dy, dx, n);
        c.ExpectClose([.. xs.Zip(dys, (v, d) => (float)(d * SigmoidOf(v) * (1 + v * (1 - SigmoidOf(v)))))], Read(dx), 1e-4f, "the gradient of Silu at large values");

        foreach (int kind in new[] { 0, 1, 2, 3 })
        {
            b.GatedActivation(x, up, y, n, kind);
            b.GatedActivationBackward(x, up, dy, Random(c, n), Random(c, n), n, kind, 3);
            b.GatedActivationBackward(up, x, dy, Random(c, n), Random(c, n), n, kind, 3);
        }

        float[] silu = [.. xs.Select(v => (float)(v * SigmoidOf(v)))];
        b.SiluScaled(c.Storage([.. xs.Select(v => 4f * v)]), y, n, 0.25f);
        c.ExpectClose(silu, Read(y), 1e-4f, "the scaled SiLU of large values");
        b.CausalDepthwise(x, c.Zeros(1), c.Storage([1f]), y, 1, n, 1, 1, 1, silu: true);
        c.ExpectClose(silu, Read(y), 1e-4f, "a causal convolution of large values through SiLU");

        // A gate of its own for each value: open above, closed below.
        b.GatedGroupSum(up, x, y, n, 1, 1, 1f);
        c.ExpectClose([.. xs.Zip(other, (gate, v) => (float)(v * SigmoidOf(gate)))], Read(y), 1e-4f, "values through large gates");
        b.AddGatedGroups(up, dy, x, y, n, 1, 1, 1f, 2f);
        c.ExpectClose([.. Enumerable.Range(0, n).Select(i => (float)(other[i] + 2 * dys[i] * SigmoidOf(xs[i])))], Read(y), 1e-4f, "values added through large gates");

        // ±2 to ±42: from 5.9 on the 50th power is infinite.
        float[] bases = [.. Enumerable.Range(20, 400).Select(i => i / 10f).SelectMany(v => new[] { v, -v })];
        Storage powers = c.Zeros(bases.Length), based = c.Storage(bases);
        foreach (float exponent in new[] { 50f, 51f, -50f })
        {
            b.Pow(based, powers, bases.Length, exponent);
            c.ExpectClose([.. bases.Select(v => (float)Math.Pow(v, exponent))], Read(powers), 1e-4f, $"values to the power {exponent}");
            b.PowBackward(based, Random(c, bases.Length), Random(c, bases.Length), bases.Length, exponent);
        }
    }
}
