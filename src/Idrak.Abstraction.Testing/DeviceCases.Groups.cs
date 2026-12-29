// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Testing;

// The cases of layers whose rows hold several groups of values side by side: each group normalized with its own gain, the
// groups' gated sum, a row added to every group by its gate, and the scaled SiLU, against plain loops in double.
public static partial class DeviceCases
{
    private static void GroupsSideBySide(DeviceCaseContext c)
    {
        foreach (var (outer, groups, inner) in new[] { (1, 4, c.Size(1, 700)), (c.Size(1, 5), c.Size(1, 9), c.Size(1, 60)), (c.Size(2, 40), c.Size(2, 5), c.Size(1, 300)) })
        {
            GroupsNormalized(c, outer, groups, inner);
            GroupsGated(c, outer, groups, inner);
        }
    }

    private static void GroupsNormalized(DeviceCaseContext c, int outer, int groups, int cols)
    {
        const float Epsilon = 1e-6f;
        int rows = outer * groups;
        float[] x = c.Values(rows * cols, 3f), gain = c.Values(groups * cols);
        foreach (float offset in new[] { 0f, 1f })
        {
            var expected = new float[x.Length];
            for (int r = 0; r < rows; r++)
            {
                double squares = 0;
                for (int j = 0; j < cols; j++)
                {
                    squares += (double)x[r * cols + j] * x[r * cols + j];
                }

                double scale = 1 / Math.Sqrt(squares / cols + Epsilon);
                for (int j = 0; j < cols; j++)
                {
                    expected[r * cols + j] = (float)(x[r * cols + j] * scale * (gain[r % groups * cols + j] + offset));
                }
            }

            string what = $"{outer} rows of {groups} groups of {cols}, gains + {offset}, normalized";
            Storage y = Random(c, x.Length), inPlace = c.Storage(x);
            c.Backend.RmsNormGroups(c.Storage(x), c.Storage(gain), y, rows, groups, cols, Epsilon, offset);
            c.ExpectClose(expected, Read(y), 1e-5f, what);
            c.Backend.RmsNormGroups(inPlace, c.Storage(gain), inPlace, rows, groups, cols, Epsilon, offset);
            c.ExpectClose(expected, Read(inPlace), 1e-5f, $"{what} in place");
        }
    }

    private static void GroupsGated(DeviceCaseContext c, int outer, int groups, int inner)
    {
        int n = outer * groups * inner;
        float scale = 1f / groups;
        const float Gain = 2f;
        float[] x = c.Values(n), gates = c.Values(n, 6f), shares = c.Values(outer * groups, 6f), added = c.Values(outer * inner);
        float[] sums = new float[outer * inner], grown = new float[n], scaled = new float[n];
        for (int i = 0; i < n; i++)
        {
            int o = i / (groups * inner), value = i % inner;
            double v = gates[i] * scale;
            scaled[i] = (float)(v * SigmoidOf(v));
            grown[i] = (float)(x[i] + added[o * inner + value] * Gain * SigmoidOf(shares[i / inner] * scale));
        }

        for (int i = 0; i < sums.Length; i++)
        {
            double sum = 0;
            for (int g = 0; g < groups; g++)
            {
                int at = (i / inner * groups + g) * inner + i % inner;
                sum += SigmoidOf(gates[at]) * x[at];
            }

            sums[i] = (float)(sum * scale);
        }

        string what = $"{outer} rows of {groups} groups of {inner}";
        Storage y = Random(c, n), total = Random(c, sums.Length), inPlace = c.Storage(x);
        c.Backend.SiluScaled(c.Storage(gates), y, n, scale);
        c.ExpectClose(scaled, Read(y), 1e-5f, $"{what}: the scaled SiLU");
        c.Backend.GatedGroupSum(c.Storage(x), c.Storage(gates), total, outer, groups, inner, scale);
        c.ExpectClose(sums, Read(total), 1e-5f, $"{what}: the gated sum");
        c.Backend.AddGatedGroups(c.Storage(x), c.Storage(added), c.Storage(shares), y, outer, groups, inner, scale, Gain);
        c.ExpectClose(grown, Read(y), 1e-5f, $"{what}: a row added to each by its gate");
        c.Backend.AddGatedGroups(inPlace, c.Storage(added), c.Storage(shares), inPlace, outer, groups, inner, scale, Gain);
        c.ExpectClose(grown, Read(inPlace), 1e-5f, $"{what}: a row added to each by its gate, in place");
    }
}
