// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

// The operations of a layer whose rows hold several groups of values side by side (the streams of a decoder that passes
// more than one from layer to layer): each group normalized with a gain of its own, the groups' sum weighted by gates, and
// a row added to every group by its gate. Each is one pass over the row where the element-wise operations take several, a
// launch each on a device, and its values are theirs bit for bit: every product and sum rounded as they round it, a sum over
// the groups in order from zero. The default bodies are those operations. tools/operations/generate.py reads this file
// after Backend.Sequences.cs: its operations come after those in the slot order.
public abstract partial class Backend
{
    /// <summary>
    /// y[r, j] = x[r, j] · inv[r] · (gain[(r % groups) · cols + j] + offset) with inv[r] = 1 / sqrt(mean(x[r]²) + eps): the RMS
    /// normalization of <see cref="RmsNormAffine"/> with a gain for each of the <paramref name="groups"/> rows that belong
    /// together. y may be x.
    /// </summary>
    public virtual void RmsNormGroupsKernel(Storage x, Storage gain, Storage y, int rows, int groups, int cols, float eps, float offset)
    {
        Storage inverse = Allocate(Math.Max(rows, 1), zeroed: false);
        Storage? moved = offset == 0f ? null : Allocate(groups * cols, zeroed: false);
        try
        {
            if (moved is not null)
            {
                Affine(gain, moved, groups * cols, 1f, offset);
            }

            RmsNorm(x, y, inverse, rows, cols, eps);
            GroupScaleShift(y, moved ?? gain, null, y, rows * cols, groups * cols, 1, accumulate: false);
        }
        finally
        {
            inverse.Release();
            moved?.Release();
        }
    }

    /// <summary>y = v · sigmoid(v) with v = scale · x.</summary>
    public virtual void SiluScaledKernel(Storage x, Storage y, int n, float scale)
    {
        Affine(x, y, n, scale, 0f);
        Unary(UnaryOp.Silu, y, y, n);
    }

    /// <summary>
    /// y[o, i] = scale · Σ_g sigmoid(gates[o, g, i]) · x[o, g, i], g from 0 in order: the gated sum of the
    /// <paramref name="groups"/> groups of <paramref name="inner"/> values of each of <paramref name="outer"/> rows.
    /// </summary>
    public virtual void GatedGroupSumKernel(Storage x, Storage gates, Storage y, int outer, int groups, int inner, float scale)
    {
        int n = outer * groups * inner;
        Storage gated = Allocate(Math.Max(n, 1), zeroed: false);
        try
        {
            Unary(UnaryOp.Sigmoid, gates, gated, n);
            Binary(BinaryOp.Mul, gated, x, gated, n);
            SumAxis(gated, y, outer, groups, inner, scale, accumulate: false);
        }
        finally
        {
            gated.Release();
        }
    }

    /// <summary>
    /// y[o, g, i] = x[o, g, i] + added[o, i] · share[o, g] with share[o, g] = gain · sigmoid(scale · gates[o, g]): one row of
    /// <paramref name="inner"/> values added to each of the <paramref name="groups"/> groups by a share of its own. y may be x.
    /// </summary>
    public virtual void AddGatedGroupsKernel(Storage x, Storage added, Storage gates, Storage y, int outer, int groups, int inner, float scale, float gain)
    {
        int shares = outer * groups, n = shares * inner;
        Storage share = Allocate(Math.Max(shares, 1), zeroed: false), spread = Allocate(Math.Max(n, 1), zeroed: false);
        try
        {
            Affine(gates, share, shares, scale, 0f);
            Unary(UnaryOp.Sigmoid, share, share, shares);
            Affine(share, share, shares, gain, 0f);
            StridedCopy(added, 0, [outer, groups, inner], [inner, 0, 1], spread);
            GroupScaleShift(spread, share, null, spread, n, shares, inner, accumulate: false);
            Binary(BinaryOp.Add, x, spread, y, n);
        }
        finally
        {
            share.Release();
            spread.Release();
        }
    }
}
