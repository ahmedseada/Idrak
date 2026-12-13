// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

// x's digits written by the kernel that writes x, asked for explicitly by the step: it asks the stored products that read
// x next for the layout they take x in (StoredXLayout), asks the writer for x and its digits in that layout (a norm, the
// gated activation), hands the digits to those products (StoredMatMulOnDigits) and disposes of them after the last. The
// device keeps nothing between the calls: no layout remembered, no x matched. A device without writers answers no layout
// (its products round x themselves). tools/operations/generate.py reads this file after Backend.Experts.cs: these
// operations come after every other in the slot order.
public abstract partial class Backend
{
    /// <summary>
    /// The layout in which the stored products of x [<paramref name="m"/>, <paramref name="k"/>] by
    /// <paramref name="weights"/> (2 or 3 weights of one description read together, as <see cref="StoredMatMulMany"/>
    /// groups them, or one) take x rounded, where each one's chosen lane takes x as digits and all in one layout; null where
    /// one takes x as it is, a choice is not measured yet, or the device writes no digits for them (each product then
    /// rounds x itself). Asked before x is written; measures and runs nothing.
    /// </summary>
    /// <param name="m">Rows of x.</param>
    /// <param name="k">Columns of x, values of a weight row.</param>
    /// <param name="weights">Each weight's values and its rows (n_j).</param>
    public virtual XDigitLayout? StoredXLayout(int m, int k, ReadOnlySpan<(Storage Values, int Columns)> weights) => null;

    /// <summary>
    /// <see cref="AddRmsNormAffineKernel"/> with y also written as digits in <paramref name="layout"/> (as the products
    /// that asked for it round y themselves): the digits, or null where the device's norm does not write them for these rows
    /// (nothing is run then: the caller runs <see cref="AddRmsNormAffine"/>).
    /// </summary>
    public virtual XDigits? AddRmsNormAffineDigitsKernel(Storage a, Storage b, Storage sum, Storage gain, Storage y, int rows, int cols, float eps, float offset,
        XDigitLayout layout) => null;

    /// <summary>
    /// <see cref="GatedActivationKernel"/> with y also written as digits in <paramref name="layout"/> (as the product that
    /// asked for it rounds y itself): the digits, or null where the device's gated activation does not write them for
    /// these outputs (nothing is run then: the caller runs <see cref="GatedActivation"/>).
    /// </summary>
    public virtual XDigits? GatedActivationDigitsKernel(Storage gate, Storage up, Storage y, int n, int kind, XDigitLayout layout) => null;

    /// <summary>
    /// The stored products of x [<paramref name="m"/>, <paramref name="k"/>] by 1 to 3 weights of one description (as
    /// <see cref="StoredMatMulKernel"/> for one, <see cref="StoredMatMulManyKernel"/> for a group), each lane that takes x
    /// in the layout of <paramref name="digits"/> reading those digits instead of rounding x itself; each output exactly as
    /// its own product computes it. False where the device has no such pass for them (nothing is run then: the caller runs
    /// the products on x).
    /// </summary>
    /// <param name="x">The input [m, k] the digits round.</param>
    /// <param name="digits">x's digits, written by the kernel that wrote x in the layout <see cref="StoredXLayout"/> gave.</param>
    /// <param name="m">Rows of x.</param>
    /// <param name="k">Columns of x, values of a weight row.</param>
    /// <param name="products">Each weight's values, its output [m, n_j] and n_j.</param>
    public virtual bool StoredMatMulOnDigitsKernel(Storage x, XDigits digits, int m, int k, ReadOnlySpan<(Storage Values, Storage Output, int Columns)> products) => false;
}
