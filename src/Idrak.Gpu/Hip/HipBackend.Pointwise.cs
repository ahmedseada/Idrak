// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Hip;

// HIP's element-wise operations on its own GCN kernels (GcnKernels.Pointwise.cs), where CUDA overrides them and with
// CUDA's arguments: the activations (UnaryOp), add, sub, mul, max and min (BinaryOp), affine, axpy, multiply-add and the
// row-vector add; and (G5a) powers, clamps, leaky ReLU, selection, inverse square roots, GELU after a bias, the gated
// activations (a kernel a kind) and the scalar adds (AddBroadcastScalar, AxpyAt). Each kernel walks its elements grid-stride, so the grid is sized to fill the device rather than to the
// work (rule 81): blocks of the kernel's declared 256, about one per 1,024 elements, at most PointwiseBlocksPerUnit
// blocks a compute unit the device reports (IDRAK_HIP_POINTWISE_BLOCKS), within its grid and the kernels' 2^29
// work-items. A count of 2^30 or more (the kernels' 32-bit byte offsets), an operation without a kernel and unavailable
// kernels take the host fallback. Fills stay the runtime's own memset (FillKernel); fill_f32 is the gate kernel.
// Each launch is labelled for --profile with its kernel, its count and its floating-point operations (Cost).
internal sealed unsafe partial class HipBackend
{
    /// <summary>The setting for the blocks an element-wise launch may take per compute unit (a positive number; default 8).</summary>
    internal const string PointwiseBlocksVariable = "IDRAK_HIP_POINTWISE_BLOCKS";

    // Elements a block's grid-stride walk is sized for: each lane moves four floats a chunk, four waves a block.
    private const int PointwiseElementsPerBlock = 1024;

    /// <summary>
    /// Blocks per compute unit an element-wise launch may take (IDRAK_HIP_POINTWISE_BLOCKS, <paramref name="setting"/>):
    /// by default 8 blocks of four waves, 32 waves a compute unit, enough to hide memory latency; the grid-stride loop
    /// takes the rest.
    /// </summary>
    internal static int PointwiseBlocksPerUnit(string? setting) =>
        int.TryParse(setting, NumberStyles.None, CultureInfo.InvariantCulture, out int blocks) && blocks > 0 ? blocks : 8;

    private static readonly int BlocksPerUnit = PointwiseBlocksPerUnit(Environment.GetEnvironmentVariable(PointwiseBlocksVariable));

    /// <summary>The blocks an element-wise launch over <paramref name="n"/> elements takes on this device.</summary>
    internal uint PointwiseBlocks(long n)
    {
        long filling = (long)Math.Max(1, DeviceLimits.ComputeUnits) * BlocksPerUnit;
        long most = Math.Min(Math.Min(DeviceLimits.MaxGridDimX, GcnKernels.PointwiseMostWorkItems / GcnKernels.PointwiseBlock), filling);
        return (uint)Math.Clamp((n + PointwiseElementsPerBlock - 1) / PointwiseElementsPerBlock, 1, Math.Max(1, most));
    }

    // The element-wise kernel `name` for n elements, or null: the kernels unavailable, or n past what the kernels take.
    private GcnFunction? PointwiseKernel(GcnKernelRef? kernel, long n) => kernel is not null && n < GcnKernels.PointwiseMostElements ? Gcn(kernel) : null;

    // Launches an element-wise kernel over n > 0 elements, labelled for the profile.
    private void LaunchPointwise(GcnFunction function, int n, params ReadOnlySpan<ulong> values)
    {
        if (n <= 0)
        {
            return;
        }

        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {n}"), Cost(function.Name).Flops * n);
        }

        LaunchKernel(function, PointwiseBlocks(n), 1, values);
    }

    /// <summary>The kernel of a unary operation, or null for one without (CUDA's set).</summary>
    internal static string? UnaryKernelName(UnaryOp op) => UnaryKernel(op)?.Name;

    // The unary operation's kernel, or null where none here computes it.
    private static GcnKernelRef? UnaryKernel(UnaryOp op) => op switch
    {
        UnaryOp.Sigmoid => Kernel.SigmoidF32,
        UnaryOp.Tanh => Kernel.TanhF32,
        UnaryOp.Relu => Kernel.ReluF32,
        UnaryOp.Square => Kernel.SquareF32,
        UnaryOp.Abs => Kernel.AbsF32,
        UnaryOp.Exp => Kernel.ExpF32,
        UnaryOp.Log => Kernel.LogF32,
        UnaryOp.Gelu => Kernel.GeluF32,
        UnaryOp.Sqrt => Kernel.SqrtF32,
        UnaryOp.Sin => Kernel.SinF32,
        UnaryOp.Cos => Kernel.CosF32,
        UnaryOp.Silu => Kernel.SiluF32,
        UnaryOp.Sign => Kernel.SignF32,
        UnaryOp.GeluErf => Kernel.GeluErfF32,
        _ => null,
    };

    /// <summary>The kernel of a binary operation, or null for one without.</summary>
    internal static string? BinaryKernelName(BinaryOp op) => BinaryKernel(op)?.Name;

    // The binary operation's kernel, or null where none here computes it.
    private static GcnKernelRef? BinaryKernel(BinaryOp op) => op switch
    {
        BinaryOp.Add => Kernel.AddF32,
        BinaryOp.Sub => Kernel.SubF32,
        BinaryOp.Mul => Kernel.MulF32,
        BinaryOp.Maximum => Kernel.MaxF32,
        BinaryOp.Minimum => Kernel.MinF32,
        _ => null,
    };

    public override void UnaryKernel(UnaryOp op, Storage x, Storage y, int n)
    {
        if (PointwiseKernel(UnaryKernel(op), n) is not { } f)
        {
            base.UnaryKernel(op, x, y, n);
            return;
        }

        LaunchPointwise(f, n, P(x), P(y), U(n));
    }

    public override void BinaryKernel(BinaryOp op, Storage a, Storage b, Storage c, int n)
    {
        if (PointwiseKernel(BinaryKernel(op), n) is not { } f)
        {
            base.BinaryKernel(op, a, b, c, n);
            return;
        }

        LaunchPointwise(f, n, P(a), P(b), P(c), U(n));
    }

    public override void AffineKernel(Storage x, Storage y, int n, float alpha, float beta)
    {
        if (PointwiseKernel(Kernel.AffineF32, n) is not { } f)
        {
            base.AffineKernel(x, y, n, alpha, beta);
            return;
        }

        LaunchPointwise(f, n, P(x), P(y), F(alpha), F(beta), U(n));
    }

    public override void AxpyKernel(Storage x, Storage y, int n, float alpha)
    {
        if (PointwiseKernel(Kernel.AxpyF32, n) is not { } f)
        {
            base.AxpyKernel(x, y, n, alpha);
            return;
        }

        LaunchPointwise(f, n, P(x), P(y), F(alpha), U(n));
    }

    public override void MulAddKernel(Storage a, Storage b, Storage c, int n)
    {
        if (PointwiseKernel(Kernel.MuladdF32, n) is not { } f)
        {
            base.MulAddKernel(a, b, c, n);
            return;
        }

        LaunchPointwise(f, n, P(a), P(b), P(c), U(n));
    }

    // An operand kept as stored in a type of its own (a bias, a norm's gain, a convolution's filters): the float32 kernels
    // read float32 words, so such an operation takes its type's own kernel where there is one (HipBackend.StoredOperands.cs:
    // the operand read through its type in registers), else the host's (or the composed path's host products), never widened.
    private static bool StoredOperand(Storage? s) => s is { Typed: true } && s.Type.Native != NativeKind.Float32;

    [ReadsStored(nameof(v))]
    public override void AddRowVectorKernel(Storage a, Storage v, Storage c, int rows, int cols)
    {
        long n = (long)rows * cols;
        if (cols > 0 && n < GcnKernels.PointwiseMostElements && StoredOperand(v) && StoredOperandKernel(v, GcnKernels.StoredAddRow) is ({ } typed, var tables))
        {
            LaunchPointwise(typed, (int)n, WithTables([P(a), P(v), P(c), U(cols), U((int)n)], 3, tables));
            return;
        }

        if (cols <= 0 || StoredOperand(v) || PointwiseKernel(Kernel.AddRowvecF32, n) is not { } f)
        {
            base.AddRowVectorKernel(a, v, c, rows, cols);
            return;
        }

        LaunchPointwise(f, (int)n, P(a), P(v), P(c), U(cols), U((int)n));
    }

    public override void PowKernel(Storage x, Storage y, int n, float exponent)
    {
        if (PointwiseKernel(Kernel.PowF32, n) is not { } f)
        {
            base.PowKernel(x, y, n, exponent);
            return;
        }

        LaunchPointwise(f, n, P(x), P(y), F(exponent), GcnKernels.PowFlags(exponent), U(n));
    }

    public override void ClampKernel(Storage x, Storage y, int n, float min, float max)
    {
        if (PointwiseKernel(Kernel.ClampF32, n) is not { } f)
        {
            base.ClampKernel(x, y, n, min, max);
            return;
        }

        LaunchPointwise(f, n, P(x), P(y), F(min), F(max), U(n));
    }

    public override void LeakyReluKernel(Storage x, Storage y, int n, float slope)
    {
        if (PointwiseKernel(Kernel.LeakyReluF32, n) is not { } f)
        {
            base.LeakyReluKernel(x, y, n, slope);
            return;
        }

        LaunchPointwise(f, n, P(x), P(y), F(slope), U(n));
    }

    public override void WhereKernel(Storage condition, Storage a, Storage b, Storage y, int n)
    {
        if (PointwiseKernel(Kernel.WhereF32, n) is not { } f)
        {
            base.WhereKernel(condition, a, b, y, n);
            return;
        }

        LaunchPointwise(f, n, P(condition), P(a), P(b), P(y), U(n));
    }

    public override void InvSqrtKernel(Storage x, Storage y, int n, float eps)
    {
        if (PointwiseKernel(Kernel.InvSqrtF32, n) is not { } f)
        {
            base.InvSqrtKernel(x, y, n, eps);
            return;
        }

        LaunchPointwise(f, n, P(x), P(y), F(eps), U(n));
    }

    [ReadsStored(nameof(bias))]
    public override void BiasGeluKernel(Storage x, Storage bias, Storage y, int n, int cols)
    {
        if (cols > 0 && n < GcnKernels.PointwiseMostElements && StoredOperand(bias) && StoredOperandKernel(bias, GcnKernels.StoredBiasGelu) is ({ } typed, var tables))
        {
            LaunchPointwise(typed, n, WithTables([P(x), P(bias), P(y), U(cols), U(n)], 3, tables));
            return;
        }

        if (cols <= 0 || StoredOperand(bias) || PointwiseKernel(Kernel.BiasGeluF32, n) is not { } f)
        {
            base.BiasGeluKernel(x, bias, y, n, cols);
            return;
        }

        LaunchPointwise(f, n, P(x), P(bias), P(y), U(cols), U(n));
    }

    public override void AddBroadcastScalarKernel(Storage s, Storage y, int n, float scale)
    {
        if (PointwiseKernel(Kernel.AddScalarF32, n) is not { } f)
        {
            base.AddBroadcastScalarKernel(s, y, n, scale);
            return;
        }

        LaunchPointwise(f, n, P(s), P(y), F(scale), U(n));
    }

    // y[offset] += alpha · x[0]: add_scalar_f32 over the one element (CUDA's).
    public override void AxpyAtKernel(Storage x, Storage y, int offset, float alpha)
    {
        if (offset < 0 || PointwiseKernel(Kernel.AddScalarF32, 1) is not { } f)
        {
            base.AxpyAtKernel(x, y, offset, alpha);
            return;
        }

        LaunchPointwise(f, 1, P(x), P(y) + (ulong)offset * sizeof(float), F(alpha), U(1));
    }

    public override void GatedActivationKernel(Storage gate, Storage up, Storage y, int n, int kind)
    {
        if (kind is < 0 or > 3 || PointwiseKernel(GatedKernels[kind], n) is not { } f)
        {
            base.GatedActivationKernel(gate, up, y, n, kind);
            return;
        }

        LaunchPointwise(f, n, P(gate), P(up), P(y), U(n));
    }
}
