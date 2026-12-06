// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// Operands kept as their checkpoint stores them (a bfloat16 or float16 checkpoint's biases, layer norms' gains and shifts,
// groups' scales and shifts, convolutions' filters): the float32 operands' kernels read float32 words, so such an operand
// would be misread there. An operand of a per-element type (DescribedPlan.ElementRead, from the description alone) runs
// the same kernels generated with its load replaced by its element read (PtxKernels.StoredOperands: made float32 in
// registers where the kernel uses it, never staged wider), a module of its type's own held by the type's plan
// (CudaTypePlan.OnDevice.Operands). Two stored operands of one operation are read by one module where their descriptions
// are one; an operation whose stored operands the device does not read so goes to the host's, its operands moved as
// stored (HostCall), never widened.
internal sealed unsafe partial class CudaBackend
{
    // The kernels of PtxKernels.StoredOperands for one type; Loaded false: none (the type not read so, or the module did
    // not load). Filters: the convolutions' (the type's zero bits read as +0: PtxKernels.StoredFilters).
    private sealed record StoredOperandFunctions(bool Loaded, IntPtr[] Functions)
    {
        public static readonly StoredOperandFunctions None = new(false, []);

        public IntPtr AddRow => Functions[0];

        public IntPtr BiasGelu => Functions[1];

        public IntPtr LayerNorm => Functions[2];

        public IntPtr GroupScale => Functions[3];

        public IntPtr GruCell => Functions[4];

        public IntPtr MatMul => Functions[5];

        public bool Filters => Functions.Length > PtxKernels.StoredVectorKernels;

        public IntPtr Depthwise => Functions[6];

        public IntPtr DepthwiseInput => Functions[7];

        // The implicit products: the forward pass's and the input gradient's, blocked or tiled.
        public IntPtr Product(int pass, bool blocked) => Functions[pass == ConvolutionShapes.Forward ? (blocked ? 8 : 9) : (blocked ? 10 : 11)];
    }

    // The stored operands' kernels of `s`'s type: null for float32's own words (the module's own kernels read them), else
    // its type's (Loaded false where the device does not read it so).
    private StoredOperandFunctions? StoredOperands(Storage s)
    {
        if (!s.Typed || s.Type.Native == NativeKind.Float32)
        {
            return null;
        }

        var kept = Kept(CudaTypePlan.Of(s.Description!));
        return kept.OperandsLoaded ? (StoredOperandFunctions)kept.Operands! : LoadStoredOperands(s.Description!, kept);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private StoredOperandFunctions LoadStoredOperands(TypeDescription description, CudaTypePlan.OnDevice kept)
    {
        lock (_typedLock)
        {
            if (kept.OperandsLoaded)
            {
                return (StoredOperandFunctions)kept.Operands!;
            }

            var functions = StoredOperandFunctions.None;
            if (DescribedPlan.ElementRead(description) is { } read)
            {
                string moduleName = PtxKernels.StoredOperandsName(description);
                string? reason = null;
                string? text = null;
                try
                {
                    text = PtxKernels.StoredOperands(read, _shapes);
                }
                catch (InvalidOperationException e)
                {
                    reason = e.Message;
                }

                if (text is not null && LoadModuleText(moduleName, text, out reason) is { } loaded)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        int count = PtxKernels.StoredFilters(read) ? PtxKernels.StoredOperandKernels.Length : PtxKernels.StoredVectorKernels;
                        var made = new IntPtr[count];
                        for (int i = 0; i < count; i++)
                        {
                            var (name, parameters) = PtxKernels.StoredOperandKernels[i];
                            made[i] = loaded.Function(name, parameters, 0, -1);
                        }

                        loaded.Publish();
                        functions = new StoredOperandFunctions(true, made);
                    }
                    catch (CudaException e)
                    {
                        reason = $"{moduleName}: {e.Message}";
                    }
                }

                if (!functions.Loaded)
                {
                    KeepFailure($"{moduleName}: the stored operands' kernels did not load: {reason}");
                }
            }

            kept.KeepOperands(functions);
            return functions;
        }
    }

    // The kernels of an operation's two stored operands (either may be null or float32's own): their type's, where every
    // stored one is of one description and its kernels loaded; Loaded false otherwise (the host's then); null where
    // neither is stored.
    private StoredOperandFunctions? StoredPair(Storage? first, Storage? second)
    {
        var a = first is null ? null : StoredOperands(first);
        var b = second is null ? null : StoredOperands(second);
        if (a is null || b is null)
        {
            return a ?? b;
        }

        return Equals(first!.Description, second!.Description) ? a : StoredOperandFunctions.None;
    }

    // The flags of a pair's stored operands: the first's and the second's bits (PtxKernels.StoredFirst, StoredSecond).
    private static int StoredFlags(Storage? first, Storage? second) =>
        (first is not null && first.Typed && first.Type.Native != NativeKind.Float32 ? PtxKernels.StoredFirst : 0)
        | (second is not null && second.Typed && second.Type.Native != NativeKind.Float32 ? PtxKernels.StoredSecond : 0);

    // c = a · B (or a · Bᵀ) over a B kept as stored (a recurrent layer's weights): its type's kernel, a thread an output,
    // else the host's (whose product reads it in registers). False where B is float32's own words.
    private bool StoredProduct(Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        if (StoredOperands(b) is not { } stored)
        {
            return false;
        }

        long outputs = (long)batch * m * n;
        if (!stored.Loaded || transA || beta != 0f || outputs > int.MaxValue || (long)batch * k * Math.Max(m, n) > int.MaxValue)
        {
            using var h = new HostCall(this, nameof(BatchedMatMul));
            Idrak.Abstraction.Devices.Cpu.CpuBackend.Instance.BatchedMatMul(h[a], h[b], h[c], batch, m, n, k, transA, transB, beta);
            return true;
        }

        Launch1D(stored.MatMul, (int)outputs, P(a), P(b), P(c), U(m), U(n), U(k), U(transB ? 1 : 0), U((int)outputs));
        return true;
    }

    // y = x + v a row (or gelu of it) over a bias kept as stored: its type's kernel, else the host's. False where v is
    // float32's own words (the module's kernel runs).
    private bool StoredRowVector(Storage x, Storage v, Storage y, int rows, int cols, bool gelu)
    {
        if (StoredOperands(v) is not { } stored)
        {
            return false;
        }

        if (!stored.Loaded)
        {
            if (gelu)
            {
                base.BiasGeluKernel(x, v, y, rows * cols, cols);
            }
            else
            {
                base.AddRowVectorKernel(x, v, y, rows, cols);
            }

            return true;
        }

        int n = rows * cols;
        Launch1D(gelu ? stored.BiasGelu : stored.AddRow, n, P(x), P(v), P(y), U(cols), U(n));
        return true;
    }
}
