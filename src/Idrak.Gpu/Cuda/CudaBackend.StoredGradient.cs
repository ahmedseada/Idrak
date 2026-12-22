// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// The input's gradient through a weight kept as stored (Backend.StoredGradient) on CUDA: dx [m, k] += dy [m, n] · W, W read
// through its plan by the gradient kernel (PtxKernels.DescribedGradient), its module loaded the first time a gradient asks.
// A type the kernel does not read (no plan, a pattern block not a power of two from 16 to 512 values) or a module that does
// not load goes to the host's.
internal sealed partial class CudaBackend
{
    public override void StoredGradientKernel(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (!DescribedGradient(dy, weight, dx, m, n, k))
        {
            base.StoredGradientKernel(dy, weight, dx, m, n, k);
        }
    }

    /// <summary>Whether the gradient kernel takes W at m × n × k (<see cref="GradientLaunch"/>): a type its plan reads, whole pattern blocks a row, within the grid.</summary>
    public override bool StoredGradientTakes(Storage weight, int m, int n, int k) => GradientLaunch(weight, m, n, k) is not null;

    // dx += dy · W on this device: false where it does not read the type or the shapes do not fit.
    private bool DescribedGradient(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (GradientLaunch(weight, m, n, k) is not var (gradient, plan, rowBytes, groupsY))
        {
            return false;
        }

        t_sharedBytes = (uint)PtxKernels.GradientShared(plan);
        Launch(gradient, (uint)(k / plan.PatternValues), groupsY, PtxKernels.GradientThreads, 1, P(weight), P(dy), P(dx), U(m), U(n), U(k), U(rowBytes));
        return true;
    }

    // The gradient kernel, its plan, W's row bytes and the grid's rows for W at m × n × k: null where this device does not
    // read the type or the shapes do not fit.
    private (CudaFunction Gradient, DescribedPlan Plan, int RowBytes, uint GroupsY)? GradientLaunch(Storage weight, int m, int n, int k)
    {
        var description = weight.Description;
        if (m <= 0 || n <= 0 || k <= 0 || DescribedOf(description) is not { } plan || !PtxKernels.GradientReads(plan) || k % plan.PatternValues != 0
            || (long)m * k > int.MaxValue || (long)m * n > int.MaxValue || !DescribedRow(plan, description!, k, out int rowBytes, out int align)
            || Described(plan, align, k % 2 == 0) is not { } functions || GradientOf(plan, align, k % 2 == 0, functions) is not { } gradient)
        {
            return null;
        }

        int rows = PtxKernels.GradientDyRows(plan);
        long groupsY = (m + rows - 1) / rows;
        return groupsY > 65535 ? null : (gradient, plan, rowBytes, (uint)groupsY);
    }

    // The gradient module of a plan's kernels for rows of `align` (DescribedFunctions.Gradient), loaded once; null where it
    // does not read the plan or does not load (KernelPaths says why).
    private CudaFunction? GradientOf(DescribedPlan plan, int align, bool pairs, DescribedFunctions functions)
    {
        if (functions.GradientTried)
        {
            return functions.Gradient;
        }

        lock (_typedLock)
        {
            if (functions.GradientTried)
            {
                return functions.Gradient;
            }

            string name = PtxKernels.DescribedGradientName(plan, align, pairs);
            CudaFunction? loaded = null;
            var ((kernels, _), text) = Ptx(header => PtxKernels.DescribedGradientModule(header, plan, align, pairs, _limits.SharedPerBlockOptin), made => made.Source);
            if (kernels.Length == 1)
            {
                string? reason;
                if (BelowTarget(text.Target) is { } below)
                {
                    reason = below;
                }
                else if (LoadModuleText(name, text, out reason) is { } module)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        loaded = module.Function(kernels[0].Name, kernels[0].Parameters, kernels[0].SharedBytes, Carveout(plan));
                    }
                    catch (CudaException e)
                    {
                        reason = $"{name}: {e.Message}";
                    }
                }

                if (loaded is null)
                {
                    KeepFailure($"{name}: its text did not load: {reason}");
                }
            }

            functions.Gradient = loaded;
            functions.GradientTried = true;
            return loaded;
        }
    }
}
