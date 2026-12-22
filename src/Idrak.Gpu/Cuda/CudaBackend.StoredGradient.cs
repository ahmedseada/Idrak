// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

// The input's gradient through a weight kept as stored (Backend.StoredGradient) on CUDA: dx [m, k] += dy [m, n] · W.
// - A type read a value at a time (bfloat16, float16, the float8s, the integers: the stored operands' element read) on a
//   shape the register-blocked tiles take (m and k of 64 and more, n of 8 and more): the product of a B kept as stored on
//   the tiles (StoredTiles, gemm128_f32 or gemm64_f32 of the type's module, its tile measured per shape) with beta 1, so
//   dx + Σ: each output's n terms in W's row order from 0, one fused multiply-add a term, then added to dx once, the
//   gradient kernel's bits. Its outputs held in registers (8 × 8 or 4 × 4 a thread), each staged value read from shared
//   memory once for 8 or 4 terms, where the gradient kernel reads two values from shared memory for every term.
//   Its register-tiled candidates may split W's rows (the depth) over the grid's z, each split's sums added in split order
//   and then to dx once (split_add_parts): within float64's product, not the gradient kernel's bits.
// - Fewer rows of dy than the blocked tiles take (m below 64: a chunk's last rows of a head over a vocabulary, a few
//   tokens' gradient): measured between the gradient kernel and the register-tiled tiles with W's rows split
//   (GradientSplit), the depth the gradient kernel walks alone spread over the device.
// - Else W read through its plan by the gradient kernel (PtxKernels.DescribedGradient), its module loaded the first time a
//   gradient asks: the block types, and the shapes the tiles do not take.
// A type neither reads (no plan, a pattern block not a power of two from 16 to 512 values) or a module that does not load
// goes to the host's.
internal sealed partial class CudaBackend
{
    [ReadsStored(nameof(weight))]
    public override void StoredGradientKernel(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (!GradientTiles(dy, weight, dx, m, n, k) && !GradientSplit(dy, weight, dx, m, n, k) && !DescribedGradient(dy, weight, dx, m, n, k))
        {
            base.StoredGradientKernel(dy, weight, dx, m, n, k);
        }
    }

    /// <summary>Whether this device's own kernels take the gradient through W at m × n × k: the tiles (<see cref="GradientTilesTake"/>, <see cref="GradientSplitTakes"/>) or the gradient kernel (<see cref="GradientLaunch"/>).</summary>
    public override bool StoredGradientTakes(Storage weight, int m, int n, int k) =>
        GradientTilesTake(weight, m, n, k) || GradientSplitTakes(weight, m, n, k) || GradientLaunch(weight, m, n, k) is not null;

    // The gradient kernel among GradientSplit's candidates (the tiles' are 1000 and more).
    private const int GradientKernelCandidate = 1;

    // Whether GradientSplit takes the gradient through W (dy and dx on 16 bytes besides): rows of dy the blocked tiles do not
    // take, k a whole four of 64 and more, n a whole four of 8 and more, a register-tiled shape of the type's module loaded.
    private bool GradientSplitTakes(Storage weight, int m, int n, int k) =>
        !StoredTilesOff && m is > 0 and < 64 && k >= 64 && k % 4 == 0 && n >= 8 && n % 4 == 0 && (P(weight) & 15) == 0
        && StoredOperands(weight) is { Loaded: true } stored && HasTiled(stored);

    private static bool HasTiled(StoredOperandFunctions stored)
    {
        for (int shape = 0; shape < PtxKernels.GemmTiles.Length; shape++)
        {
            if (stored.Tiled(shape) is not null)
            {
                return true;
            }
        }

        return false;
    }

    // dx += dy · W for rows the blocked tiles do not take: the gradient kernel (GradientKernelCandidate, where it reads the
    // type) and the register-tiled shapes by their splits of W's rows (TiledCandidates: dx [m, k] the product's output, n
    // its depth), measured once per shape class (TuneOp.FloatTile, a variant of its own by the stored type's bytes) into
    // scratch, cold as the stored products are; the formula's before measuring: the last tiled candidate (the shape of
    // fewest rows, its most splits). Unsplit, the tiles give the gradient kernel's bits; split, within float64's product.
    private bool GradientSplit(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (!GradientSplitTakes(weight, m, n, k) || ((P(dy) | P(dx)) & 15) != 0)
        {
            return false;
        }

        var stored = StoredOperands(weight)!;
        Span<int> candidates = stackalloc int[1 + PtxKernels.GemmTiles.Length * SplitCountsLength];
        int count = 0;
        var kernel = GradientLaunch(weight, m, n, k);
        if (kernel is not null)
        {
            candidates[count++] = GradientKernelCandidate;
        }

        int first = count;
        count += TiledCandidates(stored, m, k, n, candidates[count..]);
        if (count == first)
        {
            return false;
        }

        var p = new StoredTileProduct(P(dy), P(weight), P(dx), m, k, n, 1, false, false, 1f);
        var key = new TuneKey(TuneOp.FloatTile, 200 + 10 * (int)weight.Type.ByteCount(1), TuneSizes.Class(m), k, n, 1, 1);
        int formula = candidates[count - 1];
        int tile = ForcedStoredTile is { } forced && candidates[..count].Contains(forced) ? forced : 0;
        if (tile == 0 && !TryTuned(key, candidates[..count], formula, out tile))
        {
            tile = MeasureGradientSplit(stored, key, candidates[..count].ToArray(), count - 1, p, kernel, weight, dy, m, n, k);
        }

        if (tile == GradientKernelCandidate && kernel is { } launch)
        {
            LaunchGradient(launch, P(weight), P(dy), P(dx), m, n, k);
            return true;
        }

        if (_profile is not null)
        {
            _profileFlops = 2.0 * m * n * k;                                // the profile's rate for the product's kernel
        }

        LaunchStoredTile(stored, p, tile == GradientKernelCandidate ? formula : tile, p.C);
        return true;
    }

    // Measures GradientSplit's candidates into scratch (a gradient adds to what it is given); the formula's where there is no room.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private int MeasureGradientSplit(StoredOperandFunctions stored, TuneKey key, int[] candidates, int formulaAt, StoredTileProduct p,
        (CudaFunction Gradient, DescribedPlan Plan, int RowBytes, uint GroupsY)? kernel, Storage weight, Storage dy, int m, int n, int k)
    {
        int tile = candidates[formulaAt];
        WithScratch((long)m * k, scratch => tile = Tune(key, candidates, formulaAt, t =>
        {
            if (t == GradientKernelCandidate && kernel is { } launch)
            {
                LaunchGradient(launch, P(weight), P(dy), scratch, m, n, k);
            }
            else
            {
                LaunchStoredTile(stored, p, t, scratch);
            }
        }, cold: true));
        return tile;
    }

    // Whether the tiles take the gradient through W: a type the stored operands' module reads, its tiles loaded, a shape
    // they take (dx [m, k] the product's output, n its depth).
    private bool GradientTilesTake(Storage weight, int m, int n, int k) =>
        !StoredTilesOff && m >= 64 && k >= 64 && n >= 8 && (m + 63) / 64 <= (_limits.MaxGridY > 0 ? _limits.MaxGridY : 65535)
        && StoredOperands(weight) is { Loaded: true, Gemm128: not null, Gemm64: not null };

    // dx += dy · W on the tiles: false where they do not take it.
    private bool GradientTiles(Storage dy, Storage weight, Storage dx, int m, int n, int k) =>
        GradientTilesTake(weight, m, n, k) && StoredTiles(StoredOperands(weight)!, dy, weight, dx, 1, m, k, n, transA: false, transB: false, beta: 1f);

    // dx += dy · W on this device: false where it does not read the type or the shapes do not fit.
    private bool DescribedGradient(Storage dy, Storage weight, Storage dx, int m, int n, int k)
    {
        if (GradientLaunch(weight, m, n, k) is not { } launch)
        {
            return false;
        }

        LaunchGradient(launch, P(weight), P(dy), P(dx), m, n, k);
        return true;
    }

    // The gradient kernel over W, dy and dx at their addresses (GradientLaunch's).
    private void LaunchGradient((CudaFunction Gradient, DescribedPlan Plan, int RowBytes, uint GroupsY) launch, ulong weight, ulong dy, ulong dx, int m, int n, int k)
    {
        var (gradient, plan, rowBytes, groupsY) = launch;
        t_sharedBytes = (uint)PtxKernels.GradientShared(plan);
        Launch(gradient, (uint)(k / plan.PatternValues), groupsY, PtxKernels.GradientThreads, 1, weight, dy, dx, U(m), U(n), U(k), U(rowBytes));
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
