// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// The term lane of the stored products (prompts of a plain float weight: the plans the float tile reads): the 16-bit tensor
// cores with every operand carried in terms of the mma's kind in registers (PtxKernels.TermTile.cs): the stored values as
// they are (float16, bfloat16) or split exactly (float32: three bfloat16 terms), x split into the terms of the kind the
// type's gate asks for (float16 2, bfloat16 3), each step's sums out of the tensor cores and added in float32. Offered beside
// the float tile (which stays the first candidate) in each tile shape by its k splits and stream-k, the measured choice
// picking per shape. Only where the device has the kind's mma (CudaFeatures.MmaHalf, CudaFeatures.MmaBFloat16; hidden by
// IDRAK_CUDA_HIDE=mma.f16, mma.bf16 and plain: the float tile takes the product); W's 16-bit fragments by ldmatrix where
// the device has it (else 32-bit loads: IDRAK_CUDA_HIDE=ldmatrix), the copies cp.async where it has them.
internal sealed unsafe partial class CudaBackend
{
    // The term lanes: 600 + 8 · tile shape (PtxKernels.TermTiles) + the k split's place in DescribedSplits, or TermStreamWay
    // for stream-k.
    private const int TermLane = 600, TermStreamWay = 4;

    private static readonly int TermLaneEnd = TermLane + 8 * PtxKernels.TermTiles.Length;

    private static int TermLaneOf(int shape, int way) => TermLane + 8 * shape + way;

    private static bool IsTermLane(int lane) => lane >= TermLane && lane < TermLaneEnd;

    // A term lane's tile shape, whether stream-k, and its k split (1 for stream-k).
    private static (int Shape, bool Streamed, int Splits) TermOf(int lane)
    {
        int r = lane - TermLane, way = r % 8;
        return (r / 8, way == TermStreamWay, way == TermStreamWay ? 1 : DescribedSplits[way]);
    }

    private static string TermLaneName(int lane)
    {
        var (shape, streamed, splits) = TermOf(lane);
        var tile = PtxKernels.TermTiles[shape];
        string way = streamed ? ", stream-k" : splits > 1 ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $", k split in {splits}") : "";
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"described lane, 16-bit tensor cores in terms (the stored values as they are or split exactly into bfloat16 terms, x split into terms in registers, each step's sums added in float32; {tile.RowsW} x {tile.RowsX} tiles of {tile.WarpsW} x {tile.WarpsX} warps, {tile.Stages} stages){way}");
    }

    /// <summary>How the term lane takes x: the terms of its kind the type's gate asks for (PtxKernels.TermForm).</summary>
    private static XRounding TermRounding(DescribedPlan plan) =>
        PtxKernels.TermForm(plan) is { } form ? new XRounding(form.Half ? XForm.Float16 : XForm.BFloat16, form.XTerms) : XRounding.Exact;

    // The term lane's kernels of a type on this device: [2 · shape + streamed] (zero where its shared memory passes the
    // device's), and the blocks of a stream-k kernel resident at once ([shape]; 0 until read).
    private sealed class TermFunctions(CudaFunction?[] kernels)
    {
        public CudaFunction?[] Kernels { get; } = kernels;

        public int[] Resident { get; } = new int[PtxKernels.TermTiles.Length];
    }

    // The type's term kernels, loaded the first time (null where the device has not the kind's mma or the module does not
    // load: the lane is not offered); kept in the type's CUDA plan for this device.
    private TermFunctions? TermModule(DescribedPlan plan)
    {
        var kept = Kept(plan.Owner!);
        return kept.TermsLoaded ? (TermFunctions?)kept.Terms : LoadTerms(plan, kept);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private TermFunctions? LoadTerms(DescribedPlan plan, CudaTypePlan.OnDevice kept)
    {
        lock (_typedLock)
        {
            if (kept.TermsLoaded)
            {
                return (TermFunctions?)kept.Terms;
            }

            TermFunctions? functions = null;
            var ((kernels, _), text) = Ptx(header => PtxKernels.TermModule(header, plan, _limits.Features, _limits.SharedPerBlockOptin), made => made.Source);
            if (kernels.Length > 0 && BelowTarget(text.Target) is null)
            {
                string moduleName = PtxKernels.TermModuleName(plan);
                if (LoadModuleText(moduleName, text, out string? reason) is { } loaded)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        var made = new CudaFunction?[2 * PtxKernels.TermTiles.Length];
                        int carveout = Carveout(plan);
                        foreach (var kernel in kernels)
                        {
                            made[kernel.Index] = loaded.Function(kernel.Name, kernel.Parameters, kernel.SharedBytes, carveout);
                        }

                        functions = new TermFunctions(made);
                    }
                    catch (CudaException e)
                    {
                        reason = $"{moduleName}: {e.Message}";
                    }
                }

                if (functions is null)
                {
                    // The text of the device's own features, refused by its driver: the generator's fault (a proof fails on it).
                    KeepFailure($"{moduleName}: the term lane's text did not load: {reason}");
                }
            }

            kept.KeepTerms(functions);
            return functions;
        }
    }

    // Whether the term lane in tile shape `shape` (stream-k: `streamed`) takes the product: prompts, a plan it reads
    // (PtxKernels.TermForm) whose rounding of x passes the type's gate, k a multiple of 8 (every row 16-byte aligned), and
    // the shape's kernel loaded here.
    private bool TermTakes(DescribedPlan plan, TypeDescription description, int m, int k, int shape, bool streamed) =>
        m > PtxKernels.TypedGemvRows[^1] && k > 0 && k % 8 == 0 && (long)m * k <= int.MaxValue && PtxKernels.TermForm(plan) is not null
        && plan.Admits(TermRounding(plan)) && DescribedRow(plan, description, k, out _, out int align) && align == 16
        && TermModule(plan) is { } functions && functions.Kernels[2 * shape + (streamed ? 1 : 0)] != 0;

    // The term lanes taking the shape, added after `count` candidates: each tile shape by its k splits (at least two
    // stages a part) and stream-k.
    private int AddTerms(DescribedPlan plan, TypeDescription description, int m, int k, Span<int> into, int count)
    {
        if (PtxKernels.TermForm(plan) is null || !plan.Admits(TermRounding(plan)))
        {
            return count;
        }

        int stages = (k + PtxKernels.TermStageValues - 1) / PtxKernels.TermStageValues;
        for (int shape = 0; shape < PtxKernels.TermTiles.Length; shape++)
        {
            if (TermTakes(plan, description, m, k, shape, streamed: false))
            {
                for (int s = 0; s < DescribedSplits.Length; s++)
                {
                    if (DescribedSplits[s] == 1 || stages >= 2 * DescribedSplits[s])
                    {
                        into[count++] = TermLaneOf(shape, s);
                    }
                }
            }

            if (TermTakes(plan, description, m, k, shape, streamed: true))
            {
                into[count++] = TermLaneOf(shape, TermStreamWay);
            }
        }

        return count;
    }

    // The term product by lane `lane`: k split in the lane's parts (whole stages; their sums added in order by SplitSum), or
    // stream-k (a grid of the blocks resident at once, the split tiles' partial sums added in order by each tile's last block).
    private bool RunTerms(int lane, DescribedPlan plan, Storage x, Storage w, Storage y, int m, int n, int k, LaneCarve carve = default)
    {
        var (shape, streamed, splits) = TermOf(lane);
        if (!TermTakes(plan, w.Description!, m, k, shape, streamed) || TermModule(plan) is not { } functions)
        {
            return false;
        }

        if (n == 0)
        {
            return true;
        }

        var tile = PtxKernels.TermTiles[shape];
        int stages = (k + PtxKernels.TermStageValues - 1) / PtxKernels.TermStageValues, shared = PtxKernels.TermShared(plan, shape);
        CudaFunction? function = functions.Kernels[2 * shape + (streamed ? 1 : 0)];
        if (streamed)
        {
            long tiles = (long)((n + tile.RowsW - 1) / tile.RowsW) * ((m + tile.RowsX - 1) / tile.RowsX), total = tiles * stages;
            if (functions.Resident[shape] == 0)
            {
                functions.Resident[shape] = CudaDriver.cuOccupancyMaxActiveBlocksPerMultiprocessor(out int each, function, tile.Threads, (uint)shared) == 0
                    ? Math.Max(1, each) * Math.Max(1, _limits.Multiprocessors) : Math.Max(1, _limits.Multiprocessors);
            }

            // The split tiles' slots: a block's sums at its place among the tile's blocks (a tile's blocks at most its stages
            // over the least run a block takes, and one), each slot every tile's sums (RowsW · RowsX floats a tile).
            int grid = (int)Math.Min(total, functions.Resident[shape]);
            long planes = Math.Min(grid, stages / Math.Max(1, total / grid) + 2), slots = planes * tiles * tile.RowsW * tile.RowsX;
            if (slots > int.MaxValue || tiles > int.MaxValue)
            {
                return false;
            }

            var parts = _splitPartials.Get(this, (int)slots);
            Launch(new LaunchSettings(Shared: (uint)shared, Carve: carve), function, (uint)grid, 1, 1, (uint)tile.Threads, 1,
                P(x), P(w), P(y), P(parts), P(StreamCounters((int)tiles)), U(m), U(n), U(k), 0UL);
            return true;
        }

        splits = (int)Math.Clamp(int.MaxValue / Math.Max(1L, (long)m * n), 1, splits);
        int per = (stages + splits - 1) / splits, used = (stages + per - 1) / per;
        var target = used == 1 ? y : _splitPartials.Get(this, used * m * n);
        var settings = new LaunchSettings(Shared: (uint)shared, Carve: carve);
        Launch(settings, function, (uint)((n + tile.RowsW - 1) / tile.RowsW), (uint)((m + tile.RowsX - 1) / tile.RowsX), (uint)used, (uint)tile.Threads, 1,
            P(x), P(w), P(target), 0UL, 0UL, U(m), U(n), U(k), U(per));
        if (used > 1)
        {
            var sum = SplitSum();
            Launch(new LaunchSettings(Carve: carve), sum, (uint)((m * n + 255) / 256), 1, 256, 1, P(target), P(y), U(m * n), U(used));
        }

        return true;
    }
}
