// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

// The stored product on HIP's described lane (GcnKernels.Described.cs): a weight kept as its type stores it, read by its
// description alone (HipTypePlan), never widened in memory. Its lanes: the few-row kernel (x's rows in launches of 1, 2,
// 4 or 8; 8, 16, 32 or 64 lanes a row of W) and, for more than 8 rows, the tiled kernel and the few-row kernel in passes of
// 8 rows. Which lane a shape takes is measured once on the device (HipBackend.Tuning.cs: TuneTiming's comparison, the tie
// rule) and kept, the formula's choice while nothing can be measured: few rows, the lanes a row that its patterns fill (at
// least 8); many rows, the tile where the type's patterns fit its steps. Every lane takes x exact (float32) and adds each
// output's products over k in increasing order (rule 86). A type the plan does not read, a shape past the kernels' 32-bit
// offsets or the device's grid, or a proof's refusal (RefuseType): the host's product. Each kernel of a type is written,
// assembled and loaded the first time this device runs it, and kept with the type's table buffer in this backend's own
// state of the type (its plan's number places it: no table keyed by the type). A table kept as its type (a stored
// embedding) is gathered by the same reading (DescribedGather, a pattern of a row a work-item), so reading a type here
// (Reads) never sends its lookups to the host.
internal sealed unsafe partial class HipBackend
{
    // The lanes' numbers: few-row (rows' index · 4 + lanes' index, below 16), the tile; and the gather's kernel's place.
    private const int DescribedTileLane = 16, DescribedGatherKernel = 17;

    // Every plan's state on this backend, at its plan's number (null until this backend uses it).
    private DescribedState?[] _described = [];
    private readonly Lock _describedGate = new();

    // What this backend keeps of a type: its table buffer, its kernels as loaded (or why each is not), its rate, its refusal.
    private sealed class DescribedState
    {
        public readonly Lock Gate = new();
        public readonly GcnFunction?[] Kernels = new GcnFunction?[DescribedGatherKernel + 1];
        public readonly string?[] Refused = new string?[DescribedGatherKernel + 1];
        public Storage? Tables;
        public double? Rate;
        private bool _typeRefused;

        public bool TypeRefused
        {
            get => Volatile.Read(ref _typeRefused);
            set => Volatile.Write(ref _typeRefused, value);
        }
    }

    // This backend's state of `plan`, made the first time.
    private DescribedState Described(HipTypePlan plan)
    {
        lock (_describedGate)
        {
            if (plan.Number >= _described.Length)
            {
                Array.Resize(ref _described, Math.Max(plan.Number + 1, 2 * _described.Length));
            }

            return _described[plan.Number] ??= new DescribedState();
        }
    }

    /// <summary>Whether this device's own stored product reads <paramref name="description"/> where it lives (its described lane).</summary>
    public override bool Reads(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        var plan = HipTypePlan.Of(description);
        return plan.Readable && LoadKernels() is not null && !Described(plan).TypeRefused;
    }

    /// <summary>The rate this device reads the type at, kept in this backend's state of the type.</summary>
    public override double ReadRate(TypeDescription description, Func<double> measure)
    {
        ArgumentNullException.ThrowIfNull(description);
        ArgumentNullException.ThrowIfNull(measure);
        var state = Described(HipTypePlan.Of(description));
        return state.Rate ??= measure();
    }

    /// <summary>This device no longer reads <paramref name="description"/> (its proof refused it): its products go through the host.</summary>
    public override bool RefuseType(TypeDescription description)
    {
        ArgumentNullException.ThrowIfNull(description);
        var plan = HipTypePlan.Of(description);
        if (!plan.Readable)
        {
            return false;
        }

        Described(plan).TypeRefused = true;
        return true;
    }

    public override void StoredMatMulKernel(Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (DescribedProduct(-1, x, weight, y, m, n, k) is null)
        {
            base.StoredMatMulKernel(x, weight, y, m, n, k);
        }
    }

    /// <summary>The lanes of the stored product of <paramref name="description"/> at m rows and k (0 where the device does not take it).</summary>
    public override int StoredProductWays(TypeDescription description, int m, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        var plan = HipTypePlan.Of(description);
        return Reads(description) && m > 0 && plan.Holds(k) ? DescribedLanes(plan, m, k / plan.PatternValues).Length : 0;
    }

    /// <summary>Runs lane <paramref name="way"/> of the stored product; its kernel's name, or null where it does not run.</summary>
    public override string? StoredProductWay(int way, Storage x, Storage weight, Storage y, int m, int n, int k) =>
        way < 0 ? null : DescribedProduct(way, x, weight, y, m, n, k);

    /// <summary>Every lane takes x exact (float32).</summary>
    public override XRounding? StoredProductRounding(int way, TypeDescription description, int m, int n, int k)
    {
        ArgumentNullException.ThrowIfNull(description);
        return Reads(description) ? XRounding.Exact : null;
    }

    // The lanes of a product of m rows over rows of `units` patterns, the formula's first: few rows, the launch of the
    // fewest rows that hold m with each number of lanes a row (the formula's: the most whose lanes the patterns fill, at
    // least 8); more, the tile (where it fits) and the few-row kernel of 8 rows with each number of lanes.
    private static int[] DescribedLanes(HipTypePlan plan, int m, int units)
    {
        var lanes = GcnKernels.DescribedLanes;
        int formula = 0;
        for (int l = 0; l < lanes.Length; l++)
        {
            formula = lanes[l] <= units ? l : formula;
        }

        var rows = GcnKernels.DescribedRows;
        int r = rows.Length - 1;
        for (int i = rows.Length - 1; i >= 0; i--)
        {
            r = rows[i] >= m ? i : r;
        }

        var list = new List<int>(lanes.Length + 1);
        if (m > rows[^1] && GcnKernels.DescribedTiles(plan))
        {
            list.Add(DescribedTileLane);
        }

        list.Add(4 * r + formula);
        for (int l = 0; l < lanes.Length; l++)
        {
            if (l != formula)
            {
                list.Add(4 * r + l);
            }
        }

        return [.. list];
    }

    // The stored product by lane `way` (−1: the shape's measured lane); the lane's kernel name, or null where this device
    // does not take it (the caller's host product then).
    private string? DescribedProduct(int way, Storage x, Storage weight, Storage y, int m, int n, int k)
    {
        if (!weight.Typed || weight.Description is not { } description || m <= 0 || n <= 0 || k <= 0)
        {
            return null;
        }

        var plan = HipTypePlan.Of(description);
        if (!plan.Readable || !plan.Holds(k) || LoadKernels() is null)
        {
            return null;
        }

        var state = Described(plan);
        long units = k / plan.PatternValues, rowBytes = plan.RowBytes(k);
        if (state.TypeRefused || rowBytes * n > 4L * weight.Length || rowBytes * n > uint.MaxValue || 4L * m * k > uint.MaxValue || 4L * m * n > uint.MaxValue
            || x.Length < (long)m * k || y.Length < (long)m * n)
        {
            return null;
        }

        int[] lanes = DescribedLanes(plan, m, (int)units);
        if (way >= lanes.Length)
        {
            return null;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        if (way >= 0)
        {
            return RunDescribed(state, plan, lanes[way], x, weight, y, m, n, k, (int)units, (int)rowBytes);
        }

        var key = new TuneKey(TuneOp.ProductRoute, 7000, m <= 8 ? m : 8 + TuneSizes.Class(m), n, k, 0, 0, plan.KeyNumber);
        int[] runnable = [.. lanes.Where(l => DescribedKernel(state, plan, l) is not null)];
        if (runnable.Length == 0)
        {
            return null;
        }

        int chosen = Tune(key, runnable, 0, lane => RunDescribed(state, plan, lane, x, weight, y, m, n, k, (int)units, (int)rowBytes));
        return RunDescribed(state, plan, chosen, x, weight, y, m, n, k, (int)units, (int)rowBytes)
               ?? RunDescribed(state, plan, runnable[0], x, weight, y, m, n, k, (int)units, (int)rowBytes);
    }

    // Lane `lane` of the stored product, launched; its kernel's name, or null where it does not run here (its kernel not
    // loaded, a grid past the device's).
    private string? RunDescribed(DescribedState state, HipTypePlan plan, int lane, Storage x, Storage weight, Storage y, int m, int n, int k, int units, int rowBytes)
    {
        if (DescribedKernel(state, plan, lane) is not { } function || DescribedTables(state, plan) is not { } tables)
        {
            return null;
        }

        long blocksX, blocksY;
        if (lane == DescribedTileLane)
        {
            (blocksX, blocksY) = ((n + GcnKernels.DescribedTile - 1) / GcnKernels.DescribedTile, (m + GcnKernels.DescribedTile - 1) / GcnKernels.DescribedTile);
        }
        else
        {
            int rows = GcnKernels.DescribedRows[lane / 4], perBlock = GcnKernels.DescribedRowsPerBlock(GcnKernels.DescribedLanes[lane % 4]);
            (blocksX, blocksY) = ((n + perBlock - 1) / perBlock, (m + rows - 1) / rows);
        }

        if (blocksX > DeviceLimits.MaxGridDimX || blocksY > DeviceLimits.MaxGridDimY)
        {
            return null;
        }

        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {m}x{n}x{k}"), 2.0 * m * n * k);
        }

        LaunchKernel(function, (uint)blocksX, (uint)blocksY, P(x), P(weight), P(y), P(tables), U(m), U(n), U(k), U(units), U(rowBytes));
        return function.Name;
    }

    // Lane `lane`'s kernel of the type, written, assembled and loaded the first time; null where it is not (why kept).
    private GcnFunction? DescribedKernel(DescribedState state, HipTypePlan plan, int lane)
    {
        if (state.Kernels[lane] is { } known)
        {
            return known;
        }

        lock (state.Gate)
        {
            if (state.Kernels[lane] is not null || state.Refused[lane] is not null)
            {
                return state.Kernels[lane];
            }

            try
            {
                var source = lane switch
                {
                    DescribedTileLane => GcnKernels.DescribedTileKernel(plan),
                    DescribedGatherKernel => GcnKernels.DescribedGatherKernel(plan),
                    _ => GcnKernels.DescribedRowsKernel(plan, GcnKernels.DescribedRows[lane / 4], GcnKernels.DescribedLanes[lane % 4]),
                };
                var isa = GcnIsaVersion.Parse(DeviceLimits.Architecture);
                return state.Kernels[lane] = LoadGcn(target =>
                {
                    using var asm = new GcnAssembler(target, isa);
                    return asm.AssembleKernel(source.Text);
                });
            }
            catch (Exception e) when (e is HipException or GcnSyntaxException or GcnAllocationException or ArgumentException or NotSupportedException or FormatException)
            {
                state.Refused[lane] = e.Message;
                ReportKernelsFailed(string.Create(CultureInfo.InvariantCulture, $"the described lane's kernel {lane} of a stored type: {e.Message}"));
                return null;
            }
        }
    }

    /// <summary>
    /// y[i, :] = the table's row indices[i] (outside the table: zeros, the CPU's), the table kept as its type stores it and
    /// read by its description (the described gather: a pattern of a row a work-item; float32 ids made int32 words first, as
    /// the CPU reads them); false where this device does not take it (the caller's host gather then): a type the plan does
    /// not read or refused, a row it does not hold, ids of another type, a table or a grid past the kernels' 32-bit offsets
    /// or the device's.
    /// </summary>
    internal bool DescribedGather(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        if (!table.Typed || table.Description is not { } description || count <= 0 || dim <= 0 || vocabulary <= 0)
        {
            return count == 0;
        }

        var plan = HipTypePlan.Of(description);
        if (!plan.Readable || !plan.Holds(dim) || LoadKernels() is null)
        {
            return false;
        }

        bool words = IndexWords(indices), floats = FloatIds(indices);
        var state = Described(plan);
        long patterns = dim / plan.PatternValues, rowBytes = plan.RowBytes(dim), items = count * patterns;
        if (state.TypeRefused || !(words || floats) || rowBytes * vocabulary > 4L * table.Length || rowBytes * vocabulary > uint.MaxValue
            || 4L * count * dim > uint.MaxValue || items > int.MaxValue || y.Length < (long)count * dim || indices.ElementCount < count
            || (items + GcnKernels.DescribedThreads - 1) / GcnKernels.DescribedThreads > DeviceLimits.MaxGridDimX
            || DescribedKernel(state, plan, DescribedGatherKernel) is not { } function || DescribedTables(state, plan) is not { } tables)
        {
            return false;
        }

        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        if (Profiling)
        {
            LabelNextLaunch(string.Create(CultureInfo.InvariantCulture, $"{function.Name} {count}x{dim}"), 0);
        }

        var ids = words ? indices : IndexWordsOf(indices, count);
        try
        {
            LaunchKernel(function, (uint)((items + GcnKernels.DescribedThreads - 1) / GcnKernels.DescribedThreads), 1, P(table), P(ids), P(y), P(tables), U(count),
                U((int)patterns), U((int)rowBytes), U(vocabulary - 1), U((int)items));
        }
        finally
        {
            if (!words)
            {
                ids.Release();                                                 // reused in stream order
            }
        }

        return true;
    }

    // The type's tables on this device, uploaded the first time (one float where it has none, so the argument is an address).
    private Storage? DescribedTables(DescribedState state, HipTypePlan plan)
    {
        if (state.Tables is { } known)
        {
            return known;
        }

        lock (state.Gate)
        {
            if (state.Tables is null)
            {
                var tables = Allocate(Math.Max(1, plan.Tables.Length), zeroed: true);
                if (plan.Tables.Length > 0)
                {
                    Upload(plan.Tables, tables);
                }

                state.Tables = tables;
            }

            return state.Tables;
        }
    }
}
